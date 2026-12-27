//! Four-bar linkages from target positions, by `frankensim study`.
//!
//! A `(fsim-study ... (physics :type four-bar-linkage ...) (positions ...))`
//! file names three to five positions of a body, where the pivots may go, how
//! long the links may be, and what makes one linkage better than another.
//! [`fs_kinematics::synthesis`] finds the linkages. This module keeps what it
//! found: a JSON report, a readable page with drawings, and each linkage as an
//! assembly file that `frankensim run` turns from the first position to the
//! last.
//!
//! "There is none" is an answer too. The study completes, says why, and writes
//! no assembly.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_ir::ast::{Node, NodeKind};
use fs_kinematics::KinematicsError;
use fs_kinematics::graph::BranchSign;
use fs_kinematics::synthesis::{
    BodyPosition, Impossibility, LinkageGoal, LinkageLimits, LinkageSynthesis, LinkageVerdict,
    PivotPair, Rectangle, SynthesizedLinkage, synthesize_four_bar,
};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome};
use fs_math::det;
use fs_package::{EvidencePackage, Provenance};
use fs_qty::Dims;

use super::{
    STUDY_OP_END_T, STUDY_OP_START_T, STUDY_RUN_RECEIPT_SCHEMA, record_study_wall_s,
    resolve_study_wall_s, retained_study_receipts,
};
use crate::json_read::JsonValue;
use crate::kitchen_whatif::html_escape;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, exit, push_json_string, refusal,
};

const DRIVER: &str = "four-bar-linkage-study-v1";
const RECEIPT_KIND: &str = "study-run-receipt";
const ASSEMBLY_KIND: &str = "study-linkage-assembly";
const ID_DOMAIN: &str = "org.frankensim.cli.four-bar-linkage-study.v1";
const CAPABILITY: &str = "synthesis.four-bar-linkage";
const MAX_ARTIFACT_BYTES: u64 = 16 * 1024 * 1024;
const EXAMPLE: &str = "examples/studies/lift_and_turn_linkage.fsim";
/// The cards of the parts in the emitted assembly files.
const STEEL_PACK: &str =
    "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk";
const PINION_PACK: &str = "examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk";
const NO_CLAIM: &str = "Rigid links and perfect pivots in one plane; whether links hit each other or the ground is not checked. For five positions every pivot pair is known. For three or four the permitted region is sampled, so a better linkage may exist. The crank turns one way, from the first position to the last. A link whose pivot lies at infinity is a slider: such pairs are counted, not offered.";

const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
const TURN_RATE: Dims = Dims([0, 0, -1, 0, 0, 0]);

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug)]
struct Failure {
    code: &'static str,
    message: String,
    exit: u8,
}

impl From<LedgerError> for Failure {
    fn from(error: LedgerError) -> Self {
        fail("cli-study-linkage-ledger", error.to_string())
    }
}

fn fail(code: &'static str, message: impl Into<String>) -> Failure {
    Failure {
        code,
        message: message.into(),
        exit: exit::REFUSED,
    }
}

fn input(message: impl Into<String>) -> Failure {
    fail("cli-study-linkage-input", message)
}

fn quoted(value: &str) -> String {
    let mut text = String::new();
    push_json_string(&mut text, value);
    text
}

fn failure_output(command: &'static str, mode: OutputMode, error: Failure) -> CommandOutput {
    let hint = format!("start from {EXAMPLE}, which states every field");
    refusal(
        mode,
        error.exit,
        &Diagnostic::new(command, error.code, error.message, &hint),
        None,
    )
}

/// What the file asks for.
#[derive(Debug, Clone)]
struct LinkageFile {
    name: String,
    canonical: String,
    id: ContentHash,
    seed: u64,
    wall_s: f64,
    memory_bytes: u64,
    positions: Vec<BodyPosition>,
    limits: LinkageLimits,
    goal: LinkageGoal,
    crank_speed_rad_s: f64,
}

/// One clause: its keywords, each with the value after it, in file order.
struct Clause<'a> {
    name: &'static str,
    pairs: Vec<(&'a str, &'a Node)>,
}

impl<'a> Clause<'a> {
    /// Refuses a keyword the clause does not know, one given twice, and any
    /// value that belongs to no keyword.
    fn new(name: &'static str, items: &'a [Node], known: &[&str]) -> Result<Self> {
        let mut pairs: Vec<(&str, &Node)> = Vec::new();
        let mut rest = items.iter().skip(1);
        while let Some(item) = rest.next() {
            let NodeKind::Keyword(key) = &item.kind else {
                return Err(input(format!(
                    "({name} ...) has a value that follows no keyword"
                )));
            };
            if !known.contains(&key.as_str()) {
                return Err(input(format!(
                    "({name} ...) does not know :{key}; it takes :{}",
                    known.join(", :")
                )));
            }
            if pairs.iter().any(|(k, _)| k == key) {
                return Err(input(format!("({name} ...) states :{key} twice")));
            }
            let value = rest
                .next()
                .filter(|v| !matches!(v.kind, NodeKind::Keyword(_)))
                .ok_or_else(|| input(format!("({name} ...) gives :{key} no value")))?;
            pairs.push((key, value));
        }
        Ok(Self { name, pairs })
    }

    /// The only clause of that name in the study.
    fn only(root: &'a Node, name: &'static str, known: &[&str]) -> Result<Self> {
        Self::new(name, only(root, name)?, known)
    }

    fn get(&self, key: &str) -> Result<&'a Node> {
        self.pairs
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .ok_or_else(|| input(format!("({} ...) needs :{key}", self.name)))
    }

    fn at(&self, key: &str) -> String {
        format!("({} :{key} ...)", self.name)
    }

    fn word(&self, key: &str) -> Result<&'a str> {
        match &self.get(key)?.kind {
            NodeKind::Str(s) | NodeKind::Symbol(s) => Ok(s),
            _ => Err(input(format!("{} must be a word", self.at(key)))),
        }
    }

    fn quantity(&self, key: &str, dims: Dims, example: &str) -> Result<f64> {
        quantity(self.get(key)?, dims, example, &self.at(key))
    }

    /// Two quantities in parentheses.
    fn two(&self, key: &str, dims: Dims, example: &str) -> Result<[f64; 2]> {
        let what = self.at(key);
        match self.get(key)?.items() {
            Some([a, b]) => Ok([
                quantity(a, dims, example, &what)?,
                quantity(b, dims, example, &what)?,
            ]),
            _ => Err(input(format!(
                "{what} must be two values such as ({example} {example})"
            ))),
        }
    }

    fn rectangle(&self, key: &str) -> Result<Rectangle> {
        let node = self.get(key)?;
        let items = node
            .items()
            .filter(|_| node.head() == Some("rectangle"))
            .ok_or_else(|| {
                input(format!(
                    "{} must be (rectangle :x (-0.1m 0.1m) :y (-0.1m 0.1m))",
                    self.at(key)
                ))
            })?;
        let sides = Clause::new("rectangle", items, &["x", "y"])?;
        Ok(Rectangle {
            x_m: sides.two("x", LENGTH, "0.1m")?,
            y_m: sides.two("y", LENGTH, "0.1m")?,
        })
    }
}

/// A value with its unit. A bare number is accepted where the dimensions are
/// none, which for an angle means radians.
fn quantity(node: &Node, dims: Dims, example: &str, what: &str) -> Result<f64> {
    #[allow(clippy::cast_precision_loss)]
    let value = match &node.kind {
        NodeKind::Qty { value, dims: d, .. } if *d == dims => *value,
        NodeKind::Float(v) if dims == Dims::NONE => *v,
        NodeKind::Int(v) if dims == Dims::NONE => *v as f64,
        _ => {
            return Err(input(format!(
                "{what} needs a value with its unit, such as {example}"
            )));
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(input(format!("{what} must be finite")))
    }
}

/// The items of the only clause of that name.
fn only<'a>(root: &'a Node, name: &'static str) -> Result<&'a [Node]> {
    let mut found = root
        .items()
        .unwrap_or_default()
        .iter()
        .filter(|item| item.head() == Some(name))
        .filter_map(Node::items);
    match (found.next(), found.next()) {
        (Some(items), None) => Ok(items),
        (None, _) => Err(input(format!("the study needs a ({name} ...) clause"))),
        (Some(_), Some(_)) => Err(input(format!("the study has two ({name} ...) clauses"))),
    }
}

const CLAUSES: [&str; 10] = [
    "metadata",
    "versions",
    "seeds",
    "budgets",
    "capabilities",
    "units",
    "domain",
    "physics",
    "positions",
    "objective",
];

fn parse(source: &str) -> Result<LinkageFile> {
    let root =
        fs_ir::sexpr::parse(source).map_err(|e| input(format!("the file does not parse: {e}")))?;
    let items = root
        .items()
        .filter(|_| root.head() == Some("fsim-study"))
        .ok_or_else(|| input("the file must be one (fsim-study :version 1 ...)"))?;
    match items.get(1..3) {
        Some([key, version])
            if matches!(&key.kind, NodeKind::Keyword(k) if k == "version")
                && version.kind == NodeKind::Int(1) => {}
        _ => {
            return Err(input(
                "the study must start with (fsim-study :version 1 ...)",
            ));
        }
    }
    for item in &items[3..] {
        if !item.head().is_some_and(|head| CLAUSES.contains(&head)) {
            return Err(input(format!(
                "a linkage study takes only the clauses {}",
                CLAUSES.join(", ")
            )));
        }
    }

    let name = Clause::only(&root, "metadata", &["name", "purpose"])?
        .word("name")?
        .to_owned();
    if Clause::only(&root, "versions", &["schema"])?
        .get("schema")?
        .kind
        != NodeKind::Int(1)
    {
        return Err(input("(versions :schema 1) is the only version there is"));
    }
    let seed = match Clause::only(&root, "seeds", &["root"])?.get("root")?.kind {
        NodeKind::Seed(v) => v,
        NodeKind::Int(v) => u64::try_from(v).map_err(|_| input("the seed must not be negative"))?,
        _ => return Err(input("(seeds :root ...) must be a whole number")),
    };
    let budgets = Clause::only(&root, "budgets", &["wall-time", "memory"])?;
    let wall_s = budgets.quantity("wall-time", TIME, "60s")?;
    if wall_s <= 0.0 {
        return Err(input("(budgets :wall-time ...) must be more than nothing"));
    }
    let memory_bytes = match budgets.get("memory")?.kind {
        NodeKind::Count { value, unit } => value.integral_bytes(unit),
        _ => None,
    }
    .ok_or_else(|| input("(budgets :memory ...) must be whole bytes, such as 64MiB"))?;
    let capabilities = only(&root, "capabilities")?;
    if !capabilities[1..]
        .iter()
        .any(|c| matches!(&c.kind, NodeKind::Str(s) if s == CAPABILITY))
    {
        return Err(input(format!(
            "the study must allow \"{CAPABILITY}\" under (capabilities ...)"
        )));
    }
    if Clause::only(&root, "units", &["storage"])?.word("storage")? != "SI" {
        return Err(input("(units :storage \"SI\") is the only choice"));
    }

    let physics = Clause::only(&root, "physics", &["type", "crank-speed"])?;
    if physics.word("type")? != "four-bar-linkage" {
        return Err(input(
            "(physics :type four-bar-linkage ...) is expected here",
        ));
    }
    let crank_speed_rad_s = physics.quantity("crank-speed", TURN_RATE, "1rad/s")?;
    if crank_speed_rad_s <= 0.0 {
        return Err(input(
            "(physics :crank-speed ...) must be positive; the study finds the direction",
        ));
    }

    let domain = Clause::only(
        &root,
        "domain",
        &[
            "type",
            "fixed-pivots",
            "moving-pivots",
            "links",
            "least-transmission-angle",
        ],
    )?;
    if domain.word("type")? != "planar-linkage" {
        return Err(input("(domain :type planar-linkage ...) is expected here"));
    }
    let limits = LinkageLimits {
        fixed: domain.rectangle("fixed-pivots")?,
        moving: domain.rectangle("moving-pivots")?,
        link_m: domain.two("links", LENGTH, "0.1m")?,
        min_transmission_rad: domain.quantity("least-transmission-angle", Dims::NONE, "25deg")?,
    };

    let mut positions = Vec::new();
    for item in &only(&root, "positions")?[1..] {
        let items = item
            .items()
            .filter(|_| item.head() == Some("position"))
            .ok_or_else(|| input("(positions ...) holds only (position :at (x y) :angle a)"))?;
        let place = Clause::new("position", items, &["at", "angle"])?;
        let [x_m, y_m] = place.two("at", LENGTH, "0.1m")?;
        positions.push(BodyPosition {
            x_m,
            y_m,
            angle_rad: place.quantity("angle", Dims::NONE, "30deg")?,
        });
    }

    let objective = Clause::only(&root, "objective", &["type", "sense"])?;
    let goal = match (objective.word("type")?, objective.word("sense")?) {
        ("size", "minimize") => LinkageGoal::Smallest,
        ("transmission-angle", "maximize") => LinkageGoal::BestTransmission,
        _ => {
            return Err(input(
                "the objective is (objective :type size :sense minimize) or (objective :type transmission-angle :sense maximize)",
            ));
        }
    };

    let canonical = source.trim().to_owned();
    Ok(LinkageFile {
        name,
        id: hash_domain(ID_DOMAIN, canonical.as_bytes()),
        canonical,
        seed,
        wall_s,
        memory_bytes,
        positions,
        limits,
        goal,
        crank_speed_rad_s,
    })
}

/// One sentence with the conclusion.
fn sentence(found: &LinkageSynthesis) -> String {
    let some = |n: usize, what: &str| format!("{n} {what}{}", if n == 1 { "" } else { "s" });
    match found.verdict {
        LinkageVerdict::Found => {
            let best = &found.linkages[0];
            format!(
                "Found {}. The best measures {:.6} m over its four links, passes every position within {:.1e} m and {:.1e} rad, and keeps a transmission angle of at least {:.2} deg.",
                some(found.linkages.len(), "usable linkage"),
                best.size_m,
                best.position_error_m,
                best.angle_error_rad,
                best.min_transmission_rad.to_degrees(),
            )
        }
        LinkageVerdict::Impossible(why) => {
            let why = match why {
                Impossibility::TooFewPivots { exist } => format!(
                    "a four-bar needs two pivot pairs, and for these positions only {exist} exist{}",
                    if exist == 1 { "s" } else { "" }
                ),
                Impossibility::PivotsOutsideLimits { exist, within } => format!(
                    "of the {} for these positions, at most {within} can lie within the limits, and a four-bar needs two",
                    some(exist, "pivot pair")
                ),
                Impossibility::NowhereWithinLimits => {
                    "no permitted point of the body keeps its distance from a permitted point of the ground"
                        .to_owned()
                }
            };
            format!(
                "Impossible: {why}. Interval arithmetic has proven this for the positions exactly as given."
            )
        }
        LinkageVerdict::NoneUsable => format!(
            "None is usable: every pivot pair for these positions is known, and each of the {} they make was discarded.",
            some(found.discarded.len(), "linkage")
        ),
        LinkageVerdict::NoneFound { pivots, spacing_m } => format!(
            "None found among {}, looked for every {:.1e} m on the body. That does not prove that there is none.",
            some(pivots, "pivot pair"),
            spacing_m
        ),
    }
}

fn verdict_name(verdict: LinkageVerdict) -> &'static str {
    match verdict {
        LinkageVerdict::Found => "found",
        LinkageVerdict::Impossible(_) => "impossible",
        LinkageVerdict::NoneUsable => "none-usable",
        LinkageVerdict::NoneFound { .. } => "none-found",
    }
}

// ---------------------------------------------------------------------------
// The assembly file of one linkage
// ---------------------------------------------------------------------------

/// Rocker turn per crank turn, from differentiating the closed loop.
fn turn_ratio(linkage: &SynthesizedLinkage, crank_rad: f64) -> Result<f64> {
    let at = linkage
        .bar
        .assemble_analytic(crank_rad, linkage.branch)
        .map_err(|e| fail("cli-study-linkage-motion", e.to_string()))?;
    Ok(
        linkage.bar.l2_crank * det::sin(at.theta2_rad - at.theta3_rad)
            / (linkage.bar.l4_rocker * det::sin(at.theta4_rad - at.theta3_rad)),
    )
}

/// The largest step 1, 2 or 5 times a power of ten that divides `span_s` into
/// at least five thousand, its rate, and the whole number of steps that covers the
/// span, as text: seconds, hertz, seconds. The run finds the rocker's angle by
/// adding up its speed, and with this many steps the sum stays within a few
/// 1e-7 rad of the closed loop.
fn time_steps(span_s: f64) -> Result<[String; 3]> {
    let number = |digits: f64, exponent: i32| -> f64 {
        format!("{digits}e{exponent}").parse().expect("a number")
    };
    for exponent in (-9..=6).rev() {
        for digit in [5.0, 2.0, 1.0] {
            let step = number(digit, exponent);
            if step * 5000.0 <= span_s {
                let rate = number(10.0 / digit, -exponent - 1);
                let horizon = number((span_s / step).ceil() * digit, exponent);
                return Ok([step, rate, horizon].map(|v| v.to_string()));
            }
        }
    }
    Err(fail(
        "cli-study-linkage-motion",
        "the crank passes the positions too quickly to follow; lower :crank-speed",
    ))
}

/// Two significant digits, upwards.
fn rounded_up(value: f64) -> f64 {
    let mut exponent = -30;
    while exponent < 30 {
        let unit: f64 = format!("1e{exponent}").parse().expect("a number");
        if value <= 99.0 * unit {
            return format!("{}e{exponent}", (value / unit).ceil())
                .parse()
                .expect("a number");
        }
        exponent += 1;
    }
    value
}

/// Density of the card named below, used only to choose how stiff the coupler
/// must be and how long the run takes.
const CARD_DENSITY_KG_M3: f64 = 7800.0;

/// The linkage as a file for `frankensim run`: a heavy crank, launched at the
/// asked speed at the first position, carries the coupler past the last one.
fn render_assembly(
    file: &LinkageFile,
    number: usize,
    linkage: &SynthesizedLinkage,
) -> Result<String> {
    let bar = linkage.bar;
    let first = linkage.crank_rad[0];
    let turn = linkage.crank_rad[linkage.crank_rad.len() - 1] - first;
    let speed = file.crank_speed_rad_s.copysign(turn);

    // The crank is a square plate and the rocker a bar, each on its pivot. The
    // plate is so much heavier that the speed stays nearly the same.
    let plate = 2.0 * bar.l2_crank.max(bar.l4_rocker);
    let (plate_t, rod_t) = (0.1 * plate, 0.1 * bar.l4_rocker);
    let crank_inertia = CARD_DENSITY_KG_M3 * plate * plate * plate_t * plate * plate / 6.0;
    let rocker_inertia = CARD_DENSITY_KG_M3
        * bar.l4_rocker
        * rod_t
        * rod_t
        * (bar.l4_rocker * bar.l4_rocker + rod_t * rod_t)
        / 12.0;

    // No force does work on it, so the two spins share one energy, and that
    // gives the time from the first position to the last.
    let launch = turn_ratio(linkage, first)?;
    let energy = crank_inertia + rocker_inertia * launch * launch;
    let mut span_s = 0.0;
    let mut quickest: f64 = launch.abs();
    let mut last_slowness = 1.0;
    const PIECES: u32 = 2000;
    for i in 1..=PIECES {
        let ratio = turn_ratio(linkage, first + turn * f64::from(i) / f64::from(PIECES))?;
        quickest = quickest.max(ratio.abs());
        let slowness = det::sqrt((crank_inertia + rocker_inertia * ratio * ratio) / energy);
        span_s += 0.5 * (last_slowness + slowness) * (turn / speed) / f64::from(PIECES);
        last_slowness = slowness;
    }
    let [step, rate, horizon] = time_steps(1.005 * span_s)?;

    // A spring joins the rocker to the linkage. It is chosen so stiff that the
    // forces of this motion bend it by less than about 1e-8 rad.
    let stiffness = rounded_up(1.0e8 * rocker_inertia * speed * speed * quickest.max(1.0));
    let branch = match linkage.branch {
        BranchSign::Plus => 1,
        BranchSign::Minus => -1,
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "; Four-bar linkage {number} from the study {}, written by `frankensim study`.",
        quoted(&file.name)
    );
    let _ = writeln!(
        out,
        "; Its coupler carries the body through these positions. The crank has then turned by"
    );
    let _ = writeln!(out, "; the angle in the last column since the start.");
    for (p, crank) in file.positions.iter().zip(&linkage.crank_rad) {
        let _ = writeln!(
            out,
            ";   x = {} m, y = {} m, angle = {} rad: {} rad",
            p.x_m,
            p.y_m,
            p.angle_rad,
            crank - first
        );
    }
    let _ = writeln!(
        out,
        "; Pivots on the body, in its own frame: crank end ({}, {}) m, rocker end ({}, {}) m.",
        linkage.driver.moving_m[0],
        linkage.driver.moving_m[1],
        linkage.follower.moving_m[0],
        linkage.follower.moving_m[1]
    );
    let _ = writeln!(
        out,
        "; Fixed pivots on the ground: crank ({}, {}) m, rocker ({}, {}) m.",
        linkage.driver.fixed_m[0],
        linkage.driver.fixed_m[1],
        linkage.follower.fixed_m[0],
        linkage.follower.fixed_m[1]
    );
    let _ = writeln!(
        out,
        "; The crank angle in the file counts from the line between them, which lies at {} rad.",
        linkage.ground_rad
    );
    let _ = writeln!(
        out,
        "; The two bodies are stand-ins: a heavy plate that keeps the crank turning and a slender\n; bar for the rocker. The coupler has no mass here. Put in your own parts, loads and drag."
    );
    let _ = writeln!(
        out,
        "; To run it, from the root of the source tree:\n; frankensim run <this file> --materials {STEEL_PACK} --interfaces {PINION_PACK}"
    );
    let _ = writeln!(out, "(assembly \"linkage_{number}\"");
    let _ = writeln!(out, "  (version 1) (units \"SI\") (seed 0x{:x})", file.seed);
    let _ = writeln!(
        out,
        "  (versions (constellation \"2026-07\") (workspace \"gallery-v1\"))"
    );
    let _ = writeln!(out, "  (budget (wall 60s) (mem 64MiB))");
    let _ = writeln!(
        out,
        "  (capability :cores 1cores :mem 64MiB :wall 60s :ops (assembly.*))"
    );
    let _ = writeln!(out, "  (reference-state assembled)");
    let _ = writeln!(
        out,
        "  (environment :ambient-temp 293.15K :ambient-pressure 101325Pa)"
    );
    let _ = writeln!(
        out,
        "  (time-plan :horizon {horizon}s :dt {step}s :sample-rate {rate}Hz)"
    );
    for (name, size, at, spin) in [
        (
            "crank",
            [plate, plate, plate_t],
            linkage.driver.fixed_m,
            speed,
        ),
        (
            "rocker",
            [bar.l4_rocker, rod_t, rod_t],
            linkage.follower.fixed_m,
            launch * speed,
        ),
    ] {
        let _ = writeln!(out, "  (part \"{name}\" :kind rigid-body");
        let _ = writeln!(
            out,
            "    :geometry (box {}m {}m {}m)",
            size[0], size[1], size[2]
        );
        let _ = writeln!(
            out,
            "    :material \"steel-music-wire-ligo-p1400229\" :query-temp 293.15K"
        );
        let _ = writeln!(out, "    :physics (mechanics) :fidelity lumped");
        let _ = writeln!(
            out,
            "    :initial (:position ({}m {}m 0m) :orientation (1 0 0 0)",
            at[0], at[1]
        );
        let _ = writeln!(out, "              :linear-velocity (0m/s 0m/s 0m/s)");
        let _ = writeln!(
            out,
            "              :angular-velocity (0rad/s 0rad/s {spin}rad/s)))"
        );
    }
    for name in ["crank", "rocker"] {
        let _ = writeln!(
            out,
            "  (joint \"{name}_pivot\" :kind revolute :parent root :child \"{name}\" :axis (0 0 1))"
        );
    }
    let _ = writeln!(
        out,
        "  (interface \"four_bar\" :kind mechanical-contact :a \"crank\" :b \"rocker\""
    );
    let _ = writeln!(out, "    :card \"steel pinion\"");
    let _ = writeln!(
        out,
        "    :accept-substitute \"the linkage takes its lengths and stiffness from this file and reads nothing from the card\""
    );
    let _ = writeln!(out, "    :family \"planar-four-bar\"");
    let _ = writeln!(
        out,
        "    :query-at (l1_ground {}m l2_crank {}m l3_coupler {}m l4_rocker {}m",
        bar.l1_ground, bar.l2_crank, bar.l3_coupler, bar.l4_rocker
    );
    let _ = writeln!(
        out,
        "               initial_crank_angle {first} branch_sign {branch} min_transmission_sin 0.001"
    );
    let _ = writeln!(out, "               coupler_stiffness {stiffness}N*m/rad))");
    for part in ["crank", "rocker"] {
        let _ = writeln!(
            out,
            "  (probe \"{part}_angle\" :kind field-quantity :target \"{part}\"\n    :quantity \"angle\" :dims (0 0 0 0 0 0) :sample-rate {rate}Hz)"
        );
    }
    let (stat, relation) = if turn > 0.0 {
        ("max", "at-least")
    } else {
        ("min", "at-most")
    };
    let _ = writeln!(
        out,
        "  (requirement \"reaches_the_last_position\" :probe \"crank_angle\" :stat {stat} :relation {relation} :limit {turn})"
    );
    let _ = writeln!(out, ")");
    Ok(out)
}

// ---------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------

fn list_json<T>(items: &[T], one: impl Fn(&T) -> String) -> String {
    let all: Vec<String> = items.iter().map(one).collect();
    format!("[{}]", all.join(","))
}

fn pivots_json(p: &PivotPair) -> String {
    format!(
        "{{\"fixed_m\":[{:?},{:?}],\"moving_m\":[{:?},{:?}],\"length_m\":{:?},\"proven_within_m\":{}}}",
        p.fixed_m[0],
        p.fixed_m[1],
        p.moving_m[0],
        p.moving_m[1],
        p.length_m,
        p.proven_within_m
            .map_or("null".to_owned(), |r| format!("{r:?}")),
    )
}

fn linkage_json(l: &SynthesizedLinkage) -> String {
    format!(
        "{{\"links_m\":{{\"ground\":{:?},\"crank\":{:?},\"coupler\":{:?},\"rocker\":{:?}}},\"crank_pivots\":{},\"rocker_pivots\":{},\"branch_sign\":{},\"ground_line_rad\":{:?},\"crank_rad\":{},\"min_transmission_rad\":{:?},\"size_m\":{:?},\"position_error_m\":{:?},\"angle_error_rad\":{:?}}}",
        l.bar.l1_ground,
        l.bar.l2_crank,
        l.bar.l3_coupler,
        l.bar.l4_rocker,
        pivots_json(&l.driver),
        pivots_json(&l.follower),
        match l.branch {
            BranchSign::Plus => 1,
            BranchSign::Minus => -1,
        },
        l.ground_rad,
        list_json(&l.crank_rad, |v| format!("{v:?}")),
        l.min_transmission_rad,
        l.size_m,
        l.position_error_m,
        l.angle_error_rad,
    )
}

fn report_json(file: &LinkageFile, found: &LinkageSynthesis) -> String {
    let positions = list_json(&file.positions, |p| {
        format!(
            "{{\"x_m\":{:?},\"y_m\":{:?},\"angle_rad\":{:?}}}",
            p.x_m, p.y_m, p.angle_rad
        )
    });
    let discarded = list_json(&found.discarded, |d| {
        format!(
            "{{\"crank_pivots\":{},\"rocker_pivots\":{},\"because\":{}}}",
            pivots_json(&d.driver),
            pivots_json(&d.follower),
            quoted(&d.why.to_string())
        )
    });
    let spacing = match found.verdict {
        LinkageVerdict::NoneFound { spacing_m, .. } => format!("{spacing_m:?}"),
        _ => "null".to_owned(),
    };
    let n = found.discards;
    format!(
        "{{\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"name\":{},\"status\":\"completed\",\"verdict\":{:?},\"summary\":{},\"positions\":{positions},\"linkages\":{},\"pivot_pairs\":{},\"sliders\":{},\"discarded_counts\":{{\"length\":{},\"apart\":{},\"order\":{},\"jams\":{}}},\"discarded\":{discarded},\"sample_spacing_m\":{spacing},\"no_claim\":{}}}",
        file.id.to_hex(),
        quoted(&file.name),
        verdict_name(found.verdict),
        quoted(&sentence(found)),
        list_json(&found.linkages, linkage_json),
        list_json(&found.pivots, pivots_json),
        found.sliders,
        n.length,
        n.apart,
        n.order,
        n.jams,
        quoted(NO_CLAIM),
    )
}

/// The linkage at every position, with the paths of its two moving pivots and
/// of the body's origin.
fn drawing(file: &LinkageFile, linkage: &SynthesizedLinkage) -> Result<String> {
    const WIDTH: f64 = 640.0;
    const EDGE: f64 = 28.0;
    let place = |crank: f64| -> Result<[[f64; 2]; 3]> {
        let body = linkage
            .body_at(crank)
            .map_err(|e| fail("cli-study-linkage-drawing", e.to_string()))?;
        let (s, c) = det::sin_cos(body.angle_rad);
        let on = |k: [f64; 2]| {
            [
                body.x_m + c * k[0] - s * k[1],
                body.y_m + s * k[0] + c * k[1],
            ]
        };
        Ok([
            on(linkage.driver.moving_m),
            on(linkage.follower.moving_m),
            [body.x_m, body.y_m],
        ])
    };
    let first = linkage.crank_rad[0];
    let turn = linkage.crank_rad[linkage.crank_rad.len() - 1] - first;
    let path = (0..=120_u32)
        .map(|i| place(first + turn * f64::from(i) / 120.0))
        .collect::<Result<Vec<_>>>()?;
    let ground = [linkage.driver.fixed_m, linkage.follower.fixed_m];
    let (mut lo, mut hi) = (ground[0], ground[0]);
    for p in path.iter().flatten().chain(&ground) {
        for i in 0..2 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
    }
    let scale = (WIDTH - 2.0 * EDGE) / (hi[0] - lo[0]).max(0.6 * (hi[1] - lo[1])).max(1.0e-12);
    let height = (hi[1] - lo[1]) * scale + 2.0 * EDGE;
    let at = |p: [f64; 2]| {
        format!(
            "{:.2},{:.2}",
            EDGE + (p[0] - lo[0]) * scale,
            height - EDGE - (p[1] - lo[1]) * scale
        )
    };
    let split = |p: [f64; 2]| at(p).replace(',', "\" cy=\"");

    let mut out = format!(
        "<svg viewBox=\"0 0 {WIDTH} {height:.2}\" width=\"{WIDTH}\" role=\"img\" aria-label=\"The linkage at each of the {} positions\" xmlns=\"http://www.w3.org/2000/svg\">",
        file.positions.len()
    );
    for (i, dash) in [(0, "4 4"), (1, "4 4"), (2, "none")] {
        let points: Vec<String> = path.iter().map(|p| at(p[i])).collect();
        let _ = write!(
            out,
            "<polyline points=\"{}\" fill=\"none\" stroke=\"#8a8a86\" stroke-width=\"1\" stroke-dasharray=\"{dash}\"/>",
            points.join(" ")
        );
    }
    for (i, &crank) in linkage.crank_rad.iter().enumerate() {
        let [a, b, origin] = place(crank)?;
        let _ = write!(
            out,
            "<polyline points=\"{} {} {} {}\" fill=\"none\" stroke=\"#33332f\" stroke-width=\"2\"/><polygon points=\"{} {} {}\" fill=\"#2a78d6\" fill-opacity=\"0.18\" stroke=\"#2a78d6\" stroke-width=\"2\"/>",
            at(ground[0]),
            at(a),
            at(b),
            at(ground[1]),
            at(a),
            at(b),
            at(origin),
        );
        let [x, y] = [
            EDGE + (origin[0] - lo[0]) * scale + 6.0,
            height - EDGE - (origin[1] - lo[1]) * scale - 6.0,
        ];
        let _ = write!(
            out,
            "<circle cx=\"{}\" r=\"3\" fill=\"#33332f\"/><text x=\"{x:.2}\" y=\"{y:.2}\" font-size=\"13\" fill=\"#0b0b0b\">{}</text>",
            split(origin),
            i + 1
        );
    }
    for p in ground {
        let _ = write!(
            out,
            "<circle cx=\"{}\" r=\"5\" fill=\"#ffffff\" stroke=\"#33332f\" stroke-width=\"2\"/>",
            split(p)
        );
    }
    out.push_str("</svg>");
    Ok(out)
}

fn report_html(file: &LinkageFile, found: &LinkageSynthesis) -> Result<String> {
    let name = html_escape(&file.name);
    let mut out = format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width\"><title>Linkage study: {name}</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#0b0b0b;background:#fff}}table{{border-collapse:collapse}}td,th{{padding:.25rem .75rem;border-bottom:1px solid #d8d8d3;text-align:right}}svg{{max-width:100%;height:auto}}</style><body><h1>{name}</h1><p><strong>{}</strong></p>",
        html_escape(&sentence(found))
    );
    for (i, l) in found.linkages.iter().enumerate() {
        let _ = write!(
            out,
            "<h2>Linkage {}</h2>{}<table><tr><th>Position</th><th>x (m)</th><th>y (m)</th><th>angle (deg)</th><th>crank turned (deg)</th></tr>",
            i + 1,
            drawing(file, l)?
        );
        for (n, (p, crank)) in file.positions.iter().zip(&l.crank_rad).enumerate() {
            let _ = write!(
                out,
                "<tr><td>{}</td><td>{:.6}</td><td>{:.6}</td><td>{:.4}</td><td>{:.4}</td></tr>",
                n + 1,
                p.x_m,
                p.y_m,
                p.angle_rad.to_degrees(),
                (crank - l.crank_rad[0]).to_degrees()
            );
        }
        let _ = write!(
            out,
            "</table><p>Links: ground {:.6} m, crank {:.6} m, coupler {:.6} m, rocker {:.6} m, together {:.6} m. Smallest transmission angle {:.2} deg.</p><p>Fixed pivots: crank ({:.6}, {:.6}) m, rocker ({:.6}, {:.6}) m. Pivots on the body, in its own frame: crank ({:.6}, {:.6}) m, rocker ({:.6}, {:.6}) m.</p>",
            l.bar.l1_ground,
            l.bar.l2_crank,
            l.bar.l3_coupler,
            l.bar.l4_rocker,
            l.size_m,
            l.min_transmission_rad.to_degrees(),
            l.driver.fixed_m[0],
            l.driver.fixed_m[1],
            l.follower.fixed_m[0],
            l.follower.fixed_m[1],
            l.driver.moving_m[0],
            l.driver.moving_m[1],
            l.follower.moving_m[0],
            l.follower.moving_m[1],
        );
    }
    if !found.pivots.is_empty() {
        out.push_str("<h2>Every pivot pair for these positions</h2><table><tr><th>fixed x (m)</th><th>fixed y (m)</th><th>on the body x (m)</th><th>on the body y (m)</th><th>link (m)</th><th>proven within (m)</th></tr>");
        for p in &found.pivots {
            let _ = write!(
                out,
                "<tr><td>{:.6}</td><td>{:.6}</td><td>{:.6}</td><td>{:.6}</td><td>{:.6}</td><td>{}</td></tr>",
                p.fixed_m[0],
                p.fixed_m[1],
                p.moving_m[0],
                p.moving_m[1],
                p.length_m,
                p.proven_within_m
                    .map_or("not proven".to_owned(), |r| format!("{r:.1e}")),
            );
        }
        out.push_str("</table>");
    }
    if found.sliders > 0 {
        let _ = write!(
            out,
            "<p>Further pairs that need a slider, or lie far outside the limits: {}.</p>",
            found.sliders
        );
    }
    let n = found.discards;
    if n.length + n.apart + n.order + n.jams > 0 {
        let _ = write!(
            out,
            "<h2>Discarded</h2><p>{} with a link outside the limits, {} that would have to be taken apart, {} that meet the positions in another order, {} that jam.</p>",
            n.length, n.apart, n.order, n.jams
        );
        if !found.discarded.is_empty() {
            out.push_str("<ul>");
            for d in &found.discarded {
                let _ = write!(
                    out,
                    "<li>Crank from ({:.4}, {:.4}) m and rocker from ({:.4}, {:.4}) m: {}.</li>",
                    d.driver.fixed_m[0],
                    d.driver.fixed_m[1],
                    d.follower.fixed_m[0],
                    d.follower.fixed_m[1],
                    html_escape(&d.why.to_string())
                );
            }
            out.push_str("</ul>");
        }
    }
    let _ = write!(
        out,
        "<h2>What this does not say</h2><p>{}</p></body></html>",
        html_escape(NO_CLAIM)
    );
    Ok(out)
}

// ---------------------------------------------------------------------------
// The ledger
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Outcome {
    pointer: String,
    receipt: String,
}

fn persist(
    file: &LinkageFile,
    found: &LinkageSynthesis,
    ledger: &Ledger,
    wall_s: f64,
) -> Result<Outcome> {
    let package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex(),
    ));
    if !fs_checker::check(&package).passed() {
        return Err(fail(
            "cli-study-linkage-package",
            "the checker refused the evidence package",
        ));
    }
    let mut artifacts = vec![
        (
            "report_json".to_owned(),
            "study-report-json",
            report_json(file, found),
        ),
        (
            "report_html".to_owned(),
            "study-report-html",
            report_html(file, found)?,
        ),
        (
            "package".to_owned(),
            "study-package",
            package
                .to_json()
                .map_err(|e| fail("cli-study-linkage-package", e.to_string()))?,
        ),
    ];
    for (i, linkage) in found.linkages.iter().enumerate() {
        artifacts.push((
            assembly_key(i),
            ASSEMBLY_KIND,
            render_assembly(file, i + 1, linkage)?,
        ));
    }

    let mut refs = String::new();
    for (key, _, text) in &artifacts {
        let _ = write!(
            refs,
            ",{key:?}:\"{}\"",
            hash_bytes(text.as_bytes()).to_hex()
        );
    }
    let receipt = format!(
        "{{\"schema\":{STUDY_RUN_RECEIPT_SCHEMA:?},\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"status\":\"completed\",\"source\":\"{}\",\"verdict\":{:?},\"linkages\":{},\"summary\":{}{refs}}}",
        file.id.to_hex(),
        hash_bytes(file.canonical.as_bytes()).to_hex(),
        verdict_name(found.verdict),
        found.linkages.len(),
        quoted(&sentence(found)),
    );
    let receipt_hash = hash_bytes(receipt.as_bytes());
    let pointer = format!("study-{}", receipt_hash.to_hex());
    if ledger.artifact_output_seal(&receipt_hash)?.is_some() {
        return Ok(Outcome { pointer, receipt });
    }

    let versions = format!(
        "{{\"driver\":{DRIVER:?},\"crate\":{:?},\"constellation_lock\":\"{}\"}}",
        env!("CARGO_PKG_VERSION"),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
    );
    let budget = format!(
        "{{\"wall_s\":{},\"memory_bytes\":{}}}",
        file.wall_s, file.memory_bytes
    );
    let ir = format!(
        "{{\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"units\":\"SI\",\"objective\":{:?}}}",
        file.id.to_hex(),
        match file.goal {
            LinkageGoal::Smallest => "size",
            LinkageGoal::BestTransmission => "transmission-angle",
        }
    );
    let capability = format!("{{\"ops\":[{CAPABILITY:?}]}}");
    let seed = file.seed.to_le_bytes();

    ledger.begin()?;
    let written = (|| -> Result<()> {
        let op = ledger.begin_op(
            Some(file.id.as_bytes()),
            &ir,
            &FiveExplicits {
                seed: &seed,
                versions: &versions,
                budget: &budget,
                capability: &capability,
            },
            STUDY_OP_START_T,
        )?;
        let source = ledger.put_artifact("study-source", file.canonical.as_bytes(), None)?;
        ledger.link(op, &source.hash, EdgeRole::In)?;
        for (_, kind, text) in &artifacts {
            let put = ledger.put_artifact(kind, text.as_bytes(), None)?;
            ledger.link(op, &put.hash, EdgeRole::Out)?;
        }
        let put = ledger.put_artifact(RECEIPT_KIND, receipt.as_bytes(), None)?;
        ledger.link(op, &put.hash, EdgeRole::Out)?;
        ledger.seal_artifact_output(&put.hash, op)?;
        record_study_wall_s(ledger, op, wall_s)?;
        ledger.finish_op(op, OpOutcome::Ok, None, STUDY_OP_END_T)?;
        Ok(())
    })();
    let written = written.and_then(|()| ledger.commit().map_err(Failure::from));
    if let Err(error) = written {
        let _ = ledger.rollback();
        return Err(error);
    }
    Ok(Outcome { pointer, receipt })
}

fn assembly_key(index: usize) -> String {
    format!("linkage_{}", index + 1)
}

struct Loaded {
    hash: ContentHash,
    value: JsonValue,
    bytes: String,
}

fn load(ledger: &Ledger, pointer: &str) -> Result<Loaded> {
    let missing = || {
        fail(
            "cli-study-linkage-missing",
            format!("the ledger holds no linkage study `{pointer}`"),
        )
    };
    let hash = pointer
        .strip_prefix("study-")
        .and_then(ContentHash::from_hex)
        .ok_or_else(missing)?;
    if ledger
        .artifact_info(&hash)?
        .is_none_or(|info| info.kind != RECEIPT_KIND)
    {
        return Err(missing());
    }
    let bytes = ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .and_then(|raw| String::from_utf8(raw).ok())
        .ok_or_else(missing)?;
    let value = JsonValue::parse(&bytes).map_err(|_| missing())?;
    if value.str_field("schema") != Some(STUDY_RUN_RECEIPT_SCHEMA)
        || value.str_field("driver") != Some(DRIVER)
    {
        return Err(missing());
    }
    Ok(Loaded { hash, value, bytes })
}

fn linked(ledger: &Ledger, value: &JsonValue, key: &str, kind: &str) -> Result<Vec<u8>> {
    let lost = || {
        fail(
            "cli-study-linkage-artifact",
            format!("the ledger has lost the study's {key}"),
        )
    };
    let hash = value
        .str_field(key)
        .and_then(ContentHash::from_hex)
        .ok_or_else(lost)?;
    if ledger
        .artifact_info(&hash)?
        .is_none_or(|info| info.kind != kind)
    {
        return Err(lost());
    }
    ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(lost)
}

fn render(command: &'static str, out: &Outcome, mode: OutputMode) -> CommandOutput {
    let value = JsonValue::parse(&out.receipt).expect("the receipt written or read above");
    let verdict = value.str_field("verdict").unwrap_or_default();
    let summary = value.str_field("summary").unwrap_or_default();
    let stdout = match mode {
        OutputMode::Json => format!(
            "{{\"command\":{command:?},\"status\":\"completed\",\"run_id\":{:?},\"run\":{:?},\"verdict\":{verdict:?},\"summary\":{},\"receipt\":{}}}\n",
            out.pointer,
            out.pointer,
            quoted(summary),
            out.receipt
        ),
        OutputMode::Text => {
            let next = if verdict == "found" {
                format!(
                    "next=frankensim report {} <ledger> writes the page and one .fsim file for each linkage\n",
                    out.pointer
                )
            } else {
                String::new()
            };
            format!(
                "command={command}\nstatus=completed\nrun={}\nverdict={verdict}\n{summary}\n{next}",
                out.pointer
            )
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

fn open(path: &Path) -> Result<Ledger> {
    let text = path
        .to_str()
        .ok_or_else(|| fail("cli-study-linkage-ledger", "the ledger's path is not UTF-8"))?;
    Ok(Ledger::open(text)?)
}

/// The linkage solver takes milliseconds, so there is nothing to spread over
/// several sittings and no smaller budget to give it.
fn no_override(text: Option<&str>) -> Result<()> {
    match text {
        None => Ok(()),
        Some(_) => Err(input(
            "a linkage study runs in one go; change (budgets :wall-time ...) in the file instead of passing a budget",
        )),
    }
}

fn solve(file: &LinkageFile) -> Result<LinkageSynthesis> {
    let started = Instant::now();
    synthesize_four_bar(&file.positions, &file.limits, file.goal, &mut || {
        started.elapsed().as_secs_f64() > file.wall_s
    })
    .map_err(|error| match error {
        KinematicsError::Cancelled => Failure {
            code: "cli-study-linkage-budget",
            message: format!("the search did not finish within {} s", file.wall_s),
            exit: exit::BUDGET,
        },
        other => input(other.to_string()),
    })
}

fn start(file: &LinkageFile, ledger_path: &Path) -> Result<Outcome> {
    let ledger = open(ledger_path)?;
    // The same study, already completed in this ledger.
    for hash in retained_study_receipts(&ledger, file.id, RECEIPT_KIND)? {
        let pointer = format!("study-{}", hash.to_hex());
        if let Ok(loaded) = load(&ledger, &pointer)
            && resolve_study_wall_s(&ledger, &loaded.hash, &loaded.value).is_ok()
        {
            return Ok(Outcome {
                pointer,
                receipt: loaded.bytes,
            });
        }
    }
    let started = Instant::now();
    let found = solve(file)?;
    persist(file, &found, &ledger, started.elapsed().as_secs_f64())
}

/// A linkage study admitted by `study.run`.
pub(super) struct PreparedStudy(LinkageFile);

impl PreparedStudy {
    pub(super) fn parse(source: &str) -> std::result::Result<Self, String> {
        parse(source)
            .map(Self)
            .map_err(|e| format!("{}: {}", e.code, e.message))
    }

    pub(super) fn source(&self) -> &str {
        &self.0.canonical
    }

    pub(super) fn seed(&self) -> u64 {
        self.0.seed
    }

    pub(super) fn budget_limits(&self) -> (f64, u64) {
        (self.0.wall_s, self.0.memory_bytes)
    }

    pub(super) fn check_budget(&self, text: Option<&str>) -> std::result::Result<(), String> {
        no_override(text).map_err(|e| format!("{}: {}", e.code, e.message))
    }

    pub(super) fn run(
        &self,
        ledger_path: &Path,
        override_text: Option<&str>,
        mode: OutputMode,
    ) -> CommandOutput {
        match no_override(override_text).and_then(|()| start(&self.0, ledger_path)) {
            Ok(out) => render("study", &out, mode),
            Err(error) => failure_output("study", mode, error),
        }
    }
}

pub(super) fn looks_like(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "fsim")
        && super::read_input_snapshot(path, MAX_PROJECT_BYTES)
            .is_ok_and(|bytes| std::str::from_utf8(&bytes).is_ok_and(looks_like_source))
}

pub(super) fn looks_like_source(source: &str) -> bool {
    fs_ir::sexpr::parse(source).is_ok_and(|root| {
        root.head() == Some("fsim-study")
            && only(&root, "physics").is_ok_and(|items| {
                items.windows(2).any(|pair| {
                    matches!(&pair[0].kind, NodeKind::Keyword(k) if k == "type")
                        && matches!(&pair[1].kind, NodeKind::Symbol(n) | NodeKind::Str(n) if n == "four-bar-linkage")
                })
            })
    })
}

pub(super) fn owns_run(pointer: &str, ledger_path: &Path) -> bool {
    open(ledger_path).is_ok_and(|ledger| load(&ledger, pointer).is_ok())
}

pub(super) fn study_path(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let prepared = super::read_input_snapshot(path, MAX_PROJECT_BYTES)
        .map_err(|e| fail("cli-study-linkage-read", e))
        .and_then(|bytes| {
            let text = std::str::from_utf8(&bytes)
                .map_err(|e| fail("cli-study-linkage-read", e.to_string()))?;
            Ok(PreparedStudy(parse(text)?))
        });
    match prepared {
        Ok(study) => study.run(ledger_path, override_text, mode),
        Err(error) => failure_output("study", mode, error),
    }
}

pub(super) fn resume_path(
    pointer: &str,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let result = no_override(override_text).and_then(|()| {
        let loaded = load(&open(ledger_path)?, pointer)?;
        Ok(Outcome {
            pointer: pointer.to_owned(),
            receipt: loaded.bytes,
        })
    });
    match result {
        Ok(out) => render("resume", &out, mode),
        Err(error) => failure_output("resume", mode, error),
    }
}

/// Writes the study's files next to the ledger: the package, or the two reports
/// and one assembly for each linkage.
pub(super) fn export(
    command: &'static str,
    pointer: &str,
    path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<Vec<(String, String)>> {
        let path = path.filter(|v| v.is_file()).ok_or_else(|| {
            fail(
                "cli-study-linkage-ledger",
                "name the ledger that holds the study",
            )
        })?;
        let ledger = open(path)?;
        let study = load(&ledger, pointer)?.value;
        let mut wanted = if command == "package" {
            vec![("package".to_owned(), "study-package", "fspkg".to_owned())]
        } else {
            vec![
                (
                    "report_html".to_owned(),
                    "study-report-html",
                    "html".to_owned(),
                ),
                (
                    "report_json".to_owned(),
                    "study-report-json",
                    "json".to_owned(),
                ),
            ]
        };
        if command != "package" {
            for i in 0.. {
                let key = assembly_key(i);
                if study.str_field(&key).is_none() {
                    break;
                }
                wanted.push((key.clone(), ASSEMBLY_KIND, format!("{key}.fsim")));
            }
        }
        let folder = path.parent().unwrap_or_else(|| Path::new("."));
        let mut written = Vec::new();
        for (key, kind, ending) in wanted {
            let bytes = linked(&ledger, &study, &key, kind)?;
            if key == "package" {
                let intact = std::str::from_utf8(&bytes)
                    .ok()
                    .and_then(|text| EvidencePackage::from_json(text).ok())
                    .is_some_and(|package| fs_checker::check(&package).passed());
                if !intact {
                    return Err(fail(
                        "cli-study-linkage-package",
                        "the retained package does not pass the checker",
                    ));
                }
            }
            let target = folder.join(format!("{pointer}.{ending}"));
            crate::report::write_retained(&target, &bytes)
                .map_err(|e| fail("cli-study-linkage-export", e))?;
            written.push((key, target.to_string_lossy().into_owned()));
        }
        Ok(written)
    })();
    match result {
        Ok(written) => {
            let mut stdout = match mode {
                OutputMode::Json => {
                    format!("{{\"command\":{command:?},\"status\":\"ok\",\"run\":{pointer:?}")
                }
                OutputMode::Text => format!("command={command}\nstatus=ok\nrun={pointer}\n"),
            };
            for (key, target) in &written {
                let _ = match mode {
                    OutputMode::Json => write!(stdout, ",{key:?}:{}", quoted(target)),
                    OutputMode::Text => {
                        writeln!(stdout, "{key}={}", crate::escape_text(target))
                    }
                };
            }
            if matches!(mode, OutputMode::Json) {
                stdout.push_str("}\n");
            }
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
        Err(error) => failure_output(command, mode, error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIPPED: &str = include_str!("../../../examples/studies/lift_and_turn_linkage.fsim");

    #[test]
    fn the_shipped_file_is_read_with_its_units() {
        assert!(looks_like_source(SHIPPED));
        let file = parse(SHIPPED).expect("the shipped study");
        assert_eq!(file.name, "lift-and-turn");
        assert_eq!(file.positions.len(), 4);
        assert_eq!(file.positions[0].x_m.to_bits(), 0.0_f64.to_bits());
        assert!((file.positions[3].angle_rad - 80.0_f64.to_radians()).abs() < 1.0e-15);
        assert_eq!(file.memory_bytes, 64 * 1024 * 1024);
        assert_eq!(file.goal, LinkageGoal::Smallest);
    }

    /// Nothing in the file is skipped over: a misspelt or doubled keyword, a
    /// length without its unit and an unknown clause are all refused by name.
    #[test]
    fn a_mistake_in_the_file_is_named() {
        for (from, to, named) in [
            (":links", ":link", "does not know :link"),
            (
                ":crank-speed 1rad/s",
                ":crank-speed 1rad/s :crank-speed 2rad/s",
                "twice",
            ),
            (":crank-speed 1rad/s", ":crank-speed 1", "with its unit"),
            (
                ":crank-speed 1rad/s",
                ":crank-speed -1rad/s",
                "must be positive",
            ),
            (
                "\n  (objective ",
                "\n  (colour :type red) (objective ",
                "takes only the clauses",
            ),
            (":sense minimize", ":sense maximize", "the objective is"),
            (
                "\"synthesis.four-bar-linkage\"",
                "\"synthesis.other\"",
                "must allow",
            ),
        ] {
            let text = SHIPPED.replacen(from, to, 1);
            assert_ne!(text, SHIPPED, "`{from}` is not in the shipped file");
            let error = parse(&text).expect_err(to);
            assert!(error.message.contains(named), "{to}: {}", error.message);
        }
    }

    #[test]
    fn steps_are_round_and_cover_the_motion() {
        for span in [1.4, 0.013, 250.0, 1000.0] {
            let [step, rate, horizon] = time_steps(span)
                .expect("steps")
                .map(|v| v.parse::<f64>().expect("a number"));
            assert!((step * rate - 1.0).abs() < 1.0e-12, "{step} s, {rate} Hz");
            let steps = horizon / step;
            assert!(
                (4999.0..=12501.0).contains(&steps),
                "{steps} steps over {span} s"
            );
            assert!(horizon >= span * (1.0 - 1.0e-12));
        }
        assert!((rounded_up(1234.0) - 1300.0).abs() < 1.0e-9);
        assert!((rounded_up(0.000_561) - 0.000_57).abs() < 1.0e-12);
    }
}
