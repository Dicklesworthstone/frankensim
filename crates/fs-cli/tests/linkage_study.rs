//! A linkage from target positions, all the way: the study finds it, `run` turns it, and the tray is where it was
//! asked to be.
//!
//! Where the tray is gets worked out here, from the crank's and the rocker's angle as the run reports them. The tray
//! hangs between the ends of those two links. Only the lengths and the pivots come from the study.

use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[allow(dead_code)]
#[path = "../src/json_read.rs"]
mod json;
use json::JsonValue as J;

const STUDY: &str = include_str!("../../../examples/studies/lift_and_turn_linkage.fsim");
/// The positions in that file: metres, metres, degrees.
const TARGETS: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [0.04, 0.08, 25.0],
    [0.09, 0.12, 50.0],
    [0.14, 0.17, 80.0],
];

type Point = [f64; 2];

fn repo(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
        .to_string_lossy()
        .into_owned()
}

fn folder(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let next = NEXT.fetch_add(1, Ordering::Relaxed);
    let folder = std::env::temp_dir().join(format!(
        "frankensim-linkage-study-{}-{name}-{next}",
        std::process::id()
    ));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// Runs a command and reads the last line it printed.
fn command(args: &[&str]) -> J {
    let mut all = vec!["--json"];
    all.extend(args);
    let out = fs_cli::run(all.iter().map(|a| (*a).to_string()));
    assert_eq!(out.exit_code, 0, "{args:?}: {} {}", out.stdout, out.stderr);
    J::parse(out.stdout.lines().last().expect("a result")).expect("JSON")
}

fn text<'a>(value: &'a J, key: &str) -> &'a str {
    value.str_field(key).unwrap_or_else(|| panic!("no {key}"))
}

fn list<'a>(value: &'a J, key: &str) -> &'a [J] {
    match value.get(key) {
        Some(J::Array(items)) => items,
        _ => panic!("no list {key}"),
    }
}

fn numbers(value: &J, key: &str) -> Vec<f64> {
    list(value, key)
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

fn point(linkage: &J, pivots: &str, which: &str) -> Point {
    let p = numbers(linkage.get(pivots).expect("pivots"), which);
    [p[0], p[1]]
}

/// Studies the source and writes its files. Returns the ledger, the report and the list of files.
fn study(folder: &Path, source: &str) -> (String, J, J) {
    let file = folder.join("study.fsim");
    std::fs::write(&file, source).unwrap();
    let ledger = folder.join("study.db").to_string_lossy().into_owned();
    let done = command(&["study", &file.to_string_lossy(), &ledger]);
    let files = command(&["report", text(&done, "run"), &ledger]);
    let report = std::fs::read_to_string(text(&files, "report_json")).unwrap();
    (ledger, J::parse(&report).expect("report"), files)
}

/// Runs an emitted file and returns the crank's and the rocker's angle at every sample.
fn run_linkage(folder: &Path, file: &str, number: usize) -> [Vec<f64>; 2] {
    let ledger = folder.join(format!("run_{number}.db"));
    let ledger = ledger.to_string_lossy();
    // The packs that the file itself says it needs.
    let says = std::fs::read_to_string(file).unwrap();
    let pack = |flag: &str| {
        let (_, after) = says.split_once(flag).expect("the file says how to run it");
        repo(after.split_whitespace().next().unwrap())
    };
    let steel = pack("--materials ");
    let pinion = pack("--interfaces ");
    let done = command(&[
        "run",
        file,
        &ledger,
        "--materials",
        &steel,
        "--interfaces",
        &pinion,
    ]);
    let explained = command(&["explain", text(&done, "run"), &ledger]);
    let probes = list(explained.get("probe_series").expect("series"), "probes");
    ["crank_angle", "rocker_angle"].map(|name| {
        let probe = probes.iter().find(|p| p.str_field("name") == Some(name));
        numbers(probe.expect(name), "values")
    })
}

fn turned(p: Point, angle: f64) -> Point {
    let (s, c) = angle.sin_cos();
    [c * p[0] - s * p[1], s * p[0] + c * p[1]]
}

fn plus(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn direction(p: Point) -> f64 {
    p[1].atan2(p[0])
}

/// The cubic through the four samples around `x`.
fn between(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let near = (0..xs.len())
        .min_by(|&i, &j| (xs[i] - x).abs().total_cmp(&(xs[j] - x).abs()))
        .unwrap();
    let first = near.saturating_sub(1).min(xs.len() - 4);
    (first..first + 4)
        .map(|i| {
            let others = (first..first + 4).filter(|&j| j != i);
            ys[i]
                * others
                    .map(|j| (x - xs[j]) / (xs[i] - xs[j]))
                    .product::<f64>()
        })
        .sum()
}

/// How far the tray is from each target when the crank has turned as the study says, in metres and radians, and how
/// much the distance between the two link ends, which is the coupler, changes over the whole run.
fn misses(
    linkage: &J,
    targets: &[[f64; 3]],
    [crank, rocker]: &[Vec<f64>; 2],
) -> (Vec<[f64; 2]>, f64) {
    let pivots = |which: &str| ["crank_pivots", "rocker_pivots"].map(|p| point(linkage, p, which));
    let (fixed, moving) = (pivots("fixed_m"), pivots("moving_m"));
    let [x, y, angle] = targets[0];
    // The two links as they stand at the first target.
    let arms = [0, 1].map(|i| {
        let pin = plus([x, y], turned(moving[i], angle.to_radians()));
        minus(pin, fixed[i])
    });
    let pins = |crank: f64, rocker: f64| {
        [
            plus(fixed[0], turned(arms[0], crank)),
            plus(fixed[1], turned(arms[1], rocker)),
        ]
    };
    let span = |[a, b]: [Point; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
    let stretch = crank
        .iter()
        .zip(rocker)
        .map(|(&c, &r)| (span(pins(c, r)) - span(moving)).abs())
        .fold(0.0, f64::max);

    let turns = numbers(linkage, "crank_rad");
    let found = targets
        .iter()
        .zip(&turns)
        .map(|([x, y, degrees], turn)| {
            let turn = turn - turns[0];
            let ends = pins(turn, between(crank, rocker, turn));
            let angle = direction(minus(ends[1], ends[0])) - direction(minus(moving[1], moving[0]));
            let origin = minus(ends[0], turned(moving[0], angle));
            let off = (angle - degrees.to_radians() + PI).rem_euclid(TAU) - PI;
            [(origin[0] - x).hypot(origin[1] - y), off.abs()]
        })
        .collect();
    (found, stretch)
}

/// Runs every linkage of the report and checks that each carries the tray through the targets, to a millionth of its
/// shortest link. Returns how many there were.
fn every_linkage_arrives(folder: &Path, report: &J, files: &J, targets: &[[f64; 3]]) -> usize {
    let linkages = list(report, "linkages");
    for (i, linkage) in linkages.iter().enumerate() {
        let number = i + 1;
        let series = run_linkage(folder, text(files, &format!("linkage_{number}")), number);
        let (misses, stretch) = misses(linkage, targets, &series);
        let links = linkage.get("links_m").expect("links");
        let shortest = ["ground", "crank", "coupler", "rocker"]
            .map(|l| links.f64_field(l).expect("a length"))
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        println!(
            "linkage {number}: {} samples, shortest link {shortest:.4} m, coupler length kept to {stretch:.1e} m, misses {misses:?} (m, rad)",
            series[0].len()
        );
        assert!(series[0].len() > 5000);
        assert!(stretch < 1.0e-6 * shortest, "linkage {number}: {stretch}");
        for [metres, radians] in misses {
            assert!(metres < 1.0e-6 * shortest, "linkage {number}: {metres} m");
            assert!(radians < 1.0e-6, "linkage {number}: {radians} rad");
        }
    }
    linkages.len()
}

#[test]
fn the_shipped_study_gives_linkages_that_carry_the_tray_through_every_position() {
    let folder = folder("shipped");
    let (ledger, report, files) = study(&folder, STUDY);
    assert_eq!(text(&report, "verdict"), "found");
    let count = every_linkage_arrives(&folder, &report, &files, &TARGETS);
    assert!(count > 1, "alternatives to choose from");
    let page = std::fs::read_to_string(text(&files, "report_html")).unwrap();
    assert_eq!(page.matches("<svg").count(), count);

    // The same question again, in this ledger and in a new one, is the same run.
    let source = folder.join("study.fsim");
    let source = source.to_string_lossy();
    let elsewhere = folder.join("other.db");
    let again = command(&["study", &source, &ledger]);
    let other = command(&["study", &source, &elsewhere.to_string_lossy()]);
    assert_eq!(text(&again, "run"), text(&other, "run"));
}

/// One target moved by a millimetre gives another linkage. That one passes through the new place and misses the old
/// one by the millimetre.
#[test]
fn a_moved_position_moves_the_linkage() {
    let folder = folder("moved");
    let mut targets = TARGETS;
    targets[1][0] = 0.041;
    let source = STUDY.replace("(0.04m 0.08m)", "(0.041m 0.08m)");
    assert_ne!(source, STUDY);
    let (_, report, files) = study(&folder, &source);
    assert!(every_linkage_arrives(&folder, &report, &files, &targets) > 0);
    let series = run_linkage(&folder, text(&files, "linkage_1"), 99);
    let (old, _) = misses(&list(&report, "linkages")[0], &TARGETS, &series);
    assert!((old[1][0] - 0.001).abs() < 1.0e-6, "{old:?}");
}

/// Five positions that no four-bar can reach. The answer is a proof, and there is no file to run.
#[test]
fn positions_out_of_reach_are_called_impossible() {
    let folder = folder("impossible");
    let from = STUDY.find("    (position :at (0m 0m)").unwrap();
    let to = STUDY.find("  ; Fixed pivots stand").unwrap();
    let source = format!(
        "{}{}{}",
        &STUDY[..from],
        "    (position :at (0m 0m) :angle 0)
    (position :at (0.053m -0.004m) :angle -0.82)
    (position :at (0.011m -0.049m) :angle -0.54)
    (position :at (0.065m -0.125m) :angle -0.56)
    (position :at (-0.045m -0.141m) :angle -1.14))\n",
        &STUDY[to..]
    );
    let (_, report, files) = study(&folder, &source);
    assert_eq!(text(&report, "verdict"), "impossible");
    let summary = text(&report, "summary");
    assert!(summary.contains("only 0 exist"), "{summary}");
    assert!(files.get("linkage_1").is_none());
}
