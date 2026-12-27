//! `--what-would-change` on real solves: the reported limits against a closed form, and a suggestion that is followed.
//!
//! The slab is 1/16 m thick and insulated around its edge. A heat flux `q` enters one face and the other is held at
//! `T0`, so the hottest point is at `T0 + q L / k`, which linear elements reproduce exactly.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[allow(dead_code)]
#[path = "../src/json_read.rs"]
mod json;
use json::JsonValue as J;

const SLAB: &str = include_str!("what_would_change/slab.fsim");
const BLOCK: &str = include_str!("what_would_change/block.fsim");
const FLUX: &str = ":outward-flux -80000.0kg";
/// Room for the temperature of the slab above its held face: 353.15 K less 5 K of margin and 293.15 K.
const ALLOWED_K: f64 = 55.0;
/// `L / k` of the slab [m^2 K/W].
const SLAB_R: f64 = 0.0625 / 167.0;
/// What the declared 0.1 % on the conductivity adds to the temperature rise.
const TOLERANCE: f64 = 0.001 / (1.0 - 0.001);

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
        "frankensim-what-would-change-{}-{name}-{next}",
        std::process::id()
    ));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

fn run(args: &[&str]) -> fs_cli::CommandOutput {
    fs_cli::run(args.iter().map(|arg| (*arg).to_string()))
}

/// Import and solve a project, and return what the command printed as JSON.
fn solve(folder: &Path, name: &str, source: &str, stl: &str, options: &[&str]) -> J {
    let project = folder.join(format!("{name}.fsim"));
    std::fs::write(&project, source).unwrap();
    let project = project.to_string_lossy();
    let ledger = folder.join(format!("{name}.db"));
    let ledger = ledger.to_string_lossy();
    let imported = run(&[
        "import",
        &project,
        stl,
        &ledger,
        "--unit",
        "m",
        "--max-hole-edges",
        "0",
    ]);
    assert_eq!(imported.exit_code, 0, "{}", imported.stderr);
    let pack = repo("data/reference-project/aa6061.fsmcdpk");
    let mut args = vec!["--json", "solve", &project, &ledger, "--materials", &pack];
    args.extend(options);
    let solved = run(&args);
    assert_eq!(solved.exit_code, 0, "{}", solved.stderr);
    J::parse(&solved.stdout).unwrap()
}

fn slab(flux: f64) -> String {
    assert_eq!(SLAB.matches(FLUX).count(), 1);
    SLAB.replace(FLUX, &format!(":outward-flux {flux:?}kg"))
}

fn stl() -> String {
    repo("crates/fs-cli/tests/what_would_change/slab.stl")
}

fn input<'a>(answer: &'a J, name: &str) -> &'a J {
    answer
        .path(&["what_would_change", "inputs"])
        .and_then(J::as_array)
        .and_then(|rows| rows.iter().find(|row| row.str_field("input") == Some(name)))
        .unwrap_or_else(|| panic!("no input {name} in {answer:?}"))
}

/// The limit of one input, after checking the two solves around it: other answers, 1 % of the way apart.
fn limit(row: &J) -> f64 {
    assert_eq!(row.str_field("finding"), Some("limit"), "{row:?}");
    let number = |path: &[&str]| row.path(path).and_then(J::as_f64).unwrap();
    let (declared, limit) = (number(&["declared"]), number(&["limit"]));
    let (same, changed) = (number(&["same", "value"]), number(&["changed", "value"]));
    let way = |value: f64| (value - declared) / (limit - declared);
    assert!(way(same) >= 0.99 - 1e-9 && way(same) <= 1.0, "{row:?}");
    assert!(
        way(changed) <= 1.01 + 1e-9 && way(changed) >= 1.0,
        "{row:?}"
    );
    let word = |at: &str| {
        row.path(&[at, "answer"])
            .and_then(J::as_str)
            .unwrap()
            .to_string()
    };
    assert_ne!(word("same") == "yes", word("changed") == "yes", "{row:?}");
    assert_ne!(
        row.path(&["same", "run"]).and_then(J::as_str),
        row.path(&["changed", "run"]).and_then(J::as_str)
    );
    println!(
        "{} declared {declared} slope {:?} predicted {:?} confirmed {limit} solves {:?}",
        row.str_field("input").unwrap(),
        row.f64_field("room_per_unit"),
        row.f64_field("predicted_limit"),
        row.f64_field("solves")
    );
    limit
}

#[test]
fn a_slab_that_holds_names_its_exact_limits_nearest_first() {
    let folder = folder("holds");
    let answer = solve(
        &folder,
        "slab",
        &slab(-80000.0),
        &stl(),
        &["--what-would-change"],
    );
    let change = answer.get("what_would_change").unwrap();
    assert_eq!(change.str_field("answer"), Some("yes"));
    // No convection law is declared, so its error has no measure: the program says that it has not decided.
    let unmeasured = change
        .get("unmeasured_terms")
        .and_then(J::as_array)
        .unwrap();
    assert_eq!(unmeasured.len(), 1);

    let flux = limit(input(&answer, "heat-flux:heated"));
    let exact = -ALLOWED_K / (SLAB_R * (1.0 + TOLERANCE));
    assert!(
        (flux / exact - 1.0).abs() < 1e-4,
        "{flux} W/m^2, not {exact}"
    );
    let held = limit(input(&answer, "fixed-temperature:cooled"));
    let exact = 293.15 + ALLOWED_K - 80000.0 * SLAB_R * (1.0 + TOLERANCE);
    assert!((held - exact).abs() < 0.01, "{held} K, not {exact}");

    // 25 K of the 60 K to the limit is nearer than 84 % more flux.
    let order: Vec<_> = change
        .get("inputs")
        .and_then(J::as_array)
        .unwrap()
        .iter()
        .map(|row| row.str_field("input").unwrap())
        .collect();
    assert_eq!(order[..2], ["fixed-temperature:cooled", "heat-flux:heated"]);
    // Nothing here meets the air of the room.
    let room = input(&answer, "warmest-ambient");
    assert_eq!(room.str_field("finding"), Some("no-effect"), "{room:?}");
    let zero = change.get("zero_inputs").and_then(J::as_array).unwrap();
    assert_eq!(zero[0].as_str(), Some("power:metal"));
}

#[test]
fn a_slab_that_fails_passes_after_its_own_suggestion() {
    let folder = folder("fails");
    let options = ["--what-would-change", "--free", "heat-flux:heated"];
    let answer = solve(&folder, "hot", &slab(-200_000.0), &stl(), &options);
    let change = answer.get("what_would_change").unwrap();
    assert_eq!(change.str_field("answer"), Some("no"));
    let row = input(&answer, "heat-flux:heated");
    limit(row);
    let suggested = row.path(&["changed", "value"]).and_then(J::as_f64).unwrap();
    assert!(suggested > -200_000.0 && suggested < 0.0);

    // Write the suggested flux into the file and solve that file from the start.
    let answer = solve(&folder, "cooler", &slab(suggested), &stl(), &options);
    assert_eq!(
        answer
            .path(&["what_would_change", "answer"])
            .and_then(J::as_str),
        Some("yes")
    );
}

#[test]
fn a_requirement_out_of_reach_is_called_that() {
    // The held face alone is warmer than the limit allows, whatever the flux.
    let folder = folder("never");
    let source = slab(-80000.0).replace(":limit 353.15K", ":limit 297.0K");
    let options = ["--what-would-change", "--free", "heat-flux:heated"];
    let answer = solve(&folder, "never", &source, &stl(), &options);
    let row = input(&answer, "heat-flux:heated");
    assert_eq!(row.str_field("finding"), Some("holds"), "{row:?}");
    let last = row.path(&["last", "value"]).and_then(J::as_f64).unwrap();
    assert!(
        (last + 8000.0).abs() < 1e-6,
        "a tenth of the flux was tried: {last}"
    );
    assert_eq!(answer.path(&["what_would_change", "pair"]), Some(&J::Null));
}

#[test]
fn what_cannot_be_asked_is_refused_before_the_long_part() {
    let folder = folder("refused");
    let ledger = folder.join("a.db");
    let ledger = ledger.to_string_lossy();
    let assembly = repo("examples/assemblies/drum_strike.fsim");
    let refused = run(&["run", &assembly, &ledger, "--what-would-change"]);
    assert_eq!(refused.exit_code, fs_cli::exit::USAGE, "{}", refused.stderr);
    assert!(refused.stderr.contains("an assembly"), "{}", refused.stderr);

    let answer = {
        let project = folder.join("slab.fsim");
        std::fs::write(&project, SLAB).unwrap();
        let project = project.to_string_lossy();
        let imported = run(&[
            "import",
            &project,
            &stl(),
            &ledger,
            "--unit",
            "m",
            "--max-hole-edges",
            "0",
        ]);
        assert_eq!(imported.exit_code, 0, "{}", imported.stderr);
        let pack = repo("data/reference-project/aa6061.fsmcdpk");
        run(&[
            "solve",
            &project,
            &ledger,
            "--materials",
            &pack,
            "--what-would-change",
            "--free",
            "power:chip",
        ])
    };
    assert_eq!(answer.exit_code, fs_cli::exit::REFUSED);
    // The run itself is finished and stays on the page, and the names that exist are listed.
    assert!(answer.stdout.contains("run="), "{}", answer.stdout);
    assert!(
        answer.stderr.contains("heat-flux:heated"),
        "{}",
        answer.stderr
    );
}

/// A block under the fan of `examples/heatsink-fan`, with every uncertainty measured: 25 W leaves too little room for
/// a yes, and following the first suggestion gives a satisfied requirement.
#[test]
fn a_block_that_is_too_hot_becomes_a_yes() {
    let folder = folder("block");
    let powered = |watts: f64| {
        assert_eq!(BLOCK.matches(":watts 25.0kg").count(), 1);
        BLOCK.replace(":watts 25.0kg", &format!(":watts {watts:?}kg"))
    };
    let options = ["--what-would-change"];
    let answer = solve(&folder, "hot", &powered(25.0), &stl(), &options);
    let change = answer.get("what_would_change").unwrap();
    assert_ne!(change.str_field("answer"), Some("yes"), "{change:?}");
    assert_eq!(
        change
            .get("unmeasured_terms")
            .and_then(J::as_array)
            .map(<[J]>::len),
        Some(0)
    );
    let row = input(&answer, "power:metal");
    limit(row);
    let suggested = row.path(&["changed", "value"]).and_then(J::as_f64).unwrap();
    assert!(suggested > 5.0 && suggested < 25.0, "{suggested} W");

    let answer = solve(&folder, "cooler", &powered(suggested), &stl(), &[]);
    let run_id = answer.str_field("run").unwrap().to_string();
    // The same project as the solve that found the suggestion, so the same run.
    assert_eq!(
        row.path(&["changed", "run"]).and_then(J::as_str),
        Some(run_id.as_str())
    );
    let ledger = folder.join("cooler.db");
    let report = run(&["--json", "report", &run_id, &ledger.to_string_lossy()]);
    let report = J::parse(&report.stdout).unwrap_or_else(|_| panic!("{}", report.stderr));
    assert_eq!(report.str_field("verdict"), Some("satisfied"), "{report:?}");
}
