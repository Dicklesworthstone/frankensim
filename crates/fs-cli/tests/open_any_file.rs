//! `frankensim run <file>` on one file of each kind, from an empty folder with the built program
//! (bead `frankensim-rc-1109-root-3gc12.29.63`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct Answer {
    code: i32,
    out: String,
    err: String,
}

impl Answer {
    /// The run that text output names, on either stream.
    fn run(&self) -> &str {
        self.out
            .lines()
            .chain(self.err.lines())
            .find_map(|line| {
                line.strip_prefix("run=")
                    .or_else(|| line.strip_prefix("ledger_run_id="))
            })
            .unwrap_or_else(|| panic!("no run is named in {}{}", self.out, self.err))
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// An empty folder that is not used by another test.
fn folder(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "frankensim-open-any-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// A folder that holds a copy of this file of the source tree, and copies of the others at the same places relative to
/// it. It is one level down, so that `../` stays inside this test's own folder.
fn folder_with(name: &str, file: &str, beside: &[&str]) -> PathBuf {
    let folder = folder(name).join("here");
    std::fs::create_dir(&folder).unwrap();
    let source = root().join(file);
    std::fs::copy(&source, folder.join(source.file_name().unwrap())).unwrap();
    for other in beside {
        let to = folder.join(other);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(source.parent().unwrap().join(other), to).unwrap();
    }
    folder
}

fn frankensim(folder: &Path, line: &str) -> Answer {
    let started = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(line.split_whitespace())
        .current_dir(folder)
        .env_remove("FRANKENSIM_LEDGER_DIR")
        .output()
        .unwrap();
    let answer = Answer {
        code: output.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&output.stdout).into_owned(),
        err: String::from_utf8_lossy(&output.stderr).into_owned(),
    };
    println!(
        "exit {} in {:.2} s: frankensim {line}",
        answer.code,
        started.elapsed().as_secs_f64()
    );
    answer
}

/// One small file of each kind that is solved by a command of its own: the file, that command's own grammar, and the
/// files the input names.
const KINDS: &[(&str, &str, &[&str])] = &[
    (
        "examples/as-built/ball-plate.csv",
        "as-built ball-plate.csv --ledger own.db",
        &[],
    ),
    (
        "examples/layers/brick-wall.json",
        "layers brick-wall.json --ledger own.db",
        &[],
    ),
    (
        "examples/system/quarter_car.json",
        "run quarter_car.json own.db",
        &[],
    ),
    (
        "examples/static-deck/cantilever.inp",
        "static-deck cantilever.inp --ledger own.db",
        &[],
    ),
    (
        "examples/heat-deck/fin.inp",
        "heat-deck fin.inp --ledger own.db",
        &[],
    ),
    (
        "examples/cooling-network/fan-hotspot.json",
        "cooling-network fan-hotspot.json --ledger own.db",
        &[],
    ),
    (
        "examples/cooling-cht/compact-board.json",
        "cooling-cht compact-board.json --ledger own.db",
        &[],
    ),
    (
        "crates/fs-cli/tests/kitchen_wasm_parity/mall_qsr_400.request.json",
        "kitchen-run mall_qsr_400.request.json mall_qsr_400-results --ledger own.db",
        &[],
    ),
    (
        "examples/studies/forced_oscillator_adjoint.fsim",
        "study forced_oscillator_adjoint.fsim own.db",
        &[
            "../assemblies/forced_oscillator.fsim",
            "../assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
        ],
    ),
];

#[test]
fn run_gives_the_answer_of_the_command_that_owns_the_file() {
    for (file, own_line, beside) in KINDS {
        let name = Path::new(file).file_name().unwrap().to_str().unwrap();
        // The same folder name and the same ledger name, so that the answers may be compared to the letter.
        let own = frankensim(&folder_with("own", file, beside), own_line);
        assert_eq!(own.code, 0, "{own_line}: {}{}", own.out, own.err);
        let opened = frankensim(
            &folder_with("run", file, beside),
            &format!("run {name} own.db"),
        );
        assert_eq!(opened.code, 0, "{file}: {}{}", opened.out, opened.err);
        let same = |text: &str| {
            text.lines()
                .filter(|line| !line.contains("wall") && !line.contains("elapsed"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(same(&own.out), same(&opened.out), "{file}");
    }
}

#[test]
fn a_file_alone_in_a_folder_is_solved_kept_and_explained() {
    for (file, _, beside) in KINDS {
        let name = Path::new(file).file_name().unwrap().to_str().unwrap();
        let folder = folder_with("alone", file, beside);
        let solved = frankensim(&folder, &format!("run {name}"));
        assert_eq!(solved.code, 0, "{file}: {}{}", solved.out, solved.err);
        assert!(
            solved.err.contains("this uses ./frankensim.db"),
            "{file}: {}",
            solved.err
        );
        assert!(folder.join("frankensim.db").is_file());
        let run = solved.run();
        let report = frankensim(&folder, &format!("report {run}"));
        assert_eq!(report.code, 0, "{file}: {}{}", report.out, report.err);
        if name == "brick-wall.json" {
            for field in [
                "heat flow:",
                "W outward",
                "foam:",
                "conductivity of foam:",
                "No limit was specified.",
            ] {
                assert!(
                    solved.out.contains(field),
                    "{field} missing in {}",
                    solved.out
                );
            }
        }
        if name == "ball-plate.csv" {
            // Reading the terminal answer must not cost us the twelve point deviations.
            let saved = std::fs::read_to_string(folder.join(format!("{run}.report.json"))).unwrap();
            assert!(
                saved.starts_with('{') && saved.matches("\"off_by\":").count() == 12,
                "{saved}"
            );
        }
        let explained = frankensim(&folder, &format!("explain {run}"));
        if run.starts_with("study-") {
            assert!(explained.out.contains("best design:"), "{}", explained.out);
        }
        assert_eq!(explained.code, 0, "{file}: {}", explained.err);
        for says in ["solved_by=", "verdict", "authority=", "no_claim="] {
            assert!(
                explained.out.contains(says),
                "{file}: no {says} in {}",
                explained.out
            );
        }
        let card = frankensim(&folder, &format!("explain {run} --explain-level 1"));
        assert_eq!(card.code, 0, "{file}: {}", card.err);
        if matches!(name, "ball-plate.csv" | "brick-wall.json") {
            assert!(card.out.contains("NOT ASSESSED"), "{}", card.out);
        }
        assert!(
            !card.out.contains("COMPLIANT"),
            "{file} states no requirement, so nothing can comply: {}",
            card.out
        );
    }
}

#[test]
fn explain_reads_a_paused_study_without_exporting_or_resuming_it() {
    let folder = folder_with("paused", "examples/system-study/study.json", &["wall.json"]);
    let started = frankensim(&folder, "run study.json trial.db --budget 3");
    assert_eq!(started.code, 6, "{}{}", started.out, started.err);
    let run = started.run();
    let line = format!("explain {run} trial.db");
    let text = frankensim(&folder, &line);
    assert_eq!(text.code, 0, "{}", text.err);
    assert!(
        text.out.contains("completed 3/2560 samples"),
        "{}",
        text.out
    );
    let card = frankensim(&folder, &format!("{line} --explain-level 0"));
    assert_eq!(card.code, 0, "{}", card.err);
    for hint in [
        "RUN INCOMPLETE",
        "completed 3/2560 samples",
        "study --resume",
        "trial.db",
    ] {
        assert!(card.out.contains(hint), "{}", card.out);
    }
    let json = frankensim(&folder, &format!("--json {line}"));
    assert_eq!(json.code, 0, "{}", json.err);
    for field in [
        r#""solved_by":"study""#,
        r#""samples_completed":3"#,
        r#""samples_evaluated":3"#,
        r#""wall_consumed_s":"#,
        r#""termination":"invocation-budget""#,
    ] {
        assert!(
            json.out.contains(field),
            "{field} missing from {}",
            json.out
        );
    }
    for ext in ["html", "json"] {
        assert!(!folder.join(format!("{run}.{ext}")).exists());
    }
    let resumed = frankensim(&folder, &format!("run --resume {run} trial.db --budget 2"));
    assert_eq!(resumed.code, 6, "{}{}", resumed.out, resumed.err);
    let comparison = frankensim(
        &folder,
        &format!("compare {run} {} trial.db", resumed.run()),
    );
    assert_eq!(comparison.code, 0, "{}", comparison.err);
    assert!(
        comparison.out.contains("receipt.samples_completed"),
        "{}",
        comparison.out
    );
    let missing = frankensim(&folder, &format!("explain {run} absent.db"));
    assert_ne!(missing.code, 0);
    assert!(!folder.join("absent.db").exists());
}

/// The report and the evidence package that `run` stored for an assembly can be exported, whichever analysis made them.
#[test]
fn a_finished_assembly_run_is_explained_reported_and_packaged() {
    for (file, card, analysis) in [
        (
            "steel316_heated_bar",
            "stainless-316-nasa",
            "--analysis transient",
        ),
        (
            "steel316_heated_bar",
            "stainless-316-nasa",
            "--analysis stationary",
        ),
        ("srm1453_slab", "eps-nist-srm1453-2013", ""),
    ] {
        let card = format!("packs/{card}.fsmcdpk");
        let folder = folder_with(
            "assembly",
            &format!("examples/assemblies/{file}.fsim"),
            &[&card],
        );
        let solved = frankensim(&folder, &format!("run {file}.fsim own.db {analysis}"));
        assert_eq!(solved.code, 0, "{file}: {}{}", solved.out, solved.err);
        let run = solved.run();
        for verb in ["explain", "report", "package"] {
            let read = frankensim(&folder, &format!("{verb} {run} own.db"));
            assert_eq!(read.code, 0, "{file} {analysis}: {}{}", read.out, read.err);
            assert!(read.out.contains(run), "{file}: {}", read.out);
        }
        // What is exported is what the checker accepts and what `run` measured.
        let page = std::fs::read_to_string(folder.join(format!("{run}.report.json"))).unwrap();
        assert!(page.contains("\"requirements\""), "{file}: {page}");
        assert!(folder.join(format!("{run}.fspkg")).is_file(), "{file}");
    }
}

/// `system` and `run` store the same scene in different forms; either may come first.
#[test]
fn both_commands_for_a_scene_share_a_ledger() {
    for lines in [
        [
            "system quarter_car.json --ledger both.db",
            "run quarter_car.json both.db",
        ],
        [
            "run quarter_car.json both.db",
            "system quarter_car.json --ledger both.db",
        ],
    ] {
        let folder = folder_with("both", "examples/system/quarter_car.json", &[]);
        for line in lines {
            let answer = frankensim(&folder, line);
            assert_eq!(answer.code, 0, "{line}: {}{}", answer.out, answer.err);
            let report = frankensim(&folder, &format!("report {} both.db", answer.run()));
            assert_eq!(report.code, 0, "{line}: {}{}", report.out, report.err);
        }
    }
}

/// The scene names two cards. Two packs carry the aluminium card's name; the scene needs the thermal one.
#[test]
fn an_assembly_gets_its_cards_from_the_folder_beside_it() {
    let folder = folder_with(
        "cards",
        "examples/assemblies/two_body_conduction.fsim",
        &[
            "packs/aluminum-pure-thermal-nbs-c447.fsmcdpk",
            "packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk",
            "packs/al6061t6-lathe-0p30um-vacuum.fsintpk",
        ],
    );
    let solved = frankensim(&folder, "run two_body_conduction.fsim");
    assert_eq!(solved.code, 0, "{}{}", solved.out, solved.err);
    assert!(
        solved
            .err
            .contains("is packs/aluminum-pure-thermal-nbs-c447.fsmcdpk"),
        "{}",
        solved.err
    );
    assert!(solved.err.contains("has that name too"), "{}", solved.err);
    let explained = frankensim(&folder, &format!("explain {}", solved.run()));
    assert_eq!(explained.code, 0, "{}", explained.err);
}

#[test]
fn a_missing_card_reports_the_pack_that_could_not_be_read() {
    let folder = folder_with(
        "broken-card",
        "examples/assemblies/two_body_conduction.fsim",
        &[],
    );
    std::fs::write(folder.join("aluminum.fsmcdpk"), b"broken").unwrap();
    for line in [
        "run two_body_conduction.fsim",
        "--json run two_body_conduction.fsim",
        "validate two_body_conduction.fsim",
        "--json validate two_body_conduction.fsim",
    ] {
        let answer = frankensim(&folder, line);
        assert_ne!(answer.code, 0);
        for detail in [
            "cli-assembly-card-missing",
            "aluminum.fsmcdpk",
            "unknown card pack magic",
        ] {
            assert!(answer.err.contains(detail), "{line}: {}", answer.err);
        }
    }
}

/// What the file asks for is printed when the run ends, and not only stored. The slab is 1/16 m thick, held at
/// 293.15 K on one face and heated with 80 kW/m^2 on the other, so its hottest point is at `T0 + q L / k`.
#[test]
fn a_finished_run_ends_with_what_it_found() {
    let hottest = 293.15 + 80_000.0 * 0.0625 / 167.0;
    let slab = format!(
        "metal: temperature-max {hottest:.2} K, at most 353.15 K with 5 K to spare: not decided"
    );
    let card = root().join("data/reference-project/aa6061.fsmcdpk");
    let cases: [(&str, &[&str], String, [&str; 3]); 3] = [
        (
            "crates/fs-cli/tests/what_would_change/slab.fsim",
            &["slab.stl"],
            format!("run slab.fsim --materials {}", card.display()),
            [&slab, "model-form", "frankensim explain "],
        ),
        (
            "examples/assemblies/two_body_conduction.fsim",
            &[
                "packs/aluminum-pure-thermal-nbs-c447.fsmcdpk",
                "packs/al6061t6-lathe-0p30um-vacuum.fsintpk",
            ],
            "run two_body_conduction.fsim".to_owned(),
            [
                "hot_temp (thermocouple): ",
                "hot_limit: highest hot_temp ",
                "frankensim explain ",
            ],
        ),
        (
            "examples/studies/forced_oscillator_adjoint.fsim",
            &[
                "../assemblies/forced_oscillator.fsim",
                "../assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
            ],
            "run forced_oscillator_adjoint.fsim".to_owned(),
            [
                "best design: mass_pos 0.00",
                "final_vel_cap: mass_vel ",
                "frankensim report study-",
            ],
        ),
    ];
    for (file, beside, line, says) in &cases {
        let solved = frankensim(&folder_with("says", file, beside), line);
        assert_eq!(solved.code, 0, "{file}: {}{}", solved.out, solved.err);
        let (_, result) = solved
            .out
            .split_once("\nresult\n")
            .unwrap_or_else(|| panic!("{file} gives no result: {}", solved.out));
        for says in says {
            assert!(result.contains(says), "{file}: no `{says}` in\n{result}");
        }
    }
}

/// What a person sees: notes and progress go to one stream and the result to the other, and a screen shows both. The
/// last line must be the way on from the result, or what went wrong.
#[test]
fn the_result_is_the_last_thing_on_the_screen() {
    let folder = folder("screen");
    let screen = |line: &str| {
        let path = folder.join("screen.txt");
        let file = std::fs::File::create(&path).unwrap();
        let status = Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .args(line.split_whitespace())
            .current_dir(&folder)
            .env_remove("FRANKENSIM_LEDGER_DIR")
            .stdout(file.try_clone().unwrap())
            .stderr(file)
            .status()
            .unwrap();
        (status.code(), std::fs::read_to_string(path).unwrap())
    };
    let (code, seen) = screen("new slab slab.txt");
    assert_eq!(code, Some(0), "{seen}");
    let (code, seen) = screen("run slab.txt");
    assert_eq!(code, Some(0), "{seen}");
    let note = seen.find("note: no ledger was named").expect(&seen);
    let answer = seen.rfind("\nanswer\n").expect(&seen);
    assert!(note < answer, "{seen}");
    let last = seen.lines().last().unwrap();
    assert!(last.contains("frankensim explain "), "{seen}");
    let (code, seen) = screen("run slob.txt");
    assert_eq!(code, Some(3), "{seen}");
    assert!(seen.contains("there is no file `slob.txt`"), "{seen}");
    assert!(seen.lines().last().unwrap().contains("slab.txt"), "{seen}");
}

/// The import comes first and lasts. The card is left out so that the solve stops at once.
#[test]
fn a_project_is_imported_before_it_is_solved() {
    let folder = folder_with(
        "project",
        "examples/heatsink-fan/heatsink-fan.fsim",
        &["heatsink.stl"],
    );
    let line = "run heatsink-fan.fsim --materials no-such-card.fsmcdpk";
    let stopped = frankensim(&folder, line);
    assert_ne!(stopped.code, 0);
    assert!(
        !stopped.err.contains("cli-solve-import-evidence"),
        "{}",
        stopped.err
    );
    assert!(stopped.err.contains("no-such-card"), "{}", stopped.err);
    assert!(
        stopped
            .err
            .contains("imported heatsink.stl in m, the unit the project states"),
        "{}",
        stopped.err
    );
    // The second time the import is there already.
    let again = frankensim(&folder, line);
    assert!(!again.err.contains("imported"), "{}", again.err);
    assert!(
        !again.err.contains("cli-solve-import-evidence"),
        "{}",
        again.err
    );
}

#[test]
fn a_file_that_no_command_solves_gets_a_reason_and_leaves_nothing_behind() {
    let folder = folder("wrong");
    std::fs::write(folder.join("letter.json"), r#"{"dear":"reader"}"#).unwrap();
    for (line, says) in [
        ("run letter.json", "it names no `schema`"),
        ("letter.json", "`frankensim run letter.json` solves it"),
        ("slove letter.json", "`slove` is not a command"),
    ] {
        let answer = frankensim(&folder, line);
        assert_ne!(answer.code, 0);
        assert!(answer.err.contains(says), "{line}: {}", answer.err);
    }
    let json = frankensim(&folder, "--json run letter.json");
    assert!(json.err.contains("\"cli-run-file-kind\""), "{}", json.err);
    assert!(!folder.join("frankensim.db").exists());
}

/// The files in this folder and below whose name ends so.
fn files_below(folder: &Path, ending: &str) -> Vec<PathBuf> {
    let (mut folders, mut files) = (vec![folder.to_owned()], Vec::new());
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.to_string_lossy().ends_with(ending) {
                files.push(path);
            }
        }
    }
    files
}

/// Every kitchen and every appliance we ship as JSON runs from a folder that holds only that file
/// (bead `frankensim-rc-1109-root-3gc12.29.36`).
#[test]
fn every_shipped_kitchen_file_runs_alone() {
    let files = files_below(&root().join("data/kitchens"), ".fsim.json");
    assert!(files.len() >= 30, "{files:?}");
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let folder = folder("kitchen");
                    let name = file.file_name().unwrap().to_str().unwrap();
                    std::fs::copy(file, folder.join(name)).unwrap();
                    let answer = frankensim(&folder, &format!("run {name}"));
                    assert_eq!(answer.code, 0, "{name}: {}", answer.err);
                }
            });
        }
    });
}

/// The native kitchen descriptions use only the six packs supplied with the program.
#[test]
fn every_kitchen_assembly_runs_with_the_installed_materials() {
    let files = files_below(&root().join("data/kitchens"), ".fsim");
    assert!(files.len() >= 9, "{files:?}");
    for file in files {
        let folder = folder("kitchen-assembly");
        let materials = folder.join("materials");
        std::fs::create_dir_all(&materials).unwrap();
        for pack in [
            "assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk",
            "assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk",
            "assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk",
            "assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk",
            "assemblies/packs/al6061t6-lathe-0p30um-vacuum.fsintpk",
            "contact-pair/cold-hot.fsintpk",
        ] {
            let source = root().join("examples").join(pack);
            std::fs::copy(&source, materials.join(source.file_name().unwrap())).unwrap();
        }
        let name = file.file_name().unwrap().to_str().unwrap();
        std::fs::copy(&file, folder.join(name)).unwrap();
        let checked = frankensim(&folder, &format!("validate {name}"));
        assert_eq!(checked.code, 0, "{name}: {}", checked.err);
        assert!(checked.out.contains("nothing was computed"));
        assert!(!folder.join("frankensim.db").exists());
        let answer = frankensim(&folder, &format!("--json run {name}"));
        assert_eq!(answer.code, 0, "{name}: {}{}", answer.out, answer.err);
        for field in [r#""checker":"pass""#, r#""stages_completed":6"#] {
            assert!(answer.out.contains(field), "{name}: {}", answer.out);
        }
    }
}

#[test]
fn a_fryer_file_gives_its_power_and_says_what_was_assumed() {
    let file = "data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json";
    let folder = folder_with("fryer", file, &[]);
    let name = Path::new(file).file_name().unwrap().to_str().unwrap();
    let answer = frankensim(&folder, &format!("--json kitchen-run {name} out"));
    assert_eq!(answer.code, 0, "{}", answer.err);
    let report = std::fs::read_to_string(folder.join("out/kitchen_run.json")).unwrap();
    // Two electric fryers of 17 kW each stand in the file.
    assert!(report.contains(r#""connected_electric_kw":34"#), "{report}");
    let assumed = "each front looks to the side with more open floor: fryer-gas-50lb +y";
    assert!(report.contains(assumed), "{report}");
    let text = frankensim(&folder, &format!("kitchen-run {name} out"));
    assert!(text.err.contains(assumed), "{}", text.err);
    // Without its power the file is refused by the fixture's name and the field's.
    let whole = std::fs::read_to_string(folder.join(name)).unwrap();
    let without = whole.replacen("\"rated_power_w\"", "\"power\"", 1);
    assert_ne!(without, whole);
    std::fs::write(folder.join("without.json"), without).unwrap();
    let says = "`fryer-gas-50lb` does not say its rated power in watts, from the nameplate (`rated_power_w`)";
    for line in ["run without.json", "validate without.json"] {
        let refused = frankensim(&folder, line);
        assert_ne!(refused.code, 0);
        assert!(refused.err.contains(says), "{line}: {}", refused.err);
    }
}

/// `validate` accepts a kitchen, checks a project as before, and names the command for any other kind of file.
#[test]
fn validate_reads_kitchens_and_sends_other_files_to_their_command() {
    let fryers = "data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json";
    let kitchen = "crates/fs-cli/tests/kitchen_wasm_parity/mall_qsr_400.request.json";
    for (file, says) in [
        (fryers, "each front looks to the side with more open floor"),
        (kitchen, "nothing was computed"),
        (
            "data/reference-project/cooling-radiation-only.fsim",
            "project_hash=",
        ),
    ] {
        let answer = frankensim(&root(), &format!("validate {file}"));
        assert_eq!(answer.code, 0, "{file}: {}", answer.err);
        assert!(answer.out.contains(says), "{file}: {}", answer.out);
    }
    let json = frankensim(&root(), &format!("--json validate {fryers}")).out;
    assert!(
        json.contains("\"status\":\"ok\"") && json.contains("\"assumed\":[\"the file"),
        "{json}"
    );
    let scene = "examples/system/quarter_car.json";
    let other = frankensim(&root(), &format!("validate {scene}"));
    assert_ne!(other.code, 0);
    assert!(
        other.err.contains("holds a device scene")
            && other.err.contains(&format!("`frankensim run {scene}`")),
        "{}",
        other.err
    );
}

/// Every filled-in example of `frankensim help all` runs from the root of the source tree.
#[test]
fn the_examples_on_the_help_page_run() {
    let page = frankensim(&folder("help"), "help all").out;
    let lines: Vec<&str> = page
        .lines()
        .filter_map(|line| line.trim_start().strip_prefix("frankensim "))
        .filter(|line| !line.contains('<') && line.len() > 3)
        .collect();
    assert!(lines.len() > 20, "{page}");
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                while let Some(line) = lines.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let folder = folder("example");
                    for name in ["examples", "crates", "data", "vv-scorecard.json"] {
                        std::os::unix::fs::symlink(root().join(name), folder.join(name)).unwrap();
                    }
                    let answer = frankensim(&folder, line);
                    assert_eq!(answer.code, 0, "{line}: {}", answer.err);
                }
            });
        }
    });
}

/// Finding out what a file holds adds little to the time of a run.
#[test]
fn opening_a_file_takes_little_time() {
    let folder = folder_with("time", "examples/cooling-network/fan-hotspot.json", &[]);
    let fastest = |line: &str| {
        (0..5)
            .map(|_| {
                let started = Instant::now();
                assert_eq!(frankensim(&folder, line).code, 0);
                started.elapsed()
            })
            .min()
            .unwrap()
    };
    let own = fastest("cooling-network fan-hotspot.json --ledger time.db");
    let opened = fastest("run fan-hotspot.json time.db");
    let added = opened.saturating_sub(own);
    println!("own {own:?}, run {opened:?}, added {added:?}");
    // The bead asks for 50 ms in the shipped build; this build is unoptimised.
    assert!(added.as_millis() < 250, "added {added:?}");
}
