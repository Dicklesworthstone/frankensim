//! End-to-end tests for ledger-backed `frankensim run`, `report`, `package` and
//! `compare` on `frankensim.system.v0` composition-kernel scenes
//! (bead `frankensim-rc-1109-root-3gc12.11.7`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use fs_checker::check as check_package;
use fs_cli::{CommandOutput, exit, run};
use fs_ledger::Ledger;
use fs_package::EvidencePackage;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn example_scene(name: &str) -> PathBuf {
    workspace_root().join("examples/system").join(name)
}

fn scratch(label: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "fs-cli-system-ledger-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn cli(args: &[&str]) -> CommandOutput {
    run(args.iter().map(|s| (*s).to_owned()))
}

fn json_str_field<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":\"");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing string field {key:?} in {json}"))
        + needle.len();
    let end = json[start..]
        .find('"')
        .unwrap_or_else(|| panic!("unterminated string field {key:?} in {json}"));
    &json[start..start + end]
}

#[test]
fn run_report_package_and_compare_work_end_to_end_on_coupled_scenes() {
    let dir = scratch("e2e");
    let ledger_path = dir.join("coupled.db");
    let ledger_str = ledger_path.to_str().unwrap();

    // 1. Run two real coupled scenes into one Design Ledger.
    let qcar = example_scene("quarter_car.json");
    let motor = example_scene("dc_motor.json");
    let run_qcar = cli(&["--json", "run", qcar.to_str().unwrap(), ledger_str]);
    assert_eq!(
        run_qcar.exit_code,
        exit::SUCCESS,
        "quarter_car failed: stdout={} stderr={}",
        run_qcar.stdout,
        run_qcar.stderr
    );
    let qcar_id = json_str_field(&run_qcar.stdout, "run").to_owned();
    assert!(qcar_id.starts_with("system-"), "unexpected run id: {qcar_id}");
    assert_eq!(json_str_field(&run_qcar.stdout, "status"), "completed");
    assert_eq!(json_str_field(&run_qcar.stdout, "checker"), "pass");
    assert_eq!(json_str_field(&run_qcar.stdout, "authority"), "Estimated");

    // Verify exported files exist and package passes independent fs_checker::check.
    let html_path = dir.join(format!("{qcar_id}.report.html"));
    let json_path = dir.join(format!("{qcar_id}.report.json"));
    let pkg_path = dir.join(format!("{qcar_id}.fspkg"));
    assert!(html_path.is_file(), "missing {}", html_path.display());
    assert!(json_path.is_file(), "missing {}", json_path.display());
    assert!(pkg_path.is_file(), "missing {}", pkg_path.display());

    let html_text = std::fs::read_to_string(&html_path).unwrap();
    assert!(html_text.contains("Composition-Kernel Engineering Report"));
    assert!(html_text.contains("Estimated"));
    assert!(html_text.contains("shock_body"));

    let pkg_text = std::fs::read_to_string(&pkg_path).unwrap();
    let package = EvidencePackage::from_json(&pkg_text).expect("parse sealed .fspkg");
    let verdict = check_package(&package);
    assert!(verdict.passed(), "checker findings: {:?}", verdict.findings());
    assert_eq!(
        verdict.merkle_root().to_hex(),
        json_str_field(&run_qcar.stdout, "package_root")
    );
    assert!(package.declared_claims_unverified().len() >= 3);

    // 2. Deterministic replay: running the exact same scene again yields the
    // exact same run ID and package root, and exports are idempotent.
    let run_qcar_again = cli(&["--json", "run", qcar.to_str().unwrap(), ledger_str]);
    assert_eq!(run_qcar_again.exit_code, exit::SUCCESS, "{}", run_qcar_again.stderr);
    assert_eq!(json_str_field(&run_qcar_again.stdout, "run"), qcar_id);
    assert_eq!(
        json_str_field(&run_qcar_again.stdout, "package_root"),
        json_str_field(&run_qcar.stdout, "package_root")
    );

    // The run says how every element ended up: in text as the last block, in JSON with the
    // values of the sealed report.
    let said = cli(&["run", qcar.to_str().unwrap(), ledger_str]).stdout;
    let (_, answer) = said.split_once("\nresult\n").expect("no result block");
    assert!(answer.starts_with("  after 3 s\n"), "{answer}");
    for element in ["body (mass): position_m ", "shock_body (heat_capacity): temperature_k 293.24\n"] {
        assert!(answer.contains(&format!("\n  {element}")), "{element} in {answer}");
    }
    assert!(answer.ends_with(&format!("frankensim explain {qcar_id} {ledger_str}\n")), "{answer}");
    // The car is at rest again by then; the bump shows only in the samples. Newton's law for the two masses, integrated
    // apart from this program (RK4, 1e-5 s), gives the same four digits at the same samples.
    for passed in [
        "  before that, in 301 samples (a peak between two samples is not seen)\n",
        "\n  body.position_m from -0.008147 at 1.12 s to 0.01951 at 0.7 s\n",
        "\n  wheel.position_m from -0.00126 at 0.71 s to 0.0328 at 0.61 s\n",
    ] {
        assert!(answer.contains(passed), "{passed} in {answer}");
    }
    // It only warmed, so its end is its peak.
    assert!(
        !answer.contains("shock_body.temperature_k from"),
        "{answer}"
    );
    let low: f64 = run_qcar
        .stdout
        .split("\"samples\":301,\"between\":[{\"name\":\"body.position_m\",\"low\":")
        .nth(1)
        .and_then(|rest| rest.split(',').next())
        .expect("the body's lowest sample")
        .parse()
        .unwrap();
    assert!((low + 0.008147).abs() < 1e-6, "{low}");
    let sealed = std::fs::read_to_string(&json_path).unwrap();
    let elements = |text: &str| {
        let start = text.find("\"elements\":[").expect("no elements");
        text[start..start + text[start..].find("}}]").unwrap()].to_owned()
    };
    assert_eq!(elements(&run_qcar.stdout), elements(&sealed));

    // 3. Second distinct coupled scene (electro-mechanical-thermal DC motor).
    let run_motor = cli(&["--json", "run", motor.to_str().unwrap(), ledger_str]);
    assert_eq!(run_motor.exit_code, exit::SUCCESS, "{}", run_motor.stderr);
    let motor_id = json_str_field(&run_motor.stdout, "run").to_owned();
    assert!(motor_id.starts_with("system-"));
    assert_ne!(motor_id, qcar_id);

    // 4. Ledger lint must be completely clean (all edges, seals, FiveExplicits).
    let ledger = Ledger::open(ledger_str).expect("open ledger");
    let lint = ledger.lint().expect("ledger lint");
    assert!(lint.is_clean(), "ledger lint issues: {lint:?}");

    // 5. Standalone `report` and `package` verbs project retained ledger artifacts.
    let rep = cli(&["--json", "report", &motor_id, ledger_str]);
    assert_eq!(rep.exit_code, exit::SUCCESS, "{}", rep.stderr);
    assert_eq!(json_str_field(&rep.stdout, "command"), "report");
    assert_eq!(json_str_field(&rep.stdout, "verification"), "sealed-evidence");

    let pkg = cli(&["--json", "package", &motor_id, ledger_str]);
    assert_eq!(pkg.exit_code, exit::SUCCESS, "{}", pkg.stderr);
    assert_eq!(json_str_field(&pkg.stdout, "checker"), "pass");

    // 6. `compare` on identical run reports changed=false; on different scenes reports changed=true.
    let cmp_same = cli(&["--json", "compare", &qcar_id, &qcar_id, ledger_str]);
    assert_eq!(cmp_same.exit_code, exit::SUCCESS, "{}", cmp_same.stderr);
    assert!(cmp_same.stdout.contains("\"same_scene\":true"), "{}", cmp_same.stdout);
    assert!(cmp_same.stdout.contains("\"changed\":false"), "{}", cmp_same.stdout);

    let cmp_diff = cli(&["--json", "compare", &qcar_id, &motor_id, ledger_str]);
    assert_eq!(cmp_diff.exit_code, exit::SUCCESS, "{}", cmp_diff.stderr);
    assert!(cmp_diff.stdout.contains("\"same_scene\":false"), "{}", cmp_diff.stdout);
    assert!(cmp_diff.stdout.contains("\"changed\":true"), "{}", cmp_diff.stdout);
    assert!(cmp_diff.stdout.contains("\"classification\":\"added\""), "{}", cmp_diff.stdout);
    assert!(cmp_diff.stdout.contains("\"classification\":\"removed\""), "{}", cmp_diff.stdout);

    // 7. Export conflict safety: modifying an exported file causes refusal without overwrite.
    std::fs::write(&pkg_path, b"corrupted-by-user").unwrap();
    let conflict = cli(&["--json", "package", &qcar_id, ledger_str]);
    assert_eq!(conflict.exit_code, exit::REFUSED);
    assert!(conflict.stderr.contains("cli-export-output-conflict"), "{}", conflict.stderr);
    assert_eq!(std::fs::read(&pkg_path).unwrap(), b"corrupted-by-user");
}

/// Several programs started together with one new ledger take turns, two of
/// them with the same command: each answers, and each run is recorded once.
#[test]
fn scenes_started_together_in_one_new_ledger_all_answer() {
    let dir = scratch("together");
    let ledger_path = dir.join("shared.db");
    let started: Vec<_> = ["quarter_car.json", "dc_motor.json"]
        .repeat(2)
        .into_iter()
        .map(|scene| {
            let program = std::process::Command::new(env!("CARGO_BIN_EXE_frankensim"))
                .args(["--json", "run"])
                .arg(example_scene(scene))
                .arg(&ledger_path)
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("start frankensim");
            (scene, program)
        })
        .collect();
    let mut ids = std::collections::BTreeMap::new();
    for (scene, program) in started {
        let out = program.wait_with_output().expect("frankensim ends");
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        );
        assert!(out.status.success(), "{scene}: {stdout}{stderr}");
        let id = json_str_field(&stdout, "run").to_owned();
        let first = ids.entry(scene).or_insert_with(|| id.clone());
        assert_eq!(*first, id, "{scene}: equal commands name one run");
    }
    let ledger = Ledger::open(ledger_path.to_str().unwrap()).unwrap();
    assert!(ledger.lint().unwrap().is_clean());
    assert_eq!(
        ledger.table_count("ops").unwrap(),
        2,
        "one operation per scene"
    );
}

#[test]
fn invalid_system_scene_refuses_before_creating_ledger_and_cards_flag_refuses() {
    let dir = scratch("refuse");
    let bad_scene = dir.join("bad_scene.json");
    std::fs::write(
        &bad_scene,
        r#"{"schema":"frankensim.system.v0","duration_s":-1.0,"step_s":0.01,"elements":{},"connections":[]}"#,
    )
    .unwrap();
    let ledger_path = dir.join("never_created.db");
    let out = cli(&[
        "--json",
        "run",
        bad_scene.to_str().unwrap(),
        ledger_path.to_str().unwrap(),
    ]);
    assert_ne!(out.exit_code, exit::SUCCESS);
    assert!(
        !ledger_path.exists(),
        "invalid scene must not create ledger {}",
        ledger_path.display()
    );

    // Supplying --materials CLI flag with a system scene refuses with USAGE.
    let qcar = example_scene("quarter_car.json");
    let dummy_pack = dir.join("dummy.fsmcdpk");
    std::fs::write(&dummy_pack, b"{}").unwrap();
    let cards_out = cli(&[
        "--json",
        "run",
        qcar.to_str().unwrap(),
        ledger_path.to_str().unwrap(),
        "--materials",
        dummy_pack.to_str().unwrap(),
    ]);
    assert_eq!(cards_out.exit_code, exit::USAGE);
    assert!(cards_out.stderr.contains("cli-run-system-cards"), "{}", cards_out.stderr);
    assert!(!ledger_path.exists());
}

#[test]
fn struck_mode_load_line_scene_reports_condensed_plan_and_seals_in_ledger() {
    let dir = scratch("struck");
    let ledger_path = dir.join("struck.db");
    let scene = example_scene("struck_mode.json");
    let out = cli(&[
        "--json",
        "run",
        scene.to_str().unwrap(),
        ledger_path.to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "struck_mode failed: stdout={} stderr={}",
        out.stdout,
        out.stderr
    );
    // Verify the condensed effort-tear plan is projected in the CLI output and report JSON.
    let run_id = json_str_field(&out.stdout, "run");
    let report_json = std::fs::read_to_string(dir.join(format!("{run_id}.report.json"))).unwrap();
    assert!(report_json.contains("\"loop_tears\":["), "{report_json}");
    assert!(report_json.contains("\"kept\":2"), "expected condensed kept=2 in {report_json}");

    let ledger = Ledger::open(ledger_path.to_str().unwrap()).unwrap();
    assert!(ledger.lint().unwrap().is_clean());
}
