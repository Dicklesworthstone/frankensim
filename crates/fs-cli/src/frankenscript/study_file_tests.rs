//! The program must execute its admitted physics after source paths change.
use super::*;
use crate::json_read::JsonValue;
use std::sync::atomic::{AtomicU64, Ordering};

struct Fixture {
    root: PathBuf,
    source: PathBuf,
    ledger: PathBuf,
}

impl Fixture {
    fn new(source: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = loop {
            let path = std::env::temp_dir().join(format!(
                "fs-script-study-file-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&path) {
                Ok(()) => break path,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("fixture: {error}"),
            }
        };
        let path = root.join("study.fsim");
        std::fs::write(&path, source).unwrap();
        Self {
            ledger: root.join("program.db"),
            root,
            source: path,
        }
    }

    fn binder(&self) -> Binder<'_> {
        let budget = stage_inputs::InputBudget::new(Some(1024 * 1024 * 1024));
        Binder {
            base: self.root.clone(),
            ledger: &self.ledger,
            seed: Some(1337),
            wall_seconds: Some(600.0),
            native_studies: native_study::SnapshotCache::with_budget(budget.clone()),
            snapshots: stage_inputs::Snapshots::new(budget),
            projects: Vec::new(),
            studies: Vec::new(),
        }
    }
}

fn thermal_source() -> String {
    include_str!("../../../../examples/marquee/thermal-2d.fsim")
        .replace(":mesh-level 4", ":mesh-level 3")
        .replace(":max-iterations 8", ":max-iterations 1")
        .replace(":steps 8", ":steps 1")
        // These words are metadata, not a request to change the PDE.
        .replace("Normalized scalar thermal cooling-hole radius study",
            "Compare against elasticity-2d and fsim-sdf3-study later")
}

fn elasticity_source() -> String {
    include_str!("../../../../examples/marquee/bracket-2d.fsim")
        .replace(":mesh-level 5", ":mesh-level 2")
        .replace(":max-iterations 32", ":max-iterations 1")
        .replace(":steps 32", ":steps 1")
        .replace(":move-cells 0.5", ":move-cells 0.05")
        .replace(":nucleation-period 4", ":nucleation-period 0")
}

fn bind(binder: &mut Binder<'_>, pin: &str, budget: &str) -> (Option<Step>, Refusals) {
    bind_verb(binder, "study.run", pin, budget)
}

fn bind_verb(
    binder: &mut Binder<'_>,
    verb: &str,
    pin: &str,
    budget: &str,
) -> (Option<Step>, Refusals) {
    let node = fs_ir::sexpr::parse(&format!(
        "({verb} \"study.fsim\" :hash \"{pin}\" :budget {budget})",
    ))
    .unwrap();
    let mut refusals = Refusals {
        mode: OutputMode::Json,
        label: "snapshot-test".into(),
        stderr: String::new(),
        count: 0,
    };
    let step = binder.bind(&node, &mut refusals);
    (step, refusals)
}

fn captured(binder: &mut Binder<'_>, pin: &str) -> native_study::FileStudyStep {
    let (step, refusals) = bind(binder, pin, "1");
    assert_eq!(refusals.count, 0, "{}", refusals.stderr);
    let Some(Step::StudyFile(step)) = step else {
        panic!("bound study")
    };
    step
}

fn assert_physical_snapshot(source: &str, replacement: &str) {
    let fixture = Fixture::new(source);
    let pin = fs_blake3::hash_bytes(source.as_bytes()).to_hex();
    let mut binder = fixture.binder();
    let prepared = captured(&mut binder, &pin);
    assert!(
        !fixture.ledger.exists(),
        "binding must not execute or open the ledger"
    );

    // The ordinary command exercises the same producer and source-based routing.
    let expected = crate::study::study_path(
        &fixture.source,
        &fixture.root.join("direct.db"),
        Some("1"),
        OutputMode::Json,
    );
    let expected_json = JsonValue::parse(&expected.stdout)
        .unwrap_or_else(|error| panic!("{error:?}: {}", expected.stderr));
    let expected_receipt = expected_json
        .get("receipt")
        .unwrap_or_else(|| panic!("no physical study receipt: {}", expected.stderr));
    assert_eq!(
        expected_receipt
            .get("iterations_completed")
            .and_then(JsonValue::number_raw),
        Some("1"),
        "the regression must execute actual numerical work"
    );
    assert_ne!(source, replacement);
    std::fs::write(&fixture.source, replacement).unwrap();

    // A second clause on the same path keeps the first captured model.
    let repeated = captured(&mut binder, &pin);
    assert_eq!(prepared.source_hash(), repeated.source_hash());
    assert_eq!(binder.studies.len(), 2);
    let actual = prepared.run(&fixture.ledger, OutputMode::Json);
    assert_eq!(actual.exit_code, expected.exit_code, "{}", actual.stderr);
    let actual_json = JsonValue::parse(&actual.stdout).unwrap();
    let actual_receipt = actual_json.get("receipt").expect("physical receipt");
    for key in [
        "study_id",
        "source",
        "trace_hash",
        "iterations",
        "design",
        "report_json",
    ] {
        let expected = expected_receipt
            .str_field(key)
            .expect("retained physical artifact");
        assert_eq!(actual_receipt.str_field(key), Some(expected), "{key}");
    }
}

#[test]
fn g3_thermal_snapshot_ignores_later_file_edits_and_physics_names_in_metadata() {
    let source = thermal_source();
    let changed = source.replace(":radius 0.12", ":radius 0.08");
    assert_physical_snapshot(&source, &changed);
}

#[test]
fn g3_elasticity_snapshot_executes_the_original_load_after_file_replacement() {
    let source = elasticity_source();
    let changed = source.replace(":load-traction-pa 1000000.0", ":load-traction-pa 2000000.0");
    assert_physical_snapshot(&source, &changed);
}

#[test]
fn reused_snapshot_rechecks_source_pin_typed_seed_and_producer_budget() {
    let source = elasticity_source();
    let fixture = Fixture::new(&source);
    let pin = fs_blake3::hash_bytes(source.as_bytes()).to_hex();
    let mut binder = fixture.binder();
    captured(&mut binder, &pin);
    std::fs::rename(&fixture.source, fixture.root.join("moved.fsim")).unwrap();
    captured(&mut binder, &pin);
    let retained = binder.studies.len();
    let wrong = fs_blake3::hash_bytes(b"unreviewed study").to_hex();
    for (hash, seed, budget, code) in [
        (wrong.as_str(), 1337, "1", "frankenscript-study-hash"),
        (pin.as_str(), 1338, "1", "frankenscript-explicit-seed"),
        (pin.as_str(), 1337, "257", "frankenscript-study-budget"),
    ] {
        binder.seed = Some(seed);
        let (step, refusals) = bind(&mut binder, hash, budget);
        assert!(step.is_none());
        assert!(refusals.stderr.contains(code), "{}", refusals.stderr);
        assert_eq!(binder.studies.len(), retained);
        assert!(!fixture.ledger.exists());
    }
}

#[test]
fn g4_invalid_later_physics_or_budget_refuses_before_the_first_program_step() {
    let source = elasticity_source();
    for bad_physics in [true, false] {
        let fixture = Fixture::new(&source);
        let bad_source = if bad_physics {
            source.replace(
                ":youngs-modulus-pa 70000000000.0",
                ":youngs-modulus-pa -1.0",
            )
        } else {
            source.clone()
        };
        std::fs::write(fixture.root.join("second.fsim"), bad_source).unwrap();
        let budget = if bad_physics { 1 } else { 257 };
        let program = fixture.root.join("program.fs");
        std::fs::write(
            &program,
            format!(
                "(study \"atomic-admission\" (seed 0x539)
             (versions (constellation :lock \"2026-07\"))
             (budget (wall 600s) (mem 1024MiB))
             (capability :cores 1 :mem 1024MiB :wall 600s :ops (study.*))
             (study.run \"study.fsim\" :budget 1)
             (study.run \"second.fsim\" :budget {budget}))"
            ),
        )
        .unwrap();
        let output = run_program_path(&program, &fixture.ledger, OutputMode::Json);
        assert_eq!(output.exit_code, exit::REFUSED, "{}", output.stderr);
        let code = if bad_physics {
            "frankenscript-study-input"
        } else {
            "frankenscript-study-budget"
        };
        assert!(output.stderr.contains(code), "{}", output.stderr);
        assert!(
            !fixture.ledger.exists(),
            "a later admission refusal must prevent the first solve"
        );
    }
}

#[test]
fn g1_ascent_multistage_program_matches_direct_thermal_and_elasticity_producers() {
    let thermal = thermal_source();
    let elasticity = elasticity_source();
    let fixture = Fixture::new(&thermal);
    let elastic_path = fixture.root.join("elasticity.fsim");
    std::fs::write(&elastic_path, &elasticity).unwrap();
    let program = fixture.root.join("program.fs");
    let pin = fs_blake3::hash_bytes(elasticity.as_bytes()).to_hex();
    std::fs::write(
        &program,
        format!(
            "(study \"two-producers\" (seed 0x539)
         (versions (constellation :lock \"2026-07\"))
         (budget (wall 1200s) (mem 2048MiB))
         (capability :cores 1 :mem 2048MiB :wall 1200s :ops (study.* ascent.*))
         (study.run \"study.fsim\" :budget 1)
         (ascent.optimize \"elasticity.fsim\" :hash \"{pin}\" :budget 1))"
        ),
    )
    .unwrap();
    let direct_outputs = [&fixture.source, &elastic_path].map(|path| {
        crate::study::study_path(
            path,
            &fixture.root.join("direct.db"),
            Some("1"),
            OutputMode::Json,
        )
    });
    assert_eq!(
        direct_outputs[0].exit_code,
        exit::SUCCESS,
        "the first producer must complete to reach optimization: {}",
        direct_outputs[0].stderr
    );
    let actual = run_program_path(&program, &fixture.ledger, OutputMode::Json);
    // A single elasticity update can leave the physical volume constraint
    // unmet. The program must preserve that producer outcome and its artifacts.
    assert_eq!(
        actual.exit_code, direct_outputs[1].exit_code,
        "{}\n{}",
        actual.stdout, actual.stderr
    );
    let actual = JsonValue::parse(&actual.stdout).unwrap();
    let steps = actual.get("steps").and_then(JsonValue::as_array).unwrap();
    assert_eq!(steps.len(), 2);
    for ((step, direct), verb) in steps
        .iter()
        .zip(&direct_outputs)
        .zip(["study.run", "ascent.optimize"])
    {
        assert_eq!(step.str_field("verb"), Some(verb));
        assert_eq!(
            step.get("exit").and_then(JsonValue::as_f64),
            Some(f64::from(direct.exit_code)),
            "{verb}: exit"
        );
        let direct = JsonValue::parse(&direct.stdout).unwrap();
        assert_eq!(
            step.path(&["result", "status"]).and_then(JsonValue::as_str),
            direct.str_field("status"),
            "{verb}: status"
        );
        let expected = direct.get("receipt").unwrap();
        let received = step.path(&["result", "receipt"]).unwrap();
        assert_eq!(
            received.str_field("status"),
            expected.str_field("status"),
            "{verb}: numerical receipt status"
        );
        assert_eq!(
            received
                .get("iterations_completed")
                .and_then(JsonValue::number_raw),
            Some("1"),
            "each stage must perform a numerical iteration"
        );
        for key in [
            "study_id",
            "source",
            "trace_hash",
            "iterations",
            "design",
            "report_json",
        ] {
            let digest = expected.str_field(key).expect("direct numerical artifact");
            assert_eq!(received.str_field(key), Some(digest), "{verb}: {key}");
        }
    }
}

#[test]
fn g4_catalog_only_flux_and_generic_ascent_refuse_before_prior_stages_publish() {
    for (unsupported, code) in [
        (
            "(flux.free-surface-lbm vessel fluid schedule)",
            "frankenscript-not-executable",
        ),
        (
            "(ascent.optimize (min (mass bracket)) :over (thickness) :method (lbfgs :m 17) :until (grad-norm 1e-5) :emit (ledger report))",
            "frankenscript-argument",
        ),
    ] {
        let fixture = Fixture::new(&thermal_source());
        let program = fixture.root.join("program.fs");
        std::fs::write(
            &program,
            format!(
                "(study \"atomic-operator-admission\" (seed 0x539)
             (versions (constellation :lock \"2026-07\"))
             (budget (wall 1200s) (mem 2048MiB))
             (capability :cores 1 :mem 2048MiB :wall 1200s :ops (study.* ascent.* flux.*))
             (study.run \"study.fsim\" :budget 1)
             {unsupported})"
            ),
        )
        .unwrap();
        let output = run_program_path(&program, &fixture.ledger, OutputMode::Json);
        assert_eq!(output.exit_code, exit::REFUSED, "{}", output.stderr);
        assert!(output.stderr.contains(code), "{}", output.stderr);
        if unsupported.starts_with("(ascent.optimize") {
            assert!(output.stderr.contains("study.fsim"), "{}", output.stderr);
        }
        assert!(
            !fixture.ledger.exists(),
            "a later unsupported operator must prevent all publication"
        );
    }
}

#[test]
fn g3_ascent_reuses_pinned_snapshot_and_rechecks_each_declared_allowance() {
    let source = thermal_source();
    let fixture = Fixture::new(&source);
    let pin = fs_blake3::hash_bytes(source.as_bytes()).to_hex();
    let mut binder = fixture.binder();
    let first = captured(&mut binder, &pin);
    let changed = source.replace(":radius 0.12", ":radius 0.08");
    assert_ne!(changed, source);
    std::fs::write(&fixture.source, &changed).unwrap();
    let (step, refusals) = bind_verb(&mut binder, "ascent.optimize", &pin, "1");
    assert_eq!(refusals.count, 0, "{}", refusals.stderr);
    let Some(Step::Optimize(step)) = step else {
        panic!("bound optimization")
    };
    assert_eq!(step.source_hash(), first.source_hash());
    assert!(!fixture.ledger.exists());
    let expected = first.run(&fixture.root.join("original.db"), OutputMode::Json);
    let actual = step.run(&fixture.ledger, OutputMode::Json);
    assert_eq!(actual.exit_code, exit::SUCCESS, "{}", actual.stderr);
    let expected = JsonValue::parse(&expected.stdout).unwrap();
    let actual = JsonValue::parse(&actual.stdout).unwrap();
    for key in ["study_id", "trace_hash", "design", "report_json"] {
        let digest = expected
            .path(&["receipt", key])
            .and_then(JsonValue::as_str)
            .expect("retained numerical artifact");
        assert_eq!(
            actual.path(&["receipt", key]).and_then(JsonValue::as_str),
            Some(digest),
            "{key}"
        );
    }
    let changed_pin = fs_blake3::hash_bytes(changed.as_bytes()).to_hex();
    for (hash, budget, code) in [
        (changed_pin.as_str(), "1", "frankenscript-study-hash"),
        (pin.as_str(), "0", "frankenscript-argument"),
        (pin.as_str(), "257", "frankenscript-study-budget"),
    ] {
        let (step, refusals) = bind_verb(&mut binder, "ascent.optimize", hash, budget);
        assert!(step.is_none());
        assert!(refusals.stderr.contains(code), "{}", refusals.stderr);
    }
}

#[test]
fn ascent_refuses_uncertainty_instead_of_mislabeling_it_as_optimization() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("examples/studies/srm1453_slab_uq.fsim");
    let source = std::fs::read(&path).unwrap();
    let fixture = Fixture::new(&thermal_source());
    let mut binder = fixture.binder();
    binder.base = path.parent().unwrap().to_path_buf();
    binder.seed = Some(0x111204);
    let node = fs_ir::sexpr::parse(&format!(
        "(ascent.optimize \"srm1453_slab_uq.fsim\" :hash \"{}\")",
        fs_blake3::hash_bytes(&source).to_hex(),
    ))
    .unwrap();
    let mut refusals = Refusals {
        mode: OutputMode::Json,
        label: "optimization-capability".into(),
        stderr: String::new(),
        count: 0,
    };
    assert!(binder.bind(&node, &mut refusals).is_none());
    assert!(
        refusals.stderr.contains("frankenscript-optimization"),
        "{}",
        refusals.stderr
    );
    assert!(!fixture.ledger.exists());
}

#[cfg(feature = "sdf3-study")]
#[test]
fn sdf3_snapshot_retains_owned_geometry_loads_and_original_source_pin() {
    let source = include_str!("../../../../examples/marquee/bracket-3d-adaptive.fsim");
    let fixture = Fixture::new(source);
    let pin = fs_blake3::hash_bytes(source.as_bytes()).to_hex();
    let mut binder = fixture.binder();
    let first = captured(&mut binder, &pin);
    std::fs::rename(&fixture.source, fixture.root.join("moved-3d.fsim")).unwrap();
    let second = captured(&mut binder, &pin);
    assert_eq!(first.source_hash(), second.source_hash());
    assert!(!fixture.ledger.exists());
}
