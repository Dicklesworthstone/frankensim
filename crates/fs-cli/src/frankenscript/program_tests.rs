//! Program planning, numerical stage composition, and committed continuation.
use super::*;
use crate::json_read::JsonValue;
use std::sync::atomic::{AtomicU64, Ordering};

struct Fixture {
    root: PathBuf,
    program: PathBuf,
    source: String,
}

impl Fixture {
    fn new(tail: &str, memory_mib: u64) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = loop {
            let root = std::env::temp_dir().join(format!(
                "fs-script-program-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&root) {
                Ok(()) => break root,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("fixture: {e}"),
            }
        };
        let source = include_str!("../../../../examples/marquee/thermal-2d.fsim")
            .replace(":mesh-level 4", ":mesh-level 3")
            .replace(":max-iterations 8", ":max-iterations 1")
            .replace(":steps 8", ":steps 1");
        std::fs::write(root.join("first.fsim"), &source).unwrap();
        std::fs::write(
            root.join("second.fsim"),
            source.replace(":radius 0.12", ":radius 0.11"),
        )
        .unwrap();
        let program = root.join("program.fs");
        std::fs::write(
            &program,
            format!(
                "(study \"program-continuation\" (seed 0x539)
             (versions (constellation :lock \"2026-07\"))
             (budget (wall 1200s) (mem {memory_mib}MiB))
             (capability :cores 1 :mem {memory_mib}MiB :wall 1200s :ops (study.* ascent.* flux.*))
             (study.run \"first.fsim\" :budget 1)
             {tail})"
            ),
        )
        .unwrap();
        Self {
            root,
            program,
            source,
        }
    }

    fn ledger(&self, name: &str) -> PathBuf {
        self.root.join(format!("{name}.db"))
    }

    fn invoke(&self, ledger: &Path, options: ProgramOptions) -> CommandOutput {
        let mut arguments = vec![
            "--json".to_owned(),
            "run".to_owned(),
            self.program.to_string_lossy().into_owned(),
            ledger.to_string_lossy().into_owned(),
        ];
        if let Some(steps) = options.steps {
            arguments.extend(["--steps".to_owned(), steps.to_string()]);
        }
        if let Some(resume) = options.resume {
            arguments.extend(["--resume".to_owned(), resume]);
        }
        crate::run(arguments)
    }
}

fn json(output: CommandOutput) -> JsonValue {
    assert_eq!(
        output.exit_code,
        exit::SUCCESS,
        "{}\n{}",
        output.stdout,
        output.stderr
    );
    JsonValue::parse(&output.stdout).unwrap()
}

fn steps(value: &JsonValue) -> &[JsonValue] {
    value
        .get("steps")
        .and_then(JsonValue::as_array)
        .expect("program stage results")
}

fn op_count(path: &Path) -> u64 {
    fs_ledger::Ledger::open(path.to_str().unwrap())
        .unwrap()
        .table_count("ops")
        .unwrap()
}

#[test]
fn aggregate_wall_exhaustion_stops_the_missing_suffix_and_survives_resume() {
    let fixture = Fixture::new(
        "(ascent.optimize \"second.fsim\" :budget 1) (study.run \"first.fsim\" :budget 1)",
        2048,
    );
    let ledger = fixture.ledger("wall-budget");
    let tick = std::cell::Cell::new(0_usize);
    // Execute real numerical producers while controlling only the program
    // accounting clock: each completed stage costs 700 s of the 1200 s grant.
    let clock = || {
        let index = tick.get();
        tick.set(index + 1);
        [0.0, 700.0, 700.0, 1400.0][index]
    };
    let stopped = program_path_with_clock(
        &fixture.program,
        &ledger,
        OutputMode::Json,
        &ProgramOptions::default(),
        false,
        &clock,
    );
    assert_eq!(stopped.exit_code, exit::BUDGET, "{}", stopped.stderr);
    assert!(stopped.stderr.contains("frankenscript-program-wall"));
    let stopped = JsonValue::parse(&stopped.stdout).unwrap();
    assert_eq!(steps(&stopped).len(), 2, "the third producer must not run");
    assert_eq!(stopped.f64_field("consumed_wall_s"), Some(1400.0));
    let operations = op_count(&ledger);
    let resumed = fixture.invoke(
        &ledger,
        ProgramOptions {
            steps: None,
            resume: Some(stopped.str_field("run_id").unwrap().to_owned()),
        },
    );
    assert_eq!(resumed.exit_code, exit::BUDGET, "{}", resumed.stderr);
    let resumed = JsonValue::parse(&resumed.stdout).unwrap();
    assert_eq!(steps(&resumed), steps(&stopped));
    assert_eq!(resumed.f64_field("consumed_wall_s"), Some(1400.0));
    assert_eq!(resumed.f64_field("steps_executed"), Some(0.0));
    assert_eq!(op_count(&ledger), operations);
}

#[test]
fn public_plan_and_run_refuse_a_late_catalog_only_operator_before_publication() {
    let fixture = Fixture::new("(flux.free-surface-lbm vessel fluid schedule)", 2048);
    let ledger = fixture.ledger("refused");
    let planned = crate::run(vec![
        "--json".into(),
        "plan".into(),
        fixture.program.to_string_lossy().into_owned(),
    ]);
    let executed = crate::run(vec![
        "--json".into(),
        "run".into(),
        fixture.program.to_string_lossy().into_owned(),
        ledger.to_string_lossy().into_owned(),
    ]);
    for output in [&planned, &executed] {
        assert_eq!(output.exit_code, exit::REFUSED, "{}", output.stderr);
        assert!(
            output.stderr.contains("frankenscript-not-executable"),
            "{}",
            output.stderr
        );
        assert!(
            output.stderr.contains("flux.free-surface-lbm"),
            "{}",
            output.stderr
        );
    }
    assert_eq!(
        planned
            .stderr
            .replace("\"command\":\"plan\"", "\"command\":\"run\""),
        executed.stderr
    );
    assert!(
        !ledger.exists(),
        "a later unsupported operator must prevent the first producer"
    );
}

#[test]
fn planning_binds_both_numerical_stages_without_opening_a_ledger() {
    let fixture = Fixture::new("(ascent.optimize \"second.fsim\" :budget 1)", 2048);
    let result = json(plan_program_path(&fixture.program, OutputMode::Json));
    assert_eq!(result.str_field("command"), Some("plan"));
    assert_eq!(result.str_field("status"), Some("planned"));
    assert_eq!(
        result.get("steps_planned").and_then(JsonValue::number_raw),
        Some("2")
    );
    let stages = result.get("stages").and_then(JsonValue::as_array).unwrap();
    assert_eq!(
        stages.iter().map(JsonValue::as_str).collect::<Vec<_>>(),
        vec![Some("study.run"), Some("ascent.optimize")]
    );
    assert!(steps(&result).is_empty());
    assert!(
        std::fs::read_dir(&fixture.root).unwrap().all(|entry| entry
            .unwrap()
            .path()
            .extension()
            .and_then(|s| s.to_str())
            != Some("db"))
    );
}

#[test]
fn committed_boundary_resume_matches_uninterrupted_physics_and_never_repeats_completed_effects() {
    let fixture = Fixture::new("(ascent.optimize \"second.fsim\" :budget 1)", 2048);
    let uninterrupted =
        json(fixture.invoke(&fixture.ledger("uninterrupted"), ProgramOptions::default()));
    assert_eq!(uninterrupted.str_field("status"), Some("completed"));
    let ledger = fixture.ledger("continued");
    let prefix = json(fixture.invoke(
        &ledger,
        ProgramOptions {
            steps: Some(1),
            resume: None,
        },
    ));
    assert_eq!(prefix.str_field("status"), Some("paused"));
    assert_eq!(steps(&prefix).len(), 1);
    let run = prefix
        .str_field("run_id")
        .expect("program continuation identity")
        .to_string();
    assert!(run.starts_with("program-"));
    let resumed = json(fixture.invoke(
        &ledger,
        ProgramOptions {
            steps: None,
            resume: Some(run.clone()),
        },
    ));
    assert_eq!(resumed.str_field("status"), Some("completed"));
    assert_eq!(steps(&resumed).len(), 2);
    assert_eq!(
        steps(&resumed)[0],
        steps(&prefix)[0],
        "a committed result is restored exactly"
    );
    for (actual, expected) in steps(&resumed).iter().zip(steps(&uninterrupted)) {
        assert_eq!(actual.str_field("verb"), expected.str_field("verb"));
        let actual = actual
            .path(&["result", "receipt"])
            .expect("numerical receipt");
        let expected = expected
            .path(&["result", "receipt"])
            .expect("numerical receipt");
        assert_eq!(
            actual
                .get("iterations_completed")
                .and_then(JsonValue::number_raw),
            Some("1")
        );
        for key in [
            "study_id",
            "source",
            "trace_hash",
            "iterations",
            "design",
            "report_json",
        ] {
            assert!(
                actual.str_field(key).is_some(),
                "the real producer must retain {key}"
            );
            assert_eq!(actual.str_field(key), expected.str_field(key), "{key}");
        }
    }
    let count = op_count(&ledger);
    let repeated = json(fixture.invoke(
        &ledger,
        ProgramOptions {
            steps: None,
            resume: Some(run),
        },
    ));
    assert_eq!(steps(&repeated), steps(&resumed));
    assert_eq!(
        repeated.get("consumed_wall_s"),
        resumed.get("consumed_wall_s")
    );
    assert!(
        repeated.get("consumed_wall_s").is_some(),
        "aggregate consumption is retained"
    );
    assert_eq!(
        op_count(&ledger),
        count,
        "completed replay must not publish new operations"
    );
}

#[test]
fn continuation_rejects_changed_source_or_program_without_spending_the_committed_prefix() {
    let fixture = Fixture::new("(ascent.optimize \"second.fsim\" :budget 1)", 2048);
    let ledger = fixture.ledger("identity");
    let prefix = json(fixture.invoke(
        &ledger,
        ProgramOptions {
            steps: Some(1),
            resume: None,
        },
    ));
    let run = prefix.str_field("run_id").unwrap().to_string();
    let count = op_count(&ledger);
    std::fs::write(
        fixture.root.join("first.fsim"),
        fixture.source.replace(":radius 0.12", ":radius 0.13"),
    )
    .unwrap();
    let changed_source = fixture.invoke(
        &ledger,
        ProgramOptions {
            steps: None,
            resume: Some(run.clone()),
        },
    );
    assert_eq!(
        changed_source.exit_code,
        exit::REFUSED,
        "{}",
        changed_source.stderr
    );
    assert!(
        changed_source.stderr.contains("frankenscript-continuation"),
        "{}",
        changed_source.stderr
    );
    assert_eq!(op_count(&ledger), count);
    std::fs::write(fixture.root.join("first.fsim"), &fixture.source).unwrap();
    let original = std::fs::read_to_string(&fixture.program).unwrap();
    std::fs::write(
        &fixture.program,
        original.replace("program-continuation", "changed-program"),
    )
    .unwrap();
    let changed_program = fixture.invoke(
        &ledger,
        ProgramOptions {
            steps: None,
            resume: Some(run),
        },
    );
    assert_eq!(
        changed_program.exit_code,
        exit::REFUSED,
        "{}",
        changed_program.stderr
    );
    assert!(
        changed_program
            .stderr
            .contains("frankenscript-continuation"),
        "{}",
        changed_program.stderr
    );
    assert_eq!(op_count(&ledger), count);
}

#[test]
fn program_memory_includes_all_retained_inputs_beside_the_largest_stage_workspace() {
    let fixture = Fixture::new("(ascent.optimize \"second.fsim\" :budget 1)", 1024);
    let ledger = fixture.ledger("memory");
    for output in [
        plan_program_path(&fixture.program, OutputMode::Json),
        fixture.invoke(&ledger, ProgramOptions::default()),
    ] {
        assert_eq!(output.exit_code, exit::REFUSED, "{}", output.stderr);
        assert!(
            output.stderr.contains("frankenscript-program-memory"),
            "{}",
            output.stderr
        );
    }
    assert!(!ledger.exists());
}
