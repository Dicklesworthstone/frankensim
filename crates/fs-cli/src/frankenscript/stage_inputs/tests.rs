use super::*;
use crate::json_read::JsonValue;
use std::sync::atomic::{AtomicU64, Ordering};

fn directory() -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let path = std::env::temp_dir().join(format!(
            "fs-script-inputs-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => return path,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("fixture: {e}"),
        }
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn result(output: CommandOutput) -> JsonValue {
    assert_eq!(output.exit_code, exit::SUCCESS, "{}", output.stderr);
    JsonValue::parse(&output.stdout).unwrap()
}

#[test]
fn import_and_solve_consume_bound_project_geometry_and_material_bytes() {
    let dir = directory();
    let project = dir.join("project.fsim");
    let geometry = dir.join("heatsink.stl");
    let material = dir.join("aluminum.fsmcdpk");
    for (from, to) in [
        ("examples/heatsink-fan/heatsink-fan.fsim", &project),
        ("examples/heatsink-fan/heatsink.stl", &geometry),
        ("data/reference-project/aa6061.fsmcdpk", &material),
    ] {
        std::fs::copy(root().join(from), to).unwrap();
    }
    let direct_ledger = dir.join("direct.db");
    let snapshot_ledger = dir.join("snapshot.db");
    let mut command = ImportCommand {
        project: project.clone(),
        sources: vec![geometry.clone()],
        ledger: direct_ledger.clone(),
        unit: "m".into(),
        policy: crate::ImportPolicy::Mesh { max_hole_edges: 0 },
    };
    let direct_import = result(crate::import_path(&command, OutputMode::Json));
    let declared = vec![(CardPackKind::Material, material.clone())];
    let direct = result(crate::run_workflow_path(
        &project,
        &direct_ledger,
        &declared,
        OutputMode::Json,
    ));

    let budget = InputBudget::new(Some(128 * 1024 * 1024));
    let mut snapshots = Snapshots::new(budget.clone());
    let model = snapshots.project(&project, OutputMode::Json).unwrap();
    assert_eq!(
        budget.used(),
        std::fs::metadata(&project).unwrap().len() + model.canonical.len() as u64
    );
    command.ledger = snapshot_ledger.clone();
    let import = snapshots
        .import(command, Rc::clone(&model), OutputMode::Json)
        .unwrap();
    let solve = snapshots
        .solve(
            project.clone(),
            Rc::clone(&model),
            &declared,
            OutputMode::Json,
        )
        .unwrap();
    let hashes = snapshots.identities();
    assert_eq!(hashes.len(), 3);
    for path in [&project, &geometry, &material] {
        std::fs::write(path, b"replaced after binding").unwrap();
    }
    let used = budget.used();
    let repeated = snapshots.project(&project, OutputMode::Json).unwrap();
    assert!(Rc::ptr_eq(&model, &repeated));
    assert_eq!(budget.used(), used);
    assert_eq!(snapshots.identities(), hashes);
    let actual_import = result(import.run(OutputMode::Json));
    assert_eq!(
        direct_import.str_field("summary_artifact"),
        actual_import.str_field("summary_artifact")
    );
    assert!(actual_import.str_field("summary_artifact").is_some());
    let actual = result(solve.run(&snapshot_ledger, true, OutputMode::Json));
    for key in ["run", "report_content_hash", "package_root"] {
        assert_eq!(actual.str_field(key), direct.str_field(key), "{key}");
        assert!(
            actual.str_field(key).is_some(),
            "a real producer must publish {key}"
        );
    }
}

#[test]
fn assembly_executes_retained_source_and_cards_after_both_paths_change() {
    let dir = directory();
    let path = dir.join("assembly.fsim");
    let card = dir.join("steel.fsmcdpk");
    std::fs::copy(
        root().join("examples/assemblies/thermo_mech_slider.fsim"),
        &path,
    )
    .unwrap();
    std::fs::copy(
        root().join("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"),
        &card,
    )
    .unwrap();
    let mut snapshots = Snapshots::new(InputBudget::new(Some(128 * 1024 * 1024)));
    let bytes = snapshots
        .bytes(&path, crate::MAX_PROJECT_BYTES, OutputMode::Json)
        .unwrap();
    let declared = vec![(CardPackKind::Material, card.clone())];
    let cards = snapshots.cards(&declared, OutputMode::Json).unwrap();
    let direct = result(crate::assembly_run::cli::run_assembly_bytes(
        &path,
        &bytes,
        &dir.join("direct.db"),
        &declared,
        crate::AssemblyAnalysisMode::Transient,
        OutputMode::Json,
    ));
    std::fs::write(&path, b"changed assembly").unwrap();
    std::fs::write(&card, b"changed material").unwrap();
    assert!(Rc::ptr_eq(
        &cards,
        &snapshots.cards(&declared, OutputMode::Json).unwrap()
    ));
    let actual = result(crate::assembly_run::cli::run_assembly_prepared(
        &path,
        &bytes,
        &dir.join("snapshot.db"),
        &cards,
        crate::AssemblyAnalysisMode::Transient,
        OutputMode::Json,
    ));
    for key in ["run", "plan_hash", "report_content_hash", "package_root"] {
        assert_eq!(actual.str_field(key), direct.str_field(key), "{key}");
        assert!(
            actual.str_field(key).is_some(),
            "a real producer must publish {key}"
        );
    }
}

#[test]
fn one_shared_input_allowance_counts_new_snapshots_once_and_refused_charges_never_spend() {
    let dir = directory();
    let first = dir.join("first");
    let second = dir.join("second");
    std::fs::write(&first, b"12345678").unwrap();
    std::fs::write(&second, b"12345").unwrap();
    let budget = InputBudget::new(Some(64));
    let mut snapshots = Snapshots::new(budget.clone());
    budget.charge(4).unwrap(); // A native study shares this same allowance.
    let retained = snapshots.bytes(&first, 8, OutputMode::Json).unwrap();
    assert_eq!(budget.used(), 12);
    std::fs::rename(&first, dir.join("moved")).unwrap();
    assert!(Rc::ptr_eq(
        &retained,
        &snapshots.bytes(&first, 8, OutputMode::Json).unwrap()
    ));
    assert!(snapshots.bytes(&first, 7, OutputMode::Json).is_err());
    assert!(snapshots.bytes(&second, 5, OutputMode::Json).is_err());
    assert!(budget.charge(5).is_err());
    assert_eq!(budget.used(), 12);
    budget.charge(4).unwrap();
    assert_eq!(budget.remaining(), 0);
}
