//! Real-binary, no-mock end-to-end tests for `.11.7` Stage 3 and `.11.10`
//! Stage 1b: `frankensim run <assembly>`, `frankensim run --resume`,
//! `frankensim explain`, FrankenScript `(assembly.run …)` with `:hash` pin
//! enforcement, unchanged legacy `run <project>` and `run <program.fs>` paths,
//! heatsink bit-for-bit identity, and existing-table structured refusal codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use fs_blake3::{hash_bytes, hash_domain};
use fs_cli::{
    AssemblyAnalysisMode, AssemblyCancelPlan, AssemblyStage, CardPackKind, CardPackSet,
    RawCardPack, exit, run_assembly,
};
use fs_ledger::{EdgeRole, Ledger};
use fs_package::EvidencePackage;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};

mod heatsink_golden;

const SLIDER_FSIM: &str = include_str!("../../../examples/assemblies/thermo_mech_slider.fsim");
const TWO_BODY_FSIM: &str = include_str!("../../../examples/assemblies/two_body_conduction.fsim");
const NONMATCHING_FSIM: &str =
    include_str!("../../../examples/assemblies/nonmatching_thermal_pair.fsim");

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("fs-cli-s3-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn bin_run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("spawn frankensim binary")
}

fn s(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).expect("UTF-8")
}

fn jstr<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":\"");
    json.split(&needle)
        .nth(1)
        .and_then(|r| r.split('"').next())
        .unwrap_or_else(|| panic!("missing `{key}` in {json}"))
}

fn field<'a>(value: &'a JsonValue, key: &str) -> &'a JsonValue {
    let JsonValue::Object(fields) = value else {
        panic!("expected an object containing {key}");
    };
    &fields[key]
}

fn run_slider_binary(project: &Path, ledger: &Path) -> String {
    let steel =
        repo_path("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let out = bin_run(&[
        "--json",
        "run",
        project.to_str().unwrap(),
        ledger.to_str().unwrap(),
        "--materials",
        steel.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}: {}",
        project.display(),
        s(&out.stderr)
    );
    let result = s(&out.stdout);
    assert_eq!(jstr(&result, "kind"), "assembly");
    assert_eq!(jstr(&result, "status"), "completed");
    assert_eq!(jstr(&result, "checker"), "pass");
    assert!(result.contains("\"stages_completed\":6"), "{result}");
    result
}

#[test]
fn binary_assembly_preserves_evidence_across_root_trivia_and_json() {
    let dir = scratch_dir("assembly_root_trivia");
    let plain = run_slider_binary(
        &repo_path("examples/assemblies/thermo_mech_slider.fsim"),
        &dir.join("plain.db"),
    );
    let ast = fs_ir::sexpr::parse(SLIDER_FSIM).unwrap();
    let cases = [
        (
            "comment_before_head.fsim",
            SLIDER_FSIM.replacen("(assembly", "(; before head\r\nassembly", 1),
        ),
        (
            "comment_after_head.fsim",
            SLIDER_FSIM.replacen("(assembly", "(assembly; after head\n", 1),
        ),
        (
            "long_comment.fsim",
            format!(";{}\n{SLIDER_FSIM}", "a".repeat(65_536)),
        ),
        ("isomorphic.json", fs_ir::json::print_checked(&ast).unwrap()),
    ];
    for (name, source) in cases {
        let path = dir.join(name);
        std::fs::write(&path, source).unwrap();
        let actual = run_slider_binary(&path, &path.with_extension("db"));
        for key in ["run", "plan_hash", "report_content_hash", "package_root"] {
            assert_eq!(jstr(&actual, key), jstr(&plain, key), "{name}: {key}");
        }
    }
}

#[test]
fn binary_assembly_preserves_distinct_probe_and_requirement_claims() {
    let dir = scratch_dir("assembly_claim_labels");
    let project = dir.join("labels.fsim");
    let ledger_path = dir.join("labels.db");
    let clauses = SLIDER_FSIM.trim_end().strip_suffix(')').unwrap();
    let source = format!(
        r#"{clauses}
  (probe "slider temp" :kind thermocouple :target "slider"
    :sample-rate 1000Hz :time-constant 0.005s)
  (requirement "temp limit" :probe "slider temp" :stat max :relation at-most :limit 300K)
)"#
    );
    std::fs::write(&project, source).unwrap();
    let result = run_slider_binary(&project, &ledger_path);
    let ledger = Ledger::open(ledger_path.to_str().unwrap()).unwrap();
    let ops = ledger.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap();
    let package_hash = ops
        .into_iter()
        .flat_map(|op| ledger.op_artifact_edges_bounded(op, 64).unwrap().edges)
        .find_map(|edge| {
            let info = ledger.artifact_info(&edge.artifact).unwrap()?;
            (edge.role == EdgeRole::Out && info.kind == "assembly-evidence-package")
                .then_some(edge.artifact)
        })
        .expect("retained package artifact");
    let package_json = s(&ledger.get_artifact(&package_hash).unwrap().unwrap());
    let package = EvidencePackage::from_json(&package_json).unwrap();
    let checked = fs_checker::check(&package);
    assert!(checked.passed());
    assert_eq!(
        checked.merkle_root().to_hex(),
        jstr(&result, "package_root")
    );
    let ids: Vec<_> = package
        .declared_claims_unverified()
        .iter()
        .map(fs_package::Claim::id)
        .collect();
    assert!(ids.contains(&"probe.slider_temp"));
    assert!(ids.contains(&"requirement.temp_limit"));
    assert!(
        ids.contains(&format!("probe-encoded.{}", hash_bytes(b"slider temp").to_hex()).as_str())
    );
    assert!(
        ids.contains(
            &format!("requirement-encoded.{}", hash_bytes(b"temp limit").to_hex()).as_str()
        )
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn binary_runs_three_assemblies_explains_and_resumes_interrupted_run() {
    let dir = scratch_dir("assemblies");
    let steel =
        repo_path("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let alum = repo_path("examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let atkins = repo_path("examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk");
    let sp = repo_path("examples/assemblies/thermo_mech_slider.fsim");
    let tp = repo_path("examples/assemblies/two_body_conduction.fsim");
    let op = repo_path("examples/assemblies/forced_oscillator.fsim");
    let ledger_p = dir.join("assemblies.db");
    let (lstr, steel_s) = (ledger_p.to_str().unwrap(), steel.to_str().unwrap());

    // 1. Assembly 1 (transient) + explain
    let out1 = bin_run(&[
        "--json",
        "run",
        sp.to_str().unwrap(),
        lstr,
        "--materials",
        steel_s,
    ]);
    assert_eq!(
        out1.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&out1.stderr)
    );
    let j1 = s(&out1.stdout);
    assert!(j1.contains("\"kind\":\"assembly\"") && j1.contains("\"status\":\"completed\""));
    assert!(j1.contains("\"stages_completed\":6") && j1.contains("\"checker\":\"pass\""));
    let (run1, plan1) = (jstr(&j1, "run"), jstr(&j1, "plan_hash"));
    assert_eq!(plan1.len(), 64);

    let exp1 = bin_run(&["--json", "explain", run1, lstr]);
    assert_eq!(
        exp1.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&exp1.stderr)
    );
    let ej1 = s(&exp1.stdout);
    assert_eq!(jstr(&ej1, "plan_hash"), plan1);
    assert!(
        ej1.contains("frankensim.lowering_receipt.v1")
            && ej1.contains("frankensim.window_ledger.v1")
    );
    assert!(ej1.contains("\"causalization_audit\":{"));
    let ps = "\"probe_series\":{\"schema\":\"frankensim.cli.assembly-probe-series.v1\"";
    assert!(ej1.contains(ps) && ej1.contains("\"name\":\"slider_temp\""));
    assert!(
        ej1.contains("\"qoi_budget\":{\"schema\":\"frankensim.cli.assembly-qoi-budget.v1\"")
            && ej1.contains("\"id\":\"temp_limit\"")
            && ej1.contains("\"outcome\":\"indeterminate\"")
            && ej1.contains("unstated card uncertainty")
    );
    let txt1 = s(&bin_run(&["explain", run1, lstr]).stdout);
    assert!(
        txt1.contains("probe_series_present=true")
            && txt1.contains("qoi_budget_present=true")
            && txt1.contains("requirement=temp_limit")
            && txt1.contains("value=NO-DATA")
    );

    // 2. Real-binary `run --resume` completes an interrupted run on disk.
    let partial_p = dir.join("partial.db");
    let partial_lstr = partial_p.to_str().unwrap();
    let partial_run_id = {
        let ledger = Ledger::open(partial_lstr).unwrap();
        let packs = CardPackSet::admit(vec![RawCardPack {
            kind: CardPackKind::Material,
            source: steel_s.into(),
            bytes: std::fs::read(&steel).unwrap(),
            expect: None,
        }])
        .unwrap();
        let mut t = 0.0;
        let err = run_assembly(
            &ledger,
            SLIDER_FSIM.as_bytes(),
            &packs,
            AssemblyAnalysisMode::Transient,
            &mut || {
                t += 0.1;
                t
            },
            AssemblyCancelPlan {
                cancel_pre_publish: Some(AssemblyStage::Plan),
                cancel_after: None,
            },
        )
        .unwrap_err();
        assert_eq!((err.code, err.stage), ("cli-solve-cancelled", Some("plan")));
        err.run.expect("cancelled prefix must carry run id")
    };
    let res = bin_run(&["--json", "run", "--resume", &partial_run_id, partial_lstr]);
    assert_eq!(
        res.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&res.stderr)
    );
    let rj = s(&res.stdout);
    assert!(rj.contains("\"status\":\"completed\"") && rj.contains("\"stages_completed\":6"));
    assert_eq!((jstr(&rj, "run"), jstr(&rj, "plan_hash")), (run1, plan1));
    for key in ["report_content_hash", "package_root"] {
        assert_eq!(jstr(&rj, key), jstr(&j1, key), "resumed {key}");
    }
    // G5: reopen the resumed ledger in another process and compare the whole
    // history and outcome, including samples before the last time step.
    let reopened = bin_run(&["--json", "explain", run1, partial_lstr]);
    assert!(reopened.status.success(), "{}", s(&reopened.stderr));
    let resumed = parse_canonical_json(&s(&reopened.stdout)).unwrap();
    let direct = parse_canonical_json(&ej1).unwrap();
    assert_eq!(
        field(&resumed, "probe_series"),
        field(&direct, "probe_series"),
        "retained probe_series"
    );
    let strip_wall_s = |v: &JsonValue| -> JsonValue {
        fn walk(node: &JsonValue) -> JsonValue {
            match node {
                JsonValue::Object(map) => JsonValue::Object(
                    map.iter()
                        .filter(|(k, _)| k.as_str() != "wall_s")
                        .map(|(k, val)| (k.clone(), walk(val)))
                        .collect(),
                ),
                JsonValue::Array(items) => {
                    JsonValue::Array(items.iter().map(walk).collect())
                }
                other => other.clone(),
            }
        }
        walk(v)
    };
    assert_eq!(
        strip_wall_s(field(&resumed, "qoi_budget")),
        strip_wall_s(field(&direct, "qoi_budget")),
        "retained qoi_budget (excluding measured wall_s)"
    );

    // 3. Assembly 2 (two-body conduction with tracked NBS C447 Al + Atkins 1964 joint)
    let out2 = bin_run(&[
        "--json",
        "run",
        tp.to_str().unwrap(),
        lstr,
        "--materials",
        alum.to_str().unwrap(),
        "--interfaces",
        atkins.to_str().unwrap(),
    ]);
    assert_eq!(
        out2.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&out2.stderr)
    );
    assert!(s(&out2.stdout).contains("\"status\":\"completed\""));

    // 4. Assembly 3 under modal, harmonic, and stationary modes
    let mut runs = Vec::new();
    for mode in ["modal", "harmonic", "stationary"] {
        let out = bin_run(&[
            "--json",
            "run",
            op.to_str().unwrap(),
            lstr,
            "--materials",
            steel_s,
            "--analysis",
            mode,
        ]);
        assert_eq!(
            out.status.code(),
            Some(i32::from(exit::SUCCESS)),
            "{mode}: {}",
            s(&out.stderr)
        );
        let j = s(&out.stdout);
        assert!(j.contains("\"status\":\"completed\"") && j.contains("\"checker\":\"pass\""));
        assert_eq!(jstr(&j, "analysis"), mode);
        runs.push(jstr(&j, "run").to_string());
    }
    assert!(runs[0] != runs[1] && runs[1] != runs[2]);
    let exp_s = bin_run(&["--json", "explain", &runs[2], lstr]);
    assert_eq!(exp_s.status.code(), Some(i32::from(exit::SUCCESS)));
    assert!(s(&exp_s.stdout).contains("frankensim.lowering_receipt.v1"));
}

#[test]
fn binary_frankenscript_assembly_run_matches_direct_cli_and_enforces_hash_pin() {
    let dir = scratch_dir("frankenscript_asm");
    let steel =
        repo_path("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let sp = repo_path("examples/assemblies/thermo_mech_slider.fsim");
    let (dl, pl) = (dir.join("direct.db"), dir.join("prog.db"));

    let direct = bin_run(&[
        "--json",
        "run",
        sp.to_str().unwrap(),
        dl.to_str().unwrap(),
        "--materials",
        steel.to_str().unwrap(),
    ]);
    assert_eq!(
        direct.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&direct.stderr)
    );
    let dj = s(&direct.stdout);
    let (d_run, d_plan) = (jstr(&dj, "run"), jstr(&dj, "plan_hash"));

    let canonical =
        fs_ir::sexpr::print_checked(&fs_ir::sexpr::parse(SLIDER_FSIM).unwrap()).unwrap();
    let exact_hash = hash_bytes(canonical.as_bytes()).to_hex();
    let prog_ok = dir.join("run_slider.fs");
    std::fs::write(
        &prog_ok,
        format!(
            "(study \"slider_via_fs\" (seed 0x7) (versions (constellation :lock \"2026-07\")) (budget (wall 60s) (mem 128MiB)) (capability :cores 1 :mem 128MiB :wall 60s :ops (assembly.*)) (assembly.run \"{}\" :materials (\"{}\") :analysis \"transient\" :hash \"{exact_hash}\"))\n",
            sp.display(),
            steel.display(),
        ),
    )
    .unwrap();
    let via_fs = bin_run(&[
        "--json",
        "run",
        prog_ok.to_str().unwrap(),
        pl.to_str().unwrap(),
    ]);
    assert_eq!(
        via_fs.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&via_fs.stderr)
    );
    let fj = s(&via_fs.stdout);
    assert!(fj.contains("\"verb\":\"assembly.run\"") && fj.contains("\"status\":\"completed\""));
    assert!(fj.contains(d_run) && fj.contains(d_plan), "mismatch: {fj}");

    let prog_bad = dir.join("bad_hash.fs");
    std::fs::write(
        &prog_bad,
        format!(
            "(study \"bad_hash_study\" (seed 0x7) (versions (constellation :lock \"2026-07\")) (budget (wall 60s) (mem 128MiB)) (capability :cores 1 :mem 128MiB :wall 60s :ops (assembly.*)) (assembly.run \"{}\" :materials (\"{}\") :hash \"{}\"))\n",
            sp.display(),
            steel.display(),
            "0".repeat(64)
        ),
    )
    .unwrap();
    let bad = bin_run(&[
        "--json",
        "run",
        prog_bad.to_str().unwrap(),
        pl.to_str().unwrap(),
    ]);
    assert_eq!(bad.status.code(), Some(i32::from(exit::REFUSED)));
    assert!(s(&bad.stderr).contains("frankenscript-assembly-hash"));
}

#[test]
fn binary_legacy_run_project_and_run_program_fs_paths_remain_unchanged() {
    let fsim = repo_path("examples/heatsink-fan/heatsink-fan.fsim");
    let stl = repo_path("examples/heatsink-fan/heatsink.stl");
    let pack = repo_path("data/reference-project/aa6061.fsmcdpk");

    // Old form 1: `frankensim run <project.fsim> <ledger>` (heatsink-fan identity).
    let dir1 = scratch_dir("legacy_project");
    let l1 = dir1.join("heatsink.db");
    let imp = bin_run(&[
        "--json",
        "import",
        fsim.to_str().unwrap(),
        stl.to_str().unwrap(),
        l1.to_str().unwrap(),
        "--unit",
        "m",
        "--max-hole-edges",
        "0",
    ]);
    assert_eq!(
        imp.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&imp.stderr)
    );
    let out1 = bin_run(&[
        "--json",
        "run",
        fsim.to_str().unwrap(),
        l1.to_str().unwrap(),
        "--materials",
        pack.to_str().unwrap(),
    ]);
    assert_eq!(
        out1.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&out1.stderr)
    );
    let j1 = s(&out1.stdout);
    assert!(j1.contains("\"stages_completed\":7") && j1.contains("\"checker\":\"pass\""));
    assert_eq!(jstr(&j1, "run"), heatsink_golden::RUN_ID);
    assert_eq!(
        jstr(&j1, "report_content_hash"),
        heatsink_golden::REPORT_HASH
    );
    assert_eq!(jstr(&j1, "package_root"), heatsink_golden::PACKAGE_ROOT);

    // Old form 2: `frankensim run <program.fs> <ledger>` cooling FrankenScript program.
    let dir2 = scratch_dir("legacy_program");
    let l2 = dir2.join("cooling_prog.db");
    let prog = dir2.join("heatsink.fs");
    std::fs::write(
        &prog,
        format!(
            "(study \"legacy_cooling_program\" (seed 0x7) (versions (constellation :lock \"2026-07-06\")) (budget (wall 60s) (mem 128MiB)) (capability :cores 1 :mem 128MiB :wall 60s :ops (cooling.*)) (let p (cooling.project \"{}\")) (cooling.import p :sources (\"{}\") :unit \"m\" :max-hole-edges 0) (cooling.run p :materials (\"{}\")))\n",
            fsim.display(), stl.display(), pack.display(),
        ),
    )
    .unwrap();
    let out2 = bin_run(&[
        "--json",
        "run",
        prog.to_str().unwrap(),
        l2.to_str().unwrap(),
    ]);
    assert_eq!(
        out2.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&out2.stderr)
    );
    let j2 = s(&out2.stdout);
    assert!(j2.contains("\"verb\":\"cooling.run\"") && j2.contains("\"status\":\"completed\""));
    // Durable FrankenScript program stage claims add a ledger op ahead of
    // `cooling.import`, shifting the ledger-local `import_op` id recorded in
    // Stage 0's `import-verify` receipt (and thus its hash inside the report).
    // Run identity, package root, verdict, and every report byte outside that
    // single Stage-0 receipt hash must match identically.
    for key in ["run", "package_root", "verdict"] {
        assert_eq!(jstr(&j2, key), jstr(&j1, key), "FrankenScript {key}");
    }

    // G3: both routes must leave a usable report after the process exits, and
    // their exported HTML/JSON must match byte-for-byte once the single
    // Stage-0 `import-verify` receipt hash is normalized.
    let export1 = bin_run(&[
        "--json",
        "report",
        heatsink_golden::RUN_ID,
        l1.to_str().unwrap(),
    ]);
    assert!(export1.status.success(), "{}", s(&export1.stderr));
    let receipt1 = s(&export1.stdout);
    let html1 = std::fs::read(jstr(&receipt1, "report_html")).unwrap();
    assert_eq!(
        hash_domain("org.frankensim.report.engineering.v1", &html1).to_hex(),
        heatsink_golden::REPORT_HASH
    );
    let twin1 = std::fs::read_to_string(jstr(&receipt1, "report_json")).unwrap();

    let export = bin_run(&[
        "--json",
        "report",
        heatsink_golden::RUN_ID,
        l2.to_str().unwrap(),
    ]);
    assert!(export.status.success(), "{}", s(&export.stderr));
    let receipt = s(&export.stdout);
    let html = std::fs::read(jstr(&receipt, "report_html")).unwrap();
    assert_eq!(
        hash_domain("org.frankensim.report.engineering.v1", &html).to_hex(),
        jstr(&j2, "report_content_hash")
    );
    let twin = std::fs::read_to_string(jstr(&receipt, "report_json")).unwrap();
    let report1 = parse_canonical_json(&twin1).expect("exported direct engineering report");
    let report = parse_canonical_json(&twin).expect("exported engineering report");
    let stage0_receipt = |rep: &JsonValue| -> String {
        let JsonValue::Array(stages) = field(rep, "stages") else {
            panic!("missing stages in report");
        };
        let stage0 = stages
            .iter()
            .find(|st| field(st, "stage") == &JsonValue::String("import-verify".into()))
            .expect("missing import-verify stage");
        let JsonValue::String(h) = field(stage0, "receipt_hash") else {
            panic!("missing import-verify receipt hash");
        };
        h.clone()
    };
    let h1 = stage0_receipt(&report1);
    let h2 = stage0_receipt(&report);
    assert_eq!(twin1.matches(&h1).count(), 1);
    assert_eq!(twin.matches(&h2).count(), 1);
    let zero_hash = "0".repeat(64);
    assert_eq!(
        twin1.replacen(&h1, &zero_hash, 1),
        twin.replacen(&h2, &zero_hash, 1),
        "FrankenScript report JSON differs beyond Stage-0 import-verify provenance"
    );
    let html1_str = String::from_utf8(html1).expect("utf-8 direct html");
    let html2_str = String::from_utf8(html).expect("utf-8 program html");
    assert_eq!(html1_str.matches(&h1).count(), 1);
    assert_eq!(html2_str.matches(&h2).count(), 1);
    assert_eq!(
        html1_str.replacen(&h1, &zero_hash, 1),
        html2_str.replacen(&h2, &zero_hash, 1),
        "FrankenScript report HTML differs beyond Stage-0 import-verify provenance"
    );
    let JsonValue::Array(requirements) = field(&report, "requirements") else {
        panic!("missing report requirements");
    };
    let temperature = requirements
        .iter()
        .find(|r| field(r, "qoi") == &JsonValue::String("temperature-max".into()))
        .expect("retained heatsink temperature requirement");
    assert_eq!(jstr(&receipt, "verdict"), "indeterminate");
    assert_eq!(
        field(temperature, "outcome"),
        &JsonValue::String("indeterminate".into())
    );
    let JsonValue::Array(missing) = field(temperature, "unmeasured_terms") else {
        panic!("missing uncertainty disclosure");
    };
    assert!(
        !missing.is_empty(),
        "heatsink has incomplete uncertainty data"
    );
    let JsonValue::Array(budget) = field(&report, "budget_terms") else {
        panic!("missing uncertainty budget");
    };
    for kind in missing {
        let term = budget
            .iter()
            .find(|t| field(t, "qoi") == field(temperature, "qoi") && field(t, "kind") == kind)
            .unwrap_or_else(|| panic!("missing budget row for {kind:?}"));
        assert_eq!(field(term, "state"), &JsonValue::String("no-data".into()));
        assert_eq!(field(term, "value"), &JsonValue::Null, "{kind:?}");
    }
}

#[test]
fn binary_structured_refusals_use_existing_exit_codes() {
    let dir = scratch_dir("refusals");
    let l = dir.join("refusals.db");
    let lstr = l.to_str().unwrap();
    let sp = repo_path("examples/assemblies/thermo_mech_slider.fsim");
    let hs = repo_path("examples/heatsink-fan/heatsink-fan.fsim");
    let unk = "a".repeat(64);

    let e1 = bin_run(&["--json", "explain", &unk]);
    assert_eq!(e1.status.code(), Some(i32::from(exit::INPUT)));
    assert!(s(&e1.stderr).contains("cli-export-ledger-required"));

    let e2 = bin_run(&["--json", "run", sp.to_str().unwrap(), lstr]);
    assert_eq!(e2.status.code(), Some(i32::from(exit::REFUSED)));
    assert!(s(&e2.stderr).contains("cli-assembly-card-missing"));

    let e3 = bin_run(&["--json", "explain", &unk, lstr]);
    assert_eq!(e3.status.code(), Some(i32::from(exit::REFUSED)));
    assert!(s(&e3.stderr).contains("cli-solve-unknown-run"));

    let e4 = bin_run(&[
        "--json",
        "run",
        sp.to_str().unwrap(),
        lstr,
        "--analysis",
        "bogus",
    ]);
    assert_eq!(e4.status.code(), Some(i32::from(exit::USAGE)));
    assert!(s(&e4.stderr).contains("cli-run-analysis-usage"));

    let e5 = bin_run(&[
        "--json",
        "run",
        hs.to_str().unwrap(),
        lstr,
        "--analysis",
        "modal",
    ]);
    assert_eq!(e5.status.code(), Some(i32::from(exit::USAGE)));
    assert!(s(&e5.stderr).contains("cli-run-analysis-project"));
}

#[test]
fn binary_assembly_run_two_ledgers_pass_replay_audit_cleanly() {
    let dir = scratch_dir("assembly_replay");
    let steel =
        repo_path("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let sp = repo_path("examples/assemblies/thermo_mech_slider.fsim");
    let (db_a, db_b) = (dir.join("asm_a.db"), dir.join("asm_b.db"));
    for (idx, db) in [&db_a, &db_b].into_iter().enumerate() {
        if idx == 1 {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        let out = bin_run(&[
            "--json",
            "run",
            sp.to_str().unwrap(),
            db.to_str().unwrap(),
            "--materials",
            steel.to_str().unwrap(),
        ]);
        assert_eq!(
            out.status.code(),
            Some(i32::from(exit::SUCCESS)),
            "{}",
            s(&out.stderr)
        );
        assert!(s(&out.stdout).contains("\"status\":\"completed\""));
    }
    let audit = bin_run(&[
        "--json",
        "replay-audit",
        db_a.to_str().unwrap(),
        db_b.to_str().unwrap(),
    ]);
    assert_eq!(
        audit.status.code(),
        Some(i32::from(exit::SUCCESS)),
        "{}",
        s(&audit.stderr)
    );
    let aj = s(&audit.stdout);
    for needle in [
        "\"status\":\"clean\"",
        "\"clean\":true",
        "\"compared\":7",
        "\"deterministic_mismatches\":[]",
        "\"structure_mismatch\":null",
    ] {
        assert!(aj.contains(needle), "missing {needle}: {aj}");
    }
    let ledger = Ledger::open(db_a.to_str().unwrap()).unwrap();
    let ops = ledger.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap();
    assert_eq!(ops.len(), 7);
    for (idx, &op) in ops[0..6].iter().enumerate() {
        let t_end = i64::try_from(idx).unwrap() * 2 + 1;
        let m = ledger.metrics_for_op(op).unwrap();
        assert!(
            m.iter()
                .any(|(t, n, _)| *t == t_end && n == "driver.consumed_wall_s")
                && m.iter()
                    .any(|(t, n, _)| *t == t_end && n == "driver.consumed_core_s")
        );
        assert!(
            m.iter()
                .all(|(t, n, _)| n.starts_with("driver.") || *t != t_end)
        );
    }
    let tm = ledger.metrics_for_op(ops[6]).unwrap();
    assert!(
        tm.iter()
            .any(|(t, n, _)| *t == 101 && n == "driver.consumed_wall_s")
            && tm
                .iter()
                .any(|(t, n, _)| *t == 101 && n == "driver.consumed_core_s")
    );
}

#[test]
fn binary_lowers_atkins_contact_resistance_and_refuses_missing_area() {
    let dir = scratch_dir("atkins_tcr");
    let alum = repo_path("examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let atk = repo_path("examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk");
    let tp = repo_path("examples/assemblies/two_body_conduction.fsim");
    let (m, ic) = (alum.to_str().unwrap(), atk.to_str().unwrap());
    let db1 = dir.join("ok.db");
    let r = bin_run(&[
        "--json",
        "run",
        tp.to_str().unwrap(),
        db1.to_str().unwrap(),
        "--materials",
        m,
        "--interfaces",
        ic,
    ]);
    assert_eq!(r.status.code(), Some(i32::from(exit::SUCCESS)));
    let id = jstr(&s(&r.stdout), "run").to_owned();
    let ej = s(&bin_run(&["--json", "explain", &id, db1.to_str().unwrap()]).stdout);
    assert!(ej.contains("area-specific-thermal-contact-resistance") && ej.contains("7.909890527"));

    let bad_f = dir.join("missing_area.fsim");
    std::fs::write(&bad_f, TWO_BODY_FSIM.replace(":area 0.0025m^2 ", "")).unwrap();
    let db2 = dir.join("bad.db");
    let r2 = bin_run(&[
        "--json",
        "run",
        bad_f.to_str().unwrap(),
        db2.to_str().unwrap(),
        "--materials",
        m,
        "--interfaces",
        ic,
    ]);
    assert_eq!(r2.status.code(), Some(i32::from(exit::REFUSED)));
    assert!(s(&r2.stderr).contains("requires positive :area"));
}

fn robin_crossed_heat_j(
    length_m: f64,
    area_m2: f64,
    rho_c: f64,
    k: f64,
    rpp: f64,
    t_s: f64,
) -> f64 {
    use std::f64::consts::{FRAC_PI_2, PI};
    let bi = 2.0 * length_m / (k * rpp);
    let fo = k * t_s / (rho_c * length_m * length_m);
    let mut held = 0.0;
    for n in 0_u32..64 {
        let (mut lo, mut hi) = (f64::from(n) * PI, f64::from(n) * PI + FRAC_PI_2);
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if mid * mid.tan() < bi {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let b = 0.5 * (lo + hi);
        let term = 4.0 * b.sin() / (2.0 * b + (2.0 * b).sin()) * b.sin() / b * (-b * b * fo).exp();
        held += term;
        if term.abs() < 1.0e-17 {
            break;
        }
    }
    rho_c * length_m * area_m2 * 0.5 * (305.0 - 290.0) * (1.0 - held)
}

fn last_probe_value(explain_json: &str, probe_name: &str) -> f64 {
    let tag = format!("\"name\":\"{probe_name}\"");
    let after = explain_json
        .split(&tag)
        .nth(1)
        .unwrap_or_else(|| panic!("missing probe {probe_name}"));
    let vals = after
        .split("\"values\":[")
        .nth(1)
        .and_then(|rest| rest.split(']').next())
        .unwrap_or_else(|| panic!("missing values for {probe_name}"));
    vals.rsplit(',')
        .next()
        .unwrap()
        .trim()
        .parse::<f64>()
        .unwrap()
}

#[test]
fn binary_runs_nonmatching_fe_conduction_and_converges() {
    let dir = scratch_dir("nonmatching_fe_conv");
    let alum = repo_path("examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let atk = repo_path("examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk");
    let (m, ic) = (alum.to_str().unwrap(), atk.to_str().unwrap());

    let run_pair = |tag: &str, src: &str| -> (f64, f64, String) {
        let f = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        std::fs::write(&f, src).unwrap();
        let out = bin_run(&[
            "--json",
            "run",
            f.to_str().unwrap(),
            db.to_str().unwrap(),
            "--materials",
            m,
            "--interfaces",
            ic,
        ]);
        assert_eq!(
            out.status.code(),
            Some(i32::from(exit::SUCCESS)),
            "{tag}: {}",
            s(&out.stderr)
        );
        let id = jstr(&s(&out.stdout), "run").to_owned();
        let ej = s(&bin_run(&["--json", "explain", &id, db.to_str().unwrap()]).stdout);
        (
            last_probe_value(&ej, "hot_mean_temp"),
            last_probe_value(&ej, "cold_mean_temp"),
            ej,
        )
    };

    let (l, a, rho_c, k, rpp) = (0.048, 0.024 * 0.024, 2700.0 * 945.584, 218.0, 3.0946e-5);
    let c_slab = rho_c * l * a;
    let q_excess = c_slab * 0.5 * (305.0 - 290.0);
    let q_exact = robin_crossed_heat_j(l, a, rho_c, k, rpp, 2.7);

    // Coarse non-matching rung (2x1x1 vs 4x2x2, dt = 0.1 s) vs gallery rung (4x2x2 vs 6x3x3, dt = 0.05 s).
    let coarse_src = NONMATCHING_FSIM
        .replace(":dt 0.05s :sample-rate 20Hz", ":dt 0.1s :sample-rate 10Hz")
        .replace(":h-target 0.012m", ":h-target 0.024m")
        .replace(":h-target 0.008m", ":h-target 0.012m")
        .replace(":sample-rate 20Hz)", ":sample-rate 10Hz)");
    let (th_c, tc_c, _) = run_pair("coarse", &coarse_src);
    let (th_f, tc_f, ej_f) = run_pair("gallery", NONMATCHING_FSIM);

    let (qh_c, qc_c) = (c_slab * (305.0 - th_c), c_slab * (tc_c - 290.0));
    let (qh_f, qc_f) = (c_slab * (305.0 - th_f), c_slab * (tc_f - 290.0));
    let (err_c, err_f) = (
        (qh_c - q_exact).abs() / q_excess,
        (qh_f - q_exact).abs() / q_excess,
    );
    assert!((qh_c - qc_c).abs() <= 1.0e-9 && (qh_f - qc_f).abs() <= 1.0e-9);
    assert!(
        err_f <= 1.2e-2 && err_c > 2.5 * err_f,
        "err_c={err_c} err_f={err_f}"
    );
    assert!(ej_f.contains("\"trace_a_vertices\"") && ej_f.contains("\"trace_b_vertices\""));
}

#[test]
fn binary_refuses_invalid_nonmatching_fe_conduction_inputs() {
    let dir = scratch_dir("nonmatching_fe_refuse");
    let alum = repo_path("examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let atk = repo_path("examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk");
    let (m, ic) = (alum.to_str().unwrap(), atk.to_str().unwrap());

    // Five explicit refusals: order!=1, rotated box, gap, wrong area, out-of-Atkins-window T.
    let cases = [
        (
            "bad_order",
            NONMATCHING_FSIM.replace(":order 1", ":order 2"),
            "only P1",
        ),
        (
            "rotated",
            NONMATCHING_FSIM.replacen(":orientation (1 0 0 0)", ":orientation (0.6 0 0 0.8)", 1),
            "axis-aligned",
        ),
        (
            "gap",
            NONMATCHING_FSIM.replace(
                ":position (0.072m 0.012m 0.012m)",
                ":position (0.075m 0.012m 0.012m)",
            ),
            "do not abut",
        ),
        (
            "bad_area",
            NONMATCHING_FSIM.replace(":area 0.000576m^2", ":area 0.001m^2"),
            "does not match touching face area",
        ),
        (
            "ood_temp",
            NONMATCHING_FSIM.replace(":temperature 305K", ":temperature 350K"),
            "outside the validity",
        ),
    ];
    for (tag, src, needle) in cases {
        let f = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        std::fs::write(&f, src).unwrap();
        let out = bin_run(&[
            "--json",
            "run",
            f.to_str().unwrap(),
            db.to_str().unwrap(),
            "--materials",
            m,
            "--interfaces",
            ic,
        ]);
        assert_eq!(out.status.code(), Some(i32::from(exit::REFUSED)), "{tag}");
        let err = s(&out.stderr).to_lowercase();
        assert!(err.contains(&needle.to_lowercase()), "{tag}: {err}");
    }
}
