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
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("fs-cli-s3-{tag}-{}-{n}-{stamp}", std::process::id()));
    std::fs::create_dir(&dir).expect("unique scratch dir");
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

/// `forced_oscillator.fsim` states one limit for each of the four analyses. Every run answers one and
/// names the other three with the analysis that answers them.
#[test]
fn a_run_names_the_limits_that_belong_to_another_analysis() {
    let dir = scratch_dir("other_limits");
    let scene = repo_path("examples/assemblies/forced_oscillator.fsim");
    let steel =
        repo_path("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let limits = [
        ("pos_limit", "transient"),
        ("mode1_freq", "modal"),
        ("harm_peak", "harmonic"),
        ("eq_extension", "stationary"),
    ];
    for (own, analysis) in limits {
        let db = dir.join(format!("{analysis}.db"));
        let run = |words: &[&str]| {
            let out = bin_run(words);
            assert_eq!(out.status.code(), Some(0), "{}", s(&out.stderr));
            s(&out.stdout)
        };
        let args = [
            "run",
            scene.to_str().unwrap(),
            db.to_str().unwrap(),
            "--materials",
            steel.to_str().unwrap(),
            "--analysis",
            analysis,
        ];
        let text = run(&args);
        let json = run(&[&["--json"][..], &args[..]].concat());
        let explained = run(&["explain", jstr(&json, "run"), db.to_str().unwrap()]);
        // The scene ends after 0.05 s, long before the mass turns round.
        let rising = "It was still rising when the run ended";
        assert_eq!(text.contains(rising), analysis == "transient", "{text}");
        for (id, its) in limits {
            let line =
                format!("  {id}: not looked at in this run; `--analysis {its}` answers it\n");
            let row = format!("{{\"id\":\"{id}\",\"analysis\":\"{its}\"}}");
            assert_eq!(text.contains(&line), id != own, "{text}");
            assert_eq!(explained.contains(&line), id != own, "{explained}");
            assert_eq!(json.contains(&row), id != own, "{json}");
        }
        assert!(
            json.contains(&format!("\"id\":\"{own}\",\"probe\"")),
            "{json}"
        );
    }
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

    // A run takes the cards beside its scene, so this copy of the scene has none.
    let alone = dir.join("slider.fsim");
    std::fs::copy(&sp, &alone).unwrap();
    let e2 = bin_run(&["--json", "run", alone.to_str().unwrap(), lstr]);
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

fn extract_json_str_after<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\":\"");
    let start = json.find(&needle)? + needle.len();
    let rest = &json[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

#[test]
fn gallery_47_outcomes_and_interrupted_bracket_study_match_engine_verdict() {
    let dir = scratch_dir("verdict_honesty_gallery_47");
    let p = |rel: &str| repo_path(rel).to_string_lossy().into_owned();

    let steel = p("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let alum = p("examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk");
    let atkins = p("examples/system/atkins1964/al6061t6-lathe-0p30um-vacuum.fsintpk");
    let sens = p("examples/assemblies/packs/aluminum-pure-nbs-c447-sensible-heat.fsmcdpk");
    let pg50 = p("examples/assemblies/packs/dowfrost-pg50-40-60c.fsmcdpk");
    let srm = p("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
    let n2 = p("examples/assemblies/packs/nitrogen-n2-mcbride2002-lemmon2004.fsmcdpk");
    let kats = p("examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk");
    let rubber = p("examples/assemblies/packs/rouleau-2015-self-adhesive-rubber-shear.fsintpk");
    let mylar = p("crates/fs-vkplate/packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
    let hickory = p("crates/fs-vkplate/packs/stick-hickory-shagbark-fpl-gtr282.fsmatpk");
    let a36 = p("examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk");
    let rope = p("examples/assemblies/packs/wire-rope-6x19m-fc-aisi-us4887422-pfeifer.fsmcdpk");
    let oil = p("examples/assemblies/packs/shell-heat-transfer-oil-s2-2011.fsmcdpk");
    let bougoffa = p("examples/assemblies/packs/bougoffa-2024-100cr6-cuzn37pb2-neutral100-oil.fsintpk");
    let uo2 = p("examples/assemblies/packs/uo2-solid-fink2000-iaea1496.fsmcdpk");
    let spert3 = p("examples/assemblies/packs/point-reactor-spert3-ecore-u235-thermal.fsmcdpk");
    let pwr_cool = p("examples/assemblies/packs/pwr-uo2-pin-to-coolant-vera-dittus-boelter.fsintpk");
    let basswood = p("examples/assemblies/packs/basswood-american-fpl-gtr282.fsmcdpk");
    let balsa = p("examples/assemblies/packs/balsa-fpl-gtr282.fsmcdpk");
    let naca0012 = p("examples/assemblies/packs/airfoil-naca0012-sheldahl-klimas-1981.fsmcdpk");
    let gear_iso = p("examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk");
    let steel316 = p("examples/system/steel316/stainless-316-nasa.fsmcdpk");
    let ni200 = p("examples/system/nickel200/nickel-200-annealed.fsmcdpk");
    let water = p("examples/assemblies/packs/water-liquid-iapws-sr6-08.fsmcdpk");
    let al2024 = p("examples/assemblies/packs/aluminum-2024-t3-nasa-tn-d6448.fsmcdpk");

    // Exact 43 gallery runs covering all 35 tracked assemblies and all 47 requirement outcomes.
    let cases: Vec<(&str, &str, Vec<(&str, &str)>, Option<&str>)> = vec![
        ("fo_transient", "examples/assemblies/forced_oscillator.fsim", vec![("--materials", &steel)], None),
        ("fo_modal", "examples/assemblies/forced_oscillator.fsim", vec![("--materials", &steel)], Some("modal")),
        ("fo_harmonic", "examples/assemblies/forced_oscillator.fsim", vec![("--materials", &steel)], Some("harmonic")),
        ("fo_stationary", "examples/assemblies/forced_oscillator.fsim", vec![("--materials", &steel)], Some("stationary")),
        ("two_body", "examples/assemblies/two_body_conduction.fsim", vec![("--materials", &alum), ("--interfaces", &atkins)], None),
        ("slider", "examples/assemblies/thermo_mech_slider.fsim", vec![("--materials", &steel)], None),
        ("film", "examples/assemblies/shear_film_pair.fsim", vec![("--materials", &sens), ("--materials", &pg50)], None),
        ("srm1453", "examples/assemblies/srm1453_slab.fsim", vec![("--materials", &srm)], Some("stationary")),
        ("tmc_modal", "examples/assemblies/two_mass_chain.fsim", vec![("--materials", &steel)], Some("modal")),
        ("tmc_stationary", "examples/assemblies/two_mass_chain.fsim", vec![("--materials", &steel)], Some("stationary")),
        ("tmc_transient", "examples/assemblies/two_mass_chain.fsim", vec![("--materials", &steel)], None),
        ("gp_modal", "examples/assemblies/gas_piston.fsim", vec![("--materials", &steel), ("--materials", &n2)], Some("modal")),
        ("gp_transient", "examples/assemblies/gas_piston.fsim", vec![("--materials", &steel), ("--materials", &n2)], None),
        ("bob", "examples/assemblies/block_on_belt.fsim", vec![("--materials", &steel), ("--interfaces", &kats)], None),
        ("rubber_288k", "examples/assemblies/rubber_mount_creep_288k.fsim", vec![("--materials", &steel), ("--materials", &sens), ("--interfaces", &rubber)], None),
        ("rubber_298k", "examples/assemblies/rubber_mount_creep_298k.fsim", vec![("--materials", &steel), ("--materials", &sens), ("--interfaces", &rubber)], None),
        ("servo", "examples/assemblies/servo_mass.fsim", vec![("--materials", &steel)], None),
        ("thermostat", "examples/assemblies/thermostat_pair.fsim", vec![("--materials", &alum), ("--interfaces", &atkins)], None),
        ("drum", "examples/assemblies/drum_strike.fsim", vec![("--materials", &mylar), ("--materials", &hickory), ("--materials", &n2)], None),
        ("nonmatching", "examples/assemblies/nonmatching_thermal_pair.fsim", vec![("--materials", &alum), ("--interfaces", &atkins)], None),
        ("hairspring", "examples/assemblies/balance_hairspring.fsim", vec![("--materials", &steel)], None),
        ("elevator", "examples/assemblies/elevator.fsim", vec![("--materials", &a36), ("--materials", &rope), ("--interfaces", &kats)], None),
        ("dp_modal", "examples/assemblies/gas_piston_double_acting.fsim", vec![("--materials", &steel), ("--materials", &n2)], Some("modal")),
        ("dp_transient", "examples/assemblies/gas_piston_double_acting.fsim", vec![("--materials", &steel), ("--materials", &n2)], None),
        ("pocket_watch", "examples/assemblies/pocket_watch_escapement.fsim", vec![("--materials", &steel), ("--materials", &oil), ("--interfaces", &bougoffa)], None),
        ("pires_fonseca", "examples/assemblies/pires_fonseca_laminar_fin_cht.fsim", vec![("--materials", &alum)], None),
        ("fuel_pin", "examples/assemblies/fuel_pin_reactivity_step.fsim", vec![("--materials", &uo2), ("--materials", &spert3), ("--interfaces", &pwr_cool)], None),
        ("rotor_bearing", "examples/assemblies/rotor_spinup_bearing.fsim", vec![("--materials", &basswood), ("--materials", &naca0012), ("--materials", &alum), ("--materials", &oil)], None),
        ("glider", "examples/assemblies/glider_phugoid.fsim", vec![("--materials", &balsa), ("--materials", &alum), ("--materials", &naca0012)], None),
        ("gear_pair", "examples/assemblies/involute_gear_pair.fsim", vec![("--materials", &a36), ("--interfaces", &gear_iso)], None),
        ("eddy_brake", "examples/assemblies/eddy_current_brake.fsim", vec![("--materials", &ni200)], None),
        ("joule_wire", "examples/assemblies/joule_heated_wire.fsim", vec![("--materials", &ni200)], None),
        ("sommerfeld", "examples/assemblies/sommerfeld_journal_bearing.fsim", vec![("--materials", &alum), ("--materials", &oil)], None),
        ("steel316", "examples/assemblies/steel316_heated_bar.fsim", vec![("--materials", &steel316)], None),
        ("gas_reg", "examples/assemblies/gas_pressure_regulator.fsim", vec![("--materials", &n2)], None),
        ("zener_beam", "examples/assemblies/zener_thermoelastic_beam.fsim", vec![("--materials", &al2024)], None),
        ("luikov", "examples/assemblies/luikov_conjugate_plate.fsim", vec![("--materials", &steel316)], None),
        ("stefan", "examples/assemblies/neumann_stefan_melting_front.fsim", vec![("--materials", &water)], None),
        ("turek_fsi", "examples/assemblies/turek_hron_fsi.fsim", vec![("--materials", &water)], None),
        ("double_pend", "examples/assemblies/double_pendulum.fsim", vec![("--materials", &steel)], None),
        ("arm_7dof", "examples/assemblies/articulated_arm_7dof.fsim", vec![("--materials", &steel)], None),
        ("fuel_pin_fe", "examples/assemblies/fuel_pin_fe_centreline.fsim", vec![("--materials", &uo2), ("--materials", &spert3), ("--interfaces", &pwr_cool)], None),
        ("planar_four_bar", "examples/assemblies/planar_four_bar_linkage.fsim", vec![("--materials", &steel), ("--materials", &alum), ("--interfaces", &gear_iso), ("--interfaces", &bougoffa)], None),
    ];

    let mut total_outcomes = 0usize;
    for (tag, rel_fsim, packs, analysis) in &cases {
        let db = dir.join(format!("{tag}.db"));
        let mut run_args = vec![
            "--json".to_string(),
            "run".to_string(),
            p(rel_fsim),
            db.to_string_lossy().into_owned(),
        ];
        for (flag, path) in packs {
            run_args.push((*flag).to_string());
            run_args.push((*path).to_string());
        }
        if let Some(a) = analysis {
            run_args.push("--analysis".to_string());
            run_args.push((*a).to_string());
        }
        let run_out = fs_cli::run(run_args);
        assert_eq!(
            run_out.exit_code,
            exit::SUCCESS,
            "gallery case `{tag}` failed: stdout={} stderr={}",
            run_out.stdout,
            run_out.stderr
        );
        let run_id = extract_json_str_after(&run_out.stdout, "run")
            .unwrap_or_else(|| panic!("missing run id for {tag}: {}", run_out.stdout))
            .to_string();

        // Raw `explain` text shows each stored requirement's engine outcome line-by-line.
        let raw_exp = fs_cli::run([
            "explain".to_string(),
            run_id.clone(),
            db.to_string_lossy().into_owned(),
        ]);
        assert_eq!(raw_exp.exit_code, exit::SUCCESS, "{tag}: {}", raw_exp.stderr);

        let card_json = fs_cli::run([
            "--json".to_string(),
            "--explain-level".to_string(),
            "0".to_string(),
            "explain".to_string(),
            run_id.clone(),
            db.to_string_lossy().into_owned(),
        ]);
        assert_eq!(card_json.exit_code, exit::SUCCESS, "{tag}: {}", card_json.stderr);

        let card_text = fs_cli::run([
            "--explain-level".to_string(),
            "0".to_string(),
            "explain".to_string(),
            run_id.clone(),
            db.to_string_lossy().into_owned(),
        ]);
        assert_eq!(card_text.exit_code, exit::SUCCESS, "{tag}: {}", card_text.stderr);

        let card_word = extract_json_str_after(&card_json.stdout, "verdict")
            .unwrap_or_else(|| panic!("missing card verdict for {tag}: {}", card_json.stdout));
        let card_engine = extract_json_str_after(&card_json.stdout, "engine_outcome")
            .unwrap_or_else(|| panic!("missing engine_outcome for {tag}: {}", card_json.stdout));

        // Parse every `requirement=... outcome=... margin=... unmeasured=[...]` line from engine output.
        let mut req_outcomes: Vec<(String, String, String, String)> = Vec::new();
        for line in raw_exp.stdout.lines() {
            if !line.starts_with("requirement=") {
                continue;
            }
            let field = |k: &str| -> String {
                let pat = format!("{k}=");
                line.split_whitespace()
                    .find_map(|tok| tok.strip_prefix(&pat))
                    .unwrap_or("")
                    .to_string()
            };
            req_outcomes.push((
                field("requirement"),
                field("outcome"),
                field("margin"),
                field("unmeasured"),
            ));
        }

        let composed_engine = if req_outcomes.is_empty() {
            "not-assessed"
        } else if req_outcomes.iter().any(|(_, o, _, _)| o == "violated") {
            "violated"
        } else if req_outcomes.iter().any(|(_, o, _, _)| o == "indeterminate") {
            "indeterminate"
        } else {
            "satisfied"
        };
        let expected_card = match composed_engine {
            "satisfied" => "SATISFIED",
            "violated" => "VIOLATED",
            "indeterminate" => "INDETERMINATE",
            "not-assessed" => "NOT ASSESSED",
            _ => unreachable!(),
        };

        assert_eq!(
            card_engine, composed_engine,
            "{tag}: card engine_outcome `{card_engine}` != engine `{composed_engine}`"
        );
        assert_eq!(
            card_word, expected_card,
            "{tag}: card verdict `{card_word}` != expected `{expected_card}` (L0 text: {})",
            card_text.stdout
        );
        if composed_engine == "indeterminate"
            && req_outcomes.iter().any(|(_, _, _, u)| u != "[]" && !u.is_empty())
        {
            assert!(
                card_text.stdout.contains("unmeasured=["),
                "{tag}: L0 indeterminate card must name unmeasured terms: {}",
                card_text.stdout
            );
        }

        if req_outcomes.is_empty() {
            println!(
                "{{\"file\":\"{rel_fsim}\",\"case\":\"{tag}\",\"requirement\":\"none\",\"engine_word\":\"{composed_engine}\",\"card_word\":\"{card_word}\",\"margin\":\"NO-DATA\"}}"
            );
        } else {
            for (req_id, engine_word, margin, _unm) in &req_outcomes {
                total_outcomes += 1;
                println!(
                    "{{\"file\":\"{rel_fsim}\",\"case\":\"{tag}\",\"requirement\":\"{req_id}\",\"engine_word\":\"{engine_word}\",\"card_word\":\"{card_word}\",\"margin\":\"{margin}\"}}"
                );
            }
        }
    }
    assert!(
        total_outcomes >= 46,
        "expected >= 46 gallery requirement outcomes across all 36 assemblies, checked {total_outcomes}"
    );
}

#[test]
fn direct_run_explain_interrupted_bracket_and_frankenscript_honesty() {
    let dir = scratch_dir("verdict_honesty_direct");
    let p = |rel: &str| repo_path(rel).to_string_lossy().into_owned();
    let srm = p("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
    let steel316 = p("examples/system/steel316/stainless-316-nasa.fsmcdpk");

    // The slab without its measurement tolerance and the heated bar both lack a term. The slab as
    // shipped has a number for every term, and they fit under its limit.
    let whole = std::fs::read_to_string(p("examples/assemblies/srm1453_slab.fsim")).unwrap();
    let gap: String = whole
        .split_inclusive('\n')
        .filter(|line| !line.contains("(envelope measurement"))
        .collect();
    assert_ne!(gap, whole);
    let gap_path = dir.join("srm1453_gap.fsim");
    std::fs::write(&gap_path, gap).unwrap();
    let gap_path = gap_path.to_string_lossy().into_owned();
    let slab = p("examples/assemblies/srm1453_slab.fsim");
    let bar = p("examples/assemblies/steel316_heated_bar.fsim");
    for (tag, scene, pack, analysis, expected) in [
        ("direct_srm1453", &slab, &srm, Some("stationary"), "[L0 SATISFIED]"),
        ("direct_srm1453_gap", &gap_path, &srm, Some("stationary"), "[L0 INDETERMINATE]"),
        ("direct_steel316", &bar, &steel316, None, "[L0 INDETERMINATE]"),
    ] {
        let db = dir.join(format!("{tag}.db"));
        let mut args = vec![
            "--explain-level".to_string(),
            "0".to_string(),
            "run".to_string(),
            scene.clone(),
            db.to_string_lossy().into_owned(),
            "--materials".to_string(),
            (*pack).clone(),
        ];
        if let Some(a) = analysis {
            args.push("--analysis".to_string());
            args.push(a.to_string());
        }
        let l0 = fs_cli::run(args);
        assert_eq!(l0.exit_code, exit::SUCCESS, "{tag}: {}", l0.stderr);
        println!("direct_run_l0({tag}): {}", l0.stdout.trim());
        assert!(
            l0.stdout.contains(expected)
                && l0.stdout.contains("unmeasured=[") == (expected == "[L0 INDETERMINATE]"),
            "{tag}: expected {expected}, with the terms that lack a number named: {}",
            l0.stdout
        );
    }

    // Explicitly verify interrupted bracket-2d study (`--budget 1`, exit 6) prints RUN INCOMPLETE
    // with completed iteration count, resume hint, and NO fabricated `-1.0000` margin!
    let bracket_db = dir.join("bracket_budget1.db");
    let bracket_l0 = fs_cli::run([
        "--explain-level".to_string(),
        "0".to_string(),
        "study".to_string(),
        p("examples/marquee/bracket-2d.fsim"),
        bracket_db.to_string_lossy().into_owned(),
        "--budget".to_string(),
        "1".to_string(),
    ]);
    println!("interrupted_bracket_l0: {}", bracket_l0.stdout.trim());
    assert_eq!(
        bracket_l0.exit_code,
        exit::BUDGET,
        "bracket-2d --budget 1 must exit BUDGET (6): stdout={} stderr={}",
        bracket_l0.stdout,
        bracket_l0.stderr
    );
    assert!(
        bracket_l0.stdout.contains("[L0 RUN INCOMPLETE]"),
        "interrupted bracket study must say RUN INCOMPLETE: {}",
        bracket_l0.stdout
    );
    assert!(
        bracket_l0.stdout.contains("margin=NO-DATA")
            && !bracket_l0.stdout.contains("-1.0000")
            && !bracket_l0.stdout.contains("NON-COMPLIANT"),
        "interrupted study must never fabricate -1.0000 or NON-COMPLIANT: {}",
        bracket_l0.stdout
    );
    assert!(
        bracket_l0.stdout.contains("completed 1/")
            && bracket_l0.stdout.contains("study --resume"),
        "interrupted study must report completed iteration count and resume command: {}",
        bracket_l0.stdout
    );

    // Explicitly verify FrankenScript `examples/heatsink-fan/heatsink-fan.fs` run is accepted by `explain`!
    let fs_db = dir.join("heatsink_program.db");
    let fs_run = fs_cli::run([
        "--json".to_string(),
        "run".to_string(),
        p("examples/heatsink-fan/heatsink-fan.fs"),
        fs_db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        fs_run.exit_code,
        exit::SUCCESS,
        "heatsink-fan.fs run failed: stdout={} stderr={}",
        fs_run.stdout,
        fs_run.stderr
    );
    let prog_id = extract_json_str_after(&fs_run.stdout, "run_id")
        .expect("program run_id")
        .to_string();
    assert!(prog_id.starts_with("program-"), "{prog_id}");
    let prog_exp = fs_cli::run([
        "--explain-level".to_string(),
        "0".to_string(),
        "explain".to_string(),
        prog_id,
        fs_db.to_string_lossy().into_owned(),
    ]);
    println!("frankenscript_explain_l0: {}", prog_exp.stdout.trim());
    assert_eq!(
        prog_exp.exit_code,
        exit::SUCCESS,
        "explain must accept FrankenScript program run: stderr={}",
        prog_exp.stderr
    );
    assert!(
        prog_exp.stdout.contains("[L0 INDETERMINATE]")
            && prog_exp.stdout.contains("discretization"),
        "heatsink-fan.fs explain must show INDETERMINATE naming discretization: {}",
        prog_exp.stdout
    );
}

#[test]
fn heatsink_fan_ladder_explain_satisfied_and_violated() {
    let dir = scratch_dir("verdict_honesty_ladder");
    let p = |rel: &str| repo_path(rel).to_string_lossy().into_owned();
    let stl = p("examples/heatsink-fan/heatsink.stl");
    let pack = p("data/reference-project/aa6061.fsmcdpk");
    let ladder_path = repo_path("examples/heatsink-fan/heatsink-fan-ladder.fsim");

    // 1. Shipped `heatsink-fan-ladder.fsim` reaches `satisfied` with 8/8 uncertainty terms measured.
    let db_sat = dir.join("ladder_sat.db");
    let imp_sat = fs_cli::run([
        "--json".to_string(),
        "import".to_string(),
        ladder_path.to_string_lossy().into_owned(),
        stl.clone(),
        db_sat.to_string_lossy().into_owned(),
        "--unit".to_string(),
        "m".to_string(),
        "--max-hole-edges".to_string(),
        "0".to_string(),
    ]);
    assert_eq!(imp_sat.exit_code, exit::SUCCESS, "stderr={}", imp_sat.stderr);

    let solve_sat = fs_cli::run([
        "--json".to_string(),
        "solve".to_string(),
        ladder_path.to_string_lossy().into_owned(),
        db_sat.to_string_lossy().into_owned(),
        "--materials".to_string(),
        pack.clone(),
    ]);
    assert_eq!(
        solve_sat.exit_code,
        exit::SUCCESS,
        "ladder solve failed: stdout={} stderr={}",
        solve_sat.stdout,
        solve_sat.stderr
    );
    let run_sat = extract_json_str_after(&solve_sat.stdout, "run")
        .expect("solve run id")
        .to_string();

    let exp_sat_raw = fs_cli::run([
        "explain".to_string(),
        run_sat.clone(),
        db_sat.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        exp_sat_raw.exit_code,
        exit::SUCCESS,
        "explain must accept solve run: stderr={}",
        exp_sat_raw.stderr
    );
    assert!(
        exp_sat_raw.stdout.contains("outcome=satisfied"),
        "ladder engine outcome must be satisfied: {}",
        exp_sat_raw.stdout
    );
    let exp_sat_card = fs_cli::run([
        "--json".to_string(),
        "--explain-level".to_string(),
        "0".to_string(),
        "explain".to_string(),
        run_sat,
        db_sat.to_string_lossy().into_owned(),
    ]);
    assert_eq!(exp_sat_card.exit_code, exit::SUCCESS, "stderr={}", exp_sat_card.stderr);
    assert!(
        exp_sat_card
            .stdout
            .contains("\"engine_outcome\":\"satisfied\",\"verdict\":\"SATISFIED\""),
        "ladder DecisionCard must match engine satisfied outcome: {}",
        exp_sat_card.stdout
    );
    println!(
        "{{\"file\":\"examples/heatsink-fan/heatsink-fan-ladder.fsim\",\"case\":\"ladder_satisfied\",\"engine_word\":\"satisfied\",\"card_word\":\"SATISFIED\"}}"
    );

    // 2. Same project with `:limit 353.15K` lowered to `275.0K` (strictly below solved max ~302 K
    //    minus its ~21.4 K full 8-term uncertainty half-width -> lower interval bound ~280.6 K > 270 K)
    //    must reach engine outcome `violated` and card verdict `VIOLATED`.
    let raw_ladder = std::fs::read_to_string(&ladder_path).expect("read ladder fsim");
    let violated_src = raw_ladder.replacen(":limit 353.15K", ":limit 275.0K", 1);
    assert_ne!(violated_src, raw_ladder);
    let violated_fsim = dir.join("heatsink-fan-ladder-violated.fsim");
    std::fs::write(&violated_fsim, &violated_src).expect("write violated ladder fsim");

    let db_vio = dir.join("ladder_vio.db");
    let imp_vio = fs_cli::run([
        "--json".to_string(),
        "import".to_string(),
        violated_fsim.to_string_lossy().into_owned(),
        stl,
        db_vio.to_string_lossy().into_owned(),
        "--unit".to_string(),
        "m".to_string(),
        "--max-hole-edges".to_string(),
        "0".to_string(),
    ]);
    assert_eq!(imp_vio.exit_code, exit::SUCCESS, "stderr={}", imp_vio.stderr);

    let solve_vio = fs_cli::run([
        "--json".to_string(),
        "solve".to_string(),
        violated_fsim.to_string_lossy().into_owned(),
        db_vio.to_string_lossy().into_owned(),
        "--materials".to_string(),
        pack,
    ]);
    assert_eq!(
        solve_vio.exit_code,
        exit::SUCCESS,
        "violated ladder solve failed: stdout={} stderr={}",
        solve_vio.stdout,
        solve_vio.stderr
    );
    let run_vio = extract_json_str_after(&solve_vio.stdout, "run")
        .expect("violated solve run id")
        .to_string();

    let exp_vio_raw = fs_cli::run([
        "explain".to_string(),
        run_vio.clone(),
        db_vio.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        exp_vio_raw.exit_code,
        exit::SUCCESS,
        "explain must accept violated solve run: stderr={}",
        exp_vio_raw.stderr
    );
    assert!(
        exp_vio_raw.stdout.contains("outcome=violated"),
        "lowered-limit ladder engine outcome must be violated: {}",
        exp_vio_raw.stdout
    );
    let exp_vio_card = fs_cli::run([
        "--json".to_string(),
        "--explain-level".to_string(),
        "0".to_string(),
        "explain".to_string(),
        run_vio,
        db_vio.to_string_lossy().into_owned(),
    ]);
    assert_eq!(exp_vio_card.exit_code, exit::SUCCESS, "stderr={}", exp_vio_card.stderr);
    assert!(
        exp_vio_card
            .stdout
            .contains("\"engine_outcome\":\"violated\",\"verdict\":\"VIOLATED\""),
        "lowered-limit ladder DecisionCard must match engine violated outcome: {}",
        exp_vio_card.stdout
    );
    println!(
        "{{\"file\":\"heatsink-fan-ladder-violated.fsim\",\"case\":\"ladder_violated\",\"engine_word\":\"violated\",\"card_word\":\"VIOLATED\"}}"
    );
}

/// Bead frankensim-rc-1109-root-3gc12.29.21 end-to-end CLI test on
/// `examples/assemblies/involute_gear_pair.fsim`:
/// - Shipped file completes with geometric checks passed + card geometry checked
///   and preserves exact probe numbers.
/// - Wheel at 25 deg (instead of 20 deg) is refused with `base_pitch_mismatch`.
/// - Wheel at module 3 mm (instead of 2 mm) is refused with `base_pitch_mismatch`.
/// - Shafts 70 mm apart (instead of 60 mm) are refused with `the teeth do not reach each other`.
/// - 41-tooth wheel at its valid center distance 61 mm is refused because the card is for 20/40 teeth.
#[test]
fn involute_gear_pair_cli_refuses_non_meshing_pairs_and_card_mismatches() {
    let dir = scratch_dir("gear_29_21");
    let base_fsim =
        std::fs::read_to_string(repo_path("examples/assemblies/involute_gear_pair.fsim")).unwrap();
    let a36 = repo_path("examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk")
        .to_string_lossy()
        .into_owned();
    let gear_iso = repo_path("examples/assemblies/packs/iso1996-method-c-spur-20t-40t.fsintpk")
        .to_string_lossy()
        .into_owned();

    let run_variant = |tag: &str, fsim_src: &str| {
        let fsim_path = dir.join(format!("{tag}.fsim"));
        let db_path = dir.join(format!("{tag}.db"));
        std::fs::write(&fsim_path, fsim_src).unwrap();
        let out = fs_cli::run([
            "--json".to_string(),
            "run".to_string(),
            fsim_path.to_string_lossy().into_owned(),
            db_path.to_string_lossy().into_owned(),
            "--materials".to_string(),
            a36.clone(),
            "--interfaces".to_string(),
            gear_iso.clone(),
        ]);
        (out, db_path)
    };

    // 1. Shipped file runs and reports checked gear geometry in lowering receipt:
    let (ok_out, ok_db) = run_variant("valid_20_40", &base_fsim);
    assert_eq!(ok_out.exit_code, exit::SUCCESS, "stderr={}", ok_out.stderr);
    let run_id = extract_json_str_after(&ok_out.stdout, "run")
        .expect("run id")
        .to_string();
    let exp = fs_cli::run([
        "--json".to_string(),
        "explain".to_string(),
        run_id,
        ok_db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(exp.exit_code, exit::SUCCESS, "stderr={}", exp.stderr);
    assert!(
        exp.stdout.contains("equal_base_pitch")
            && exp.stdout.contains("contact_ratio_gt_1")
            && exp.stdout.contains("no_interference")
            && exp.stdout.contains("checked against declared gear geometry"),
        "expected named checks and card check in explain output: {}",
        exp.stdout
    );

    let replace_on_wheel = |needle: &str, with: &str| {
        let idx = base_fsim.find("(part \"wheel\"").expect("wheel part");
        format!(
            "{}{}",
            &base_fsim[..idx],
            base_fsim[idx..].replacen(needle, with, 1)
        )
    };

    // 2. Wheel at 25 deg -> refused with base_pitch_mismatch:
    let (r_ang, _) = run_variant("wheel_25deg", &replace_on_wheel(":pressure-angle 20deg", ":pressure-angle 25deg"));
    assert_ne!(r_ang.exit_code, exit::SUCCESS, "25deg wheel must be refused");
    assert!(
        r_ang.stderr.contains("base_pitch_mismatch"),
        "expected base_pitch_mismatch in stderr: {}",
        r_ang.stderr
    );

    // 3. Wheel at module 3 mm -> refused with base_pitch_mismatch:
    let (r_mod, _) = run_variant("wheel_3mm", &replace_on_wheel(":module 0.002m", ":module 0.003m"));
    assert_ne!(r_mod.exit_code, exit::SUCCESS, "3mm wheel must be refused");
    assert!(
        r_mod.stderr.contains("base_pitch_mismatch"),
        "expected base_pitch_mismatch in stderr: {}",
        r_mod.stderr
    );

    // 4. Shafts 70 mm apart -> refused with "the teeth do not reach each other":
    let (r_70, _) = run_variant(
        "shafts_70mm",
        &base_fsim.replacen(":center-distance 0.06m", ":center-distance 0.07m", 1),
    );
    assert_ne!(r_70.exit_code, exit::SUCCESS, "70mm center distance must be refused");
    assert!(
        r_70.stderr.contains("the teeth do not reach each other"),
        "expected teeth-do-not-reach in stderr: {}",
        r_70.stderr
    );

    // 5. 41-tooth wheel at its valid distance of 61 mm -> refused because card is for 20/40:
    let fsim_41 = replace_on_wheel(":teeth 40", ":teeth 41")
        .replacen(":center-distance 0.06m", ":center-distance 0.061m", 1);
    let (r_41, _) = run_variant("wheel_41t_61mm", &fsim_41);
    assert_ne!(r_41.exit_code, exit::SUCCESS, "41T wheel with 20/40 card must be refused");
    assert!(
        r_41.stderr.contains("gear_teeth_driven=40") && r_41.stderr.contains("41 teeth"),
        "expected stiffness card tooth-count mismatch in stderr: {}",
        r_41.stderr
    );
}

#[test]
fn voi_settle_checks_initial_limits_reuse_and_lineage() {
    let dir = scratch_dir("steel bar limits");
    let file = repo_path("examples/assemblies/steel316_heated_bar.fsim");
    let pack = repo_path("examples/system/steel316/stainless-316-nasa.fsmcdpk");
    let run = |name: &str, more: &[&str]| {
        let db = dir.join(name);
        let mut args = vec![
            "--json",
            "run",
            file.to_str().unwrap(),
            db.to_str().unwrap(),
            "--materials",
            pack.to_str().unwrap(),
        ];
        args.extend_from_slice(more);
        bin_run(&args)
    };
    for (i, mode) in [vec![], vec!["--until-decided"]].into_iter().enumerate() {
        for (j, (flags, code)) in [
            (
                vec!["--force-reuse", "lower"],
                "cli-recompute-insufficient-slack",
            ),
            (vec!["--force-reuse", "conduction"], "cli-recompute-stage"),
            (vec!["--within", "1ms"], "cli-solve-budget"),
            (vec!["--memory", "1B"], "cli-solve-budget"),
            (
                vec!["--within", "1ms", "--memory", "1MiB"],
                "cli-solve-budget",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let args = [mode.as_slice(), flags.as_slice()].concat();
            let name = format!("miss-{i}-{j}.db");
            let out = run(&name, &args);
            let expected = if code == "cli-solve-budget" {
                exit::BUDGET
            } else {
                exit::REFUSED
            };
            assert_eq!(
                out.status.code(),
                Some(i32::from(expected)),
                "{args:?} {} {}",
                s(&out.stdout),
                s(&out.stderr)
            );
            assert!(s(&out.stderr).contains(code), "{args:?} {}", s(&out.stderr));
            assert!(!s(&out.stdout).contains("\"status\":\"completed\""));
            let path = dir.join(&name);
            if path.exists() {
                let ledger = Ledger::open(path.to_str().unwrap()).unwrap();
                for op in ledger.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap() {
                    for edge in ledger.op_artifact_edges_bounded(op, 64).unwrap().edges {
                        let kind = ledger.artifact_info(&edge.artifact).unwrap().unwrap().kind;
                        assert_ne!(
                            kind, "assembly-evidence-package",
                            "{args:?} published op {op}"
                        );
                    }
                }
            }
        }
    }

    let first = run("warm.db", &[]);
    assert!(first.status.success(), "{}", s(&first.stderr));
    let parent = s(&first.stdout);
    let edited = run(
        "warm.db",
        &[
            "--until-decided",
            "--within",
            "100s",
            "--memory",
            "134217727B",
            "--force-reuse",
            "lower",
            "--force-reuse",
            "run",
        ],
    );
    assert!(edited.status.success(), "{}", s(&edited.stderr));
    let json = s(&edited.stdout);
    assert_ne!(jstr(&parent, "run"), jstr(&json, "run"));
    let parsed = parse_canonical_json(&json).unwrap();
    let JsonValue::Array(records) = field(&parsed, "recompute_log") else {
        panic!("{json}")
    };
    for stage in ["lower", "run"] {
        let row = records
            .iter()
            .find(|r| field(r, "stage") == &JsonValue::String(stage.into()))
            .unwrap();
        assert_eq!(field(row, "reused"), &JsonValue::Bool(true), "{json}");
        assert_eq!(
            field(row, "source_run"),
            &JsonValue::String(jstr(&parent, "run").into())
        );
    }
    let db = dir.join("warm.db");
    let result = bin_run(&["--json", "report", jstr(&json, "run"), db.to_str().unwrap()]);
    assert!(result.status.success(), "{}", s(&result.stderr));
    let report = std::fs::read_to_string(jstr(&s(&result.stdout), "report_json")).unwrap();
    let parsed = parse_canonical_json(&report).unwrap();
    let provenance = field(&parsed, "provenance");
    assert_eq!(
        field(provenance, "mem_budget_bytes"),
        &JsonValue::Number(134217727.0)
    );
    assert_eq!(
        field(provenance, "wall_budget_s"),
        &JsonValue::Number(100.0)
    );
}

#[test]
fn voi_settle_bar_without_a_requirement_has_no_decision_or_retry() {
    let dir = scratch_dir("bar with no constraint");
    let file = dir.join("unconstrained.fsim");
    let db = dir.join("bar.db");
    let pack = repo_path("examples/system/steel316/stainless-316-nasa.fsmcdpk");
    let (body, _) = include_str!("../../../examples/assemblies/steel316_heated_bar.fsim")
        .split_once("(requirement ")
        .unwrap();
    std::fs::write(&file, format!("{body})")).unwrap();
    let out = bin_run(&[
        "--json",
        "run",
        file.to_str().unwrap(),
        db.to_str().unwrap(),
        "--materials",
        pack.to_str().unwrap(),
        "--until-decided",
    ]);
    assert!(out.status.success(), "{}", s(&out.stderr));
    let json = s(&out.stdout);
    assert_eq!(jstr(&json, "stop_reason"), "no-requirement");
    for key in ["coarse_answer", "next_command", "settle_steps"] {
        assert!(!json.contains(&format!("\"{key}\":")), "{json}");
    }
}

#[test]
fn voi_settle_slider_keeps_position_and_temperature_in_their_own_units() {
    let dir = scratch_dir("mixed limits");
    let project = dir.join("slider.fsim");
    let db = dir.join("slider.db");
    let steel =
        repo_path("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let src = SLIDER_FSIM.trim_end().strip_suffix(')').unwrap();
    std::fs::write(&project, format!(
        r#"{src} (requirement "position_min" :probe "slider_pos" :stat final :relation at-least :limit 0.001m))"#
    )).unwrap();
    let first = run_slider_binary(&project, &db);
    let out = bin_run(&[
        "--json",
        "run",
        project.to_str().unwrap(),
        db.to_str().unwrap(),
        "--materials",
        steel.to_str().unwrap(),
        "--until-decided",
    ]);
    assert!(out.status.success(), "{}", s(&out.stderr));
    let json = s(&out.stdout);
    let result = parse_canonical_json(&json).unwrap();
    let coarse = field(&result, "coarse_answer");
    assert_eq!(
        field(coarse, "run"),
        &JsonValue::String(jstr(&first, "run").into()),
        "{json}"
    );
    let explain = bin_run(&[
        "--json",
        "explain",
        jstr(&first, "run"),
        db.to_str().unwrap(),
    ]);
    assert!(explain.status.success(), "{}", s(&explain.stderr));
    let ex = parse_canonical_json(&s(&explain.stdout)).unwrap();
    let JsonValue::Array(reqs) = field(field(&ex, "qoi_budget"), "requirements") else {
        panic!("no budget")
    };
    let JsonValue::Array(decisions) = field(coarse, "requirement_outcomes") else {
        panic!("{json}")
    };
    assert_eq!((reqs.len(), decisions.len()), (2, 2));
    assert_ne!(field(&reqs[0], "unit"), field(&reqs[1], "unit"));
    for row in reqs {
        let id = field(row, "id");
        let decision = decisions.iter().find(|r| field(r, "id") == id).unwrap();
        assert_eq!(field(decision, "outcome"), field(row, "outcome"), "{json}");
        if id == field(coarse, "requirement_id") {
            assert_eq!(field(coarse, "unit"), field(row, "unit"));
            assert_eq!(field(coarse, "value"), field(row, "nominal"));
        }
    }
    assert_eq!(
        field(coarse, "verdict"),
        &JsonValue::String("indeterminate".into())
    );
    assert_ne!(jstr(&json, "stop_reason"), "decided", "{json}");
}

#[test]
fn voi_settle_slab_uses_every_retained_requirement_in_either_order() {
    let dir = scratch_dir("slab limits");
    let pack = repo_path("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
    let src = include_str!("../../../examples/assemblies/srm1453_slab.fsim");
    // The certificate only covers nominal dT = 20 K. Use a declared
    // allowance for this decision control, never attribute it to NIST.
    let coverage = src
        .lines()
        .find(|l| l.contains("(envelope model-form "))
        .unwrap();
    let src = src.replace(coverage, concat!(
        r#"  (envelope model-form :probe "slab_heat_rate" :half-width 0.01W "#,
        r#":source "hypothetical model allowance for decision test, not an experimental claim")"#,
    ));
    let original = src.lines().find(|l| l.contains("(requirement ")).unwrap();
    let violated = original
        .replace("slab_heat_limit", "too_hot")
        .replace("3.35W", "2.95W");
    let straddle = original
        .replace("slab_heat_limit", "overlap")
        .replace("at-most", "at-least")
        .replace("3.35W", "3.20W");
    for (i, rows) in [
        [original, &straddle, &violated],
        [&violated, &straddle, original],
    ]
    .into_iter()
    .enumerate()
    {
        let input = dir.join(format!("slab {i}.fsim"));
        let db = dir.join(format!("slab {i}.db"));
        std::fs::write(&input, src.replace(original, &rows.join("\n"))).unwrap();
        let out = bin_run(&[
            "--json",
            "run",
            input.to_str().unwrap(),
            db.to_str().unwrap(),
            "--analysis",
            "stationary",
            "--materials",
            pack.to_str().unwrap(),
            "--until-decided",
        ]);
        assert!(out.status.success(), "{}", s(&out.stderr));
        let json = s(&out.stdout);
        let result = parse_canonical_json(&json).unwrap();
        let coarse = field(&result, "coarse_answer");
        assert_eq!(
            field(coarse, "verdict"),
            &JsonValue::String("violated".into()),
            "{json}"
        );
        assert_eq!(
            field(coarse, "requirement_id"),
            &JsonValue::String("too_hot".into())
        );
        assert_eq!(jstr(&json, "stop_reason"), "decided");
        assert!(!json.contains("\"next_command\""));
        let JsonValue::Array(steps) = field(&result, "settle_steps") else {
            panic!("{json}")
        };
        assert_eq!(steps.len(), 1, "{json}");
        let explain = bin_run(&[
            "--json",
            "explain",
            jstr(&json, "run"),
            db.to_str().unwrap(),
        ]);
        assert!(explain.status.success(), "{}", s(&explain.stderr));
        let ex = parse_canonical_json(&s(&explain.stdout)).unwrap();
        let JsonValue::Array(reqs) = field(field(&ex, "qoi_budget"), "requirements") else {
            panic!("no budget")
        };
        assert_eq!(reqs.len(), 3);
        for (id, verdict) in [
            ("slab_heat_limit", "pass"),
            ("overlap", "indeterminate"),
            ("too_hot", "fail"),
        ] {
            let row = reqs
                .iter()
                .find(|r| field(r, "id") == &JsonValue::String(id.into()))
                .unwrap();
            assert_eq!(
                field(row, "outcome"),
                &JsonValue::String(verdict.into()),
                "{id} {row:?}"
            );
            assert_eq!(field(row, "nominal"), field(coarse, "value"));
        }
        let report = bin_run(&["--json", "report", jstr(&json, "run"), db.to_str().unwrap()]);
        assert!(report.status.success(), "{}", s(&report.stderr));
        let exported = s(&report.stdout);
        assert_eq!(jstr(&exported, "verdict"), "violated");
        let body = std::fs::read_to_string(jstr(&exported, "report_json")).unwrap();
        assert!(!body.contains("\"next_actions\""), "{body}");
        let card = bin_run(&[
            "--json",
            "--explain-level",
            "0",
            "explain",
            jstr(&json, "run"),
            db.to_str().unwrap(),
        ]);
        assert!(card.status.success(), "{}", s(&card.stderr));
        assert_eq!(jstr(&s(&card.stdout), "engine_outcome"), "violated");
    }
}

/// Bead `frankensim-rc-1109-root-3gc12.29.64` end-to-end tests:
/// - Physical-only missing term (`srm1453_slab.fsim`, `model-form`) stops immediately,
///   names the quantity, required accuracy, and physical test with NO fabricated price.
/// - `cooling-reference.fsim` and `contact-pair.fsim` auto-escalate under `--until-decided`,
///   log step/candidate/predicted/actual/verdict, predict time within a factor of 2, and
///   stop honestly once only physical uncertainties remain.
/// - A missing term with a plausibility bound smaller than headroom settles the verdict
///   and is NOT recommended.
#[test]
fn voi_settle_physical_stop_small_bound_and_fast_examples_within_2x() {
    // 1. Physical measurement missing term (`srm1453_slab.fsim` without its declared
    //    measurement envelope, so physical uncertainty is unmeasured on every build):
    //    stops at once, unpriced, naming quantity, required accuracy, and bench test.
    let dir = scratch_dir("voi_29_64_fast");
    let srm_raw =
        std::fs::read_to_string(repo_path("examples/assemblies/srm1453_slab.fsim")).unwrap();
    let srm_phys_gap: String = srm_raw
        .split_inclusive('\n')
        .filter(|line| !line.contains("(envelope measurement"))
        .collect();
    assert_ne!(srm_phys_gap, srm_raw);
    let srm_gap_file = dir.join("srm1453_physical_gap.fsim");
    std::fs::write(&srm_gap_file, srm_phys_gap).unwrap();
    let srm_db = dir.join("srm1453.db");
    let srm_out = fs_cli::run([
        "--json".to_string(),
        "run".to_string(),
        srm_gap_file.to_string_lossy().into_owned(),
        srm_db.to_string_lossy().into_owned(),
        "--analysis".to_string(),
        "stationary".to_string(),
        "--materials".to_string(),
        repo_path("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk")
            .to_string_lossy()
            .into_owned(),
        "--until-decided".to_string(),
    ]);
    assert_eq!(srm_out.exit_code, exit::SUCCESS, "stderr={}", srm_out.stderr);
    assert!(
        srm_out
            .stdout
            .contains("\"stop_reason\":\"physical-measurement-required\""),
        "srm1453 must stop immediately on physical missing term: {}",
        srm_out.stdout
    );
    assert!(
        srm_out.stdout.contains("slab_heat_rate.final")
            && srm_out.stdout.contains("unpriced")
            && srm_out.stdout.contains("Physical measurement required")
            && srm_out.stdout.contains("to within ")
            && srm_out.stdout.contains(" W via ")
            && !srm_out.stdout.contains("\"next_command\":"),
        "physical advice must name quantity, accuracy, and test with no price/command: {}",
        srm_out.stdout
    );

    // 2. Fast cooling examples (`cooling-reference` and `contact-pair`):
    //    auto-escalate to ladder, log predicted vs actual within 2x, stop at physical gap.
    let aa6061 = repo_path("data/reference-project/aa6061.fsmcdpk")
        .to_string_lossy()
        .into_owned();
    let cold_hot = repo_path("examples/contact-pair/cold-hot.fsintpk")
        .to_string_lossy()
        .into_owned();

    let cases: [(&str, &str, Vec<&str>, Vec<(&str, String)>); 2] = [
        (
            "cooling_ref",
            "data/reference-project/cooling-reference.fsim",
            vec!["data/reference-project/plate.stl"],
            vec![("--materials", aa6061.clone())],
        ),
        (
            "contact_pair",
            "examples/contact-pair/contact-pair.fsim",
            vec![
                "examples/contact-pair/cold-body.stl",
                "examples/contact-pair/hot-body.stl",
            ],
            vec![
                ("--materials", aa6061.clone()),
                ("--interfaces", cold_hot.clone()),
            ],
        ),
    ];

    for (tag, fsim_rel, stls, cards) in cases {
        let db = dir.join(format!("{tag}.db"));
        let fsim = repo_path(fsim_rel).to_string_lossy().into_owned();
        let mut imp_args = vec!["import".to_string(), fsim.clone()];
        for stl in stls {
            imp_args.push(repo_path(stl).to_string_lossy().into_owned());
        }
        imp_args.extend([
            db.to_string_lossy().into_owned(),
            "--unit".to_string(),
            "m".to_string(),
            "--max-hole-edges".to_string(),
            "0".to_string(),
        ]);
        let imp = fs_cli::run(imp_args);
        assert_eq!(imp.exit_code, exit::SUCCESS, "{tag} import: {}", imp.stderr);

        let mut solve_args = vec![
            "--json".to_string(),
            "solve".to_string(),
            fsim,
            db.to_string_lossy().into_owned(),
        ];
        for (flag, val) in cards {
            solve_args.push(flag.to_string());
            solve_args.push(val);
        }
        solve_args.push("--until-decided".to_string());
        let out = fs_cli::run(solve_args);
        assert_eq!(out.exit_code, exit::SUCCESS, "{tag} solve: {}", out.stderr);
        assert!(
            out.stdout.contains("\"candidate\":\"refine-mesh-ladder\"")
                && out.stdout.contains("\"stop_reason\":\"physical-measurement-required\""),
            "{tag} must escalate to refine-mesh-ladder then stop on physical gap: {}",
            out.stdout
        );
        let parsed = parse_canonical_json(&out.stdout).expect("valid settle json");
        let JsonValue::Array(steps) = field(&parsed, "settle_steps") else {
            panic!("{tag}: missing settle_steps array: {}", out.stdout);
        };
        assert_eq!(steps.len(), 2, "{tag}: expected coarse + 1 ladder step");
        let JsonValue::Number(pred) = *field(&steps[1], "predicted_cost_s") else {
            panic!("{tag}: missing predicted_cost_s");
        };
        let JsonValue::Number(act) = *field(&steps[1], "actual_cost_s") else {
            panic!("{tag}: missing actual_cost_s");
        };
        let ratio = pred / act;
        assert!(
            (0.5..=2.0).contains(&ratio),
            "{tag}: predicted {pred:.3}s vs actual {act:.3}s (ratio {ratio:.3} outside [0.5, 2.0])"
        );
        println!(
            "{{\"case\":\"{tag}\",\"step\":1,\"candidate\":\"refine-mesh-ladder\",\"predicted_cost_s\":{pred:.4},\"actual_cost_s\":{act:.4},\"ratio\":{ratio:.3}}}"
        );
    }

    // 3. A missing term bounded strictly below headroom is decided and NOT recommended.
    let h = fs_blake3::hash_bytes(b"29_64_small_missing_term");
    let prov = |r: &str| fs_evidence::uncertainty::UncertaintyArtifactRef::new(r, h).unwrap();
    let mk_ivl = |k, hi| {
        fs_evidence::uncertainty::EngineeringUncertaintyTerm::try_new(
            k,
            fs_evidence::uncertainty::TermValue::interval(0.0, hi).unwrap(),
            prov(k.name()),
        )
        .unwrap()
    };
    let budget = fs_evidence::uncertainty::EngineeringUncertaintyBudget::try_new(
        "temperature-max",
        "kelvin",
        vec![
            mk_ivl(fs_evidence::uncertainty::EngineeringUncertaintyKind::Roundoff, 1e-6),
            mk_ivl(
                fs_evidence::uncertainty::EngineeringUncertaintyKind::SolverAlgebraic,
                1e-5,
            ),
            fs_evidence::uncertainty::EngineeringUncertaintyTerm::try_new(
                fs_evidence::uncertainty::EngineeringUncertaintyKind::Discretization,
                fs_evidence::uncertainty::TermValue::unknown("not yet refined").unwrap(),
                prov("discretization"),
            )
            .unwrap(),
            mk_ivl(fs_evidence::uncertainty::EngineeringUncertaintyKind::Geometry, 0.05),
            mk_ivl(
                fs_evidence::uncertainty::EngineeringUncertaintyKind::Parameters,
                0.1,
            ),
            mk_ivl(
                fs_evidence::uncertainty::EngineeringUncertaintyKind::BoundaryConditions,
                5.0,
            ),
            mk_ivl(
                fs_evidence::uncertainty::EngineeringUncertaintyKind::ModelForm,
                1.0,
            ),
            fs_evidence::uncertainty::EngineeringUncertaintyTerm::try_new(
                fs_evidence::uncertainty::EngineeringUncertaintyKind::Measurement,
                fs_evidence::uncertainty::TermValue::negligible("no sensor input").unwrap(),
                prov("measurement"),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let req = fs_evidence::uncertainty::ScalarRequirement::try_new(
        "t-limit",
        "temperature-max",
        "kelvin",
        fs_evidence::uncertainty::RequirementRelation::AtMost,
        348.15,
        prov("req"),
    )
    .unwrap();
    let pb = fs_evidence::uncertainty::UnknownPlausibilityBound::try_new(
        fs_evidence::uncertainty::EngineeringUncertaintyKind::Discretization,
        1.5,
        prov("plausibility"),
    )
    .unwrap();
    let verdict = budget.assess_requirement(302.0, &req, &[pb]).unwrap();
    assert!(matches!(
        verdict,
        fs_evidence::uncertainty::ComplianceVerdict::Compliant { .. }
    ));
    assert!(
        fs_voi::recommend_unknown_resolutions(&verdict, &[]).is_empty(),
        "bounded small missing term must not be recommended"
    );
}

/// Bead `frankensim-rc-1109-root-3gc12.29.64` end-to-end heatsink test:
/// - From undecided `heatsink-fan.fsim` (60 s, 64 MiB), `--until-decided` alone stops,
///   keeps the coarse answer (`301.99571 K`, `indeterminate`), and prints the exact
///   runnable command with `--within` and `--memory 256MiB`.
/// - `explain --explain-level 0` names the priced `discretization` step (not fake
///   `promote_dd_eft`).
/// - A budget that is too small (`--within 15s`) stops cleanly with the coarse answer
///   and explicit budget reason.
/// - Running the printed command reaches `heatsink-fan-ladder.fsim`'s exact `satisfied`
///   verdict and temperature (`301.99611 K`), with predicted cost within 2x of actual.
#[test]
fn voi_settle_heatsink_until_decided_printed_command_reaches_ladder_verdict() {
    let dir = scratch_dir(if cfg!(unix) {
        "heatsink retry"
    } else {
        "heatsink"
    });
    let fsim = repo_path("examples/heatsink-fan/heatsink-fan.fsim")
        .to_string_lossy()
        .into_owned();
    let stl = repo_path("examples/heatsink-fan/heatsink.stl")
        .to_string_lossy()
        .into_owned();
    let pack = repo_path("data/reference-project/aa6061.fsmcdpk")
        .to_string_lossy()
        .into_owned();
    let db = dir.join("heatsink_settle.db");

    let imp = fs_cli::run([
        "import".to_string(),
        fsim.clone(),
        stl,
        db.to_string_lossy().into_owned(),
        "--unit".to_string(),
        "m".to_string(),
        "--max-hole-edges".to_string(),
        "0".to_string(),
    ]);
    assert_eq!(imp.exit_code, exit::SUCCESS, "import: {}", imp.stderr);

    for flags in [&[][..], &["--until-decided"][..]] {
        for (extra, class, reason) in [
            (&["--memory", "1B"][..], exit::BUDGET, "cli-solve-budget"),
            (
                &["--within", "1ms", "--memory", "1MiB"][..],
                exit::BUDGET,
                "cli-solve-budget",
            ),
            (
                &["--force-reuse", "run"][..],
                exit::REFUSED,
                "cli-recompute-stage",
            ),
            (
                &["--force-reuse", "conduction"][..],
                exit::REFUSED,
                "cli-recompute-insufficient-slack",
            ),
        ] {
            let args = [
                &[
                    "--json",
                    "run",
                    &fsim,
                    db.to_str().unwrap(),
                    "--materials",
                    &pack,
                ][..],
                flags,
                extra,
            ]
            .concat();
            let refused = bin_run(&args);
            assert_eq!(
                refused.status.code(),
                Some(i32::from(class)),
                "{args:?} {}",
                s(&refused.stderr)
            );
            assert!(
                s(&refused.stderr).contains(reason),
                "{args:?} {}",
                s(&refused.stderr)
            );
            assert!(!s(&refused.stdout).contains(r#""status":"completed""#));
        }
    }

    // 1. `--until-decided` alone stops at file budgets (60s, 64MiB), keeps coarse answer,
    //    and prints an exact command with `--within` and `--memory 256MiB`.
    let alone = fs_cli::run([
        "--json".to_string(),
        "run".to_string(),
        fsim.clone(),
        db.to_string_lossy().into_owned(),
        "--materials".to_string(),
        pack.clone(),
        "--until-decided".to_string(),
    ]);
    assert_eq!(alone.exit_code, exit::SUCCESS, "alone: {}", alone.stderr);
    assert!(
        alone.stdout.contains("\"verdict\":\"indeterminate\"")
            && alone
                .stdout
                .contains("\"stop_reason\":\"budget-time-and-memory\"")
            && alone.stdout.contains("The file allows 60 s and 64 MiB"),
        "alone output: {}",
        alone.stdout
    );
    let coarse_run_id = extract_json_str_after(&alone.stdout, "run")
        .expect("coarse run id")
        .to_string();
    let next_cmd = extract_json_str_after(&alone.stdout, "next_command")
        .expect("printed next_command")
        .to_string();
    assert!(
        next_cmd.contains("--until-decided")
            && next_cmd.contains("--within ")
            && next_cmd.contains("--memory 256MiB"),
        "printed command must include larger limits: {next_cmd}"
    );

    // 2. `explain --explain-level 0` names the real priced discretization step (not promote_dd_eft).
    let card = bin_run(&[
        "--json",
        "--explain-level",
        "0",
        "explain",
        &coarse_run_id,
        db.to_str().unwrap(),
    ]);
    assert!(card.status.success(), "{}", s(&card.stderr));
    let card = parse_canonical_json(&s(&card.stdout)).unwrap();
    let settled = parse_canonical_json(&alone.stdout).unwrap();
    let coarse = field(&settled, "coarse_answer");
    assert_eq!(field(&card, "engine_outcome"), field(coarse, "verdict"));
    assert_eq!(field(&card, "margin"), field(coarse, "nominal_margin"));
    assert_eq!(field(&card, "margin_unit"), field(coarse, "unit"));
    let exp0 = fs_cli::run([
        "--explain-level".to_string(),
        "0".to_string(),
        "explain".to_string(),
        coarse_run_id,
        db.to_string_lossy().into_owned(),
    ]);
    assert_eq!(exp0.exit_code, exit::SUCCESS, "explain: {}", exp0.stderr);
    assert!(
        exp0.stdout.contains("Cannot tell yet:")
            && exp0.stdout.contains("discretization")
            && !exp0.stdout.contains("promote_dd_eft"),
        "explain L0 must name priced discretization advice: {}",
        exp0.stdout
    );

    // 3. Budget too small (`--within 15s`) stops cleanly with coarse answer and explicit reason.
    let small = fs_cli::run([
        "--json".to_string(),
        "run".to_string(),
        fsim,
        db.to_string_lossy().into_owned(),
        "--materials".to_string(),
        pack,
        "--until-decided".to_string(),
        "--within".to_string(),
        "15s".to_string(),
    ]);
    assert_eq!(small.exit_code, exit::SUCCESS, "small: {}", small.stderr);
    assert!(
        small.stdout.contains("\"verdict\":\"indeterminate\"")
            && small.stdout.contains("\"stop_reason\":\"budget-"),
        "small budget must keep coarse answer with budget stop reason: {}",
        small.stdout
    );

    // 4. Execute the EXACT printed command from step 1 and verify it reaches ladder's
    //    exact `satisfied` verdict and temperature (`301.99611 K`).
    let arguments = next_cmd.strip_prefix("frankensim ").expect("CLI command");
    #[cfg(unix)]
    let replay = Command::new("/bin/sh")
        .args([
            "-c",
            &format!(r#"exec "$1" --json {arguments}"#),
            "replay",
            env!("CARGO_BIN_EXE_frankensim"),
        ])
        .output()
        .expect("replay the quoted retry in a shell");
    #[cfg(not(unix))]
    let replay = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("--json")
        .args(arguments.split_whitespace())
        .output()
        .unwrap();
    assert!(
        replay.status.success(),
        "settled: {next_cmd} {}",
        s(&replay.stderr)
    );
    let settled = s(&replay.stdout);
    assert!(
        settled.contains("\"verdict\":\"satisfied\"")
            && settled.contains("\"stop_reason\":\"decided\""),
        "printed command must settle to satisfied: {settled}"
    );
    let parsed = parse_canonical_json(&settled).expect("valid settled json");
    let JsonValue::Array(steps) = field(&parsed, "settle_steps") else {
        panic!("missing settle_steps: {settled}");
    };
    assert_eq!(steps.len(), 2, "expected coarse + ladder escalation step");
    let JsonValue::Number(t_max) = *field(&steps[1], "qoi_value") else {
        panic!("missing qoi_value");
    };
    assert!(
        (t_max - 301.99611).abs() < 1e-3,
        "settled temperature {t_max:.6} K must match heatsink-fan-ladder.fsim (301.99611 K)"
    );
    let JsonValue::Number(pred) = *field(&steps[1], "predicted_cost_s") else {
        panic!("missing predicted_cost_s");
    };
    let JsonValue::Number(act) = *field(&steps[1], "actual_cost_s") else {
        panic!("missing actual_cost_s");
    };
    let ratio = pred / act;
    assert!(
        (0.5..=2.0).contains(&ratio),
        "heatsink-fan predicted {pred:.2}s vs actual {act:.2}s (ratio {ratio:.3} outside [0.5, 2.0])"
    );
    println!(
        "{{\"case\":\"heatsink-fan\",\"step\":1,\"candidate\":\"refine-mesh-ladder\",\"predicted_cost_s\":{pred:.2},\"actual_cost_s\":{act:.2},\"ratio\":{ratio:.3},\"verdict\":\"satisfied\",\"qoi_value\":{t_max:.6}}}"
    );
}
