//! Native studies through the program executor, not a sampler/solver stub.
#[path = "../src/json_read.rs"]
mod json_read;
use json_read::JsonValue as J;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const SOURCE: &str = r#"(fsim-uncertainty-study
 :version 1 :project "cooling-reference.fsim" :samples 4 :seed 29
 :wall-time 120s :method monte-carlo :correlation independent :qoi "temperature-max"
 :geometry ((mesh :role "enclosure" :path "plate.stl" :unit "m" :max-hole-edges 0))
 :materials ("aa6061.fsmcdpk") :interfaces ()
 :parameters (
  (uniform :name "power" :target power :entity "air" :low 4W :high 6W)
  (uniform :name "ambient" :target convection-temperature :entity "air" :low 294K :high 300K)))"#;

fn invoke(args: &[&str], expected: u8) -> (J, String) {
    let out = fs_cli::run(args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(out.exit_code, expected, "{args:?}\n{}\n{}", out.stdout, out.stderr);
    (J::parse(&out.stdout).unwrap(), out.stderr)
}
fn program(body: &str) -> String {
    format!(r#"(study "native-study-program"
 (seed 0x7) (versions (constellation :lock "2026-07"))
 (budget (wall 120s) (mem 128MiB))
 (capability :cores 1 :mem 128MiB :wall 120s :ops (cooling.*))
 (let project (cooling.project "assets/cooling-reference.fsim"))
 {body})"#)
}
fn source(qmc: bool, copula: bool, control: bool) -> String {
    let mut s = SOURCE.to_string();
    if qmc { s = s.replace("monte-carlo", "quasi-monte-carlo :qmc (owen-scrambled-sobol :replicates 2 :samples-per-replicate 2)"); }
    if copula { s = s.replace("independent", "(gaussian-copula :latent-correlation ((1 0.5) (0.5 1)))"); }
    if control { s = s.replace(":version 1", ":version 3 :mean-control (nominal-adjoint :max-solves 1)"); }
    s
}
struct Fixture { root: PathBuf, assets: PathBuf }
impl Fixture {
    fn new(source: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = loop {
            let p = std::env::temp_dir().join(format!("fs-script-study-{}-{}",
                std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            match std::fs::create_dir(&p) {
                Ok(()) => break p,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("scratch: {e}"),
            }
        };
        let assets = root.join("assets"); std::fs::create_dir(&assets).unwrap();
        let reference = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/reference-project");
        for name in ["cooling-reference.fsim", "plate.stl", "aa6061.fsmcdpk"] {
            std::fs::copy(reference.join(name), assets.join(name)).unwrap();
        }
        std::fs::write(assets.join("study.fsim"), source).unwrap();
        Self { root, assets }
    }
    fn run(&self, text: &str, tag: &str, expected: u8) -> (J, String) {
        let path = self.root.join(format!("{tag}.fs"));
        std::fs::write(&path, text).unwrap();
        invoke(&["--json", "run", path.to_str().unwrap(), self.ledger(tag).to_str().unwrap()], expected)
    }
    fn direct(&self) -> J {
        invoke(&["--json", "study", self.assets.join("study.fsim").to_str().unwrap(),
            self.ledger("direct").to_str().unwrap()], fs_cli::exit::SUCCESS).0
    }
    fn ledger(&self, tag: &str) -> PathBuf { self.root.join(format!("{tag}.db")) }
    fn report(&self, tag: &str, native: &J) -> Vec<u8> {
        let hash = native.get("receipt").unwrap().str_field("report_json").unwrap();
        fs_ledger::Ledger::open(self.ledger(tag).to_str().unwrap()).unwrap()
            .get_artifact(&fs_blake3::ContentHash::from_hex(hash).unwrap()).unwrap().unwrap()
    }
}
fn child(program: &J) -> &J {
    let steps = program.get("steps").unwrap().as_array().unwrap();
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].str_field("verb"), Some("cooling.study"));
    steps[0].get("result").unwrap()
}

#[test]
fn programs_preserve_native_study_identities_samples_and_estimates() {
    let mut cases = vec![source(false,false,false), source(true,false,false),
        source(false,true,false), source(true,true,false), source(true,true,true)];
    cases.push(SOURCE.replace(":samples 4", ":samples 8").replace("monte-carlo", "sobol-sensitivity"));
    for text in cases {
        let f = Fixture::new(&text);
        let direct = f.direct();
        let declaration = fs_project::uncertainty::UncertaintyStudy::parse(&text).unwrap();
        let pin = fs_blake3::hash_bytes(declaration.canonical().as_bytes()).to_hex();
        let (result, _) = f.run(&program(&format!(
            "(cooling.study project :source \"assets/study.fsim\" :hash \"{pin}\")")),
            "script", fs_cli::exit::SUCCESS);
        assert_eq!(result.str_field("status"), Some("completed"));
        let native = child(&result);
        // Receipt pointers include elapsed wall charges; physical model and
        // report identities, not separately timed invocation pointers, match.
        for field in ["study_id", "model"] {
            assert_eq!(native.get("receipt").unwrap().str_field(field),
                direct.get("receipt").unwrap().str_field(field));
        }
        let actual = f.report("script", native);
        assert_eq!(actual, f.report("direct", &direct), "programs must execute the same native experiment");
        let report = J::parse(std::str::from_utf8(&actual).unwrap()).unwrap();
        assert_eq!(report.str_field("seed"), Some("29"), "do not replace sampling seed with physical seed 7");
    }
}

#[test]
fn interrupted_calibration_stops_later_steps_and_resumes_without_program_or_assets() {
    let f = Fixture::new(&source(true,true,true));
    let direct = f.direct();
    let text = program("(cooling.study project :source \"assets/study.fsim\" :budget 1)\n (cooling.run project :materials (\"assets/aa6061.fsmcdpk\"))");
    let (prefix, _) = f.run(&text, "split", fs_cli::exit::BUDGET);
    assert_eq!(prefix.str_field("status"), Some("stopped"));
    assert_eq!(prefix.f64_field("steps_planned"), Some(2.0));
    let native = child(&prefix); // no second step after the calibration-only budget
    let report = f.report("split", native);
    let report = J::parse(std::str::from_utf8(&report).unwrap()).unwrap();
    assert!(report.get("observations").unwrap().as_array().unwrap().is_empty());
    std::fs::rename(&f.assets, f.root.join("moved-assets")).unwrap();
    std::fs::rename(f.root.join("split.fs"), f.root.join("moved-program.fs")).unwrap();
    let (complete, _) = invoke(&["--json", "study", "--resume", native.str_field("run").unwrap(),
        f.ledger("split").to_str().unwrap()], fs_cli::exit::SUCCESS);
    assert_eq!(f.report("split", &complete), f.report("direct", &direct));
    let (again, _) = invoke(&["--json", "study", "--resume", complete.str_field("run").unwrap(),
        f.ledger("split").to_str().unwrap(), "--budget", "0"], fs_cli::exit::SUCCESS);
    assert_eq!(again, complete);
}

#[test]
fn all_study_clauses_bind_before_an_earlier_import_can_write_a_ledger() {
    let f = Fixture::new(SOURCE);
    let prefix = "(cooling.import project :sources (\"assets/plate.stl\") :unit \"m\" :max-hole-edges 0)\n";
    let step = "(cooling.study project :source \"assets/study.fsim\" :budget 0)";
    for (i, tail) in [
        step.replace(":budget 0", ":budget 257"),
        step.replace(":budget 0", ":hash 7"),
        step.replace(":budget 0", &format!(":hash \"{}\"", "0".repeat(64))),
        step.replace("project :source", "unbound :source"),
    ].iter().enumerate() {
        f.run(&program(&format!("{prefix}{tail}")), &format!("bad-{i}"), fs_cli::exit::REFUSED);
        assert!(!f.ledger(&format!("bad-{i}")).exists());
    }
    let too_small = program(&format!("{prefix}{step}")).replace("wall 120s", "wall 60s");
    let (_, error) = f.run(&too_small, "wall", fs_cli::exit::REFUSED);
    assert!(error.contains("wall allowance")); assert!(!f.ledger("wall").exists());
    std::fs::write(f.assets.join("study.fsim"), SOURCE.replace(":entity \"air\"", ":entity \"missing\"" )).unwrap();
    f.run(&program(&format!("{prefix}{step}")), "target", fs_cli::exit::REFUSED);
    assert!(!f.ledger("target").exists());
    let mut other = fs_project::parse_sexpr_migrating(&std::fs::read_to_string(
        f.assets.join("cooling-reference.fsim")).unwrap()).unwrap().decoded.spec;
    other.power.as_mut().unwrap()[0].watts.value = 6.0;
    std::fs::write(f.assets.join("other.fsim"), fs_project::print_sexpr(&other).unwrap()).unwrap();
    std::fs::write(f.assets.join("study.fsim"), SOURCE.replace("cooling-reference.fsim", "other.fsim")).unwrap();
    let (_, error) = f.run(&program(&format!("{prefix}{step}")), "project", fs_cli::exit::REFUSED);
    assert!(error.contains("physical project differs")); assert!(!f.ledger("project").exists());
}

#[test]
fn physical_refusal_remains_a_failed_native_step_not_a_completed_program() {
    let f = Fixture::new(&SOURCE.replace(":materials (\"aa6061.fsmcdpk\")", ":materials ()"));
    let (result, _) = f.run(&program("(cooling.study project :source \"assets/study.fsim\")\n (cooling.run project)"),
        "refusal", fs_cli::exit::REFUSED);
    assert_eq!(result.str_field("status"), Some("stopped"));
    let native = child(&result);
    assert_eq!(native.str_field("status"), Some("refused"));
    let report = f.report("refusal", native);
    let report = J::parse(std::str::from_utf8(&report).unwrap()).unwrap();
    assert!(report.get("observations").unwrap().as_array().unwrap().is_empty());
    assert_eq!(report.f64_field("evaluations_attempted"), Some(1.0));
}

#[test]
fn missing_or_invalid_late_study_assets_refuse_before_any_program_step() {
    let prefix = "(cooling.import project :sources (\"assets/plate.stl\") :unit \"m\" :max-hole-edges 0)\n";
    let step = "(cooling.study project :source \"assets/study.fsim\" :budget 0)";
    for missing in ["missing.stl", "missing.fsmcdpk"] {
        let source = if missing.ends_with(".stl") {
            SOURCE.replace("plate.stl", missing)
        } else { SOURCE.replace("aa6061.fsmcdpk", missing) };
        let f = Fixture::new(&source);
        let (_, error) = f.run(&program(&format!("{prefix}{step}")), "missing", fs_cli::exit::REFUSED);
        assert!(error.contains(missing), "{error}");
        assert!(!f.ledger("missing").exists(), "preparation must precede even an otherwise valid import");
    }
    let f = Fixture::new(SOURCE);
    std::fs::write(f.assets.join("aa6061.fsmcdpk"), b"invalid normalized card pack").unwrap();
    let (_, error) = f.run(&program(&format!("{prefix}{step}")), "bad-card", fs_cli::exit::REFUSED);
    assert!(error.contains("frankenscript-native-study"), "{error}");
    assert!(!f.ledger("bad-card").exists());
}

#[test]
#[allow(clippy::too_many_lines)]
fn assembly_study_run_enforces_units_qmc_ceiling_tiny_memory_capabilities_and_partial_budget() {
    let bin = env!("CARGO_BIN_EXE_frankensim");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let scratch = std::env::temp_dir().join(format!(
        "fs-script-asm-study-17-8-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&scratch).unwrap();

    let rewrite = |src: &str| {
        src.replace(
            "\"../assemblies/",
            &format!("\"{}/examples/assemblies/", root.display()),
        )
    };
    let fo_src = rewrite(
        &std::fs::read_to_string(root.join("examples/studies/forced_oscillator_adjoint.fsim"))
            .unwrap(),
    );
    let srm_src = rewrite(
        &std::fs::read_to_string(root.join("examples/studies/srm1453_slab_uq.fsim")).unwrap(),
    );

    let run_script = |tag: &str, seed_hex: &str, study_src: &str, budget_clause: &str| -> (u8, String, String, PathBuf) {
        let sp = scratch.join(format!("{tag}.fsim"));
        let prog = scratch.join(format!("{tag}.fs"));
        let db = scratch.join(format!("{tag}.db"));
        let _ = std::fs::remove_file(&db);
        std::fs::write(&sp, study_src).unwrap();
        let script = format!(
            "(study \"asm-study-{tag}\" (seed {seed_hex})\n\
               (versions (constellation :lock \"2026-07\"))\n\
               (budget (wall 60s) (mem 256MiB))\n\
               (capability :cores 1 :mem 256MiB :wall 60s :ops (study.*))\n\
               (study.run \"{}\"{budget_clause}))\n",
            sp.display()
        );
        std::fs::write(&prog, script).unwrap();
        let out = std::process::Command::new(bin)
            .args(["--json", "run", prog.to_str().unwrap(), db.to_str().unwrap()])
            .output()
            .expect("spawn frankensim binary");
        let code = out
            .status
            .code()
            .and_then(|c| u8::try_from(c).ok())
            .unwrap_or(255);
        (
            code,
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
            db,
        )
    };

    // 1. Typed preflight refusals through FrankenScript `(study.run ...)` never create a ledger.
    let cases = [
        (
            "fo_duplicate_load",
            "0x111201",
            fo_src.replace(
                "(variables",
                r#"(variables (var "shadow" :target (source "load") :initial 9N :bounds (2N 25N))"#,
            ),
            "",
            "cli-assembly-study-duplicate-target",
            "shadow",
        ),
        (
            "fo_bad_unit",
            "0x111201",
            fo_src.replace(":target 0.009m", ":target 0.009K"),
            "",
            "cli-assembly-study-unit-mismatch",
            "mass_pos",
        ),
        (
            "srm_bad_unit",
            "0x111204",
            srm_src.replace(":limit 3.35W", ":limit 3.35K"),
            "",
            "cli-assembly-study-unit-mismatch",
            "slab_heat_rate",
        ),
        (
            "qmc_10_rep2",
            "0x111204",
            srm_src
                .replace("(max-evals 128)", "(max-evals 10)")
                .replace(":method anytime-pass-prob", ":method qmc")
                .replace(":samples 128", ":samples 10 :replicates 2"),
            "",
            "cli-assembly-study-budget",
            "power-of-two",
        ),
        (
            "tiny_mem",
            "0x111204",
            srm_src.replace("(memory 256MiB)", "(memory 8KiB)"),
            "",
            "cli-assembly-study-memory-budget",
            "exceeds effective memory ceiling",
        ),
        (
            "fo_no_fs_system",
            "0x111201",
            fo_src.replace("(allow \"fs-system\") ", ""),
            "",
            "cli-assembly-study-capability",
            "fs-system",
        ),
        (
            "fo_no_fs_adjoint",
            "0x111201",
            fo_src.replace("(allow \"fs-adjoint\") ", ""),
            "",
            "cli-assembly-study-capability",
            "fs-adjoint",
        ),
        (
            "srm_no_fs_uq",
            "0x111204",
            srm_src.replace(" (allow \"fs-uq\")", ""),
            "",
            "cli-assembly-study-capability",
            "fs-uq",
        ),
        (
            "tangent_small_budget",
            "0x111204",
            srm_src
                .replace("(allow \"fs-uq\")", "(allow \"fs-uq\") (allow \"fs-adjoint\")")
                .replace(":method anytime-pass-prob", ":method tangent")
                .replace(":propagate-cards true", ":propagate-cards false"),
            " :budget 4",
            "frankenscript-study-budget",
            "at least 9 atomic evaluations",
        ),
    ];
    for (tag, seed, src, budget_clause, code_needle, detail_needle) in cases {
        let (exit_code, stdout, stderr, db) = run_script(tag, seed, &src, budget_clause);
        let diag = format!("{stdout} {stderr}");
        assert_eq!(
            exit_code,
            fs_cli::exit::REFUSED,
            "stage=study.run-preflight tag={tag} exit={exit_code} diag={diag}"
        );
        assert!(
            diag.contains(code_needle) && diag.contains(detail_needle),
            "stage=study.run-preflight tag={tag} expected=({code_needle},{detail_needle}) diag={diag}"
        );
        assert!(
            !db.exists(),
            "stage=study.run-preflight tag={tag}: refusal must not create ledger {}",
            db.display()
        );
    }

    // 2. Bounded partial via `(study.run ... :budget 3)` on rescaled LHS UQ.
    let lhs_src = srm_src
        .replace(":method anytime-pass-prob", ":method lhs")
        .replace(":samples 128", ":samples 8 :replicates 2")
        .replace(":limit 3.35W", ":limit 3350mW");
    let (code, stdout, stderr, db) = run_script("lhs_partial", "0x111204", &lhs_src, " :budget 3");
    assert_eq!(code, fs_cli::exit::SUCCESS, "lhs partial failed: {stderr}");
    assert!(db.exists());
    let val = J::parse(&stdout).unwrap();
    let step = &val.get("steps").unwrap().as_array().unwrap()[0];
    let res = step.get("result").unwrap();
    assert_eq!(res.str_field("study_status"), Some("paused"));
    let rec = res.get("receipt").unwrap();
    assert_eq!(rec.f64_field("evaluations_used"), Some(3.0));
    assert_eq!(rec.f64_field("evaluations_remaining"), Some(125.0));

    // 3. Budget-exhausted via `(study.run ...)` on QMC capped at `max-evals 6` < `samples 8`.
    let qmc_cap_src = srm_src
        .replace("(max-evals 128)", "(max-evals 6)")
        .replace(":method anytime-pass-prob", ":method qmc")
        .replace(":samples 128", ":samples 8 :replicates 2");
    let (code, stdout, stderr, _db) = run_script("qmc_cap6", "0x111204", &qmc_cap_src, "");
    assert_eq!(code, fs_cli::exit::BUDGET, "qmc cap6 expected BUDGET: {stdout} {stderr}");
    let val = J::parse(&stdout).unwrap();
    let step = &val.get("steps").unwrap().as_array().unwrap()[0];
    let res = step.get("result").unwrap();
    assert_eq!(res.str_field("study_status"), Some("budget-exhausted"));
    let rec = res.get("receipt").unwrap();
    assert_eq!(rec.f64_field("evaluations_used"), Some(6.0));
    assert_eq!(rec.f64_field("evaluations_remaining"), Some(0.0));

    // 4. Completed run via `(study.run ...)` on rescaled `forced_oscillator_adjoint` (`9mm`, `320mm/s`).
    let fo_rescaled = fo_src
        .replace(":target 0.009m", ":target 9mm")
        .replace(":limit 0.32m/s", ":limit 320mm/s");
    let (code, stdout, stderr, _db) = run_script("fo_completed", "0x111201", &fo_rescaled, "");
    assert_eq!(code, fs_cli::exit::SUCCESS, "fo completed failed: {stderr}");
    let val = J::parse(&stdout).unwrap();
    let step = &val.get("steps").unwrap().as_array().unwrap()[0];
    let res = step.get("result").unwrap();
    assert_eq!(res.str_field("study_status"), Some("completed"));
    assert_eq!(
        res.get("receipt").unwrap().str_field("stop_reason"),
        Some("kkt-converged")
    );
}

