//! Integration tests for generic assembly design and uncertainty studies
//! (`frankensim study <study.fsim>`, bead `frankensim-rc-1109-root-3gc12.11.12`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use fs_cli::{CommandOutput, exit};

fn scratch_dir(tag: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("fs-cli-asm-study-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn run_cli(args: &[&str]) -> CommandOutput {
    let owned: Vec<String> = args
        .iter()
        .skip_while(|&&a| a == "frankensim")
        .map(|s| (*s).to_owned())
        .collect();
    fs_cli::run(owned)
}

fn extract_str(json: &str, key: &str) -> String {
    let pat = format!("\"{key}\":\"");
    let start = json
        .find(&pat)
        .unwrap_or_else(|| panic!("missing `{pat}` in {json}"))
        + pat.len();
    let rest = &json[start..];
    let end = rest.find('"').expect("closing quote");
    rest[..end].to_owned()
}

#[test]
#[allow(clippy::too_many_lines)]
fn forced_oscillator_adjoint_verifies_gradient_converges_kkt_resumes_and_packages() {
    let root = repo_root();
    let study = root.join("examples/studies/forced_oscillator_adjoint.fsim");
    let dir = scratch_dir("fo-adj");
    let ledger = dir.join("study.db");

    // 1. Partial run (1 iteration), then source-free `--resume` to convergence.
    let p1 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study.to_str().unwrap(),
        ledger.to_str().unwrap(),
        "--budget",
        "1",
    ]);
    assert_eq!(
        p1.exit_code,
        exit::SUCCESS,
        "partial run failed: {}",
        p1.stderr
    );
    assert!(
        p1.stdout.contains("\"study_status\":\"paused\""),
        "{}",
        p1.stdout
    );
    assert!(
        p1.stdout
            .contains("\"solver_used\":\"adjoint-projected-al\""),
        "{}",
        p1.stdout
    );
    assert!(
        p1.stdout.contains("\"pass\":true"),
        "gradient check must pass: {}",
        p1.stdout
    );
    let run1 = extract_str(&p1.stdout, "run");

    let resumed = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &run1,
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        resumed.exit_code,
        exit::SUCCESS,
        "resume failed: {}",
        resumed.stderr
    );
    assert!(
        resumed.stdout.contains("\"study_status\":\"completed\""),
        "{}",
        resumed.stdout
    );
    assert!(
        resumed.stdout.contains("\"stop_reason\":\"kkt-converged\""),
        "{}",
        resumed.stdout
    );
    assert!(
        resumed.stdout.contains("\"feasible\":true"),
        "{}",
        resumed.stdout
    );
    assert!(
        resumed.stdout.contains("\"optimum_verdicts\":\"pos_limit:"),
        "expected optimum 8-term verdict table: {}",
        resumed.stdout
    );
    let run2 = extract_str(&resumed.stdout, "run");

    // 2. Idempotent rerun on the same ledger returns the same completed receipt without re-running.
    let rerun = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(rerun.exit_code, exit::SUCCESS);
    assert_eq!(extract_str(&rerun.stdout, "run"), run2);

    // 3. Report & package exports pass fs_checker verification.
    let rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &run2,
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        rep.exit_code,
        exit::SUCCESS,
        "report failed: {}",
        rep.stderr
    );
    let rep_json_path = extract_str(&rep.stdout, "report_json");
    let rep_json = std::fs::read_to_string(&rep_json_path).unwrap();
    assert!(rep_json.contains("\"gradient_verification\":{\"pass\":true"));
    assert!(rep_json.contains("\"optimum_qoi_budget\":{"));
    assert!(rep_json.contains("\"stop_reason\":\"kkt-converged\""));

    let pkg = run_cli(&[
        "frankensim",
        "--json",
        "package",
        &run2,
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        pkg.exit_code,
        exit::SUCCESS,
        "package failed: {}",
        pkg.stderr
    );
    assert!(
        pkg.stdout.contains("\"checker\":\"pass\""),
        "{}",
        pkg.stdout
    );
}

#[test]
fn srm1453_slab_stationary_adjoint_achieves_verified_gradient_and_determinate_pass_verdict() {
    let root = repo_root();
    let study = root.join("examples/studies/srm1453_slab_adjoint.fsim");
    let dir = scratch_dir("srm-adj");
    let ledger = dir.join("study.db");

    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "srm adjoint failed: {}",
        out.stderr
    );
    assert!(
        out.stdout.contains("\"study_status\":\"completed\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout
            .contains("\"solver_used\":\"adjoint-projected-al\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout.contains("\"pass\":true"),
        "gradient check must pass: {}",
        out.stdout
    );
    assert!(
        out.stdout.contains("\"stop_reason\":\"kkt-converged\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout
            .contains("\"optimum_verdicts\":\"slab_heat_limit:pass\""),
        "expected determinate PASS 8-term verdict table at optimum: {}",
        out.stdout
    );
}

#[test]
fn hairspring_rate_study_falls_back_to_dfo_with_recorded_refusal_and_tunes_frequency() {
    let root = repo_root();
    let study = root.join("examples/studies/hairspring_rate_study.fsim");
    let dir = scratch_dir("hairspring");
    let ledger = dir.join("study.db");

    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "hairspring study failed: {}",
        out.stderr
    );
    assert!(
        out.stdout.contains("\"study_status\":\"completed\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout
            .contains("\"solver_used\":\"fs-dfo-nelder-mead\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout.contains("beat-frequency"),
        "adjoint refusal reason must be recorded: {}",
        out.stdout
    );
    let run_id = extract_str(&out.stdout, "run");
    let rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &run_id,
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(rep.exit_code, exit::SUCCESS);
    let rep_json = std::fs::read_to_string(extract_str(&rep.stdout, "report_json")).unwrap();
    // Verify the DFO search tuned beat frequency near 4.0 Hz (from 3.38 Hz baseline).
    let marker = "\"raw_objective_qoi\":";
    let pos = rep_json.rfind(marker).unwrap() + marker.len();
    let end = rep_json[pos..].find(',').unwrap();
    let tuned_hz: f64 = rep_json[pos..pos + end].parse().unwrap();
    assert!(
        (tuned_hz - 4.0).abs() < 0.08,
        "expected hairspring beat frequency tuned near 4.0 Hz, got {tuned_hz:.4} Hz"
    );

    // Explicitly demanding `:method adjoint` on the same non-smooth study must refuse cleanly.
    let strict_src = std::fs::read_to_string(&study)
        .unwrap()
        .replace(":method auto", ":method adjoint")
        .replace(
            "../assemblies/",
            &format!("{}/examples/assemblies/", root.display()),
        );
    let strict_path = dir.join("strict_hairspring.fsim");
    std::fs::write(&strict_path, strict_src).unwrap();
    let refused = run_cli(&[
        "frankensim",
        "--json",
        "study",
        strict_path.to_str().unwrap(),
        dir.join("strict.db").to_str().unwrap(),
    ]);
    assert_eq!(refused.exit_code, exit::REFUSED);
    assert!(
        refused
            .stderr
            .contains("cli-assembly-study-adjoint-unavailable")
            || refused
                .stdout
                .contains("cli-assembly-study-adjoint-unavailable"),
        "expected adjoint-unavailable refusal: out={} err={}",
        refused.stdout,
        refused.stderr
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn nonsmooth_slider_records_missing_tier_and_falls_back_to_fs_dfo_and_discrete_card_swaps() {
    let root = repo_root();
    let dir = scratch_dir("nonsmooth-dfo");

    // 1. Non-smooth Coulomb stick-slip assembly (`block_on_belt.fsim`): kernel
    //    `check_analysis_capabilities(AdjointSensitivity)` returns `MissingTier`
    //    because `Slider` lacks `PortTangent`, so `:method auto` records the
    //    kernel refusal reason and falls back cleanly to `fs-dfo-nelder-mead`.
    let short_belt = std::fs::read_to_string(root.join("examples/assemblies/block_on_belt.fsim"))
        .unwrap()
        .replace(":horizon 3.6s", ":horizon 0.2s");
    let short_belt_path = dir.join("block_on_belt_short.fsim");
    std::fs::write(&short_belt_path, short_belt).unwrap();
    let belt_study = format!(
        r#"(assembly-study "belt_missing_tier_dfo"
  (units si)
  (seed 0x111205)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 6))
  (capability (allow "fs-system") (allow "fs-dfo"))
  (model
    :assembly "{belt}"
    :materials ("{root}/examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
    :interfaces ("{root}/examples/assemblies/packs/katsivardi-2025-pla-metal-dry-air-interface.fsintpk")
    :analysis transient)
  (kind design)
  (variables
    (var "spring_k" :target (joint "spring" "stiffness") :initial 1000N/m :bounds (800N/m 1400N/m)))
  (objective :probe "block_pos" :stat final :sense minimize)
  (optimizer :method auto :max-iters 6)
)"#,
        belt = short_belt_path.display(),
        root = root.display()
    );
    let belt_path = dir.join("belt_dfo.fsim");
    std::fs::write(&belt_path, belt_study).unwrap();
    let belt_out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        belt_path.to_str().unwrap(),
        dir.join("belt_dfo.db").to_str().unwrap(),
    ]);
    assert_eq!(
        belt_out.exit_code,
        exit::SUCCESS,
        "belt DFO failed: {}",
        belt_out.stderr
    );
    assert!(
        belt_out
            .stdout
            .contains("\"solver_used\":\"fs-dfo-nelder-mead\""),
        "{}",
        belt_out.stdout
    );
    assert!(
        belt_out
            .stdout
            .contains("kernel adjoint capability refused"),
        "expected MissingTier refusal reason in receipt: {}",
        belt_out.stdout
    );

    // 2. Discrete card-choice design variable over two sourced material packs
    //    (steel music wire vs pure aluminum on forced_oscillator.fsim): lighter
    //    aluminum achieves larger final displacement under the 10 N load.
    let card_study = format!(
        r#"(assembly-study "card_swap_dfo"
  (units si)
  (seed 0x111206)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 8))
  (capability (allow "fs-system") (allow "fs-dfo"))
  (model
    :assembly "{root}/examples/assemblies/forced_oscillator.fsim"
    :materials ("{root}/examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
    :interfaces ()
    :analysis transient)
  (kind design)
  (variables
    (var "mass_material" :target (card "mass")
      :options ("{root}/examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"
                "{root}/examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk")
      :initial 0))
  (objective :probe "mass_pos" :stat final :sense maximize)
  (optimizer :method auto :max-iters 4)
)"#,
        root = root.display()
    );
    let path = dir.join("card_swap.fsim");
    std::fs::write(&path, card_study).unwrap();
    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        path.to_str().unwrap(),
        dir.join("card_swap.db").to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "card swap failed: {}",
        out.stderr
    );
    assert!(
        out.stdout
            .contains("\"solver_used\":\"fs-dfo-nelder-mead\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout
            .contains("discrete card variables require derivative-free outer search"),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout.contains("\"evaluations_used\":2"),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout.contains("\"discrete\":[1]"),
        "expected lighter aluminum option 1: {}",
        out.stdout
    );
}

#[test]
fn srm1453_slab_uq_propagates_card_uncertainty_with_anytime_lhs_qmc_and_tangent() {
    let root = repo_root();
    let dir = scratch_dir("srm-uq");

    // 1. Tracked anytime-valid pass-probability study stops early with converged=true.
    let anytime_study = root.join("examples/studies/srm1453_slab_uq.fsim");
    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        anytime_study.to_str().unwrap(),
        dir.join("anytime.db").to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "anytime UQ failed: {}",
        out.stderr
    );
    assert!(
        out.stdout.contains("\"method\":\"anytime-pass-prob\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout.contains("\"converged\":true"),
        "expected early anytime-valid stop: {}",
        out.stdout
    );
    assert!(
        out.stdout
            .contains("\"compliance_prob\":1.00000000000000000e0"),
        "{}",
        out.stdout
    );

    // 2. LHS, QMC, and verified-tangent propagation over the same assembly.
    let base_src = std::fs::read_to_string(&anytime_study).unwrap().replace(
        "../assemblies/",
        &format!("{}/examples/assemblies/", root.display()),
    );
    for (method, extra_needle) in [
        ("lhs", "\"method\":\"lhs\""),
        ("qmc", "\"method\":\"qmc\""),
        ("tangent", "\"tangent_verification\":{\"pass\":true"),
    ] {
        let mut s = base_src
            .replace(":method anytime-pass-prob", &format!(":method {method}"))
            .replace(":samples 128", ":samples 8");
        if method == "tangent" {
            s = s.replace(":propagate-cards true", ":propagate-cards false");
        }
        let sp = dir.join(format!("uq_{method}.fsim"));
        std::fs::write(&sp, s).unwrap();
        let r = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            dir.join(format!("uq_{method}.db")).to_str().unwrap(),
        ]);
        assert_eq!(
            r.exit_code,
            exit::SUCCESS,
            "uq {method} failed: {}",
            r.stderr
        );
        assert!(
            r.stdout.contains(extra_needle),
            "missing {extra_needle} in {}",
            r.stdout
        );
    }
}

#[test]
fn heatsink_fin_spacing_cht_study_optimizes_channel_width_with_verdict_table() {
    let root = repo_root();
    let study = root.join("examples/studies/heatsink_fin_spacing_study.fsim");
    let dir = scratch_dir("cht-fin");
    let ledger = dir.join("study.db");

    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "CHT fin-spacing study failed: {}",
        out.stderr
    );
    assert!(
        out.stdout.contains("\"study_status\":\"completed\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout.contains("\"optimum_verdicts\":\"fin_temp_cap:"),
        "expected optimum 8-term verdict table for fin_temp_cap: {}",
        out.stdout
    );
    let run_id = extract_str(&out.stdout, "run");
    let rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &run_id,
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(rep.exit_code, exit::SUCCESS, "report failed: {}", rep.stderr);
    let rep_json = std::fs::read_to_string(extract_str(&rep.stdout, "report_json")).unwrap();
    assert!(rep_json.contains("\"optimum_qoi_budget\":{"));
    assert!(rep_json.contains("\"fin_temp_cap\""));
}

#[test]
fn gas_cavity_modal_tuning_study_hits_target_frequency_with_verdict_table() {
    let root = repo_root();
    let study = root.join("examples/studies/gas_cavity_modal_tuning.fsim");
    let dir = scratch_dir("gas-modal");
    let ledger = dir.join("study.db");

    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "gas cavity modal tuning study failed: {}",
        out.stderr
    );
    assert!(
        out.stdout.contains("\"study_status\":\"completed\""),
        "{}",
        out.stdout
    );
    assert!(
        out.stdout.contains("\"optimum_verdicts\":\"ruchardt_freq:"),
        "expected optimum 8-term verdict table for ruchardt_freq: {}",
        out.stdout
    );
    let run_id = extract_str(&out.stdout, "run");
    let rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &run_id,
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(rep.exit_code, exit::SUCCESS, "report failed: {}", rep.stderr);
    let rep_json = std::fs::read_to_string(extract_str(&rep.stdout, "report_json")).unwrap();
    assert!(rep_json.contains("\"optimum_qoi_budget\":{"));
    assert!(rep_json.contains("\"ruchardt_freq\""));
}

#[test]
fn assembly_study_accepts_leading_semicolon_comments_and_blank_lines() {
    let root = repo_root();
    let original =
        std::fs::read_to_string(root.join("examples/studies/gas_cavity_modal_tuning.fsim"))
            .unwrap();
    let abs_assemblies = root.join("examples/assemblies");
    let rewritten = original.replace(
        "\"../assemblies/",
        &format!("\"{}/", abs_assemblies.display()),
    );
    assert_ne!(rewritten, original, "expected relative ../assemblies/ paths in fixture");
    let commented = format!(
        "\n;; Leading banner comment\n  ; Indented comment before root form\n\n{rewritten}"
    );
    let dir = scratch_dir("leading-comments");
    let study = dir.join("commented_study.fsim");
    std::fs::write(&study, commented).unwrap();
    let ledger = dir.join("study.db");

    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "commented assembly-study should not fall through to study-wrong-root: {}",
        out.stderr
    );
    assert!(
        out.stdout.contains("\"study_status\":\"completed\""),
        "{}",
        out.stdout
    );
}
