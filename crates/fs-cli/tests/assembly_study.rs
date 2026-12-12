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
  (capability (allow "fs-system") (allow "fs-adjoint") (allow "fs-dfo"))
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
  (capability (allow "fs-system") (allow "fs-adjoint") (allow "fs-dfo"))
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
            s = s
                .replace(":propagate-cards true", ":propagate-cards false")
                .replace(
                    "(allow \"fs-uq\")",
                    "(allow \"fs-uq\") (allow \"fs-adjoint\")",
                );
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

fn rewrite_assembly_paths(root: &Path, src: &str) -> String {
    src.replace(
        "\"../assemblies/",
        &format!("\"{}/examples/assemblies/", root.display()),
    )
}

fn extract_f64_after(json: &str, marker: &str) -> f64 {
    let pos = json
        .rfind(marker)
        .unwrap_or_else(|| panic!("missing `{marker}` in {json}"))
        + marker.len();
    let rest = &json[pos..];
    let end = rest
        .find([',', '}', ']'])
        .unwrap_or_else(|| panic!("missing delimiter after `{marker}` in {rest}"));
    rest[..end]
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad f64 `{}`: {e}", &rest[..end]))
}

#[test]
#[allow(clippy::too_many_lines)]
fn oscillator_target_and_velocity_constraint_units_admit_rescale_refuse_and_survive_export() {
    let root = repo_root();
    let dir = scratch_dir("unit-osc-vel");
    let base = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/forced_oscillator_adjoint.fsim"))
            .unwrap(),
    );

    // 1. Wrong and missing units on oscillator target (`mass_pos`, expected `m`) and velocity
    //    constraint (`mass_vel`, expected `m/s`) refuse before solve or DB creation.
    let bad_cases = [
        (
            "target_wrong_kelvin",
            base.replace(":target 0.009m", ":target 0.009K"),
            "mass_pos",
            "final",
            "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
            "[L=0, M=0, T=0, Theta=1, I=0, N=0]",
        ),
        (
            "target_missing_unit",
            base.replace(":target 0.009m", ":target 0.009"),
            "mass_pos",
            "final",
            "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
            "[L=0, M=0, T=0, Theta=0, I=0, N=0]",
        ),
        (
            "vel_wrong_meters",
            base.replace(":limit 0.32m/s", ":limit 0.32m"),
            "mass_vel",
            "final",
            "[L=1, M=0, T=-1, Theta=0, I=0, N=0]",
            "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
        ),
        (
            "vel_missing_unit",
            base.replace(":limit 0.32m/s", ":limit 0.32"),
            "mass_vel",
            "final",
            "[L=1, M=0, T=-1, Theta=0, I=0, N=0]",
            "[L=0, M=0, T=0, Theta=0, I=0, N=0]",
        ),
    ];
    for (tag, src, probe, stat, exp_dims, act_dims) in bad_cases {
        let sp = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        std::fs::write(&sp, src).unwrap();
        let out = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db.to_str().unwrap(),
        ]);
        assert_eq!(out.exit_code, exit::REFUSED, "{tag}: out={} err={}", out.stdout, out.stderr);
        let diag = format!("{} {}", out.stdout, out.stderr);
        assert!(diag.contains("cli-assembly-study-unit-mismatch"), "{tag}: {diag}");
        assert!(diag.contains(probe), "{tag}: missing probe `{probe}` in {diag}");
        assert!(diag.contains(stat), "{tag}: missing stat `{stat}` in {diag}");
        assert!(diag.contains(exp_dims), "{tag}: missing expected dims {exp_dims} in {diag}");
        assert!(diag.contains(act_dims), "{tag}: missing actual dims {act_dims} in {diag}");
        assert!(!db.exists(), "{tag}: bad admission must never create ledger DB");
        assert!(!out.stdout.contains("\"status\":\"ok\""), "{tag}: {}", out.stdout);
    }

    // 2. Extrema (`max`, `min`) and range (`peak-to-peak`) inherit probe dimensions (`m`).
    for stat in ["max", "min", "peak-to-peak"] {
        let src = base
            .replace(":probe \"mass_pos\" :stat final", &format!(":probe \"mass_pos\" :stat {stat}"))
            .replace(":target 0.009m", ":target 0.009K");
        let sp = dir.join(format!("stat_{stat}_bad.fsim"));
        let db = dir.join(format!("stat_{stat}_bad.db"));
        std::fs::write(&sp, src).unwrap();
        let out = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db.to_str().unwrap(),
        ]);
        assert_eq!(out.exit_code, exit::REFUSED, "{stat}: {}", out.stderr);
        let diag = format!("{} {}", out.stdout, out.stderr);
        assert!(diag.contains("cli-assembly-study-unit-mismatch"), "{stat}: {diag}");
        assert!(diag.contains("mass_pos") && diag.contains(stat), "{stat}: {diag}");
        assert!(!db.exists(), "{stat}: bad admission must not create ledger DB");
    }

    // 3. Valid SI (`0.009m`, `0.32m/s`) and convertible SI (`9mm`, `320mm/s`) produce
    //    identical SI optima, and emitted units survive `report` (JSON + HTML) and `package`.
    let valid_path = dir.join("valid_si.fsim");
    let valid_db = dir.join("valid_si.db");
    std::fs::write(&valid_path, &base).unwrap();
    let valid_out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        valid_path.to_str().unwrap(),
        valid_db.to_str().unwrap(),
    ]);
    assert_eq!(valid_out.exit_code, exit::SUCCESS, "valid failed: {}", valid_out.stderr);

    let conv_src = base
        .replace(":target 0.009m", ":target 9mm")
        .replace(":limit 0.32m/s", ":limit 320mm/s");
    let conv_path = dir.join("convertible_si.fsim");
    let conv_db = dir.join("convertible_si.db");
    std::fs::write(&conv_path, &conv_src).unwrap();
    let conv_out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        conv_path.to_str().unwrap(),
        conv_db.to_str().unwrap(),
    ]);
    assert_eq!(conv_out.exit_code, exit::SUCCESS, "convertible failed: {}", conv_out.stderr);
    let q_valid = extract_f64_after(&valid_out.stdout, "\"raw_objective_qoi\":");
    let q_conv = extract_f64_after(&conv_out.stdout, "\"raw_objective_qoi\":");
    assert!(
        (q_valid - q_conv).abs() <= 1.0e-10,
        "convertible 9mm + 320mm/s must match 0.009m + 0.32m/s within 1e-10: {q_valid} vs {q_conv}"
    );

    let run_id = extract_str(&conv_out.stdout, "run");
    let rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &run_id,
        conv_db.to_str().unwrap(),
    ]);
    assert_eq!(rep.exit_code, exit::SUCCESS, "report failed: {}", rep.stderr);
    let rep_json = std::fs::read_to_string(extract_str(&rep.stdout, "report_json")).unwrap();
    let rep_html = std::fs::read_to_string(extract_str(&rep.stdout, "report_html")).unwrap();
    assert!(rep_json.contains("\"objective_unit\":\"m\""), "{rep_json}");
    assert!(rep_json.contains("\"constraint_units\":[\"m/s\"]"), "{rep_json}");
    assert!(
        rep_json.contains("\"name\":\"final_vel_cap\",\"probe\":\"mass_vel\",\"stat\":\"final\",\"unit\":\"m/s\""),
        "{rep_json}"
    );
    assert!(rep_html.contains("mass_pos.final [m]"), "{rep_html}");
    assert!(rep_html.contains("final_vel_cap:mass_vel.final [m/s]"), "{rep_html}");

    let pkg = run_cli(&[
        "frankensim",
        "--json",
        "package",
        &run_id,
        conv_db.to_str().unwrap(),
    ]);
    assert_eq!(pkg.exit_code, exit::SUCCESS, "package failed: {}", pkg.stderr);
    assert!(pkg.stdout.contains("\"checker\":\"pass\""), "{}", pkg.stdout);
    let pkg_json = std::fs::read_to_string(extract_str(&pkg.stdout, "package")).unwrap();
    assert!(pkg_json.contains("objective=mass_pos.final[m]"), "{pkg_json}");
    assert!(pkg_json.contains("constraints=[final_vel_cap:m/s]"), "{pkg_json}");
}

#[test]
fn srm_heat_limit_units_refuse_kelvin_and_missing_rescale_mw_and_survive_export() {
    let root = repo_root();
    let dir = scratch_dir("unit-srm-heat");
    let base = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/srm1453_slab_uq.fsim")).unwrap(),
    )
    .replace(":samples 128", ":samples 8");

    // 1. Changing 3.35W to 3.35K or bare 3.35 MUST refuse before solve or DB creation.
    for (tag, repl, act_dims) in [
        ("kelvin", ":limit 3.35K", "[L=0, M=0, T=0, Theta=1, I=0, N=0]"),
        ("missing", ":limit 3.35", "[L=0, M=0, T=0, Theta=0, I=0, N=0]"),
    ] {
        let sp = dir.join(format!("srm_{tag}.fsim"));
        let db = dir.join(format!("srm_{tag}.db"));
        std::fs::write(&sp, base.replace(":limit 3.35W", repl)).unwrap();
        let out = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db.to_str().unwrap(),
        ]);
        assert_eq!(out.exit_code, exit::REFUSED, "{tag}: {}", out.stderr);
        let diag = format!("{} {}", out.stdout, out.stderr);
        assert!(diag.contains("cli-assembly-study-unit-mismatch"), "{tag}: {diag}");
        assert!(diag.contains("slab_heat_rate"), "{tag}: {diag}");
        assert!(diag.contains("final"), "{tag}: {diag}");
        assert!(diag.contains("[L=2, M=1, T=-3, Theta=0, I=0, N=0]"), "{tag}: {diag}");
        assert!(diag.contains(act_dims), "{tag}: {diag}");
        assert!(!db.exists(), "{tag}: bad SRM admission must never create ledger DB");
    }

    // 2. Convertible SI (`3350mW` and `0.00335kW`) match `3.35W` and preserve `W` through report + package.
    for (tag, repl) in [("valid_w", ":limit 3.35W"), ("conv_mw", ":limit 3350mW"), ("conv_kw", ":limit 0.00335kW")] {
        let sp = dir.join(format!("srm_{tag}.fsim"));
        let db = dir.join(format!("srm_{tag}.db"));
        std::fs::write(&sp, base.replace(":limit 3.35W", repl)).unwrap();
        let out = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db.to_str().unwrap(),
        ]);
        assert_eq!(out.exit_code, exit::SUCCESS, "{tag} failed: {}", out.stderr);
        assert!(
            out.stdout.contains("\"compliance_prob\":1.00000000000000000e0"),
            "{tag}: {}",
            out.stdout
        );
        if tag == "conv_mw" {
            let run_id = extract_str(&out.stdout, "run");
            let rep = run_cli(&[
                "frankensim",
                "--json",
                "report",
                &run_id,
                db.to_str().unwrap(),
            ]);
            assert_eq!(rep.exit_code, exit::SUCCESS, "report failed: {}", rep.stderr);
            let rep_json = std::fs::read_to_string(extract_str(&rep.stdout, "report_json")).unwrap();
            let rep_html = std::fs::read_to_string(extract_str(&rep.stdout, "report_html")).unwrap();
            assert!(rep_json.contains("\"unit\":\"W\""), "{rep_json}");
            assert!(rep_json.contains("\"requirement_unit\":\"W\""), "{rep_json}");
            assert!(rep_html.contains("slab_heat_rate.final [W]"), "{rep_html}");
            assert!(rep_html.contains("slab_heat_limit(slab_heat_rate.final[W])"), "{rep_html}");

            let pkg = run_cli(&[
                "frankensim",
                "--json",
                "package",
                &run_id,
                db.to_str().unwrap(),
            ]);
            assert_eq!(pkg.exit_code, exit::SUCCESS, "package failed: {}", pkg.stderr);
            assert!(pkg.stdout.contains("\"checker\":\"pass\""), "{}", pkg.stdout);
            let pkg_json = std::fs::read_to_string(extract_str(&pkg.stdout, "package")).unwrap();
            assert!(pkg_json.contains("unit=W"), "{pkg_json}");
            assert!(pkg_json.contains("requirement=slab_heat_limit(slab_heat_rate.final[W])"), "{pkg_json}");
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn beat_frequency_dimensionless_study_run_and_retained_resume_enforce_units() {
    let root = repo_root();
    let dir = scratch_dir("unit-freq-script-resume");

    // 1. Beat frequency is Hz: reject K, rad, rad/s (2*pi mismatch), and missing unit; accept 4000mHz.
    let hairspring = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/hairspring_rate_study.fsim")).unwrap(),
    );
    for (tag, repl) in [
        ("beat_kelvin", ":target 4.0K"),
        ("beat_rad", ":target 4.0rad"),
        ("beat_rad_s", ":target 4.0rad/s"),
        ("beat_deg_s", ":target 180deg/s"),
        ("beat_missing", ":target 4.0"),
    ] {
        let sp = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        std::fs::write(&sp, hairspring.replace(":target 4.0Hz", repl)).unwrap();
        let out = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db.to_str().unwrap(),
        ]);
        assert_eq!(out.exit_code, exit::REFUSED, "{tag}: {}", out.stderr);
        let diag = format!("{} {}", out.stdout, out.stderr);
        assert!(diag.contains("cli-assembly-study-unit-mismatch"), "{tag}: {diag}");
        assert!(diag.contains("turn") && diag.contains("beat-frequency"), "{tag}: {diag}");
        assert!(!db.exists(), "{tag}: bad beat-frequency admission must not create DB");
    }
    let beat_mhz = dir.join("beat_mhz.fsim");
    let beat_mhz_db = dir.join("beat_mhz.db");
    std::fs::write(
        &beat_mhz,
        hairspring
            .replace(":target 4.0Hz", ":target 4000mHz")
            .replace(":max-iters 20", ":max-iters 1")
            .replace("(max-evals 24)", "(max-evals 4)"),
    )
    .unwrap();
    let beat_ok = run_cli(&[
        "frankensim",
        "--json",
        "study",
        beat_mhz.to_str().unwrap(),
        beat_mhz_db.to_str().unwrap(),
        "--budget",
        "1",
    ]);
    assert_eq!(beat_ok.exit_code, exit::SUCCESS, "4000mHz failed: {}", beat_ok.stderr);
    assert!(beat_ok.stdout.contains("\"objective_unit\":\"Hz\""), "{}", beat_ok.stdout);

    // 2. Dimensionless probes (`modal.damping_ratio`, unit `"1"`) accept bare dimensionless
    //    values and reject dimensioned quantities (`0.05m`).
    let gas = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/gas_cavity_modal_tuning.fsim"))
            .unwrap(),
    )
    .replace(":probe \"modal.frequency_hz\" :stat max :sense target :target 13.5Hz", ":probe \"modal.damping_ratio\" :stat max :sense target :target 0.05")
    .replace(":max-iters 16", ":max-iters 1")
    .replace("(max-evals 20)", "(max-evals 4)");
    let dimless_ok_path = dir.join("dimless_ok.fsim");
    let dimless_ok_db = dir.join("dimless_ok.db");
    std::fs::write(&dimless_ok_path, &gas).unwrap();
    let dimless_ok = run_cli(&[
        "frankensim",
        "--json",
        "study",
        dimless_ok_path.to_str().unwrap(),
        dimless_ok_db.to_str().unwrap(),
        "--budget",
        "1",
    ]);
    assert_eq!(dimless_ok.exit_code, exit::SUCCESS, "dimless failed: {}", dimless_ok.stderr);
    assert!(dimless_ok.stdout.contains("\"objective_unit\":\"1\""), "{}", dimless_ok.stdout);

    let dimless_bad_path = dir.join("dimless_bad.fsim");
    let dimless_bad_db = dir.join("dimless_bad.db");
    std::fs::write(&dimless_bad_path, gas.replace(":target 0.05", ":target 0.05m")).unwrap();
    let dimless_bad = run_cli(&[
        "frankensim",
        "--json",
        "study",
        dimless_bad_path.to_str().unwrap(),
        dimless_bad_db.to_str().unwrap(),
    ]);
    assert_eq!(dimless_bad.exit_code, exit::REFUSED, "{}", dimless_bad.stderr);
    let diag = format!("{} {}", dimless_bad.stdout, dimless_bad.stderr);
    assert!(diag.contains("cli-assembly-study-unit-mismatch"), "{diag}");
    assert!(diag.contains("modal.damping_ratio"), "{diag}");
    assert!(!dimless_bad_db.exists());

    // 3. FrankenScript `(study.run ...)` refuses bad units before creating the DB and accepts valid SI rescaling.
    let srm_base = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/srm1453_slab_uq.fsim")).unwrap(),
    )
    .replace(":samples 128", ":samples 8");
    let bad_script_study = dir.join("srm_script_bad.fsim");
    std::fs::write(&bad_script_study, srm_base.replace(":limit 3.35W", ":limit 3.35K")).unwrap();
    let bad_prog = dir.join("run_bad.fs");
    let bad_prog_db = dir.join("run_bad.db");
    std::fs::write(
        &bad_prog,
        format!(
            "(study \"unit-guard-program\" (seed 0x111204)\n\
               (versions (constellation :lock \"2026-07\"))\n\
               (budget (wall 60s) (mem 256MiB))\n\
               (capability :cores 1 :mem 256MiB :wall 60s :ops (study.*))\n\
               (study.run \"{}\"))\n",
            bad_script_study.display()
        ),
    )
    .unwrap();
    let bad_prog_out = run_cli(&[
        "frankensim",
        "--json",
        "run",
        bad_prog.to_str().unwrap(),
        bad_prog_db.to_str().unwrap(),
    ]);
    assert_eq!(bad_prog_out.exit_code, exit::REFUSED, "{}", bad_prog_out.stderr);
    let pdiag = format!("{} {}", bad_prog_out.stdout, bad_prog_out.stderr);
    assert!(pdiag.contains("cli-assembly-study-unit-mismatch"), "{pdiag}");
    assert!(pdiag.contains("slab_heat_rate"), "{pdiag}");
    assert!(!bad_prog_db.exists(), "study.run bad units must never create DB");

    let good_script_study = dir.join("srm_script_mw.fsim");
    std::fs::write(&good_script_study, srm_base.replace(":limit 3.35W", ":limit 3350mW")).unwrap();
    let good_prog = dir.join("run_good.fs");
    let good_prog_db = dir.join("run_good.db");
    std::fs::write(
        &good_prog,
        format!(
            "(study \"unit-good-program\" (seed 0x111204)\n\
               (versions (constellation :lock \"2026-07\"))\n\
               (budget (wall 60s) (mem 256MiB))\n\
               (capability :cores 1 :mem 256MiB :wall 60s :ops (study.*))\n\
               (study.run \"{}\"))\n",
            good_script_study.display()
        ),
    )
    .unwrap();
    let good_prog_out = run_cli(&[
        "frankensim",
        "--json",
        "run",
        good_prog.to_str().unwrap(),
        good_prog_db.to_str().unwrap(),
    ]);
    assert_eq!(good_prog_out.exit_code, exit::SUCCESS, "study.run 3350mW failed: {}", good_prog_out.stderr);

    // 4. Reconstructing from retained ledger bytes (`study --resume`) enforces the exact same unit rules.
    let fo_src = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/forced_oscillator_adjoint.fsim"))
            .unwrap(),
    );
    let fo_path = dir.join("fo_resume.fsim");
    let fo_db = dir.join("fo_resume.db");
    std::fs::write(&fo_path, &fo_src).unwrap();
    let paused = run_cli(&[
        "frankensim",
        "--json",
        "study",
        fo_path.to_str().unwrap(),
        fo_db.to_str().unwrap(),
        "--budget",
        "1",
    ]);
    assert_eq!(paused.exit_code, exit::SUCCESS, "{}", paused.stderr);
    let paused_run = extract_str(&paused.stdout, "run");
    let paused_hash = fs_blake3::ContentHash::from_hex(paused_run.strip_prefix("study-").unwrap()).unwrap();

    // Synthesize a retained receipt pointing to a pre-fix study-source artifact whose target is 0.009K.
    let ledger = fs_ledger::Ledger::open(fo_db.to_str().unwrap()).unwrap();
    let orig_receipt_bytes = ledger
        .get_artifact_bounded(&paused_hash, 16 * 1024 * 1024)
        .unwrap()
        .unwrap();
    let orig_receipt_str = String::from_utf8(orig_receipt_bytes).unwrap();
    let orig_src_hex = extract_str(&orig_receipt_str, "source");
    let bad_retained_src = fo_src.replace(":target 0.009m", ":target 0.009K");
    ledger.begin().unwrap();
    let bad_src_art = ledger
        .put_artifact("study-source", bad_retained_src.as_bytes(), None)
        .unwrap();
    let bad_receipt_str = orig_receipt_str.replace(&orig_src_hex, &bad_src_art.hash.to_hex());
    let op = ledger
        .begin_op(
            None,
            "{\"op\":\"legacy-retained-test\"}",
            &fs_ledger::FiveExplicits {
                seed: &0_u64.to_le_bytes(),
                versions: "{}",
                budget: "{}",
                capability: "{}",
            },
            0,
        )
        .unwrap();
    let bad_rec_art = ledger
        .put_artifact("study-run-receipt", bad_receipt_str.as_bytes(), None)
        .unwrap();
    ledger
        .link(op, &bad_rec_art.hash, fs_ledger::EdgeRole::Out)
        .unwrap();
    ledger.seal_artifact_output(&bad_rec_art.hash, op).unwrap();
    ledger.record_metric(op, 1, "study.consumed_wall_s", 0.01).unwrap();
    ledger
        .finish_op(op, fs_ledger::OpOutcome::Ok, None, 1)
        .unwrap();
    ledger.commit().unwrap();
    drop(ledger);

    let bad_resume_ptr = format!("study-{}", bad_rec_art.hash.to_hex());
    let ops_before = fs_ledger::Ledger::open(fo_db.to_str().unwrap())
        .unwrap()
        .visible_op_ids(fs_ledger::MAIN_BRANCH, None)
        .unwrap()
        .len();
    let resumed_bad = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_resume_ptr,
        fo_db.to_str().unwrap(),
    ]);
    assert_eq!(resumed_bad.exit_code, exit::REFUSED, "{}", resumed_bad.stderr);
    let rdiag = format!("{} {}", resumed_bad.stdout, resumed_bad.stderr);
    assert!(rdiag.contains("cli-assembly-study-unit-mismatch"), "{rdiag}");
    assert!(rdiag.contains("mass_pos") && rdiag.contains("final"), "{rdiag}");
    let ops_after = fs_ledger::Ledger::open(fo_db.to_str().unwrap())
        .unwrap()
        .visible_op_ids(fs_ledger::MAIN_BRANCH, None)
        .unwrap()
        .len();
    assert_eq!(
        ops_before, ops_after,
        "refused retained-bytes resume must not commit any new ledger op"
    );
}

#[path = "../src/json_read.rs"]
mod json_read;

fn run_bin(args: &[&str]) -> CommandOutput {
    let bin = env!("CARGO_BIN_EXE_frankensim");
    let out = std::process::Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn frankensim binary `{bin}`: {e}"));
    let exit_code = out
        .status
        .code()
        .and_then(|c| u8::try_from(c).ok())
        .unwrap_or(255);
    CommandOutput {
        exit_code,
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn binary_cli_proves_unit_admission_budget_refusals_partials_and_resume_accounting() {
    use json_read::JsonValue as J;

    let root = repo_root();
    let dir = scratch_dir("bin-cli-17-8");

    let fo_src = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/forced_oscillator_adjoint.fsim"))
            .unwrap(),
    );
    let srm_src = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/srm1453_slab_uq.fsim")).unwrap(),
    );
    let hairspring_src = rewrite_assembly_paths(
        &root,
        &std::fs::read_to_string(root.join("examples/studies/hairspring_rate_study.fsim")).unwrap(),
    );

    let assert_refusal = |tag: &str,
                          method: &str,
                          probe: &str,
                          dims_hint: &str,
                          claimed: &str,
                          stage: &str,
                          src: &str,
                          extra_args: &[&str],
                          expected_code: &str,
                          expected_needle: &str| {
        let sp = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        std::fs::write(&sp, src).unwrap();
        let mut args = vec!["--json", "study", sp.to_str().unwrap(), db.to_str().unwrap()];
        args.extend_from_slice(extra_args);
        let out = run_bin(&args);
        let diag = format!("{} {}", out.stdout, out.stderr);
        assert_eq!(
            out.exit_code, exit::REFUSED,
            "stage={stage} method={method} probe={probe} dims={dims_hint} claimed={claimed} actual=0 exit={} diag={diag}",
            out.exit_code
        );
        assert!(
            diag.contains(expected_code) && diag.contains(expected_needle),
            "stage={stage} method={method} probe={probe} dims={dims_hint} claimed={claimed} exit={} expected=({expected_code},{expected_needle}) diag={diag}",
            out.exit_code
        );
        assert!(
            !db.exists(),
            "stage={stage} method={method} probe={probe} exit={}: admission refusal must not create ledger {}",
            out.exit_code,
            db.display()
        );
    };

    // 1. Wrong-unit twins of forced_oscillator_adjoint and srm1453_slab_uq through the actual binary.
    assert_refusal(
        "fo_wrong_target_unit",
        "adjoint",
        "mass_pos",
        "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
        "max_evals=60",
        "admission",
        &fo_src.replace(":target 0.009m", ":target 0.009K"),
        &[],
        "cli-assembly-study-unit-mismatch",
        "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
    );
    assert_refusal(
        "fo_wrong_limit_unit",
        "adjoint",
        "mass_vel",
        "[L=1, M=0, T=-1, Theta=0, I=0, N=0]",
        "max_evals=60",
        "admission",
        &fo_src.replace(":limit 0.32m/s", ":limit 0.32m"),
        &[],
        "cli-assembly-study-unit-mismatch",
        "[L=1, M=0, T=-1, Theta=0, I=0, N=0]",
    );
    assert_refusal(
        "srm_wrong_req_unit",
        "anytime-pass-prob",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "samples=128",
        "admission",
        &srm_src.replace(":limit 3.35W", ":limit 3.35K"),
        &[],
        "cli-assembly-study-unit-mismatch",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
    );
    assert_refusal(
        "srm_missing_req_unit",
        "anytime-pass-prob",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "samples=128",
        "admission",
        &srm_src.replace(":limit 3.35W", ":limit 3.35"),
        &[],
        "cli-assembly-study-unit-mismatch",
        "missing unit",
    );
    assert_refusal(
        "hairspring_rad_s_freq",
        "auto",
        "turn",
        "[L=0, M=0, T=-1, Theta=0, I=0, N=0]",
        "max_evals=24",
        "admission",
        &hairspring_src.replace(":target 4.0Hz", ":target 4.0rad/s"),
        &[],
        "cli-assembly-study-unit-mismatch",
        "Hz",
    );

    // 2. QMC samples=10, replicates=2, max-evals=10 preflight refusal through the actual binary.
    assert_refusal(
        "qmc_10_rep2",
        "qmc",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "samples=10,replicates=2,max_evals=10",
        "preflight-budget",
        &srm_src
            .replace("(max-evals 128)", "(max-evals 10)")
            .replace(":method anytime-pass-prob", ":method qmc")
            .replace(":samples 128", ":samples 10 :replicates 2"),
        &[],
        "cli-assembly-study-budget",
        "power-of-two",
    );

    // 3. Tiny memory ceiling (both study-side and model-side) through the actual binary.
    assert_refusal(
        "tiny_study_mem",
        "anytime-pass-prob",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "memory=8KiB",
        "preflight-memory",
        &srm_src.replace("(memory 256MiB)", "(memory 8KiB)"),
        &[],
        "cli-assembly-study-memory-budget",
        "exceeds effective memory ceiling",
    );
    let tiny_asm_path = dir.join("tiny_slab_asm.fsim");
    let tiny_asm = std::fs::read_to_string(root.join("examples/assemblies/srm1453_slab.fsim"))
        .unwrap()
        .replace("64MiB", "8KiB");
    std::fs::write(&tiny_asm_path, tiny_asm).unwrap();
    let tiny_model_src = srm_src.replace(
        &format!("{}/examples/assemblies/srm1453_slab.fsim", root.display()),
        tiny_asm_path.to_str().unwrap(),
    );
    assert_refusal(
        "tiny_model_mem",
        "anytime-pass-prob",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "model_mem=8KiB",
        "preflight-memory",
        &tiny_model_src,
        &[],
        "cli-assembly-study-memory-budget",
        "exceeds effective memory ceiling",
    );

    // 4. Explicitly remove ONE requested capability at a time (design & UQ).
    assert_refusal(
        "fo_no_fs_system",
        "adjoint",
        "mass_pos",
        "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
        "max_evals=60",
        "preflight-capability",
        &fo_src.replace("(allow \"fs-system\") ", ""),
        &[],
        "cli-assembly-study-capability",
        "fs-system",
    );
    assert_refusal(
        "fo_no_fs_adjoint",
        "adjoint",
        "mass_pos",
        "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
        "max_evals=60",
        "preflight-capability",
        &fo_src.replace("(allow \"fs-adjoint\") ", ""),
        &[],
        "cli-assembly-study-capability",
        "fs-adjoint",
    );
    assert_refusal(
        "fo_dfo_no_fs_dfo",
        "dfo",
        "mass_pos",
        "[L=1, M=0, T=0, Theta=0, I=0, N=0]",
        "max_evals=60",
        "preflight-capability",
        &fo_src
            .replace(":method adjoint", ":method dfo")
            .replace(" (allow \"fs-dfo\")", ""),
        &[],
        "cli-assembly-study-capability",
        "fs-dfo",
    );
    assert_refusal(
        "srm_no_fs_system",
        "anytime-pass-prob",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "samples=128",
        "preflight-capability",
        &srm_src.replace("(allow \"fs-system\") ", ""),
        &[],
        "cli-assembly-study-capability",
        "fs-system",
    );
    assert_refusal(
        "srm_no_fs_uq",
        "anytime-pass-prob",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "samples=128",
        "preflight-capability",
        &srm_src.replace(" (allow \"fs-uq\")", ""),
        &[],
        "cli-assembly-study-capability",
        "fs-uq",
    );
    assert_refusal(
        "srm_tangent_no_fs_adjoint",
        "tangent",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "max_evals=128",
        "preflight-capability",
        &srm_src
            .replace(":method anytime-pass-prob", ":method tangent")
            .replace(":propagate-cards true", ":propagate-cards false"),
        &[],
        "cli-assembly-study-capability",
        "fs-adjoint",
    );
    assert_refusal(
        "srm_tangent_partial_too_small",
        "tangent",
        "slab_heat_rate",
        "[L=2, M=1, T=-3, Theta=0, I=0, N=0]",
        "budget=4<required=8",
        "preflight-budget",
        &srm_src
            .replace("(allow \"fs-uq\")", "(allow \"fs-uq\") (allow \"fs-adjoint\")")
            .replace(":method anytime-pass-prob", ":method tangent")
            .replace(":propagate-cards true", ":propagate-cards false"),
        &["--budget", "4"],
        "cli-assembly-study-budget",
        "at least 8 atomic evaluations",
    );

    // 5. Bounded partial UQ (`--budget 3`), budget-exhausted UQ (`max-evals 6` on 8-sample QMC),
    //    and valid rescaled frequency control via the actual binary.
    let lhs_path = dir.join("srm_lhs_partial.fsim");
    let lhs_db = dir.join("srm_lhs_partial.db");
    std::fs::write(
        &lhs_path,
        srm_src
            .replace(":method anytime-pass-prob", ":method lhs")
            .replace(":samples 128", ":samples 8 :replicates 2")
            .replace(":limit 3.35W", ":limit 3350mW"),
    )
    .unwrap();
    let lhs_part = run_bin(&[
        "--json",
        "study",
        lhs_path.to_str().unwrap(),
        lhs_db.to_str().unwrap(),
        "--budget",
        "3",
    ]);
    assert_eq!(
        lhs_part.exit_code,
        exit::SUCCESS,
        "stage=partial-uq method=lhs exit={} err={}",
        lhs_part.exit_code,
        lhs_part.stderr
    );
    let lhs_val = J::parse(&lhs_part.stdout).unwrap();
    assert_eq!(lhs_val.str_field("study_status"), Some("paused"));
    let lhs_rec = lhs_val.get("receipt").unwrap();
    assert_eq!(lhs_rec.f64_field("samples_completed"), Some(3.0));
    assert_eq!(lhs_rec.f64_field("samples_planned"), Some(8.0));
    assert_eq!(lhs_rec.f64_field("evaluations_used"), Some(3.0));
    assert_eq!(lhs_rec.f64_field("evaluations_remaining"), Some(125.0));

    let qmc_cap_path = dir.join("srm_qmc_cap6.fsim");
    let qmc_cap_db = dir.join("srm_qmc_cap6.db");
    std::fs::write(
        &qmc_cap_path,
        srm_src
            .replace("(max-evals 128)", "(max-evals 6)")
            .replace(":method anytime-pass-prob", ":method qmc")
            .replace(":samples 128", ":samples 8 :replicates 2"),
    )
    .unwrap();
    let qmc_cap = run_bin(&[
        "--json",
        "study",
        qmc_cap_path.to_str().unwrap(),
        qmc_cap_db.to_str().unwrap(),
    ]);
    assert_eq!(
        qmc_cap.exit_code,
        exit::BUDGET,
        "stage=budget-exhausted method=qmc claimed=8 cap=6 exit={} out={} err={}",
        qmc_cap.exit_code,
        qmc_cap.stdout,
        qmc_cap.stderr
    );
    let qmc_val = J::parse(&qmc_cap.stdout).unwrap();
    assert_eq!(qmc_val.str_field("study_status"), Some("budget-exhausted"));
    let qmc_rec = qmc_val.get("receipt").unwrap();
    assert_eq!(qmc_rec.f64_field("samples_completed"), Some(6.0));
    assert_eq!(qmc_rec.f64_field("evaluations_used"), Some(6.0));
    assert_eq!(qmc_rec.f64_field("evaluations_remaining"), Some(0.0));
    assert_eq!(qmc_rec.str_field("stop_reason"), Some("max-evals"));

    // Valid rescaled frequency control (`4000mHz` == `4.0Hz`) through actual binary.
    let freq_path = dir.join("hairspring_4000mhz.fsim");
    let freq_db = dir.join("hairspring_4000mhz.db");
    std::fs::write(
        &freq_path,
        hairspring_src
            .replace(":target 4.0Hz", ":target 4000mHz")
            .replace(":max-iters 20", ":max-iters 1")
            .replace("(max-evals 24)", "(max-evals 4)"),
    )
    .unwrap();
    let freq_out = run_bin(&[
        "--json",
        "study",
        freq_path.to_str().unwrap(),
        freq_db.to_str().unwrap(),
        "--budget",
        "1",
    ]);
    assert_eq!(freq_out.exit_code, exit::SUCCESS, "{}", freq_out.stderr);
    assert!(freq_out.stdout.contains("\"objective_unit\":\"Hz\""));

    // 6. Rescaled equal-unit Design study: partial `--budget 1` -> inspect paused evals/remaining/trace/grant
    //    -> `--resume` via actual binary -> inspect completed receipt, remaining grant, predecessor & trace.
    let fo_rescaled_path = dir.join("fo_rescaled.fsim");
    let fo_rescaled_db = dir.join("fo_rescaled.db");
    std::fs::write(
        &fo_rescaled_path,
        fo_src
            .replace(":target 0.009m", ":target 9mm")
            .replace(":limit 0.32m/s", ":limit 320mm/s"),
    )
    .unwrap();
    let p1 = run_bin(&[
        "--json",
        "study",
        fo_rescaled_path.to_str().unwrap(),
        fo_rescaled_db.to_str().unwrap(),
        "--budget",
        "1",
    ]);
    assert_eq!(p1.exit_code, exit::SUCCESS, "{}", p1.stderr);
    let p1_val = J::parse(&p1.stdout).unwrap();
    assert_eq!(p1_val.str_field("study_status"), Some("paused"));
    let p1_run = p1_val.str_field("run").unwrap().to_owned();
    let p1_rec = p1_val.get("receipt").unwrap();
    let p1_used = p1_rec.f64_field("evaluations_used").unwrap() as usize;
    let p1_rem = p1_rec.f64_field("evaluations_remaining").unwrap() as usize;
    assert!(p1_used > 0 && p1_used + p1_rem == 60, "used={p1_used} rem={p1_rem}");
    let p1_bs = p1_rec.get("budget_summary").unwrap();
    assert_eq!(p1_bs.f64_field("verification_evals"), Some(4.0));

    let p2 = run_bin(&[
        "--json",
        "study",
        "--resume",
        &p1_run,
        fo_rescaled_db.to_str().unwrap(),
    ]);
    assert_eq!(p2.exit_code, exit::SUCCESS, "{}", p2.stderr);
    let p2_val = J::parse(&p2.stdout).unwrap();
    assert_eq!(p2_val.str_field("study_status"), Some("completed"));
    let p2_rec = p2_val.get("receipt").unwrap();
    assert_eq!(p2_rec.str_field("stop_reason"), Some("kkt-converged"));
    assert_eq!(
        p2_rec.str_field("predecessor"),
        Some(p1_run.strip_prefix("study-").unwrap())
    );
    let p2_used = p2_rec.f64_field("evaluations_used").unwrap() as usize;
    let p2_rem = p2_rec.f64_field("evaluations_remaining").unwrap() as usize;
    assert!(
        p2_used >= p1_used && p2_used + p2_rem == 60 && p2_used <= 60,
        "claimed=60 paused_used={p1_used} final_used={p2_used} rem={p2_rem}"
    );
    assert_eq!(
        p2_rec.get("budget_summary").unwrap().f64_field("verification_evals"),
        Some(4.0)
    );

    // Inspect retained ledger iterations trace and effective capability grants on the completed op.
    let ledger = fs_ledger::Ledger::open(fo_rescaled_db.to_str().unwrap()).unwrap();
    let iters_hash =
        fs_blake3::ContentHash::from_hex(p2_rec.str_field("iterations").unwrap()).unwrap();
    let iters_bytes = ledger
        .get_artifact_bounded(&iters_hash, 16 * 1024 * 1024)
        .unwrap()
        .unwrap();
    let iters_json = J::parse(std::str::from_utf8(&iters_bytes).unwrap()).unwrap();
    let rows = iters_json.get("iterations").unwrap().as_array().unwrap();
    assert!(rows.len() >= 2, "expected multiple optimization iterates in trace");
    let mut prev_evals = 0usize;
    for row in rows {
        let e = row.f64_field("evals_used").unwrap() as usize;
        assert!(e >= prev_evals && e <= p2_used, "monotone trace evals: {prev_evals} -> {e} <= {p2_used}");
        prev_evals = e;
    }
    let op_ids = ledger.visible_op_ids(fs_ledger::MAIN_BRANCH, None).unwrap();
    let last_op = ledger.op(*op_ids.last().unwrap()).unwrap().unwrap();
    assert!(
        last_op.capability.contains("\"fs-system\"")
            && last_op.capability.contains("\"fs-adjoint\"")
            && last_op.capability.contains("\"assembly.transient\""),
        "unexpected ledger capability record: {}",
        last_op.capability
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn uq_v2_semantics_authority_ceiling_mixed_cards_and_legacy_v1_identification() {
    use json_read::JsonValue as J;

    let root = repo_root();
    let dir = scratch_dir("uq-v2-e2e");
    let ledger_path = dir.join("uq_v2.db");
    let slab_uq_src =
        std::fs::read_to_string(root.join("examples/studies/srm1453_slab_uq.fsim")).unwrap();
    let asm_path = root.join("examples/assemblies/srm1453_slab.fsim");
    let pack_path = root.join("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");

    // Asymmetric `:initial` on `lx` (0.01318m, lower bound -> higher heat rate) and `hot_face`
    // (307.20K, upper bound), threshold `3160mW` (== 3.16W, SI-rescaled) cutting inside the
    // heat-rate distribution, AND `:propagate-cards true` propagating `card.slab.thermal-conductivity`
    // alongside 3 continuous vars.
    let v2_study_src = slab_uq_src
        .replace("../assemblies/srm1453_slab.fsim", asm_path.to_str().unwrap())
        .replace(
            "../assemblies/packs/eps-nist-srm1453-2013.fsmcdpk",
            pack_path.to_str().unwrap(),
        )
        .replace("(allow \"fs-uq\")", "(allow \"fs-uq\") (allow \"fs-adjoint\")")
        .replace(":initial 0.01343m", ":initial 0.01318m")
        .replace(":initial 307.15K", ":initial 307.20K")
        .replace(":method anytime-pass-prob", ":method tangent")
        .replace(":limit 3.35W", ":limit 3160mW");
    let study_file = dir.join("srm_tangent_v2.fsim");
    std::fs::write(&study_file, &v2_study_src).unwrap();

    // 1. Run via CLI (JSON), check Estimated authority, uq_semantics_version=2, separated nominal
    //    vs distribution mean/probability, mixed card propagation, and null estimator SE + reason.
    let run_out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study_file.to_str().unwrap(),
        ledger_path.to_str().unwrap(),
    ]);
    assert_eq!(run_out.exit_code, exit::SUCCESS, "{}", run_out.stderr);
    let env = J::parse(&run_out.stdout).unwrap();
    assert_eq!(env.str_field("authority"), Some("Estimated"));
    assert_eq!(env.str_field("study_status"), Some("completed"));
    let run_id = env.str_field("run").unwrap().to_owned();
    let rec = env.get("receipt").unwrap();
    assert_eq!(rec.str_field("authority"), Some("Estimated"));
    assert_eq!(rec.f64_field("uq_semantics_version"), Some(2.0));
    assert_eq!(rec.str_field("stop_reason"), Some("tangent-complete"));
    assert_eq!(
        rec.str_field("compliance_prob_model"),
        Some("linearized-uniform-tangent")
    );
    let mean = rec.f64_field("mean").unwrap();
    let nom = rec.f64_field("nominal_value").unwrap();
    assert!(
        (nom - mean).abs() > 0.04,
        "asymmetric initial must separate nominal ({nom}) from distribution mean ({mean})"
    );
    assert_eq!(rec.get("nominal_compliant"), Some(&J::Bool(false)));
    let p_comp = rec.f64_field("compliance_prob").unwrap();
    assert!(
        p_comp > 0.05 && p_comp < 0.95,
        "compliance_prob must be continuous interior probability, got {p_comp}"
    );
    assert!(matches!(rec.get("standard_error"), Some(J::Null)));
    assert!(matches!(rec.get("estimator_se"), Some(J::Null)));
    assert!(rec.str_field("standard_error_reason").is_some());
    assert!(rec.f64_field("variance").unwrap() > 0.0);
    assert!(rec.f64_field("std_dev").unwrap() > 0.0);
    let tv = rec.get("tangent_verification").unwrap();
    assert_eq!(tv.get("pass"), Some(&J::Bool(true)));
    assert_eq!(tv.f64_field("informative_directions"), Some(4.0));

    // 2. Idempotent replay in text mode preserves `authority=Estimated` and exact run id.
    let replay_txt = run_cli(&[
        "frankensim",
        "study",
        study_file.to_str().unwrap(),
        ledger_path.to_str().unwrap(),
    ]);
    assert_eq!(replay_txt.exit_code, exit::SUCCESS, "{}", replay_txt.stderr);
    assert!(replay_txt.stdout.contains(&format!("run={run_id}")));
    assert!(replay_txt.stdout.contains("authority=Estimated"));

    // 3. Export JSON + HTML reports and EvidencePackage, verifying v2 schema & Estimated ceiling.
    let rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &run_id,
        ledger_path.to_str().unwrap(),
    ]);
    assert_eq!(rep.exit_code, exit::SUCCESS, "{}", rep.stderr);
    let rep_env = J::parse(&rep.stdout).unwrap();
    assert_eq!(rep_env.f64_field("uq_semantics_version"), Some(2.0));
    assert_eq!(
        rep_env.str_field("authority"),
        Some("projection-of-retained-estimates")
    );
    let rep_json_txt =
        std::fs::read_to_string(rep_env.str_field("report_json").unwrap()).unwrap();
    let rep_json = J::parse(&rep_json_txt).unwrap();
    assert_eq!(
        rep_json.str_field("schema"),
        Some("frankensim.cli.assembly-study-uq-report.v2")
    );
    assert_eq!(rep_json.f64_field("uq_semantics_version"), Some(2.0));
    assert_eq!(rep_json.str_field("authority"), Some("Estimated"));
    assert_eq!(rep_json.get("parameters").unwrap().as_array().unwrap().len(), 4);
    let rep_html = std::fs::read_to_string(rep_env.str_field("report_html").unwrap()).unwrap();
    assert!(rep_html.contains("Semantics: v2."));
    assert!(rep_html.contains("Authority: Estimated."));

    let pkg = run_cli(&[
        "frankensim",
        "--json",
        "package",
        &run_id,
        ledger_path.to_str().unwrap(),
    ]);
    assert_eq!(pkg.exit_code, exit::SUCCESS, "{}", pkg.stderr);
    let pkg_env = J::parse(&pkg.stdout).unwrap();
    assert_eq!(pkg_env.str_field("checker"), Some("pass"));
    assert_eq!(pkg_env.f64_field("uq_semantics_version"), Some(2.0));
    let pkg_txt = std::fs::read_to_string(pkg_env.str_field("package").unwrap()).unwrap();
    let parsed_pkg = fs_package::EvidencePackage::from_json(&pkg_txt).unwrap();
    let checked_pkg = fs_checker::check(&parsed_pkg);
    assert!(checked_pkg.passed());
    assert_eq!(checked_pkg.breakdown().estimated, 1);
    assert_eq!(checked_pkg.breakdown().verified, 0);
    assert_eq!(checked_pkg.breakdown().validated, 0);
    assert!(pkg_txt.contains("uq_v=2"));

    // 4. Legacy v1 receipt compatibility: seed a legacy v1 UQ receipt (no `uq_semantics_version`,
    //    `assembly-study-uq-report.v1`) for the same study_id in a fresh ledger, verify `report`
    //    identifies it as v1, and verify running `study` does NOT shadow v2 with the stale v1 receipt!
    let legacy_db = dir.join("legacy_v1.db");
    let study_id_hex = rec.str_field("study_id").unwrap().to_owned();
    let study_id_hash = fs_blake3::ContentHash::from_hex(&study_id_hex).unwrap();
    let legacy_ptr = {
        let ledger = fs_ledger::Ledger::open(legacy_db.to_str().unwrap()).unwrap();
        ledger.begin().unwrap();
        let op = ledger
            .begin_op(
                Some(study_id_hash.as_bytes()),
                "{\"op\":\"assembly-study\",\"kind\":\"uncertainty\"}",
                &fs_ledger::FiveExplicits {
                    seed: &0u64.to_le_bytes(),
                    versions: "{\"driver\":\"assembly-study-v1\"}",
                    budget: "{}",
                    capability: "{\"ops\":[]}",
                },
                0,
            )
            .unwrap();
        let v1_rep_json = format!(
            "{{\"schema\":\"frankensim.cli.assembly-study-uq-report.v1\",\"driver\":\"assembly-study-v1\",\"kind\":\"uncertainty\",\"study_id\":\"{study_id_hex}\",\"status\":\"completed\",\"authority\":\"Estimated\"}}"
        );
        let v1_rep_html = "<!doctype html><html><body>legacy v1 uq report</body></html>";
        let rj = ledger
            .put_artifact("study-report-json", v1_rep_json.as_bytes(), None)
            .unwrap();
        let rh = ledger
            .put_artifact("study-report-html", v1_rep_html.as_bytes(), None)
            .unwrap();
        let v1_receipt = format!(
            "{{\"schema\":\"frankensim.cli.study-run-receipt.v1\",\"driver\":\"assembly-study-v1\",\"study_id\":\"{study_id_hex}\",\"name\":\"srm1453_slab_uq\",\"status\":\"completed\",\"kind\":\"uncertainty\",\"report_json\":\"{}\",\"report_html\":\"{}\"}}",
            rj.hash.to_hex(),
            rh.hash.to_hex()
        );
        let rec_art = ledger
            .put_artifact("study-run-receipt", v1_receipt.as_bytes(), None)
            .unwrap();
        ledger.link(op, &rj.hash, fs_ledger::EdgeRole::Out).unwrap();
        ledger.link(op, &rh.hash, fs_ledger::EdgeRole::Out).unwrap();
        ledger
            .link(op, &rec_art.hash, fs_ledger::EdgeRole::Out)
            .unwrap();
        ledger
            .finish_op(op, fs_ledger::OpOutcome::Ok, None, 1)
            .unwrap();
        ledger.commit().unwrap();
        format!("study-{}", rec_art.hash.to_hex())
    };

    let leg_rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &legacy_ptr,
        legacy_db.to_str().unwrap(),
    ]);
    assert_eq!(leg_rep.exit_code, exit::SUCCESS, "{}", leg_rep.stderr);
    let leg_env = J::parse(&leg_rep.stdout).unwrap();
    assert_eq!(
        leg_env.f64_field("uq_semantics_version"),
        Some(1.0),
        "legacy v1 receipt must remain identifiable as version 1"
    );

    let fresh_v2 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        study_file.to_str().unwrap(),
        legacy_db.to_str().unwrap(),
    ]);
    assert_eq!(fresh_v2.exit_code, exit::SUCCESS, "{}", fresh_v2.stderr);
    let fresh_env = J::parse(&fresh_v2.stdout).unwrap();
    assert_ne!(
        fresh_env.str_field("run").unwrap(),
        legacy_ptr,
        "v2 study execution must not silently reuse a legacy v1 receipt"
    );
    assert_eq!(
        fresh_env
            .get("receipt")
            .unwrap()
            .f64_field("uq_semantics_version"),
        Some(2.0)
    );
}


