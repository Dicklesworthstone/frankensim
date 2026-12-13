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

/// Calibrate a real NIST SRM 1453 1-D conduction slab `.fsim` assembly so its steady
/// conductance `G = k * ly * lz / lx` equals `1.000000000000 W/K` exactly at `297.15 K`,
/// making the real `fs-system` `slab_heat_rate` probe satisfy `Q(T_hot) = (T_hot - 297.15 K) * 1 W/K`.
fn write_unit_conductance_slab_assembly(root: &Path, dir: &Path) -> (PathBuf, PathBuf) {
    let pack_path = root.join("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
    let base_asm =
        std::fs::read_to_string(root.join("examples/assemblies/srm1453_slab.fsim")).unwrap();

    // Drop the SRM 1453 20 K certificate `:covered-by-source` line on our synthetic affine
    // unit-conductance assembly (so we do not claim SP 260-175 20 K model-form coverage on
    // `dT in [0, 5] K`), while still using the real NIST SRM 1453 material card & `fs-system` physics.
    let base_unclaimed: String = base_asm
        .lines()
        .filter(|l| !l.contains(":covered-by-source"))
        .collect::<Vec<_>>()
        .join("\n");

    // Measure exact nominal conductance `G_base` at `lx = 13.43 mm` with `dT = 1 K`.
    let probe_asm = base_unclaimed
        .replace("(constant 307.15K)", "(constant 298.15K)")
        .replace("(constant 287.15K)", "(constant 297.15K)");
    let probe_asm_path = dir.join("unit_cube_calib.fsim");
    std::fs::write(&probe_asm_path, &probe_asm).unwrap();
    let g_base = forward_run_probe_final(
        &probe_asm_path,
        &pack_path,
        "stationary",
        "slab_heat_rate",
        dir,
        "calib",
    );
    assert!(g_base > 0.05 && g_base < 1.0, "unexpected SRM 1453 G_base={g_base}");

    // Scale `ly = lz = 0.25 / sqrt(G_base)` so `G = k * ly * lz / lx = 1.0 W/K` exactly!
    let side_m = 0.25 / g_base.sqrt();
    let unit_asm = base_unclaimed
        .replace(
            "(box 0.01343m 0.25m 0.25m)",
            &format!("(box 0.01343m {side_m:.17e}m {side_m:.17e}m)"),
        )
        .replace("(constant 307.15K)", "(constant 298.15K)")
        .replace("(constant 287.15K)", "(constant 297.15K)")
        .replace(":limit 3.35W", ":limit 1.5W");
    let unit_asm_path = dir.join("unit_conductance_slab.fsim");
    std::fs::write(&unit_asm_path, &unit_asm).unwrap();
    (unit_asm_path, pack_path)
}

/// Evaluate a probe's final scalar through the unmodified `frankensim run` + `explain` forward
/// path (completely independent of the study optimizer or UQ driver).
fn forward_run_probe_final(
    asm_path: &Path,
    pack_path: &Path,
    analysis: &str,
    probe_name: &str,
    dir: &Path,
    tag: &str,
) -> f64 {
    use json_read::JsonValue as J;
    let db = dir.join(format!("fwd_{tag}.db"));
    let out = run_cli(&[
        "frankensim",
        "--json",
        "run",
        asm_path.to_str().unwrap(),
        db.to_str().unwrap(),
        "--materials",
        pack_path.to_str().unwrap(),
        "--analysis",
        analysis,
    ]);
    assert_eq!(out.exit_code, exit::SUCCESS, "forward run {tag} failed: {}", out.stderr);
    let run_id = extract_str(&out.stdout, "run");
    let exp = run_cli(&[
        "frankensim",
        "--json",
        "explain",
        &run_id,
        db.to_str().unwrap(),
    ]);
    assert_eq!(exp.exit_code, exit::SUCCESS, "explain {tag} failed: {}", exp.stderr);
    let ej = J::parse(&exp.stdout).unwrap();
    ej.get("probe_series")
        .and_then(|ps| ps.get("probes"))
        .and_then(J::as_array)
        .unwrap_or_else(|| panic!("missing probe_series.probes in explain output for {tag}: {}", exp.stdout))
        .iter()
        .find(|p| p.str_field("name") == Some(probe_name))
        .and_then(|p| p.get("values"))
        .and_then(J::as_array)
        .and_then(|vals| vals.last())
        .and_then(J::as_f64)
        .unwrap_or_else(|| panic!("missing probe `{probe_name}` values in explain output for {tag}"))
}

#[test]
#[allow(clippy::too_many_lines)]
fn independent_proof_of_affine_and_real_slab_uq_statistics_cards_and_unsupported_tails() {
    use json_read::JsonValue as J;

    let root = repo_root();
    let dir = scratch_dir("proof-17-9-uq");
    let (unit_asm, srm_pack) = write_unit_conductance_slab_assembly(&root, &dir);

    // 1. Exact affine unit case via REAL `fs-system` physics + real `study`, `report`, `package`:
    //    `X = T_hot - 297.15K ~ Uniform(0, 2) K`, `Y = slab_heat_rate = X W`.
    //    Exact: mean = 1, variance = 1/3, P(Y <= 1W) = 1/2, q05 = 0.1, q50 = 1.0, q95 = 1.9.
    //    Move `:initial` from 0.25 (297.40K) to 1.75 (298.90K) without changing the distribution!
    let make_affine_study = |name: &str, init_k: &str, relation: &str, limit: &str| {
        format!(
            r#"(assembly-study "{name}"
  (units si)
  (seed 0x170901)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 32))
  (capability (allow "fs-system") (allow "fs-uq") (allow "fs-adjoint"))
  (model
    :assembly "{}"
    :materials ("{}")
    :interfaces ()
    :analysis stationary)
  (kind uncertainty)
  (variables
    (var "hot_face" :target (source "hot_face") :initial {init_k} :bounds (297.15K 299.15K)))
  (uncertainty
    :method tangent
    :probe "slab_heat_rate"
    :stat final
    :samples 1
    :propagate-cards false
    :requirement (requirement "half_cut" :probe "slab_heat_rate" :stat final :relation {relation} :limit {limit}))
)"#,
            unit_asm.to_str().unwrap(),
            srm_pack.to_str().unwrap(),
        )
    };

    for (tag, init_k, expected_nom, expected_nom_pass) in [
        ("affine_init_lo", "297.40K", 0.25_f64, true),
        ("affine_init_hi", "298.90K", 1.75_f64, false),
    ] {
        let sp = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        std::fs::write(&sp, make_affine_study(tag, init_k, "at-most", "1.0W")).unwrap();

        let out = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db.to_str().unwrap(),
        ]);
        assert_eq!(out.exit_code, exit::SUCCESS, "{tag}: {}", out.stderr);
        let env = J::parse(&out.stdout).unwrap();
        assert_eq!(env.str_field("authority"), Some("Estimated"));
        let run_id = env.str_field("run").unwrap().to_owned();
        let rec = env.get("receipt").unwrap();
        assert_eq!(rec.f64_field("uq_semantics_version"), Some(2.0));
        assert!((rec.f64_field("mean").unwrap() - 1.0).abs() < 1.0e-10);
        assert!((rec.f64_field("variance").unwrap() - (1.0 / 3.0)).abs() < 1.0e-10);
        assert!((rec.f64_field("std_dev").unwrap() - (1.0_f64 / 3.0).sqrt()).abs() < 1.0e-10);
        assert!((rec.f64_field("q05").unwrap() - 0.1).abs() < 1.0e-10);
        assert!((rec.f64_field("q50").unwrap() - 1.0).abs() < 1.0e-10);
        assert!((rec.f64_field("q95").unwrap() - 1.9).abs() < 1.0e-10);
        assert!((rec.f64_field("compliance_prob").unwrap() - 0.5).abs() < 1.0e-10);
        assert_eq!(
            rec.str_field("compliance_prob_model"),
            Some("linearized-uniform-tangent")
        );
        assert!((rec.f64_field("nominal_value").unwrap() - expected_nom).abs() < 1.0e-10);
        assert_eq!(rec.get("nominal_compliant"), Some(&J::Bool(expected_nom_pass)));
        assert!(matches!(rec.get("standard_error"), Some(J::Null)));
        assert!(rec.str_field("standard_error_reason").is_some());

        // Real `report` and `package` commands verify exact values & Estimated ceiling.
        let rep = run_cli(&["frankensim", "--json", "report", &run_id, db.to_str().unwrap()]);
        assert_eq!(rep.exit_code, exit::SUCCESS, "{}", rep.stderr);
        let rep_env = J::parse(&rep.stdout).unwrap();
        let rj = J::parse(
            &std::fs::read_to_string(rep_env.str_field("report_json").unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(rj.str_field("schema"), Some("frankensim.cli.assembly-study-uq-report.v2"));
        assert!((rj.f64_field("compliance_prob").unwrap() - 0.5).abs() < 1.0e-10);
        assert_eq!(rj.str_field("authority"), Some("Estimated"));

        let pkg = run_cli(&["frankensim", "--json", "package", &run_id, db.to_str().unwrap()]);
        assert_eq!(pkg.exit_code, exit::SUCCESS, "{}", pkg.stderr);
        let pkg_env = J::parse(&pkg.stdout).unwrap();
        assert_eq!(pkg_env.str_field("checker"), Some("pass"));
        let parsed = fs_package::EvidencePackage::from_json(
            &std::fs::read_to_string(pkg_env.str_field("package").unwrap()).unwrap(),
        )
        .unwrap();
        let chk = fs_checker::check(&parsed);
        assert!(chk.passed() && chk.breakdown().estimated == 1 && chk.breakdown().verified == 0);
    }

    // 2. Real `srm1453_slab.fsim` with threshold 3.16W cutting the input range, comparing
    //    mixed card+geometry uncertainty (`:propagate-cards true`) vs geometry-only (`false`),
    //    and verifying explicitly unavailable empirical tails (`< 20` draws) via LHS.
    let srm_uq_base =
        std::fs::read_to_string(root.join("examples/studies/srm1453_slab_uq.fsim")).unwrap();
    let real_srm_asm = root.join("examples/assemblies/srm1453_slab.fsim");
    let rewrite_srm = |src: &str| {
        src.replace("../assemblies/srm1453_slab.fsim", real_srm_asm.to_str().unwrap())
            .replace(
                "../assemblies/packs/eps-nist-srm1453-2013.fsmcdpk",
                srm_pack.to_str().unwrap(),
            )
    };
    let srm_geom_only = rewrite_srm(&srm_uq_base)
        .replace("(allow \"fs-uq\")", "(allow \"fs-uq\") (allow \"fs-adjoint\")")
        .replace(":method anytime-pass-prob", ":method tangent")
        .replace(":propagate-cards true", ":propagate-cards false")
        .replace(":limit 3.35W", ":limit 3.16W");
    let srm_mixed_cards = rewrite_srm(&srm_uq_base)
        .replace("(allow \"fs-uq\")", "(allow \"fs-uq\") (allow \"fs-adjoint\")")
        .replace(":method anytime-pass-prob", ":method tangent")
        .replace(":limit 3.35W", ":limit 3.16W");
    let srm_small_lhs = rewrite_srm(&srm_uq_base)
        .replace(":method anytime-pass-prob", ":method lhs")
        .replace(":samples 128", ":samples 8 :replicates 2")
        .replace(":limit 3.35W", ":limit 3.16W");

    let run_uq_study = |tag: &str, src: &str| -> J {
        let sp = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        std::fs::write(&sp, src).unwrap();
        let out = run_cli(&["frankensim", "--json", "study", sp.to_str().unwrap(), db.to_str().unwrap()]);
        assert_eq!(out.exit_code, exit::SUCCESS, "{tag}: {}", out.stderr);
        let env = J::parse(&out.stdout).unwrap();
        let run_id = env.str_field("run").unwrap().to_owned();
        let rep = run_cli(&["frankensim", "--json", "report", &run_id, db.to_str().unwrap()]);
        assert_eq!(rep.exit_code, exit::SUCCESS, "{tag} report: {}", rep.stderr);
        let pkg = run_cli(&["frankensim", "--json", "package", &run_id, db.to_str().unwrap()]);
        assert_eq!(pkg.exit_code, exit::SUCCESS, "{tag} package: {}", pkg.stderr);
        J::parse(&std::fs::read_to_string(J::parse(&rep.stdout).unwrap().str_field("report_json").unwrap()).unwrap()).unwrap()
    };

    let rep_no = run_uq_study("srm_geom_only", &srm_geom_only);
    let rep_mixed = run_uq_study("srm_mixed_cards", &srm_mixed_cards);
    assert_eq!(rep_no.get("parameters").unwrap().as_array().unwrap().len(), 3);
    assert_eq!(rep_mixed.get("parameters").unwrap().as_array().unwrap().len(), 4);
    assert!(
        rep_mixed.f64_field("variance").unwrap() > rep_no.f64_field("variance").unwrap() * 1.1,
        "mixed card+geometry variance must exceed geometry-only"
    );
    let p_real = rep_mixed.f64_field("compliance_prob").unwrap();
    assert!(p_real > 0.05 && p_real < 0.95, "interior probability expected, got {p_real}");
    assert_eq!(
        rep_mixed
            .get("tangent_verification")
            .unwrap()
            .f64_field("informative_directions"),
        Some(4.0)
    );

    let rep_lhs8 = run_uq_study("srm_small_lhs", &srm_small_lhs);
    assert!(matches!(rep_lhs8.get("q05"), Some(J::Null)));
    assert!(matches!(rep_lhs8.get("q95"), Some(J::Null)));
    assert!(
        rep_lhs8
            .str_field("tail_quantiles_reason")
            .is_some_and(|r| r.contains("20")),
        "small-sample empirical tails must be null with explicit reason"
    );
    assert!(rep_lhs8.f64_field("compliance_prob").is_some());
}

#[test]
#[allow(clippy::too_many_lines)]
fn independent_proof_of_constrained_optimum_forward_fd_kkt_residuals_and_fallback_refusal() {
    use json_read::JsonValue as J;

    let root = repo_root();
    let dir = scratch_dir("proof-17-9-kkt");
    let (unit_asm, srm_pack) = write_unit_conductance_slab_assembly(&root, &dir);

    // 1. REAL physics constrained quadratic optimum through `frankensim study`, `report`, `package`:
    //    `minimize 0.5 * (Q - 2.0)^2` s.t. `Q <= 1.0`, where `Q = (T_hot - 297.15K) * 1.0 W/K`!
    //    Exact unique constrained KKT optimum: `x = Delta_T = 1.0 K` (`T_hot = 298.15 K`), `lambda = 1.0`!
    let quad_study_src = format!(
        r#"(assembly-study "exact_quad_constrained"
  (units si)
  (seed 0x170902)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 120))
  (capability (allow "fs-system") (allow "fs-adjoint") (allow "fs-dfo"))
  (model
    :assembly "{}"
    :materials ("{}")
    :interfaces ()
    :analysis stationary)
  (kind design)
  (variables
    (var "hot_face" :target (source "hot_face") :initial 297.40K :bounds (297.15K 302.15K)))
  (objective :probe "slab_heat_rate" :stat final :sense target :target 2.0W)
  (constraint "q_upper" :probe "slab_heat_rate" :stat final :relation at-most :limit 1.0W)
  (optimizer :method adjoint :gradient-tol 1e-4 :kkt-tol 1e-6 :max-iters 40)
)"#,
        unit_asm.to_str().unwrap(),
        srm_pack.to_str().unwrap(),
    );
    let quad_sp = dir.join("exact_quad_constrained.fsim");
    let quad_db = dir.join("exact_quad_constrained.db");
    std::fs::write(&quad_sp, &quad_study_src).unwrap();

    let out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        quad_sp.to_str().unwrap(),
        quad_db.to_str().unwrap(),
    ]);
    assert_eq!(out.exit_code, exit::SUCCESS, "{}", out.stderr);
    let env = J::parse(&out.stdout).unwrap();
    assert_eq!(env.str_field("authority"), Some("Estimated"));
    assert_eq!(env.str_field("study_status"), Some("completed"));
    let run_id = env.str_field("run").unwrap().to_owned();

    // Verify through real `report` and `package` commands.
    let rep = run_cli(&["frankensim", "--json", "report", &run_id, quad_db.to_str().unwrap()]);
    assert_eq!(rep.exit_code, exit::SUCCESS, "{}", rep.stderr);
    let rep_json = J::parse(
        &std::fs::read_to_string(J::parse(&rep.stdout).unwrap().str_field("report_json").unwrap())
            .unwrap(),
    )
    .unwrap();
    let pkg = run_cli(&["frankensim", "--json", "package", &run_id, quad_db.to_str().unwrap()]);
    assert_eq!(pkg.exit_code, exit::SUCCESS, "{}", pkg.stderr);
    assert_eq!(J::parse(&pkg.stdout).unwrap().str_field("checker"), Some("pass"));

    assert_eq!(rep_json.str_field("stop_reason"), Some("kkt-converged"));
    assert_eq!(
        rep_json.str_field("optimum_budget_target"),
        Some("accepted-incumbent")
    );
    let best = rep_json.get("best_design").unwrap();
    let t_star = best.get("x").unwrap().as_array().unwrap()[0].as_f64().unwrap();
    let delta_t_star = t_star - 297.15;
    assert!(
        (delta_t_star - 1.0).abs() < 1.0e-6,
        "expected constrained optimum x=1.0, got {delta_t_star}"
    );

    let inc_kkt = rep_json.get("incumbent_kkt").unwrap();
    let lam_star = inc_kkt.get("multipliers").unwrap().as_array().unwrap()[0]
        .as_f64()
        .unwrap();
    assert!(
        (lam_star - 1.0).abs() < 1.0e-5,
        "expected constrained optimum multiplier=1.0, got {lam_star}"
    );
    assert_eq!(inc_kkt.get("converged"), Some(&J::Bool(true)));
    assert!(inc_kkt.f64_field("stationarity").unwrap() <= 1.0e-6);
    assert!(inc_kkt.f64_field("primal_feasibility").unwrap() <= 1.0e-6);
    assert!(inc_kkt.f64_field("dual_sign").unwrap() <= 1.0e-6);
    assert!(inc_kkt.f64_field("complementarity").unwrap() <= 1.0e-6);

    // Check per-probe derivative verification records exist for BOTH objective & constraint.
    let pgvs = rep_json
        .get("probe_gradient_verifications")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(pgvs.len(), 2);
    assert_eq!(pgvs[0].str_field("role"), Some("objective"));
    assert_eq!(pgvs[1].str_field("role"), Some("constraint:q_upper"));
    assert_eq!(pgvs[1].get("verification").unwrap().get("pass"), Some(&J::Bool(true)));
    let recorded_dg_dx = pgvs[1]
        .get("verification")
        .unwrap()
        .get("gradient")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .as_f64()
        .unwrap();

    // 2. INDEPENDENT forward finite difference on the actual `frankensim run` forward evaluator
    //    (completely outside the optimizer!) at `t_star ± eps`, proving both constraint derivative
    //    AND KKT stationarity `dJ/dx + lambda * dg/dx == 0`!
    let unit_asm_txt = std::fs::read_to_string(&unit_asm).unwrap();
    let eps = 1.0e-4_f64;
    let p_plus = dir.join("fd_plus.fsim");
    let p_minus = dir.join("fd_minus.fsim");
    std::fs::write(
        &p_plus,
        unit_asm_txt.replace(
            "(constant 298.15K)",
            &format!("(constant {:.17e}K)", t_star + eps),
        ),
    )
    .unwrap();
    std::fs::write(
        &p_minus,
        unit_asm_txt.replace(
            "(constant 298.15K)",
            &format!("(constant {:.17e}K)", t_star - eps),
        ),
    )
    .unwrap();
    let q_plus =
        forward_run_probe_final(&p_plus, &srm_pack, "stationary", "slab_heat_rate", &dir, "plus");
    let q_minus = forward_run_probe_final(
        &p_minus,
        &srm_pack,
        "stationary",
        "slab_heat_rate",
        &dir,
        "minus",
    );
    let fd_dg_dx = ((q_plus - 1.0) - (q_minus - 1.0)) / (2.0 * eps);
    let fd_dj_dx = (0.5 * (q_plus - 2.0).powi(2) - 0.5 * (q_minus - 2.0).powi(2)) / (2.0 * eps);
    assert!(
        (fd_dg_dx - recorded_dg_dx).abs() < 1.0e-6,
        "independent forward FD dg/dx={fd_dg_dx} must match recorded constraint gradient {recorded_dg_dx}"
    );
    assert!(
        (fd_dj_dx + lam_star * fd_dg_dx).abs() < 1.0e-5,
        "independent KKT stationarity dJ/dx + lam*dg/dx = {} must vanish",
        fd_dj_dx + lam_star * fd_dg_dx
    );

    // 3. Independent forward FD verification of BOTH probes on the real transient `forced_oscillator_adjoint.fsim`:
    let fo_study = root.join("examples/studies/forced_oscillator_adjoint.fsim");
    let fo_asm_txt =
        std::fs::read_to_string(root.join("examples/assemblies/forced_oscillator.fsim")).unwrap();
    let steel_pack =
        root.join("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk");
    let fo_db = dir.join("fo_kkt_proof.db");
    let fo_out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        fo_study.to_str().unwrap(),
        fo_db.to_str().unwrap(),
    ]);
    assert_eq!(fo_out.exit_code, exit::SUCCESS, "{}", fo_out.stderr);
    let fo_rec = J::parse(&fo_out.stdout).unwrap();
    let fo_pgvs = fo_rec
        .get("receipt")
        .unwrap()
        .get("probe_gradient_verifications")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(fo_pgvs.len(), 2);
    assert_eq!(fo_pgvs[1].str_field("role"), Some("constraint:final_vel_cap"));
    let fo_vel_grad = fo_pgvs[1]
        .get("verification")
        .unwrap()
        .get("gradient")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .as_f64()
        .unwrap();
    let fo_eps = 1.0e-3_f64;
    let fo_p = dir.join("fo_fd_p.fsim");
    let fo_m = dir.join("fo_fd_m.fsim");
    std::fs::write(
        &fo_p,
        fo_asm_txt.replace("(constant 10N)", &format!("(constant {:.17e}N)", 10.0 + fo_eps)),
    )
    .unwrap();
    std::fs::write(
        &fo_m,
        fo_asm_txt.replace("(constant 10N)", &format!("(constant {:.17e}N)", 10.0 - fo_eps)),
    )
    .unwrap();
    let v_plus = forward_run_probe_final(&fo_p, &steel_pack, "transient", "mass_vel", &dir, "fop");
    let v_minus = forward_run_probe_final(&fo_m, &steel_pack, "transient", "mass_vel", &dir, "fom");
    let fd_vel_grad = (v_plus - v_minus) / (2.0 * fo_eps);
    assert!(
        ((fd_vel_grad - fo_vel_grad) / fd_vel_grad.abs().max(1.0e-12)).abs() < 1.0e-4,
        "independent transient forward FD d(mass_vel)/d(load)={fd_vel_grad} must match recorded constraint gradient {fo_vel_grad}"
    );

    // 4. Real CLI test of `:method adjoint` refusal vs `:method auto` fallback on a non-smooth
    //    constraint (`:stat max` on `mass_vel`, which has no reverse-mode smooth adjoint).
    let fo_src = std::fs::read_to_string(&fo_study).unwrap();
    let fo_abs_asm = root.join("examples/assemblies/forced_oscillator.fsim");
    let nonsmooth_base = fo_src
        .replace(
            "../assemblies/forced_oscillator.fsim",
            fo_abs_asm.to_str().unwrap(),
        )
        .replace(
            "../assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
            steel_pack.to_str().unwrap(),
        )
        .replace(
            "(constraint \"final_vel_cap\" :probe \"mass_vel\" :stat final",
            "(constraint \"max_vel_cap\" :probe \"mass_vel\" :stat max",
        );

    // Explicit `:method adjoint` MUST refuse!
    let adj_ref_sp = dir.join("nonsmooth_adjoint_refused.fsim");
    let adj_ref_db = dir.join("nonsmooth_adjoint_refused.db");
    std::fs::write(&adj_ref_sp, &nonsmooth_base).unwrap();
    let adj_ref = run_cli(&[
        "frankensim",
        "--json",
        "study",
        adj_ref_sp.to_str().unwrap(),
        adj_ref_db.to_str().unwrap(),
    ]);
    assert_eq!(adj_ref.exit_code, exit::REFUSED, "{}", adj_ref.stdout);
    assert!(
        adj_ref.stderr.contains("cli-assembly-study-adjoint-unavailable")
            || adj_ref.stdout.contains("cli-assembly-study-adjoint-unavailable"),
        "out={} err={}",
        adj_ref.stdout,
        adj_ref.stderr
    );

    // `:method auto` MUST record refusal reason and fall back cleanly to `fs-dfo-nelder-mead`!
    let auto_fb_sp = dir.join("nonsmooth_auto_fallback.fsim");
    let auto_fb_db = dir.join("nonsmooth_auto_fallback.db");
    std::fs::write(
        &auto_fb_sp,
        nonsmooth_base
            .replace(":method adjoint", ":method auto")
            .replace("(max-evals 60)", "(max-evals 12)"),
    )
    .unwrap();
    let auto_fb = run_cli(&[
        "frankensim",
        "--json",
        "study",
        auto_fb_sp.to_str().unwrap(),
        auto_fb_db.to_str().unwrap(),
    ]);
    assert_eq!(auto_fb.exit_code, exit::SUCCESS, "{}", auto_fb.stderr);
    let fb_env = J::parse(&auto_fb.stdout).unwrap();
    let fb_rec = fb_env.get("receipt").unwrap();
    assert_eq!(fb_rec.str_field("solver_used"), Some("fs-dfo-nelder-mead"));
    assert!(
        fb_rec
            .str_field("adjoint_refusal_reason")
            .is_some_and(|r| r.contains("max_vel_cap") && r.contains("non-smooth")),
        "expected recorded non-smooth constraint refusal reason: {:?}",
        fb_rec.str_field("adjoint_refusal_reason")
    );
    let fb_run_id = fb_env.str_field("run").unwrap().to_owned();
    let fb_pkg = run_cli(&[
        "frankensim",
        "--json",
        "package",
        &fb_run_id,
        auto_fb_db.to_str().unwrap(),
    ]);
    assert_eq!(fb_pkg.exit_code, exit::SUCCESS, "{}", fb_pkg.stderr);
    assert_eq!(J::parse(&fb_pkg.stdout).unwrap().str_field("checker"), Some("pass"));

    // 5. Signed `at-least` constrained optimum through real `study`, `report`, `package`:
    //    `minimize 0.5 * (Q - 2.0)^2` s.t. `Q >= 3.0` -> `Delta_T* = 3.0 K` (`300.15 K`), `lambda* = 1.0`!
    let lb_sp = dir.join("exact_quad_at_least.fsim");
    let lb_db = dir.join("exact_quad_at_least.db");
    std::fs::write(
        &lb_sp,
        quad_study_src
            .replace("exact_quad_constrained", "exact_quad_at_least")
            .replace(":initial 297.40K", ":initial 301.40K")
            .replace(
                "(constraint \"q_upper\" :probe \"slab_heat_rate\" :stat final :relation at-most :limit 1.0W)",
                "(constraint \"q_lower\" :probe \"slab_heat_rate\" :stat final :relation at-least :limit 3.0W)",
            ),
    )
    .unwrap();
    let lb_out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        lb_sp.to_str().unwrap(),
        lb_db.to_str().unwrap(),
    ]);
    assert_eq!(lb_out.exit_code, exit::SUCCESS, "{}", lb_out.stderr);
    let lb_env = J::parse(&lb_out.stdout).unwrap();
    let lb_rec = lb_env.get("receipt").unwrap();
    assert_eq!(lb_rec.str_field("stop_reason"), Some("kkt-converged"));
    let lb_t_star = lb_rec
        .get("best_design")
        .unwrap()
        .get("x")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .as_f64()
        .unwrap();
    assert!(
        ((lb_t_star - 297.15) - 3.0).abs() < 1.0e-6,
        "at-least optimum expected Delta_T=3.0, got {}",
        lb_t_star - 297.15
    );
    let lb_lam = lb_rec
        .get("incumbent_kkt")
        .unwrap()
        .get("multipliers")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .as_f64()
        .unwrap();
    assert!((lb_lam - 1.0).abs() < 1.0e-5, "at-least lambda={lb_lam}");
    let lb_pgvs = lb_rec
        .get("probe_gradient_verifications")
        .unwrap()
        .as_array()
        .unwrap();
    assert!((lb_pgvs[1].f64_field("sign").unwrap() + 1.0).abs() < 1.0e-12);
    assert_eq!(lb_pgvs[1].get("verification").unwrap().get("pass"), Some(&J::Bool(true)));
}

#[test]
#[allow(clippy::too_many_lines)]
fn exact_prefix_cli_resume_parity_source_free_and_tamper_version_refusals() {
    use fs_blake3::ContentHash;
    use json_read::JsonValue as J;
    use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};

    let root = repo_root();
    let dir = scratch_dir("exact-resume-17-5");

    let seal_synthetic_receipt = |db: &std::path::Path,
                                  study_id_hex: &str,
                                  extra_artifacts: &[(&str, &[u8])],
                                  receipt_json: &str|
     -> String {
        let ledger = Ledger::open(db.to_str().unwrap()).unwrap();
        let sid = ContentHash::from_hex(study_id_hex).unwrap();
        ledger.begin().unwrap();
        let op = ledger
            .begin_op(
                Some(sid.as_bytes()),
                "{\"op\":\"assembly-study-tamper-test\"}",
                &FiveExplicits {
                    seed: &0u64.to_le_bytes(),
                    versions: "{\"driver\":\"assembly-study-v1\"}",
                    budget: "{\"wall_s\":60.0,\"memory_bytes\":268435456,\"max_evals\":60}",
                    capability: "{\"ops\":[]}",
                },
                0,
            )
            .unwrap();
        for &(kind, bytes) in extra_artifacts {
            let art = ledger.put_artifact(kind, bytes, None).unwrap();
            let _ = ledger.link(op, &art.hash, EdgeRole::Out);
        }
        let rec_art = ledger
            .put_artifact("study-run-receipt", receipt_json.as_bytes(), None)
            .unwrap();
        let _ = ledger.link(op, &rec_art.hash, EdgeRole::Out);
        if ledger.artifact_output_seal(&rec_art.hash).unwrap().is_none() {
            ledger.seal_artifact_output(&rec_art.hash, op).unwrap();
        }
        ledger
            .record_metric(op, 1, "study.consumed_wall_s", 0.01)
            .unwrap();
        ledger.finish_op(op, OpOutcome::Ok, None, 1).unwrap();
        ledger.commit().unwrap();
        format!("study-{}", rec_art.hash.to_hex())
    };

    // -------------------------------------------------------------------------
    // 1. Constrained adjoint (`forced_oscillator_adjoint.fsim`):
    //    Uninterrupted vs source-free split (`--budget 2` -> delete source -> `--resume`)
    //    must match BIT-EXACT on objective, trace_hash, evals_used/remaining, KKT,
    //    optimum_verdicts, and stop_reason (ZERO extra evaluations!).
    // -------------------------------------------------------------------------
    let fo_src = std::fs::read_to_string(root.join("examples/studies/forced_oscillator_adjoint.fsim"))
        .unwrap()
        .replace(
            "../assemblies/forced_oscillator.fsim",
            root.join("examples/assemblies/forced_oscillator.fsim")
                .to_str()
                .unwrap(),
        )
        .replace(
            "../assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
            root.join(
                "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
            )
            .to_str()
            .unwrap(),
        );
    let fo_study_a = dir.join("fo_full.fsim");
    let fo_study_b = dir.join("fo_split.fsim");
    let fo_db_full = dir.join("fo_full.db");
    let fo_db_split = dir.join("fo_split.db");
    std::fs::write(&fo_study_a, &fo_src).unwrap();
    std::fs::write(&fo_study_b, &fo_src).unwrap();

    let fo_full_out = run_cli(&[
        "frankensim",
        "--json",
        "study",
        fo_study_a.to_str().unwrap(),
        fo_db_full.to_str().unwrap(),
    ]);
    assert_eq!(fo_full_out.exit_code, exit::SUCCESS, "{}", fo_full_out.stderr);
    let fo_full_env = J::parse(&fo_full_out.stdout).unwrap();
    let fo_full_rec = fo_full_env.get("receipt").unwrap();
    assert_eq!(fo_full_rec.str_field("stop_reason"), Some("kkt-converged"));

    let fo_p1 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        fo_study_b.to_str().unwrap(),
        fo_db_split.to_str().unwrap(),
        "--budget",
        "2",
    ]);
    assert_eq!(fo_p1.exit_code, exit::SUCCESS, "{}", fo_p1.stderr);
    let fo_p1_env = J::parse(&fo_p1.stdout).unwrap();
    assert_eq!(fo_p1_env.str_field("study_status"), Some("paused"));
    let fo_p1_run = fo_p1_env.str_field("run").unwrap().to_owned();
    let fo_p1_rec = fo_p1_env.get("receipt").unwrap();

    // Remove the on-disk study file before resuming to prove source-free resume!
    std::fs::rename(&fo_study_b, dir.join("fo_split_moved.fsim")).unwrap();

    let fo_p2 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &fo_p1_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(fo_p2.exit_code, exit::SUCCESS, "{}", fo_p2.stderr);
    let fo_p2_env = J::parse(&fo_p2.stdout).unwrap();
    let fo_p2_rec = fo_p2_env.get("receipt").unwrap();
    let fo_p2_run = fo_p2_env.str_field("run").unwrap().to_owned();

    assert_eq!(fo_p2_rec.str_field("status"), fo_full_rec.str_field("status"));
    assert_eq!(
        fo_p2_rec.str_field("stop_reason"),
        fo_full_rec.str_field("stop_reason")
    );
    assert_eq!(
        fo_p2_rec.f64_field("iterations_completed"),
        fo_full_rec.f64_field("iterations_completed")
    );
    assert_eq!(
        fo_p2_rec.f64_field("evaluations_used"),
        fo_full_rec.f64_field("evaluations_used"),
        "split constrained adjoint must spend ZERO extra evaluations"
    );
    assert_eq!(
        fo_p2_rec.f64_field("evaluations_remaining"),
        fo_full_rec.f64_field("evaluations_remaining")
    );
    assert_eq!(
        fo_p2_rec.str_field("trace_hash"),
        fo_full_rec.str_field("trace_hash"),
        "accepted iterate trace hash must be bit-identical between split and uninterrupted"
    );
    assert_eq!(
        fo_p2_rec.get("best_design"),
        fo_full_rec.get("best_design")
    );
    assert_eq!(
        fo_p2_rec.get("incumbent_kkt"),
        fo_full_rec.get("incumbent_kkt")
    );
    assert_eq!(
        fo_p2_rec.str_field("optimum_verdicts"),
        fo_full_rec.str_field("optimum_verdicts")
    );
    // Elapsed wall time stays operational outside content-addressed receipt bytes.
    assert!(fo_p2_env.f64_field("wall_consumed_s").unwrap() >= 0.0);
    assert!(fo_p2_rec.get("wall_consumed_s").is_none());

    // Idempotent `--resume` on completed Design study returns same run pointer with zero new evals.
    let fo_idem = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &fo_p2_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(fo_idem.exit_code, exit::SUCCESS, "{}", fo_idem.stderr);
    let fo_idem_env = J::parse(&fo_idem.stdout).unwrap();
    assert_eq!(fo_idem_env.str_field("run"), Some(fo_p2_run.as_str()));
    assert_eq!(
        fo_idem_env.get("receipt").unwrap().f64_field("evaluations_used"),
        fo_p2_rec.f64_field("evaluations_used")
    );

    // -------------------------------------------------------------------------
    // 2. DFO Nelder-Mead (`gas_cavity_modal_tuning.fsim`):
    //    Split (`--budget 5` -> `--budget 5` -> `--resume`) vs uninterrupted!
    // -------------------------------------------------------------------------
    let gas_study = root.join("examples/studies/gas_cavity_modal_tuning.fsim");
    let gas_db_full = dir.join("gas_full.db");
    let gas_db_split = dir.join("gas_split.db");
    let gas_full = run_cli(&[
        "frankensim",
        "--json",
        "study",
        gas_study.to_str().unwrap(),
        gas_db_full.to_str().unwrap(),
    ]);
    assert_eq!(gas_full.exit_code, exit::SUCCESS, "{}", gas_full.stderr);
    let gas_full_rec = J::parse(&gas_full.stdout)
        .unwrap()
        .get("receipt")
        .unwrap()
        .clone();

    let gas_s1 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        gas_study.to_str().unwrap(),
        gas_db_split.to_str().unwrap(),
        "--budget",
        "5",
    ]);
    assert_eq!(gas_s1.exit_code, exit::SUCCESS, "{}", gas_s1.stderr);
    let gas_s1_env = J::parse(&gas_s1.stdout).unwrap();
    assert_eq!(gas_s1_env.str_field("study_status"), Some("paused"));
    let gas_r1 = gas_s1_env.str_field("run").unwrap().to_owned();

    let gas_s2 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &gas_r1,
        gas_db_split.to_str().unwrap(),
        "--budget",
        "5",
    ]);
    assert_eq!(gas_s2.exit_code, exit::SUCCESS, "{}", gas_s2.stderr);
    let gas_s2_env = J::parse(&gas_s2.stdout).unwrap();
    assert_eq!(gas_s2_env.str_field("study_status"), Some("paused"));
    let gas_r2 = gas_s2_env.str_field("run").unwrap().to_owned();

    let gas_s3 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &gas_r2,
        gas_db_split.to_str().unwrap(),
    ]);
    assert_eq!(gas_s3.exit_code, exit::SUCCESS, "{}", gas_s3.stderr);
    let gas_s3_rec = J::parse(&gas_s3.stdout)
        .unwrap()
        .get("receipt")
        .unwrap()
        .clone();

    assert_eq!(gas_s3_rec.str_field("status"), gas_full_rec.str_field("status"));
    assert_eq!(
        gas_s3_rec.str_field("stop_reason"),
        gas_full_rec.str_field("stop_reason")
    );
    assert_eq!(
        gas_s3_rec.f64_field("evaluations_used"),
        gas_full_rec.f64_field("evaluations_used")
    );
    assert_eq!(
        gas_s3_rec.str_field("trace_hash"),
        gas_full_rec.str_field("trace_hash"),
        "DFO split trace_hash must match uninterrupted bit-for-bit"
    );
    assert_eq!(gas_s3_rec.get("best_design"), gas_full_rec.get("best_design"));

    // -------------------------------------------------------------------------
    // 3. UQ (`anytime-pass-prob`, `lhs` mid-replicate, `qmc` mid-replicate) +
    //    atomic `tangent` refusal on `--resume`!
    // -------------------------------------------------------------------------
    let uq_study = root.join("examples/studies/srm1453_slab_uq.fsim");
    let uq_db_full = dir.join("uq_any_full.db");
    let uq_db_split = dir.join("uq_any_split.db");
    let uq_full = run_cli(&[
        "frankensim",
        "--json",
        "study",
        uq_study.to_str().unwrap(),
        uq_db_full.to_str().unwrap(),
    ]);
    assert_eq!(uq_full.exit_code, exit::SUCCESS, "{}", uq_full.stderr);
    let uq_full_rec = J::parse(&uq_full.stdout)
        .unwrap()
        .get("receipt")
        .unwrap()
        .clone();

    let uq_p1 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        uq_study.to_str().unwrap(),
        uq_db_split.to_str().unwrap(),
        "--budget",
        "10",
    ]);
    assert_eq!(uq_p1.exit_code, exit::SUCCESS, "{}", uq_p1.stderr);
    let uq_p1_env = J::parse(&uq_p1.stdout).unwrap();
    assert_eq!(uq_p1_env.str_field("study_status"), Some("paused"));
    let uq_r1 = uq_p1_env.str_field("run").unwrap().to_owned();
    let uq_p2 = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &uq_r1,
        uq_db_split.to_str().unwrap(),
    ]);
    assert_eq!(uq_p2.exit_code, exit::SUCCESS, "{}", uq_p2.stderr);
    let uq_p2_env = J::parse(&uq_p2.stdout).unwrap();
    let uq_p2_rec = uq_p2_env.get("receipt").unwrap();
    let uq_r2 = uq_p2_env.str_field("run").unwrap().to_owned();
    assert_eq!(
        uq_p2_rec.str_field("stop_reason"),
        uq_full_rec.str_field("stop_reason")
    );
    assert_eq!(
        uq_p2_rec.f64_field("samples_completed"),
        uq_full_rec.f64_field("samples_completed")
    );
    assert_eq!(
        uq_p2_rec.f64_field("evaluations_used"),
        uq_full_rec.f64_field("evaluations_used")
    );
    assert_eq!(
        uq_p2_rec.str_field("trace_hash"),
        uq_full_rec.str_field("trace_hash")
    );
    assert_eq!(uq_p2_rec.get("anytime_cs"), uq_full_rec.get("anytime_cs"));

    // Idempotent `--resume` on completed UQ run returns identical run pointer with zero extra draws.
    let uq_idem = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &uq_r2,
        uq_db_split.to_str().unwrap(),
    ]);
    assert_eq!(uq_idem.exit_code, exit::SUCCESS, "{}", uq_idem.stderr);
    assert_eq!(
        J::parse(&uq_idem.stdout).unwrap().str_field("run"),
        Some(uq_r2.as_str())
    );

    // Real LHS & QMC mid-replicate split vs uninterrupted (replicates=2, spr=4, split 3+3+2).
    let slab_uq_base = std::fs::read_to_string(&uq_study)
        .unwrap()
        .replace(
            "../assemblies/srm1453_slab.fsim",
            root.join("examples/assemblies/srm1453_slab.fsim")
                .to_str()
                .unwrap(),
        )
        .replace(
            "../assemblies/packs/eps-nist-srm1453-2013.fsmcdpk",
            root.join("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk")
                .to_str()
                .unwrap(),
        );
    let mut lhs_p1_run_for_tamper = String::new();
    let mut lhs_db_for_tamper = std::path::PathBuf::new();
    for (method, expected_stop) in [("lhs", "lhs-complete"), ("qmc", "qmc-complete")] {
        let m_src = slab_uq_base
            .replace("srm1453_slab_uq", &format!("srm1453_slab_{method}_resume"))
            .replace(":method anytime-pass-prob", &format!(":method {method}"))
            .replace(":samples 128", ":samples 8\n    :replicates 2");
        let sp = dir.join(format!("slab_{method}.fsim"));
        let db_full = dir.join(format!("slab_{method}_full.db"));
        let db_split = dir.join(format!("slab_{method}_split.db"));
        std::fs::write(&sp, &m_src).unwrap();

        let full = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db_full.to_str().unwrap(),
        ]);
        assert_eq!(full.exit_code, exit::SUCCESS, "{}", full.stderr);
        let full_rec = J::parse(&full.stdout)
            .unwrap()
            .get("receipt")
            .unwrap()
            .clone();
        assert_eq!(full_rec.str_field("stop_reason"), Some(expected_stop));

        let s1 = run_cli(&[
            "frankensim",
            "--json",
            "study",
            sp.to_str().unwrap(),
            db_split.to_str().unwrap(),
            "--budget",
            "3",
        ]);
        assert_eq!(s1.exit_code, exit::SUCCESS, "{}", s1.stderr);
        let s1_env = J::parse(&s1.stdout).unwrap();
        assert_eq!(s1_env.str_field("study_status"), Some("paused"));
        let r1 = s1_env.str_field("run").unwrap().to_owned();
        if method == "lhs" {
            lhs_p1_run_for_tamper.clone_from(&r1);
            lhs_db_for_tamper.clone_from(&db_split);
        }

        let s2 = run_cli(&[
            "frankensim",
            "--json",
            "study",
            "--resume",
            &r1,
            db_split.to_str().unwrap(),
            "--budget",
            "3",
        ]);
        assert_eq!(s2.exit_code, exit::SUCCESS, "{}", s2.stderr);
        let s2_env = J::parse(&s2.stdout).unwrap();
        assert_eq!(s2_env.str_field("study_status"), Some("paused"));
        let r2 = s2_env.str_field("run").unwrap().to_owned();

        let s3 = run_cli(&[
            "frankensim",
            "--json",
            "study",
            "--resume",
            &r2,
            db_split.to_str().unwrap(),
        ]);
        assert_eq!(s3.exit_code, exit::SUCCESS, "{}", s3.stderr);
        let s3_rec = J::parse(&s3.stdout)
            .unwrap()
            .get("receipt")
            .unwrap()
            .clone();
        assert_eq!(s3_rec.str_field("stop_reason"), Some(expected_stop));
        assert_eq!(
            s3_rec.f64_field("samples_completed"),
            full_rec.f64_field("samples_completed")
        );
        assert_eq!(
            s3_rec.f64_field("evaluations_used"),
            full_rec.f64_field("evaluations_used")
        );
        assert_eq!(s3_rec.str_field("trace_hash"), full_rec.str_field("trace_hash"));
        assert_eq!(s3_rec.f64_field("mean"), full_rec.f64_field("mean"));
        assert_eq!(
            s3_rec.f64_field("standard_error"),
            full_rec.f64_field("standard_error")
        );
        assert_eq!(
            s3_rec.f64_field("compliance_prob"),
            full_rec.f64_field("compliance_prob")
        );
    }

    // Atomic `tangent` UQ refuses `--resume` with `cli-assembly-study-resume-unsupported`
    // while `report` and `package` remain readable!
    let tan_src = slab_uq_base
        .replace("srm1453_slab_uq", "srm1453_slab_tangent_atomic")
        .replace(
            "(capability (allow \"fs-system\") (allow \"fs-uq\"))",
            "(capability (allow \"fs-system\") (allow \"fs-uq\") (allow \"fs-adjoint\"))",
        )
        .replace(":method anytime-pass-prob", ":method tangent")
        .replace(":propagate-cards true", ":propagate-cards false");
    let tan_sp = dir.join("slab_tan.fsim");
    let tan_db = dir.join("slab_tan.db");
    std::fs::write(&tan_sp, &tan_src).unwrap();
    let tan_run = run_cli(&[
        "frankensim",
        "--json",
        "study",
        tan_sp.to_str().unwrap(),
        tan_db.to_str().unwrap(),
    ]);
    assert_eq!(tan_run.exit_code, exit::SUCCESS, "{}", tan_run.stderr);
    let tan_id = J::parse(&tan_run.stdout)
        .unwrap()
        .str_field("run")
        .unwrap()
        .to_owned();
    let tan_res = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &tan_id,
        tan_db.to_str().unwrap(),
    ]);
    assert_eq!(tan_res.exit_code, exit::REFUSED);
    assert!(
        tan_res
            .stderr
            .contains("cli-assembly-study-resume-unsupported"),
        "{}",
        tan_res.stderr
    );
    let tan_rep = run_cli(&[
        "frankensim",
        "--json",
        "report",
        &tan_id,
        tan_db.to_str().unwrap(),
    ]);
    assert_eq!(tan_rep.exit_code, exit::SUCCESS, "{}", tan_rep.stderr);

    // -------------------------------------------------------------------------
    // 4. Legacy version refusals (v1 design checkpoint + pre-checkpoint UQ) while
    //    existing `report` & `package` outcomes remain readable!
    // -------------------------------------------------------------------------
    let fo_p1_hash = ContentHash::from_hex(fo_p1_run.strip_prefix("study-").unwrap()).unwrap();
    let fo_ledger = Ledger::open(fo_db_split.to_str().unwrap()).unwrap();
    let fo_p1_rec_raw = String::from_utf8(
        fo_ledger
            .get_artifact_bounded(&fo_p1_hash, 16 * 1024 * 1024)
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    let fo_p1_ckpt_hash = ContentHash::from_hex(fo_p1_rec.str_field("checkpoint").unwrap()).unwrap();
    let fo_p1_ckpt_raw = String::from_utf8(
        fo_ledger
            .get_artifact_bounded(&fo_p1_ckpt_hash, 16 * 1024 * 1024)
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    let fo_sid = fo_p1_rec.str_field("study_id").unwrap().to_owned();
    drop(fo_ledger);

    // 4a. Legacy design checkpoint schema v1 -> `--resume` version-refused, `report` & `package` pass!
    let legacy_ckpt_v1 = fo_p1_ckpt_raw.replace(
        "\"assembly-study-checkpoint-v2\"",
        "\"assembly-study-checkpoint-v1\"",
    );
    let legacy_ckpt_hash = fs_blake3::hash_bytes(legacy_ckpt_v1.as_bytes()).to_hex();
    let legacy_design_rec =
        fo_p1_rec_raw.replace(fo_p1_rec.str_field("checkpoint").unwrap(), &legacy_ckpt_hash);
    let legacy_design_run = seal_synthetic_receipt(
        &fo_db_split,
        &fo_sid,
        &[("study-checkpoint", legacy_ckpt_v1.as_bytes())],
        &legacy_design_rec,
    );
    let leg_d_res = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &legacy_design_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(leg_d_res.exit_code, exit::REFUSED);
    assert!(
        leg_d_res.stderr.contains("cli-assembly-study-resume-version"),
        "{}",
        leg_d_res.stderr
    );
    assert_eq!(
        run_cli(&[
            "frankensim",
            "--json",
            "report",
            &legacy_design_run,
            fo_db_split.to_str().unwrap(),
        ])
        .exit_code,
        exit::SUCCESS
    );
    assert_eq!(
        run_cli(&[
            "frankensim",
            "--json",
            "package",
            &legacy_design_run,
            fo_db_split.to_str().unwrap(),
        ])
        .exit_code,
        exit::SUCCESS
    );

    // 4b. Legacy UQ receipt lacking `"uq_checkpoint"` -> `--resume` version-refused, `report` & `package` pass!
    let lhs_p1_hash =
        ContentHash::from_hex(lhs_p1_run_for_tamper.strip_prefix("study-").unwrap()).unwrap();
    let lhs_ledger = Ledger::open(lhs_db_for_tamper.to_str().unwrap()).unwrap();
    let lhs_p1_rec_raw = String::from_utf8(
        lhs_ledger
            .get_artifact_bounded(&lhs_p1_hash, 16 * 1024 * 1024)
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    let lhs_p1_rec_val = J::parse(&lhs_p1_rec_raw).unwrap();
    let lhs_sid = lhs_p1_rec_val.str_field("study_id").unwrap().to_owned();
    let lhs_ckpt_hash_str = lhs_p1_rec_val
        .str_field("uq_checkpoint")
        .unwrap()
        .to_owned();
    let lhs_ckpt_raw = String::from_utf8(
        lhs_ledger
            .get_artifact_bounded(&ContentHash::from_hex(&lhs_ckpt_hash_str).unwrap(), 16 * 1024 * 1024)
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    drop(lhs_ledger);

    let uq_ckpt_needle = format!(",\"uq_checkpoint\":\"{lhs_ckpt_hash_str}\"");
    assert!(lhs_p1_rec_raw.contains(&uq_ckpt_needle));
    let legacy_uq_rec = lhs_p1_rec_raw.replace(&uq_ckpt_needle, "");
    let legacy_uq_run = seal_synthetic_receipt(&lhs_db_for_tamper, &lhs_sid, &[], &legacy_uq_rec);
    let leg_u_res = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &legacy_uq_run,
        lhs_db_for_tamper.to_str().unwrap(),
    ]);
    assert_eq!(leg_u_res.exit_code, exit::REFUSED);
    assert!(
        leg_u_res.stderr.contains("cli-assembly-study-resume-version"),
        "{}",
        leg_u_res.stderr
    );
    assert_eq!(
        run_cli(&[
            "frankensim",
            "--json",
            "report",
            &legacy_uq_run,
            lhs_db_for_tamper.to_str().unwrap(),
        ])
        .exit_code,
        exit::SUCCESS
    );
    assert_eq!(
        run_cli(&[
            "frankensim",
            "--json",
            "package",
            &legacy_uq_run,
            lhs_db_for_tamper.to_str().unwrap(),
        ])
        .exit_code,
        exit::SUCCESS
    );

    // -------------------------------------------------------------------------
    // 5. Real tamper drills: tampered source, tampered card pack, tampered
    //    dimension, tampered cursor, and corrupted native LHS checkpoint bytes!
    // -------------------------------------------------------------------------
    // 5a. Tampered study source -> `cli-assembly-study-resume-identity`
    let bad_src = fo_src.replace(":target 0.009m", ":target 0.011m");
    let bad_src_hash = fs_blake3::hash_bytes(bad_src.as_bytes()).to_hex();
    let bad_src_rec =
        fo_p1_rec_raw.replace(fo_p1_rec.str_field("source").unwrap(), &bad_src_hash);
    let bad_src_run = seal_synthetic_receipt(
        &fo_db_split,
        &fo_sid,
        &[("study-source", bad_src.as_bytes())],
        &bad_src_rec,
    );
    let r_src = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_src_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(r_src.exit_code, exit::REFUSED);
    assert!(
        r_src.stderr.contains("cli-assembly-study-resume-identity"),
        "{}",
        r_src.stderr
    );

    // 5b. Tampered material card pack:
    //     (i) Corrupted pack bytes fail pack decode cleanly;
    //     (ii) Substituting/adding a valid different card pack changes `admitted.study_id`
    //          and refuses with `cli-assembly-study-resume-identity`!
    let orig_pack_hex = fo_p1_rec
        .get("card_packs")
        .unwrap()
        .as_array()
        .unwrap()[0]
        .as_str()
        .unwrap()
        .to_owned();
    let orig_pack_bytes = std::fs::read(root.join(
        "examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk",
    ))
    .unwrap();
    let mut corrupt_pack_bytes = orig_pack_bytes;
    corrupt_pack_bytes.extend_from_slice(b"\n");
    let corrupt_pack_hash = fs_blake3::hash_bytes(&corrupt_pack_bytes).to_hex();
    let corrupt_pack_rec = fo_p1_rec_raw.replace(&orig_pack_hex, &corrupt_pack_hash);
    let corrupt_pack_run = seal_synthetic_receipt(
        &fo_db_split,
        &fo_sid,
        &[("study-card-pack", &corrupt_pack_bytes)],
        &corrupt_pack_rec,
    );
    let r_pack_corrupt = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &corrupt_pack_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(r_pack_corrupt.exit_code, exit::REFUSED);

    let extra_valid_pack = std::fs::read(root.join(
        "examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk",
    ))
    .unwrap();
    let extra_pack_hash = fs_blake3::hash_bytes(&extra_valid_pack).to_hex();
    let altered_packs_rec = fo_p1_rec_raw.replace(
        &format!("\"card_packs\":[\"{orig_pack_hex}\"]"),
        &format!("\"card_packs\":[\"{orig_pack_hex}\",\"{extra_pack_hash}\"]"),
    );
    assert_ne!(altered_packs_rec, fo_p1_rec_raw);
    let bad_pack_run = seal_synthetic_receipt(
        &fo_db_split,
        &fo_sid,
        &[("study-card-pack", &extra_valid_pack)],
        &altered_packs_rec,
    );
    let r_pack = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_pack_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(r_pack.exit_code, exit::REFUSED);
    assert!(
        r_pack.stderr.contains("cli-assembly-study-resume-identity"),
        "{}",
        r_pack.stderr
    );

    // 5c. Tampered continuous dimension (`x_cur` length 1 -> 2) -> refused
    let bad_dim_ckpt = fo_p1_ckpt_raw.replacen("\"x_cur\":[", "\"x_cur\":[1.0,", 1);
    let bad_dim_hash = fs_blake3::hash_bytes(bad_dim_ckpt.as_bytes()).to_hex();
    let bad_dim_rec =
        fo_p1_rec_raw.replace(fo_p1_rec.str_field("checkpoint").unwrap(), &bad_dim_hash);
    let bad_dim_run = seal_synthetic_receipt(
        &fo_db_split,
        &fo_sid,
        &[("study-checkpoint", bad_dim_ckpt.as_bytes())],
        &bad_dim_rec,
    );
    let r_dim = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_dim_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(r_dim.exit_code, exit::REFUSED);
    assert!(
        r_dim.stderr.contains("cli-assembly-study-resume"),
        "{}",
        r_dim.stderr
    );

    // 5d. Tampered cursor (`completed_iters` bumped) -> refused
    let bad_cur_ckpt =
        fo_p1_ckpt_raw.replacen("\"completed_iters\":2", "\"completed_iters\":9", 1);
    let bad_cur_hash = fs_blake3::hash_bytes(bad_cur_ckpt.as_bytes()).to_hex();
    let bad_cur_rec =
        fo_p1_rec_raw.replace(fo_p1_rec.str_field("checkpoint").unwrap(), &bad_cur_hash);
    let bad_cur_run = seal_synthetic_receipt(
        &fo_db_split,
        &fo_sid,
        &[("study-checkpoint", bad_cur_ckpt.as_bytes())],
        &bad_cur_rec,
    );
    let r_cur = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_cur_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(r_cur.exit_code, exit::REFUSED);
    assert!(
        r_cur.stderr.contains("cli-assembly-study-resume"),
        "{}",
        r_cur.stderr
    );

    // 5e. Tampered LHS native checkpoint byte -> `cli-assembly-study-resume-corrupt`
    let orig_native_hex = J::parse(&lhs_ckpt_raw)
        .unwrap()
        .str_field("native_uq_hex")
        .unwrap()
        .to_owned();
    let mut flipped_hex = orig_native_hex.clone().into_bytes();
    flipped_hex[20] = if flipped_hex[20] == b'0' { b'1' } else { b'0' };
    let bad_native_hex = String::from_utf8(flipped_hex).unwrap();
    let bad_uq_ckpt = lhs_ckpt_raw.replace(&orig_native_hex, &bad_native_hex);
    let bad_uq_ckpt_hash = fs_blake3::hash_bytes(bad_uq_ckpt.as_bytes()).to_hex();
    let bad_uq_rec = lhs_p1_rec_raw.replace(&lhs_ckpt_hash_str, &bad_uq_ckpt_hash);
    let bad_uq_run = seal_synthetic_receipt(
        &lhs_db_for_tamper,
        &lhs_sid,
        &[("study-uq-checkpoint", bad_uq_ckpt.as_bytes())],
        &bad_uq_rec,
    );
    let r_uq_bad = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_uq_run,
        lhs_db_for_tamper.to_str().unwrap(),
    ]);
    assert_eq!(r_uq_bad.exit_code, exit::REFUSED);
    assert!(
        r_uq_bad
            .stderr
            .contains("cli-assembly-study-resume-corrupt"),
        "{}",
        r_uq_bad.stderr
    );

    // 5f. Tampered design receipt status (`"paused"` -> `"completed"` while keeping
    //     non-terminal stop_reason) must refuse with `cli-assembly-study-resume-corrupt`!
    let bad_status_rec =
        fo_p1_rec_raw.replacen("\"status\":\"paused\"", "\"status\":\"completed\"", 1);
    assert_ne!(bad_status_rec, fo_p1_rec_raw);
    let bad_status_run = seal_synthetic_receipt(&fo_db_split, &fo_sid, &[], &bad_status_rec);
    let r_status = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_status_run,
        fo_db_split.to_str().unwrap(),
    ]);
    assert_eq!(r_status.exit_code, exit::REFUSED);
    assert!(
        r_status
            .stderr
            .contains("cli-assembly-study-resume-corrupt"),
        "{}",
        r_status.stderr
    );

    // 5g. Tampered UQ receipt status (`"paused"` -> `"budget-exhausted"` while keeping
    //     pause stop_reason) must refuse with `cli-assembly-study-resume-corrupt`!
    let bad_uq_status_rec = lhs_p1_rec_raw.replacen(
        "\"status\":\"paused\"",
        "\"status\":\"budget-exhausted\"",
        1,
    );
    assert_ne!(bad_uq_status_rec, lhs_p1_rec_raw);
    let bad_uq_status_run =
        seal_synthetic_receipt(&lhs_db_for_tamper, &lhs_sid, &[], &bad_uq_status_rec);
    let r_uq_status = run_cli(&[
        "frankensim",
        "--json",
        "study",
        "--resume",
        &bad_uq_status_run,
        lhs_db_for_tamper.to_str().unwrap(),
    ]);
    assert_eq!(r_uq_status.exit_code, exit::REFUSED);
    assert!(
        r_uq_status
            .stderr
            .contains("cli-assembly-study-resume-corrupt"),
        "{}",
        r_uq_status.stderr
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn all_six_tracked_studies_plus_discrete_and_forced_stop_match_unbroken_vs_split() {
    use fs_ledger::{Ledger, MAIN_BRANCH};
    use json_read::JsonValue as J;

    let root = repo_root();
    let dir = scratch_dir("six-studies-equal-work-17-10");

    // Verify pinned binary identity via `--version --json`.
    let ver = run_bin(&["--version", "--json"]);
    assert_eq!(ver.exit_code, exit::SUCCESS, "{}", ver.stderr);
    let ver_v = J::parse(&ver.stdout).unwrap();
    assert_eq!(ver_v.str_field("schema"), Some("frankensim.cli.version.v1"));
    assert!(ver_v.str_field("build_hash").is_some_and(|h| h.len() == 64));

    // Shared equal-work comparison helper: runs unbroken (`--budget` omitted) vs
    // split (`hop_budgets` followed by `--resume` to completion/stop) through the
    // real `frankensim` binary and asserts exact parity on canonical accepted state,
    // probe values, counters, authority, and stop reason while separately verifying
    // expected operation-lineage differences (`predecessor`, op count, receipt hash).
    let compare_unbroken_vs_split = |label: &str,
                                     study_path: &std::path::Path,
                                     hop_budgets: &[&str],
                                     expected_exit: u8,
                                     mutate_disk_after_first_hop: bool|
     -> (String, std::path::PathBuf) {
        let db_full = dir.join(format!("{label}_unbroken.db"));
        let db_split = dir.join(format!("{label}_split.db"));

        let full_out = run_bin(&[
            "--json",
            "study",
            study_path.to_str().unwrap(),
            db_full.to_str().unwrap(),
        ]);
        assert_eq!(
            full_out.exit_code, expected_exit,
            "{label} unbroken unexpected exit {}: {}",
            full_out.exit_code, full_out.stderr
        );
        let full_env = J::parse(&full_out.stdout).unwrap();
        let full_rec = full_env.get("receipt").unwrap();
        let full_run = full_env.str_field("run").unwrap().to_owned();

        // Hop 1 with partial `--budget`.
        let p1 = run_bin(&[
            "--json",
            "study",
            study_path.to_str().unwrap(),
            db_split.to_str().unwrap(),
            "--budget",
            hop_budgets[0],
        ]);
        assert_eq!(p1.exit_code, exit::SUCCESS, "{label} hop 1 failed: {}", p1.stderr);
        let p1_env = J::parse(&p1.stdout).unwrap();
        assert_eq!(
            p1_env.str_field("study_status"),
            Some("paused"),
            "{label} hop 1 did not pause: {}",
            p1.stdout
        );
        let mut prev_run = p1_env.str_field("run").unwrap().to_owned();

        // Optional source-free + altered-on-disk-file drill: overwrite/rename the on-disk
        // copy after hop 1 to prove `--resume` reconstructs strictly from ledger artifacts!
        let mut moved_backup: Option<std::path::PathBuf> = None;
        if mutate_disk_after_first_hop {
            let backup = dir.join(format!("{label}_moved_away.fsim"));
            std::fs::rename(study_path, &backup).unwrap();
            std::fs::write(study_path, "(assembly-study \"tampered_on_disk\" (broken))\n").unwrap();
            moved_backup = Some(backup);
        }

        // Intermediate partial hops (if any).
        for (idx, &b) in hop_budgets.iter().skip(1).enumerate() {
            let step = run_bin(&[
                "--json",
                "study",
                "--resume",
                &prev_run,
                db_split.to_str().unwrap(),
                "--budget",
                b,
            ]);
            assert_eq!(
                step.exit_code,
                exit::SUCCESS,
                "{label} hop {} failed: {}",
                idx + 2,
                step.stderr
            );
            let step_env = J::parse(&step.stdout).unwrap();
            assert_eq!(
                step_env.str_field("study_status"),
                Some("paused"),
                "{label} hop {} did not pause: {}",
                idx + 2,
                step.stdout
            );
            prev_run = step_env.str_field("run").unwrap().to_owned();
        }

        // Final hop (`--resume` with remaining lifetime budget).
        let final_out = run_bin(&[
            "--json",
            "study",
            "--resume",
            &prev_run,
            db_split.to_str().unwrap(),
        ]);
        if let Some(backup) = moved_backup {
            std::fs::rename(&backup, study_path).unwrap();
        }
        assert_eq!(
            final_out.exit_code, expected_exit,
            "{label} final resume unexpected exit {}: {}",
            final_out.exit_code, final_out.stderr
        );
        let split_env = J::parse(&final_out.stdout).unwrap();
        let split_rec = split_env.get("receipt").unwrap();
        let split_run = split_env.str_field("run").unwrap().to_owned();

        // 1. Canonical status, stop reason, authority, and study identity must match!
        assert_eq!(split_env.str_field("authority"), Some("Estimated"), "{label}");
        assert_eq!(full_env.str_field("authority"), Some("Estimated"), "{label}");
        assert_eq!(
            split_rec.str_field("authority"),
            full_rec.str_field("authority"),
            "{label} authority mismatch"
        );
        assert_eq!(
            split_rec.str_field("study_id"),
            full_rec.str_field("study_id"),
            "{label} study_id mismatch"
        );
        assert_eq!(
            split_rec.str_field("status"),
            full_rec.str_field("status"),
            "{label} status mismatch"
        );
        assert_eq!(
            split_rec.str_field("stop_reason"),
            full_rec.str_field("stop_reason"),
            "{label} stop_reason mismatch"
        );

        // 2. Exact counter parity at equal cumulative work!
        assert_eq!(
            split_rec.f64_field("evaluations_used"),
            full_rec.f64_field("evaluations_used"),
            "{label} evaluations_used mismatch (split={:?} full={:?})",
            split_rec.f64_field("evaluations_used"),
            full_rec.f64_field("evaluations_used")
        );
        assert_eq!(
            split_rec.f64_field("evaluations_remaining"),
            full_rec.f64_field("evaluations_remaining"),
            "{label} evaluations_remaining mismatch"
        );
        assert_eq!(
            split_rec.get("budget_summary"),
            full_rec.get("budget_summary"),
            "{label} budget_summary mismatch"
        );

        // 3. Canonical accepted state, probe values, and trace_hash must match bit-for-bit!
        assert_eq!(
            split_rec.str_field("trace_hash"),
            full_rec.str_field("trace_hash"),
            "{label} trace_hash mismatch"
        );
        if full_rec.str_field("kind") == Some("design") {
            assert_eq!(
                split_rec.str_field("solver_used"),
                full_rec.str_field("solver_used"),
                "{label} solver_used mismatch"
            );
            assert_eq!(
                split_rec.f64_field("iterations_completed"),
                full_rec.f64_field("iterations_completed"),
                "{label} iterations_completed mismatch"
            );
            assert_eq!(
                split_rec.get("best_design"),
                full_rec.get("best_design"),
                "{label} best_design mismatch"
            );
            assert_eq!(
                split_rec.get("incumbent_kkt"),
                full_rec.get("incumbent_kkt"),
                "{label} incumbent_kkt mismatch"
            );
            assert_eq!(
                split_rec.str_field("optimum_verdicts"),
                full_rec.str_field("optimum_verdicts"),
                "{label} optimum_verdicts mismatch"
            );
        } else {
            assert_eq!(
                split_rec.str_field("method"),
                full_rec.str_field("method"),
                "{label} UQ method mismatch"
            );
            assert_eq!(
                split_rec.f64_field("samples_completed"),
                full_rec.f64_field("samples_completed"),
                "{label} samples_completed mismatch"
            );
            assert_eq!(split_rec.get("mean"), full_rec.get("mean"), "{label} mean mismatch");
            assert_eq!(
                split_rec.get("variance"),
                full_rec.get("variance"),
                "{label} variance mismatch"
            );
            assert_eq!(
                split_rec.get("std_dev"),
                full_rec.get("std_dev"),
                "{label} std_dev mismatch"
            );
            assert_eq!(
                split_rec.get("standard_error"),
                full_rec.get("standard_error"),
                "{label} standard_error mismatch"
            );
            assert_eq!(
                split_rec.get("compliance_prob"),
                full_rec.get("compliance_prob"),
                "{label} compliance_prob mismatch"
            );
            assert_eq!(
                split_rec.get("anytime_cs"),
                full_rec.get("anytime_cs"),
                "{label} anytime_cs mismatch"
            );
        }

        // 4. Expected operation-lineage differences explicitly checked & separated:
        //    unbroken has 1 op (`predecessor: null`), split has `hop_budgets.len() + 1` ops
        //    (`predecessor: Some(prev_hash)`), so their receipt hashes differ solely by lineage!
        assert_eq!(full_rec.get("predecessor"), Some(&J::Null), "{label} unbroken predecessor");
        assert_eq!(
            split_rec.str_field("predecessor"),
            Some(prev_run.strip_prefix("study-").unwrap()),
            "{label} split predecessor must link prior hop"
        );
        assert_ne!(
            split_run, full_run,
            "{label} split receipt hash should differ from unbroken solely due to predecessor lineage"
        );
        let ops_full = Ledger::open(db_full.to_str().unwrap())
            .unwrap()
            .visible_op_ids(MAIN_BRANCH, None)
            .unwrap()
            .len();
        let ops_split = Ledger::open(db_split.to_str().unwrap())
            .unwrap()
            .visible_op_ids(MAIN_BRANCH, None)
            .unwrap()
            .len();
        assert_eq!(ops_full, 1, "{label} unbroken ledger must have exactly 1 op");
        assert_eq!(
            ops_split,
            hop_budgets.len() + 1,
            "{label} split ledger op count mismatch"
        );

        (split_run, db_split)
    };

    // --- All 6 tracked `examples/studies/*.fsim` studies ---
    // 1. Constrained transient adjoint (`forced_oscillator_adjoint.fsim`) — plus source-free/disk-altered drill
    let fo_copy = dir.join("forced_oscillator_adjoint_copy.fsim");
    let fo_raw = std::fs::read_to_string(root.join("examples/studies/forced_oscillator_adjoint.fsim"))
        .unwrap()
        .replace(
            "../assemblies/",
            &format!("{}/", root.join("examples/assemblies").to_str().unwrap()),
        );
    std::fs::write(&fo_copy, &fo_raw).unwrap();
    compare_unbroken_vs_split("01_fo_adjoint", &fo_copy, &["2"], exit::SUCCESS, true);

    // 2. Stationary adjoint (`srm1453_slab_adjoint.fsim`)
    compare_unbroken_vs_split(
        "02_srm1453_adjoint",
        &root.join("examples/studies/srm1453_slab_adjoint.fsim"),
        &["2"],
        exit::SUCCESS,
        false,
    );

    // 3. Modal DFO (`gas_cavity_modal_tuning.fsim`)
    compare_unbroken_vs_split(
        "03_gas_cavity_dfo",
        &root.join("examples/studies/gas_cavity_modal_tuning.fsim"),
        &["6", "6"],
        exit::SUCCESS,
        false,
    );

    // 4. Transient beat-frequency auto -> DFO fallback (`hairspring_rate_study.fsim`)
    compare_unbroken_vs_split(
        "04_hairspring_dfo",
        &root.join("examples/studies/hairspring_rate_study.fsim"),
        &["8"],
        exit::SUCCESS,
        false,
    );

    // 5. Transient CHT DFO (`heatsink_fin_spacing_study.fsim`, converges in 6 evals -> 2+2+2 split)
    compare_unbroken_vs_split(
        "05_heatsink_cht_dfo",
        &root.join("examples/studies/heatsink_fin_spacing_study.fsim"),
        &["2", "2"],
        exit::SUCCESS,
        false,
    );

    // 6. Stationary UQ `anytime-pass-prob` + card propagation (`srm1453_slab_uq.fsim`)
    compare_unbroken_vs_split(
        "06_srm1453_uq_anytime",
        &root.join("examples/studies/srm1453_slab_uq.fsim"),
        &["40", "40"],
        exit::SUCCESS,
        false,
    );

    // --- 7. Discrete-only card-swap study (source-free + disk-altered drill) ---
    let disc_path = dir.join("07_discrete_card_swap.fsim");
    let disc_src = format!(
        r#"(assembly-study "discrete_card_swap_equal_work"
  (units si)
  (seed 0x171007)
  (versions (schema 1))
  (budget (wall-time 60s) (memory 256MiB) (max-evals 4))
  (capability (allow "fs-system") (allow "fs-dfo"))
  (model
    :assembly "{}"
    :materials ("{}")
    :interfaces ()
    :analysis transient)
  (kind design)
  (variables
    (var "mat" :target (card "mass")
      :options ("{}" "{}")
      :initial 0))
  (objective :probe "mass_pos" :stat final :sense maximize)
  (optimizer :method auto :max-iters 4)
)"#,
        root.join("examples/assemblies/forced_oscillator.fsim").to_str().unwrap(),
        root.join("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
            .to_str()
            .unwrap(),
        root.join("examples/assemblies/packs/steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk")
            .to_str()
            .unwrap(),
        root.join("examples/assemblies/packs/aluminum-pure-thermal-nbs-c447.fsmcdpk")
            .to_str()
            .unwrap(),
    );
    std::fs::write(&disc_path, disc_src).unwrap();
    compare_unbroken_vs_split("07_discrete_sweep", &disc_path, &["1"], exit::SUCCESS, true);

    // --- 8. Forced-stop UQ study (`max-evals 12` < `samples 128` -> `budget-exhausted` / `exit::BUDGET`) ---
    let forced_path = dir.join("08_forced_stop_uq.fsim");
    let forced_src = std::fs::read_to_string(root.join("examples/studies/srm1453_slab_uq.fsim"))
        .unwrap()
        .replace(
            "../assemblies/",
            &format!("{}/", root.join("examples/assemblies").to_str().unwrap()),
        )
        .replace("srm1453_slab_uq", "srm1453_slab_uq_forced_stop")
        .replace("(max-evals 128)", "(max-evals 12)");
    std::fs::write(&forced_path, forced_src).unwrap();
    let (forced_run, forced_db) =
        compare_unbroken_vs_split("08_forced_stop_uq", &forced_path, &["5", "5"], exit::BUDGET, true);

    // Attempting to `--resume` a budget-exhausted forced-stop run must refuse cleanly with `exit::BUDGET`!
    let forced_again = run_bin(&[
        "--json",
        "study",
        "--resume",
        &forced_run,
        forced_db.to_str().unwrap(),
    ]);
    assert_eq!(forced_again.exit_code, exit::BUDGET, "{}", forced_again.stderr);
    assert!(
        forced_again.stderr.contains("cli-study-resume-budget"),
        "{}",
        forced_again.stderr
    );
}





