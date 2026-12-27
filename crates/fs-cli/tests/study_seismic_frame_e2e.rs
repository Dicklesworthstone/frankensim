//! Real-binary, no-mock end-to-end tests for the recorded-motion seismic frame
//! flagship study (`frankensim-rc-1109-root-3gc12.29.14`).
//!
//! Covers every test required by the bead:
//! 1. CLI result equals direct crate API result (`evaluate_seismic_frame_study`)
//!    for the same seed and recorded motions.
//! 2. A single-degree-of-freedom elastic column in `Frame2d` matches the exact
//!    published piecewise-linear `LinearResponseSpectrum` for the recorded
//!    El Centro 1940 NS ground motion.
//! 3. Halving the time step (`dt_substeps = 1` vs `dt_substeps = 2`) changes
//!    peak inter-story drift within the stated discretization error band.
//! 4. A recorded motion pack missing its `license` field is refused fail-closed.
//! 5. Full E2E on `examples/marquee/seismic-frame-recorded.fsim`: interrupt mid-run
//!    with `--budget 4`, resume to completion via `frankensim resume`, export
//!    `report` and `package`, verify `fs-checker == pass`, verify storey/motion/
//!    peak_drift/step_count/sequential_interval logging, and verify a high-scale
//!    motion triggers `frankensim-dzl4c` refusal and is openly counted rather than
//!    silently dropped.

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../src/json_read.rs"]
mod json;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use fs_cli::seismic_frame::{
    SeismicFrameStudySpec, evaluate_elastic_sdof_column_against_record,
    evaluate_seismic_frame_study, lookup_rc_catalog_section,
};
use fs_uq::seismic::LinearSdofControls;
use fs_uq::seismic::recorded_pack::{AdmittedMotionPack, DEFAULT_MAX_SAMPLES_PER_MOTION};
use json::JsonValue as J;

const EXAMPLE_STUDY: &str = include_str!("../../../examples/marquee/seismic-frame-recorded.fsim");

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fs-cli-seismic-{tag}-{}-{n}-{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn run_cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("spawn frankensim binary")
}

fn example_spec_matching_file() -> SeismicFrameStudySpec {
    SeismicFrameStudySpec {
        name: "seismic-frame-recorded-2s1b".to_owned(),
        seed: 2914,
        stories: 2,
        bays: 1,
        story_height_m: 3.2,
        bay_width_m: 6.0,
        floor_mass_kg: 80_000.0,
        damping_ratio: 0.05,
        sections_per_member: 5,
        concrete_fc_pa: 35.0e6,
        concrete_eps_cc: 0.0022,
        concrete_ec_pa: 28.0e9,
        concrete_eps_cu: 0.018,
        concrete_density_kg_m3: 2_400.0,
        steel_e_pa: 200.0e9,
        steel_fy_pa: 420.0e6,
        steel_hardening: 0.01,
        steel_density_kg_m3: 7_850.0,
        beam: lookup_rc_catalog_section("RC-500x350-6D22").unwrap(),
        column_catalog: vec![
            lookup_rc_catalog_section("RC-350x350-4D20").unwrap(),
            lookup_rc_catalog_section("RC-450x450-8D25").unwrap(),
            lookup_rc_catalog_section("RC-550x550-8D28").unwrap(),
        ],
        dt_substeps: 1,
        drift_limit: 0.02,
        target_probability: 0.35,
        alpha: 0.05,
        margin: 0.05,
        cvar_beta: 0.80,
    }
}

#[test]
fn sdof_column_matches_exact_response_spectrum_on_recorded_el_centro() {
    let pack_path = repo_path("data/seismic/el_centro_1940_bsd/pack.json");
    let pack = AdmittedMotionPack::load_from_file(&pack_path, DEFAULT_MAX_SAMPLES_PER_MOTION)
        .expect("admit El Centro pack");
    let unscaled = pack
        .motions
        .iter()
        .find(|m| (m.resolved_scale_factor - 1.0).abs() < 1e-12)
        .expect("1.0x El Centro record");

    let zeta = 0.05;
    for period_s in [0.5_f64, 1.0_f64] {
        let controls = LinearSdofControls {
            maximum_samples: unscaled.raw_record.acceleration_m_s2().len().max(10_000),
            maximum_acceleration_zeros_per_interval: 256,
            maximum_transition_evaluations: 1_000_000,
            maximum_bisections_per_extremum: 128,
            extremum_time_tolerance_s: 1.0e-11,
        };
        let spec = unscaled
            .scaled_linear_response_spectrum(&[period_s], zeta, controls)
            .expect("exact piecewise-linear response spectrum");
        let oracle_disp_m = spec.points[0].response.peak_displacement_m;
        // Subdivide dt = 0.02s -> 0.005s so Newmark trapezoidal matches exact piecewise-linear SDOF closely.
        let (frame_disp_m, _drift, _) = evaluate_elastic_sdof_column_against_record(
            3.2,
            80_000.0,
            period_s,
            zeta,
            unscaled,
            4,
        )
        .expect("SDOF Frame2d run");
        let rel_err = (frame_disp_m - oracle_disp_m).abs() / oracle_disp_m;
        println!(
            "case=sdof-el-centro T={period_s:.2}s zeta={zeta:.2} oracle_disp_m={oracle_disp_m:.6} \
             frame2d_disp_m={frame_disp_m:.6} rel_err={rel_err:.4e}"
        );
        assert!(
            rel_err < 0.02,
            "Frame2d SDOF column diverged from exact El Centro response spectrum at T={period_s}s: \
             frame={frame_disp_m:.6}, oracle={oracle_disp_m:.6}, rel_err={rel_err:.4e}"
        );
    }
}

#[test]
fn halving_timestep_changes_peak_drift_within_stated_discretization_error() {
    let pack_path = repo_path("data/seismic/el_centro_1940_bsd/pack.json");
    let mut pack = AdmittedMotionPack::load_from_file(&pack_path, DEFAULT_MAX_SAMPLES_PER_MOTION)
        .expect("admit El Centro pack");
    // Use the single 0.80x El Centro motion for fast, deterministic dt-refinement comparison.
    pack.motions.retain(|m| m.id == "el-centro-1940-ns-0p80x");
    assert_eq!(pack.motions.len(), 1);

    let mut coarse = example_spec_matching_file();
    coarse.column_catalog = vec![lookup_rc_catalog_section("RC-550x550-8D28").unwrap()];
    coarse.dt_substeps = 1;

    let mut fine = coarse.clone();
    fine.dt_substeps = 2;

    let r_coarse = evaluate_seismic_frame_study(&coarse, &pack).expect("coarse dt=0.02s");
    let r_fine = evaluate_seismic_frame_study(&fine, &pack).expect("fine dt=0.01s");

    let d_coarse = r_coarse.candidates[0].motions[0]
        .peak_drift_ratio
        .expect("coarse converged");
    let d_fine = r_fine.candidates[0].motions[0]
        .peak_drift_ratio
        .expect("fine converged");
    let rel_diff = (d_fine - d_coarse).abs() / d_fine.max(1e-9);
    println!(
        "case=dt-halving dt_coarse=0.02s drift_coarse={d_coarse:.6} \
         dt_fine=0.01s drift_fine={d_fine:.6} rel_diff={rel_diff:.4e}"
    );
    assert!(
        rel_diff < 0.08,
        "halving dt changed peak drift by {rel_diff:.4} (> 8% bound): coarse={d_coarse:.6}, fine={d_fine:.6}"
    );
}

#[test]
fn motion_pack_without_license_is_refused_by_cli() {
    let dir = scratch_dir("no-license");
    let bad_pack = dir.join("unlicensed_pack.json");
    fs::write(
        &bad_pack,
        r#"{
  "schema": "frankensim.seismic.ground-motion-pack.v1",
  "pack_id": "unlicensed",
  "source": "unknown",
  "motions": [
    {
      "id": "m0",
      "station": "S0",
      "event": "E0",
      "component": "NS",
      "units": "g",
      "format": "inline",
      "dt_s": 0.02,
      "samples": [0.0, 0.05, -0.05, 0.0],
      "scaling": { "mode": "factor", "value": 1.0 }
    }
  ]
}"#,
    )
    .unwrap();
    let study_file = dir.join("seismic_bad.fsim");
    let src = EXAMPLE_STUDY.replace(
        "../../data/seismic/el_centro_1940_bsd/pack.json",
        bad_pack.to_str().unwrap(),
    );
    fs::write(&study_file, src).unwrap();
    let ledger = dir.join("bad.db");
    let out = run_cli(&[
        "--json",
        "study",
        study_file.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_ne!(out.status.code(), Some(0), "missing license must fail");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stderr.contains("cli-study-seismic-license") || stdout.contains("license"),
        "expected license refusal diagnostic:\nstdout={stdout}\nstderr={stderr}"
    );
}

#[test]
fn end_to_end_interrupt_resume_report_package_crate_parity_and_dzl4c_refusal_counting() {
    let dir = scratch_dir("e2e");
    let example_path = repo_path("examples/marquee/seismic-frame-recorded.fsim");
    let ledger = dir.join("seismic.db");

    // 1. Interrupt mid-run with `--budget 4` (out of 3 candidates * 6 motions = 18 evals).
    let partial = run_cli(&[
        "--json",
        "study",
        example_path.to_str().unwrap(),
        ledger.to_str().unwrap(),
        "--budget",
        "4",
    ]);
    assert_ne!(
        partial.status.code(),
        Some(0),
        "budget-capped run should exit with BUDGET status:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&partial.stdout),
        String::from_utf8_lossy(&partial.stderr)
    );
    let partial_json = J::parse(std::str::from_utf8(&partial.stdout).unwrap()).unwrap();
    assert_eq!(partial_json.str_field("status"), Some("budget_exceeded"));
    assert_eq!(
        partial_json
            .path(&["receipt", "evaluations_completed"])
            .and_then(J::as_f64),
        Some(4.0)
    );
    let checkpoint_run = partial_json.str_field("run").expect("checkpoint pointer").to_owned();

    // 2. Resume to completion via `frankensim --json study --resume`.
    let resumed = run_cli(&[
        "--json",
        "study",
        "--resume",
        &checkpoint_run,
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        resumed.status.code(),
        Some(0),
        "resume failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&resumed.stdout),
        String::from_utf8_lossy(&resumed.stderr)
    );
    let resumed_json = J::parse(std::str::from_utf8(&resumed.stdout).unwrap()).unwrap();
    assert_eq!(resumed_json.str_field("status"), Some("completed"));
    let final_run = resumed_json.str_field("run").expect("completed run pointer").to_owned();
    let headline = resumed_json.str_field("headline").expect("headline");
    assert!(
        headline.contains("Probability of exceeding 2.0% drift under this motion set:"),
        "unexpected headline: {headline}"
    );
    let stderr_log = String::from_utf8_lossy(&resumed.stderr);
    assert!(
        stderr_log.contains("storey=[")
            && stderr_log.contains("motion=")
            && stderr_log.contains("peak_drift=")
            && stderr_log.contains("steps=")
            && stderr_log.contains("cs=["),
        "missing required log fields in stderr:\n{stderr_log}"
    );

    // 3. Export `report` and verify CLI matches direct crate evaluation bit-for-bit!
    let report_out = run_cli(&["--json", "report", &final_run, ledger.to_str().unwrap()]);
    assert_eq!(
        report_out.status.code(),
        Some(0),
        "report export failed: {}",
        String::from_utf8_lossy(&report_out.stderr)
    );
    let report_meta = J::parse(std::str::from_utf8(&report_out.stdout).unwrap()).unwrap();
    let report_json_path = PathBuf::from(report_meta.str_field("report_json").unwrap());
    let report_html_path = PathBuf::from(report_meta.str_field("report_html").unwrap());
    assert!(fs::read_to_string(&report_html_path).unwrap().contains("Recorded-motion seismic frame flagship"));

    let cli_report = J::parse(&fs::read_to_string(&report_json_path).unwrap()).unwrap();
    let pack = AdmittedMotionPack::load_from_file(
        &repo_path("data/seismic/el_centro_1940_bsd/pack.json"),
        DEFAULT_MAX_SAMPLES_PER_MOTION,
    )
    .unwrap();
    let crate_report =
        evaluate_seismic_frame_study(&example_spec_matching_file(), &pack).expect("crate study");

    assert_eq!(
        cli_report.str_field("headline"),
        Some(crate_report.headline.as_str()),
        "CLI headline must equal direct crate evaluation"
    );
    let cli_cands = cli_report.get("candidates").and_then(J::as_array).unwrap();
    assert_eq!(cli_cands.len(), crate_report.candidates.len());
    for (cli_c, crate_c) in cli_cands.iter().zip(&crate_report.candidates) {
        assert_eq!(cli_c.str_field("section_name"), Some(crate_c.section_name.as_str()));
        assert!((cli_c.f64_field("steel_mass_kg").unwrap() - crate_c.steel_mass_kg).abs() < 1e-6);
        assert!(
            (cli_c.f64_field("empirical_p_conservative").unwrap()
                - crate_c.sequential.empirical_p_conservative)
                .abs()
                < 1e-12
        );
        assert_eq!(
            cli_c.f64_field("refused_motions").unwrap() as u32,
            crate_c.sequential.refused
        );
    }

    // 4. Export `package` and verify `fs-checker` passes.
    let pkg_out = run_cli(&["--json", "package", &final_run, ledger.to_str().unwrap()]);
    assert_eq!(
        pkg_out.status.code(),
        Some(0),
        "package export failed: {}",
        String::from_utf8_lossy(&pkg_out.stderr)
    );
    let pkg_json = J::parse(std::str::from_utf8(&pkg_out.stdout).unwrap()).unwrap();
    assert_eq!(pkg_json.str_field("checker"), Some("pass"));

    // 5. Verify `frankensim-dzl4c` concrete-compression-domain refusal at extreme intensity
    //    is kept open and explicitly counted (never silently dropped).
    let mut extreme_pack = pack;
    extreme_pack.motions.truncate(2);
    extreme_pack.motions[1].id = "el-centro-extreme-6x".to_owned();
    extreme_pack.motions[1].resolved_scale_factor = 6.0;
    let mut strict_spec = example_spec_matching_file();
    strict_spec.concrete_eps_cu = 0.005; // tight unconfined concrete strain ceiling
    strict_spec.column_catalog = vec![lookup_rc_catalog_section("RC-350x350-4D20").unwrap()];
    let extreme_rep = evaluate_seismic_frame_study(&strict_spec, &extreme_pack).unwrap();
    let cand = &extreme_rep.candidates[0];
    assert_eq!(cand.sequential.attempted, 2);
    assert!(
        cand.sequential.refused >= 1,
        "expected extreme 6x El Centro with eps_cu=0.005 to trigger frankensim-dzl4c refusal and count it openly, got {:?}",
        cand.sequential
    );
    assert_eq!(
        cand.sequential.converged + cand.sequential.refused,
        cand.sequential.attempted
    );
}
