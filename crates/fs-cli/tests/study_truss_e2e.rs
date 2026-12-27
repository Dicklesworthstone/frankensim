//! Real-binary, no-mock end-to-end tests for certified least-weight planar truss
//! synthesis (`frankensim-rc-1109-root-3gc12.29.67`).
//!
//! Covers:
//! 1. `frankensim study examples/marquee/truss-cantilever-2d.fsim <ledger>` —
//!    verifies all three separated weights (ideal plastic, outward-verified dual
//!    floor, elastically verified circular-tube sections), logging, and summary.
//! 2. `frankensim report <run> <ledger>` and `frankensim package <run> <ledger>` —
//!    verifies JSON, HTML, SVG drawing, CSV cut list, runnable `.fsim` assembly,
//!    and `fs-checker` structural verification.
//! 3. `frankensim run <emitted.fsim> <ledger> --materials steel-a36-onlinemetals-reference.fsmcdpk` —
//!    lowers the emitted sized truss through the shared `Frame2d` part (`fs-solid::Frame2dComponent`)
//!    and verifies that every elastic stress satisfies the declared limit.
//! 4. Load-doubling linearity and multi-load monotonicity through the CLI binary.

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../src/json_read.rs"]
mod json;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use json::JsonValue as J;

const CANTILEVER_STUDY: &str = include_str!("../../../examples/marquee/truss-cantilever-2d.fsim");

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fs-cli-truss-{tag}-{}-{n}-{nonce}",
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

#[test]
fn study_report_package_and_run_emitted_sized_frame_end_to_end() {
    let dir = scratch_dir("e2e");
    let study_file = dir.join("truss.fsim");
    let ledger = dir.join("study.db");
    fs::write(&study_file, CANTILEVER_STUDY).unwrap();

    // 1. Run `frankensim --json study`.
    let study_out = run_cli(&[
        "--json",
        "study",
        study_file.to_str().unwrap(),
        ledger.to_str().unwrap(),
    ]);
    assert_eq!(
        study_out.status.code(),
        Some(0),
        "study failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&study_out.stdout),
        String::from_utf8_lossy(&study_out.stderr)
    );
    let study_json = J::parse(std::str::from_utf8(&study_out.stdout).unwrap()).unwrap();
    assert_eq!(study_json.str_field("status"), Some("completed"));
    let run_id = study_json.str_field("run").expect("run pointer").to_owned();
    let summary = study_json.str_field("summary").expect("summary sentence");
    assert!(
        summary.contains("ideal layout estimate") && summary.contains("lies between"),
        "unexpected headline: {summary}"
    );
    let metrics = study_json.str_field("metrics").expect("metrics log");
    assert!(
        metrics.contains("grid=")
            && metrics.contains("bars=")
            && metrics.contains("iterations=")
            && metrics.contains("ideal_mass_kg=")
            && metrics.contains("proven_floor_kg=")
            && metrics.contains("sized_mass_kg=")
            && metrics.contains("wall_s="),
        "missing logged metrics: {metrics}"
    );

    // 2. Export `report` artifacts (JSON, HTML, SVG, CSV, runnable `.fsim` assembly).
    let report_out = run_cli(&["--json", "report", &run_id, ledger.to_str().unwrap()]);
    assert_eq!(
        report_out.status.code(),
        Some(0),
        "report failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&report_out.stdout),
        String::from_utf8_lossy(&report_out.stderr)
    );
    let report_meta = J::parse(std::str::from_utf8(&report_out.stdout).unwrap()).unwrap();
    let report_json_path = PathBuf::from(report_meta.str_field("report_json").unwrap());
    let report_html_path = PathBuf::from(report_meta.str_field("report_html").unwrap());
    let svg_path = PathBuf::from(report_meta.str_field("drawing_svg").unwrap());
    let csv_path = PathBuf::from(report_meta.str_field("cut_list_csv").unwrap());
    let fsim_path = PathBuf::from(report_meta.str_field("assembly_fsim").unwrap());

    let report_text = fs::read_to_string(&report_json_path).unwrap();
    let report = J::parse(&report_text).unwrap();
    let ideal_kg = report
        .path(&["weights", "ideal_plastic_mass_kg"])
        .and_then(J::as_f64)
        .unwrap();
    let floor_kg = report
        .path(&["weights", "proven_floor_kg"])
        .and_then(J::as_f64)
        .unwrap();
    let sized_kg = report
        .path(&["weights", "elastic_sized_mass_kg"])
        .and_then(J::as_f64)
        .unwrap();
    // Exact grid optimum. In half-metre cells under a load of two units,
    // the two horizontal chords out to x=2, crossed braces in the first
    // square and tip diagonals cost 12 + 8 + 10 force-cells. A matching
    // virtual displacement is ux=x*(y-1), uy=-[0,3,6,10,15][x] on the
    // chords and uy=-[1,2,5,10,15][x] on y=1. Each bar has |du·d|<=d·d.
    let exact_kg = 7.5 * 100_000.0 / 250_000_000.0 * 7805.73312827728;
    let ceiling = report
        .path(&["weights", "proven_ceiling_kg"])
        .and_then(J::as_f64)
        .unwrap();
    let gap = report
        .path(&["weights", "optimality_gap_pct"])
        .and_then(J::as_f64)
        .unwrap();
    assert!((ideal_kg - exact_kg).abs() < 1e-4);
    assert!(floor_kg >= 0.999 * exact_kg && floor_kg <= exact_kg && exact_kg <= ceiling);
    assert!(gap > 0.0 && gap >= 100.0 * (ceiling - floor_kg) / ceiling && gap < 0.1);
    assert_eq!(
        study_json
            .path(&["receipt", "proven_ceiling_kg"])
            .and_then(J::as_f64),
        Some(ceiling)
    );
    assert!(sized_kg >= ideal_kg);
    assert_eq!(
        report.path(&["elastic_check", "all_pass"]),
        Some(&J::Bool(true))
    );
    let max_stress_util = report
        .path(&["elastic_check", "max_stress_utilization"])
        .and_then(J::as_f64)
        .unwrap();
    assert!(
        max_stress_util <= 1.0 + 1e-6,
        "elastic stress utilization {max_stress_util} exceeded 1.0"
    );

    assert!(fs::read_to_string(&report_html_path).unwrap().contains("<svg"));
    assert!(fs::read_to_string(&svg_path).unwrap().contains("<svg"));
    assert!(fs::read_to_string(&csv_path).unwrap().contains("section,"));
    let fsim_text = fs::read_to_string(&fsim_path).unwrap();
    assert!(fsim_text.contains(":kind frame-2d") && fsim_text.contains(":geometry (frame-2d"));

    // 3. Export & verify `package`.
    let pkg_out = run_cli(&["--json", "package", &run_id, ledger.to_str().unwrap()]);
    assert_eq!(
        pkg_out.status.code(),
        Some(0),
        "package failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&pkg_out.stdout),
        String::from_utf8_lossy(&pkg_out.stderr)
    );
    let pkg_json = J::parse(std::str::from_utf8(&pkg_out.stdout).unwrap()).unwrap();
    assert_eq!(pkg_json.str_field("checker"), Some("pass"));

    // 4. Execute the emitted sized `.fsim` assembly through `frankensim run` and verify
    //    that `fs-solid::Frame2dComponent` finds every elastic stress at or below the limit!
    let steel_pack =
        repo_path("examples/assemblies/packs/steel-a36-onlinemetals-reference.fsmcdpk");
    let asm_ledger = dir.join("assembly.db");
    let asm_out = run_cli(&[
        "--json",
        "run",
        fsim_path.to_str().unwrap(),
        asm_ledger.to_str().unwrap(),
        "--materials",
        steel_pack.to_str().unwrap(),
    ]);
    assert_eq!(
        asm_out.status.code(),
        Some(0),
        "emitted sized frame assembly failed to run:\nstdout={}\nstderr={}\nfsim=\n{}",
        String::from_utf8_lossy(&asm_out.stdout),
        String::from_utf8_lossy(&asm_out.stderr),
        fsim_text
    );
    let asm_json = J::parse(std::str::from_utf8(&asm_out.stdout).unwrap()).unwrap();
    assert_eq!(asm_json.str_field("status"), Some("completed"));
    assert_eq!(asm_json.str_field("checker"), Some("pass"));
    let asm_run_id = asm_json.str_field("run").expect("assembly run id");

    let explain_out = run_cli(&["--json", "explain", asm_run_id, asm_ledger.to_str().unwrap()]);
    assert_eq!(
        explain_out.status.code(),
        Some(0),
        "explain failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&explain_out.stdout),
        String::from_utf8_lossy(&explain_out.stderr)
    );
    let explain_stdout = String::from_utf8_lossy(&explain_out.stdout);
    let explain_json = J::parse(&explain_stdout).unwrap();
    assert!(
        explain_stdout.contains("elastic-stress-within-limit")
            && explain_stdout.contains("peak-axial-stress")
            && !explain_stdout.contains("\"outcome\":\"fail\""),
        "emitted frame requirement failed: {explain_stdout}"
    );
    let peak_axial_pa = explain_json
        .path(&["probe_series", "probes"])
        .and_then(J::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|p| p.str_field("name") == Some("peak-axial-stress"))
        })
        .and_then(|p| p.get("values"))
        .and_then(J::as_array)
        .and_then(|vals| vals.last())
        .and_then(J::as_f64)
        .expect("peak-axial-stress probe value in Frame2d assembly run");
    assert!(
        peak_axial_pa > 0.0 && peak_axial_pa <= 250.0e6 * 1.000_001,
        "Frame2dComponent peak axial stress {peak_axial_pa:.3e} Pa outside (0, 250 MPa]"
    );
}

#[test]
fn load_doubling_doubles_ideal_weight_and_two_load_cases_bound_single_cases() {
    let dir = scratch_dir("laws");
    let base_src = CANTILEVER_STUDY;
    let doubled_src = CANTILEVER_STUDY
        .replace(":fy -100000.0", ":fy -200000.0")
        .replace("truss-cantilever-2d", "truss-cantilever-2d-2x");
    let two_load_src = CANTILEVER_STUDY
        .replace("truss-cantilever-2d", "truss-cantilever-2d-2lc")
        .replace(
            "(load-case :name \"tip-down\"\n        :loads (\n          (load :at (2.0 0.5) :fx 0.0 :fy -100000.0)\n        ))",
            "(load-case :name \"tip-down\"\n        :loads (\n          (load :at (2.0 0.5) :fx 0.0 :fy -100000.0)\n        ))\n      (load-case :name \"tip-pull\"\n        :loads (\n          (load :at (2.0 0.5) :fx 100000.0 :fy 0.0)\n        ))",
        );

    let run_ideal = |tag: &str, src: &str| -> (f64, f64) {
        let p = dir.join(format!("{tag}.fsim"));
        let db = dir.join(format!("{tag}.db"));
        fs::write(&p, src).unwrap();
        let out = run_cli(&["--json", "study", p.to_str().unwrap(), db.to_str().unwrap()]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{tag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j = J::parse(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
        if tag == "two_lc" {
            assert_eq!(j.path(&["receipt", "proven_ceiling_kg"]), Some(&J::Null));
            assert_eq!(j.path(&["receipt", "optimality_gap_pct"]), Some(&J::Null));
            assert!(j.str_field("summary").unwrap().contains("No upper bound"));
        }
        let ideal = j
            .path(&["receipt", "ideal_plastic_mass_kg"])
            .and_then(J::as_f64)
            .unwrap();
        let floor = j
            .path(&["receipt", "proven_floor_kg"])
            .and_then(J::as_f64)
            .unwrap();
        (ideal, floor)
    };

    let (m1, f1) = run_ideal("base", base_src);
    let (m2, f2) = run_ideal("double", &doubled_src);
    let (m_two, f_two) = run_ideal("two_lc", &two_load_src);

    assert!(
        ((m2 / m1) - 2.0).abs() <= 1.0e-2,
        "doubling load should double ideal weight: m1={m1}, m2={m2}, ratio={}",
        m2 / m1
    );
    assert!(
        ((f2 / f1) - 2.0).abs() <= 1.0e-2,
        "doubling load should double proven floor: f1={f1}, f2={f2}"
    );
    assert!(
        m_two >= m1 * (1.0 - 1.0e-4) && f_two >= f1 * (1.0 - 1.0e-2),
        "two load cases must weigh at least as much as either single load case: m1={m1}, m_two={m_two}, f1={f1}, f_two={f_two}"
    );
}
