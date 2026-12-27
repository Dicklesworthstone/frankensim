//! Physical and replay checks on the documented steady two-layer wall.
#[path = "../src/json_read.rs"]
mod json_read;

use fs_cli::exit;
use json_read::JsonValue as J;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const WALL: &str = include_str!("../../../examples/system-study/wall.json");
const STUDY: &str = include_str!("../../../examples/system-study/study.json");

fn fixture(spec: &str, scene: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    loop {
        let dir = std::env::temp_dir().join(format!(
            "fs-wall-study-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::create_dir(&dir) {
            Ok(()) => {
                std::fs::write(dir.join("wall.json"), scene).unwrap();
                std::fs::write(dir.join("study.json"), spec).unwrap();
                return dir;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("{e}"),
        }
    }
}

fn cli(args: &[&str], code: u8) -> J {
    let out = fs_cli::run(
        std::iter::once("--json")
            .chain(args.iter().copied())
            .map(str::to_owned),
    );
    assert_eq!(
        out.exit_code, code,
        "{args:?}\n{}\n{}",
        out.stdout, out.stderr
    );
    J::parse(if out.stdout.is_empty() {
        &out.stderr
    } else {
        &out.stdout
    })
    .unwrap()
}

fn list<'a>(data: &'a J, key: &str) -> &'a [J] {
    data.get(key).unwrap().as_array().unwrap()
}

fn flux(k: f64, r: f64) -> f64 {
    20.0 / (0.05 / k + 0.10 / 0.8 + r)
}

// Midpoint integration of the independent resistance law. With only two
// active inputs the total effect is one minus the other main effect.
fn integrated_effects() -> [(f64, f64); 3] {
    let n = 256;
    let mut k_means = vec![0.0; n];
    let mut film_means = vec![0.0; n];
    let mut square = 0.0;
    let step = 1.0 / n as f64;
    for (i, a) in k_means.iter_mut().enumerate() {
        for (j, b) in film_means.iter_mut().enumerate() {
            let q = flux(
                0.03 + 0.02 * (i as f64 + 0.5) * step,
                0.08 + 0.32 * (j as f64 + 0.5) * step,
            );
            *a += q * step;
            *b += q * step;
            square += q * q * step * step;
        }
    }
    let mean = k_means.iter().sum::<f64>() * step;
    let first = |a: &[f64]| {
        a.iter().map(|x| (x - mean).powi(2)).sum::<f64>() * step / (square - mean * mean)
    };
    let (k, r) = (first(&k_means), first(&film_means));
    [(k, 1.0 - r), (r, 1.0 - k), (0.0, 0.0)]
}

#[test]
fn wall_sobol_against_independent_quadrature() {
    let dir = fixture(STUDY, WALL);
    let out = cli(
        &[
            "study",
            dir.join("study.json").to_str().unwrap(),
            dir.join("ledger").to_str().unwrap(),
        ],
        exit::SUCCESS,
    );
    let result = out.get("result").unwrap();
    let rows = list(result, "samples");
    assert_eq!(rows.len(), 4 * 128 * 5);
    for sample in rows {
        let x = list(sample, "inputs");
        let y = list(sample, "values");
        assert!(
            (y[0].as_f64().unwrap() - flux(x[0].as_f64().unwrap(), x[1].as_f64().unwrap())).abs()
                < 1e-7
        );
    }
    let cols = list(result, "statistics");
    assert_eq!(cols.len(), 3);
    assert_eq!(cols[0].str_field("probe"), Some("outward_w_m.cold"));
    let effects = list(&cols[0], "effects");
    assert_eq!(effects.len(), 3);
    for (effect, (first, total)) in effects.iter().zip(integrated_effects()) {
        for (field, reference) in [("first_order", first), ("total_order", total)] {
            let value = effect.f64_field(field).unwrap();
            let se = effect.f64_field(&format!("{field}_se")).unwrap();
            // Three reported standard errors and midpoint quadrature tolerance.
            assert!(
                (value - reference).abs() <= 3.0 * se + 1e-5,
                "{field} {value} vs {reference} (SE {se})"
            );
        }
    }
    assert_eq!(effects[2].f64_field("total_order"), Some(0.0));
    assert!(
        list(&cols[2], "effects")[2]
            .f64_field("total_order")
            .unwrap()
            > 0.0
    );
}

#[test]
fn wall_mid_design_resume_keeps_all_probes_and_matches_standalone_bits() {
    for method in ["random", "latin-hypercube", "sobol"] {
        let mut spec = STUDY
            .replace("sobol", method)
            .replace("\"samples\": 128", "\"samples\": 4")
            .replace("\"replicates\": 4", "\"replicates\": 2");
        if method == "random" {
            spec = spec.replace("\"replicates\": 2,", "")
        }
        let dir = fixture(&spec, WALL);
        let source = dir.join("study.json");
        let file = source.to_str().unwrap();
        let db = dir.join("resume.db");
        let path = db.to_str().unwrap();
        let full = cli(
            &["study", file, dir.join("full.db").to_str().unwrap()],
            exit::SUCCESS,
        );
        let zero = cli(&["study", file, path, "--budget", "0"], exit::BUDGET);
        assert!(list(zero.get("result").unwrap(), "samples").is_empty());
        std::fs::rename(&source, dir.join("original.json")).unwrap();
        std::fs::rename(dir.join("wall.json"), dir.join("original-wall.json")).unwrap();
        let partial = cli(
            &[
                "study",
                "--resume",
                zero.str_field("run").unwrap(),
                path,
                "--budget",
                "3",
            ],
            exit::BUDGET,
        );
        let prefix = partial.get("result").unwrap();
        assert_eq!(prefix.get("statistics"), Some(&J::Null));
        let done = cli(
            &["study", "--resume", partial.str_field("run").unwrap(), path],
            exit::SUCCESS,
        );
        assert_eq!(done.get("result"), full.get("result"));
        for key in ["report_json", "report_html", "package"] {
            assert_eq!(
                done.get("receipt").unwrap().str_field(key),
                full.get("receipt").unwrap().str_field(key)
            );
        }
        let run = done.str_field("run").unwrap();
        for op in ["report", "package"] {
            cli(&[op, run, path], exit::SUCCESS);
        }
        let result = done.get("result").unwrap();
        let rows = list(result, "samples");
        assert_eq!(
            rows.len(),
            match method {
                "random" => 4,
                "sobol" => 40,
                _ => 8,
            }
        );
        assert_eq!(list(prefix, "samples"), &rows[..3]);
        for (i, row) in rows.iter().enumerate() {
            let x = list(row, "inputs");
            let scene = WALL
                .replace("0.04", x[0].number_raw().unwrap())
                .replace("0.12", x[1].number_raw().unwrap())
                .replace("[0.10,", &format!("[{},", x[2].number_raw().unwrap()));
            let input = dir.join(format!("direct-{i}.json"));
            std::fs::write(&input, scene).unwrap();
            let direct = cli(&["system", input.to_str().unwrap()], exit::SUCCESS);
            let y = list(row, "values");
            assert_eq!(y.len(), 3);
            for (j, (field, name)) in [
                ("outward_w_m", "cold"),
                ("temperatures_k", "interface"),
                ("temperatures_k", "sensor"),
            ]
            .into_iter()
            .enumerate()
            {
                let actual = direct.get(field).unwrap().f64_field(name).unwrap();
                assert_eq!(
                    actual.to_bits(),
                    y[j].as_f64().unwrap().to_bits(),
                    "{method} row {i}, probe {name}"
                );
            }
        }
        if method != "sobol" {
            let mean = rows
                .iter()
                .map(|r| list(r, "values")[0].as_f64().unwrap())
                .sum::<f64>()
                / rows.len() as f64;
            let s = &list(result, "statistics")[0];
            assert!((s.f64_field("mean").unwrap() - mean).abs() < 1e-10);
            assert!(s.f64_field("standard_error").unwrap() > 0.0);
        }
    }
}

#[test]
fn wall_invalid_bindings_refuse_before_ledger_and_failed_solves_are_terminal() {
    for (study, wall, reason) in [
        (
            STUDY.replace("conductivity_w_m_k", "absent"),
            WALL.to_owned(),
            "does not exist",
        ),
        (
            STUDY.replace("conductivity_w_m_k", "source"),
            WALL.to_owned(),
            "select a number",
        ),
        (
            STUDY.replace(
                r#""segments", "cold", "resistance_m2_k_w""#,
                r#""materials", "foam", "conductivity_w_m_k""#,
            ),
            WALL.to_owned(),
            "duplicate",
        ),
        (
            STUDY.replace("outward_w_m.cold", "outward_w_m.gone"),
            WALL.to_owned(),
            "no system result",
        ),
        (
            STUDY.replace("outward_w_m.cold", "contact_w_m.cold"),
            WALL.to_owned(),
            "no system result",
        ),
        (
            STUDY.to_owned(),
            include_str!("../../../examples/system/building_wall.json").to_owned(),
            "steady",
        ),
    ] {
        let dir = fixture(&study, &wall);
        let db = dir.join("invalid.db");
        let diag = cli(
            &[
                "study",
                dir.join("study.json").to_str().unwrap(),
                db.to_str().unwrap(),
                "--budget",
                "0",
            ],
            exit::REFUSED,
        );
        assert!(
            diag.str_field("message").unwrap().contains(reason),
            "{diag:?}"
        );
        assert!(!db.exists());
    }
    let dir = fixture(&STUDY.replace("[0.08, 0.4]", "[-0.4, -0.08]"), WALL);
    let db = dir.join("refused.db");
    let path = db.to_str().unwrap();
    let out = cli(
        &["study", dir.join("study.json").to_str().unwrap(), path],
        exit::REFUSED,
    );
    let result = out.get("result").unwrap();
    assert!(list(result, "samples").is_empty());
    assert_eq!(result.get("statistics"), Some(&J::Null));
    assert!(
        result
            .str_field("failure")
            .unwrap()
            .contains("sample 0 with inputs")
    );
    let again = cli(
        &["study", "--resume", out.str_field("run").unwrap(), path],
        exit::REFUSED,
    );
    assert_eq!(again, out);
}
