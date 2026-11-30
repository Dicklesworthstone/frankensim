//! Coupled benchmark oracle ladder run end-to-end from real assembly files
//! through `frankensim run <scene.json> <ledger.db>`
//! (bead `frankensim-rc-1109-root-3gc12.14.2`).
//!
//! Every case executes an unmodified `examples/system/*.json` assembly (plus a
//! 3-rung step-refinement convergence ladder on `self_heating_damper.json`),
//! checks independent physics/conservation oracles, verifies Design Ledger
//! cleanliness (`ledger.lint().is_clean()`) and standalone `fs_checker::check`
//! package integrity, and emits a structured JSONL receipt per case.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use fs_checker::check as check_package;
use fs_cli::{exit, run};
use fs_ledger::Ledger;
use fs_package::EvidencePackage;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn example_scene(name: &str) -> PathBuf {
    workspace_root().join("examples/system").join(name)
}

fn scratch(label: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "fs-cli-coupled-ladder-{label}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn run_scene(scene: &Path, ledger: &Path) -> (String, String, String, String) {
    let out = run([
        "--json".to_owned(),
        "run".to_owned(),
        scene.to_string_lossy().into_owned(),
        ledger.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        out.exit_code,
        exit::SUCCESS,
        "scene {} failed: stdout={} stderr={}",
        scene.display(),
        out.stdout,
        out.stderr
    );
    let run_id = extract_str(&out.stdout, "run").to_owned();
    let pkg_root = extract_str(&out.stdout, "package_root").to_owned();
    let dir = ledger.parent().unwrap();
    let report_json =
        std::fs::read_to_string(dir.join(format!("{run_id}.report.json"))).expect("report.json");
    let pkg_json =
        std::fs::read_to_string(dir.join(format!("{run_id}.fspkg"))).expect("package .fspkg");
    let package = EvidencePackage::from_json(&pkg_json).expect("parse sealed package");
    let verdict = check_package(&package);
    assert!(
        verdict.passed(),
        "checker failed for {}: {:?}",
        scene.display(),
        verdict.findings()
    );
    assert_eq!(verdict.merkle_root().to_hex(), pkg_root);
    (run_id, pkg_root, out.stdout, report_json)
}

fn extract_str<'a>(json: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\":\"");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing string {key:?} in {json}"))
        + needle.len();
    let end = json[start..]
        .find('"')
        .unwrap_or_else(|| panic!("unterminated string {key:?} in {json}"));
    &json[start..start + end]
}

fn extract_f64_after(json: &str, marker: &str, key: &str) -> f64 {
    let base = json
        .find(marker)
        .unwrap_or_else(|| panic!("missing marker {marker:?} in {json}"));
    let tail = &json[base..];
    let needle = format!("\"{key}\":");
    let start = tail
        .find(&needle)
        .unwrap_or_else(|| panic!("missing numeric {key:?} after {marker:?} in {tail}"))
        + needle.len();
    let rest = &tail[start..];
    let end = rest
        .find([',', '}', ']'])
        .unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad float for {key:?} ({:?}): {e}", &rest[..end]))
}

/// Independent RK4 reference for `dc_motor.json`:
/// L di/dt = V - R i - K w
/// J dw/dt = K i - b w
/// C dT/dt = R i^2 + b w^2
fn rk4_dc_motor(duration_s: f64, steps: usize) -> (f64, f64, f64) {
    let (v, l, r, k, j, b, c) = (12.0, 2.0e-3, 1.2, 0.08, 3.0e-4, 2.0e-4, 60.0);
    let h = duration_s / steps as f64;
    let deriv = |y: [f64; 3]| -> [f64; 3] {
        let (i, w) = (y[0], y[1]);
        [(v - r * i - k * w) / l, (k * i - b * w) / j, (r * i * i + b * w * w) / c]
    };
    let mut y = [0.0, 0.0, 293.15];
    for _ in 0..steps {
        let k1 = deriv(y);
        let y2 = [y[0] + 0.5 * h * k1[0], y[1] + 0.5 * h * k1[1], y[2] + 0.5 * h * k1[2]];
        let k2 = deriv(y2);
        let y3 = [y[0] + 0.5 * h * k2[0], y[1] + 0.5 * h * k2[1], y[2] + 0.5 * h * k2[2]];
        let k3 = deriv(y3);
        let y4 = [y[0] + h * k3[0], y[1] + h * k3[1], y[2] + h * k3[2]];
        let k4 = deriv(y4);
        for d in 0..3 {
            y[d] += (h / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
        }
    }
    (y[0], y[1], y[2])
}

#[test]
fn coupled_benchmark_ladder_eight_assemblies_plus_convergence_rung() {
    let dir = scratch("ladder");
    let ledger_path = dir.join("ladder.db");
    let mut receipts = Vec::<String>::new();

    // Case 1: Electro-mechanical-thermal DC motor vs independent RK4 ODE oracle.
    {
        let (run_id, root, _, report) = run_scene(&example_scene("dc_motor.json"), &ledger_path);
        let (ref_i, ref_w, ref_t) = rk4_dc_motor(0.4, 40_000);
        let got_i = extract_f64_after(&report, "\"name\":\"winding_l\"", "current_a");
        let got_w = extract_f64_after(&report, "\"name\":\"rotor\"", "angular_velocity_rad_s");
        let got_t = extract_f64_after(&report, "\"name\":\"case\"", "temperature_k");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        let ent = extract_f64_after(&report, "\"totals\":", "entropy_generated_j_per_k");
        assert!((got_i - ref_i).abs() <= 1.0e-5 * ref_i.abs(), "i: {got_i} vs {ref_i}");
        assert!((got_w - ref_w).abs() <= 1.0e-5 * ref_w.abs(), "w: {got_w} vs {ref_w}");
        assert!((got_t - ref_t).abs() <= 1.0e-4, "T: {got_t} vs {ref_t}");
        assert!(eres.abs() <= 1.0e-9, "dc_motor residual {eres}");
        assert!(ent > 0.0, "dc_motor entropy {ent}");
        receipts.push(format!(
            "{{\"case\":\"dc_motor\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"got_w\":{got_w:.9e},\"ref_w\":{ref_w:.9e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 2: Card-backed Nickel-200 Joule-heated wire with R(T) and enthalpy_body.
    {
        let (run_id, root, _, report) =
            run_scene(&example_scene("nickel_wire_heater.json"), &ledger_path);
        let temp_k = extract_f64_after(&report, "\"name\":\"body\"", "temperature_k");
        let stored_j = extract_f64_after(&report, "\"totals\":", "stored_change_j");
        let bound_j = extract_f64_after(&report, "\"totals\":", "boundary_energy_in_j");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        let ent = extract_f64_after(&report, "\"totals\":", "entropy_generated_j_per_k");
        assert!(temp_k > 310.0 && temp_k < 473.15, "nickel wire T={temp_k}");
        assert!(stored_j > 10.0 && (stored_j - bound_j).abs() <= 1.0e-8 * stored_j);
        assert!(eres.abs() <= 1.0e-9, "nickel_wire residual {eres}");
        assert!(ent > 0.0);
        receipts.push(format!(
            "{{\"case\":\"nickel_wire_heater\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"temperature_k\":{temp_k:.9e},\"stored_change_j\":{stored_j:.9e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 3: Adiabatic card-backed N2 gas-piston oscillator (insulated reversible gas).
    {
        let (run_id, root, _, report) =
            run_scene(&example_scene("n2_gas_spring.json"), &ledger_path);
        let gas_t = extract_f64_after(&report, "\"name\":\"spring\"", "temperature_k");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        let ent = extract_f64_after(&report, "\"totals\":", "entropy_generated_j_per_k");
        assert!(gas_t > 290.0 && gas_t < 310.0, "n2 gas T={gas_t}");
        assert!(eres.abs() <= 1.0e-8, "n2_gas_spring residual {eres}");
        assert!(ent.abs() <= 1.0e-12, "insulated reversible gas entropy {ent}");
        receipts.push(format!(
            "{{\"case\":\"n2_gas_spring\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"gas_temperature_k\":{gas_t:.9e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 4: Hertz impact of 10 g stick on 200 Hz modal head (condensed load-line plan).
    {
        let (run_id, root, _, report) = run_scene(&example_scene("struck_mode.json"), &ledger_path);
        let stick_v = extract_f64_after(&report, "\"name\":\"stick\"", "velocity_m_s");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        // Stick entered at -2.0 m/s and must rebound cleanly with |v| <= 2.0 m/s.
        assert!(stick_v > 0.5 && stick_v < 2.0, "stick rebound v={stick_v}");
        assert!(eres.abs() <= 1.0e-6, "struck_mode residual {eres}");
        assert!(report.contains("\"kept\":2"), "expected condensed effort tear kept=2");
        receipts.push(format!(
            "{{\"case\":\"struck_mode\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"rebound_v_m_s\":{stick_v:.9e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 5: Stribeck friction block stopping on a thermal lining (exact kinetic->heat balance).
    {
        let (run_id, root, _, report) =
            run_scene(&example_scene("stribeck_block.json"), &ledger_path);
        let block_v = extract_f64_after(&report, "\"name\":\"block\"", "velocity_m_s");
        let block_x = extract_f64_after(&report, "\"name\":\"block\"", "position_m");
        let lining_t = extract_f64_after(&report, "\"name\":\"lining\"", "temperature_k");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        // Initial KE = 0.5 * 2 * 3^2 = 9 J -> exact lining rise = 9 / 50 = 0.18 K.
        assert!(block_v.abs() <= 1.0e-12, "block did not arrest: v={block_v}");
        assert!((lining_t - 300.18).abs() <= 1.0e-9, "lining T={lining_t} vs 300.18");
        // Analytic Coulomb envelope: 0.2 <= mu(v) <= 0.65 => 0.69 m < x_stop < 2.25 m.
        assert!(block_x > 0.69 && block_x < 2.25, "stopping distance x={block_x}");
        assert!(eres.abs() <= 1.0e-10, "stribeck_block residual {eres}");
        receipts.push(format!(
            "{{\"case\":\"stribeck_block\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"stop_x_m\":{block_x:.9e},\"lining_t_k\":{lining_t:.9e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 6: Solid-liquid phase change through nonlinear two-layer conductor.
    {
        let (run_id, root, _, report) =
            run_scene(&example_scene("phase_change_conduction.json"), &ledger_path);
        let hot_t = extract_f64_after(&report, "\"name\":\"hot\"", "temperature_k");
        let store_h = extract_f64_after(&report, "\"name\":\"store\"", "specific_enthalpy_j_kg");
        let store_t = extract_f64_after(&report, "\"name\":\"store\"", "temperature_k");
        let liquid = extract_f64_after(&report, "\"name\":\"store\"", "liquid_mass_fraction");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        // Closed isolated system: 2000 * (400 - hot_t) == 1.0 * store_h.
        let expected_h = 2000.0 * (400.0 - hot_t);
        assert!(hot_t > 300.0 && hot_t < 400.0, "hot T={hot_t}");
        assert!(liquid > 0.0 && liquid <= 1.0, "store did not melt: liquid={liquid}");
        assert!(store_t >= 300.0 - 1.0e-9, "store T={store_t}");
        assert!(
            (store_h - expected_h).abs() <= 1.0e-6 * expected_h,
            "enthalpy conservation: {store_h} vs {expected_h}"
        );
        assert!(eres.abs() <= 1.0e-8, "phase_change residual {eres}");
        receipts.push(format!(
            "{{\"case\":\"phase_change_conduction\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"liquid_fraction\":{liquid:.6e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 7: 3D FEM conduction bodies across card-following Atkins 1964 interface.
    {
        let (run_id, root, _, report) =
            run_scene(&example_scene("two_blocks_atkins_following.json"), &ledger_path);
        let a_max = extract_f64_after(&report, "\"name\":\"a\"", "max_temperature_k");
        let b_min = extract_f64_after(&report, "\"name\":\"b\"", "min_temperature_k");
        let r_min = extract_f64_after(&report, "\"name\":\"wall\"", "min_resistance_m2_k_w");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        assert!(a_max < 305.0 && a_max > b_min && b_min > 290.0, "a={a_max}, b={b_min}");
        assert!((r_min - 3.1606e-4).abs() <= 1.0e-6 * 3.1606e-4, "Atkins R={r_min}");
        assert!(eres.abs() <= 1.0e-6, "atkins residual {eres}");
        receipts.push(format!(
            "{{\"case\":\"two_blocks_atkins_following\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"r_m2_k_w\":{r_min:.6e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 8: Bowed undamped modal string with Coulomb friction reading end flow.
    {
        let (run_id, root, _, report) = run_scene(&example_scene("bowed_mode.json"), &ledger_path);
        let case_t = extract_f64_after(&report, "\"name\":\"case\"", "temperature_k");
        let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
        assert!(case_t > 300.0, "bowed_mode produced no friction heat: T={case_t}");
        assert!(eres.abs() <= 1.0e-6, "bowed_mode residual {eres}");
        receipts.push(format!(
            "{{\"case\":\"bowed_mode\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"case_t_k\":{case_t:.9e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
        ));
    }

    // Case 9 + 3-rung step-refinement convergence ladder: Arrhenius self-heating damper.
    {
        let base_text =
            std::fs::read_to_string(example_scene("self_heating_damper.json")).unwrap();
        let mut temps = Vec::new();
        for (idx, dt) in ["0.03125", "0.015625", "0.0078125", "0.00390625"].iter().enumerate() {
            let rung_scene = dir.join(format!("self_heating_rung_{idx}.json"));
            std::fs::write(
                &rung_scene,
                base_text.replace("\"step_s\": 0.03125", &format!("\"step_s\": {dt}")),
            )
            .unwrap();
            let (run_id, root, _, report) = run_scene(&rung_scene, &ledger_path);
            let t_fluid = extract_f64_after(&report, "\"name\":\"fluid\"", "temperature_k");
            let eres = extract_f64_after(&report, "\"totals\":", "energy_residual_j");
            assert!(t_fluid > 300.5 && t_fluid < 302.0, "rung {idx}: T={t_fluid}");
            assert!(eres.abs() <= 1.0e-9, "rung {idx}: residual {eres}");
            temps.push(t_fluid);
            if idx == 0 {
                receipts.push(format!(
                    "{{\"case\":\"self_heating_damper\",\"run\":\"{run_id}\",\"package_root\":\"{root}\",\"fluid_t_k\":{t_fluid:.9e},\"energy_residual_j\":{eres:.3e},\"pass\":true}}"
                ));
            }
        }
        // Observed temporal convergence order on the 3-rung refinement ladder (reference = finest rung 3).
        let e0 = (temps[0] - temps[3]).abs();
        let e1 = (temps[1] - temps[3]).abs();
        let e2 = (temps[2] - temps[3]).abs();
        assert!(e0 > e1 && e1 > e2 && e2 > 0.0, "non-monotone ladder: {temps:?}");
        // Ratio of consecutive differences (t0-t1)/(t1-t2) approaches 2^p; first-order signal coupling => p >= 0.9.
        let p_obs = ((temps[0] - temps[1]).abs() / (temps[1] - temps[2]).abs()).log2();
        assert!(p_obs >= 0.9, "observed order too low: p={p_obs:.3}, temps={temps:?}");
        receipts.push(format!(
            "{{\"case\":\"self_heating_damper_ladder\",\"observed_order\":{p_obs:.4},\"e0\":{e0:.3e},\"e1\":{e1:.3e},\"e2\":{e2:.3e},\"pass\":true}}"
        ));
    }

    // All 12 sealed runs in the shared Design Ledger pass full lint verification.
    let ledger = Ledger::open(ledger_path.to_str().unwrap()).expect("open shared ledger");
    let lint = ledger.lint().expect("ledger lint");
    assert!(lint.is_clean(), "ladder ledger lint failed: {lint:?}");
    assert_eq!(receipts.len(), 10);
    for line in &receipts {
        eprintln!("LADDER_JSONL: {line}");
    }
}
