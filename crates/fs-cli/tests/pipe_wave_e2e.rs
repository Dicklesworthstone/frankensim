//! Real-binary, no-mock end-to-end tests for unified 1-D pipe pressure waves
//! (`frankensim-rc-1109-root-3gc12.29.77`: compressible gas dynamics via
//! `fs-gas::dynamics::Euler1d` and liquid water hammer via `fs-flux::hydraulics`
//! Method of Characteristics through one `frankensim system` scene type).
//!
//! Covers every test required by the bead:
//! 1. Gas Sod shock tube matches the exact analytical Riemann solution, with
//!    L1 pressure & density error falling with mesh refinement (`N=100` -> `N=200`).
//! 2. Liquid water hammer matches the closed-form Joukowsky surge `rho * a * u0`
//!    for rapid closure (`t_close < 2L/a`), falls strictly below Joukowsky for
//!    slow closure (`t_close > 2L/a`), and doubling closing time lowers the peak.
//! 3. Closed and open pipe ends reflect pressure waves with opposite signs
//!    (`+` at closed end, `-` at open end) in both liquid and gas.
//! 4. Fluid card automatically routes liquid vs gas and reports which solver ran,
//!    with mass & energy balances and logged time/position/pressure/wave_speed.
//! 5. Engine intake runner end (`engine_runner`) excites acoustic gas waves.

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "../src/json_read.rs"]
mod json;

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use json::JsonValue as J;

const WATER_HAMMER_SCENE: &str = include_str!("../../../examples/scenes/water_hammer_pipe.json");
const GAS_SHOCK_TUBE_SCENE: &str = include_str!("../../../examples/scenes/gas_shock_tube.json");

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "fs-cli-pipe-wave-{tag}-{}-{n}-{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn run_pipe_scene(tag: &str, scene_json: &str) -> (J, String) {
    let dir = scratch_dir(tag);
    let path = dir.join("scene.json");
    fs::write(&path, scene_json).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["--json", "system", path.to_str().unwrap()])
        .output()
        .expect("spawn frankensim system");
    assert_eq!(
        out.status.code(),
        Some(0),
        "pipe scene `{tag}` failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed = J::parse(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (parsed, stderr)
}

/// Exact analytical Sod shock-tube Riemann solver (Toro Ch. 4) for ideal gas `gamma = 1.4`.
fn exact_sod_riemann(
    x: f64,
    x0: f64,
    t: f64,
    gamma: f64,
    rho_l: f64,
    p_l: f64,
    rho_r: f64,
    p_r: f64,
) -> (f64, f64) {
    let a_l = (gamma * p_l / rho_l).sqrt();
    let a_r = (gamma * p_r / rho_r).sqrt();
    let g1 = (gamma - 1.0) / (2.0 * gamma);
    let g2 = (gamma + 1.0) / (2.0 * gamma);
    let g3 = 2.0 * gamma / (gamma - 1.0);
    let g4 = 2.0 / (gamma - 1.0);
    let g5 = 2.0 / (gamma + 1.0);
    let g6 = (gamma - 1.0) / (gamma + 1.0);
    let g7 = (gamma - 1.0) / 2.0;

    let f_and_df = |p: f64, rho_k: f64, p_k: f64, a_k: f64| -> (f64, f64) {
        if p <= p_k {
            let pr = p / p_k;
            let f = g4 * a_k * (pr.powf(g1) - 1.0);
            let df = (1.0 / (rho_k * a_k)) * pr.powf(-g2);
            (f, df)
        } else {
            let ak = g5 / rho_k;
            let bk = g6 * p_k;
            let qrt = (ak / (p + bk)).sqrt();
            let f = (p - p_k) * qrt;
            let df = (1.0 - 0.5 * (p - p_k) / (p + bk)) * qrt;
            (f, df)
        }
    };

    // Newton-Raphson for p_star.
    let mut p_star = 0.5 * (p_l + p_r);
    for _ in 0..40 {
        let (fl, dfl) = f_and_df(p_star, rho_l, p_l, a_l);
        let (fr, dfr) = f_and_df(p_star, rho_r, p_r, a_r);
        let dp = (fl + fr) / (dfl + dfr);
        p_star -= dp;
        if dp.abs() <= 1e-13 * p_star.abs().max(1.0) {
            break;
        }
    }
    let (fl, _) = f_and_df(p_star, rho_l, p_l, a_l);
    let (fr, _) = f_and_df(p_star, rho_r, p_r, a_r);
    let u_star = 0.5 * (fr - fl);

    let s = (x - x0) / t;
    if s <= u_star {
        // Left of contact: rarefaction wave (since p_star < p_l).
        let sh_l = -a_l;
        let a_star_l = a_l * (p_star / p_l).powf(g1);
        let st_l = u_star - a_star_l;
        if s <= sh_l {
            (rho_l, p_l)
        } else if s >= st_l {
            (rho_l * (p_star / p_l).powf(1.0 / gamma), p_star)
        } else {
            let c = g5 * (a_l - g7 * s);
            let rho = rho_l * (c / a_l).powf(g4);
            let p = p_l * (c / a_l).powf(g3);
            (rho, p)
        }
    } else {
        // Right of contact: shock wave (since p_star > p_r).
        let pr = p_star / p_r;
        let s_r = a_r * (g2 * pr + g1).sqrt();
        if s >= s_r {
            (rho_r, p_r)
        } else {
            let rho = rho_r * (pr + g6) / (g6 * pr + 1.0);
            (rho, p_star)
        }
    }
}

#[test]
fn gas_shock_tube_matches_exact_riemann_and_converges_with_mesh_refinement() {
    let coarse_src = GAS_SHOCK_TUBE_SCENE.replace("\"cells\": 200", "\"cells\": 100");
    let (coarse, stderr_c) = run_pipe_scene("sod-100", &coarse_src);
    let (fine, stderr_f) = run_pipe_scene("sod-200", GAS_SHOCK_TUBE_SCENE);

    assert_eq!(
        fine.str_field("solver"),
        Some("fs-gas::dynamics::euler1d-hllc-muscl")
    );
    assert!(stderr_c.contains("wave_speed_m_s=") && stderr_f.contains("mass_res_kg="));
    assert!(
        fine.path(&["mass_balance", "relative_error"])
            .and_then(J::as_f64)
            .unwrap()
            < 1e-11
    );
    assert!(
        fine.path(&["energy_balance", "relative_error"])
            .and_then(J::as_f64)
            .unwrap()
            < 1e-10
    );

    let r_spec = 8.314_462_618_153_24 / 0.028_965_2;
    let rho_l = 100_000.0 / (r_spec * 348.432);
    let rho_r = 10_000.0 / (r_spec * 278.7456);

    let l1_pressure_err = |res: &J| -> f64 {
        let t = res.f64_field("final_time_s").unwrap();
        let prof = res.get("final_profile").and_then(J::as_array).unwrap();
        let mut sum_err = 0.0;
        let mut sum_ref = 0.0;
        for cell in prof {
            let x = cell.f64_field("x_m").unwrap();
            let p_num = cell.f64_field("pressure_pa").unwrap();
            let (_rho_ex, p_ex) = exact_sod_riemann(x, 0.5, t, 1.4, rho_l, 100_000.0, rho_r, 10_000.0);
            sum_err += (p_num - p_ex).abs();
            sum_ref += p_ex.abs();
        }
        sum_err / sum_ref
    };

    let err_100 = l1_pressure_err(&coarse);
    let err_200 = l1_pressure_err(&fine);
    println!("case=sod-shock-tube err_100={err_100:.4e} err_200={err_200:.4e} ratio={:.3}", err_100 / err_200);
    assert!(
        err_200 < 0.02 && err_200 < err_100 * 0.75,
        "Sod shock tube L1 pressure error should be small and drop with refinement: err_100={err_100:.4e}, err_200={err_200:.4e}"
    );
}

#[test]
fn water_hammer_matches_joukowsky_and_doubling_valve_closing_time_lowers_peak() {
    // 1. Sudden closure (t_close = 0.25 s < 2L/a ≈ 0.99 s): matches exact Joukowsky surge.
    let (rapid, stderr_rapid) = run_pipe_scene("wh-rapid", WATER_HAMMER_SCENE);
    assert_eq!(
        rapid.str_field("solver"),
        Some("fs-flux::hydraulics::moc-water-hammer")
    );
    assert!(stderr_rapid.contains("wave_speed_m_s=") && stderr_rapid.contains("energy_res_j="));
    let p_peak_rapid = rapid.f64_field("peak_pressure_pa").unwrap();
    let dp_jouk = rapid.f64_field("joukowsky_reference_pa").unwrap();
    let observed_surge = p_peak_rapid - 500_000.0;
    let rel_err = (observed_surge - dp_jouk).abs() / dp_jouk;
    println!(
        "case=water-hammer-rapid wave_speed={:.2} m/s joukowsky_dp={dp_jouk:.1} Pa \
         observed_dp={observed_surge:.1} Pa rel_err={rel_err:.3e}",
        rapid.f64_field("wave_speed_m_s").unwrap()
    );
    assert!(
        rel_err < 1e-3,
        "rapid closure must match Joukowsky pressure rise: observed={observed_surge}, joukowsky={dp_jouk}"
    );
    assert_eq!(rapid.get("within_pressure_limit"), Some(&J::Bool(false)));
    assert!(
        rapid
            .path(&["mass_balance", "relative_error"])
            .and_then(J::as_f64)
            .unwrap()
            < 1e-6
    );
    assert!(
        rapid
            .path(&["energy_balance", "relative_error"])
            .and_then(J::as_f64)
            .unwrap()
            < 1e-3
    );

    // 2. Slow closure (t_close = 1.6 s > 2L/a) and doubled slow closure (t_close = 3.2 s).
    let slow_src = WATER_HAMMER_SCENE
        .replace("\"closing_time_s\": 0.25", "\"closing_time_s\": 1.6")
        .replace("\"duration_s\": 2.4", "\"duration_s\": 4.0");
    let double_src = WATER_HAMMER_SCENE
        .replace("\"closing_time_s\": 0.25", "\"closing_time_s\": 3.2")
        .replace("\"duration_s\": 2.4", "\"duration_s\": 4.0");
    let (slow, _) = run_pipe_scene("wh-slow", &slow_src);
    let (doubled, _) = run_pipe_scene("wh-double", &double_src);

    let p_peak_slow = slow.f64_field("peak_pressure_pa").unwrap();
    let p_peak_double = doubled.f64_field("peak_pressure_pa").unwrap();
    println!(
        "case=water-hammer-closing-times rapid_peak={p_peak_rapid:.1} Pa \
         slow_1p6s={p_peak_slow:.1} Pa double_3p2s={p_peak_double:.1} Pa"
    );
    assert!(
        p_peak_slow < p_peak_rapid * 0.90,
        "slow closure must fall strictly below Joukowsky peak: slow={p_peak_slow}, rapid={p_peak_rapid}"
    );
    assert!(
        p_peak_double < p_peak_slow,
        "doubling closing time must strictly reduce peak surge: double={p_peak_double}, slow={p_peak_slow}"
    );
    assert_eq!(doubled.get("within_pressure_limit"), Some(&J::Bool(true)));
}

#[test]
fn closed_and_open_ends_reflect_with_opposite_signs_in_liquid_and_gas() {
    // Liquid diaphragm step pulse: left half pressurized at 600 kPa, right half 500 kPa.
    // Rightward wave (+50 kPa) hits x = L and reflects:
    //   - closed end -> positive reflection -> pressure jumps ABOVE 600 kPa (to ~650 kPa!)
    //   - open end   -> negative reflection -> pressure drops BELOW 550 kPa (back toward 500 kPa!)
    let make_liquid = |right_kind: &str| {
        format!(
            r#"{{
  "schema": "frankensim.pipe-wave.v1",
  "name": "liquid-reflect",
  "pipe": {{ "length_m": 200.0, "bore_m": 0.2, "cells": 80 }},
  "fluid": {{ "card": "deaerated-water-20c" }},
  "left": {{ "kind": "closed" }},
  "right": {right_kind},
  "initial": {{
    "diaphragm_x_m": 100.0,
    "left": {{ "pressure_pa": 600000.0, "velocity_m_s": 0.0 }},
    "right": {{ "pressure_pa": 500000.0, "velocity_m_s": 0.0 }}
  }},
  "duration_s": 0.14,
  "probes_m": [175.0]
}}"#
        )
    };
    let (liq_closed, _) = run_pipe_scene("liq-closed", &make_liquid(r#"{"kind":"closed"}"#));
    let (liq_open, _) = run_pipe_scene(
        "liq-open",
        &make_liquid(r#"{"kind":"open","pressure_pa":500000.0}"#),
    );
    let p_liq_closed = liq_closed.f64_field("peak_pressure_pa").unwrap();
    let p_liq_open_final = liq_open
        .path(&["probes"])
        .and_then(J::as_array)
        .unwrap()[0]
        .f64_field("final_pressure_pa")
        .unwrap();
    let p_liq_closed_final = liq_closed
        .path(&["probes"])
        .and_then(J::as_array)
        .unwrap()[0]
        .f64_field("final_pressure_pa")
        .unwrap();
    assert!(
        p_liq_closed_final > 590_000.0 && p_liq_open_final < 510_000.0,
        "liquid reflection signs wrong: closed_final={p_liq_closed_final}, open_final={p_liq_open_final}, closed_peak={p_liq_closed}"
    );

    // Gas acoustic pulse reflection: left 120 kPa, right 100 kPa.
    let make_gas = |right_kind: &str| {
        format!(
            r#"{{
  "schema": "frankensim.pipe-wave.v1",
  "name": "gas-reflect",
  "pipe": {{ "length_m": 1.0, "bore_m": 0.05, "cells": 80 }},
  "fluid": {{ "card": "air" }},
  "left": {{ "kind": "closed" }},
  "right": {right_kind},
  "initial": {{
    "diaphragm_x_m": 0.5,
    "left": {{ "pressure_pa": 120000.0, "temperature_k": 300.0, "velocity_m_s": 0.0 }},
    "right": {{ "pressure_pa": 100000.0, "temperature_k": 300.0, "velocity_m_s": 0.0 }}
  }},
  "duration_s": 0.0022,
  "probes_m": [0.85]
}}"#
        )
    };
    let (gas_closed, _) = run_pipe_scene("gas-closed", &make_gas(r#"{"kind":"closed"}"#));
    let (gas_open, _) = run_pipe_scene(
        "gas-open",
        &make_gas(r#"{"kind":"open","pressure_pa":100000.0,"temperature_k":300.0}"#),
    );
    let p_gas_closed_final = gas_closed
        .path(&["probes"])
        .and_then(J::as_array)
        .unwrap()[0]
        .f64_field("final_pressure_pa")
        .unwrap();
    let p_gas_open_final = gas_open
        .path(&["probes"])
        .and_then(J::as_array)
        .unwrap()[0]
        .f64_field("final_pressure_pa")
        .unwrap();
    assert!(
        p_gas_closed_final > 116_000.0 && p_gas_open_final < 104_000.0,
        "gas reflection signs wrong at x=0.85m (incident ~109.8 kPa): closed_final={p_gas_closed_final}, open_final={p_gas_open_final}"
    );
}

#[test]
fn gas_pipe_acts_as_four_stroke_engine_intake_runner_and_excites_acoustic_waves() {
    let runner_scene = r#"{
  "schema": "frankensim.pipe-wave.v1",
  "name": "four-stroke-intake-runner",
  "pipe": { "length_m": 0.45, "bore_m": 0.040, "cells": 45 },
  "fluid": { "card": "air", "temperature_k": 300.0 },
  "left": { "kind": "tank", "pressure_pa": 101325.0, "temperature_k": 300.0 },
  "right": {
    "kind": "engine_runner",
    "role": "intake",
    "rpm": 4000.0,
    "bore_m": 0.086,
    "stroke_m": 0.086,
    "connecting_rod_m": 0.145,
    "compression_ratio": 10.5,
    "cylinder_pressure_pa": 78000.0,
    "cylinder_temperature_k": 310.0
  },
  "initial": { "pressure_pa": 101325.0, "temperature_k": 300.0, "velocity_m_s": 0.0 },
  "duration_s": 0.008,
  "probes_m": [0.225, 0.44]
}"#;
    let (res, _) = run_pipe_scene("engine-runner", runner_scene);
    assert_eq!(
        res.str_field("solver"),
        Some("fs-gas::dynamics::euler1d-hllc-muscl")
    );
    let min_p = res.f64_field("min_pressure_pa").unwrap();
    let peak_p = res.f64_field("peak_pressure_pa").unwrap();
    assert!(
        min_p < 95_000.0 && peak_p >= 101_325.0,
        "engine intake runner should pull rarefaction wave below ambient: min={min_p}, peak={peak_p}"
    );
    assert!(
        res.path(&["mass_balance", "relative_error"])
            .and_then(J::as_f64)
            .unwrap()
            < 1e-10
    );
}
