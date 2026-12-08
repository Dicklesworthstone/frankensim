//! Step-cost probe for the kernel-composed 6-DOF Wright Flyer.
//!
//! Prints the mean wall time of one `FlyerFlightSystem::step` in four regimes
//! (launch rail, level flight, skid landing, catapult) with the kernel's Newton
//! iteration counts, so a real-time page can choose its step length from a
//! measurement instead of a guess. A step the kernel refuses is printed with
//! the state it was refused at; the probe does not stop there. It is a
//! measurement harness, not a test: nothing here is a performance claim until
//! its output is recorded with the machine it ran on.
//!
//! ```text
//! cargo lbuild --release --example kernel_step_cost && <target>/release/examples/kernel_step_cost
//! ```

use std::hint::black_box;
use std::time::Instant;

use fs_flyer_wasm::legacy::LegacyFlyerFlightSystem;
use fs_flyer_wasm::system::{FlyerDynamicCard, FlyerFlightSystem};

fn compare_ab(label: &str, card: FlyerDynamicCard, dt_s: f64, steps: usize) {
    let mut leg = LegacyFlyerFlightSystem::new(card.clone()).expect("legacy admits");
    let mut cmp = FlyerFlightSystem::new(card).expect("composed admits");
    for _ in 0..8 {
        if leg.step(dt_s).is_err() || cmp.step(dt_s).is_err() {
            break;
        }
    }
    let t_leg = Instant::now();
    let mut n_leg = 0_usize;
    let mut it_leg = 0_u32;
    for _ in 0..steps {
        match leg.step(dt_s) {
            Ok(r) => {
                n_leg += 1;
                it_leg += r.iterations;
            }
            Err(_) => break,
        }
    }
    let us_leg = t_leg.elapsed().as_secs_f64() * 1.0e6 / n_leg.max(1) as f64;
    let t_cmp = Instant::now();
    let mut n_cmp = 0_usize;
    let mut it_cmp = 0_u32;
    for _ in 0..steps {
        match cmp.step(dt_s) {
            Ok(r) => {
                n_cmp += 1;
                it_cmp += r.iterations;
            }
            Err(_) => break,
        }
    }
    let us_cmp = t_cmp.elapsed().as_secs_f64() * 1.0e6 / n_cmp.max(1) as f64;
    let ratio = us_cmp / us_leg.max(1.0e-9);
    let _ = black_box((leg.snapshot(), cmp.snapshot()));
    println!(
        "[A/B COST] {label:<14} dt={dt_s:.4}s  legacy={us_leg:7.1} us/step (it={:.2}, n={n_leg})  \
         composed={us_cmp:7.1} us/step (it={:.2}, n={n_cmp})  ratio={ratio:.3}x",
        it_leg as f64 / n_leg.max(1) as f64,
        it_cmp as f64 / n_cmp.max(1) as f64,
    );
}

fn fmt(v: [f64; 3]) -> String {
    let shown: Vec<String> = v.iter().map(|x| format!("{x:.4}")).collect();
    shown.join(", ")
}

fn measure(label: &str, card: FlyerDynamicCard, dt_s: f64, steps: usize) {
    let mut sim = FlyerFlightSystem::new(card).expect("card admits");
    // Warm up: first steps pay lazy allocation and the cold Picard path.
    for _ in 0..8 {
        if sim.step(dt_s).is_err() {
            break;
        }
    }
    let mut iterations = 0_u32;
    let mut shortenings = 0_u32;
    let mut steps_taken = 0_usize;
    let mut refused: Option<String> = None;
    let start = Instant::now();
    for _ in 0..steps {
        match sim.step(dt_s) {
            Ok(report) => {
                iterations += report.iterations;
                shortenings += report.shortenings;
                steps_taken += 1;
            }
            Err(error) => {
                refused = Some(error.to_string());
                break;
            }
        }
    }
    let elapsed = start.elapsed();
    let s = sim.snapshot();
    let micros = elapsed.as_secs_f64() * 1.0e6 / steps_taken.max(1) as f64;
    println!(
        "{label:<14} dt={:.4}s  {micros:9.1} us/step  newton={:.2}/step  shortened={shortenings}  steps={steps_taken}  \
         x={:.2} m  h={:.2} m  V={:.2} m/s  lift={:.0} N  thrust={:.0} N  lattice={}  on_rail={}  skid={}  ledger={:.2e} J",
        dt_s,
        iterations as f64 / steps_taken.max(1) as f64,
        s.pos_world_m[0],
        s.altitude_m,
        s.airspeed_mps,
        s.lift_n,
        s.thrust_n,
        s.used_weissinger_bemt,
        s.on_rail,
        s.skid_in_contact,
        black_box(&s).ledger_energy_residual_j,
    );
    if let Some(error) = refused {
        println!(
            "  REFUSED at t={:.3} s: {error}\n  state: x=({}) m  v=({}) m/s  euler=({}) rad  omega=({}) rad/s  \
             alpha={:.4} rad  beta={:.4} rad  omega_prop={:.2} rad/s",
            s.time_s,
            fmt(s.pos_world_m),
            fmt(s.vel_world_mps),
            fmt(s.euler_rad),
            fmt(s.omega_body_rad_s),
            s.alpha_rad,
            s.beta_rad,
            s.omega_prop_rad_s,
        );
    }
}

/// Launch with the emergence test's fixed-gain pitch damper
/// (`system.rs`, `huffman_1904_catapult_launch_lifts_off_flies_and_closes_ledger`),
/// run to `seconds` of simulated time. Comparing the end states across step
/// lengths shows what a longer step costs in accuracy.
fn damped(label: &str, card: FlyerDynamicCard, dt_s: f64, seconds: f64) {
    let mut sim = FlyerFlightSystem::new(card.clone()).expect("card admits");
    let dc_trim = card.initial_canard_rad;
    let theta_target = card.initial_pitch_rad + 0.02;
    let mut peak_h = f64::NEG_INFINITY;
    let mut min_h = f64::INFINITY;
    let mut lift_off: Option<(f64, f64)> = None;
    let start = Instant::now();
    let mut steps = 0_usize;
    let mut refused = None;
    while sim.snapshot().time_s < seconds - 0.5 * dt_s {
        let s = sim.snapshot();
        if s.rail_released {
            let mut ctrl = sim.controls();
            ctrl.delta_canard_rad = (dc_trim - 1.4 * (s.euler_rad[1] - theta_target) - 0.55 * s.omega_body_rad_s[1])
                .clamp(-0.35, 0.35);
            sim.set_controls(ctrl);
        }
        match sim.step(dt_s) {
            Ok(_) => steps += 1,
            Err(error) => {
                refused = Some(error.to_string());
                break;
            }
        }
        let s = sim.snapshot();
        if lift_off.is_none() && s.rail_released {
            lift_off = Some((s.time_s, s.pos_world_m[0]));
        }
        peak_h = peak_h.max(s.altitude_m);
        min_h = min_h.min(s.altitude_m);
    }
    let s = sim.snapshot();
    let micros = start.elapsed().as_secs_f64() * 1.0e6 / steps.max(1) as f64;
    println!(
        "{label:<14} dt={dt_s:.4}s  {micros:8.1} us/step  steps={steps}  t={:.3} s  x={:.3} m  y={:.4} m  h={:.3} m  \
         V={:.3} m/s  theta={:.4} rad  lift={:.1} N  lift_off={:?}  peak_h={peak_h:.3}  min_h={min_h:.3}{}",
        s.time_s,
        s.pos_world_m[0],
        s.pos_world_m[1],
        s.altitude_m,
        s.airspeed_mps,
        s.euler_rad[1],
        s.lift_n,
        lift_off.map(|(t, x)| format!("t={t:.3} s x={x:.3} m")),
        refused.map_or_else(String::new, |e| format!("  REFUSED: {e}")),
    );
}

/// Launch under the engine's own declared damper (`set_assist`), as the page
/// flies it, with no player input. Prints the state every `every` steps and
/// the wall time, accepted length and shortenings of each step in between, so a
/// stall shows up as steps that stop advancing the clock.
fn assisted(label: &str, card: FlyerDynamicCard, dt_s: f64, seconds: f64, every: usize) {
    let mut sim = FlyerFlightSystem::new(card.clone()).expect("card admits");
    sim.set_assist(Some(fs_flyer_wasm::system::PitchDamper::emergence_test(&card)));
    let mut steps = 0_usize;
    let mut refused = None;
    let mut wall_us = 0_u128;
    let mut shortest = f64::INFINITY;
    let mut shortenings = 0_u32;
    let mut since = 0_usize;
    while sim.snapshot().time_s < seconds && since < 400 {
        let t0 = Instant::now();
        match sim.step(dt_s) {
            Ok(rep) => {
                wall_us += t0.elapsed().as_micros();
                shortest = shortest.min(rep.dt_s);
                shortenings += rep.shortenings;
            }
            Err(error) => {
                refused = Some(error.to_string());
                break;
            }
        }
        steps += 1;
        since += 1;
        if steps % every == 0 || sim.snapshot().time_s >= seconds {
            let s = sim.snapshot();
            eprintln!(
                "{label:<16} step={steps:<5} t={:8.3} x={:7.2} h={:6.2} y={:6.2} V={:6.2} alpha={:7.3} pitch={:7.3} lift={:7.1} \
                 rail={} skid={} {:?} | last {since} steps: {:.0} us/step, shortest dt={shortest:.2e} s, shortenings={shortenings}",
                s.time_s, s.pos_world_m[0], s.altitude_m, s.pos_world_m[1], s.airspeed_mps, s.alpha_rad,
                s.euler_rad[1], s.lift_n, s.on_rail, s.skid_in_contact, s.outcome,
                wall_us as f64 / since.max(1) as f64,
            );
            wall_us = 0;
            shortest = f64::INFINITY;
            shortenings = 0;
            since = 0;
        }
    }
    if let Some(error) = refused {
        eprintln!("{label}: REFUSED after {steps} steps: {error}");
    }
}

fn main() {
    println!(
        "kernel_step_cost on {}-{} with {} threads available",
        std::env::consts::ARCH,
        std::env::consts::OS,
        std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get),
    );
    if std::env::args().any(|a| a == "--ab") {
        for dt in [1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0] {
            compare_ab("rail->flight", FlyerDynamicCard::kitty_hawk_dec17_1903(), dt, 180);
        }
        for dt in [1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0] {
            compare_ab("level flight", FlyerDynamicCard::airborne_trim_cruise(true), dt, 180);
        }
        for dt in [1.0 / 60.0, 1.0 / 30.0] {
            compare_ab("catapult", FlyerDynamicCard::huffman_1904_catapult(), dt, 120);
        }
        return;
    }
    for dt in [1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0] {
        measure("rail->flight", FlyerDynamicCard::kitty_hawk_dec17_1903(), dt, 360);
    }
    if std::env::args().any(|a| a == "--ab") {
        for dt in [1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0] {
            compare_ab("rail->flight", FlyerDynamicCard::kitty_hawk_dec17_1903(), dt, 180);
        }
        for dt in [1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0] {
            compare_ab("level flight", FlyerDynamicCard::airborne_trim_cruise(true), dt, 180);
        }
        for dt in [1.0 / 60.0, 1.0 / 30.0] {
            compare_ab("catapult", FlyerDynamicCard::huffman_1904_catapult(), dt, 120);
        }
        return;
    }
    for dt in [1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0] {
        measure("level flight", FlyerDynamicCard::airborne_trim_cruise(true), dt, 240);
    }
    measure("skid landing", FlyerDynamicCard::skid_landing_sandbox(6.0, 0.15), 1.0 / 120.0, 240);
    for dt in [1.0 / 60.0, 1.0 / 30.0] {
        measure("catapult", FlyerDynamicCard::huffman_1904_catapult(), dt, 180);
    }
    for dt in [1.0 / 120.0, 1.0 / 60.0, 1.0 / 40.0, 1.0 / 30.0, 1.0 / 20.0] {
        damped("damped launch", FlyerDynamicCard::kitty_hawk_dec17_1903(), dt, 14.0);
    }
    for dt in [1.0 / 60.0, 1.0 / 30.0, 1.0 / 20.0] {
        damped("damped catapult", FlyerDynamicCard::huffman_1904_catapult(), dt, 14.0);
    }
    assisted("catapult", FlyerDynamicCard::huffman_1904_catapult(), 1.0 / 30.0, 40.0, 60);
    assisted("airborne trim", FlyerDynamicCard::airborne_trim_cruise(true), 1.0 / 30.0, 40.0, 120);
    for wind in [15.6, 14.5, 13.9] {
        let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        card.wind_world_mps = [-wind, 0.0, 0.0];
        assisted(&format!("assisted {wind:.2}"), card, 1.0 / 30.0, 30.0, 30);
    }
}
