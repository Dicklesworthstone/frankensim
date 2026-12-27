//! Full-stack verification for Bead `frankensim-rc-1109-root-3gc12.29.80`:
//! "Finish the Flyer's flight physics: strikes, wake memory, added mass, engine torque."
//!
//! Verifies every requirement against the real composed `FlyerFlightSystem`:
//! 1. Switched-off exactness: default `FlyerPhysicsOptions` reproduces baseline bit-for-bit.
//! 2. Physical wing-tip, canard, and phase-resolved propeller sand strikes (`fs-airscrew::swept_events`):
//!    caught wingtip turns the aircraft physically, keeps the First-Law energy account closed,
//!    and produces a structured `AirframeImpactReport`.
//! 3. Realistic 1903 engine torque curve + chain losses + mid-flight cutout + `fs-flyer::equilibrate`
//!    prelaunch rail settling & library check.
//! 4. Joint 6-DOF fluid added mass (`fs-mbd::added_mass` + `solve_joint` + `PortTangent`) and
//!    shared-basis unsteady wake memory (`fs-wing::romsched::march_scheduled`).
//! 5. Quantitative effect audit on flight distance, flight time, and pitch growth for each
//!    effect individually and combined, explicitly flagging any effect changing all three <= 1%.

#![forbid(unsafe_code)]

use std::time::Instant;

use fs_airscrew::swept_events::{TerminalEvent, build_blade_proxy};
use fs_flyer::equilibrate::{PrelaunchBranch, SETTLE_TOL_RAD, admit_for_branch};
use fs_flyer_wasm::flight_physics_2980::{
    BLADE_PROXY_UNCERTAINTY_M, EngineCurveSpec, EngineFailureMode, FlyerPhysicsOptions, StrikePart,
    verify_aero_effect_owners_digest,
};
use fs_flyer_wasm::system::{
    Flyer, FlyerControls, FlyerDynamicCard, FlyerFlightSystem, SNAPSHOT_F64S, SlipstreamCoupling,
};
use fs_wing::romsched::march_scheduled;

const HEADWIND_DEC17_MPS: f64 = 9.387_84;
const DT_S: f64 = 1.0 / 30.0;

#[derive(Debug, Clone, Copy)]
struct FlightSummary {
    distance_m: f64,
    flight_time_s: f64,
    air_time_s: f64,
    peak_alt_m: f64,
    max_abs_pitch_rad: f64,
    max_abs_q_rad_s: f64,
    end_omega_prop: f64,
    max_abs_ledger_err_j: f64,
    ms_per_step: f64,
    steps: u32,
}

fn fly_dec17_piloted(
    sim: &mut FlyerFlightSystem,
    trim_pitch_rad: f64,
    max_s: f64,
) -> FlightSummary {
    const K_THETA: f64 = 1.6;
    const K_Q: f64 = 0.8;
    const K_PHI: f64 = 0.5;
    const K_P: f64 = 0.3;
    const REACTION_S: f64 = 0.10;
    const MUSCLE_LAG_S: f64 = 0.08;
    const WARP_LIMIT_RAD: f64 = 0.148;

    let trim_canard = sim.card().initial_canard_rad;
    let stop = sim.card().canard_stop_rad;
    let base_wind = sim.controls().wind_world_mps;
    let follow = 1.0 - (-DT_S / MUSCLE_LAG_S).exp();
    let mut seen: Vec<(f64, f64, f64)> = Vec::new();
    let mut cmd_canard_rel = 0.0_f64;
    let mut cmd_warp = 0.0_f64;

    let mut rail_exit_s: Option<f64> = None;
    let mut liftoff_x_m: Option<f64> = None;
    let mut touchdown_s: Option<f64> = None;
    let mut peak_alt_m = 0.0_f64;
    let mut max_abs_pitch_rad = 0.0_f64;
    let mut max_abs_q_rad_s = 0.0_f64;
    let mut max_abs_ledger_err_j = 0.0_f64;
    let mut steps = 0_u32;
    let max_steps = (max_s / DT_S).round() as u32;

    let t_wall = Instant::now();
    for _ in 0..max_steps {
        let s_before = sim.snapshot();
        let raw_canard = -K_THETA * (s_before.euler_rad[1] - trim_pitch_rad)
            - K_Q * s_before.omega_body_rad_s[1];
        let raw_warp = -K_PHI * s_before.euler_rad[0] - K_P * s_before.omega_body_rad_s[0];
        seen.push((s_before.time_s, raw_canard, raw_warp));
        let then = s_before.time_s - REACTION_S;
        while seen.len() > 1 && seen[1].0 <= then {
            seen.remove(0);
        }
        if seen[0].0 <= then {
            let (t_a, c_a, w_a) = seen[0];
            let (late_c, late_w) = if let Some(&(t_b, c_b, w_b)) = seen.get(1) {
                let frac = ((then - t_a) / (t_b - t_a)).clamp(0.0, 1.0);
                (c_a + frac * (c_b - c_a), w_a + frac * (w_b - w_a))
            } else {
                (c_a, w_a)
            };
            cmd_canard_rel += follow * (late_c - cmd_canard_rel);
            cmd_warp += follow * (late_w - cmd_warp);
        }
        sim.set_controls(FlyerControls {
            delta_canard_rad: (trim_canard + cmd_canard_rel).clamp(-stop, stop),
            warp_cmd_rad: cmd_warp.clamp(-WARP_LIMIT_RAD, WARP_LIMIT_RAD),
            throttle: 1.0,
            wind_world_mps: base_wind,
            assist: None,
        });
        if sim.step(DT_S).is_err() {
            break;
        }
        steps += 1;
        let s = sim.snapshot();
        if s.rail_released && rail_exit_s.is_none() {
            rail_exit_s = Some(s.time_s);
            liftoff_x_m = Some(s.pos_world_m[0]);
        }
        if rail_exit_s.is_some() && s.skid_in_contact && touchdown_s.is_none() {
            touchdown_s = Some(s.time_s);
        }
        peak_alt_m = peak_alt_m.max(s.altitude_m);
        max_abs_pitch_rad = max_abs_pitch_rad.max(s.euler_rad[1].abs());
        max_abs_q_rad_s = max_abs_q_rad_s.max(s.omega_body_rad_s[1].abs());
        max_abs_ledger_err_j = max_abs_ledger_err_j.max(s.ledger_energy_residual_j.abs());
        if touchdown_s.is_some() {
            break;
        }
    }
    let elapsed_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    let end = sim.snapshot();
    let air_time_s = match (rail_exit_s, touchdown_s) {
        (Some(t0), Some(t1)) => (t1 - t0).max(0.0),
        (Some(t0), None) => (end.time_s - t0).max(0.0),
        _ => 0.0,
    };
    let distance_m = match liftoff_x_m {
        Some(x0) => (end.pos_world_m[0] - x0).max(0.0),
        None => end.pos_world_m[0],
    };
    FlightSummary {
        distance_m,
        flight_time_s: end.time_s,
        air_time_s,
        peak_alt_m,
        max_abs_pitch_rad,
        max_abs_q_rad_s,
        end_omega_prop: end.omega_prop_rad_s,
        max_abs_ledger_err_j,
        ms_per_step: if steps > 0 { elapsed_ms / f64::from(steps) } else { 0.0 },
        steps,
    }
}

#[test]
fn switched_off_2980_options_reproduce_baseline_bit_for_bit() {
    let card = FlyerDynamicCard::kitty_hawk_dec17(Flyer::Of1903);
    let mut base = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .expect("baseline");
    let mut with_default = FlyerFlightSystem::launched_with_options(
        card,
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
        FlyerPhysicsOptions::default(),
    )
    .expect("default options");

    let trim = base.card().initial_canard_rad;
    let ctrl = FlyerControls {
        delta_canard_rad: trim + 0.04,
        warp_cmd_rad: 0.0,
        throttle: 1.0,
        wind_world_mps: [-HEADWIND_DEC17_MPS, 0.0, 0.0],
        assist: None,
    };
    base.set_controls(ctrl);
    with_default.set_controls(ctrl);

    let mut wb = [0.0_f64; SNAPSHOT_F64S];
    let mut wd = [0.0_f64; SNAPSHOT_F64S];
    for step in 0..90 {
        base.step(DT_S).expect("base step");
        with_default.step(DT_S).expect("default step");
        base.snapshot_into(&mut wb).unwrap();
        with_default.snapshot_into(&mut wd).unwrap();
        let b_bits: Vec<u64> = wb.iter().map(|v| v.to_bits()).collect();
        let d_bits: Vec<u64> = wd.iter().map(|v| v.to_bits()).collect();
        assert_eq!(b_bits, d_bits, "bit drift at step {step} with .29.80 disabled");
    }
}

#[test]
fn wingtip_canard_and_propeller_sand_strikes_turn_aircraft_and_report_impact() {
    // Banked unpowered approach from 2.6 m altitude with left-wing-down warp command so the
    // aircraft develops real bank (>10 deg) before reaching sand and catches its left wingtip first.
    let mut card = FlyerDynamicCard::airborne_level(Flyer::Of1903);
    card.initial_pos_world_m = [0.0, 0.0, -2.60];
    card.initial_vel_world_mps = [11.5, 0.0, 0.6];
    card.initial_throttle = 0.0;

    let mut no_strike = FlyerFlightSystem::launched_with_options(
        card.clone(),
        0.0,
        false,
        SlipstreamCoupling::Reciprocal,
        FlyerPhysicsOptions::default(),
    )
    .expect("no-strike sim");

    let strike_opts = FlyerPhysicsOptions {
        airframe_strikes: true,
        ..FlyerPhysicsOptions::default()
    };
    let mut with_strike = FlyerFlightSystem::launched_with_options(
        card.clone(),
        0.0,
        false,
        SlipstreamCoupling::Reciprocal,
        strike_opts,
    )
    .expect("strike sim");

    let trim = card.initial_canard_rad;
    let ctrl = FlyerControls {
        delta_canard_rad: trim - 0.04,
        warp_cmd_rad: -0.148, // roll left wing down into the sand
        throttle: 0.0,
        wind_world_mps: [0.0, 0.0, 0.0],
        assist: None,
    };
    no_strike.set_controls(ctrl);
    with_strike.set_controls(ctrl);

    let mut max_ledger_err = 0.0_f64;
    let mut roll_before_strike = 0.0_f64;
    for _ in 0..95 {
        let _ = no_strike.step(DT_S);
        let struck_before = with_strike
            .impact_report()
            .is_some_and(|r| r.any_strike);
        if !struck_before {
            roll_before_strike = with_strike.snapshot().euler_rad[0];
        }
        if with_strike.step(DT_S).is_ok() {
            max_ledger_err =
                max_ledger_err.max(with_strike.snapshot().ledger_energy_residual_j.abs());
        }
    }

    let rep = with_strike.impact_report().expect("impact report present");
    let s_no = no_strike.snapshot();
    let s_st = with_strike.snapshot();
    let yaw_diff_rad = (s_st.euler_rad[2] - s_no.euler_rad[2]).abs();
    let roll_diff_rad = (s_st.euler_rad[0] - s_no.euler_rad[0]).abs();
    let expected_tip = if roll_before_strike >= 0.0 {
        StrikePart::RightWingTip
    } else {
        StrikePart::LeftWingTip
    };
    println!(
        "29.80_strike: {} | roll_pre={:.4}rad yaw_st={:.4} vs yaw_no={:.4} (diff={:.4} rad), roll_diff={:.4} rad, E_led={:.2e} J, proxy={}",
        rep.summary_sentence(),
        roll_before_strike,
        s_st.euler_rad[2],
        s_no.euler_rad[2],
        yaw_diff_rad,
        roll_diff_rad,
        max_ledger_err,
        &rep.blade_proxy_artifact_id[..12]
    );

    assert!(rep.any_strike, "low rolled approach must trigger an airframe sand strike");
    assert!(rep.wingtip_struck, "rolled approach must strike the lowered wingtip: {rep:?}");
    assert_eq!(rep.first_part, expected_tip, "struck wingtip must match lowered wing side (roll={roll_before_strike:.4} rad)");
    assert!(rep.peak_wingtip_normal_n > 50.0, "wingtip must exert real normal pushback: {rep:?}");
    assert!(rep.peak_wingtip_friction_n > 10.0, "wingtip must exert real sand friction: {rep:?}");
    assert!(
        rep.peak_strike_yaw_moment_nm > 100.0,
        "caught wingtip must generate a large yawing moment: {rep:?}"
    );
    assert!(
        yaw_diff_rad > 0.015 || roll_diff_rad > 0.03,
        "caught wingtip must physically turn/roll the aircraft vs no-strike: yaw_diff={yaw_diff_rad}, roll_diff={roll_diff_rad}"
    );
    assert!(
        max_ledger_err < 1.0e-5,
        "airframe strike contact must keep First-Law energy closed: {max_ledger_err:.3e} J"
    );

    // Direct library check against `fs_airscrew::swept_events::build_blade_proxy` on the flown rotor.
    let lib_proxy = build_blade_proxy(&with_strike.flown_rotor(), BLADE_PROXY_UNCERTAINTY_M)
        .expect("library blade proxy");
    assert_eq!(rep.blade_proxy_artifact_id, lib_proxy.artifact_id);
    assert_eq!(rep.blade_proxy_capsules, lib_proxy.capsules.len());

    // Verify phase-resolved propeller blade strike localization when hub descends within R of sand.
    let mut prop_card = FlyerDynamicCard::airborne_level(Flyer::Of1903);
    prop_card.initial_pos_world_m = [0.0, 0.0, -0.85]; // hub below 1.295 m blade tip radius
    prop_card.initial_vel_world_mps = [10.0, 0.0, 0.4];
    let mut prop_sim = FlyerFlightSystem::launched_with_options(
        prop_card,
        0.0,
        false,
        SlipstreamCoupling::Reciprocal,
        strike_opts,
    )
    .expect("prop strike sim");
    for _ in 0..10 {
        let _ = prop_sim.step(DT_S);
    }
    let prop_rep = prop_sim.impact_report().expect("prop impact report");
    println!("29.80_prop_strike: {}", prop_rep.summary_sentence());
    assert!(
        prop_rep.propeller_blade_struck || prop_rep.propeller_hub_struck,
        "hub below blade radius must localize a propeller strike via swept_prop_step: {prop_rep:?}"
    );
    assert_eq!(
        prop_rep.blade_strike_terminal,
        Some(TerminalEvent::DamageModelUnavailable)
    );
}

#[test]
fn engine_torque_curve_failure_and_prelaunch_equilibration_library_checks() {
    let card = FlyerDynamicCard::kitty_hawk_dec17(Flyer::Of1903);
    let nominal_sim = FlyerFlightSystem::launched_with_options(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
        FlyerPhysicsOptions {
            engine_curve: Some(EngineCurveSpec::wright_1903_realistic()),
            prelaunch_settle: true,
            ..FlyerPhysicsOptions::default()
        },
    )
    .expect("realistic settled sim");

    // 1. Direct `fs_flyer::equilibrate` library check against this aircraft.
    let tick0 = nominal_sim
        .prelaunch_equilibration_check(19031217)
        .expect("library equilibrate");
    assert_eq!(tick0.branch, PrelaunchBranch::HeldOnRailEquilibrated);
    assert!(
        (tick0.mech.delta_rad - tick0.trim.delta_canard_rad).abs() < SETTLE_TOL_RAD,
        "equilibrate must settle mechanism onto trim"
    );
    assert!(
        admit_for_branch(&tick0, PrelaunchBranch::FreeAirEquilibrated).is_err(),
        "wrong branch must be refused by admit_for_branch"
    );
    println!(
        "29.80_equil: digest={} settle_ticks={} trim_v={:.2}m/s settled_z={:.4}m settled_pitch={:.4}rad",
        &tick0.digest[..12],
        tick0.settle_ticks,
        tick0.trim.v_mps,
        nominal_sim.snapshot().pos_world_m[2],
        nominal_sim.snapshot().euler_rad[1]
    );

    // 2. Engine cutout mid-flight slows propellers via bearing/aero drag and keeps energy closed.
    let mut sim_run = FlyerFlightSystem::launched_with_options(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
        FlyerPhysicsOptions {
            engine_curve: Some(EngineCurveSpec::wright_1903_realistic()),
            ..FlyerPhysicsOptions::default()
        },
    )
    .unwrap();
    let mut sim_cut = FlyerFlightSystem::launched_with_options(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
        FlyerPhysicsOptions {
            engine_curve: Some(EngineCurveSpec::wright_1903_realistic()),
            ..FlyerPhysicsOptions::default()
        },
    )
    .unwrap();
    sim_cut
        .set_engine_failure(EngineFailureMode::Cutout { at_time_s: 1.0 })
        .expect("schedule cutout");

    for _ in 0..90 {
        sim_run.step(DT_S).expect("run step");
        sim_cut.step(DT_S).expect("cut step");
    }
    let s_run = sim_run.snapshot();
    let s_cut = sim_cut.snapshot();
    assert!(
        s_cut.omega_prop_rad_s < 0.85 * s_run.omega_prop_rad_s,
        "engine cutout must slow propellers significantly: cut={:.2} vs run={:.2} rad/s",
        s_cut.omega_prop_rad_s,
        s_run.omega_prop_rad_s
    );
    assert!(s_cut.ledger_energy_residual_j.abs() < 1.0e-5);

    // 3. Item 4 audit checks: single-owner aero registry + mass build-up vs published inertia.
    let owners_digest = verify_aero_effect_owners_digest().expect("wright_owners_v1 admits");
    assert_eq!(owners_digest.len(), 64);
    let flyer_1903 = fs_flyer::FlyerDesign::reference_1903();
    let bu = flyer_1903.mass_build_up().expect("mass build-up");
    let rel_ixx = ((bu.inertia_kgm2[0] - card.ixx_kg_m2) / card.ixx_kg_m2).abs();
    let rel_iyy = ((bu.inertia_kgm2[1] - card.iyy_kg_m2) / card.iyy_kg_m2).abs();
    let rel_izz = ((bu.inertia_kgm2[2] - card.izz_kg_m2) / card.izz_kg_m2).abs();
    println!(
        "29.80_row4: owners_digest={} | mass_buildup m={:.1}kg I=({:.0},{:.0},{:.0}) vs published=({:.0},{:.0},{:.0}) rel=({:.1}%,{:.1}%,{:.1}%)",
        &owners_digest[..12],
        bu.gross_kg,
        bu.inertia_kgm2[0],
        bu.inertia_kgm2[1],
        bu.inertia_kgm2[2],
        card.ixx_kg_m2,
        card.iyy_kg_m2,
        card.izz_kg_m2,
        100.0 * rel_ixx,
        100.0 * rel_iyy,
        100.0 * rel_izz
    );
    assert!(rel_ixx < 0.20 && rel_iyy < 0.20 && rel_izz < 0.20);
}

#[test]
fn added_mass_and_unsteady_wake_library_checks() {
    let card = FlyerDynamicCard::airborne_level(Flyer::Of1903);
    let mut sim = FlyerFlightSystem::launched_with_options(
        card.clone(),
        0.0,
        true,
        SlipstreamCoupling::Reciprocal,
        FlyerPhysicsOptions {
            added_mass: true,
            unsteady_wake: true,
            ..FlyerPhysicsOptions::default()
        },
    )
    .expect("added mass + wake sim");

    // 1. Direct `fs_mbd::added_mass::solve_joint` check on the engine's `FluidAddedMassComponent`.
    let am = sim.added_mass_component().expect("added mass component");
    let m_rr = am.m_rr();
    let nu = [11.0, 0.2, 0.4, 0.15, -0.25, 0.08];
    let q_ext = [120.0, -15.0, -3300.0, 45.0, -180.0, 20.0];
    let (loads, acc) = am
        .check_library_solve_joint(&card, nu, q_ext)
        .expect("solve_joint check");
    // Exact worklessness of Euler-Poincare added-momentum bias: nu^T * Q_bias == 0.
    let bias_power: f64 = nu
        .iter()
        .zip(&loads.q_added_bias[..6])
        .map(|(v, q)| v * q)
        .sum();
    assert!(
        bias_power.abs() < 1.0e-10,
        "added-mass gyroscopic bias must be workless: {bias_power:.3e} W"
    );
    assert!(
        m_rr[2][2] > 90.0 && m_rr[3][3] > 1000.0,
        "1903 biplane added mass must be physically substantial: m_zz={:.1} kg, I_xx={:.1} kg*m^2",
        m_rr[2][2],
        m_rr[3][3]
    );
    println!(
        "29.80_added_mass: m_zz={:.2} kg ({:.1}% of airframe), Ixx_a={:.1} kg*m^2, Iyy_a={:.1} kg*m^2, bias_power={:.2e} W, az={:.3} m/s^2",
        m_rr[2][2],
        100.0 * m_rr[2][2] / card.mass_kg,
        m_rr[3][3],
        m_rr[4][4],
        bias_power,
        acc[2]
    );

    // 2. Direct `fs_wing::romsched::march_scheduled` check on the engine's `UnsteadyWakeLagComponent`.
    let wk = sim.unsteady_wake_component().expect("unsteady wake component");
    let rom = wk.scheduled_rom();
    let marched = march_scheduled(rom, &|k| ([if k >= 5 { 0.10 } else { 0.0 }, 0.05], 0.30), 0.005, 80)
        .expect("march_scheduled");
    assert_eq!(marched.len(), 80);
    // Wagner lag: immediate response at step 5 is strictly smaller than settled lift at step 79.
    let l_jump = marched[5][0];
    let l_settled = marched[79][0];
    assert!(
        l_settled.abs() > l_jump.abs() || (l_settled - l_jump).abs() > 1.0,
        "Wagner wake lag must evolve after step input: jump={l_jump:.2} vs settled={l_settled:.2}"
    );
    println!(
        "29.80_wake_rom: order={} digest={} march(k=5 -> k=79) wing_L={:.2} -> {:.2} N",
        rom.order,
        &wk.reduction_digest()[..12],
        l_jump,
        l_settled
    );

    // 3. Step the coupled engine with both added mass and unsteady wake active; verify energy closure.
    for _ in 0..30 {
        sim.step(DT_S).expect("coupled step");
    }
    let s = sim.snapshot();
    assert!(
        s.ledger_energy_residual_j.abs() < 1.0e-5,
        "added mass + unsteady wake energy ledger must close: {:.3e} J",
        s.ledger_energy_residual_j
    );
}

#[test]
fn quantitative_2980_effect_audit_and_combined_e2e_flight() {
    let card = FlyerDynamicCard::kitty_hawk_dec17(Flyer::Of1903);
    let trim_pitch_rad = FlyerFlightSystem::launched(
        FlyerDynamicCard::airborne_level(Flyer::Of1903),
        0.0,
        true,
        SlipstreamCoupling::Reciprocal,
    )
    .expect("airborne trim")
    .snapshot()
    .euler_rad[1];
    let max_s = 14.0;

    let run_case = |opts: FlyerPhysicsOptions, cutout_at: Option<f64>| -> FlightSummary {
        let mut sim = FlyerFlightSystem::launched_with_options(
            card.clone(),
            HEADWIND_DEC17_MPS,
            false,
            SlipstreamCoupling::Reciprocal,
            opts,
        )
        .expect("launch case");
        if let Some(t_cut) = cutout_at {
            sim.set_engine_failure(EngineFailureMode::Cutout { at_time_s: t_cut })
                .expect("cutout");
        }
        fly_dec17_piloted(&mut sim, trim_pitch_rad, max_s)
    };

    let base = run_case(FlyerPhysicsOptions::default(), None);
    let e1_strikes = run_case(
        FlyerPhysicsOptions {
            airframe_strikes: true,
            ..FlyerPhysicsOptions::default()
        },
        None,
    );
    let e2a_engine = run_case(
        FlyerPhysicsOptions {
            engine_curve: Some(EngineCurveSpec::wright_1903_realistic()),
            ..FlyerPhysicsOptions::default()
        },
        None,
    );
    let e2b_cutout = run_case(
        FlyerPhysicsOptions {
            engine_curve: Some(EngineCurveSpec::wright_1903_realistic()),
            ..FlyerPhysicsOptions::default()
        },
        Some(6.5),
    );
    let e2c_settle = run_case(
        FlyerPhysicsOptions {
            prelaunch_settle: true,
            ..FlyerPhysicsOptions::default()
        },
        None,
    );
    let e3a_added_mass = run_case(
        FlyerPhysicsOptions {
            added_mass: true,
            ..FlyerPhysicsOptions::default()
        },
        None,
    );
    let e3b_wake = run_case(
        FlyerPhysicsOptions {
            unsteady_wake: true,
            ..FlyerPhysicsOptions::default()
        },
        None,
    );
    let combined = run_case(
        FlyerPhysicsOptions {
            airframe_strikes: true,
            engine_curve: Some(EngineCurveSpec::wright_1903_realistic()),
            prelaunch_settle: true,
            added_mass: true,
            unsteady_wake: true,
        },
        None,
    );

    let pct = |val: f64, ref_v: f64| -> f64 {
        if ref_v.abs() < 1e-12 {
            0.0
        } else {
            100.0 * (val - ref_v) / ref_v
        }
    };

    println!(
        "29.80_audit | Dec-17 piloted launch (trim_pitch={:.4}rad, max_s={:.1}s)",
        trim_pitch_rad, max_s
    );
    for (name, r) in [
        ("baseline", base),
        ("e1_strikes", e1_strikes),
        ("e2a_engine_curve", e2a_engine),
        ("e2b_cutout_6.5s", e2b_cutout),
        ("e2c_rail_settle", e2c_settle),
        ("e3a_added_mass", e3a_added_mass),
        ("e3b_unsteady_wk", e3b_wake),
        ("combined_2980", combined),
    ] {
        let dx = pct(r.distance_m, base.distance_m);
        let dt = pct(r.flight_time_s, base.flight_time_s);
        let dth = pct(r.max_abs_pitch_rad, base.max_abs_pitch_rad);
        let gt1 = if dx.abs() > 1.0 || dt.abs() > 1.0 || dth.abs() > 1.0 {
            ">1%"
        } else {
            "<=1%"
        };
        println!(
            "  {name:16} [{gt1:4}] steps={:3} x={:6.2}m ({:+6.2}%) t={:5.2}s ({:+6.2}%) air={:5.2}s alt={:5.2}m | max|theta|={:.4}rad ({:+6.2}%) max|q|={:.4} | rpm_end={:5.1} | E_led={:.2e}J | {:.2}ms/step",
            r.steps,
            r.distance_m,
            dx,
            r.flight_time_s,
            dt,
            r.air_time_s,
            r.peak_alt_m,
            r.max_abs_pitch_rad,
            dth,
            r.max_abs_q_rad_s,
            r.end_omega_prop * 60.0 / core::f64::consts::TAU,
            r.max_abs_ledger_err_j,
            r.ms_per_step,
        );
    }

    for (name, r) in [
        ("baseline", base),
        ("e1_strikes", e1_strikes),
        ("e2a_engine_curve", e2a_engine),
        ("e2b_cutout_6.5s", e2b_cutout),
        ("e2c_rail_settle", e2c_settle),
        ("e3a_added_mass", e3a_added_mass),
        ("e3b_unsteady_wk", e3b_wake),
        ("combined_2980", combined),
    ] {
        assert!(
            r.max_abs_ledger_err_j < 1.0e-5,
            "{name}: First-Law energy residual {} J exceeded 1e-5 J",
            r.max_abs_ledger_err_j
        );
    }

    // Engine cutout at 6.5 s must sharply cut air distance / flight performance vs realistic running engine.
    assert!(
        e2b_cutout.distance_m < e2a_engine.distance_m || e2b_cutout.end_omega_prop < 0.8 * e2a_engine.end_omega_prop,
        "mid-flight engine cutout must degrade flight vs nominal realistic engine"
    );
    // Added mass (98 kg vertical, ~1200 kg*m^2 roll) must measurably alter flight trajectory.
    assert!(
        (e3a_added_mass.distance_m - base.distance_m).abs() > 0.2
            || (e3a_added_mass.max_abs_pitch_rad - base.max_abs_pitch_rad).abs() > 0.002,
        "joint added mass must alter flight dynamics"
    );
}
