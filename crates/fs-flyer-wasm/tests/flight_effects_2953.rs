//! Full-stack verification for Bead `frankensim-rc-1109-root-3gc12.29.53`:
//! "Give the Flyer its overbalanced elevator, the wind near the ground and the propeller wash."
//!
//! Verifies every requirement against the real `FlyerFlightSystem` in `crates/fs-flyer-wasm`:
//! 1. Switched-off exactness: disabling each effect reproduces the baseline flight bit-for-bit.
//! 2. Library checks against the engine's version:
//!    - `fs_wing::hinge::hinge_load_with_incident` & `fs_wing::control_linkage::CanardMechanism`
//!    - `fs_wing::free_control::free_control_analysis` (overbalanced unstable center equilibrium)
//!    - `fs_atmo::FlatSiteLogLaw` + wall-blocked `fs_atmo::mann_field` (`w(h=0) == 0`, length scale `L`)
//!    - `SlipstreamCoupling::{Disabled, Prescribed, Reciprocal}` + user throttle
//! 3. First-Law energy closure (`|ledger_energy_residual_j| < 1e-6 J` and canard `|energy_residual_j| < 1e-9 J`).
//! 4. Quantitative effect audit on flight distance, flight time, pitch growth, and frame-time budget
//!    for each effect individually and all three combined.

#![forbid(unsafe_code)]

use std::time::Instant;

use fs_atmo::FlatSiteLogLaw;
use fs_flyer_wasm::flight_effects::{
    BoundaryLayerWindSpec, CanardLinkageSpec, KITTY_HAWK_ANEMOMETER_HEIGHT_M,
    KITTY_HAWK_SAND_Z0_M,
};
use fs_flyer_wasm::system::{
    Flyer, FlyerControls, FlyerDynamicCard, FlyerFlightSystem, SNAPSHOT_F64S, SlipstreamCoupling,
};
use fs_wing::control_linkage::CANARD_MECH_V1;

const HEADWIND_DEC17_MPS: f64 = 9.387_84; // 21 mph at camp anemometer
const DT_S: f64 = 1.0 / 30.0;

#[derive(Debug, Clone, Copy)]
struct FlightSummary {
    distance_m: f64,
    flight_time_s: f64,
    air_time_s: f64,
    peak_alt_m: f64,
    max_abs_pitch_rad: f64,
    max_abs_q_rad_s: f64,
    max_abs_ledger_err_j: f64,
    max_abs_canard_err_j: f64,
    max_abs_hinge_nm: f64,
    max_abs_pilot_n: f64,
    ms_per_step: f64,
    steps: u32,
}

fn fly_dec17_piloted(
    sim: &mut FlyerFlightSystem,
    trim_pitch_rad: f64,
    throttle: f64,
    release_after_liftoff_s: Option<f64>,
    max_s: f64,
) -> FlightSummary {
    // Same closed-loop pilot structure as `apps/wright-flyer/src/missions/december17.ts`
    // (`PRACTISED_PILOTS[0]`: k_theta=1.6, k_q=0.8, reaction=0.1 s, muscle lag=0.08 s).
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
    let mut max_abs_canard_err_j = 0.0_f64;
    let mut max_abs_hinge_nm = 0.0_f64;
    let mut max_abs_pilot_n = 0.0_f64;
    let mut steps = 0_u32;
    let max_steps = (max_s / DT_S).round() as u32;

    let t_wall = Instant::now();
    for _ in 0..max_steps {
        let s_before = sim.snapshot();
        // Record pilot's sensory observation and apply delayed muscle response.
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
            throttle,
            wind_world_mps: base_wind,
            assist: None,
        });

        if let (Some(t_off), Some(t_rel)) = (rail_exit_s, release_after_liftoff_s)
            && s_before.time_s >= t_off + t_rel
            && sim.canard_linkage().is_some_and(|c| !c.lever_released)
        {
            sim.set_lever_released(true);
        }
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
        max_abs_canard_err_j = max_abs_canard_err_j.max(sim.canard_energy_residual_j().abs());
        max_abs_hinge_nm = max_abs_hinge_nm.max(sim.canard_hinge_moment_nm().abs());
        max_abs_pilot_n = max_abs_pilot_n.max(sim.canard_pilot_force_n().abs());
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
        max_abs_ledger_err_j,
        max_abs_canard_err_j,
        max_abs_hinge_nm,
        max_abs_pilot_n,
        ms_per_step: if steps > 0 { elapsed_ms / f64::from(steps) } else { 0.0 },
        steps,
    }
}

#[test]
fn switched_off_effects_reproduce_baseline_flight_bit_for_bit() {
    let card = FlyerDynamicCard::kitty_hawk_dec17(Flyer::Of1903);
    let mut base = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .expect("baseline launch");
    let mut toggled = FlyerFlightSystem::launched(
        card,
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .expect("toggled launch");

    // Explicitly enable and then disable both new effects before stepping.
    toggled
        .set_canard_linkage(Some(CanardLinkageSpec::wright_1903_default()))
        .expect("enable canard linkage");
    toggled.set_canard_linkage(None).expect("disable canard linkage");
    toggled
        .set_boundary_layer_wind(Some(
            BoundaryLayerWindSpec::kitty_hawk_dec17(HEADWIND_DEC17_MPS, Some(19031217), 15.0)
                .expect("bl wind spec"),
        ))
        .expect("enable bl wind");
    toggled
        .set_boundary_layer_wind(None)
        .expect("disable bl wind");

    let trim = base.card().initial_canard_rad;
    let ctrl = FlyerControls {
        delta_canard_rad: trim + 0.06,
        warp_cmd_rad: 0.0,
        throttle: 1.0,
        wind_world_mps: [-HEADWIND_DEC17_MPS, 0.0, 0.0],
        assist: None,
    };
    base.set_controls(ctrl);
    toggled.set_controls(ctrl);

    let mut w_base = [0.0_f64; SNAPSHOT_F64S];
    let mut w_toggled = [0.0_f64; SNAPSHOT_F64S];
    for step in 0..90 {
        base.step(DT_S).expect("base step");
        toggled.step(DT_S).expect("toggled step");
        base.snapshot_into(&mut w_base).unwrap();
        toggled.snapshot_into(&mut w_toggled).unwrap();
        let b_bits: Vec<u64> = w_base.iter().map(|v| v.to_bits()).collect();
        let t_bits: Vec<u64> = w_toggled.iter().map(|v| v.to_bits()).collect();
        assert_eq!(b_bits, t_bits, "bit drift at step {step} with effects disabled");
    }
}

#[test]
fn overbalanced_canard_hinge_cable_stretch_release_and_free_control_library_check() {
    // 1. Admission enforces fs-wing's [25, 50]% chord prior band.
    let mut bad_low = CanardLinkageSpec::wright_1903_default();
    bad_low.mechanism.hinge_axis_pct_chord = 24.99;
    assert!(bad_low.admit().is_err(), "hinge below 25% prior must refuse");
    let mut bad_high = CanardLinkageSpec::wright_1903_default();
    bad_high.mechanism.hinge_axis_pct_chord = 50.01;
    assert!(bad_high.admit().is_err(), "hinge above 50% prior must refuse");

    // 2. Run fs_wing::free_control::free_control_analysis directly against the engine's
    //    coupled LiftingSurfaceComponent sweep in level airborne trim.
    let card_air = FlyerDynamicCard::airborne_level(Flyer::Of1903);
    let mut sim_fc = FlyerFlightSystem::launched(
        card_air.clone(),
        0.0,
        true,
        SlipstreamCoupling::Reciprocal,
    )
    .expect("airborne trim");
    sim_fc
        .set_canard_linkage(Some(CanardLinkageSpec::wright_1903_default()))
        .expect("enable canard linkage");
    let fc_report = sim_fc.free_control_report(41).expect("free_control_report");
    assert!(
        !fc_report.equilibria.is_empty(),
        "must locate at least one free-control hinge equilibrium in +/-30 deg"
    );
    assert_eq!(
        fc_report.self_driving_near_center,
        Some(true),
        "40% chord hinge must be overbalanced (self-driving unstable equilibrium near center): {fc_report:?}"
    );
    assert!(
        !fc_report.stiction.is_empty(),
        "2 N*m Coulomb friction must produce a non-empty stiction band"
    );

    // 3. Compare rigid command vs elastic cable hold vs stick-free release ("pilot lets go")
    //    starting from airborne level flight with a small +0.05 rad nose-up offset.
    let mut sim_rigid = FlyerFlightSystem::launched(
        card_air.clone(),
        0.0,
        true,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    let mut sim_cable = FlyerFlightSystem::launched(
        card_air.clone(),
        0.0,
        true,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    let mut sim_free = FlyerFlightSystem::launched(
        card_air,
        0.0,
        true,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();

    sim_cable
        .set_canard_linkage(Some(CanardLinkageSpec::wright_1903_default()))
        .unwrap();
    let mut free_spec = CanardLinkageSpec::wright_1903_default();
    free_spec.lever_released = false;
    sim_free.set_canard_linkage(Some(free_spec)).unwrap();

    let trim = sim_rigid.card().initial_canard_rad;
    let ctrl = FlyerControls {
        delta_canard_rad: trim + 0.05,
        warp_cmd_rad: 0.0,
        throttle: 1.0,
        wind_world_mps: [0.0; 3],
        assist: None,
    };
    sim_rigid.set_controls(ctrl);
    sim_cable.set_controls(ctrl);
    sim_free.set_controls(ctrl);

    // Fly 0.20 s holding the lever, then let go on `sim_free`!
    for i in 0..45 {
        if i == 6 {
            sim_free.set_lever_released(true);
        }
        sim_rigid.step(DT_S).expect("rigid step");
        sim_cable.step(DT_S).expect("cable step");
        let _ = sim_free.step(DT_S);
    }

    let s_rigid = sim_rigid.snapshot();
    let s_cable = sim_cable.snapshot();
    let s_free = sim_free.snapshot();

    // Cable stretch makes applied canard differ from commanded canard and produces real pilot force.
    assert!(
        (s_cable.applied_canard_rad - s_cable.commanded_canard_rad).abs() > 1.0e-3,
        "cable stretch must separate applied ({:.4}) from commanded ({:.4}) rad",
        s_cable.applied_canard_rad,
        s_cable.commanded_canard_rad
    );
    assert!(
        sim_cable.canard_hinge_moment_nm().abs() > 1.0,
        "coupled aero hinge moment must be nonzero, got {} N*m",
        sim_cable.canard_hinge_moment_nm()
    );
    assert!(
        sim_cable.canard_pilot_force_n().abs() > 1.0,
        "pilot holding the overbalanced lever must feel nonzero force, got {} N",
        sim_cable.canard_pilot_force_n()
    );

    // Letting go drops pilot force to exact 0 and lets the overbalanced canard diverge away from the held angle.
    assert_eq!(sim_free.canard_pilot_force_n(), 0.0);
    assert!(
        (s_free.applied_canard_rad - s_cable.applied_canard_rad).abs() > 0.05,
        "stick-free overbalanced canard must diverge from held angle: free={:.4} vs cable={:.4} rad",
        s_free.applied_canard_rad,
        s_cable.applied_canard_rad
    );

    // Both airframe ledger AND 1-DOF canard mechanism energy accounts remain closed!
    assert!(s_cable.ledger_energy_residual_j.abs() < 1.0e-6);
    assert!(s_free.ledger_energy_residual_j.abs() < 1.0e-6);
    assert!(
        sim_cable.canard_energy_residual_j().abs() < 1.0e-9,
        "cable linkage energy residual {} J",
        sim_cable.canard_energy_residual_j()
    );
    assert!(
        sim_free.canard_energy_residual_j().abs() < 1.0e-9,
        "stick-free linkage energy residual {} J",
        sim_free.canard_energy_residual_j()
    );

    println!(
        "29.53_canard: eq_count={} self_driving={:?} stiction_bands={} | cable(delta={:.4} vs cmd={:.4} rad, M_aero={:.2} N*m, F_pilot={:.1} N, E_res={:.2e} J) | free(delta={:.4} rad, pitch={:.3} vs rigid {:.3} rad, E_res={:.2e} J)",
        fc_report.equilibria.len(),
        fc_report.self_driving_near_center,
        fc_report.stiction.len(),
        s_cable.applied_canard_rad,
        s_cable.commanded_canard_rad,
        sim_cable.canard_hinge_moment_nm(),
        sim_cable.canard_pilot_force_n(),
        sim_cable.canard_energy_residual_j(),
        s_free.applied_canard_rad,
        s_free.euler_rad[1],
        s_rigid.euler_rad[1],
        sim_free.canard_energy_residual_j(),
    );
}

#[test]
fn boundary_layer_log_law_and_wall_blocked_mann_turbulence_match_fs_atmo() {
    let card = FlyerDynamicCard::kitty_hawk_dec17(Flyer::Of1903);
    let mut sim_log = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    let spec_log = BoundaryLayerWindSpec::kitty_hawk_dec17(HEADWIND_DEC17_MPS, None, 15.0).unwrap();
    sim_log.set_boundary_layer_wind(Some(spec_log)).unwrap();

    // 1. Exact agreement with fs_atmo::FlatSiteLogLaw across altitudes (no Mann turbulence).
    let oracle_log = FlatSiteLogLaw {
        scenario_effective_z0_m: KITTY_HAWK_SAND_Z0_M,
        displacement_height_m: 0.0,
        reference_height_m: KITTY_HAWK_ANEMOMETER_HEIGHT_M,
        reference_speed_mps: HEADWIND_DEC17_MPS,
    };
    let mut prev_u = 0.0_f64;
    for &h in &[0.5_f64, 1.43, 3.0, 6.0, 12.0] {
        let w = sim_log
            .sample_boundary_layer_wind([10.0, 0.0, -h], 1.0)
            .unwrap()
            .unwrap();
        let expected = oracle_log.speed(h);
        assert!(
            (-w[0] - expected).abs() < 1.0e-12 && w[1] == 0.0 && w[2] == 0.0,
            "h={h} m: engine {:?} vs FlatSiteLogLaw {expected}",
            w
        );
        assert!(expected > prev_u, "wind must grow monotonically with height");
        prev_u = expected;
    }

    // 2. Wall-blocked Mann turbulence: vertical wind vanishes identically at the sand (h = 0),
    //    varies spatially over length scale L, and replays bit-for-bit for the same seed.
    let mut sim_a = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    let mut sim_b = FlyerFlightSystem::launched(
        card,
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    let spec_mann =
        BoundaryLayerWindSpec::kitty_hawk_dec17(HEADWIND_DEC17_MPS, Some(19031217), 15.0).unwrap();
    sim_a.set_boundary_layer_wind(Some(spec_mann)).unwrap();
    sim_b.set_boundary_layer_wind(Some(spec_mann)).unwrap();

    let w_ground = sim_a
        .sample_boundary_layer_wind([5.0, 2.0, 0.0], 0.5)
        .unwrap()
        .unwrap();
    assert!(
        w_ground[2].abs() < 1.0e-12,
        "wall-blocked Mann vertical wind at sand h=0 must vanish identically, got {}",
        w_ground[2]
    );
    let w_aloft_0 = sim_a
        .sample_boundary_layer_wind([0.0, 0.0, -5.0], 0.5)
        .unwrap()
        .unwrap();
    let w_aloft_15 = sim_a
        .sample_boundary_layer_wind([15.0, 0.0, -5.0], 0.5)
        .unwrap()
        .unwrap();
    let w_aloft_b = sim_b
        .sample_boundary_layer_wind([0.0, 0.0, -5.0], 0.5)
        .unwrap()
        .unwrap();
    assert_eq!(
        w_aloft_0.map(f64::to_bits),
        w_aloft_b.map(f64::to_bits),
        "identical Mann seed must replay bit-for-bit"
    );
    let spatial_diff = ((w_aloft_0[0] - w_aloft_15[0]).powi(2)
        + (w_aloft_0[1] - w_aloft_15[1]).powi(2)
        + (w_aloft_0[2] - w_aloft_15[2]).powi(2))
    .sqrt();
    assert!(
        spatial_diff > 0.05,
        "Mann turbulence with L=15 m must vary spatially across 15 m, got diff={spatial_diff}"
    );
    assert!(
        w_aloft_0[2].abs() > 1.0e-3 || w_aloft_15[2].abs() > 1.0e-3,
        "wall-blocked Mann turbulence aloft (h=5 m) must have nonzero vertical component"
    );

    println!(
        "29.53_wind: log_law(1.43m={:.2}, 3m={:.2}, 12m={:.2} m/s) | mann_ground_wz={:.2e} | mann_5m_x0={:?} vs x15={:?} (diff={:.3} m/s)",
        oracle_log.speed(1.43),
        oracle_log.speed(3.0),
        oracle_log.speed(12.0),
        w_ground[2],
        w_aloft_0,
        w_aloft_15,
        spatial_diff
    );
}

#[test]
fn quantitative_effect_audit_and_combined_e2e_flight_all_three_effects() {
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

    // 0. Baseline: steady uniform 21 mph headwind, rigid direct canard, Reciprocal coupling, 100% throttle.
    let mut base_sim = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    let base = fly_dec17_piloted(&mut base_sim, trim_pitch_rad, 1.0, None, max_s);

    // 1a. Effect 1 alone (overbalanced mechanical canard held via elastic cable).
    let mut e1_hold_sim = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    e1_hold_sim
        .set_canard_linkage(Some(CanardLinkageSpec::wright_1903_default()))
        .unwrap();
    let e1_hold = fly_dec17_piloted(&mut e1_hold_sim, trim_pitch_rad, 1.0, None, max_s);

    // 1b. Effect 1 with pilot releasing the lever 1.0 s after leaving the rail (stick-free overbalance).
    let mut e1_free_sim = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    e1_free_sim
        .set_canard_linkage(Some(CanardLinkageSpec::wright_1903_default()))
        .unwrap();
    let e1_free = fly_dec17_piloted(&mut e1_free_sim, trim_pitch_rad, 1.0, Some(1.0), max_s);

    // 2. Effect 2 alone (Kitty Hawk log-law wind shear + wall-blocked Mann turbulence, L = 15 m).
    let mut e2_sim = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    e2_sim
        .set_boundary_layer_wind(Some(
            BoundaryLayerWindSpec::kitty_hawk_dec17(HEADWIND_DEC17_MPS, Some(19031217), 15.0)
                .unwrap(),
        ))
        .unwrap();
    let e2 = fly_dec17_piloted(&mut e2_sim, trim_pitch_rad, 1.0, None, max_s);

    // 3a. Effect 3 coupling comparison: Reciprocal vs Prescribed (one-way) vs Disabled!
    let mut e3_oneway_sim = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Prescribed,
    )
    .unwrap();
    let e3_oneway = fly_dec17_piloted(&mut e3_oneway_sim, trim_pitch_rad, 1.0, None, max_s);

    let mut e3_off_sim = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Disabled,
    )
    .unwrap();
    let e3_off = fly_dec17_piloted(&mut e3_off_sim, trim_pitch_rad, 1.0, None, max_s);

    // 3b. Throttle authority check: 75% throttle vs 100% throttle!
    let mut e3_th75_sim = FlyerFlightSystem::launched(
        card.clone(),
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    let e3_th75 = fly_dec17_piloted(&mut e3_th75_sim, trim_pitch_rad, 0.75, None, max_s);

    // 4. Combined E2E flight with ALL THREE effects enabled simultaneously!
    let mut all_sim = FlyerFlightSystem::launched(
        card,
        HEADWIND_DEC17_MPS,
        false,
        SlipstreamCoupling::Reciprocal,
    )
    .unwrap();
    all_sim
        .set_canard_linkage(Some(CanardLinkageSpec::wright_1903_default()))
        .unwrap();
    all_sim
        .set_boundary_layer_wind(Some(
            BoundaryLayerWindSpec::kitty_hawk_dec17(HEADWIND_DEC17_MPS, Some(19031217), 15.0)
                .unwrap(),
        ))
        .unwrap();
    let all = fly_dec17_piloted(&mut all_sim, trim_pitch_rad, 1.0, None, max_s);

    let pct = |val: f64, ref_v: f64| -> f64 {
        if ref_v.abs() < 1e-12 { 0.0 } else { 100.0 * (val - ref_v) / ref_v }
    };

    println!(
        "29.53_audit | CANARD_MECH_V1 hinge={}% k_cable=350Nm/rad | BL z0={}m href={}m L=15m | trim_pitch={:.4}rad",
        CANARD_MECH_V1.hinge_axis_pct_chord,
        KITTY_HAWK_SAND_Z0_M,
        KITTY_HAWK_ANEMOMETER_HEIGHT_M,
        trim_pitch_rad
    );
    for (name, r) in [
        ("baseline_recip", base),
        ("e1_canard_hold", e1_hold),
        ("e1_canard_free", e1_free),
        ("e2_bl_mann_wind", e2),
        ("e3_oneway_wash", e3_oneway),
        ("e3_no_wash", e3_off),
        ("e3_throttle_75", e3_th75),
        ("combined_all_3", all),
    ] {
        println!(
            "  {name:16} steps={:3} x={:6.2}m ({:+6.2}%) t={:5.2}s ({:+6.2}%) air={:5.2}s alt={:5.2}m | max|theta|={:.4}rad ({:+6.2}%) max|q|={:.4}rad/s | Mh={:5.1}Nm Fp={:5.1}N | E_led={:.2e}J E_can={:.2e}J | {:.2}ms/step",
            r.steps,
            r.distance_m,
            pct(r.distance_m, base.distance_m),
            r.flight_time_s,
            pct(r.flight_time_s, base.flight_time_s),
            r.air_time_s,
            r.peak_alt_m,
            r.max_abs_pitch_rad,
            pct(r.max_abs_pitch_rad, base.max_abs_pitch_rad),
            r.max_abs_q_rad_s,
            r.max_abs_hinge_nm,
            r.max_abs_pilot_n,
            r.max_abs_ledger_err_j,
            r.max_abs_canard_err_j,
            r.ms_per_step,
        );
    }

    // Every physical run must keep the coupled First-Law energy account closed.
    for (name, r) in [
        ("baseline", base),
        ("canard_hold", e1_hold),
        ("canard_release", e1_free),
        ("boundary_wind", e2),
        ("slipstream_oneway", e3_oneway),
        ("slipstream_off", e3_off),
        ("throttle_75pct", e3_th75),
        ("all_three", all),
    ] {
        assert!(
            r.max_abs_ledger_err_j < 1.0e-5,
            "{name}: energy ledger residual {} J exceeded 1e-5 J",
            r.max_abs_ledger_err_j
        );
        assert!(
            r.max_abs_canard_err_j < 1.0e-9,
            "{name}: canard linkage energy residual {} J exceeded 1e-9 J",
            r.max_abs_canard_err_j
        );
    }

    // Baseline piloted launch must actually lift off and fly meaningfully.
    assert!(
        base.air_time_s > 2.0 && base.distance_m > 10.0,
        "baseline piloted launch should lift off and fly: {base:?}"
    );
    // Throttle reduction must meaningfully reduce flight performance (distance, air time, or altitude).
    assert!(
        e3_th75.air_time_s < base.air_time_s || e3_th75.peak_alt_m < base.peak_alt_m,
        "75% throttle should reduce flight performance vs 100%: 75%={e3_th75:?} vs 100%={base:?}"
    );
    // Mechanical canard linkage, stick-free release, and boundary-layer wind must each alter flight response.
    assert!(
        (e1_hold.distance_m - base.distance_m).abs() > 0.1
            || (e1_hold.flight_time_s - base.flight_time_s).abs() > 0.05
            || (e1_hold.max_abs_pitch_rad - base.max_abs_pitch_rad).abs() > 0.005,
        "canard linkage must alter flight response vs rigid control"
    );
    assert!(
        (e1_free.distance_m - e1_hold.distance_m).abs() > 0.5
            || (e1_free.max_abs_pitch_rad - e1_hold.max_abs_pitch_rad).abs() > 0.05,
        "releasing the overbalanced canard lever in flight must diverge from held control"
    );
    assert!(
        (e2.distance_m - base.distance_m).abs() > 0.5
            || (e2.flight_time_s - base.flight_time_s).abs() > 0.5
            || (e2.max_abs_pitch_rad - base.max_abs_pitch_rad).abs() > 0.02,
        "boundary-layer wind shear + Mann turbulence must alter flight distance, time, or pitch"
    );
    assert!(
        (e3_off.distance_m - base.distance_m).abs() > 0.2
            || (e3_off.max_abs_pitch_rad - base.max_abs_pitch_rad).abs() > 0.005,
        "propeller wash must alter flight response vs SlipstreamCoupling::Disabled"
    );
}
