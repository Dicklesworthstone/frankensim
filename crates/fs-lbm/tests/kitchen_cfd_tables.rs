//! Integration tests and offline CFD table generation for commercial kitchen
//! transport closures (`frankensim-jm0o9.4.3`, feature `hood-lbm`).
//!
//! Exercises all three offline `fs-lbm::conjugate` rigs:
//! 1. Blast-chiller shelf air speed (`simple_flow` + `InternalFan` + `FanCurve`
//!    + `FlowResistance::Volume` + solid pans + `Turbulence::Lvel`).
//! 2. Make-up air cross-drafts and ceiling diffusers (`simple_flow` + ceiling
//!    `Pressure` face with `pressure_profiles_pa` + `Turbulence::Lvel`).
//! 3. Walk-in door buoyancy-exchange infiltration and vinyl strip curtain
//!    (`march_conjugate` + `Boussinesq` + `opening_pressure_programs` +
//!    `FlowResistance::Planar`).

#![cfg(feature = "hood-lbm")]

use fs_exec::CancelGate;
use fs_lbm::hood_plume::kitchen_cfd_tables::{
    BlastChillerRackProfile, BlastChillerRig, CrossdraftDiffuserRig, KITCHEN_CFD_TABLE_BASIS,
    MuaDiffuserProfile, StripCurtainClass, WalkInDoorRig, solve_blast_chiller_shelf_speed,
    solve_mua_crossdraft, solve_walkin_door_infiltration,
};

#[test]
fn blast_chiller_shelf_air_speed_table_and_fan_droop() {
    let gate = CancelGate::new();
    let mut results = Vec::new();
    for profile in BlastChillerRackProfile::ALL {
        let rig = BlastChillerRig::commercial_gn11(profile);
        let res = solve_blast_chiller_shelf_speed(&rig, &gate)
            .unwrap_or_else(|e| panic!("blast chiller {profile:?} failed: {e}"));
        eprintln!(
            "BLAST_CHILLER profile={:<15} shelf_v={:.4} m/s peak_v={:.4} m/s \
             fan_q={:.5} m3/s fan_dp={:.2} Pa pans={} fluid={} iters={} \
             mass_res={:.2e} mom_res={:.2e} max_div={:.2e}",
            profile.id(),
            res.shelf_air_speed_m_s,
            res.peak_shelf_speed_m_s,
            res.fan_flow_m3_s,
            res.fan_pressure_rise_pa,
            res.pan_voxel_count,
            res.shelf_fluid_voxel_count,
            res.iterations,
            res.mass_residual,
            res.momentum_residual,
            res.max_divergence_m3_s,
        );
        assert_eq!(res.basis, KITCHEN_CFD_TABLE_BASIS);
        assert!(res.shelf_air_speed_m_s.is_finite() && res.shelf_air_speed_m_s > 0.2);
        assert!(res.fan_flow_m3_s > 0.05 && res.fan_flow_m3_s < 0.52);
        assert!(res.fan_pressure_rise_pa > 0.0 && res.fan_pressure_rise_pa < 140.0);
        assert!(res.mass_residual <= 1e-4);
        assert!(res.momentum_residual <= 1e-4);
        assert!(res.max_divergence_m3_s <= 1e-10);
        results.push(res);
    }

    // Physical checks on the 3-D fan-coil-rack circuit:
    // - Heavily loaded 100 mm deep pans restrict the circuit more than empty or half-loaded racks,
    //   lowering fan flow and raising static pressure along the FanCurve.
    // - Narrowing the shelf channel from 65 mm pans to 100 mm deep pans accelerates local gap air
    //   speed by continuity across the tighter open cross-section.
    assert!(
        results[3].fan_flow_m3_s < results[0].fan_flow_m3_s
            && results[3].fan_flow_m3_s < results[1].fan_flow_m3_s
            && results[3].fan_flow_m3_s < results[2].fan_flow_m3_s,
        "full_load_100mm must carry the lowest fan flow across all rack loadings"
    );
    assert!(
        results[3].fan_pressure_rise_pa > results[0].fan_pressure_rise_pa
            && results[3].fan_pressure_rise_pa > results[1].fan_pressure_rise_pa
            && results[3].fan_pressure_rise_pa > results[2].fan_pressure_rise_pa,
        "full_load_100mm must operate at the highest fan static pressure across all rack loadings"
    );
    assert!(
        results[3].shelf_air_speed_m_s > results[2].shelf_air_speed_m_s,
        "deep 100 mm pans must accelerate gap speed over 65 mm pans ({:.4} vs {:.4} m/s)",
        results[3].shelf_air_speed_m_s,
        results[2].shelf_air_speed_m_s,
    );

    // Determinism check on full_load_65mm.
    let replay = solve_blast_chiller_shelf_speed(
        &BlastChillerRig::commercial_gn11(BlastChillerRackProfile::FullLoad65mm),
        &gate,
    )
    .expect("deterministic replay");
    assert_eq!(
        replay, results[2],
        "blast chiller CFD must be bit-identical on replay"
    );
}

#[test]
fn mua_diffuser_crossdraft_table_monotonicity() {
    let gate = CancelGate::new();
    let mut results = Vec::new();
    for profile in MuaDiffuserProfile::ALL {
        let rig = CrossdraftDiffuserRig::for_profile(profile);
        let res = solve_mua_crossdraft(&rig, &gate)
            .unwrap_or_else(|e| panic!("MUA diffuser {profile:?} failed: {e}"));
        eprintln!(
            "MUA_CROSSDRAFT profile={:<16} lip_v={:.4} m/s peak_v={:.4} m/s \
             exh_q={:.4} m3/s mua_q={:.4} m3/s iters={} mass_res={:.2e} mom_res={:.2e} max_div={:.2e}",
            profile.id(),
            res.canopy_lip_crossdraft_m_s,
            res.peak_lip_crossdraft_m_s,
            res.exhaust_flow_m3_s,
            res.mua_flow_m3_s,
            res.iterations,
            res.mass_residual,
            res.momentum_residual,
            res.max_divergence_m3_s,
        );
        assert_eq!(res.basis, KITCHEN_CFD_TABLE_BASIS);
        assert!(res.canopy_lip_crossdraft_m_s.is_finite() && res.canopy_lip_crossdraft_m_s > 0.05);
        assert!(res.exhaust_flow_m3_s > 0.1);
        assert!(res.mua_flow_m3_s > 0.05);
        assert!(res.mass_residual <= 1e-4);
        assert!(res.momentum_residual <= 1e-4);
        assert!(res.max_divergence_m3_s <= 1e-10);
        results.push(res);
    }

    // Physical monotonicity: closer / higher-pressure ceiling diffuser raises canopy-lip cross-draft.
    for pair in results.windows(2) {
        assert!(
            pair[1].canopy_lip_crossdraft_m_s > pair[0].canopy_lip_crossdraft_m_s,
            "lip cross-draft must increase from {} ({:.4}) to {} ({:.4})",
            pair[0].profile.id(),
            pair[0].canopy_lip_crossdraft_m_s,
            pair[1].profile.id(),
            pair[1].canopy_lip_crossdraft_m_s,
        );
    }
}

#[test]
fn walkin_door_duration_and_strip_curtain_tables() {
    let gate = CancelGate::new();
    let durations_s = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0];
    let mut bare_factors = Vec::new();

    for &tau in &durations_s {
        let rig = WalkInDoorRig::commercial_cooler(StripCurtainClass::Bare, tau);
        let res = solve_walkin_door_infiltration(&rig, &gate)
            .unwrap_or_else(|e| panic!("walk-in bare tau={tau}s failed: {e}"));
        eprintln!(
            "WALKIN_BARE tau={:4.0}s E_box={:8.1} J P_mean={:7.1} W P_GO={:7.1} W \
             D_t={:.4} lower_ux={:+.4} upper_ux={:+.4} T_box={:.2} K max_closure={:.2e} J",
            tau,
            res.box_energy_gain_j,
            res.mean_sensible_power_w,
            res.steady_gosney_olama_sensible_w,
            res.doorway_factor,
            res.lower_doorway_ux_m_s,
            res.upper_doorway_ux_m_s,
            res.final_box_mean_temp_k,
            res.max_energy_closure_j,
        );
        assert_eq!(res.basis, KITCHEN_CFD_TABLE_BASIS);
        assert!(res.box_energy_gain_j > 0.0);
        assert!(res.doorway_factor > 0.05 && res.doorway_factor <= 1.25);
        // Buoyancy counterflow direction: cold air exits lower half (+x), warm enters upper half (-x).
        assert!(
            res.lower_doorway_ux_m_s > 0.02,
            "lower doorway must carry cold outflow (+x), got {}",
            res.lower_doorway_ux_m_s
        );
        assert!(
            res.upper_doorway_ux_m_s < -0.02,
            "upper doorway must carry warm inflow (-x), got {}",
            res.upper_doorway_ux_m_s
        );
        assert!(res.max_energy_closure_j < 1e-3);
        bare_factors.push((tau, res));
    }

    // Cumulative heat gain strictly increases with door-open duration.
    for pair in bare_factors.windows(2) {
        assert!(
            pair[1].1.box_energy_gain_j > pair[0].1.box_energy_gain_j,
            "cumulative energy gain must rise from {}s to {}s",
            pair[0].0,
            pair[1].0
        );
    }

    // Strip-curtain sweep at canonical 15 s opening duration.
    let tau_ref = 15.0;
    let bare_15 = bare_factors
        .iter()
        .find(|(t, _)| (*t - tau_ref).abs() < 1e-9)
        .expect("15 s bare result")
        .1
        .clone();

    let mut transmissions = Vec::new();
    for curtain in StripCurtainClass::ALL {
        let res = if curtain == StripCurtainClass::Bare {
            bare_15.clone()
        } else {
            let rig = WalkInDoorRig::commercial_cooler(curtain, tau_ref);
            solve_walkin_door_infiltration(&rig, &gate)
                .unwrap_or_else(|e| panic!("walk-in curtain {curtain:?} failed: {e}"))
        };
        let transmission = res.box_energy_gain_j / bare_15.box_energy_gain_j;
        eprintln!(
            "WALKIN_CURTAIN class={:<16} f_open={:.2} K={:6.2} E_box={:8.1} J \
             transmission={:.4} lower_ux={:+.4} upper_ux={:+.4}",
            curtain.id(),
            curtain.free_area_ratio(),
            curtain.loss_coefficient(),
            res.box_energy_gain_j,
            transmission,
            res.lower_doorway_ux_m_s,
            res.upper_doorway_ux_m_s,
        );
        assert!(transmission > 0.0 && transmission <= 1.000_001);
        transmissions.push((curtain, transmission));
    }

    // Tighter strip-curtain overlap (larger planar K) strictly reduces thermal infiltration.
    for pair in transmissions.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "curtain transmission must decrease from {} ({:.4}) to {} ({:.4})",
            pair[0].0.id(),
            pair[0].1,
            pair[1].0.id(),
            pair[1].1,
        );
    }

    // Verify opening_pressure_programs door-swing pulse modulates transient exchange cleanly.
    let mut pulsed_rig = WalkInDoorRig::commercial_cooler(StripCurtainClass::Bare, 10.0);
    pulsed_rig.swing_pulse_pa = 0.25;
    let pulsed = solve_walkin_door_infiltration(&pulsed_rig, &gate)
        .expect("door-swing pressure pulse solve");
    let bare_10 = bare_factors
        .iter()
        .find(|(t, _)| (*t - 10.0).abs() < 1e-9)
        .expect("10 s bare result")
        .1
        .clone();
    eprintln!(
        "WALKIN_SWING_PULSE tau=10s neutral_E={:.1} J pulsed_E={:.1} J delta={:+.1} J",
        bare_10.box_energy_gain_j,
        pulsed.box_energy_gain_j,
        pulsed.box_energy_gain_j - bare_10.box_energy_gain_j,
    );
    assert!(
        (pulsed.box_energy_gain_j - bare_10.box_energy_gain_j).abs() > 1.0,
        "opening_pressure_programs pulse must visibly modulate transient doorway exchange"
    );
}
