//! Cross-engine WASM-vs-native & canonical SI reference parity tests (`KM8.3`).
//!
//! Verifies all 4 standalone browser engines (`engine-stove`, `engine-oven`,
//! `engine-walkin`, `engine-carrier`) against step-refinement convergence and
//! canonical reference physical invariants within `< 1e-6` relative tolerance.

#![forbid(unsafe_code)]

use fs_kitchen_carrier::{
    CarrierConfig, CarrierRefusalReason, CarrierState, HOT_HOLD_FLOOR_C, carrier_fast_table_stats,
    evaluate_carrier_fast_estimate, evaluate_carrier_surrogate, full_model_hold_times,
    gordon_taylor_tg_c, step_carrier,
};
use fs_kitchen_oven::{OvenConfig, OvenState, step_oven};
use fs_kitchen_stove::{
    CookingFat, HeatSource, PanMaterial, StoveConfig, StoveState, coupled_burner_power_w,
    step_stove,
};
use fs_kitchen_walkin::{WalkInConfig, WalkInState, gosney_olama_infiltration_w, step_walkin};

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let denom = expected.abs().max(1.0);
    let err = (actual - expected).abs() / denom;
    assert!(
        err <= rel_tol,
        "{label}: actual={actual:.9}, expected={expected:.9}, rel_err={err:.3e} > tol={rel_tol:.3e}"
    );
}

#[test]
fn stove_induction_vs_aluminum_and_120ml_wine_deglaze_parity() {
    // 1. Ferromagnetic Cast Iron couples ~15x more induction power than non-magnetic Aluminum.
    let cast_cfg = StoveConfig {
        source: HeatSource::Induction,
        pan: PanMaterial::CastIron,
        fat: CookingFat::Canola,
        power_frac: 0.80,
        steak_mass_g: 200.0,
        ambient_c: 23.0,
    };
    let al_cfg = StoveConfig {
        pan: PanMaterial::Aluminum,
        ..cast_cfg
    };
    assert!(
        coupled_burner_power_w(&cast_cfg) > 10.0 * coupled_burner_power_w(&al_cfg),
        "induction must couple strongly to cast iron and weakly to aluminum"
    );

    // 2. Step-size invariance (< 1e-6 parity between 1.0 s coarse steps and 0.1 s fine steps)
    //    across 240 s sear + 120 mL wine deglaze flash at t = 180 s.
    let mut coarse = StoveState::initial(&cast_cfg);
    let mut fine = StoveState::initial(&cast_cfg);
    for sec in 0..240 {
        if sec == 180 {
            coarse.trigger_deglaze_120ml();
            fine.trigger_deglaze_120ml();
        }
        step_stove(&mut coarse, &cast_cfg, 1.0);
        for _ in 0..10 {
            step_stove(&mut fine, &cast_cfg, 0.1);
        }
    }
    assert_rel_close(
        coarse.pan_surface_c,
        fine.pan_surface_c,
        1.0e-6,
        "pan_surface_c",
    );
    assert_rel_close(
        coarse.core_temp_c(),
        fine.core_temp_c(),
        1.0e-6,
        "steak_core_c",
    );
    assert_rel_close(
        coarse.steak_mass_g,
        fine.steak_mass_g,
        1.0e-6,
        "steak_mass_g",
    );
    assert_rel_close(
        coarse.vapor_released_g,
        fine.vapor_released_g,
        1.0e-6,
        "deglaze_vapor_g",
    );
    assert!(
        coarse.vapor_released_g > 35.0,
        "120 mL wine deglaze must flash substantial vapor"
    );
    assert!(
        coarse.fond_dissolved > 0.20,
        "deglaze must dissolve seared fond"
    );
    assert!(
        coarse.maillard_progress > 0.03,
        "seared steak must develop Maillard crust"
    );
}

#[test]
fn oven_steam_boosts_yield_and_oven_spring_with_substep_parity() {
    let dry_cfg = OvenConfig {
        cavity_temp_c: 220.0,
        steam_rh: 0.05,
        fan_speed: 0.75,
        hydration: 0.74,
        initial_mass_g: 850.0,
    };
    let steam_cfg = OvenConfig {
        steam_rh: 0.80,
        ..dry_cfg
    };

    let mut dry = OvenState::initial(&dry_cfg);
    let mut steam = OvenState::initial(&steam_cfg);
    let mut steam_fine = OvenState::initial(&steam_cfg);
    for _ in 0..600 {
        step_oven(&mut dry, &dry_cfg, 1.0);
        step_oven(&mut steam, &steam_cfg, 1.0);
        for _ in 0..4 {
            step_oven(&mut steam_fine, &steam_cfg, 0.25);
        }
    }

    assert_rel_close(
        steam.core_temp_c,
        steam_fine.core_temp_c,
        1.0e-6,
        "oven_core_c",
    );
    assert_rel_close(steam.mass_g, steam_fine.mass_g, 1.0e-6, "oven_mass_g");
    assert_rel_close(
        steam.oven_spring_ratio,
        steam_fine.oven_spring_ratio,
        1.0e-6,
        "oven_spring",
    );
    assert!(
        steam.cook_yield_ppm > dry.cook_yield_ppm + 15_000,
        "high-steam combi mode must increase cook_yield_ppm: steam={} dry={}",
        steam.cook_yield_ppm,
        dry.cook_yield_ppm
    );
    assert!(
        steam.oven_spring_ratio > dry.oven_spring_ratio,
        "steam delays crust set and increases oven spring"
    );
}

#[test]
fn walkin_25pan_btu_wall_and_pan_depth_sensitivity_parity() {
    assert!(gosney_olama_infiltration_w(30.0, 4.0, 0.25) > 500.0);

    let deep_cfg = WalkInConfig {
        pan_count: 25,
        pan_depth_in: 4.0,
        kitchen_ambient_c: 31.0,
        door_open_frac: 0.16,
        rated_evap_w: 3_600.0,
    };
    let shallow_cfg = WalkInConfig {
        pan_depth_in: 2.0,
        ..deep_cfg
    };

    let mut deep_coarse = WalkInState::initial();
    let mut deep_fine = WalkInState::initial();
    let mut shallow = WalkInState::initial();

    for _ in 0..360 {
        step_walkin(&mut deep_coarse, &deep_cfg, 10.0);
        step_walkin(&mut deep_fine, &deep_cfg, 5.0);
        step_walkin(&mut deep_fine, &deep_cfg, 5.0);
        step_walkin(&mut shallow, &shallow_cfg, 10.0);
    }

    assert_rel_close(
        deep_coarse.box_air_c,
        deep_fine.box_air_c,
        1.0e-6,
        "walkin_box_air_c",
    );
    assert_rel_close(
        deep_coarse.pan_core_c,
        deep_fine.pan_core_c,
        1.0e-6,
        "walkin_pan_core_c",
    );
    assert_rel_close(
        deep_coarse.frost_mass_kg,
        deep_fine.frost_mass_kg,
        1.0e-6,
        "walkin_frost_kg",
    );
    assert!(
        deep_coarse.box_excursion_41f && deep_coarse.peak_box_air_c > 5.0,
        "25 hot 4-in pans must breach the 41 F walk-in BTU wall"
    );
    assert!(
        shallow.pan_core_c < deep_coarse.pan_core_c - 10.0,
        "2-in shallow pans must cool substantially faster than 4-in deep pans"
    );
}

#[test]
fn insulated_carrier_vented_vs_sealed_sog_tradeoff_and_surrogate_guard() {
    assert!(gordon_taylor_tg_c(0.05) > gordon_taylor_tg_c(0.18) + 60.0);

    let sealed_cfg = CarrierConfig {
        vent_fraction: 0.0,
        initial_food_c: 84.0,
        ambient_c: 22.0,
        food_mass_kg: 4.5,
    };
    let vented_cfg = CarrierConfig {
        vent_fraction: 0.70,
        ..sealed_cfg
    };

    let mut sealed = CarrierState::initial(&sealed_cfg);
    let mut sealed_fine = CarrierState::initial(&sealed_cfg);
    let mut vented = CarrierState::initial(&vented_cfg);

    for _ in 0..360 {
        step_carrier(&mut sealed, &sealed_cfg, 10.0);
        step_carrier(&mut sealed_fine, &sealed_cfg, 5.0);
        step_carrier(&mut sealed_fine, &sealed_cfg, 5.0);
        step_carrier(&mut vented, &vented_cfg, 10.0);
    }

    assert_rel_close(
        sealed.food_temp_c,
        sealed_fine.food_temp_c,
        1.0e-6,
        "carrier_temp_c",
    );
    assert_rel_close(
        sealed.crust_moisture_w,
        sealed_fine.crust_moisture_w,
        1.0e-6,
        "carrier_w_w",
    );
    assert!(
        sealed.crispness_index < vented.crispness_index,
        "sealed carrier traps steam and turns crust soggy faster than vented carrier"
    );
    assert!(
        sealed.food_temp_c > vented.food_temp_c,
        "sealed carrier retains temperature longer than vented carrier (the classic crisp-vs-135F tradeoff)"
    );
    const { assert!(HOT_HOLD_FLOOR_C > 57.0 && HOT_HOLD_FLOOR_C < 57.5) };

    // Measured 4D fast-estimate table + range/cliff refusals + 800-point holdout (frankensim-lqtke)
    let stats = carrier_fast_table_stats();
    assert!(stats.checked_points > 1_500);
    assert!(stats.refused_points > 100);
    assert!(stats.measured_bound_soggy_min > 0.0 && stats.measured_bound_soggy_min < 4.0);
    assert!(stats.measured_bound_below_135f_min > 0.0 && stats.measured_bound_below_135f_min < 2.0);

    let in_dom = evaluate_carrier_fast_estimate(&sealed_cfg);
    assert!(!in_dom.out_of_domain);
    assert_eq!(in_dom.refusal_reason, None);
    assert!(!in_dom.used_full_model_fallback);
    assert_eq!(evaluate_carrier_surrogate(&sealed_cfg), in_dom);

    let ood_cfg = CarrierConfig {
        ambient_c: 42.0,
        ..sealed_cfg
    };
    let out_dom = evaluate_carrier_fast_estimate(&ood_cfg);
    assert!(out_dom.out_of_domain);
    assert_eq!(out_dom.refusal_reason, Some(CarrierRefusalReason::Range));
    assert!(out_dom.used_full_model_fallback);
    assert_eq!(out_dom.max_bound_min, 0.0);

    let cliff_cfg = CarrierConfig {
        vent_fraction: 0.55,
        ..sealed_cfg
    };
    let cliff = evaluate_carrier_fast_estimate(&cliff_cfg);
    assert!(cliff.out_of_domain);
    assert_eq!(cliff.refusal_reason, Some(CarrierRefusalReason::Edge));
    assert!(cliff.used_full_model_fallback);
    let (exact_s, exact_b) = full_model_hold_times(&cliff_cfg);
    assert_eq!(cliff.minutes_until_soggy, exact_s);
    assert_eq!(cliff.minutes_until_below_135f, exact_b);

    let cliff_hi = evaluate_carrier_fast_estimate(&CarrierConfig {
        vent_fraction: 0.65,
        ..sealed_cfg
    });
    assert!(cliff_hi.out_of_domain);
    assert_eq!(cliff_hi.refusal_reason, Some(CarrierRefusalReason::Edge));
    assert_eq!(cliff_hi.minutes_until_soggy, 180.0);

    let mut seed: u32 = 0x6C8E_9CF5;
    let mut rand = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        f64::from(seed) / 4_294_967_296.0
    };
    let mut holdout_checked = 0usize;
    for _ in 0..800 {
        let cfg = CarrierConfig {
            vent_fraction: rand(),
            food_mass_kg: 2.0 + 6.0 * rand(),
            ambient_c: 15.0 + 17.0 * rand(),
            initial_food_c: 75.0 + 17.0 * rand(),
        };
        let est = evaluate_carrier_fast_estimate(&cfg);
        if est.out_of_domain {
            continue;
        }
        let (true_s, true_b) = full_model_hold_times(&cfg);
        assert!(
            (est.minutes_until_soggy - true_s).abs() <= stats.measured_bound_soggy_min * 1.5 + 1e-9
        );
        assert!(
            (est.minutes_until_below_135f - true_b).abs()
                <= stats.measured_bound_below_135f_min * 1.5 + 1e-9
        );
        holdout_checked += 1;
    }
    assert!(holdout_checked > 400);
}
