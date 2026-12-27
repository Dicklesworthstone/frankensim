//! Finite-rate GRI-Mech 3.0 gas-burner NOx and rating-sheet emissions tests
//! (`frankensim-rc-1109-root-3gc12.29.48`).
//!
//! Verifies:
//! 1. Long-time finite-rate `NO` approaches GRI-Mech 3.0 equilibrium `NO` within
//!    a stated tolerance (all nitrogen channels in GRI-Mech 3.0 are reversible;
//!    16 hydrocarbon fragment channels are irreversible).
//! 2. Near `2,300 K` early thermal `NO` formation rate roughly doubles per `50 K`,
//!    matching the published extended-Zeldovich overall activation temperature of
//!    `~69,000 K`.
//! 3. `NO` peaks at a slightly lean equivalence ratio (`0.85 <= phi < 1.0`),
//!    while `CO` surges on the rich side.
//! 4. Nitrogen atoms conserve to floating-point round-off across all 53 species.
//! 5. Methane and natural gas are supported; propane/LPG and other fuels are
//!    explicitly refused with `BurnerError::UnsupportedEmissionsFuel`.
//! 6. Rating-sheet unit identities (`ppm` dry at stated `O2`, `mg/kWh` LHV/HHV
//!    with `NOx` as `NO2` equivalent, `ng/J` HHV) and `"not computed"` soot
//!    disclosure hold, logged alongside published LBNL cooktop burner literature
//!    values without tuning (`grade == "ungraded"`).

use fs_gas::burner::{
    BURNER_AUTHORITY_TAG, BurnerConfig, BurnerEmissionsFuel, BurnerError, BurnerFuel,
    DEFAULT_REFERENCE_O2_DRY_FRACTION, SEA_LEVEL_PRESSURE_PA, SOOT_NOT_COMPUTED,
    evaluate_burner_emissions, run_gri30_burner_emissions_audit,
};

#[test]
fn long_time_finite_rate_no_approaches_equilibrium_and_conserves_nitrogen() {
    let fuel = BurnerEmissionsFuel::Methane;
    let phi = 0.90;
    let p = SEA_LEVEL_PRESSURE_PA;
    // Preheat to 500 K so T_ad ~ 2,255 K and thermal NO equilibrates cleanly on O(10 s).
    let t_in = 500.0;
    let durations = [0.002, 0.05, 1.0, 20.0, 100.0];
    let mut prev_no = 0.0_f64;
    let mut last_ratio = 0.0_f64;

    for &tau_s in &durations {
        let rep = run_gri30_burner_emissions_audit(
            &fuel,
            phi,
            p,
            t_in,
            tau_s,
            DEFAULT_REFERENCE_O2_DRY_FRACTION,
            || false,
        )
        .unwrap_or_else(|e| panic!("tau={tau_s}s failed: {e}"));
        let ratio = rep.y_no / rep.equilibrium_y_no;
        println!(
            "case=long-time-eq tau_s={tau_s:.3} T_K={:.2} T_eq_K={:.2} O2_dry={:.4} \
             NO_ppm_wet={:.2} NO2_ppm_wet={:.3} NO_eq_ppm_wet={:.2} ratio={ratio:.4} \
             N_res={:.3e} elem_res={:.3e} steps={}",
            rep.final_temp_k,
            rep.equilibrium_temp_k,
            rep.rating_sheet.exhaust_o2_dry_fraction,
            rep.rating_sheet.no_ppm_wet,
            rep.rating_sheet.no2_ppm_wet,
            rep.equilibrium_no_ppm_wet,
            rep.nitrogen_atom_relative_residual,
            rep.max_relative_element_residual,
            rep.accepted_steps
        );
        assert_eq!(rep.authority, BURNER_AUTHORITY_TAG);
        assert_eq!(rep.soot, SOOT_NOT_COMPUTED);
        assert_eq!(rep.grade, "ungraded");
        assert!(
            rep.nitrogen_atom_relative_residual < 1.0e-12,
            "nitrogen atoms must balance to round-off: {:.3e}",
            rep.nitrogen_atom_relative_residual
        );
        assert!(
            rep.max_relative_element_residual < 1.0e-10,
            "all elements must conserve: {:.3e}",
            rep.max_relative_element_residual
        );
        assert!(
            rep.y_no >= prev_no * 0.999,
            "NO should grow toward equilibrium: tau={tau_s}s y_no={:.6e} < prev={prev_no:.6e}",
            rep.y_no
        );
        prev_no = rep.y_no;
        last_ratio = ratio;
    }

    // At 100 s near 2,255 K, finite-rate NO approaches GRI-30 equilibrium closely
    // (tolerance +/- 10% accommodates any drift from the 16 irreversible channels).
    assert!(
        (0.90..=1.10).contains(&last_ratio),
        "long-time finite-rate NO should approach equilibrium within 10%, got ratio={last_ratio:.4}"
    );
}

#[test]
fn early_thermal_no_rate_doubles_per_50k_near_2300k() {
    let fuel = BurnerEmissionsFuel::Methane;
    let phi = 0.95;
    let p = SEA_LEVEL_PRESSURE_PA;
    let dt_s = 0.001; // 1 ms early formation window, far below equilibrium.

    // Choose inlet preheats placing post-flame temperature cleanly around 2250, 2300, 2350 K.
    let inlet_temps = [400.0, 485.0, 570.0];
    let mut points: Vec<(f64, f64)> = Vec::new();

    for &t_in in &inlet_temps {
        let rep = run_gri30_burner_emissions_audit(
            &fuel,
            phi,
            p,
            t_in,
            dt_s,
            DEFAULT_REFERENCE_O2_DRY_FRACTION,
            || false,
        )
        .unwrap_or_else(|e| panic!("T_in={t_in}K failed: {e}"));
        let rate_ppm_per_s = rep.rating_sheet.no_ppm_wet / dt_s;
        println!(
            "case=zeldovich-2300k T_in_K={t_in:.1} T_flame_K={:.2} O2_wet={:.5} \
             NO_ppm_1ms={:.3} NO_eq_ppm={:.1} rate_ppm_s={rate_ppm_per_s:.1} N_res={:.3e}",
            rep.final_temp_k,
            rep.y_o2,
            rep.rating_sheet.no_ppm_wet,
            rep.equilibrium_no_ppm_wet,
            rep.nitrogen_atom_relative_residual
        );
        assert!(
            rep.y_no < 0.10 * rep.equilibrium_y_no,
            "early formation check must remain far from equilibrium"
        );
        assert!(rep.nitrogen_atom_relative_residual < 1.0e-12);
        points.push((rep.final_temp_k, rate_ppm_per_s));
    }

    assert!(
        (2_200.0..=2_420.0).contains(&points[1].0),
        "midpoint flame temperature should lie near 2300 K, got {:.1} K",
        points[1].0
    );

    // Compute effective overall activation temperature T_a = ln(r2/r1) / (1/T1 - 1/T2)
    // and normalized 50 K doubling factor near 2,300 K.
    let (t1, r1) = points[0];
    let (t3, r3) = points[2];
    let ta_k = (r3 / r1).ln() / (1.0 / t1 - 1.0 / t3);
    let factor_per_50k = (ta_k * (1.0 / 2_275.0 - 1.0 / 2_325.0)).exp();
    println!(
        "case=zeldovich-fit T1={t1:.1}K T3={t3:.1}K T_a_eff={ta_k:.0}K factor_per_50K={factor_per_50k:.3}"
    );
    assert!(
        (55_000.0..=82_000.0).contains(&ta_k),
        "effective thermal NO activation temperature near 2300 K expected ~69,000 K, got {ta_k:.0} K"
    );
    assert!(
        (1.65..=2.40).contains(&factor_per_50k),
        "early NO formation rate near 2300 K should roughly double per 50 K, got {factor_per_50k:.3}x"
    );
}

#[test]
fn no_peaks_at_slightly_lean_mixture_while_co_rises_rich() {
    let fuel = BurnerEmissionsFuel::Methane;
    let p = SEA_LEVEL_PRESSURE_PA;
    let t_in = 300.0;
    let tau_s = 0.050; // 50 ms burner hot-gas residence window.
    let phis = [0.65, 0.75, 0.85, 0.92, 0.96, 0.98, 1.00, 1.05, 1.15, 1.25];

    let mut best_phi = 0.0_f64;
    let mut best_nox_mg = -1.0_f64;
    let mut co_lean_85 = 0.0_f64;
    let mut co_rich_115 = 0.0_f64;

    for &phi in &phis {
        let rep = run_gri30_burner_emissions_audit(
            &fuel,
            phi,
            p,
            t_in,
            tau_s,
            DEFAULT_REFERENCE_O2_DRY_FRACTION,
            || false,
        )
        .unwrap_or_else(|e| panic!("phi={phi} failed: {e}"));
        let rs = &rep.rating_sheet;
        println!(
            "case=phi-sweep phi={phi:.2} T_K={:.1} O2_dry_pct={:.2} \
             NO_ppm_3O2={:.2} NO2_ppm_3O2={:.3} NOx_mg_kWh_LHV={:.2} NOx_mg_kWh_HHV={:.2} \
             NOx_ng_J_HHV={:.2} CO_ppm_3O2={:.1} NO_eq_ppm={:.1} N_res={:.3e}",
            rep.final_temp_k,
            rs.exhaust_o2_dry_fraction * 100.0,
            rs.no_ppm_dry_at_ref_o2,
            rs.no2_ppm_dry_at_ref_o2,
            rs.nox_mg_per_kwh_lhv,
            rs.nox_mg_per_kwh_hhv,
            rs.nox_ng_per_j_hhv,
            rs.co_ppm_dry_at_ref_o2,
            rep.equilibrium_no_ppm_wet,
            rep.nitrogen_atom_relative_residual
        );
        assert!(rep.nitrogen_atom_relative_residual < 1.0e-12);
        if rs.nox_mg_per_kwh_lhv > best_nox_mg {
            best_nox_mg = rs.nox_mg_per_kwh_lhv;
            best_phi = phi;
        }
        if (phi - 0.85).abs() < 1.0e-9 {
            co_lean_85 = rs.co_ppm_dry_at_ref_o2;
        }
        if (phi - 1.15).abs() < 1.0e-9 {
            co_rich_115 = rs.co_ppm_dry_at_ref_o2;
        }
    }

    assert!(
        (0.85..1.00).contains(&best_phi),
        "NOx should peak at a slightly lean mixture (0.85 <= phi < 1.00), peaked at phi={best_phi:.2} ({best_nox_mg:.2} mg/kWh)"
    );
    assert!(
        co_rich_115 > 5.0 * co_lean_85,
        "rich combustion (phi=1.15) CO ({co_rich_115:.1} ppm) must exceed lean (phi=0.85) CO ({co_lean_85:.1} ppm) by >5x"
    );
}

#[test]
fn natural_gas_admitted_non_methane_fuels_refused_and_rating_sheet_identities_hold() {
    // 1. Pipeline natural gas succeeds and conserves nitrogen to round-off.
    let ng = BurnerEmissionsFuel::us_pipeline_natural_gas();
    let ng_rep = run_gri30_burner_emissions_audit(
        &ng,
        0.90,
        SEA_LEVEL_PRESSURE_PA,
        300.0,
        0.015,
        DEFAULT_REFERENCE_O2_DRY_FRACTION,
        || false,
    )
    .expect("pipeline natural gas must succeed");
    assert_eq!(ng_rep.fuel, "natural_gas");
    assert_eq!(ng_rep.soot, SOOT_NOT_COMPUTED);
    assert_eq!(ng_rep.grade, "ungraded");
    assert!(ng_rep.nitrogen_atom_relative_residual < 1.0e-12);
    let rs = &ng_rep.rating_sheet;
    assert!(rs.nox_ppm_wet > 0.0 && rs.nox_ppm_dry_at_ref_o2 > 0.0);
    assert!(rs.nox_mg_per_kwh_lhv > rs.nox_mg_per_kwh_hhv);
    assert!(
        ((rs.nox_ng_per_j_hhv * 3.6) - rs.nox_mg_per_kwh_hhv).abs() < 1.0e-9,
        "1 ng/J == 3.6 mg/kWh exact identity"
    );
    assert!(
        ((rs.no_ppm_wet + rs.no2_ppm_wet) - rs.nox_ppm_wet).abs() < 1.0e-9,
        "NOx == NO + NO2"
    );
    assert!(
        ((rs.no_ppm_dry_at_ref_o2 + rs.no2_ppm_dry_at_ref_o2) - rs.nox_ppm_dry_at_ref_o2).abs()
            < 1.0e-9
    );

    // 2. Non-methane / non-natural-gas fuels are explicitly refused.
    let propane_cfg = BurnerConfig::commercial_open_top(0.30).with_fuel(BurnerFuel::Propane);
    assert!(matches!(
        evaluate_burner_emissions(
            &propane_cfg,
            300.0,
            373.15,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            DEFAULT_REFERENCE_O2_DRY_FRACTION,
            || false
        ),
        Err(BurnerError::UnsupportedEmissionsFuel { .. })
    ));
    let lpg_blend = BurnerConfig::commercial_open_top(0.30).with_fuel(
        BurnerFuel::MethanePropaneBlend {
            ch4_mole_fraction: 0.40,
        },
    );
    assert!(matches!(
        evaluate_burner_emissions(
            &lpg_blend,
            300.0,
            373.15,
            1.0,
            SEA_LEVEL_PRESSURE_PA,
            DEFAULT_REFERENCE_O2_DRY_FRACTION,
            || false
        ),
        Err(BurnerError::UnsupportedEmissionsFuel { .. })
    ));
    for refused in ["propane", "butane", "diesel", "wood", "hydrogen"] {
        assert!(matches!(
            run_gri30_burner_emissions_audit(
                &BurnerEmissionsFuel::Other(refused.to_owned()),
                0.90,
                SEA_LEVEL_PRESSURE_PA,
                300.0,
                0.015,
                DEFAULT_REFERENCE_O2_DRY_FRACTION,
                || false
            ),
            Err(BurnerError::UnsupportedEmissionsFuel { .. })
        ));
    }

    // 3. Configured commercial burners respond to air-setting (phi) changes and
    //    log un-tuned comparison beside published LBNL cooktop NOx range (21-45 ng/J HHV).
    let ir_lean = BurnerConfig::commercial_infrared(0.30).with_equivalence_ratio(0.80);
    let ir_nom = BurnerConfig::commercial_infrared(0.30).with_equivalence_ratio(0.92);
    let rep_lean = evaluate_burner_emissions(
        &ir_lean,
        300.0,
        373.15,
        1.0,
        SEA_LEVEL_PRESSURE_PA,
        DEFAULT_REFERENCE_O2_DRY_FRACTION,
        || false,
    )
    .expect("lean infrared burner");
    let rep_nom = evaluate_burner_emissions(
        &ir_nom,
        300.0,
        373.15,
        1.0,
        SEA_LEVEL_PRESSURE_PA,
        DEFAULT_REFERENCE_O2_DRY_FRACTION,
        || false,
    )
    .expect("nominal infrared burner");
    println!(
        "case=burner-air-setting lean_phi=0.80 tau_ms={:.2} NOx_mg_kWh_HHV={:.2} NOx_ng_J_HHV={:.2} \
         | nom_phi=0.92 tau_ms={:.2} NOx_mg_kWh_HHV={:.2} NOx_ng_J_HHV={:.2} \
         (ungraded ref: Singer et al. LBNL 2010 30-45 ng/J, Lebel et al. 2022 mean 21.7 ng/J)",
        rep_lean.residence_time_s * 1.0e3,
        rep_lean.rating_sheet.nox_mg_per_kwh_hhv,
        rep_lean.rating_sheet.nox_ng_per_j_hhv,
        rep_nom.residence_time_s * 1.0e3,
        rep_nom.rating_sheet.nox_mg_per_kwh_hhv,
        rep_nom.rating_sheet.nox_ng_per_j_hhv,
    );
    assert!(
        rep_nom.rating_sheet.nox_mg_per_kwh_hhv > rep_lean.rating_sheet.nox_mg_per_kwh_hhv,
        "moving air setting from lean phi=0.80 toward near-stoichiometric phi=0.92 must increase NOx"
    );
}
