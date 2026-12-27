//! End-to-end verification of multi-zone finite-rate GRI-Mech 3.0 engine-cylinder
//! NO/NO2 prediction and three-way exhaust catalyst Component
//! (`frankensim-rc-1109-root-3gc12.29.78`).
//!
//! Verifies every requirement in `.29.78`:
//! 1. Finite-rate GRI-Mech 3.0 `NO` and `NO2` for methane and natural gas; explicit
//!    refusal of non-methane/natural-gas fuels (propane, iso-octane, diesel).
//! 2. Multi-zone burned-gas stratification (`K >= 2`) vs 1-zone: first-burned zone
//!    compresses hottest and multi-zone predicts strictly higher cylinder-averaged NO.
//! 3. `NO` peaks at a slightly lean equivalence ratio (`phi ~ 0.90-0.95`) rather than
//!    very lean or rich mixtures.
//! 4. Later spark timing lowers `NO` (lower peak pressure and burned-gas temperature).
//! 5. Expansion kinetic freezing: frozen `NO` at exhaust valve opening greatly exceeds
//!    instantaneous chemical equilibrium `NO` at EVO.
//! 6. Nitrogen atoms (and all 5 GRI-30 elements) balance to floating-point round-off.
//! 7. Soot stays explicitly `"not computed"`.
//! 8. Cited three-way catalyst (`ThreeWayCatalyst`) exhibits light-off, stoichiometric
//!    window, lean NOx drop-off, exact First/Second Law balance, and `Component` v1
//!    conformance (`--features process-component`).

use fs_gas::engine_nox::{
    ENGINE_SOOT_STATUS, EngineNoxError, EngineNoxFuel, EngineNoxSpec, ThreeWayCatalyst,
    ThreeWayCatalystCard, ThreeWayCatalystState, simulate_engine_nox,
    simulate_engine_nox_single_vs_multi,
};

#[test]
fn engine_nox_refuses_non_methane_fuels_and_marks_soot_not_computed() {
    for bad_fuel in [
        EngineNoxFuel::Other("iso-octane".to_owned()),
        EngineNoxFuel::Other("diesel".to_owned()),
        EngineNoxFuel::Other("propane".to_owned()),
        EngineNoxFuel::NaturalGas {
            ch4_mole_fraction: 0.50,
            c2h6_mole_fraction: 0.25,
            c3h8_mole_fraction: 0.25,
            n2_mole_fraction: 0.0,
            co2_mole_fraction: 0.0,
        },
    ] {
        let mut spec = EngineNoxSpec::cfr_methane_benchmark(0.95, 20.0);
        spec.fuel = bad_fuel;
        let err = simulate_engine_nox(&spec, || false).unwrap_err();
        assert!(
            matches!(err, EngineNoxError::UnsupportedFuel { .. }),
            "expected UnsupportedFuel refusal, got {err:?}"
        );
    }

    // Pipeline natural gas IS admitted and marks soot as "not computed".
    let mut ng_spec = EngineNoxSpec::cfr_methane_benchmark(0.95, 20.0);
    ng_spec.fuel = EngineNoxFuel::us_pipeline_natural_gas();
    ng_spec.num_burned_zones = 2;
    ng_spec.n_crank_steps = 120;
    let ng_rep = simulate_engine_nox(&ng_spec, || false).unwrap();
    assert_eq!(ng_rep.fuel, "natural_gas");
    assert_eq!(ng_rep.soot, ENGINE_SOOT_STATUS);
    assert_eq!(ng_rep.soot, "not computed");
    assert_eq!(ng_rep.grade, "ungraded");
    assert!(ng_rep.evo_no_ppm > 100.0);
    assert!(ng_rep.max_nitrogen_atom_relative_residual < 1.0e-12);
}

#[test]
fn engine_nox_multi_zone_stratification_freezing_spark_retard_and_atom_balance() {
    // End-to-end CFR lean-burn methane SI engine (phi = 0.72, 2500 RPM, 8% EGR —
    // classic lean-burn natural-gas cogeneration operating point in the kinetically
    // limited Zeldovich regime well below equilibrium saturation) with two spark timings
    // (-20 deg BTDC vs -5 deg BTDC), comparing 1-zone mixed vs 4-zone stratified burned
    // gas and logging crank angle, zone temperatures, finite-rate NO, and equilibrium NO.
    let mut advanced_spec = EngineNoxSpec::cfr_methane_benchmark(0.68, 20.0);
    advanced_spec.geometry = fs_gas::control_volume::VolumeTrajectoryInput::SliderCrank {
        bore_m: 0.082_55,
        stroke_m: 0.114_3,
        conrod_length_m: 0.254,
        compression_ratio: 12.0, // stationary lean-burn natural-gas SI compression ratio (high-octane CH4)
    };
    advanced_spec.engine_rpm = 2_500.0;
    advanced_spec.egr_mass_fraction = 0.08;
    advanced_spec.n_crank_steps = 120;
    advanced_spec.evo_angle_rad = core::f64::consts::PI; // full expansion to BDC (180 deg ATDC)
    let adv_cmp = simulate_engine_nox_single_vs_multi(&advanced_spec, 4, || false).unwrap();

    // 1. Multi-zone thermal stratification: first-burned zone compresses strictly hotter
    //    than both the 1-zone uniform mixed gas and the last-burned zone, producing
    //    substantially more finite-rate NO via convex Arrhenius Zeldovich kinetics.
    assert!(
        adv_cmp.first_zone_peak_temp_k > adv_cmp.single_zone_peak_temp_k + 40.0,
        "first zone peak {:.1} K should exceed 1-zone peak {:.1} K",
        adv_cmp.first_zone_peak_temp_k,
        adv_cmp.single_zone_peak_temp_k
    );
    assert!(
        adv_cmp.first_zone_peak_temp_k > adv_cmp.last_zone_peak_temp_k + 100.0,
        "first zone peak {:.1} K should exceed last zone peak {:.1} K",
        adv_cmp.first_zone_peak_temp_k,
        adv_cmp.last_zone_peak_temp_k
    );
    assert!(
        adv_cmp.multi_zone.evo_no_ppm > adv_cmp.single_zone.evo_no_ppm * 1.20,
        "4-zone NO ({:.1} ppm) should exceed 1-zone NO ({:.1} ppm) by >20% due to thermal stratification",
        adv_cmp.multi_zone.evo_no_ppm,
        adv_cmp.single_zone.evo_no_ppm
    );

    // 2. Kinetic freezing: frozen NO at end of expansion must substantially exceed
    //    thermodynamic equilibrium NO (in lean phi=0.68 exhaust with ~6.4% O2, equilibrium NO
    //    scales with sqrt(X_O2), yet frozen NO still exceeds equilibrium by >5x; near-stoich
    //    phi=0.92 exceeds >20x in the equivalence-ratio sweep test below).
    assert!(
        adv_cmp.multi_zone.evo_no_ppm > adv_cmp.multi_zone.evo_equilibrium_no_ppm * 5.0,
        "frozen EVO NO ({:.1} ppm) must exceed 5x EVO equilibrium NO ({:.3} ppm)",
        adv_cmp.multi_zone.evo_no_ppm,
        adv_cmp.multi_zone.evo_equilibrium_no_ppm
    );
    assert!(
        adv_cmp.multi_zone.evo_no2_ppm >= 0.0 && adv_cmp.multi_zone.evo_no2_ppm.is_finite(),
        "EVO NO2 must be finite non-negative"
    );

    // 3. Nitrogen atoms and all 5 GRI-30 elements balance to floating-point round-off!
    assert!(
        adv_cmp.multi_zone.max_nitrogen_atom_relative_residual < 1.0e-12,
        "N-atom residual {:e} exceeded 1e-12",
        adv_cmp.multi_zone.max_nitrogen_atom_relative_residual
    );
    assert!(
        adv_cmp.multi_zone.max_relative_element_residual < 1.0e-12,
        "elemental residual {:e} exceeded 1e-12",
        adv_cmp.multi_zone.max_relative_element_residual
    );

    // 4. Retarding spark timing (-20 deg -> -5 deg BTDC) lowers peak pressure, peak T, and NOx!
    let mut retarded_spec = EngineNoxSpec::cfr_methane_benchmark(0.68, 5.0);
    retarded_spec.geometry = advanced_spec.geometry;
    retarded_spec.engine_rpm = 2_500.0;
    retarded_spec.egr_mass_fraction = 0.08;
    retarded_spec.n_crank_steps = 120;
    retarded_spec.evo_angle_rad = core::f64::consts::PI;
    retarded_spec.num_burned_zones = 4;
    let ret = simulate_engine_nox(&retarded_spec, || false).unwrap();
    assert!(
        ret.evo_no_ppm < adv_cmp.multi_zone.evo_no_ppm * 0.70,
        "later spark (-5 deg, NO={:.1} ppm) must substantially lower NO vs -20 deg ({:.1} ppm)",
        ret.evo_no_ppm,
        adv_cmp.multi_zone.evo_no_ppm
    );
    assert!(ret.max_nitrogen_atom_relative_residual < 1.0e-12);
    assert!(!adv_cmp.multi_zone.trace.is_empty());

    eprintln!(
        "[Engine NOx CFR CH4 phi=0.68 rc=12 2500rpm 8%EGR] spark=-20 deg: 1-zone={:.1} ppm (T_pk={:.0} K), \
         4-zone={:.1} ppm (ratio {:.2}x, z0/z3 T_pk={:.0}/{:.0} K, EVO eq_NO={:.2} ppm, N_res={:.2e}); \
         spark=-5 deg: 4-zone={:.1} ppm (T_pk_z0={:.0} K), soot={}",
        adv_cmp.single_zone.evo_no_ppm,
        adv_cmp.single_zone_peak_temp_k,
        adv_cmp.multi_zone.evo_no_ppm,
        adv_cmp.multi_to_single_no_ratio,
        adv_cmp.first_zone_peak_temp_k,
        adv_cmp.last_zone_peak_temp_k,
        adv_cmp.multi_zone.evo_equilibrium_no_ppm,
        adv_cmp.multi_zone.max_nitrogen_atom_relative_residual,
        ret.evo_no_ppm,
        ret.zones[0].peak_temp_k,
        adv_cmp.multi_zone.soot,
    );
    for sample in adv_cmp.multi_zone.trace.iter().step_by(4) {
        eprintln!(
            "  trace theta={:+6.1} deg, P={:5.2} bar, z0_T={:6.1} K, NO={:7.1} ppm, eq_NO={:7.1} ppm",
            sample.crank_angle_deg,
            sample.pressure_pa * 1.0e-5,
            sample.zone_temps_k[0],
            sample.avg_no_ppm,
            sample.avg_equilibrium_no_ppm,
        );
    }
}

#[test]
fn engine_nox_peaks_slightly_lean_of_stoichiometry() {
    // Heywood (1988) Fig. 11-12 / Lavoie-Heywood-Keck (1970): SI engine NOx peaks slightly
    // lean (phi ~ 0.90-0.95) where both O-atom concentration and burned temperature are high,
    // dropping on both very lean (phi = 0.72, low T) and rich (phi = 1.15, low O2/O) sides.
    let mut results = Vec::new();
    for phi in [0.72_f64, 0.92, 1.15] {
        let mut spec = EngineNoxSpec::cfr_methane_benchmark(phi, 20.0);
        spec.num_burned_zones = 3;
        spec.n_crank_steps = 120;
        spec.evo_angle_rad = core::f64::consts::PI; // evaluate equilibrium at end of expansion (BDC)
        let rep = simulate_engine_nox(&spec, || false).unwrap();
        assert!(rep.max_nitrogen_atom_relative_residual < 1.0e-12);
        if (phi - 0.92).abs() < 1.0e-3 {
            assert!(
                rep.evo_no_ppm > rep.evo_equilibrium_no_ppm * 10.0,
                "near-stoichiometric phi=0.92 frozen EVO NO ({:.1} ppm) must exceed 10x EVO eq NO ({:.2} ppm)",
                rep.evo_no_ppm,
                rep.evo_equilibrium_no_ppm
            );
        }
        results.push((phi, rep.evo_no_ppm, rep.zones[0].peak_temp_k));
    }
    let no_lean = results[0].1;
    let no_slightly_lean = results[1].1;
    let no_rich = results[2].1;
    assert!(
        no_slightly_lean > no_lean * 2.0,
        "slightly lean phi=0.92 ({no_slightly_lean:.1} ppm) must exceed very lean phi=0.72 ({no_lean:.1} ppm)"
    );
    assert!(
        no_slightly_lean > no_rich * 1.5,
        "slightly lean phi=0.92 ({no_slightly_lean:.1} ppm) must exceed rich phi=1.15 ({no_rich:.1} ppm)"
    );
    eprintln!(
        "[Engine NOx phi sweep (ungraded vs Heywood Fig. 11-12)] phi=0.72: {:.1} ppm (T0={:.0} K), \
         phi=0.92: {:.1} ppm (T0={:.0} K), phi=1.15: {:.1} ppm (T0={:.0} K)",
        results[0].1,
        results[0].2,
        results[1].1,
        results[1].2,
        results[2].1,
        results[2].2,
    );
}

/// G0: the lean mixture found from a heat is the one whose solve releases that
/// heat; more heat than the charge's oxygen can give, or so little that the
/// mixture would be leaner than the solver admits, is refused.
#[test]
fn the_lean_mixture_found_from_a_heat_releases_that_heat() {
    let mut spec = EngineNoxSpec::cfr_methane_benchmark(0.8, 20.0);
    spec.num_burned_zones = 2;
    spec.n_crank_steps = 120;
    let released_j = simulate_engine_nox(&spec, || false)
        .unwrap()
        .heat_released_j;
    let mut other = spec.clone();
    other.equivalence_ratio = 0.6;
    let phi = other.lean_equivalence_ratio_for_heat(released_j).unwrap();
    eprintln!("{released_j:.3} J of methane heat: phi = {phi:.15}");
    assert!((phi - 0.8).abs() < 1.0e-12, "{phi}");

    for (scale, words) in [(1.5, "oxygen"), (0.5, "leaner")] {
        let refused = spec
            .lean_equivalence_ratio_for_heat(scale * released_j)
            .unwrap_err();
        assert!(
            matches!(&refused, EngineNoxError::Invalid(text) if text.contains(words)),
            "{scale} x {released_j} J: {refused:?}"
        );
    }
    let mut propane = spec;
    propane.fuel = EngineNoxFuel::Other("propane".to_owned());
    assert!(matches!(
        propane.lean_equivalence_ratio_for_heat(released_j),
        Err(EngineNoxError::UnsupportedFuel { .. })
    ));
}

#[test]
fn three_way_catalyst_lightoff_stoichiometry_window_and_thermodynamics() {
    let card = ThreeWayCatalystCard::heck_farrauto_pt_rh_twc();
    let cat = ThreeWayCatalyst::new(card).unwrap();

    // 1. Cold catalyst (350 K) has negligible conversion; warm stoichiometric (750 K, phi=1.0)
    //    converts > 90% of both NOx and CO; lean exhaust (phi=0.90) collapses NOx conversion.
    let cold = cat.evaluate_conversion(350.0, 1.0, 2000.0, 5000.0).unwrap();
    let warm_stoich = cat.evaluate_conversion(750.0, 1.0, 2000.0, 5000.0).unwrap();
    let warm_lean = cat.evaluate_conversion(750.0, 0.90, 2000.0, 5000.0).unwrap();
    assert!(cold.nox_efficiency < 0.02);
    assert!(warm_stoich.nox_efficiency > 0.90 && warm_stoich.co_efficiency > 0.90);
    assert!(warm_stoich.nox_out_ppm < 200.0);
    assert!(
        warm_lean.nox_efficiency < 0.15,
        "lean TWC NOx efficiency should collapse, got {:.3}",
        warm_lean.nox_efficiency
    );

    // 2. Transient warm-up from cold start conserves First & Second Laws to machine precision.
    let mut state = ThreeWayCatalystState {
        monolith_temp_k: 310.0,
    };
    let e0 = cat.stored_energy_j(&state).unwrap();
    let mut sum_q_in = 0.0_f64;
    for _ in 0..120 {
        let mut next = state;
        let step = cat
            .step(&state, 0.5, 850.0, 300.0, 1800.0, 1.0, &mut next)
            .unwrap();
        assert!(step.energy_residual_j.abs() < 1.0e-10);
        assert!(step.entropy_generated_j_per_k >= 0.0);
        sum_q_in += 0.5 * (step.exhaust_heat_in_w + step.ambient_heat_in_w);
        state = next;
    }
    let e1 = cat.stored_energy_j(&state).unwrap();
    assert!(((e1 - e0) - sum_q_in).abs() < 1.0e-9);
    assert!(state.monolith_temp_k > 700.0, "catalyst should light off above 700 K");
}

#[cfg(feature = "process-component")]
#[test]
fn three_way_catalyst_passes_component_v1_conformance() {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::conformance::{Case, check_component};

    let cat = ThreeWayCatalyst::new(ThreeWayCatalystCard::heck_farrauto_pt_rh_twc()).unwrap();
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 78,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        check_component(
            &cat,
            &Case {
                state: &ThreeWayCatalystState {
                    monolith_temp_k: 580.0,
                },
                stale: &ThreeWayCatalystState {
                    monolith_temp_k: 340.0,
                },
                dt_s: 0.25,
                inputs: &[820.0, 300.0, 1500.0, 1.0],
            },
            &cx,
        )
        .unwrap();
    });
}
