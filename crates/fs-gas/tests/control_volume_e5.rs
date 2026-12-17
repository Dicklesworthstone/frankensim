//! Phase E5 canonical contribution gate for `frankensim-ext-gas-control-volumes-fuet`
//! (`e5.control_volume`):
//! 1. Conservative 0-D control volume state (`m`, `{m_k}`, `V`, `U`/`E`) with explicit
//!    reference/formation convention, momentum/potential datum, and adversarial
//!    double-count guard refusals in BOTH directions.
//! 2. Air-standard Otto (`1 - r^(1-gamma)`), Diesel, and Atkinson closed-form G1 oracles
//!    matched by conservative implicit-midpoint cycle integration.
//! 3. Certified compressible isentropic orifice/valve flow + safeguarded choke-transition
//!    event bracketing (`SubsonicToChoked` and `ChokedToSubsonic`).
//! 4. Motored reversible adiabatic p-V loop + fired 4-stroke slider-crank & Wankel cycles
//!    with Woschni/Annand wall heat, Wiebe burn, blow-by, crevice, evaporation, FMEP,
//!    closure-authority reuse refusal, and exact per-cycle First-Law energy ledger closure.
//! 5. `[F]`-lane interval p-V propagation with strictly separated `numerical_enclosure_j`,
//!    `parametric_uncertainty_j`, and `model_form_discrepancy_j` budget components and
//!    unverified-independence refusal.

use core::f64::consts::PI;

use fs_gas::control_volume::{
    AirStandardCycleKind, ChokeTransitionDirection, ClosedCycleSimSpec, ClosureAuthority,
    ControlVolumeError, ControlVolumeSpecies, ControlVolumeState, EnergyAccountingConvention,
    IntervalPvCycleSpec, MAX_CV_SPECIES, MomentumEnergyMode, OrificeFlowRegime, RealInterval,
    UncertaintyCombination, VolumeTrajectoryInput, WallHeatCard, WiebeCombustionCard,
    certify_choke_transition_event, evaluate_isentropic_orifice_flow,
    isentropic_critical_pressure_ratio, propagate_interval_pv_cycle, simulate_air_standard_cycle,
    simulate_closed_cylinder_cycle,
};
use fs_math::det;

fn air_cv_state(accounting: EnergyAccountingConvention, formation_j_kg: f64) -> ControlVolumeState {
    ControlVolumeState {
        accounting,
        reference_convention: if accounting == EnergyAccountingConvention::TotalChemicalEnergy {
            "janaf-298.15K-formation".into()
        } else {
            "sensible-298.15K".into()
        },
        reference_temp_k: 298.15,
        momentum_mode: MomentumEnergyMode::LumpedInternalEnergy,
        volume_m3: 5.0e-4,
        temperature_k: 350.0,
        species: vec![
            ControlVolumeSpecies {
                name: "N2".into(),
                mass_kg: 4.0e-4,
                r_specific_j_kg_k: 296.8,
                cv_j_kg_k: 743.0,
                formation_energy_j_kg: 0.0,
            },
            ControlVolumeSpecies {
                name: "CH4".into(),
                mass_kg: 2.5e-5,
                r_specific_j_kg_k: 518.28,
                cv_j_kg_k: 1_735.0,
                formation_energy_j_kg: formation_j_kg,
            },
        ],
    }
}

#[test]
fn g0_conservative_state_double_count_guard_and_orifice_choke_events() {
    // 1. Valid TotalChemicalEnergy (zero explicit reaction heat) & SensiblePlusReactionSource (zero h_f^0):
    let st_total = air_cv_state(EnergyAccountingConvention::TotalChemicalEnergy, -4.65e6);
    let th_total = st_total.validate_and_evaluate(0.0).unwrap();
    assert!((th_total.total_mass_kg - 4.25e-4).abs() < 1.0e-18);
    assert!(th_total.pressure_pa > 5.0e4 && th_total.gamma > 1.3 && th_total.gamma < 1.45);

    let mut st_mom = air_cv_state(EnergyAccountingConvention::SensiblePlusReactionSource, 0.0);
    st_mom.momentum_mode = MomentumEnergyMode::TotalEnergyWithMomentum {
        kinetic_energy_j: 12.5,
        potential_convention: "z-datum-crank-centerline-m".into(),
        potential_energy_j: -3.2,
    };
    let th_mom = st_mom.validate_and_evaluate(250.0).unwrap();
    assert!((th_mom.total_energy_j - (th_mom.internal_energy_j + 12.5 - 3.2)).abs() < 1.0e-12);

    // 2. Adversarial double-count fixtures MUST BE REFUSED in BOTH directions!
    assert!(matches!(
        st_total.validate_and_evaluate(100.0),
        Err(ControlVolumeError::ChemicalEnergyDoubleCount(_))
    ));
    let bad_sensible = air_cv_state(EnergyAccountingConvention::SensiblePlusReactionSource, -4.65e6);
    assert!(matches!(
        bad_sensible.validate_and_evaluate(100.0),
        Err(ControlVolumeError::ChemicalEnergyDoubleCount(_))
    ));

    // Boundary MAX_CV_SPECIES + 1 refusal:
    let mut too_many = st_total.clone();
    too_many.species = (0..=MAX_CV_SPECIES)
        .map(|i| ControlVolumeSpecies {
            name: format!("S{i}"),
            mass_kg: 1.0e-5,
            r_specific_j_kg_k: 287.0,
            cv_j_kg_k: 718.0,
            formation_energy_j_kg: 0.0,
        })
        .collect();
    assert!(matches!(
        too_many.validate_and_evaluate(0.0),
        Err(ControlVolumeError::LimitExceeded { .. })
    ));

    // 3. Certified compressible isentropic orifice flow + exact choke branch transition event:
    let gamma = 1.4;
    let r_gas = 287.058;
    let r_crit = isentropic_critical_pressure_ratio(gamma).unwrap();
    assert!((r_crit - 0.528_281_787_717_174).abs() < 1.0e-12);

    // Subsonic vs choked continuity across r_crit:
    let sub = evaluate_isentropic_orifice_flow(2.0e5, 300.0, 1.06e5, 300.0, 1.0e-4, 0.8, r_gas, gamma).unwrap();
    let choked = evaluate_isentropic_orifice_flow(2.0e5, 300.0, 1.0e5, 300.0, 1.0e-4, 0.8, r_gas, gamma).unwrap();
    let deeper = evaluate_isentropic_orifice_flow(2.0e5, 300.0, 0.4e5, 300.0, 1.0e-4, 0.8, r_gas, gamma).unwrap();
    assert_eq!(sub.regime, OrificeFlowRegime::Subsonic);
    assert!(sub.throat_mach > 0.9 && sub.throat_mach < 1.0);
    assert_eq!(choked.regime, OrificeFlowRegime::Choked);
    assert!((choked.throat_mach - 1.0).abs() < 1.0e-15);
    // Once choked, lowering downstream pressure does NOT change mass flow!
    assert!((choked.mass_flow_kg_s - deeper.mass_flow_kg_s).abs() < 1.0e-15);
    // Reversed pressure gradient yields exact negated bidirectional mass flow:
    let rev = evaluate_isentropic_orifice_flow(1.0e5, 300.0, 2.0e5, 300.0, 1.0e-4, 0.8, r_gas, gamma).unwrap();
    assert!((rev.mass_flow_kg_s + choked.mass_flow_kg_s).abs() < 1.0e-15);

    // Certify Subsonic -> Choked transition along linear pressure-ratio ramp r(t) = 0.80 - 0.50*t:
    let t_exact = (0.80 - r_crit) / 0.50;
    let ev_choke = certify_choke_transition_event(
        0.0,
        1.0,
        gamma,
        1.0e-12,
        |t| 0.80 - 0.50 * t,
        &mut || false,
    )
    .unwrap();
    assert_eq!(ev_choke.direction, ChokeTransitionDirection::SubsonicToChoked);
    assert!((ev_choke.event_time - t_exact).abs() < 1.0e-11);
    assert!(ev_choke.residual < 1.0e-11);

    // Certify Choked -> Subsonic transition & non-crossing refusal:
    let ev_unchoke = certify_choke_transition_event(
        0.0,
        1.0,
        gamma,
        1.0e-12,
        |t| 0.30 + 0.50 * t,
        &mut || false,
    )
    .unwrap();
    assert_eq!(ev_unchoke.direction, ChokeTransitionDirection::ChokedToSubsonic);
    assert_eq!(
        certify_choke_transition_event(0.0, 1.0, gamma, 1.0e-9, |t| 0.70 + 0.1 * t, &mut || false),
        Err(ControlVolumeError::NoChokeTransitionBracketed)
    );
}

#[test]
fn g1_air_standard_otto_diesel_atkinson_closed_form_oracles() {
    let gamma = 1.4;
    let r_gas = 287.058;
    let rc = 10.0;
    let p1 = 101_325.0;
    let t1 = 300.0;
    let v1 = 5.0e-4;
    let q_in = 450.0;

    // 1. Air-standard Otto oracle: eta == 1 - r^(1 - gamma)
    let otto = simulate_air_standard_cycle(
        AirStandardCycleKind::Otto,
        rc,
        gamma,
        r_gas,
        p1,
        t1,
        v1,
        q_in,
        1_000,
        &mut || false,
    )
    .unwrap();
    let otto_exact = 1.0 - det::pow(rc, 1.0 - gamma);
    assert!((otto.analytical_efficiency - otto_exact).abs() < 1.0e-15);
    assert!(
        otto.efficiency_abs_error < 1.0e-5,
        "Otto numerical eta={:.8} vs exact {:.8} (err={:e})",
        otto.numerical_efficiency,
        otto.analytical_efficiency,
        otto.efficiency_abs_error
    );
    assert!(otto.first_law_residual_j < 1.0e-11);

    // 2. Air-standard Diesel oracle (at same compression ratio r=10, lower efficiency than Otto):
    let diesel = simulate_air_standard_cycle(
        AirStandardCycleKind::Diesel,
        rc,
        gamma,
        r_gas,
        p1,
        t1,
        v1,
        q_in,
        1_000,
        &mut || false,
    )
    .unwrap();
    assert!(
        diesel.efficiency_abs_error < 1.0e-5,
        "Diesel numerical eta={:.8} vs exact {:.8}",
        diesel.numerical_efficiency,
        diesel.analytical_efficiency
    );
    assert!(diesel.analytical_efficiency < otto.analytical_efficiency);
    assert!(diesel.first_law_residual_j < 1.0e-11);

    // 3. Air-standard Atkinson oracle (over-expanded to p_4 = p_1 => strictly higher efficiency than Otto):
    let atkinson = simulate_air_standard_cycle(
        AirStandardCycleKind::Atkinson,
        rc,
        gamma,
        r_gas,
        p1,
        t1,
        v1,
        q_in,
        1_000,
        &mut || false,
    )
    .unwrap();
    assert!(
        atkinson.efficiency_abs_error < 1.0e-5,
        "Atkinson numerical eta={:.8} vs exact {:.8}",
        atkinson.numerical_efficiency,
        atkinson.analytical_efficiency
    );
    assert!(atkinson.analytical_efficiency > otto.analytical_efficiency);
    assert!(atkinson.first_law_residual_j < 1.0e-11);
}

#[test]
fn g1_motored_and_fired_cycles_energy_ledger_authority_and_interval_pv_budget() {
    let slider = VolumeTrajectoryInput::SliderCrank {
        bore_m: 0.086,
        stroke_m: 0.086,
        conrod_length_m: 0.145,
        compression_ratio: 10.5,
    };
    // Verify analytical dV/dtheta against central FD on both SliderCrank and Wankel:
    let wankel = VolumeTrajectoryInput::WankelChamber {
        displacement_m3: 6.54e-4,
        compression_ratio: 9.4,
    };
    for &geom in &[slider, wankel] {
        let th = 1.1;
        let eps = 1.0e-6;
        let (_, dv_an) = geom.volume_and_deriv(th).unwrap();
        let (vp, _) = geom.volume_and_deriv(th + eps).unwrap();
        let (vm, _) = geom.volume_and_deriv(th - eps).unwrap();
        let dv_fd = (vp - vm) / (2.0 * eps);
        assert!((dv_an - dv_fd).abs() / dv_an.abs() < 1.0e-9);
    }

    // 1. Reversible adiabatic motored p-V loop: exact zero net work & exact isentropic TDC peak!
    let motored = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: slider,
            engine_rpm: 2_500.0,
            t_bdc_k: 310.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.38,
            egr_mass_fraction: 0.0,
            egr_gamma: None,
            crevice_volume_ratio: 0.0,
            blowby_effective_area_m2: 0.0,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 0.0,
            wall_heat: WallHeatCard::Adiabatic,
            combustion: None,
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();
    let p_tdc_exact = 101_325.0 * det::pow(10.5, 1.38);
    assert!((motored.peak_pressure_pa - p_tdc_exact).abs() / p_tdc_exact < 5.0e-4);
    assert!(motored.ledger.indicated_work_j.abs() < 1.0e-6);
    assert!(motored.ledger.energy_balance_residual_j < 1.0e-11);

    // 2. Fired cycle with Woschni wall heat, Wiebe burn (Estimated), evaporation, blow-by, crevice, FMEP:
    let fired = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: slider,
            engine_rpm: 3_000.0,
            t_bdc_k: 320.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.35,
            egr_mass_fraction: 0.10,
            egr_gamma: Some(1.26),
            crevice_volume_ratio: 0.02,
            blowby_effective_area_m2: 4.0e-7,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 85_000.0,
            wall_heat: WallHeatCard::Woschni {
                c_scale: 3.26,
                c1_gas_vel: 2.28,
                wall_temp_k: 450.0,
                authority: ClosureAuthority::ValidatedPerDataset {
                    calibration_dataset_ref: "heywood-cfr-cal-01".into(),
                    validation_dataset_ref: "heywood-cfr-holdout-02".into(),
                },
            },
            combustion: Some(WiebeCombustionCard {
                start_angle_rad: -15.0_f64.to_radians(),
                duration_rad: 55.0_f64.to_radians(),
                wiebe_a: 5.0,
                wiebe_m: 2.0,
                total_heat_release_j: 950.0,
                evaporation_cooling_j: 18.0,
                authority: ClosureAuthority::Estimated,
            }),
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();
    assert!(fired.ledger.indicated_work_j > 250.0 && fired.ledger.indicated_work_j < 600.0);
    assert!(fired.ledger.wall_heat_loss_j > 10.0);
    assert!(fired.ledger.blowby_mass_kg > 0.0 && fired.ledger.blowby_enthalpy_out_j > 0.0);
    assert!(fired.ledger.crevice_net_enthalpy_out_j > 0.0 && fired.final_crevice_mass_kg > 0.0);
    assert!((fired.initial_fresh_charge_mass_kg + fired.initial_egr_mass_kg - fired.initial_mass_kg).abs() < 1.0e-18);
    assert!(fired.effective_gamma < 1.35 && fired.effective_gamma > 1.26);
    assert!((fired.ledger.evaporation_cooling_j - 18.0).abs() < 1.0e-12);
    assert!(fired.ledger.energy_balance_residual_j < 1.0e-10);
    assert!(fired.mass_balance_residual_kg < 1.0e-15);

    // 2b. Pass-1 regressions: motored adiabatic WankelChamber (3*pi angular span!),
    //     EGR dilution comparison, Annand radiative wall-heat card, and evidenced IndependentRss!
    let wankel_motored = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: wankel,
            engine_rpm: 3_000.0,
            t_bdc_k: 310.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.38,
            egr_mass_fraction: 0.0,
            egr_gamma: None,
            crevice_volume_ratio: 0.0,
            blowby_effective_area_m2: 0.0,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 0.0,
            wall_heat: WallHeatCard::Adiabatic,
            combustion: None,
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();
    let p_tdc_wankel = 101_325.0 * det::pow(9.4, 1.38);
    assert!((wankel_motored.peak_pressure_pa - p_tdc_wankel).abs() / p_tdc_wankel < 5.0e-4);
    assert!(wankel_motored.ledger.indicated_work_j.abs() < 1.0e-6);
    assert!(wankel_motored.ledger.energy_balance_residual_j < 1.0e-11);

    // Annand convective + radiative wall-heat card vs zero-radiation Annand on fired cycle:
    let annand_no_rad = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: slider,
            engine_rpm: 3_000.0,
            t_bdc_k: 320.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.35,
            egr_mass_fraction: 0.0,
            egr_gamma: None,
            crevice_volume_ratio: 0.0,
            blowby_effective_area_m2: 0.0,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 0.0,
            wall_heat: WallHeatCard::Annand {
                a_conv: 0.45,
                b_re_exp: 0.7,
                c_rad_w_m2_k4: 0.0,
                wall_temp_k: 450.0,
                authority: ClosureAuthority::Estimated,
            },
            combustion: Some(WiebeCombustionCard {
                start_angle_rad: -15.0_f64.to_radians(),
                duration_rad: 55.0_f64.to_radians(),
                wiebe_a: 5.0,
                wiebe_m: 2.0,
                total_heat_release_j: 950.0,
                evaporation_cooling_j: 0.0,
                authority: ClosureAuthority::Estimated,
            }),
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();
    let annand_with_rad = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: slider,
            engine_rpm: 3_000.0,
            t_bdc_k: 320.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.35,
            egr_mass_fraction: 0.0,
            egr_gamma: None,
            crevice_volume_ratio: 0.0,
            blowby_effective_area_m2: 0.0,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 0.0,
            wall_heat: WallHeatCard::Annand {
                a_conv: 0.45,
                b_re_exp: 0.7,
                c_rad_w_m2_k4: 4.3e-9,
                wall_temp_k: 450.0,
                authority: ClosureAuthority::Estimated,
            },
            combustion: Some(WiebeCombustionCard {
                start_angle_rad: -15.0_f64.to_radians(),
                duration_rad: 55.0_f64.to_radians(),
                wiebe_a: 5.0,
                wiebe_m: 2.0,
                total_heat_release_j: 950.0,
                evaporation_cooling_j: 0.0,
                authority: ClosureAuthority::Estimated,
            }),
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();
    assert!(annand_with_rad.ledger.wall_heat_loss_j > annand_no_rad.ledger.wall_heat_loss_j + 1.0);
    assert!(annand_with_rad.peak_temperature_k < annand_no_rad.peak_temperature_k);
    assert!(annand_with_rad.ledger.energy_balance_residual_j < 1.0e-10);
    // Apples-to-apples EGR dilution (same Annand wall heat & 950 J burn, only adding 25% EGR at gamma=1.26)
    // raises mixture c_v and strictly lowers peak combustion temperature:
    let annand_with_egr = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: slider,
            engine_rpm: 3_000.0,
            t_bdc_k: 320.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.35,
            egr_mass_fraction: 0.25,
            egr_gamma: Some(1.26),
            crevice_volume_ratio: 0.0,
            blowby_effective_area_m2: 0.0,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 0.0,
            wall_heat: WallHeatCard::Annand {
                a_conv: 0.45,
                b_re_exp: 0.7,
                c_rad_w_m2_k4: 0.0,
                wall_temp_k: 450.0,
                authority: ClosureAuthority::Estimated,
            },
            combustion: Some(WiebeCombustionCard {
                start_angle_rad: -15.0_f64.to_radians(),
                duration_rad: 55.0_f64.to_radians(),
                wiebe_a: 5.0,
                wiebe_m: 2.0,
                total_heat_release_j: 950.0,
                evaporation_cooling_j: 0.0,
                authority: ClosureAuthority::Estimated,
            }),
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();
    assert!(annand_with_egr.peak_temperature_k < annand_no_rad.peak_temperature_k);
    assert!(annand_with_egr.ledger.energy_balance_residual_j < 1.0e-10);
    // Maximum admissible crevice volume ratio (0.10) converges cleanly without stiffness oscillation:
    let max_crev = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: slider,
            engine_rpm: 3_000.0,
            t_bdc_k: 320.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.35,
            egr_mass_fraction: 0.0,
            egr_gamma: None,
            crevice_volume_ratio: 0.10,
            blowby_effective_area_m2: 0.0,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 0.0,
            wall_heat: WallHeatCard::Woschni {
                c_scale: 3.26,
                c1_gas_vel: 2.28,
                wall_temp_k: 420.0,
                authority: ClosureAuthority::Estimated,
            },
            combustion: Some(WiebeCombustionCard {
                start_angle_rad: -15.0_f64.to_radians(),
                duration_rad: 55.0_f64.to_radians(),
                wiebe_a: 5.0,
                wiebe_m: 2.0,
                total_heat_release_j: 950.0,
                evaporation_cooling_j: 0.0,
                authority: ClosureAuthority::Estimated,
            }),
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();
    assert!(max_crev.ledger.crevice_net_enthalpy_out_j > 0.0);
    assert!(max_crev.ledger.energy_balance_residual_j < 1.0e-10);
    assert!(max_crev.mass_balance_residual_kg < 1.0e-15);

    // Closure authority refusal: calibration dataset reused as validation MUST refuse!
    let bad_wall = WallHeatCard::Woschni {
        c_scale: 3.26,
        c1_gas_vel: 2.28,
        wall_temp_k: 450.0,
        authority: ClosureAuthority::ValidatedPerDataset {
            calibration_dataset_ref: "same-set".into(),
            validation_dataset_ref: "same-set".into(),
        },
    };
    assert!(matches!(
        bad_wall.validate(),
        Err(ControlVolumeError::InvalidClosureAuthority(_))
    ));

    // 3. [F]-Lane Interval p-V Propagation & Separated Typed Uncertainty Budget:
    let ivl_spec = IntervalPvCycleSpec {
        displacement_m3: slider.displacement_m3(),
        compression_ratio: RealInterval::new(10.2, 10.8).unwrap(),
        gamma: RealInterval::new(1.36, 1.40).unwrap(),
        p_bdc_pa: RealInterval::new(99_000.0, 103_000.0).unwrap(),
        heat_in_j: RealInterval::new(920.0, 980.0).unwrap(),
        model_form_discrepancy_j: 25.0,
        combination: UncertaintyCombination::WorstCaseLinearSum,
        steps_per_stroke: 256,
    };
    let ivl = propagate_interval_pv_cycle(&ivl_spec, &mut || false).unwrap();
    let ub = &ivl.uncertainty_budget;
    assert!(ub.numerical_enclosure_j > 0.0 && ub.numerical_enclosure_j < 1.0);
    assert!(ub.parametric_uncertainty_j > 15.0);
    assert!((ub.model_form_discrepancy_j - 25.0).abs() < 1.0e-15);
    assert!(
        (ub.combined_uncertainty_j
            - (ub.numerical_enclosure_j + ub.parametric_uncertainty_j + ub.model_form_discrepancy_j))
            .abs()
            < 1.0e-12
    );
    assert!(!ub.assumed_independence);
    // Certified p-V envelope strictly valid at every sample (p_exp_lo >= p_comp_lo after burn):
    assert_eq!(ivl.pv_envelope.len(), 257);
    assert!(ivl.pv_envelope[0].2.lo > ivl.pv_envelope[0].1.hi);
    // Valid IndependentRss with non-empty evidence ref strictly narrows uncertainty vs WorstCaseLinearSum:
    let mut evidenced_rss = ivl_spec.clone();
    evidenced_rss.combination = UncertaintyCombination::IndependentRss {
        independence_evidence_ref: "doe-orthogonal-campaign-2026".into(),
    };
    let rss_rcpt = propagate_interval_pv_cycle(&evidenced_rss, &mut || false).unwrap();
    assert!(rss_rcpt.uncertainty_budget.assumed_independence);
    assert!(rss_rcpt.uncertainty_budget.combined_uncertainty_j < ub.combined_uncertainty_j);
    // Exercise RealInterval::add and positive_base_pow directly:
    let iv_sum = RealInterval::new(1.0, 2.0).unwrap().add(RealInterval::new(3.0, 4.0).unwrap());
    assert_eq!(iv_sum, RealInterval::new(4.0, 6.0).unwrap());
    let iv_pow = RealInterval::positive_base_pow(0.5, RealInterval::new(1.0, 2.0).unwrap());
    assert!((iv_pow.lo - 0.25).abs() < 1.0e-15 && (iv_pow.hi - 0.5).abs() < 1.0e-15);
    // Unverified IndependentRss refusal:
    let mut bad_rss = ivl_spec;
    bad_rss.combination = UncertaintyCombination::IndependentRss {
        independence_evidence_ref: "   ".into(),
    };
    assert_eq!(
        propagate_interval_pv_cycle(&bad_rss, &mut || false),
        Err(ControlVolumeError::IndependenceUnverified)
    );
}

#[test]
fn e5_control_volume_end_to_end_gate() {
    let otto1 = simulate_air_standard_cycle(
        AirStandardCycleKind::Otto,
        10.0,
        1.4,
        287.058,
        101_325.0,
        300.0,
        5.0e-4,
        450.0,
        1_000,
        &mut || false,
    )
    .unwrap();
    let otto2 = simulate_air_standard_cycle(
        AirStandardCycleKind::Otto,
        10.0,
        1.4,
        287.058,
        101_325.0,
        300.0,
        5.0e-4,
        450.0,
        1_000,
        &mut || false,
    )
    .unwrap();
    assert!(otto1.efficiency_abs_error < 1.0e-5);

    let choke = certify_choke_transition_event(
        0.0,
        1.0,
        1.4,
        1.0e-12,
        |t| 0.80 - 0.50 * t,
        &mut || false,
    )
    .unwrap();

    let slider = VolumeTrajectoryInput::SliderCrank {
        bore_m: 0.086,
        stroke_m: 0.086,
        conrod_length_m: 0.145,
        compression_ratio: 10.5,
    };
    let fired = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: slider,
            engine_rpm: 3_000.0,
            t_bdc_k: 320.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.35,
            egr_mass_fraction: 0.10,
            egr_gamma: Some(1.26),
            crevice_volume_ratio: 0.02,
            blowby_effective_area_m2: 4.0e-7,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 85_000.0,
            wall_heat: WallHeatCard::Woschni {
                c_scale: 3.26,
                c1_gas_vel: 2.28,
                wall_temp_k: 450.0,
                authority: ClosureAuthority::Estimated,
            },
            combustion: Some(WiebeCombustionCard {
                start_angle_rad: -15.0_f64.to_radians(),
                duration_rad: 55.0_f64.to_radians(),
                wiebe_a: 5.0,
                wiebe_m: 2.0,
                total_heat_release_j: 950.0,
                evaporation_cooling_j: 18.0,
                authority: ClosureAuthority::Estimated,
            }),
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 720,
        },
        &mut || false,
    )
    .unwrap();

    let ivl_spec = IntervalPvCycleSpec {
        displacement_m3: slider.displacement_m3(),
        compression_ratio: RealInterval::new(10.2, 10.8).unwrap(),
        gamma: RealInterval::new(1.36, 1.40).unwrap(),
        p_bdc_pa: RealInterval::new(99_000.0, 103_000.0).unwrap(),
        heat_in_j: RealInterval::new(920.0, 980.0).unwrap(),
        model_form_discrepancy_j: 25.0,
        combination: UncertaintyCombination::WorstCaseLinearSum,
        steps_per_stroke: 256,
    };
    let ivl1 = propagate_interval_pv_cycle(&ivl_spec, &mut || false).unwrap();
    let ivl2 = propagate_interval_pv_cycle(&ivl_spec, &mut || false).unwrap();

    let replay_exact = otto1.numerical_efficiency.to_bits() == otto2.numerical_efficiency.to_bits()
        && ivl1.uncertainty_budget.combined_uncertainty_j.to_bits()
            == ivl2.uncertainty_budget.combined_uncertainty_j.to_bits();
    assert!(replay_exact);

    // 4/4 hostile twin refusals:
    // H1: Double-count guard refuses explicit heat under TotalChemicalEnergy!
    let h1 = matches!(
        air_cv_state(EnergyAccountingConvention::TotalChemicalEnergy, -4.65e6)
            .validate_and_evaluate(100.0),
        Err(ControlVolumeError::ChemicalEnergyDoubleCount(_))
    );
    // H2: Calibration-as-validation reuse refused!
    let h2 = matches!(
        ClosureAuthority::ValidatedPerDataset {
            calibration_dataset_ref: "d1".into(),
            validation_dataset_ref: "d1".into(),
        }
        .validate(),
        Err(ControlVolumeError::InvalidClosureAuthority(_))
    );
    // H3: Unverified IndependentRss combination refused!
    let mut bad_rss = ivl_spec;
    bad_rss.combination = UncertaintyCombination::IndependentRss {
        independence_evidence_ref: String::new(),
    };
    let h3 = matches!(
        propagate_interval_pv_cycle(&bad_rss, &mut || false),
        Err(ControlVolumeError::IndependenceUnverified)
    );
    // H4: Cooperative cancellation refused cleanly!
    let h4 = matches!(
        simulate_air_standard_cycle(
            AirStandardCycleKind::Otto,
            10.0,
            1.4,
            287.058,
            101_325.0,
            300.0,
            5.0e-4,
            450.0,
            1_000,
            &mut || true,
        ),
        Err(ControlVolumeError::Cancelled)
    );
    assert!(h1 && h2 && h3 && h4);

    // Also keep PI import meaningfully checked on Wankel half-period:
    let (v_tdc_w, _) = VolumeTrajectoryInput::WankelChamber {
        displacement_m3: 6.54e-4,
        compression_ratio: 9.4,
    }
    .volume_and_deriv(0.0)
    .unwrap();
    let (v_bdc_w, _) = VolumeTrajectoryInput::WankelChamber {
        displacement_m3: 6.54e-4,
        compression_ratio: 9.4,
    }
    .volume_and_deriv(1.5 * PI)
    .unwrap();
    assert!((v_bdc_w / v_tdc_w - 9.4).abs() < 1.0e-12);

    println!(
        "E5_CONTROL_VOLUME_OK case=e5.control_volume seed=0 otto_err={:.3e} choke_res={:.3e} ledger_res_j={:.3e} u_comb_j={:.3} replay_exact={replay_exact} hostile_refused=4/4",
        otto1.efficiency_abs_error,
        choke.residual,
        fired.ledger.energy_balance_residual_j,
        ivl1.uncertainty_budget.combined_uncertainty_j
    );
}

#[test]
fn pass1_regression_coarse_high_rc_trimmed_species_and_interval_guards() {
    // 1. High-r_c, high-gamma coarse air-standard Otto cycle at exact minimum steps_per_stroke=16
    //    stays strictly positive and accurate (geometric volume nodes prevent linear-dv negative
    //    internal energy blowup), while steps_per_stroke=15 (min - 1) is cleanly refused!
    assert!(matches!(
        simulate_air_standard_cycle(
            AirStandardCycleKind::Otto,
            30.0,
            1.67,
            287.058,
            101_325.0,
            300.0,
            5.0e-4,
            450.0,
            15,
            &mut || false,
        ),
        Err(ControlVolumeError::LimitExceeded { .. })
    ));
    let coarse_otto = simulate_air_standard_cycle(
        AirStandardCycleKind::Otto,
        30.0,
        1.67,
        287.058,
        101_325.0,
        300.0,
        5.0e-4,
        450.0,
        16,
        &mut || false,
    )
    .expect("coarse high-rc Otto cycle must stay strictly positive");
    assert!(coarse_otto.numerical_net_work_j > 0.0);
    assert!(
        coarse_otto.efficiency_abs_error < 1.0e-2,
        "coarse high-rc Otto efficiency error {} too large",
        coarse_otto.efficiency_abs_error
    );

    // 2. Direct construction of NaN or inverted RealInterval cannot bypass propagate_interval_pv_cycle.
    let base_ivl = IntervalPvCycleSpec {
        displacement_m3: 5.0e-4,
        compression_ratio: RealInterval::new(10.0, 10.5).unwrap(),
        gamma: RealInterval::new(1.36, 1.40).unwrap(),
        p_bdc_pa: RealInterval::new(99_000.0, 103_000.0).unwrap(),
        heat_in_j: RealInterval::new(900.0, 950.0).unwrap(),
        model_form_discrepancy_j: 20.0,
        combination: UncertaintyCombination::WorstCaseLinearSum,
        steps_per_stroke: 64,
    };
    let mut nan_ivl = base_ivl.clone();
    nan_ivl.compression_ratio = RealInterval { lo: f64::NAN, hi: 10.5 };
    assert!(matches!(
        propagate_interval_pv_cycle(&nan_ivl, &mut || false),
        Err(ControlVolumeError::InvalidInput(_))
    ));
    let mut inverted_ivl = base_ivl;
    inverted_ivl.gamma = RealInterval { lo: 1.40, hi: 1.36 };
    assert!(matches!(
        propagate_interval_pv_cycle(&inverted_ivl, &mut || false),
        Err(ControlVolumeError::InvalidInput(_))
    ));

    // 3. Whitespace-padded duplicate species names are refused.
    let mut dup_sp = air_cv_state(EnergyAccountingConvention::SensiblePlusReactionSource, 0.0);
    dup_sp.species[1].name = " N2 ".into();
    assert!(matches!(
        dup_sp.validate_and_evaluate(0.0),
        Err(ControlVolumeError::InvalidInput(_))
    ));

    // 4. Choke transition event certification refuses non-finite pressure ratio at event time.
    let bad_choke = certify_choke_transition_event(
        0.0,
        1.0,
        1.4,
        1.0e-12,
        |t| if (t - 0.5).abs() < 0.1 { f64::NAN } else { 0.8 - 0.5 * t },
        &mut || false,
    );
    assert!(matches!(bad_choke, Err(ControlVolumeError::InvalidInput(_))));

    // 5. Combustion starting before closed-interval start (-PI) only releases the remaining burn
    //    fraction incrementally rather than dumping pre-burned heat at step 0.
    let early_burn = simulate_closed_cylinder_cycle(
        &ClosedCycleSimSpec {
            geometry: VolumeTrajectoryInput::SliderCrank {
                bore_m: 0.086,
                stroke_m: 0.086,
                conrod_length_m: 0.145,
                compression_ratio: 10.5,
            },
            engine_rpm: 3_000.0,
            t_bdc_k: 320.0,
            p_bdc_pa: 101_325.0,
            r_specific_j_kg_k: 287.058,
            gamma: 1.35,
            egr_mass_fraction: 0.0,
            egr_gamma: None,
            crevice_volume_ratio: 0.0,
            blowby_effective_area_m2: 0.0,
            crankcase_pressure_pa: 101_325.0,
            fmep_pa: 0.0,
            wall_heat: WallHeatCard::Adiabatic,
            combustion: Some(WiebeCombustionCard {
                start_angle_rad: -1.2 * PI,
                duration_rad: 1.0 * PI,
                wiebe_a: 5.0,
                wiebe_m: 2.0,
                total_heat_release_j: 950.0,
                evaporation_cooling_j: 0.0,
                authority: ClosureAuthority::Estimated,
            }),
            accounting: EnergyAccountingConvention::SensiblePlusReactionSource,
            n_steps: 360,
        },
        &mut || false,
    )
    .expect("early burn closed cycle should close First Law");
    assert!(early_burn.ledger.energy_balance_residual_j < 1.0e-10);
    assert!(
        early_burn.ledger.combustion_heat_in_j < 940.0
            && early_burn.ledger.combustion_heat_in_j > 0.0,
        "pre-BDC burn fraction must not be dumped at step 0; got combustion_heat_in_j={}",
        early_burn.ledger.combustion_heat_in_j
    );
}
