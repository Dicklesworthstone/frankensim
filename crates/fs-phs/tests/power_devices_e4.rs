//! E4 switching-device & converter models: temperature-dependent SiC/IGBT/GaN
//! cards, stray-inductance SOA refusals, PO-2 anti-double-counting, buck/boost
//! three-lane inter-lane discrepancy, and 3-phase SVPWM dead-time distortion
//! (`frankensim-ext-power-devices-e0cr`, `e4.power_devices`).

use core::f64::consts::TAU;

use fs_math::det;
use fs_phs::circuit::power_devices::{
    BuckConverterSpec, ConverterLane, MAX_CONVERTER_SAMPLES, MAX_SUBSTEPS_PER_HALF,
    MAX_SWITCHED_CYCLES, PowerDeviceCard, PowerDeviceError, PowerLossOwnershipPolicy,
    StrayAndDeadTimeParams, ThreePhaseInverterSpec, quantify_inter_lane_discrepancy,
    reconcile_converter_losses_po2, simulate_boost_converter, simulate_buck_converter,
    simulate_three_phase_svpwm_inverter, svpwm_phase_duties,
};

#[test]
fn g0_device_cards_temperature_dependence_soa_overshoot_and_po2_anti_double_count() {
    let sic = PowerDeviceCard::sic_mosfet_1200v_100a();
    let igbt = PowerDeviceCard::igbt_650v_200a();
    let gan = PowerDeviceCard::gan_hemt_650v_60a();
    let stray = StrayAndDeadTimeParams::default();

    // Temperature rises R_on(T_j) on SiC MOSFET and lowers V_f0(T_j) on IGBT; GaN has zero reverse recovery:
    let sic_cold = sic.evaluate_operating_point(800.0, 50.0, 298.15, stray).unwrap();
    let sic_hot = sic.evaluate_operating_point(800.0, 50.0, 423.15, stray).unwrap();
    assert!(sic_hot.r_on_ohm > sic_cold.r_on_ohm * 1.4, "SiC R_on must increase with T_j");
    assert!(sic_hot.e_rr_j > sic_cold.e_rr_j);

    let igbt_cold = igbt.evaluate_operating_point(400.0, 80.0, 298.15, stray).unwrap();
    let igbt_hot = igbt.evaluate_operating_point(400.0, 80.0, 423.15, stray).unwrap();
    assert!(igbt_hot.v_f0_v < igbt_cold.v_f0_v, "IGBT knee voltage drops with T_j");
    assert!(igbt_hot.e_off_j > igbt_cold.e_off_j);

    let gan_eval = gan.evaluate_operating_point(400.0, 30.0, 348.15, stray).unwrap();
    assert_eq!(gan_eval.e_rr_j, 0.0, "GaN HEMT has zero reverse-recovery charge");

    // Hostile refusal 1: Out-of-domain junction temperature refused!
    assert!(matches!(
        sic.evaluate_operating_point(800.0, 50.0, 500.0, stray),
        Err(PowerDeviceError::TemperatureOutOfValidityDomain { .. })
    ));

    // Hostile refusal 2: Stray bus inductance overshoot (V_dc + L_bus * di/dt > V_max) refused!
    let high_stray = StrayAndDeadTimeParams {
        l_bus_h: 250.0e-9, // 250 nH * 2 A/ns = +500 V overshoot -> 800 + 500 = 1300 V > 1200 V!
        turn_off_di_dt_a_s: 2.0e9,
        ..stray
    };
    assert!(matches!(
        sic.evaluate_operating_point(800.0, 50.0, 348.15, high_stray),
        Err(PowerDeviceError::SafeOperatingAreaBreach { constraint: "v_ds_overshoot", .. })
    ));

    // PO-2 anti-double-counting contract:
    // Circuit-resolved switching MUST exclude switching loss maps (refusing nonzero loss_map_w!):
    let po2_resolved = reconcile_converter_losses_po2(
        PowerLossOwnershipPolicy::CircuitResolvedSwitchingEvents,
        12.0,
        0.0,
        8.5,
        1.5,
    )
    .unwrap();
    assert!(po2_resolved.switching_map_excluded_by_po2);
    assert!((po2_resolved.thermal_heat_export_w - 22.0).abs() < 1.0e-12);

    assert!(matches!(
        reconcile_converter_losses_po2(
            PowerLossOwnershipPolicy::CircuitResolvedSwitchingEvents,
            12.0,
            7.0,
            8.5,
            1.5,
        ),
        Err(PowerDeviceError::Po2LossDoubleCount { .. })
    ));
}

#[test]
fn g1_buck_and_boost_three_lane_equivalence_ripple_and_inter_lane_discrepancy() {
    let buck = BuckConverterSpec {
        v_in_v: 400.0,
        duty: 0.5,
        f_sw_hz: 20_000.0,
        inductance_h: 500.0e-6,
        r_inductor_ohm: 0.05,
        capacitance_f: 200.0e-6,
        r_load_ohm: 10.0,
        device: PowerDeviceCard::sic_mosfet_1200v_100a(),
        junction_temp_k: 348.15,
        stray: StrayAndDeadTimeParams {
            l_bus_h: 20.0e-9,
            turn_off_di_dt_a_s: 2.0e9,
            dead_time_s: 300.0e-9,
            dead_time_diode_drop_v: 1.8,
        },
    };

    let lane_a = simulate_buck_converter(&buck, ConverterLane::AveragedStateSpace, 1, 1, &mut || false).unwrap();
    let lane_b = simulate_buck_converter(&buck, ConverterLane::CycleAveragedLoss, 1, 1, &mut || false).unwrap();
    let lane_c = simulate_buck_converter(&buck, ConverterLane::SwitchedPwm, 120, 8, &mut || false).unwrap();

    // Closed-form buck voltage ~ D * V_in = 200 V (minus small resistive/dead-time drops):
    assert!((lane_a.output_voltage_v - 198.6).abs() < 1.0);
    assert!((lane_b.output_voltage_v - lane_c.output_voltage_v).abs() < 1.5);

    // Closed-form peak-to-peak inductor ripple Delta_I = (V_in - V_out) * D / (L * f_sw) ~ 10.0 A:
    let di_expected = ((buck.v_in_v - lane_c.output_voltage_v) * buck.duty) / (buck.inductance_h * buck.f_sw_hz);
    assert!(
        (lane_c.current_ripple_pp_a - di_expected).abs() / di_expected < 0.03,
        "switched buck ripple {:.3} A vs closed-form {di_expected:.3} A",
        lane_c.current_ripple_pp_a
    );
    assert!(lane_c.current_rms_a > lane_c.output_current_a, "ripple must raise RMS current above DC average");

    // Quantified inter-lane discrepancy: Lane B (CycleAveragedLoss) matches Lane C (SwitchedPwm)
    // MUCH more closely than Lane A (AveragedStateSpace) which omits switching/dead-time losses!
    let disc_a = quantify_inter_lane_discrepancy(&lane_a, &lane_c).unwrap();
    let disc_b = quantify_inter_lane_discrepancy(&lane_b, &lane_c).unwrap();
    assert!(
        disc_b.total_loss_abs_err_w < disc_a.total_loss_abs_err_w * 0.25,
        "CycleAveragedLoss must slash loss error vs AveragedStateSpace: B={:.3} W vs A={:.3} W",
        disc_b.total_loss_abs_err_w,
        disc_a.total_loss_abs_err_w
    );
    assert!(disc_b.output_voltage_rel_err < 0.01 && disc_b.rms_current_rel_err < 0.01);
    assert!(
        lane_c.power_closure_residual_w <= 1.0e-12 * lane_c.input_power_w.max(1.0),
        "lane_c First-Law closure residual too large: {:e} W (p_in={:.6}, p_out={:.6}, loss={:.6})",
        lane_c.power_closure_residual_w,
        lane_c.input_power_w,
        lane_c.output_power_w,
        lane_c.loss_receipt.thermal_heat_export_w
    );

    // Boost closed-form check: V_in = 200 V, D = 0.5 -> Averaged ~ 393.5 V, CycleAveragedLoss
    // with symmetric dead-time freewheeling (d'_eff = 0.506) ~ 388.95 V:
    let boost = BuckConverterSpec { v_in_v: 200.0, duty: 0.5, r_load_ohm: 20.0, ..buck };
    let boost_a = simulate_boost_converter(&boost, ConverterLane::AveragedStateSpace).unwrap();
    let boost_b = simulate_boost_converter(&boost, ConverterLane::CycleAveragedLoss).unwrap();
    let dev_boost = boost
        .device
        .evaluate_operating_point(400.0, 40.0, boost.junction_temp_k, boost.stray)
        .unwrap();
    let r_ser_boost = boost.r_inductor_ohm + dev_boost.r_on_ohm;
    let v_boost_a_exact = (200.0 * 0.5) / (0.25 + r_ser_boost / 20.0);
    let dead_f = boost.f_sw_hz * boost.stray.dead_time_s;
    let d_pe = 0.5 + dead_f;
    let v_boost_b_exact = ((200.0 - 2.0 * dead_f * boost.stray.dead_time_diode_drop_v) * d_pe)
        / (d_pe * d_pe + r_ser_boost / 20.0);
    assert!(
        (boost_a.output_voltage_v - v_boost_a_exact).abs() < 1.0e-9,
        "boost averaged {:.6} vs exact {v_boost_a_exact:.6}",
        boost_a.output_voltage_v
    );
    assert!(
        (boost_b.output_voltage_v - v_boost_b_exact).abs() < 1.0e-9,
        "boost cycle-loss {:.6} vs exact {v_boost_b_exact:.6}",
        boost_b.output_voltage_v
    );
    assert!(boost_b.output_voltage_v < boost_a.output_voltage_v - 3.0);
    assert!(boost_b.efficiency > 0.90 && boost_b.efficiency < 1.0);
    assert!(boost_a.power_closure_residual_w < 1.0e-11);
    assert!(boost_b.power_closure_residual_w < 1.0e-11);

    // Pass-1 regression: IGBT buck with nonzero threshold knee voltage V_f0(T_j) > 0 closes
    // independent First-Law power to <= 1e-12 * P_in across ALL THREE lanes!
    let igbt_buck = BuckConverterSpec {
        v_in_v: 400.0,
        duty: 0.5,
        f_sw_hz: 15_000.0,
        inductance_h: 800.0e-6,
        r_inductor_ohm: 0.04,
        capacitance_f: 250.0e-6,
        r_load_ohm: 10.0,
        device: PowerDeviceCard::igbt_650v_200a(),
        junction_temp_k: 348.15,
        stray: StrayAndDeadTimeParams {
            l_bus_h: 20.0e-9,
            turn_off_di_dt_a_s: 1.5e9,
            dead_time_s: 500.0e-9,
            dead_time_diode_drop_v: 1.6,
        },
    };
    for &lane in &[
        ConverterLane::AveragedStateSpace,
        ConverterLane::CycleAveragedLoss,
        ConverterLane::SwitchedPwm,
    ] {
        let r = simulate_buck_converter(&igbt_buck, lane, 80, 6, &mut || false).unwrap();
        assert!(
            r.power_closure_residual_w <= 1.0e-12 * r.input_power_w.max(1.0),
            "IGBT buck {lane:?} First-Law closure residual {:e} W on P_in={:.3} W",
            r.power_closure_residual_w,
            r.input_power_w
        );
    }
}

#[test]
fn g1_three_phase_svpwm_inverter_linear_bus_utilization_and_dead_time_harmonic_distortion() {
    // Verify exact 6-sector SVPWM linear modulation reaches V_dc / sqrt(3) without overmodulation!
    let v_dc = 400.0;
    let v_max_svpwm = v_dc / det::sqrt(3.0);
    for k in 0..12 {
        let ang = TAU * (k as f64) / 12.0;
        let (duties, sec, ovm) =
            svpwm_phase_duties(0.999 * v_max_svpwm * det::cos(ang), 0.999 * v_max_svpwm * det::sin(ang), v_dc)
                .unwrap();
        assert!(!ovm && (1..=6).contains(&sec));
        for d in duties {
            assert!((0.0..=1.0).contains(&d));
        }
    }

    let base_inv = ThreePhaseInverterSpec {
        v_dc_v: 400.0,
        modulation_index: 0.85,
        f_fundamental_hz: 100.0,
        f_sw_hz: 20_000.0,
        r_phase_ohm: 4.0,
        l_phase_h: 2.0e-3,
        device: PowerDeviceCard::sic_mosfet_1200v_100a(),
        junction_temp_k: 353.15,
        stray: StrayAndDeadTimeParams {
            l_bus_h: 25.0e-9,
            turn_off_di_dt_a_s: 2.0e9,
            dead_time_s: 0.0,
            dead_time_diode_drop_v: 1.8,
        },
    };
    let ideal_inv = simulate_three_phase_svpwm_inverter(&base_inv, ConverterLane::SwitchedPwm, 120, &mut || false).unwrap();
    assert!(
        ideal_inv.dead_time_thd_5_7 < 1.0e-10,
        "zero dead-time SVPWM must produce clean fundamental with ~0 5th/7th harmonics: got {:e}",
        ideal_inv.dead_time_thd_5_7
    );

    // Enable 1.5 us dead time at 20 kHz (3% of switching period = 12 V square-wave voltage distortion!):
    let mut dead_inv_spec = base_inv.clone();
    dead_inv_spec.stray.dead_time_s = 1.5e-6;
    let dead_inv = simulate_three_phase_svpwm_inverter(&dead_inv_spec, ConverterLane::SwitchedPwm, 120, &mut || false).unwrap();
    // Dead time MUST lower fundamental voltage AND inject real 5th & 7th harmonic distortion!
    assert!(dead_inv.fundamental_phase_v_peak < ideal_inv.fundamental_phase_v_peak - 5.0);
    assert!(dead_inv.harmonic_5_v_peak > 1.0 && dead_inv.harmonic_7_v_peak > 0.5);
    assert!(dead_inv.dead_time_thd_5_7 > 0.01);
    assert!(dead_inv.operating.power_closure_residual_w < 1.0e-10);

    // Pass-1 regression: SwitchedPwm 3-phase inverter runs genuine 7-segment discrete carrier
    // switching ({0, V_dc}), measuring real carrier current ripple and closing First-Law power
    // independently from switched DC-link current, and matching CycleAveragedLoss closely:
    assert!(
        ideal_inv.operating.current_ripple_pp_a > 0.5,
        "7-segment switched SVPWM must produce real non-zero carrier current ripple, got {}",
        ideal_inv.operating.current_ripple_pp_a
    );
    assert!(ideal_inv.operating.power_closure_residual_w < 1.0e-10);
    let cyc_inv = simulate_three_phase_svpwm_inverter(&dead_inv_spec, ConverterLane::CycleAveragedLoss, 200, &mut || false).unwrap();
    let inv_disc = quantify_inter_lane_discrepancy(&cyc_inv.operating, &dead_inv.operating).unwrap();
    assert!(
        inv_disc.output_voltage_rel_err < 0.02 && inv_disc.rms_current_rel_err < 0.02,
        "CycleAveragedLoss vs 7-segment SwitchedPwm inverter mismatch: v_rel={:.4}, i_rel={:.4}",
        inv_disc.output_voltage_rel_err,
        inv_disc.rms_current_rel_err
    );
    assert!(cyc_inv.operating.power_closure_residual_w < 1.0e-10);

    // Pass-1 regression: declared maximum+1 caps & dead_time_s validation on buck & inverter:
    let cap_buck = BuckConverterSpec {
        v_in_v: 400.0,
        duty: 0.5,
        f_sw_hz: 20_000.0,
        inductance_h: 500.0e-6,
        r_inductor_ohm: 0.05,
        capacitance_f: 200.0e-6,
        r_load_ohm: 10.0,
        device: PowerDeviceCard::sic_mosfet_1200v_100a(),
        junction_temp_k: 348.15,
        stray: StrayAndDeadTimeParams::default(),
    };
    assert!(matches!(
        simulate_buck_converter(&cap_buck, ConverterLane::SwitchedPwm, MAX_SWITCHED_CYCLES + 1, 4, &mut || false),
        Err(PowerDeviceError::InvalidInput(_))
    ));
    assert!(matches!(
        simulate_buck_converter(&cap_buck, ConverterLane::SwitchedPwm, 10, MAX_SUBSTEPS_PER_HALF + 1, &mut || false),
        Err(PowerDeviceError::InvalidInput(_))
    ));
    assert!(matches!(
        simulate_three_phase_svpwm_inverter(&base_inv, ConverterLane::CycleAveragedLoss, MAX_CONVERTER_SAMPLES + 1, &mut || false),
        Err(PowerDeviceError::InvalidInput(_))
    ));
    let mut bad_dt_inv = base_inv;
    bad_dt_inv.stray.dead_time_s = 0.6 / bad_dt_inv.f_sw_hz;
    assert!(matches!(
        simulate_three_phase_svpwm_inverter(&bad_dt_inv, ConverterLane::SwitchedPwm, 120, &mut || false),
        Err(PowerDeviceError::InvalidInput(_))
    ));
}

#[test]
fn e4_power_devices_end_to_end_gate() {
    let buck = BuckConverterSpec {
        v_in_v: 400.0,
        duty: 0.5,
        f_sw_hz: 20_000.0,
        inductance_h: 500.0e-6,
        r_inductor_ohm: 0.05,
        capacitance_f: 200.0e-6,
        r_load_ohm: 10.0,
        device: PowerDeviceCard::sic_mosfet_1200v_100a(),
        junction_temp_k: 348.15,
        stray: StrayAndDeadTimeParams {
            l_bus_h: 20.0e-9,
            turn_off_di_dt_a_s: 2.0e9,
            dead_time_s: 300.0e-9,
            dead_time_diode_drop_v: 1.8,
        },
    };
    let sw1 = simulate_buck_converter(&buck, ConverterLane::SwitchedPwm, 80, 6, &mut || false).unwrap();
    let sw2 = simulate_buck_converter(&buck, ConverterLane::SwitchedPwm, 80, 6, &mut || false).unwrap();
    let replay_exact = sw1.output_voltage_v.to_bits() == sw2.output_voltage_v.to_bits()
        && sw1.current_rms_a.to_bits() == sw2.current_rms_a.to_bits()
        && sw1.loss_receipt.thermal_heat_export_w.to_bits()
            == sw2.loss_receipt.thermal_heat_export_w.to_bits();
    assert!(
        replay_exact
            && sw1.efficiency > 0.95
            && sw1.power_closure_residual_w <= 1.0e-12 * sw1.input_power_w.max(1.0),
        "buck gate check failed: replay_exact={replay_exact}, eta={:.6}, closure_res={:e} W",
        sw1.efficiency,
        sw1.power_closure_residual_w
    );

    let inv_spec = ThreePhaseInverterSpec {
        v_dc_v: 400.0,
        modulation_index: 0.85,
        f_fundamental_hz: 100.0,
        f_sw_hz: 20_000.0,
        r_phase_ohm: 4.0,
        l_phase_h: 2.0e-3,
        device: PowerDeviceCard::sic_mosfet_1200v_100a(),
        junction_temp_k: 353.15,
        stray: StrayAndDeadTimeParams {
            l_bus_h: 25.0e-9,
            turn_off_di_dt_a_s: 2.0e9,
            dead_time_s: 1.0e-6,
            dead_time_diode_drop_v: 1.8,
        },
    };
    let inv = simulate_three_phase_svpwm_inverter(&inv_spec, ConverterLane::SwitchedPwm, 96, &mut || false).unwrap();
    assert!(inv.dead_time_thd_5_7 > 0.005);

    // 3/3 hostile twin refusals:
    let sic = PowerDeviceCard::sic_mosfet_1200v_100a();
    // H1: T_j out of validity domain refused!
    let h1 = matches!(
        sic.evaluate_operating_point(800.0, 50.0, 490.0, StrayAndDeadTimeParams::default()),
        Err(PowerDeviceError::TemperatureOutOfValidityDomain { .. })
    );
    // H2: Stray bus inductance overshoot SOA breach refused!
    let h2 = matches!(
        sic.evaluate_operating_point(
            800.0,
            50.0,
            348.15,
            StrayAndDeadTimeParams { l_bus_h: 300.0e-9, turn_off_di_dt_a_s: 2.0e9, ..StrayAndDeadTimeParams::default() }
        ),
        Err(PowerDeviceError::SafeOperatingAreaBreach { constraint: "v_ds_overshoot", .. })
    );
    // H3: PO-2 double counting of circuit-resolved + switching loss map refused!
    let h3 = matches!(
        reconcile_converter_losses_po2(PowerLossOwnershipPolicy::CircuitResolvedSwitchingEvents, 5.0, 4.0, 4.0, 0.5),
        Err(PowerDeviceError::Po2LossDoubleCount { .. })
    );
    assert!(h1 && h2 && h3);

    println!(
        "E4_POWER_DEVICES_OK case=e4.power_devices seed=0 buck_vout={:.3} buck_eta={:.5} inv_thd57={:.5} replay_exact={replay_exact} hostile_refused=3/3",
        sw1.output_voltage_v, sw1.efficiency, inv.dead_time_thd_5_7
    );
}

#[test]
fn pass1_regression_buck_low_vin_below_device_knee_closes_power_balance() {
    // At T_j = 348.15 K, igbt_650v_200a has V_f0 = 0.86 V.
    // Test BOTH regimes:
    //  1. v_in = 1.0 V (D * v_in = 0.5 V < V_f0 < v_in): DCM positive pulses in SwitchedPwm,
    //     zero-conduction cutoff in averaged lanes.
    //  2. v_in = 0.5 V (v_in < V_f0 strictly): complete non-conduction across all lanes.
    // Neither regime may pull output voltage negative or break First-Law power closure.
    for v_in_v in [1.0, 0.5] {
        let buck = BuckConverterSpec {
            v_in_v,
            duty: 0.5,
            f_sw_hz: 20_000.0,
            inductance_h: 500.0e-6,
            r_inductor_ohm: 0.05,
            capacitance_f: 200.0e-6,
            r_load_ohm: 10.0,
            device: PowerDeviceCard::igbt_650v_200a(),
            junction_temp_k: 348.15,
            stray: StrayAndDeadTimeParams::default(),
        };
        for &lane in &[
            ConverterLane::AveragedStateSpace,
            ConverterLane::CycleAveragedLoss,
            ConverterLane::SwitchedPwm,
        ] {
            let r = simulate_buck_converter(&buck, lane, 64, 4, &mut || false)
                .expect("low-v_in buck converter must stay well-posed");
            assert!(
                r.output_voltage_v >= -1.0e-12,
                "buck v_in={v_in_v} {lane:?} output voltage must not invert negative: got {}",
                r.output_voltage_v
            );
            assert!(
                r.power_closure_residual_w <= 1.0e-12 * r.input_power_w.abs().max(1.0),
                "buck v_in={v_in_v} {lane:?} power balance residual too large: {:e} W",
                r.power_closure_residual_w
            );
        }
        for &lane in &[
            ConverterLane::AveragedStateSpace,
            ConverterLane::CycleAveragedLoss,
        ] {
            let b = simulate_boost_converter(&buck, lane)
                .expect("low-v_in boost converter must stay well-posed");
            assert!(b.output_voltage_v >= 0.0);
            assert!(
                b.power_closure_residual_w <= 1.0e-12 * b.input_power_w.abs().max(1.0),
                "boost v_in={v_in_v} {lane:?} power balance residual too large: {:e} W",
                b.power_closure_residual_w
            );
        }
    }
}
