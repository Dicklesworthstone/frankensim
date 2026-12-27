//! Integration, Component v1 conformance, conservation, and published-reference
//! tests for the L3 `fs-thermal::facility::appliances` owners (`.29.40` & `.29.76`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::conformance::{Case, Observed, check_component, check_port_tangent};
use fs_ports::component::{Component, Proposal};
use fs_thermal::facility::{
    AirFryerCavityComponent, AirFryerCavityConfig, AirFryerCavityState, DishBoosterTankComponent,
    DishBoosterTankConfig, DishBoosterTankState, KitchenElementError, NSF3_SANITIZING_RINSE_MIN_K,
    PTFE_MAX_SAFE_TEMP_K, PanSurfaceSafetyGate, PanSurfaceSafetyMode, PanSurfaceSafetyState,
    RadiantToasterComponent, RadiantToasterConfig, RadiantToasterState,
    TIN_LINED_COPPER_MAX_SAFE_TEMP_K, WaterBathCirculatorComponent, WaterBathCirculatorConfig,
    WaterBathCirculatorState, martin_1977_round_nozzle_array_nu,
    martin_1977_single_round_nozzle_nu, parallel_rectangles_view_factor,
};

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: seed,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

#[test]
fn all_five_thermal_appliance_components_pass_v1_conformance_and_tangents() {
    with_cx(2026_09_40, |cx| {
        // 1. DishBoosterTankComponent
        let booster = DishBoosterTankComponent::new(DishBoosterTankConfig::commercial_electric(
            18_000.0, 22.7,
        ))
        .expect("valid booster");
        let mut b_state = DishBoosterTankState::at_temperature(340.0).expect("state");
        b_state.heating = true;
        let b_stale = DishBoosterTankState::at_temperature(310.0).expect("stale");
        let b_inputs = [208.0, 316.48, 297.15, 0.75, 0.08, 358.15];
        let b_case = Case {
            state: &b_state,
            stale: &b_stale,
            dt_s: 2.0,
            inputs: &b_inputs,
        };
        let obs = check_component(&booster, &b_case, cx).expect("booster conformance");
        assert!(matches!(obs, Observed::Stepped { .. }));
        check_port_tangent(&booster, &b_case, 1.0e-5, 1.0e-7, cx).expect("booster PortTangent");

        // 2. WaterBathCirculatorComponent
        let bath =
            WaterBathCirculatorComponent::new(WaterBathCirculatorConfig::commercial_12l(0.5, 0.06))
                .expect("valid bath");
        let w_state = WaterBathCirculatorState::at_temperature(332.0).expect("state");
        let w_stale = WaterBathCirculatorState::at_temperature(300.0).expect("stale");
        let w_inputs = [120.0, 315.0, 295.15, 0.75, 333.15, 0.45];
        let w_case = Case {
            state: &w_state,
            stale: &w_stale,
            dt_s: 5.0,
            inputs: &w_inputs,
        };
        let obs = check_component(&bath, &w_case, cx).expect("water bath conformance");
        assert!(matches!(obs, Observed::Stepped { .. }));
        check_port_tangent(&bath, &w_case, 1.0e-5, 1.0e-7, cx).expect("water bath PortTangent");

        // 3. AirFryerCavityComponent (built from Martin 1977 nozzle-array correlation)
        let fryer_cfg = AirFryerCavityConfig::from_martin_impingement(
            2_100.0,
            1_400.0,
            2.4,
            1.8,
            0.09,
            0.008,
            14.0,
            4.5,
            0.02,
            0.037,
            3.3e-5,
            0.69,
            3.0,
        )
        .expect("valid Martin air fryer");
        let fryer = AirFryerCavityComponent::new(fryer_cfg).expect("air fryer");
        let mut f_state = AirFryerCavityState::at_temperature(450.0).expect("state");
        f_state.heating = true;
        let f_stale = AirFryerCavityState::at_temperature(310.0).expect("stale");
        let f_inputs = [120.0, 355.0, 297.15, 0.75, 473.15];
        let f_case = Case {
            state: &f_state,
            stale: &f_stale,
            dt_s: 1.0,
            inputs: &f_inputs,
        };
        let obs = check_component(&fryer, &f_case, cx).expect("air fryer conformance");
        assert!(matches!(obs, Observed::Stepped { .. }));
        check_port_tangent(&fryer, &f_case, 1.0e-5, 1.0e-7, cx).expect("air fryer PortTangent");

        // 4. RadiantToasterComponent
        let toaster = RadiantToasterComponent::new(RadiantToasterConfig::commercial_two_slice())
            .expect("valid toaster");
        let t_state = RadiantToasterState::at_temperature(850.0).expect("state");
        let t_stale = RadiantToasterState::at_temperature(350.0).expect("stale");
        let t_inputs = [120.0, 360.0, 320.0, 0.75];
        let t_case = Case {
            state: &t_state,
            stale: &t_stale,
            dt_s: 0.5,
            inputs: &t_inputs,
        };
        let obs = check_component(&toaster, &t_case, cx).expect("toaster conformance");
        assert!(matches!(obs, Observed::Stepped { .. }));
        check_port_tangent(&toaster, &t_case, 1.0e-5, 1.0e-7, cx).expect("toaster PortTangent");

        // 5. PanSurfaceSafetyGate
        let gate = PanSurfaceSafetyGate::ptfe_nonstick_hard_refusal().expect("ptfe gate");
        let g_state = PanSurfaceSafetyState::initial(460.0).expect("state");
        let g_stale = PanSurfaceSafetyState::initial(350.0).expect("stale");
        let g_inputs = [490.0];
        let g_case = Case {
            state: &g_state,
            stale: &g_stale,
            dt_s: 1.0,
            inputs: &g_inputs,
        };
        let obs = check_component(&gate, &g_case, cx).expect("ptfe gate conformance");
        assert!(matches!(obs, Observed::Stepped { .. }));
        check_port_tangent(&gate, &g_case, 1.0e-5, 1.0e-7, cx).expect("ptfe gate PortTangent");
    });
}

#[test]
fn dish_booster_energy_closure_monotonicity_and_hatco_published_ratings() {
    with_cx(2026_09_41, |cx| {
        let room_k = 297.15;
        let setpoint_k = 358.15; // 85 C (185 F, above 180 F NSF-3 floor)
        let supply_k = 333.15; // 140 F supply (40 F rise to 180 F)

        // (A) 160 commercial dishmachine rinse draws: 36 kW holds every draw >= 180 F,
        // while undersized 6 kW drops below 180 F on most draws.
        let run_service = |element_w: f64, tank_kg: f64| -> (usize, f64, f64, f64, f64) {
            let booster = DishBoosterTankComponent::new(
                DishBoosterTankConfig::commercial_electric(element_w, tank_kg),
            )
            .expect("booster");
            let mut state = DishBoosterTankState::at_temperature(setpoint_k).expect("state");
            let e0 = booster.stored_energy_j(&state).expect("e0");
            let mut next = state.clone();
            let mut out = [0.0; 8];
            let (mut e_elec, mut e_rinse, mut e_loss) = (0.0, 0.0, 0.0);
            let mut draws_below_180f = 0usize;
            let dt = 1.0;

            // 160 racks spaced every 20 s; each rinse draws 1.5 kg over 5 s (0.30 kg/s).
            for rack in 0..160 {
                let mut rack_dipped = false;
                for sec in 0..20 {
                    let draw_rate = if sec < 5 { 0.30 } else { 0.0 };
                    let inputs = [208.0, supply_k, room_k, 1.0, draw_rate, setpoint_k];
                    let prop = booster
                        .propose(&state, dt, &inputs, &mut next, &mut out, cx)
                        .expect("step");
                    assert!(matches!(prop, Proposal::Step(_)), "rack {rack} sec {sec}");
                    state = next.clone();
                    e_elec += dt * out[4];
                    e_rinse += dt * out[5];
                    e_loss += dt * out[6];
                    if sec < 5 && state.tank_temp_k < NSF3_SANITIZING_RINSE_MIN_K {
                        rack_dipped = true;
                    }
                }
                if rack_dipped {
                    draws_below_180f += 1;
                }
            }
            let e1 = booster.stored_energy_j(&state).expect("e1");
            let balance_err = ((e_elec - (e1 - e0) - e_rinse - e_loss) / e_elec.max(1.0)).abs();
            (draws_below_180f, balance_err, e_elec, e_rinse, e_loss)
        };

        let (below_36kw, err_36, elec_36, rinse_36, loss_36) = run_service(36_000.0, 60.0);
        let (below_6kw, err_6, elec_6, rinse_6, loss_6) = run_service(6_000.0, 22.7);
        println!(
            "booster_36kw: below_180f={below_36kw}/160 rel_balance_err={err_36:.3e} elec_MJ={:.3} rinse_MJ={:.3} loss_MJ={:.3}",
            elec_36 * 1e-6,
            rinse_36 * 1e-6,
            loss_36 * 1e-6
        );
        println!(
            "booster_6kw:  below_180f={below_6kw}/160 rel_balance_err={err_6:.3e} elec_MJ={:.3} rinse_MJ={:.3} loss_MJ={:.3}",
            elec_6 * 1e-6,
            rinse_6 * 1e-6,
            loss_6 * 1e-6
        );
        assert_eq!(below_36kw, 0, "36 kW booster must keep all 160 draws >= 180 F");
        assert!(below_6kw > 120, "6 kW booster must fail NSF-3 180 F on heavy service, got {below_6kw}");
        assert!(err_36 < 1.0e-12, "First-law balance error must be << 0.1%, got {err_36}");
        assert!(err_6 < 1.0e-12, "First-law balance error must be << 0.1%, got {err_6}");

        // (B) Bigger tank takes strictly longer to heat from cold room water to setpoint.
        let heatup_s = |tank_kg: f64| -> f64 {
            let b = DishBoosterTankComponent::new(DishBoosterTankConfig::commercial_electric(
                12_000.0, tank_kg,
            ))
            .expect("booster");
            let mut st = DishBoosterTankState::at_temperature(room_k).expect("state");
            let mut nxt = st.clone();
            let mut out = [0.0; 8];
            let mut t = 0.0;
            while st.tank_temp_k < setpoint_k && t < 20_000.0 {
                b.propose(
                    &st,
                    1.0,
                    &[208.0, supply_k, room_k, 1.0, 0.0, setpoint_k],
                    &mut nxt,
                    &mut out,
                    cx,
                )
                .expect("step");
                st = nxt.clone();
                t += 1.0;
            }
            t
        };
        let t_small = heatup_s(20.0);
        let t_large = heatup_s(60.0);
        assert!(
            t_large > 2.8 * t_small,
            "3x larger booster tank must take ~3x longer to heat: small={t_small}s large={t_large}s"
        );

        // (C) Published commercial electric booster ratings (Hatco Compact/Imperial GPH ratings
        // at 40 F and 70 F temperature rise, untuned).
        let published_gph: &[(f64, f64, f64)] = &[
            (6_000.0, 40.0, 60.0),
            (12_000.0, 40.0, 120.0),
            (18_000.0, 40.0, 181.0),
            (24_000.0, 40.0, 241.0),
            (36_000.0, 40.0, 361.0),
            (18_000.0, 70.0, 103.0),
            (36_000.0, 70.0, 206.0),
            (54_000.0, 70.0, 310.0),
        ];
        for &(kw_w, rise_f, rated_gph) in published_gph {
            let cfg = DishBoosterTankConfig::commercial_electric(kw_w, 60.0);
            let pred_gph = cfg.steady_state_gph_capacity(rise_f, setpoint_k, room_k);
            let ratio = pred_gph / rated_gph;
            println!(
                "booster_rating: P={:.0}W rise={rise_f:.0}F pred={pred_gph:.2} GPH rated={rated_gph:.1} GPH ratio={ratio:.4}",
                kw_w
            );
            assert!(
                (0.97..=1.05).contains(&ratio),
                "untuned booster capacity ratio out of 5% band: {ratio:.4}"
            );
        }
    });
}

#[test]
fn water_bath_sous_vide_energy_closure_lid_savings_and_load_scaling() {
    with_cx(2026_09_42, |cx| {
        let room_k = 295.15;
        let setpoint_k = 333.15; // 60 C sous vide

        let run_standby = |open_frac: f64| -> (f64, f64, f64) {
            let bath = WaterBathCirculatorComponent::new(
                WaterBathCirculatorConfig::commercial_12l(open_frac, 0.0),
            )
            .expect("bath");
            let mut st = WaterBathCirculatorState::at_temperature(setpoint_k).expect("state");
            let e0 = bath.stored_energy_j(&st).expect("e0");
            let mut nxt = st.clone();
            let mut out = [0.0; 8];
            let (mut e_in, mut e_room, mut e_evap) = (0.0, 0.0, 0.0);
            let dt = 5.0;
            for _ in 0..360 {
                bath.propose(
                    &st,
                    dt,
                    &[120.0, setpoint_k, room_k, 1.0, setpoint_k, 0.45],
                    &mut nxt,
                    &mut out,
                    cx,
                )
                .expect("step");
                st = nxt.clone();
                e_in += dt * out[4];
                e_room += dt * (-out[2]);
                e_evap += dt * out[6];
            }
            let e1 = bath.stored_energy_j(&st).expect("e1");
            let rel_err = ((e_in - (e1 - e0) - e_room) / e_in.max(1.0)).abs();
            (e_in / 1800.0, e_evap / 1800.0, rel_err)
        };

        let (p_open, evap_open, err_open) = run_standby(1.0);
        let (p_covered, evap_covered, err_covered) = run_standby(0.0);
        println!(
            "sous_vide_standby: open={p_open:.1}W (evap={evap_open:.1}W, err={err_open:.2e}), covered={p_covered:.1}W (evap={evap_covered:.1}W, err={err_covered:.2e})"
        );
        assert!(err_open < 1.0e-10, "open bath first-law defect {err_open}");
        assert!(err_covered < 1.0e-10, "covered bath first-law defect {err_covered}");
        assert_eq!(evap_covered, 0.0, "covered bath must have zero evaporation");
        assert!(
            p_open > 1.35 * p_covered,
            "uncovered 60 C bath evaporation must require >35% more holding power: open={p_open:.1}W covered={p_covered:.1}W"
        );
    });
}

#[test]
fn martin_1977_impinging_jets_air_fryer_and_radiant_toaster_oracles() {
    // 1. Martin (1977) single-nozzle and array-nozzle correlations + out-of-domain refusals.
    let nu_single_low = martin_1977_single_round_nozzle_nu(10_000.0, 0.71, 6.0, 4.0).expect("ok");
    let nu_single_high = martin_1977_single_round_nozzle_nu(40_000.0, 0.71, 6.0, 4.0).expect("ok");
    assert!(nu_single_high > 1.8 * nu_single_low);
    assert!(martin_1977_single_round_nozzle_nu(500.0, 0.71, 6.0, 4.0).is_err());
    assert!(martin_1977_single_round_nozzle_nu(10_000.0, 0.71, 15.0, 4.0).is_err());

    let nu_arr = martin_1977_round_nozzle_array_nu(15_000.0, 0.70, 5.0, 0.02).expect("ok");
    assert!((20.0..=120.0).contains(&nu_arr), "unexpected Martin array Nu={nu_arr}");
    assert!(martin_1977_round_nozzle_array_nu(15_000.0, 0.70, 5.0, 0.10).is_err());

    // 2. Incropera & DeWitt Table 13.1 textbook parallel unit-squares view factor:
    // W = L = S = 1.0 -> F_12 = 0.199825...
    let f_unit = parallel_rectangles_view_factor(1.0, 1.0, 1.0).expect("unit squares");
    assert!(
        (f_unit - 0.199_824_895).abs() < 1.0e-6,
        "unit parallel squares F_12 mismatch: got {f_unit:.9}"
    );

    with_cx(2026_09_43, |cx| {
        // 3. Air fryer energy balance & Martin-derived HTC.
        let af_cfg = AirFryerCavityConfig::from_martin_impingement(
            2_100.0,
            1_400.0,
            2.4,
            1.8,
            0.09,
            0.008,
            14.0,
            4.5,
            0.02,
            0.037,
            3.3e-5,
            0.69,
            3.0,
        )
        .expect("air fryer");
        assert!(
            (40.0..=200.0).contains(&af_cfg.impinging_h_w_m2_k),
            "realistic Martin impinging h expected, got {}",
            af_cfg.impinging_h_w_m2_k
        );
        let af = AirFryerCavityComponent::new(af_cfg).expect("af");
        let mut af_st = AirFryerCavityState::at_temperature(297.15).expect("st");
        let e0 = af.stored_energy_j(&af_st).expect("e0");
        let mut nxt = af_st.clone();
        let mut out = [0.0; 8];
        let (mut e_in, mut e_food, mut e_loss) = (0.0, 0.0, 0.0);
        for _ in 0..180 {
            af.propose(&af_st, 1.0, &[120.0, 340.0, 297.15, 1.0, 473.15], &mut nxt, &mut out, cx)
                .expect("step");
            af_st = nxt.clone();
            e_in += out[4];
            e_food += out[5];
            e_loss += out[6];
        }
        let e1 = af.stored_energy_j(&af_st).expect("e1");
        let af_err = ((e_in - (e1 - e0) - e_food - e_loss) / e_in.max(1.0)).abs();
        println!(
            "air_fryer: T_end={:.1}K h_imp={:.1}W/m2K rel_balance_err={af_err:.3e}",
            af_st.cavity_temp_k, out[7]
        );
        assert!(af_err < 1.0e-12, "air fryer balance defect {af_err}");

        // 4. Dual-sided radiant toaster closure + power doubling.
        let run_toaster = |power_w: f64| -> (f64, f64, f64) {
            let mut cfg = RadiantToasterConfig::commercial_two_slice();
            cfg.element_power_w = power_w;
            let toaster = RadiantToasterComponent::new(cfg).expect("toaster");
            let mut st = RadiantToasterState::at_temperature(297.15).expect("st");
            let t_e0 = toaster.stored_energy_j(&st).expect("e0");
            let mut nxt = st.clone();
            let mut out = [0.0; 8];
            let (mut e_in, mut e_toast, mut e_chassis) = (0.0, 0.0, 0.0);
            for _ in 0..120 {
                toaster
                    .propose(&st, 0.5, &[120.0, 360.0, 310.0, 1.0], &mut nxt, &mut out, cx)
                    .expect("step");
                st = nxt.clone();
                e_in += 0.5 * out[4];
                e_toast += 0.5 * out[5];
                e_chassis += 0.5 * out[6];
            }
            let t_e1 = toaster.stored_energy_j(&st).expect("e1");
            let err = ((e_in - (t_e1 - t_e0) - e_toast - e_chassis) / e_in.max(1.0)).abs();
            (st.element_temp_k, e_toast, err)
        };
        let (t1, q_toast_1, err_1) = run_toaster(900.0);
        let (t2, q_toast_2, err_2) = run_toaster(1_800.0);
        println!(
            "radiant_toaster: 900W -> T={t1:.1}K E_toast={:.1}kJ (err={err_1:.2e}); 1800W -> T={t2:.1}K E_toast={:.1}kJ (err={err_2:.2e})",
            q_toast_1 * 1e-3,
            q_toast_2 * 1e-3
        );
        assert!(err_1 < 1.0e-10 && err_2 < 1.0e-10, "toaster closure failed");
        assert!(t2 > t1 + 100.0 && q_toast_2 > 1.8 * q_toast_1);
    });
}

#[test]
fn cookware_ptfe_260c_and_tin_lined_copper_231c_hard_refusals() {
    with_cx(2026_09_44, |cx| {
        // PTFE hard refusal above 260.0 C (533.15 K)
        let ptfe = PanSurfaceSafetyGate::ptfe_nonstick_hard_refusal().expect("ptfe");
        let st = PanSurfaceSafetyState::initial(450.0).expect("state");
        let mut nxt = st.clone();
        let mut out = [0.0; 2];
        ptfe.propose(&st, 1.0, &[PTFE_MAX_SAFE_TEMP_K], &mut nxt, &mut out, cx)
            .expect("exact 260.0 C boundary admitted");
        assert_eq!(out[0], 1.0);
        assert!(out[1].abs() <= 1.0e-12);

        let err = ptfe
            .propose(&st, 1.0, &[PTFE_MAX_SAFE_TEMP_K + 0.01], &mut nxt, &mut out, cx)
            .expect_err("PTFE > 260 C must refuse");
        assert!(matches!(
            err,
            KitchenElementError::SurfaceCeilingExceeded {
                max_safe_temp_k,
                ..
            } if (max_safe_temp_k - 533.15).abs() <= 1e-12
        ));

        // Tin-lined copper hard refusal above ITS-90 Sn melting point 231.93 C (505.08 K)
        let tin = PanSurfaceSafetyGate::tin_lined_copper_hard_refusal().expect("tin");
        assert!(tin.check_temperature_k(TIN_LINED_COPPER_MAX_SAFE_TEMP_K).is_ok());
        assert!(matches!(
            tin.check_temperature_k(TIN_LINED_COPPER_MAX_SAFE_TEMP_K + 0.01),
            Err(KitchenElementError::SurfaceCeilingExceeded { .. })
        ));

        // Latching cutout mode drops enable to 0.0 permanently upon exceedance
        let latch = PanSurfaceSafetyGate::new(
            "cookware-ptfe-nonstick",
            PTFE_MAX_SAFE_TEMP_K,
            PanSurfaceSafetyMode::LatchingCutout,
        )
        .expect("latch");
        let mut st_l = PanSurfaceSafetyState::initial(480.0).expect("st");
        latch
            .propose(&st_l, 1.0, &[540.0], &mut nxt, &mut out, cx)
            .expect("latch trips without error");
        assert_eq!(out[0], 0.0);
        assert!(nxt.tripped);
        st_l = nxt.clone();
        latch
            .propose(&st_l, 1.0, &[400.0], &mut nxt, &mut out, cx)
            .expect("stays latched when cooled");
        assert_eq!(out[0], 0.0, "latching cutout must stay tripped after cooling");
    });
}
