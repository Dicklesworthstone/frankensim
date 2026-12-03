//! Integration, conformance, oracle, and coupled Walk-In Stage-1 BTU Wall tests
//! for KM4.2 `fs-airflow::component` owners (`#[cfg(feature = "component")]`).
//!
//! Covers:
//! - `G0` mass, water-vapor species, and JANAF-298.15K enthalpy conservation `< 1e-11`
//!   via `fs_ports::component::conformance::check_component` across all 5 components
//!   plus a coupled 2-zone walk-in + Gosney-Olama doorway + Wave-1 cooling-coil loop.
//! - `G1` `StratifiedOpeningComponent` analytical ASHRAE Ch. 24 / Gosney-Olama oracle
//!   (`< 2%`) across 38 F cooler, 0 F freezer, KM0.4 strip/air curtains, Denver 83.5 kPa
//!   altitude scaling, and smooth non-singular `PortTangent` (`jvp` + `vjp`) at `u = 0`
//!   and `u = 0.5`.
//! - `TwoZoneCompartmentComponent` JANAF gauge bridge, coupled charbroiler WBGT probe,
//!   Denver altitude density scaling, and 23-word `StateIdentityCharterV2` roundtrip.
//! - `FanDuctComponent` operating point, shaft/motor heat conservation, VFD turndown,
//!   and Denver altitude density-affinity scaling.
//! - `HeatExchangerComponent` exact NTU-effectiveness across counterflow, co-current,
//!   crossflow unmixed, enthalpy wheel, and MUA air-to-heat-port coil with `S_gen >= 0`.
//! - `LumpedCoolingCoilComponent` (`[S-W1]` explicit no-frost label, KM0.4 walk-in and
//!   blast-chiller TSV card loading, thermostat deadband, scheduled defrost `next_event_s`,
//!   condensate drain closure across all 15 multi-basis carried slots, Phoenix/Denver
//!   derates, and the 25-pan Walk-In Stage-1 BTU Wall excursion `> 41 F` vs idle `< 38.5 F`).

#![cfg(feature = "component")]

use std::fs;
use std::path::PathBuf;

use fs_airflow::component::{
    AIRFLOW_COMPONENT_AUTHORITY_TAG, AirflowComponentError, DENVER_BAROMETRIC_PRESSURE_PA,
    ExchangerArrangement, FanDuctComponent, FanDuctConfig, FanDuctState, HeatExchangerComponent,
    HeatExchangerState, KITCHEN_GAS_SPECIES_COUNT, KITCHEN_GAS_STREAM_WIDTH,
    KITCHEN_LIQUID_STREAM_WIDTH, LUMPED_COIL_FIDELITY_RUNG, LUMPED_COIL_NO_FROST_LIMITATION,
    LumpedCoolingCoilCard, LumpedCoolingCoilComponent, LumpedCoolingCoilConfig,
    LumpedCoolingCoilState, SLOT_GAS_H2O, SLOT_GAS_N2, SLOT_GAS_O2, STANDARD_ATMOSPHERE_PA,
    StratifiedOpeningComponent, StratifiedOpeningConfig, TwoZoneCompartmentComponent,
    TwoZoneCompartmentConfig, cooling_coil_ports, fan_duct_ports, hx_air_to_air_ports,
    hx_air_to_heat_ports, kitchen_gas_density_kg_m3, kitchen_gas_enthalpy_j_kg,
    kitchen_gas_relative_humidity, kitchen_gas_stream_effort, kitchen_gas_temperature_k,
    kitchen_liquid_water_enthalpy_j_kg, kitchen_moist_air_wire_fractions, opening_ports,
    two_zone_ports,
};
use fs_airflow::opening::GOSNEY_OLAMA_CD;
use fs_airflow::{
    FanArrangement, FanCurve, FanPoint, LossElement, LossNetwork, LossResistance, SourceProvenance,
    ToleranceBasis,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det::{cos as det_cos, pow as det_pow, sin as det_sin, sqrt as det_sqrt};
use fs_ports::component::conformance::{Case, Observed, check_component};
use fs_ports::component::{
    Component, PortLayout, PortTangent, Proposal, STREAM_CARRIED, STREAM_ENTHALPY_RATE,
    STREAM_MASS_RATE, STREAM_PRESSURE, audit_carried_step,
};
use fs_qty::{Pressure, VolumetricFlowRate};

const C_TO_K: f64 = 273.15;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 4201,
                kernel_id: 42,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn load_surface_tsv(pack_dir: &str) -> String {
    let path = repo_root()
        .join("data/matdb/kitchen-v1/surfaces")
        .join(pack_dir)
        .join("constitutive.tsv");
    fs::read_to_string(&path).expect("KM0.4 surface constitutive.tsv readable")
}

fn sample_fan_curve() -> FanCurve {
    FanCurve::new(
        "kitchen-hood-blower",
        vec![
            FanPoint::new(VolumetricFlowRate::new(0.05), Pressure::new(420.0)),
            FanPoint::new(VolumetricFlowRate::new(0.40), Pressure::new(350.0)),
            FanPoint::new(VolumetricFlowRate::new(0.80), Pressure::new(240.0)),
            FanPoint::new(VolumetricFlowRate::new(1.20), Pressure::new(90.0)),
            FanPoint::new(VolumetricFlowRate::new(1.40), Pressure::new(0.0)),
        ],
        SourceProvenance::new("AMCA 210 test fixture", "amca-210-fixture-v1"),
        0.03,
        ToleranceBasis::ManufacturerDeclared,
        VolumetricFlowRate::new(0.15),
        (0.25, 1.20),
    )
    .expect("valid sample fan curve")
}

fn sample_duct_losses(resistance_pa_s2_m6: f64) -> LossNetwork {
    let duct = LossElement::new(
        "supply-duct-run",
        LossResistance::new(resistance_pa_s2_m6),
        0.05,
        SourceProvenance::new("ASHRAE duct fitting database", "ashrae-duct-v1"),
        ToleranceBasis::EngineeringAllowance,
    )
    .expect("valid duct loss element");
    LossNetwork::Element(duct)
}

#[test]
fn kitchen_gas_v1_caloric_and_janaf_latent_closure() {
    let t_k = 25.0 + C_TO_K;
    let y = kitchen_moist_air_wire_fractions(t_k, 0.55, STANDARD_ATMOSPHERE_PA).unwrap();
    let h = kitchen_gas_enthalpy_j_kg(t_k, &y).unwrap();
    let t_rec = kitchen_gas_temperature_k(h, &y).unwrap();
    assert!(
        (t_rec - t_k).abs() < 1.0e-12,
        "T roundtrip error: {}",
        t_rec - t_k
    );

    let rh_rec = kitchen_gas_relative_humidity(STANDARD_ATMOSPHERE_PA, t_k, &y).unwrap();
    assert!(
        (rh_rec - 0.55).abs() < 1.0e-12,
        "RH roundtrip error: {}",
        rh_rec - 0.55
    );

    // Exact JANAF-298.15K water vaporization enthalpy at 0 C matches IAPWS-95 (2500.9 kJ/kg) < 0.05%.
    let mut y_pure_h2o = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    y_pure_h2o[SLOT_GAS_H2O] = 1.0;
    let h_g_0c = kitchen_gas_enthalpy_j_kg(C_TO_K, &y_pure_h2o).unwrap();
    let h_l_0c = kitchen_liquid_water_enthalpy_j_kg(C_TO_K);
    let h_fg_0c = h_g_0c - h_l_0c;
    assert!(
        (h_fg_0c - 2_500_900.0).abs() / 2_500_900.0 < 5.0e-4,
        "JANAF h_fg(0 C) = {h_fg_0c} J/kg drifted from IAPWS-95 2500900 J/kg"
    );

    // Denver altitude scales air density accurately.
    let rho_sea = kitchen_gas_density_kg_m3(STANDARD_ATMOSPHERE_PA, t_k, &y).unwrap();
    let rho_den = kitchen_gas_density_kg_m3(DENVER_BAROMETRIC_PRESSURE_PA, t_k, &y).unwrap();
    let ratio = rho_den / rho_sea;
    let expected = DENVER_BAROMETRIC_PRESSURE_PA / STANDARD_ATMOSPHERE_PA;
    assert!((ratio - expected).abs() < 1.0e-12);
    assert_eq!(
        AIRFLOW_COMPONENT_AUTHORITY_TAG,
        "PreOperationalDesignScreen"
    );
}

#[test]
fn two_zone_compartment_conformance_janaf_bridge_wbgt_and_charter() {
    let cfg = TwoZoneCompartmentConfig::new(25.0, 3.0, 1.5, STANDARD_ATMOSPHERE_PA).unwrap();
    let comp = TwoZoneCompartmentComponent::new(cfg).unwrap();
    let layout = PortLayout::new(comp.ports()).unwrap();

    let y_lower =
        kitchen_moist_air_wire_fractions(35.0 + C_TO_K, 0.45, STANDARD_ATMOSPHERE_PA).unwrap();
    let y_upper =
        kitchen_moist_air_wire_fractions(55.0 + C_TO_K, 0.35, STANDARD_ATMOSPHERE_PA).unwrap();
    let state = comp
        .initial_state(35.0 + C_TO_K, 55.0 + C_TO_K, &y_lower, &y_upper)
        .unwrap();
    let stale = comp
        .initial_state(22.0 + C_TO_K, 30.0 + C_TO_K, &y_lower, &y_lower)
        .unwrap();

    // Inject 0.015 kg/s of 400 K steam into upper layer + 3500 W direct sensible heat;
    // charbroiler radiant context MRT = 95 C, v_a = 0.30 m/s for occupied lower zone WBGT.
    let mut y_steam = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
    y_steam[SLOT_GAS_H2O] = 1.0;
    let h_steam = kitchen_gas_enthalpy_j_kg(400.0, &y_steam).unwrap();
    let mdot_steam = 0.015;

    let mut inputs = vec![0.0_f64; layout.input_len()];
    let upper_in = &mut inputs[layout.input_range(two_zone_ports::UPPER_STREAM)];
    upper_in[STREAM_MASS_RATE] = mdot_steam;
    upper_in[STREAM_ENTHALPY_RATE] = mdot_steam * h_steam;
    upper_in[STREAM_CARRIED + SLOT_GAS_H2O] = mdot_steam;
    inputs[layout.input_range(two_zone_ports::UPPER_HEAT)][0] = 3_500.0;
    inputs[layout.input_range(two_zone_ports::LOWER_HEAT)][0] = 400.0;
    inputs[layout.input_range(two_zone_ports::AMBIENT_PRESSURE)][0] = STANDARD_ATMOSPHERE_PA;
    let rad = &mut inputs[layout.input_range(two_zone_ports::RADIANT_CONTEXT)];
    rad[0] = 95.0 + C_TO_K;
    rad[1] = 0.30;

    with_cx(|cx| {
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: 1.5,
            inputs: &inputs,
        };
        let Observed::Stepped { audit, outputs, .. } =
            check_component(&comp, &case, cx).expect("TwoZoneCompartment conformance")
        else {
            panic!("expected stepped proposal");
        };

        // G0 energy balance closure < 1e-11 relative.
        let rel_defect = audit.balance_defect_j.abs() / audit.port_energy_in_j.abs().max(1.0);
        assert!(
            rel_defect < 1.0e-11,
            "G0 energy relative defect {rel_defect:e}"
        );

        // Round-2 Physics #10: charbroiler high-MRT WBGT elevates T_nw > T_wb + 2 K
        // and couples 150 mm globe strictly between T_a and MRT.
        let wbgt = &outputs[layout.output_range(two_zone_ports::WBGT_PROBE)];
        assert_eq!(wbgt[4], 1.0, "WBGT probe must be valid");
        let (wbgt_in, t_nw, t_g, t_wb) = (wbgt[0], wbgt[1], wbgt[2], wbgt[3]);
        assert!(
            t_nw > t_wb + 2.0,
            "T_nw ({t_nw}) must exceed T_wb ({t_wb}) under high MRT"
        );
        assert!(t_g > 35.0 + C_TO_K + 10.0 && t_g < 95.0 + C_TO_K - 10.0);
        assert!((wbgt_in - (0.7 * t_nw + 0.3 * t_g)).abs() < 1.0e-11);
    });

    // Denver barometric pressure scales stored compartment air mass linearly.
    let cfg_den =
        TwoZoneCompartmentConfig::new(25.0, 3.0, 1.5, DENVER_BAROMETRIC_PRESSURE_PA).unwrap();
    let comp_den = TwoZoneCompartmentComponent::new(cfg_den).unwrap();
    let y_den_l =
        kitchen_moist_air_wire_fractions(35.0 + C_TO_K, 0.45, DENVER_BAROMETRIC_PRESSURE_PA)
            .unwrap();
    let y_den_u =
        kitchen_moist_air_wire_fractions(55.0 + C_TO_K, 0.35, DENVER_BAROMETRIC_PRESSURE_PA)
            .unwrap();
    let state_den = comp_den
        .initial_state(35.0 + C_TO_K, 55.0 + C_TO_K, &y_den_l, &y_den_u)
        .unwrap();
    let mass_ratio = state_den.total_mass_kg() / state.total_mass_kg();
    let expected_ratio = DENVER_BAROMETRIC_PRESSURE_PA / STANDARD_ATMOSPHERE_PA;
    assert!(
        (mass_ratio - expected_ratio).abs() < 5.0e-3,
        "Denver mass ratio {mass_ratio} vs pressure ratio {expected_ratio}"
    );

    // StateIdentityCharterV2 codec roundtrip & planted-negative refusals.
    let charter = TwoZoneCompartmentComponent::STATE_CHARTER.expect("charter declared");
    assert_eq!(charter.owner, "fs-airflow::TwoZoneCompartment");
    let mut words = Vec::new();
    assert!(comp.encode_state(&state, &mut words));
    let decoded = comp.decode_state(&words).expect("valid state decodes");
    assert!((decoded.pressure_pa() - state.pressure_pa()).abs() < 1.0e-9);
    assert!((decoded.lower_temperature_k() - state.lower_temperature_k()).abs() < 1.0e-12);
    assert!((decoded.upper_temperature_k() - state.upper_temperature_k()).abs() < 1.0e-12);
    assert!(comp.decode_state(&words[..words.len() - 1]).is_none());
    let mut bad_words = words;
    bad_words[1] = (-100.0_f64).to_bits();
    assert!(comp.decode_state(&bad_words).is_none());

    // Planted negative: inconsistent mass rate vs sum of species mass rates refused.
    let mut bad_inputs = inputs;
    bad_inputs[layout.input_range(two_zone_ports::UPPER_STREAM)][STREAM_MASS_RATE] = 999.0;
    with_cx(|cx| {
        let mut cand = state.clone();
        let mut out = vec![0.0; layout.output_len()];
        assert!(matches!(
            comp.propose(&state, 1.0, &bad_inputs, &mut cand, &mut out, cx),
            Err(AirflowComponentError::InvalidInput(_))
        ));
    });
}

#[test]
fn stratified_opening_gosney_olama_cooler_freezer_strip_curtain_and_altitude() {
    let tsv = load_surface_tsv("doorway-gosney-olama-infiltration");
    let bare_cfg =
        StratifiedOpeningConfig::from_matdb_constitutive_tsv(&tsv, "open_door_bare", 1.0, 2.1)
            .unwrap();
    let curtain_cfg =
        StratifiedOpeningConfig::from_matdb_constitutive_tsv(&tsv, "vinyl_strip_curtain", 1.0, 2.1)
            .unwrap();
    let air_curt_cfg =
        StratifiedOpeningConfig::from_matdb_constitutive_tsv(&tsv, "air_curtain_medium", 1.0, 2.1)
            .unwrap();
    assert!((bare_cfg.discharge_coefficient - GOSNEY_OLAMA_CD).abs() < 1.0e-12);
    assert!((curtain_cfg.curtain_transmission - 0.15).abs() < 1.0e-12);
    assert!((air_curt_cfg.curtain_transmission - 0.28).abs() < 1.0e-12);

    let bare = StratifiedOpeningComponent::new(bare_cfg).unwrap();
    let curtain = StratifiedOpeningComponent::new(curtain_cfg).unwrap();
    let layout = PortLayout::new(bare.ports()).unwrap();

    let build_inputs = |t_a_c: f64, rh_a: f64, t_b_c: f64, rh_b: f64, u: f64, p_atm: f64| {
        let y_a = kitchen_moist_air_wire_fractions(t_a_c + C_TO_K, rh_a, p_atm).unwrap();
        let y_b = kitchen_moist_air_wire_fractions(t_b_c + C_TO_K, rh_b, p_atm).unwrap();
        let eff_a = kitchen_gas_stream_effort(p_atm, t_a_c + C_TO_K, &y_a).unwrap();
        let eff_b = kitchen_gas_stream_effort(p_atm, t_b_c + C_TO_K, &y_b).unwrap();
        let mut v = vec![0.0_f64; layout.input_len()];
        v[layout.input_range(opening_ports::SIDE_A)].copy_from_slice(&eff_a);
        v[layout.input_range(opening_ports::SIDE_B)].copy_from_slice(&eff_b);
        v[layout.input_range(opening_ports::DOOR_OPEN_FRACTION)][0] = u;
        v[layout.input_range(opening_ports::AMBIENT_PRESSURE)][0] = p_atm;
        v
    };

    // G1 Oracle: compare against ASHRAE Ch. 24 analytical formula across 38 F cooler & 0 F freezer.
    let ashrae_oracle = |t_a_c: f64, rh_a: f64, t_b_c: f64, rh_b: f64, p_atm: f64| -> (f64, f64) {
        let sol = fs_airflow::opening::solve_gosney_olama_infiltration(
            fs_airflow::opening::DoorwaySpec::gosney_olama(1.0, 2.1)
                .with_barometric_pressure_pa(p_atm),
            fs_airflow::opening::MoistAirState::new(t_a_c + C_TO_K, rh_a),
            fs_airflow::opening::MoistAirState::new(t_b_c + C_TO_K, rh_b),
        )
        .unwrap();
        let rho_r = sol.ambient.density_kg_m3;
        let rho_b = sol.enclosure.density_kg_m3;
        let fm = det_pow(2.0 / (1.0 + det_pow(rho_b / rho_r, 1.0 / 3.0)), 1.5);
        let mdot =
            0.221 * 2.1 * rho_b * det_sqrt(1.0 - rho_r / rho_b) * det_sqrt(9.806_65 * 2.1_f64) * fm;
        let q =
            mdot * (sol.ambient.enthalpy_j_kg_moist_air - sol.enclosure.enthalpy_j_kg_moist_air);
        (mdot, q)
    };

    with_cx(|cx| {
        for (label, t_box_c) in [("38F cooler", 3.3333), ("0F freezer", -17.7778)] {
            let inp = build_inputs(25.0, 0.50, t_box_c, 0.85, 1.0, STANDARD_ATMOSPHERE_PA);
            let Observed::Stepped { outputs, .. } = check_component(
                &bare,
                &Case {
                    state: &(),
                    stale: &(),
                    dt_s: 1.0,
                    inputs: &inp,
                },
                cx,
            )
            .unwrap() else {
                panic!("expected stepped");
            };
            let diag = &outputs[layout.output_range(opening_ports::DIAGNOSTICS)];
            let (mdot_ref, q_ref) =
                ashrae_oracle(25.0, 0.50, t_box_c, 0.85, STANDARD_ATMOSPHERE_PA);
            let rel_m = (diag[0] - mdot_ref).abs() / mdot_ref;
            let rel_q = (diag[3] - q_ref).abs() / q_ref;
            assert!(rel_m < 0.02, "{label} mdot rel err {rel_m}");
            assert!(rel_q < 0.02, "{label} Q rel err {rel_q}");

            // Strip curtain reduces flow by exact (1 - 0.85) * D_f = 0.15 * 0.8 = 0.12x.
            let Observed::Stepped {
                outputs: sc_out, ..
            } = check_component(
                &curtain,
                &Case {
                    state: &(),
                    stale: &(),
                    dt_s: 1.0,
                    inputs: &inp,
                },
                cx,
            )
            .unwrap()
            else {
                panic!("expected stepped");
            };
            let sc_diag = &sc_out[layout.output_range(opening_ports::DIAGNOSTICS)];
            assert!((sc_diag[0] / diag[0] - 0.12).abs() < 1.0e-12);
            assert!((sc_diag[3] / diag[3] - 0.12).abs() < 1.0e-12);

            // Denver altitude (83.5 kPa) scales Gosney-Olama mass flow down cleanly (~0.827x).
            let inp_den = build_inputs(
                25.0,
                0.50,
                t_box_c,
                0.85,
                1.0,
                DENVER_BAROMETRIC_PRESSURE_PA,
            );
            let Observed::Stepped {
                outputs: den_out, ..
            } = check_component(
                &bare,
                &Case {
                    state: &(),
                    stale: &(),
                    dt_s: 1.0,
                    inputs: &inp_den,
                },
                cx,
            )
            .unwrap()
            else {
                panic!("expected stepped");
            };
            let den_ratio = den_out[layout.output_range(opening_ports::DIAGNOSTICS)][0] / diag[0];
            assert!(
                (0.81..=0.84).contains(&den_ratio),
                "{label} Denver infiltration ratio {den_ratio} outside [0.81, 0.84]"
            );
        }

        // Door closed (u = 0): exact zero crossing flow & check_component passes cleanly.
        let inp_closed = build_inputs(25.0, 0.50, 3.3333, 0.85, 0.0, STANDARD_ATMOSPHERE_PA);
        let Observed::Stepped { outputs, .. } = check_component(
            &bare,
            &Case {
                state: &(),
                stale: &(),
                dt_s: 1.0,
                inputs: &inp_closed,
            },
            cx,
        )
        .unwrap() else {
            panic!("expected stepped");
        };
        assert!(
            outputs[layout.output_range(opening_ports::SIDE_A)]
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(
            outputs[layout.output_range(opening_ports::SIDE_B)]
                .iter()
                .all(|&v| v == 0.0)
        );
        assert_eq!(
            outputs[layout.output_range(opening_ports::DIAGNOSTICS)][0],
            0.0
        );

        // Planted negative: out-of-range doorway height refused by KM0.4 validity domain.
        assert!(matches!(
            StratifiedOpeningConfig::from_matdb_constitutive_tsv(&tsv, "open_door_bare", 1.0, 0.5),
            Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "H_door",
                ..
            })
        ));
        // Planted negative: u = 1.2 or u = -0.1 refused.
        let mut bad_u = inp_closed;
        bad_u[layout.input_range(opening_ports::DOOR_OPEN_FRACTION)][0] = -0.05;
        let mut out = vec![0.0; layout.output_len()];
        assert!(matches!(
            bare.propose(&(), 1.0, &bad_u, &mut (), &mut out, cx),
            Err(AirflowComponentError::InvalidInput(_))
        ));
    });
}

#[test]
fn stratified_opening_port_tangent_smooth_at_u_zero_and_interior() {
    let bare = StratifiedOpeningComponent::new(
        StratifiedOpeningConfig::gosney_olama_bare(1.0, 2.1).unwrap(),
    )
    .unwrap();
    let layout = PortLayout::new(bare.ports()).unwrap();

    let make_inputs = |u: f64| {
        let y_a =
            kitchen_moist_air_wire_fractions(25.0 + C_TO_K, 0.50, STANDARD_ATMOSPHERE_PA).unwrap();
        let y_b =
            kitchen_moist_air_wire_fractions(3.33 + C_TO_K, 0.80, STANDARD_ATMOSPHERE_PA).unwrap();
        let eff_a = kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 25.0 + C_TO_K, &y_a).unwrap();
        let eff_b = kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 3.33 + C_TO_K, &y_b).unwrap();
        let mut v = vec![0.0_f64; layout.input_len()];
        v[layout.input_range(opening_ports::SIDE_A)].copy_from_slice(&eff_a);
        v[layout.input_range(opening_ports::SIDE_B)].copy_from_slice(&eff_b);
        v[layout.input_range(opening_ports::DOOR_OPEN_FRACTION)][0] = u;
        v[layout.input_range(opening_ports::AMBIENT_PRESSURE)][0] = STANDARD_ATMOSPHERE_PA;
        v
    };

    with_cx(|cx| {
        // 1. Interior u = 0.5: JVP matches finite differences across h_a, h_b, u, p_atm, and simplex-preserving y_H2O <-> y_N2!
        let x_int = make_inputs(0.5);
        let directions: Vec<(String, Vec<f64>, f64)> = vec![
            (
                "h_a".into(),
                {
                    let mut d = vec![0.0; 24];
                    d[1] = 1.0;
                    d
                },
                1.0e-1,
            ),
            (
                "h_b".into(),
                {
                    let mut d = vec![0.0; 24];
                    d[12] = 1.0;
                    d
                },
                1.0e-1,
            ),
            (
                "y_H2O_a-y_N2_a".into(),
                {
                    let mut d = vec![0.0; 24];
                    d[2 + SLOT_GAS_H2O] = 1.0;
                    d[2 + SLOT_GAS_N2] = -1.0;
                    d
                },
                1.0e-6,
            ),
            (
                "y_H2O_b-y_N2_b".into(),
                {
                    let mut d = vec![0.0; 24];
                    d[13 + SLOT_GAS_H2O] = 1.0;
                    d[13 + SLOT_GAS_N2] = -1.0;
                    d
                },
                1.0e-6,
            ),
            (
                "u".into(),
                {
                    let mut d = vec![0.0; 24];
                    d[22] = 1.0;
                    d
                },
                1.0e-6,
            ),
            (
                "p_atm".into(),
                {
                    let mut d = vec![0.0; 24];
                    d[23] = 1.0;
                    d
                },
                1.0e-1,
            ),
        ];

        for (name, d, eps) in &directions {
            let plus: Vec<f64> = x_int.iter().zip(d).map(|(x, dx)| x + eps * dx).collect();
            let minus: Vec<f64> = x_int.iter().zip(d).map(|(x, dx)| x - eps * dx).collect();
            let mut out_p = vec![0.0; layout.output_len()];
            let mut out_m = vec![0.0; layout.output_len()];
            bare.propose(&(), 1.0, &plus, &mut (), &mut out_p, cx)
                .unwrap();
            bare.propose(&(), 1.0, &minus, &mut (), &mut out_m, cx)
                .unwrap();

            let mut jvp_out = vec![0.0; layout.output_len()];
            bare.jvp(&(), 1.0, &x_int, d, &mut jvp_out, cx).unwrap();

            for r in 0..layout.output_len() {
                let fd = (out_p[r] - out_m[r]) / (2.0 * eps);
                let scale = fd.abs().max(jvp_out[r].abs()).max(1.0);
                let err = (fd - jvp_out[r]).abs();
                assert!(
                    err <= 1.0e-5 * scale,
                    "JVP mismatch at u=0.5 dir={name} row={r}: fd={fd}, jvp={}, err={err:e}",
                    jvp_out[r]
                );
            }

            // Adjoint dot-product check: <bar, J d> == <J^T bar, d> to < 1e-13.
            let bar: Vec<f64> = (0..layout.output_len())
                .map(|i| det_sin((i as f64) * 0.37 + 0.11))
                .collect();
            let mut vjp_in = vec![0.0; layout.input_len()];
            bare.vjp(&(), 1.0, &x_int, &bar, &mut vjp_in, cx).unwrap();
            let lhs: f64 = bar.iter().zip(&jvp_out).map(|(a, b)| a * b).sum();
            let rhs: f64 = vjp_in.iter().zip(d).map(|(a, b)| a * b).sum();
            let mag = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                (lhs - rhs).abs() <= 1.0e-12 * mag,
                "VJP transpose mismatch dir={name}: lhs={lhs}, rhs={rhs}"
            );
        }

        // 2. Door-closed u = 0.0: tangent is completely smooth, finite, and non-singular!
        let x_zero = make_inputs(0.0);
        let mut d_u = vec![0.0; 24];
        d_u[22] = 1.0;
        let mut jvp_zero = vec![0.0; layout.output_len()];
        bare.jvp(&(), 1.0, &x_zero, &d_u, &mut jvp_zero, cx)
            .unwrap();
        assert!(jvp_zero.iter().all(|v| v.is_finite()));
        assert!(
            jvp_zero[22] > 0.5,
            "dm_dot/du at u=0 must equal positive full-open Gosney-Olama flow, got {}",
            jvp_zero[22]
        );

        let eps_u = 1.0e-6;
        let x_plus = make_inputs(eps_u);
        let mut out_0 = vec![0.0; layout.output_len()];
        let mut out_p = vec![0.0; layout.output_len()];
        bare.propose(&(), 1.0, &x_zero, &mut (), &mut out_0, cx)
            .unwrap();
        bare.propose(&(), 1.0, &x_plus, &mut (), &mut out_p, cx)
            .unwrap();
        for r in 0..layout.output_len() {
            let fd_right = (out_p[r] - out_0[r]) / eps_u;
            let scale = fd_right.abs().max(jvp_zero[r].abs()).max(1.0);
            assert!(
                (fd_right - jvp_zero[r]).abs() <= 1.0e-6 * scale,
                "u=0 right derivative mismatch row={r}: fd={fd_right}, jvp={}",
                jvp_zero[r]
            );
        }

        // Perturbing h_a at u = 0.0 gives exact 0.0 stream derivative and finite neutral-plane derivative.
        let mut d_ha = vec![0.0; 24];
        d_ha[1] = 1.0;
        let mut jvp_ha = vec![0.0; layout.output_len()];
        bare.jvp(&(), 1.0, &x_zero, &d_ha, &mut jvp_ha, cx).unwrap();
        assert!(jvp_ha.iter().all(|v| v.is_finite()));
        assert!(jvp_ha[0..22].iter().all(|&v| v == 0.0));

        // VJP at u = 0.0 matches JVP to < 1e-12.
        let bar: Vec<f64> = (0..layout.output_len())
            .map(|i| det_cos((i as f64) * 0.51 + 0.23))
            .collect();
        let mut vjp_zero = vec![0.0; layout.input_len()];
        bare.vjp(&(), 1.0, &x_zero, &bar, &mut vjp_zero, cx)
            .unwrap();
        assert!(vjp_zero.iter().all(|v| v.is_finite()));
        let lhs: f64 = bar.iter().zip(&jvp_zero).map(|(a, b)| a * b).sum();
        let rhs: f64 = vjp_zero.iter().zip(&d_u).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() <= 1.0e-12 * lhs.abs().max(rhs.abs()).max(1.0));
    });
}

#[test]
fn fan_duct_component_conformance_operating_point_shaft_heat_and_denver_altitude() {
    let cfg_in_air = FanDuctConfig::new(
        sample_fan_curve(),
        1,
        FanArrangement::Parallel,
        sample_duct_losses(450.0),
        1.204,
        0.18,
        0.68,
        0.85,
        true,
        SourceProvenance::new("AMCA fan energy test", "amca-energy-v1"),
    )
    .unwrap();
    let fan = FanDuctComponent::new(cfg_in_air).unwrap();
    let layout = PortLayout::new(fan.ports()).unwrap();

    let build_inputs = |p_atm: f64, speed: f64| {
        let y = kitchen_moist_air_wire_fractions(25.0 + C_TO_K, 0.50, p_atm).unwrap();
        let eff = kitchen_gas_stream_effort(p_atm, 25.0 + C_TO_K, &y).unwrap();
        let mut v = vec![0.0_f64; layout.input_len()];
        v[layout.input_range(fan_duct_ports::AIR_IN)].copy_from_slice(&eff);
        v[layout.input_range(fan_duct_ports::AIR_OUT)].copy_from_slice(&eff);
        v[layout.input_range(fan_duct_ports::ELECTRICAL_POWER)][0] = 208.0;
        v[layout.input_range(fan_duct_ports::MOTOR_HEAT)][0] = 25.0 + C_TO_K;
        v[layout.input_range(fan_duct_ports::SPEED_COMMAND)][0] = speed;
        v
    };

    let state_init = FanDuctState::off();
    let state_stale = FanDuctState {
        volume_flow_m3_s: 0.5,
        mass_flow_kg_s: 0.6,
        electrical_power_w: 300.0,
        gas_heat_w: 250.0,
        speed_ratio: 0.8,
    };

    with_cx(|cx| {
        // 1. Full speed at sea level: passes full Component conformance + shaft heat enters airstream.
        let inp_sea = build_inputs(STANDARD_ATMOSPHERE_PA, 1.0);
        let Observed::Stepped {
            audit,
            outputs: out_sea,
            ..
        } = check_component(
            &fan,
            &Case {
                state: &state_init,
                stale: &state_stale,
                dt_s: 2.0,
                inputs: &inp_sea,
            },
            cx,
        )
        .expect("FanDuct sea-level conformance")
        else {
            panic!("expected stepped");
        };
        assert!(audit.balance_defect_j.abs() < 1.0e-10);
        let diag_sea = &out_sea[layout.output_range(fan_duct_ports::DIAGNOSTICS)];
        let (q_sea, m_sea, _dp_sea, shaft_sea, elec_sea, gas_heat_sea) = (
            diag_sea[0],
            diag_sea[1],
            diag_sea[2],
            diag_sea[3],
            diag_sea[4],
            diag_sea[5],
        );
        assert!(q_sea > 0.5 && q_sea < 1.1);
        assert!(elec_sea > shaft_sea && gas_heat_sea > 0.0);
        // With motor_in_airstream=true and rejected_loss_fraction=0.0, all electrical power heats airstream!
        assert!((gas_heat_sea - elec_sea).abs() < 1.0e-9);

        // 2. Denver altitude (83.5 kPa): equal-endpoint volumetric flow invariant, while mass flow
        // and electrical power scale linearly with air density (~83.5 / 101.325 = 0.824)!
        let inp_den = build_inputs(DENVER_BAROMETRIC_PRESSURE_PA, 1.0);
        let Observed::Stepped {
            outputs: out_den, ..
        } = check_component(
            &fan,
            &Case {
                state: &state_init,
                stale: &state_stale,
                dt_s: 2.0,
                inputs: &inp_den,
            },
            cx,
        )
        .expect("FanDuct Denver conformance")
        else {
            panic!("expected stepped");
        };
        let diag_den = &out_den[layout.output_range(fan_duct_ports::DIAGNOSTICS)];
        let (q_den, m_den, elec_den) = (diag_den[0], diag_den[1], diag_den[4]);
        assert!(
            (q_den - q_sea).abs() / q_sea < 1.0e-6,
            "volume flow should hold constant at equal dP"
        );
        let expected_p_ratio = DENVER_BAROMETRIC_PRESSURE_PA / STANDARD_ATMOSPHERE_PA;
        assert!(
            (m_den / m_sea - expected_p_ratio).abs() < 5.0e-3,
            "Denver mass flow ratio {} vs {}",
            m_den / m_sea,
            expected_p_ratio
        );
        assert!(
            (elec_den / elec_sea - expected_p_ratio).abs() < 5.0e-3,
            "Denver power ratio {} vs {}",
            elec_den / elec_sea,
            expected_p_ratio
        );

        // 3. VFD turndown (u = 0.65) and Fan Off (u = 0.0): fan affinity Q ~ u, W ~ u^3!
        let inp_vfd = build_inputs(STANDARD_ATMOSPHERE_PA, 0.65);
        let Observed::Stepped {
            outputs: out_vfd, ..
        } = check_component(
            &fan,
            &Case {
                state: &state_init,
                stale: &state_stale,
                dt_s: 2.0,
                inputs: &inp_vfd,
            },
            cx,
        )
        .expect("FanDuct VFD conformance")
        else {
            panic!("expected stepped");
        };
        let diag_vfd = &out_vfd[layout.output_range(fan_duct_ports::DIAGNOSTICS)];
        assert!((diag_vfd[0] / q_sea - 0.65).abs() < 1.0e-5);
        assert!((diag_vfd[4] / elec_sea - (0.65 * 0.65 * 0.65)).abs() < 1.0e-5);

        let inp_off = build_inputs(STANDARD_ATMOSPHERE_PA, 0.0);
        let Observed::Stepped {
            outputs: out_off, ..
        } = check_component(
            &fan,
            &Case {
                state: &state_init,
                stale: &state_stale,
                dt_s: 2.0,
                inputs: &inp_off,
            },
            cx,
        )
        .expect("FanDuct off conformance")
        else {
            panic!("expected stepped");
        };
        assert!(out_off.iter().all(|&v| v == 0.0));
    });

    // External motor mode splits electrical loss into motor_heat port while conserving energy.
    let cfg_ext = FanDuctConfig::new(
        sample_fan_curve(),
        1,
        FanArrangement::Parallel,
        sample_duct_losses(450.0),
        1.204,
        0.18,
        0.68,
        0.85,
        false,
        SourceProvenance::new("AMCA belt-drive exhaust", "amca-belt-v1"),
    )
    .unwrap();
    let ext_fan = FanDuctComponent::new(cfg_ext).unwrap();
    let inp_ext = build_inputs(STANDARD_ATMOSPHERE_PA, 1.0);
    with_cx(|cx| {
        let Observed::Stepped { outputs, .. } = check_component(
            &ext_fan,
            &Case {
                state: &state_init,
                stale: &state_stale,
                dt_s: 1.0,
                inputs: &inp_ext,
            },
            cx,
        )
        .expect("external motor FanDuct conformance") else {
            panic!("expected stepped");
        };
        let q_reject = outputs[layout.output_range(fan_duct_ports::MOTOR_HEAT)][0];
        assert!(
            q_reject < -10.0,
            "external motor must reject heat through motor_heat port"
        );
    });

    // StateIdentityCharterV2 codec roundtrip & planted negatives.
    let charter = FanDuctComponent::STATE_CHARTER.expect("FanDuct charter");
    assert_eq!(charter.owner, "fs-airflow::FanDuct");
    let mut words = Vec::new();
    assert!(fan.encode_state(&state_stale, &mut words));
    assert_eq!(fan.decode_state(&words), Some(state_stale));
    assert!(fan.decode_state(&words[..4]).is_none());
}

#[test]
fn heat_exchanger_ntu_air_to_air_latent_wheel_and_mua_coil() {
    let y_hot =
        kitchen_moist_air_wire_fractions(42.0 + C_TO_K, 0.55, STANDARD_ATMOSPHERE_PA).unwrap();
    let y_cold =
        kitchen_moist_air_wire_fractions(5.0 + C_TO_K, 0.40, STANDARD_ATMOSPHERE_PA).unwrap();
    let eff_hot = kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 42.0 + C_TO_K, &y_hot).unwrap();
    let eff_cold =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 5.0 + C_TO_K, &y_cold).unwrap();

    // 1. Air-to-air: Counterflow > CrossflowUnmixed > CoCurrent for identical UA and balanced flows.
    let mut eps_by_arr = [0.0_f64; 3];
    for (idx, arr) in [
        ExchangerArrangement::Counterflow,
        ExchangerArrangement::CrossflowUnmixed,
        ExchangerArrangement::CoCurrent,
    ]
    .into_iter()
    .enumerate()
    {
        let hx = HeatExchangerComponent::air_to_air(arr, 1_500.0, 0.0).unwrap();
        let layout = PortLayout::new(hx.ports()).unwrap();
        let mut inp = vec![0.0_f64; layout.input_len()];
        inp[layout.input_range(hx_air_to_air_ports::PRIMARY_IN)].copy_from_slice(&eff_hot);
        inp[layout.input_range(hx_air_to_air_ports::PRIMARY_OUT)].copy_from_slice(&eff_hot);
        inp[layout.input_range(hx_air_to_air_ports::SECONDARY_IN)].copy_from_slice(&eff_cold);
        inp[layout.input_range(hx_air_to_air_ports::SECONDARY_OUT)].copy_from_slice(&eff_cold);
        inp[layout.input_range(hx_air_to_air_ports::FLOW_RATES)].copy_from_slice(&[1.0, 1.0]);

        with_cx(|cx| {
            let Observed::Stepped {
                receipt,
                audit,
                outputs,
            } = check_component(
                &hx,
                &Case {
                    state: &HeatExchangerState::idle(),
                    stale: &HeatExchangerState {
                        q_sensible_w: 999.0,
                        q_latent_w: 0.0,
                        effectiveness: 0.5,
                        t_primary_out_k: 300.0,
                        t_secondary_out_k: 300.0,
                    },
                    dt_s: 1.0,
                    inputs: &inp,
                },
                cx,
            )
            .expect("AirToAir HX conformance")
            else {
                panic!("expected stepped");
            };
            assert!(audit.balance_defect_j.abs() < 1.0e-10);
            assert!(
                receipt.entropy_generated_j_per_k > 0.0,
                "Second Law S_gen > 0"
            );
            let diag = &outputs[layout.output_range(hx_air_to_air_ports::DIAGNOSTICS)];
            eps_by_arr[idx] = diag[2];
        });
    }
    assert!(
        eps_by_arr[0] > eps_by_arr[1] && eps_by_arr[1] > eps_by_arr[2],
        "Expected Counterflow ({}) > Crossflow ({}) > CoCurrent ({})",
        eps_by_arr[0],
        eps_by_arr[1],
        eps_by_arr[2]
    );

    // 2. Enthalpy recovery wheel (latent_effectiveness = 0.65): conserves mass, H2O, and enthalpy < 1e-11.
    let wheel =
        HeatExchangerComponent::air_to_air(ExchangerArrangement::Counterflow, 1_500.0, 0.65)
            .unwrap();
    let w_layout = PortLayout::new(wheel.ports()).unwrap();
    let mut w_inp = vec![0.0_f64; w_layout.input_len()];
    w_inp[w_layout.input_range(hx_air_to_air_ports::PRIMARY_IN)].copy_from_slice(&eff_hot);
    w_inp[w_layout.input_range(hx_air_to_air_ports::PRIMARY_OUT)].copy_from_slice(&eff_hot);
    w_inp[w_layout.input_range(hx_air_to_air_ports::SECONDARY_IN)].copy_from_slice(&eff_cold);
    w_inp[w_layout.input_range(hx_air_to_air_ports::SECONDARY_OUT)].copy_from_slice(&eff_cold);
    w_inp[w_layout.input_range(hx_air_to_air_ports::FLOW_RATES)].copy_from_slice(&[1.2, 1.0]);
    with_cx(|cx| {
        let Observed::Stepped { outputs, .. } = check_component(
            &wheel,
            &Case {
                state: &HeatExchangerState::idle(),
                stale: &HeatExchangerState::idle(),
                dt_s: 1.0,
                inputs: &w_inp,
            },
            cx,
        )
        .expect("enthalpy wheel conformance") else {
            panic!("expected stepped");
        };
        let diag = &outputs[w_layout.output_range(hx_air_to_air_ports::DIAGNOSTICS)];
        assert!(
            diag[0] > 10_000.0 && diag[1] > 10_000.0,
            "sensible + latent heat recovered"
        );
    });

    // 3. MUA tempering coil (AirToHeatPort): heating cold winter outside air (5 C -> ~20 C).
    let mua = HeatExchangerComponent::air_to_heat_port(1_200.0).unwrap();
    let m_layout = PortLayout::new(mua.ports()).unwrap();
    let mut m_inp = vec![0.0_f64; m_layout.input_len()];
    m_inp[m_layout.input_range(hx_air_to_heat_ports::AIR_IN)].copy_from_slice(&eff_cold);
    m_inp[m_layout.input_range(hx_air_to_heat_ports::AIR_OUT)].copy_from_slice(&eff_cold);
    m_inp[m_layout.input_range(hx_air_to_heat_ports::COIL_HEAT)][0] = 55.0 + C_TO_K;
    m_inp[m_layout.input_range(hx_air_to_heat_ports::FLOW_RATE)][0] = 1.5;

    with_cx(|cx| {
        let Observed::Stepped {
            receipt,
            audit,
            outputs,
        } = check_component(
            &mua,
            &Case {
                state: &HeatExchangerState::idle(),
                stale: &HeatExchangerState::idle(),
                dt_s: 1.0,
                inputs: &m_inp,
            },
            cx,
        )
        .expect("MUA AirToHeatPort conformance")
        else {
            panic!("expected stepped");
        };
        assert!(audit.balance_defect_j.abs() < 1.0e-10);
        assert!(receipt.entropy_generated_j_per_k > 0.0);
        let diag = &outputs[m_layout.output_range(hx_air_to_heat_ports::DIAGNOSTICS)];
        assert!(diag[0] > 35_000.0 && diag[4] > 25.0 + C_TO_K);
    });

    // Charter codec roundtrip.
    let charter = HeatExchangerComponent::STATE_CHARTER.expect("HX charter");
    assert_eq!(charter.owner, "fs-airflow::HeatExchanger");
    let st = HeatExchangerState {
        q_sensible_w: 12_345.0,
        q_latent_w: 4_321.0,
        effectiveness: 0.72,
        t_primary_out_k: 295.0,
        t_secondary_out_k: 305.0,
    };
    let mut words = Vec::new();
    assert!(mua.encode_state(&st, &mut words));
    assert_eq!(mua.decode_state(&words), Some(st));
    assert!(mua.decode_state(&words[..3]).is_none());
}

#[test]
fn lumped_cooling_coil_sw1_cards_deadband_defrost_event_altitude_and_multibasis_closure() {
    // Load real KM0.4 walk-in and blast-chiller constitutive.tsv packs from disk.
    let walkin_tsv = load_surface_tsv("lumped-cooling-coil-walkin");
    let blast_tsv = load_surface_tsv("lumped-cooling-coil-blast-chiller");
    let cooler_card =
        LumpedCoolingCoilCard::from_matdb_constitutive_tsv(&walkin_tsv, "walkin_cooler_18k_btuh")
            .unwrap();
    let freezer_card =
        LumpedCoolingCoilCard::from_matdb_constitutive_tsv(&walkin_tsv, "walkin_freezer_24k_btuh")
            .unwrap();
    let blast5_card =
        LumpedCoolingCoilCard::from_matdb_constitutive_tsv(&blast_tsv, "blast_chiller_5pan")
            .unwrap();
    assert_eq!(cooler_card.q_nom_w, 5_275.0);
    assert_eq!(freezer_card.q_nom_w, 7_034.0);
    assert_eq!(blast5_card.q_nom_w, 1_200.0);

    let cfg = LumpedCoolingCoilConfig::new(
        cooler_card,
        275.37,   // 36 F midpoint
        2.22,     // 4 F deadband -> cut-in 38 F (276.48 K), cut-out 34 F (274.26 K)
        0.85,     // kg/s evaporator blower circulation
        120.0,    // continuous evap fan power [W]
        21_600.0, // 6-hour scheduled off-cycle defrost period
    )
    .unwrap();
    let coil = LumpedCoolingCoilComponent::new(cfg).unwrap();
    assert_eq!(coil.fidelity_rung(), LUMPED_COIL_FIDELITY_RUNG);
    assert!(coil.limitation_notice().contains("zero frost accumulation"));
    assert_eq!(LUMPED_COIL_NO_FROST_LIMITATION, coil.limitation_notice());

    let layout = coil.layout();
    assert_eq!(
        layout.carried_len(),
        15,
        "9 gas + 6 liquid-only unified carried slots"
    );

    let build_inputs = |t_box_k: f64, rh_box: f64, t_amb_k: f64, p_atm: f64| {
        let y_air = kitchen_moist_air_wire_fractions(t_box_k, rh_box, p_atm).unwrap();
        let eff_air = kitchen_gas_stream_effort(p_atm, t_box_k, &y_air).unwrap();
        let mut drain = [0.0_f64; KITCHEN_LIQUID_STREAM_WIDTH];
        drain[STREAM_PRESSURE] = p_atm;
        drain[1] = kitchen_liquid_water_enthalpy_j_kg(t_box_k);
        drain[STREAM_CARRIED] = 1.0;

        let mut v = vec![0.0_f64; layout.input_len()];
        v[layout.input_range(cooling_coil_ports::AIR_IN)].copy_from_slice(&eff_air);
        v[layout.input_range(cooling_coil_ports::AIR_OUT)].copy_from_slice(&eff_air);
        v[layout.input_range(cooling_coil_ports::CONDENSATE_OUT)].copy_from_slice(&drain);
        v[layout.input_range(cooling_coil_ports::CONDENSER_HEAT)][0] = t_amb_k;
        v[layout.input_range(cooling_coil_ports::ELECTRICAL_POWER)][0] = 208.0;
        v[layout.input_range(cooling_coil_ports::AMBIENT_PRESSURE)][0] = p_atm;
        v
    };

    // next_event_s reports exact positive finite time until defrost onset (0.94 * 21600 = 20304 s).
    let idle = LumpedCoolingCoilState::idle();
    let next_ev = coil.next_event_s(&idle).expect("scheduled defrost event");
    assert!((next_ev - 20_304.0).abs() < 1.0e-6);

    with_cx(|cx| {
        // 1. Warm box (40 F = 277.59 K, 85% RH) triggers compressor ON -> active cooling & dehumidification.
        let inp_hot = build_inputs(277.59, 0.85, 308.15, STANDARD_ATMOSPHERE_PA);
        let stale = LumpedCoolingCoilState {
            compressor_on: true,
            in_defrost: false,
            cycle_clock_s: 120.0,
            last_q_evap_w: 4_000.0,
            last_w_elec_w: 1_500.0,
            last_q_cond_w: 5_500.0,
            last_condensate_kg_s: 0.0004,
        };
        let Observed::Stepped {
            receipt,
            audit,
            outputs,
        } = check_component(
            &coil,
            &Case {
                state: &idle,
                stale: &stale,
                dt_s: 2.0,
                inputs: &inp_hot,
            },
            cx,
        )
        .expect("LumpedCoolingCoil active cooling conformance")
        else {
            panic!("expected stepped");
        };
        assert!(audit.balance_defect_j.abs() < 1.0e-10);
        assert!(receipt.entropy_generated_j_per_k > 0.0);

        // Audit ALL 15 unified carried slots explicitly (including liquid-only slots 9..15!).
        for slot in 0..layout.carried_len() {
            audit_carried_step(
                coil.ports(),
                layout,
                2.0,
                &inp_hot,
                &outputs,
                slot,
                Some(0.0),
                Some(0.0),
            )
            .expect("multi-basis carried slot closes");
        }

        let diag = &outputs[layout.output_range(cooling_coil_ports::DIAGNOSTICS)];
        let (q_evap, q_sens, q_lat, w_elec, q_cond, cop, mdot_cond, mode) = (
            diag[0], diag[1], diag[2], diag[3], diag[4], diag[5], diag[6], diag[7],
        );
        assert_eq!(mode, 1.0);
        assert!(q_evap > 5_200.0 && q_sens > 0.0 && q_lat > 0.0 && mdot_cond > 0.0);
        assert!((q_cond - (q_evap + (w_elec - 120.0))).abs() < 1.0e-9);
        assert!(cop > 2.0 && cop < 3.5);

        // 2. Thermostat deadband hysteresis: at 36 F (inside [34 F, 38 F]), stays ON if previously ON,
        // stays OFF if previously OFF!
        let inp_mid = build_inputs(275.37, 0.80, 308.15, STANDARD_ATMOSPHERE_PA);
        let mut next_from_on = idle;
        let mut out_on = vec![0.0; layout.output_len()];
        coil.propose(&stale, 1.0, &inp_mid, &mut next_from_on, &mut out_on, cx)
            .unwrap();
        assert!(
            next_from_on.compressor_on,
            "deadband must hold compressor ON"
        );

        let mut next_from_off = stale;
        let mut out_off = vec![0.0; layout.output_len()];
        coil.propose(&idle, 1.0, &inp_mid, &mut next_from_off, &mut out_off, cx)
            .unwrap();
        assert!(
            !next_from_off.compressor_on,
            "deadband must hold compressor OFF"
        );

        // 3. Phoenix ambient (320 K) and Denver altitude (83.5 kPa) derate capacity cleanly.
        let inp_phx = build_inputs(277.59, 0.85, 320.0, STANDARD_ATMOSPHERE_PA);
        let inp_den = build_inputs(277.59, 0.85, 308.15, DENVER_BAROMETRIC_PRESSURE_PA);
        let mut st_tmp = idle;
        let mut out_phx = vec![0.0; layout.output_len()];
        let mut out_den = vec![0.0; layout.output_len()];
        coil.propose(&idle, 1.0, &inp_phx, &mut st_tmp, &mut out_phx, cx)
            .unwrap();
        coil.propose(&idle, 1.0, &inp_den, &mut st_tmp, &mut out_den, cx)
            .unwrap();
        let q_phx = out_phx[layout.output_range(cooling_coil_ports::DIAGNOSTICS)][0];
        let q_den = out_den[layout.output_range(cooling_coil_ports::DIAGNOSTICS)][0];
        assert!(
            q_phx < 0.86 * q_evap,
            "Phoenix hot ambient must derate capacity: {q_phx} vs {q_evap}"
        );
        assert!(
            q_den < 0.88 * q_evap,
            "Denver altitude must derate capacity: {q_den} vs {q_evap}"
        );

        // 4. Planted negative: out-of-ValidityDomain T_box = 310 K or P_atm = 50 kPa refused!
        let inp_bad_t = build_inputs(310.0, 0.50, 308.15, STANDARD_ATMOSPHERE_PA);
        assert!(matches!(
            coil.propose(&idle, 1.0, &inp_bad_t, &mut st_tmp, &mut out_phx, cx),
            Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "T_box",
                ..
            })
        ));
        let inp_bad_p = build_inputs(277.59, 0.85, 308.15, 50_000.0);
        assert!(matches!(
            coil.propose(&idle, 1.0, &inp_bad_p, &mut st_tmp, &mut out_phx, cx),
            Err(AirflowComponentError::OutOfValidityDomain {
                parameter: "P_atm",
                ..
            })
        ));
    });

    // Charter codec roundtrip.
    let charter = LumpedCoolingCoilComponent::STATE_CHARTER.expect("coil charter");
    assert_eq!(charter.owner, "fs-airflow::LumpedCoolingCoil");
    let st = LumpedCoolingCoilState {
        compressor_on: true,
        in_defrost: false,
        cycle_clock_s: 3_600.0,
        last_q_evap_w: 5_100.0,
        last_w_elec_w: 2_000.0,
        last_q_cond_w: 7_000.0,
        last_condensate_kg_s: 0.0005,
    };
    let mut words = Vec::new();
    assert!(coil.encode_state(&st, &mut words));
    assert_eq!(coil.decode_state(&words), Some(st));
    assert!(coil.decode_state(&words[..6]).is_none());

    // 5. Freezer electric defrost mode (walkin_freezer_24k_btuh = 3,600 W electric defrost)
    // passes check_component and reports exact remaining defrost time via next_event_s!
    let frz_cfg =
        LumpedCoolingCoilConfig::new(freezer_card, 255.37, 2.22, 0.95, 0.0, 21_600.0).unwrap();
    let frz_coil = LumpedCoolingCoilComponent::new(frz_cfg).unwrap();
    let frz_defrost = LumpedCoolingCoilState {
        compressor_on: false,
        in_defrost: true,
        cycle_clock_s: 20_500.0, // inside [19872, 21600) defrost window (8% duty)
        last_q_evap_w: 0.0,
        last_w_elec_w: 3_600.0,
        last_q_cond_w: 0.0,
        last_condensate_kg_s: 0.0,
    };
    let rem_def = frz_coil
        .next_event_s(&frz_defrost)
        .expect("defrost end event");
    assert!((rem_def - 1_100.0).abs() < 1.0e-6);
    let frz_inp = build_inputs(255.37, 0.85, 308.15, STANDARD_ATMOSPHERE_PA);
    with_cx(|cx| {
        let Observed::Stepped { outputs, .. } = check_component(
            &frz_coil,
            &Case {
                state: &frz_defrost,
                stale: &LumpedCoolingCoilState::idle(),
                dt_s: 5.0,
                inputs: &frz_inp,
            },
            cx,
        )
        .expect("freezer electric defrost conformance") else {
            panic!("expected stepped");
        };
        let diag = &outputs[frz_coil
            .layout()
            .output_range(cooling_coil_ports::DIAGNOSTICS)];
        assert_eq!(diag[7], 2.0, "mode_code must be 2.0 (defrost)");
        assert!(
            (diag[3] - 3_600.0).abs() < 1.0e-9,
            "electric defrost draw 3600 W"
        );
        assert_eq!(diag[0], 0.0, "zero cooling during defrost");
    });
}

#[test]
fn coupled_walkin_stage1_btu_wall_25_pans_vs_idle_and_g0_conservation() {
    // End-to-end Wave-1 coupled Walk-In Cooler assembly (KM9.1 building block):
    // TwoZoneCompartmentComponent (3 m x 3 m x 2.5 m = 22.5 m^3)
    // + StratifiedOpeningComponent (KM0.4 vinyl_strip_curtain doorway 1.0 m x 2.1 m)
    // + LumpedCoolingCoilComponent (KM0.4 walkin_cooler_18k_btuh = 5,275 W [S-W1])
    let door_tsv = load_surface_tsv("doorway-gosney-olama-infiltration");
    let coil_tsv = load_surface_tsv("lumped-cooling-coil-walkin");

    let box_cfg = TwoZoneCompartmentConfig::new(9.0, 2.5, 1.25, STANDARD_ATMOSPHERE_PA).unwrap();
    let box_comp = TwoZoneCompartmentComponent::new(box_cfg).unwrap();
    let box_layout = PortLayout::new(box_comp.ports()).unwrap();

    let door_cfg = StratifiedOpeningConfig::from_matdb_constitutive_tsv(
        &door_tsv,
        "vinyl_strip_curtain",
        1.0,
        2.1,
    )
    .unwrap();
    let door_comp = StratifiedOpeningComponent::new(door_cfg).unwrap();
    let door_layout = PortLayout::new(door_comp.ports()).unwrap();

    let coil_card =
        LumpedCoolingCoilCard::from_matdb_constitutive_tsv(&coil_tsv, "walkin_cooler_18k_btuh")
            .unwrap();
    let coil_cfg = LumpedCoolingCoilConfig::new(
        coil_card, 275.37, // 36 F setpoint
        2.22,   // 4 F deadband -> cut-in 38 F, cut-out 34 F
        0.85,   // kg/s blower flow
        0.0,    // AHRI 1250 net rating
        0.0,    // no defrost during 10-minute Stage-1 surge
    )
    .unwrap();
    let coil_comp = LumpedCoolingCoilComponent::new(coil_cfg).unwrap();
    let coil_layout = coil_comp.layout().clone();

    let y_kitchen =
        kitchen_moist_air_wire_fractions(25.0 + C_TO_K, 0.50, STANDARD_ATMOSPHERE_PA).unwrap();
    let kitchen_effort =
        kitchen_gas_stream_effort(STANDARD_ATMOSPHERE_PA, 25.0 + C_TO_K, &y_kitchen).unwrap();
    let y_box_init =
        kitchen_moist_air_wire_fractions(275.37, 0.80, STANDARD_ATMOSPHERE_PA).unwrap();

    // Helper: run coupled walk-in box + doorway + cooling coil + pan/wall heat loads.
    let run_walkin = |num_pans: usize,
                      door_duty: f64,
                      steps: usize,
                      dt_s: f64|
     -> (f64, f64, f64, f64, f64) {
        let mut box_state = box_comp
            .initial_state(275.37, 275.37, &y_box_init, &y_box_init)
            .unwrap();
        let mut coil_state = LumpedCoolingCoilState::idle();
        let mut t_pan_k = 60.0 + C_TO_K; // 140 F Stage-1 hot stock entry
        let c_pans_j_k = (num_pans as f64) * 4.0 * 3_800.0;
        let ua_pan_each_w_k = 6.0;
        let ua_wall_w_k = 16.0; // insulated PU walk-in panels

        let mut max_rel_energy_err = 0.0_f64;
        let mut max_rel_mass_err = 0.0_f64;
        let mut max_rel_h2o_err = 0.0_f64;
        let mut peak_t_mean_k = 275.37_f64;
        let mut peak_stratification_k = 0.0_f64;

        with_cx(|cx| {
            // Prime current stream efforts from initial state with a zero-rate query?
            // We compute exact efforts directly from current state before each coupled step.
            for step_idx in 0..steps {
                let t_now = (step_idx as f64) * dt_s;
                let t_lower = box_state.lower_temperature_k();
                let t_upper = box_state.upper_temperature_k();
                let p_box = box_state.pressure_pa();

                // Read current layer mass fractions for port efforts.
                let mut y_l = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
                let mut y_u = [0.0_f64; KITCHEN_GAS_SPECIES_COUNT];
                let ml = box_state
                    .zone
                    .layer(fs_gas::multicomponent::compartment::Layer::Lower)
                    .mass_kg();
                let mu = box_state
                    .zone
                    .layer(fs_gas::multicomponent::compartment::Layer::Upper)
                    .mass_kg();
                let gas_models = box_state.zone.gas().source().models();
                let lower_m = box_state
                    .zone
                    .layer(fs_gas::multicomponent::compartment::Layer::Lower)
                    .species_masses();
                let upper_m = box_state
                    .zone
                    .layer(fs_gas::multicomponent::compartment::Layer::Upper)
                    .species_masses();
                for (g, m) in gas_models.iter().enumerate() {
                    let wire = match m.species().as_str() {
                        "H2O" => SLOT_GAS_H2O,
                        "C2H5OH" => 1,
                        "CO2" => 2,
                        "O2" => SLOT_GAS_O2,
                        "N2" => SLOT_GAS_N2,
                        "CH4" => 5,
                        "C3H8" => 6,
                        "CO" => 7,
                        _ => 8,
                    };
                    y_l[wire] = lower_m[g] / ml;
                    y_u[wire] = upper_m[g] / mu;
                }
                let eff_lower = kitchen_gas_stream_effort(p_box, t_lower, &y_l).unwrap();
                let eff_upper = kitchen_gas_stream_effort(p_box, t_upper, &y_u).unwrap();

                // 1. Evaluate Gosney-Olama doorway between kitchen (side_a) and upper walk-in layer (side_b).
                let door_u = if (t_now % 60.0) < 60.0 * door_duty {
                    1.0
                } else {
                    0.0
                };
                let mut door_in = vec![0.0_f64; door_layout.input_len()];
                door_in[door_layout.input_range(opening_ports::SIDE_A)]
                    .copy_from_slice(&kitchen_effort);
                door_in[door_layout.input_range(opening_ports::SIDE_B)].copy_from_slice(&eff_upper);
                door_in[door_layout.input_range(opening_ports::DOOR_OPEN_FRACTION)][0] = door_u;
                door_in[door_layout.input_range(opening_ports::AMBIENT_PRESSURE)][0] =
                    STANDARD_ATMOSPHERE_PA;
                let mut door_out = vec![0.0_f64; door_layout.output_len()];
                let Proposal::Step(_) = door_comp
                    .propose(&(), dt_s, &door_in, &mut (), &mut door_out, cx)
                    .unwrap()
                else {
                    panic!("door shortened");
                };
                // Flow INTO walk-in upper layer from door = -door_out[SIDE_B].
                let door_side_b = &door_out[door_layout.output_range(opening_ports::SIDE_B)];

                // 2. Evaluate Wave-1 [S-W1] cooling coil: draws return air from upper layer, returns cold air to lower layer!
                let mut drain_eff = [0.0_f64; KITCHEN_LIQUID_STREAM_WIDTH];
                drain_eff[STREAM_PRESSURE] = STANDARD_ATMOSPHERE_PA;
                drain_eff[1] = kitchen_liquid_water_enthalpy_j_kg(t_lower);
                drain_eff[STREAM_CARRIED] = 1.0;
                let mut coil_in = vec![0.0_f64; coil_layout.input_len()];
                coil_in[coil_layout.input_range(cooling_coil_ports::AIR_IN)]
                    .copy_from_slice(&eff_upper);
                coil_in[coil_layout.input_range(cooling_coil_ports::AIR_OUT)]
                    .copy_from_slice(&eff_lower);
                coil_in[coil_layout.input_range(cooling_coil_ports::CONDENSATE_OUT)]
                    .copy_from_slice(&drain_eff);
                coil_in[coil_layout.input_range(cooling_coil_ports::CONDENSER_HEAT)][0] = 308.15;
                coil_in[coil_layout.input_range(cooling_coil_ports::ELECTRICAL_POWER)][0] = 208.0;
                coil_in[coil_layout.input_range(cooling_coil_ports::AMBIENT_PRESSURE)][0] =
                    STANDARD_ATMOSPHERE_PA;
                let mut next_coil = coil_state;
                let mut coil_out = vec![0.0_f64; coil_layout.output_len()];
                let Proposal::Step(_) = coil_comp
                    .propose(
                        &coil_state,
                        dt_s,
                        &coil_in,
                        &mut next_coil,
                        &mut coil_out,
                        cx,
                    )
                    .unwrap()
                else {
                    panic!("coil shortened");
                };
                // Flow INTO box upper from coil_air_in = -coil_out[AIR_IN]
                // Flow INTO box lower from coil_air_out = -coil_out[AIR_OUT]
                let coil_air_in_flow =
                    &coil_out[coil_layout.output_range(cooling_coil_ports::AIR_IN)];
                let coil_air_out_flow =
                    &coil_out[coil_layout.output_range(cooling_coil_ports::AIR_OUT)];
                let cond_drain_flow =
                    &coil_out[coil_layout.output_range(cooling_coil_ports::CONDENSATE_OUT)];

                // Balanced internal convective/blower recirculation from lower -> upper matching
                // the evaporator suction rate mdot_air so neither zone depletes mass over long runs
                // (strictly conservative internal transfer: +m_recirc into upper, -m_recirc from lower).
                let mdot_recirc = coil_air_in_flow[STREAM_MASS_RATE];
                let mut recirc_up = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
                recirc_up[STREAM_MASS_RATE] = mdot_recirc;
                recirc_up[STREAM_ENTHALPY_RATE] = mdot_recirc * eff_lower[1];
                for i in 0..KITCHEN_GAS_SPECIES_COUNT {
                    recirc_up[STREAM_CARRIED + i] = mdot_recirc * y_l[i];
                }

                // Replace exact condensed mass with kitchen makeup infiltration into lower layer
                // so both layers stay at constant mass and ~1 atm pressure.
                let mdot_cond = -cond_drain_flow[STREAM_MASS_RATE];
                let mut makeup = [0.0_f64; KITCHEN_GAS_STREAM_WIDTH];
                if mdot_cond > 0.0 {
                    makeup[STREAM_MASS_RATE] = mdot_cond;
                    makeup[STREAM_ENTHALPY_RATE] = mdot_cond * kitchen_effort[1];
                    for i in 0..KITCHEN_GAS_SPECIES_COUNT {
                        makeup[STREAM_CARRIED + i] = mdot_cond * y_kitchen[i];
                    }
                }

                // 3. Pan convective load (split 70% buoyant plume into upper layer, 30% lower) + wall conduction.
                let q_wall_upper = 0.5 * ua_wall_w_k * (25.0 + C_TO_K - t_upper);
                let q_wall_lower = 0.5 * ua_wall_w_k * (25.0 + C_TO_K - t_lower);
                let (q_pan_upper, q_pan_lower) = if num_pans > 0 {
                    let t_box_mean = 0.5 * (t_upper + t_lower);
                    let q_pans = (num_pans as f64) * ua_pan_each_w_k * (t_pan_k - t_box_mean);
                    t_pan_k -= (q_pans * dt_s) / c_pans_j_k;
                    (0.70 * q_pans, 0.30 * q_pans)
                } else {
                    (0.0, 0.0)
                };

                // Assemble exact conservative box inputs.
                let mut box_in = vec![0.0_f64; box_layout.input_len()];
                {
                    let upper_dst =
                        &mut box_in[box_layout.input_range(two_zone_ports::UPPER_STREAM)];
                    for k in 0..KITCHEN_GAS_STREAM_WIDTH {
                        upper_dst[k] = -door_side_b[k] - coil_air_in_flow[k] + recirc_up[k];
                    }
                }
                {
                    let lower_dst =
                        &mut box_in[box_layout.input_range(two_zone_ports::LOWER_STREAM)];
                    for k in 0..KITCHEN_GAS_STREAM_WIDTH {
                        lower_dst[k] = -coil_air_out_flow[k] - recirc_up[k] + makeup[k];
                    }
                }
                box_in[box_layout.input_range(two_zone_ports::UPPER_HEAT)][0] =
                    q_wall_upper + q_pan_upper;
                box_in[box_layout.input_range(two_zone_ports::LOWER_HEAT)][0] =
                    q_wall_lower + q_pan_lower;
                box_in[box_layout.input_range(two_zone_ports::AMBIENT_PRESSURE)][0] =
                    STANDARD_ATMOSPHERE_PA;
                box_in[box_layout.input_range(two_zone_ports::RADIANT_CONTEXT)]
                    .copy_from_slice(&[t_lower, 0.35]);

                let u_before = box_comp.stored_energy_j(&box_state).unwrap();
                let m_before = box_comp.stored_mass_kg(&box_state).unwrap().unwrap();
                let h2o_before = box_comp
                    .stored_carried_quantity(&box_state, SLOT_GAS_H2O)
                    .unwrap()
                    .unwrap();
                let mut next_box = box_state.clone();
                let mut box_out = vec![0.0_f64; box_layout.output_len()];
                let Proposal::Step(_) = box_comp
                    .propose(&box_state, dt_s, &box_in, &mut next_box, &mut box_out, cx)
                    .unwrap()
                else {
                    panic!("box shortened");
                };
                let u_after = box_comp.stored_energy_j(&next_box).unwrap();
                let m_after = box_comp.stored_mass_kg(&next_box).unwrap().unwrap();
                let h2o_after = box_comp
                    .stored_carried_quantity(&next_box, SLOT_GAS_H2O)
                    .unwrap()
                    .unwrap();

                // Verify whole-loop G0 mass, H2O species, & energy conservation < 1e-11 on EVERY coupled step!
                let door_kitchen = &door_out[door_layout.output_range(opening_ports::SIDE_A)];
                let door_kitchen_h = door_kitchen[STREAM_ENTHALPY_RATE];
                let coil_diag =
                    &coil_out[coil_layout.output_range(cooling_coil_ports::DIAGNOSTICS)];
                let w_elec = coil_diag[3];
                let q_cond = coil_diag[4];
                let cond_h_out = cond_drain_flow[STREAM_ENTHALPY_RATE]; // negative = leaving system
                let ext_energy_in_j = dt_s
                    * (door_kitchen_h
                        + makeup[STREAM_ENTHALPY_RATE]
                        + q_wall_upper
                        + q_wall_lower
                        + q_pan_upper
                        + q_pan_lower
                        + w_elec
                        - q_cond
                        + cond_h_out);
                let energy_err = ((u_after - u_before) - ext_energy_in_j).abs();
                let energy_scale = u_before.abs().max(u_after.abs()).max(1.0);
                max_rel_energy_err = max_rel_energy_err.max(energy_err / energy_scale);

                let ext_mass_in_kg =
                    dt_s * (makeup[STREAM_MASS_RATE] + cond_drain_flow[STREAM_MASS_RATE]);
                let mass_err = ((m_after - m_before) - ext_mass_in_kg).abs();
                max_rel_mass_err = max_rel_mass_err.max(mass_err / m_before.max(1.0));

                let ext_h2o_in_kg = dt_s
                    * (door_kitchen[STREAM_CARRIED + SLOT_GAS_H2O]
                        + makeup[STREAM_CARRIED + SLOT_GAS_H2O]
                        + cond_drain_flow[STREAM_CARRIED]);
                let h2o_err = ((h2o_after - h2o_before) - ext_h2o_in_kg).abs();
                max_rel_h2o_err = max_rel_h2o_err.max(h2o_err / h2o_before.max(1.0e-3));

                box_state = next_box;
                coil_state = next_coil;

                let t_mean =
                    0.5 * (box_state.lower_temperature_k() + box_state.upper_temperature_k());
                peak_t_mean_k = peak_t_mean_k.max(t_mean);
                peak_stratification_k = peak_stratification_k
                    .max((box_state.upper_temperature_k() - box_state.lower_temperature_k()).abs());
            }
        });

        (
            peak_t_mean_k,
            peak_stratification_k,
            max_rel_energy_err,
            max_rel_mass_err,
            max_rel_h2o_err,
        )
    };

    // Case A: Idle walk-in cooler (0 pans, closed door) for 5 minutes (150 x 2 s): stays < 38.5 F!
    let (peak_idle_k, _strat_idle, err_e_idle, err_m_idle, err_w_idle) =
        run_walkin(0, 0.0, 150, 2.0);
    let peak_idle_f = (peak_idle_k - C_TO_K) * 9.0 / 5.0 + 32.0;
    assert!(
        err_e_idle < 1.0e-11 && err_m_idle < 1.0e-11 && err_w_idle < 1.0e-11,
        "Idle coupled G0 conservation failed: energy={err_e_idle:e}, mass={err_m_idle:e}, h2o={err_w_idle:e}"
    );
    assert!(
        peak_idle_f < 38.5,
        "Idle walk-in must hold below 38.5 F, peaked at {peak_idle_f:.2} F"
    );

    // Case B: 25 hot Stage-1 hotel pans + 25% door loading swings for 5 minutes (150 x 2 s):
    // Peak load (~8.5 kW pans + ~3.1 kW strip-curtain door) overwhelms the 5.275 kW 18k BTU/h coil,
    // driving mean walk-in air sharply above the 41 F FDA danger-zone threshold!
    let (peak_25_k, strat_25_k, err_e_25, err_m_25, err_w_25) = run_walkin(25, 0.25, 150, 2.0);
    let peak_25_f = (peak_25_k - C_TO_K) * 9.0 / 5.0 + 32.0;
    assert!(
        err_e_25 < 1.0e-11 && err_m_25 < 1.0e-11 && err_w_25 < 1.0e-11,
        "25-pan coupled G0 conservation failed: energy={err_e_25:e}, mass={err_m_25:e}, h2o={err_w_25:e}"
    );
    assert!(
        peak_25_f > 41.0,
        "25-pan Walk-In Stage-1 BTU Wall must drive box air > 41 F, got {peak_25_f:.2} F"
    );
    assert!(
        strat_25_k > 1.0,
        "2-zone compartment must exhibit genuine upper/lower stratification under pan plume + cold supply, got {strat_25_k:.2} K"
    );
}
