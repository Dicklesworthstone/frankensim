//! Positive oracle and planted-negative verification for:
//! 1. Gosney–Olama (1975) bi-directional doorway infiltration (`fs_airflow::opening`).
//! 2. Heskestad (1984) buoyant plume, ASHRAE 154 C&C, MUA deficit, and
//!    Stokes-number baffle-filter grease capture (`fs_airflow::hood_plume`).

use fs_airflow::hood_plume::{
    BaffleFilterSpec, GreaseAerosolSpec, HeskestadPlumeInputs, HoodGeometry, HoodOperatingPoint,
    HoodPlumeError, VirtualOriginMode, evaluate_baffle_grease_capture, evaluate_heskestad_plume,
    evaluate_hood_capture,
};
use fs_airflow::opening::{
    DoorwaySpec, GOSNEY_OLAMA_CD, InfiltrationDirection, MoistAirState, OpeningError,
    saturation_vapor_pressure_moist_air_pa, solve_gosney_olama_infiltration,
};

const C_TO_K: f64 = 273.15;

#[test]
fn g1_doorway_uses_ice_for_freezers_and_keeps_hot_oven_states() {
    use fs_airflow::opening::evaluate_moist_air;
    use fs_thermochem::psychrometrics::{Mode, Spec, state};

    let p = 83_500.0;
    for (t, rh) in [(230.0, 0.8), (298.15, 0.5), (600.0, 0.001)] {
        let air = evaluate_moist_air("test", MoistAirState::new(t, rh), p).unwrap();
        let owner = state(Mode::IdealGasWagner, p, t, rh, Spec::TPhi).unwrap();
        assert_eq!(air.relative_humidity, rh);
        assert_eq!(air.humidity_ratio_kg_kg_da, owner.humidity_ratio);
        assert_eq!(air.enthalpy_j_kg_dry_air, owner.enthalpy_j_per_kg_dry_air);
        // Independent partial-density sum for dry air and water vapor.
        let pv = air.vapor_pressure_pa;
        let density = ((p - pv) * 0.028_964_7 + pv * 0.018_015_28) / (8.314_462_618 * t);
        assert!((air.density_kg_m3 - density).abs() < 1e-12 * density);
    }
    assert!(matches!(
        evaluate_moist_air("oven", MoistAirState::new(600.0, 0.01), p),
        Err(OpeningError::VaporPressureAtOrAboveTotal { side: "oven", .. })
    ));
}

#[test]
fn gosney_olama_cooler_and_freezer_door_match_ashrae_ch24_and_mass_balance() {
    let door = DoorwaySpec::gosney_olama(1.0, 2.1);
    let kitchen = MoistAirState::new(25.0 + C_TO_K, 0.50);

    // 1. Walk-in cooler (38 F = 3.33 C, 85% RH).
    let cooler = MoistAirState::new(3.33 + C_TO_K, 0.85);
    let sol_cooler = solve_gosney_olama_infiltration(door, kitchen, cooler).unwrap();
    assert_eq!(
        sol_cooler.direction,
        InfiltrationDirection::WarmTopInColdBottomOut
    );
    assert_eq!(sol_cooler.mass_flow_in_kg_s, sol_cooler.mass_flow_out_kg_s);
    assert_eq!(sol_cooler.frost_fusion_power_w, 0.0);

    // Independent ASHRAE Refrigeration Ch. 24 formula verification:
    // q = 0.221 * A * (h_room - h_box) * rho_box * sqrt(1 - rho_room/rho_box) * sqrt(g*H) * F_m
    let rho_r = sol_cooler.ambient.density_kg_m3;
    let rho_b = sol_cooler.enclosure.density_kg_m3;
    let fm = (2.0 / (1.0 + (rho_b / rho_r).powf(1.0 / 3.0))).powf(1.5);
    let mdot_ashrae = (GOSNEY_OLAMA_CD / 3.0)
        * 2.1
        * rho_b
        * (1.0 - rho_r / rho_b).sqrt()
        * (9.80665 * 2.1_f64).sqrt()
        * fm;
    let q_ashrae = mdot_ashrae
        * (sol_cooler.ambient.enthalpy_j_kg_moist_air
            - sol_cooler.enclosure.enthalpy_j_kg_moist_air);
    assert!(
        (sol_cooler.mass_flow_in_kg_s - mdot_ashrae).abs() < 1e-12 * mdot_ashrae,
        "cooler mdot {} != ashrae {}",
        sol_cooler.mass_flow_in_kg_s,
        mdot_ashrae
    );
    assert!(
        (sol_cooler.total_infiltration_power_w - q_ashrae).abs() < 1e-10 * q_ashrae,
        "cooler q {} != ashrae {}",
        sol_cooler.total_infiltration_power_w,
        q_ashrae
    );
    // Exact sensible + latent closure.
    let split_sum =
        sol_cooler.sensible_infiltration_power_w + sol_cooler.latent_infiltration_power_w;
    assert!(
        (split_sum - sol_cooler.total_infiltration_power_w).abs()
            < 1e-10 * sol_cooler.total_infiltration_power_w
    );
    // Typical 1 m x 2.1 m walk-in cooler peak open-door infiltration ~20-35 kW.
    assert!(
        (20_000.0..=35_000.0).contains(&sol_cooler.total_infiltration_power_w),
        "cooler peak infiltration {} W outside physical 20-35 kW range",
        sol_cooler.total_infiltration_power_w
    );
    // Neutral plane sits slightly below mid-height for denser cold box air.
    assert!(sol_cooler.neutral_plane_height_m > 0.45 * 2.1);
    assert!(sol_cooler.neutral_plane_height_m < 0.50 * 2.1);

    // 2. Walk-in freezer (0 F = -17.78 C, 85% RH): stronger buoyancy + frost fusion load.
    let freezer = MoistAirState::new(-17.78 + C_TO_K, 0.85);
    let sol_freezer = solve_gosney_olama_infiltration(door, kitchen, freezer).unwrap();
    assert_eq!(
        sol_freezer.mass_flow_in_kg_s,
        sol_freezer.mass_flow_out_kg_s
    );
    assert!(sol_freezer.mass_flow_in_kg_s > sol_cooler.mass_flow_in_kg_s);
    assert!(sol_freezer.total_infiltration_power_w > 2.0 * sol_cooler.total_infiltration_power_w);
    assert!(
        (60_000.0..=85_000.0).contains(&sol_freezer.total_infiltration_power_w),
        "freezer peak infiltration {} W outside expected 60-85 kW range",
        sol_freezer.total_infiltration_power_w
    );
    // Moisture freezes onto the evaporator coil, adding positive frost fusion load.
    assert!(sol_freezer.moisture_infiltration_kg_s > 0.005);
    assert!(sol_freezer.frost_fusion_power_w > 1_500.0);
    assert!(
        (sol_freezer.total_refrigeration_load_w
            - (sol_freezer.total_infiltration_power_w + sol_freezer.frost_fusion_power_w))
            .abs()
            < 1e-9
    );

    // Ice sublimation pressure sanity at 0 F (-17.78 C): NIST ~127.9 Pa.
    let p_ice = saturation_vapor_pressure_moist_air_pa(-17.78 + C_TO_K).unwrap();
    assert!((p_ice - 127.9).abs() < 1.5, "p_ice(0 F)={p_ice}");
}

#[test]
fn gosney_olama_strip_curtain_open_fraction_zero_flow_and_altitude_scaling() {
    let kitchen = MoistAirState::new(26.0 + C_TO_K, 0.55);
    let cooler = MoistAirState::new(3.0 + C_TO_K, 0.85);

    // Explicit curtain transmission (0.25 = 75% effective PVC strip curtain) scales linearly.
    let bare =
        solve_gosney_olama_infiltration(DoorwaySpec::gosney_olama(1.0, 2.1), kitchen, cooler)
            .unwrap();
    let curtained = solve_gosney_olama_infiltration(
        DoorwaySpec::gosney_olama(1.0, 2.1).with_curtain_transmission(0.25),
        kitchen,
        cooler,
    )
    .unwrap();
    assert!((curtained.mass_flow_in_kg_s - 0.25 * bare.mass_flow_in_kg_s).abs() < 1e-13);
    assert!(
        (curtained.total_infiltration_power_w - 0.25 * bare.total_infiltration_power_w).abs()
            < 1e-10
    );

    // Door closed (open_fraction == 0.0) gives exact zero mass and heat flow.
    let closed = solve_gosney_olama_infiltration(
        DoorwaySpec::gosney_olama(1.0, 2.1).with_open_fraction(0.0),
        kitchen,
        cooler,
    )
    .unwrap();
    assert_eq!(closed.mass_flow_in_kg_s, 0.0);
    assert_eq!(closed.total_infiltration_power_w, 0.0);

    // Equal density limit (rho_in == rho_out) gives exact zero flow and mid-height neutral plane.
    let eq = solve_gosney_olama_infiltration(DoorwaySpec::gosney_olama(1.0, 2.1), kitchen, kitchen)
        .unwrap();
    assert_eq!(eq.direction, InfiltrationDirection::Zero);
    assert_eq!(eq.mass_flow_in_kg_s, 0.0);
    assert_eq!(eq.mass_flow_out_kg_s, 0.0);
    assert_eq!(eq.total_infiltration_power_w, 0.0);
    assert!((eq.neutral_plane_height_m - 1.05).abs() < 1e-12);

    // Hot oven door (enclosure hotter/lighter than ambient) reverses direction cleanly.
    let oven = MoistAirState::new(200.0 + C_TO_K, 0.02);
    let sol_oven =
        solve_gosney_olama_infiltration(DoorwaySpec::gosney_olama(0.6, 0.7), kitchen, oven)
            .unwrap();
    assert_eq!(
        sol_oven.direction,
        InfiltrationDirection::CoolBottomInHotTopOut
    );
    assert_eq!(sol_oven.mass_flow_in_kg_s, sol_oven.mass_flow_out_kg_s);
    assert!(sol_oven.total_infiltration_power_w < 0.0);

    // Denver altitude (83.5 kPa) reduces air density and infiltration mass flow proportionally.
    let denver = solve_gosney_olama_infiltration(
        DoorwaySpec::gosney_olama(1.0, 2.1).with_barometric_pressure_pa(83_500.0),
        kitchen,
        cooler,
    )
    .unwrap();
    assert!(denver.mass_flow_in_kg_s < 0.86 * bare.mass_flow_in_kg_s);
}

#[test]
fn heskestad_plume_obeys_exact_qc_one_third_and_height_five_thirds_scaling() {
    let base = HeskestadPlumeInputs::cooking_surface(8_000.0, 4_000.0, 0.60, 1.0, 25.0 + C_TO_K);
    let p1 = evaluate_heskestad_plume(base).unwrap();

    // Virtual origin for non-flaming cooking surface: z_0 = -1.02 * D_h.
    assert!((p1.virtual_origin_m - (-1.02 * 0.60)).abs() < 1e-12);
    assert!((p1.effective_height_m - (1.0 - p1.virtual_origin_m)).abs() < 1e-12);

    // 1. Exact Q_c^(1/3) scaling for entrainment mass flow and centerline velocity,
    //    and Q_c^(2/3) scaling for centerline temperature rise.
    let mut doubled_q = base;
    doubled_q.convective_heat_rate_w = 8.0 * base.convective_heat_rate_w; // 8^(1/3) = 2.0 exactly!
    let p_q8 = evaluate_heskestad_plume(doubled_q).unwrap();
    assert!((p_q8.entrainment_mass_flow_kg_s / p1.entrainment_mass_flow_kg_s - 2.0).abs() < 1e-12);
    assert!((p_q8.centerline_velocity_m_s / p1.centerline_velocity_m_s - 2.0).abs() < 1e-12);
    assert!(
        (p_q8.centerline_temperature_rise_k / p1.centerline_temperature_rise_k - 4.0).abs() < 1e-12
    );

    // 2. Exact (z - z_0)^(5/3) scaling for entrainment mass flow, (z - z_0)^(-1/3) for u_c,
    //    and (z - z_0)^(-5/3) for Delta_T_c.
    let target_z_eff = 2.0 * p1.effective_height_m;
    let mut doubled_z = base;
    doubled_z.height_above_appliance_m = p1.virtual_origin_m + target_z_eff;
    let p_z2 = evaluate_heskestad_plume(doubled_z).unwrap();
    let expected_5_3 = 2.0_f64.powf(5.0 / 3.0);
    let expected_neg_1_3 = 2.0_f64.powf(-1.0 / 3.0);
    assert!(
        (p_z2.entrainment_mass_flow_kg_s / p1.entrainment_mass_flow_kg_s - expected_5_3).abs()
            < 1e-12
    );
    assert!(
        (p_z2.centerline_velocity_m_s / p1.centerline_velocity_m_s - expected_neg_1_3).abs()
            < 1e-12
    );
    assert!(
        (p_z2.centerline_temperature_rise_k / p1.centerline_temperature_rise_k
            - 1.0 / expected_5_3)
            .abs()
            < 1e-12
    );

    // 3. Flaming Heskestad mode (charbroiler) computes higher virtual origin than non-flaming.
    let flaming = base.with_virtual_origin_mode(VirtualOriginMode::FlamingHeskestad {
        total_heat_rate_w: 15_000.0,
    });
    let pf = evaluate_heskestad_plume(flaming).unwrap();
    assert!(pf.virtual_origin_m > p1.virtual_origin_m);
}

#[test]
fn hood_capture_monotonic_transition_crossdraft_collapse_heat_conservation_and_mua() {
    // Heavy-duty charbroiler: 12 kW convective + 10 kW radiant, 0.75 m hydraulic diameter.
    let appliance =
        HeskestadPlumeInputs::cooking_surface(12_000.0, 10_000.0, 0.75, 1.10, 28.0 + C_TO_K);
    let open_hood = HoodGeometry::standard_type_i(1.10, 1.80, 1.20, 0.15, 0.0);
    let paneled_hood = HoodGeometry::standard_type_i(1.10, 1.80, 1.20, 0.15, 1.0);

    let baseline = evaluate_hood_capture(
        appliance,
        open_hood,
        HoodOperatingPoint {
            exhaust_volume_flow_m3_s: 0.0,
            mua_volume_flow_m3_s: 0.0,
            crossdraft_velocity_m_s: 0.0,
            envelope_leakage_area_m2: Some(0.15),
        },
    )
    .unwrap();
    assert_eq!(baseline.capture_efficiency, 0.0);
    assert_eq!(baseline.captured_convective_power_w, 0.0);
    assert!((baseline.total_room_heat_load_w - 22_000.0).abs() < 1e-9);

    let v_req = baseline.required_exhaust_volume_flow_m3_s;
    assert!(v_req > 0.2);

    // Strictly monotonic C&C transition across V_hood / V_req = 0.25, 0.5, 1.0, 1.5, 2.5.
    let mut prev_eta = 0.0;
    for mult in [0.25, 0.5, 1.0, 1.5, 2.5] {
        let v_hood = mult * v_req;
        let sol = evaluate_hood_capture(
            appliance,
            open_hood,
            HoodOperatingPoint {
                exhaust_volume_flow_m3_s: v_hood,
                mua_volume_flow_m3_s: 0.85 * v_hood,
                crossdraft_velocity_m_s: 0.0,
                envelope_leakage_area_m2: Some(0.25),
            },
        )
        .unwrap();
        assert!(sol.capture_efficiency > prev_eta);
        assert!(sol.capture_efficiency <= 1.0);
        // Mass conservation bound: never captures more than V_hood / V_req when starved.
        assert!(sol.capture_efficiency <= mult + 1e-12);
        // Exact total energy conservation: captured + room == Q_c + Q_r.
        let energy_sum = sol.captured_convective_power_w + sol.total_room_heat_load_w;
        assert!((energy_sum - 22_000.0).abs() < 1e-9);
        // Radiant heat ALWAYS enters kitchen room load regardless of exhaust CFM!
        assert!(sol.total_room_heat_load_w >= 10_000.0 - 1e-9);
        prev_eta = sol.capture_efficiency;
    }
    assert!(prev_eta > 0.98);

    // Full side panels reduce required exhaust CFM vs open canopy.
    let with_panels = evaluate_hood_capture(
        appliance,
        paneled_hood,
        HoodOperatingPoint {
            exhaust_volume_flow_m3_s: v_req,
            mua_volume_flow_m3_s: 0.85 * v_req,
            crossdraft_velocity_m_s: 0.0,
            envelope_leakage_area_m2: None,
        },
    )
    .unwrap();
    assert!(with_panels.required_exhaust_volume_flow_m3_s < v_req);
    assert!(with_panels.capture_efficiency > 0.88);

    // High cross-draft collapses capture efficiency and spikes room spilled load.
    let calm = evaluate_hood_capture(
        appliance,
        open_hood,
        HoodOperatingPoint {
            exhaust_volume_flow_m3_s: 1.2 * v_req,
            mua_volume_flow_m3_s: 1.0 * v_req,
            crossdraft_velocity_m_s: 0.0,
            envelope_leakage_area_m2: Some(0.20),
        },
    )
    .unwrap();
    let crossdraft = evaluate_hood_capture(
        appliance,
        open_hood,
        HoodOperatingPoint {
            exhaust_volume_flow_m3_s: 1.2 * v_req,
            mua_volume_flow_m3_s: 1.0 * v_req,
            crossdraft_velocity_m_s: 1.5,
            envelope_leakage_area_m2: Some(0.20),
        },
    )
    .unwrap();
    assert!(crossdraft.capture_efficiency < calm.capture_efficiency - 0.15);
    assert!(crossdraft.spilled_convective_power_w > calm.spilled_convective_power_w);

    // MUA deficit depressurizes kitchen and triggers backdraft warning.
    let starved_mua = evaluate_hood_capture(
        appliance,
        open_hood,
        HoodOperatingPoint {
            exhaust_volume_flow_m3_s: 1.5,
            mua_volume_flow_m3_s: 0.5,
            crossdraft_velocity_m_s: 0.0,
            envelope_leakage_area_m2: Some(0.15),
        },
    )
    .unwrap();
    assert!(starved_mua.mua_deficit_m3_s > 0.99);
    assert!(starved_mua.kitchen_pressure_deficit_pa.unwrap() > 5.0);
    assert!(starved_mua.negative_pressure_backdraft_warning);
}

#[test]
fn baffle_grease_capture_stokes_monotonicity_cutpoint_and_mass_conservation() {
    let filter = BaffleFilterSpec::new(0.020, 0.35, 2.0);
    let mdot_in = 1.5e-4; // 0.15 g/s charbroiler grease aerosol

    // Monotonicity with droplet diameter (1 um smoke -> 5 um -> 10 um -> 20 um mist).
    let mut prev_eta = -1.0;
    let mut prev_st = -1.0;
    for d_um in [1.0, 5.0, 10.0, 20.0] {
        let sol = evaluate_baffle_grease_capture(
            filter,
            GreaseAerosolSpec::new(d_um * 1e-6, 915.0, 6.0, 350.0, mdot_in),
        )
        .unwrap();
        assert!(sol.stokes_number > prev_st);
        assert!(sol.capture_efficiency > prev_eta);
        assert!(sol.cunningham_slip > 1.0);
        // Exact grease mass conservation.
        assert!(
            (sol.deposited_grease_kg_s + sol.duct_penetrating_grease_kg_s - mdot_in).abs() < 1e-18
        );
        prev_st = sol.stokes_number;
        prev_eta = sol.capture_efficiency;
    }

    // Zero slot velocity yields zero Stokes number and zero inertial capture.
    let zero_v = evaluate_baffle_grease_capture(
        filter,
        GreaseAerosolSpec::new(10e-6, 915.0, 0.0, 350.0, mdot_in),
    )
    .unwrap();
    assert_eq!(zero_v.stokes_number, 0.0);
    assert_eq!(zero_v.capture_efficiency, 0.0);
    assert_eq!(zero_v.deposited_grease_kg_s, 0.0);
    assert_eq!(zero_v.duct_penetrating_grease_kg_s, mdot_in);

    // Monotonicity with slot velocity and exact 50% capture when St == St_50.
    let slow = evaluate_baffle_grease_capture(
        filter,
        GreaseAerosolSpec::new(10e-6, 915.0, 2.0, 350.0, mdot_in),
    )
    .unwrap();
    let fast = evaluate_baffle_grease_capture(
        filter,
        GreaseAerosolSpec::new(10e-6, 915.0, 8.0, 350.0, mdot_in),
    )
    .unwrap();
    assert!(fast.capture_efficiency > slow.capture_efficiency);

    // Exact cut-point verification: set St_50 = observed St -> eta == 0.50 exactly.
    let cut_filter = BaffleFilterSpec::new(0.020, fast.stokes_number, 2.0);
    let at_cut = evaluate_baffle_grease_capture(
        cut_filter,
        GreaseAerosolSpec::new(10e-6, 915.0, 8.0, 350.0, mdot_in),
    )
    .unwrap();
    assert!((at_cut.capture_efficiency - 0.5).abs() < 1e-15);
}

#[test]
fn planted_negative_domain_refusals_for_opening_and_hood_plume() {
    let good_door = DoorwaySpec::gosney_olama(1.0, 2.1);
    let good_amb = MoistAirState::new(300.0, 0.5);
    let good_enc = MoistAirState::new(276.0, 0.85);

    // Opening geometry/factor/psychrometric refusals.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            solve_gosney_olama_infiltration(
                DoorwaySpec::gosney_olama(bad, 2.1),
                good_amb,
                good_enc
            ),
            Err(OpeningError::InvalidGeometry {
                field: "width_m",
                ..
            })
        ));
        assert!(matches!(
            solve_gosney_olama_infiltration(
                DoorwaySpec::gosney_olama(1.0, bad),
                good_amb,
                good_enc
            ),
            Err(OpeningError::InvalidGeometry {
                field: "height_m",
                ..
            })
        ));
        assert!(matches!(
            solve_gosney_olama_infiltration(
                good_door.with_discharge_coefficient(bad),
                good_amb,
                good_enc
            ),
            Err(OpeningError::InvalidGeometry {
                field: "discharge_coefficient",
                ..
            })
        ));
        assert!(matches!(
            solve_gosney_olama_infiltration(good_door, MoistAirState::new(bad, 0.5), good_enc),
            Err(OpeningError::InvalidTemperature { .. })
        ));
    }
    assert!(matches!(
        solve_gosney_olama_infiltration(
            good_door.with_discharge_coefficient(1.1),
            good_amb,
            good_enc
        ),
        Err(OpeningError::InvalidGeometry {
            field: "discharge_coefficient",
            ..
        })
    ));
    assert!(matches!(
        solve_gosney_olama_infiltration(
            good_door.with_curtain_transmission(-0.1),
            good_amb,
            good_enc
        ),
        Err(OpeningError::InvalidFactor {
            field: "curtain_transmission",
            ..
        })
    ));
    assert!(matches!(
        solve_gosney_olama_infiltration(good_door, MoistAirState::new(300.0, 1.05), good_enc),
        Err(OpeningError::InvalidRelativeHumidity { .. })
    ));

    // Plume / hood / baffle refusals.
    let good_plume = HeskestadPlumeInputs::cooking_surface(5_000.0, 2_000.0, 0.5, 1.0, 298.0);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut p = good_plume;
        p.height_above_appliance_m = bad;
        assert!(matches!(
            evaluate_heskestad_plume(p),
            Err(HoodPlumeError::InvalidInput {
                field: "height_above_appliance_m",
                ..
            })
        ));
        let mut p2 = good_plume;
        p2.hydraulic_diameter_m = bad;
        assert!(matches!(
            evaluate_heskestad_plume(p2),
            Err(HoodPlumeError::InvalidInput {
                field: "hydraulic_diameter_m",
                ..
            })
        ));
        let mut p3 = good_plume;
        p3.ambient_temperature_k = bad;
        assert!(matches!(
            evaluate_heskestad_plume(p3),
            Err(HoodPlumeError::InvalidInput {
                field: "ambient_temperature_k",
                ..
            })
        ));
    }
    // Evaluation below explicit virtual origin refused.
    assert!(matches!(
        evaluate_heskestad_plume(
            good_plume.with_virtual_origin_mode(VirtualOriginMode::ExplicitMeters(1.2))
        ),
        Err(HoodPlumeError::BelowVirtualOrigin { .. })
    ));

    // Negative exhaust / MUA / crossdraft / invalid leakage area refused.
    let hood = HoodGeometry::standard_type_i(1.0, 1.5, 1.0, 0.15, 0.5);
    assert!(matches!(
        evaluate_hood_capture(
            good_plume,
            hood,
            HoodOperatingPoint {
                exhaust_volume_flow_m3_s: -0.1,
                mua_volume_flow_m3_s: 0.5,
                crossdraft_velocity_m_s: 0.0,
                envelope_leakage_area_m2: None,
            }
        ),
        Err(HoodPlumeError::InvalidInput {
            field: "exhaust_volume_flow_m3_s",
            ..
        })
    ));
    assert!(matches!(
        evaluate_hood_capture(
            good_plume,
            hood,
            HoodOperatingPoint {
                exhaust_volume_flow_m3_s: 0.5,
                mua_volume_flow_m3_s: 0.5,
                crossdraft_velocity_m_s: 0.0,
                envelope_leakage_area_m2: Some(0.0),
            }
        ),
        Err(HoodPlumeError::InvalidInput {
            field: "envelope_leakage_area_m2",
            ..
        })
    ));

    // Invalid baffle filter / aerosol inputs refused.
    let filter = BaffleFilterSpec::new(0.02, 0.35, 2.0);
    assert!(matches!(
        evaluate_baffle_grease_capture(
            filter,
            GreaseAerosolSpec::new(0.0, 915.0, 5.0, 350.0, 1e-4)
        ),
        Err(HoodPlumeError::InvalidInput {
            field: "particle_diameter_m",
            ..
        })
    ));
    assert!(matches!(
        evaluate_baffle_grease_capture(
            BaffleFilterSpec::new(0.02, 0.0, 2.0),
            GreaseAerosolSpec::new(10e-6, 915.0, 5.0, 350.0, 1e-4)
        ),
        Err(HoodPlumeError::InvalidInput {
            field: "critical_stokes_50",
            ..
        })
    ));
}

#[cfg(feature = "psychrometrics")]
#[test]
fn mixed_psychrometric_observations_drive_doorway_exchange_on_a_moist_mass_basis() {
    use fs_airflow::opening::solve_gosney_olama_with_psychrometrics;
    use fs_thermochem::psychrometrics::{Mode, Spec, state};

    let pressure = 82_000.0;
    let door = DoorwaySpec::gosney_olama(1.0, 2.1).with_barometric_pressure_pa(pressure);
    let warm = state(Mode::IdealGasHw, pressure, 303.15, 293.15, Spec::TTwb).unwrap();
    let cold = state(Mode::IdealGasHw, pressure, 263.15, 0.65, Spec::TPhi).unwrap();
    let solution = solve_gosney_olama_with_psychrometrics(
        door,
        (Spec::TTwb, 303.15, 293.15),
        (Spec::TW, cold.temperature_k, cold.humidity_ratio),
    )
    .unwrap();
    assert_eq!(solution.mode, Mode::IdealGasHw);
    let sol = solution.exchange;
    let rho_warm = (1.0 + warm.humidity_ratio) / warm.specific_volume_m3_per_kg_dry_air;
    let rho_cold = (1.0 + cold.humidity_ratio) / cold.specific_volume_m3_per_kg_dry_air;
    let mass_flow = sol.mass_flow_in_kg_s;
    assert!(mass_flow > 0.0);
    assert_eq!(mass_flow, sol.mass_flow_out_kg_s);
    assert!((sol.volume_flow_in_m3_s * rho_warm - mass_flow).abs() < 1.0e-10);
    assert!((sol.volume_flow_out_m3_s * rho_cold - mass_flow).abs() < 1.0e-10);
    let heat = mass_flow * (warm.enthalpy_j_per_kg_dry_air / (1.0 + warm.humidity_ratio)
        - cold.enthalpy_j_per_kg_dry_air / (1.0 + cold.humidity_ratio));
    assert!((sol.total_infiltration_power_w - heat).abs() < 1.0e-6);
    assert!((sol.sensible_infiltration_power_w + sol.latent_infiltration_power_w - heat).abs() < 1.0e-6);
    assert!(sol.frost_fusion_power_w > 0.0);
}

#[cfg(feature = "psychrometrics")]
#[test]
fn psychrometric_doorway_names_the_side_of_an_inconsistent_measurement() {
    use fs_airflow::opening::{PsychrometricOpeningError, solve_gosney_olama_with_psychrometrics};
    use fs_thermochem::psychrometrics::Spec;

    let error = solve_gosney_olama_with_psychrometrics(
        DoorwaySpec::gosney_olama(1.0, 2.1),
        (Spec::TPhi, 298.15, 0.4),
        (Spec::TTdp, 278.15, 290.15),
    )
    .unwrap_err();
    assert!(matches!(error, PsychrometricOpeningError::AirState { side: "enclosure", .. }));
}

/// The model's `V_req` is the 2^(-1/k) plume-heat capture point, not a no-spill flow
/// (frankensim-jm0o9.1.8): at `V_hood = V_req` the efficiency is `2^(-1/k)` unrounded, for the
/// default sharpness and two others, and it is still short of 1 at twice `V_req`.
#[test]
fn capture_efficiency_at_the_required_flow_is_two_to_the_minus_one_over_k() {
    let appliance =
        HeskestadPlumeInputs::cooking_surface(3_500.0, 2_900.0, 0.73, 1.04, 25.5 + C_TO_K);
    let calm = |v: f64| HoodOperatingPoint {
        exhaust_volume_flow_m3_s: v,
        mua_volume_flow_m3_s: 0.0,
        crossdraft_velocity_m_s: 0.0,
        envelope_leakage_area_m2: None,
    };
    let default_hood = HoodGeometry::standard_type_i(1.04, 1.52, 1.22, 0.15, 0.0);
    assert_eq!(
        default_hood.capture_transition_sharpness.to_bits(),
        4.0_f64.to_bits()
    );
    for k in [4.0, 2.0, 8.0] {
        let hood = HoodGeometry {
            capture_transition_sharpness: k,
            ..default_hood
        };
        let v_req = evaluate_hood_capture(appliance, hood, calm(0.0))
            .unwrap()
            .required_exhaust_volume_flow_m3_s;
        let at = evaluate_hood_capture(appliance, hood, calm(v_req)).unwrap();
        assert!((at.capture_ratio - 1.0).abs() < 1e-12);
        let expected = 2_f64.powf(-1.0 / k);
        assert!(
            (at.capture_efficiency - expected).abs() < 1e-9,
            "k = {k}: efficiency {} at V_req, expected {expected}",
            at.capture_efficiency
        );
        let twice = evaluate_hood_capture(appliance, hood, calm(2.0 * v_req)).unwrap();
        assert!(twice.capture_efficiency < 1.0 && twice.capture_efficiency > expected);
    }
    let at_default = {
        let v_req = evaluate_hood_capture(appliance, default_hood, calm(0.0))
            .unwrap()
            .required_exhaust_volume_flow_m3_s;
        evaluate_hood_capture(appliance, default_hood, calm(v_req))
            .unwrap()
            .capture_efficiency
    };
    assert!((at_default - 0.840_896_415_253_714_5).abs() < 1e-9);
}
