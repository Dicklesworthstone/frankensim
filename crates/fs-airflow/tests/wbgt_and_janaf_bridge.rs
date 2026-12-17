//! Positive benchmark and planted-negative verification for:
//! 1. Indoor WBGT coupled radiation–convection–evaporation kernel (`fs_airflow::wbgt`).
//! 2. TwoZone JANAF-298.15K energy-gauge bridge (`fs_airflow::compartment`, under
//!    `compartment-fire`).

use fs_airflow::wbgt::{
    STANDARD_ATMOSPHERE_PA, WbgtError, WbgtGeometry, WbgtInputs,
    saturation_vapor_pressure_water_pa, solve_indoor_wbgt, solve_indoor_wbgt_with_geometry,
};

const C_TO_K: f64 = 273.15;

#[test]
fn g3_sensible_heat_conserves_vapor_at_both_stations() {
    for pressure in [65_000.0, 83_500.0, STANDARD_ATMOSPHERE_PA] {
        for rh in [0.0, 0.15, 0.5, 1.0] {
            let inlet =
                WbgtInputs::new(303.15, rh, 310.0, 0.22).with_barometric_pressure_pa(pressure);
            assert_eq!(inlet.after_sensible_heating(303.15).unwrap(), inlet);
            let ambient = solve_indoor_wbgt(inlet).unwrap();
            for local_k in [303.35, 327.15, 337.15] {
                let heated = inlet.after_sensible_heating(local_k).unwrap();
                assert_eq!(heated.barometric_pressure_pa, pressure);
                assert!(rh == 0.0 || heated.relative_humidity < rh);
                let station = solve_indoor_wbgt(heated).unwrap();
                // At fixed p, W = (M_water / M_air) * e / (p - e).
                let ratio = |e: f64| e / (pressure - e);
                assert!(
                    (ratio(station.ambient_vapor_pressure_pa)
                        - ratio(ambient.ambient_vapor_pressure_pa))
                    .abs()
                        < 1e-14
                );
                match (station.dew_point_k, ambient.dew_point_k) {
                    (Some(a), Some(b)) => assert!((a - b).abs() < 1e-9),
                    (None, None) => assert_eq!(rh, 0.0),
                    _ => panic!("sensible heat changed the presence of water vapor"),
                }
            }
        }
    }
    let air = WbgtInputs::new(303.15, 0.15, 310.0, 0.22);
    for local_k in [302.15, f64::NAN, 600.1] {
        assert!(air.after_sensible_heating(local_k).is_err());
    }
    assert!(
        WbgtInputs::new(303.15, 1.1, 310.0, 0.22)
            .after_sensible_heating(330.0)
            .is_err()
    );
}

#[test]
fn g1_wbgt_sensors_respond_to_local_air_speed_without_a_temperature_floor() {
    // Heating alone leaves vapor pressure unchanged. A faster flow past
    // the upper sensor reduces radiant loading on its globe and wick.
    let at = |air_k, speed| {
        let inlet = WbgtInputs::new(303.15, 0.15, 318.15, speed);
        solve_indoor_wbgt(inlet.after_sensible_heating(air_k).unwrap()).unwrap()
    };
    let lower = at(303.35, 0.22);
    let upper = at(305.95, 1.1);
    assert!(upper.wbgt_indoor_k < lower.wbgt_indoor_k);
    assert!(at(305.95, 0.22).wbgt_indoor_k > lower.wbgt_indoor_k);
}

#[test]
fn g0_liquid_wick_dew_point_respects_the_cold_limit() {
    let room = 298.15;
    let pressure = saturation_vapor_pressure_water_pa(room).unwrap();
    let floor = saturation_vapor_pressure_water_pa(180.0).unwrap();
    let solve = |pv| solve_indoor_wbgt(WbgtInputs::new(room, pv / pressure, room, 0.5));
    assert!(matches!(
        solve(0.5 * floor),
        Err(WbgtError::OutOfDomain { .. })
    ));
    assert_eq!(solve(0.0).unwrap().dew_point_k, None);
    let cold = saturation_vapor_pressure_water_pa(253.15).unwrap();
    assert!((solve(cold).unwrap().dew_point_k.unwrap() - 253.15).abs() < 1e-10);
}

#[test]
fn wbgt_isothermal_saturated_room_equals_air_temperature_exactly() {
    let t_a = 30.0 + C_TO_K;
    let sol = solve_indoor_wbgt(WbgtInputs::new(t_a, 1.0, t_a, 0.5)).expect("valid isothermal");
    assert!((sol.globe_temperature_k - t_a).abs() < 1e-11);
    assert!((sol.natural_wet_bulb_k - t_a).abs() < 1e-11);
    assert!((sol.psychrometric_wet_bulb_k - t_a).abs() < 1e-11);
    assert!((sol.wbgt_indoor_k - t_a).abs() < 1e-11);
    assert!((sol.dew_point_k.unwrap() - t_a).abs() < 1e-7);
    assert!(sol.globe_residual_w_m2.abs() < 1e-9);
    assert!(sol.wet_bulb_residual_w_m2.abs() < 1e-9);
    assert!(!sol.wick_below_freezing);
}

#[test]
fn wbgt_high_mrt_charbroiler_kitchen_elevates_natural_wet_bulb_and_couples_globe() {
    // Representative commercial charbroiler cookline:
    // T_a = 35 C (95 F), RH = 45%, MRT = 95 C (radiant broiler load), v_a = 0.30 m/s.
    let t_a = 35.0 + C_TO_K;
    let mrt = 95.0 + C_TO_K;
    let inputs = WbgtInputs::new(t_a, 0.45, mrt, 0.30);
    let sol = solve_indoor_wbgt(inputs).expect("charbroiler kitchen WBGT solves");

    // Residuals tight across all three steady sensor balances.
    assert!(sol.globe_residual_w_m2.abs() < 1e-9);
    assert!(sol.wet_bulb_residual_w_m2.abs() < 1e-9);
    assert!(sol.psychrometric_residual_w_m2.abs() < 1e-9);

    // Psychrometric wet-bulb at 35 C / 45% RH lies near 24.6-25.2 C.
    let t_wb_c = sol.psychrometric_wet_bulb_k - C_TO_K;
    assert!(
        (24.0..=26.0).contains(&t_wb_c),
        "psychrometric wet-bulb {t_wb_c:.2} C outside expected 24..26 C band"
    );

    // Crucial Round-2 Physics #10 observables:
    // 1. Unaspirated natural wet-bulb T_nw MUST exceed radiation-free T_wb under high MRT.
    assert!(
        sol.natural_wet_bulb_k > sol.psychrometric_wet_bulb_k + 2.0,
        "high-MRT charbroiler must elevate T_nw ({:.2} C) well above T_wb ({:.2} C)",
        sol.natural_wet_bulb_k - C_TO_K,
        t_wb_c
    );
    // 2. 150 mm globe T_g sits strictly between T_a and MRT (convection cools it below MRT).
    assert!(
        sol.globe_temperature_k > t_a + 10.0 && sol.globe_temperature_k < mrt - 10.0,
        "globe T_g ({:.2} C) must sit strictly between T_a (35 C) and MRT (95 C)",
        sol.globe_temperature_k - C_TO_K
    );
    // 3. Exact ISO 7243 indoor WBGT weighting.
    let expected_wbgt = 0.7 * sol.natural_wet_bulb_k + 0.3 * sol.globe_temperature_k;
    assert!((sol.wbgt_indoor_k - expected_wbgt).abs() < 1e-12);
    // Naive uncoupled formula (0.7 * T_wb + 0.3 * MRT) disagrees materially from physical WBGT.
    let naive_wbgt = 0.7 * sol.psychrometric_wet_bulb_k + 0.3 * mrt;
    assert!((sol.wbgt_indoor_k - naive_wbgt).abs() > 2.0);
}

#[test]
fn wbgt_air_speed_monotonicity_stagnant_air_and_altitude_pressure() {
    let t_a = 35.0 + C_TO_K;
    let mrt = 85.0 + C_TO_K;

    // Stagnant air (v_a = 0.0 m/s) solves smoothly via natural convection with zero NaN.
    let still = solve_indoor_wbgt(WbgtInputs::new(t_a, 0.40, mrt, 0.0)).expect("stagnant air");
    let gentle = solve_indoor_wbgt(WbgtInputs::new(t_a, 0.40, mrt, 0.5)).expect("gentle breeze");
    let brisk = solve_indoor_wbgt(WbgtInputs::new(t_a, 0.40, mrt, 2.5)).expect("brisk air");

    assert!(still.globe_convective_htc_w_m2_k > 0.0);
    assert!(still.wick_convective_htc_w_m2_k > 0.0);
    // Higher air speed increases convective coupling to T_a, pulling both T_g and T_nw down
    // toward air/psychrometric equilibrium when MRT > T_a.
    assert!(still.globe_temperature_k > gentle.globe_temperature_k);
    assert!(gentle.globe_temperature_k > brisk.globe_temperature_k);
    assert!(still.natural_wet_bulb_k > gentle.natural_wet_bulb_k);
    assert!(gentle.natural_wet_bulb_k > brisk.natural_wet_bulb_k);

    // Dry air (RH = 0.0) has no dew point and solves cleanly.
    let bone_dry = solve_indoor_wbgt(WbgtInputs::new(30.0 + C_TO_K, 0.0, 30.0 + C_TO_K, 0.5))
        .expect("zero RH solves");
    assert_eq!(bone_dry.dew_point_k, None);
    assert!(bone_dry.natural_wet_bulb_k < 15.0 + C_TO_K);

    // Denver altitude (~83.5 kPa) lowers psychrometric wet-bulb vs sea level at same (T_a, RH)
    // because reduced barometric pressure increases evaporation driving ratio e_s / P_atm.
    let sea_level = solve_indoor_wbgt(WbgtInputs::new(35.0 + C_TO_K, 0.30, 35.0 + C_TO_K, 0.5))
        .expect("sea level");
    let denver = solve_indoor_wbgt(
        WbgtInputs::new(35.0 + C_TO_K, 0.30, 35.0 + C_TO_K, 0.5)
            .with_barometric_pressure_pa(83_500.0),
    )
    .expect("Denver altitude");
    assert!(denver.psychrometric_wet_bulb_k < sea_level.psychrometric_wet_bulb_k);

    // IAPWS-95 saturation vapor pressure sanity checks at 25 C and 100 C.
    let p_25c = saturation_vapor_pressure_water_pa(25.0 + C_TO_K).unwrap();
    let p_100c = saturation_vapor_pressure_water_pa(373.124).unwrap();
    assert!((p_25c - 3169.8).abs() < 2.0, "p_sat(25 C)={p_25c}");
    assert!(
        (p_100c - STANDARD_ATMOSPHERE_PA).abs() < 15.0,
        "p_sat(373.124 K)={p_100c}"
    );
}

#[test]
fn wbgt_planted_negative_domain_and_geometry_refusals() {
    let base = WbgtInputs::new(300.0, 0.5, 310.0, 0.4);

    // RH outside [0, 1] or non-finite refused.
    for bad_rh in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        let err = solve_indoor_wbgt(WbgtInputs {
            relative_humidity: bad_rh,
            ..base
        })
        .expect_err("bad RH must refuse");
        assert!(matches!(err, WbgtError::InvalidRelativeHumidity { .. }));
    }

    // Air speed < 0 or non-finite refused.
    for bad_v in [-0.1, f64::NAN, f64::INFINITY] {
        let err = solve_indoor_wbgt(WbgtInputs {
            air_speed_m_s: bad_v,
            ..base
        })
        .expect_err("bad air speed must refuse");
        assert!(matches!(err, WbgtError::InvalidAirSpeed { .. }));
    }

    // Air temperature <= 0 or non-finite refused.
    for bad_t in [0.0, -50.0, f64::NAN, f64::INFINITY] {
        let err = solve_indoor_wbgt(WbgtInputs {
            air_temperature_k: bad_t,
            ..base
        })
        .expect_err("bad T_a must refuse");
        assert!(matches!(err, WbgtError::InvalidAirTemperature { .. }));
    }

    // MRT <= 0 or non-finite refused.
    for bad_mrt in [0.0, -10.0, f64::NAN, f64::INFINITY] {
        let err = solve_indoor_wbgt(WbgtInputs {
            mean_radiant_temperature_k: bad_mrt,
            ..base
        })
        .expect_err("bad MRT must refuse");
        assert!(matches!(
            err,
            WbgtError::InvalidMeanRadiantTemperature { .. }
        ));
    }

    // Invalid barometric pressure refused.
    assert!(matches!(
        solve_indoor_wbgt(base.with_barometric_pressure_pa(0.0)),
        Err(WbgtError::InvalidBarometricPressure { .. })
    ));

    // Boiling ambient (100% RH at 105 C, 1 atm) refused.
    assert!(matches!(
        solve_indoor_wbgt(WbgtInputs::new(105.0 + C_TO_K, 1.0, 105.0 + C_TO_K, 0.5)),
        Err(WbgtError::AmbientAtOrAboveBoiling { .. })
    ));

    // Invalid sensor geometry refused.
    assert!(matches!(
        solve_indoor_wbgt_with_geometry(
            base,
            WbgtGeometry {
                globe_diameter_m: 0.0,
                ..WbgtGeometry::default()
            }
        ),
        Err(WbgtError::InvalidGeometry { .. })
    ));
    assert!(matches!(
        solve_indoor_wbgt_with_geometry(
            base,
            WbgtGeometry {
                wick_emissivity: 1.2,
                ..WbgtGeometry::default()
            }
        ),
        Err(WbgtError::InvalidGeometry { .. })
    ));
}

#[cfg(feature = "compartment-fire")]
mod janaf_bridge_tests {
    use fs_airflow::compartment::{
        NetworkError, janaf_layer_rates, janaf_to_referenced_energy_rate_w,
        layer_janaf_specific_enthalpy_j_kg, layer_physical_internal_energy_j,
        physical_internal_energy_j, referenced_to_janaf_energy_rate_w,
    };
    use fs_evidence::ValidityDomain;
    use fs_gas::multicomponent::compartment::{Layer, LayerRates, TwoZone, ZoneSolve};
    use fs_gas::multicomponent::{CaloricDomain, MixtureGas};
    use fs_matdb::{ConstitutiveModelCard, InitialStatePolicy, LawId, LawParameter, Provenance};
    use fs_qty::{Area, Length, MassFlowRate, MolarMass, Pressure, Temperature, Time};
    use fs_thermochem::equilibrium::composition::IdealGasEquilibriumV1;
    use fs_thermochem::{
        ChargeVector, ElementId, ElementalMatrix, ElementalReferenceIdV1, Nasa9RegionV1,
        Nasa9StandardStateModelV1, ReferenceEquationOfStateV1, SpeciesId,
        StandardStateConventionV1, StandardStatePhaseV1, required_nasa9_parameter_dims,
    };

    fn nasa_species(
        name: &str,
        molar_mass_kg_mol: f64,
        cp_over_r: f64,
        a8_formation_k: f64,
    ) -> Nasa9StandardStateModelV1 {
        let coefficients = [0.0, 0.0, cp_over_r, 0.0, 0.0, 0.0, 0.0, a8_formation_k, 0.0];
        let mut parameters = std::collections::BTreeMap::new();
        for ((key, dims), value) in required_nasa9_parameter_dims()
            .into_iter()
            .take(9)
            .zip(coefficients)
        {
            parameters.insert(key.into(), LawParameter { value, dims });
        }
        parameters.insert(
            "reference_pressure".into(),
            LawParameter {
                value: 100_000.0,
                dims: Pressure::DIMS,
            },
        );
        let card = ConstitutiveModelCard {
            law: LawId("nasa9-standard-state".into()),
            law_version: 1,
            parameters,
            state_schema_version: 0,
            initial_state: InitialStatePolicy::ZeroInternalState,
            validity: ValidityDomain::unconstrained().with("T", 200.0, 2_000.0),
            sources: vec![],
            provenance: Provenance {
                source: "janaf-bridge-test-fixture".into(),
                license: "fixture".into(),
                artifact: None,
            },
        };
        Nasa9StandardStateModelV1::new(
            SpeciesId::new(name).unwrap(),
            MolarMass::new(molar_mass_kg_mol),
            StandardStateConventionV1::new(
                StandardStatePhaseV1::Gas,
                ReferenceEquationOfStateV1::IdealGas,
                Pressure::new(100_000.0),
                ElementalReferenceIdV1::new("janaf-298.15K-formation").unwrap(),
            )
            .unwrap(),
            vec![Nasa9RegionV1::from_card(card).unwrap()],
        )
        .unwrap()
    }

    /// Kitchen-like gas bank with strongly negative H2O formation enthalpy
    /// (~-13.4 MJ/kg, a7 ~ -29_100 K) to expose any unshifted-gauge energy leak.
    /// Species are listed in `IdealGasEquilibriumV1`'s canonical alphabetical order (`[H2O, N2]`).
    fn kitchen_like_gas() -> MixtureGas {
        let models = vec![
            nasa_species("H2O", 0.0180153, 4.04, -29_100.0),
            nasa_species("N2", 0.0280134, 3.5, 0.0),
        ];
        let ids: Vec<_> = models.iter().map(|m| m.species().clone()).collect();
        let bank = IdealGasEquilibriumV1::new(
            ElementalMatrix::new(
                vec![ElementId::new("H").unwrap(), ElementId::new("N").unwrap()],
                ids.clone(),
                vec![vec![2, 0], vec![0, 2]],
            )
            .unwrap(),
            ChargeVector::new(ids, vec![0, 0]).unwrap(),
            models,
        )
        .unwrap();
        MixtureGas::new(
            bank,
            CaloricDomain::new(Temperature::new(200.0), Temperature::new(2_000.0)),
            || false,
        )
        .unwrap()
    }

    #[test]
    fn janaf_gauge_bridge_conserves_physical_energy_exactly_under_steam_injection() {
        let gas = kitchen_like_gas();
        let h2o_idx = gas
            .source()
            .models()
            .iter()
            .position(|m| m.species().as_str() == "H2O")
            .expect("H2O species present");
        let n2_idx = 1 - h2o_idx;
        let mut y_lower = vec![0.0_f64; 2];
        y_lower[h2o_idx] = 0.02;
        y_lower[n2_idx] = 0.98;
        let mut y_upper = vec![0.0_f64; 2];
        y_upper[h2o_idx] = 0.05;
        y_upper[n2_idx] = 0.95;

        let mut zone = TwoZone::new(
            gas.clone(),
            Area::new(20.0),
            Length::new(3.0),
            Length::new(1.5),
            Pressure::new(101_325.0),
            [Temperature::new(298.15), Temperature::new(330.0)],
            [y_lower, y_upper],
            || false,
        )
        .unwrap();

        // Inject 0.01 kg/s of 400 K steam + 2500 W direct sensible heat into upper layer.
        let t_steam = Temperature::new(400.0);
        let mut mdot_species = [0.0_f64; 2];
        mdot_species[h2o_idx] = 0.01_f64;
        let h_steam_abs_j_kg = gas.source().models()[h2o_idx]
            .evaluate_properties(t_steam)
            .unwrap()
            .h()
            .value()
            / gas.source().models()[h2o_idx].molar_mass().value();
        let direct_heat_w = 2_500.0_f64;
        let wire_enthalpy_rate_w = mdot_species[h2o_idx] * h_steam_abs_j_kg + direct_heat_w;

        // Round-trip helper consistency.
        let referenced_rate =
            janaf_to_referenced_energy_rate_w(&gas, &mdot_species, wire_enthalpy_rate_w).unwrap();
        let recovered_wire =
            referenced_to_janaf_energy_rate_w(&gas, &mdot_species, referenced_rate).unwrap();
        assert!((recovered_wire - wire_enthalpy_rate_w).abs() < 1e-9);

        // Verify how large the phantom energy leak would be WITHOUT the bridge (~130 kW!).
        assert!((wire_enthalpy_rate_w - referenced_rate).abs() > 100_000.0);

        let u_before = physical_internal_energy_j(&zone).unwrap();
        let u_lower_before = layer_physical_internal_energy_j(&zone, Layer::Lower).unwrap();
        let u_upper_before = layer_physical_internal_energy_j(&zone, Layer::Upper).unwrap();
        assert!((u_before - (u_lower_before + u_upper_before)).abs() < 1e-6);

        let upper_rates = janaf_layer_rates(&gas, &mdot_species, wire_enthalpy_rate_w).unwrap();
        let dt_s = 2.0_f64;
        zone.advance(
            Time::new(dt_s),
            [LayerRates::default(), upper_rates],
            ZoneSolve::default(),
            || false,
        )
        .expect("TwoZone advances cleanly with bridged JANAF rates");

        let u_after = physical_internal_energy_j(&zone).unwrap();
        let delta_u = u_after - u_before;
        let expected_delta_u = dt_s * wire_enthalpy_rate_w;
        assert!(
            (delta_u - expected_delta_u).abs() < 1e-8 * expected_delta_u.abs().max(1.0),
            "physical internal energy change {delta_u} != dt * wire_rate {expected_delta_u}"
        );

        // Verify outflow specific enthalpy matches TwoZone::carried_rate + referenced_to_janaf.
        let mdot_out = 0.05_f64;
        let carried = zone
            .carried_rate(Layer::Upper, MassFlowRate::new(mdot_out))
            .unwrap();
        let wire_out_w = referenced_to_janaf_energy_rate_w(
            &gas,
            &carried.species_kg_s[..gas.species_count()],
            carried.referenced_energy_w,
        )
        .unwrap();
        let h_specific = layer_janaf_specific_enthalpy_j_kg(&zone, Layer::Upper).unwrap();
        assert!(
            (h_specific * mdot_out - wire_out_w).abs() < 1e-9 * wire_out_w.abs().max(1.0),
            "layer specific enthalpy mismatch: {} vs {}",
            h_specific * mdot_out,
            wire_out_w
        );
    }

    #[test]
    fn janaf_bridge_planted_negative_refusals() {
        let gas = kitchen_like_gas();
        // Mismatched species count refused.
        assert!(matches!(
            janaf_to_referenced_energy_rate_w(&gas, &[0.1], 100.0),
            Err(NetworkError::Invalid(_))
        ));
        // Non-finite rates refused.
        assert!(matches!(
            janaf_to_referenced_energy_rate_w(&gas, &[f64::NAN, 0.0], 100.0),
            Err(NetworkError::Invalid(_))
        ));
        assert!(matches!(
            janaf_to_referenced_energy_rate_w(&gas, &[0.1, 0.0], f64::INFINITY),
            Err(NetworkError::Invalid(_))
        ));

        // Empty upper layer specific enthalpy refused cleanly (no 0/0 NaN).
        let empty_upper_zone = TwoZone::new(
            gas,
            Area::new(10.0),
            Length::new(3.0),
            Length::new(3.0),
            Pressure::new(101_325.0),
            [Temperature::new(300.0), Temperature::new(300.0)],
            [vec![1.0, 0.0], vec![1.0, 0.0]],
            || false,
        )
        .unwrap();
        assert_eq!(
            layer_physical_internal_energy_j(&empty_upper_zone, Layer::Upper).unwrap(),
            0.0
        );
        assert!(matches!(
            layer_janaf_specific_enthalpy_j_kg(&empty_upper_zone, Layer::Upper),
            Err(NetworkError::Invalid(_))
        ));
    }
}
