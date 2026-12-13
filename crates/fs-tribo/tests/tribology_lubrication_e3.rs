//! E3 lubrication ladder verification (`frankensim-ext-tribo-lubrication-e1ob`,
//! `e3.tribology_lubrication`):
//! - 1-D Reynolds inclined-slider analytical closed form vs FV `O(h^2)` convergence (G1)
//! - 1-D journal bearing Full-Sommerfeld closed form + Elrod–Adams mass-conserving cavitation (G1/G2)
//! - Thermal-viscous `fs-matdb` viscosity + Barus pressure-viscosity cards with validity refusals
//! - Continuous Stribeck curve (`Boundary -> Mixed -> Hydrodynamic`) with analytical tangents and
//!   dry-baseline `HeatPartition` / `flash_temperature_candidate` / `DissipationStep` closure
//! - NASA-TP-1342 Hamrock–Dowson point & line EHL correlations with named dimensionless-group refusals
//! - Scuffing / micropitting / pitting gear & bearing surface-damage model cards.

use fs_evidence::ValidityDomain;
use fs_matdb::{
    ClaimSet, InterpolationPolicy, MaterialCard, MaterialStateId, PropertyClaim, PropertyKey,
    PropertyValue, Provenance, QueryPoint, SelectionPolicy, UncertaintyModel,
};
use fs_qty::{Dims, QuantitySpec};
use fs_tribo::{
    FlashTemperatureEstimate, SurfaceThermalProperties,
    lubrication::{
        HamrockDowsonLineInput, HamrockDowsonPointInput, HamrockDowsonValidityBounds,
        JournalBearingSpec, JournalCavitationControls, LoadSharingModelCard, LubricationAuthority,
        LubricationError, LubricationRegime, MixedLubricationInput, ResolvedLubricantState,
        SliderBearingSpec, SurfaceDamageModelCard, evaluate_hamrock_dowson_line,
        evaluate_hamrock_dowson_point, evaluate_mixed_lubrication, slider_closed_form_pressure_pa,
        solve_journal_elrod_adams, solve_journal_full_sommerfeld_closed_form,
        solve_slider_closed_form, solve_slider_fv,
    },
};

const VISCOSITY_DIMS: Dims = Dims([-1, 1, -1, 0, 0, 0]);
const INV_PRESSURE_DIMS: Dims = Dims([1, -1, 2, 0, 0, 0]);
const DENSITY_DIMS: Dims = Dims([-3, 1, 0, 0, 0, 0]);
const TEMPERATURE_DIMS: Dims = Dims([0, 0, 0, 1, 0, 0]);

fn iso_vg46_lubricant_card() -> MaterialCard {
    let valid_t = ValidityDomain::unconstrained().with_quantity(
        "T",
        QuantitySpec::dimensional(TEMPERATURE_DIMS),
        283.0,
        393.0,
    );
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("dynamic_viscosity", VISCOSITY_DIMS),
            value: PropertyValue::Curve {
                abscissa: "T".into(),
                abscissa_dims: TEMPERATURE_DIMS,
                // Realistic ISO VG 46 mineral oil viscosity-temperature curve [Pa s]:
                knots: vec![
                    (283.0, 0.145),
                    (313.0, 0.040),
                    (333.0, 0.020),
                    (353.0, 0.011),
                    (373.0, 0.0068),
                    (393.0, 0.0046),
                ],
                dims: VISCOSITY_DIMS,
            },
            validity: valid_t.clone(),
            interpolation: InterpolationPolicy::LinearInside,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: "ISO-VG-46 mineral gear/bearing oil viscosity card".into(),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("pressure_viscosity_coefficient", INV_PRESSURE_DIMS),
            value: PropertyValue::Scalar {
                value: 2.2e-8,
                dims: INV_PRESSURE_DIMS,
            },
            validity: valid_t.clone(),
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: "ISO-VG-46 Barus alpha".into(),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("density", DENSITY_DIMS),
            value: PropertyValue::Scalar {
                value: 870.0,
                dims: DENSITY_DIMS,
            },
            validity: valid_t,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            uncertainty: UncertaintyModel::Unstated,
            observations: vec![],
            provenance: Provenance {
                source: "ISO-VG-46 density".into(),
                license: "test-only".into(),
                artifact: None,
            },
        })
        .unwrap();
    MaterialCard::assemble(
        MaterialStateId {
            chemistry: "mineral-oil-ISO-VG-46".into(),
            phase: "liquid".into(),
            process: "refined".into(),
            revision: 0,
        },
        claims,
        vec![],
    )
    .unwrap()
}

#[test]
fn g1_1d_reynolds_slider_closed_form_and_fv_convergence() {
    let spec = SliderBearingSpec {
        length_m: 0.06,
        width_m: 0.04,
        inlet_gap_m: 60.0e-6,
        outlet_gap_m: 25.0e-6,
        sliding_speed_m_s: 4.0,
        viscosity_pa_s: 0.035,
        ambient_pressure_pa: 101_325.0,
        minimum_admissible_gap_m: 5.0e-6,
    };
    let exact = solve_slider_closed_form(spec).unwrap();
    assert!(exact.load_n > 100.0 && exact.friction_force_n > 0.0 && exact.volume_flow_m3_s > 0.0);

    // Closed-form peak pressure matches direct pointwise evaluation at peak_pressure_x_m!
    let p_at_peak = slider_closed_form_pressure_pa(spec, exact.peak_pressure_x_m).unwrap();
    let p_rel = ((p_at_peak - spec.ambient_pressure_pa) - exact.peak_gauge_pressure_pa).abs()
        / exact.peak_gauge_pressure_pa;
    assert!(p_rel < 1.0e-12);

    let mut load_errs = Vec::new();
    for n in [16usize, 32, 64, 128] {
        let fv = solve_slider_fv(spec, n, &mut || false).unwrap();
        assert_eq!(fv.authority, LubricationAuthority::DiscretePhysicsEstimate);
        assert!(
            fv.max_cell_flux_defect_m3_s < 1.0e-14,
            "1-D Reynolds FV must conserve volume flux to machine precision: defect={:e}",
            fv.max_cell_flux_defect_m3_s
        );
        let err = (fv.load_n - exact.load_n).abs() / exact.load_n;
        load_errs.push(err);
    }
    let order_1 = (load_errs[0] / load_errs[1]).ln() / 2.0_f64.ln();
    let order_2 = (load_errs[1] / load_errs[2]).ln() / 2.0_f64.ln();
    let order_3 = (load_errs[2] / load_errs[3]).ln() / 2.0_f64.ln();
    println!(
        "E1OB_SLIDER exact_load_n={:.4} load_errs={load_errs:?} orders=({order_1:.3}, {order_2:.3}, {order_3:.3})",
        exact.load_n
    );
    assert!(
        order_1 > 1.85 && order_2 > 1.95 && order_3 > 1.95 && load_errs[3] < 3.0e-4,
        "1-D Reynolds FV must converge O(h^2): orders=({order_1}, {order_2}, {order_3}), errs={load_errs:?}"
    );

    // Starvation / collapse refusal when outlet gap drops below minimum_admissible_gap_m.
    let collapsed = SliderBearingSpec {
        outlet_gap_m: 2.0e-6,
        ..spec
    };
    assert!(matches!(
        solve_slider_fv(collapsed, 32, &mut || false),
        Err(LubricationError::StarvationOrBreakdown { .. })
    ));
    // Cancellation publishes no solution.
    assert!(matches!(
        solve_slider_fv(spec, 32, &mut || true),
        Err(LubricationError::Cancelled)
    ));
}

#[test]
fn g1_journal_full_sommerfeld_elrod_adams_cavitation_and_matdb_viscosity() {
    let oil_card = iso_vg46_lubricant_card();
    let q_40c = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 313.0)
        .unwrap();
    let q_80c = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 353.0)
        .unwrap();
    let oil_40 = ResolvedLubricantState::from_matdb(
        &oil_card,
        &q_40c,
        SelectionPolicy::PreferObservationBacked,
        101_325.0,
        5.0e8,
    )
    .unwrap();
    let oil_80 = ResolvedLubricantState::from_matdb(
        &oil_card,
        &q_80c,
        SelectionPolicy::PreferObservationBacked,
        101_325.0,
        5.0e8,
    )
    .unwrap();
    assert!(oil_80.dynamic_viscosity_pa_s < 0.35 * oil_40.dynamic_viscosity_pa_s);
    assert!(oil_40.viscosity_at_pressure_pa(1.0e8).unwrap() > oil_40.dynamic_viscosity_pa_s * 5.0);
    // Out-of-envelope pressure and temperature refuse!
    assert!(matches!(
        oil_40.viscosity_at_pressure_pa(1.0e9),
        Err(LubricationError::PressureEnvelopeExceeded { .. })
    ));
    let q_overtemp = QueryPoint::new()
        .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 450.0)
        .unwrap();
    assert!(matches!(
        ResolvedLubricantState::from_matdb(
            &oil_card,
            &q_overtemp,
            SelectionPolicy::PreferObservationBacked,
            101_325.0,
            5.0e8
        ),
        Err(LubricationError::MatDb(_))
    ));

    // 1. Full-Sommerfeld (2*pi flooded) oracle agreement when supply pressure suppresses cavitation.
    let flooded_spec = JournalBearingSpec {
        radius_m: 0.025,
        length_m: 0.040,
        radial_clearance_m: 50.0e-6,
        eccentricity_ratio: 0.45,
        angular_speed_rad_s: 120.0,
        viscosity_pa_s: oil_80.dynamic_viscosity_pa_s,
        density_kg_m3: oil_80.density_kg_m3.unwrap(),
        supply_pressure_pa: 2.0e6, // well above Sommerfeld suction amplitude (~0.45 MPa)
        cavitation_pressure_pa: 50_000.0,
        supply_liquid_fraction: 1.0,
        minimum_admissible_gap_m: 5.0e-6,
    };
    let som = solve_journal_full_sommerfeld_closed_form(flooded_spec).unwrap();
    let flooded_sol = solve_journal_elrod_adams(
        flooded_spec,
        JournalCavitationControls {
            n_cells: 128,
            max_iterations: 80_000,
            mass_flux_tolerance_kg_s: 1.0e-9,
            minimum_mean_fill_fraction: 0.2,
        },
        &mut || false,
    )
    .unwrap();
    assert_eq!(flooded_sol.cavitated_cell_count, 0);
    assert_eq!(flooded_sol.regime, LubricationRegime::Hydrodynamic);
    let load_rel = (flooded_sol.total_load_n - som.load_n).abs() / som.load_n;
    let torque_rel =
        (flooded_sol.friction_torque_nm - som.friction_torque_nm).abs() / som.friction_torque_nm;
    assert!(
        load_rel < 0.03 && torque_rel < 0.03,
        "flooded 1-D journal FV must match Full-Sommerfeld closed form: load_rel={load_rel:.4}, torque_rel={torque_rel:.4}"
    );

    // 2. Real Elrod-Adams cavitating journal bearing G2 deck (ambient supply -> rupture + reformation!).
    let cav_spec = JournalBearingSpec {
        supply_pressure_pa: 101_325.0,
        eccentricity_ratio: 0.65,
        ..flooded_spec
    };
    let cav_sol = solve_journal_elrod_adams(
        cav_spec,
        JournalCavitationControls {
            n_cells: 128,
            max_iterations: 80_000,
            mass_flux_tolerance_kg_s: 1.0e-10,
            minimum_mean_fill_fraction: 0.2,
        },
        &mut || false,
    )
    .unwrap();
    assert_eq!(cav_sol.regime, LubricationRegime::StarvedCavitation);
    assert!(
        cav_sol.cavitated_cell_count >= 20 && cav_sol.min_liquid_fraction < 0.85,
        "cavitating journal must develop genuine partial-fill cavity: cells={}, min_theta={}",
        cav_sol.cavitated_cell_count,
        cav_sol.min_liquid_fraction
    );
    assert!(cav_sol.rupture_angle_rad.is_some() && cav_sol.reformation_angle_rad.is_some());
    assert!(cav_sol.max_cell_mass_defect_kg_s <= 1.0e-10);
    assert!(cav_sol.max_complementarity_defect_pa <= 1.0e-12);
    // Cavitating journal has positive radial load W_r > 0 and attitude angle strictly inside (0, pi/2)!
    assert!(
        cav_sol.radial_load_n > 0.0
            && cav_sol.tangential_load_n > 0.0
            && cav_sol.attitude_angle_rad > 0.1
            && cav_sol.attitude_angle_rad < 0.5 * core::f64::consts::PI,
        "cavitating journal attitude angle must lie in (0, pi/2): wr={}, wt={}, phi={}",
        cav_sol.radial_load_n,
        cav_sol.tangential_load_n,
        cav_sol.attitude_angle_rad
    );
    println!(
        "E1OB_JOURNAL load_n={:.2} phi_deg={:.2} torque_nm={:.4} power_w={:.2} cav_cells={} min_theta={:.3} mass_defect={:.3e}",
        cav_sol.total_load_n,
        cav_sol.attitude_angle_rad.to_degrees(),
        cav_sol.friction_torque_nm,
        cav_sol.viscous_power_w,
        cav_sol.cavitated_cell_count,
        cav_sol.min_liquid_fraction,
        cav_sol.max_cell_mass_defect_kg_s
    );

    // 3. Starvation / contact-collapse refusals!
    let bad_supply = JournalBearingSpec {
        supply_pressure_pa: 20_000.0, // below p_c = 50_000 Pa
        ..cav_spec
    };
    assert!(matches!(
        solve_journal_elrod_adams(bad_supply, JournalCavitationControls::default(), &mut || false),
        Err(LubricationError::StarvationOrBreakdown { .. })
    ));
    let bad_gap = JournalBearingSpec {
        eccentricity_ratio: 0.95, // h_min = 2.5 um < 5.0 um
        ..cav_spec
    };
    assert!(matches!(
        solve_journal_elrod_adams(bad_gap, JournalCavitationControls::default(), &mut || false),
        Err(LubricationError::StarvationOrBreakdown { .. })
    ));
}

#[test]
fn g1_stribeck_continuous_regime_transitions_tangents_and_thermal_closure() {
    let card = LoadSharingModelCard {
        card_id: "steel-on-steel-iso-vg46-stribeck.v1".to_string(),
        lambda_boundary: 0.8,
        lambda_hydrodynamic: 3.2,
        boundary_mu: 0.12,
        composite_roughness_m: 0.4e-6,
        authority: LubricationAuthority::EstimatedModelCard,
    };
    let steel_a = SurfaceThermalProperties::new(45.0, 1.25e-5).unwrap();
    let bronze_b = SurfaceThermalProperties::new(62.0, 1.80e-5).unwrap();

    // Sweep speed u in [0.02, 8.0] m/s with realistic hydrodynamic film growth h ~ sqrt(u):
    let mut prev_mu: Option<f64> = None;
    let mut saw_boundary = false;
    let mut saw_mixed = false;
    let mut saw_hydro = false;
    let mut min_mu = f64::INFINITY;
    let mut min_mu_speed = 0.0;

    let steps = 80usize;
    for k in 0..=steps {
        let frac = k as f64 / steps as f64;
        let speed = 0.02 * (400.0_f64).powf(frac); // log-spaced 0.02 .. 8.0 m/s
        let h_film = 0.25e-6 * (speed / 0.02).sqrt();
        let inp = MixedLubricationInput {
            normal_load_n: 500.0,
            sliding_speed_m_s: speed,
            film_thickness_m: h_film,
            contact_area_m2: 1.5e-4,
            traverse_length_m: 0.012,
            viscosity_pa_s: 0.030,
            surface_a_thermal: Some(steel_a),
            surface_b_thermal: Some(bronze_b),
        };
        let r = evaluate_mixed_lubrication(&card, inp).unwrap();
        // Exact load-sharing conservation W_asp + W_film == W_total!
        assert!((r.asperity_load_n + r.film_load_n - inp.normal_load_n).abs() < 1.0e-12);
        // Exact dry-baseline thermal work closure!
        let thermal_sum = r.unit_time_dissipation.surface_a_heat_j()
            + r.unit_time_dissipation.surface_b_heat_j()
            + r.unit_time_dissipation.other_work_j();
        assert!((thermal_sum - r.total_dissipated_power_w).abs() < 1.0e-12);
        assert!(matches!(
            r.flash_temperature,
            FlashTemperatureEstimate::Candidate(_)
        ));
        match r.regime {
            LubricationRegime::Boundary => saw_boundary = true,
            LubricationRegime::Mixed => saw_mixed = true,
            LubricationRegime::Hydrodynamic => saw_hydro = true,
            _ => {}
        }
        if let Some(p) = prev_mu {
            assert!(
                (r.effective_mu - p).abs() < 0.025,
                "Stribeck transition must be continuous without jumps: prev={p}, cur={}",
                r.effective_mu
            );
        }
        if r.effective_mu < min_mu {
            min_mu = r.effective_mu;
            min_mu_speed = speed;
        }
        prev_mu = Some(r.effective_mu);
    }
    assert!(saw_boundary && saw_mixed && saw_hydro);
    assert!(
        min_mu < 0.03 && min_mu_speed > 0.1 && min_mu_speed < 6.0,
        "Stribeck curve must exhibit classic mixed-hydrodynamic minimum: min_mu={min_mu} at u={min_mu_speed}"
    );

    // Verify exact analytical tangents dF/dU and dF/dh in the Mixed regime against central FD!
    let mixed_in = MixedLubricationInput {
        normal_load_n: 500.0,
        sliding_speed_m_s: 1.0,
        film_thickness_m: 0.8e-6, // lambda = 2.0 (strictly inside mixed transition!)
        contact_area_m2: 1.5e-4,
        traverse_length_m: 0.012,
        viscosity_pa_s: 0.030,
        surface_a_thermal: Some(steel_a),
        surface_b_thermal: Some(bronze_b),
    };
    let r_mid = evaluate_mixed_lubrication(&card, mixed_in).unwrap();
    let eps_u = 1.0e-6;
    let fu_p = evaluate_mixed_lubrication(
        &card,
        MixedLubricationInput {
            sliding_speed_m_s: mixed_in.sliding_speed_m_s + eps_u,
            ..mixed_in
        },
    )
    .unwrap()
    .total_friction_n;
    let fu_m = evaluate_mixed_lubrication(
        &card,
        MixedLubricationInput {
            sliding_speed_m_s: mixed_in.sliding_speed_m_s - eps_u,
            ..mixed_in
        },
    )
    .unwrap()
    .total_friction_n;
    let fd_du = (fu_p - fu_m) / (2.0 * eps_u);
    assert!(
        (r_mid.d_friction_d_speed_n_s_m - fd_du).abs() <= 1.0e-8 * fd_du.abs().max(1.0),
        "dF/dU analytical tangent mismatch: {} vs {}",
        r_mid.d_friction_d_speed_n_s_m,
        fd_du
    );

    let eps_h = 1.0e-11;
    let fh_p = evaluate_mixed_lubrication(
        &card,
        MixedLubricationInput {
            film_thickness_m: mixed_in.film_thickness_m + eps_h,
            ..mixed_in
        },
    )
    .unwrap()
    .total_friction_n;
    let fh_m = evaluate_mixed_lubrication(
        &card,
        MixedLubricationInput {
            film_thickness_m: mixed_in.film_thickness_m - eps_h,
            ..mixed_in
        },
    )
    .unwrap()
    .total_friction_n;
    let fd_dh = (fh_p - fh_m) / (2.0 * eps_h);
    assert!(
        (r_mid.d_friction_d_film_n_m - fd_dh).abs() <= 1.0e-7 * fd_dh.abs().max(1.0),
        "dF/dh analytical tangent mismatch: {} vs {}",
        r_mid.d_friction_d_film_n_m,
        fd_dh
    );
}

#[test]
fn g1_hamrock_dowson_ehl_and_surface_damage_cards() {
    let bounds = HamrockDowsonValidityBounds::default();
    let pt_in = HamrockDowsonPointInput {
        normal_load_n: 300.0,
        entrainment_speed_m_s: 2.5,
        inlet_viscosity_pa_s: 0.040,
        pressure_viscosity_alpha_per_pa: 2.2e-8,
        effective_modulus_pa: 2.28e11, // steel-on-steel
        radius_x_m: 0.015,
        radius_y_m: 0.030,
    };
    let pt = evaluate_hamrock_dowson_point(pt_in, bounds).unwrap();
    assert_eq!(pt.provenance_pin, "NASA-TP-1342-point");
    assert_eq!(pt.authority, LubricationAuthority::ValidatedCorrelation);
    assert_eq!(pt.regime, LubricationRegime::Elastohydrodynamic);
    assert!(
        pt.minimum_film_thickness_m > 0.1e-6
            && pt.minimum_film_thickness_m < pt.central_film_thickness_m
            && pt.central_film_thickness_m < 5.0e-6,
        "realistic steel EHL film should be sub-micron to few-micron with h_min < h_cen: hmin={:e}, hcen={:e}",
        pt.minimum_film_thickness_m,
        pt.central_film_thickness_m
    );

    let line_in = HamrockDowsonLineInput {
        load_per_unit_length_n_m: 1.5e5,
        entrainment_speed_m_s: 3.0,
        inlet_viscosity_pa_s: 0.040,
        pressure_viscosity_alpha_per_pa: 2.2e-8,
        effective_modulus_pa: 2.28e11,
        radius_x_m: 0.020,
    };
    let line = evaluate_hamrock_dowson_line(line_in, bounds).unwrap();
    assert_eq!(line.provenance_pin, "Hamrock-Jacobson-line");
    assert!(line.minimum_film_thickness_m < line.central_film_thickness_m);

    // Named dimensionless-group validity refusals (all 4 groups: U, G, W, k)!
    assert!(matches!(
        evaluate_hamrock_dowson_point(
            HamrockDowsonPointInput {
                entrainment_speed_m_s: 1.0e5, // huge U
                ..pt_in
            },
            bounds
        ),
        Err(LubricationError::DimensionlessGroupOutOfRange { group: "U", .. })
    ));
    assert!(matches!(
        evaluate_hamrock_dowson_point(
            HamrockDowsonPointInput {
                pressure_viscosity_alpha_per_pa: 1.0e-10, // tiny G
                ..pt_in
            },
            bounds
        ),
        Err(LubricationError::DimensionlessGroupOutOfRange { group: "G", .. })
    ));
    assert!(matches!(
        evaluate_hamrock_dowson_point(
            HamrockDowsonPointInput {
                normal_load_n: 5.0e7, // huge W
                ..pt_in
            },
            bounds
        ),
        Err(LubricationError::DimensionlessGroupOutOfRange { group: "W", .. })
    ));
    assert!(matches!(
        evaluate_hamrock_dowson_point(
            HamrockDowsonPointInput {
                radius_y_m: 1.0, // huge ellipticity k > 8
                ..pt_in
            },
            bounds
        ),
        Err(LubricationError::DimensionlessGroupOutOfRange { group: "k", .. })
    ));

    // Scuffing, micropitting, and pitting fatigue life cards.
    let dmg = SurfaceDamageModelCard {
        card_id: "case-carburized-gear-steel-iso6336.v1".to_string(),
        scuffing_critical_temp_k: 453.0,
        micropitting_min_lambda: 1.2,
        pitting_reference_stress_pa: 1.5e9,
        pitting_reference_cycles: 5.0e7,
        pitting_stress_exponent: 9.0,
    };
    let safe = dmg.evaluate(353.0, 40.0, 2.2, 1.1e9).unwrap();
    assert!(safe.scuffing_admitted && safe.micropitting_admitted && safe.pitting_l10_cycles > 1.0e8);
    let overheated = dmg.evaluate(390.0, 85.0, 0.7, 1.6e9).unwrap();
    assert!(
        !overheated.scuffing_admitted
            && !overheated.micropitting_admitted
            && overheated.pitting_l10_cycles < safe.pitting_l10_cycles
    );
}

#[test]
fn e3_tribology_lubrication_end_to_end_gate() {
    // 1. 1-D Reynolds slider O(h^2) convergence + exact flux conservation.
    let slider = SliderBearingSpec {
        length_m: 0.06,
        width_m: 0.04,
        inlet_gap_m: 60.0e-6,
        outlet_gap_m: 25.0e-6,
        sliding_speed_m_s: 4.0,
        viscosity_pa_s: 0.035,
        ambient_pressure_pa: 101_325.0,
        minimum_admissible_gap_m: 5.0e-6,
    };
    let exact = solve_slider_closed_form(slider).unwrap();
    let fv32 = solve_slider_fv(slider, 32, &mut || false).unwrap();
    let fv64 = solve_slider_fv(slider, 64, &mut || false).unwrap();
    let e32 = (fv32.load_n - exact.load_n).abs() / exact.load_n;
    let e64 = (fv64.load_n - exact.load_n).abs() / exact.load_n;
    let slider_order = (e32 / e64).ln() / 2.0_f64.ln();
    assert!(slider_order > 1.90 && fv64.max_cell_flux_defect_m3_s < 1.0e-14);

    // 2. Elrod-Adams mass-conserving cavitating journal bearing + deterministic bit-exact replay.
    let oil = ResolvedLubricantState::from_matdb(
        &iso_vg46_lubricant_card(),
        &QueryPoint::new()
            .with_quantity("T", QuantitySpec::dimensional(TEMPERATURE_DIMS), 353.0)
            .unwrap(),
        SelectionPolicy::PreferObservationBacked,
        101_325.0,
        5.0e8,
    )
    .unwrap();
    let jspec = JournalBearingSpec {
        radius_m: 0.025,
        length_m: 0.040,
        radial_clearance_m: 50.0e-6,
        eccentricity_ratio: 0.65,
        angular_speed_rad_s: 120.0,
        viscosity_pa_s: oil.dynamic_viscosity_pa_s,
        density_kg_m3: oil.density_kg_m3.unwrap(),
        supply_pressure_pa: 101_325.0,
        cavitation_pressure_pa: 50_000.0,
        supply_liquid_fraction: 1.0,
        minimum_admissible_gap_m: 5.0e-6,
    };
    let jctrl = JournalCavitationControls {
        n_cells: 96,
        max_iterations: 60_000,
        mass_flux_tolerance_kg_s: 1.0e-10,
        minimum_mean_fill_fraction: 0.2,
    };
    let j1 = solve_journal_elrod_adams(jspec, jctrl, &mut || false).unwrap();
    let j2 = solve_journal_elrod_adams(jspec, jctrl, &mut || false).unwrap();
    let replay_exact = j1.total_load_n.to_bits() == j2.total_load_n.to_bits()
        && j1.friction_torque_nm.to_bits() == j2.friction_torque_nm.to_bits()
        && j1
            .pressure_pa
            .iter()
            .zip(&j2.pressure_pa)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(replay_exact && j1.cavitated_cell_count >= 15 && j1.max_cell_mass_defect_kg_s <= 1.0e-10);

    // 3. Mixed Stribeck + dry-baseline thermal closure.
    let lcard = LoadSharingModelCard {
        card_id: "steel-on-steel-iso-vg46-stribeck.v1".to_string(),
        lambda_boundary: 0.8,
        lambda_hydrodynamic: 3.2,
        boundary_mu: 0.12,
        composite_roughness_m: 0.4e-6,
        authority: LubricationAuthority::EstimatedModelCard,
    };
    let steel = SurfaceThermalProperties::new(45.0, 1.25e-5).unwrap();
    let mix = evaluate_mixed_lubrication(
        &lcard,
        MixedLubricationInput {
            normal_load_n: 500.0,
            sliding_speed_m_s: 1.5,
            film_thickness_m: 1.35e-6,
            contact_area_m2: 1.5e-4,
            traverse_length_m: 0.012,
            viscosity_pa_s: oil.dynamic_viscosity_pa_s,
            surface_a_thermal: Some(steel),
            surface_b_thermal: Some(steel),
        },
    )
    .unwrap();
    let thermal_closure_w = ((mix.unit_time_dissipation.surface_a_heat_j()
        + mix.unit_time_dissipation.surface_b_heat_j()
        + mix.unit_time_dissipation.other_work_j())
        - mix.total_dissipated_power_w)
        .abs();
    assert!(thermal_closure_w < 1.0e-12);

    // 4. NASA-TP-1342 Hamrock-Dowson point EHL + 3/3 hostile twin refusals.
    let bounds = HamrockDowsonValidityBounds::default();
    let pt_in = HamrockDowsonPointInput {
        normal_load_n: 300.0,
        entrainment_speed_m_s: 2.5,
        inlet_viscosity_pa_s: 0.040,
        pressure_viscosity_alpha_per_pa: 2.2e-8,
        effective_modulus_pa: 2.28e11,
        radius_x_m: 0.015,
        radius_y_m: 0.030,
    };
    let hd = evaluate_hamrock_dowson_point(pt_in, bounds).unwrap();
    let h1_refused = matches!(
        evaluate_hamrock_dowson_point(
            HamrockDowsonPointInput {
                entrainment_speed_m_s: 1.0e5,
                ..pt_in
            },
            bounds
        ),
        Err(LubricationError::DimensionlessGroupOutOfRange { group: "U", .. })
    );
    let h2_refused = matches!(
        solve_journal_elrod_adams(
            JournalBearingSpec {
                supply_pressure_pa: 10_000.0,
                ..jspec
            },
            jctrl,
            &mut || false
        ),
        Err(LubricationError::StarvationOrBreakdown { .. })
    );
    let h3_refused = matches!(
        oil.viscosity_at_pressure_pa(1.0e9),
        Err(LubricationError::PressureEnvelopeExceeded { .. })
    );
    assert!(h1_refused && h2_refused && h3_refused);

    println!(
        "E3_TRIBOLOGY_LUBRICATION_OK case=e3.tribology_lubrication seed=0 slider_order={slider_order:.4} journal_mass_defect_kg_s={:.3e} journal_cav_cells={} stribeck_mu={:.4} hd_hmin_um={:.4} thermal_closure_w={thermal_closure_w:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        j1.max_cell_mass_defect_kg_s,
        j1.cavitated_cell_count,
        mix.effective_mu,
        hd.minimum_film_thickness_m * 1.0e6
    );
}
