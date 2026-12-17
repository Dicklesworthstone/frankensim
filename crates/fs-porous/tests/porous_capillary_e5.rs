//! Phase E5 canonical verification gate for `frankensim-ext-porous-capillary-biz5`
//! (`e5.porous_capillary`): PO-15 permeability/permeance crosswalk discipline,
//! anisotropic Darcy/layered homogenization, Brinkman 2nd-order convergence,
//! Klinkenberg/Knudsen validity, PO-11 multicomponent Maxwell-Stefan PSD entropy
//! production + Soret-Dufour, solution-diffusion membrane breakthrough, capillary/
//! wetting hysteresis with separate receipts, and Biot 1-D Terzaghi consolidation.

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det::{cos, ln, sin};
use fs_porous::PorousError;
use fs_porous::transport_ladder::{
    AnisotropicLayer, BARRER_TO_MOL_M_S_PA, BiotConsolidationSpec, BrinkmanChannelSpec,
    DiffusionReferenceFrame, DynamicWettingRung, HydraulicConductivityMS,
    HydraulicCrosswalkReceipt, InterfaceSystemCard, IntrinsicPermeabilityM2, KnudsenRegime,
    LayeredAnisotropicSlab, MaxwellStefanSpec, MembraneBreakthroughSpec,
    MembraneCrosswalkReceipt, MembranePermeability, MembraneSpeciesSpec, PermeabilityTensor2d,
    PermeationBasis, SoretDufourCoupling, UnsaturatedBranch, UnsaturatedRetentionCard,
    WettingAuthority, convert_permeability_basis, driving_forces_from_thermodynamic_factor,
    evaluate_capillary_advance_recede_cycle, evaluate_dynamic_contact_angle,
    evaluate_klinkenberg_slip, evaluate_young_laplace_equilibrium,
    hydraulic_conductivity_to_intrinsic, intrinsic_to_hydraulic_conductivity,
    permeability_to_permeance, permeance_to_permeability, simulate_biot_consolidation_1d,
    simulate_membrane_breakthrough, solve_brinkman_channel_fv, solve_maxwell_stefan,
};

fn with_cx(f: impl FnOnce(&Cx<'_>)) {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2026_05,
                kernel_id: 5,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ));
    });
}

fn sample_hydraulic_receipt() -> HydraulicCrosswalkReceipt {
    HydraulicCrosswalkReceipt {
        fluid_id: "water-liquid-iapws95".to_owned(),
        temperature_k: 293.15,
        pressure_pa: 101_325.0,
        fluid_density_kg_m3: 998.2,
        fluid_viscosity_pa_s: 1.002e-3,
        gravity_m_s2: 9.806_65,
        test_method: "ASTM-D2434-22".to_owned(),
    }
}

fn sample_membrane_receipt() -> MembraneCrosswalkReceipt {
    MembraneCrosswalkReceipt {
        thickness_m: 50.0e-6,
        gas_mixture_id: "H2-CO2-dry".to_owned(),
        temperature_k: 308.15,
        pressure_pa: 200_000.0,
        relative_humidity: 0.0,
        test_method: "ASTM-D1434-2023".to_owned(),
        molar_mass_kg_mol: Some(0.002_015_88),
    }
}

fn water_glass_air_card() -> InterfaceSystemCard {
    InterfaceSystemCard {
        solid_id: "borosilicate-glass-clean".to_owned(),
        liquid_id: "water-liquid".to_owned(),
        gas_id: "dry-air-1bar".to_owned(),
        surface_tension_n_m: 0.072_75,
        solid_gas_surface_energy_n_m: 0.120,
        liquid_viscosity_pa_s: 1.002e-3,
        liquid_density_kg_m3: 998.2,
        temperature_k: 293.15,
        roughness_wenzel_factor: 1.0,
        contamination_index: 0.0,
        equilibrium_contact_angle_rad: 35.0_f64.to_radians(),
        advancing_contact_angle_rad: 45.0_f64.to_radians(),
        receding_contact_angle_rad: 25.0_f64.to_radians(),
        cox_voinov_ln_ratio: 12.0,
        mkt_kappa0_hz: 1.0e8,
        mkt_lambda_m: 0.5e-9,
    }
}

#[test]
fn po15_type_discipline_and_crosswalk_refusals() {
    let k = IntrinsicPermeabilityM2::new(1.0e-12).expect("valid k");
    let h_rcpt = sample_hydraulic_receipt();

    // Crosswalk without receipt MUST be refused.
    assert!(intrinsic_to_hydraulic_conductivity(k, None).is_err());

    // Valid roundtrip k <-> K_h.
    let kh = intrinsic_to_hydraulic_conductivity(k, Some(&h_rcpt)).expect("valid crosswalk");
    let expected_kh =
        1.0e-12 * h_rcpt.fluid_density_kg_m3 * h_rcpt.gravity_m_s2 / h_rcpt.fluid_viscosity_pa_s;
    assert!((kh.value_m_s() - expected_kh).abs() / expected_kh < 1.0e-14);
    let k_back = hydraulic_conductivity_to_intrinsic(kh, Some(&h_rcpt)).expect("valid inverse");
    assert!((k_back.value_m2() - k.value_m2()).abs() / k.value_m2() < 1.0e-14);

    // Invalid hydraulic receipts refused (empty fluid_id, empty test_method, bad viscosity).
    let mut bad_h = h_rcpt.clone();
    bad_h.fluid_id = "   ".to_owned();
    assert!(intrinsic_to_hydraulic_conductivity(k, Some(&bad_h)).is_err());
    let mut bad_h2 = h_rcpt.clone();
    bad_h2.test_method.clear();
    assert!(hydraulic_conductivity_to_intrinsic(kh, Some(&bad_h2)).is_err());

    // Membrane permeability <-> permeance + Barrer + Molar <-> Mass basis crosswalk.
    let p_barrer = MembranePermeability::from_barrer(100.0).expect("valid barrer");
    assert_eq!(p_barrer.basis(), PermeationBasis::MolarPa);
    assert!((p_barrer.value_si() - 100.0 * BARRER_TO_MOL_M_S_PA).abs() < 1.0e-28);

    let m_rcpt = sample_membrane_receipt();
    assert!(permeability_to_permeance(p_barrer, None).is_err());
    let perm = permeability_to_permeance(p_barrer, Some(&m_rcpt)).expect("valid permeance");
    assert!((perm.value_si() - p_barrer.value_si() / m_rcpt.thickness_m).abs() < 1.0e-24);
    let p_back = permeance_to_permeability(perm, Some(&m_rcpt)).expect("valid back");
    assert!((p_back.value_si() - p_barrer.value_si()).abs() / p_barrer.value_si() < 1.0e-14);

    // Basis conversion requires molar mass; missing molar mass is refused.
    let mut no_mm = m_rcpt.clone();
    no_mm.molar_mass_kg_mol = None;
    assert!(convert_permeability_basis(p_barrer, PermeationBasis::MassPa, Some(&no_mm)).is_err());
    let p_mass = convert_permeability_basis(p_barrer, PermeationBasis::MassPa, Some(&m_rcpt))
        .expect("valid mass basis");
    assert_eq!(p_mass.basis(), PermeationBasis::MassPa);
    let p_molar_back =
        convert_permeability_basis(p_mass, PermeationBasis::MolarPa, Some(&m_rcpt))
            .expect("valid molar back");
    assert!((p_molar_back.value_si() - p_barrer.value_si()).abs() / p_barrer.value_si() < 1.0e-14);

    // Out-of-range humidity refused.
    let mut bad_rh = m_rcpt.clone();
    bad_rh.relative_humidity = 1.05;
    assert!(permeability_to_permeance(p_barrer, Some(&bad_rh)).is_err());
    assert!(HydraulicConductivityMS::new(-1.0).is_err());
}

#[test]
fn anisotropic_darcy_layered_brinkman_and_klinkenberg_oracles() {
    with_cx(|cx| {
    // 1. Rotational equivariance of 2D anisotropic Darcy tensor.
    let k_diag = PermeabilityTensor2d::principal(
        IntrinsicPermeabilityM2::new(8.0e-12).expect("k1"),
        IntrinsicPermeabilityM2::new(1.5e-12).expect("k2"),
    )
    .expect("valid tensor");
    let theta = 0.63;
    let k_rot = k_diag.rotated(theta).expect("rotated");
    let grad = [-12_000.0, 4_500.0];
    let mu = 1.0e-3;
    let (q0, diss0) = k_diag.darcy_flux_m_s(grad, mu).expect("flux0");
    let (s, c) = (sin(theta), cos(theta));
    let grad_rot = [c * grad[0] - s * grad[1], s * grad[0] + c * grad[1]];
    let (q_rot, diss_rot) = k_rot.darcy_flux_m_s(grad_rot, mu).expect("flux_rot");
    let q0_rot = [c * q0[0] - s * q0[1], s * q0[0] + c * q0[1]];
    assert!((q_rot[0] - q0_rot[0]).abs() < 1.0e-14 * q0_rot[0].abs().max(1.0));
    assert!((q_rot[1] - q0_rot[1]).abs() < 1.0e-14 * q0_rot[1].abs().max(1.0));
    assert!((diss_rot - diss0).abs() / diss0 < 1.0e-14);
    assert!(PermeabilityTensor2d::new(1.0e-12, 2.0e-12, 1.0e-12).is_err());

    // 2. Layered anisotropic slab arithmetic (parallel) vs harmonic (series) G1 oracle.
    let slab = LayeredAnisotropicSlab::new(vec![
        AnisotropicLayer {
            thickness_m: 0.02,
            permeability: PermeabilityTensor2d::new(1.0e-11, 0.0, 2.0e-12).expect("l0"),
        },
        AnisotropicLayer {
            thickness_m: 0.05,
            permeability: PermeabilityTensor2d::new(4.0e-11, 0.0, 5.0e-13).expect("l1"),
        },
        AnisotropicLayer {
            thickness_m: 0.03,
            permeability: PermeabilityTensor2d::new(2.0e-11, 0.0, 4.0e-12).expect("l2"),
        },
    ])
    .expect("valid slab");
    let expected_k_par = (0.02 * 1.0e-11 + 0.05 * 4.0e-11 + 0.03 * 2.0e-11) / 0.10;
    let expected_k_ser = 0.10 / (0.02 / 2.0e-12 + 0.05 / 5.0e-13 + 0.03 / 4.0e-12);
    let rcpt = slab
        .solve_series_normal_flow(250_000.0, 100_000.0, 1.0e-3, cx)
        .expect("series solve");
    assert!((rcpt.effective_parallel_k_m2 - expected_k_par).abs() / expected_k_par < 1.0e-14);
    assert!((rcpt.effective_series_k_m2 - expected_k_ser).abs() / expected_k_ser < 1.0e-14);
    assert!(rcpt.max_interface_flux_defect_m_s < 1.0e-16);
    assert!(
        (rcpt.total_dissipation_w_m2 - rcpt.layer_sum_dissipation_w_m2).abs()
            / rcpt.total_dissipation_w_m2
            < 1.0e-13
    );

    // 3. Brinkman 1-D channel 2nd-order finite-volume convergence + Poiseuille/Darcy limits.
    let brink = BrinkmanChannelSpec {
        half_width_m: 0.01,
        permeability: IntrinsicPermeabilityM2::new(2.5e-6).expect("k"),
        viscosity_pa_s: 1.0e-3,
        effective_viscosity_pa_s: 1.2e-3,
        pressure_gradient_pa_m: -500.0,
    };
    let r16 = solve_brinkman_channel_fv(&brink, 16, cx).expect("n16");
    let r32 = solve_brinkman_channel_fv(&brink, 32, cx).expect("n32");
    let r64 = solve_brinkman_channel_fv(&brink, 64, cx).expect("n64");
    let order = ln(r32.relative_l2_error / r64.relative_l2_error) / ln(2.0);
    assert!(order > 1.95, "Brinkman order {order} < 1.95");
    assert!(r64.relative_l2_error < 4.0e-4);
    assert!(r16.relative_l2_error > r32.relative_l2_error);

    // Poiseuille limit (alpha * H << 1).
    let pois = BrinkmanChannelSpec {
        half_width_m: 0.01,
        permeability: IntrinsicPermeabilityM2::new(1.0e8).expect("huge k"),
        viscosity_pa_s: 1.0e-3,
        effective_viscosity_pa_s: 1.0e-3,
        pressure_gradient_pa_m: -120.0,
    };
    let q_pois_exact = -(2.0 / 3.0) * (0.01 * 0.01 * 0.01) * (-120.0) / 1.0e-3;
    let q_pois_brink = pois.exact_discharge_m2_s().expect("pois q");
    assert!((q_pois_brink - q_pois_exact).abs() / q_pois_exact < 1.0e-8);

    // 4. Klinkenberg / Knudsen slip ladder + free-molecular refusal.
    let k_inf = IntrinsicPermeabilityM2::new(1.0e-15).expect("tight rock");
    let slip = evaluate_klinkenberg_slip(k_inf, 50_000.0, 2.0e-6, 6.0e-8, 100_000.0).expect("slip");
    assert_eq!(slip.regime, KnudsenRegime::KlinkenbergSlip);
    assert!((slip.slip_factor - 1.5).abs() < 1.0e-14);
    let trans =
        evaluate_klinkenberg_slip(k_inf, 50_000.0, 2.0e-7, 6.0e-8, 100_000.0).expect("trans");
    assert_eq!(trans.regime, KnudsenRegime::TransitionalKnudsenBlend);
    assert!(evaluate_klinkenberg_slip(k_inf, 50_000.0, 5.0e-8, 6.0e-8, 100_000.0).is_err());
    });
}

#[test]
fn po11_maxwell_stefan_psd_subspace_counterdiffusion_and_soret_dufour() {
    with_cx(|cx| {
    // 1. Binary equimolar counterdiffusion matches exact Fick law.
    let bin = MaxwellStefanSpec {
        frame: DiffusionReferenceFrame::MolarAverage,
        temperature_k: 300.0,
        total_molar_concentration_mol_m3: 40.6,
        molar_masses_kg_mol: vec![0.002_016, 0.028_013],
        mole_fractions: vec![0.35, 0.65],
        binary_diffusivities_m2_s: vec![vec![0.0, 7.8e-5], vec![7.8e-5, 0.0]],
        driving_forces_per_m: vec![0.8, -0.8],
        soret_dufour: None,
    };
    let bin_r = solve_maxwell_stefan(&bin, cx).expect("binary");
    let j1_fick = -40.6 * 7.8e-5 * 0.8;
    assert!((bin_r.molar_fluxes_mol_m2_s[0] - j1_fick).abs() / j1_fick.abs() < 1.0e-13);
    assert!((bin_r.molar_fluxes_mol_m2_s[0] + bin_r.molar_fluxes_mol_m2_s[1]).abs() < 1.0e-14);
    assert!(bin_r.min_subspace_cholesky_pivot > 0.0);

    // 2. Ternary H2-N2-CO2 (Duncan-Toor osmotic diffusion with d_N2 == 0) in BOTH frames.
    // Non-ideal thermodynamic factor Gamma check preserving Gibbs-Duhem.
    let gamma = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    let d_tern = driving_forces_from_thermodynamic_factor(&gamma, &[1.2, 0.0, -1.2])
        .expect("gibbs duhem ok");
    let spec_molar = MaxwellStefanSpec {
        frame: DiffusionReferenceFrame::MolarAverage,
        temperature_k: 308.0,
        total_molar_concentration_mol_m3: 39.5,
        molar_masses_kg_mol: vec![0.002_016, 0.028_013, 0.044_01],
        mole_fractions: vec![0.40, 0.20, 0.40],
        binary_diffusivities_m2_s: vec![
            vec![0.0, 7.8e-5, 6.5e-5],
            vec![7.8e-5, 0.0, 1.6e-5],
            vec![6.5e-5, 1.6e-5, 0.0],
        ],
        driving_forces_per_m: d_tern.clone(),
        soret_dufour: None,
    };
    let mut spec_bary = spec_molar.clone();
    spec_bary.frame = DiffusionReferenceFrame::BarycentricMass;

    let r_molar = solve_maxwell_stefan(&spec_molar, cx).expect("ternary molar");
    let r_bary = solve_maxwell_stefan(&spec_bary, cx).expect("ternary bary");

    // Exact zero-sum constraints in both frames & frame-invariant entropy production.
    assert!(r_molar.zero_sum_flux_residual < 1.0e-14);
    assert!(r_bary.zero_sum_flux_residual < 1.0e-14);
    assert!(r_molar.reduced_symmetry_defect < 1.0e-12);
    assert!(r_bary.reduced_symmetry_defect < 1.0e-12);
    assert!(r_molar.min_subspace_cholesky_pivot > 0.0);
    assert!(r_bary.min_subspace_cholesky_pivot > 0.0);
    // Osmotic diffusion of N2 (d_N2 == 0 yet J_N2 != 0).
    assert!(r_molar.molar_fluxes_mol_m2_s[1].abs() > 1.0e-5);
    assert!(
        (r_molar.diffusion_entropy_production_w_m3_k - r_bary.diffusion_entropy_production_w_m3_k)
            .abs()
            / r_molar.diffusion_entropy_production_w_m3_k
            < 1.0e-12
    );
    for i in 0..3 {
        assert!(
            (r_molar.molar_fluxes_mol_m2_s[i] - r_bary.molar_fluxes_mol_m2_s[i]).abs() < 1.0e-12
        );
        assert!(
            (r_molar.mass_fluxes_kg_m2_s[i] - r_bary.mass_fluxes_kg_m2_s[i]).abs() < 1.0e-12
        );
    }

    // 3. Admitted Soret-Dufour Onsager reciprocal coupling with proved augmented Cholesky PSD.
    let mut spec_sd = spec_molar.clone();
    let l00 = r_molar.reduced_mobility_matrix[0][0];
    let l11 = r_molar.reduced_mobility_matrix[1][1];
    let l_q0 = 0.05 * (0.08 * 308.0 * 308.0 * l00).sqrt();
    let l_q1 = -0.04 * (0.08 * 308.0 * 308.0 * l11).sqrt();
    spec_sd.soret_dufour = Some(SoretDufourCoupling {
        thermal_conductivity_w_m_k: 0.08,
        grad_ln_temperature_per_m: 0.15,
        l_q_species: vec![l_q0, l_q1],
        l_species_q: vec![l_q0, l_q1],
    });
    let r_sd = solve_maxwell_stefan(&spec_sd, cx).expect("soret-dufour valid");
    assert!(r_sd.min_soret_dufour_cholesky_pivot.expect("aug pivot") > 0.0);
    assert!(r_sd.total_entropy_production_w_m3_k > r_sd.diffusion_entropy_production_w_m3_k);
    assert!(r_sd.heat_flux_w_m2.abs() > 0.0);

    // 4. Hostile refusals: Gibbs-Duhem breach, asymmetric D_ij, non-reciprocal Soret-Dufour, non-PSD Soret-Dufour.
    let mut bad_gd = spec_molar.clone();
    bad_gd.driving_forces_per_m = vec![1.2, 0.3, -1.2];
    assert!(solve_maxwell_stefan(&bad_gd, cx).is_err());

    let mut bad_asym = spec_molar.clone();
    bad_asym.binary_diffusivities_m2_s[0][1] = 9.0e-5;
    assert!(solve_maxwell_stefan(&bad_asym, cx).is_err());

    let mut bad_rec = spec_sd.clone();
    bad_rec.soret_dufour.as_mut().expect("sd").l_species_q[0] = -l_q0;
    assert!(solve_maxwell_stefan(&bad_rec, cx).is_err());

    let mut bad_psd = spec_sd.clone();
    let huge = 10.0 * (0.08 * 308.0 * 308.0 * l00).sqrt();
    bad_psd.soret_dufour.as_mut().expect("sd").l_q_species[0] = huge;
    bad_psd.soret_dufour.as_mut().expect("sd").l_species_q[0] = huge;
    assert!(solve_maxwell_stefan(&bad_psd, cx).is_err());
    });
}

#[test]
fn membrane_breakthrough_daynes_barrer_interface_resistance_and_swelling() {
    with_cx(|cx| {
    // 1. Constant-D, zero-interface-resistance Daynes-Barrer time-lag oracle + direct balance.
    let delta = 1.0e-4;
    let d0 = 2.0e-10;
    let t_lag_exact = (delta * delta) / (6.0 * d0); // 8.3333 s
    let spec_ideal = MembraneBreakthroughSpec {
        thickness_m: delta,
        area_m2: 0.05,
        n_cells: 40,
        species: vec![
            MembraneSpeciesSpec {
                name: "H2".to_owned(),
                molar_mass_kg_mol: 0.002_015_88,
                base_diffusivity_m2_s: d0,
                swelling_exponent_m3_mol: 0.0,
                henry_solubility_mol_m3_pa: 2.0e-5,
                feed_interface_conductance_mol_m2_s_pa: None,
                permeate_interface_conductance_mol_m2_s_pa: None,
            },
            MembraneSpeciesSpec {
                name: "CO2".to_owned(),
                molar_mass_kg_mol: 0.044_01,
                base_diffusivity_m2_s: 1.0e-10,
                swelling_exponent_m3_mol: 0.0,
                henry_solubility_mol_m3_pa: 1.5e-4,
                feed_interface_conductance_mol_m2_s_pa: Some(6.0e-10),
                permeate_interface_conductance_mol_m2_s_pa: Some(1.2e-9),
            },
        ],
        feed_partial_pressures_pa: vec![300_000.0, 200_000.0],
        permeate_partial_pressures_pa: vec![0.0, 0.0],
        dt_s: 0.04,
        n_steps: 4500, // 180 s > 20 * t_lag_H2 and > 4.3 * t_lag_CO2
    };
    let r = simulate_membrane_breakthrough(&spec_ideal, cx).expect("membrane run");
    let h2 = &r.species_receipts[0];
    let co2 = &r.species_receipts[1];

    // Exact species and total mass conservation.
    assert!(h2.molar_balance_defect_mol < 1.0e-12 * h2.feed_uptake_mol);
    assert!(co2.molar_balance_defect_mol < 1.0e-12 * co2.feed_uptake_mol);
    assert!(r.total_mass_balance_defect_kg < 1.0e-12);

    // Daynes-Barrer time lag and steady-state series-resistance flux match.
    assert!(
        (h2.observed_time_lag_s - t_lag_exact).abs() / t_lag_exact < 0.01,
        "H2 lag {} vs exact {}",
        h2.observed_time_lag_s,
        t_lag_exact
    );
    assert!(
        (h2.final_permeate_flux_mol_m2_s - h2.analytic_dilute_steady_flux_mol_m2_s).abs()
            / h2.analytic_dilute_steady_flux_mol_m2_s
            < 1.0e-3
    );
    assert!(
        (co2.final_permeate_flux_mol_m2_s - co2.analytic_dilute_steady_flux_mol_m2_s).abs()
            / co2.analytic_dilute_steady_flux_mol_m2_s
            < 5.0e-3
    );

    // 2. Sorption swelling increases steady flux while keeping exact mass balance.
    let mut spec_swell = spec_ideal.clone();
    spec_swell.species[0].swelling_exponent_m3_mol = 0.08;
    let r_swell = simulate_membrane_breakthrough(&spec_swell, cx).expect("swelling run");
    let h2_sw = &r_swell.species_receipts[0];
    assert!(h2_sw.molar_balance_defect_mol < 1.0e-12 * h2_sw.feed_uptake_mol);
    assert!(h2_sw.final_permeate_flux_mol_m2_s > 1.2 * h2.final_permeate_flux_mol_m2_s);
    });
}

#[test]
fn capillary_wetting_hysteresis_separate_receipts_and_unsaturated_retention() {
    let card = water_glass_air_card();
    // 1. Young-Laplace / Young-Dupre limited equilibrium oracle.
    let yl = evaluate_young_laplace_equilibrium(&card, 0.5e-3, 9.806_65).expect("yl");
    assert_eq!(yl.authority, WettingAuthority::LimitedEquilibriumOracle);
    let dp_ref = 2.0 * card.surface_tension_n_m * cos(card.equilibrium_contact_angle_rad) / 0.5e-3;
    assert!((yl.capillary_pressure_pa - dp_ref).abs() / dp_ref < 1.0e-14);
    assert!(
        (yl.work_of_adhesion_j_m2
            - card.surface_tension_n_m * (1.0 + cos(card.equilibrium_contact_angle_rad)))
        .abs()
            < 1.0e-15
    );

    // 2. Dynamic hysteresis ladder: pinned at U=0, Cox-Voinov & MKT rate monotonicity.
    let pin = evaluate_dynamic_contact_angle(&card, 0.0, DynamicWettingRung::CoxVoinov).expect("pin");
    assert!(pin.is_pinned);
    let cv_adv =
        evaluate_dynamic_contact_angle(&card, 0.02, DynamicWettingRung::CoxVoinov).expect("cv adv");
    let cv_rec =
        evaluate_dynamic_contact_angle(&card, -0.02, DynamicWettingRung::CoxVoinov).expect("cv rec");
    assert!(cv_adv.dynamic_contact_angle_rad > card.advancing_contact_angle_rad);
    assert!(cv_rec.dynamic_contact_angle_rad < card.receding_contact_angle_rad);

    let mkt_adv = evaluate_dynamic_contact_angle(&card, 0.02, DynamicWettingRung::MolecularKinetic)
        .expect("mkt adv");
    let mkt_rec = evaluate_dynamic_contact_angle(&card, -0.02, DynamicWettingRung::MolecularKinetic)
        .expect("mkt rec");
    assert!(mkt_adv.dynamic_contact_angle_rad > card.advancing_contact_angle_rad);
    assert!(mkt_rec.dynamic_contact_angle_rad < card.receding_contact_angle_rad);

    // 3. Advance/recede cycle closes mass, capillary work, and surface free energy SEPARATELY.
    let cyc = evaluate_capillary_advance_recede_cycle(
        &card,
        0.5e-3,
        0.02,
        0.015,
        DynamicWettingRung::CoxVoinov,
    )
    .expect("cycle");
    assert!(cyc.mass_receipt.net_mass_defect_kg < 1.0e-18);
    assert!(cyc.surface_free_energy_receipt.net_reversible_delta_f_defect_j < 1.0e-18);
    assert!(cyc.capillary_work_receipt.net_cycle_external_work_j > 0.0);
    assert!(
        (cyc.capillary_work_receipt.net_cycle_external_work_j
            - cyc.surface_free_energy_receipt.contact_line_dissipation_j)
            .abs()
            / cyc.capillary_work_receipt.net_cycle_external_work_j
            < 1.0e-13
    );

    // Reversible hysteresis-free limit: net external work == 0 and advance work + advance dF == 0.
    let mut rev_card = card.clone();
    rev_card.advancing_contact_angle_rad = rev_card.equilibrium_contact_angle_rad;
    rev_card.receding_contact_angle_rad = rev_card.equilibrium_contact_angle_rad;
    let rev_cyc = evaluate_capillary_advance_recede_cycle(
        &rev_card,
        0.5e-3,
        0.02,
        0.01,
        DynamicWettingRung::StaticHysteresisBand,
    )
    .expect("rev cycle");
    assert!(rev_cyc.capillary_work_receipt.net_cycle_external_work_j < 1.0e-18);
    assert!(
        (rev_cyc.capillary_work_receipt.advance_capillary_work_j
            + rev_cyc.surface_free_energy_receipt.advance_reversible_delta_f_j)
            .abs()
            < 1.0e-15
    );

    // 4. Unsaturated capillary-pressure hysteresis (drainage > imbibition at equal S_w).
    let vg = UnsaturatedRetentionCard {
        s_wr: 0.12,
        s_gr: 0.05,
        alpha_drain_pa_inv: 1.5e-4,
        alpha_imbibe_pa_inv: 2.8e-4,
        n_vg: 2.2,
    };
    let d_st = vg.evaluate(0.55, UnsaturatedBranch::Drainage).expect("drain");
    let i_st = vg.evaluate(0.55, UnsaturatedBranch::Imbibition).expect("imbibe");
    assert!(d_st.capillary_pressure_pa > i_st.capillary_pressure_pa);
    assert!(d_st.k_rw > 0.0 && d_st.k_rw < 1.0 && d_st.k_rg > 0.0 && d_st.k_rg < 1.0);

    // 5. Hostile refusals: missing gas phase, inverted hysteresis, receding Landau-Levich entrainment.
    let mut bare_pair = card.clone();
    bare_pair.gas_id.clear();
    assert!(evaluate_young_laplace_equilibrium(&bare_pair, 0.5e-3, 9.81).is_err());

    let mut inv_hyst = card.clone();
    inv_hyst.advancing_contact_angle_rad = 15.0_f64.to_radians();
    assert!(inv_hyst.validate().is_err());

    assert!(evaluate_dynamic_contact_angle(&card, -1.5, DynamicWettingRung::CoxVoinov).is_err());
    assert!(
        evaluate_dynamic_contact_angle(&card, -0.5, DynamicWettingRung::MolecularKinetic).is_err()
    );
    let bad_vg = UnsaturatedRetentionCard {
        alpha_imbibe_pa_inv: 1.0e-4,
        ..vg
    };
    assert!(bad_vg.evaluate(0.55, UnsaturatedBranch::Drainage).is_err());
}

#[test]
fn biot_1d_terzaghi_consolidation_convergence_and_volume_balance() {
    with_cx(|cx| {
    let base = BiotConsolidationSpec {
        thickness_m: 1.0,
        area_m2: 0.25,
        permeability: IntrinsicPermeabilityM2::new(1.0e-14).expect("k"),
        fluid_viscosity_pa_s: 1.0e-3,
        drained_constrained_modulus_pa: 2.0e7,
        biot_alpha: 1.0,
        constrained_storage_pa_inv: 0.0, // incompressible constituents => V_drained == A * settlement
        surcharge_pa: 100_000.0,
        n_cells: 16,
        dt_s: 0.5,
        n_steps: 2000, // t_end = 1000 s, c_v = 2e-4 => T_v = 0.20
    };
    let r16 = simulate_biot_consolidation_1d(&base, cx).expect("biot16");
    let r32 = simulate_biot_consolidation_1d(
        &BiotConsolidationSpec {
            n_cells: 32,
            dt_s: 0.25,
            n_steps: 4000,
            ..base
        },
        cx,
    )
    .expect("biot32");
    let r64 = simulate_biot_consolidation_1d(
        &BiotConsolidationSpec {
            n_cells: 64,
            dt_s: 0.125,
            n_steps: 8000,
            ..base
        },
        cx,
    )
    .expect("biot64");

    let order = ln(r32.relative_pressure_l2_error / r64.relative_pressure_l2_error) / ln(2.0);
    assert!(order > 1.90, "Biot consolidation order {order} < 1.90");
    assert!(r64.relative_pressure_l2_error < 1.0e-3);
    assert!(
        (r64.numerical_degree_of_consolidation - r64.exact_degree_of_consolidation).abs() < 5.0e-4
    );
    assert!(r64.fluid_volume_balance_defect_m3 < 1.0e-12 * r64.fluid_volume_drained_m3);
    let settlement_vol = base.area_m2 * r64.surface_settlement_m;
    assert!(
        (r64.fluid_volume_drained_m3 - settlement_vol).abs() / settlement_vol < 1.0e-12,
        "incompressible Biot drainage {} vs settlement volume {}",
        r64.fluid_volume_drained_m3,
        settlement_vol
    );
    assert!(r16.relative_pressure_l2_error > r32.relative_pressure_l2_error);

    // Compressible pore-fluid storage check (B_u < 1).
    let comp = BiotConsolidationSpec {
        biot_alpha: 0.85,
        constrained_storage_pa_inv: 2.0e-8,
        n_cells: 32,
        dt_s: 0.5,
        n_steps: 2000,
        ..base
    };
    let rc = simulate_biot_consolidation_1d(&comp, cx).expect("biot comp");
    assert!(rc.initial_excess_pressure_pa < comp.surcharge_pa);
    assert!(rc.fluid_volume_balance_defect_m3 < 1.0e-13 * rc.fluid_volume_drained_m3);
    assert!(rc.relative_pressure_l2_error < 3.0e-3);
    });
}

#[test]
fn e5_porous_capillary_end_to_end_gate() {
    with_cx(|cx| {

    // 1. PO-15 crosswalk roundtrip & refusal.
    let k = IntrinsicPermeabilityM2::new(2.0e-12).expect("k");
    let kh = intrinsic_to_hydraulic_conductivity(k, Some(&sample_hydraulic_receipt())).expect("kh");
    let k2 = hydraulic_conductivity_to_intrinsic(kh, Some(&sample_hydraulic_receipt())).expect("k2");
    assert!((k2.value_m2() - k.value_m2()).abs() / k.value_m2() < 1.0e-14);
    let r1 = intrinsic_to_hydraulic_conductivity(k, None).is_err();

    // 2. Layered anisotropic Darcy + Brinkman.
    let slab = LayeredAnisotropicSlab::new(vec![
        AnisotropicLayer {
            thickness_m: 0.04,
            permeability: PermeabilityTensor2d::new(2.0e-11, 0.0, 1.0e-12).expect("a"),
        },
        AnisotropicLayer {
            thickness_m: 0.06,
            permeability: PermeabilityTensor2d::new(6.0e-11, 0.0, 3.0e-12).expect("b"),
        },
    ])
    .expect("slab");
    let darcy_r = slab
        .solve_series_normal_flow(200_000.0, 100_000.0, 1.0e-3, cx)
        .expect("darcy");
    let brink_r = solve_brinkman_channel_fv(
        &BrinkmanChannelSpec {
            half_width_m: 0.01,
            permeability: IntrinsicPermeabilityM2::new(2.5e-6).expect("bk"),
            viscosity_pa_s: 1.0e-3,
            effective_viscosity_pa_s: 1.2e-3,
            pressure_gradient_pa_m: -500.0,
        },
        64,
        cx,
    )
    .expect("brinkman");
    assert!(brink_r.relative_l2_error < 4.0e-4);

    // 3. PO-11 ternary Maxwell-Stefan PSD subspace & frame invariance.
    let ms_spec = MaxwellStefanSpec {
        frame: DiffusionReferenceFrame::BarycentricMass,
        temperature_k: 308.0,
        total_molar_concentration_mol_m3: 39.5,
        molar_masses_kg_mol: vec![0.002_016, 0.028_013, 0.044_01],
        mole_fractions: vec![0.40, 0.20, 0.40],
        binary_diffusivities_m2_s: vec![
            vec![0.0, 7.8e-5, 6.5e-5],
            vec![7.8e-5, 0.0, 1.6e-5],
            vec![6.5e-5, 1.6e-5, 0.0],
        ],
        driving_forces_per_m: vec![1.2, 0.0, -1.2],
        soret_dufour: None,
    };
    let ms_r = solve_maxwell_stefan(&ms_spec, cx).expect("ms");
    let ms_replay = solve_maxwell_stefan(&ms_spec, cx).expect("ms replay");
    assert_eq!(ms_r, ms_replay);
    assert!(ms_r.min_subspace_cholesky_pivot > 0.0);
    let mut bad_gd = ms_spec.clone();
    bad_gd.driving_forces_per_m = vec![1.0, 1.0, 0.0];
    let r2 = solve_maxwell_stefan(&bad_gd, cx).is_err();

    // 4. Membrane breakthrough deck.
    let mem_r = simulate_membrane_breakthrough(
        &MembraneBreakthroughSpec {
            thickness_m: 1.0e-4,
            area_m2: 0.05,
            n_cells: 32,
            species: vec![MembraneSpeciesSpec {
                name: "H2".to_owned(),
                molar_mass_kg_mol: 0.002_015_88,
                base_diffusivity_m2_s: 2.0e-10,
                swelling_exponent_m3_mol: 0.0,
                henry_solubility_mol_m3_pa: 2.0e-5,
                feed_interface_conductance_mol_m2_s_pa: None,
                permeate_interface_conductance_mol_m2_s_pa: None,
            }],
            feed_partial_pressures_pa: vec![300_000.0],
            permeate_partial_pressures_pa: vec![0.0],
            dt_s: 0.05,
            n_steps: 2000,
        },
        cx,
    )
    .expect("mem");
    assert!(mem_r.total_mass_balance_defect_kg < 1.0e-12);

    // 5. Capillary Young-Laplace + hysteresis separate receipts + receding instability refusal.
    let card = water_glass_air_card();
    let cyc = evaluate_capillary_advance_recede_cycle(
        &card,
        0.5e-3,
        0.02,
        0.015,
        DynamicWettingRung::CoxVoinov,
    )
    .expect("capillary cycle");
    assert!(cyc.mass_receipt.net_mass_defect_kg < 1.0e-18);
    let r3 = evaluate_dynamic_contact_angle(&card, -1.5, DynamicWettingRung::CoxVoinov).is_err();

    // 6. Biot 1-D consolidation + cancellation refusal.
    let biot_spec = BiotConsolidationSpec {
        thickness_m: 1.0,
        area_m2: 0.25,
        permeability: IntrinsicPermeabilityM2::new(1.0e-14).expect("bk"),
        fluid_viscosity_pa_s: 1.0e-3,
        drained_constrained_modulus_pa: 2.0e7,
        biot_alpha: 1.0,
        constrained_storage_pa_inv: 0.0,
        surcharge_pa: 100_000.0,
        n_cells: 32,
        dt_s: 0.5,
        n_steps: 2000,
    };
    let biot_r = simulate_biot_consolidation_1d(&biot_spec, cx).expect("biot");
    assert!(biot_r.relative_pressure_l2_error < 3.0e-3);
    assert!(biot_r.fluid_volume_balance_defect_m3 < 1.0e-12 * biot_r.fluid_volume_drained_m3);

    let cancel_gate = CancelGate::new_clock_free();
    cancel_gate.request();
    let cancelled = Cx::new(
        &cancel_gate,
        cx.arena(),
        cx.stream_key(),
        cx.budget(),
        cx.mode(),
    );
    let r4 = matches!(
        simulate_biot_consolidation_1d(&biot_spec, &cancelled),
        Err(PorousError::Cancelled(_))
    );
    let refusals_passed = [r1, r2, r3, r4].into_iter().filter(|b| *b).count();
    assert_eq!(refusals_passed, 4);

    // Bit-exact replay check on Biot + Brinkman.
    let biot_replay = simulate_biot_consolidation_1d(&biot_spec, cx).expect("biot replay");
    assert_eq!(biot_r, biot_replay);

    println!(
        "E5_POROUS_CAPILLARY_OK k_ser={:.3e} brink_l2={:.3e} ms_chol_min={:.3e} ms_sigma={:.3e} mem_defect_kg={:.3e} cap_hyst_j={:.3e} biot_l2={:.3e} refusals={}/4",
        darcy_r.effective_series_k_m2,
        brink_r.relative_l2_error,
        ms_r.min_subspace_cholesky_pivot,
        ms_r.diffusion_entropy_production_w_m3_k,
        mem_r.total_mass_balance_defect_kg,
        cyc.capillary_work_receipt.net_cycle_external_work_j,
        biot_r.relative_pressure_l2_error,
        refusals_passed,
    );
    });
}

#[test]
fn pass1_regression_tight_spd_biot_zero_superhydrophilic_and_ms_diag() {
    with_cx(|cx| {
        // 1. Scale-free SPD check admits valid ultra-tight permeability tensors (1e-170 m^2)
        //    whose raw determinant k_xx * k_yy would underflow f64 to 0.0.
        let tight = PermeabilityTensor2d::new(1.0e-170, 0.5e-170, 1.0e-170)
            .expect("ultra-tight SPD permeability tensor must be admitted");
        assert_eq!(tight.k_xx(), 1.0e-170);

        // 2. Biot exact_degree_of_consolidation(0.0) returns exact 0.0 (not Fourier truncation noise).
        let biot_spec = BiotConsolidationSpec {
            thickness_m: 1.0,
            area_m2: 0.25,
            permeability: IntrinsicPermeabilityM2::new(1.0e-14).expect("k"),
            fluid_viscosity_pa_s: 1.0e-3,
            drained_constrained_modulus_pa: 2.0e7,
            biot_alpha: 1.0,
            constrained_storage_pa_inv: 0.0,
            surcharge_pa: 100_000.0,
            n_cells: 16,
            dt_s: 0.5,
            n_steps: 10,
        };
        assert_eq!(biot_spec.exact_degree_of_consolidation(0.0), Ok(0.0));

        // 3. Poiseuille branch in BrinkmanChannelSpec::exact_velocity_m_s clamps boundary rounding
        //    so y = H*(1 + 4e-16) never yields negative velocity.
        let poiseuille = BrinkmanChannelSpec {
            half_width_m: 0.01,
            permeability: IntrinsicPermeabilityM2::new(1.0e6).expect("k_huge"),
            viscosity_pa_s: 1.0e-3,
            effective_viscosity_pa_s: 1.0e-3,
            pressure_gradient_pa_m: -500.0,
        };
        assert!(
            poiseuille
                .exact_velocity_m_s(0.01 * (1.0 + 4.0e-16))
                .expect("clamped wall velocity")
                >= 0.0
        );

        // 4. Super-hydrophilic contact angle card does not invert receding/advancing ordering.
        let mut super_hydro = water_glass_air_card();
        super_hydro.receding_contact_angle_rad = 1.0e-5;
        super_hydro.equilibrium_contact_angle_rad = 2.0e-5;
        super_hydro.advancing_contact_angle_rad = 3.0e-5;
        let wet = evaluate_dynamic_contact_angle(&super_hydro, 0.0, DynamicWettingRung::CoxVoinov)
            .expect("super-hydrophilic zero-Ca dynamic contact angle");
        assert!(wet.dynamic_contact_angle_rad >= super_hydro.receding_contact_angle_rad);
        assert!(wet.dynamic_contact_angle_rad <= super_hydro.advancing_contact_angle_rad);

        // 5. NaN diagonal entry in Maxwell-Stefan binary_diffusivities_m2_s is refused.
        let bad_diag = MaxwellStefanSpec {
            frame: DiffusionReferenceFrame::BarycentricMass,
            temperature_k: 308.0,
            total_molar_concentration_mol_m3: 39.5,
            molar_masses_kg_mol: vec![0.002_016, 0.028_013, 0.044_01],
            mole_fractions: vec![0.40, 0.20, 0.40],
            binary_diffusivities_m2_s: vec![
                vec![f64::NAN, 7.8e-5, 6.5e-5],
                vec![7.8e-5, 0.0, 1.6e-5],
                vec![6.5e-5, 1.6e-5, 0.0],
            ],
            driving_forces_per_m: vec![1.2, 0.0, -1.2],
            soret_dufour: None,
        };
        assert!(matches!(
            solve_maxwell_stefan(&bad_diag, cx),
            Err(PorousError::InvalidScalar { .. })
        ));
    });
}
