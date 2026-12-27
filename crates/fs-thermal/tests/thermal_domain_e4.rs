//! E4 thermal-domain solver verification (`frankensim-ext-thermal-domain-je8y`,
//! `e4.thermal_domain`):
//! - 1-D Stefan phase-change benchmark: PrimaryEnthalpyInclusion vs analytic Neumann
//!   front `s(t) = 2 lambda sqrt(alpha t)` with exact enthalpy balance certificate,
//!   contrasted against explicitly labeled `ApparentHeatCapacityRegularized`
//! - Port-thermodynamic lumped RC network (storage nodes + lossless junction +
//!   dissipative conductances + isothermal reservoir) with exact First-Law energy
//!   balance and Second-Law `S_gen >= 0` entropy production
//! - Nonlinear `T^4` gray-diffuse radiative enclosure matching exact parallel-plate
//!   closed form + view-factor reciprocity/enclosure refusal tests
//! - Parker laser-flash round trip: the diffusivity comes back from the curve it generated
//!   (no measured flash data)
//! - PO-2 `LossOwnershipReceipt` thermal source intake + double-count refusal.

use fs_thermal::{
    diffusion::STEFAN_BOLTZMANN_W_M2_K4,
    domain::{
        LossOriginDomain, MAX_PARKER_TERMS, PhaseChangeLane, RadiativeEnclosure, StefanProblem1d,
        ThermalConductanceLink, ThermalDomainError, ThermalLossCreditEntry, ThermalNetwork,
        ThermalNodeKind, ThermalReservoirLink, parker_laser_flash_response,
        reconcile_thermal_loss_intake, recover_laser_flash_diffusivity, solve_stefan_1d,
    },
};

#[test]
fn g1_stefan_primary_enthalpy_matches_neumann_and_conserves_total_enthalpy() {
    let base = StefanProblem1d {
        length_m: 0.10,
        n_cells: 80,
        density_kg_m3: 900.0,
        specific_heat_j_kg_k: 2_000.0,
        conductivity_w_m_k: 2.0,
        latent_heat_j_kg: 334_000.0,
        t_melt_k: 273.15,
        t_wall_k: 323.15, // +50 K superheat => Ste = 2000*50/334000 ≈ 0.2994
        duration_s: 400.0,
        n_steps: 200,
        lane: PhaseChangeLane::PrimaryEnthalpyInclusion,
    };
    let primary = solve_stefan_1d(&base, &mut || false).unwrap();
    // Exact discrete enthalpy balance (sensible + latent == wall heat input):
    assert!(
        primary.energy_balance_defect_j_m2 < 1.0e-5 * primary.cumulative_wall_heat_in_j_m2.max(1.0),
        "Stefan enthalpy defect too large: {:.3e} vs Q_in {:.3e}",
        primary.energy_balance_defect_j_m2,
        primary.cumulative_wall_heat_in_j_m2
    );
    // Numerical melt front agrees with analytical Neumann similarity front within 3%!
    assert!(
        primary.relative_front_error < 0.03,
        "Stefan front error too large: num={:.5} m vs analytic={:.5} m (rel={:.4})",
        primary.numerical_front_m,
        primary.analytic_front_m,
        primary.relative_front_error
    );
    assert!(primary.latent_energy_j_m2 > 0.0 && primary.sensible_energy_j_m2 > 0.0);

    // Explicitly labeled ApparentHeatCapacityRegularized lane also conserves total enthalpy & tracks front:
    let reg = solve_stefan_1d(
        &StefanProblem1d {
            lane: PhaseChangeLane::ApparentHeatCapacityRegularized { half_width_k: 1.0 },
            ..base
        },
        &mut || false,
    )
    .unwrap();
    assert!(reg.energy_balance_defect_j_m2 < 1.0e-5 * reg.cumulative_wall_heat_in_j_m2.max(1.0));
    assert!(reg.relative_front_error < 0.06);
}

#[test]
fn g1_port_thermodynamic_rc_network_radiosity_reciprocity_flash_round_trip_and_po2_loss_intake() {
    // 1. Motor thermal RC network:
    //    Node 0: stator winding (Storage C=450 J/K)
    //    Node 1: slot liner (LosslessJunction - algebraic Kirchhoff node!)
    //    Node 2: housing jacket (Storage C=1200 J/K) -> coolant reservoir at 310 K
    let net = ThermalNetwork {
        nodes: vec![
            ThermalNodeKind::Storage { capacitance_j_k: 450.0 },
            ThermalNodeKind::LosslessJunction,
            ThermalNodeKind::Storage { capacitance_j_k: 1_200.0 },
        ],
        conductances: vec![
            ThermalConductanceLink { node_a: 0, node_b: 1, conductance_w_k: 12.0 },
            ThermalConductanceLink { node_a: 1, node_b: 2, conductance_w_k: 8.0 },
        ],
        reservoirs: vec![ThermalReservoirLink {
            node: 2,
            conductance_w_k: 15.0,
            reservoir_temp_k: 310.0,
        }],
    };
    // PO-2 LossOwnershipReceipt intake from EM Ohmic + Power converter + Tribology bearing friction!
    let intake = reconcile_thermal_loss_intake(
        3,
        &[
            ThermalLossCreditEntry {
                loss_ledger_id: "em_stator_copper_step0".to_string(),
                origin: LossOriginDomain::EmOhmic,
                target_node: 0,
                upstream_debit_w: 180.0,
                thermal_credit_w: 180.0,
            },
            ThermalLossCreditEntry {
                loss_ledger_id: "em_core_iron_step0".to_string(),
                origin: LossOriginDomain::EmCoreIron,
                target_node: 2,
                upstream_debit_w: 45.0,
                thermal_credit_w: 45.0,
            },
            ThermalLossCreditEntry {
                loss_ledger_id: "tribo_bearing_step0".to_string(),
                origin: LossOriginDomain::TribologyFriction,
                target_node: 2,
                upstream_debit_w: 25.0,
                thermal_credit_w: 25.0,
            },
        ],
        1.0e-12,
    )
    .unwrap();
    assert!((intake.total_thermal_credit_w - 250.0).abs() < 1.0e-12);
    assert!(intake.balance_defect_w < 1.0e-12);

    let mut temps = vec![310.0, 310.0, 310.0];
    for _ in 0..20 {
        let rcpt = net
            .step_implicit(&temps, &intake.node_sources_w, 5.0, &mut || false)
            .unwrap();
        assert!(rcpt.energy_balance_defect_j < 1.0e-10);
        assert!(rcpt.entropy_production_j_k >= 0.0);
        // Lossless junction T1 must be exact conductance-weighted average of T0 and T2:
        let t1_exact = (12.0 * rcpt.temperatures_k[0] + 8.0 * rcpt.temperatures_k[2]) / 20.0;
        assert!((rcpt.temperatures_k[1] - t1_exact).abs() < 1.0e-12);
        temps = rcpt.temperatures_k;
    }
    assert!(temps[0] > temps[1] && temps[1] > temps[2] && temps[2] > 310.0);

    // 2. Nonlinear T^4 Gray-Diffuse Radiative Enclosure: exact parallel-plate closed form!
    //    Q_12 = A * sigma * (T1^4 - T2^4) / (1/eps1 + 1/eps2 - 1)
    let area = 0.25;
    let eps1 = 0.80;
    let eps2 = 0.60;
    let t1 = 600.0;
    let t2 = 350.0;
    let encl = RadiativeEnclosure {
        areas_m2: vec![area, area],
        emissivities: vec![eps1, eps2],
        view_factors: vec![0.0, 1.0, 1.0, 0.0],
    };
    let rad = encl.solve_radiosity(&[t1, t2], 1.0e-12, 1.0e-12).unwrap();
    let t1_2 = t1 * t1;
    let t2_2 = t2 * t2;
    let q_exact = area * STEFAN_BOLTZMANN_W_M2_K4 * (t1_2 * t1_2 - t2_2 * t2_2)
        / (1.0 / eps1 + 1.0 / eps2 - 1.0);
    assert!((rad.net_heat_leaving_w[0] - q_exact).abs() < 1.0e-9);
    assert!((rad.net_heat_leaving_w[1] + q_exact).abs() < 1.0e-9);
    assert!(rad.global_heat_balance_defect_w < 1.0e-10);

    // 3. Parker laser-flash thermal diffusivity recovery (copper alpha = 1.11e-4 m^2/s, L = 2 mm):
    let l_mm = 0.002;
    let alpha_true = 1.11e-4;
    let mut times = Vec::new();
    let mut norms = Vec::new();
    for k in 0..=200 {
        let t = (k as f64) * 0.0001;
        times.push(t);
        norms.push(parker_laser_flash_response(l_mm, alpha_true, t, 80).unwrap());
    }
    let (alpha_rec, _t_half) = recover_laser_flash_diffusivity(l_mm, &times, &norms).unwrap();
    let rel_err = (alpha_rec - alpha_true).abs() / alpha_true;
    assert!(
        rel_err < 0.005,
        "laser-flash diffusivity recovery error too large: rec={alpha_rec:e} vs true={alpha_true:e} (rel={rel_err:.4})"
    );
}

#[test]
fn e4_thermal_domain_end_to_end_gate() {
    // 1. Primary-enthalpy Stefan phase-change + bit-exact replay!
    let spec = StefanProblem1d {
        length_m: 0.10,
        n_cells: 64,
        density_kg_m3: 900.0,
        specific_heat_j_kg_k: 2_000.0,
        conductivity_w_m_k: 2.0,
        latent_heat_j_kg: 334_000.0,
        t_melt_k: 273.15,
        t_wall_k: 323.15,
        duration_s: 300.0,
        n_steps: 150,
        lane: PhaseChangeLane::PrimaryEnthalpyInclusion,
    };
    let s1 = solve_stefan_1d(&spec, &mut || false).unwrap();
    let s2 = solve_stefan_1d(&spec, &mut || false).unwrap();
    let replay_exact = s1.numerical_front_m.to_bits() == s2.numerical_front_m.to_bits()
        && s1.energy_balance_defect_j_m2.to_bits() == s2.energy_balance_defect_j_m2.to_bits();
    assert!(
        replay_exact
            && s1.relative_front_error < 0.035
            && s1.energy_balance_defect_j_m2 < 1.0e-5 * s1.cumulative_wall_heat_in_j_m2
    );

    // 2. Nonlinear T^4 radiative enclosure closure:
    let rad = RadiativeEnclosure {
        areas_m2: vec![1.0, 2.0, 1.0],
        emissivities: vec![0.85, 0.70, 1.0],
        view_factors: vec![
            0.0, 0.75, 0.25,
            0.375, 0.25, 0.375,
            0.25, 0.75, 0.0,
        ],
    }
    .solve_radiosity(&[500.0, 380.0, 310.0], 1.0e-12, 1.0e-12)
    .unwrap();
    assert!(rad.global_heat_balance_defect_w < 1.0e-9);

    // 3. 3/3 hostile twin refusals:
    // H1: PO-2 duplicate loss_ledger_id double-count strictly refused!
    let dup = reconcile_thermal_loss_intake(
        2,
        &[
            ThermalLossCreditEntry {
                loss_ledger_id: "inv_switch_q1".into(),
                origin: LossOriginDomain::PowerSwitching,
                target_node: 0,
                upstream_debit_w: 15.0,
                thermal_credit_w: 15.0,
            },
            ThermalLossCreditEntry {
                loss_ledger_id: "inv_switch_q1".into(),
                origin: LossOriginDomain::PowerSwitching,
                target_node: 0,
                upstream_debit_w: 15.0,
                thermal_credit_w: 15.0,
            },
        ],
        1.0e-9,
    );
    let h1 = matches!(dup, Err(ThermalDomainError::DuplicateLossOwnership { .. }));

    // H2: Broken view-factor reciprocity strictly refused!
    let bad_rad = RadiativeEnclosure {
        areas_m2: vec![1.0, 2.0],
        emissivities: vec![0.8, 0.8],
        view_factors: vec![0.0, 1.0, 1.0, 0.0], // A1*F12 = 1.0 != A2*F21 = 2.0!
    }
    .solve_radiosity(&[400.0, 300.0], 1.0e-9, 1.0e-9);
    let h2 = matches!(bad_rad, Err(ThermalDomainError::ReciprocityViolated { .. }));

    // H3: Cooperative cancellation refused cleanly!
    let h3 = matches!(
        solve_stefan_1d(&spec, &mut || true),
        Err(ThermalDomainError::Cancelled)
    );
    assert!(h1 && h2 && h3);

    println!(
        "E4_THERMAL_DOMAIN_OK case=e4.thermal_domain seed=0 stefan_rel_err={:.4} stefan_e_def={:.3e} rad_bal_w={:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        s1.relative_front_error,
        s1.energy_balance_defect_j_m2,
        rad.global_heat_balance_defect_w
    );
}

#[test]
fn pass1_regressions_stefan_tight_conservation_parker_caps_and_radiosity_overflow() {
    // 1. True discrete flux-conservation GS residual check tightens Stefan enthalpy defect to < 1e-9 * Q_in:
    let spec = StefanProblem1d {
        length_m: 0.10,
        n_cells: 64,
        density_kg_m3: 900.0,
        specific_heat_j_kg_k: 2_000.0,
        conductivity_w_m_k: 2.0,
        latent_heat_j_kg: 334_000.0,
        t_melt_k: 273.15,
        t_wall_k: 323.15,
        duration_s: 300.0,
        n_steps: 150,
        lane: PhaseChangeLane::PrimaryEnthalpyInclusion,
    };
    let s = solve_stefan_1d(&spec, &mut || false).unwrap();
    assert!(
        s.energy_balance_defect_j_m2 < 1.0e-9 * s.cumulative_wall_heat_in_j_m2,
        "tightened Stefan enthalpy defect {:e} must be < 1e-9 * Q_in ({:e})",
        s.energy_balance_defect_j_m2,
        s.cumulative_wall_heat_in_j_m2
    );

    // 2. Parker laser-flash MAX_PARKER_TERMS + 1 refusal & exact y == 0.5 sample handling:
    assert!(matches!(
        parker_laser_flash_response(0.002, 1.0e-4, 0.005, MAX_PARKER_TERMS + 1),
        Err(ThermalDomainError::InvalidInput(_))
    ));
    let t_half_exact = 0.005_f64;
    let l = 0.002_f64;
    let (alpha_rec, t_half_rec) =
        recover_laser_flash_diffusivity(l, &[0.0, t_half_exact, 0.02], &[0.0, 0.5, 1.0]).unwrap();
    assert!((t_half_rec - t_half_exact).abs() < 1.0e-15);
    assert!((alpha_rec - (0.138_785_051_431 * l * l / t_half_exact)).abs() < 1.0e-14);

    // 3. Radiosity overflow refusal on extreme unrepresentable T^4:
    let rad_ovf = RadiativeEnclosure {
        areas_m2: vec![1.0, 1.0],
        emissivities: vec![0.8, 0.8],
        view_factors: vec![0.0, 1.0, 1.0, 0.0],
    }
    .solve_radiosity(&[1.0e100, 300.0], 1.0e-9, 1.0e-9);
    assert!(matches!(rad_ovf, Err(ThermalDomainError::InvalidInput(_))));

    // 4. Pass-2 regression: Parker short-time Fourier number Fo << 0.05 must use the exact
    //    Jacobi-theta short-time expansion rather than oscillating to 1.0 at tiny early time.
    let early = parker_laser_flash_response(0.002, 1.0e-4, 1.0e-8, 100).unwrap();
    assert!(
        early < 1.0e-12,
        "early-time Parker response (Fo=2.5e-7) must be ~0, got {early}"
    );
    // Continuity across the Fo = 0.05 switchover boundary:
    let just_below = parker_laser_flash_response(1.0, 1.0, 0.0499999, 200).unwrap();
    let just_above = parker_laser_flash_response(1.0, 1.0, 0.0500001, 200).unwrap();
    assert!(
        (just_above - just_below).abs() < 1.0e-5 && just_above > just_below,
        "Parker Jacobi-theta and eigenfunction series must match smoothly at Fo=0.05: {just_below} vs {just_above}"
    );
}
