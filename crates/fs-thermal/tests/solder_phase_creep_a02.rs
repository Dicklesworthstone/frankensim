//! Unit, analytical, `DepositionSimulation` First-Law energy-conservation,
//! eutectic/mushy phase-fraction, entropy, creep-regression, and refusal tests
//! for `fs_thermal::solder_phase_creep` (`frankensim-7sga6.5.2`, A02).

#![deny(unsafe_code)]

use fs_blake3::hash_bytes;
use fs_thermal::enthalpy::{
    Boundary, CellGeometry, CellId, DepositedCell, DepositionBudget, DepositionSimulation, Event,
    MaterialId, StepConfig, ThermalLaw, TimedEvent,
};
use fs_thermal::solder_phase_creep::{
    CaloricCapacityProvenance, CaloricReferenceSpec, DscPhasePath, MOLAR_GAS_CONSTANT_J_MOL_K,
    SolderPhaseCreepError, SolderPhaseThermalLaw, fit_norton_arrhenius_diagnostic,
    refuse_pure_element_solder_mixing,
};

fn sac305_heating_law() -> SolderPhaseThermalLaw {
    SolderPhaseThermalLaw::from_validated_values(
        "sac305".into(),
        DscPhasePath::Heating,
        490.15,
        493.15,
        65_100.0,
        7350.0,
        CaloricReferenceSpec {
            t_ref_k: 293.15,
            h_ref_j_kg: 0.0,
            cp_solid_j_kg_k: 232.0,
            cp_liquid_j_kg_k: 260.0,
            t_min_k: 250.0,
            t_max_k: 560.0,
            provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                basis_label: "unit oracle: Kester 232 J/(kg K) solid, 260 J/(kg K) liquid".into(),
            },
        },
        vec![hash_bytes(b"sac305-oracle")],
    )
    .expect("SAC305 heating law")
}

fn sn63pb37_heating_law() -> SolderPhaseThermalLaw {
    SolderPhaseThermalLaw::from_validated_values(
        "sn63pb37".into(),
        DscPhasePath::Heating,
        456.15,
        456.15,
        42_600.0,
        8390.0,
        CaloricReferenceSpec {
            t_ref_k: 293.15,
            h_ref_j_kg: 0.0,
            cp_solid_j_kg_k: 176.0,
            cp_liquid_j_kg_k: 200.0,
            t_min_k: 250.0,
            t_max_k: 540.0,
            provenance: CaloricCapacityProvenance::ExplicitCallerReference {
                basis_label: "unit oracle: Sn63Pb37 eutectic reference".into(),
            },
        },
        vec![hash_bytes(b"sn63pb37-oracle")],
    )
    .expect("Sn63Pb37 eutectic law")
}

#[test]
fn solder_phase_laws_drive_deposition_simulation_with_exact_first_law_and_eutectic_plateau() {
    let sac = sac305_heating_law();
    let sn63 = sn63pb37_heating_law();
    assert!(!sac.is_eutectic());
    assert!(sn63.is_eutectic());

    // 1. Exact roundtrip h(T) <-> T(h) and liquid fraction for SAC305 mushy zone.
    let h_sol = sac.specific_enthalpy_j_kg(480.0, 0.0).unwrap();
    let h_mid = sac.specific_enthalpy_j_kg(491.65, 0.0).unwrap();
    let h_liq = sac.specific_enthalpy_j_kg(510.0, 0.0).unwrap();
    assert!((sac.temperature_from_enthalpy_k(h_sol).unwrap() - 480.0).abs() < 1.0e-12);
    assert!((sac.temperature_from_enthalpy_k(h_mid).unwrap() - 491.65).abs() < 1.0e-12);
    assert!((sac.temperature_from_enthalpy_k(h_liq).unwrap() - 510.0).abs() < 1.0e-12);
    assert_eq!(sac.liquid_fraction(h_sol).unwrap(), 0.0);
    assert!((sac.liquid_fraction(h_mid).unwrap() - 0.5).abs() < 1.0e-12);
    assert_eq!(sac.liquid_fraction(h_liq).unwrap(), 1.0);

    // 2. Exact isothermal eutectic plateau for Sn63Pb37: f_L = 0.0, 0.5, 1.0 all map to 456.15 K,
    // and exact entropy change across the plateau equals L / T_eutectic!
    let h_eut_0 = sn63.specific_enthalpy_j_kg(456.15, 0.0).unwrap();
    let h_eut_half = sn63.specific_enthalpy_j_kg(456.15, 0.5).unwrap();
    let h_eut_1 = sn63.specific_enthalpy_j_kg(456.15, 1.0).unwrap();
    assert!((sn63.temperature_from_enthalpy_k(h_eut_half).unwrap() - 456.15).abs() < 1.0e-14);
    assert!((sn63.liquid_fraction(h_eut_half).unwrap() - 0.5).abs() < 1.0e-14);
    let ds_eut = sn63
        .specific_entropy_change_j_kg_k(h_eut_0, h_eut_1)
        .unwrap()
        .unwrap();
    assert!((ds_eut - 42_600.0 / 456.15).abs() < 1.0e-12);

    // 3. Drive real fs-thermal::enthalpy::DepositionSimulation through full melting
    // of a 14 mg Sn63Pb37 eutectic solder joint and a 14 mg SAC305 joint under constant
    // heat input P = 0.20 W (adiabatic free surface, htc = 0), verifying exact First-Law
    // balance and distinct phase-transition progress!
    let mass_kg = 14.0e-6; // 14 mg (Fros et al. 2022 DSC mid-mass knot)
    let mat_sac = MaterialId(1);
    let mat_sn63 = MaterialId(2);
    let cell_sac = CellId(1);
    let cell_sn63 = CellId(2);
    let h0_sac = sac.specific_enthalpy_j_kg(440.0, 0.0).unwrap();
    let h0_sn63 = sn63.specific_enthalpy_j_kg(440.0, 0.0).unwrap();

    let geom = |rho: f64| CellGeometry {
        start_m: [0.0, 0.0, 0.0],
        end_m: [0.001, 0.0, 0.0],
        volume_m3: mass_kg / rho,
        surface_area_m2: 6.0e-6,
    };
    let heated_bc_sac = Boundary {
        ambient_k: 440.0,
        htc_w_m2_k: 0.0,
        reservoir: None,
        source_w: 0.20,
    };
    let heated_bc_sn63 = Boundary {
        ambient_k: 440.0,
        htc_w_m2_k: 0.0,
        reservoir: None,
        source_w: 0.14,
    };
    let schedule = vec![
        TimedEvent {
            time_s: 0.0,
            event: Event::Birth(DepositedCell {
                id: cell_sac,
                segment_id: 1,
                body_id: 1,
                material_id: mat_sac,
                mass_kg,
                specific_h_j_kg: h0_sac,
                geometry: geom(sac.density_kg_m3),
                boundary: heated_bc_sac,
            }),
        },
        TimedEvent {
            time_s: 0.0,
            event: Event::Birth(DepositedCell {
                id: cell_sn63,
                segment_id: 2,
                body_id: 2,
                material_id: mat_sn63,
                mass_kg,
                specific_h_j_kg: h0_sn63,
                geometry: geom(sn63.density_kg_m3),
                boundary: heated_bc_sn63,
            }),
        },
    ];
    let sim0 = DepositionSimulation::new(
        schedule,
        &[(mat_sac, &sac), (mat_sn63, &sn63)],
        DepositionBudget {
            max_cells: 4,
            max_links: 4,
            max_events: 8,
            max_substeps: 10_000,
        },
    )
    .expect("create DepositionSimulation");
    let cfg = StepConfig {
        max_dt_s: 0.05,
        energy_tolerance_j: 1.0e-11,
    };
    // At t = 1.5 s:
    // - Sn63Pb37 (0.14 W -> dh = 15.0 kJ/kg): needs 2.84 kJ/kg to reach 456.15 K, so it is
    //   firmly ON THE ISOTHERMAL EUTECTIC PLATEAU (T == 456.15 K, f_L ~ 0.285)!
    // - SAC305 (0.20 W -> dh = 21.43 kJ/kg): needs 11.63 kJ/kg to reach 490.15 K, so it is
    //   partially molten inside its mushy zone (490.15 < T < 493.15 K, f_L ~ 0.149)!
    let (sim1, audit1) = sim0.advance_to(1.5, cfg, || Ok(())).expect("advance to 1.5s");
    assert!(audit1.residual_j.abs() < 1.0e-12);
    let t_sn63_1 = sim1.temperature_k(cell_sn63).unwrap();
    let fl_sn63_1 = sn63
        .liquid_fraction(sim1.cells()[&cell_sn63].specific_h_j_kg)
        .unwrap();
    let t_sac_1 = sim1.temperature_k(cell_sac).unwrap();
    let fl_sac_1 = sac
        .liquid_fraction(sim1.cells()[&cell_sac].specific_h_j_kg)
        .unwrap();
    assert!((t_sn63_1 - 456.15).abs() < 1.0e-11);
    assert!(fl_sn63_1 > 0.25 && fl_sn63_1 < 0.35);
    assert!(t_sac_1 > 490.15 && t_sac_1 < 493.15);
    assert!(fl_sac_1 > 0.10 && fl_sac_1 < 0.25);

    // Advance to t = 5.6 s: BOTH alloys are fully liquid inside [495, 535 K] <= t_max_k = 540 K!
    let (sim2, audit2) = sim1.advance_to(5.6, cfg, || Ok(())).expect("advance to 5.6s");
    assert!(audit2.residual_j.abs() < 1.0e-12);
    assert_eq!(
        sn63.liquid_fraction(sim2.cells()[&cell_sn63].specific_h_j_kg)
            .unwrap(),
        1.0
    );
    assert_eq!(
        sac.liquid_fraction(sim2.cells()[&cell_sac].specific_h_j_kg)
            .unwrap(),
        1.0
    );
    assert!(sim2.temperature_k(cell_sn63).unwrap() > 456.15);
    assert!(sim2.temperature_k(cell_sac).unwrap() > 493.15);

    // Overheating past t_max_k = 540 K MUST be refused cleanly with DepositionError::MaterialDomain!
    assert!(matches!(
        sim2.advance_to(8.0, cfg, || Ok(())),
        Err(fs_thermal::enthalpy::DepositionError::MaterialDomain)
    ));
}

#[test]
fn solder_pure_element_mixing_interface_refusal_and_norton_arrhenius_recovery() {
    // 1. Pure Sn + Pb mixing MUST refuse!
    assert!(matches!(
        refuse_pure_element_solder_mixing(&["tin-pure", "lead-pure"]),
        Err(SolderPhaseCreepError::PureElementMixingRefused { .. })
    ));

    // 2. Bulk solder law MUST refuse substrate/intermetallic bond claim without ordered interface!
    let sac = sac305_heating_law();
    assert!(matches!(
        sac.require_substrate_interface(None, "cu-sn-intermetallic-bond-strength"),
        Err(SolderPhaseCreepError::IntermetallicInterfaceRequired { .. })
    ));

    // 3. Exact analytical recovery of Norton-Arrhenius diagnostic regression!
    let a_true = 2.5e5_f64;
    let n_true = 3.2_f64;
    let qa_true = 58_000.0_f64;
    let s_ref = 1.0e6_f64;
    let pts: Vec<(f64, f64, f64)> = [
        (393.0_f64, 1.0e6_f64),
        (405.0_f64, 2.0e6_f64),
        (423.0_f64, 5.0e6_f64),
        (438.0_f64, 7.0e6_f64),
        (400.0_f64, 4.0e6_f64),
    ]
    .into_iter()
    .map(|(t, s)| {
        let r = a_true * (s / s_ref).powf(n_true) * (-qa_true / (MOLAR_GAS_CONSTANT_J_MOL_K * t)).exp();
        (t, s, r)
    })
    .collect();
    let fit = fit_norton_arrhenius_diagnostic(&pts, s_ref).expect("exact regression");
    assert!(!fit.is_qualified_constitutive_law);
    assert!((fit.stress_exponent_n - n_true).abs() < 1.0e-11);
    assert!((fit.activation_energy_j_mol - qa_true).abs() / qa_true < 1.0e-11);
    assert!((fit.pre_exponential_1_s - a_true).abs() / a_true < 1.0e-11);
    assert!(fit.max_abs_log_residual < 1.0e-12);
}
