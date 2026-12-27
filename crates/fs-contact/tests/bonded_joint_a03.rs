//! Analytical oracles, Clapeyron energy conservation, equilibrium, and refusal
//! unit tests for `fs_contact::bonded_joint` (`frankensim-7sga6.5.3` / A03).

#![deny(unsafe_code)]

use fs_blake3::hash_bytes;
use fs_contact::bonded_joint::{
    AdherendStrip, AdhesiveBondline, BondedJointError, LapShearJointLimit, VolkersenSingleLapJoint,
};

#[test]
fn volkersen_symmetric_and_asymmetric_exact_equilibrium_energy_and_limits() {
    // 1. Symmetric aluminum 2024-T3 lap joint bonded with EA9394 dry shear modulus (1.461 GPa).
    let al = AdherendStrip {
        label: "2024-T3 2.0 mm".into(),
        young_modulus_pa: 73.1e9,
        thickness_m: 0.002,
    };
    let bond_thin = AdhesiveBondline {
        label: "EA9394 dry 0.15 mm".into(),
        source_pack_id: "henkel-loctite-ea9394-cured-2015".into(),
        shear_modulus_pa: 1.461e9,
        thickness_m: 0.000_15,
        receipt_hashes: vec![hash_bytes(b"ea9394-dry-oracle")],
    };
    let bond_thick = AdhesiveBondline {
        label: "EA9394 dry 0.60 mm".into(),
        source_pack_id: "henkel-loctite-ea9394-cured-2015".into(),
        shear_modulus_pa: 1.461e9,
        thickness_m: 0.000_60,
        receipt_hashes: vec![hash_bytes(b"ea9394-dry-oracle")],
    };
    let j_thin = VolkersenSingleLapJoint::new(
        al.clone(),
        al.clone(),
        bond_thin,
        0.025,
        0.025,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
    )
    .expect("thin joint");
    let j_thick = VolkersenSingleLapJoint::new(
        al.clone(),
        al.clone(),
        bond_thick,
        0.025,
        0.025,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
    )
    .expect("thick joint");

    let s_thin = j_thin.solve(5_000.0).expect("solve thin");
    let s_thick = j_thick.solve(5_000.0).expect("solve thick");

    // Exact symmetric Volkersen closed form: K_t = omega * coth(omega).
    let kt_exact = s_thin.omega / s_thin.omega.tanh();
    assert!((s_thin.shear_concentration_factor - kt_exact).abs() / kt_exact < 1.0e-12);
    assert!((s_thin.tau_left_end_pa - s_thin.tau_right_end_pa).abs() / s_thin.tau_max_pa < 1.0e-13);
    assert!(s_thin.relative_equilibrium_error < 1.0e-13);
    assert!(s_thin.relative_energy_error < 1.0e-12);
    assert!(s_thick.relative_equilibrium_error < 1.0e-13);
    assert!(s_thick.relative_energy_error < 1.0e-12);
    // Thicker bondline lowers shear-lag peaking (smaller K_t) while increasing elongation!
    assert!(s_thick.shear_concentration_factor < s_thin.shear_concentration_factor);
    assert!(s_thick.relative_elongation_m > s_thin.relative_elongation_m);

    // 2. Soft/thick-bondline rigid-adherend limit (omega -> 0): K_t -> 1.0 and uniform shear!
    let bond_soft = AdhesiveBondline {
        label: "Soft silicone 2 mm".into(),
        source_pack_id: "silicone-oracle".into(),
        shear_modulus_pa: 2.0e6,
        thickness_m: 0.002,
        receipt_hashes: vec![],
    };
    let j_soft = VolkersenSingleLapJoint::new(
        al.clone(),
        al.clone(),
        bond_soft,
        0.010,
        0.025,
        "2024-T3 bare PAA",
        "5d @ 298.15 K",
    )
    .expect("soft joint");
    let s_soft = j_soft.solve(500.0).expect("solve soft");
    assert!(s_soft.omega < 0.05);
    assert!((s_soft.shear_concentration_factor - 1.0).abs() < 1.0e-3);
    assert!(s_soft.relative_equilibrium_error < 1.0e-13);
    assert!(s_soft.relative_energy_error < 1.0e-12);

    // 3. Asymmetric joint (steel adherend 2 vs aluminum adherend 1):
    //    stiffer adherend 2 pulls peak shear to x = -L/2 (loaded end of softer adherend 1)!
    let steel = AdherendStrip {
        label: "Steel 3.0 mm".into(),
        young_modulus_pa: 205.0e9,
        thickness_m: 0.003,
    };
    let bond_asym = AdhesiveBondline {
        label: "EA9394 dry 0.15 mm".into(),
        source_pack_id: "henkel-loctite-ea9394-cured-2015".into(),
        shear_modulus_pa: 1.461e9,
        thickness_m: 0.000_15,
        receipt_hashes: vec![],
    };
    let j_asym = VolkersenSingleLapJoint::new(
        al,
        steel,
        bond_asym,
        0.025,
        0.025,
        "Al/Steel",
        "5d @ 298.15 K",
    )
    .expect("asym joint");
    let s_asym = j_asym.solve(5_000.0).expect("solve asym");
    assert!(s_asym.tau_left_end_pa > 1.5 * s_asym.tau_right_end_pa);
    assert!(s_asym.relative_equilibrium_error < 1.0e-13);
    assert!(s_asym.relative_energy_error < 1.0e-12);

    // 4. Data-authority refusals: missing Poisson ratio, bulk-as-joint strength, substrate/cure mismatch.
    assert!(matches!(
        AdhesiveBondline::from_isotropic_e_and_nu("NoNu", "ea9466", 1.7e9, None, 0.0002, vec![]),
        Err(BondedJointError::MissingShearOrPoissonModulus { .. })
    ));
    assert!(matches!(
        VolkersenSingleLapJoint::refuse_bulk_strength_as_joint_limit("ea9466", "tensile-strength"),
        Err(BondedJointError::BulkPropertyNotJointStrength { .. })
    ));
    let good_limit = LapShearJointLimit {
        source_pack_id: "henkel-loctite-ea9394-cured-2015".into(),
        substrate_preparation: "2024-T3 bare PAA".into(),
        cure_schedule: "5d @ 298.15 K".into(),
        temperature_k: 298.15,
        lap_shear_strength_pa: 28.9e6,
        receipt_hash: hash_bytes(b"lap-limit"),
    };
    let (u_avg, u_peak) = j_thin
        .check_lap_shear_utilization(&s_thin, &good_limit)
        .expect("matched substrate & cure");
    assert!(u_peak > u_avg && u_avg > 0.0);
    let mut bad_sub = good_limit.clone();
    bad_sub.substrate_preparation = "6061-T6 solvent wipe".into();
    assert!(matches!(
        j_thin.check_lap_shear_utilization(&s_thin, &bad_sub),
        Err(BondedJointError::SubstrateOrCureMismatch {
            field: "substrate_preparation",
            ..
        })
    ));
    let mut bad_cure = good_limit;
    bad_cure.cure_schedule = "24h @ 298.15 K".into();
    assert!(matches!(
        j_thin.check_lap_shear_utilization(&s_thin, &bad_cure),
        Err(BondedJointError::SubstrateOrCureMismatch {
            field: "cure_schedule",
            ..
        })
    ));

    println!(
        "volkersen_oracle: thin Kt={:.3} (omega={:.3}) thick Kt={:.3} asym_left/right={:.2}x E_err={:.2e}",
        s_thin.shear_concentration_factor,
        s_thin.omega,
        s_thick.shear_concentration_factor,
        s_asym.tau_left_end_pa / s_asym.tau_right_end_pa,
        s_asym.relative_energy_error
    );
}
