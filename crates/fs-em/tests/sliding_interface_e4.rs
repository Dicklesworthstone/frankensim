//! E4 equivariant sliding interface with conservation receipts and sector symmetry
//! (`frankensim-ext-sliding-interface-auh5`, `e4.sliding_interface`):
//! - Manufactured rotating-interface fixture with exact analytical transfer on non-matching meshes
//! - Exact primal-dual adjointness `<M_r T u_s, q_r> == <u_s, M_s T* q_r>`, constant preservation,
//!   normal flux balance, zero spurious interface power, and discrete GCL (PO-9 / TC02)
//! - Rotational equivariance `T(theta_1 + theta_2) == T(theta_1) T(theta_2)` and Arkkio airgap torque
//! - Harmonic/Fourier lane vs single-sector Bloch reduction exact agreement on legal 4-pole motor
//! - Deliberately illegal symmetry reduction (broken/demagnetized magnet pole) caught & refused by
//!   `fs-symmetry` representation residual (A-005)
//! - Deliberately seeded spurious power injection caught & localized by disjoint PO-9 power audit.

use std::f64::consts::TAU;

use fs_em::sliding_interface::{
    CircularTraceMesh, InterfaceOrientation, SlidingInterface, SlidingInterfaceError, SlidingLane,
    admit_sector_symmetry, transfer_single_sector_bloch,
};
use fs_symmetry::ComplexSectorPhase;

#[test]
fn g1_mortar_l2_nonmatching_conservation_adjointness_gcl_and_spurious_power_localization() {
    // Non-matching circular airgap meshes: stator has 48 uniform nodes, rotor has 37 non-uniform nodes!
    let radius = 0.055;
    let length = 0.14;
    let stator = CircularTraceMesh::uniform(48, radius).unwrap();
    let rotor_angles: Vec<f64> = (0..37)
        .map(|j| {
            let base = TAU * (j as f64) / 37.0;
            // Gentle deterministic non-uniform stretch keeping angles strictly ordered in [0, 2*pi):
            let shifted = base + 0.015 * (2.0 * base).sin();
            if j == 0 { 0.0 } else { shifted }
        })
        .collect();
    let rotor = CircularTraceMesh::from_angles(rotor_angles, radius).unwrap();
    assert!(!rotor.is_uniform());

    let iface = SlidingInterface::new(
        stator.clone(),
        rotor.clone(),
        InterfaceOrientation::Positive,
        length,
        SlidingLane::MortarL2,
    )
    .unwrap();

    // Manufactured analytical stator potential u_s(phi) = 1.2 + 0.8 cos(2 phi) - 0.5 sin(3 phi)
    // and rotating-side flux density q_r(phi_r) = 0.4 + 0.7 sin(2 phi_r) + 0.3 cos(5 phi_r):
    let u_s: Vec<f64> = stator
        .angles_rad()
        .iter()
        .map(|&p| 1.2 + 0.8 * (2.0 * p).cos() - 0.5 * (3.0 * p).sin())
        .collect();
    let q_r: Vec<f64> = rotor
        .angles_rad()
        .iter()
        .map(|&p| 0.4 + 0.7 * (2.0 * p).sin() + 0.3 * (5.0 * p).cos())
        .collect();
    let theta = 0.73; // arbitrary non-grid-aligned rotation angle!
    let u_r_exact: Vec<f64> = rotor
        .angles_rad()
        .iter()
        .map(|&p| {
            let phi = p + theta;
            1.2 + 0.8 * (2.0 * phi).cos() - 0.5 * (3.0 * phi).sin()
        })
        .collect();

    let (u_r, q_s, rcpt) = iface
        .transfer(&u_s, Some(&u_r_exact), &q_r, theta, &mut || false)
        .unwrap();

    // 1. Disjoint conservation invariants hold to machine precision!
    assert!(
        rcpt.conservation.primal_dual_adjointness_defect < 1.0e-13,
        "primal-dual adjointness violated: {:e}",
        rcpt.conservation.primal_dual_adjointness_defect
    );
    assert!(
        rcpt.conservation.constant_preservation_defect < 1.0e-13,
        "constant preservation violated: {:e}",
        rcpt.conservation.constant_preservation_defect
    );
    assert!(
        rcpt.conservation.normal_flux_defect < 1.0e-13,
        "normal flux conservation violated: {:e}",
        rcpt.conservation.normal_flux_defect
    );
    assert!(rcpt.conservation.interface_power_defect_w < 1.0e-13);
    assert!(rcpt.conservation.gcl_defect < 1.0e-14);
    assert!(rcpt.conservation.stability_inf_sup_estimate > 0.90);

    // 2. Manufactured analytic transfer accuracy on non-matching P1 mortar mesh (< 1% L_inf error):
    assert!(
        rcpt.compatibility.trace_linf_mismatch < 0.015,
        "mortar transfer mismatch too large: {:e}",
        rcpt.compatibility.trace_linf_mismatch
    );

    // 3. Clean power closure passes; deliberately seeded spurious power injection at node 11 is caught & localized!
    let clean_power_def = iface
        .audit_interface_power_closure(&u_s, &q_s, &u_r, &q_r, theta, 1.0e-11, &mut || false)
        .unwrap();
    assert!(clean_power_def.abs() < 1.0e-12);

    let mut corrupted_u_r = u_r.clone();
    corrupted_u_r[11] += 2.5; // inject spurious local interface power at node 11!
    let err = iface
        .audit_interface_power_closure(
            &u_s,
            &q_s,
            &corrupted_u_r,
            &q_r,
            theta,
            1.0e-6,
            &mut || false,
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            SlidingInterfaceError::SpuriousPowerDetected { worst_node: 11, .. }
        ),
        "expected SpuriousPowerDetected localized at node 11, got {err:?}"
    );
}

#[test]
fn g1_harmonic_fourier_equivariance_bloch_sector_agreement_and_illegal_broken_magnet_refusal() {
    let radius = 0.060;
    let length = 0.120;
    let n_s = 64usize;
    let n_r = 48usize;
    let stator = CircularTraceMesh::uniform(n_s, radius).unwrap();
    let rotor = CircularTraceMesh::uniform(n_r, radius).unwrap();
    let iface = SlidingInterface::new(
        stator.clone(),
        rotor.clone(),
        InterfaceOrientation::Positive,
        length,
        SlidingLane::HarmonicFourier { max_harmonic: 12 },
    )
    .unwrap();

    // Legal 4-pole alternating N-S motor wave (harmonics 2 and 6 => m % 4 == 2, anti-periodic under pi/2!):
    let b_4pole: Vec<f64> = stator
        .angles_rad()
        .iter()
        .map(|&p| 0.9 * (2.0 * p).cos() + 0.15 * (6.0 * p + 0.3).sin())
        .collect();
    let q_r: Vec<f64> = rotor
        .angles_rad()
        .iter()
        .map(|&p| 0.5 * (2.0 * p - 0.4).sin() + 0.1 * (6.0 * p).cos())
        .collect();

    // 1. A-005 legal sector-symmetry admission passes!
    let adm = admit_sector_symmetry(
        &b_4pole,
        4,
        &[2],
        ComplexSectorPhase::antiperiodic(),
        1.0e-10,
    )
    .unwrap();
    assert!(adm.bloch_relative_residual < 1.0e-12);

    // 2. Single-sector Bloch harmonic transfer matches full-circumference harmonic transfer to machine precision!
    let theta = 0.41;
    let (u_full, _, rcpt_full) = iface
        .transfer(&b_4pole, None, &q_r, theta, &mut || false)
        .unwrap();
    let sector_0 = &b_4pole[0..(n_s / 4)];
    let u_sector = transfer_single_sector_bloch(
        sector_0,
        4,
        ComplexSectorPhase::antiperiodic(),
        n_r,
        12,
        theta,
    )
    .unwrap();
    let max_diff = u_full
        .iter()
        .zip(&u_sector)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1.0e-13,
        "single-sector Bloch transfer must match full-circumference harmonic lane: max_diff={max_diff:e}"
    );
    assert!(rcpt_full.conservation.primal_dual_adjointness_defect < 1.0e-13);
    assert!(rcpt_full.conservation.normal_flux_defect < 1.0e-13);

    // 2b. Explicit rotational group equivariance T(theta_1 + theta_2) u == T(theta_1) (T(theta_2) u):
    let iface_eq = SlidingInterface::new(
        CircularTraceMesh::uniform(n_s, radius).unwrap(),
        CircularTraceMesh::uniform(n_s, radius).unwrap(),
        InterfaceOrientation::Positive,
        length,
        SlidingLane::HarmonicFourier { max_harmonic: 12 },
    )
    .unwrap();
    let theta_1 = 0.27_f64;
    let theta_2 = 0.14_f64;
    let (u_step1, _, _) = iface_eq
        .transfer(&b_4pole, None, &b_4pole, theta_2, &mut || false)
        .unwrap();
    let (u_composed, _, _) = iface_eq
        .transfer(&u_step1, None, &b_4pole, theta_1, &mut || false)
        .unwrap();
    let (u_direct, _, _) = iface_eq
        .transfer(&b_4pole, None, &b_4pole, theta_1 + theta_2, &mut || false)
        .unwrap();
    let eq_err = u_composed
        .iter()
        .zip(&u_direct)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        eq_err < 1.0e-13,
        "rotational group equivariance T(theta_1 + theta_2) == T(theta_1) T(theta_2) failed: {eq_err:e}"
    );

    // 3. Exact rotational equivariance & Arkkio Maxwell-stress airgap torque invariance!
    let b_t_4pole: Vec<f64> = stator
        .angles_rad()
        .iter()
        .map(|&p| 0.35 * (2.0 * p + 0.5).cos())
        .collect();
    let torque_stator = iface
        .airgap_maxwell_torque_nm(false, &b_4pole, &b_t_4pole)
        .unwrap();
    let (br_rot, _, _) = iface
        .transfer(&b_4pole, None, &q_r, theta, &mut || false)
        .unwrap();
    let (bt_rot, _, _) = iface
        .transfer(&b_t_4pole, None, &q_r, theta, &mut || false)
        .unwrap();
    let torque_rotor = iface
        .airgap_maxwell_torque_nm(true, &br_rot, &bt_rot)
        .unwrap();
    // Exact analytical integral int_0^{2pi} 0.9 cos(2p) * 0.35 cos(2p + 0.5) dp = pi * 0.9 * 0.35 * cos(0.5):
    let mu0 = 4.0e-7 * core::f64::consts::PI;
    let torque_exact = (length * radius * radius / mu0) * core::f64::consts::PI * 0.9 * 0.35 * 0.5_f64.cos();
    let stator_err = (torque_stator - torque_exact).abs() / torque_exact.abs();
    let rotor_err = (torque_rotor - torque_exact).abs() / torque_exact.abs();
    assert!(
        stator_err < 0.02 && rotor_err < 0.02,
        "airgap torque must match analytic Arkkio integral on both sides: s={torque_stator:.3}, r={torque_rotor:.3}, exact={torque_exact:.3}"
    );
    // Stored InterfaceOrientation::Negative reverses torque sign deterministically:
    let iface_neg = SlidingInterface::new(
        stator.clone(),
        rotor.clone(),
        InterfaceOrientation::Negative,
        length,
        SlidingLane::HarmonicFourier { max_harmonic: 12 },
    )
    .unwrap();
    let torque_neg = iface_neg
        .airgap_maxwell_torque_nm(false, &b_4pole, &b_t_4pole)
        .unwrap();
    assert!((torque_neg + torque_stator).abs() < 1.0e-12 * torque_stator.abs().max(1.0));

    // 4. Deliberately ILLEGAL symmetry reduction (1 broken/demagnetized pole magnet out of 4) is caught & REFUSED!
    let mut broken_magnet = b_4pole.clone();
    for v in &mut broken_magnet[0..8] {
        *v *= 0.60; // 40% demagnetization on pole 1 breaks 4-sector anti-periodicity!
    }
    let bad = admit_sector_symmetry(
        &broken_magnet,
        4,
        &[2],
        ComplexSectorPhase::antiperiodic(),
        1.0e-4,
    );
    assert!(
        matches!(
            bad,
            Err(SlidingInterfaceError::IllegalSectorSymmetry {
                relative_residual,
                dominant_forbidden_harmonic: Some(_),
                ..
            }) if relative_residual > 0.05
        ),
        "broken-magnet asymmetry must be strictly refused: got {bad:?}"
    );
}

#[test]
fn e4_sliding_interface_end_to_end_gate() {
    let radius = 0.055;
    let length = 0.14;
    let stator = CircularTraceMesh::uniform(48, radius).unwrap();
    let rotor = CircularTraceMesh::uniform(36, radius).unwrap();
    let mortar = SlidingInterface::new(
        stator.clone(),
        rotor.clone(),
        InterfaceOrientation::Positive,
        length,
        SlidingLane::MortarL2,
    )
    .unwrap();
    let harmonic = SlidingInterface::new(
        stator.clone(),
        rotor.clone(),
        InterfaceOrientation::Positive,
        length,
        SlidingLane::HarmonicFourier { max_harmonic: 10 },
    )
    .unwrap();

    let u_s: Vec<f64> = stator
        .angles_rad()
        .iter()
        .map(|&p| 0.85 * (2.0 * p).cos() + 0.12 * (6.0 * p).sin())
        .collect();
    let q_r: Vec<f64> = rotor
        .angles_rad()
        .iter()
        .map(|&p| 0.45 * (2.0 * p + 0.3).sin())
        .collect();
    let theta = 0.59;

    // 1. Mortar transfer + bit-exact replay + disjoint PO-9 conservation invariants.
    let (u_m1, q_m1, rcpt_m1) = mortar
        .transfer(&u_s, None, &q_r, theta, &mut || false)
        .unwrap();
    let (u_m2, q_m2, _) = mortar
        .transfer(&u_s, None, &q_r, theta, &mut || false)
        .unwrap();
    let replay_exact = u_m1.iter().zip(&u_m2).all(|(a, b)| a.to_bits() == b.to_bits())
        && q_m1.iter().zip(&q_m2).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        replay_exact
            && rcpt_m1.conservation.primal_dual_adjointness_defect < 1.0e-13
            && rcpt_m1.conservation.constant_preservation_defect < 1.0e-13
            && rcpt_m1.conservation.normal_flux_defect < 1.0e-13
            && rcpt_m1.conservation.gcl_defect < 1.0e-14
    );

    // 2. Legal 4-sector Bloch reduction matches full-circumference harmonic transfer!
    let adm = admit_sector_symmetry(
        &u_s,
        4,
        &[2],
        ComplexSectorPhase::antiperiodic(),
        1.0e-10,
    )
    .unwrap();
    let (u_h, _, _) = harmonic
        .transfer(&u_s, None, &q_r, theta, &mut || false)
        .unwrap();
    let u_sec = transfer_single_sector_bloch(
        &u_s[0..12],
        4,
        ComplexSectorPhase::antiperiodic(),
        36,
        10,
        theta,
    )
    .unwrap();
    let sector_diff = u_h
        .iter()
        .zip(&u_sec)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(sector_diff < 1.0e-13 && adm.bloch_relative_residual < 1.0e-12);

    // 3. 3/3 hostile twin refusals:
    // H1: broken-magnet illegal sector symmetry refused!
    let mut broken = u_s.clone();
    broken[0] *= 0.5;
    let h1 = matches!(
        admit_sector_symmetry(&broken, 4, &[2], ComplexSectorPhase::antiperiodic(), 1.0e-4),
        Err(SlidingInterfaceError::IllegalSectorSymmetry { .. })
    );
    // H2: seeded spurious power injection refused & localized (primal mismatch AND flux mismatch)!
    let mut bad_u = u_m1.clone();
    bad_u[5] += 1.5;
    let h2 = matches!(
        mortar.audit_interface_power_closure(&u_s, &q_m1, &bad_u, &q_r, theta, 1.0e-6, &mut || false),
        Err(SlidingInterfaceError::SpuriousPowerDetected { worst_node: 5, .. })
    );
    let mut bad_q_s = q_m1.clone();
    bad_q_s[3] += 12.0;
    assert!(matches!(
        mortar.audit_interface_power_closure(&u_s, &bad_q_s, &u_m1, &q_r, theta, 1.0e-6, &mut || false),
        Err(SlidingInterfaceError::SpuriousPowerDetected { .. })
    ));
    // Budget cap refusal (MAX_SLIDING_NODES + 1):
    assert!(matches!(
        CircularTraceMesh::uniform(fs_em::sliding_interface::MAX_SLIDING_NODES + 1, radius),
        Err(SlidingInterfaceError::InvalidInput(_))
    ));
    // H3: cooperative cancellation refused cleanly!
    let h3 = matches!(
        mortar.transfer(&u_s, None, &q_r, theta, &mut || true),
        Err(SlidingInterfaceError::Cancelled)
    );
    assert!(h1 && h2 && h3);

    println!(
        "E4_SLIDING_INTERFACE_OK case=e4.sliding_interface seed=0 adj_defect={:.3e} flux_defect={:.3e} gcl_defect={:.3e} sector_diff={sector_diff:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        rcpt_m1.conservation.primal_dual_adjointness_defect,
        rcpt_m1.conservation.normal_flux_defect,
        rcpt_m1.conservation.gcl_defect
    );
}
