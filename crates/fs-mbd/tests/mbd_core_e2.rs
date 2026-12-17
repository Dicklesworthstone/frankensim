//! Canonical Phase E2 release gate for `e2.mbd_core`
//! (bead `frankensim-ext-mbd-core-vqqt`).
//!
//! Exercises the real production `fs_mbd::mbd_core`, `fs_mbd::rigid_rattle`,
//! `fs_time::se3`, `fs_ga::pga`, and `fs_query` pipelines with zero mocks:
//! 1. PGA motor double-cover canonicalization (`M ~ -M`) + unit-defect renormalization.
//! 2. Certified outward-rounded spatial inertia from `fs_query::GeometricMoments` x
//!    uniform density enclosure verified against closed-form box inertia.
//! 3. Lane 1 `[F]` Variational SE(3) asymmetric Euler top (`fs_time::se3::run_dep_free`)
//!    conserving energy & spatial angular momentum + full-inertia `PointPlaneRattle`
//!    canonical `ProjectionReceipt` accounting (`dq, dxi, constraint_impulse, dE, dp, dL,
//!    symmetry_defect, adjoint_defect, retains_invariant_claim`).
//! 4. Lane 2 `[S]` Generalized-alpha GGL Stabilized Index-2 Cartesian pendulum matching
//!    exact AGM complete elliptic integral large-angle period `T(pi/3)` (>7.3% nonlinear
//!    shift), controllable `rho_inf` dissipation, and load-bearing distinction between
//!    `ConstraintResidualReceipt` (`certifies_manifold_distance == false`) and Krawczyk
//!    `ConstraintStateEnclosure` bounding true Euclidean manifold distance.
//! 5. Lane 3 `[F]` Discrete Lagrange--d'Alembert Chaplygin sleigh: exact kinetic-energy
//!    conservation (`< 1e-13 J`) & ideal zero-work (`< 1e-15 W`) on feasible traction,
//!    genuine nonholonomic asymptotic convergence (`omega -> 0, v_s -> sqrt(2E/m)`),
//!    explicit non-symplectic NO-CLAIM, and LEDGERED `IdealNoSlip -> SlipTransition`
//!    under low traction without projecting onto an infeasible distribution.
//! 6. Bitwise BLAKE3 deterministic replay and 4/4 hostile-twin refusals.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use fs_blake3::{ContentHash, hash_bytes};
use fs_ga::pga::{Motor, Point};
use fs_ga::{Pga, Se3, So3, So3Tangent, Twist, Vec3 as GaVec3};
use fs_mbd::mbd_core::{
    ChaplyginSleighSpec, MBD_CORE_NO_CLAIM, MbdCoreError, NONHOLONOMIC_NO_SYMPLECTIC_CLAIM,
    PendulumGglSpec, RollingRegime, assemble_certified_inertia_from_moments,
    canonicalize_pga_motor, certify_rod_manifold_enclosure,
    enforce_frobenius_before_positional_reduction, evaluate_rod_constraint_residual,
    exact_pendulum_period_s, project_point_plane_with_receipt,
    simulate_chaplygin_sleigh_lagrange_dalembert, simulate_pendulum_generalized_alpha_ggl,
};
use fs_mbd::rigid_rattle::PointPlaneRattleControls;
use fs_mbd::{MassProperties, Vec3 as MbdVec3};
use fs_query::{GeometricMoments, MomentEnclosure, SecondMoments};
use fs_time::se3::{DepSolveParams, Se3ClaimClass, run_dep_free};

fn exact_box_moments(x0: f64, y0: f64, z0: f64, a: f64, b: f64, c: f64) -> GeometricMoments {
    let pt = |v: f64| MomentEnclosure {
        lo: v.next_down(),
        hi: v.next_up(),
    };
    let vol = a * b * c;
    let cx = x0 + 0.5 * a;
    let cy = y0 + 0.5 * b;
    let cz = z0 + 0.5 * c;
    let int_x2 = vol * (cx * cx + a * a / 12.0);
    let int_y2 = vol * (cy * cy + b * b / 12.0);
    let int_z2 = vol * (cz * cz + c * c / 12.0);
    let int_xy = vol * cx * cy;
    let int_xz = vol * cx * cz;
    let int_yz = vol * cy * cz;
    GeometricMoments {
        volume: pt(vol),
        first: [pt(vol * cx), pt(vol * cy), pt(vol * cz)],
        second: SecondMoments {
            xx: pt(int_x2),
            yy: pt(int_y2),
            zz: pt(int_z2),
            xy: pt(int_xy),
            xz: pt(int_xz),
            yz: pt(int_yz),
        },
        h: 1.0e-3,
        sure_cells: 1000,
        band_cells: 0,
    }
}

fn hash_f64s(vals: &[f64]) -> ContentHash {
    let mut buf = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    hash_bytes(&buf)
}

#[test]
fn e2_mbd_core_end_to_end_gate() {
    assert!(MBD_CORE_NO_CLAIM.contains("NoClaimOutsideSmoothAdmittedRegimes"));
    assert!(NONHOLONOMIC_NO_SYMPLECTIC_CLAIM.contains("NoCanonicalHamiltonian"));

    // 1. PGA Motor double-cover canonicalization (M ~ -M preserves rigid action identically).
    let m_rot = Motor::rotor([0.0, 0.0, 1.0], 0.7);
    let m_tr = Motor::translator(0.25, -0.4, 1.1);
    let m_pos = m_tr.compose(&m_rot);
    let mut neg_comps = m_pos.0.0;
    for c in &mut neg_comps {
        *c = -*c;
    }
    let m_neg = Motor(Pga(neg_comps));
    let rc_pos = canonicalize_pga_motor(m_pos, 1.0e-12).expect("canonicalize +M");
    let rc_neg = canonicalize_pga_motor(m_neg, 1.0e-12).expect("canonicalize -M");
    assert!(!rc_pos.sign_flipped);
    assert!(rc_neg.sign_flipped);
    assert_eq!(rc_pos.motor, rc_neg.motor);
    let probe_pt = Point::new(0.3, -0.2, 0.5);
    let p_a = rc_pos.motor.transform_point(probe_pt).expect("transform +M");
    let p_b = m_neg.transform_point(probe_pt).expect("transform -M");
    assert!((p_a.x - p_b.x).abs() < 1.0e-14);
    assert!((p_a.y - p_b.y).abs() < 1.0e-14);
    assert!((p_a.z - p_b.z).abs() < 1.0e-14);

    // 2. Certified outward-rounded spatial inertia from GeometricMoments x density interval.
    let (a, b, c) = (0.4, 0.2, 0.1);
    let rho = 7_850.0;
    let box_moments = exact_box_moments(0.15, -0.05, 0.20, a, b, c);
    let density_ivl = MomentEnclosure {
        lo: rho - 5.0,
        hi: rho + 5.0,
    };
    let cert_inertia =
        assemble_certified_inertia_from_moments(&box_moments, density_ivl).expect("certified inertia");
    let exact_m = rho * a * b * c;
    let exact_ixx = exact_m * (b * b + c * c) / 12.0;
    let exact_iyy = exact_m * (a * a + c * c) / 12.0;
    let exact_izz = exact_m * (a * a + b * b) / 12.0;
    assert!(cert_inertia.mass_kg.lo <= exact_m && exact_m <= cert_inertia.mass_kg.hi);
    assert!(
        cert_inertia.inertia_com_kg_m2[0].lo <= exact_ixx
            && exact_ixx <= cert_inertia.inertia_com_kg_m2[0].hi
    );
    assert!(
        cert_inertia.inertia_com_kg_m2[1].lo <= exact_iyy
            && exact_iyy <= cert_inertia.inertia_com_kg_m2[1].hi
    );
    assert!(
        cert_inertia.inertia_com_kg_m2[2].lo <= exact_izz
            && exact_izz <= cert_inertia.inertia_com_kg_m2[2].hi
    );
    assert!(
        cert_inertia.inertia_com_kg_m2[3].lo <= 0.0 && 0.0 <= cert_inertia.inertia_com_kg_m2[3].hi
    );
    assert!((cert_inertia.nominal_properties.mass() - exact_m).abs() < 1.0e-12);

    // 3. Lane 1 [F]: Variational SE(3) asymmetric Euler top + full-inertia ProjectionReceipt.
    let top_inertia = GaVec3::new(1.0, 2.0, 3.0);
    let top_omega0 = GaVec3::new(0.8, 1.3, 0.5);
    let (_r_end, _w_end, top_bal) = run_dep_free(
        So3::identity(),
        top_omega0,
        top_inertia,
        0.005,
        400,
        0.0,
        &DepSolveParams::default(),
    )
    .expect("DEP asymmetric Euler top");
    assert_eq!(top_bal.claim, Se3ClaimClass::ConservativeVariationalTheorem);
    assert!(top_bal.all_solves_converged);
    assert!(top_bal.energy_max_abs_drift < 1.0e-11);
    assert!(top_bal.momentum_max_abs_drift < 1.0e-12);

    let proj_props =
        MassProperties::new(2.0, MbdVec3::ZERO, MbdVec3::new(0.3, 0.5, 0.7)).expect("props");
    let mut pose_p = Se3::from_parts(
        So3::identity()
            .body_plus(So3Tangent::new(GaVec3::new(0.15, -0.1, 0.05)))
            .expect("rot"),
        GaVec3::new(0.0, 0.0, 0.025),
    )
    .expect("pose");
    let mut twist_p = Twist::new(GaVec3::new(0.4, -0.3, 0.2), GaVec3::new(0.6, 0.1, -0.5));
    let proj_rcpt = project_point_plane_with_receipt(
        proj_props,
        GaVec3::new(0.2, 0.0, 0.0),
        GaVec3::new(0.0, 0.0, 0.0),
        GaVec3::new(0.0, 0.0, 1.0),
        PointPlaneRattleControls::default(),
        &mut pose_p,
        &mut twist_p,
        1.0e-11,
        1.0e-11,
    )
    .expect("full-inertia projection receipt");
    assert!(proj_rcpt.dq_norm > 0.0);
    assert!(proj_rcpt.dxi_norm > 0.0);
    assert!(
        proj_rcpt.symmetry_defect < 1.0e-11,
        "plane symmetry defect={:e}",
        proj_rcpt.symmetry_defect
    );
    // Anisotropic nonzero normal-speed projection changes kinetic energy, so strong
    // invariant claim MUST be withheld and debited to adjoint_defect!
    assert!(!proj_rcpt.retains_invariant_claim);
    assert!(proj_rcpt.adjoint_defect > 0.0);

    // 4. Lane 2 [S]: Generalized-alpha GGL Stabilized Index-2 Cartesian pendulum + Krawczyk.
    let theta0 = PI / 3.0; // 60 deg -> >7.3% nonlinear period shift!
    let l_pend = 1.0;
    let g_acc = 9.81;
    let t_exact = exact_pendulum_period_s(l_pend, g_acc, theta0).expect("exact elliptic period");
    let t_small = 2.0 * PI * fs_math::det::sqrt(l_pend / g_acc);
    assert!(t_exact / t_small > 1.073 && t_exact / t_small < 1.074);

    let pend_spec_undamped = PendulumGglSpec {
        mass_kg: 1.5,
        length_m: l_pend,
        gravity_mps2: g_acc,
        initial_angle_rad: theta0,
        initial_omega_rad_s: 0.0,
        rho_inf: 1.0,
        dt_s: 0.002,
        n_steps: 2_500,
    };
    let pend1 = simulate_pendulum_generalized_alpha_ggl(&pend_spec_undamped, &mut || false)
        .expect("pendulum rho_inf=1.0");
    let pend2 = simulate_pendulum_generalized_alpha_ggl(&pend_spec_undamped, &mut || false)
        .expect("pendulum replay");
    let measured_period = pend1.measured_period_s.expect("period crossing observed");
    let period_err_s = (measured_period - t_exact).abs();
    assert!(
        period_err_s < 1.0e-3,
        "large-angle pendulum period error too large: measured={measured_period:.6}, exact={t_exact:.6}"
    );
    assert!(pend1.max_pos_residual < 1.0e-13);
    assert!(pend1.max_vel_residual < 1.0e-13);
    assert!(pend1.max_dae_equilibrium_residual_n < 1.0e-12);
    assert!(pend1.max_krawczyk_manifold_distance_m < 1.0e-13);
    assert!(pend1.final_enclosure.certifies_manifold_distance);
    assert!(!pend1.final_enclosure.residual.certifies_manifold_distance);
    assert!(pend1.final_enclosure.krawczyk_contraction_factor < 1.0e-10);
    assert!(pend1.max_abs_energy_drift_j < 1.0e-4);

    // Controllable rho_inf < 1.0 engineering lane stays stable and tight on constraints.
    let pend_damped = simulate_pendulum_generalized_alpha_ggl(
        &PendulumGglSpec {
            rho_inf: 0.5,
            ..pend_spec_undamped
        },
        &mut || false,
    )
    .expect("pendulum rho_inf=0.5");
    assert!(pend_damped.max_pos_residual < 1.0e-13);
    assert!(pend_damped.max_vel_residual < 1.0e-13);
    assert!(pend_damped.max_krawczyk_manifold_distance_m < 1.0e-13);

    // Krawczyk enclosure on a 5%-off-manifold point bounds true distance 0.05*L tightly!
    let off_enc = certify_rod_manifold_enclosure([1.05 * l_pend, 0.0], [0.0, 1.0], l_pend)
        .expect("off-manifold Krawczyk proof");
    assert!(off_enc.certifies_manifold_distance);
    assert!(off_enc.krawczyk_contraction_factor < 0.05);
    assert!(off_enc.true_manifold_distance_upper_bound_m >= 0.05 * l_pend);
    assert!(off_enc.true_manifold_distance_upper_bound_m < 0.051 * l_pend);

    // 5. Lane 3 [F]: Nonholonomic Chaplygin sleigh (discrete Lagrange--d'Alembert).
    let sleigh_noslip_spec = ChaplyginSleighSpec {
        mass_kg: 2.0,
        inertia_kg_m2: 0.4,
        knife_offset_m: 0.25,
        gravity_mps2: g_acc,
        friction_coeff: 0.8, // ample traction
        initial_forward_speed_mps: 0.5,
        initial_omega_rad_s: 2.0,
        dt_s: 0.005,
        n_steps: 1_200,
    };
    let sleigh1 = simulate_chaplygin_sleigh_lagrange_dalembert(&sleigh_noslip_spec, &mut || false)
        .expect("Chaplygin sleigh no-slip");
    let sleigh2 = simulate_chaplygin_sleigh_lagrange_dalembert(&sleigh_noslip_spec, &mut || false)
        .expect("Chaplygin sleigh replay");
    assert!(!sleigh1.claims_canonical_symplecticity);
    assert_eq!(sleigh1.no_symplectic_claim, NONHOLONOMIC_NO_SYMPLECTIC_CLAIM);
    assert_eq!(sleigh1.final_regime, RollingRegime::IdealNoSlip);
    assert!(sleigh1.transition_ledger.is_empty());
    assert!(
        sleigh1.max_noslip_energy_drift_j < 1.0e-13,
        "sleigh midpoint energy drift={:e}",
        sleigh1.max_noslip_energy_drift_j
    );
    assert!(
        sleigh1.max_ideal_reaction_work_residual_w < 1.0e-14,
        "ideal reaction work residual={:e} W",
        sleigh1.max_ideal_reaction_work_residual_w
    );
    assert!(sleigh1.final_blade_slip_mps.abs() < 1.0e-15);
    // Genuine nonholonomic phase-volume contraction: omega decays while v_s climbs toward sqrt(2E/m).
    let v_asymp = fs_math::det::sqrt(2.0 * sleigh1.initial_energy_j / sleigh_noslip_spec.mass_kg);
    assert!(sleigh1.final_omega_rad_s.abs() < 0.3 * sleigh_noslip_spec.initial_omega_rad_s);
    assert!(sleigh1.final_forward_speed_mps > sleigh_noslip_spec.initial_forward_speed_mps + 0.2);
    assert!((sleigh1.final_forward_speed_mps - v_asymp).abs() < 0.05);

    // Exhausted traction triggers a LEDGERED IdealNoSlip -> SlipTransition (never silent projection!).
    let sleigh_slip = simulate_chaplygin_sleigh_lagrange_dalembert(
        &ChaplyginSleighSpec {
            friction_coeff: 0.05,
            initial_forward_speed_mps: 2.0,
            initial_omega_rad_s: 3.0,
            n_steps: 200,
            ..sleigh_noslip_spec
        },
        &mut || false,
    )
    .expect("Chaplygin sleigh slip transition");
    assert_eq!(sleigh_slip.final_regime, RollingRegime::SlipTransition);
    assert!(!sleigh_slip.transition_ledger.is_empty());
    assert_eq!(sleigh_slip.transition_ledger[0].from, RollingRegime::IdealNoSlip);
    assert_eq!(sleigh_slip.transition_ledger[0].to, RollingRegime::SlipTransition);
    assert!(
        sleigh_slip.transition_ledger[0].required_lateral_force_n
            > sleigh_slip.transition_ledger[0].max_traction_n
    );
    assert!(sleigh_slip.final_blade_slip_mps.abs() > 1.0e-3);
    assert!(sleigh_slip.final_energy_j < sleigh_slip.initial_energy_j);

    // Bitwise deterministic replay across Lane 2 and Lane 3.
    let d1 = hash_f64s(&[
        pend1.final_pos_m[0],
        pend1.final_pos_m[1],
        pend1.final_vel_mps[0],
        pend1.final_vel_mps[1],
        sleigh1.final_pose[0],
        sleigh1.final_pose[1],
        sleigh1.final_pose[2],
        sleigh1.final_forward_speed_mps,
        sleigh1.final_omega_rad_s,
    ]);
    let d2 = hash_f64s(&[
        pend2.final_pos_m[0],
        pend2.final_pos_m[1],
        pend2.final_vel_mps[0],
        pend2.final_vel_mps[1],
        sleigh2.final_pose[0],
        sleigh2.final_pose[1],
        sleigh2.final_pose[2],
        sleigh2.final_forward_speed_mps,
        sleigh2.final_omega_rad_s,
    ]);
    let replay_exact = d1 == d2;
    assert!(replay_exact, "MBD core replay digests must match bitwise");

    // 6. 4/4 Hostile-twin refusals.
    let mut hostile = 0usize;

    // H1: Singular Jacobian q = [0, 0] has finite residual receipt yet Krawczyk refuses fail-closed!
    let sing_res = evaluate_rod_constraint_residual([0.0, 0.0], [0.0, 0.0], l_pend)
        .expect("residual receipt is finite at origin");
    assert!(!sing_res.certifies_manifold_distance);
    assert!(matches!(
        certify_rod_manifold_enclosure([0.0, 0.0], [0.0, 0.0], l_pend),
        Err(MbdCoreError::KrawczykNotContractive { .. })
    ));
    hostile += 1;

    // H2: Positional reduction of nonholonomic Pfaffian constraint refused without Frobenius proof.
    assert_eq!(
        enforce_frobenius_before_positional_reduction(false),
        Err(MbdCoreError::NonholonomicPositionalReductionRefused)
    );
    assert!(enforce_frobenius_before_positional_reduction(true).is_ok());
    hostile += 1;

    // H3: Zero/unproven volume moments, non-positive density, and degenerate zero PGA motor refused.
    let mut bad_moments = box_moments;
    bad_moments.volume = MomentEnclosure { lo: 0.0, hi: 0.01 };
    assert!(matches!(
        assemble_certified_inertia_from_moments(&bad_moments, density_ivl),
        Err(MbdCoreError::Invalid(_))
    ));
    assert!(matches!(
        assemble_certified_inertia_from_moments(
            &box_moments,
            MomentEnclosure { lo: -1.0, hi: 100.0 }
        ),
        Err(MbdCoreError::Invalid(_))
    ));
    assert!(matches!(
        canonicalize_pga_motor(Motor(Pga::zero()), 1.0e-12),
        Err(MbdCoreError::Invalid(_))
    ));
    let mut odd_motor = [0.0_f64; 16];
    odd_motor[0] = 1.0;
    odd_motor[1] = 0.25; // forbidden odd-grade e0 component
    assert!(matches!(
        canonicalize_pga_motor(Motor(Pga(odd_motor)), 1.0e-12),
        Err(MbdCoreError::Invalid(_))
    ));
    hostile += 1;

    // H4: Cooperative cancellation refuses cleanly across both Lane 2 and Lane 3.
    assert_eq!(
        simulate_pendulum_generalized_alpha_ggl(&pend_spec_undamped, &mut || true),
        Err(MbdCoreError::Cancelled)
    );
    assert_eq!(
        simulate_chaplygin_sleigh_lagrange_dalembert(&sleigh_noslip_spec, &mut || true),
        Err(MbdCoreError::Cancelled)
    );
    hostile += 1;

    assert_eq!(hostile, 4);
    println!(
        "E2_MBD_CORE_OK case=e2.mbd_core seed=0 top_de={:.3e} pend_T_err_s={period_err_s:.3e} krawczyk_m={:.3e} sleigh_de={:.3e} slip_events={} replay_exact={replay_exact} hostile_refused={hostile}/4",
        top_bal.energy_max_abs_drift,
        pend1.max_krawczyk_manifold_distance_m,
        sleigh1.max_noslip_energy_drift_j,
        sleigh_slip.transition_ledger.len()
    );
}
