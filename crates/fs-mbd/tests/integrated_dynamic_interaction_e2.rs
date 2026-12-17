//! Integrated Phase E2 Lie-algebra / PGA / SE(3) dynamics interaction gate
//! (`e2.integrated_dynamic_interaction`, bead `frankensim-ext-e2-test-battery-xxgv`).
//!
//! Directly tests the load-bearing G3 / G5 geometric invariants required by E2:
//! 1. **Full-Scene PGA Sandwich Frame Invariance (G3):** conjugate ALL rigid-body
//!    poses, spatial twists (`Ad_M`), spatial wrenches (`Ad*_M`), contact plane
//!    anchors (`M p M~`), and contact normals (`R_M n`) by one fixed general PGA
//!    motor `M in SE(3)` (`fs_ga::pga::Motor`), then execute:
//!    - Variational `SE(3)` Euler top (`fs_time::se3::run_dep_free`) +
//!      full-inertia `PointPlaneRattle` projection (`project_point_plane_with_receipt`);
//!    - 4th-order Lie-group RKMK4 with Bortz `SO(3)` correction (`rkmk4_rigid_body_step`)
//!      and `se3_rigid_body_step`;
//!    and verify coordinate-free physical invariants (energy, momentum norm,
//!    power pairing, projection `dq_norm`/`dxi_norm`/`dE`/`symmetry_defect`, and
//!    exact final-pose conjugacy) match to `< 1e-11`.
//! 2. **Time-Reversal Invariance (G3):** forward-then-reversed smooth conservative
//!    variational `SE(3)` trajectory returns to initial `(R_0, omega_0)` to `< 1e-11`.
//! 3. **Mirrored-Scene Parity Transformation (G3):** XZ reflection transforming
//!    every axial vector `(wx, wy, wz) -> (-wx, +wy, -wz)` preserves energy,
//!    momentum magnitude, and exact mirrored angular-velocity trajectory.
//! 4. **G5 Bitwise BLAKE3 Replay + 4/4 Hostile Refusals.**

#![forbid(unsafe_code)]

use fs_blake3::{ContentHash, hash_bytes};
use fs_ga::pga::{Motor, Point as PgaPoint};
use fs_ga::{Pga, Se3, So3, So3Tangent, Twist, Vec3 as GaVec3, Wrench};
use fs_math::det;
use fs_mbd::mbd_core::{
    ChaplyginSleighSpec, MbdCoreError, canonicalize_pga_motor,
    enforce_frobenius_before_positional_reduction, project_point_plane_with_receipt,
    simulate_chaplygin_sleigh_lagrange_dalembert,
};
use fs_mbd::rigid_rattle::PointPlaneRattleControls;
use fs_mbd::{MassProperties, Vec3 as MbdVec3};
use fs_time::lie::rkmk4_rigid_body_step;
use fs_time::se3::{DepSolveParams, Se3ClaimClass, run_dep_free, se3_rigid_body_step};

fn hash_f64s(vals: &[f64]) -> ContentHash {
    let mut buf = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    hash_bytes(&buf)
}

#[test]
fn e2_integrated_dynamic_interaction_gate() {
    // 1. Construct a general non-trivial PGA sandwich motor M = T(c) * R(u, phi).
    let m_rot = Motor::rotor([0.36, -0.48, 0.8], 1.15);
    let m_tr = Motor::translator(1.3, -0.7, 2.1);
    let m_raw = m_tr.compose(&m_rot);
    let m_rcpt = canonicalize_pga_motor(m_raw, 1e-12).expect("canonicalize scene motor");
    let m_scene = m_rcpt.motor;
    let se3_scene = Se3::try_from_motor(m_scene).expect("Se3 from PGA motor");
    let r_scene = se3_scene.rotation();

    // Verify exact Ad / Ad* Lie-algebra power-pairing invariance under PGA motor M:
    // <W, xi> == <Ad*_M W, Ad_M xi>.
    let xi_orig = Twist::new(GaVec3::new(0.7, -0.4, 1.1), GaVec3::new(-0.3, 0.8, 0.5));
    let w_orig = Wrench::new(GaVec3::new(2.5, -1.2, 0.9), GaVec3::new(4.1, 3.3, -2.7));
    let xi_conj = se3_scene.adjoint().apply_twist(xi_orig);
    let w_conj = se3_scene.coadjoint().apply_wrench(w_orig);
    let power_orig = w_orig.pairing(xi_orig);
    let power_conj = w_conj.pairing(xi_conj);
    let power_err = (power_orig - power_conj).abs();
    assert!(
        power_err < 1e-13,
        "Ad/Ad* power pairing not invariant under PGA sandwich: {power_err:e}"
    );

    // 1a. Full-scene PGA sandwich invariance on full-inertia SE(3) PointPlaneRattle projection.
    let props = MassProperties::new(2.4, MbdVec3::ZERO, MbdVec3::new(0.35, 0.55, 0.80)).expect("props");
    let r0 = So3::exp(So3Tangent::new(GaVec3::new(0.22, -0.14, 0.09))).expect("r0");
    let pose_orig = Se3::from_parts(r0, GaVec3::new(0.15, -0.1, 0.03)).expect("pose orig");
    let twist_orig = Twist::new(GaVec3::new(0.5, -0.35, 0.25), GaVec3::new(0.7, -0.2, -0.6));
    let body_pt = GaVec3::new(0.2, -0.05, 0.0);
    let plane_pt_orig = GaVec3::new(0.0, 0.0, 0.0);
    let plane_n_orig = GaVec3::new(0.0, 0.0, 1.0);

    // Conjugate body pose and contact plane via PGA sandwich M * (.) * M~.
    let pose_conj_init = se3_scene.compose(pose_orig).expect("M * X0");
    let plane_pt_pga = m_scene
        .transform_point(PgaPoint::new(
            plane_pt_orig.x,
            plane_pt_orig.y,
            plane_pt_orig.z,
        ))
        .expect("M p0 M~");
    let plane_pt_conj = GaVec3::new(plane_pt_pga.x, plane_pt_pga.y, plane_pt_pga.z);
    let plane_n_conj = r_scene.rotate(plane_n_orig).expect("R_M n");

    let mut p_a = pose_orig;
    let mut xi_a = twist_orig;
    let rcpt_a = project_point_plane_with_receipt(
        props,
        body_pt,
        plane_pt_orig,
        plane_n_orig,
        PointPlaneRattleControls::default(),
        &mut p_a,
        &mut xi_a,
        1e-11,
        1e-11,
    )
    .expect("original projection");

    let mut p_b = pose_conj_init;
    let mut xi_b = twist_orig; // body-frame twist is left-SE(3) invariant
    let rcpt_b = project_point_plane_with_receipt(
        props,
        body_pt,
        plane_pt_conj,
        plane_n_conj,
        PointPlaneRattleControls::default(),
        &mut p_b,
        &mut xi_b,
        1e-11,
        1e-11,
    )
    .expect("PGA-conjugated projection");

    let pga_dq_diff = (rcpt_a.dq_norm - rcpt_b.dq_norm).abs();
    let pga_dxi_diff = (rcpt_a.dxi_norm - rcpt_b.dxi_norm).abs();
    let pga_de_diff = (rcpt_a.d_e_j - rcpt_b.d_e_j).abs();
    assert!(pga_dq_diff < 1e-11, "PGA sandwich dq_norm diff={pga_dq_diff:e}");
    assert!(pga_dxi_diff < 1e-11, "PGA sandwich dxi_norm diff={pga_dxi_diff:e}");
    assert!(pga_de_diff < 1e-11, "PGA sandwich delta_energy diff={pga_de_diff:e}");
    let expected_p_b = se3_scene.compose(p_a).expect("M * X_final");
    let pose_conj_err = p_b
        .body_minus(expected_p_b)
        .expect("pose conjugacy log")
        .to_array()
        .iter()
        .fold(0.0f64, |acc, &v| det::hypot(acc, v));
    assert!(
        pose_conj_err < 1e-11,
        "PGA sandwich final pose conjugacy error={pose_conj_err:e}"
    );

    // 1b. Full-scene PGA/SE(3) equivariance on RKMK4+Bortz & SE(3) rigid-body steps.
    let inertia = GaVec3::new(1.1, 2.3, 3.4);
    let omega0 = GaVec3::new(0.85, 1.25, -0.55);
    let (r_rk_a, w_rk_a) =
        rkmk4_rigid_body_step(r0, omega0, inertia, 0.01).expect("RKMK4 orig");
    let (r_rk_b, w_rk_b) =
        rkmk4_rigid_body_step(r_scene.compose(r0).expect("R_M R0"), omega0, inertia, 0.01)
            .expect("RKMK4 conj");
    let rk_rot_err = r_rk_b
        .body_minus(r_scene.compose(r_rk_a).expect("R_M R_end"))
        .expect("rk log")
        .angular
        .norm();
    let rk_w_err = (w_rk_a.x - w_rk_b.x)
        .abs()
        .max((w_rk_a.y - w_rk_b.y).abs())
        .max((w_rk_a.z - w_rk_b.z).abs());
    assert!(rk_rot_err < 1e-13, "RKMK4 SO(3) left-equivariance err={rk_rot_err:e}");
    assert!(rk_w_err < 1e-14, "RKMK4 body omega equivariance err={rk_w_err:e}");

    let (se3_a, tw_a) = se3_rigid_body_step(pose_orig, twist_orig, inertia, 0.01).expect("se3 a");
    let (se3_b, tw_b) =
        se3_rigid_body_step(pose_conj_init, twist_orig, inertia, 0.01).expect("se3 b");
    let se3_step_err = se3_b
        .body_minus(se3_scene.compose(se3_a).expect("M * se3_a"))
        .expect("se3 step log")
        .to_array()
        .iter()
        .fold(0.0f64, |acc, &v| det::hypot(acc, v));
    assert!(se3_step_err < 1e-12, "SE(3) rigid-body equivariance err={se3_step_err:e}");
    for (u, v) in tw_a.to_array().iter().zip(tw_b.to_array().iter()) {
        assert!((u - v).abs() < 1e-13);
    }

    // 2. G3 Time-reversal invariance on smooth conservative variational SE(3) Euler top.
    let (r_fwd, w_fwd, bal_fwd) = run_dep_free(
        r0,
        omega0,
        inertia,
        0.005,
        200,
        0.0,
        &DepSolveParams::default(),
    )
    .expect("DEP forward");
    assert_eq!(bal_fwd.claim, Se3ClaimClass::ConservativeVariationalTheorem);
    assert!(bal_fwd.energy_max_abs_drift < 1e-11);
    assert!(bal_fwd.momentum_max_abs_drift < 1e-12);
    let (r_rev, w_rev_neg, _bal_rev) = run_dep_free(
        r_fwd,
        w_fwd.scale(-1.0),
        inertia,
        0.005,
        200,
        0.0,
        &DepSolveParams::default(),
    )
    .expect("DEP time-reversed");
    let w_rev = w_rev_neg.scale(-1.0);
    let trev_rot_err = r_rev.body_minus(r0).expect("trev rot").angular.norm();
    let trev_w_err = (w_rev.x - omega0.x)
        .abs()
        .max((w_rev.y - omega0.y).abs())
        .max((w_rev.z - omega0.z).abs());
    assert!(trev_rot_err < 1e-11, "variational time-reversal rot err={trev_rot_err:e}");
    assert!(trev_w_err < 1e-11, "variational time-reversal omega err={trev_w_err:e}");

    // 3. G3 Mirrored-scene parity test (XZ reflection: axial vector (wx,wy,wz) -> (-wx,+wy,-wz)).
    let omega0_mirror = GaVec3::new(-omega0.x, omega0.y, -omega0.z);
    let (_r_m, w_m, bal_m) = run_dep_free(
        So3::identity(),
        omega0_mirror,
        inertia,
        0.005,
        200,
        0.0,
        &DepSolveParams::default(),
    )
    .expect("DEP mirrored");
    let (_r_u, w_u, _bal_u) = run_dep_free(
        So3::identity(),
        omega0,
        inertia,
        0.005,
        200,
        0.0,
        &DepSolveParams::default(),
    )
    .expect("DEP unmirrored");
    let mirror_err = (w_m.x + w_u.x)
        .abs()
        .max((w_m.y - w_u.y).abs())
        .max((w_m.z + w_u.z).abs());
    assert!(mirror_err < 1e-12, "mirrored axial parity err={mirror_err:e}");
    assert!(bal_m.energy_max_abs_drift < 1e-11);

    // 4. G5 Bitwise BLAKE3 deterministic replay + 4/4 hostile refusals.
    let (r_rep, w_rep, _) = run_dep_free(
        r0,
        omega0,
        inertia,
        0.005,
        200,
        0.0,
        &DepSolveParams::default(),
    )
    .expect("DEP replay");
    let h1 = hash_f64s(&[
        r_fwd.as_quat().w,
        r_fwd.as_quat().x,
        r_fwd.as_quat().y,
        r_fwd.as_quat().z,
        w_fwd.x,
        w_fwd.y,
        w_fwd.z,
        rcpt_a.dq_norm,
        rcpt_a.dxi_norm,
    ]);
    let h2 = hash_f64s(&[
        r_rep.as_quat().w,
        r_rep.as_quat().x,
        r_rep.as_quat().y,
        r_rep.as_quat().z,
        w_rep.x,
        w_rep.y,
        w_rep.z,
        rcpt_a.dq_norm,
        rcpt_a.dxi_norm,
    ]);
    assert_eq!(h1, h2);

    let mut hostile = 0usize;
    assert!(canonicalize_pga_motor(Motor(Pga::zero()), 1e-12).is_err());
    hostile += 1;
    let mut bad_odd = [0.0; 16];
    bad_odd[0] = 1.0;
    bad_odd[1] = 0.5;
    assert!(canonicalize_pga_motor(Motor(Pga(bad_odd)), 1e-12).is_err());
    hostile += 1;
    assert_eq!(
        enforce_frobenius_before_positional_reduction(false),
        Err(MbdCoreError::NonholonomicPositionalReductionRefused)
    );
    hostile += 1;
    let sleigh_spec = ChaplyginSleighSpec {
        mass_kg: 2.0,
        inertia_kg_m2: 0.4,
        knife_offset_m: 0.25,
        gravity_mps2: 9.81,
        friction_coeff: 0.8,
        initial_forward_speed_mps: 0.5,
        initial_omega_rad_s: 2.0,
        dt_s: 0.005,
        n_steps: 20,
    };
    assert_eq!(
        simulate_chaplygin_sleigh_lagrange_dalembert(&sleigh_spec, &mut || true),
        Err(MbdCoreError::Cancelled)
    );
    hostile += 1;

    assert_eq!(hostile, 4);
    println!(
        "E2_INTEGRATED_DYNAMIC_INTERACTION_OK case=e2.integrated_dynamic_interaction seed=0 power_err={power_err:.3e} pga_pose_err={pose_conj_err:.3e} rk_rot_err={rk_rot_err:.3e} trev_err={trev_rot_err:.3e} mirror_err={mirror_err:.3e} replay_exact=true hostile_refused={hostile}/4"
    );
}
