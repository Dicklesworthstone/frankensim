//! Gauntlet G0/G2/G5 tests for `fs_contact::primal_proximal`
//! (bead `frankensim-mujoco-robotics-k6d9k.30`).
//!
//! Covers:
//! - G0: Unified `ContactDim` (1/3/4/6) & elliptic/pyramidal row encodings.
//! - G0: Closed-form rank-`(dim - 1)` elliptic cone Hessian factor `V^T * V` vs
//!       central finite-difference Jacobian of `-f(jar)` on `CONE` branch for
//!       `dim = 3, 4, 6` (`<= 1e-9`), incl. anisotropic friction, `impratio != 1`,
//!       and tiny rolling friction `mu_roll = 1e-4 * mu_slide`.
//! - G0: Hard cone membership `||f_T / mu||_2 <= f_n + 1e-10` even when
//!       `mu_roll = 1e-4 * mu_slide` (both elliptic primal and scaled QCQP).
//! - G0: Cancellation-free `elliptic_cost_dif` across all 9 zone transitions +
//!       3-tier linesearch (Newton -> Illinois secant -> midpoint) + Hager–Zhang CG.
//! - G0: Model-form normal-dilation discrepancy audit against default
//!       non-associated Signorini–Coulomb (`solve_frictional_contacts`) on a
//!       fast-sliding block (`d_normal ~ mu * ||jar_T||`), stamped `Estimate`.
//! - G2: Static 3-voussoir Roman arch & 2-card A-frame house of cards hold with
//!       zero tangential creep under opt-in `primalnoslip` (elliptic & pyramidal).
//! - G2: Spinning sphere (`condim = 4`) & rolling sphere (`condim = 6`, incl.
//!       `mu_roll = 1e-4 * mu_slide`) decelerate cleanly with physical inertias
//!       (`I_a + I_b >= I_c`) and strict cone satisfaction.
//! - G2: Discrete effective metric `M + S` support (`metric_addition`).
//! - G5: Bitwise determinism + dense-vs-sparse Hessian & Newton-vs-CG agreement.

#![forbid(unsafe_code)]

use fs_contact::primal_proximal::{
    ConeEncoding, ConstraintState, ContactDim, EllipticLineQuad, EqualityRow, FrictionLossRow,
    FrictionTuple, HAGER_ZHANG_ETA, HessianBackend, LineSearchStatus, PRIMAL_PROXIMAL_ESTIMATOR_ID,
    PRIMAL_PROXIMAL_MODEL_FORM, PrimalContact, PrimalProblem, PrimalSolverConfig, PrimalSolverMode,
    audit_normal_dilation_discrepancy, contact_cone_violation, elliptic_cost_dif,
    evaluate_elliptic_contact, hager_zhang_beta, linesearch_1d, primal_cone_factor, scaled_norm,
    solve_elliptic_qcqp_scaled, solve_primal_proximal,
};
use fs_evidence::{Color, ColorRank, NumericalKind, validate_color_payload};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn assert_inertia_triangle_inequality(ix: f64, iy: f64, iz: f64) {
    assert!(ix > 0.0 && iy > 0.0 && iz > 0.0);
    assert!(ix + iy >= iz);
    assert!(iy + iz >= ix);
    assert!(iz + ix >= iy);
}

fn planar_contact_jacobian(
    nv: usize,
    body_a: Option<usize>,
    r_a: [f64; 2],
    body_b: Option<usize>,
    r_b: [f64; 2],
    n_xz: [f64; 2],
    t_xz: [f64; 2],
) -> Vec<f64> {
    let mut j = vec![0.0_f64; 3 * nv];
    if let Some(ba) = body_a {
        let o = 3 * ba;
        j[o] = n_xz[0];
        j[o + 1] = n_xz[1];
        j[o + 2] = r_a[1] * n_xz[0] - r_a[0] * n_xz[1];
        j[nv + o] = t_xz[0];
        j[nv + o + 1] = t_xz[1];
        j[nv + o + 2] = r_a[1] * t_xz[0] - r_a[0] * t_xz[1];
    }
    if let Some(bb) = body_b {
        let o = 3 * bb;
        j[o] = -n_xz[0];
        j[o + 1] = -n_xz[1];
        j[o + 2] = -(r_b[1] * n_xz[0] - r_b[0] * n_xz[1]);
        j[nv + o] = -t_xz[0];
        j[nv + o + 1] = -t_xz[1];
        j[nv + o + 2] = -(r_b[1] * t_xz[0] - r_b[0] * t_xz[1]);
    }
    j
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[test]
fn g0_unified_contact_dim_encodings() {
    let expected = [
        (1_usize, ContactDim::Normal1, 0_usize, 1_usize, 1_usize),
        (3, ContactDim::Slide3, 2, 3, 4),
        (4, ContactDim::Spin4, 3, 4, 6),
        (6, ContactDim::Roll6, 5, 6, 10),
    ];
    for (raw, variant, fdim, erows, prows) in expected {
        assert_eq!(ContactDim::from_raw(raw), Some(variant));
        assert_eq!(variant.dim(), raw);
        assert_eq!(variant.friction_dim(), fdim);
        assert_eq!(variant.elliptic_rows(), erows);
        assert_eq!(variant.pyramidal_rows(), prows);
        assert_eq!(variant.rows_for(ConeEncoding::Elliptic), erows);
        assert_eq!(variant.rows_for(ConeEncoding::Pyramidal), prows);
    }
    for bad in [0_usize, 2, 5, 7, 12] {
        assert_eq!(ContactDim::from_raw(bad), None);
    }
}

#[test]
fn g0_cone_hessian_factor_matches_central_fd_for_dim_3_4_6() {
    let mut rng = SplitMix64(0x2026_1207_0030_0201);
    let cases: [(ContactDim, FrictionTuple, f64, f64); 7] = [
        (
            ContactDim::Slide3,
            [0.8_f64, 0.8, 0.0, 0.0, 0.0],
            1.0,
            1.0e-3,
        ),
        (
            ContactDim::Slide3,
            [0.9_f64, 0.4, 0.0, 0.0, 0.0],
            2.5,
            5.0e-4,
        ),
        (
            ContactDim::Spin4,
            [0.7_f64, 0.5, 0.02, 0.0, 0.0],
            1.0,
            2.0e-3,
        ),
        (
            ContactDim::Spin4,
            [0.6_f64, 0.6, 0.001, 0.0, 0.0],
            4.0,
            1.0e-3,
        ),
        (
            ContactDim::Roll6,
            [0.8_f64, 0.6, 0.05, 0.01, 0.008],
            1.0,
            1.0e-3,
        ),
        (
            ContactDim::Roll6,
            [1.0_f64, 1.0, 0.005, 1.0e-4, 1.0e-4],
            1.0,
            1.0e-3,
        ),
        (
            ContactDim::Roll6,
            [0.5_f64, 0.7, 0.01, 5.0e-5, 5.0e-5],
            3.0,
            2.0e-3,
        ),
    ];

    let mut max_rel_err = 0.0_f64;
    let mut max_cone_viol = 0.0_f64;

    for (dim, fric, impratio, r0) in cases {
        let d = dim.dim();
        let m = dim.friction_dim();
        let dummy = PrimalContact {
            dim,
            encoding: ConeEncoding::Elliptic,
            friction: fric,
            normal_compliance: r0,
            impratio,
            jacobian: vec![0.0_f64; d],
            aref: [0.0_f64; 6],
            adhesion: 0.0,
        };
        let (_, d_arr, mu) = dummy.elliptic_weights().expect("valid weights");

        for _ in 0..10 {
            let mut t_dir = [0.0_f64; 5];
            for slot in &mut t_dir[..m] {
                *slot = rng.uniform(-1.0, 1.0);
            }
            let tn = scaled_norm(&t_dir[..m]);
            let t_mag = rng.uniform(0.3, 2.0);
            let mut jar = [0.0_f64; 6];
            for j in 0..m {
                jar[j + 1] = (t_mag * t_dir[j] / tn) / fric[j];
            }
            let frac = rng.uniform(-0.6, 0.6);
            let n_val = if frac >= 0.0 {
                frac * mu * t_mag
            } else {
                frac * (t_mag / mu)
            };
            jar[0] = n_val / mu;

            let (st, f0, _) = evaluate_elliptic_contact(dim, mu, fric, &d_arr[..d], &jar[..d]);
            assert_eq!(st, ConstraintState::Cone);
            max_cone_viol = max_cone_viol.max(contact_cone_violation(dim, fric, &f0[..d]));

            let fac = primal_cone_factor(dim, mu, fric, d_arr[0], &jar[..d]).expect("cone factor");
            assert_eq!(fac.rows, m);
            // Verify zero normal column on curvature rows r > 0.
            for r in 1..fac.rows {
                assert_eq!(fac.row(r)[0].to_bits(), 0.0_f64.to_bits());
            }
            let h_an = fac.materialize_hessian();

            let mut h_fd = [0.0_f64; 36];
            for col in 0..d {
                let coord_scale = if col == 0 {
                    t_mag / mu
                } else {
                    t_mag / fric[col - 1]
                };
                let eps = 5.0e-6 * coord_scale.max(jar[col].abs());
                let mut jp = jar;
                let mut jm = jar;
                jp[col] += eps;
                jm[col] -= eps;
                let (stp, fp, _) = evaluate_elliptic_contact(dim, mu, fric, &d_arr[..d], &jp[..d]);
                let (stm, fm, _) = evaluate_elliptic_contact(dim, mu, fric, &d_arr[..d], &jm[..d]);
                assert_eq!(stp, ConstraintState::Cone);
                assert_eq!(stm, ConstraintState::Cone);
                for row_i in 0..d {
                    h_fd[row_i * d + col] = -(fp[row_i] - fm[row_i]) / (2.0 * eps);
                }
            }

            for a in 0..d {
                for b in 0..d {
                    let diag_geom = (h_an[a * d + a] * h_an[b * d + b]).abs().sqrt();
                    let denom = 1.0_f64.max(h_an[a * d + b].abs()).max(diag_geom);
                    let rel = (h_an[a * d + b] - h_fd[a * d + b]).abs() / denom;
                    max_rel_err = max_rel_err.max(rel);
                }
            }
        }
    }

    assert!(
        max_rel_err <= 1.0e-9,
        "cone Hessian factor FD relative error exceeded 1e-9: {max_rel_err:.3e}"
    );
    assert!(
        max_cone_viol <= 1.0e-10,
        "cone membership violation exceeded 1e-10: {max_cone_viol:.3e}"
    );
}

#[test]
fn g0_scaled_qcqp_keeps_tiny_rolling_mu_inside_cone() {
    let mut rng = SplitMix64(0x2026_1207_0030_0202);
    let fric_scales = [
        [1.0_f64, 1.0, 0.005, 1.0e-4, 1.0e-4],
        [0.8_f64, 0.8, 1.0e-3, 1.0e-6, 1.0e-6],
    ];
    for d in fric_scales {
        let mut max_viol = 0.0_f64;
        for _ in 0..40 {
            let mut a = [0.0_f64; 25];
            for i in 0..5 {
                a[i * 5 + i] = rng.uniform(0.5, 5.0);
            }
            for _ in 0..3 {
                let v: [f64; 5] = core::array::from_fn(|_| rng.uniform(-0.5, 0.5));
                for i in 0..5 {
                    for j in 0..5 {
                        a[i * 5 + j] += v[i] * v[j];
                    }
                }
            }
            let b: [f64; 5] = core::array::from_fn(|_| rng.uniform(-50.0, 50.0));
            let radius = rng.uniform(0.05, 25.0);
            let (x, _) = solve_elliptic_qcqp_scaled(&a, &b, &d, radius).expect("scaled QCQP");
            let ratios: [f64; 5] = core::array::from_fn(|i| x[i] / d[i]);
            let norm = scaled_norm(&ratios);
            max_viol = max_viol.max((norm - radius).max(0.0));
        }
        assert!(
            max_viol <= 1.0e-10,
            "scaled QCQP cone violation exceeded 1e-10: {max_viol:.3e}"
        );
    }
}

#[test]
fn g0_elliptic_cost_dif_all_9_transitions_and_3tier_linesearch() {
    let dim = ContactDim::Slide3;
    let fric = [0.6_f64, 0.6, 0.0, 0.0, 0.0];
    let con = PrimalContact {
        dim,
        encoding: ConeEncoding::Elliptic,
        friction: fric,
        normal_compliance: 1.0e-2,
        impratio: 1.0,
        jacobian: vec![0.0_f64; 3],
        aref: [0.0_f64; 6],
        adhesion: 0.0,
    };
    let (_, d_arr, mu) = con.elliptic_weights().expect("weights");
    let samples = [
        [2.0_f64, 0.2, 0.1],  // Top
        [-2.0_f64, 0.1, 0.0], // Bottom
        [0.0_f64, 1.5, -0.5], // Middle
    ];
    for j0 in samples {
        let (_, _, c0) = evaluate_elliptic_contact(dim, mu, fric, &d_arr[..3], &j0);
        for j1 in samples {
            let jv = [j1[0] - j0[0], j1[1] - j0[1], j1[2] - j0[2]];
            let q = EllipticLineQuad {
                q0: 0.5
                    * (d_arr[0] * j0[0] * j0[0]
                        + d_arr[1] * j0[1] * j0[1]
                        + d_arr[2] * j0[2] * j0[2]),
                q1: d_arr[0] * j0[0] * jv[0] + d_arr[1] * j0[1] * jv[1] + d_arr[2] * j0[2] * jv[2],
                q2: 0.5
                    * (d_arr[0] * jv[0] * jv[0]
                        + d_arr[1] * jv[1] * jv[1]
                        + d_arr[2] * jv[2] * jv[2]),
                u0: j0[0] * mu,
                v0: jv[0] * mu,
                t0: scaled_norm(&[j0[1] * fric[0], j0[2] * fric[1]]),
                dm: d_arr[0] / (mu * mu * (1.0 + mu * mu)),
            };
            let n1 = j1[0] * mu;
            let u1 = [j1[1] * fric[0], j1[2] * fric[1]];
            let t1 = scaled_norm(&u1);
            let tsqr_delta = jv[1] * fric[0] * (j0[1] * fric[0] + u1[0])
                + jv[2] * fric[1] * (j0[2] * fric[1] + u1[1]);
            let dif = elliptic_cost_dif(&q, 1.0, mu, n1, t1, tsqr_delta);
            let (_, _, c1) = evaluate_elliptic_contact(dim, mu, fric, &d_arr[..3], &j1);
            let err = (dif - (c1 - c0)).abs();
            assert!(
                err <= 1.0e-11,
                "cost diff error {err:.3e} for {j0:?} -> {j1:?}"
            );
        }
    }

    // Exercise 3-tier linesearch on a stiff kinked piecewise-quadratic 1D objective:
    // f(a) = 0.5 * (a - 3)^2 + 500 * max(0, a - 1)^2 - f(0).
    let kink_out = linesearch_1d(1.0e-13, 1.0, 50, |a| {
        let base_c = 0.5 * a * (a - 6.0);
        let base_d1 = a - 3.0;
        let base_d2 = 1.0;
        if a > 1.0 {
            let ex = a - 1.0;
            (
                base_c + 500.0 * ex * ex,
                base_d1 + 1000.0 * ex,
                base_d2 + 1000.0,
            )
        } else {
            (base_c, base_d1, base_d2)
        }
    });
    let exact_alpha = 1003.0_f64 / 1001.0;
    assert_eq!(kink_out.status, LineSearchStatus::Converged);
    assert!((kink_out.alpha - exact_alpha).abs() <= 1.0e-12);
    assert!(kink_out.improvement > 0.0);

    // Hager-Zhang beta resets to 0 on lost conjugacy and obeys eta = 0.01 lower bound.
    assert!((HAGER_ZHANG_ETA - 0.01).abs() == 0.0);
    let b_restart = hager_zhang_beta(
        &[1.0_f64, 0.0],
        &[1.0_f64, 0.0],
        &[1.0_f64, 0.0],
        &[1.0_f64, 0.0],
        &[-1.0_f64, 0.0],
        1.0,
        1.0,
    );
    assert_eq!(b_restart.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn g2_static_roman_arch_holds_with_zero_tangential_creep_under_primalnoslip() {
    let g = 9.81_f64;
    let dt = 0.01_f64;
    let nv = 9;
    // Uniform stone box moments of inertia satisfy I_a + I_b >= I_c.
    let (m0, a0, b0, c0) = (3.0_f64, 0.4, 0.3, 0.6);
    let i0_x = m0 * (b0 * b0 + c0 * c0) / 12.0;
    let i0_y = m0 * (a0 * a0 + c0 * c0) / 12.0;
    let i0_z = m0 * (a0 * a0 + b0 * b0) / 12.0;
    assert_inertia_triangle_inequality(i0_x, i0_y, i0_z);

    let (m1, a1, b1, c1) = (2.0_f64, 0.4, 0.3, 0.4);
    let i1_x = m1 * (b1 * b1 + c1 * c1) / 12.0;
    let i1_y = m1 * (a1 * a1 + c1 * c1) / 12.0;
    let i1_z = m1 * (a1 * a1 + b1 * b1) / 12.0;
    assert_inertia_triangle_inequality(i1_x, i1_y, i1_z);

    let m_diag = [m0, m0, i0_y, m1, m1, i1_y, m0, m0, i0_y];
    let mut mass = vec![0.0_f64; nv * nv];
    for (i, &md) in m_diag.iter().enumerate() {
        mass[i * nv + i] = md;
    }

    let th = 55.0_f64.to_radians();
    let n_l = [th.cos(), th.sin()];
    let t_l = [-th.sin(), th.cos()];
    let n_r = [-th.cos(), th.sin()];
    let t_r = [th.sin(), th.cos()];
    let s_face = 0.08_f64;
    let la_mid = [-0.22_f64, -0.10];
    let lb_mid = [0.28_f64, 0.20];
    let ra_mid = [0.22_f64, -0.10];
    let rb_mid = [-0.28_f64, 0.20];

    let specs = [
        (
            Some(0),
            [-0.18_f64, -0.30],
            None,
            [0.0_f64, 0.0],
            [0.0_f64, 1.0],
            [1.0_f64, 0.0],
        ),
        (
            Some(0),
            [0.18_f64, -0.30],
            None,
            [0.0_f64, 0.0],
            [0.0_f64, 1.0],
            [1.0_f64, 0.0],
        ),
        (
            Some(2),
            [-0.18_f64, -0.30],
            None,
            [0.0_f64, 0.0],
            [0.0_f64, 1.0],
            [1.0_f64, 0.0],
        ),
        (
            Some(2),
            [0.18_f64, -0.30],
            None,
            [0.0_f64, 0.0],
            [0.0_f64, 1.0],
            [1.0_f64, 0.0],
        ),
        (
            Some(1),
            [la_mid[0] - s_face * t_l[0], la_mid[1] - s_face * t_l[1]],
            Some(0),
            [lb_mid[0] - s_face * t_l[0], lb_mid[1] - s_face * t_l[1]],
            n_l,
            t_l,
        ),
        (
            Some(1),
            [la_mid[0] + s_face * t_l[0], la_mid[1] + s_face * t_l[1]],
            Some(0),
            [lb_mid[0] + s_face * t_l[0], lb_mid[1] + s_face * t_l[1]],
            n_l,
            t_l,
        ),
        (
            Some(1),
            [ra_mid[0] - s_face * t_r[0], ra_mid[1] - s_face * t_r[1]],
            Some(2),
            [rb_mid[0] - s_face * t_r[0], rb_mid[1] - s_face * t_r[1]],
            n_r,
            t_r,
        ),
        (
            Some(1),
            [ra_mid[0] + s_face * t_r[0], ra_mid[1] + s_face * t_r[1]],
            Some(2),
            [rb_mid[0] + s_face * t_r[0], rb_mid[1] + s_face * t_r[1]],
            n_r,
            t_r,
        ),
    ];

    let build_contacts = |encoding: ConeEncoding| -> Vec<PrimalContact> {
        specs
            .iter()
            .map(|&(ba, ra, bb, rb, n, t)| PrimalContact {
                dim: ContactDim::Slide3,
                encoding,
                friction: [0.9_f64, 0.9, 0.0, 0.0, 0.0],
                normal_compliance: 1.0e-3,
                impratio: 1.0,
                jacobian: planar_contact_jacobian(nv, ba, ra, bb, rb, n, t),
                aref: [0.0_f64; 6],
                adhesion: 0.0,
            })
            .collect()
    };

    let qfrc = [
        0.0_f64,
        -m0 * g * dt,
        0.0,
        0.0,
        -m1 * g * dt,
        0.0,
        0.0,
        -m0 * g * dt,
        0.0,
    ];
    let contacts_ell = build_contacts(ConeEncoding::Elliptic);
    let prob_ell = PrimalProblem {
        nv,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc,
        initial_qacc: None,
        equalities: &[],
        friction_loss: &[],
        contacts: &contacts_ell,
    };

    // Plain soft primal exhibits nonzero tangential compliance creep.
    let soft = solve_primal_proximal(
        &prob_ell,
        PrimalSolverConfig {
            tolerance: 1.0e-13,
            ..PrimalSolverConfig::default()
        },
    )
    .expect("soft arch");
    let creep_soft = contacts_ell
        .iter()
        .map(|c| dot_slice(&c.jacobian[nv..(2 * nv)], &soft.qacc).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        creep_soft > 1.0e-5,
        "expected measurable soft creep, got {creep_soft:.3e}"
    );

    // Opt-in primalnoslip eliminates tangential creep across all 8 contacts (elliptic).
    let ns_cfg = PrimalSolverConfig {
        tolerance: 1.0e-13,
        enable_primal_noslip: true,
        noslip_iterations: 100,
        noslip_tolerance: 1.0e-18,
        max_iterations: 500,
        ..PrimalSolverConfig::default()
    };
    let ns_ell = solve_primal_proximal(&prob_ell, ns_cfg).expect("noslip elliptic arch");
    let creep_ell = contacts_ell
        .iter()
        .map(|c| dot_slice(&c.jacobian[nv..(2 * nv)], &ns_ell.qacc).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        creep_ell < 1.0e-9,
        "elliptic arch creep too large: {creep_ell:.3e}"
    );
    assert!(ns_ell.receipt.max_cone_violation <= 1.0e-10);
    assert_eq!(ns_ell.receipt.authority, NumericalKind::Estimate);
    assert_eq!(ns_ell.receipt.color_rank, ColorRank::Estimated);
    assert_eq!(ns_ell.receipt.model_form, PRIMAL_PROXIMAL_MODEL_FORM);

    // Pyramidal encoding with antisymmetric primalnoslip shift also holds with zero creep.
    let contacts_pyr = build_contacts(ConeEncoding::Pyramidal);
    let prob_pyr = PrimalProblem {
        contacts: &contacts_pyr,
        ..prob_ell
    };
    let ns_pyr = solve_primal_proximal(&prob_pyr, ns_cfg).expect("noslip pyramidal arch");
    let creep_pyr = contacts_pyr
        .iter()
        .map(|c| dot_slice(&c.jacobian[nv..(2 * nv)], &ns_pyr.qacc).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        creep_pyr < 1.0e-9,
        "pyramidal arch creep too large: {creep_pyr:.3e}"
    );
    assert!(ns_pyr.receipt.max_cone_violation <= 1.0e-10);
}

#[test]
fn g2_house_of_cards_aframe_holds_without_foot_creep() {
    let g = 9.81_f64;
    let dt = 0.01_f64;
    let (mc, length, width, thick) = (0.05_f64, 0.10, 0.06, 0.002);
    let ix = mc * (width * width + thick * thick) / 12.0;
    let iy = mc * (length * length + thick * thick) / 12.0;
    let iz = mc * (length * length + width * width) / 12.0;
    assert_inertia_triangle_inequality(ix, iy, iz);

    let ang = 25.0_f64.to_radians();
    let hx = 0.5 * length * ang.sin();
    let hz = 0.5 * length * ang.cos();
    let nv = 6;
    let diag = [mc, mc, iy, mc, mc, iy];
    let mut mass = vec![0.0_f64; nv * nv];
    for (i, &md) in diag.iter().enumerate() {
        mass[i * nv + i] = md;
    }

    let fric = [0.8_f64, 0.8, 0.0, 0.0, 0.0];
    let contacts = vec![
        PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: fric,
            normal_compliance: 1.0e-2,
            impratio: 1.0,
            jacobian: planar_contact_jacobian(
                nv,
                Some(0),
                [-hx, -hz],
                None,
                [0.0_f64, 0.0],
                [0.0_f64, 1.0],
                [1.0_f64, 0.0],
            ),
            aref: [0.0_f64; 6],
            adhesion: 0.0,
        },
        PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: fric,
            normal_compliance: 1.0e-2,
            impratio: 1.0,
            jacobian: planar_contact_jacobian(
                nv,
                Some(1),
                [hx, -hz],
                None,
                [0.0_f64, 0.0],
                [0.0_f64, 1.0],
                [1.0_f64, 0.0],
            ),
            aref: [0.0_f64; 6],
            adhesion: 0.0,
        },
        PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: fric,
            normal_compliance: 1.0e-2,
            impratio: 1.0,
            jacobian: planar_contact_jacobian(
                nv,
                Some(1),
                [-hx, hz],
                Some(0),
                [hx, hz],
                [1.0_f64, 0.0],
                [0.0_f64, 1.0],
            ),
            aref: [0.0_f64; 6],
            adhesion: 0.0,
        },
    ];
    let qfrc = [0.0_f64, -mc * g * dt, 0.0, 0.0, -mc * g * dt, 0.0];
    let prob = PrimalProblem {
        nv,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc,
        initial_qacc: None,
        equalities: &[],
        friction_loss: &[],
        contacts: &contacts,
    };
    let cfg = PrimalSolverConfig {
        tolerance: 1.0e-13,
        enable_primal_noslip: true,
        noslip_iterations: 100,
        noslip_tolerance: 1.0e-18,
        max_iterations: 500,
        ..PrimalSolverConfig::default()
    };
    let sol = solve_primal_proximal(&prob, cfg).expect("house of cards");
    let foot_creep = contacts[..2]
        .iter()
        .map(|c| dot_slice(&c.jacobian[nv..(2 * nv)], &sol.qacc).abs())
        .fold(0.0_f64, f64::max);
    assert!(foot_creep < 1.0e-10, "card foot creep={foot_creep:.3e}");
    let total_fn = sol.contact_forces[0][0] + sol.contact_forces[1][0];
    assert!((total_fn - 2.0 * mc * g * dt).abs() < 5.0e-5);
    assert!(sol.receipt.max_cone_violation <= 1.0e-10);
}

#[test]
fn g2_spinning_and_rolling_sphere_condim_4_and_6_with_tiny_rolling_mu() {
    let g = 9.81_f64;
    let dt = 0.01_f64;
    let ms = 1.0_f64;
    let rs = 0.2_f64;
    let inertia = 0.4 * ms * rs * rs;
    assert_inertia_triangle_inequality(inertia, inertia, inertia);

    let mut mass = vec![0.0_f64; 36];
    for i in 0..3 {
        mass[i * 6 + i] = ms;
        mass[(i + 3) * 6 + (i + 3)] = inertia;
    }
    let j6: Vec<f64> = vec![
        0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.0, // normal (+z)
        1.0, 0.0, 0.0, 0.0, -rs, 0.0, // slide1 (+x)
        0.0, 1.0, 0.0, rs, 0.0, 0.0, // slide2 (+y)
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, // spin (wz)
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // roll1 (wx)
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, // roll2 (wy)
    ];

    let cfg = PrimalSolverConfig {
        tolerance: 1.0e-13,
        enable_primal_noslip: true,
        noslip_iterations: 40,
        noslip_tolerance: 1.0e-16,
        max_iterations: 300,
        ..PrimalSolverConfig::default()
    };

    // condim = 4: spinning sphere decelerates monotonically to clean arrest without reversal.
    let spin_contacts = [PrimalContact {
        dim: ContactDim::Spin4,
        encoding: ConeEncoding::Elliptic,
        friction: [0.8_f64, 0.8, 0.05, 0.0, 0.0],
        normal_compliance: 1.0e-5,
        impratio: 1.0,
        jacobian: j6[..(4 * 6)].to_vec(),
        aref: [0.0_f64; 6],
        adhesion: 0.0,
    }];
    let mut vel = [0.0_f64, 0.0, 0.0, 0.0, 0.0, 5.0];
    for _ in 0..30 {
        let prev_wz = vel[5];
        let qfrc = [
            ms * vel[0],
            ms * vel[1],
            ms * (vel[2] - g * dt),
            inertia * vel[3],
            inertia * vel[4],
            inertia * vel[5],
        ];
        let prob = PrimalProblem {
            nv: 6,
            mass_matrix: &mass,
            metric_addition: None,
            qfrc_smooth: &qfrc,
            initial_qacc: None,
            equalities: &[],
            friction_loss: &[],
            contacts: &spin_contacts,
        };
        let sol = solve_primal_proximal(&prob, cfg).expect("condim=4 spin step");
        assert!(sol.receipt.max_cone_violation <= 1.0e-10);
        assert!(sol.qacc[5] <= prev_wz + 1.0e-12);
        assert!(sol.qacc[5] >= -1.0e-10);
        vel.copy_from_slice(&sol.qacc);
    }
    assert!(
        vel[5] < 1.0e-8,
        "expected spinning sphere to arrest, got wz={}",
        vel[5]
    );

    // condim = 6: extreme tiny rolling friction mu_roll = 1e-4 * mu_slide.
    let mu_slide = 0.8_f64;
    let mu_roll = 1.0e-4 * mu_slide;
    let roll_contacts = [PrimalContact {
        dim: ContactDim::Roll6,
        encoding: ConeEncoding::Elliptic,
        friction: [mu_slide, mu_slide, 0.005, mu_roll, mu_roll],
        normal_compliance: 1.0e-5,
        impratio: 1.0,
        jacobian: j6,
        aref: [0.0_f64; 6],
        adhesion: 0.0,
    }];
    let wy0 = 4.0_f64;
    let mut vel6 = [rs * wy0, 0.0, 0.0, 0.0, wy0, 0.0];
    let mut max_cv = 0.0_f64;
    for _ in 0..15 {
        let prev_wy = vel6[4];
        let qfrc = [
            ms * vel6[0],
            ms * vel6[1],
            ms * (vel6[2] - g * dt),
            inertia * vel6[3],
            inertia * vel6[4],
            inertia * vel6[5],
        ];
        let prob = PrimalProblem {
            nv: 6,
            mass_matrix: &mass,
            metric_addition: None,
            qfrc_smooth: &qfrc,
            initial_qacc: None,
            equalities: &[],
            friction_loss: &[],
            contacts: &roll_contacts,
        };
        let sol = solve_primal_proximal(&prob, cfg).expect("condim=6 tiny mu_roll step");
        max_cv = max_cv.max(sol.receipt.max_cone_violation);
        assert!(
            sol.qacc[4] < prev_wy,
            "rolling resistance must decelerate sphere"
        );
        vel6.copy_from_slice(&sol.qacc);
    }
    assert!(vel6[4] < wy0 - 1.0e-3);
    assert!(
        max_cv <= 1.0e-10,
        "condim=6 tiny mu_roll exited elliptic cone: {max_cv:.3e}"
    );
}

#[test]
fn g0_model_form_normal_dilation_audit_against_non_associated_referee() {
    let m = 2.0_f64;
    let mu = 0.5_f64;
    let vn0 = -1.0_f64;
    let vt0 = 10.0_f64;
    let r0 = 1.0e-6_f64;
    let mass = [m, 0.0, 0.0, 0.0, m, 0.0, 0.0, 0.0, m];
    let qfrc = [m * vn0, m * vt0, 0.0_f64];
    let contacts = [PrimalContact {
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Elliptic,
        friction: [mu, mu, 0.0, 0.0, 0.0],
        normal_compliance: r0,
        impratio: 1.0,
        jacobian: vec![1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        aref: [0.0_f64; 6],
        adhesion: 0.0,
    }];
    let prob = PrimalProblem {
        nv: 3,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc,
        initial_qacc: None,
        equalities: &[],
        friction_loss: &[],
        contacts: &contacts,
    };

    // Plain associated primal
    let report = audit_normal_dilation_discrepancy(
        &prob,
        PrimalSolverConfig {
            tolerance: 1.0e-13,
            ..PrimalSolverConfig::default()
        },
        None,
    )
    .expect("discrepancy audit");
    assert_eq!(report.contacts.len(), 1);
    let c = report.contacts[0];
    assert_eq!(c.associated_state, ConstraintState::Cone);
    // Exact non-associated referee has zero normal dilation (v_n_after = 0).
    assert!(c.non_associated_normal_velocity.abs() <= 1.0e-9);
    // Associated cone dilates by d_normal ~ mu * ||jar_T|| (exact up to compliance term).
    assert!(c.normal_dilation > 3.5);
    assert!((c.normal_dilation - c.exact_cone_branch_prediction).abs() <= 1.0e-9);
    assert!((c.normal_dilation - c.leading_mu_tangent_slip).abs() <= 1.0e-4);

    // Epistemic authority metadata must validate cleanly as Estimate.
    assert_eq!(report.primal_receipt.authority, NumericalKind::Estimate);
    assert_eq!(report.primal_receipt.color_rank, ColorRank::Estimated);
    let color = report.evidence_color();
    assert!(validate_color_payload(&color).is_ok());
    assert!(matches!(
        color,
        Color::Estimated { ref estimator, dispersion }
            if estimator == PRIMAL_PROXIMAL_ESTIMATOR_ID && dispersion.is_finite() && dispersion > 0.0
    ));

    // primalnoslip retains soft normal & associated-cone dilation while driving R_F -> 0.
    let report_ns = audit_normal_dilation_discrepancy(
        &prob,
        PrimalSolverConfig {
            tolerance: 1.0e-13,
            enable_primal_noslip: true,
            noslip_iterations: 60,
            noslip_tolerance: 1.0e-16,
            ..PrimalSolverConfig::default()
        },
        None,
    )
    .expect("noslip discrepancy audit");
    let c_ns = report_ns.contacts[0];
    assert!((c_ns.normal_dilation - c_ns.exact_cone_branch_prediction).abs() <= 1.0e-9);
}

#[test]
fn g5_determinism_dense_vs_sparse_newton_vs_cg_and_discrete_metric() {
    // 6-DOF system with equality row, Huber frictionloss row, discrete metric S, and Normal1 + Slide3 contacts.
    let nv = 6;
    let mut mass = vec![0.0_f64; nv * nv];
    let mut metric_s = vec![0.0_f64; nv * nv];
    for i in 0..nv {
        mass[i * nv + i] = 2.0 + 0.3 * (i as f64);
        metric_s[i * nv + i] = 0.25;
        if i + 1 < nv {
            metric_s[(i + 1) * nv + i] = -0.05;
            metric_s[i * nv + (i + 1)] = -0.05;
        }
    }
    let eqs = [EqualityRow {
        jacobian: vec![0.0_f64, 0.0, 0.0, 1.0, -1.0, 0.0],
        aref: 0.0,
        compliance: 1.0e-3,
    }];
    let floss = [FrictionLossRow {
        jacobian: vec![0.0_f64, 0.0, 0.0, 0.0, 0.0, 1.0],
        aref: 0.0,
        compliance: 1.0e-3,
        limit: 0.4,
    }];
    let contacts = [
        PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: [0.5_f64, 0.5, 0.0, 0.0, 0.0],
            normal_compliance: 1.0e-3,
            impratio: 1.0,
            jacobian: vec![
                1.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, // n
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, // t1
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // t2
            ],
            aref: [0.0_f64; 6],
            adhesion: 0.0,
        },
        PrimalContact {
            dim: ContactDim::Normal1,
            encoding: ConeEncoding::Elliptic,
            friction: [0.0_f64; 5],
            normal_compliance: 2.0e-3,
            impratio: 1.0,
            jacobian: vec![0.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0],
            aref: [0.0_f64; 6],
            adhesion: 0.0,
        },
    ];
    let qfrc = [-4.0_f64, 5.0, -1.5, -2.0, -1.0, 1.2];
    let prob = PrimalProblem {
        nv,
        mass_matrix: &mass,
        metric_addition: Some(&metric_s),
        qfrc_smooth: &qfrc,
        initial_qacc: None,
        equalities: &eqs,
        friction_loss: &floss,
        contacts: &contacts,
    };

    let cfg_dense = PrimalSolverConfig {
        mode: PrimalSolverMode::Newton,
        backend: HessianBackend::Dense,
        tolerance: 1.0e-12,
        enable_primal_noslip: true,
        noslip_iterations: 40,
        noslip_tolerance: 1.0e-16,
        max_iterations: 400,
        ..PrimalSolverConfig::default()
    };
    let sol_d1 = solve_primal_proximal(&prob, cfg_dense).expect("dense run 1");
    let sol_d2 = solve_primal_proximal(&prob, cfg_dense).expect("dense run 2");
    for (&a, &b) in sol_d1.qacc.iter().zip(sol_d2.qacc.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "dense primalnoslip must be bit-deterministic"
        );
    }

    let cfg_sparse = PrimalSolverConfig {
        backend: HessianBackend::Sparse,
        ..cfg_dense
    };
    let sol_s1 = solve_primal_proximal(&prob, cfg_sparse).expect("sparse run 1");
    let sol_s2 = solve_primal_proximal(&prob, cfg_sparse).expect("sparse run 2");
    for (&a, &b) in sol_s1.qacc.iter().zip(sol_s2.qacc.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "sparse primalnoslip must be bit-deterministic"
        );
    }
    for (&a, &b) in sol_d1.qacc.iter().zip(sol_s1.qacc.iter()) {
        assert!((a - b).abs() <= 1.0e-9, "dense vs sparse drift: {a} vs {b}");
    }

    // Plain Newton vs Hager-Zhang CG agreement (moderately conditioned compliance = 0.02).
    let eqs_cg = [EqualityRow {
        jacobian: vec![0.0_f64, 0.0, 0.0, 1.0, -1.0, 0.0],
        aref: 0.0,
        compliance: 2.0e-2,
    }];
    let floss_cg = [FrictionLossRow {
        jacobian: vec![0.0_f64, 0.0, 0.0, 0.0, 0.0, 1.0],
        aref: 0.0,
        compliance: 2.0e-2,
        limit: 0.4,
    }];
    let contacts_cg = [
        PrimalContact {
            normal_compliance: 2.0e-2,
            ..contacts[0].clone()
        },
        PrimalContact {
            normal_compliance: 4.0e-2,
            ..contacts[1].clone()
        },
    ];
    let prob_cg = PrimalProblem {
        equalities: &eqs_cg,
        friction_loss: &floss_cg,
        contacts: &contacts_cg,
        ..prob
    };
    let sol_newton = solve_primal_proximal(
        &prob_cg,
        PrimalSolverConfig {
            tolerance: 1.0e-13,
            ..PrimalSolverConfig::default()
        },
    )
    .expect("plain newton");
    let sol_cg = solve_primal_proximal(
        &prob_cg,
        PrimalSolverConfig {
            mode: PrimalSolverMode::ConjugateGradient,
            tolerance: 1.0e-16,
            max_iterations: 400,
            ..PrimalSolverConfig::default()
        },
    )
    .expect("plain HZ-CG");
    for (&a, &b) in sol_newton.qacc.iter().zip(sol_cg.qacc.iter()) {
        assert!(
            (a - b).abs() <= 1.0e-6,
            "Newton vs Hager-Zhang CG drift: {a} vs {b}"
        );
    }
}

#[test]
fn cost_guarded_primal_warmstart_accelerates_good_seed_and_rejects_hostile_seed() {
    let nv = 6_usize;
    let diag = [3.0_f64, 2.5, 2.0, 0.4, 0.5, 0.35];
    let mut mass = vec![0.0_f64; nv * nv];
    for (i, &d) in diag.iter().enumerate() {
        mass[i * nv + i] = d;
    }
    let qfrc_smooth = [18.0_f64, -9.0, -24.0, 1.8, -1.2, 0.9];
    let eqs = [EqualityRow {
        jacobian: vec![0.0, 0.0, 0.0, 1.0, -1.0, 0.0],
        aref: 0.0,
        compliance: 5.0e-3,
    }];
    let floss = [FrictionLossRow {
        jacobian: vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        aref: 0.0,
        compliance: 2.0e-3,
        limit: 0.5,
    }];
    let contacts = [
        PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: [0.55, 0.45, 0.0, 0.0, 0.0],
            normal_compliance: 1.0e-3,
            impratio: 1.5,
            jacobian: vec![
                0.0, 0.0, 1.0, 0.0, -0.25, 0.0, // normal
                1.0, 0.0, 0.0, 0.0, 0.0, 0.15, // slide 1
                0.0, 1.0, 0.0, -0.2, 0.0, 0.0, // slide 2
            ],
            aref: [0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
            adhesion: 0.0,
        },
        PrimalContact {
            dim: ContactDim::Normal1,
            encoding: ConeEncoding::Elliptic,
            friction: [0.0; 5],
            normal_compliance: 2.0e-3,
            impratio: 1.0,
            jacobian: vec![0.0, 0.0, 1.0, 0.15, 0.0, 0.0],
            aref: [0.02, 0.0, 0.0, 0.0, 0.0, 0.0],
            adhesion: 0.0,
        },
    ];
    let cfg = PrimalSolverConfig {
        tolerance: 1.0e-12,
        ..PrimalSolverConfig::default()
    };

    // 1. Cold start baseline.
    let prob_cold = PrimalProblem {
        nv,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc_smooth,
        initial_qacc: None,
        equalities: &eqs,
        friction_loss: &floss,
        contacts: &contacts,
    };
    let sol_cold = solve_primal_proximal(&prob_cold, cfg).expect("cold solve");
    assert!(sol_cold.receipt.converged);
    assert!(!sol_cold.receipt.warmstart_accepted);
    assert!(
        sol_cold.receipt.inner_iterations >= 2,
        "cold solve should need multiple Newton iterations: {}",
        sol_cold.receipt.inner_iterations
    );

    // 2. Converged optimal warmstart must be accepted and take <= 1 polish step (0 once grad < tol).
    let prob_exact = PrimalProblem {
        initial_qacc: Some(&sol_cold.qacc),
        ..prob_cold.clone()
    };
    let sol_exact = solve_primal_proximal(&prob_exact, cfg).expect("exact warmstart");
    assert!(sol_exact.receipt.converged);
    assert!(sol_exact.receipt.warmstart_accepted);
    assert!(
        sol_exact.receipt.inner_iterations <= 1
            && sol_exact.receipt.inner_iterations < sol_cold.receipt.inner_iterations,
        "exact warmstart ({}) should terminate in <= 1 step (< cold {})",
        sol_exact.receipt.inner_iterations,
        sol_cold.receipt.inner_iterations
    );
    for (&a, &b) in sol_cold.qacc.iter().zip(sol_exact.qacc.iter()) {
        assert!((a - b).abs() <= 1.0e-8, "exact warm vs cold drift: {a} vs {b}");
    }
    let prob_polished = PrimalProblem {
        initial_qacc: Some(&sol_exact.qacc),
        ..prob_cold.clone()
    };
    let sol_polished = solve_primal_proximal(&prob_polished, cfg).expect("polished warmstart");
    assert!(sol_polished.receipt.converged);
    assert!(sol_polished.receipt.warmstart_accepted);
    assert_eq!(sol_polished.receipt.inner_iterations, 0);
    for (&a, &b) in sol_exact.qacc.iter().zip(sol_polished.qacc.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // 3. Slightly perturbed warmstart must be accepted and take fewer iterations than cold.
    let near_seed: Vec<f64> = sol_cold
        .qacc
        .iter()
        .enumerate()
        .map(|(i, &v)| v + if i % 2 == 0 { 1.0e-2 } else { -1.0e-2 })
        .collect();
    let prob_near = PrimalProblem {
        initial_qacc: Some(&near_seed),
        ..prob_cold.clone()
    };
    let sol_near = solve_primal_proximal(&prob_near, cfg).expect("near warmstart");
    assert!(sol_near.receipt.converged);
    assert!(sol_near.receipt.warmstart_accepted);
    assert!(
        sol_near.receipt.inner_iterations < sol_cold.receipt.inner_iterations,
        "warmstart ({}) should beat cold ({})",
        sol_near.receipt.inner_iterations,
        sol_cold.receipt.inner_iterations
    );
    for (&a, &b) in sol_cold.qacc.iter().zip(sol_near.qacc.iter()) {
        assert!((a - b).abs() <= 1.0e-8, "warm vs cold drift: {a} vs {b}");
    }

    // 4. Hostile warmstart must be rejected and fall back 0-ULP bit-identically to cold start.
    let hostile = [1.0e4_f64, -1.0e4, 2.0e4, -5.0e3, 7.0e3, -8.0e3];
    let prob_hostile = PrimalProblem {
        initial_qacc: Some(&hostile),
        ..prob_cold.clone()
    };
    let sol_hostile = solve_primal_proximal(&prob_hostile, cfg).expect("hostile warmstart");
    assert!(sol_hostile.receipt.converged);
    assert!(!sol_hostile.receipt.warmstart_accepted);
    assert_eq!(
        sol_hostile.receipt.inner_iterations,
        sol_cold.receipt.inner_iterations
    );
    for (&a, &b) in sol_cold.qacc.iter().zip(sol_hostile.qacc.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "rejected warmstart must be 0-ULP bit-identical to cold start"
        );
    }
    for (&a, &b) in sol_cold.efc_force.iter().zip(sol_hostile.efc_force.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // 5. Unconstrained problem must report warmstart_accepted == false and exact M^{-1} qfrc.
    let prob_unconstrained = PrimalProblem {
        equalities: &[],
        friction_loss: &[],
        contacts: &[],
        initial_qacc: Some(&hostile),
        ..prob_cold
    };
    let sol_unc = solve_primal_proximal(&prob_unconstrained, cfg).expect("unconstrained");
    assert!(!sol_unc.receipt.warmstart_accepted);
    assert_eq!(sol_unc.receipt.inner_iterations, 0);
}

#[test]
fn translated_cone_adhesion_preserves_compression_and_shifts_friction_budget() {
    let mass = [
        2.0_f64, 0.0, 0.0,
        0.0, 2.0, 0.0,
        0.0, 0.0, 2.0,
    ];
    let j_id = vec![
        1.0_f64, 0.0, 0.0, // normal (+z)
        0.0, 1.0, 0.0, // tangent 1 (+x)
        0.0, 0.0, 1.0, // tangent 2 (+y)
    ];
    let mu = 0.5_f64;
    let adhesion = 12.0_f64;
    let r0 = 1.0e-5_f64;

    for encoding in [ConeEncoding::Elliptic, ConeEncoding::Pyramidal] {
        let base_contact = PrimalContact {
            dim: ContactDim::Slide3,
            encoding,
            friction: [mu, mu, 0.0, 0.0, 0.0],
            normal_compliance: r0,
            impratio: 1.0,
            jacobian: j_id.clone(),
            aref: [0.0_f64; 6],
            adhesion: 0.0,
        };
        let adh_contact = base_contact.clone().with_adhesion(adhesion);

        // 1. Resting compression invariance: pushing into floor (qfrc_n = -10 N) with zero slip
        //    must produce IDENTICAL acceleration and net contact force whether adhesion is 0 or 12 N.
        let qfrc_comp = [-10.0_f64, 2.0, 0.0];
        let cfg = PrimalSolverConfig {
            tolerance: 1.0e-13,
            ..PrimalSolverConfig::default()
        };
        let sol_no_adh = solve_primal_proximal(
            &PrimalProblem {
                nv: 3,
                mass_matrix: &mass,
                metric_addition: None,
                qfrc_smooth: &qfrc_comp,
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: std::slice::from_ref(&base_contact),
            },
            cfg,
        )
        .expect("comp no adh");
        let sol_adh = solve_primal_proximal(
            &PrimalProblem {
                nv: 3,
                mass_matrix: &mass,
                metric_addition: None,
                qfrc_smooth: &qfrc_comp,
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: std::slice::from_ref(&adh_contact),
            },
            cfg,
        )
        .expect("comp with adh");
        for i in 0..3 {
            assert!(
                (sol_no_adh.qacc[i] - sol_adh.qacc[i]).abs() < 1.0e-9,
                "{encoding:?} compression qacc[{i}] changed with adhesion: {} vs {}",
                sol_no_adh.qacc[i],
                sol_adh.qacc[i]
            );
            assert!(
                (sol_no_adh.contact_forces[0][i] - sol_adh.contact_forces[0][i]).abs() < 1.0e-9,
                "{encoding:?} compression force[{i}] changed with adhesion: {} vs {}",
                sol_no_adh.contact_forces[0][i],
                sol_adh.contact_forces[0][i]
            );
        }
        assert_eq!(sol_adh.receipt.total_adhesion_pull, 0.0);

        // 2. Tensile pull-off below threshold (F_pull = +8 N < adhesion = 12 N):
        //    surface holds attached with f_n = -8 N and near-zero normal acceleration!
        let qfrc_hold = [8.0_f64, 0.0, 0.0];
        let sol_hold = solve_primal_proximal(
            &PrimalProblem {
                nv: 3,
                mass_matrix: &mass,
                metric_addition: None,
                qfrc_smooth: &qfrc_hold,
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: std::slice::from_ref(&adh_contact),
            },
            cfg,
        )
        .expect("tensile hold");
        assert!((sol_hold.contact_forces[0][0] + 8.0).abs() < 1.0e-3);
        assert!(sol_hold.qacc[0].abs() < 1.0e-3);
        assert!((sol_hold.receipt.total_adhesion_pull - 8.0).abs() < 1.0e-3);
        assert!(sol_hold.receipt.max_cone_violation < 1.0e-11);
        // Exact generalized force balance: M * qacc == qfrc_smooth + qfrc_constraint.
        for i in 0..3 {
            let bal = 2.0 * sol_hold.qacc[i] - qfrc_hold[i] - sol_hold.qfrc_constraint[i];
            assert!(bal.abs() < 1.0e-9, "{encoding:?} hold balance[{i}] = {bal:e}");
        }

        // 3. Tensile breakaway above threshold (F_pull = +20 N > adhesion = 12 N):
        //    normal force saturates at f_n = -12 N and body accelerates away at (20 - 12)/2 = 4 m/s^2!
        let qfrc_break = [20.0_f64, 0.0, 0.0];
        let sol_break = solve_primal_proximal(
            &PrimalProblem {
                nv: 3,
                mass_matrix: &mass,
                metric_addition: None,
                qfrc_smooth: &qfrc_break,
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: std::slice::from_ref(&adh_contact),
            },
            cfg,
        )
        .expect("tensile breakaway");
        assert!((sol_break.contact_forces[0][0] + adhesion).abs() < 1.0e-10);
        assert!((sol_break.qacc[0] - 4.0).abs() < 1.0e-10);
        assert!((sol_break.receipt.total_adhesion_pull - adhesion).abs() < 1.0e-10);
        assert!(sol_break.receipt.max_cone_violation < 1.0e-11);

        // 4. Zero-normal-load adhesive shear stick & translated-cone slide:
        //    At qfrc_n = 0, friction budget is mu * (0 + 12) = 6 N.
        //    Lateral pull 4 N (< 6 N) must stick cleanly; 10 N (> 6 N) must slide on cone!
        let qfrc_stick = [0.0_f64, 4.0, 0.0];
        let sol_stick = solve_primal_proximal(
            &PrimalProblem {
                nv: 3,
                mass_matrix: &mass,
                metric_addition: None,
                qfrc_smooth: &qfrc_stick,
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: std::slice::from_ref(&adh_contact),
            },
            PrimalSolverConfig::with_primal_noslip(20, 1.0e-12),
        )
        .expect("zero-normal stick");
        assert!(
            sol_stick.qacc[1].abs() < 1.0e-3,
            "{encoding:?} adhesive shear should stick, got qacc_t = {}",
            sol_stick.qacc[1]
        );
        assert!((sol_stick.contact_forces[0][1] + 4.0).abs() < 1.0e-2);
        assert!(sol_stick.receipt.max_cone_violation < 1.0e-10);

        let qfrc_slide = [0.0_f64, 10.0, 0.0];
        let sol_slide = solve_primal_proximal(
            &PrimalProblem {
                nv: 3,
                mass_matrix: &mass,
                metric_addition: None,
                qfrc_smooth: &qfrc_slide,
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: std::slice::from_ref(&adh_contact),
            },
            cfg,
        )
        .expect("zero-normal slide");
        let f = sol_slide.contact_forces[0];
        let budget = mu * (f[0] + adhesion);
        assert!(
            (f[1].abs() - budget).abs() < 1.0e-2,
            "{encoding:?} sliding shear |f_t|={} vs translated budget mu*(f_n+a)={budget}",
            f[1].abs()
        );
        assert!(sol_slide.receipt.max_cone_violation < 1.0e-10);
        for i in 0..3 {
            let bal = 2.0 * sol_slide.qacc[i] - qfrc_slide[i] - sol_slide.qfrc_constraint[i];
            assert!(bal.abs() < 1.0e-9, "{encoding:?} slide balance[{i}] = {bal:e}");
        }
    }

    // 5. Fail-closed refusal on negative or NaN adhesion.
    let bad = PrimalContact {
        dim: ContactDim::Normal1,
        encoding: ConeEncoding::Elliptic,
        friction: [0.0; 5],
        normal_compliance: r0,
        impratio: 1.0,
        jacobian: vec![1.0, 0.0, 0.0],
        aref: [0.0; 6],
        adhesion: -1.0,
    };
    assert!(solve_primal_proximal(
        &PrimalProblem {
            nv: 3,
            mass_matrix: &mass,
            metric_addition: None,
            qfrc_smooth: &[0.0, 0.0, 0.0],
            initial_qacc: None,
            equalities: &[],
            friction_loss: &[],
            contacts: &[bad],
        },
        PrimalSolverConfig::default(),
    )
    .is_err());
}

#[test]
fn pyramid_encode_decode_roundtrip_and_nonnegative_inscribed_projection() {
    use fs_contact::primal_proximal::{decode_pyramid_force, encode_pyramid_force};

    let mu = [0.6, 0.4, 0.1, 0.05, 0.02];

    // 1. Exact roundtrip across Normal1, Slide3, Torsion4, Rolling6 including
    //    asymmetric & negative tangent loads (where MuJoCo's naive equal-split fails!).
    let cases: &[(ContactDim, [f64; 6])] = &[
        (ContactDim::Normal1, [12.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
        // |f1/mu0| + |f2/mu1| = 8.0 + 1.0 = 9.0 <= 10.0 (inside L1 pyramid, but |f1/mu0| = 8 > 10/2 = 5!)
        (ContactDim::Slide3, [10.0, -4.8, 0.4, 0.0, 0.0, 0.0]),
        (ContactDim::Spin4, [15.0, -3.6, 2.0, -0.35, 0.0, 0.0]),
        (ContactDim::Roll6, [25.0, 4.2, -2.4, 0.4, -0.15, 0.06]),
    ];

    for &(dim, force) in cases {
        let mut edges = [0.0_f64; 10];
        let n_edges = encode_pyramid_force(dim, mu, &force, &mut edges).expect("encode");
        assert_eq!(n_edges, dim.pyramidal_rows());
        for &e in &edges[..n_edges] {
            assert!(e >= 0.0, "{dim:?} produced negative pyramid edge {e}");
        }
        let mut decoded = [0.0_f64; 6];
        let d = decode_pyramid_force(dim, mu, &edges, &mut decoded).expect("decode");
        assert_eq!(d, dim.dim());
        for k in 0..d {
            assert!(
                (decoded[k] - force[k]).abs() < 1.0e-12,
                "{dim:?} roundtrip mismatch[{k}]: got {}, expected {}",
                decoded[k],
                force[k]
            );
        }
    }

    // 2. Force outside inscribed L1 pyramid (e.g. diagonal of L2 circle) stays >= 0
    //    and preserves normal force and tangent direction.
    let outside = [10.0, -4.2, 2.8, 0.0, 0.0, 0.0]; // L1 = 7 + 7 = 14 > 10
    let mut edges = [0.0_f64; 10];
    encode_pyramid_force(ContactDim::Slide3, mu, &outside, &mut edges).unwrap();
    for &e in &edges[..4] {
        assert!(e >= 0.0);
    }
    let mut dec = [0.0_f64; 6];
    decode_pyramid_force(ContactDim::Slide3, mu, &edges, &mut dec).unwrap();
    assert!((dec[0] - 10.0).abs() < 1e-12);
    // Direction preserved: dec[1]/outside[1] == dec[2]/outside[2] == 10/14.
    assert!((dec[1] / outside[1] - 10.0 / 14.0).abs() < 1e-12);
    assert!((dec[2] / outside[2] - 10.0 / 14.0).abs() < 1e-12);
}

#[test]
fn dual_pgs_nesterov_strong_duality_on_sticking_mixed_problem() {
    use fs_contact::primal_proximal::{
        DUAL_PGS_MODEL_FORM, PgsNesterovConfig, solve_dual_pgs_nesterov,
    };

    // 4-DoF SPD mass matrix with off-diagonal inertial coupling.
    let nv = 4;
    let mass = vec![
        2.5, 0.3, 0.0, 0.05, //
        0.3, 1.8, -0.2, 0.0, //
        0.0, -0.2, 3.0, 0.05, //
        0.05, 0.0, 0.05, 1.4,
    ];
    let qfrc_smooth = vec![-12.0, 2.0, -1.5, 3.5];

    let eq = EqualityRow {
        jacobian: vec![0.0, 0.5, -0.5, 0.0],
        aref: 0.0,
        compliance: 2.0e-3,
    };
    let fl = FrictionLossRow {
        jacobian: vec![0.0, 0.0, 1.0, 0.0],
        aref: 0.0,
        compliance: 1.0e-3,
        limit: 4.0,
    };
    // Contact 0: sticking elliptic Slide3 with anisotropic friction & impratio = 2.0.
    let c_stick = PrimalContact {
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Elliptic,
        friction: [0.8, 0.5, 0.01, 0.001, 0.001],
        normal_compliance: 1.0e-3,
        impratio: 2.0,
        jacobian: vec![
            1.0, 0.0, 0.0, 0.0, // normal
            0.0, 1.0, 0.0, 0.0, // slide1
            0.0, 0.0, 1.0, 0.0, // slide2
        ],
        aref: [0.0; 6],
        adhesion: 0.0,
    };
    // Contact 1: adhesive Normal1 contact pulling in tension (f_n < 0) against +3.5 N pull.
    let c_adh = PrimalContact {
        dim: ContactDim::Normal1,
        encoding: ConeEncoding::Elliptic,
        friction: [0.0; 5],
        normal_compliance: 2.0e-3,
        impratio: 1.0,
        jacobian: vec![0.0, 0.0, 0.0, 1.0],
        aref: [0.0; 6],
        adhesion: 6.0,
    };
    // Contact 2: pyramidal Slide3 contact.
    let c_pyr = PrimalContact {
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Pyramidal,
        friction: [0.6, 0.6, 0.01, 0.001, 0.001],
        normal_compliance: 1.5e-3,
        impratio: 1.0,
        jacobian: vec![
            0.5, 0.0, 0.5, 0.0, //
            0.0, 0.5, 0.0, 0.0, //
            0.0, 0.0, 0.5, 0.0,
        ],
        aref: [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        adhesion: 1.5,
    };

    let problem = PrimalProblem {
        nv,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc_smooth,
        initial_qacc: None,
        equalities: &[eq],
        friction_loss: &[fl],
        contacts: &[c_stick, c_adh, c_pyr],
    };

    let primal_sol = solve_primal_proximal(
        &problem,
        PrimalSolverConfig {
            tolerance: 1.0e-13,
            max_iterations: 200,
            ..PrimalSolverConfig::default()
        },
    )
    .expect("primal solve");
    let pgs_cfg = PgsNesterovConfig {
        max_iterations: 2000,
        tolerance: 1.0e-15,
        ..PgsNesterovConfig::default()
    };
    let (dual_sol, pgs_rec) = solve_dual_pgs_nesterov(&problem, pgs_cfg).expect("dual PGS solve");

    assert!(pgs_rec.converged, "PGS did not converge: {pgs_rec:?}");
    assert_eq!(dual_sol.receipt.authority, NumericalKind::Estimate);
    assert_eq!(dual_sol.receipt.color_rank, ColorRank::Estimated);
    assert_eq!(dual_sol.receipt.model_form, DUAL_PGS_MODEL_FORM);
    assert!(dual_sol.receipt.converged);
    assert!(
        dual_sol.receipt.max_cone_violation <= 1.0e-12,
        "cone violated: {}",
        dual_sol.receipt.max_cone_violation
    );
    // Contact 1 pulls in genuine adhesion tension.
    assert!(
        dual_sol.contact_forces[1][0] < -1.0,
        "expected tensile adhesion force, got {}",
        dual_sol.contact_forces[1][0]
    );
    assert!(dual_sol.receipt.total_adhesion_pull > 1.0);

    // Contact 0 must be strictly sticking (Quadratic) so primal & dual obey exact strong duality.
    assert_eq!(primal_sol.contact_states[0], ConstraintState::Quadratic);
    assert_eq!(dual_sol.contact_states[0], ConstraintState::Quadratic);
    // Exact strong duality on sticking contacts + equalities + frictionloss + pyramidal.
    for i in 0..nv {
        assert!(
            (dual_sol.qacc[i] - primal_sol.qacc[i]).abs() < 1.0e-5,
            "qacc[{i}] mismatch: dual={} primal={}",
            dual_sol.qacc[i],
            primal_sol.qacc[i]
        );
    }
    for (ci, (df, pf)) in dual_sol
        .contact_forces
        .iter()
        .zip(primal_sol.contact_forces.iter())
        .enumerate()
    {
        for k in 0..3 {
            assert!(
                (df[k] - pf[k]).abs() < 1.0e-4,
                "contact {ci}[{k}] force mismatch: dual={} primal={}",
                df[k],
                pf[k]
            );
        }
    }
    assert!(
        (dual_sol.receipt.total_adhesion_pull - primal_sol.receipt.total_adhesion_pull).abs()
            < 1.0e-4
    );

    // Bitwise determinism across repeated solves.
    let (dual_repeat, pgs_repeat) = solve_dual_pgs_nesterov(&problem, pgs_cfg).unwrap();
    assert_eq!(dual_repeat, dual_sol);
    assert_eq!(pgs_repeat, pgs_rec);
}

#[test]
fn dual_pgs_nesterov_eliminates_sliding_normal_dilation_vs_associated_primal() {
    use fs_contact::primal_proximal::{PgsNesterovConfig, solve_dual_pgs_nesterov};

    // Single 1 kg particle on a horizontal plane: normal axis = DoF 0, tangents = DoFs 1, 2.
    // Pressed downward with 10 N while sliding rapidly along +t1 at 8 m/s (1-step impulse form).
    let mass = vec![
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 1.0,
    ];
    let qfrc_smooth = vec![-10.0, 8.0, 0.0];
    let mu = 0.5;
    let r0 = 1.0e-6;
    let contact = PrimalContact {
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Elliptic,
        friction: [mu, mu, 0.005, 1.0e-4, 1.0e-4],
        normal_compliance: r0,
        impratio: 1.0,
        jacobian: vec![
            1.0, 0.0, 0.0, // normal
            0.0, 1.0, 0.0, // slide1
            0.0, 0.0, 1.0, // slide2
        ],
        aref: [0.0; 6],
        adhesion: 0.0,
    };
    let problem = PrimalProblem {
        nv: 3,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc_smooth,
        initial_qacc: None,
        equalities: &[],
        friction_loss: &[],
        contacts: &[contact],
    };

    let primal_sol =
        solve_primal_proximal(&problem, PrimalSolverConfig::default()).expect("primal solve");
    let (dual_sol, pgs_rec) =
        solve_dual_pgs_nesterov(&problem, PgsNesterovConfig::default()).expect("dual PGS solve");

    assert!(pgs_rec.converged);
    // Associated-cone primal exhibits classic normal dilation v_n ~ mu * v_t > 1.0.
    assert!(
        primal_sol.qacc[0] > 1.0,
        "expected associated-cone normal dilation, got v_n={}",
        primal_sol.qacc[0]
    );
    // Non-associated dual PGS has ZERO artificial sliding normal dilation:
    // f_n = 10 / (1 + R0), f_t1 = -mu * f_n, v_n = -R0 * f_n ~ -1e-5.
    let expected_fn = 10.0 / (1.0 + r0);
    let expected_vn = -r0 * expected_fn;
    let expected_ft1 = -mu * expected_fn;
    assert!(
        (dual_sol.qacc[0] - expected_vn).abs() < 1.0e-9,
        "dual PGS normal velocity drifted: got {}, expected {}",
        dual_sol.qacc[0],
        expected_vn
    );
    assert!((dual_sol.contact_forces[0][0] - expected_fn).abs() < 1.0e-8);
    assert!((dual_sol.contact_forces[0][1] - expected_ft1).abs() < 1.0e-8);
    assert!(dual_sol.contact_forces[0][2].abs() < 1.0e-12);
    assert_eq!(dual_sol.contact_states[0], ConstraintState::Cone);
    assert!(dual_sol.receipt.max_cone_violation <= 1.0e-12);

    // Invalid PgsNesterovConfig fails closed even on unconstrained (nefc == 0) problems.
    let empty_prob = PrimalProblem {
        nv: 3,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc_smooth,
        initial_qacc: None,
        equalities: &[],
        friction_loss: &[],
        contacts: &[],
    };
    assert!(solve_dual_pgs_nesterov(
        &empty_prob,
        PgsNesterovConfig {
            max_iterations: 0,
            ..PgsNesterovConfig::default()
        },
    )
    .is_err());
    assert!(solve_dual_pgs_nesterov(
        &empty_prob,
        PgsNesterovConfig {
            tolerance: -1.0,
            ..PgsNesterovConfig::default()
        },
    )
    .is_err());

    // Condim = 6 with MuJoCo default tiny rolling friction (1e-4) on a heavy body (m = 1e4 kg)
    // exercises scaled Hessian entries mu_roll^2 * A_ii ~ 1e-16 < 1e-15 in `pgs_nesterov`.
    let mut heavy_mass = vec![0.0_f64; 36];
    for i in 0..6 {
        heavy_mass[i * 6 + i] = 1.0e4;
    }
    let heavy_qfrc = vec![-1.0e3, 50.0, -25.0, 0.5, -0.01, 0.008];
    let mut id6 = vec![0.0_f64; 36];
    for i in 0..6 {
        id6[i * 6 + i] = 1.0;
    }
    let roll6 = PrimalContact {
        dim: ContactDim::Roll6,
        encoding: ConeEncoding::Elliptic,
        friction: [1.0, 1.0, 0.005, 1.0e-4, 1.0e-4],
        normal_compliance: 1.0e-8,
        impratio: 1.0,
        jacobian: id6,
        aref: [0.0; 6],
        adhesion: 0.0,
    };
    let heavy_prob = PrimalProblem {
        nv: 6,
        mass_matrix: &heavy_mass,
        metric_addition: None,
        qfrc_smooth: &heavy_qfrc,
        initial_qacc: None,
        equalities: &[],
        friction_loss: &[],
        contacts: &[roll6],
    };
    let primal_roll = solve_primal_proximal(
        &heavy_prob,
        PrimalSolverConfig {
            tolerance: 1.0e-13,
            ..PrimalSolverConfig::default()
        },
    )
    .expect("primal roll6");
    let (dual_roll, roll_rec) = solve_dual_pgs_nesterov(
        &heavy_prob,
        PgsNesterovConfig {
            max_iterations: 200,
            tolerance: 1.0e-18,
            ..PgsNesterovConfig::default()
        },
    )
    .expect("dual roll6");
    assert!(roll_rec.converged);
    assert!(dual_roll.receipt.max_cone_violation <= 1.0e-12);
    for k in 0..6 {
        assert!(
            (dual_roll.contact_forces[0][k] - primal_roll.contact_forces[0][k]).abs() <= 1.0e-5,
            "heavy roll6 force[{k}] mismatch: dual={} primal={}",
            dual_roll.contact_forces[0][k],
            primal_roll.contact_forces[0][k]
        );
    }
}

#[test]
fn dual_pgs_seeded_accelerates_elliptic_pyramidal_adhesion_and_guards_hostile_seed() {
    use fs_contact::primal_proximal::{
        PgsNesterovConfig, solve_dual_pgs_nesterov, solve_dual_pgs_nesterov_seeded,
    };

    let mass = [
        2.0, 0.0, 0.0, //
        0.0, 2.0, 0.0, //
        0.0, 0.0, 2.0,
    ];
    // Sliding + normal load so normal & tangential reactions are both active.
    let qfrc = [-12.0, 5.0, -3.5];
    let jac = vec![
        1.0, 0.0, 0.0, // normal
        0.0, 1.0, 0.0, // t1
        0.0, 0.0, 1.0, // t2
    ];
    for (encoding, adhesion) in [
        (ConeEncoding::Elliptic, 0.0),
        (ConeEncoding::Pyramidal, 0.0),
        (ConeEncoding::Elliptic, 4.0),
        (ConeEncoding::Pyramidal, 4.0),
    ] {
        let con = PrimalContact {
            dim: ContactDim::Slide3,
            encoding,
            friction: [0.6, 0.4, 0.0, 0.0, 0.0],
            normal_compliance: 1.0e-4,
            impratio: 1.0,
            jacobian: jac.clone(),
            aref: [0.0; 6],
            adhesion,
        };
        let prob = PrimalProblem {
            nv: 3,
            mass_matrix: &mass,
            metric_addition: None,
            qfrc_smooth: &qfrc,
            initial_qacc: None,
            equalities: &[],
            friction_loss: &[],
            contacts: &[con],
        };
        let cfg = PgsNesterovConfig {
            max_iterations: 200,
            tolerance: 1.0e-16,
            ..PgsNesterovConfig::default()
        };
        let (cold_sol, cold_rec) = solve_dual_pgs_nesterov(&prob, cfg).expect("cold dual pgs");
        assert!(cold_rec.converged);
        let exact_seed = [
            cold_sol.contact_forces[0][0],
            cold_sol.contact_forces[0][1],
            cold_sol.contact_forces[0][2],
        ];
        // Near-exact transported seed must be accepted and require <= cold iterations.
        let near_seed = [exact_seed[0] * 0.98, exact_seed[1] * 0.95, exact_seed[2] * 0.95];
        let (warm_sol, warm_rec) =
            solve_dual_pgs_nesterov_seeded(&prob, cfg, Some(&[Some(near_seed)]))
                .expect("seeded dual pgs");
        assert!(warm_rec.converged);
        assert!(warm_sol.receipt.warmstart_accepted);
        assert!(
            warm_rec.iterations <= cold_rec.iterations,
            "seeded dual PGS iterations {} exceeded cold {} ({encoding:?}, adhesion={adhesion})",
            warm_rec.iterations,
            cold_rec.iterations
        );
        for k in 0..3 {
            assert!(
                (warm_sol.contact_forces[0][k] - cold_sol.contact_forces[0][k]).abs() <= 1.0e-6,
                "seeded vs cold mismatch[{k}] ({encoding:?}, adhesion={adhesion}): {} vs {}",
                warm_sol.contact_forces[0][k],
                cold_sol.contact_forces[0][k]
            );
        }

        // Hostile seed (massive wrong force) must be rejected by the dual cost guard (0-regression!).
        let hostile = [1.0e6, -5.0e5, 5.0e5];
        let (guarded_sol, guarded_rec) =
            solve_dual_pgs_nesterov_seeded(&prob, cfg, Some(&[Some(hostile)]))
                .expect("guarded dual pgs");
        assert!(guarded_rec.converged);
        assert!(!guarded_sol.receipt.warmstart_accepted);
        assert_eq!(guarded_rec.iterations, cold_rec.iterations);
    }
}

#[test]
fn primal_proximal_workspace_matches_0_ulp_and_reuses_capacity() {
    use fs_contact::primal_proximal::{
        PrimalProximalWorkspace, PrimalSolution, solve_primal_proximal_into,
    };

    let nv = 6;
    let mut mass = vec![0.0_f64; nv * nv];
    for i in 0..nv {
        mass[i * nv + i] = 2.5;
    }
    let qfrc_smooth = vec![1.2, -0.8, -19.62, 0.3, -0.2, 0.1];
    let mut j_con = vec![0.0_f64; 3 * nv];
    j_con[2] = 1.0; // normal along +z
    j_con[nv + 0] = 1.0; // tangent 1 along +x
    j_con[2 * nv + 1] = 1.0; // tangent 2 along +y
    let con = PrimalContact {
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Elliptic,
        friction: [0.6, 0.5, 0.005, 0.0001, 0.0001],
        normal_compliance: 1.0e-4,
        impratio: 1.0,
        jacobian: j_con,
        aref: [-3.5, 0.4, -0.25, 0.0, 0.0, 0.0],
        adhesion: 0.2,
    };
    let eq = EqualityRow {
        jacobian: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        aref: 0.1,
        compliance: 1.0e-4,
    };
    let fl = FrictionLossRow {
        jacobian: vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        aref: -0.2,
        compliance: 1.0e-4,
        limit: 0.5,
    };
    let prob = PrimalProblem {
        nv,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc_smooth,
        initial_qacc: None,
        equalities: core::slice::from_ref(&eq),
        friction_loss: core::slice::from_ref(&fl),
        contacts: core::slice::from_ref(&con),
    };

    let configs = [
        PrimalSolverConfig::default(),
        PrimalSolverConfig {
            backend: HessianBackend::Sparse,
            ..PrimalSolverConfig::default()
        },
        PrimalSolverConfig {
            mode: PrimalSolverMode::ConjugateGradient,
            ..PrimalSolverConfig::default()
        },
        PrimalSolverConfig::with_primal_noslip(10, 1.0e-12),
    ];

    let mut ws = PrimalProximalWorkspace::with_capacity(nv, 8);
    let mut sol_ws = PrimalSolution::default();
    for cfg in configs {
        let ref_sol = solve_primal_proximal(&prob, cfg).expect("reference solve");
        solve_primal_proximal_into(&prob, cfg, &mut ws, &mut sol_ws).expect("ws solve");
        assert_eq!(sol_ws.receipt, ref_sol.receipt, "receipt mismatch for {cfg:?}");
        for (a, b) in sol_ws.qacc.iter().zip(ref_sol.qacc.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "0-ULP qacc mismatch for {cfg:?}");
        }
        for (a, b) in sol_ws
            .qfrc_constraint
            .iter()
            .zip(ref_sol.qfrc_constraint.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits(), "0-ULP qfrc mismatch for {cfg:?}");
        }
        for (a, b) in sol_ws.efc_force.iter().zip(ref_sol.efc_force.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "0-ULP efc_force mismatch for {cfg:?}");
        }
    }

    // Warm-up dense Newton + primalnoslip, then confirm ZERO capacity growth across 40 solves!
    let dense_cfg = PrimalSolverConfig::with_primal_noslip(8, 1.0e-12);
    solve_primal_proximal_into(&prob, dense_cfg, &mut ws, &mut sol_ws).expect("warmup 1");
    solve_primal_proximal_into(&prob, dense_cfg, &mut ws, &mut sol_ws).expect("warmup 2");
    let cap_ws = ws.retained_capacity_bytes();
    let cap_qacc = sol_ws.qacc.capacity();
    let cap_efc = sol_ws.efc_force.capacity();
    assert!(cap_ws > 0);
    for _ in 0..40 {
        solve_primal_proximal_into(&prob, dense_cfg, &mut ws, &mut sol_ws).expect("steady solve");
    }
    assert_eq!(ws.retained_capacity_bytes(), cap_ws);
    assert_eq!(sol_ws.qacc.capacity(), cap_qacc);
    assert_eq!(sol_ws.efc_force.capacity(), cap_efc);
}

#[test]
fn o5_sparse_amd_reorder_cuts_fill_in_and_matches_dense_newton() {
    // Arrow/star topology with the hub placed at the highest DOF index (nv - 1):
    // under natural reverse Cholesky (eliminating nv - 1 first), eliminating the hub
    // first creates dense fill-in across all 23 leaves (nnz(L) = 24*25/2 = 300).
    // Fill-reducing AMD moves the hub to index 0 (eliminated last in reverse Cholesky),
    // achieving zero fill-in (nnz(L) = 24 + 23 = 47, > 6x reduction!).
    let nv = 24_usize;
    let hub = nv - 1;
    let mut mass = vec![0.0_f64; nv * nv];
    for i in 0..nv {
        mass[i * nv + i] = 4.0 + 0.1 * (i as f64);
    }
    for leaf in 0..hub {
        let off = 0.08 * if leaf % 2 == 0 { 1.0 } else { -1.0 };
        mass[hub * nv + leaf] = off;
        mass[leaf * nv + hub] = off;
    }
    let qfrc: Vec<f64> = (0..nv)
        .map(|i| -2.5 + 0.4 * ((i % 7) as f64) - 0.15 * (i as f64))
        .collect();

    // Add 3D elliptic frictional contacts on several leaves + 2 equalities touching hub.
    let mut contacts = Vec::new();
    for &leaf in &[0_usize, 5, 11, 17] {
        let mut j = vec![0.0_f64; 3 * nv];
        j[leaf] = 1.0;
        j[nv + leaf] = 0.25;
        j[nv + (leaf + 1)] = 0.9;
        j[2 * nv + (leaf + 2)] = 1.0;
        contacts.push(PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: [0.45, 0.45, 0.005, 0.0001, 0.0001],
            normal_compliance: 1.0e-3,
            impratio: 1.0,
            jacobian: j,
            aref: [0.35, -0.8, 0.4, 0.0, 0.0, 0.0],
            adhesion: 0.0,
        });
    }
    let mut eq_j0 = vec![0.0_f64; nv];
    eq_j0[hub] = 1.0;
    eq_j0[3] = -0.5;
    let equalities = vec![EqualityRow {
        jacobian: eq_j0,
        aref: 0.2,
        compliance: 2.0e-3,
    }];

    let prob = PrimalProblem {
        nv,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &qfrc,
        initial_qacc: None,
        equalities: &equalities,
        friction_loss: &[],
        contacts: &contacts,
    };

    let cfg_dense = PrimalSolverConfig {
        backend: HessianBackend::Dense,
        tolerance: 1.0e-12,
        ..Default::default()
    };
    let cfg_sparse = PrimalSolverConfig {
        backend: HessianBackend::Sparse,
        tolerance: 1.0e-12,
        ..Default::default()
    };

    let sol_dense = solve_primal_proximal(&prob, cfg_dense).expect("dense newton");
    let sol_sparse = solve_primal_proximal(&prob, cfg_sparse).expect("sparse newton");

    assert!(sol_dense.receipt.converged);
    assert!(sol_sparse.receipt.converged);
    assert!(
        sol_sparse.receipt.sparse_reordered,
        "expected AMD reorder to activate on hub-last arrow topology"
    );
    assert!(
        sol_sparse.receipt.sparse_nnz_l * 2 <= sol_sparse.receipt.sparse_nat_nnz_l,
        "expected >= 2x nnz(L) fill-in reduction: reordered={} natural={}",
        sol_sparse.receipt.sparse_nnz_l,
        sol_sparse.receipt.sparse_nat_nnz_l
    );
    for i in 0..nv {
        assert!(
            (sol_dense.qacc[i] - sol_sparse.qacc[i]).abs() < 1.0e-11,
            "qacc[{i}] dense={} sparse={}",
            sol_dense.qacc[i],
            sol_sparse.qacc[i]
        );
    }
    for (r, (&fd, &fs)) in sol_dense
        .efc_force
        .iter()
        .zip(sol_sparse.efc_force.iter())
        .enumerate()
    {
        assert!(
            (fd - fs).abs() < 1.0e-10,
            "efc_force[{r}] dense={fd} sparse={fs}"
        );
    }
}

#[test]
fn p4_dual_noslip_eliminates_incline_creep_with_zero_normal_dilation() {
    use fs_contact::primal_proximal::{PgsNesterovConfig, solve_dual_pgs_nesterov};

    // 1. Single-step check on BOTH elliptic & pyramidal 25° incline (mu = 0.6 > tan(25°) = 0.4663):
    //    Dual PGS with soft compliance R_t > 0 leaves compliant tangential slip acceleration;
    //    NoSlip holds normal force f_n strictly invariant (zero normal dilation) and drives
    //    tangential slip acceleration a_t to ~0!
    let theta = 25.0_f64.to_radians();
    let mass = 2.0_f64;
    let g = 9.81_f64;
    let mu = 0.6_f64;
    let fn_grav = mass * g * theta.cos();
    let ft_grav = mass * g * theta.sin();
    let m_mat = [mass, 0.0, 0.0, 0.0, mass, 0.0, 0.0, 0.0, mass];
    let j_id = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    // Note: in a 4-edge 3D pyramidal cone, pair 0 carries f0+f1 = 2*mid_0 <= 0.5*f_N when
    // all edges are active, so interior static hold requires 0.5*mu > tan(25°) = 0.4663 (mu = 1.0),
    // whereas the exact elliptic cone holds any mu > tan(25°) (mu = 0.6).
    for (encoding, mu_case, normal_compliance) in [
        (ConeEncoding::Elliptic, mu, 0.05_f64),
        (ConeEncoding::Pyramidal, 1.0_f64, 0.05_f64),
    ] {
        let dt = 0.01_f64;
        let mut x_plain = [0.0_f64; 3];
        let mut v_plain = [0.0_f64; 3];
        let mut x_noslip = [0.0_f64; 3];
        let mut v_noslip = [0.0_f64; 3];

        let cfg_plain = PgsNesterovConfig {
            max_iterations: 400,
            tolerance: 1.0e-13,
            noslip_iterations: 0,
            ..PgsNesterovConfig::default()
        };
        let cfg_noslip = PgsNesterovConfig {
            max_iterations: 400,
            tolerance: 1.0e-13,
            noslip_iterations: 8,
            noslip_tolerance: 1.0e-13,
            ..PgsNesterovConfig::default()
        };

        // First verify exact zero normal-force change on step 0.
        let con0 = PrimalContact {
            dim: ContactDim::Slide3,
            encoding,
            friction: [mu_case, mu_case, 0.005, 1.0e-4, 1.0e-4],
            normal_compliance,
            impratio: 1.0,
            jacobian: j_id.clone(),
            aref: [0.0; 6],
            adhesion: 0.0,
        };
        let prob0 = PrimalProblem {
            nv: 3,
            mass_matrix: &m_mat,
            metric_addition: None,
            qfrc_smooth: &[-fn_grav, ft_grav, 0.0],
            initial_qacc: None,
            equalities: &[],
            friction_loss: &[],
            contacts: &[con0],
        };
        let (sol_p0, rec_p0) = solve_dual_pgs_nesterov(&prob0, cfg_plain).expect("plain step0");
        let (sol_n0, rec_n0) = solve_dual_pgs_nesterov(&prob0, cfg_noslip).expect("noslip step0");
        assert_eq!(rec_p0.noslip_iterations, 0);
        assert!(rec_n0.noslip_iterations >= 1);
        assert_eq!(sol_n0.receipt.outer_iterations, rec_n0.noslip_iterations);
        // Zero normal dilation: physical normal force f_n is identical before vs after NoSlip!
        assert!(
            (sol_n0.contact_forces[0][0] - sol_p0.contact_forces[0][0]).abs() < 1.0e-13,
            "{encoding:?}: normal force shifted by NoSlip: plain={} noslip={}",
            sol_p0.contact_forces[0][0],
            sol_n0.contact_forces[0][0]
        );
        // Plain compliant dual PGS slips tangentially; NoSlip cancels tangential acceleration!
        assert!(sol_p0.qacc[1].abs() > 1.0e-3, "{encoding:?}: expected plain creep");
        assert!(
            sol_n0.qacc[1].abs() < 1.0e-11,
            "{encoding:?}: expected NoSlip zero tangent accel, got {}",
            sol_n0.qacc[1]
        );

        // Simulate 10 seconds (1,000 steps) on the 25° incline!
        for _ in 0..1000 {
            let con_p = PrimalContact {
                dim: ContactDim::Slide3,
                encoding,
                friction: [mu_case, mu_case, 0.005, 1.0e-4, 1.0e-4],
                normal_compliance,
                impratio: 1.0,
                jacobian: j_id.clone(),
                aref: [-20.0 * v_plain[0] - 400.0 * x_plain[0], -20.0 * v_plain[1], -20.0 * v_plain[2], 0.0, 0.0, 0.0],
                adhesion: 0.0,
            };
            let prob_p = PrimalProblem {
                nv: 3,
                mass_matrix: &m_mat,
                metric_addition: None,
                qfrc_smooth: &[-fn_grav, ft_grav, 0.0],
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: &[con_p],
            };
            let (sp, _) = solve_dual_pgs_nesterov(&prob_p, cfg_plain).expect("plain");
            for i in 0..3 {
                v_plain[i] += dt * sp.qacc[i];
                x_plain[i] += dt * v_plain[i];
            }

            let con_n = PrimalContact {
                dim: ContactDim::Slide3,
                encoding,
                friction: [mu_case, mu_case, 0.005, 1.0e-4, 1.0e-4],
                normal_compliance,
                impratio: 1.0,
                jacobian: j_id.clone(),
                aref: [-20.0 * v_noslip[0] - 400.0 * x_noslip[0], -20.0 * v_noslip[1], -20.0 * v_noslip[2], 0.0, 0.0, 0.0],
                adhesion: 0.0,
            };
            let prob_n = PrimalProblem {
                nv: 3,
                mass_matrix: &m_mat,
                metric_addition: None,
                qfrc_smooth: &[-fn_grav, ft_grav, 0.0],
                initial_qacc: None,
                equalities: &[],
                friction_loss: &[],
                contacts: &[con_n],
            };
            let (sn, _) = solve_dual_pgs_nesterov(&prob_n, cfg_noslip).expect("noslip");
            for i in 0..3 {
                v_noslip[i] += dt * sn.qacc[i];
                x_noslip[i] += dt * v_noslip[i];
            }
        }
        assert!(
            x_plain[1].abs() > 1.0e-2,
            "{encoding:?}: expected substantial plain creep over 10s, got {}",
            x_plain[1]
        );
        assert!(
            x_noslip[1].abs() < 1.0e-9,
            "{encoding:?}: expected NoSlip tangential drift < 1e-9 m over 10s, got {}",
            x_noslip[1]
        );
    }
}

#[test]
fn non_associated_primal_eliminates_sliding_normal_dilation_and_matches_dual_pgs() {
    use fs_contact::primal_proximal::{
        PgsNesterovConfig, PrimalProximalWorkspace, PrimalSolution,
        evaluate_primal_inverse_forces_into, solve_dual_pgs_nesterov,
        solve_primal_proximal_into,
    };

    // Single 1 kg particle on a horizontal plane: normal axis = DoF 0, tangents = DoFs 1, 2.
    // Pressed downward with 10 N while sliding rapidly along +t1 across multiple friction
    // coefficients and impedance ratios (`impratio = 1` and `impratio = 100`).
    let mass = [
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, 1.0,
    ];
    let qfrc_smooth = [-10.0, 22.0, -12.0];
    let r0 = 1.0e-4;
    let jac = vec![
        1.0, 0.0, 0.0, // normal
        0.0, 1.0, 0.0, // slide1
        0.0, 0.0, 1.0, // slide2
    ];

    for (mu0, mu1, impratio, adhesion) in [
        (0.5, 0.5, 1.0, 0.0),
        (0.8, 0.8, 100.0, 0.0),
        (1.5, 0.9, 10.0, 0.0),
        (0.6, 0.6, 1.0, 3.0),
    ] {
        let contact = PrimalContact {
            dim: ContactDim::Slide3,
            encoding: ConeEncoding::Elliptic,
            friction: [mu0, mu1, 0.005, 1.0e-4, 1.0e-4],
            normal_compliance: r0,
            impratio,
            jacobian: jac.clone(),
            aref: [0.0; 6],
            adhesion,
        };
        let problem = PrimalProblem {
            nv: 3,
            mass_matrix: &mass,
            metric_addition: None,
            qfrc_smooth: &qfrc_smooth,
            initial_qacc: None,
            equalities: &[],
            friction_loss: &[],
            contacts: &[contact],
        };

        // Negative control: default associated primal solver exhibits artificial normal dilation.
        let assoc_sol = solve_primal_proximal(&problem, PrimalSolverConfig::default())
            .expect("associated primal solve");
        assert!(
            assoc_sol.qacc[0] > 0.1,
            "negative control failed: expected associated normal dilation for mu=({mu0},{mu1}), impratio={impratio}, got v_n={}",
            assoc_sol.qacc[0]
        );

        // Non-associated primal Newton converges tightly and matches dual PGS with zero normal dilation.
        let na_cfg = PrimalSolverConfig {
            enable_non_associated_normal: true,
            tolerance: 1.0e-12,
            ..PrimalSolverConfig::default()
        };
        let na_sol = solve_primal_proximal(&problem, na_cfg).expect("non-associated primal solve");
        let (dual_sol, pgs_rec) = solve_dual_pgs_nesterov(
            &problem,
            PgsNesterovConfig {
                max_iterations: 400,
                tolerance: 1.0e-16,
                ..PgsNesterovConfig::default()
            },
        )
        .expect("dual pgs solve");
        assert!(na_sol.receipt.converged, "non-associated Newton must converge");
        assert!(pgs_rec.converged);
        assert!(
            na_sol.receipt.outer_iterations <= 12,
            "Aitken acceleration should converge quickly, got {} outer iters",
            na_sol.receipt.outer_iterations
        );
        assert!(
            na_sol.receipt.max_cone_violation <= 1.0e-12,
            "cone violation {}",
            na_sol.receipt.max_cone_violation
        );

        // Exact soft-normal Signorini complementarity: jar_n_unshifted + R0 * (f_n + adhesion) == 0.
        let fn_phys = na_sol.contact_forces[0][0];
        let f_hat_n = fn_phys + adhesion;
        let jar_n_shifted_adh = na_sol.qacc[0] - r0 * adhesion;
        let normal_comp_err = (jar_n_shifted_adh + r0 * f_hat_n).abs();
        assert!(
            normal_comp_err < 1.0e-9,
            "non-associated normal complementarity error {normal_comp_err} (mu=({mu0},{mu1}), impratio={impratio}, adh={adhesion})"
        );

        for k in 0..3 {
            assert!(
                (na_sol.qacc[k] - dual_sol.qacc[k]).abs() < 1.0e-7,
                "qacc[{k}] mismatch vs dual PGS: na={} dual={}",
                na_sol.qacc[k],
                dual_sol.qacc[k]
            );
            assert!(
                (na_sol.contact_forces[0][k] - dual_sol.contact_forces[0][k]).abs() < 1.0e-6,
                "force[{k}] mismatch vs dual PGS: na={} dual={}",
                na_sol.contact_forces[0][k],
                dual_sol.contact_forces[0][k]
            );
        }

        // Closed-form inverse evaluation under non_associated_normal = true closes algebraically!
        let mut ws = PrimalProximalWorkspace::new();
        let mut qfrc_con_inv = vec![0.0_f64; 3];
        let mut cf_inv = Vec::new();
        let mut cs_inv = Vec::new();
        let active = evaluate_primal_inverse_forces_into(
            3,
            &[],
            &[],
            problem.contacts,
            &na_sol.qacc,
            true,
            &mut ws,
            &mut qfrc_con_inv,
            &mut cf_inv,
            &mut cs_inv,
        )
        .expect("inverse eval");
        assert!(active >= 1);
        for k in 0..3 {
            assert!(
                (qfrc_con_inv[k] - na_sol.qfrc_constraint[k]).abs() < 1.0e-8,
                "inverse constraint force[{k}] mismatch: inv={} fwd={}",
                qfrc_con_inv[k],
                na_sol.qfrc_constraint[k]
            );
        }

        // Workspace reuse produces 0-ULP bit-identical results and zero steady-state growth.
        let mut sol_ws = PrimalSolution::default();
        solve_primal_proximal_into(&problem, na_cfg, &mut ws, &mut sol_ws).expect("ws 1");
        for (a, b) in sol_ws.qacc.iter().zip(na_sol.qacc.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "0-ULP qacc mismatch on workspace");
        }
        let cap_before = ws.retained_capacity_bytes();
        for _ in 0..10 {
            solve_primal_proximal_into(&problem, na_cfg, &mut ws, &mut sol_ws).expect("ws loop");
        }
        assert_eq!(ws.retained_capacity_bytes(), cap_before);
    }

    // Separating sliding contact (`qfrc_n = +2 > 0`, `qfrc_t = 10`) must give exact zero force
    // under non-associated primal Newton (whereas associated cone creates phantom normal force).
    let sep_qfrc = [2.0, 10.0, 0.0];
    let sep_contact = PrimalContact {
        dim: ContactDim::Slide3,
        encoding: ConeEncoding::Elliptic,
        friction: [0.8, 0.8, 0.005, 1.0e-4, 1.0e-4],
        normal_compliance: r0,
        impratio: 1.0,
        jacobian: jac,
        aref: [0.0; 6],
        adhesion: 0.0,
    };
    let sep_prob = PrimalProblem {
        nv: 3,
        mass_matrix: &mass,
        metric_addition: None,
        qfrc_smooth: &sep_qfrc,
        initial_qacc: None,
        equalities: &[],
        friction_loss: &[],
        contacts: &[sep_contact],
    };
    let assoc_sep = solve_primal_proximal(&sep_prob, PrimalSolverConfig::default()).expect("assoc sep");
    assert!(
        assoc_sep.contact_forces[0][0] > 1.0,
        "negative control: associated cone generates phantom force on separating sliding contact"
    );
    let na_sep = solve_primal_proximal(
        &sep_prob,
        PrimalSolverConfig {
            enable_non_associated_normal: true,
            tolerance: 1.0e-12,
            ..PrimalSolverConfig::default()
        },
    )
    .expect("na sep");
    assert!(na_sep.receipt.converged);
    assert_eq!(na_sep.contact_states[0], ConstraintState::Satisfied);
    assert!(na_sep.contact_forces[0][0].abs() <= 1.0e-12);
    assert!((na_sep.qacc[0] - 2.0).abs() <= 1.0e-11);
}
