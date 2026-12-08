//! Gauntlet G0/G4/G5 integration tests for [`ContactManifoldCache`], minimal-rotation
//! parallel transport, anisotropic mecanum/omni tangent-frame preservation,
//! MuJoCo-style cost-guarded [`WarmstartState`], and zero-iteration early exit.

#![forbid(unsafe_code)]

use fs_contact::frictional_multicontact::elliptic::{EllipticFriction, EllipticFrictionalContact};
use fs_contact::frictional_multicontact::warmstart::{
    WarmstartDisposition, WarmstartOptions, WarmstartState,
    solve_elliptic_frictional_contacts_warmstarted, solve_frictional_contact_islands_warmstarted,
    solve_frictional_contacts_warmstarted,
};
use fs_contact::frictional_multicontact::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactError, FrictionalContactWorkspace,
    IslandInertia, NormalVelocityLaw,
};
use fs_contact::manifold_cache::{
    ContactFrame, ContactManifoldCache, FrictionBound, ManifoldCacheConfig, ManifoldKey,
    ManifoldMatchKind, WitnessQuery, minimal_rotation_transport,
    parallel_transport_tangent_impulse,
};

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn sphere_chain_w(n: usize, mass: f64) -> Vec<f64> {
    let d = 3 * n;
    let inv_m = 1.0 / mass;
    let mut w = vec![0.0; d * d];
    for i in 0..n {
        for (axis, diag, adj) in [(0, 2.0, -1.0), (1, 7.0, 1.5), (2, 7.0, 1.5)] {
            let row = 3 * i + axis;
            w[row * d + row] = diag * inv_m;
            if i + 1 < n {
                w[row * d + row + 3] = adj * inv_m;
                w[(row + 3) * d + row] = adj * inv_m;
            }
        }
    }
    w
}

fn manufactured_chain_contacts(n: usize, mass: f64) -> (Vec<FrictionalContact>, Vec<f64>) {
    let w = sphere_chain_w(n, mass);
    let d = 3 * n;
    let mut p_ref = vec![0.0; d];
    let mut v_ref = vec![0.0; d];
    for i in 0..n {
        let pn = mass * 4.0 * ((i + 1) * (n - i)) as f64 / (n * n) as f64;
        p_ref[3 * i] = pn;
        match i % 3 {
            0 => {
                p_ref[3 * i + 1] = 0.1 * pn;
                p_ref[3 * i + 2] = -0.075 * pn;
            }
            1 => {
                p_ref[3 * i + 1] = -0.24 * pn;
                p_ref[3 * i + 2] = -0.18 * pn;
                v_ref[3 * i + 1] = 2.0;
                v_ref[3 * i + 2] = 1.5;
            }
            _ => {
                p_ref[3 * i + 1] = 0.18 * pn;
                p_ref[3 * i + 2] = -0.24 * pn;
                v_ref[3 * i + 1] = -1.5;
                v_ref[3 * i + 2] = 2.0;
            }
        }
    }
    let mut contacts = Vec::with_capacity(n);
    for i in 0..n {
        let mut free = [0.0; 3];
        for a in 0..3 {
            let row = &w[(3 * i + a) * d..(3 * i + a + 1) * d];
            let resp: f64 = row.iter().zip(&p_ref).map(|(r, p)| r * p).sum();
            free[a] = v_ref[3 * i + a] - resp;
        }
        contacts.push(FrictionalContact {
            id: 100 + i as u64,
            gap: 0.0,
            activation_tolerance: 0.0,
            relative_velocity: free,
            friction_coefficient: 0.3,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        });
    }
    (contacts, w)
}

fn single_body_gram(arms: &[[f64; 3]], mass: f64, inertia: [f64; 3]) -> Vec<f64> {
    let axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let n = arms.len();
    let d = 3 * n;
    let mut w = vec![0.0; d * d];
    let cross = |r: [f64; 3], u: [f64; 3]| {
        [
            r[1] * u[2] - r[2] * u[1],
            r[2] * u[0] - r[0] * u[2],
            r[0] * u[1] - r[1] * u[0],
        ]
    };
    for i in 0..n {
        for j in 0..n {
            for a in 0..3 {
                let ti = cross(arms[i], axes[a]);
                for b in 0..3 {
                    let tj = cross(arms[j], axes[b]);
                    w[(3 * i + a) * d + (3 * j + b)] = dot3(axes[a], axes[b]) / mass
                        + ti[0] * tj[0] / inertia[0]
                        + ti[1] * tj[1] / inertia[1]
                        + ti[2] * tj[2] / inertia[2];
                }
            }
        }
    }
    w
}

#[test]
fn g0_minimal_rotation_parallel_transport_full_range_and_antipodal() {
    let n0 = [0.0, 0.0, 1.0];
    let vt = [0.6, -0.8, 0.0];
    for angle_deg in [
        0.0_f64, 1.0e-6, 0.01, 15.0, 45.0, 90.0, 135.0, 179.9, 179.9999, 180.0,
    ] {
        let th = angle_deg.to_radians();
        let raw = [th.sin(), 0.0, th.cos()];
        let len = norm3(raw);
        let n1 = [raw[0] / len, raw[1] / len, raw[2] / len];

        let mapped_n = minimal_rotation_transport(n0, n1, n0);
        assert!(
            norm3(sub3(mapped_n, n1)) < 1.0e-12,
            "angle={angle_deg}: mapped_n={mapped_n:?} vs n1={n1:?}"
        );

        let mapped_t = minimal_rotation_transport(n0, n1, vt);
        assert!(
            (norm3(mapped_t) - 1.0).abs() < 1.0e-12,
            "angle={angle_deg}: norm drift {}",
            norm3(mapped_t)
        );
        assert!(
            dot3(mapped_t, n1).abs() < 1.0e-12,
            "angle={angle_deg}: orthogonality drift {}",
            dot3(mapped_t, n1)
        );
    }

    // Parallel tangent check: 90 deg tilt (z -> x) maps t=[1,0,0] to [0,0,-1] and preserves [0,1,0].
    let r_x = minimal_rotation_transport([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    assert!(norm3(sub3(r_x, [0.0, 0.0, -1.0])) < 1.0e-14);
    let r_y = minimal_rotation_transport([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    assert!(norm3(sub3(r_y, [0.0, 1.0, 0.0])) < 1.0e-14);
}

#[test]
fn g0_manifold_cache_keys_proximity_handoff_clamping_and_eviction() {
    let mut cache = ContactManifoldCache::new(ManifoldCacheConfig {
        proximity_tolerance_m: 0.02,
        ..ManifoldCacheConfig::default()
    })
    .unwrap();
    let frame0 =
        ContactFrame::from_normal_and_tangent_hint([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]).unwrap();
    let q0 = WitnessQuery {
        key: ManifoldKey::new(1, 2, 10),
        gap: 0.0,
        activation_tolerance: 1e-4,
        local_point_a: [0.0, 0.0, -0.08],
        local_point_b: [0.05, 0.0, 0.0],
        frame_world: frame0,
        friction: FrictionBound::Circular { mu: 0.5 },
    };

    // Initial insert is New; retry-pure commit_next does not mutate original cache.
    let (next1, c1) = cache.commit_next(&[q0], &[[10.0, 4.0, -3.0]]).unwrap();
    assert!(cache.is_empty());
    assert_eq!(c1.inserted_count, 1);
    assert_eq!(c1.retained_count, 1);
    assert_eq!(next1.get(q0.key).unwrap().age_steps, 1);
    cache = next1;

    // Exact stationary match.
    let r_stat = cache.query_seeds(&[q0]).unwrap();
    assert_eq!(r_stat.match_kinds[0], ManifoldMatchKind::ExactStationary);
    assert_eq!(r_stat.exact_match_count, 1);
    assert_eq!(r_stat.migrated_witness_count, 0);
    assert_eq!(r_stat.seeds[0], [10.0, 4.0, -3.0]);

    // Rolling witness: same key, normal rotated 30 deg + lower mu=0.25 forces disk clamp.
    let th = 30.0_f64.to_radians();
    let frame1 = ContactFrame::from_normal_and_tangent_hint(
        [th.sin(), 0.0, th.cos()],
        [th.cos(), 0.0, -th.sin()],
    )
    .unwrap();
    let q_roll = WitnessQuery {
        local_point_a: [0.004, 0.0, -0.0799],
        frame_world: frame1,
        friction: FrictionBound::Circular { mu: 0.25 },
        ..q0
    };
    let r_roll = cache.query_seeds(&[q_roll]).unwrap();
    assert_eq!(r_roll.match_kinds[0], ManifoldMatchKind::ExactMigrated);
    assert_eq!(r_roll.migrated_witness_count, 1);
    assert_eq!(r_roll.clamped_tangent_count, 1);
    let seed_mag = r_roll.seeds[0][1].hypot(r_roll.seeds[0][2]);
    assert!((seed_mag - 2.5).abs() < 1.0e-13);

    // Feature-tag transition (edge 10 -> plateau 11) within proximity tolerance.
    let q_edge = WitnessQuery {
        key: ManifoldKey::new(1, 2, 11),
        local_point_a: [0.005, 0.0, -0.079],
        local_point_b: [0.055, 0.0, 0.0],
        ..q0
    };
    let r_edge = cache.query_seeds(&[q_edge]).unwrap();
    assert_eq!(r_edge.match_kinds[0], ManifoldMatchKind::ProximityMigrated);
    assert_eq!(r_edge.migrated_witness_count, 1);
    assert_eq!(r_edge.seeds[0], [10.0, 4.0, -3.0]);
    let (next2, c2) = cache.commit_next(&[q_edge], &[[8.0, 2.0, 0.0]]).unwrap();
    assert_eq!(c2.migrated_witness_count, 1);
    assert_eq!(next2.get(q_edge.key).unwrap().age_steps, 2);
    assert!(next2.get(q0.key).is_none());

    // Separation evicts cleanly with zero sticky ghost impulse.
    let q_sep = WitnessQuery {
        gap: 0.01,
        ..q_edge
    };
    let r_sep = next2.query_seeds(&[q_sep]).unwrap();
    assert_eq!(r_sep.match_kinds[0], ManifoldMatchKind::Separated);
    assert_eq!(r_sep.seeds[0], [0.0, 0.0, 0.0]);
    assert_eq!(r_sep.evicted_count, 1);
    let (next3, c3) = next2.commit_next(&[q_sep], &[[0.0, 0.0, 0.0]]).unwrap();
    assert!(next3.is_empty());
    assert_eq!(c3.evicted_count, 1);
}

#[test]
fn g0_mecanum_and_omni_roller_tangent_frame_preservation_with_zero_axis_friction() {
    // Mecanum +45 deg roller drive axis with exact zero free-rolling lateral friction [0.8, 0.0].
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
    let t1_45 = [inv_s2, inv_s2, 0.0];
    let f_old = ContactFrame::from_normal_and_tangent_hint([0.0, 0.0, 1.0], t1_45).unwrap();
    assert!(norm3(sub3(f_old.tangent1, t1_45)) < 1.0e-14);

    // Slight ramp pitch while preserving caller's 45-deg wheel roller axis projection.
    let f_new = ContactFrame::from_normal_and_tangent_hint([0.05, 0.0, 1.0], t1_45).unwrap();
    assert!(dot3(f_new.tangent1, f_new.normal).abs() < 1.0e-14);
    assert!(dot3(f_new.tangent1, t1_45) > 0.99);

    let pt = parallel_transport_tangent_impulse(f_old, f_new, [3.0, 0.0]);
    let (clamped, _) = FrictionBound::Elliptic { mu: [0.8, 0.0] }.clamp_tangent(10.0, pt);
    // Exact-zero lateral axis strictly forced to 0.0 (no artificial lateral traction!).
    assert_eq!(clamped[1], 0.0);
    assert!((clamped[0] - 3.0).abs() < 1.0e-2);

    // End-to-end exact elliptic solve with mu = [0.8, 0.0] (omni 90-deg / mecanum free roller).
    let contact = EllipticFrictionalContact {
        id: 7,
        gap: 0.0,
        activation_tolerance: 0.0,
        relative_velocity: [-1.0, 0.2, 3.0],
        normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        friction: EllipticFriction {
            coefficients_mu: [0.8, 0.0],
            principal_axis: [1.0, 0.0],
        },
    };
    let w = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let out = solve_elliptic_frictional_contacts_warmstarted(
        &[contact],
        &w,
        FrictionalContactConfig::default(),
        &WarmstartState::new(),
        || false,
    )
    .unwrap();
    assert!((out.result.impulses[0][0] - 1.0).abs() < 1.0e-12);
    assert!((out.result.impulses[0][1] + 0.2).abs() < 1.0e-12);
    assert_eq!(out.result.impulses[0][2], 0.0);
    assert!((out.result.relative_velocities_after[0][2] - 3.0).abs() < 1.0e-12);
}

#[test]
fn g0_warmstart_32_contact_steady_stance_speedup_zero_iter_exit_and_poison_rejection() {
    let n = 32;
    let (contacts, w) = manufactured_chain_contacts(n, 1.0);
    let mut cfg = FrictionalContactConfig::for_contact_budget(n);
    cfg.newton.relative_tolerance = 0.0;
    cfg.newton.absolute_tolerance = 1.0e-11;
    let opts = WarmstartOptions::default();

    // 1) Cold start establishes exact baseline fixed point.
    let cold = solve_frictional_contacts_warmstarted(
        &contacts,
        &w,
        cfg,
        &WarmstartState::new(),
        opts,
        || false,
    )
    .unwrap();
    assert_eq!(
        cold.warmstart.disposition,
        WarmstartDisposition::NoWarmstart
    );
    assert!(cold.warmstart.newton_iterations >= 4);

    // 2) Undisturbed stance -> zero-iteration optimality exit skipping factorization!
    let undisturbed = solve_frictional_contacts_warmstarted(
        &contacts,
        &w,
        cfg,
        &cold.next_warmstart,
        opts,
        || false,
    )
    .unwrap();
    assert_eq!(
        undisturbed.warmstart.disposition,
        WarmstartDisposition::ZeroIterOptimal
    );
    assert_eq!(undisturbed.warmstart.newton_iterations, 0);
    assert!(undisturbed.warmstart.skipped_factorization);
    assert_eq!(undisturbed.result.nonlinear.as_ref().unwrap().iterations, 0);
    for ((c, a), b) in contacts
        .iter()
        .zip(&cold.result.impulses)
        .zip(&undisturbed.result.impulses)
    {
        let pn = a[0].max(0.0);
        let (pt, _) = FrictionBound::Circular {
            mu: c.friction_coefficient,
        }
        .clamp_tangent(pn, [a[1], a[2]]);
        let expected = [pn, pt[0], pt[1]];
        for k in 0..3 {
            assert_eq!(expected[k].to_bits(), b[k].to_bits());
            assert!((a[k] - b[k]).abs() <= 1.0e-12);
        }
    }
    let undisturbed2 = solve_frictional_contacts_warmstarted(
        &contacts,
        &w,
        cfg,
        &undisturbed.next_warmstart,
        opts,
        || false,
    )
    .unwrap();
    assert_eq!(
        undisturbed2.warmstart.disposition,
        WarmstartDisposition::ZeroIterOptimal
    );
    for (a, b) in undisturbed
        .result
        .impulses
        .iter()
        .zip(&undisturbed2.result.impulses)
    {
        for k in 0..3 {
            assert_eq!(a[k].to_bits(), b[k].to_bits());
        }
    }

    // 3) Gently perturbed 32-contact stance -> >= 2x fewer Newton iterations & identical fixed point.
    let mut pert = contacts.clone();
    for (i, c) in pert.iter_mut().enumerate() {
        c.relative_velocity[0] *= 1.005;
        c.relative_velocity[1] += 0.002 * ((i + 1) as f64).sin();
        c.relative_velocity[2] -= 0.0015 * ((i + 1) as f64).cos();
    }
    let pert_cold =
        solve_frictional_contacts_warmstarted(&pert, &w, cfg, &WarmstartState::new(), opts, || {
            false
        })
        .unwrap();
    let pert_warm =
        solve_frictional_contacts_warmstarted(&pert, &w, cfg, &cold.next_warmstart, opts, || false)
            .unwrap();
    assert_eq!(
        pert_warm.warmstart.disposition,
        WarmstartDisposition::Accepted
    );
    assert!(
        pert_warm.warmstart.warm_residual_norm < pert_warm.warmstart.cold_residual_norm,
        "warm residual must strictly beat cold zero"
    );
    assert!(
        pert_cold.warmstart.newton_iterations >= 2 * pert_warm.warmstart.newton_iterations.max(1),
        "expected >= 2x speedup: cold={}, warm={}",
        pert_cold.warmstart.newton_iterations,
        pert_warm.warmstart.newton_iterations
    );
    for (a, b) in pert_cold
        .result
        .impulses
        .iter()
        .zip(&pert_warm.result.impulses)
    {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() <= 1.0e-9 * (1.0 + a[k].abs()));
        }
    }

    // 4) Adversarial finite poisoned warmstart (1e5x huge impulse) -> RejectedWorseThanCold!
    let mut poisoned_huge = WarmstartState::new();
    for c in &contacts {
        poisoned_huge.insert(c.id, [1.0e5, 2.0e4, -2.0e4]);
    }
    let res_huge =
        solve_frictional_contacts_warmstarted(&contacts, &w, cfg, &poisoned_huge, opts, || false)
            .unwrap();
    assert_eq!(
        res_huge.warmstart.disposition,
        WarmstartDisposition::RejectedWorseThanCold
    );
    assert_eq!(
        res_huge.warmstart.newton_iterations,
        cold.warmstart.newton_iterations
    );
    for (a, b) in cold.result.impulses.iter().zip(&res_huge.result.impulses) {
        for k in 0..3 {
            assert_eq!(a[k].to_bits(), b[k].to_bits());
        }
    }

    // 5) Adversarial non-finite poisoned warmstart (NaN / Inf) -> RejectedNonFinite!
    let mut poisoned_nan = cold.next_warmstart.clone();
    poisoned_nan.insert(contacts[0].id, [f64::NAN, 0.0, f64::INFINITY]);
    let res_nan =
        solve_frictional_contacts_warmstarted(&contacts, &w, cfg, &poisoned_nan, opts, || false)
            .unwrap();
    assert_eq!(
        res_nan.warmstart.disposition,
        WarmstartDisposition::RejectedNonFinite
    );
    for (a, b) in cold.result.impulses.iter().zip(&res_nan.result.impulses) {
        for k in 0..3 {
            assert_eq!(a[k].to_bits(), b[k].to_bits());
        }
    }
}

#[test]
fn g0_warmstart_psd_islands_zero_iter_exit_and_retry_purity() {
    let arms = [
        [-0.08, -0.05, -0.2],
        [0.08, -0.05, -0.2],
        [0.08, 0.05, -0.2],
        [-0.08, 0.05, -0.2],
    ];
    let w_light = single_body_gram(&arms, 0.05, [0.002, 0.002, 0.003]);
    let w_heavy = single_body_gram(&arms, 50_000.0, [2_000.0, 2_000.0, 3_000.0]);
    let mut w_scene = vec![0.0; 24 * 24];
    for i in 0..12 {
        for j in 0..12 {
            w_scene[i * 24 + j] = w_light[i * 12 + j];
            w_scene[(12 + i) * 24 + (12 + j)] = w_heavy[i * 12 + j];
        }
    }
    let contacts: Vec<_> = (0..8)
        .map(|i| FrictionalContact {
            id: 1 + i as u64,
            gap: 0.0,
            activation_tolerance: 0.0,
            relative_velocity: [-1.0, 1.5, 0.0],
            friction_coefficient: 0.1,
            normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
        })
        .collect();
    let dof_diag = [
        0.05, 0.05, 0.05, 0.002, 0.002, 0.003, 50_000.0, 50_000.0, 50_000.0, 2_000.0, 2_000.0,
        3_000.0,
    ];
    let dl = [0usize, 1, 2, 3, 4, 5];
    let dh = [6usize, 7, 8, 9, 10, 11];
    let cdofs: [&[usize]; 8] = [&dl, &dl, &dl, &dl, &dh, &dh, &dh, &dh];
    let mut cfg = FrictionalContactConfig::for_contact_budget(4);
    cfg.newton.relative_tolerance = 0.0;
    cfg.newton.absolute_tolerance = 1.0e-11;
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(4).unwrap();
    let inertia = IslandInertia::FromDofDiagonal {
        dof_inertia_diagonal: &dof_diag,
        contact_dofs: &cdofs,
    };

    let first = solve_frictional_contact_islands_warmstarted(
        &contacts,
        None,
        &w_scene,
        cfg,
        inertia,
        &WarmstartState::new(),
        WarmstartOptions::default(),
        &mut ws,
        || false,
    )
    .unwrap();
    let saved_ws = first.next_warmstart.clone();

    let second = solve_frictional_contact_islands_warmstarted(
        &contacts,
        None,
        &w_scene,
        cfg,
        inertia,
        &saved_ws,
        WarmstartOptions::default(),
        &mut ws,
        || false,
    )
    .unwrap();
    let retry = solve_frictional_contact_islands_warmstarted(
        &contacts,
        None,
        &w_scene,
        cfg,
        inertia,
        &saved_ws,
        WarmstartOptions::default(),
        &mut ws,
        || false,
    )
    .unwrap();

    assert_eq!(saved_ws, first.next_warmstart);
    assert_eq!(second.island_warmstarts.len(), 2);
    for r in &second.island_warmstarts {
        assert_eq!(r.disposition, WarmstartDisposition::ZeroIterOptimal);
        assert!(r.skipped_factorization);
        assert_eq!(r.newton_iterations, 0);
    }
    assert_eq!(
        second.islands_result.impulses,
        retry.islands_result.impulses
    );
    assert_eq!(second.next_warmstart, retry.next_warmstart);

    // Cooperative cancellation check.
    let err = solve_frictional_contacts_warmstarted(
        &contacts[..4],
        &w_light,
        cfg,
        &saved_ws,
        WarmstartOptions::default(),
        || true,
    )
    .unwrap_err();
    assert!(matches!(err, FrictionalContactError::Cancelled));
}
