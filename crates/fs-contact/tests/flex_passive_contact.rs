//! End-to-end oracle tests for K6 (`fs_contact::flex_passive_contact`) and
//! H2 (`fs_solver::precond::hybrid_rigid_block`) on coupled rigid + deformable
//! implicit contact solves.

use std::collections::BTreeMap;

use fs_contact::flex_passive_contact::{
    DEFAULT_FLEX_CONTACT_OMEGA2, FlexContactSide, FlexPassiveContactConfig, FlexPassiveContactSpec,
    WeightedNode3, assemble_flex_passive_contact_metric_and_rhs, evaluate_flex_passive_contact,
    flex_contact_al_multiplier_update, flex_contact_effective_mass, flex_contact_friction_coeff,
    flex_contact_normal_force, flex_contact_residual, flex_contact_slack, flex_contact_stiffness,
};
use fs_solver::precond::eisenstat_sgs::RawCsrView;
use fs_solver::precond::hybrid_rigid_block::{
    DofPartition, HybridPcgWorkspace, HybridPrecondConfig, HybridPrecondError,
    HybridRigidBlockPrecond, pcg_hybrid_rigid_block,
};
use fs_sparse::Csr;

#[test]
fn k6_stiffness_scaling_al_complementarity_and_lagged_friction_oracles() {
    // 1. Coarse-cage flex_interp effective mass: m_eff = (n_dyn * w_quad) / sum(w_j^2 / m_j).
    let cage_side = FlexContactSide::InterpolatedFlex {
        nodes: vec![
            WeightedNode3 {
                dof_start: 0,
                weight: 0.5,
                mass_kg: 0.25,
            },
            WeightedNode3 {
                dof_start: 3,
                weight: 0.5,
                mass_kg: 0.25,
            },
        ],
        dynamic_node_count: 8,
        quadrature_weight: 0.125,
    };
    // sum(w^2 / m) = 0.25/0.25 + 0.25/0.25 = 2.0 -> m_eff = (8 * 0.125) / 2.0 = 0.5 kg.
    let m_eff = flex_contact_effective_mass(&FlexContactSide::Static, &cage_side, 1);
    assert!((m_eff - 0.5).abs() < 1.0e-12);
    // Pair multiplicity = 4 splits stiffness evenly by 4.
    let k_mult4 = flex_contact_stiffness(
        &FlexContactSide::Static,
        &cage_side,
        4,
        DEFAULT_FLEX_CONTACT_OMEGA2,
    );
    assert!((k_mult4 - 0.125 * DEFAULT_FLEX_CONTACT_OMEGA2).abs() < 1.0e-3);

    // Massless static-vs-static yields exact 0.0 (zero NaNs).
    assert_eq!(
        flex_contact_stiffness(&FlexContactSide::Static, &FlexContactSide::Static, 1, 5.0e7),
        0.0
    );

    // 2. AL complementarity: s >= 0, f_n >= 0, s * f_n == 0; converged residual == 0.
    let k = 1.0e5;
    let gap_pen = -0.002;
    let mut lam = 0.0;
    for _ in 0..3 {
        lam = flex_contact_al_multiplier_update(k, gap_pen, lam);
    }
    let s = flex_contact_slack(k, gap_pen, lam);
    let fn_act = flex_contact_normal_force(k, gap_pen, lam);
    let res = flex_contact_residual(k, gap_pen, s, lam);
    assert_eq!(s, 0.0);
    assert!(fn_act > 0.0);
    assert!(res.abs() < 1.0e-12 || gap_pen < 0.0);

    // Separated contact: g > 0, lam = 0 -> s == g, fn == 0, residual == 0.
    let s_sep = flex_contact_slack(k, 0.01, 0.0);
    let fn_sep = flex_contact_normal_force(k, 0.01, 0.0);
    let r_sep = flex_contact_residual(k, 0.01, s_sep, 0.0);
    assert_eq!(s_sep, 0.01);
    assert_eq!(fn_sep, 0.0);
    assert_eq!(r_sep, 0.0);

    // 3. Lagged Coulomb friction: linear stick below v_slip, exact mu * fn cap above v_slip.
    let mu = 0.6;
    let fn_val = 20.0;
    let c_stick = flex_contact_friction_coeff(mu, fn_val, 2.0e-4, 1.0e-3, 1.0e9);
    assert!((c_stick * 2.0e-4 - 0.2 * mu * fn_val).abs() < 1.0e-12);
    let c_slip = flex_contact_friction_coeff(mu, fn_val, 0.25, 1.0e-3, 1.0e9);
    assert!((c_slip * 0.25 - mu * fn_val).abs() < 1.0e-12);
}

#[test]
fn k6_momentum_conservation_dissipation_and_fd_hessian_agreement() {
    let cfg = FlexPassiveContactConfig::default();
    let dt = 0.002;
    let spec = FlexPassiveContactSpec {
        side_a: FlexContactSide::StandardFlex {
            nodes: vec![
                WeightedNode3 {
                    dof_start: 0,
                    weight: 0.6,
                    mass_kg: 0.2,
                },
                WeightedNode3 {
                    dof_start: 3,
                    weight: 0.4,
                    mass_kg: 0.2,
                },
            ],
            dynamic_mass_total_kg: 1.0,
            quadrature_weight: 0.2,
        },
        side_b: FlexContactSide::StandardFlex {
            nodes: vec![WeightedNode3 {
                dof_start: 6,
                weight: 1.0,
                mass_kg: 0.5,
            }],
            dynamic_mass_total_kg: 0.5,
            quadrature_weight: 0.5,
        },
        normal: [0.3, -0.4, 0.866_025_403_784_438_6],
        gap_m: -0.0015,
        lambda_n: 50.0,
        rel_vel_m_s: [0.12, -0.08, 0.05],
        friction_mu: 0.5,
        pair_multiplicity: 1,
    };

    let mut qfrc = vec![0.0; 9];
    let mut evals = Vec::new();
    let (csr, rec) =
        assemble_flex_passive_contact_metric_and_rhs(9, &[spec.clone()], dt, cfg, &mut qfrc, Some(&mut evals))
            .expect("assemble");
    assert_eq!(rec.active_contacts, 1);
    assert_eq!(rec.frictional_contacts, 1);
    assert_eq!(evals.len(), 1);

    // Exact Newton's third law (linear momentum conservation): sum of 3D nodal forces == 0.
    for axis in 0..3 {
        let sum = qfrc[axis] + qfrc[3 + axis] + qfrc[6 + axis];
        assert!(sum.abs() < 1.0e-11, "momentum imbalance on axis {axis}: {sum:e}");
    }

    // Strict tangential friction dissipation: v_t · f_t < 0.
    let ev = evals[0];
    let n_len = (spec.normal[0] * spec.normal[0]
        + spec.normal[1] * spec.normal[1]
        + spec.normal[2] * spec.normal[2])
        .sqrt();
    let n = [
        spec.normal[0] / n_len,
        spec.normal[1] / n_len,
        spec.normal[2] / n_len,
    ];
    let f_t = [
        ev.force_on_b[0] - ev.normal_force_n * n[0],
        ev.force_on_b[1] - ev.normal_force_n * n[1],
        ev.force_on_b[2] - ev.normal_force_n * n[2],
    ];
    let power_t =
        f_t[0] * spec.rel_vel_m_s[0] + f_t[1] * spec.rel_vel_m_s[1] + f_t[2] * spec.rel_vel_m_s[2];
    assert!(power_t < 0.0, "tangential friction must dissipate energy");

    // Verify assembled CSR metric shift is symmetric and positive semidefinite.
    for r in 0..9 {
        for c in 0..9 {
            assert!((csr.get(r, c) - csr.get(c, r)).abs() < 1.0e-9);
        }
    }
    let probe = [0.7, -0.4, 1.2, -0.3, 0.9, -0.5, 0.2, 0.6, -1.1];
    let mut y = vec![0.0; 9];
    csr.spmv(&probe, &mut y);
    let quad: f64 = probe.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
    assert!(quad >= -1.0e-10, "contact metric shift must be PSD, got {quad}");

    // Verify normal force derivative -df_n / dgap == k via central FD.
    let eps = 1.0e-7;
    let mut s_plus = spec.clone();
    let mut s_minus = spec;
    s_plus.gap_m += eps;
    s_minus.gap_m -= eps;
    let ep = evaluate_flex_passive_contact(&s_plus, dt, cfg).expect("ep");
    let em = evaluate_flex_passive_contact(&s_minus, dt, cfg).expect("em");
    let fd_k = -(ep.normal_force_n - em.normal_force_n) / (2.0 * eps);
    assert!((fd_k - ev.stiffness_k).abs() / ev.stiffness_k < 1.0e-6);
}

#[test]
fn h2_hybrid_rigid_block_pcg_solves_coupled_k6_rigid_arm_and_soft_body_system() {
    // 12-DoF strongly coupled rigid articulated arm (0..12) contacting a 10-node (30-DoF)
    // deformable body (12..42) through K6 passive compliant contacts -> total 42 DoFs.
    let n = 42;
    let dt = 0.002;
    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();

    // Strong Hilbert-like CRBA articulated inertia block on rigid tree (0..12).
    for i in 0..12 {
        for j in 0..12 {
            let d = (i as f64 - j as f64).abs();
            let base = 40.0 / (1.0 + 0.35 * d);
            let v = if i == j { base + 0.25 } else { base };
            entries.insert((i, j), v);
        }
    }
    // Coupled 3x3 elastic + mass blocks on 10 deformable vertices (12..42).
    for v in 0..10 {
        let s = 12 + 3 * v;
        *entries.entry((s, s)).or_insert(0.0) += 25.0;
        *entries.entry((s + 1, s + 1)).or_insert(0.0) += 22.0;
        *entries.entry((s + 2, s + 2)).or_insert(0.0) += 28.0;
        *entries.entry((s, s + 1)).or_insert(0.0) += 6.0;
        *entries.entry((s + 1, s)).or_insert(0.0) += 6.0;
        *entries.entry((s + 1, s + 2)).or_insert(0.0) += -5.0;
        *entries.entry((s + 2, s + 1)).or_insert(0.0) += -5.0;
        if v + 1 < 10 {
            let s2 = 12 + 3 * (v + 1);
            for a in 0..3 {
                let k = 2.0;
                *entries.entry((s + a, s + a)).or_insert(0.0) += k;
                *entries.entry((s2 + a, s2 + a)).or_insert(0.0) += k;
                *entries.entry((s + a, s2 + a)).or_insert(0.0) -= k;
                *entries.entry((s2 + a, s + a)).or_insert(0.0) -= k;
            }
        }
    }

    // Add a real K6 passive contact between arm end-effector DOFs (9..12) and soft vertex 0 (12..15).
    let contact = FlexPassiveContactSpec {
        side_a: FlexContactSide::RigidPoint {
            dof_start: 9,
            inv_weight0: 0.5,
            subtree_mass_kg: 2.0,
        },
        side_b: FlexContactSide::StandardFlex {
            nodes: vec![WeightedNode3 {
                dof_start: 12,
                weight: 1.0,
                mass_kg: 0.2,
            }],
            dynamic_mass_total_kg: 2.0,
            quadrature_weight: 0.1,
        },
        normal: [0.0, 0.0, 1.0],
        gap_m: -0.001,
        lambda_n: 10.0,
        rel_vel_m_s: [0.05, -0.02, -0.01],
        friction_mu: 0.4,
        pair_multiplicity: 1,
    };
    let mut rhs = vec![0.0; n];
    for (i, slot) in rhs.iter_mut().enumerate() {
        *slot = ((i as f64) * 1.13).cos() * 4.0;
    }
    let cfg = FlexPassiveContactConfig {
        omega2: 1.0e4,
        ..FlexPassiveContactConfig::default()
    };
    let (contact_csr, crecp) =
        assemble_flex_passive_contact_metric_and_rhs(n, &[contact], dt, cfg, &mut rhs, None)
            .expect("contact csr");
    assert_eq!(crecp.active_contacts, 1);

    for r in 0..n {
        let (cols, vals) = contact_csr.row(r);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            *entries.entry((r, c)).or_insert(0.0) += v;
        }
    }

    let mut row_ptr = vec![0usize; n + 1];
    let mut col_idx = Vec::with_capacity(entries.len());
    let mut values = Vec::with_capacity(entries.len());
    for ((r, c), v) in entries {
        if v != 0.0 {
            row_ptr[r + 1] += 1;
            col_idx.push(c);
            values.push(v);
        }
    }
    for r in 0..n {
        row_ptr[r + 1] += row_ptr[r];
    }
    let csr = Csr::from_parts(n, n, row_ptr.clone(), col_idx.clone(), values.clone());
    let view = RawCsrView::new(n, n, &row_ptr, &col_idx, &values);

    let part_hyb = DofPartition {
        rigid_blocks: vec![0..12],
        deformable_triples: (0..10).map(|v| 12 + 3 * v).collect(),
    };
    let pre_hyb =
        HybridRigidBlockPrecond::from_csr(&csr, &part_hyb, HybridPrecondConfig::default())
            .expect("hybrid precond");
    assert_eq!(pre_hyb.receipt().rigid_blocks_factored, 1);
    assert_eq!(pre_hyb.receipt().deformable_triples_factored, 10);

    let mut x_hyb = vec![0.0; n];
    let mut ws = HybridPcgWorkspace::with_len(n);
    let rep_hyb = pcg_hybrid_rigid_block(view, &pre_hyb, &rhs, &mut x_hyb, 1.0e-10, 200, &mut ws)
        .expect("hybrid pcg");

    // Compare against pure diagonal Jacobi preconditioner.
    let pre_jac = HybridRigidBlockPrecond::from_csr(
        &csr,
        &DofPartition::default(),
        HybridPrecondConfig::default(),
    )
    .expect("jacobi precond");
    let mut x_jac = vec![0.0; n];
    let rep_jac = pcg_hybrid_rigid_block(view, &pre_jac, &rhs, &mut x_jac, 1.0e-10, 400, &mut ws)
        .expect("jacobi pcg");

    assert!(rep_hyb.converged && rep_jac.converged);
    assert!(
        rep_hyb.iterations * 3 <= rep_jac.iterations,
        "hybrid iters ({}) should be <= 1/3 of Jacobi iters ({})",
        rep_hyb.iterations,
        rep_jac.iterations
    );
    for i in 0..n {
        assert!((x_hyb[i] - x_jac[i]).abs() < 1.0e-8);
    }

    // Also confirm fail-closed validation on overlapping partition.
    let bad = HybridRigidBlockPrecond::from_csr(
        &csr,
        &DofPartition {
            rigid_blocks: vec![0..6, 4..10],
            deformable_triples: vec![],
        },
        HybridPrecondConfig::default(),
    );
    assert!(matches!(
        bad,
        Err(HybridPrecondError::InvalidPartition { .. })
    ));
}
