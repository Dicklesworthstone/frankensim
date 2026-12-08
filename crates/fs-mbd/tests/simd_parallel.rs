//! Gauntlet G5 bitwise SIMD parity for `TreeSparseFactor::factor_into` and
//! thread-count BLAKE3 bit-identity (`1, 2, 4, 8` threads) for
//! `parallel_islands::dispatch_islands_parallel`
//! (bead `frankensim-mujoco-robotics-k6d9k.33`).
//!
//! NOTE: requires `#[path = "articulated/parallel_islands.rs"] pub mod parallel_islands;`
//! in `crates/fs-mbd/src/articulated.rs` (deferred per bead .33 orders to avoid
//! colliding with concurrent peers on `articulated.rs`).

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::DomainHasher;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Mat3, Se3, So3, Vec3};
use fs_mbd::articulated::islands::{ConstraintCoupling, IslandWorkspace, TreeDofRange};
use fs_mbd::articulated::parallel_islands::{
    MAX_ISLAND_THREADS, ParallelIslandConfig, ParallelIslandError, ParallelIslandScratch,
    dispatch_islands_parallel,
};
use fs_mbd::articulated::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into,
};
use fs_mbd::articulated::{
    ArticulatedModel, ArticulatedWorkspace, JointModel, Link, SpatialInertia,
};
use fs_mbd::robot_models::unitree_g1_29dof;
use fs_simd::wide4::{scalar_wide4_ops, wide4_ops};

fn diag_mat3(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
    }
}

fn with_cx<T>(seed: u64, f: impl FnOnce(&Cx<'_>, &CancelGate) -> T) -> T {
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let key = StreamKey {
        seed,
        kernel_id: 33,
        tile: 0,
        iteration: 0,
    };
    pool.scope(|arena| {
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx, &gate)
    })
}

fn hash_f64_pair(a: &[f64], b: &[f64]) -> [u8; 32] {
    let mut h = DomainHasher::new("org.frankensim.fs-mbd.parallel-islands.test.v1");
    h.update(&(a.len() as u64).to_le_bytes());
    for &v in a {
        h.update(&v.to_bits().to_le_bytes());
    }
    h.update(&(b.len() as u64).to_le_bytes());
    for &v in b {
        h.update(&v.to_bits().to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Build a forest with 8 independent 1-DoF root links (exercises the contiguous
/// diagonal-run 4-wide `batch_recip_f64` fast path) plus a 10-link serial chain
/// (exercises `eliminate_chain_pair` and `eliminate_row` 4-wide paths).
fn build_mixed_forest_model() -> Arc<ArticulatedModel> {
    let mut links = Vec::new();
    for i in 0..8 {
        let ax = match i % 3 {
            0 => Vec3::new(1.0, 0.0, 0.0),
            1 => Vec3::new(0.0, 1.0, 0.0),
            _ => Vec3::new(0.0, 0.0, 1.0),
        };
        let jm = JointModel::revolute(ax, None)
            .unwrap()
            .with_armature(0.01 * ((i + 1) as f64))
            .unwrap();
        let inertia = SpatialInertia::new(
            1.2 + 0.1 * (i as f64),
            Vec3::new(0.0, 0.0, -0.15),
            diag_mat3(0.05, 0.04, 0.03),
        )
        .unwrap();
        links.push(Link::new(
            format!("diag_root_{i}"),
            None,
            Se3::from_parts(So3::identity(), Vec3::new(i as f64, 0.0, 0.0)).unwrap(),
            jm,
            inertia,
        ));
    }
    let mut parent = None;
    for i in 0..10 {
        let ax = if i % 2 == 0 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let jm = JointModel::revolute(ax, None)
            .unwrap()
            .with_armature(0.02)
            .unwrap();
        let inertia = SpatialInertia::new(
            0.9,
            Vec3::new(0.0, 0.0, -0.12),
            diag_mat3(0.03, 0.03, 0.015),
        )
        .unwrap();
        let xform = if parent.is_none() {
            Se3::from_parts(So3::identity(), Vec3::new(10.0, 0.0, 0.0)).unwrap()
        } else {
            Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, -0.24)).unwrap()
        };
        let idx = links.len();
        links.push(Link::new(format!("chain_{i}"), parent, xform, jm, inertia));
        parent = Some(idx);
    }
    Arc::new(ArticulatedModel::new(links).expect("mixed forest model"))
}

#[test]
fn tree_sparse_factor_into_bit_identical_active_vs_scalar() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();

    let g1 = unitree_g1_29dof().expect("unitree_g1_29dof");
    let g1_model = g1.model();
    let mixed = build_mixed_forest_model();

    for (label, model) in [
        ("unitree_g1_29dof", g1_model),
        ("mixed_forest", mixed.as_ref()),
    ] {
        let nv = model.dof_count();
        let max_entries = nv * (nv + 1) / 2;
        let pattern = model
            .tree_sparsity(TreeBoundary::Prescribed, max_entries)
            .expect("sparsity");
        let mut ws = ArticulatedWorkspace::new(model);
        let mut mass = TreeSparseMatrix::new(&pattern);
        let mut qpos = model.neutral_qpos();
        // Perturb scalar DOFs deterministically away from zero.
        for (li, link) in model.links().iter().enumerate() {
            if link.joint().is_scalar()
                && let Some(qa) = model.qpos_adr(li)
            {
                qpos[qa] = 0.25 * (((li as f64) * 0.73).sin());
            }
        }
        crba_into(model, &qpos, &mut ws, &mut mass).expect("crba");

        let mut fac_act = TreeSparseFactor::new(&pattern);
        let mut fac_sca = TreeSparseFactor::new(&pattern);
        let mut fac_def = TreeSparseFactor::new(&pattern);
        fac_act
            .factor_into_with_ops(&mass, act)
            .expect("act factor");
        fac_sca
            .factor_into_with_ops(&mass, sca)
            .expect("sca factor");
        fac_def.factor_into(&mass).expect("def factor");

        let va = fac_act.ldlt_values().unwrap();
        let vs = fac_sca.ldlt_values().unwrap();
        let vd = fac_def.ldlt_values().unwrap();
        assert_eq!(va.len(), vs.len());
        for i in 0..va.len() {
            assert_eq!(
                va[i].to_bits(),
                vs[i].to_bits(),
                "{label}: L^T D L entry {i} mismatch"
            );
            assert_eq!(va[i].to_bits(), vd[i].to_bits());
        }

        let rhs: Vec<f64> = (0..nv)
            .map(|i| ((i as f64) * 1.17 + 0.3).cos() * 5.0)
            .collect();
        let (mut xa, mut xs, mut ha, mut hs) =
            (vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]);
        fac_act.solve_into(&rhs, &mut xa).unwrap();
        fac_sca.solve_into(&rhs, &mut xs).unwrap();
        fac_act.solve_half_into(&rhs, &mut ha).unwrap();
        fac_sca.solve_half_into(&rhs, &mut hs).unwrap();
        for i in 0..nv {
            assert_eq!(xa[i].to_bits(), xs[i].to_bits(), "{label}: solve[{i}]");
            assert_eq!(ha[i].to_bits(), hs[i].to_bits(), "{label}: solve_half[{i}]");
        }
    }

    // Concise timing receipt on Unitree G1 29-DoF.
    let nv = g1_model.dof_count();
    let pattern = g1_model
        .tree_sparsity(TreeBoundary::Prescribed, nv * (nv + 1) / 2)
        .unwrap();
    let mut ws = ArticulatedWorkspace::new(g1_model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    crba_into(g1_model, &g1_model.neutral_qpos(), &mut ws, &mut mass).unwrap();
    let mut fa = TreeSparseFactor::new(&pattern);
    let mut fs = TreeSparseFactor::new(&pattern);
    let t0 = Instant::now();
    for _ in 0..400 {
        fs.factor_into_with_ops(&mass, sca).unwrap();
    }
    let dt_s = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..400 {
        fa.factor_into_with_ops(&mass, act).unwrap();
    }
    let dt_a = t1.elapsed();
    assert_eq!(
        fa.ldlt_values()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        fs.ldlt_values()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    let _ = (dt_s, dt_a);
}

#[test]
fn parallel_islands_blake3_bit_identical_1_2_4_8_threads_and_single_island_alias() {
    // 16 independent contact islands (32 trees, 6 DOFs each = 192 DOFs, 2 free trees = 12 DOFs,
    // total 204 DOFs; 3 constraints of 3 rows per island = 144 efc rows).
    let n_islands = 16usize;
    let n_trees = n_islands * 2 + 2;
    let dofs_per_tree = 6usize;
    let total_dofs = n_trees * dofs_per_tree;
    let tree_dofs: Vec<TreeDofRange> = (0..n_trees)
        .map(|t| TreeDofRange::new(t * dofs_per_tree, dofs_per_tree))
        .collect();
    let mut couplings = Vec::with_capacity(n_islands * 2);
    let mut efc_cursor = 0usize;
    for k in 0..n_islands {
        let ta = (k * 2) as i32;
        let tb = (k * 2 + 1) as i32;
        couplings.push(ConstraintCoupling::contact(ta, tb, efc_cursor, 3));
        efc_cursor += 3;
        couplings.push(ConstraintCoupling::contact(tb, -1, efc_cursor, 6));
        efc_cursor += 6;
    }
    let total_efc = efc_cursor;

    let mut islands = IslandWorkspace::with_capacity(n_trees, total_dofs, total_efc);
    let summary = islands
        .discover(&tree_dofs, total_dofs, total_efc, &couplings)
        .expect("discover islands");
    assert_eq!(summary.nisland, n_islands);

    let qfrc_smooth: Vec<f64> = (0..total_dofs)
        .map(|i| ((i as f64) * 0.37 + 0.1).sin() * 12.0)
        .collect();
    let efc_aref: Vec<f64> = (0..total_efc)
        .map(|i| ((i as f64) * 0.53 - 0.2).cos() * 4.0)
        .collect();

    let sentinel = -999.25_f64;
    let mut scratch = ParallelIslandScratch::new();
    let mut baseline_hash: Option<[u8; 32]> = None;

    for &threads in &[1usize, 2, 4, 8] {
        assert!(threads <= MAX_ISLAND_THREADS);
        let mut dof_out = vec![sentinel; total_dofs];
        let mut efc_out = vec![sentinel; total_efc];
        let report = with_cx(4400 + threads as u64, |cx, _| {
            dispatch_islands_parallel(
                &islands,
                ParallelIslandConfig::with_threads(threads),
                &mut scratch,
                cx,
                &mut dof_out,
                &mut efc_out,
                |view, idof, iefc| -> Result<(), usize> {
                    // Deterministic island-local iterative relaxation (FMA off).
                    for (local, &g_row) in view.efc_rows.iter().enumerate() {
                        let a = efc_aref[g_row];
                        iefc[local] = if a < 0.0 { -0.75 * a } else { 0.0 };
                    }
                    let row_sum: f64 = iefc.iter().copied().fold(0.0, |acc, x| acc + x);
                    for (local, &g_dof) in view.dofs.iter().enumerate() {
                        let scale = 1.0 / (1.0 + 0.05 * (local as f64));
                        idof[local] = (qfrc_smooth[g_dof] + 0.1 * row_sum) * scale;
                    }
                    Ok(())
                },
            )
            .expect("island dispatch")
        });
        assert_eq!(report.island_count, n_islands);
        assert_eq!(report.threads_used, threads);
        assert_eq!(report.scattered_dofs, n_islands * 2 * dofs_per_tree);
        assert_eq!(report.scattered_efc, total_efc);

        // Unconstrained trailing 2 trees keep sentinel untouched.
        for &v in &dof_out[n_islands * 2 * dofs_per_tree..] {
            assert_eq!(v.to_bits(), sentinel.to_bits());
        }

        let digest = hash_f64_pair(&dof_out, &efc_out);
        if let Some(want) = baseline_hash {
            assert_eq!(digest, want, "BLAKE3 digest differed at threads={threads}");
        } else {
            baseline_hash = Some(digest);
        }
    }

    // Cancellation & deterministic lowest failing island index.
    let cancel_res = with_cx(55, |cx, gate| {
        gate.request();
        let mut d = vec![0.0; total_dofs];
        let mut e = vec![0.0; total_efc];
        dispatch_islands_parallel(
            &islands,
            ParallelIslandConfig::with_threads(4),
            &mut scratch,
            cx,
            &mut d,
            &mut e,
            |_, _, _| -> Result<(), usize> { Ok(()) },
        )
    });
    assert!(matches!(cancel_res, Err(ParallelIslandError::Cancelled)));

    for &threads in &[1usize, 4, 8] {
        let err = with_cx(56, |cx, _| {
            let mut d = vec![0.0; total_dofs];
            let mut e = vec![0.0; total_efc];
            dispatch_islands_parallel(
                &islands,
                ParallelIslandConfig::with_threads(threads),
                &mut scratch,
                cx,
                &mut d,
                &mut e,
                |view, _, _| {
                    if view.island == 3 || view.island == 11 {
                        Err(view.island)
                    } else {
                        Ok(())
                    }
                },
            )
        });
        assert_eq!(
            err,
            Err(ParallelIslandError::IslandFailed {
                island: 3,
                error: 3
            })
        );
    }

    // Single-island zero-copy alias fast path runs inline (`threads_used == 1`).
    let mut single_ws = IslandWorkspace::with_capacity(1, 6, 3);
    single_ws
        .discover(
            &[TreeDofRange::new(0, 6)],
            6,
            3,
            &[ConstraintCoupling::contact(0, -1, 0, 3)],
        )
        .unwrap();
    let mut d1 = vec![0.0; 6];
    let mut e1 = vec![0.0; 3];
    let r1 = with_cx(57, |cx, _| {
        dispatch_islands_parallel(
            &single_ws,
            ParallelIslandConfig::with_threads(8),
            &mut scratch,
            cx,
            &mut d1,
            &mut e1,
            |_, idof, iefc| -> Result<(), ()> {
                for (i, x) in idof.iter_mut().enumerate() {
                    *x = (i as f64) + 1.0;
                }
                for (i, x) in iefc.iter_mut().enumerate() {
                    *x = (i as f64) * 2.0;
                }
                Ok(())
            },
        )
        .unwrap()
    });
    assert_eq!(r1.threads_used, 1);
    assert_eq!(d1, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(e1, vec![0.0, 2.0, 4.0]);
}
