//! Deterministic parallel SpMV (`CsrOp`, `CompactCsrOp`, `SellOp`) and
//! Krylov inner-product parity tests (`frankensim-rc-1109-root-3gc12.15.2`).

use fs_exec::ExecMode;
use fs_solver::op::{
    CompactCsrOp, SellOp, SolverExecPlan, dot as parallel_dot, dot_with_plan,
    norm2 as parallel_norm2, norm2_with_plan, solver_exec_mode, solver_exec_plan, solver_workers,
    with_solver_exec, with_solver_workers,
};
use fs_solver::{
    CgState, CheckedCgConfig, CsrOp, FgmresState, GmresState, LinearOp, MinresState, SolveReport,
    checked_cg,
};
use fs_sparse::precond::{IdentityPrecond, Precond};
use fs_sparse::{Coo, Csr};

fn laplacian_2d_spd(m: usize) -> Csr {
    let n = m * m;
    let mut coo = Coo::new(n, n);
    for i in 0..m {
        for j in 0..m {
            let row = i * m + j;
            coo.push(row, row, 4.25);
            if i > 0 {
                coo.push(row, (i - 1) * m + j, -1.0);
            }
            if i + 1 < m {
                coo.push(row, (i + 1) * m + j, -1.0);
            }
            if j > 0 {
                coo.push(row, i * m + (j - 1), -1.0);
            }
            if j + 1 < m {
                coo.push(row, i * m + (j + 1), -1.0);
            }
        }
    }
    coo.assemble()
}

fn nonsymmetric_convection_diffusion(m: usize) -> Csr {
    let n = m * m;
    let mut coo = Coo::new(n, n);
    for i in 0..m {
        for j in 0..m {
            let row = i * m + j;
            coo.push(row, row, 5.0);
            if i > 0 {
                coo.push(row, (i - 1) * m + j, -1.35);
            }
            if i + 1 < m {
                coo.push(row, (i + 1) * m + j, -0.65);
            }
            if j > 0 {
                coo.push(row, i * m + (j - 1), -1.2);
            }
            if j + 1 < m {
                coo.push(row, i * m + (j + 1), -0.8);
            }
        }
    }
    coo.assemble()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

struct JacobiDiag(Vec<f64>);

impl JacobiDiag {
    fn from_csr(a: &Csr) -> Self {
        let inv = (0..a.nrows()).map(|r| 1.0 / a.get(r, r)).collect();
        Self(inv)
    }
}

impl Precond for JacobiDiag {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for ((zi, &ri), &di) in z.iter_mut().zip(r).zip(&self.0) {
            *zi = ri * di;
        }
    }
}

fn check_spd_op<A: LinearOp>(
    name: &str,
    op: &A,
    pre: &JacobiDiag,
    rhs: &[f64],
    workers: usize,
    y_ref: &[f64],
    abs_ref: &[f64],
    longest_ref: usize,
    cg_ref_x: &[f64],
    cg_ref_rep: &SolveReport,
    checked_ref_x: &[f64],
    minres_ref_x: &[f64],
    minres_ref_rep: &SolveReport,
) {
    let n = rhs.len();
    let mut y = vec![0.0; n];
    op.apply(rhs, &mut y);
    assert_eq!(
        bits(&y),
        bits(y_ref),
        "{name} apply diverged at workers={workers}"
    );
    let mut abs_out = vec![0.0; n];
    assert_eq!(op.apply_abs(rhs, &mut abs_out), Some(longest_ref));
    assert_eq!(bits(&abs_out), bits(abs_ref));

    let mut cg = CgState::new(op, pre, rhs);
    let rep = cg.run(op, pre, 1e-12, 400);
    assert_eq!(rep.iters, cg_ref_rep.iters, "{name} CG iters w={workers}");
    assert_eq!(bits(&cg.x), bits(cg_ref_x), "{name} CG x w={workers}");
    assert_eq!(
        bits(&rep.history),
        bits(&cg_ref_rep.history),
        "{name} CG history w={workers}"
    );

    let checked = checked_cg(
        op,
        pre,
        rhs,
        CheckedCgConfig {
            tolerance: 1e-12,
            max_iterations: 400,
            max_corrections: 2,
        },
        |_| Ok::<(), ()>(()),
    )
    .expect("checked_cg parallel");
    assert_eq!(bits(&checked.x), bits(checked_ref_x));

    let mut minres = MinresState::new(op, rhs);
    let mrep = minres.run(op, 1e-10, 400);
    assert_eq!(bits(&minres.x), bits(minres_ref_x));
    assert_eq!(bits(&mrep.history), bits(&minres_ref_rep.history));
}

fn check_general_op<A: LinearOp>(
    name: &str,
    op: &A,
    rhs: &[f64],
    workers: usize,
    gmres_ref_x: &[f64],
    gmres_ref_rep: &SolveReport,
    gmres_t_ref_x: &[f64],
    gmres_t_ref_rep: &SolveReport,
    fgmres_ref_x: &[f64],
    fgmres_ref_rep: &SolveReport,
) {
    let mut g = GmresState::new(rhs, 30);
    let grep = g.run(op, rhs, 1e-11, 300, false);
    assert_eq!(bits(&g.x), bits(gmres_ref_x), "{name} GMRES w={workers}");
    assert_eq!(bits(&grep.history), bits(&gmres_ref_rep.history));

    let mut gt = GmresState::new(rhs, 30);
    let gtrep = gt.run(op, rhs, 1e-11, 300, true);
    assert_eq!(
        bits(&gt.x),
        bits(gmres_t_ref_x),
        "{name} GMRES^T w={workers}"
    );
    assert_eq!(bits(&gtrep.history), bits(&gmres_t_ref_rep.history));

    let mut fg = FgmresState::new(rhs, 30);
    let fgrep = fg.run(op, &IdentityPrecond, rhs, 1e-11, 300);
    assert_eq!(bits(&fg.x), bits(fgmres_ref_x), "{name} FGMRES w={workers}");
    assert_eq!(bits(&fgrep.history), bits(&fgmres_ref_rep.history));
}

#[test]
fn deterministic_dot_and_norm2_are_bitwise_across_worker_counts_and_edge_cases() {
    for n in [0usize, 1, 63, 64, 65, 257, 1025, 20_003] {
        let a: Vec<f64> = (0..n)
            .map(|i| (((i * 37) % 97) as f64 - 48.0) / 19.0)
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|i| (((i * 53 + 11) % 89) as f64 - 44.0) / 23.0)
            .collect();

        let ref_dot = fs_solver::dot(&a, &b).to_bits();
        let ref_norm = fs_solver::norm2(&a).to_bits();

        for workers in [1usize, 2, 4, 8] {
            let plan = SolverExecPlan::deterministic(workers).with_thresholds(1, 1);
            assert_eq!(
                dot_with_plan(&a, &b, plan).to_bits(),
                ref_dot,
                "dot mismatch at n={n}, workers={workers}"
            );
            assert_eq!(
                norm2_with_plan(&a, plan).to_bits(),
                ref_norm,
                "norm2 mismatch at n={n}, workers={workers}"
            );
        }

        // Fast mode agrees closely and records ExecMode::Fast on the plan.
        if n > 0 {
            let fast_plan = SolverExecPlan::fast(4).with_thresholds(1, 1);
            assert_eq!(fast_plan.mode, ExecMode::Fast);
            let fast_dot = dot_with_plan(&a, &b, fast_plan);
            let fast_norm = norm2_with_plan(&a, fast_plan);
            let ref_dot_f = f64::from_bits(ref_dot);
            let ref_norm_f = f64::from_bits(ref_norm);
            assert!((fast_dot - ref_dot_f).abs() <= 1e-10 * ref_dot_f.abs().max(1.0));
            assert!((fast_norm - ref_norm_f).abs() <= 1e-11 * ref_norm_f.abs().max(1.0));
        }
    }

    // Extreme scales, subnormals, infinities, and NaN propagation under parallel plans.
    let plan4 = SolverExecPlan::deterministic(4).with_thresholds(1, 1);
    for amplitude in [1e-300, 1e-200, 1.0, 1e200, 1e300] {
        let mut v = vec![0.0; 257];
        v[13] = 3.0 * amplitude;
        v[241] = -4.0 * amplitude;
        assert_eq!(
            norm2_with_plan(&v, plan4).to_bits(),
            fs_solver::norm2(&v).to_bits()
        );
    }
    let mut with_nan = vec![1.0; 257];
    with_nan[199] = f64::NAN;
    assert!(norm2_with_plan(&with_nan, plan4).is_nan());
    assert!(norm2_with_plan(&with_nan, SolverExecPlan::fast(4).with_thresholds(1, 1)).is_nan());

    let mut with_inf = vec![1.0; 257];
    with_inf[128] = f64::INFINITY;
    assert_eq!(norm2_with_plan(&with_inf, plan4), f64::INFINITY);

    // Scoped worker policy restores cleanly even after panic.
    assert_eq!(solver_workers(), 1);
    assert_eq!(solver_exec_mode(), ExecMode::Deterministic);
    let panicked = std::panic::catch_unwind(|| {
        with_solver_exec(SolverExecPlan::fast(4), || {
            assert_eq!(solver_workers(), 4);
            assert_eq!(solver_exec_mode(), ExecMode::Fast);
            panic!("intentional unwind test");
        });
    });
    assert!(panicked.is_err());
    assert_eq!(solver_exec_plan(), SolverExecPlan::serial());
}

#[test]
fn csr_compact_and_sell_ops_agree_bitwise_across_workers_and_krylov_solvers() {
    let spd = laplacian_2d_spd(24);
    let n = spd.nrows();
    let rhs: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.13).sin() + 0.5 * (i as f64 * 0.07).cos())
        .collect();
    let pre = JacobiDiag::from_csr(&spd);

    let csr_op = CsrOp::symmetric(spd.clone());
    let compact_op = CompactCsrOp::symmetric(&spd).numa_localized(4);
    let sell_op = SellOp::symmetric_default(&spd).expect("SELL geometry valid");

    let mut y_ref = vec![0.0; n];
    csr_op.apply(&rhs, &mut y_ref);
    let mut abs_ref = vec![0.0; n];
    let longest_ref = csr_op.apply_abs(&rhs, &mut abs_ref).expect("apply_abs");

    let mut cg_ref = CgState::new(&csr_op, &pre, &rhs);
    let cg_rep_ref = cg_ref.run(&csr_op, &pre, 1e-12, 400);
    assert!(cg_rep_ref.converged);

    let checked_ref = checked_cg(
        &csr_op,
        &pre,
        &rhs,
        CheckedCgConfig {
            tolerance: 1e-12,
            max_iterations: 400,
            max_corrections: 2,
        },
        |_| Ok::<(), ()>(()),
    )
    .expect("checked_cg ref");
    assert!(checked_ref.report.converged_euclidean());

    let mut minres_ref = MinresState::new(&csr_op, &rhs);
    let minres_rep_ref = minres_ref.run(&csr_op, 1e-10, 400);
    assert!(minres_rep_ref.converged);

    for workers in [1usize, 2, 4, 8] {
        let plan = SolverExecPlan::deterministic(workers).with_thresholds(1, 1);
        with_solver_exec(plan, || {
            check_spd_op(
                "csr",
                &csr_op,
                &pre,
                &rhs,
                workers,
                &y_ref,
                &abs_ref,
                longest_ref,
                &cg_ref.x,
                &cg_rep_ref,
                &checked_ref.x,
                &minres_ref.x,
                &minres_rep_ref,
            );
            check_spd_op(
                "compact",
                &compact_op,
                &pre,
                &rhs,
                workers,
                &y_ref,
                &abs_ref,
                longest_ref,
                &cg_ref.x,
                &cg_rep_ref,
                &checked_ref.x,
                &minres_ref.x,
                &minres_rep_ref,
            );
            check_spd_op(
                "sell",
                &sell_op,
                &pre,
                &rhs,
                workers,
                &y_ref,
                &abs_ref,
                longest_ref,
                &cg_ref.x,
                &cg_rep_ref,
                &checked_ref.x,
                &minres_ref.x,
                &minres_rep_ref,
            );
        });
    }

    // Nonsymmetric GMRES + transposed GMRES + FGMRES across all three formats & workers.
    let gen_mat = nonsymmetric_convection_diffusion(20);
    let gn = gen_mat.nrows();
    let grhs: Vec<f64> = (0..gn).map(|i| (i as f64 * 0.19).cos()).collect();
    let csr_gen = CsrOp::general(gen_mat.clone());
    let compact_gen = CompactCsrOp::general(&gen_mat);
    let sell_gen = SellOp::general_default(&gen_mat).expect("general SELL valid");

    let mut gmres_ref = GmresState::new(&grhs, 30);
    let gmres_rep_ref = gmres_ref.run(&csr_gen, &grhs, 1e-11, 300, false);
    assert!(gmres_rep_ref.converged_euclidean());

    let mut gmres_t_ref = GmresState::new(&grhs, 30);
    let gmres_t_rep_ref = gmres_t_ref.run(&csr_gen, &grhs, 1e-11, 300, true);
    assert!(gmres_t_rep_ref.converged_euclidean());

    let mut fgmres_ref = FgmresState::new(&grhs, 30);
    let fgmres_rep_ref = fgmres_ref.run(&csr_gen, &IdentityPrecond, &grhs, 1e-11, 300);
    assert!(fgmres_rep_ref.converged_euclidean());

    for workers in [1usize, 2, 4, 8] {
        let plan = SolverExecPlan::deterministic(workers).with_thresholds(1, 1);
        with_solver_exec(plan, || {
            check_general_op(
                "csr",
                &csr_gen,
                &grhs,
                workers,
                &gmres_ref.x,
                &gmres_rep_ref,
                &gmres_t_ref.x,
                &gmres_t_rep_ref,
                &fgmres_ref.x,
                &fgmres_rep_ref,
            );
            check_general_op(
                "compact",
                &compact_gen,
                &grhs,
                workers,
                &gmres_ref.x,
                &gmres_rep_ref,
                &gmres_t_ref.x,
                &gmres_t_rep_ref,
                &fgmres_ref.x,
                &fgmres_rep_ref,
            );
            check_general_op(
                "sell",
                &sell_gen,
                &grhs,
                workers,
                &gmres_ref.x,
                &gmres_rep_ref,
                &gmres_t_ref.x,
                &gmres_t_rep_ref,
                &fgmres_ref.x,
                &fgmres_rep_ref,
            );
        });
    }

    // Convenience helper sets deterministic workers cleanly.
    let res = with_solver_workers(4, || {
        assert_eq!(solver_workers(), 4);
        assert_eq!(solver_exec_mode(), ExecMode::Deterministic);
        parallel_dot(&rhs, &rhs) + parallel_norm2(&rhs)
    });
    assert!(res.is_finite());
}
