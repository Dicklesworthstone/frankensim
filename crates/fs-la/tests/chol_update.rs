//! Gauntlet G0 tests for dense forward rank-1 Cholesky update/downdate
//! (`fs_la::chol_update`, bead `frankensim-mujoco-robotics-k6d9k.30`).

#![forbid(unsafe_code)]

use fs_la::chol_update::{
    CholUpdateError, DEFAULT_MIN_DIAG_F64, FLOP_GATE_MULTIPLIER, IncrementalCholesky,
    IncrementalCholeskyF32, MAX_DOWNDATE_F32, MAX_DOWNDATE_F64, RefactorReason, UpdateKind,
    UpdateOutcome, chol_update_dense_f64, dense_cholesky_flops, dense_row_update_cost,
    first_nonzero_col_f64, should_fold_cones_dense, should_refactor_dense,
};
use fs_la::factor::cholesky;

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

fn make_spd_base(n: usize, diag_shift: f64, rng: &mut SplitMix64) -> Vec<f64> {
    let mut a = vec![0.0_f64; n * n];
    for i in 0..n {
        a[i * n + i] = diag_shift;
    }
    for _ in 0..n {
        let v: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        for i in 0..n {
            for j in 0..=i {
                let prod = v[i] * v[j];
                a[i * n + j] += prod;
                if i != j {
                    a[j * n + i] += prod;
                }
            }
        }
    }
    a
}

fn rebuild_from_active(base: &[f64], active: &[Vec<f64>], n: usize, dst: &mut [f64]) {
    dst.copy_from_slice(base);
    for v in active {
        for i in 0..n {
            for j in 0..=i {
                let prod = v[i] * v[j];
                dst[i * n + j] += prod;
                if i != j {
                    dst[j * n + i] += prod;
                }
            }
        }
    }
}

#[test]
fn random_100_updates_and_downdates_match_fresh_cholesky() {
    let mut rng = SplitMix64(0x2026_1207_0030_0001);
    let n = 12;
    let base = make_spd_base(n, 10.0, &mut rng);
    let mut tracker = IncrementalCholesky::from_dense(&base, n).expect("SPD base");
    let mut active: Vec<Vec<f64>> = Vec::new();
    let mut h_exact = vec![0.0_f64; n * n];

    let mut total_downdates = 0_usize;
    let mut max_l_err = 0.0_f64;
    let mut max_a_err = 0.0_f64;
    let mut max_solve_err = 0.0_f64;

    for step in 0..120 {
        let do_down = !active.is_empty() && (step % 2 == 1 || active.len() > 10);
        if do_down {
            let idx = (rng.next_u64() as usize) % active.len();
            let x = active.swap_remove(idx);
            total_downdates += 1;
            let base_ref = &base;
            let active_ref = &active;
            let outcome = tracker
                .apply_rank1_with_rebuild(&x, UpdateKind::Downdate, |h_buf| {
                    rebuild_from_active(base_ref, active_ref, n, h_buf);
                })
                .expect("downdate must remain SPD");
            if total_downdates == MAX_DOWNDATE_F64 {
                assert_eq!(
                    outcome,
                    UpdateOutcome::Refactorized(RefactorReason::DowndateCap),
                    "expected automatic refactorization at exact downdate #{MAX_DOWNDATE_F64}"
                );
                assert_eq!(tracker.downdate_count(), 0);
            }
        } else {
            let mut x: Vec<f64> = (0..n).map(|_| rng.uniform(-0.8, 0.8)).collect();
            if step % 5 == 0 {
                x[0] = 0.0;
                x[1] = 0.0;
            }
            active.push(x.clone());
            let outcome = tracker
                .apply_rank1(&x, UpdateKind::Update)
                .expect("update is always SPD");
            assert_eq!(
                outcome,
                UpdateOutcome::Incremental {
                    applied: 1,
                    downdates: 0,
                }
            );
        }

        rebuild_from_active(&base, &active, n, &mut h_exact);
        let fresh = cholesky(&h_exact, n).expect("fresh reference Cholesky");
        let l_inc = tracker.l_factor();
        for i in 0..n {
            for j in 0..n {
                let err = (l_inc[i * n + j] - fresh.l(i, j)).abs();
                max_l_err = max_l_err.max(err);
            }
        }
        let rec = tracker.reconstruct_dense();
        for k in 0..(n * n) {
            max_a_err = max_a_err.max((rec[k] - h_exact[k]).abs());
        }
        if step % 12 == 0 {
            let rhs: Vec<f64> = (0..n).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let mut sol = rhs.clone();
            tracker.solve(&mut sol).expect("solve succeeds");
            for i in 0..n {
                let mut ax = 0.0_f64;
                for j in 0..n {
                    ax += h_exact[i * n + j] * sol[j];
                }
                max_solve_err = max_solve_err.max((ax - rhs[i]).abs());
            }
        }
    }

    assert!(total_downdates >= MAX_DOWNDATE_F64);
    assert!(tracker.refactor_count() >= 1);
    assert!(
        max_l_err <= 1.0e-12,
        "dense rank-1 Cholesky L error exceeded 1e-12: {max_l_err:.3e}"
    );
    assert!(
        max_a_err <= 1.0e-12,
        "dense rank-1 Cholesky L*L^T error exceeded 1e-12: {max_a_err:.3e}"
    );
    assert!(
        max_solve_err <= 1.0e-12,
        "dense rank-1 Cholesky solve residual exceeded 1e-12: {max_solve_err:.3e}"
    );
}

#[test]
fn downdate_cap_triggers_at_32_for_f64_and_8_for_f32() {
    assert_eq!(MAX_DOWNDATE_F64, 32);
    assert_eq!(MAX_DOWNDATE_F32, 8);

    // f64: add 40 copies of v, then downdate 1 by 1; #1..=#31 incremental, #32 refactorizes!
    let n = 4;
    let v = [0.25_f64, -0.15, 0.2, 0.1];
    let mut base = vec![0.0_f64; n * n];
    for i in 0..n {
        base[i * n + i] = 2.0;
    }
    let mut tr64 = IncrementalCholesky::from_dense(&base, n).expect("SPD");
    for _ in 0..40 {
        tr64.apply_rank1(&v, UpdateKind::Update).expect("update");
    }
    for d in 1..=35 {
        let out = tr64
            .apply_rank1(&v, UpdateKind::Downdate)
            .expect("downdate");
        if d == 32 {
            assert_eq!(
                out,
                UpdateOutcome::Refactorized(RefactorReason::DowndateCap)
            );
            assert_eq!(tr64.downdate_count(), 0);
            assert_eq!(tr64.refactor_count(), 1);
        } else {
            assert_eq!(
                out,
                UpdateOutcome::Incremental {
                    applied: 1,
                    downdates: 1,
                }
            );
        }
    }
    assert_eq!(tr64.downdate_count(), 3);

    // f32: #1..=#7 incremental, #8 refactorizes!
    let vf = [0.2_f32, -0.1, 0.15, 0.05];
    let mut base_f = vec![0.0_f32; n * n];
    for i in 0..n {
        base_f[i * n + i] = 4.0_f32;
    }
    let mut tr32 = IncrementalCholeskyF32::from_dense(&base_f, n).expect("SPD f32");
    for _ in 0..12 {
        tr32.apply_rank1(&vf, UpdateKind::Update)
            .expect("update f32");
    }
    for d in 1..=10 {
        let out = tr32
            .apply_rank1(&vf, UpdateKind::Downdate)
            .expect("downdate f32");
        if d == 8 {
            assert_eq!(
                out,
                UpdateOutcome::Refactorized(RefactorReason::DowndateCap)
            );
            assert_eq!(tr32.downdate_count(), 0);
            assert_eq!(tr32.refactor_count(), 1);
        } else {
            assert_eq!(
                out,
                UpdateOutcome::Incremental {
                    applied: 1,
                    downdates: 1,
                }
            );
        }
    }
}

#[test]
fn flop_model_gate_switches_from_incremental_to_refactor() {
    assert_eq!(FLOP_GATE_MULTIPLIER, 10);
    let n = 60;
    let l_flops = dense_cholesky_flops(n);
    assert_eq!(l_flops, 60 * 61 * 121 / 6);

    let full_row_cost = dense_row_update_cost(n, Some(0));
    assert_eq!(full_row_cost, 60 * 61 / 2);
    assert!(!should_refactor_dense(full_row_cost, l_flops));
    assert!(should_refactor_dense(5 * full_row_cost, l_flops));
    assert!(should_fold_cones_dense(5 * full_row_cost, l_flops));
    assert_eq!(dense_row_update_cost(n, None), 0);
    assert_eq!(first_nonzero_col_f64(&[0.0_f64, 0.0, 3.0]), Some(2));

    let mut base = vec![0.0_f64; n * n];
    for i in 0..n {
        base[i * n + i] = 20.0;
    }
    let mut tracker = IncrementalCholesky::from_dense(&base, n).expect("SPD");
    let mut x = vec![0.1_f64; n];
    x[0] = 0.2;
    let out_small = tracker
        .apply_batch(&[(&x, UpdateKind::Update)])
        .expect("small batch");
    assert_eq!(
        out_small,
        UpdateOutcome::Incremental {
            applied: 1,
            downdates: 0,
        }
    );

    let batch_big = [
        (x.as_slice(), UpdateKind::Update),
        (x.as_slice(), UpdateKind::Update),
        (x.as_slice(), UpdateKind::Update),
        (x.as_slice(), UpdateKind::Update),
        (x.as_slice(), UpdateKind::Update),
    ];
    let out_big = tracker.apply_batch(&batch_big).expect("big batch");
    assert_eq!(
        out_big,
        UpdateOutcome::Refactorized(RefactorReason::FlopGate {
            u_quad: 5 * full_row_cost,
            l_flops,
        })
    );
}

#[test]
fn non_positive_downdate_reports_rank_loss_and_refuses_invalid_inputs() {
    let mut l = [2.0_f64, 0.0, 0.0, 2.0];
    let mut x = [3.0_f64, 0.0];
    let rank = chol_update_dense_f64(
        &mut l,
        &mut x,
        2,
        UpdateKind::Downdate,
        DEFAULT_MIN_DIAG_F64,
    )
    .expect("low-level update returns reduced rank");
    assert_eq!(rank, 1);

    let base = [4.0_f64, 0.0, 0.0, 4.0];
    let mut tr = IncrementalCholesky::from_dense(&base, 2).expect("SPD");
    let err = tr
        .apply_rank1(&[3.0_f64, 0.0], UpdateKind::Downdate)
        .unwrap_err();
    assert_eq!(err, CholUpdateError::NotSpd { index: 0 });

    assert_eq!(
        IncrementalCholesky::from_dense(&[1.0_f64, 0.0], 2).unwrap_err(),
        CholUpdateError::InvalidMatrixLength {
            expected: 4,
            actual: 2,
        }
    );
    assert_eq!(
        IncrementalCholesky::from_dense(&[f64::NAN], 1).unwrap_err(),
        CholUpdateError::NonFiniteInput
    );
}
