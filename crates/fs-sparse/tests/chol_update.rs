//! Gauntlet G0 tests for sparse reverse-order rank-1 Cholesky update/downdate
//! (`fs_sparse::chol_update`, bead `frankensim-mujoco-robotics-k6d9k.30`).

#![forbid(unsafe_code)]

use fs_sparse::Coo;
use fs_sparse::chol_update::{
    DEFAULT_MIN_DIAG, MAX_DOWNDATE, ReverseCholeskyPattern, SparseCholUpdateError,
    SparseIncrementalCholesky, SparseRefactorReason, SparseUpdateKind, SparseUpdateOutcome,
    chol_factor_sparse_reverse, should_fold_cones_sparse, should_refactor_sparse,
};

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

fn brute_reverse_symbolic(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut rows: Vec<Vec<usize>> = (0..n).map(|r| vec![r]).collect();
    for &(a, b) in edges {
        let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
        if let Err(pos) = rows[hi].binary_search(&lo) {
            rows[hi].insert(pos, lo);
        }
    }
    for r in (0..n).rev() {
        let offs: Vec<usize> = rows[r].iter().copied().filter(|&c| c < r).collect();
        for (i, &c) in offs.iter().enumerate() {
            for &target in &offs[..=i] {
                if let Err(pos) = rows[c].binary_search(&target) {
                    rows[c].insert(pos, target);
                }
            }
        }
    }
    rows
}

#[test]
fn symbolic_parent_merge_matches_brute_force_on_random_graphs() {
    let mut rng = SplitMix64(0x2026_1207_0030_0101);
    for _ in 0..40 {
        let n = 4 + ((rng.next_u64() as usize) % 16);
        let mut coo = Coo::new(n, n);
        let mut edges = Vec::new();
        for i in 0..n {
            coo.push(i, i, 10.0);
            for j in 0..i {
                if rng.uniform(0.0, 1.0) < 0.22 {
                    coo.push(i, j, -0.2);
                    coo.push(j, i, -0.2);
                    edges.push((i, j));
                }
            }
        }
        let csr = coo.assemble();
        let pat = ReverseCholeskyPattern::symbolic_from_csr(&csr).expect("valid square CSR");
        let expected = brute_reverse_symbolic(n, &edges);
        for (r, exp_row) in expected.iter().enumerate() {
            assert_eq!(pat.row_cols(r), exp_row.as_slice(), "mismatch at row {r}");
        }
        // Round-trip validation through from_parts verifies chordality check.
        let rt =
            ReverseCholeskyPattern::from_parts(n, pat.row_ptr().to_vec(), pat.col_idx().to_vec())
                .expect("symbolic pattern is chordal");
        assert_eq!(rt, pat);
    }
}

#[test]
fn random_100_sparse_updates_and_downdates_match_fresh_factor() {
    let mut rng = SplitMix64(0x2026_1207_0030_0102);
    let n = 18;
    let mut cliques: Vec<Vec<usize>> = Vec::new();
    for _ in 0..18 {
        let sz = 2 + ((rng.next_u64() as usize) % 3);
        let mut cl = Vec::with_capacity(sz);
        while cl.len() < sz {
            let idx = (rng.next_u64() as usize) % n;
            if let Err(pos) = cl.binary_search(&idx) {
                cl.insert(pos, idx);
            }
        }
        cliques.push(cl);
    }

    let mut coo = Coo::new(n, n);
    let mut base_dense = vec![0.0_f64; n * n];
    for i in 0..n {
        coo.push(i, i, 12.0);
        base_dense[i * n + i] = 12.0;
        if i + 1 < n {
            coo.push(i + 1, i, -0.5);
            coo.push(i, i + 1, -0.5);
            base_dense[(i + 1) * n + i] = -0.5;
            base_dense[i * n + (i + 1)] = -0.5;
        }
    }
    let base_csr = coo.assemble();
    let clique_slices: Vec<&[usize]> = cliques.iter().map(Vec::as_slice).collect();
    let pat = ReverseCholeskyPattern::symbolic_from_cliques(n, Some(&base_csr), &clique_slices)
        .expect("chordal pattern");

    let mut base_lower = vec![0.0_f64; pat.nnz()];
    pat.scatter_lower_csr(&base_csr, &mut base_lower)
        .expect("scatter base");
    let mut tracker = SparseIncrementalCholesky::from_pattern_and_lower(
        pat.clone(),
        base_lower.clone(),
        MAX_DOWNDATE,
        DEFAULT_MIN_DIAG,
    )
    .expect("SPD base");

    let mut active: Vec<(Vec<usize>, Vec<f64>)> = Vec::new();
    let mut total_downdates = 0_usize;
    let mut max_a_err = 0.0_f64;
    let mut max_l_err = 0.0_f64;
    let mut max_solve_err = 0.0_f64;
    let mut fresh_l = vec![0.0_f64; pat.nnz()];
    let mut exact_lower = vec![0.0_f64; pat.nnz()];

    for step in 0..120 {
        let do_down = !active.is_empty() && (step % 2 == 1 || active.len() > 10);
        if do_down {
            let idx = (rng.next_u64() as usize) % active.len();
            let (ind, val) = active.swap_remove(idx);
            total_downdates += 1;
            let base_ref = &base_lower;
            let active_ref = &active;
            let out = tracker
                .apply_rank1_with_rebuild(&ind, &val, SparseUpdateKind::Downdate, |p, h_buf| {
                    h_buf.copy_from_slice(base_ref);
                    for (ai, av) in active_ref {
                        p.add_outer_lower(h_buf, ai, av, 1.0)
                            .expect("active clique supported");
                    }
                })
                .expect("downdate remains SPD");
            if total_downdates == MAX_DOWNDATE {
                assert_eq!(
                    out,
                    SparseUpdateOutcome::Refactorized(SparseRefactorReason::DowndateCap),
                    "expected sparse automatic refactorization at downdate #{MAX_DOWNDATE}"
                );
                assert_eq!(tracker.downdate_count(), 0);
            }
        } else {
            let cl_idx = (rng.next_u64() as usize) % cliques.len();
            let ind = cliques[cl_idx].clone();
            let val: Vec<f64> = ind.iter().map(|_| rng.uniform(-0.7, 0.7)).collect();
            active.push((ind.clone(), val.clone()));
            let out = tracker
                .apply_rank1(&ind, &val, SparseUpdateKind::Update)
                .expect("update remains SPD");
            assert_eq!(
                out,
                SparseUpdateOutcome::Incremental {
                    applied: 1,
                    downdates: 0,
                }
            );
        }

        exact_lower.copy_from_slice(&base_lower);
        let mut exact_dense = base_dense.clone();
        for (ai, av) in &active {
            pat.add_outer_lower(&mut exact_lower, ai, av, 1.0)
                .expect("clique supported");
            for (&r, &vr) in ai.iter().zip(av.iter()) {
                for (&c, &vc) in ai.iter().zip(av.iter()) {
                    exact_dense[r * n + c] += vr * vc;
                }
            }
        }
        let rk = chol_factor_sparse_reverse(&pat, &exact_lower, DEFAULT_MIN_DIAG, &mut fresh_l)
            .expect("fresh factor");
        assert_eq!(rk, n);
        for (&lv, &fv) in tracker.l_values().iter().zip(fresh_l.iter()) {
            max_l_err = max_l_err.max((lv - fv).abs());
        }
        let rec = tracker.reconstruct_dense();
        for (&rv, &ev) in rec.iter().zip(exact_dense.iter()) {
            max_a_err = max_a_err.max((rv - ev).abs());
        }
        if step % 15 == 0 {
            let rhs: Vec<f64> = (0..n).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let mut sol = rhs.clone();
            tracker.solve(&mut sol).expect("sparse solve");
            for i in 0..n {
                let mut ax = 0.0_f64;
                for j in 0..n {
                    ax += exact_dense[i * n + j] * sol[j];
                }
                max_solve_err = max_solve_err.max((ax - rhs[i]).abs());
            }
        }
    }

    assert!(total_downdates >= MAX_DOWNDATE);
    assert!(tracker.refactor_count() >= 1);
    assert!(max_l_err <= 1.0e-12, "sparse L err={max_l_err:.3e}");
    assert!(max_a_err <= 1.0e-12, "sparse L^T*L err={max_a_err:.3e}");
    assert!(
        max_solve_err <= 1.0e-12,
        "sparse solve err={max_solve_err:.3e}"
    );
}

#[test]
fn sparse_flop_gate_cone_fold_gate_and_pattern_refusal() {
    // 100-DOF diagonal-plus-arrow/chain system to exercise the 10 * U_quad > L_flops gate cleanly.
    let n = 64;
    let mut coo = Coo::new(n, n);
    for i in 0..n {
        coo.push(i, i, 20.0);
        if i + 1 < n {
            coo.push(i + 1, i, -0.25);
            coo.push(i, i + 1, -0.25);
        }
    }
    let csr = coo.assemble();
    let mut tr = SparseIncrementalCholesky::from_csr(&csr).expect("tridiagonal SPD");
    let l_flops = tr.l_flops();
    let low_ind = [0_usize, 1];
    let low_val = [0.3_f64, -0.2];
    let u_low = tr.pattern().row_update_cost(&low_ind);
    assert!(!should_refactor_sparse(u_low, l_flops));
    let out_inc = tr
        .apply_batch(&[(&low_ind, &low_val, SparseUpdateKind::Update)])
        .expect("low-cost batch");
    assert_eq!(
        out_inc,
        SparseUpdateOutcome::Incremental {
            applied: 1,
            downdates: 0,
        }
    );

    // High row index traverses the entire reverse chain path_cost[63] ~ 2*64 = 127 => 10*127 > l_flops.
    let hi_ind = [n - 2, n - 1];
    let hi_val = [0.3_f64, 0.2];
    let u_hi = tr.pattern().row_update_cost(&hi_ind);
    assert!(should_refactor_sparse(u_hi, l_flops));
    let out_gate = tr
        .apply_batch(&[(&hi_ind, &hi_val, SparseUpdateKind::Update)])
        .expect("high-cost batch triggers flop gate");
    assert_eq!(
        out_gate,
        SparseUpdateOutcome::Refactorized(SparseRefactorReason::FlopGate {
            u_quad: u_hi,
            l_flops,
        })
    );

    // Cone-folding gate: cost_L + 10 * u_cone > l_flops + 2 * s_outer.
    assert!(!should_fold_cones_sparse(0, 10, 500, 20));
    assert!(should_fold_cones_sparse(100, 60, 500, 20));

    // Out-of-pattern clique is refused cleanly without silent fill-in drop.
    let bad = tr
        .apply_rank1(&[0, 5], &[0.1_f64, 0.2], SparseUpdateKind::Update)
        .unwrap_err();
    assert_eq!(bad, SparseCholUpdateError::PatternFillIn { row: 5, col: 0 });
}
