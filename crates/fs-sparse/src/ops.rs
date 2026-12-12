//! Pattern algebra on canonical CSR: transpose, symmetrization, and
//! Gustavson SpGEMM (the kernel AMG's Galerkin triple product R·A·P is built
//! from later). All deterministic by construction: iteration order is a pure
//! function of the (canonical) structure.

use crate::Csr;

/// Aᵀ via counting sort — O(nnz + nrows + ncols), values preserved bitwise,
/// output canonical (within a column of A, rows are visited ascending, which
/// becomes ascending columns of Aᵀ).
#[must_use]
pub fn transpose(a: &Csr) -> Csr {
    let (nr, nc) = (a.nrows(), a.ncols());
    let mut counts = vec![0usize; nc + 1];
    for r in 0..nr {
        for &c in a.row(r).0 {
            counts[c + 1] += 1;
        }
    }
    for c in 0..nc {
        counts[c + 1] += counts[c];
    }
    let row_ptr = counts.clone();
    let nnz = a.nnz();
    let mut col_idx = vec![0usize; nnz];
    let mut vals = vec![0.0f64; nnz];
    let mut cursor = counts;
    for r in 0..nr {
        let (cols, values) = a.row(r);
        for (&c, &v) in cols.iter().zip(values) {
            col_idx[cursor[c]] = r;
            vals[cursor[c]] = v;
            cursor[c] += 1;
        }
    }
    Csr::from_parts(nc, nr, row_ptr, col_idx, vals)
}

/// S = (A + Aᵀ)/2 on the pattern UNION. Requires square A. The per-entry
/// value is `0.5 * (a + at)`: IEEE addition is commutative, so
/// S[i][j] and S[j][i] compute bit-identical values — symmetry holds
/// BITWISE (tested), which downstream symmetric-solver checks rely on.
#[must_use]
pub fn symmetrize(a: &Csr) -> Csr {
    assert_eq!(a.nrows(), a.ncols(), "symmetrize requires a square matrix");
    let at = transpose(a);
    let n = a.nrows();
    let mut row_ptr = vec![0usize; n + 1];
    let mut col_idx = Vec::new();
    let mut vals = Vec::new();
    for r in 0..n {
        let (ca, va) = a.row(r);
        let (cb, vb) = at.row(r);
        // Two-pointer merge over sorted column lists; a missing side
        // contributes exactly 0.0. `midpoint` is commutative in IEEE
        // arithmetic, so the bitwise-symmetry argument is preserved.
        let (mut i, mut j) = (0usize, 0usize);
        while i < ca.len() || j < cb.len() {
            let next_a = ca.get(i).copied().unwrap_or(usize::MAX);
            let next_b = cb.get(j).copied().unwrap_or(usize::MAX);
            let c = next_a.min(next_b);
            let mut x = 0.0f64;
            let mut y = 0.0f64;
            if next_a == c {
                x = va[i];
                i += 1;
            }
            if next_b == c {
                y = vb[j];
                j += 1;
            }
            col_idx.push(c);
            vals.push(f64::midpoint(x, y));
        }
        row_ptr[r + 1] = col_idx.len();
    }
    Csr::from_parts(n, n, row_ptr, col_idx, vals)
}

/// C = A·B, Gustavson's algorithm with a dense sparse-accumulator (SPA) per
/// row. Deterministic: contributions to C[i][j] accumulate in ascending-k
/// order (A's column order), and the output pattern is sorted ascending.
/// Complexity O(Σᵢ Σ_{k∈row i} nnz(B row k)) — the right shape for the AMG
/// triple product.
#[must_use]
pub fn spgemm(a: &Csr, b: &Csr) -> Csr {
    assert_eq!(
        a.ncols(),
        b.nrows(),
        "spgemm dimension mismatch: {}x{} times {}x{}",
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols()
    );
    crate::fma::spgemm_dispatch(a, b)
}

/// C = A·B with a SPARSE accumulator (bead wsbf item 6): a per-row
/// BTreeMap replaces the dense O(ncols) SPA scratch — the win for VERY
/// WIDE B (a 10⁶-column product allocates nothing proportional to
/// ncols). DETERMINISM: per (row, col) the mul_add chain accumulates
/// in exactly the dense SPA's traversal order, and BTreeMap iteration
/// is ascending-column — bitwise equality with [`spgemm`] is GATED.
/// (BTree, not hash: deterministic order needs no post-sort and no
/// seeded hasher — the "hash-SPA" of the bead, honestly named.)
#[must_use]
pub fn spgemm_sparse_spa(a: &Csr, b: &Csr) -> Csr {
    assert_eq!(
        a.ncols(),
        b.nrows(),
        "spgemm dimension mismatch: {}x{} times {}x{}",
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols()
    );
    crate::fma::spgemm_sparse_spa_dispatch(a, b)
}

impl crate::Csr {
    /// The [`spgemm`] loop body (dense SPA), extracted so the x86
    /// FMA-codegen capsule can recompile it under `target_feature`
    /// (bead nabk). MUST stay `inline(always)`: a non-inlined call
    /// keeps baseline codegen and the per-element libm `fma()` call.
    /// Accumulation order and output pattern untouched: pure codegen.
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spgemm_body(&self, b: &Csr) -> Csr {
        let (m, n) = (self.nrows(), b.ncols());
        let mut spa = vec![0.0f64; n];
        let mut occupied = vec![false; n];
        let mut touched: Vec<usize> = Vec::new();
        let mut row_ptr = vec![0usize; m + 1];
        let mut col_idx = Vec::new();
        let mut vals = Vec::new();
        for i in 0..m {
            let (acols, avals) = self.row(i);
            for (&k, &aik) in acols.iter().zip(avals) {
                let (bcols, bvals) = b.row(k);
                for (&j, &bkj) in bcols.iter().zip(bvals) {
                    spa[j] = aik.mul_add(bkj, spa[j]);
                    if !occupied[j] {
                        occupied[j] = true;
                        touched.push(j);
                    }
                }
            }
            touched.sort_unstable();
            for &j in &touched {
                col_idx.push(j);
                vals.push(spa[j]);
                spa[j] = 0.0;
                occupied[j] = false;
            }
            row_ptr[i + 1] = col_idx.len();
            touched.clear();
        }
        Csr::from_parts(m, n, row_ptr, col_idx, vals)
    }

    /// The [`spgemm_sparse_spa`] loop body (see `spgemm_body`'s
    /// extraction note).
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spgemm_sparse_spa_body(&self, b: &Csr) -> Csr {
        let (m, n) = (self.nrows(), b.ncols());
        let mut row_ptr = vec![0usize; m + 1];
        let mut col_idx = Vec::new();
        let mut vals = Vec::new();
        let mut spa: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
        for i in 0..m {
            let (acols, avals) = self.row(i);
            for (&k, &aik) in acols.iter().zip(avals) {
                let (bcols, bvals) = b.row(k);
                for (&j, &bkj) in bcols.iter().zip(bvals) {
                    let slot = spa.entry(j).or_insert(0.0);
                    *slot = aik.mul_add(bkj, *slot);
                }
            }
            for (&j, &v) in &spa {
                col_idx.push(j);
                vals.push(v);
            }
            row_ptr[i + 1] = col_idx.len();
            spa.clear();
        }
        Csr::from_parts(m, n, row_ptr, col_idx, vals)
    }

    /// Blocked SpMM (bead wsbf segment 2): Y = A · B for row-major
    /// dense B (ncols × nrhs) into row-major Y (nrows × nrhs). The
    /// rhs columns are processed in blocks so each A traversal feeds
    /// `NB` accumulators (block-Krylov/POD shapes reuse the matrix
    /// stream instead of re-reading it per vector). DETERMINISM:
    /// column j of Y accumulates in exactly [`crate::Csr::spmv`]'s
    /// k-ascending order — bitwise equality with per-column SpMV is
    /// GATED in conformance.
    pub fn spmm_blocked(&self, b: &[f64], nrhs: usize, y: &mut [f64]) {
        let (b_len, y_len) = self.checked_spmm_buffer_lengths(nrhs);
        assert_eq!(b.len(), b_len, "spmm: B is ncols x nrhs");
        assert_eq!(y.len(), y_len, "spmm: Y is nrows x nrhs");
        crate::fma::spmm_blocked_dispatch(self, b, nrhs, y);
    }

    /// The [`Csr::spmm_blocked`] loop body (see `spgemm_body`'s
    /// extraction note).
    #[allow(clippy::inline_always)] // required to inherit the target-feature FMA capsule
    #[inline(always)]
    pub(crate) fn spmm_blocked_body(&self, b: &[f64], nrhs: usize, y: &mut [f64]) {
        const NB: usize = 8;
        let mut acc = [0.0f64; NB];
        for j0 in (0..nrhs).step_by(NB) {
            let jw = NB.min(nrhs - j0);
            for r in 0..self.nrows() {
                let (cols, vals) = self.row(r);
                acc[..jw].fill(0.0);
                for (&c, &v) in cols.iter().zip(vals) {
                    let brow = &b[c * nrhs + j0..c * nrhs + j0 + jw];
                    for (a, &bv) in acc[..jw].iter_mut().zip(brow) {
                        *a = v.mul_add(bv, *a);
                    }
                }
                y[r * nrhs + j0..r * nrhs + j0 + jw].copy_from_slice(&acc[..jw]);
            }
        }
    }
}

/// Strictly FMA-off 4-wide sparse-dense inner product `sum_k vals[k] * x[col_idx[k]]`
/// using the fixed reduction tree `(s[0]+s[2]) + (s[1]+s[3])` plus left-to-right tail
/// (matching MuJoCo `mju_dotSparse` / `engine_util_sparse.c`).
///
/// Bit-identical to [`dot_sparse_x2`] and [`dot_sparse_x3`] per row.
///
/// # Panics
/// Panics if `vals.len() != col_idx.len()` or any column index is out of bounds for `x`.
#[must_use]
pub fn dot_sparse_nofma(vals: &[f64], col_idx: &[usize], x: &[f64]) -> f64 {
    assert_eq!(vals.len(), col_idx.len(), "dot_sparse_nofma length mismatch");
    let nnz = vals.len();
    let mut i = 0_usize;
    let mut res = 0.0_f64;
    if nnz >= 4 {
        let mut s0 = vals[0] * x[col_idx[0]];
        let mut s1 = vals[1] * x[col_idx[1]];
        let mut s2 = vals[2] * x[col_idx[2]];
        let mut s3 = vals[3] * x[col_idx[3]];
        i = 4;
        while i + 4 <= nnz {
            s0 += vals[i] * x[col_idx[i]];
            s1 += vals[i + 1] * x[col_idx[i + 1]];
            s2 += vals[i + 2] * x[col_idx[i + 2]];
            s3 += vals[i + 3] * x[col_idx[i + 3]];
            i += 4;
        }
        res = (s0 + s2) + (s1 + s3);
    }
    while i < nnz {
        res += vals[i] * x[col_idx[i]];
        i += 1;
    }
    res
}

/// Simultaneous 2-row strictly FMA-off sparse-dense inner product sharing one gather
/// of `x[col_idx]` (MuJoCo `dotSparseX2`, `engine_util_sparse.c:111-161`).
///
/// Guaranteed bit-identical to `[dot_sparse_nofma(vals0, col_idx, x), dot_sparse_nofma(vals1, col_idx, x)]`.
///
/// # Panics
/// Panics if slice lengths differ or any column index is out of bounds for `x`.
#[must_use]
pub fn dot_sparse_x2(vals0: &[f64], vals1: &[f64], col_idx: &[usize], x: &[f64]) -> [f64; 2] {
    let nnz = col_idx.len();
    assert_eq!(vals0.len(), nnz, "dot_sparse_x2 vals0 length mismatch");
    assert_eq!(vals1.len(), nnz, "dot_sparse_x2 vals1 length mismatch");
    let mut i = 0_usize;
    let mut r0 = 0.0_f64;
    let mut r1 = 0.0_f64;
    if nnz >= 4 {
        let v0 = x[col_idx[0]];
        let v1 = x[col_idx[1]];
        let v2 = x[col_idx[2]];
        let v3 = x[col_idx[3]];
        let mut a0 = [vals0[0] * v0, vals0[1] * v1, vals0[2] * v2, vals0[3] * v3];
        let mut a1 = [vals1[0] * v0, vals1[1] * v1, vals1[2] * v2, vals1[3] * v3];
        i = 4;
        while i + 4 <= nnz {
            let x0 = x[col_idx[i]];
            let x1 = x[col_idx[i + 1]];
            let x2 = x[col_idx[i + 2]];
            let x3 = x[col_idx[i + 3]];
            a0[0] += vals0[i] * x0;
            a0[1] += vals0[i + 1] * x1;
            a0[2] += vals0[i + 2] * x2;
            a0[3] += vals0[i + 3] * x3;
            a1[0] += vals1[i] * x0;
            a1[1] += vals1[i + 1] * x1;
            a1[2] += vals1[i + 2] * x2;
            a1[3] += vals1[i + 3] * x3;
            i += 4;
        }
        r0 = (a0[0] + a0[2]) + (a0[1] + a0[3]);
        r1 = (a1[0] + a1[2]) + (a1[1] + a1[3]);
    }
    while i < nnz {
        let xi = x[col_idx[i]];
        r0 += vals0[i] * xi;
        r1 += vals1[i] * xi;
        i += 1;
    }
    [r0, r1]
}

/// Simultaneous 3-row strictly FMA-off sparse-dense inner product sharing one gather
/// of `x[col_idx]` (MuJoCo `dotSparseX3`, `engine_util_sparse.c:35-99`).
///
/// Guaranteed bit-identical to calling [`dot_sparse_nofma`] independently on each row.
///
/// # Panics
/// Panics if slice lengths differ or any column index is out of bounds for `x`.
#[must_use]
pub fn dot_sparse_x3(
    vals0: &[f64],
    vals1: &[f64],
    vals2: &[f64],
    col_idx: &[usize],
    x: &[f64],
) -> [f64; 3] {
    let nnz = col_idx.len();
    assert_eq!(vals0.len(), nnz, "dot_sparse_x3 vals0 length mismatch");
    assert_eq!(vals1.len(), nnz, "dot_sparse_x3 vals1 length mismatch");
    assert_eq!(vals2.len(), nnz, "dot_sparse_x3 vals2 length mismatch");
    let mut i = 0_usize;
    let mut r0 = 0.0_f64;
    let mut r1 = 0.0_f64;
    let mut r2 = 0.0_f64;
    if nnz >= 4 {
        let v0 = x[col_idx[0]];
        let v1 = x[col_idx[1]];
        let v2 = x[col_idx[2]];
        let v3 = x[col_idx[3]];
        let mut a0 = [vals0[0] * v0, vals0[1] * v1, vals0[2] * v2, vals0[3] * v3];
        let mut a1 = [vals1[0] * v0, vals1[1] * v1, vals1[2] * v2, vals1[3] * v3];
        let mut a2 = [vals2[0] * v0, vals2[1] * v1, vals2[2] * v2, vals2[3] * v3];
        i = 4;
        while i + 4 <= nnz {
            let x0 = x[col_idx[i]];
            let x1 = x[col_idx[i + 1]];
            let x2 = x[col_idx[i + 2]];
            let x3 = x[col_idx[i + 3]];
            a0[0] += vals0[i] * x0;
            a0[1] += vals0[i + 1] * x1;
            a0[2] += vals0[i + 2] * x2;
            a0[3] += vals0[i + 3] * x3;
            a1[0] += vals1[i] * x0;
            a1[1] += vals1[i + 1] * x1;
            a1[2] += vals1[i + 2] * x2;
            a1[3] += vals1[i + 3] * x3;
            a2[0] += vals2[i] * x0;
            a2[1] += vals2[i + 1] * x1;
            a2[2] += vals2[i + 2] * x2;
            a2[3] += vals2[i + 3] * x3;
            i += 4;
        }
        r0 = (a0[0] + a0[2]) + (a0[1] + a0[3]);
        r1 = (a1[0] + a1[2]) + (a1[1] + a1[3]);
        r2 = (a2[0] + a2[2]) + (a2[1] + a2[3]);
    }
    while i < nnz {
        let xi = x[col_idx[i]];
        r0 += vals0[i] * xi;
        r1 += vals1[i] * xi;
        r2 += vals2[i] * xi;
        i += 1;
    }
    [r0, r1, r2]
}

/// Compute consecutive CSR row supernode run-lengths: `supernodes[r]` is the count
/// of immediately following rows (`r+1, r+2, ...`) sharing the exact same `col_idx`
/// slice as row `r` (MuJoCo `rowsuper`, `engine_util_sparse.c:285-331`).
#[must_use]
pub fn compute_csr_row_supernodes(a: &Csr) -> Vec<usize> {
    let nr = a.nrows();
    let mut row_super = vec![0_usize; nr];
    if nr >= 2 {
        for r in (0..(nr - 1)).rev() {
            if a.row(r).0 == a.row(r + 1).0 {
                row_super[r] = row_super[r + 1] + 1;
            }
        }
    }
    row_super
}

/// Supernode-accelerated strictly FMA-off SpMV `out = a * x` dispatching consecutive
/// identical-pattern rows through [`dot_sparse_x3`] and [`dot_sparse_x2`]
/// (MuJoCo `mju_mulMatVecSparse`, `engine_util_sparse.c:285-331`).
///
/// Guaranteed bit-identical to row-wise [`dot_sparse_nofma`].
///
/// # Panics
/// Panics if `x.len() != a.ncols()`, `out.len() != a.nrows()`, or
/// `row_super.is_some_and(|rs| rs.len() != a.nrows())`.
pub fn spmv_supernode_nofma(a: &Csr, x: &[f64], row_super: Option<&[usize]>, out: &mut [f64]) {
    let nr = a.nrows();
    assert_eq!(x.len(), a.ncols(), "spmv_supernode_nofma x length mismatch");
    assert_eq!(out.len(), nr, "spmv_supernode_nofma out length mismatch");
    let Some(rs_slice) = row_super else {
        for r in 0..nr {
            let (cols, vals) = a.row(r);
            out[r] = dot_sparse_nofma(vals, cols, x);
        }
        return;
    };
    assert_eq!(
        rs_slice.len(),
        nr,
        "spmv_supernode_nofma row_super length mismatch"
    );
    let mut r = 0_usize;
    while r < nr {
        let mut run = rs_slice[r];
        if run > 0 {
            run += 1;
            let cols = a.row(r).0;
            while run >= 3 {
                let [y0, y1, y2] = dot_sparse_x3(a.row(r).1, a.row(r + 1).1, a.row(r + 2).1, cols, x);
                out[r] = y0;
                out[r + 1] = y1;
                out[r + 2] = y2;
                r += 3;
                run -= 3;
            }
            if run == 2 {
                let [y0, y1] = dot_sparse_x2(a.row(r).1, a.row(r + 1).1, cols, x);
                out[r] = y0;
                out[r + 1] = y1;
                r += 2;
                continue;
            }
            if run == 0 {
                continue;
            }
        }
        let (cols, vals) = a.row(r);
        out[r] = dot_sparse_nofma(vals, cols, x);
        r += 1;
    }
}

/// `O(n + nnz)` zero-sort two-pass bucket symmetric permutation of a lower-triangular
/// CSR matrix `P * A * P^T` (MuJoCo commit `2f10154`, `engine_solver.c:4468-4535`).
///
/// `perm[old_idx] = new_idx` must be a bijection on `0..n`. Input entries `(r, c, v)`
/// must satisfy `c <= r` (lower triangle) with unique `(r, c)` pairs. Output rows in
/// `(out_row_ptr, out_col_idx, out_vals)` are guaranteed lower-triangular (`col <= row`)
/// with strictly ascending `out_col_idx` per row — with zero comparison sorting.
///
/// # Panics
/// Panics if `perm.len() != n`, `row_ptr.len() != n + 1`, `col_idx.len() != vals.len()`,
/// or any entry is out of bounds or strictly upper-triangular (`c > r`).
#[allow(clippy::too_many_arguments)]
pub fn permute_lower_csr_two_pass(
    n: usize,
    perm: &[usize],
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[f64],
    out_row_ptr: &mut Vec<usize>,
    out_col_idx: &mut Vec<usize>,
    out_vals: &mut Vec<f64>,
) {
    assert_eq!(perm.len(), n, "permute_lower_csr_two_pass perm length mismatch");
    assert_eq!(row_ptr.len(), n + 1, "permute_lower_csr_two_pass row_ptr length mismatch");
    let nnz = row_ptr[n];
    assert_eq!(col_idx.len(), nnz, "permute_lower_csr_two_pass col_idx length mismatch");
    assert_eq!(vals.len(), nnz, "permute_lower_csr_two_pass vals length mismatch");

    let mut col_adr = vec![0_usize; n + 1];
    let mut col_pos = vec![0_usize; n];
    let mut row_cnt = vec![0_usize; n];
    let mut tmp_row = vec![0_usize; nnz];
    let mut tmp_val = vec![0.0_f64; nnz];

    // Pass 1: count occurrences by u = min(pr, pc) and w = max(pr, pc).
    for r in 0..n {
        let pr = perm[r];
        assert!(pr < n, "perm[{r}] = {pr} out of bounds for n={n}");
        for j in row_ptr[r]..row_ptr[r + 1] {
            let c = col_idx[j];
            assert!(c <= r, "permute_lower_csr_two_pass expects lower triangle, got ({r}, {c})");
            let pc = perm[c];
            assert!(pc < n, "perm[{c}] = {pc} out of bounds for n={n}");
            let (u, w) = if pr < pc { (pr, pc) } else { (pc, pr) };
            col_pos[u] += 1;
            row_cnt[w] += 1;
        }
    }

    let mut cadr = 0_usize;
    for u in 0..n {
        col_adr[u] = cadr;
        let cn = col_pos[u];
        col_pos[u] = cadr;
        cadr += cn;
    }
    col_adr[n] = cadr;

    // Scatter (w, val) into u-buckets.
    for r in 0..n {
        let pr = perm[r];
        for j in row_ptr[r]..row_ptr[r + 1] {
            let pc = perm[col_idx[j]];
            let (u, w) = if pr < pc { (pr, pc) } else { (pc, pr) };
            let slot = col_pos[u];
            col_pos[u] = slot + 1;
            tmp_row[slot] = w;
            tmp_val[slot] = vals[j];
        }
    }

    // Pass 2: traverse u ascending and scatter into row w -> strictly sorted columns!
    out_row_ptr.clear();
    out_row_ptr.resize(n + 1, 0);
    let mut radr = 0_usize;
    let row_pos = &mut col_pos;
    for w in 0..n {
        out_row_ptr[w] = radr;
        row_pos[w] = radr;
        radr += row_cnt[w];
    }
    out_row_ptr[n] = radr;

    out_col_idx.clear();
    out_col_idx.resize(nnz, 0);
    out_vals.clear();
    out_vals.resize(nnz, 0.0);

    for u in 0..n {
        for j in col_adr[u]..col_adr[u + 1] {
            let w = tmp_row[j];
            let slot = row_pos[w];
            row_pos[w] = slot + 1;
            out_col_idx[slot] = u;
            out_vals[slot] = tmp_val[j];
        }
    }
}

/// Convenience wrapper applying [`permute_lower_csr_two_pass`] to a lower-triangular [`Csr`].
///
/// # Panics
/// Panics if `a_lower` is not square, contains strictly upper entries, or `perm.len() != a_lower.nrows()`.
#[must_use]
pub fn permute_symmetric_lower_csr(a_lower: &Csr, perm: &[usize]) -> Csr {
    assert_eq!(
        a_lower.nrows(),
        a_lower.ncols(),
        "permute_symmetric_lower_csr requires a square matrix"
    );
    let n = a_lower.nrows();
    let mut out_rp = Vec::with_capacity(n + 1);
    let mut out_ci = Vec::with_capacity(a_lower.nnz());
    let mut out_vs = Vec::with_capacity(a_lower.nnz());
    permute_lower_csr_two_pass(
        n,
        perm,
        a_lower.row_ptr(),
        a_lower.col_idx(),
        a_lower.values(),
        &mut out_rp,
        &mut out_ci,
        &mut out_vs,
    );
    Csr::from_parts(n, n, out_rp, out_ci, out_vs)
}

/// `O(nrows + ncols + nnz)` zero-sort two-pass bucket column permutation of a
/// rectangular CSR matrix `A * P^T` (`new_col = perm[old_col]`), producing strictly
/// ascending column indices in every row (MuJoCo `2f10154` bucket transpose pattern).
///
/// # Panics
/// Panics if `perm.len() != ncols`, `row_ptr.len() != nrows + 1`, or slices mismatch.
#[allow(clippy::too_many_arguments)]
pub fn permute_csr_cols_two_pass(
    nrows: usize,
    ncols: usize,
    perm: &[usize],
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[f64],
    out_col_idx: &mut Vec<usize>,
    out_vals: &mut Vec<f64>,
) {
    assert_eq!(perm.len(), ncols, "permute_csr_cols_two_pass perm length mismatch");
    assert_eq!(row_ptr.len(), nrows + 1, "permute_csr_cols_two_pass row_ptr length mismatch");
    let nnz = row_ptr[nrows];
    assert_eq!(col_idx.len(), nnz, "permute_csr_cols_two_pass col_idx length mismatch");
    assert_eq!(vals.len(), nnz, "permute_csr_cols_two_pass vals length mismatch");

    let mut col_adr = vec![0_usize; ncols + 1];
    let mut col_pos = vec![0_usize; ncols];
    for &c in col_idx {
        let pc = perm[c];
        assert!(pc < ncols, "perm[{c}] = {pc} out of bounds for ncols={ncols}");
        col_pos[pc] += 1;
    }
    let mut cadr = 0_usize;
    for pc in 0..ncols {
        col_adr[pc] = cadr;
        let cn = col_pos[pc];
        col_pos[pc] = cadr;
        cadr += cn;
    }
    col_adr[ncols] = cadr;

    let mut tmp_row = vec![0_usize; nnz];
    let mut tmp_val = vec![0.0_f64; nnz];
    for r in 0..nrows {
        for j in row_ptr[r]..row_ptr[r + 1] {
            let pc = perm[col_idx[j]];
            let slot = col_pos[pc];
            col_pos[pc] = slot + 1;
            tmp_row[slot] = r;
            tmp_val[slot] = vals[j];
        }
    }

    let mut row_pos: Vec<usize> = row_ptr[..nrows].to_vec();
    out_col_idx.clear();
    out_col_idx.resize(nnz, 0);
    out_vals.clear();
    out_vals.resize(nnz, 0.0);
    for pc in 0..ncols {
        for j in col_adr[pc]..col_adr[pc + 1] {
            let r = tmp_row[j];
            let slot = row_pos[r];
            row_pos[r] = slot + 1;
            out_col_idx[slot] = pc;
            out_vals[slot] = tmp_val[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;
    use crate::tests::{laplacian_2d, random_coo};

    fn bitwise_eq(a: &Csr, b: &Csr) -> bool {
        if a.nrows() != b.nrows() || a.ncols() != b.ncols() || a.nnz() != b.nnz() {
            return false;
        }
        (0..a.nrows()).all(|r| {
            let (c1, v1) = a.row(r);
            let (c2, v2) = b.row(r);
            c1 == c2 && v1.iter().zip(v2).all(|(x, y)| x.to_bits() == y.to_bits())
        })
    }

    #[test]
    fn transpose_involution_is_bitwise() {
        for n in [1usize, 13, 50] {
            let a = random_coo(n, n + 3, 5, 0x7A + n as u64).assemble();
            let att = transpose(&transpose(&a));
            assert!(bitwise_eq(&a, &att), "(A^T)^T != A at n={n}");
        }
        // Rectangular shape checks too.
        let a = random_coo(20, 7, 3, 9).assemble();
        let at = transpose(&a);
        assert_eq!(at.nrows(), 7);
        assert_eq!(at.ncols(), 20);
        for r in 0..20 {
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                assert_eq!(at.get(c, r).to_bits(), v.to_bits());
            }
        }
        println!(
            "{{\"suite\":\"fs-sparse\",\"case\":\"transpose\",\"verdict\":\"pass\",\"detail\":\"involution bitwise, rectangular entries verified\"}}"
        );
    }

    #[test]
    fn symmetrize_is_bitwise_symmetric() {
        let a = random_coo(40, 40, 6, 0x51).assemble();
        let s = symmetrize(&a);
        let st = transpose(&s);
        assert!(
            bitwise_eq(&s, &st),
            "symmetrize output not bitwise symmetric"
        );
        // Already-symmetric input is a fixed point (Laplacian).
        let lap = laplacian_2d(6);
        let sl = symmetrize(&lap);
        assert!(
            bitwise_eq(&lap, &sl),
            "symmetric input must be a fixed point"
        );
    }

    #[test]
    fn spgemm_identity_is_bitwise_and_matches_dense() {
        let a = random_coo(25, 30, 5, 0x6E).assemble();
        // A·I == A and I·A == A, bitwise (single exact contribution per slot).
        let right = spgemm(&a, &Csr::identity(30));
        let left = spgemm(&Csr::identity(25), &a);
        assert!(bitwise_eq(&a, &right), "A*I != A");
        assert!(bitwise_eq(&a, &left), "I*A != A");
        // General product vs dense oracle.
        let b = random_coo(30, 18, 4, 0xBEE).assemble();
        let c = spgemm(&a, &b);
        let (da, db, dc) = (a.to_dense(), b.to_dense(), c.to_dense());
        for i in 0..25 {
            for j in 0..18 {
                let want: f64 = (0..30).map(|k| da[i * 30 + k] * db[k * 18 + j]).sum();
                let got = dc[i * 18 + j];
                let scale = want.abs().max(1.0);
                assert!(
                    (got - want).abs() / scale < 1e-13,
                    "spgemm ({i},{j}): {got} vs dense {want}"
                );
            }
        }
        println!(
            "{{\"suite\":\"fs-sparse\",\"case\":\"spgemm\",\"verdict\":\"pass\",\"detail\":\"identity bitwise + 25x30x18 dense oracle\"}}"
        );
    }

    #[test]
    fn spgemm_laplacian_square_pattern_sanity() {
        // A² of the 5-point Laplacian has the 9-point-plus pattern: bandwidth
        // doubles; diagonal entry = 4²+ Σ neighbors² = 20 in the interior.
        let lap = laplacian_2d(8);
        let sq = spgemm(&lap, &lap);
        let interior = 3 * 8 + 3; // (3,3) — fully interior node
        assert_eq!(sq.get(interior, interior).to_bits(), 20.0f64.to_bits());
        assert!(sq.nnz() > lap.nnz(), "A^2 must widen the pattern");
    }

    #[test]
    fn spgemm_dimension_mismatch_is_refused() {
        let a = Coo::new(3, 4).assemble();
        let b = Coo::new(5, 2).assemble();
        let r = std::panic::catch_unwind(|| spgemm(&a, &b));
        assert!(r.is_err(), "3x4 times 5x2 must be refused");
    }

    #[test]
    fn dot_sparse_x2_x3_and_supernode_spmv_are_bitwise_exact() {
        for nnz in 0..=15 {
            let cols: Vec<usize> = (0..nnz).map(|k| k * 3 + 1).collect();
            let x: Vec<f64> = (0..64).map(|k| ((k as f64) * 0.37 - 5.2).sin()).collect();
            let v0: Vec<f64> = (0..nnz).map(|k| (k as f64 + 1.0) * 0.25).collect();
            let v1: Vec<f64> = (0..nnz).map(|k| -(k as f64 + 2.0) * 0.13).collect();
            let v2: Vec<f64> = (0..nnz).map(|k| (k as f64 + 0.5) * 0.71).collect();

            let d0 = dot_sparse_nofma(&v0, &cols, &x);
            let d1 = dot_sparse_nofma(&v1, &cols, &x);
            let d2 = dot_sparse_nofma(&v2, &cols, &x);
            let x2 = dot_sparse_x2(&v0, &v1, &cols, &x);
            let x3 = dot_sparse_x3(&v0, &v1, &v2, &cols, &x);
            assert_eq!(x2[0].to_bits(), d0.to_bits(), "x2[0] nnz={nnz}");
            assert_eq!(x2[1].to_bits(), d1.to_bits(), "x2[1] nnz={nnz}");
            assert_eq!(x3[0].to_bits(), d0.to_bits(), "x3[0] nnz={nnz}");
            assert_eq!(x3[1].to_bits(), d1.to_bits(), "x3[1] nnz={nnz}");
            assert_eq!(x3[2].to_bits(), d2.to_bits(), "x3[2] nnz={nnz}");
        }

        // Build a CSR with supernode runs of lengths 6 (2x3), 5 (3+2), 4 (3+1), 2, 1.
        let mut coo = Coo::new(18, 20);
        let push_block = |coo: &mut Coo, r0: usize, nr: usize, cols: &[usize]| {
            for r in r0..(r0 + nr) {
                for (k, &c) in cols.iter().enumerate() {
                    coo.push(r, c, ((r + 1) as f64) * 0.17 - (k as f64) * 0.31);
                }
            }
        };
        push_block(&mut coo, 0, 6, &[0, 2, 5, 7, 11, 14, 19]);
        push_block(&mut coo, 6, 5, &[1, 3, 8, 9, 15]);
        push_block(&mut coo, 11, 4, &[4, 10, 12]);
        push_block(&mut coo, 15, 2, &[0, 18]);
        push_block(&mut coo, 17, 1, &[6, 13, 17, 19]);
        let csr = coo.assemble();
        let rs = compute_csr_row_supernodes(&csr);
        assert_eq!(rs[0], 5);
        assert_eq!(rs[6], 4);
        assert_eq!(rs[11], 3);
        assert_eq!(rs[15], 1);
        assert_eq!(rs[17], 0);

        let x: Vec<f64> = (0..20).map(|k| (k as f64) * 0.41 - 3.3).collect();
        let mut y_sup = vec![0.0; 18];
        let mut y_ref = vec![0.0; 18];
        spmv_supernode_nofma(&csr, &x, Some(&rs), &mut y_sup);
        spmv_supernode_nofma(&csr, &x, None, &mut y_ref);
        for r in 0..18 {
            assert_eq!(y_sup[r].to_bits(), y_ref[r].to_bits(), "supernode spmv r={r}");
        }
    }

    #[test]
    fn two_pass_bucket_permutations_preserve_values_and_sort_columns() {
        let n = 12;
        let sym = symmetrize(&random_coo(n, n, 4, 0x2F10_154).assemble());
        // Extract strict lower triangle + diagonal into CSR.
        let mut lower_coo = Coo::new(n, n);
        for r in 0..n {
            let (cols, vals) = sym.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                if c <= r {
                    lower_coo.push(r, c, v);
                }
            }
            lower_coo.push(r, r, 10.0);
        }
        let a_lower = lower_coo.assemble();
        let perm = [7, 2, 11, 0, 5, 9, 1, 10, 3, 6, 4, 8];
        let p_lower = permute_symmetric_lower_csr(&a_lower, &perm);
        assert_eq!(p_lower.nnz(), a_lower.nnz());
        for w in 0..n {
            let (cols, _) = p_lower.row(w);
            assert!(
                cols.windows(2).all(|pair| pair[0] < pair[1]),
                "row {w} columns not strictly sorted: {cols:?}"
            );
            assert!(cols.iter().all(|&u| u <= w), "row {w} has upper entry");
        }
        // Verify every symmetric entry (r, c) moved bitwise to (max(pr, pc), min(pr, pc)).
        for r in 0..n {
            let (cols, vals) = a_lower.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                let (u, w) = if perm[r] < perm[c] {
                    (perm[r], perm[c])
                } else {
                    (perm[c], perm[r])
                };
                assert_eq!(p_lower.get(w, u).to_bits(), v.to_bits());
            }
        }

        // Rectangular column permutation test.
        let rect = random_coo(9, n, 5, 0xABCD_1234).assemble();
        let mut out_ci = Vec::new();
        let mut out_vs = Vec::new();
        permute_csr_cols_two_pass(
            rect.nrows(),
            rect.ncols(),
            &perm,
            rect.row_ptr(),
            rect.col_idx(),
            rect.values(),
            &mut out_ci,
            &mut out_vs,
        );
        let p_rect = Csr::from_parts(
            rect.nrows(),
            rect.ncols(),
            rect.row_ptr().to_vec(),
            out_ci,
            out_vs,
        );
        for r in 0..rect.nrows() {
            let (cols, vals) = rect.row(r);
            let (pcols, _) = p_rect.row(r);
            assert!(pcols.windows(2).all(|pair| pair[0] < pair[1]));
            for (&c, &v) in cols.iter().zip(vals) {
                assert_eq!(p_rect.get(r, perm[c]).to_bits(), v.to_bits());
            }
        }
    }
}
