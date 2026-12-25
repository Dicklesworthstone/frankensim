//! Row sums that keep `Iterator::sum`'s order, eight rows at a time.
//!
//! `sums_of_products` gives each `out[r]` the bits of
//! `row(r).iter().zip(x).map(|(a, b)| a * b).sum::<f64>()`: the products are
//! added one at a time in ascending index, starting from the value an empty
//! `f64` sum returns (read from the toolchain, not written here). One such
//! chain waits on each addition before the next; eight chains run together so
//! that their additions overlap. No chain's order changes, so no bit does.
//! Rows of unequal length within a block of eight are summed one at a time.
//! `sums_of_products_from` is the same with each chain starting from a given value.
//! `CrossRows` is for rows that stay the same from step to step: stored crosswise,
//! eight sums advance with whole vector instructions. `add_scaled_rows` is the way
//! back, four rows in one pass.
//! The file names nothing of its crate, so a test can include it by `#[path]`.

/// The value `Iterator::sum` returns for an empty `f64` iterator, which each of its sums starts from.
#[inline]
pub(crate) fn empty_sum() -> f64 {
    std::iter::empty::<f64>().sum()
}

/// One row's sum from `init`, its products added in ascending index.
#[inline]
fn one_row(init: f64, row: &[f64], x: &[f64]) -> f64 {
    let mut acc = init;
    for (a, b) in row.iter().zip(x) {
        acc += a * b;
    }
    acc
}

/// `out[r] = row(r) . x` for `r < out.len()`, each with the bits of
/// `row(r).iter().zip(x).map(|(a, b)| a * b).sum::<f64>()`.
pub(crate) fn sums_of_products<'a>(row: impl Fn(usize) -> &'a [f64], x: &[f64], out: &mut [f64]) {
    sums_of_products_from(empty_sum(), row, x, out);
}

/// `out[r]` for `r < out.len()` is `init` with each `row(r)[i] * x[i]` added in ascending `i`, the bits of
/// `row(r).iter().zip(x).fold(init, |acc, (a, b)| acc + a * b)`.
pub(crate) fn sums_of_products_from<'a>(init: f64, row: impl Fn(usize) -> &'a [f64], x: &[f64], out: &mut [f64]) {
    let blocks = out.len() / 8;
    for block in 0..blocks {
        let first = 8 * block;
        let rows: [&[f64]; 8] = std::array::from_fn(|j| row(first + j));
        let n = rows[0].len().min(x.len());
        if rows.iter().any(|r| r.len().min(x.len()) != n) {
            for (j, r) in rows.iter().enumerate() {
                out[first + j] = one_row(init, r, x);
            }
            continue;
        }
        let rows: [&[f64]; 8] = rows.map(|r| &r[..n]);
        let mut acc = [init; 8];
        for (i, xi) in x[..n].iter().enumerate() {
            for (a, r) in acc.iter_mut().zip(&rows) {
                *a += r[i] * xi;
            }
        }
        out[first..first + 8].copy_from_slice(&acc);
    }
    for (r, o) in out.iter_mut().enumerate().skip(8 * blocks) {
        *o = one_row(init, row(r), x);
    }
}

/// Equally long rows stored crosswise: entry `i` of eight rows side by side, then entry `i + 1`.
#[derive(Clone, Debug, Default)]
pub(crate) struct CrossRows {
    rows: usize,
    len: usize,
    cells: Vec<[f64; 8]>,
}

impl CrossRows {
    /// `rows` rows of `len` entries each, given one row after another.
    pub(crate) fn new(rows: usize, len: usize, row_major: &[f64]) -> CrossRows {
        assert_eq!(row_major.len(), rows * len, "rows of equal length");
        let mut cells = vec![[0.0; 8]; rows.div_ceil(8) * len];
        for r in 0..rows {
            for i in 0..len {
                cells[r / 8 * len + i][r % 8] = row_major[r * len + i];
            }
        }
        CrossRows { rows, len, cells }
    }

    /// `out[r] = row(r) . x`, with the bits of `sums_of_products` over the same rows.
    pub(crate) fn products(&self, x: &[f64], out: &mut [f64]) {
        assert!(x.len() == self.len && out.len() == self.rows, "a value per entry and a sum per row");
        if self.len == 0 {
            out.fill(empty_sum());
            return;
        }
        for (block, out) in self.cells.chunks_exact(self.len).zip(out.chunks_mut(8)) {
            let mut acc = [empty_sum(); 8];
            for (cells, xi) in block.iter().zip(x) {
                for (a, g) in acc.iter_mut().zip(cells) {
                    *a += g * xi;
                }
            }
            out.copy_from_slice(&acc[..out.len()]);
        }
    }
}

/// `f[i] += p[r] * row(r)[i]` for each row in turn, `rows` holding them one after another: the bits of
/// one pass per row, with four rows' additions in one pass over `f`.
pub(crate) fn add_scaled_rows(rows: &[f64], p: &[f64], f: &mut [f64]) {
    let len = f.len();
    assert_eq!(rows.len(), p.len() * len, "a factor per row");
    if len == 0 {
        return;
    }
    for (rows, p) in rows.chunks(4 * len).zip(p.chunks(4)) {
        if let &[p0, p1, p2, p3] = p {
            let (a, rest) = rows.split_at(len);
            let (b, rest) = rest.split_at(len);
            let (c, d) = rest.split_at(len);
            for ((((f, a), b), c), d) in f.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                *f = *f + p0 * a + p1 * b + p2 * c + p3 * d;
            }
        } else {
            for (row, p) in rows.chunks_exact(len).zip(p) {
                for (f, a) in f.iter_mut().zip(row) {
                    *f += p * a;
                }
            }
        }
    }
}
