//! Sufficient admission by sparse rows of B in the original B + u vᵀ solve.
use super::{PreparedStepError, backward_error, dimensions};
use super::super::structure::FlowPattern;
use crate::PhsError;
use std::ops::Range;

#[derive(Debug)]
pub(super) struct SparseRows {
    starts: Vec<usize>,
    columns: Vec<usize>,
    limit: usize,
    bounds: Exponents,
    ready: bool,
}

impl SparseRows {
    pub(super) fn new(n: usize) -> Result<Self, PhsError> {
        let limit = n
            .checked_mul(n)
            .ok_or_else(|| dimensions("Jacobian index extent"))?
            / 8;
        let mut starts = Vec::new();
        starts
            .try_reserve_exact(n + 1)
            .map_err(|_| dimensions("Jacobian row capacity"))?;
        starts.resize(n + 1, 0);
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(limit)
            .map_err(|_| dimensions("Jacobian column capacity"))?;
        Ok(Self {
            starts,
            columns,
            limit,
            bounds: Exponents::default(),
            ready: false,
        })
    }

    /// Build the exact row support in column order and validate its values.
    /// A denser matrix retains the original dense solve and validation path.
    pub(super) fn prepare(&mut self, base: &[f64], n: usize) -> Result<bool, PhsError> {
        self.ready = false;
        self.columns.clear();
        let mut magnitudes = Magnitudes::default();
        for (i, row) in base.chunks_exact(n).enumerate() {
            self.starts[i] = self.columns.len();
            for (j, &value) in row.iter().enumerate() {
                if !self.record(j, value, &mut magnitudes)? {
                    return Ok(false);
                }
            }
        }
        self.finish(n, magnitudes);
        Ok(true)
    }

    /// The fixed-column assembler writes only the identity and each flow
    /// row's current support in this range. Read all other columns normally.
    pub(super) fn prepare_from_fixed_columns(
        &mut self, base: &[f64], n: usize, fixed: &Range<usize>, flow: &FlowPattern,
    ) -> Result<bool, PhsError> {
        self.ready = false;
        self.columns.clear();
        let mut magnitudes = Magnitudes::default();
        for (i, row) in base.chunks_exact(n).enumerate() {
            self.starts[i] = self.columns.len();
            for (j, &value) in row[..fixed.start].iter().enumerate() {
                if !self.record(j, value, &mut magnitudes)? {
                    return Ok(false);
                }
            }
            let pattern = flow.row(i);
            let start = pattern.partition_point(|&col| col < fixed.start);
            let end = pattern.partition_point(|&col| col < fixed.end);
            let pattern = &pattern[start..end];
            let mid = pattern.partition_point(|&col| col < i);
            let diagonal = (fixed.contains(&i) && pattern.get(mid) != Some(&i)).then_some(i);
            let columns = pattern[..mid].iter().copied()
                .chain(diagonal)
                .chain(pattern[mid..].iter().copied());
            for j in columns {
                if !self.record(j, row[j], &mut magnitudes)? {
                    return Ok(false);
                }
            }
            for (offset, &value) in row[fixed.end..].iter().enumerate() {
                if !self.record(fixed.end + offset, value, &mut magnitudes)? {
                    return Ok(false);
                }
            }
        }
        self.finish(n, magnitudes);
        Ok(true)
    }

    #[inline]
    fn record(&mut self, column: usize, value: f64, magnitudes: &mut Magnitudes)
        -> Result<bool, PhsError>
    {
        if value == 0.0 {
            return Ok(true);
        }
        if !value.is_finite() {
            return Err(dimensions("nonfinite prepared-step value"));
        }
        if self.columns.len() == self.limit {
            return Ok(false);
        }
        self.columns.push(column);
        magnitudes.observe(value);
        Ok(true)
    }

    fn finish(&mut self, n: usize, magnitudes: Magnitudes) {
        self.starts[n] = self.columns.len();
        self.bounds = magnitudes.exponents();
        self.ready = true;
    }

    pub(super) fn ready(&self) -> bool {
        self.ready
    }

    pub(super) fn row(&self, index: usize) -> &[usize] {
        &self.columns[self.starts[index]..self.starts[index + 1]]
    }

    /// If accepted, the original row bounds hold. If any row fails its
    /// original check, the caller recomputes the original complete residual
    /// before refinement. No sparse residual is used as a correction RHS.
    pub(super) fn accepts<F>(
        &self,
        base: &[f64],
        rhs: &[f64],
        candidate: &[f64],
        left: &[f64],
        right: &[f64],
        poll: &mut F,
    ) -> Result<bool, PreparedStepError>
    where
        F: FnMut() -> Result<(), PreparedStepError>,
    {
        if !self.ready || !self.normal_arithmetic(rhs, candidate, left, right) {
            return Ok(false);
        }
        let n = rhs.len();
        let (mut outer_dot, mut outer_weight) = (0.0_f64, 0.0);
        for (&v, &x) in right.iter().zip(candidate) {
            let product = v * x;
            outer_dot += product;
            outer_weight += product.abs();
        }

        // With u = 2^-53, each term has at most n+5 roundings along a
        // contribution to either tree (including coefficient construction
        // and the two factors of its magnitude). For d = (n+8)u, each
        // absolute error is bounded by 2d times the sum of absolute terms.
        // The sparse and original magnitude each enclose that sum to 2d.
        // Their ratio is therefore at least 1-4d. Bound the residual drift
        // in both trees by 16d times the sparse magnitude with room for
        // the conversion and the bound's rounding. The original gate is
        // 256u(n+1), so this certificate only admits inside that gate.
        let depth = (n + 8) as f64 * (f64::EPSILON * 0.5);
        let gate = 128.0 * f64::EPSILON * (n + 1) as f64;
        for i in 0..n {
            poll()?;
            let row = &base[i * n..(i + 1) * n];
            let (mut dot, mut weight) = (0.0_f64, 0.0);
            for &j in self.row(i) {
                let product = row[j] * candidate[j];
                dot += product;
                weight += product.abs();
            }
            let residual = (rhs[i] - dot) - left[i] * outer_dot;
            let magnitude = (rhs[i].abs() + weight) + left[i].abs() * outer_weight;
            if magnitude == 0.0 {
                // The admitted range guarantees each nonzero magnitude
                // survives. Zero total magnitude implies exact zero work.
                continue;
            }
            let upper = (residual.abs() + (16.0 * depth * magnitude).next_up()).next_up();
            let lower = (gate * ((1.0 - 4.0 * depth) * magnitude).next_down()).next_down();
            if upper <= lower {
                continue;
            }
            let (exact, magnitude) = backward_error::row(row, candidate, right, left[i], rhs[i]);
            let tolerance = gate * magnitude;
            if !exact.is_finite() || !tolerance.is_finite() || exact.abs() > tolerance {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn normal_arithmetic(&self, rhs: &[f64], x: &[f64], u: &[f64], v: &[f64]) -> bool {
        let [Some(b), Some(x), Some(u), Some(v)] = [
            Exponents::of(rhs),
            Exponents::of(x),
            Exponents::of(u),
            Exponents::of(v),
        ] else {
            return false;
        };
        // Each exact intermediate is a multiple of a power of two. Lower
        // bounds add in a product, and rounding or sums stay on the lattice.
        // Every nonzero intermediate is normal under this lower bound.
        let least = b
            .low
            .min(self.bounds.low + x.low)
            .min(u.low + v.low + x.low);
        // Inputs use nonnegative high exponents for missing factors. Include
        // headroom for all monotone magnitude sums and both residual trees.
        let extra = (rhs.len() + 1).ilog2() as i32 + 6;
        let largest = self.bounds.high + b.high + x.high + u.high + v.high + extra;
        least >= -1022 && largest < 1020
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Exponents {
    low: i32,
    high: i32,
}

impl Exponents {
    fn of(values: &[f64]) -> Option<Self> {
        let mut magnitudes = Magnitudes::default();
        for &value in values {
            if !value.is_finite() {
                return None;
            }
            if value != 0.0 {
                magnitudes.observe(value);
            }
        }
        Some(magnitudes.exponents())
    }
}

struct Magnitudes {
    min: u64,
    max: u64,
}

impl Default for Magnitudes {
    fn default() -> Self {
        Self {
            min: f64::INFINITY.to_bits(),
            max: 0,
        }
    }
}

impl Magnitudes {
    fn observe(&mut self, value: f64) {
        let bits = value.abs().to_bits();
        self.min = self.min.min(bits);
        self.max = self.max.max(bits);
    }

    fn exponents(self) -> Exponents {
        let field = (self.min >> 52) as i32;
        Exponents {
            low: if field == 0 {
                -1074
            } else {
                (field - 1075).min(0)
            },
            high: ((self.max >> 52) as i32 - 1022).max(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Condensation;
    use super::*;

    const N: usize = 128;

    #[test]
    fn sparse_admission_preserves_the_original_row_gate() {
        let mut base = vec![0.0; N * N];
        let candidate: Vec<_> = (0..N).map(|i| 0.25 * (i % 7) as f64 - 1.0).collect();
        let mut rhs = vec![0.0; N];
        let left = vec![0.125; N];
        let right = vec![-0.5; N];
        let outer_dot = right
            .iter()
            .zip(&candidate)
            .map(|(v, x)| v * x)
            .sum::<f64>();
        for i in 0..N {
            base[i * N + i] = 2.0;
            rhs[i] = 2.0 * candidate[i] + left[i] * outer_dot;
        }
        let mut rows = SparseRows::new(N).unwrap();
        assert!(rows.prepare(&base, N).unwrap());
        let admits =
            |rhs: &[f64]| rows.accepts(&base, rhs, &candidate, &left, &right, &mut || Ok(()));
        assert!(admits(&rhs).unwrap());
        // A previously accepted check must refuse a changed physical RHS.
        rhs[N / 2] += 1e-8;
        assert!(!admits(&rhs).unwrap());
        assert_eq!(
            rows.accepts(&base, &rhs, &candidate, &left, &right, &mut || {
                Err(PreparedStepError::Cancelled)
            }),
            Err(PreparedStepError::Cancelled)
        );
    }

    #[test]
    fn range_and_rebuild_refusals_keep_the_exact_path_available() {
        let mut base = vec![0.0; N * N];
        let mut rows = SparseRows::new(N).unwrap();
        let zero = [0.0; N];
        let mut tiny = zero;
        tiny[1] = f64::from_bits(1);
        assert!(rows.prepare(&base, N).unwrap());
        assert!(
            rows.accepts(&base, &zero, &zero, &zero, &zero, &mut || Ok(()))
                .unwrap()
        );
        assert!(
            !rows
                .accepts(&base, &zero, &tiny, &zero, &zero, &mut || Ok(()))
                .unwrap()
        );
        assert!(
            !rows
                .accepts(&base, &zero, &zero, &[f64::MAX; N], &[1.0; N], &mut || Ok(
                    ()
                ))
                .unwrap()
        );
        base[1] = f64::INFINITY;
        assert!(rows.prepare(&base, N).is_err());
        assert!(!rows.ready());
        base.fill(1.0);
        assert!(!rows.prepare(&base, N).unwrap());
        assert!(!rows.ready());
        base.fill(-0.0);
        base[N + 1] = tiny[1];
        assert!(rows.prepare(&base, N).unwrap());
        assert_eq!(rows.row(1), &[1]);
        assert!(rows.row(0).is_empty());
    }

    #[test]
    fn sparse_predecessors_keep_the_declared_leaf_accumulation_order() {
        const COUNT: usize = 130;
        let pairs: Vec<_> = (2..128).step_by(2).map(|i| [i, i + 1]).collect();
        for pivots in [[[0, 0], [1, 1]], [[1, 1], [0, 0]]] {
            let mut indexed = Condensation::with_pivots(COUNT, &pivots, &pairs).unwrap();
            let mut original = Condensation::with_pivots(COUNT, &pivots, &pairs).unwrap();
            original.sparse = None;
            let mut base = vec![0.0; COUNT * COUNT];
            for i in 0..COUNT {
                base[i * COUNT + i] = 2.0 + i as f64 / 128.0;
            }
            for pair in &pairs {
                for &row in pair {
                    base[row * COUNT] = 0.3;
                    base[row * COUNT + 1] = -0.1;
                    base[row * COUNT + 128] = 0.07;
                }
                base[128 * COUNT + pair[1]] = -0.01;
            }
            for (i, (u, v)) in indexed.left.iter_mut().zip(&mut indexed.right).enumerate() {
                *u = i as f64 / 64.0 - 0.1;
                *v = (i % 5) as f64 / 128.0 - 0.05;
            }
            original.left.copy_from_slice(&indexed.left);
            original.right.copy_from_slice(&indexed.right);
            let rhs: Vec<_> = (0..COUNT).map(|i| (i % 11) as f64 - 5.0).collect();
            let (mut a, mut b) = ([0.0; COUNT], [0.0; COUNT]);
            assert!(indexed.solve(&base, &rhs, &mut a, &mut || Ok(())).unwrap());
            assert!(original.solve(&base, &rhs, &mut b, &mut || Ok(())).unwrap());
            assert_eq!(indexed.refinements, original.refinements);
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        }
    }
}
