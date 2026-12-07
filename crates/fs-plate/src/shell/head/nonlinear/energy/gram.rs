//! Bounded projection of the same condensed facet work.
use super::{MembraneReduction, ModalIncrement, PairIncrement};
use fs_math::dd::Dd;

const MAX_MODES: usize = 18;
const MAX_PAIRS: usize = MAX_MODES * (MAX_MODES + 1) / 2;
const MAX_FACET_PAIR_PRODUCTS: usize = 16_000_000;
const MIN_NORMAL_EXPONENT: i32 = -1022;

pub(in super::super) struct PreparedGram {
    entries: Vec<Dd>,
    row_bound: f64,
    range_scale: f64,
    lower_exponent: i32,
    roundoff_factor: f64,
}

impl std::fmt::Debug for PreparedGram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedGram")
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl PreparedGram {
    pub(super) fn new(law: &MembraneReduction) -> Option<Self> {
        let n = law.pairs.len();
        let facets = law.facets.len();
        if n == 0 || n > MAX_PAIRS || law.mode_count() > MAX_MODES || facets < n {
            return None;
        }
        let entries = n * n;
        if facets.checked_mul(entries)? > MAX_FACET_PAIR_PRODUCTS {
            return None;
        }
        let geometry = GeometryBounds::new(law)?;
        // Bound every intermediate, including the partial sums and the EFT
        // internals. The quartic coordinate scale is incorporated per call.
        let pairs = (n + 1) as f64;
        let range_scale = up_mul(4096.0, up_mul((facets + 1) as f64, up_mul(pairs, pairs)));
        let range_scale = up_mul(range_scale, geometry.scale);
        if geometry.lower_exponent < MIN_NORMAL_EXPONENT || !range_scale.is_finite() {
            return None;
        }

        let mut gram = Vec::new();
        gram.try_reserve_exact(entries).ok()?;
        gram.resize(entries, Dd::ZERO);
        for facet in &law.facets {
            let metric = facet.a.map(Dd::from_f64);
            for (i, weights) in facet.strains.iter().enumerate() {
                let right = weights.map(Dd::from_f64);
                let stress: [Dd; 3] = core::array::from_fn(|k| {
                    metric[3 * k] * right[0]
                        + metric[3 * k + 1] * right[1]
                        + metric[3 * k + 2] * right[2]
                });
                for (j, weights) in facet.strains[..=i].iter().enumerate() {
                    let left = weights.map(Dd::from_f64);
                    let projected = left[0] * stress[0] + left[1] * stress[1] + left[2] * stress[2];
                    gram[i * n + j] = gram[i * n + j] + projected;
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                gram[j * n + i] = gram[i * n + j];
            }
        }

        // With normal intermediates, both Dd operations incur local error
        // bounded by 16u² times the absolute sum or product of their operands.
        // Compare Joldes et al., DOI 10.1145/3121432, and Muller/Rideau,
        // DOI 10.1145/3484514. The second TwoSum in Dd addition retains
        // the exact split used to establish the final FastTwoSum ordering.
        //
        // An addition takes the maximum operand depth plus one. A product
        // takes the sum plus one. Pair increments take at most five once
        // the exact differences of lifted coordinates are available.
        // The facet tree takes at most 2n + 9F + 32. The Gram tree takes
        // at most 3n + F + 32, including construction. Both fit within D
        // below. For D*16u² < 1/2, (1 + 16u²)^D - 1 <= 2D*16u².
        // Sum the two trees' errors to compare their represented results.
        let depth = 32.0 * (facets + n + 1) as f64;
        let four_times_local_error = f64::from_bits(923_u64 << 52); // 2^-100
        Some(Self {
            entries: gram,
            row_bound: geometry.row_bound,
            range_scale,
            lower_exponent: geometry.lower_exponent,
            roundoff_factor: up_mul(depth, four_times_local_error),
        })
    }

    pub(super) fn admits_coordinates<'a>(&self, state: impl Iterator<Item = &'a f64>) -> bool {
        let (mut low_bit, mut largest) = (0, 1.0_f64);
        for &q in state {
            low_bit = low_bit.min(last_bit(q));
            largest = largest.max(q.abs());
        }
        // A monomial uses at most one metric, two strain weights, four
        // coordinates and two halves. Least-bit exponents add in products.
        // Sums, fused residuals and rounding stay on the admitted dyadic
        // lattice, so every nonzero intermediate is normal.
        if self.lower_exponent + 4 * low_bit < MIN_NORMAL_EXPONENT {
            return false;
        }
        let state = up_mul(4.0, largest);
        let square = up_mul(state, state);
        up_mul(self.range_scale, up_mul(square, square)).is_finite()
    }

    pub(super) fn remainder(
        &self,
        pairs: &[PairIncrement],
        indices: &[(usize, usize)],
        coordinates: &[ModalIncrement],
    ) -> Option<f64> {
        let mut work = Dd::ZERO;
        for (row, pair) in self.entries.chunks_exact(pairs.len()).zip(pairs) {
            let (mut change, mut cross) = (Dd::ZERO, Dd::ZERO);
            for (&entry, input) in row.iter().zip(pairs) {
                change = change + entry * input.change;
                cross = cross + entry * input.curvature;
            }
            let midpoint = pair.midpoint[0] * pair.midpoint[1];
            work = work + Dd::from_f64(0.5) * pair.offset * change + midpoint * cross;
        }
        if !work.hi.is_normal() || !work.lo.is_finite() {
            return None;
        }

        let mut bounds = [IncrementBounds::default(); MAX_MODES];
        for (bound, &coordinate) in bounds.iter_mut().zip(coordinates) {
            *bound = IncrementBounds::new(coordinate);
        }
        let (mut mid_sum, mut offset_sum) = (0.0, 0.0);
        let (mut change_max, mut cross_max) = (0.0_f64, 0.0_f64);
        for &(i, j) in indices {
            let (a, b) = (bounds[i], bounds[j]);
            let mid = up_mul(a.mid, b.mid);
            let cross = up_mul(
                0.5,
                up_add(up_mul(a.offset, b.change), up_mul(b.offset, a.change)),
            );
            let change = up_add(
                up_add(up_mul(a.mid, b.change), up_mul(b.mid, a.change)),
                cross,
            );
            let offset = up_add(
                up_add(up_mul(a.mid, b.offset), up_mul(b.mid, a.offset)),
                up_add(up_mul(a.before, b.before), up_mul(a.after, b.after)),
            );
            mid_sum = up_add(mid_sum, mid);
            offset_sum = up_add(offset_sum, offset);
            change_max = change_max.max(change);
            cross_max = cross_max.max(cross);
        }
        let terms = up_add(
            up_mul(0.5, up_mul(offset_sum, change_max)),
            up_mul(mid_sum, cross_max),
        );
        let error = up_mul(self.roundoff_factor, up_mul(self.row_bound, terms));

        // Keep both represented values strictly inside the same f64 bin.
        // Bound each distance downwards, including at binade boundaries.
        let previous = work.hi.next_down();
        let following = work.hi.next_up();
        if !previous.is_finite() || !following.is_finite() {
            return None;
        }
        let lower = (0.5 * (work.hi - previous) + work.lo).next_down();
        let upper = (0.5 * (following - work.hi) - work.lo).next_down();
        (error < lower.min(upper)).then_some(work.hi)
    }
}

struct GeometryBounds {
    row_bound: f64,
    scale: f64,
    lower_exponent: i32,
}

impl GeometryBounds {
    fn new(law: &MembraneReduction) -> Option<Self> {
        let mut rows = [0.0; MAX_PAIRS];
        let (mut metric_bit, mut strain_bit) = (0, 0);
        let (mut metric_max, mut strain_max) = (1.0_f64, 1.0_f64);
        for facet in &law.facets {
            let a = &facet.a;
            if a.iter().any(|v| !v.is_finite()) || a[1] != a[3] || a[2] != a[6] || a[5] != a[7] {
                return None;
            }
            for &value in a {
                metric_bit = metric_bit.min(last_bit(value));
                metric_max = metric_max.max(value.abs());
            }
            let mut sums = [0.0; 3];
            for weights in &facet.strains {
                for (sum, &value) in sums.iter_mut().zip(weights) {
                    if !value.is_finite() {
                        return None;
                    }
                    strain_bit = strain_bit.min(last_bit(value));
                    strain_max = strain_max.max(value.abs());
                    *sum = up_add(*sum, value.abs());
                }
            }
            // Maximum row sum of Σ_f |S_f|ᵀ |A_f| |S_f| bounds the entire
            // absolute monomial expansion, including cancelled coefficients.
            for (row, weights) in rows.iter_mut().zip(&facet.strains) {
                let mut field = 0.0;
                for (i, value) in weights.iter().enumerate() {
                    for (j, &sum) in sums.iter().enumerate() {
                        field = up_add(field, up_mul(up_mul(value.abs(), a[3 * i + j].abs()), sum));
                    }
                }
                *row = up_add(*row, field);
            }
        }
        let row_bound = rows.into_iter().fold(0.0, f64::max);
        row_bound.is_finite().then_some(Self {
            row_bound,
            scale: up_mul(metric_max, up_mul(strain_max, strain_max)),
            lower_exponent: metric_bit + 2 * strain_bit - 2,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct IncrementBounds {
    mid: f64,
    before: f64,
    after: f64,
    change: f64,
    offset: f64,
}

impl IncrementBounds {
    fn new(input: ModalIncrement) -> Self {
        let magnitude = |value: Dd| up_add(value.hi.abs(), value.lo.abs());
        let before = magnitude(input.before);
        let after = magnitude(input.after);
        Self {
            mid: input.midpoint.hi.abs(),
            before,
            after,
            change: magnitude(input.change),
            offset: up_add(before, after),
        }
    }
}

fn up_add(a: f64, b: f64) -> f64 {
    (a + b).next_up()
}
fn up_mul(a: f64, b: f64) -> f64 {
    (a * b).next_up()
}

// Least set bit of the magnitude. Zero imposes no restriction on the lattice.
fn last_bit(value: f64) -> i32 {
    let bits = value.to_bits() & 0x7fff_ffff_ffff_ffff;
    if bits == 0 {
        return 0;
    }
    let exponent = (bits >> 52) as i32;
    let fraction = bits & ((1 << 52) - 1);
    if exponent == 0 {
        -1074 + fraction.trailing_zeros() as i32
    } else {
        exponent - 1075 + (fraction | (1 << 52)).trailing_zeros() as i32
    }
}
