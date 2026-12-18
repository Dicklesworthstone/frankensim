//! Error-free transformations (EFT) — the exact building blocks of the
//! precision ladder (plan §6.1/§6.4). Relocated here (L0) from the fs-la
//! mixed-precision bead's original scope so BOTH consumers — fs-ivl's
//! double-double oracle and fs-la's iterative refinement — share one
//! implementation (recorded on beads 6ys.8 / 6ys.12).
//!
//! "Error-free" is literal: `two_sum(a, b)` returns `(s, e)` with
//! `s = fl(a + b)` and `s + e == a + b` EXACTLY (as real numbers), for any
//! finite inputs. These identities are bitwise-testable algebra, not
//! approximations — the G0 suite exploits that.
//!
//! Determinism: pure +,−,× and `mul_add`; cross-ISA bit-deterministic by
//! construction like everything else in this crate.

/// Knuth's TwoSum: `(s, e)` with `s = fl(a+b)` and `s + e = a + b` exactly.
/// No ordering precondition. 6 flops.
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Dekker's FastTwoSum: same contract as [`two_sum`] but REQUIRES
/// `|a| >= |b|` (or a = 0). 3 flops. Debug-asserted, not checked in
/// release — callers on hot paths own the precondition.
#[must_use]
pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    debug_assert!(
        a == 0.0 || b == 0.0 || a.abs() >= b.abs() || a.is_nan() || b.is_nan(),
        "quick_two_sum precondition |a| >= |b| violated: a={a}, b={b}"
    );
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// TwoProd via FMA: `(p, e)` with `p = fl(a·b)` and `p + e = a·b` exactly
/// (finite, non-overflowing inputs). 2 flops — the FMA IS the splitter
/// (no Dekker splitting needed on FrankenSim's baseline ISAs).
#[must_use]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = two_prod_tail(a, b, p);
    (p, e)
}

/// The tail `a·b − p` of a product, given `p = fl(a·b)`. Whenever nothing underflows it is exactly
/// representable, so every exact method gives the same bits: `mul_add` where the ISA has a fused
/// multiply-add. wasm32 has none (there `mul_add` is a call to compiler-builtins' software `fma`,
/// 614 wasm instructions with branches and a 128-bit multiply), so there Dekker's TwoProduct over
/// Veltkamp splits computes it, 17 flops inline, for operands well inside the range where that is
/// exact (|a|, |b| in [2^-500, 2^500], |p| at least 2^-860: no split overflows and no partial
/// product underflows). A zero factor (the other finite) makes the product exact, and then the
/// fused and the plain evaluation round the same exact sum, so there `a * b - p` is `mul_add`'s
/// value; subnormals, non-finite values and the extremes take `mul_add`. An exact zero tail is +0
/// either way (each sum's first term is a nonzero difference or +0).
#[inline]
#[must_use]
pub fn two_prod_tail(a: f64, b: f64, p: f64) -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        const LO: f64 = f64::from_bits((1023 - 500) << 52);
        const HI: f64 = f64::from_bits((1023 + 500) << 52);
        const P_LO: f64 = f64::from_bits((1023 - 860) << 52);
        let (x, y) = (a.abs(), b.abs());
        if x >= LO && x <= HI && y >= LO && y <= HI && p.abs() >= P_LO {
            return dekker_tail(a, b, p);
        }
        // (Zero factors are common: spatial vectors and matrices are often sparse.)
        if (x == 0.0 && y <= f64::MAX) || (y == 0.0 && x <= f64::MAX) {
            return a * b - p;
        }
    }
    a.mul_add(b, -p)
}

/// Dekker's TwoProduct tail `a·b − p` over Veltkamp splits, exact for |a|, |b| in [2^-500, 2^500]
/// and |p| at least 2^-860 (see [`two_prod_tail`]).
#[inline]
fn dekker_tail(a: f64, b: f64, p: f64) -> f64 {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let t = SPLIT * a;
    let ah = t - (t - a);
    let al = a - ah;
    let t = SPLIT * b;
    let bh = t - (t - b);
    let bl = b - bh;
    ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

/// `a·b + c` rounded once: bit for bit `a.mul_add(b, c)`, which it is where the ISA has a fused
/// multiply-add. wasm32 has none (there `mul_add` is compiler-builtins' software `fma`, about 600
/// wasm instructions with branches and a 128-bit multiply), so there [`fused_mul_add_emulated`]
/// computes it inline for operands in its range.
#[inline]
#[must_use]
pub fn fused_mul_add(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(z) = fused_mul_add_emulated(a, b, c) {
            return z;
        }
    }
    a.mul_add(b, c)
}

/// The emulation behind [`fused_mul_add`] on wasm32 (compiled everywhere, so it is tested against
/// hardware FMA): `Some(a·b + c rounded to nearest once)`, or `None` for operands outside its
/// range. Boldo and Melquiond's algorithm ("Emulation of FMA and correctly rounded sums: proved
/// algorithms using rounding to odd", IEEE Transactions on Computers 57(4), 2008), in plain f64
/// arithmetic: the product exactly as `p + e` (Dekker, see [`two_prod_tail`]), the sum `c + p`
/// exactly as `th + tl` (Knuth's TwoSum), `v = tl + e` rounded to odd, then `th + v` rounded to
/// nearest, which is `a·b + c` correctly rounded when nothing underflows or overflows. Rounding to
/// odd is rounding to nearest with the exact error (TwoSum again), corrected one unit toward the
/// exact sum when inexact and even (adjacent floats alternate in parity, so the neighbor toward the
/// exact sum is then the odd one). In range: |a|, |b| in [2^-500, 2^500] with |a·b| at least 2^-860
/// (the exact product), and `c` zero or of magnitude in [2^-900, 2^1000] (no sum overflows); a zero
/// factor with the others finite makes the product exact, and then the fused and the plain
/// evaluation agree (`a * b + c`).
#[inline]
#[must_use]
pub fn fused_mul_add_emulated(a: f64, b: f64, c: f64) -> Option<f64> {
    const LO: f64 = f64::from_bits((1023 - 500) << 52);
    const HI: f64 = f64::from_bits((1023 + 500) << 52);
    const P_LO: f64 = f64::from_bits((1023 - 860) << 52);
    const C_LO: f64 = f64::from_bits((1023 - 900) << 52);
    const C_HI: f64 = f64::from_bits((1023 + 1000) << 52);
    let (x, y, w) = (a.abs(), b.abs(), c.abs());
    let p = a * b;
    let factors_in_range = x >= LO && x <= HI && y >= LO && y <= HI && p.abs() >= P_LO;
    if !(factors_in_range && (w == 0.0 || (w >= C_LO && w <= C_HI))) {
        if ((x == 0.0 && y <= f64::MAX) || (y == 0.0 && x <= f64::MAX)) && w <= f64::MAX {
            return Some(p + c);
        }
        return None;
    }
    let e = dekker_tail(a, b, p);
    let th = c + p;
    let virt = th - c;
    let tl = (c - (th - virt)) + (p - virt);
    let s = tl + e;
    if s.to_bits() & TAIL_MASK != 0 {
        return Some(th + s);
    }
    let virt = s - tl;
    let err = (tl - (s - virt)) + (e - virt);
    let v = if err != 0.0 && s.to_bits() & 1 == 0 {
        // (`s` is nonzero: a nonzero exact sum of two floats never rounds to zero.)
        if (err > 0.0) == (s > 0.0) {
            f64::from_bits(s.to_bits() + 1)
        } else {
            f64::from_bits(s.to_bits() - 1)
        }
    } else {
        s
    };
    Some(th + v)
}

// Only a midpoint of the final addition can need rounding to odd.
// If tl == 0 then tl + e is exact. Otherwise |p| <= 2|th| by Sterbenz
// (closer cancellation would be exact). So |tl + e| <= 3 ulps of th.
// Within this range each midpoint offset from th is a multiple of a
// quarter ulp, including at a binade boundary. These offsets are exactly
// representable: rounding tl + e to nearest can land on one but cannot
// cross it. All have at most four significant bits, so any set bit in
// the low 48 fraction bits of s rules them out.
const TAIL_MASK: u64 = 0x0000_ffff_ffff_ffff;

/// Add a scaled vector in place, rounding each element once as in [`fused_mul_add`].
///
/// # Panics
/// Panics if the slices have different lengths.
#[inline]
pub fn fused_axpy(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "fused_axpy length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (x, y) = {
        let (pairs, rest) = x.as_chunks::<2>();
        let (outputs, tail) = y.as_chunks_mut::<2>();
        wasm_axpy_pairs(a, pairs, outputs);
        (rest, tail)
    };
    for (&b, c) in x.iter().zip(y) {
        *c = fused_mul_add(a, b, *c);
    }
}

// Vector form of fused_mul_add_emulated. No relaxed SIMD: a multiply followed
// by an add may round twice. Use a conservative subset of the scalar domain
// so nonzero products are at least 2^-800. Keep partially active pairs
// on SIMD. Exceptional pairs take the same scalar path as the odd tail.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn wasm_axpy_pairs(a: f64, x: &[[f64; 2]], y: &mut [[f64; 2]]) {
    use core::arch::wasm32::{
        f64x2, f64x2_abs, f64x2_add as add, f64x2_eq, f64x2_extract_lane, f64x2_ge, f64x2_le,
        f64x2_mul as mul, f64x2_ne, f64x2_splat as splat, f64x2_sub as sub, i64x2_add,
        i64x2_all_true, i64x2_eq, i64x2_shr, i64x2_splat, v128_and, v128_bitselect, v128_or,
        v128_xor,
    };
    const LO: f64 = f64::from_bits((1023 - 400) << 52);
    const HI: f64 = f64::from_bits((1023 + 400) << 52);
    let in_range = |v| {
        let w = f64x2_abs(v);
        v128_and(f64x2_ge(w, splat(LO)), f64x2_le(w, splat(HI)))
    };
    let split = |v| {
        let t = mul(splat(134_217_729.0), v);
        let hi = sub(t, sub(t, v));
        (hi, sub(v, hi))
    };
    let sum = |u, v| {
        let s = add(u, v);
        let b = sub(s, u);
        (s, add(sub(u, sub(s, b)), sub(v, b)))
    };
    let factor = splat(a);
    let valid = in_range(factor);
    let (ah, al) = split(factor);
    for (&[x0, x1], dst) in x.iter().zip(y) {
        let b = f64x2(x0, x1);
        let c = f64x2(dst[0], dst[1]);
        let b_ok = in_range(b);
        let c_ok = in_range(c);
        let both = v128_and(b_ok, c_ok);
        if !i64x2_all_true(v128_and(valid, both)) {
            let zero_b = f64x2_eq(b, splat(0.0));
            let zero_c = f64x2_eq(c, splat(0.0));
            let safe = v128_and(v128_or(b_ok, zero_b), v128_or(c_ok, zero_c));
            if !i64x2_all_true(v128_and(valid, safe)) {
                dst[0] = fused_mul_add(a, x0, dst[0]);
                dst[1] = fused_mul_add(a, x1, dst[1]);
                continue;
            }
            // A zero factor makes the product exact. With a zero addend
            // the in-range product rounds once and cannot underflow.
            if i64x2_all_true(v128_or(zero_b, zero_c)) {
                let z = add(mul(factor, b), c);
                *dst = [f64x2_extract_lane::<0>(z), f64x2_extract_lane::<1>(z)];
                continue;
            }
        }
        let (bh, bl) = split(b);
        let p = mul(factor, b);
        let e = add(sub(mul(ah, bh), p), mul(ah, bl));
        let e = add(add(e, mul(al, bh)), mul(al, bl));
        let (th, tl) = sum(c, p);
        let s = add(tl, e);
        // As in fused_mul_add_emulated. A zero sum is exact too.
        let low = v128_and(s, i64x2_splat(TAIL_MASK as i64));
        let v = if i64x2_all_true(v128_or(low, f64x2_eq(s, splat(0.0)))) {
            s
        } else {
            let (_, err) = sum(tl, e);
            let one = i64x2_splat(1);
            let even = i64x2_eq(v128_and(s, one), i64x2_splat(0));
            let adjust = v128_and(even, f64x2_ne(err, splat(0.0)));
            let step = v128_or(one, i64x2_shr(v128_xor(s, err), 63));
            i64x2_add(s, v128_and(adjust, step))
        };
        let z = add(th, v);
        // The zero lane already has the right answer. An extra +0
        // correction could turn (-0) + (-0) into +0.
        let z = v128_bitselect(z, th, both);
        *dst = [f64x2_extract_lane::<0>(z), f64x2_extract_lane::<1>(z)];
    }
}

/// The platform hypotenuse, avoiding software FMA in the normal Wasm range.
/// Native calls and undecided roundings use `f64::hypot`. For a common
/// cross-platform algorithm use [`crate::det::hypot`] instead.
#[inline]
#[must_use]
pub fn hypot(x: f64, y: f64) -> f64 {
    #[cfg(target_arch = "wasm32")]
    if let Some(h) = nearest_norm(x, y) {
        return h;
    }
    x.hypot(y)
}

// Certify the nearest norm from the squared residual. In this range all
// three squares have exact Dekker tails and sum - hh is exact by Sterbenz.
// With u = 2^-53, the tails and sum rounding each have magnitude <= 2u h²,
// and |sum - hh| <= 4u h². The four additions forming r therefore cost
// < 64u² h² in total. For a non-binade-boundary h the squared distances
// to its rounding boundaries differ from h*spacing by spacing²/4. The
// guard covers both errors since u*h <= spacing <= 2u*h. Beyond either
// boundary, |r| < 2*edge still cannot reach the next midpoint (at least
// 1.25 spacings away, even across a binade). Defer ambiguous cases.
#[cfg(any(test, target_arch = "wasm32"))]
#[inline]
fn nearest_norm(x: f64, y: f64) -> Option<f64> {
    const LO: f64 = f64::from_bits((1023 - 400) << 52);
    const HI: f64 = f64::from_bits((1023 + 400) << 52);
    if !(LO..=HI).contains(&x.abs()) || !(LO..=HI).contains(&y.abs()) {
        return None;
    }
    let xx = x * x;
    let yy = y * y;
    let (sum, tail) = two_sum(xx, yy);
    let h = sum.sqrt();
    let hh = h * h;
    let low = (dekker_tail(x, x, xx) + dekker_tail(y, y, yy)) - dekker_tail(h, h, hh);
    let r = (sum - hh) + (tail + low);
    let bits = h.to_bits();
    let exponent = bits & (0x7ff_u64 << 52);
    let spacing = f64::from_bits(exponent - (52_u64 << 52));
    let edge = h * spacing;
    let guard = edge * (64.0 * f64::EPSILON);
    if bits == exponent || (r.abs() - edge).abs() <= guard {
        None
    } else if r.abs() < edge {
        Some(h)
    } else if r.abs() < 2.0 * edge {
        Some(if r < 0.0 { h.next_down() } else { h.next_up() })
    } else {
        None
    }
}

/// An unevaluated compensated floating-point pair `sum + err` produced by
/// Ogita-Rump-Oishi (`Sum2` / `Dot2`) error-free transformations.
///
/// The pair preserves ~106 bits of working precision across partial reductions
/// and can be merged deterministically in a canonical index-ordered binary
/// reduction tree via [`merge_compensated_tree`] without losing worker-count
/// or cross-ISA bit-identity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompensatedPair {
    /// Leading binary64 accumulator.
    pub sum: f64,
    /// Trailing rounding-error accumulator.
    pub err: f64,
}

impl CompensatedPair {
    /// Additive identity `(0.0, 0.0)`.
    pub const ZERO: Self = Self { sum: 0.0, err: 0.0 };

    /// Lift a single scalar with zero rounding residual.
    #[inline]
    #[must_use]
    pub const fn from_scalar(value: f64) -> Self {
        Self {
            sum: value,
            err: 0.0,
        }
    }

    /// Accumulate one scalar via Knuth's [`two_sum`] (Ogita-Rump-Oishi `Sum2`
    /// step).
    ///
    /// Non-finite inputs fall back to plain IEEE addition so `inf + finite`
    /// stays `inf` instead of producing `NaN` from `inf - inf` inside
    /// `two_sum`.
    #[inline]
    #[must_use]
    pub fn add_scalar(self, value: f64) -> Self {
        if !(self.sum.is_finite() && self.err.is_finite() && value.is_finite()) {
            return Self {
                sum: (self.sum + self.err) + value,
                err: 0.0,
            };
        }
        let (s, q) = two_sum(self.sum, value);
        if !s.is_finite() {
            return Self { sum: s, err: 0.0 };
        }
        Self {
            sum: s,
            err: self.err + q,
        }
    }

    /// Merge two compensated pairs using error-free transformations,
    /// preserving double-double residual precision across binary tree levels.
    ///
    /// Built exclusively from IEEE `+, -` via [`two_sum`], so identical tree
    /// topologies produce bit-identical results across x86-64, aarch64, and
    /// wasm32.
    #[inline]
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        if !(self.sum.is_finite()
            && self.err.is_finite()
            && other.sum.is_finite()
            && other.err.is_finite())
        {
            return Self {
                sum: (self.sum + self.err) + (other.sum + other.err),
                err: 0.0,
            };
        }
        let (s_hi, s_lo) = two_sum(self.sum, other.sum);
        if !s_hi.is_finite() {
            return Self {
                sum: s_hi,
                err: 0.0,
            };
        }
        let (e_hi, e_lo) = two_sum(self.err, other.err);
        let (c, d) = two_sum(s_hi, s_lo + e_hi);
        let (hi, lo) = two_sum(c, d + e_lo);
        if !hi.is_finite() {
            return Self { sum: hi, err: 0.0 };
        }
        Self { sum: hi, err: lo }
    }

    /// Collapse the unevaluated pair `sum + err` into a single `f64`.
    #[inline]
    #[must_use]
    pub fn finalize(self) -> f64 {
        self.sum + self.err
    }
}

/// Ogita-Rump-Oishi (2005, Algorithm 4.3 `Sum2`) compensated summation
/// returning the unevaluated [`CompensatedPair`].
#[must_use]
pub fn sum2_pair(values: &[f64]) -> CompensatedPair {
    let Some((&first, rest)) = values.split_first() else {
        return CompensatedPair::ZERO;
    };
    let mut acc = CompensatedPair::from_scalar(first);
    for &x in rest {
        acc = acc.add_scalar(x);
    }
    acc
}

/// Ogita-Rump-Oishi (2005, Algorithm 4.3 `Sum2`) compensated summation
/// finalized to `f64`.
#[inline]
#[must_use]
pub fn sum2(values: &[f64]) -> f64 {
    sum2_pair(values).finalize()
}

/// Ogita-Rump-Oishi (2005, Algorithm 5.3 `Dot2`) compensated inner product
/// returning the unevaluated [`CompensatedPair`].
///
/// Uses [`two_prod`] (hardware FMA on native targets, exact Dekker-Veltkamp
/// split on wasm32) and [`two_sum`], so results are cross-ISA bit-identical
/// across all finite non-overflowing inputs.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot2_pair(a: &[f64], b: &[f64]) -> CompensatedPair {
    assert_eq!(a.len(), b.len(), "dot2_pair slice length mismatch");
    let Some(((&a0, a_rest), (&b0, b_rest))) = a.split_first().zip(b.split_first()) else {
        return CompensatedPair::ZERO;
    };
    let mut p = a0 * b0;
    let mut s = if a0.is_finite() && b0.is_finite() && p.is_finite() {
        two_prod_tail(a0, b0, p)
    } else {
        0.0
    };
    for (&x, &y) in a_rest.iter().zip(b_rest) {
        let h = x * y;
        if !(p.is_finite() && s.is_finite() && x.is_finite() && y.is_finite() && h.is_finite()) {
            p = (p + s) + h;
            s = 0.0;
            continue;
        }
        let r = two_prod_tail(x, y, h);
        let (p_next, q) = two_sum(p, h);
        if !p_next.is_finite() {
            p = p_next;
            s = 0.0;
            continue;
        }
        p = p_next;
        s += q + r;
    }
    CompensatedPair { sum: p, err: s }
}

/// Ogita-Rump-Oishi (2005, Algorithm 5.3 `Dot2`) compensated inner product
/// finalized to `f64`.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[inline]
#[must_use]
pub fn dot2(a: &[f64], b: &[f64]) -> f64 {
    dot2_pair(a, b).finalize()
}

/// Deterministically merge index-ordered partial [`CompensatedPair`] outputs
/// using a canonical left-complete binary tree.
///
/// The tree split point is `partials.len().next_power_of_two() / 2` — a pure
/// function of the logical tile count, completely independent of thread count,
/// scheduling order, or dynamic work-stealing. Zero heap allocation; recursion
/// depth is `ceil(log2(partials.len()))`.
#[must_use]
pub fn merge_compensated_tree(partials: &[CompensatedPair]) -> CompensatedPair {
    match partials {
        [] => CompensatedPair::ZERO,
        [only] => *only,
        [left, right] => left.merge(*right),
        _ => {
            let mid = partials.len().next_power_of_two() / 2;
            let (lo, hi) = partials.split_at(mid);
            merge_compensated_tree(lo).merge(merge_compensated_tree(hi))
        }
    }
}

fn reduce_tiles_tree<F>(tile_count: usize, tile_offset: usize, eval_tile: &F) -> CompensatedPair
where
    F: Fn(usize) -> CompensatedPair,
{
    match tile_count {
        0 => CompensatedPair::ZERO,
        1 => eval_tile(tile_offset),
        2 => eval_tile(tile_offset).merge(eval_tile(tile_offset + 1)),
        _ => {
            let mid = tile_count.next_power_of_two() / 2;
            reduce_tiles_tree(mid, tile_offset, eval_tile).merge(reduce_tiles_tree(
                tile_count - mid,
                tile_offset + mid,
                eval_tile,
            ))
        }
    }
}

/// Canonical index-ordered Ogita-Rump-Oishi compensated tree reduction over
/// `values` partitioned into fixed `leaf_size` tiles, returning the unevaluated
/// [`CompensatedPair`].
///
/// Matches a parallel execution that evaluates [`sum2_pair`] on each
/// `leaf_size` tile in arbitrary worker order and combines the index-ordered
/// tile outputs with [`merge_compensated_tree`] **bit-for-bit**.
///
/// # Panics
/// Panics if `leaf_size == 0`.
#[must_use]
pub fn compensated_tree_sum_pair(values: &[f64], leaf_size: usize) -> CompensatedPair {
    assert!(
        leaf_size > 0,
        "compensated_tree_sum_pair requires leaf_size > 0"
    );
    if values.is_empty() {
        return CompensatedPair::ZERO;
    }
    let tile_count = values.len().div_ceil(leaf_size);
    reduce_tiles_tree(tile_count, 0, &|tile| {
        let start = tile * leaf_size;
        let end = (start + leaf_size).min(values.len());
        sum2_pair(&values[start..end])
    })
}

/// Canonical index-ordered Ogita-Rump-Oishi compensated tree sum finalized to
/// `f64`.
///
/// # Panics
/// Panics if `leaf_size == 0`.
#[inline]
#[must_use]
pub fn compensated_tree_sum(values: &[f64], leaf_size: usize) -> f64 {
    compensated_tree_sum_pair(values, leaf_size).finalize()
}

/// Canonical index-ordered Ogita-Rump-Oishi compensated tree inner product over
/// `(a, b)` partitioned into fixed `leaf_size` tiles, returning the unevaluated
/// [`CompensatedPair`].
///
/// Matches a parallel execution that evaluates [`dot2_pair`] on each
/// `leaf_size` tile in arbitrary worker order and combines the index-ordered
/// tile outputs with [`merge_compensated_tree`] **bit-for-bit**.
///
/// # Panics
/// Panics if `a.len() != b.len()` or `leaf_size == 0`.
#[must_use]
pub fn compensated_tree_dot_pair(a: &[f64], b: &[f64], leaf_size: usize) -> CompensatedPair {
    assert_eq!(
        a.len(),
        b.len(),
        "compensated_tree_dot_pair length mismatch"
    );
    assert!(
        leaf_size > 0,
        "compensated_tree_dot_pair requires leaf_size > 0"
    );
    if a.is_empty() {
        return CompensatedPair::ZERO;
    }
    let tile_count = a.len().div_ceil(leaf_size);
    reduce_tiles_tree(tile_count, 0, &|tile| {
        let start = tile * leaf_size;
        let end = (start + leaf_size).min(a.len());
        dot2_pair(&a[start..end], &b[start..end])
    })
}

/// Canonical index-ordered Ogita-Rump-Oishi compensated tree inner product
/// finalized to `f64`.
///
/// # Panics
/// Panics if `a.len() != b.len()` or `leaf_size == 0`.
#[inline]
#[must_use]
pub fn compensated_tree_dot(a: &[f64], b: &[f64], leaf_size: usize) -> f64 {
    compensated_tree_dot_pair(a, b, leaf_size).finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / (1u64 << 53) as f64 - 0.5
    }

    /// The EFT identity is EXACT — verify with dd-style reconstruction over
    /// scale-mixed random pairs, plus the classic adversarial cases.
    #[test]
    fn two_sum_identity_is_exact() {
        let mut seed = 0xEF7_u64;
        for _ in 0..100_000 {
            let scale_a = f64::exp2(f64::from((seed % 80) as u32) - 40.0);
            let a = lcg(&mut seed) * scale_a;
            let b = lcg(&mut seed);
            let (s, e) = two_sum(a, b);
            // Exactness check without higher precision: s+e must equal a+b
            // as an UNEVALUATED pair. Reconstruct by subtracting exactly:
            // two_sum(s, e) must return (s, e) itself (already normalized),
            // and s must equal fl(a+b).
            assert_eq!(s.to_bits(), (a + b).to_bits());
            let (s2, e2) = two_sum(s, e);
            assert_eq!(s2.to_bits(), s.to_bits(), "not normalized at a={a}, b={b}");
            assert_eq!(e2.to_bits(), e.to_bits());
            // And the error term is genuinely the rounding error: for cases
            // where the sum is exact, e must be exactly zero.
            let (s3, e3) = two_sum(a, a); // 2a is exact (no rounding)
            assert_eq!(s3.to_bits(), (2.0 * a).to_bits());
            assert_eq!(e3.to_bits(), 0.0f64.to_bits(), "2a is exact; e must be 0");
        }
        // Catastrophic-cancellation classic: (1e16 + 1) - 1e16.
        let (s, e) = two_sum(1e16, 1.0);
        assert_eq!(s.to_bits(), 1e16f64.to_bits(), "1.0 is absorbed");
        assert_eq!(
            e.to_bits(),
            1.0f64.to_bits(),
            "two_sum must recover the absorbed 1.0 exactly"
        );
    }

    #[test]
    fn quick_two_sum_matches_two_sum_when_ordered() {
        let mut seed = 0xFA57_u64;
        for _ in 0..100_000 {
            let x = lcg(&mut seed) * 1e8;
            let y = lcg(&mut seed);
            let (a, b) = if x.abs() >= y.abs() { (x, y) } else { (y, x) };
            let (s1, e1) = two_sum(a, b);
            let (s2, e2) = quick_two_sum(a, b);
            assert_eq!(s1.to_bits(), s2.to_bits());
            assert_eq!(e1.to_bits(), e2.to_bits(), "at a={a}, b={b}");
        }
    }

    #[test]
    fn two_prod_identity_is_exact() {
        let mut seed = 0x920D_u64;
        for _ in 0..100_000 {
            let a = lcg(&mut seed) * 1e5;
            let b = lcg(&mut seed) * 1e-3;
            let (p, e) = two_prod(a, b);
            assert_eq!(p.to_bits(), (a * b).to_bits());
            // fma(a, b, -p) is BY DEFINITION the single-rounding residual;
            // verify the reconstruction is normalized and that exact products
            // give e = 0.
            let (p2, e2) = two_sum(p, e);
            assert_eq!(p2.to_bits(), p.to_bits());
            assert_eq!(e2.to_bits(), e.to_bits());
        }
        // Exact product: powers of two.
        let (p, e) = two_prod(3.0, 0.5);
        assert_eq!(p.to_bits(), 1.5f64.to_bits());
        assert_eq!(e.to_bits(), 0.0f64.to_bits());
        // Inexact product with known residual: (1 + 2^-52)² = 1 + 2^-51 +
        // 2^-104; the tail 2^-104 cannot fit and is exactly the residual.
        let x = 1.0 + f64::EPSILON;
        let (_, e) = two_prod(x, x);
        assert_eq!(
            e.to_bits(),
            (f64::EPSILON * f64::EPSILON).to_bits(),
            "residual of (1+2^-52)^2 is 2^-104"
        );
    }

    /// A random float: random sign and 52-bit significand, binary exponent uniform in `exponents`.
    fn random_float(bits: u64, exponents: core::ops::RangeInclusive<i64>) -> f64 {
        let span = (exponents.end() - exponents.start() + 1) as u64;
        let exponent = exponents.start() + ((bits >> 52) % span) as i64;
        let sign = (bits >> 63) << 63;
        f64::from_bits(sign | (((exponent + 1023) as u64) << 52) | (bits & ((1_u64 << 52) - 1)))
    }

    #[test]
    fn fused_axpy_keeps_the_product_tail_just_above_a_midpoint() {
        // a*b is 10141204801825835212138267074345 / 2^104 ulps of c,
        // just over half. The wasm32 compiler helper rounds this triple
        // down on the pinned toolchain, so use the exact integer result.
        let a = f64::from_bits(0x4444_5ab1_494a_4b4e);
        let b = f64::from_bits(0x4249_2788_b84e_1d5e);
        let c = f64::from_bits(0x49fc_9edb_7f3a_fdc0);
        let expected = f64::from_bits(c.to_bits() + 1);
        let mut y = [c, -c, c];
        fused_axpy(a, &[b, -b, b], &mut y);
        assert_eq!(
            y.map(f64::to_bits),
            [expected, -expected, expected].map(f64::to_bits)
        );
    }

    #[test]
    fn norm_certificates_bracket_the_exact_integer_sum_of_squares() {
        // All adjacent floats times 256 are integers for these inputs.
        // Compare squared midpoints in u128, independent of libm.
        let mut state = 71_u64;
        let mut integer = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            u128::from((state >> 11) | (1 << 46))
        };
        let mut certified = 0;
        for _ in 0..100_000 {
            let (x, y) = (integer(), integer());
            let Some(h) = nearest_norm(x as f64, y as f64) else {
                continue;
            };
            let scaled = |v: f64| (v * 256.0) as u128;
            let exact = (x * x + y * y) * 512 * 512;
            assert!((scaled(h.next_down()) + scaled(h)).pow(2) < exact);
            assert!(exact < (scaled(h) + scaled(h.next_up())).pow(2));
            certified += 1;
        }
        assert!(certified > 99_000);
        // 5k is an odd integer in a binade of spacing two. Both legs
        // of this Pythagorean triple are exactly representable.
        let k = ((1_u64 << 51) - 1) as f64;
        assert_eq!(nearest_norm(3.0 * k, 4.0 * k), None);
        for x in [0.0, f64::MIN_POSITIVE, f64::MAX, f64::INFINITY, f64::NAN] {
            assert_eq!(nearest_norm(x, 1.0), None);
            assert_eq!(nearest_norm(1.0, x), None);
        }
    }

    #[test]
    fn fused_rounding_resolves_both_sides_of_a_midpoint() {
        let eps = f64::EPSILON;
        let a = 1.0 + eps;
        let odd = 1.0 + eps;
        let below = 1.0 - eps / 2.0;
        // (1+eps)(1-eps) is just below one. Adding half an ulp
        // times this product must leave the odd significand alone.
        // (1+eps)(1-eps/2) is just above one. Subtracting a quarter
        // ulp times this product must cross the midpoint below one.
        let x = (1.0 - eps) * (eps / 2.0);
        let y = -below * (eps / 4.0);
        let inputs = [x, y, -y, -x, x];
        let mut values = [odd, 1.0, -1.0, -odd, odd];
        let expected = [odd, below, -below, -odd, odd].map(f64::to_bits);
        for i in 0..values.len() {
            assert_eq!(
                fused_mul_add_emulated(a, inputs[i], values[i]).map(f64::to_bits),
                Some(expected[i])
            );
        }
        fused_axpy(a, &inputs, &mut values);
        assert_eq!(values.map(f64::to_bits), expected);
    }

    #[test]
    fn fused_axpy_mixes_signed_zeros_with_a_rounded_product() {
        let a = 1.0 + f64::EPSILON;
        let b = 1.0 - f64::EPSILON;
        for (x, c) in [(0.0, -0.0), (-0.0, -0.0), (b, -0.0), (-b, 0.0)] {
            let input = [x, b, b, x, -0.0, x];
            let mut y = [c, -1.0, -1.0, c, -0.0, c];
            let expected = std::array::from_fn(|i| a.mul_add(input[i], y[i]).to_bits());
            fused_axpy(a, &input, &mut y);
            assert_eq!(y.map(f64::to_bits), expected);
        }
    }

    #[test]
    fn fused_axpy_matches_single_rounding_on_pairs_and_tail() {
        let lo = f64::from_bits((1023 - 400) << 52);
        let hi = f64::from_bits((1023 + 400) << 52);
        let tiny = f64::from_bits(1);
        let eps = f64::EPSILON;
        let x = [1.0 - eps, -1.0 + eps, lo, -hi, tiny, 0.0, -0.0, 1.0, -1.0];
        let initial = [-1.0, 1.0, -lo, hi, tiny, -0.0, -0.0, tiny, 1.0];
        for a in [1.0 + eps, -1.0, lo, hi, -0.0, tiny, f64::MAX] {
            for n in 0..=x.len() {
                let mut y = initial;
                fused_axpy(a, &x[..n], &mut y[..n]);
                for i in 0..x.len() {
                    let want = if i < n {
                        a.mul_add(x[i], initial[i])
                    } else {
                        initial[i]
                    };
                    assert_eq!(y[i].to_bits(), want.to_bits(), "a={a:e}, n={n}, i={i}");
                }
            }
        }
    }

    /// `fused_mul_add_emulated` (wasm32's `fused_mul_add`) is the hardware FMA bit for bit wherever
    /// it answers: random operands over its whole range, sums that nearly cancel, products that
    /// land next to half a unit of `c` (where `c + a·b` is close to a rounding midpoint and the
    /// product's tail decides it), and the trig cores' shapes.
    #[test]
    fn emulated_fma_matches_hardware_fma() {
        let mut state = 0x243f_6a88_85a3_08d3_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0_u64;
        let mut check = |a: f64, b: f64, c: f64| {
            if let Some(z) = fused_mul_add_emulated(a, b, c) {
                assert_eq!(
                    z.to_bits(),
                    a.mul_add(b, c).to_bits(),
                    "fma({a:e}, {b:e}, {c:e})"
                );
                checked += 1;
            }
        };
        for _ in 0..1_000_000 {
            let a = random_float(next(), -520..=520);
            let b = random_float(next(), -520..=520);
            let c = random_float(next(), -920..=1010);
            check(a, b, c);
            check(a, b, 0.0);
            // Near cancellation: `c` within a few units of `-a·b`.
            let p = a * b;
            let k = (next() % 9) as i64 - 4;
            check(a, b, -f64::from_bits((p.to_bits() as i64 + k) as u64));
            // `a·b` within a few units of half a unit of `c` (the product's tail decides the
            // rounding of the sum).
            let c = random_float(next(), -300..=300);
            let half_unit = f64::from_bits(((c.to_bits() >> 52) & 0x7ff).saturating_sub(53) << 52);
            let a = random_float(next(), -20..=20).abs();
            let b0 = half_unit / a;
            let b = f64::from_bits((b0.to_bits() as i64 + (next() % 5) as i64 - 2) as u64);
            let b = if next() & 1 == 0 { b } else { -b };
            check(a, b, c);
            // The trig cores' shapes: z = r² in [0, (π/4)²], polynomial values, Taylor constants
            // and reductions.
            let r = (next() >> 11) as f64 * (core::f64::consts::FRAC_PI_4 / (1_u64 << 53) as f64);
            let z = r * r;
            check(z, random_float(next(), -45..=-2), 1.0 / 5_040.0);
            check(-(z * r), random_float(next(), -3..=-2).abs(), r);
            let j = ((next() % 1_000_000) as f64).max(1.0);
            check(
                -j,
                f64::from_bits(0x3FF9_21FB_5440_0000),
                j * core::f64::consts::FRAC_PI_2 + r,
            );
        }
        assert!(checked > 6_000_000, "only {checked} emulated");
    }

    /// `two_prod_tail`'s wasm32 zero-factor branch: with a zero factor and the other finite, `a * b
    /// - p` is the fused `mul_add(a, b, -p)` bit for bit, for any `p` (checked here against the
    /// hardware FMA).
    #[test]
    fn zero_factor_tail_is_the_plain_difference() {
        let mut seed = 0x0ddc_0ffe_e_u64;
        let mut values = vec![
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            1.0,
            -1.0,
            f64::MAX,
            -f64::MAX,
            f64::EPSILON,
        ];
        for _ in 0..200 {
            values.push(lcg(&mut seed) * 1.0e3);
            values.push(lcg(&mut seed) * 1.0e-300);
        }
        for zero in [0.0, -0.0] {
            for &other in &values {
                for p in values
                    .iter()
                    .copied()
                    .chain([zero * other, -(zero * other)])
                {
                    for (a, b) in [(zero, other), (other, zero)] {
                        assert_eq!(
                            (a * b - p).to_bits(),
                            a.mul_add(b, -p).to_bits(),
                            "a {a:e} b {b:e} p {p:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sum2_recovers_catastrophic_cancellation() {
        // 1e16 absorbs 1.0 completely in naive f64 summation, returning 0.0
        // after cancelling with -1e16. Sum2 must recover the exact count.
        let mut values = Vec::with_capacity(202);
        values.push(1.0e16);
        for _ in 0..200 {
            values.push(1.0);
        }
        values.push(-1.0e16);
        let naive: f64 = values.iter().sum();
        assert_eq!(naive, 0.0, "naive sum loses the small terms");
        assert_eq!(sum2(&values).to_bits(), 200.0_f64.to_bits());
        for leaf in [1, 3, 7, 16, 64, 256] {
            assert_eq!(
                compensated_tree_sum(&values, leaf).to_bits(),
                200.0_f64.to_bits(),
                "compensated_tree_sum must recover 200.0 for leaf_size={leaf}"
            );
        }
    }

    #[test]
    fn dot2_recovers_ill_conditioned_inner_product() {
        // Classic Ogita-Rump-Oishi ill-conditioned dot product:
        // (1e8 * 1e8) + sum_{k=1..=100}(1.0 * 0.25) + (-1e8 * 1e8) = 25.0.
        let mut a = Vec::with_capacity(102);
        let mut b = Vec::with_capacity(102);
        a.push(1.0e8);
        b.push(1.0e8);
        for _ in 0..100 {
            a.push(1.0);
            b.push(0.25);
        }
        a.push(-1.0e8);
        b.push(1.0e8);
        let naive: f64 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
        assert_eq!(naive, 0.0, "naive dot loses the 25.0 residual");
        assert_eq!(dot2(&a, &b).to_bits(), 25.0_f64.to_bits());
        for leaf in [1, 5, 16, 32, 128] {
            assert_eq!(
                compensated_tree_dot(&a, &b, leaf).to_bits(),
                25.0_f64.to_bits(),
                "compensated_tree_dot must recover 25.0 for leaf_size={leaf}"
            );
        }
    }

    #[test]
    fn merge_compensated_tree_matches_canonical_tree_sum_and_dot_bitwise() {
        let mut seed = 0x0617_4020_05_u64;
        for &n in &[0usize, 1, 2, 3, 4, 5, 7, 16, 63, 64, 65, 257, 1000] {
            let a: Vec<f64> = (0..n)
                .map(|i| {
                    let s = if i % 13 == 0 { 1.0e8 } else { 1.0 };
                    lcg(&mut seed) * s
                })
                .collect();
            let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed) * 1.0e2).collect();
            for &leaf in &[1usize, 4, 17, 64] {
                let sum_direct = compensated_tree_sum_pair(&a, leaf);
                let sum_tiles: Vec<CompensatedPair> = a.chunks(leaf).map(sum2_pair).collect();
                let sum_merged = merge_compensated_tree(&sum_tiles);
                assert_eq!(
                    sum_direct.sum.to_bits(),
                    sum_merged.sum.to_bits(),
                    "tree sum hi mismatch for n={n}, leaf={leaf}"
                );
                assert_eq!(
                    sum_direct.err.to_bits(),
                    sum_merged.err.to_bits(),
                    "tree sum lo mismatch for n={n}, leaf={leaf}"
                );

                let dot_direct = compensated_tree_dot_pair(&a, &b, leaf);
                let dot_tiles: Vec<CompensatedPair> = a
                    .chunks(leaf)
                    .zip(b.chunks(leaf))
                    .map(|(ca, cb)| dot2_pair(ca, cb))
                    .collect();
                let dot_merged = merge_compensated_tree(&dot_tiles);
                assert_eq!(
                    dot_direct.sum.to_bits(),
                    dot_merged.sum.to_bits(),
                    "tree dot hi mismatch for n={n}, leaf={leaf}"
                );
                assert_eq!(
                    dot_direct.err.to_bits(),
                    dot_merged.err.to_bits(),
                    "tree dot lo mismatch for n={n}, leaf={leaf}"
                );
            }
        }
    }

    #[test]
    fn compensated_reductions_preserve_non_finite_and_empty_edges() {
        assert_eq!(sum2(&[]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(dot2(&[], &[]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(compensated_tree_sum(&[], 8).to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            compensated_tree_dot(&[], &[], 8).to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            merge_compensated_tree(&[]).finalize().to_bits(),
            0.0_f64.to_bits()
        );

        // Infinity + finite must remain infinity (not NaN from inf - inf in two_sum).
        assert_eq!(sum2(&[f64::INFINITY, 1.0, 2.0]), f64::INFINITY);
        assert_eq!(sum2(&[1.0, f64::NEG_INFINITY, 2.0]), f64::NEG_INFINITY);
        assert_eq!(
            compensated_tree_sum(&[1.0, f64::INFINITY, 2.0, 3.0], 2),
            f64::INFINITY
        );
        assert!(sum2(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(sum2(&[1.0, f64::NAN, 2.0]).is_nan());
        assert_eq!(dot2(&[f64::INFINITY, 1.0], &[1.0, 2.0]), f64::INFINITY);
        assert!(dot2(&[f64::NAN, 1.0], &[1.0, 2.0]).is_nan());
    }
}
