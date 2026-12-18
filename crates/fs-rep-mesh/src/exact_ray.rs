//! EFT expansion-fallback exact-volume watertight ray-triangle intersector and
//! quantized-BVH monotone decoded-extrema AABB inflation (bead
//! `frankensim-physika-uplift-root-0vyf4.1`).
//!
//! Legacy [`crate::ray_triangle_watertight`] and [`crate::Bvh::raycast`] remain
//! completely untouched so existing golden fingerprints preserve exact behavior.
//! Callers opting into [`ray_triangle_exact_volume`],
//! [`ray_triangle_exact_volume_classified`], or [`Bvh::raycast_exact`] receive:
//!
//! - **Shared-edge bitwise antisymmetry:** [`signed_volume_exact`] canonicalizes
//!   `(x, y)` and `(z, w)` via lexicographical `f64::total_cmp` before any
//!   arithmetic so `signed_volume_exact(a, b, o, z, w).to_bits() ==
//!   (-signed_volume_exact(b, a, o, z, w)).to_bits()` holds unconditionally on
//!   both the fast path and the expansion fallback;
//! - **Exact sign under arbitrary cancellation & scale:** a fast floating-point
//!   filter handles >99.9% of queries without FMA contraction, falling back to a
//!   stack-only (`[f64; 192]`, 0 heap bytes) Shewchuk non-overlapping expansion
//!   over all 6 triple-product groups with two-factor independent power-of-two
//!   exponent scaling (`{x, y, o}` and `{z, w}` scaled independently into
//!   `[0.5, 1.0)`), keeping intermediates strictly normal even at mismatched
//!   extreme scales (`1e150` vs `1e-150`) and tiny coordinates (`1e-120`);
//! - **Zero-allocation watertight BVH traversal:** [`Bvh::raycast_exact`] pairs
//!   exact-volume triangle tests with 128-ULP conservative slab bounds (Ize 2013)
//!   and a fixed `[(u32, f64); 64]` stack;
//! - **Quantized-BVH extrema inflation:** [`encapsulate_decoded_extrema`] and
//!   [`Bvh::encapsulate_decoded_extrema`] widen every leaf by its decoded extrema
//!   and propagate bottom-up across any BVH node layout (DFS or van Emde Boas).

use crate::chart::{Bvh, BvhNode};
use crate::sah_bvh::{BvhFlatNode, BvhHit, BvhTraversalStats};
use crate::winding::Soup;
use core::cmp::Ordering;
use fs_geom::{Aabb, Point3, Vec3};
use fs_math::eft::{two_prod, two_sum};

/// Fixed stack expansion buffer capacity.
///
/// The 6 triple-product groups expand to `6 * 6 = 36` scalar triples, each
/// contributing at most 4 exact `two_prod` components (`144` raw terms total).
/// Because each `grow_expansion` increases length by at most 1, length never
/// exceeds `144`, leaving 48 slots of headroom inside `[f64; 192]`.
const EXPANSION_CAP: usize = 192;

/// Exact power-of-two `2^64` used to normalize subnormal `f64` inputs without
/// mantissa rounding.
const TWO_POW_64: f64 = f64::from_bits((1023 + 64) << 52);

/// Zero 3D vector constant for Plücker edge volume queries `V(a, b, origin, dir, 0)`.
const ZERO3: [f64; 3] = [0.0, 0.0, 0.0];

/// Exact sign and mantissa representation of a signed volume `mantissa * 2^exp`.
///
/// Preserves exact algebraic sign across the full finite `f64` exponent range —
/// even when the unscaled volume `((x - o) × (y - o)) · (z - w)` would overflow
/// `f64::MAX` (e.g., `(1e150)^3 = 1e450`) or underflow `f64::MIN_POSITIVE`
/// (e.g., `(1e-120)^3 = 1e-360`) — and delivers 53-bit relative precision
/// whenever the Shewchuk expansion fallback runs (or when evaluated without
/// severe cancellation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaledSignedVolume {
    /// Sign-exact mantissa: `0.0` (or `-0.0` for canonicalized flipped zero) iff
    /// the mathematical volume is identically zero; otherwise `|mantissa| in [0.5, 1.0)`.
    pub mantissa: f64,
    /// Power-of-two exponent shift such that the signed volume equals `mantissa * 2^exp`.
    pub exp: i32,
}

impl ScaledSignedVolume {
    /// Exact algebraic sign: `-1`, `0`, or `+1`.
    #[inline]
    #[must_use]
    pub fn sign(self) -> i8 {
        if self.mantissa > 0.0 {
            1
        } else if self.mantissa < 0.0 {
            -1
        } else {
            0
        }
    }

    /// Convert to an `f64` value (`mantissa * 2^exp`), preserving signed zero on exact zero.
    #[inline]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        if self.mantissa == 0.0 {
            self.mantissa
        } else {
            scale_pow2(self.mantissa, self.exp)
        }
    }
}

/// Classification of where an exact-volume ray hits a triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactHitKind {
    /// Ray passes strictly inside all three triangle edges.
    Interior,
    /// Ray passes exactly through one triangle edge (one edge volume is zero).
    Edge,
    /// Ray passes exactly through one triangle vertex (two edge volumes are zero).
    Vertex,
}

/// Classified exact-volume ray-triangle intersection result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactTriangleHit {
    /// Ray parameter `t` within the requested interval (exact zero canonicalized to `+0.0`).
    pub t: f64,
    /// Whether the ray struck the triangle interior, an edge, or a vertex.
    pub kind: ExactHitKind,
    /// Sign of `((b - a) × (c - a)) · dir`: `+1` when positive, `-1` when negative.
    pub orientation_sign: i8,
}

/// Nearest classified hit returned by [`Bvh::raycast_exact_classified`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExactBvhHit {
    /// Ray parameter `t` at intersection (exact zero canonicalized to `+0.0`).
    pub t: f64,
    /// Original triangle index in [`Soup::triangles`].
    pub tri_index: u32,
    /// Whether the ray struck the triangle interior, an edge, or a vertex.
    pub kind: ExactHitKind,
    /// Sign of `((b - a) × (c - a)) · dir`: `+1` when positive, `-1` when negative.
    pub orientation_sign: i8,
}

#[inline]
fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn point_to_array(p: Point3) -> [f64; 3] {
    [p.x, p.y, p.z]
}

#[inline]
fn vec_to_array(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[inline]
fn lex_cmp(a: [f64; 3], b: [f64; 3]) -> Ordering {
    a[0].total_cmp(&b[0])
        .then_with(|| a[1].total_cmp(&b[1]))
        .then_with(|| a[2].total_cmp(&b[2]))
}

/// Exact integer binary exponent `k` such that `|x| * 2^(-k) in [0.5, 1.0)`
/// for any finite nonzero `f64` (including subnormals).
#[inline]
fn frexp_exp(x: f64) -> i32 {
    debug_assert!(x.is_finite() && x != 0.0);
    let abs = x.abs();
    let bits = abs.to_bits();
    let exp_bits = (bits >> 52) as i32;
    if exp_bits > 0 {
        exp_bits - 1022
    } else {
        let norm_bits = (abs * TWO_POW_64).to_bits();
        let norm_exp = (norm_bits >> 52) as i32;
        (norm_exp - 1022) - 64
    }
}

/// Construct an exact normal IEEE-754 power of two `2^step` for `step in -1022..=1022`.
#[inline]
fn pow2_normal(step: i32) -> f64 {
    debug_assert!((-1022..=1022).contains(&step));
    f64::from_bits(((1023 + step) as u64) << 52)
}

/// Exact power-of-two scaling `x * 2^exp` without `.powi`/`.powf` and without
/// double rounding on subnormal underflow.
#[inline]
pub(crate) fn scale_pow2(x: f64, exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || exp == 0 {
        return x;
    }
    if exp > 3000 {
        return if x.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if exp < -3000 {
        return if x.is_sign_positive() { 0.0 } else { -0.0 };
    }

    let mut val = x;
    let mut rem = exp;
    if rem > 0 {
        while rem > 0 {
            let step = rem.min(1022);
            val *= pow2_normal(step);
            rem -= step;
            if !val.is_finite() {
                break;
            }
        }
    } else {
        let mut cur_exp = frexp_exp(val);
        while rem < 0 {
            if rem >= -1022 {
                val *= pow2_normal(rem);
                break;
            }
            // Keep `val` strictly normal (`cur_exp + step >= -1020`) until the
            // very last multiply so subnormal underflow rounds at most once.
            let max_safe_down = (cur_exp + 1020).clamp(0, 1022);
            if max_safe_down == 0 {
                return if val.is_sign_positive() { 0.0 } else { -0.0 };
            }
            val *= pow2_normal(-max_safe_down);
            cur_exp -= max_safe_down;
            rem += max_safe_down;
        }
    }
    val
}

#[inline]
fn max_exp2(a: f64, b: f64) -> Option<i32> {
    match (a != 0.0, b != 0.0) {
        (false, false) => None,
        (true, false) => Some(frexp_exp(a)),
        (false, true) => Some(frexp_exp(b)),
        (true, true) => Some(frexp_exp(a).max(frexp_exp(b))),
    }
}

#[inline]
fn max_exp3(a: f64, b: f64, c: f64) -> Option<i32> {
    match (max_exp2(a, b), c != 0.0) {
        (None, false) => None,
        (Some(e), false) => Some(e),
        (None, true) => Some(frexp_exp(c)),
        (Some(e), true) => Some(e.max(frexp_exp(c))),
    }
}

#[inline]
fn scale_vec_axis_pow2(v: [f64; 3], shifts: [i32; 3]) -> [f64; 3] {
    [
        scale_pow2(v[0], shifts[0]),
        scale_pow2(v[1], shifts[1]),
        scale_pow2(v[2], shifts[2]),
    ]
}

/// Shewchuk's `Grow-Expansion` (Theorem 12) with zero-elimination compaction
/// into the fixed stack buffer.
#[inline]
fn grow_expansion(buf: &mut [f64; EXPANSION_CAP], len: &mut usize, mut q: f64) {
    if q == 0.0 {
        return;
    }
    let n = *len;
    let mut out = 0usize;
    for i in 0..n {
        let (q_new, h) = two_sum(q, buf[i]);
        q = q_new;
        if h != 0.0 {
            buf[out] = h;
            out += 1;
        }
    }
    if q != 0.0 {
        buf[out] = q;
        out += 1;
    }
    *len = out;
}

/// Shewchuk's `Compress` (Theorem 23) using error-free `two_sum`: preserves the
/// exact mathematical sum while concentrating all leading bits into
/// `buf[len - 1]` (exact sign, within 1 ULP of the true sum).
fn compress_expansion(buf: &mut [f64; EXPANSION_CAP], len: &mut usize) {
    let n = *len;
    if n <= 1 {
        if n == 1 && buf[0] == 0.0 {
            *len = 0;
        }
        return;
    }

    // Top-down pass (most significant to least significant).
    let mut bottom = n - 1;
    let mut q = buf[bottom];
    for i in (0..n - 1).rev() {
        let (q_new, h) = two_sum(q, buf[i]);
        if h != 0.0 {
            buf[bottom] = q_new;
            bottom -= 1;
            q = h;
        } else {
            q = q_new;
        }
    }
    buf[bottom] = q;

    // Bottom-up pass (least significant to most significant).
    let mut top = 0usize;
    let mut q = buf[bottom];
    for i in (bottom + 1)..n {
        let (q_new, h) = two_sum(buf[i], q);
        if h != 0.0 {
            buf[top] = h;
            top += 1;
        }
        q = q_new;
    }
    if q != 0.0 {
        buf[top] = q;
        top += 1;
    }
    *len = top;
}

/// Accumulate the exact 4-component product `a * b * c` (159-bit exact for
/// normal inputs in `(-1, 1)`) into `buf[0..*len]`.
#[inline]
fn add_exact_triple_term(buf: &mut [f64; EXPANSION_CAP], len: &mut usize, a: f64, b: f64, c: f64) {
    if a == 0.0 || b == 0.0 || c == 0.0 {
        return;
    }
    let (hi, lo) = two_prod(a, b);
    let (t0, t1) = two_prod(hi, c);
    grow_expansion(buf, len, t1);
    grow_expansion(buf, len, t0);
    if lo != 0.0 {
        let (t2, t3) = two_prod(lo, c);
        grow_expansion(buf, len, t3);
        grow_expansion(buf, len, t2);
    }
}

/// Accumulate exact scalar triple product `(p × q) · r` into `buf[0..*len]`.
#[inline]
fn add_triple_group(
    buf: &mut [f64; EXPANSION_CAP],
    len: &mut usize,
    p: [f64; 3],
    q: [f64; 3],
    r: [f64; 3],
) {
    add_exact_triple_term(buf, len, p[1], q[2], r[0]);
    add_exact_triple_term(buf, len, p[2], q[1], -r[0]);
    add_exact_triple_term(buf, len, p[2], q[0], r[1]);
    add_exact_triple_term(buf, len, p[0], q[2], -r[1]);
    add_exact_triple_term(buf, len, p[0], q[1], r[2]);
    add_exact_triple_term(buf, len, p[1], q[0], -r[2]);
}

/// Fast-filter relative-accuracy threshold used when full mantissa precision is
/// needed (e.g. ray hit distance `t = num / denom`): guarantees fast-path
/// relative error `<= 4 * EPSILON / 0.25 = 16 * EPSILON` (`<= 32` ULPs per
/// volume, `<= 65` ULPs for `num / denom`), falling back to the exact 53-bit
/// Shewchuk expansion whenever >2 bits cancel.
const HIGH_ACCURACY_FILTER_FACTOR: f64 = 0.25;

/// Internal exact-volume evaluator with configurable fast-filter factor.
///
/// Returns `(volume, high_accuracy)` where `high_accuracy` is `true` whenever
/// the returned mantissa is guaranteed accurate to `< 64 * EPSILON` relative
/// error (either exact zero, well-conditioned fast path, or exact Shewchuk
/// expansion).
fn signed_volume_exact_scaled_filtered(
    mut x: [f64; 3],
    mut y: [f64; 3],
    mut o: [f64; 3],
    mut z: [f64; 3],
    mut w: [f64; 3],
    fast_filter_factor: f64,
) -> Option<(ScaledSignedVolume, bool)> {
    if !is_finite3(x) || !is_finite3(y) || !is_finite3(o) || !is_finite3(z) || !is_finite3(w) {
        return None;
    }

    // Canonicalize (x, y) and (z, w) via lexicographical total_cmp before any
    // arithmetic so swapping either pair runs identical instructions on identical
    // bits and differs solely by `flip_sign`.
    let mut flip_sign = false;
    if lex_cmp(x, y) == Ordering::Greater {
        core::mem::swap(&mut x, &mut y);
        flip_sign = !flip_sign;
    }
    if lex_cmp(z, w) == Ordering::Greater {
        core::mem::swap(&mut z, &mut w);
        flip_sign = !flip_sign;
    }

    let zero_vol = ScaledSignedVolume {
        mantissa: if flip_sign { -0.0 } else { 0.0 },
        exp: 0,
    };

    // Exact algebraic zeros: IEEE-754 subtraction is zero iff operands are equal.
    if x == y || x == o || y == o || z == w {
        return Some((zero_vol, true));
    }

    // Fast floating-point filter (explicit non-FMA arithmetic for cross-ISA
    // determinism; conservative 8 * EPSILON error bound for sign exactness).
    let a = [x[0] - o[0], x[1] - o[1], x[2] - o[2]];
    let b = [y[0] - o[0], y[1] - o[1], y[2] - o[2]];
    let c = [z[0] - w[0], z[1] - w[1], z[2] - w[2]];

    let cx = a[1] * b[2] - a[2] * b[1];
    let cy = a[2] * b[0] - a[0] * b[2];
    let cz = a[0] * b[1] - a[1] * b[0];
    let value = cx * c[0] + cy * c[1] + cz * c[2];

    let u = [a[0].abs(), a[1].abs(), a[2].abs()];
    let v = [b[0].abs(), b[1].abs(), b[2].abs()];
    let p12 = u[1] * v[2];
    let p21 = u[2] * v[1];
    let p20 = u[2] * v[0];
    let p02 = u[0] * v[2];
    let p01 = u[0] * v[1];
    let p10 = u[1] * v[0];
    // Guard against any nonzero `a[i] * b[j]` underflowing to subnormal or zero,
    // which a huge `c[k]` (e.g. `1e300`) could otherwise amplify into the dominant
    // term of the signed volume.
    let underflowed_cross = (u[1] != 0.0 && v[2] != 0.0 && p12 < 1.0e-290)
        || (u[2] != 0.0 && v[1] != 0.0 && p21 < 1.0e-290)
        || (u[2] != 0.0 && v[0] != 0.0 && p20 < 1.0e-290)
        || (u[0] != 0.0 && v[2] != 0.0 && p02 < 1.0e-290)
        || (u[0] != 0.0 && v[1] != 0.0 && p01 < 1.0e-290)
        || (u[1] != 0.0 && v[0] != 0.0 && p10 < 1.0e-290);
    let mag_x = p12 + p21;
    let mag_y = p20 + p02;
    let mag_z = p01 + p10;
    let scale = mag_x * c[0].abs() + mag_y * c[1].abs() + mag_z * c[2].abs();

    if !underflowed_cross
        && value.is_finite()
        && scale.is_finite()
        && scale > 1.0e-290
        && value.abs() > fast_filter_factor * scale
    {
        let e = frexp_exp(value);
        let m = scale_pow2(value, -e);
        let high_acc = value.abs() > HIGH_ACCURACY_FILTER_FACTOR * scale;
        return Some((
            ScaledSignedVolume {
                mantissa: if flip_sign { -m } else { m },
                exp: e,
            },
            high_acc,
        ));
    }

    // Exact per-axis cancellation of identical coordinates before scaling:
    // preserves `(x - o)`, `(y - o)`, and `(z - w)` identically while preventing
    // large cancelling offsets on one axis from masking tiny coordinates.
    for k in 0..3 {
        if z[k] == w[k] {
            z[k] = 0.0;
            w[k] = 0.0;
        }
        if x[k] == o[k] && y[k] == o[k] {
            x[k] = 0.0;
            y[k] = 0.0;
            o[k] = 0.0;
        }
    }

    // Exact stack-only Shewchuk expansion fallback with two-factor independent
    // row power-of-two scaling ({x, y, o} and {z, w}) composed with per-axis
    // column scaling (exact bit-exponent shifts, zero mantissa rounding):
    // every scaled coordinate satisfies |coord| < 1.0 and every axis has its
    // largest nonzero entry in [0.5, 1.0).
    let ex = [
        max_exp3(x[0], y[0], o[0]),
        max_exp3(x[1], y[1], o[1]),
        max_exp3(x[2], y[2], o[2]),
    ];
    let ez = [
        max_exp2(z[0], w[0]),
        max_exp2(z[1], w[1]),
        max_exp2(z[2], w[2]),
    ];

    let Some(e_xyo) = ex.into_iter().flatten().max() else {
        return Some((zero_vol, true));
    };
    let Some(e_zw) = ez.into_iter().flatten().max() else {
        return Some((zero_vol, true));
    };

    let r1 = -e_xyo;
    let r2 = -e_zw;
    let mut col_shift = [0i32; 3];
    for k in 0..3 {
        let col_max = match (ex[k], ez[k]) {
            (None, None) => return Some((zero_vol, true)),
            (Some(a_exp), None) => a_exp + r1,
            (None, Some(b_exp)) => b_exp + r2,
            (Some(a_exp), Some(b_exp)) => (a_exp + r1).max(b_exp + r2),
        };
        col_shift[k] = -col_max;
    }

    let xyo_shifts = [r1 + col_shift[0], r1 + col_shift[1], r1 + col_shift[2]];
    let zw_shifts = [r2 + col_shift[0], r2 + col_shift[1], r2 + col_shift[2]];

    let xs = scale_vec_axis_pow2(x, xyo_shifts);
    let ys = scale_vec_axis_pow2(y, xyo_shifts);
    let os = scale_vec_axis_pow2(o, xyo_shifts);
    let zs = scale_vec_axis_pow2(z, zw_shifts);
    let ws = scale_vec_axis_pow2(w, zw_shifts);

    let mut buf = [0.0f64; EXPANSION_CAP];
    let mut len = 0usize;

    // ((x - o) × (y - o)) · (z - w)
    //   = (x × y + y × o + o × x) · z + (y × x + o × y + x × o) · w
    add_triple_group(&mut buf, &mut len, xs, ys, zs);
    add_triple_group(&mut buf, &mut len, ys, os, zs);
    add_triple_group(&mut buf, &mut len, os, xs, zs);
    add_triple_group(&mut buf, &mut len, ys, xs, ws);
    add_triple_group(&mut buf, &mut len, os, ys, ws);
    add_triple_group(&mut buf, &mut len, xs, os, ws);

    // Two compression passes concentrate the full leading mantissa into
    // `buf[len - 1]` with exact sign and <= 1 ULP magnitude error.
    compress_expansion(&mut buf, &mut len);
    compress_expansion(&mut buf, &mut len);

    if len == 0 {
        return Some((zero_vol, true));
    }

    let top = buf[len - 1];
    let e_top = frexp_exp(top);
    let m = scale_pow2(top, -e_top);
    let unscale_exp = -(2 * r1 + r2 + col_shift[0] + col_shift[1] + col_shift[2]);
    let total_exp = unscale_exp + e_top;

    Some((
        ScaledSignedVolume {
            mantissa: if flip_sign { -m } else { m },
            exp: total_exp,
        },
        true,
    ))
}

/// Compute the exact scaled oriented Plücker signed volume
/// `V(x, y, o, z, w) = ((x - o) × (y - o)) · (z - w)`.
///
/// Returns `None` if any coordinate is non-finite (`NaN` or `±Inf`).
/// Guarantees bitwise antisymmetry on `(x, y)` and `(z, w)` swaps for all
/// distinct finite inputs, and never overflows or underflows on extreme scales.
#[must_use]
pub fn signed_volume_exact_scaled(
    x: [f64; 3],
    y: [f64; 3],
    o: [f64; 3],
    z: [f64; 3],
    w: [f64; 3],
) -> Option<ScaledSignedVolume> {
    signed_volume_exact_scaled_filtered(x, y, o, z, w, 8.0 * f64::EPSILON).map(|(sv, _)| sv)
}

/// Exact oriented Plücker signed volume `((x - o) × (y - o)) · (z - w)`.
///
/// Returns `f64::NAN` if any input coordinate is non-finite. Satisfies bitwise
/// antisymmetry `signed_volume_exact(a, b, o, z, w).to_bits() ==
/// (-signed_volume_exact(b, a, o, z, w)).to_bits()` for all distinct finite
/// `a != b` (and likewise for swapping `z <-> w`).
///
/// Note: for extreme tiny inputs where the unscaled volume is strictly below
/// `f64::MIN_POSITIVE * 2^-52` (e.g., `(1e-120)^3 = 1e-360`), the returned `f64`
/// underflows to zero while [`signed_volume_exact_scaled`] and
/// [`signed_volume_exact_sign`] preserve the exact nonzero sign.
#[must_use]
pub fn signed_volume_exact(
    x: [f64; 3],
    y: [f64; 3],
    o: [f64; 3],
    z: [f64; 3],
    w: [f64; 3],
) -> f64 {
    match signed_volume_exact_scaled(x, y, o, z, w) {
        Some(sv) => sv.to_f64(),
        None => f64::NAN,
    }
}

/// Exact algebraic sign (`-1`, `0`, `+1`) of `((x - o) × (y - o)) · (z - w)`,
/// or `None` if any coordinate is non-finite. Immune to `f64` overflow and
/// underflow across the full finite `f64` exponent range.
#[must_use]
pub fn signed_volume_exact_sign(
    x: [f64; 3],
    y: [f64; 3],
    o: [f64; 3],
    z: [f64; 3],
    w: [f64; 3],
) -> Option<i8> {
    signed_volume_exact_scaled(x, y, o, z, w).map(ScaledSignedVolume::sign)
}

/// Sum three same-sign (or zero) [`ScaledSignedVolume`]s with zero cancellation.
#[inline]
fn sum_same_sign_scaled(
    a: ScaledSignedVolume,
    b: ScaledSignedVolume,
    c: ScaledSignedVolume,
) -> ScaledSignedVolume {
    let mut max_exp = i32::MIN;
    if a.mantissa != 0.0 {
        max_exp = max_exp.max(a.exp);
    }
    if b.mantissa != 0.0 {
        max_exp = max_exp.max(b.exp);
    }
    if c.mantissa != 0.0 {
        max_exp = max_exp.max(c.exp);
    }
    if max_exp == i32::MIN {
        return ScaledSignedVolume {
            mantissa: 0.0,
            exp: 0,
        };
    }

    let mut sum = 0.0;
    if a.mantissa != 0.0 {
        sum += scale_pow2(a.mantissa, a.exp - max_exp);
    }
    if b.mantissa != 0.0 {
        sum += scale_pow2(b.mantissa, b.exp - max_exp);
    }
    if c.mantissa != 0.0 {
        sum += scale_pow2(c.mantissa, c.exp - max_exp);
    }

    let e_sum = frexp_exp(sum);
    ScaledSignedVolume {
        mantissa: scale_pow2(sum, -e_sum),
        exp: max_exp + e_sum,
    }
}

/// Internal classified exact-volume ray-triangle intersector supporting both
/// inclusive `[t_min, t_max]` and half-open `(t_min, t_max]` bounds.
#[inline]
fn ray_triangle_exact_volume_impl(
    origin: Point3,
    dir: Vec3,
    a: Point3,
    b: Point3,
    c: Point3,
    t_min: f64,
    t_max: f64,
    strict_min: bool,
) -> Option<ExactTriangleHit> {
    if t_min.is_nan() || t_max.is_nan() || t_min > t_max {
        return None;
    }

    let o = point_to_array(origin);
    let d = vec_to_array(dir);
    let pa = point_to_array(a);
    let pb = point_to_array(b);
    let pc = point_to_array(c);

    if !is_finite3(o) || !is_finite3(d) || !is_finite3(pa) || !is_finite3(pb) || !is_finite3(pc) {
        return None;
    }

    // Shared-edge antisymmetric Plücker edge tests depending ONLY on the two
    // endpoints of each edge, origin, and direction.
    let (ab, ab_acc) = signed_volume_exact_scaled_filtered(pa, pb, o, d, ZERO3, 8.0 * f64::EPSILON)?;
    let (bc, bc_acc) = signed_volume_exact_scaled_filtered(pb, pc, o, d, ZERO3, 8.0 * f64::EPSILON)?;
    let (ca, ca_acc) = signed_volume_exact_scaled_filtered(pc, pa, o, d, ZERO3, 8.0 * f64::EPSILON)?;

    let sab = ab.sign();
    let sbc = bc.sign();
    let sca = ca.sign();

    let has_neg = sab < 0 || sbc < 0 || sca < 0;
    let has_pos = sab > 0 || sbc > 0 || sca > 0;
    // Rejects both mixed signs (true, true) AND all-zero coplanar/degenerate
    // rays (false, false) without dividing 0/0.
    if has_neg == has_pos {
        return None;
    }

    let zero_edges = usize::from(sab == 0) + usize::from(sbc == 0) + usize::from(sca == 0);
    let kind = match zero_edges {
        0 => ExactHitKind::Interior,
        1 => ExactHitKind::Edge,
        2 => ExactHitKind::Vertex,
        _ => return None,
    };

    // Because `ab`, `bc`, and `ca` all share the same sign, `denom = ab + bc + ca`
    // sums with zero cancellation and exact `((b - a) × (c - a)) · dir` sign.
    // If any edge volume took the sign-only fast path under heavy cancellation,
    // refine `denom = ((b - a) × (c - a)) · dir` to full precision so `t` stays
    // accurate to near-ULP bounds even at grazing incidence or large offsets.
    let denom = if ab_acc && bc_acc && ca_acc {
        sum_same_sign_scaled(ab, bc, ca)
    } else {
        signed_volume_exact_scaled_filtered(pb, pc, pa, d, ZERO3, HIGH_ACCURACY_FILTER_FACTOR)?.0
    };
    let orientation_sign = denom.sign();
    debug_assert!(orientation_sign == 1 || orientation_sign == -1);

    // Exact numerator `((b - a) × (c - a)) · (a - origin)` at full precision.
    let num =
        signed_volume_exact_scaled_filtered(pb, pc, pa, pa, o, HIGH_ACCURACY_FILTER_FACTOR)?.0;

    // Preserve exact sign of `t` before `f64` conversion so tiny backward hits
    // (`-1e-350`) cannot underflow to `-0.0` and falsely pass `t >= 0.0` (and
    // tiny forward hits `+1e-350` cannot falsely pass `t <= 0.0`).
    if num.mantissa != 0.0 {
        let t_positive = num.sign() == denom.sign();
        if !t_positive && t_min >= 0.0 {
            return None;
        }
        if t_positive && t_max <= 0.0 {
            return None;
        }
    }

    let raw_t = if num.mantissa == 0.0 {
        0.0
    } else {
        scale_pow2(num.mantissa / denom.mantissa, num.exp - denom.exp)
    };
    if !raw_t.is_finite() {
        return None;
    }
    let t = if raw_t == 0.0 { 0.0 } else { raw_t };

    let in_min = if strict_min { t > t_min } else { t >= t_min };
    if in_min && t <= t_max {
        Some(ExactTriangleHit {
            t,
            kind,
            orientation_sign,
        })
    } else {
        None
    }
}

/// Exact-volume shared-edge watertight ray-triangle intersection over `[t_min, t_max]`.
///
/// Allocates `0` heap bytes, rejects non-finite coordinates and coplanar/parallel
/// rays cleanly (`None`), and preserves bitwise shared-edge consistency across
/// adjacent triangles even under catastrophic cancellation (`1e8 + 1e-8`), huge
/// world offsets (`1e7 m`), extreme mismatched scales (`1e150` vs `1e-150`), and
/// tiny coordinates (`1e-120`).
#[must_use]
pub fn ray_triangle_exact_volume(
    origin: Point3,
    dir: Vec3,
    a: Point3,
    b: Point3,
    c: Point3,
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    ray_triangle_exact_volume_impl(origin, dir, a, b, c, t_min, t_max, false).map(|hit| hit.t)
}

/// Classified exact-volume watertight ray-triangle intersection over `[t_min, t_max]`,
/// returning hit distance `t`, interior/edge/vertex [`ExactHitKind`], and
/// `((b - a) × (c - a)) · dir` orientation sign (`+1` or `-1`).
#[must_use]
pub fn ray_triangle_exact_volume_classified(
    origin: Point3,
    dir: Vec3,
    a: Point3,
    b: Point3,
    c: Point3,
    t_min: f64,
    t_max: f64,
) -> Option<ExactTriangleHit> {
    ray_triangle_exact_volume_impl(origin, dir, a, b, c, t_min, t_max, false)
}

/// Classified exact-volume watertight ray-triangle intersection over half-open
/// `(t_min, t_max]` (strict `t > t_min`), intended for thin-sheet crossing sweeps
/// and moving-panel obstruction casts where `t == 0.0` self-hits must be excluded.
#[must_use]
pub fn ray_triangle_exact_volume_strict_min(
    origin: Point3,
    dir: Vec3,
    a: Point3,
    b: Point3,
    c: Point3,
    t_min: f64,
    t_max: f64,
) -> Option<ExactTriangleHit> {
    ray_triangle_exact_volume_impl(origin, dir, a, b, c, t_min, t_max, true)
}

/// Move a finite `f64` upward toward `+Inf` by `ulps` representable steps.
#[inline]
fn ulp_up(x: f64, ulps: u64) -> f64 {
    if !x.is_finite() || ulps == 0 {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(ulps);
    }
    if x > 0.0 {
        let bits = x.to_bits();
        let inf_bits = f64::INFINITY.to_bits();
        if bits.saturating_add(ulps) >= inf_bits {
            f64::INFINITY
        } else {
            f64::from_bits(bits + ulps)
        }
    } else {
        -ulp_down(-x, ulps)
    }
}

/// Move a finite `f64` downward toward `-Inf` by `ulps` representable steps.
#[inline]
fn ulp_down(x: f64, ulps: u64) -> f64 {
    if !x.is_finite() || ulps == 0 {
        return x;
    }
    if x == 0.0 {
        return -f64::from_bits(ulps);
    }
    if x > 0.0 {
        let bits = x.to_bits();
        if bits >= ulps {
            f64::from_bits(bits - ulps)
        } else {
            -f64::from_bits(ulps - bits)
        }
    } else {
        -ulp_up(-x, ulps)
    }
}

/// Conservative watertight ray-AABB slab test for `[t_min, t_max]` returning a
/// lower-bounded entry parameter `t_enter <= exact_t_enter`.
///
/// Widens each axis slab by 128 ULPs (strictly dominating the `<= 65` ULP
/// worst-case `num / denom` fast-path envelope plus `<= 2` ULP slab rounding)
/// and uses direct `(plane - o) / d` division so grazing rays at large offsets
/// (`1e7 m`) or tiny coordinates (`1e-120`) can never be falsely culled or
/// break DFS vs SAH+vEB vs brute-force tie-breaking.
#[inline]
fn ray_aabb_t_enter_conservative(
    bounds: &Aabb,
    origin: Point3,
    dir: Vec3,
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    let mut t0 = t_min;
    let mut t1 = t_max;
    for axis in 0..3 {
        let (o, d, lo, hi) = match axis {
            0 => (origin.x, dir.x, bounds.min.x, bounds.max.x),
            1 => (origin.y, dir.y, bounds.min.y, bounds.max.y),
            _ => (origin.z, dir.z, bounds.min.z, bounds.max.z),
        };
        if d == 0.0 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let mut diff_lo = lo - o;
        let mut diff_hi = hi - o;
        let mut d_eff = d;
        if !diff_lo.is_finite() || !diff_hi.is_finite() {
            diff_lo = 0.5 * lo - 0.5 * o;
            diff_hi = 0.5 * hi - 0.5 * o;
            d_eff = 0.5 * d;
        }
        let mut ta = diff_lo / d_eff;
        let mut tb = diff_hi / d_eff;
        if ta.is_nan() || tb.is_nan() {
            continue;
        }
        if ta > tb {
            core::mem::swap(&mut ta, &mut tb);
        }
        ta = ulp_down(ta, 128);
        tb = ulp_up(tb, 128);
        t0 = t0.max(ta);
        t1 = t1.min(tb);
        if t0 > t1 {
            return None;
        }
    }
    Some(t0)
}

/// Widen a leaf AABB to encapsulate both its original bounds and its decoded
/// extrema `[encode_decode(min), encode_decode(max)]`.
#[inline]
fn widen_leaf_bounds(bounds: Aabb, decoded_min: [f64; 3], decoded_max: [f64; 3]) -> Aabb {
    if !is_finite3(decoded_min) || !is_finite3(decoded_max) {
        return bounds;
    }
    let decoded_box = Aabb::new(
        Point3::new(decoded_min[0], decoded_min[1], decoded_min[2]),
        Point3::new(decoded_max[0], decoded_max[1], decoded_max[2]),
    );
    bounds.union(&decoded_box)
}

/// Generic iterative post-order AABB inflation & bottom-up propagation over any
/// flat binary BVH node slice (DFS, BFS, or van Emde Boas layout; root at `0`).
fn encapsulate_nodes_postorder<N, FGet, FSet, FCodec>(
    nodes: &mut [N],
    get_meta: FGet,
    mut set_bounds: FSet,
    encode_decode: FCodec,
) where
    FGet: Fn(&N) -> (Aabb, u32, u32, u32),
    FSet: FnMut(&mut N, Aabb),
    FCodec: Fn(usize, &Aabb, [f64; 3]) -> [f64; 3],
{
    if nodes.is_empty() {
        return;
    }

    let mut fixed_stack = [(0usize, false); 128];
    let mut sp = 1usize;
    let mut overflow: Vec<(usize, bool)> = Vec::new();

    let push = |item: (usize, bool),
                fs: &mut [(usize, bool); 128],
                sp: &mut usize,
                ov: &mut Vec<(usize, bool)>| {
        if *sp < fs.len() {
            fs[*sp] = item;
            *sp += 1;
        } else {
            ov.push(item);
        }
    };

    while sp > 0 || !overflow.is_empty() {
        let (idx, expanded) = if let Some(top) = overflow.pop() {
            top
        } else {
            sp -= 1;
            fixed_stack[sp]
        };

        let (bounds, a, b, leaf_count) = get_meta(&nodes[idx]);
        if leaf_count > 0 {
            let min_arr = point_to_array(bounds.min);
            let max_arr = point_to_array(bounds.max);
            let dmin = encode_decode(idx, &bounds, min_arr);
            let dmax = encode_decode(idx, &bounds, max_arr);
            set_bounds(&mut nodes[idx], widen_leaf_bounds(bounds, dmin, dmax));
        } else if !expanded {
            let left = a as usize;
            let right = b as usize;
            if left < nodes.len() && right < nodes.len() {
                push((idx, true), &mut fixed_stack, &mut sp, &mut overflow);
                push((right, false), &mut fixed_stack, &mut sp, &mut overflow);
                push((left, false), &mut fixed_stack, &mut sp, &mut overflow);
            }
        } else {
            let left = a as usize;
            let right = b as usize;
            if left < nodes.len() && right < nodes.len() {
                let lb = get_meta(&nodes[left]).0;
                let rb = get_meta(&nodes[right]).0;
                set_bounds(&mut nodes[idx], bounds.union(&lb).union(&rb));
            }
        }
    }
}

/// Widen every leaf AABB in a flat BVH node table (`root = 0`) to encapsulate
/// `encode_decode(leaf.min)` and `encode_decode(leaf.max)` for a global monotone
/// per-axis quantization codec, and propagate widened bounds bottom-up through
/// every ancestor node (safe for both DFS and van Emde Boas layouts).
pub fn encapsulate_decoded_extrema(
    nodes: &mut [BvhFlatNode],
    encode_decode: impl Fn([f64; 3]) -> [f64; 3],
) {
    encapsulate_decoded_extrema_per_leaf(nodes, |_, _, p| encode_decode(p));
}

/// Widen every leaf AABB in a flat BVH node table (`root = 0`) using a per-leaf
/// local monotone quantization codec `encode_decode(leaf_node_idx, leaf_bounds, p)`
/// and propagate widened bounds bottom-up through every ancestor node.
pub fn encapsulate_decoded_extrema_per_leaf(
    nodes: &mut [BvhFlatNode],
    encode_decode: impl Fn(usize, &Aabb, [f64; 3]) -> [f64; 3],
) {
    encapsulate_nodes_postorder(
        nodes,
        |n| (n.bounds, n.a, n.b, n.leaf_count),
        |n, bounds| n.bounds = bounds,
        encode_decode,
    );
}

impl Bvh {
    /// Widen every leaf AABB in this BVH to encapsulate `encode_decode(leaf.min)`
    /// and `encode_decode(leaf.max)` for a global monotone per-axis quantization
    /// codec, and propagate widened bounds bottom-up through all ancestor nodes.
    pub fn encapsulate_decoded_extrema(&mut self, encode_decode: impl Fn([f64; 3]) -> [f64; 3]) {
        self.encapsulate_decoded_extrema_per_leaf(|_, _, p| encode_decode(p));
    }

    /// Widen every leaf AABB in this BVH using a per-leaf local monotone
    /// quantization codec `encode_decode(leaf_node_idx, leaf_bounds, p)` and
    /// propagate widened bounds bottom-up through all ancestor nodes.
    pub fn encapsulate_decoded_extrema_per_leaf(
        &mut self,
        encode_decode: impl Fn(usize, &Aabb, [f64; 3]) -> [f64; 3],
    ) {
        encapsulate_nodes_postorder(
            &mut self.nodes,
            |n: &BvhNode| (n.bounds, n.a, n.b, n.leaf_count),
            |n: &mut BvhNode, bounds| n.bounds = bounds,
            encode_decode,
        );
    }

    /// Zero-allocation exact-volume watertight nearest ray hit over `[t_min, t_max]`
    /// with deterministic smallest-`tri_index` tie-breaking at exact equal `t`.
    #[must_use]
    pub fn raycast_exact(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
    ) -> Option<BvhHit> {
        self.raycast_exact_with_stats(soup, origin, dir, t_min, t_max)
            .0
            .map(|hit| BvhHit {
                t: hit.t,
                tri_index: hit.tri_index,
            })
    }

    /// Zero-allocation exact-volume watertight nearest classified ray hit over
    /// `[t_min, t_max]`.
    #[must_use]
    pub fn raycast_exact_classified(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
    ) -> Option<ExactBvhHit> {
        self.raycast_exact_with_stats(soup, origin, dir, t_min, t_max)
            .0
    }

    /// Zero-allocation exact-volume watertight nearest classified ray hit over
    /// half-open `(t_min, t_max]` (strict `t > t_min`).
    #[must_use]
    pub fn raycast_exact_strict_min(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
    ) -> Option<ExactBvhHit> {
        self.raycast_exact_internal(soup, origin, dir, t_min, t_max, true)
            .0
    }

    /// Zero-allocation exact-volume watertight nearest classified ray hit paired
    /// with [`BvhTraversalStats`] counters.
    #[must_use]
    pub fn raycast_exact_with_stats(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
    ) -> (Option<ExactBvhHit>, BvhTraversalStats) {
        self.raycast_exact_internal(soup, origin, dir, t_min, t_max, false)
    }

    fn raycast_exact_internal(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
        strict_min: bool,
    ) -> (Option<ExactBvhHit>, BvhTraversalStats) {
        let mut stats = BvhTraversalStats::default();
        if self.nodes.is_empty()
            || t_min.is_nan()
            || t_max.is_nan()
            || t_min > t_max
            || !is_finite3(point_to_array(origin))
            || !is_finite3(vec_to_array(dir))
        {
            return (None, stats);
        }

        stats.node_visits += 1;
        let Some(root_t_enter) =
            ray_aabb_t_enter_conservative(&self.nodes[0].bounds, origin, dir, t_min, t_max)
        else {
            return (None, stats);
        };

        let mut best: Option<ExactBvhHit> = None;
        let mut best_t = t_max;

        let mut fixed_stack = [(0u32, 0.0f64); 64];
        fixed_stack[0] = (0, root_t_enter);
        let mut sp = 1usize;
        let mut overflow: Vec<(u32, f64)> = Vec::new();

        while sp > 0 || !overflow.is_empty() {
            let (ni, node_t_enter) = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                fixed_stack[sp]
            };

            // Inclusive `<=`: never cull a node whose conservative AABB enters at
            // exact `best_t` so shared-edge equal-`t` ties keep smallest `tri_index`.
            if node_t_enter > best_t {
                stats.early_t_culls += 1;
                continue;
            }

            let node = &self.nodes[ni as usize];
            if node.leaf_count > 0 {
                stats.leaf_visits += 1;
                let end = node.a + node.leaf_count;
                for i in node.a..end {
                    let tri_idx = self.order[i as usize];
                    let [a, b, c] = soup.tri(tri_idx as usize);
                    stats.tri_tests += 1;
                    if let Some(hit) = ray_triangle_exact_volume_impl(
                        origin, dir, a, b, c, t_min, best_t, strict_min,
                    ) {
                        let accept = match best {
                            None => true,
                            Some(prev) => {
                                hit.t < prev.t || (hit.t == prev.t && tri_idx < prev.tri_index)
                            }
                        };
                        if accept {
                            best = Some(ExactBvhHit {
                                t: hit.t,
                                tri_index: tri_idx,
                                kind: hit.kind,
                                orientation_sign: hit.orientation_sign,
                            });
                            best_t = hit.t;
                        }
                    }
                }
            } else {
                let left_idx = node.a;
                let right_idx = node.b;
                stats.node_visits += 2;
                let hit_l = ray_aabb_t_enter_conservative(
                    &self.nodes[left_idx as usize].bounds,
                    origin,
                    dir,
                    t_min,
                    best_t,
                );
                let hit_r = ray_aabb_t_enter_conservative(
                    &self.nodes[right_idx as usize].bounds,
                    origin,
                    dir,
                    t_min,
                    best_t,
                );

                let push_item = |item: (u32, f64),
                                 fs: &mut [(u32, f64); 64],
                                 sp: &mut usize,
                                 ov: &mut Vec<(u32, f64)>| {
                    if *sp < fs.len() {
                        fs[*sp] = item;
                        *sp += 1;
                    } else {
                        ov.push(item);
                    }
                };

                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            push_item((right_idx, tr), &mut fixed_stack, &mut sp, &mut overflow);
                            push_item((left_idx, tl), &mut fixed_stack, &mut sp, &mut overflow);
                        } else {
                            push_item((left_idx, tl), &mut fixed_stack, &mut sp, &mut overflow);
                            push_item((right_idx, tr), &mut fixed_stack, &mut sp, &mut overflow);
                        }
                    }
                    (Some(tl), None) => {
                        push_item((left_idx, tl), &mut fixed_stack, &mut sp, &mut overflow);
                    }
                    (None, Some(tr)) => {
                        push_item((right_idx, tr), &mut fixed_stack, &mut sp, &mut overflow);
                    }
                    (None, None) => {}
                }
            }
        }

        (best, stats)
    }
}
