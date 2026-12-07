//! wasm32 `simd128` (FMA-off) 4-wide `f64` leaf capsule (`2 x f64x2`).
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
#![allow(unsafe_code)]

use core::arch::wasm32::{
    f64x2_abs, f64x2_add, f64x2_div, f64x2_extract_lane, f64x2_ge, f64x2_gt, f64x2_le, f64x2_lt,
    f64x2_mul, f64x2_neg, f64x2_splat, f64x2_sqrt, f64x2_sub, i64x2_bitmask, i64x2_shuffle, v128,
    v128_bitselect, v128_load, v128_or, v128_store,
};

#[inline(always)]
unsafe fn ld2(a: &[f64; 4]) -> (v128, v128) {
    unsafe {
        (
            v128_load(a.as_ptr().cast::<v128>()),
            v128_load(a.as_ptr().add(2).cast::<v128>()),
        )
    }
}

#[inline(always)]
unsafe fn st2(lo: v128, hi: v128) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        v128_store(out.as_mut_ptr().cast::<v128>(), lo);
        v128_store(out.as_mut_ptr().add(2).cast::<v128>(), hi);
    }
    out
}

#[inline(always)]
fn mask4(lo: v128, hi: v128) -> u8 {
    ((i64x2_bitmask(lo) & 0x03) | ((i64x2_bitmask(hi) & 0x03) << 2)) as u8
}

pub(crate) fn add(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(f64x2_add(a0, b0), f64x2_add(a1, b1))
    }
}

pub(crate) fn sub(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(f64x2_sub(a0, b0), f64x2_sub(a1, b1))
    }
}

pub(crate) fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(f64x2_mul(a0, b0), f64x2_mul(a1, b1))
    }
}

pub(crate) fn div(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(f64x2_div(a0, b0), f64x2_div(a1, b1))
    }
}

pub(crate) fn sqrt(a: [f64; 4]) -> [f64; 4] {
    unsafe {
        let (a0, a1) = ld2(&a);
        st2(f64x2_sqrt(a0), f64x2_sqrt(a1))
    }
}

pub(crate) fn abs(a: [f64; 4]) -> [f64; 4] {
    unsafe {
        let (a0, a1) = ld2(&a);
        st2(f64x2_abs(a0), f64x2_abs(a1))
    }
}

pub(crate) fn neg(a: [f64; 4]) -> [f64; 4] {
    unsafe {
        let (a0, a1) = ld2(&a);
        st2(f64x2_neg(a0), f64x2_neg(a1))
    }
}

pub(crate) fn mul_add_nofma(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1), (c0, c1)) = (ld2(&a), ld2(&b), ld2(&c));
        st2(
            f64x2_add(f64x2_mul(a0, b0), c0),
            f64x2_add(f64x2_mul(a1, b1), c1),
        )
    }
}

pub(crate) fn min(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(
            v128_bitselect(a0, b0, f64x2_lt(a0, b0)),
            v128_bitselect(a1, b1, f64x2_lt(a1, b1)),
        )
    }
}

pub(crate) fn max(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(
            v128_bitselect(a0, b0, f64x2_gt(a0, b0)),
            v128_bitselect(a1, b1, f64x2_gt(a1, b1)),
        )
    }
}

pub(crate) fn bitmask_gt(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(f64x2_gt(a0, b0), f64x2_gt(a1, b1))
    }
}

pub(crate) fn bitmask_lt(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(f64x2_lt(a0, b0), f64x2_lt(a1, b1))
    }
}

pub(crate) fn bitmask_ge(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(f64x2_ge(a0, b0), f64x2_ge(a1, b1))
    }
}

pub(crate) fn bitmask_le(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(f64x2_le(a0, b0), f64x2_le(a1, b1))
    }
}

pub(crate) fn sum4(v: [f64; 4]) -> f64 {
    unsafe {
        let (lo, hi) = ld2(&v);
        let pair = f64x2_add(lo, hi);
        f64x2_extract_lane::<0>(pair) + f64x2_extract_lane::<1>(pair)
    }
}

pub(crate) fn transpose4x4(rows: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    unsafe {
        let (a0, a1) = ld2(&rows[0]);
        let (b0, b1) = ld2(&rows[1]);
        let (c0, c1) = ld2(&rows[2]);
        let (d0, d1) = ld2(&rows[3]);
        [
            st2(i64x2_shuffle::<0, 2>(a0, b0), i64x2_shuffle::<0, 2>(c0, d0)),
            st2(i64x2_shuffle::<1, 3>(a0, b0), i64x2_shuffle::<1, 3>(c0, d0)),
            st2(i64x2_shuffle::<0, 2>(a1, b1), i64x2_shuffle::<0, 2>(c1, d1)),
            st2(i64x2_shuffle::<1, 3>(a1, b1), i64x2_shuffle::<1, 3>(c1, d1)),
        ]
    }
}

pub(crate) fn dot4_soa3(dir: [f64; 3], xs: &[f64; 4], ys: &[f64; 4], zs: &[f64; 4]) -> [f64; 4] {
    unsafe {
        let (dx, dy, dz) = (
            f64x2_splat(dir[0]),
            f64x2_splat(dir[1]),
            f64x2_splat(dir[2]),
        );
        let ((x0, x1), (y0, y1), (z0, z1)) = (ld2(xs), ld2(ys), ld2(zs));
        let lo = f64x2_add(
            f64x2_add(f64x2_mul(dx, x0), f64x2_mul(dy, y0)),
            f64x2_mul(dz, z0),
        );
        let hi = f64x2_add(
            f64x2_add(f64x2_mul(dx, x1), f64x2_mul(dy, y1)),
            f64x2_mul(dz, z1),
        );
        st2(lo, hi)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sap_yz_overlap_mask4(
    ymin: &[f64; 4],
    ymax: &[f64; 4],
    zmin: &[f64; 4],
    zmax: &[f64; 4],
    y2_min: f64,
    y2_max: f64,
    z2_min: f64,
    z2_max: f64,
) -> u8 {
    unsafe {
        let ((yn0, yn1), (yx0, yx1)) = (ld2(ymin), ld2(ymax));
        let ((zn0, zn1), (zx0, zx1)) = (ld2(zmin), ld2(zmax));
        let (vy2n, vy2x) = (f64x2_splat(y2_min), f64x2_splat(y2_max));
        let (vz2n, vz2x) = (f64x2_splat(z2_min), f64x2_splat(z2_max));
        let sep0 = v128_or(
            v128_or(f64x2_gt(yn0, vy2x), f64x2_gt(vy2n, yx0)),
            v128_or(f64x2_gt(zn0, vz2x), f64x2_gt(vz2n, zx0)),
        );
        let sep1 = v128_or(
            v128_or(f64x2_gt(yn1, vy2x), f64x2_gt(vy2n, yx1)),
            v128_or(f64x2_gt(zn1, vz2x), f64x2_gt(vz2n, zx1)),
        );
        (!mask4(sep0, sep1)) & 0x0F
    }
}

pub(crate) fn sub_scaled(target: &mut [f64], source: &[f64], scale: f64) {
    let (tc, tt) = target.as_chunks_mut::<4>();
    let (sc, st) = source.as_chunks::<4>();
    let vs = f64x2_splat(scale);
    for (tk, sk) in tc.iter_mut().zip(sc) {
        unsafe {
            let ((t0, t1), (s0, s1)) = (ld2(tk), ld2(sk));
            *tk = st2(
                f64x2_sub(t0, f64x2_mul(s0, vs)),
                f64x2_sub(t1, f64x2_mul(s1, vs)),
            );
        }
    }
    for (t, &s) in tt.iter_mut().zip(st) {
        *t -= s * scale;
    }
}

pub(crate) fn sub_scaled_pair(
    target: &mut [f64],
    src_a: &[f64],
    scale_a: f64,
    src_b: &[f64],
    scale_b: f64,
) {
    let (tc, tt) = target.as_chunks_mut::<4>();
    let (ac, at) = src_a.as_chunks::<4>();
    let (bc, bt) = src_b.as_chunks::<4>();
    let (vsa, vsb) = (f64x2_splat(scale_a), f64x2_splat(scale_b));
    for ((tk, ak), bk) in tc.iter_mut().zip(ac).zip(bc) {
        unsafe {
            let ((t0, t1), (a0, a1), (b0, b1)) = (ld2(tk), ld2(ak), ld2(bk));
            let r0 = f64x2_sub(f64x2_sub(t0, f64x2_mul(a0, vsa)), f64x2_mul(b0, vsb));
            let r1 = f64x2_sub(f64x2_sub(t1, f64x2_mul(a1, vsa)), f64x2_mul(b1, vsb));
            *tk = st2(r0, r1);
        }
    }
    for ((t, &a), &b) in tt.iter_mut().zip(at).zip(bt) {
        *t = (*t - a * scale_a) - b * scale_b;
    }
}

pub(crate) fn batch_recip(src: &[f64], dst: &mut [f64]) {
    let (sc, st) = src.as_chunks::<4>();
    let (dc, dt) = dst.as_chunks_mut::<4>();
    let one = f64x2_splat(1.0);
    for (sk, dk) in sc.iter().zip(dc) {
        unsafe {
            let (s0, s1) = ld2(sk);
            *dk = st2(f64x2_div(one, s0), f64x2_div(one, s1));
        }
    }
    for (&s, d) in st.iter().zip(dt) {
        *d = 1.0 / s;
    }
}

pub(crate) fn batch_sqrt(src: &[f64], dst: &mut [f64]) {
    let (sc, st) = src.as_chunks::<4>();
    let (dc, dt) = dst.as_chunks_mut::<4>();
    for (sk, dk) in sc.iter().zip(dc) {
        unsafe {
            let (s0, s1) = ld2(sk);
            *dk = st2(f64x2_sqrt(s0), f64x2_sqrt(s1));
        }
    }
    for (&s, d) in st.iter().zip(dt) {
        *d = s.sqrt();
    }
}
