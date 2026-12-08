//! wasm32 `simd128` (FMA-off) 4-wide `f32` leaf capsule (`f32x4`).
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
#![allow(unsafe_code)]

use core::arch::wasm32::{
    f32x4_abs, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_ge, f32x4_gt, f32x4_le, f32x4_lt,
    f32x4_mul, f32x4_neg, f32x4_splat, f32x4_sqrt, f32x4_sub, i32x4_bitmask, i32x4_shuffle, v128,
    v128_bitselect, v128_load, v128_store,
};

#[inline(always)]
unsafe fn ld(a: &[f32; 4]) -> v128 {
    unsafe { v128_load(a.as_ptr().cast::<v128>()) }
}

#[inline(always)]
unsafe fn st(v: v128) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe { v128_store(out.as_mut_ptr().cast::<v128>(), v) };
    out
}

pub(crate) fn add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_add(ld(&a), ld(&b))) }
}

pub(crate) fn sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_sub(ld(&a), ld(&b))) }
}

pub(crate) fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_mul(ld(&a), ld(&b))) }
}

pub(crate) fn div(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_div(ld(&a), ld(&b))) }
}

pub(crate) fn sqrt(a: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_sqrt(ld(&a))) }
}

pub(crate) fn abs(a: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_abs(ld(&a))) }
}

pub(crate) fn neg(a: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_neg(ld(&a))) }
}

pub(crate) fn mul_add_nofma(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> [f32; 4] {
    unsafe { st(f32x4_add(f32x4_mul(ld(&a), ld(&b)), ld(&c))) }
}

pub(crate) fn min(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe {
        let (va, vb) = (ld(&a), ld(&b));
        st(v128_bitselect(va, vb, f32x4_lt(va, vb)))
    }
}

pub(crate) fn max(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe {
        let (va, vb) = (ld(&a), ld(&b));
        st(v128_bitselect(va, vb, f32x4_gt(va, vb)))
    }
}

pub(crate) fn bitmask_gt(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { (i32x4_bitmask(f32x4_gt(ld(&a), ld(&b))) & 0x0F) as u8 }
}

pub(crate) fn bitmask_lt(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { (i32x4_bitmask(f32x4_lt(ld(&a), ld(&b))) & 0x0F) as u8 }
}

pub(crate) fn bitmask_ge(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { (i32x4_bitmask(f32x4_ge(ld(&a), ld(&b))) & 0x0F) as u8 }
}

pub(crate) fn bitmask_le(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { (i32x4_bitmask(f32x4_le(ld(&a), ld(&b))) & 0x0F) as u8 }
}

pub(crate) fn sum4(v: [f32; 4]) -> f32 {
    unsafe {
        let vv = ld(&v);
        let hi = i32x4_shuffle::<2, 3, 2, 3>(vv, vv);
        let pair = f32x4_add(vv, hi);
        f32x4_extract_lane::<0>(pair) + f32x4_extract_lane::<1>(pair)
    }
}

pub(crate) fn transpose4x4(rows: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    unsafe {
        let (r0, r1, r2, r3) = (ld(&rows[0]), ld(&rows[1]), ld(&rows[2]), ld(&rows[3]));
        let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
        let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
        let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
        let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
        [
            st(i32x4_shuffle::<0, 1, 4, 5>(t0, t2)),
            st(i32x4_shuffle::<2, 3, 6, 7>(t0, t2)),
            st(i32x4_shuffle::<0, 1, 4, 5>(t1, t3)),
            st(i32x4_shuffle::<2, 3, 6, 7>(t1, t3)),
        ]
    }
}

pub(crate) fn sap_xmax_expired_mask4(xmax: &[f32; 4], x2_min: f32) -> u8 {
    unsafe { (i32x4_bitmask(f32x4_lt(ld(xmax), f32x4_splat(x2_min))) & 0x0F) as u8 }
}
