//! aarch64 NEON (FMA-off) 4-wide `f32` leaf capsule (`float32x4_t`).
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    float32x4_t, uint32x4_t, vabsq_f32, vadd_f32, vaddq_f32, vbslq_f32, vcgeq_f32, vcgtq_f32,
    vcleq_f32, vcltq_f32, vdivq_f32, vdupq_n_f32, vget_high_f32, vget_lane_f32, vget_low_f32,
    vgetq_lane_u32, vld1q_f32, vld3q_f32, vmulq_f32, vnegq_f32, vreinterpretq_f32_f64,
    vreinterpretq_f64_f32, vsqrtq_f32, vst1q_f32, vsubq_f32, vtrn1q_f64, vtrn2q_f64, vzip1q_f32,
    vzip2q_f32,
};

#[inline(always)]
unsafe fn st(v: float32x4_t) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe { vst1q_f32(out.as_mut_ptr(), v) };
    out
}

#[inline(always)]
fn mask4(m: uint32x4_t) -> u8 {
    // SAFETY: aarch64 mandates NEON, and const lane indices 0..=3 are in bounds for uint32x4_t.
    unsafe {
        let b0 = (vgetq_lane_u32::<0>(m) & 1) as u8;
        let b1 = ((vgetq_lane_u32::<1>(m) & 1) as u8) << 1;
        let b2 = ((vgetq_lane_u32::<2>(m) & 1) as u8) << 2;
        let b3 = ((vgetq_lane_u32::<3>(m) & 1) as u8) << 3;
        b0 | b1 | b2 | b3
    }
}

pub(crate) fn add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(vaddq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(vsubq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn div(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe { st(vdivq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn sqrt(a: [f32; 4]) -> [f32; 4] {
    unsafe { st(vsqrtq_f32(vld1q_f32(a.as_ptr()))) }
}

pub(crate) fn abs(a: [f32; 4]) -> [f32; 4] {
    unsafe { st(vabsq_f32(vld1q_f32(a.as_ptr()))) }
}

pub(crate) fn neg(a: [f32; 4]) -> [f32; 4] {
    unsafe { st(vnegq_f32(vld1q_f32(a.as_ptr()))) }
}

pub(crate) fn mul_add_nofma(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> [f32; 4] {
    unsafe {
        let p = vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
        st(vaddq_f32(p, vld1q_f32(c.as_ptr())))
    }
}

pub(crate) fn min(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe {
        let (va, vb) = (vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
        st(vbslq_f32(vcltq_f32(va, vb), va, vb))
    }
}

pub(crate) fn max(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    unsafe {
        let (va, vb) = (vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
        st(vbslq_f32(vcgtq_f32(va, vb), va, vb))
    }
}

pub(crate) fn bitmask_gt(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { mask4(vcgtq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn bitmask_lt(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { mask4(vcltq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn bitmask_ge(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { mask4(vcgeq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn bitmask_le(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe { mask4(vcleq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()))) }
}

pub(crate) fn sum4(v: [f32; 4]) -> f32 {
    unsafe {
        let vv = vld1q_f32(v.as_ptr());
        let pair = vadd_f32(vget_low_f32(vv), vget_high_f32(vv));
        vget_lane_f32::<0>(pair) + vget_lane_f32::<1>(pair)
    }
}

pub(crate) fn load4x3_soa(verts: &[[f32; 3]; 4]) -> ([f32; 4], [f32; 4], [f32; 4]) {
    unsafe {
        let t = vld3q_f32(verts.as_ptr().cast::<f32>());
        (st(t.0), st(t.1), st(t.2))
    }
}

pub(crate) fn transpose4x4(rows: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    unsafe {
        let r0 = vld1q_f32(rows[0].as_ptr());
        let r1 = vld1q_f32(rows[1].as_ptr());
        let r2 = vld1q_f32(rows[2].as_ptr());
        let r3 = vld1q_f32(rows[3].as_ptr());
        let t0 = vreinterpretq_f64_f32(vzip1q_f32(r0, r1));
        let t1 = vreinterpretq_f64_f32(vzip2q_f32(r0, r1));
        let t2 = vreinterpretq_f64_f32(vzip1q_f32(r2, r3));
        let t3 = vreinterpretq_f64_f32(vzip2q_f32(r2, r3));
        [
            st(vreinterpretq_f32_f64(vtrn1q_f64(t0, t2))),
            st(vreinterpretq_f32_f64(vtrn2q_f64(t0, t2))),
            st(vreinterpretq_f32_f64(vtrn1q_f64(t1, t3))),
            st(vreinterpretq_f32_f64(vtrn2q_f64(t1, t3))),
        ]
    }
}

pub(crate) fn sap_xmax_expired_mask4(xmax: &[f32; 4], x2_min: f32) -> u8 {
    unsafe { mask4(vcltq_f32(vld1q_f32(xmax.as_ptr()), vdupq_n_f32(x2_min))) }
}
