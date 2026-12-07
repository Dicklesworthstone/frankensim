//! aarch64 NEON (FMA-off) 4-wide `f64` leaf capsule (`2 x float64x2_t`).
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
#![allow(unsafe_code)]

use core::arch::aarch64::{
    float64x2_t, uint64x2_t, vabsq_f64, vaddq_f64, vbslq_f64, vcgeq_f64, vcgtq_f64, vcleq_f64,
    vcltq_f64, vdivq_f64, vdupq_n_f64, vgetq_lane_f64, vgetq_lane_u64, vld1q_f64, vld3q_f64,
    vmulq_f64, vnegq_f64, vorrq_u64, vsqrtq_f64, vst1q_f64, vsubq_f64, vtrn1q_f64, vtrn2q_f64,
};

#[inline(always)]
unsafe fn ld2(a: &[f64; 4]) -> (float64x2_t, float64x2_t) {
    unsafe { (vld1q_f64(a.as_ptr()), vld1q_f64(a.as_ptr().add(2))) }
}

#[inline(always)]
unsafe fn st2(lo: float64x2_t, hi: float64x2_t) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        vst1q_f64(out.as_mut_ptr(), lo);
        vst1q_f64(out.as_mut_ptr().add(2), hi);
    }
    out
}

#[inline(always)]
fn mask4(lo: uint64x2_t, hi: uint64x2_t) -> u8 {
    // SAFETY: aarch64 mandates NEON, and const lane indices 0..=1 are in bounds for uint64x2_t.
    unsafe {
        let b0 = (vgetq_lane_u64::<0>(lo) & 1) as u8;
        let b1 = ((vgetq_lane_u64::<1>(lo) & 1) as u8) << 1;
        let b2 = ((vgetq_lane_u64::<0>(hi) & 1) as u8) << 2;
        let b3 = ((vgetq_lane_u64::<1>(hi) & 1) as u8) << 3;
        b0 | b1 | b2 | b3
    }
}

pub(crate) fn add(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(vaddq_f64(a0, b0), vaddq_f64(a1, b1))
    }
}

pub(crate) fn sub(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(vsubq_f64(a0, b0), vsubq_f64(a1, b1))
    }
}

pub(crate) fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(vmulq_f64(a0, b0), vmulq_f64(a1, b1))
    }
}

pub(crate) fn div(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(vdivq_f64(a0, b0), vdivq_f64(a1, b1))
    }
}

pub(crate) fn sqrt(a: [f64; 4]) -> [f64; 4] {
    unsafe {
        let (a0, a1) = ld2(&a);
        st2(vsqrtq_f64(a0), vsqrtq_f64(a1))
    }
}

pub(crate) fn abs(a: [f64; 4]) -> [f64; 4] {
    unsafe {
        let (a0, a1) = ld2(&a);
        st2(vabsq_f64(a0), vabsq_f64(a1))
    }
}

pub(crate) fn neg(a: [f64; 4]) -> [f64; 4] {
    unsafe {
        let (a0, a1) = ld2(&a);
        st2(vnegq_f64(a0), vnegq_f64(a1))
    }
}

pub(crate) fn mul_add_nofma(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1), (c0, c1)) = (ld2(&a), ld2(&b), ld2(&c));
        st2(
            vaddq_f64(vmulq_f64(a0, b0), c0),
            vaddq_f64(vmulq_f64(a1, b1), c1),
        )
    }
}

pub(crate) fn min(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(
            vbslq_f64(vcltq_f64(a0, b0), a0, b0),
            vbslq_f64(vcltq_f64(a1, b1), a1, b1),
        )
    }
}

pub(crate) fn max(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        st2(
            vbslq_f64(vcgtq_f64(a0, b0), a0, b0),
            vbslq_f64(vcgtq_f64(a1, b1), a1, b1),
        )
    }
}

pub(crate) fn bitmask_gt(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(vcgtq_f64(a0, b0), vcgtq_f64(a1, b1))
    }
}

pub(crate) fn bitmask_lt(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(vcltq_f64(a0, b0), vcltq_f64(a1, b1))
    }
}

pub(crate) fn bitmask_ge(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(vcgeq_f64(a0, b0), vcgeq_f64(a1, b1))
    }
}

pub(crate) fn bitmask_le(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let ((a0, a1), (b0, b1)) = (ld2(&a), ld2(&b));
        mask4(vcleq_f64(a0, b0), vcleq_f64(a1, b1))
    }
}

pub(crate) fn sum4(v: [f64; 4]) -> f64 {
    unsafe {
        let (lo, hi) = ld2(&v);
        let pair = vaddq_f64(lo, hi);
        vgetq_lane_f64::<0>(pair) + vgetq_lane_f64::<1>(pair)
    }
}

pub(crate) fn load4x3_soa(verts: &[[f64; 3]; 4]) -> ([f64; 4], [f64; 4], [f64; 4]) {
    let ptr = verts.as_ptr().cast::<f64>();
    unsafe {
        let lo = vld3q_f64(ptr);
        let hi = vld3q_f64(ptr.add(6));
        (st2(lo.0, hi.0), st2(lo.1, hi.1), st2(lo.2, hi.2))
    }
}

pub(crate) fn transpose4x4(rows: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    unsafe {
        let (a0, a1) = ld2(&rows[0]);
        let (b0, b1) = ld2(&rows[1]);
        let (c0, c1) = ld2(&rows[2]);
        let (d0, d1) = ld2(&rows[3]);
        [
            st2(vtrn1q_f64(a0, b0), vtrn1q_f64(c0, d0)),
            st2(vtrn2q_f64(a0, b0), vtrn2q_f64(c0, d0)),
            st2(vtrn1q_f64(a1, b1), vtrn1q_f64(c1, d1)),
            st2(vtrn2q_f64(a1, b1), vtrn2q_f64(c1, d1)),
        ]
    }
}

pub(crate) fn dot4_soa3(dir: [f64; 3], xs: &[f64; 4], ys: &[f64; 4], zs: &[f64; 4]) -> [f64; 4] {
    unsafe {
        let (dx, dy, dz) = (
            vdupq_n_f64(dir[0]),
            vdupq_n_f64(dir[1]),
            vdupq_n_f64(dir[2]),
        );
        let ((x0, x1), (y0, y1), (z0, z1)) = (ld2(xs), ld2(ys), ld2(zs));
        let lo = vaddq_f64(
            vaddq_f64(vmulq_f64(dx, x0), vmulq_f64(dy, y0)),
            vmulq_f64(dz, z0),
        );
        let hi = vaddq_f64(
            vaddq_f64(vmulq_f64(dx, x1), vmulq_f64(dy, y1)),
            vmulq_f64(dz, z1),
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
        let (yn0, yn1) = ld2(ymin);
        let (yx0, yx1) = ld2(ymax);
        let (zn0, zn1) = ld2(zmin);
        let (zx0, zx1) = ld2(zmax);
        let (vy2n, vy2x) = (vdupq_n_f64(y2_min), vdupq_n_f64(y2_max));
        let (vz2n, vz2x) = (vdupq_n_f64(z2_min), vdupq_n_f64(z2_max));
        let sep0 = vorrq_u64(
            vorrq_u64(vcgtq_f64(yn0, vy2x), vcgtq_f64(vy2n, yx0)),
            vorrq_u64(vcgtq_f64(zn0, vz2x), vcgtq_f64(vz2n, zx0)),
        );
        let sep1 = vorrq_u64(
            vorrq_u64(vcgtq_f64(yn1, vy2x), vcgtq_f64(vy2n, yx1)),
            vorrq_u64(vcgtq_f64(zn1, vz2x), vcgtq_f64(vz2n, zx1)),
        );
        (!mask4(sep0, sep1)) & 0x0F
    }
}

pub(crate) fn sub_scaled(target: &mut [f64], source: &[f64], scale: f64) {
    let (tc, tt) = target.as_chunks_mut::<4>();
    let (sc, st) = source.as_chunks::<4>();
    unsafe {
        let vs = vdupq_n_f64(scale);
        for (tk, sk) in tc.iter_mut().zip(sc) {
            let (t0, t1) = ld2(tk);
            let (s0, s1) = ld2(sk);
            vst1q_f64(tk.as_mut_ptr(), vsubq_f64(t0, vmulq_f64(s0, vs)));
            vst1q_f64(tk.as_mut_ptr().add(2), vsubq_f64(t1, vmulq_f64(s1, vs)));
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
    unsafe {
        let (vsa, vsb) = (vdupq_n_f64(scale_a), vdupq_n_f64(scale_b));
        for ((tk, ak), bk) in tc.iter_mut().zip(ac).zip(bc) {
            let ((t0, t1), (a0, a1), (b0, b1)) = (ld2(tk), ld2(ak), ld2(bk));
            let r0 = vsubq_f64(vsubq_f64(t0, vmulq_f64(a0, vsa)), vmulq_f64(b0, vsb));
            let r1 = vsubq_f64(vsubq_f64(t1, vmulq_f64(a1, vsa)), vmulq_f64(b1, vsb));
            vst1q_f64(tk.as_mut_ptr(), r0);
            vst1q_f64(tk.as_mut_ptr().add(2), r1);
        }
    }
    for ((t, &a), &b) in tt.iter_mut().zip(at).zip(bt) {
        *t = (*t - a * scale_a) - b * scale_b;
    }
}

pub(crate) fn batch_recip(src: &[f64], dst: &mut [f64]) {
    let (sc, st) = src.as_chunks::<4>();
    let (dc, dt) = dst.as_chunks_mut::<4>();
    unsafe {
        let one = vdupq_n_f64(1.0);
        for (sk, dk) in sc.iter().zip(dc) {
            let (s0, s1) = ld2(sk);
            vst1q_f64(dk.as_mut_ptr(), vdivq_f64(one, s0));
            vst1q_f64(dk.as_mut_ptr().add(2), vdivq_f64(one, s1));
        }
    }
    for (&s, d) in st.iter().zip(dt) {
        *d = 1.0 / s;
    }
}

pub(crate) fn batch_sqrt(src: &[f64], dst: &mut [f64]) {
    let (sc, st) = src.as_chunks::<4>();
    let (dc, dt) = dst.as_chunks_mut::<4>();
    unsafe {
        for (sk, dk) in sc.iter().zip(dc) {
            let (s0, s1) = ld2(sk);
            vst1q_f64(dk.as_mut_ptr(), vsqrtq_f64(s0));
            vst1q_f64(dk.as_mut_ptr().add(2), vsqrtq_f64(s1));
        }
    }
    for (&s, d) in st.iter().zip(dt) {
        *d = s.sqrt();
    }
}
