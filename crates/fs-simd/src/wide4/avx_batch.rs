//! x86-64 AVX (FMA-off, no AVX2) 4-wide `f64` batch kernels capsule.
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
#![allow(unsafe_code)]

use core::arch::x86_64::{
    _CMP_GT_OQ, _mm256_add_pd, _mm256_cmp_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd,
    _mm256_mul_pd, _mm256_or_pd, _mm256_set1_pd, _mm256_sqrt_pd, _mm256_storeu_pd, _mm256_sub_pd,
};

#[target_feature(enable = "avx")]
pub(crate) unsafe fn dot4_soa3(
    dir: [f64; 3],
    xs: &[f64; 4],
    ys: &[f64; 4],
    zs: &[f64; 4],
) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        let tx = _mm256_mul_pd(_mm256_set1_pd(dir[0]), _mm256_loadu_pd(xs.as_ptr()));
        let ty = _mm256_mul_pd(_mm256_set1_pd(dir[1]), _mm256_loadu_pd(ys.as_ptr()));
        let tz = _mm256_mul_pd(_mm256_set1_pd(dir[2]), _mm256_loadu_pd(zs.as_ptr()));
        _mm256_storeu_pd(out.as_mut_ptr(), _mm256_add_pd(_mm256_add_pd(tx, ty), tz));
    }
    out
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx")]
pub(crate) unsafe fn sap_yz_overlap_mask4(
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
        let s0 =
            _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_loadu_pd(ymin.as_ptr()), _mm256_set1_pd(y2_max));
        let s1 =
            _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_set1_pd(y2_min), _mm256_loadu_pd(ymax.as_ptr()));
        let s2 =
            _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_loadu_pd(zmin.as_ptr()), _mm256_set1_pd(z2_max));
        let s3 =
            _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_set1_pd(z2_min), _mm256_loadu_pd(zmax.as_ptr()));
        let sep = _mm256_or_pd(_mm256_or_pd(s0, s1), _mm256_or_pd(s2, s3));
        ((!_mm256_movemask_pd(sep)) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sub_scaled(target: &mut [f64], source: &[f64], scale: f64) {
    let (tc, tt) = target.as_chunks_mut::<4>();
    let (sc, st) = source.as_chunks::<4>();
    unsafe {
        let vs = _mm256_set1_pd(scale);
        for (tk, sk) in tc.iter_mut().zip(sc) {
            let p = _mm256_mul_pd(_mm256_loadu_pd(sk.as_ptr()), vs);
            let r = _mm256_sub_pd(_mm256_loadu_pd(tk.as_ptr()), p);
            _mm256_storeu_pd(tk.as_mut_ptr(), r);
        }
    }
    for (t, &s) in tt.iter_mut().zip(st) {
        *t -= s * scale;
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sub_scaled_pair(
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
        let vsa = _mm256_set1_pd(scale_a);
        let vsb = _mm256_set1_pd(scale_b);
        for ((tk, ak), bk) in tc.iter_mut().zip(ac).zip(bc) {
            let t0 = _mm256_loadu_pd(tk.as_ptr());
            let pa = _mm256_mul_pd(_mm256_loadu_pd(ak.as_ptr()), vsa);
            let pb = _mm256_mul_pd(_mm256_loadu_pd(bk.as_ptr()), vsb);
            _mm256_storeu_pd(tk.as_mut_ptr(), _mm256_sub_pd(_mm256_sub_pd(t0, pa), pb));
        }
    }
    for ((t, &a), &b) in tt.iter_mut().zip(at).zip(bt) {
        *t = (*t - a * scale_a) - b * scale_b;
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn batch_recip(src: &[f64], dst: &mut [f64]) {
    let (sc, st) = src.as_chunks::<4>();
    let (dc, dt) = dst.as_chunks_mut::<4>();
    unsafe {
        let one = _mm256_set1_pd(1.0);
        for (sk, dk) in sc.iter().zip(dc) {
            _mm256_storeu_pd(
                dk.as_mut_ptr(),
                _mm256_div_pd(one, _mm256_loadu_pd(sk.as_ptr())),
            );
        }
    }
    for (&s, d) in st.iter().zip(dt) {
        *d = 1.0 / s;
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn batch_sqrt(src: &[f64], dst: &mut [f64]) {
    let (sc, st) = src.as_chunks::<4>();
    let (dc, dt) = dst.as_chunks_mut::<4>();
    unsafe {
        for (sk, dk) in sc.iter().zip(dc) {
            _mm256_storeu_pd(
                dk.as_mut_ptr(),
                _mm256_sqrt_pd(_mm256_loadu_pd(sk.as_ptr())),
            );
        }
    }
    for (&s, d) in st.iter().zip(dt) {
        *d = s.sqrt();
    }
}
