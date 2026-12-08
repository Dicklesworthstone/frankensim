//! x86-64 AVX (FMA-off, no AVX2) 4-wide `f64` lane primitives capsule.
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
#![allow(unsafe_code)]

use core::arch::x86_64::{
    _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64,
    _mm_unpackhi_pd, _mm256_add_pd, _mm256_andnot_pd, _mm256_blendv_pd, _mm256_castpd256_pd128,
    _mm256_cmp_pd, _mm256_div_pd, _mm256_extractf128_pd, _mm256_loadu_pd, _mm256_movemask_pd,
    _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_sqrt_pd, _mm256_storeu_pd,
    _mm256_sub_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd, _mm256_xor_pd,
};

#[inline]
pub(crate) fn has_avx() -> bool {
    std::arch::is_x86_feature_detected!("avx")
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn add(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_add_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sub(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_sub_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_mul_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn div(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_div_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sqrt(a: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_sqrt_pd(_mm256_loadu_pd(a.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn abs(a: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_loadu_pd(a.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn neg(a: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_xor_pd(_mm256_set1_pd(-0.0), _mm256_loadu_pd(a.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn mul_add_nofma(a: [f64; 4], b: [f64; 4], c: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        let p = _mm256_mul_pd(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
        _mm256_storeu_pd(
            out.as_mut_ptr(),
            _mm256_add_pd(p, _mm256_loadu_pd(c.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn min(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        let (va, vb) = (_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
        let m = _mm256_cmp_pd::<_CMP_LT_OQ>(va, vb);
        _mm256_storeu_pd(out.as_mut_ptr(), _mm256_blendv_pd(vb, va, m));
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn max(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    unsafe {
        let (va, vb) = (_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
        let m = _mm256_cmp_pd::<_CMP_GT_OQ>(va, vb);
        _mm256_storeu_pd(out.as_mut_ptr(), _mm256_blendv_pd(vb, va, m));
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_gt(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let m =
            _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
        (_mm256_movemask_pd(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_lt(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let m =
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
        (_mm256_movemask_pd(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_ge(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let m =
            _mm256_cmp_pd::<_CMP_GE_OQ>(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
        (_mm256_movemask_pd(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_le(a: [f64; 4], b: [f64; 4]) -> u8 {
    unsafe {
        let m =
            _mm256_cmp_pd::<_CMP_LE_OQ>(_mm256_loadu_pd(a.as_ptr()), _mm256_loadu_pd(b.as_ptr()));
        (_mm256_movemask_pd(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sum4(v: [f64; 4]) -> f64 {
    unsafe {
        let vv = _mm256_loadu_pd(v.as_ptr());
        let lo = _mm256_castpd256_pd128(vv);
        let hi = _mm256_extractf128_pd::<1>(vv);
        let pair = _mm_add_pd(lo, hi);
        let odd = _mm_unpackhi_pd(pair, pair);
        _mm_cvtsd_f64(_mm_add_sd(pair, odd))
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn transpose4x4(rows: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    unsafe {
        let (r0, r1) = (
            _mm256_loadu_pd(rows[0].as_ptr()),
            _mm256_loadu_pd(rows[1].as_ptr()),
        );
        let (r2, r3) = (
            _mm256_loadu_pd(rows[2].as_ptr()),
            _mm256_loadu_pd(rows[3].as_ptr()),
        );
        let (t0, t1) = (_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1));
        let (t2, t3) = (_mm256_unpacklo_pd(r2, r3), _mm256_unpackhi_pd(r2, r3));
        _mm256_storeu_pd(out[0].as_mut_ptr(), _mm256_permute2f128_pd::<0x20>(t0, t2));
        _mm256_storeu_pd(out[1].as_mut_ptr(), _mm256_permute2f128_pd::<0x20>(t1, t3));
        _mm256_storeu_pd(out[2].as_mut_ptr(), _mm256_permute2f128_pd::<0x31>(t0, t2));
        _mm256_storeu_pd(out[3].as_mut_ptr(), _mm256_permute2f128_pd::<0x31>(t1, t3));
    }
    out
}
