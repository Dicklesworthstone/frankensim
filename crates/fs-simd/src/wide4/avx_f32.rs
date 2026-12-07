//! x86-64 AVX/SSE (FMA-off, no AVX2) 4-wide `f32` leaf capsule.
//! Registered in `unsafe-capsules.json`; see `SAFETY.md` beside this file.
#![allow(unsafe_code)]

use core::arch::x86_64::{
    _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _mm_add_ps, _mm_add_ss, _mm_andnot_ps,
    _mm_blendv_ps, _mm_cmp_ps, _mm_cvtss_f32, _mm_div_ps, _mm_loadu_ps, _mm_movehl_ps,
    _mm_movelh_ps, _mm_movemask_ps, _mm_mul_ps, _mm_set1_ps, _mm_shuffle_ps, _mm_sqrt_ps,
    _mm_storeu_ps, _mm_sub_ps, _mm_unpackhi_ps, _mm_unpacklo_ps, _mm_xor_ps,
};

#[target_feature(enable = "avx")]
pub(crate) unsafe fn add(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm_add_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sub(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm_sub_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn div(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm_div_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sqrt(a: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), _mm_sqrt_ps(_mm_loadu_ps(a.as_ptr())));
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn abs(a: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm_andnot_ps(_mm_set1_ps(-0.0), _mm_loadu_ps(a.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn neg(a: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        _mm_storeu_ps(
            out.as_mut_ptr(),
            _mm_xor_ps(_mm_set1_ps(-0.0), _mm_loadu_ps(a.as_ptr())),
        );
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn mul_add_nofma(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        let p = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
        _mm_storeu_ps(out.as_mut_ptr(), _mm_add_ps(p, _mm_loadu_ps(c.as_ptr())));
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn min(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        let va = _mm_loadu_ps(a.as_ptr());
        let vb = _mm_loadu_ps(b.as_ptr());
        let m = _mm_cmp_ps::<_CMP_LT_OQ>(va, vb);
        _mm_storeu_ps(out.as_mut_ptr(), _mm_blendv_ps(vb, va, m));
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn max(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    unsafe {
        let va = _mm_loadu_ps(a.as_ptr());
        let vb = _mm_loadu_ps(b.as_ptr());
        let m = _mm_cmp_ps::<_CMP_GT_OQ>(va, vb);
        _mm_storeu_ps(out.as_mut_ptr(), _mm_blendv_ps(vb, va, m));
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_gt(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe {
        let m = _mm_cmp_ps::<_CMP_GT_OQ>(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
        (_mm_movemask_ps(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_lt(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe {
        let m = _mm_cmp_ps::<_CMP_LT_OQ>(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
        (_mm_movemask_ps(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_ge(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe {
        let m = _mm_cmp_ps::<_CMP_GE_OQ>(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
        (_mm_movemask_ps(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn bitmask_le(a: [f32; 4], b: [f32; 4]) -> u8 {
    unsafe {
        let m = _mm_cmp_ps::<_CMP_LE_OQ>(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
        (_mm_movemask_ps(m) & 0x0F) as u8
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sum4(v: [f32; 4]) -> f32 {
    unsafe {
        let vv = _mm_loadu_ps(v.as_ptr());
        let hi = _mm_movehl_ps(vv, vv);
        let pair = _mm_add_ps(vv, hi);
        let odd = _mm_shuffle_ps::<0x55>(pair, pair);
        _mm_cvtss_f32(_mm_add_ss(pair, odd))
    }
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn transpose4x4(rows: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    unsafe {
        let r0 = _mm_loadu_ps(rows[0].as_ptr());
        let r1 = _mm_loadu_ps(rows[1].as_ptr());
        let r2 = _mm_loadu_ps(rows[2].as_ptr());
        let r3 = _mm_loadu_ps(rows[3].as_ptr());
        let t0 = _mm_unpacklo_ps(r0, r1);
        let t1 = _mm_unpackhi_ps(r0, r1);
        let t2 = _mm_unpacklo_ps(r2, r3);
        let t3 = _mm_unpackhi_ps(r2, r3);
        _mm_storeu_ps(out[0].as_mut_ptr(), _mm_movelh_ps(t0, t2));
        _mm_storeu_ps(out[1].as_mut_ptr(), _mm_movehl_ps(t2, t0));
        _mm_storeu_ps(out[2].as_mut_ptr(), _mm_movelh_ps(t1, t3));
        _mm_storeu_ps(out[3].as_mut_ptr(), _mm_movehl_ps(t3, t1));
    }
    out
}

#[target_feature(enable = "avx")]
pub(crate) unsafe fn sap_xmax_expired_mask4(xmax: &[f32; 4], x2_min: f32) -> u8 {
    unsafe {
        let m = _mm_cmp_ps::<_CMP_LT_OQ>(_mm_loadu_ps(xmax.as_ptr()), _mm_set1_ps(x2_min));
        (_mm_movemask_ps(m) & 0x0F) as u8
    }
}
