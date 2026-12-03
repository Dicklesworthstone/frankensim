//! x86-64 elementwise capsule (bead fz2.2 tier audit): the fused
//! `fma3` vector path. Registered in unsafe-capsules.json; SAFETY.md
//! beside this file (the sibling capsules' contract applies verbatim).
//!
//! WHY THIS EXISTS: the tier audit measured `fma3` dispatched to the
//! scalar twin on x86 — and baseline x86-64 has no compile-time FMA,
//! so `f64::mul_add` lowers to a per-element libm CALL (the same
//! hazard the fs-roofline peak probe hit). `_mm256_fmadd_pd` is the
//! honest fused path.
//!
//! Bitwise contract: element-wise fused multiply-add — each lane is
//! EXACTLY `a[i].mul_add(b[i], c[i])` (both are a single IEEE fused
//! operation), so the vector path is bit-identical to the scalar twin
//! per element; the non-multiple-of-4 tail delegates to the twin.
#![allow(unsafe_code)] // registered capsule — see SAFETY.md beside this file

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_add_ps,
    _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_fmadd_ps,
    _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_storeu_pd, _mm256_storeu_ps,
};

/// Safe façade: AVX2+FMA fused `out[i] = a[i]·b[i] + c[i]`, else the
/// scalar twin. Unconditionally safe — features re-checked at runtime.
pub fn fma3(a: &[f64], b: &[f64], c: &[f64], out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: avx2+fma verified on this CPU immediately above.
            return unsafe { fma3_256(a, b, c, out) };
        }
    }
    crate::scalar::fma3(a, b, c, out);
}

/// AVX2+FMA body: 4 lanes per iteration, tails to the scalar twin.
///
/// # Safety
/// Requires avx2+fma (verified by the façade). All loads/stores use
/// chunk-array pointers with exact 4-element extents.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma3_256(a: &[f64], b: &[f64], c: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len(), "fma3 length mismatch");
    assert_eq!(a.len(), c.len(), "fma3 length mismatch");
    assert_eq!(a.len(), out.len(), "fma3 length mismatch");
    let (ac, at) = a.as_chunks::<4>();
    let (bc, bt) = b.as_chunks::<4>();
    let (cc, ct) = c.as_chunks::<4>();
    let (oc, ot) = out.as_chunks_mut::<4>();
    // SAFETY: chunk-array pointers, exact 4-lane extents per chunk.
    unsafe {
        for (((ak, bk), ck), ok) in ac.iter().zip(bc).zip(cc).zip(oc) {
            let va = _mm256_loadu_pd(ak.as_ptr());
            let vb = _mm256_loadu_pd(bk.as_ptr());
            let vc = _mm256_loadu_pd(ck.as_ptr());
            _mm256_storeu_pd(ok.as_mut_ptr(), _mm256_fmadd_pd(va, vb, vc));
        }
    }
    crate::scalar::fma3(at, bt, ct, ot);
}

/// Elementwise fused multiply-accumulate façade (bead 9ekv):
/// `acc[i] = a[i]·b[i] + acc[i]` — AVX2+FMA when available, the scalar
/// twin otherwise. BITWISE across paths (independent per-element fused
/// chains; the vector tail runs under `target_feature(fma)`, so even
/// its scalar `mul_add` is a single fused instruction, never libm).
///
/// # Panics
/// Structured panics on length mismatches.
pub fn fmacc(a: &[f64], b: &[f64], acc: &mut [f64]) {
    assert!(
        a.len() == acc.len() && b.len() == acc.len(),
        "fmacc length mismatch (programmer error)"
    );
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: feature availability re-verified immediately above.
        unsafe { fmacc_256(a, b, acc) };
        return;
    }
    crate::scalar::fmacc(a, b, acc);
}

/// # Safety
/// Requires avx2+fma; lengths equal (asserted by the façade); 4-f64
/// unaligned loads/stores; the scalar tail stays fused under the
/// enabled feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmacc_256(a: &[f64], b: &[f64], acc: &mut [f64]) {
    use core::arch::x86_64::{_mm256_fmadd_pd, _mm256_loadu_pd, _mm256_storeu_pd};
    let n = acc.len();
    let full = (n / 4) * 4;
    // SAFETY: offsets bounded by the equal asserted lengths.
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let cp = acc.as_mut_ptr();
        let mut i = 0;
        while i < full {
            let v = _mm256_fmadd_pd(
                _mm256_loadu_pd(ap.add(i)),
                _mm256_loadu_pd(bp.add(i)),
                _mm256_loadu_pd(cp.add(i)),
            );
            _mm256_storeu_pd(cp.add(i), v);
            i += 4;
        }
        for i in full..n {
            *cp.add(i) = (*ap.add(i)).mul_add(*bp.add(i), *cp.add(i));
        }
    }
}

/// Safe façade: AVX2+FMA `y[i] = a * x[i] + y[i]` (f32, 8-lane fused), else scalar twin.
pub fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(
        x.len(),
        y.len(),
        "axpy_f32 length mismatch (programmer error)"
    );
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: avx2+fma verified on this CPU immediately above.
        return unsafe { axpy_f32_256(a, x, y) };
    }
    crate::scalar::axpy_f32(a, x, y);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_256(a: f32, x: &[f32], y: &mut [f32]) {
    let (xc, xt) = x.as_chunks::<8>();
    let (yc, yt) = y.as_chunks_mut::<8>();
    // SAFETY: chunk-array pointers have exact 8-f32 extents; unaligned-safe.
    unsafe {
        let va = _mm256_set1_ps(a);
        for (xk, yk) in xc.iter().zip(yc) {
            let vx = _mm256_loadu_ps(xk.as_ptr());
            let vy = _mm256_loadu_ps(yk.as_ptr());
            _mm256_storeu_ps(yk.as_mut_ptr(), _mm256_fmadd_ps(va, vx, vy));
        }
    }
    crate::scalar::axpy_f32(a, xt, yt);
}

/// Safe façade: AVX2 `out[i] = a[i] * b[i]` (f32, 8-lane), else scalar twin.
pub fn mul_elem_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len(), "mul_elem_f32 length mismatch");
    assert_eq!(a.len(), out.len(), "mul_elem_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: avx2 verified on this CPU immediately above.
        return unsafe { mul_elem_f32_256(a, b, out) };
    }
    crate::scalar::mul_elem_f32(a, b, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_elem_f32_256(a: &[f32], b: &[f32], out: &mut [f32]) {
    let (ac, at) = a.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    let (oc, ot) = out.as_chunks_mut::<8>();
    // SAFETY: chunk-array pointers have exact 8-f32 extents; unaligned-safe.
    unsafe {
        for ((ak, bk), ok) in ac.iter().zip(bc).zip(oc) {
            let v = _mm256_mul_ps(_mm256_loadu_ps(ak.as_ptr()), _mm256_loadu_ps(bk.as_ptr()));
            _mm256_storeu_ps(ok.as_mut_ptr(), v);
        }
    }
    crate::scalar::mul_elem_f32(at, bt, ot);
}

/// Safe façade: AVX2+FMA `out[i] = a[i] * b[i] + c[i]` (f32, 8-lane fused), else scalar twin.
pub fn fma3_f32(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len(), "fma3_f32 length mismatch");
    assert_eq!(a.len(), c.len(), "fma3_f32 length mismatch");
    assert_eq!(a.len(), out.len(), "fma3_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: avx2+fma verified on this CPU immediately above.
        return unsafe { fma3_f32_256(a, b, c, out) };
    }
    crate::scalar::fma3_f32(a, b, c, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma3_f32_256(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    let (ac, at) = a.as_chunks::<8>();
    let (bc, bt) = b.as_chunks::<8>();
    let (cc, ct) = c.as_chunks::<8>();
    let (oc, ot) = out.as_chunks_mut::<8>();
    // SAFETY: chunk-array pointers have exact 8-f32 extents; unaligned-safe.
    unsafe {
        for (((ak, bk), ck), ok) in ac.iter().zip(bc).zip(cc).zip(oc) {
            let v = _mm256_fmadd_ps(
                _mm256_loadu_ps(ak.as_ptr()),
                _mm256_loadu_ps(bk.as_ptr()),
                _mm256_loadu_ps(ck.as_ptr()),
            );
            _mm256_storeu_ps(ok.as_mut_ptr(), v);
        }
    }
    crate::scalar::fma3_f32(at, bt, ct, ot);
}

/// Safe façade: AVX2+FMA fixed-shape `dot_f32`, else scalar twin.
#[must_use]
pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "dot_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: avx2+fma verified on this CPU immediately above.
        return unsafe { dot_f32_256(x, y) };
    }
    crate::scalar::dot_f32(x, y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_256(x: &[f32], y: &[f32]) -> f32 {
    let (xc, xt) = x.as_chunks::<8>();
    let (yc, yt) = y.as_chunks::<8>();
    // SAFETY: chunk-array pointers have exact 8-f32 extents; unaligned-safe.
    let vec_part = unsafe {
        let mut acc = _mm256_setzero_ps();
        for (xk, yk) in xc.iter().zip(yc) {
            acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(xk.as_ptr()),
                _mm256_loadu_ps(yk.as_ptr()),
                acc,
            );
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
        _mm_cvtss_f32(s1)
    };
    vec_part + crate::scalar::dot_f32(xt, yt)
}
