//! WASM SIMD128 Tier-1w capsule (bead `frankensim-wf-root-guzez.1.5`, E0.5).
//!
//! WebAssembly 128-bit vector (`v128`) SIMD intrinsics behind safe façades.
//! Scalar referee handles tails and fallback.
#![allow(unsafe_code)] // registered capsule — see SAFETY.md beside this file

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
use core::arch::wasm32::{
    f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, f64x2_add, f64x2_extract_lane,
    f64x2_mul, f64x2_splat, v128, v128_load, v128_store,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
#[inline(always)]
unsafe fn ld<T>(p: *const T) -> v128 {
    // SAFETY: caller guarantees `p` points to 16 readable bytes inside a live chunk.
    unsafe { v128_load(p.cast::<v128>()) }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
#[inline(always)]
unsafe fn st<T>(p: *mut T, v: v128) {
    // SAFETY: caller guarantees `p` points to 16 writable bytes inside an exclusive chunk.
    unsafe { v128_store(p.cast::<v128>(), v) }
}

/// y[i] = a * x[i] + y[i]
pub fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "axpy length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((xc, xt), (yc, yt)) = (x.as_chunks::<2>(), y.as_chunks_mut::<2>());
        // SAFETY: exact 2-f64 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            let va = f64x2_splat(a);
            for (xk, yk) in xc.iter().zip(yc) {
                st(
                    yk.as_mut_ptr(),
                    f64x2_add(f64x2_mul(va, ld(xk.as_ptr())), ld(yk.as_ptr())),
                );
            }
        }
        return crate::scalar::axpy(a, xt, yt);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::axpy(a, x, y);
}

/// x[i] *= a
pub fn scale(a: f64, x: &mut [f64]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let (xc, xt) = x.as_chunks_mut::<2>();
        // SAFETY: exact 2-f64 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            let va = f64x2_splat(a);
            for xk in xc {
                st(xk.as_mut_ptr(), f64x2_mul(va, ld(xk.as_ptr())));
            }
        }
        return crate::scalar::scale(a, xt);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::scale(a, x);
}

/// out[i] = a[i] * b[i]
pub fn mul_elem(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len(), "mul_elem length mismatch");
    assert_eq!(a.len(), out.len(), "mul_elem length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((ac, at), (bc, bt), (oc, ot)) = (
            a.as_chunks::<2>(),
            b.as_chunks::<2>(),
            out.as_chunks_mut::<2>(),
        );
        // SAFETY: exact 2-f64 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            for ((ak, bk), ok) in ac.iter().zip(bc).zip(oc) {
                st(ok.as_mut_ptr(), f64x2_mul(ld(ak.as_ptr()), ld(bk.as_ptr())));
            }
        }
        return crate::scalar::mul_elem(at, bt, ot);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::mul_elem(a, b, out);
}

/// out[i] = a[i] * b[i] + c[i]
pub fn fma3(a: &[f64], b: &[f64], c: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len(), "fma3 length mismatch");
    assert_eq!(a.len(), c.len(), "fma3 length mismatch");
    assert_eq!(a.len(), out.len(), "fma3 length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((ac, at), (bc, bt), (cc, ct), (oc, ot)) = (
            a.as_chunks::<2>(),
            b.as_chunks::<2>(),
            c.as_chunks::<2>(),
            out.as_chunks_mut::<2>(),
        );
        // SAFETY: exact 2-f64 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            for (((ak, bk), ck), ok) in ac.iter().zip(bc).zip(cc).zip(oc) {
                let p = f64x2_mul(ld(ak.as_ptr()), ld(bk.as_ptr()));
                st(ok.as_mut_ptr(), f64x2_add(p, ld(ck.as_ptr())));
            }
        }
        return crate::scalar::fma3(at, bt, ct, ot);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::fma3(a, b, c, out);
}

/// acc[i] = a[i] * b[i] + acc[i]
pub fn fmacc(a: &[f64], b: &[f64], acc: &mut [f64]) {
    assert_eq!(a.len(), b.len(), "fmacc length mismatch");
    assert_eq!(a.len(), acc.len(), "fmacc length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((ac, at), (bc, bt), (oc, ot)) = (
            a.as_chunks::<2>(),
            b.as_chunks::<2>(),
            acc.as_chunks_mut::<2>(),
        );
        // SAFETY: exact 2-f64 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            for ((ak, bk), ok) in ac.iter().zip(bc).zip(oc) {
                let p = f64x2_mul(ld(ak.as_ptr()), ld(bk.as_ptr()));
                st(ok.as_mut_ptr(), f64x2_add(p, ld(ok.as_ptr())));
            }
        }
        return crate::scalar::fmacc(at, bt, ot);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::fmacc(a, b, acc);
}

/// dot product
#[must_use]
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((xc, xt), (yc, yt)) = (x.as_chunks::<2>(), y.as_chunks::<2>());
        // SAFETY: exact 2-f64 (16-byte) array chunks; v128 load is unaligned-safe.
        let sum = unsafe {
            let mut vsum = f64x2_splat(0.0);
            for (xk, yk) in xc.iter().zip(yc) {
                vsum = f64x2_add(vsum, f64x2_mul(ld(xk.as_ptr()), ld(yk.as_ptr())));
            }
            f64x2_extract_lane::<0>(vsum) + f64x2_extract_lane::<1>(vsum)
        };
        return sum + crate::scalar::dot(xt, yt);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::dot(x, y)
}

/// Sum elements
#[must_use]
pub fn sum(x: &[f64]) -> f64 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let (xc, xt) = x.as_chunks::<2>();
        // SAFETY: exact 2-f64 (16-byte) array chunks; v128 load is unaligned-safe.
        let total = unsafe {
            let mut vsum = f64x2_splat(0.0);
            for xk in xc {
                vsum = f64x2_add(vsum, ld(xk.as_ptr()));
            }
            f64x2_extract_lane::<0>(vsum) + f64x2_extract_lane::<1>(vsum)
        };
        return total + crate::scalar::sum(xt);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::sum(x)
}

/// Single-precision `y[i] = a * x[i] + y[i]` (4-lane WASM SIMD128, scalar fallback).
pub fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32 length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((xc, xt), (yc, yt)) = (x.as_chunks::<4>(), y.as_chunks_mut::<4>());
        // SAFETY: exact 4-f32 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            let va = f32x4_splat(a);
            for (xk, yk) in xc.iter().zip(yc) {
                st(
                    yk.as_mut_ptr(),
                    f32x4_add(f32x4_mul(va, ld(xk.as_ptr())), ld(yk.as_ptr())),
                );
            }
        }
        return crate::scalar::axpy_f32(a, xt, yt);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::axpy_f32(a, x, y);
}

/// Single-precision `out[i] = a[i] * b[i]` (4-lane WASM SIMD128, scalar fallback).
pub fn mul_elem_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len(), "mul_elem_f32 length mismatch");
    assert_eq!(a.len(), out.len(), "mul_elem_f32 length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((ac, at), (bc, bt), (oc, ot)) = (
            a.as_chunks::<4>(),
            b.as_chunks::<4>(),
            out.as_chunks_mut::<4>(),
        );
        // SAFETY: exact 4-f32 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            for ((ak, bk), ok) in ac.iter().zip(bc).zip(oc) {
                st(ok.as_mut_ptr(), f32x4_mul(ld(ak.as_ptr()), ld(bk.as_ptr())));
            }
        }
        return crate::scalar::mul_elem_f32(at, bt, ot);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::mul_elem_f32(a, b, out);
}

/// Single-precision `out[i] = a[i] * b[i] + c[i]` (4-lane WASM SIMD128, scalar fallback).
pub fn fma3_f32(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len(), "fma3_f32 length mismatch");
    assert_eq!(a.len(), c.len(), "fma3_f32 length mismatch");
    assert_eq!(a.len(), out.len(), "fma3_f32 length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((ac, at), (bc, bt), (cc, ct), (oc, ot)) = (
            a.as_chunks::<4>(),
            b.as_chunks::<4>(),
            c.as_chunks::<4>(),
            out.as_chunks_mut::<4>(),
        );
        // SAFETY: exact 4-f32 (16-byte) array chunks; v128 load/store is unaligned-safe.
        unsafe {
            for (((ak, bk), ck), ok) in ac.iter().zip(bc).zip(cc).zip(oc) {
                let p = f32x4_mul(ld(ak.as_ptr()), ld(bk.as_ptr()));
                st(ok.as_mut_ptr(), f32x4_add(p, ld(ck.as_ptr())));
            }
        }
        return crate::scalar::fma3_f32(at, bt, ct, ot);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::fma3_f32(a, b, c, out);
}

/// Single-precision dot product (4-lane WASM SIMD128, scalar fallback).
#[must_use]
pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "dot_f32 length mismatch");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        let ((xc, xt), (yc, yt)) = (x.as_chunks::<4>(), y.as_chunks::<4>());
        // SAFETY: exact 4-f32 (16-byte) array chunks; v128 load is unaligned-safe.
        let sum = unsafe {
            let mut vsum = f32x4_splat(0.0);
            for (xk, yk) in xc.iter().zip(yc) {
                vsum = f32x4_add(vsum, f32x4_mul(ld(xk.as_ptr()), ld(yk.as_ptr())));
            }
            (f32x4_extract_lane::<0>(vsum) + f32x4_extract_lane::<1>(vsum))
                + (f32x4_extract_lane::<2>(vsum) + f32x4_extract_lane::<3>(vsum))
        };
        return sum + crate::scalar::dot_f32(xt, yt);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    crate::scalar::dot_f32(x, y)
}
