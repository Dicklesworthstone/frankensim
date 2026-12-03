//! NEON capsule (aarch64): registered unsafe capsule per unsafe-capsules.json
//! and SAFETY.md in this directory. THE exemplar capsule (unsafe-safety-cases
//! bead): safe façade, <300 lines, scalar-twin equivalence property-tested.
//!
//! Every public function here is SAFE TO CALL: NEON is architecturally
//! guaranteed on aarch64 (no runtime-detection precondition), and all
//! pointer arithmetic derives from `as_chunks::<N>()` fixed-size arrays
//! whose bounds the type system already proved. Tails (the `as_chunks`
//! remainders) are handled by the scalar twin INSIDE each function, so
//! callers never see a partial contract.
#![allow(unsafe_code)] // registered capsule — see SAFETY.md beside this file

use core::arch::aarch64::{
    vaddq_f32, vaddq_f64, vaddvq_f32, vaddvq_f64, vdupq_n_f32, vdupq_n_f64, vfmaq_f32, vfmaq_f64,
    vld1q_f32, vld1q_f64, vmulq_f32, vmulq_f64, vst1q_f32, vst1q_f64,
};

const LANES: usize = 2; // float64x2_t
const LANES_F32: usize = 4; // float32x4_t

/// y[i] = a * x[i] + y[i] (fused, matching the scalar twin's mul_add).
pub fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "axpy length mismatch (programmer error)");
    let (xc, xt) = x.as_chunks::<LANES>();
    let (yc, yt) = y.as_chunks_mut::<LANES>();
    // SAFETY: vld1q/vst1q read/write exactly LANES f64 at addresses of
    // [f64; LANES] arrays produced by as_chunks — inside the allocation,
    // correctly typed. f64 has no invalid bit patterns; vld1q/vst1q do not
    // require alignment.
    unsafe {
        let va = vdupq_n_f64(a);
        for (xk, yk) in xc.iter().zip(yc) {
            let vx = vld1q_f64(xk.as_ptr());
            let vy = vld1q_f64(yk.as_ptr());
            vst1q_f64(yk.as_mut_ptr(), vfmaq_f64(vy, va, vx));
        }
    }
    crate::scalar::axpy(a, xt, yt);
}

/// x[i] *= a.
pub fn scale(a: f64, x: &mut [f64]) {
    // 4x-unrolled (8 elements/iter): the 2-lane loop was MEASURED 1.9x
    // slower than autovectorized scalar on M4 Pro (fz2.2 tier audit) —
    // issue-limited, not data-limited. Element-wise multiply, so the
    // unroll shape cannot change any element's bits.
    let (xc, xt) = x.as_chunks_mut::<8>();
    // SAFETY: as in `axpy` — chunk-array pointers with exact 8-element
    // extents; the four 2-lane loads/stores are disjoint sub-chunks.
    unsafe {
        let va = vdupq_n_f64(a);
        for xk in xc {
            let p = xk.as_mut_ptr();
            let (v0, v1) = (vld1q_f64(p), vld1q_f64(p.add(2)));
            let (v2, v3) = (vld1q_f64(p.add(4)), vld1q_f64(p.add(6)));
            vst1q_f64(p, vmulq_f64(v0, va));
            vst1q_f64(p.add(2), vmulq_f64(v1, va));
            vst1q_f64(p.add(4), vmulq_f64(v2, va));
            vst1q_f64(p.add(6), vmulq_f64(v3, va));
        }
    }
    crate::scalar::scale(a, xt);
}

/// out[i] = a[i] * b[i].
pub fn mul_elem(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len(), "mul_elem length mismatch");
    assert_eq!(a.len(), out.len(), "mul_elem length mismatch");
    let (ac, at) = a.as_chunks::<LANES>();
    let (bc, bt) = b.as_chunks::<LANES>();
    let (oc, ot) = out.as_chunks_mut::<LANES>();
    // SAFETY: as in `axpy`.
    unsafe {
        for ((ak, bk), ok) in ac.iter().zip(bc).zip(oc) {
            let va = vld1q_f64(ak.as_ptr());
            let vb = vld1q_f64(bk.as_ptr());
            vst1q_f64(ok.as_mut_ptr(), vmulq_f64(va, vb));
        }
    }
    crate::scalar::mul_elem(at, bt, ot);
}

/// out[i] = a[i] * b[i] + c[i] (fused).
pub fn fma3(a: &[f64], b: &[f64], c: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), b.len(), "fma3 length mismatch");
    assert_eq!(a.len(), c.len(), "fma3 length mismatch");
    assert_eq!(a.len(), out.len(), "fma3 length mismatch");
    let (ac, at) = a.as_chunks::<LANES>();
    let (bc, bt) = b.as_chunks::<LANES>();
    let (cc, ct) = c.as_chunks::<LANES>();
    let (oc, ot) = out.as_chunks_mut::<LANES>();
    // SAFETY: as in `axpy`.
    unsafe {
        for (((ak, bk), ck), ok) in ac.iter().zip(bc).zip(cc).zip(oc) {
            let va = vld1q_f64(ak.as_ptr());
            let vb = vld1q_f64(bk.as_ptr());
            let vc = vld1q_f64(ck.as_ptr());
            vst1q_f64(ok.as_mut_ptr(), vfmaq_f64(vc, va, vb));
        }
    }
    crate::scalar::fma3(at, bt, ct, ot);
}

/// Σ x[i]·y[i]. FIXED reduction shape for this tier: two 2-lane fused
/// accumulators filled in index order over 4-wide blocks (acc0 ← low half,
/// acc1 ← high half), combined as (acc0 + acc1) then lane-summed low-to-high,
/// then the remainder appended via the scalar twin. Same input → same bits.
#[must_use]
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "dot length mismatch");
    let (xc, xt) = x.as_chunks::<{ 2 * LANES }>();
    let (yc, yt) = y.as_chunks::<{ 2 * LANES }>();
    // SAFETY: pointers into [f64; 4] arrays; `.add(LANES)` stays inside the
    // same 4-element array. Exact LANES extents per load.
    let vec_part = unsafe {
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        for (xk, yk) in xc.iter().zip(yc) {
            acc0 = vfmaq_f64(acc0, vld1q_f64(xk.as_ptr()), vld1q_f64(yk.as_ptr()));
            acc1 = vfmaq_f64(
                acc1,
                vld1q_f64(xk.as_ptr().add(LANES)),
                vld1q_f64(yk.as_ptr().add(LANES)),
            );
        }
        vaddvq_f64(vaddq_f64(acc0, acc1))
    };
    vec_part + crate::scalar::dot(xt, yt)
}

/// Σ x[i]; same fixed two-accumulator shape as [`dot`].
#[must_use]
pub fn sum(x: &[f64]) -> f64 {
    let (xc, xt) = x.as_chunks::<{ 2 * LANES }>();
    // SAFETY: as in `dot`.
    let vec_part = unsafe {
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        for xk in xc {
            acc0 = vaddq_f64(acc0, vld1q_f64(xk.as_ptr()));
            acc1 = vaddq_f64(acc1, vld1q_f64(xk.as_ptr().add(LANES)));
        }
        vaddvq_f64(vaddq_f64(acc0, acc1))
    };
    vec_part + crate::scalar::sum(xt)
}

/// Single-precision `y[i] = a * x[i] + y[i]` (4-lane fused NEON, bitwise vs twin).
pub fn axpy_f32(a: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(
        x.len(),
        y.len(),
        "axpy_f32 length mismatch (programmer error)"
    );
    let (xc, xt) = x.as_chunks::<LANES_F32>();
    let (yc, yt) = y.as_chunks_mut::<LANES_F32>();
    // SAFETY: vld1q_f32/vst1q_f32 operate on exact 4-element array chunks; unaligned-safe.
    unsafe {
        let va = vdupq_n_f32(a);
        for (xk, yk) in xc.iter().zip(yc) {
            let vx = vld1q_f32(xk.as_ptr());
            let vy = vld1q_f32(yk.as_ptr());
            vst1q_f32(yk.as_mut_ptr(), vfmaq_f32(vy, va, vx));
        }
    }
    crate::scalar::axpy_f32(a, xt, yt);
}

/// Single-precision `out[i] = a[i] * b[i]` (4-lane NEON, bitwise vs twin).
pub fn mul_elem_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len(), "mul_elem_f32 length mismatch");
    assert_eq!(a.len(), out.len(), "mul_elem_f32 length mismatch");
    let (ac, at) = a.as_chunks::<LANES_F32>();
    let (bc, bt) = b.as_chunks::<LANES_F32>();
    let (oc, ot) = out.as_chunks_mut::<LANES_F32>();
    // SAFETY: as in `axpy_f32`.
    unsafe {
        for ((ak, bk), ok) in ac.iter().zip(bc).zip(oc) {
            vst1q_f32(
                ok.as_mut_ptr(),
                vmulq_f32(vld1q_f32(ak.as_ptr()), vld1q_f32(bk.as_ptr())),
            );
        }
    }
    crate::scalar::mul_elem_f32(at, bt, ot);
}

/// Single-precision `out[i] = a[i] * b[i] + c[i]` (4-lane fused NEON, bitwise vs twin).
pub fn fma3_f32(a: &[f32], b: &[f32], c: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len(), "fma3_f32 length mismatch");
    assert_eq!(a.len(), c.len(), "fma3_f32 length mismatch");
    assert_eq!(a.len(), out.len(), "fma3_f32 length mismatch");
    let (ac, at) = a.as_chunks::<LANES_F32>();
    let (bc, bt) = b.as_chunks::<LANES_F32>();
    let (cc, ct) = c.as_chunks::<LANES_F32>();
    let (oc, ot) = out.as_chunks_mut::<LANES_F32>();
    // SAFETY: as in `axpy_f32`.
    unsafe {
        for (((ak, bk), ck), ok) in ac.iter().zip(bc).zip(cc).zip(oc) {
            let va = vld1q_f32(ak.as_ptr());
            let vb = vld1q_f32(bk.as_ptr());
            let vc = vld1q_f32(ck.as_ptr());
            vst1q_f32(ok.as_mut_ptr(), vfmaq_f32(vc, va, vb));
        }
    }
    crate::scalar::fma3_f32(at, bt, ct, ot);
}

/// Single-precision dot product: two 4-lane fused NEON accumulators over 8-wide chunks.
#[must_use]
pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "dot_f32 length mismatch");
    let (xc, xt) = x.as_chunks::<{ 2 * LANES_F32 }>();
    let (yc, yt) = y.as_chunks::<{ 2 * LANES_F32 }>();
    // SAFETY: pointers into [f32; 8] arrays; `.add(LANES_F32)` stays inside the 8-element chunk.
    let vec_part = unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        for (xk, yk) in xc.iter().zip(yc) {
            acc0 = vfmaq_f32(acc0, vld1q_f32(xk.as_ptr()), vld1q_f32(yk.as_ptr()));
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(xk.as_ptr().add(LANES_F32)),
                vld1q_f32(yk.as_ptr().add(LANES_F32)),
            );
        }
        vaddvq_f32(vaddq_f32(acc0, acc1))
    };
    vec_part + crate::scalar::dot_f32(xt, yt)
}

/// GEMM microkernels (own registered capsule — bead 8nfp).
pub mod gemm;

/// FFT stage kernels (own registered capsule — bead 8nfp).
pub mod fft;

/// f32 GEMM microkernels (own registered capsule — bead 9ekv scope e).
pub mod gemmf32;

/// Complex-transpose capsule (bead 27d3): the fs-fft six-step tile pass.
pub mod transpose;

pub use fft::r4qrun_f64;
pub use gemm::{btile4x4_f64, mk8x4_f64};
