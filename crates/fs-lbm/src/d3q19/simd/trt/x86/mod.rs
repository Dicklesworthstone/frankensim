//! AVX2 lane capsule for general-force, solid-masked D3Q19 TRT tile collision.
//!
//! Four vector lanes are four independent cells. Processes rest population plus
//! nine opposite pairs in the exact operation order of `collide_trt3`.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::x86_64::{
    __m256d, _mm256_add_pd, _mm256_blendv_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd,
    _mm256_storeu_pd, _mm256_sub_pd,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::{
    D3q19TrtSimdTier, TrtKernel, scalar_kernel, selected_x86_tier_for, validate_output,
};
use crate::d3q19::{CollisionError3, E3, OPP3, Q3, TILE_CELLS, W3};

pub(super) fn select_kernel() -> (TrtKernel, D3q19TrtSimdTier) {
    let avx2_available = std::arch::is_x86_feature_detected!("avx2");
    let fma_available = std::arch::is_x86_feature_detected!("fma");
    let tier = selected_x86_tier_for(avx2_available, fma_available);
    if tier == D3q19TrtSimdTier::Avx2 {
        (selected_kernel, tier)
    } else {
        (scalar_kernel, D3q19TrtSimdTier::Scalar)
    }
}

fn selected_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
    magic: f64,
) -> Result<(), (usize, CollisionError3)> {
    assert!(
        TILE_CELLS.is_multiple_of(4),
        "D3Q19 AVX2 tile extent must be a multiple of four"
    );
    // SAFETY: `selected_kernel` enters the dispatch table only after AVX2+FMA
    // feature detection in `select_kernel`.
    unsafe { kernel_256(input, output, macros, solid_mask, tau, magic) };
    validate_output(output, solid_mask)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn store_masked(ptr: *mut f64, value: __m256d, chunk_solid: u64, keep_old: __m256d) {
    // SAFETY: caller guarantees `ptr` points to four contiguous valid `f64` elements.
    unsafe {
        if chunk_solid == 0 {
            _mm256_storeu_pd(ptr, value);
        } else {
            let old = _mm256_loadu_pd(ptr);
            _mm256_storeu_pd(ptr, _mm256_blendv_pd(value, old, keep_old));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn eq_dir(
    dir: usize,
    rho: __m256d,
    ux: __m256d,
    uy: __m256d,
    uz: __m256d,
    usq: __m256d,
) -> __m256d {
    // SAFETY: caller established AVX2+FMA.
    unsafe {
        let ex = _mm256_set1_pd(f64::from(E3[dir].0));
        let ey = _mm256_set1_pd(f64::from(E3[dir].1));
        let ez = _mm256_set1_pd(f64::from(E3[dir].2));
        let eu = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(ex, ux), _mm256_mul_pd(ey, uy)),
            _mm256_mul_pd(ez, uz),
        );
        let poly = _mm256_sub_pd(
            _mm256_add_pd(
                _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(_mm256_set1_pd(3.0), eu)),
                _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(4.5), eu), eu),
            ),
            _mm256_mul_pd(_mm256_set1_pd(1.5), usq),
        );
        _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(W3[dir]), rho), poly)
    }
}

/// # Safety
/// Caller must have verified AVX2+FMA support. Tile borrows are fixed 64-element
/// non-aliasing arrays and offsets iterate by 4 below 64.
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_256(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
    magic: f64,
) {
    const LANES: usize = 4;
    let even_rate = 1.0 / tau;
    let odd_rate = 1.0 / (0.5 + magic / (tau - 0.5));
    let even_source_factor = 1.0 - 0.5 * even_rate;
    let odd_source_factor = 1.0 - 0.5 * odd_rate;
    let rest_source_coeff = even_source_factor * 3.0 * W3[0];
    let all_ones = f64::from_bits(u64::MAX);

    // SAFETY: every offset is a multiple of four below TILE_CELLS=64.
    unsafe {
        let zero = _mm256_set1_pd(0.0);
        let half = _mm256_set1_pd(0.5);
        let three = _mm256_set1_pd(3.0);
        let nine = _mm256_set1_pd(9.0);
        let even_rate_v = _mm256_set1_pd(even_rate);
        let neg_even_rate_v = _mm256_set1_pd(-even_rate);
        let neg_odd_rate_v = _mm256_set1_pd(-odd_rate);
        let even_sf_v = _mm256_set1_pd(even_source_factor);
        let odd_sf_v = _mm256_set1_pd(odd_source_factor);
        let rest_sf_v = _mm256_set1_pd(rest_source_coeff);

        for offset in (0..TILE_CELLS).step_by(LANES) {
            let chunk_solid = (solid_mask >> offset) & 0b1111;
            if chunk_solid == 0b1111 {
                continue;
            }
            let keep_bits: [f64; 4] = [
                if (chunk_solid & 1) != 0 { all_ones } else { 0.0 },
                if (chunk_solid & 2) != 0 { all_ones } else { 0.0 },
                if (chunk_solid & 4) != 0 { all_ones } else { 0.0 },
                if (chunk_solid & 8) != 0 { all_ones } else { 0.0 },
            ];
            let keep_old = _mm256_loadu_pd(keep_bits.as_ptr());

            let rho = _mm256_loadu_pd(macros.rho.as_ptr().add(offset));
            let ux = _mm256_loadu_pd(macros.velocity[0].as_ptr().add(offset));
            let uy = _mm256_loadu_pd(macros.velocity[1].as_ptr().add(offset));
            let uz = _mm256_loadu_pd(macros.velocity[2].as_ptr().add(offset));
            let fx = _mm256_loadu_pd(macros.force[0].as_ptr().add(offset));
            let fy = _mm256_loadu_pd(macros.force[1].as_ptr().add(offset));
            let fz = _mm256_loadu_pd(macros.force[2].as_ptr().add(offset));
            let usq = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(ux, ux), _mm256_mul_pd(uy, uy)),
                _mm256_mul_pd(uz, uz),
            );
            let uf = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_add_pd(zero, _mm256_mul_pd(ux, fx)),
                    _mm256_mul_pd(uy, fy),
                ),
                _mm256_mul_pd(uz, fz),
            );
            let three_uf = _mm256_mul_pd(three, uf);

            let f0 = _mm256_loadu_pd(input[0].as_ptr().add(offset));
            let eq0 = eq_dir(0, rho, ux, uy, uz, usq);
            let post0 = _mm256_sub_pd(
                _mm256_sub_pd(f0, _mm256_mul_pd(even_rate_v, _mm256_sub_pd(f0, eq0))),
                _mm256_mul_pd(rest_sf_v, uf),
            );
            store_masked(output[0].as_mut_ptr().add(offset), post0, chunk_solid, keep_old);

            for q in (1..Q3).step_by(2) {
                let opp = OPP3[q];
                let fq = _mm256_loadu_pd(input[q].as_ptr().add(offset));
                let fopp = _mm256_loadu_pd(input[opp].as_ptr().add(offset));
                let eq_q = eq_dir(q, rho, ux, uy, uz, usq);
                let eq_opp = eq_dir(opp, rho, ux, uy, uz, usq);
                let neq = _mm256_sub_pd(fq, eq_q);
                let neq_opp = _mm256_sub_pd(fopp, eq_opp);
                let even = _mm256_mul_pd(half, _mm256_add_pd(neq, neq_opp));
                let odd = _mm256_mul_pd(half, _mm256_sub_pd(neq, neq_opp));

                let ex = _mm256_set1_pd(f64::from(E3[q].0));
                let ey = _mm256_set1_pd(f64::from(E3[q].1));
                let ez = _mm256_set1_pd(f64::from(E3[q].2));
                let eu = _mm256_add_pd(
                    _mm256_add_pd(_mm256_add_pd(zero, _mm256_mul_pd(ex, ux)), _mm256_mul_pd(ey, uy)),
                    _mm256_mul_pd(ez, uz),
                );
                let ef = _mm256_add_pd(
                    _mm256_add_pd(_mm256_add_pd(zero, _mm256_mul_pd(ex, fx)), _mm256_mul_pd(ey, fy)),
                    _mm256_mul_pd(ez, fz),
                );
                let wq = _mm256_set1_pd(W3[q]);
                let source_even = _mm256_mul_pd(
                    wq,
                    _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(nine, eu), ef), three_uf),
                );
                let source_odd = _mm256_mul_pd(_mm256_set1_pd(3.0 * W3[q]), ef);
                let even_change = _mm256_add_pd(
                    _mm256_mul_pd(neg_even_rate_v, even),
                    _mm256_mul_pd(even_sf_v, source_even),
                );
                let odd_change = _mm256_add_pd(
                    _mm256_mul_pd(neg_odd_rate_v, odd),
                    _mm256_mul_pd(odd_sf_v, source_odd),
                );
                let post_q = _mm256_add_pd(_mm256_add_pd(fq, even_change), odd_change);
                let post_opp = _mm256_sub_pd(_mm256_add_pd(fopp, even_change), odd_change);
                store_masked(output[q].as_mut_ptr().add(offset), post_q, chunk_solid, keep_old);
                store_masked(output[opp].as_mut_ptr().add(offset), post_opp, chunk_solid, keep_old);
            }
        }
    }
}
