//! AVX2 lane capsule for general-force, solid-masked D3Q19 BGK tile collision.
//!
//! Four vector lanes are four independent cells. Every arithmetic operation
//! reproduces `collide_cell3(Bgk)` bit-for-bit, including `.sum::<f64>()`'s
//! `+0.0` fold start in `eu` and `guo_projection3`, and preserves masked solid
//! output lanes verbatim.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::x86_64::{
    _mm256_add_pd, _mm256_blendv_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_mul_pd,
    _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::{
    D3q19GeneralBgkSimdTier, GeneralBgkKernel, scalar_kernel, selected_x86_tier_for,
    validate_output,
};
use crate::d3q19::{CollisionError3, E3, Q3, TILE_CELLS, W3};

pub(super) fn select_kernel() -> (GeneralBgkKernel, D3q19GeneralBgkSimdTier) {
    let avx2_available = std::arch::is_x86_feature_detected!("avx2");
    let fma_available = std::arch::is_x86_feature_detected!("fma");
    let tier = selected_x86_tier_for(avx2_available, fma_available);
    if tier == D3q19GeneralBgkSimdTier::Avx2 {
        (selected_kernel, tier)
    } else {
        (scalar_kernel, D3q19GeneralBgkSimdTier::Scalar)
    }
}

fn selected_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
) -> Result<(), (usize, CollisionError3)> {
    assert!(
        TILE_CELLS.is_multiple_of(4),
        "D3Q19 AVX2 tile extent must be a multiple of four"
    );
    // SAFETY: `selected_kernel` enters the dispatch table only through
    // `select_kernel` after AVX2+FMA feature detection.
    unsafe { kernel_256(input, output, macros, solid_mask, tau) };
    validate_output(output, solid_mask)
}

/// # Safety
/// Caller must have verified AVX2+FMA support. All tile borrows are fixed-size,
/// non-aliasing 64-element slices and offsets iterate by 4 below 64.
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_256(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
) {
    const LANES: usize = 4;
    // SAFETY: every offset is a multiple of four below TILE_CELLS=64, so each
    // unaligned four-lane load/store stays strictly within `[f64; 64]`.
    unsafe {
        let zero = _mm256_set1_pd(0.0);
        let one = _mm256_set1_pd(1.0);
        let three = _mm256_set1_pd(3.0);
        let four_point_five = _mm256_set1_pd(4.5);
        let one_point_five = _mm256_set1_pd(1.5);
        let cs2_v = _mm256_set1_pd(1.0 / 3.0);
        let cs4_v = _mm256_set1_pd((1.0 / 3.0) * (1.0 / 3.0));
        let tau_v = _mm256_set1_pd(tau);
        let coefficient = _mm256_set1_pd(1.0 - 0.5 / tau);
        let all_ones = f64::from_bits(u64::MAX);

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

            for direction in 0..Q3 {
                let population = _mm256_loadu_pd(input[direction].as_ptr().add(offset));
                let ex = _mm256_set1_pd(f64::from(E3[direction].0));
                let ey = _mm256_set1_pd(f64::from(E3[direction].1));
                let ez = _mm256_set1_pd(f64::from(E3[direction].2));
                let weight = _mm256_set1_pd(W3[direction]);
                let ex_ux = _mm256_mul_pd(ex, ux);
                let ey_uy = _mm256_mul_pd(ey, uy);
                let ez_uz = _mm256_mul_pd(ez, uz);

                let eu_eq = _mm256_add_pd(_mm256_add_pd(ex_ux, ey_uy), ez_uz);
                let polynomial = _mm256_sub_pd(
                    _mm256_add_pd(
                        _mm256_add_pd(one, _mm256_mul_pd(three, eu_eq)),
                        _mm256_mul_pd(_mm256_mul_pd(four_point_five, eu_eq), eu_eq),
                    ),
                    _mm256_mul_pd(one_point_five, usq),
                );
                let equilibrium = _mm256_mul_pd(_mm256_mul_pd(weight, rho), polynomial);

                let eu_force =
                    _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(zero, ex_ux), ey_uy), ez_uz);
                let tx = _mm256_mul_pd(
                    _mm256_add_pd(
                        _mm256_div_pd(_mm256_sub_pd(ex, ux), cs2_v),
                        _mm256_div_pd(_mm256_mul_pd(eu_force, ex), cs4_v),
                    ),
                    fx,
                );
                let ty = _mm256_mul_pd(
                    _mm256_add_pd(
                        _mm256_div_pd(_mm256_sub_pd(ey, uy), cs2_v),
                        _mm256_div_pd(_mm256_mul_pd(eu_force, ey), cs4_v),
                    ),
                    fy,
                );
                let tz = _mm256_mul_pd(
                    _mm256_add_pd(
                        _mm256_div_pd(_mm256_sub_pd(ez, uz), cs2_v),
                        _mm256_div_pd(_mm256_mul_pd(eu_force, ez), cs4_v),
                    ),
                    fz,
                );
                let projection = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(zero, tx), ty), tz);
                let forcing = _mm256_mul_pd(_mm256_mul_pd(coefficient, weight), projection);
                let relaxed = _mm256_div_pd(_mm256_sub_pd(equilibrium, population), tau_v);
                let value = _mm256_add_pd(_mm256_add_pd(population, relaxed), forcing);
                let out_ptr = output[direction].as_mut_ptr().add(offset);
                if chunk_solid == 0 {
                    _mm256_storeu_pd(out_ptr, value);
                } else {
                    let old = _mm256_loadu_pd(out_ptr);
                    _mm256_storeu_pd(out_ptr, _mm256_blendv_pd(value, old, keep_old));
                }
            }
        }
    }
}
