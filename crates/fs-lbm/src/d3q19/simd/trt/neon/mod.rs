//! NEON lane capsule for general-force, solid-masked D3Q19 TRT tile collision.
//!
//! Two vector lanes are two independent cells. Processes rest population plus
//! nine opposite pairs in the exact operation order of `collide_trt3`.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::aarch64::{
    float64x2_t, uint64x2_t, vaddq_f64, vbslq_f64, vdupq_n_f64, vld1q_f64, vld1q_u64, vmulq_f64,
    vst1q_f64, vsubq_f64,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::validate_output;
use crate::d3q19::{CollisionError3, E3, OPP3, Q3, TILE_CELLS, W3};

pub(super) fn selected_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
    magic: f64,
) -> Result<(), (usize, CollisionError3)> {
    assert!(
        TILE_CELLS.is_multiple_of(2),
        "D3Q19 NEON tile extent must be a multiple of two"
    );
    // SAFETY: NEON is architectural on aarch64; fixed 64-cell tile references
    // prove every two-lane load/store stays in bounds.
    unsafe { kernel_neon(input, output, macros, solid_mask, tau, magic) };
    validate_output(output, solid_mask)
}

#[inline]
unsafe fn store_masked(ptr: *mut f64, value: float64x2_t, chunk_solid: u64, keep_old: uint64x2_t) {
    // SAFETY: caller guarantees `ptr` points to two contiguous valid `f64` elements.
    unsafe {
        if chunk_solid == 0 {
            vst1q_f64(ptr, value);
        } else {
            let old = vld1q_f64(ptr);
            vst1q_f64(ptr, vbslq_f64(keep_old, old, value));
        }
    }
}

#[inline]
unsafe fn eq_dir(
    dir: usize,
    rho: float64x2_t,
    ux: float64x2_t,
    uy: float64x2_t,
    uz: float64x2_t,
    usq: float64x2_t,
) -> float64x2_t {
    // SAFETY: NEON is architectural on aarch64.
    unsafe {
        let ex = vdupq_n_f64(f64::from(E3[dir].0));
        let ey = vdupq_n_f64(f64::from(E3[dir].1));
        let ez = vdupq_n_f64(f64::from(E3[dir].2));
        let eu = vaddq_f64(
            vaddq_f64(vmulq_f64(ex, ux), vmulq_f64(ey, uy)),
            vmulq_f64(ez, uz),
        );
        let poly = vsubq_f64(
            vaddq_f64(
                vaddq_f64(vdupq_n_f64(1.0), vmulq_f64(vdupq_n_f64(3.0), eu)),
                vmulq_f64(vmulq_f64(vdupq_n_f64(4.5), eu), eu),
            ),
            vmulq_f64(vdupq_n_f64(1.5), usq),
        );
        vmulq_f64(vmulq_f64(vdupq_n_f64(W3[dir]), rho), poly)
    }
}

unsafe fn kernel_neon(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
    magic: f64,
) {
    const LANES: usize = 2;
    let even_rate = 1.0 / tau;
    let odd_rate = 1.0 / (0.5 + magic / (tau - 0.5));
    let even_source_factor = 1.0 - 0.5 * even_rate;
    let odd_source_factor = 1.0 - 0.5 * odd_rate;
    let rest_source_coeff = even_source_factor * 3.0 * W3[0];

    // SAFETY: every offset is a multiple of two below TILE_CELLS=64.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let half = vdupq_n_f64(0.5);
        let three = vdupq_n_f64(3.0);
        let nine = vdupq_n_f64(9.0);
        let even_rate_v = vdupq_n_f64(even_rate);
        let neg_even_rate_v = vdupq_n_f64(-even_rate);
        let neg_odd_rate_v = vdupq_n_f64(-odd_rate);
        let even_sf_v = vdupq_n_f64(even_source_factor);
        let odd_sf_v = vdupq_n_f64(odd_source_factor);
        let rest_sf_v = vdupq_n_f64(rest_source_coeff);

        for offset in (0..TILE_CELLS).step_by(LANES) {
            let chunk_solid = (solid_mask >> offset) & 0b11;
            if chunk_solid == 0b11 {
                continue;
            }
            let keep_bits: [u64; 2] = [
                if (chunk_solid & 1) != 0 { u64::MAX } else { 0 },
                if (chunk_solid & 2) != 0 { u64::MAX } else { 0 },
            ];
            let keep_old = vld1q_u64(keep_bits.as_ptr());

            let rho = vld1q_f64(macros.rho.as_ptr().add(offset));
            let ux = vld1q_f64(macros.velocity[0].as_ptr().add(offset));
            let uy = vld1q_f64(macros.velocity[1].as_ptr().add(offset));
            let uz = vld1q_f64(macros.velocity[2].as_ptr().add(offset));
            let fx = vld1q_f64(macros.force[0].as_ptr().add(offset));
            let fy = vld1q_f64(macros.force[1].as_ptr().add(offset));
            let fz = vld1q_f64(macros.force[2].as_ptr().add(offset));
            let usq = vaddq_f64(
                vaddq_f64(vmulq_f64(ux, ux), vmulq_f64(uy, uy)),
                vmulq_f64(uz, uz),
            );
            let uf = vaddq_f64(
                vaddq_f64(
                    vaddq_f64(zero, vmulq_f64(ux, fx)),
                    vmulq_f64(uy, fy),
                ),
                vmulq_f64(uz, fz),
            );
            let three_uf = vmulq_f64(three, uf);

            let f0 = vld1q_f64(input[0].as_ptr().add(offset));
            let eq0 = eq_dir(0, rho, ux, uy, uz, usq);
            let post0 = vsubq_f64(
                vsubq_f64(f0, vmulq_f64(even_rate_v, vsubq_f64(f0, eq0))),
                vmulq_f64(rest_sf_v, uf),
            );
            store_masked(output[0].as_mut_ptr().add(offset), post0, chunk_solid, keep_old);

            for q in (1..Q3).step_by(2) {
                let opp = OPP3[q];
                let fq = vld1q_f64(input[q].as_ptr().add(offset));
                let fopp = vld1q_f64(input[opp].as_ptr().add(offset));
                let eq_q = eq_dir(q, rho, ux, uy, uz, usq);
                let eq_opp = eq_dir(opp, rho, ux, uy, uz, usq);
                let neq = vsubq_f64(fq, eq_q);
                let neq_opp = vsubq_f64(fopp, eq_opp);
                let even = vmulq_f64(half, vaddq_f64(neq, neq_opp));
                let odd = vmulq_f64(half, vsubq_f64(neq, neq_opp));

                let ex = vdupq_n_f64(f64::from(E3[q].0));
                let ey = vdupq_n_f64(f64::from(E3[q].1));
                let ez = vdupq_n_f64(f64::from(E3[q].2));
                let eu = vaddq_f64(
                    vaddq_f64(vaddq_f64(zero, vmulq_f64(ex, ux)), vmulq_f64(ey, uy)),
                    vmulq_f64(ez, uz),
                );
                let ef = vaddq_f64(
                    vaddq_f64(vaddq_f64(zero, vmulq_f64(ex, fx)), vmulq_f64(ey, fy)),
                    vmulq_f64(ez, fz),
                );
                let wq = vdupq_n_f64(W3[q]);
                let source_even = vmulq_f64(
                    wq,
                    vsubq_f64(vmulq_f64(vmulq_f64(nine, eu), ef), three_uf),
                );
                let source_odd = vmulq_f64(vdupq_n_f64(3.0 * W3[q]), ef);
                let even_change = vaddq_f64(
                    vmulq_f64(neg_even_rate_v, even),
                    vmulq_f64(even_sf_v, source_even),
                );
                let odd_change = vaddq_f64(
                    vmulq_f64(neg_odd_rate_v, odd),
                    vmulq_f64(odd_sf_v, source_odd),
                );
                let post_q = vaddq_f64(vaddq_f64(fq, even_change), odd_change);
                let post_opp = vsubq_f64(vaddq_f64(fopp, even_change), odd_change);
                store_masked(output[q].as_mut_ptr().add(offset), post_q, chunk_solid, keep_old);
                store_masked(output[opp].as_mut_ptr().add(offset), post_opp, chunk_solid, keep_old);
            }
        }
    }
}
