//! NEON lane capsule for general-force, solid-masked D3Q19 BGK tile collision.
//!
//! Two vector lanes are two independent cells. Every arithmetic operation
//! reproduces `collide_cell3(Bgk)` bit-for-bit, including `.sum::<f64>()`'s
//! `+0.0` fold start in `eu` and `guo_projection3`, and preserves masked solid
//! output lanes verbatim.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::aarch64::{
    vaddq_f64, vbslq_f64, vdivq_f64, vdupq_n_f64, vld1q_f64, vld1q_u64, vmulq_f64, vst1q_f64,
    vsubq_f64,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::validate_output;
use crate::d3q19::{CollisionError3, E3, Q3, TILE_CELLS, W3};

pub(super) fn selected_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
) -> Result<(), (usize, CollisionError3)> {
    assert!(
        TILE_CELLS.is_multiple_of(2),
        "D3Q19 NEON tile extent must be a multiple of two"
    );
    // SAFETY: NEON is architectural on aarch64; fixed 64-cell tile references
    // prove every two-lane load/store extent stays in bounds.
    unsafe { kernel_neon(input, output, macros, solid_mask, tau) };
    validate_output(output, solid_mask)
}

unsafe fn kernel_neon(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
) {
    const LANES: usize = 2;
    // SAFETY: every offset is a multiple of two below TILE_CELLS=64, so each
    // two-lane load and store covers one complete in-bounds chunk.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        let one = vdupq_n_f64(1.0);
        let three = vdupq_n_f64(3.0);
        let four_point_five = vdupq_n_f64(4.5);
        let one_point_five = vdupq_n_f64(1.5);
        let cs2_v = vdupq_n_f64(1.0 / 3.0);
        let cs4_v = vdupq_n_f64((1.0 / 3.0) * (1.0 / 3.0));
        let tau_v = vdupq_n_f64(tau);
        let coefficient = vdupq_n_f64(1.0 - 0.5 / tau);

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

            for direction in 0..Q3 {
                let population = vld1q_f64(input[direction].as_ptr().add(offset));
                let ex = vdupq_n_f64(f64::from(E3[direction].0));
                let ey = vdupq_n_f64(f64::from(E3[direction].1));
                let ez = vdupq_n_f64(f64::from(E3[direction].2));
                let weight = vdupq_n_f64(W3[direction]);
                let ex_ux = vmulq_f64(ex, ux);
                let ey_uy = vmulq_f64(ey, uy);
                let ez_uz = vmulq_f64(ez, uz);

                let eu_eq = vaddq_f64(vaddq_f64(ex_ux, ey_uy), ez_uz);
                let polynomial = vsubq_f64(
                    vaddq_f64(
                        vaddq_f64(one, vmulq_f64(three, eu_eq)),
                        vmulq_f64(vmulq_f64(four_point_five, eu_eq), eu_eq),
                    ),
                    vmulq_f64(one_point_five, usq),
                );
                let equilibrium = vmulq_f64(vmulq_f64(weight, rho), polynomial);

                let eu_force = vaddq_f64(vaddq_f64(vaddq_f64(zero, ex_ux), ey_uy), ez_uz);
                let tx = vmulq_f64(
                    vaddq_f64(
                        vdivq_f64(vsubq_f64(ex, ux), cs2_v),
                        vdivq_f64(vmulq_f64(eu_force, ex), cs4_v),
                    ),
                    fx,
                );
                let ty = vmulq_f64(
                    vaddq_f64(
                        vdivq_f64(vsubq_f64(ey, uy), cs2_v),
                        vdivq_f64(vmulq_f64(eu_force, ey), cs4_v),
                    ),
                    fy,
                );
                let tz = vmulq_f64(
                    vaddq_f64(
                        vdivq_f64(vsubq_f64(ez, uz), cs2_v),
                        vdivq_f64(vmulq_f64(eu_force, ez), cs4_v),
                    ),
                    fz,
                );
                let projection = vaddq_f64(vaddq_f64(vaddq_f64(zero, tx), ty), tz);
                let forcing = vmulq_f64(vmulq_f64(coefficient, weight), projection);
                let relaxed = vdivq_f64(vsubq_f64(equilibrium, population), tau_v);
                let value = vaddq_f64(vaddq_f64(population, relaxed), forcing);
                let out_ptr = output[direction].as_mut_ptr().add(offset);
                if chunk_solid == 0 {
                    vst1q_f64(out_ptr, value);
                } else {
                    let old = vld1q_f64(out_ptr);
                    vst1q_f64(out_ptr, vbslq_f64(keep_old, old, value));
                }
            }
        }
    }
}
