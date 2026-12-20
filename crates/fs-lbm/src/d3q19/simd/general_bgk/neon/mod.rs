//! NEON lane capsule for general-force, solid-masked D3Q19 BGK tile collision.
//!
//! Two vector lanes are two independent cells. Every arithmetic operation
//! reproduces `collide_cell3(Bgk)` bit-for-bit, including `.sum::<f64>()`'s
//! `+0.0` fold start in `eu` and `guo_projection3`, and preserves masked solid
//! output lanes verbatim.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::aarch64::{
    float64x2_t, uint64x2_t, vaddq_f64, vandq_u64, vbslq_f64, vcgtq_f64, vdivq_f64, vdupq_n_f64,
    vdupq_n_u64, vgetq_lane_u64, vld1q_f64, vld1q_u64, vmulq_f64, vnegq_f64, vorrq_u64,
    vreinterpretq_u64_f64, vst1q_f64, vsubq_f64,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::validate_output;
use crate::d3q19::{CollisionError3, E3, Q3, TILE_CELLS, W3};

#[derive(Clone, Copy)]
struct NeonBgkConsts {
    zero: float64x2_t,
    one: float64x2_t,
    three: float64x2_t,
    four_point_five: float64x2_t,
    tau_v: float64x2_t,
}

pub(super) fn unforced_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    tau: f64,
) -> bool {
    assert!(
        TILE_CELLS.is_multiple_of(2),
        "D3Q19 NEON tile extent must be a multiple of two"
    );
    // SAFETY: NEON is architectural on aarch64; fixed 64-cell tile references
    // prove every two-lane load/store extent stays in bounds.
    unsafe { collide_unforced_neon(input, output, tau) }
}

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

#[inline(always)]
unsafe fn relax_unforced(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    w_rho: float64x2_t,
    eu: float64x2_t,
    usq15: float64x2_t,
    c: NeonBgkConsts,
    nonfinite: &mut uint64x2_t,
) {
    // SAFETY: caller guarantees `in_ptr`/`out_ptr` cover two contiguous
    // in-bounds `f64` lanes inside `[f64; 64]`.
    unsafe {
        let pop = vld1q_f64(in_ptr);
        let poly = vsubq_f64(
            vaddq_f64(
                vaddq_f64(c.one, vmulq_f64(c.three, eu)),
                vmulq_f64(vmulq_f64(c.four_point_five, eu), eu),
            ),
            usq15,
        );
        let eq = vmulq_f64(w_rho, poly);
        let rel = vdivq_f64(vsubq_f64(eq, pop), c.tau_v);
        // Adding `+0.0` reproduces `+ forcing` bit-for-bit including `-0.0`.
        let val = vaddq_f64(vaddq_f64(pop, rel), c.zero);
        *nonfinite = vorrq_u64(*nonfinite, vreinterpretq_u64_f64(vsubq_f64(val, val)));
        vst1q_f64(out_ptr, val);
    }
}

/// Fused NEON moment-reduction + unforced unmasked BGK collision.
unsafe fn collide_unforced_neon(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    tau: f64,
) -> bool {
    const LANES: usize = 2;
    // SAFETY: offsets iterate 0, 2, ..., 62 inside fixed 64-lane arrays.
    unsafe {
        let c = NeonBgkConsts {
            zero: vdupq_n_f64(0.0),
            one: vdupq_n_f64(1.0),
            three: vdupq_n_f64(3.0),
            four_point_five: vdupq_n_f64(4.5),
            tau_v: vdupq_n_f64(tau),
        };
        let one_point_five = vdupq_n_f64(1.5);
        let w0 = vdupq_n_f64(W3[0]);
        let wf = vdupq_n_f64(W3[1]);
        let we = vdupq_n_f64(W3[7]);
        let mut nonfinite = vdupq_n_u64(0);
        let mut rho_ok = vdupq_n_u64(u64::MAX);

        for offset in (0..TILE_CELLS).step_by(LANES) {
            let ld = |q: usize| vld1q_f64(input[q].as_ptr().add(offset));
            let f0 = ld(0);
            let mut rho = vaddq_f64(c.zero, f0);
            let (mut mx, mut my, mut mz) = (c.zero, c.zero, c.zero);
            macro_rules! acc {
                ($q:expr, $ex:expr, $ey:expr, $ez:expr) => {{
                    let v = ld($q);
                    rho = vaddq_f64(rho, v);
                    if $ex == 1 { mx = vaddq_f64(mx, v); } else if $ex == -1 { mx = vsubq_f64(mx, v); }
                    if $ey == 1 { my = vaddq_f64(my, v); } else if $ey == -1 { my = vsubq_f64(my, v); }
                    if $ez == 1 { mz = vaddq_f64(mz, v); } else if $ez == -1 { mz = vsubq_f64(mz, v); }
                }};
            }
            acc!(1, 1, 0, 0);   acc!(2, -1, 0, 0);  acc!(3, 0, 1, 0);   acc!(4, 0, -1, 0);
            acc!(5, 0, 0, 1);   acc!(6, 0, 0, -1);  acc!(7, 1, 1, 0);   acc!(8, -1, -1, 0);
            acc!(9, 1, -1, 0);  acc!(10, -1, 1, 0); acc!(11, 1, 0, 1);  acc!(12, -1, 0, -1);
            acc!(13, 1, 0, -1); acc!(14, -1, 0, 1); acc!(15, 0, 1, 1);  acc!(16, 0, -1, -1);
            acc!(17, 0, 1, -1); acc!(18, 0, -1, 1);

            rho_ok = vandq_u64(rho_ok, vcgtq_f64(rho, c.zero));
            nonfinite = vorrq_u64(nonfinite, vreinterpretq_u64_f64(vsubq_f64(rho, rho)));
            let ux = vdivq_f64(vaddq_f64(mx, c.zero), rho);
            let uy = vdivq_f64(vaddq_f64(my, c.zero), rho);
            let uz = vdivq_f64(vaddq_f64(mz, c.zero), rho);
            let u_nf = vorrq_u64(
                vreinterpretq_u64_f64(vsubq_f64(ux, ux)),
                vorrq_u64(
                    vreinterpretq_u64_f64(vsubq_f64(uy, uy)),
                    vreinterpretq_u64_f64(vsubq_f64(uz, uz)),
                ),
            );
            nonfinite = vorrq_u64(nonfinite, u_nf);

            let usq = vaddq_f64(vaddq_f64(vmulq_f64(ux, ux), vmulq_f64(uy, uy)), vmulq_f64(uz, uz));
            let u15 = vmulq_f64(one_point_five, usq);
            let eq0 = vmulq_f64(vmulq_f64(w0, rho), vsubq_f64(c.one, u15));
            let val0 = vaddq_f64(vaddq_f64(f0, vdivq_f64(vsubq_f64(eq0, f0), c.tau_v)), c.zero);
            nonfinite = vorrq_u64(nonfinite, vreinterpretq_u64_f64(vsubq_f64(val0, val0)));
            vst1q_f64(output[0].as_mut_ptr().add(offset), val0);

            let (wrf, wre) = (vmulq_f64(wf, rho), vmulq_f64(we, rho));
            let (nux, nuy, nuz) = (vnegq_f64(ux), vnegq_f64(uy), vnegq_f64(uz));
            macro_rules! rel {
                ($q:expr, $wr:expr, $eu:expr) => {
                    relax_unforced(input[$q].as_ptr().add(offset), output[$q].as_mut_ptr().add(offset), $wr, $eu, u15, c, &mut nonfinite);
                };
            }
            rel!(1, wrf, ux);  rel!(2, wrf, nux); rel!(3, wrf, uy);  rel!(4, wrf, nuy);
            rel!(5, wrf, uz);  rel!(6, wrf, nuz);
            rel!(7, wre, vaddq_f64(ux, uy));   rel!(8, wre, vaddq_f64(nux, nuy));
            rel!(9, wre, vaddq_f64(ux, nuy));  rel!(10, wre, vaddq_f64(nux, uy));
            rel!(11, wre, vaddq_f64(ux, uz));  rel!(12, wre, vaddq_f64(nux, nuz));
            rel!(13, wre, vaddq_f64(ux, nuz)); rel!(14, wre, vaddq_f64(nux, uz));
            rel!(15, wre, vaddq_f64(uy, uz));  rel!(16, wre, vaddq_f64(nuy, nuz));
            rel!(17, wre, vaddq_f64(uy, nuz)); rel!(18, wre, vaddq_f64(nuy, uz));
        }
        (vgetq_lane_u64::<0>(nonfinite) | vgetq_lane_u64::<1>(nonfinite)) == 0
            && (vgetq_lane_u64::<0>(rho_ok) & vgetq_lane_u64::<1>(rho_ok)) == u64::MAX
    }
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
