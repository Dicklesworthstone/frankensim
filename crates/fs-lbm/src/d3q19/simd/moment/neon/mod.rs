//! NEON + hardware-FMA lane capsule for D3Q19 central-moment, split-bulk
//! central-moment, and Geier (2015) reduced-cumulant tile collision.
//!
//! Two vector lanes are two independent cells. Every `.mul_add` chain maps to
//! `vfmaq_f64` for bitwise parity with `collide_cell3`.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::aarch64::{
    float64x2_t, uint64x2_t, vaddq_f64, vbslq_f64, vdivq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64,
    vld1q_u64, vmulq_f64, vnegq_f64, vst1q_f64, vsubq_f64,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::{MomentParams, validate_output};
use crate::d3q19::{
    CENTRAL_MOMENT_EXPONENTS3, CollisionError3, E3, LOWER_MOMENT3, Q3, TILE_CELLS, W3,
};

pub(super) fn selected_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    params: MomentParams,
) -> Result<(), (usize, CollisionError3)> {
    assert!(
        TILE_CELLS.is_multiple_of(2),
        "D3Q19 NEON tile extent must be a multiple of two"
    );
    // SAFETY: NEON + FMA are architectural on aarch64; fixed 64-cell tile
    // references prove every two-lane load/store stays in bounds.
    unsafe { kernel_neon(input, output, macros, solid_mask, params) };
    validate_output(output, solid_mask)
}

#[inline]
unsafe fn fma(a: float64x2_t, b: float64x2_t, c: float64x2_t) -> float64x2_t {
    // SAFETY: NEON FMA is architectural on aarch64; `vfmaq_f64(c, a, b) == a*b + c`.
    unsafe { vfmaq_f64(c, a, b) }
}

#[inline]
unsafe fn mask2(bits: u64) -> uint64x2_t {
    let raw: [u64; 2] = [
        if (bits & 1) != 0 { u64::MAX } else { 0 },
        if (bits & 2) != 0 { u64::MAX } else { 0 },
    ];
    // SAFETY: `raw` is two contiguous `u64` values; NEON is architectural.
    unsafe { vld1q_u64(raw.as_ptr()) }
}

#[inline]
unsafe fn cumulant_transform(m: &mut [float64x2_t; Q3], forward: bool) {
    // SAFETY: NEON is architectural on aarch64.
    unsafe {
        let two = vdupq_n_f64(2.0);
        let inv = vdivq_f64(vdupq_n_f64(1.0), m[0]);
        let xy = fma(m[4], m[5], vmulq_f64(vmulq_f64(two, m[7]), m[7]));
        let xz = fma(m[4], m[6], vmulq_f64(vmulq_f64(two, m[8]), m[8]));
        let yz = fma(m[5], m[6], vmulq_f64(vmulq_f64(two, m[9]), m[9]));
        let (ax, ay, az) = if forward {
            (vnegq_f64(xy), vnegq_f64(xz), vnegq_f64(yz))
        } else {
            (xy, xz, yz)
        };
        m[16] = fma(ax, inv, m[16]);
        m[17] = fma(ay, inv, m[17]);
        m[18] = fma(az, inv, m[18]);
    }
}

#[inline]
unsafe fn invert_central_moments(
    raw: &mut [float64x2_t; Q3],
    u: [float64x2_t; 3],
) -> [float64x2_t; Q3] {
    // SAFETY: NEON is architectural on aarch64.
    unsafe {
        let (two, half, quarter) = (vdupq_n_f64(2.0), vdupq_n_f64(0.5), vdupq_n_f64(0.25));
        for (axis, shift) in u.into_iter().enumerate() {
            let (twice, square) = (vmulq_f64(two, shift), vmulq_f64(shift, shift));
            for m in (1..Q3).rev() {
                let lower = LOWER_MOMENT3[m][axis];
                raw[m] = match CENTRAL_MOMENT_EXPONENTS3[m][axis] {
                    0 => raw[m],
                    1 => fma(shift, raw[lower], raw[m]),
                    2 => fma(
                        square,
                        raw[LOWER_MOMENT3[lower][axis]],
                        fma(twice, raw[lower], raw[m]),
                    ),
                    _ => unreachable!(),
                };
            }
        }
        let mut pop = [vdupq_n_f64(0.0); Q3];
        pop[0] = vaddq_f64(
            vaddq_f64(
                vaddq_f64(
                    vsubq_f64(vsubq_f64(vsubq_f64(raw[0], raw[4]), raw[5]), raw[6]),
                    raw[16],
                ),
                raw[17],
            ),
            raw[18],
        );
        for (pos, norm, mixed, first, odd) in [
            (1, 4, [16, 17], 1, [12, 14]),
            (3, 5, [16, 18], 2, [10, 15]),
            (5, 6, [17, 18], 3, [11, 13]),
        ] {
            let even = vsubq_f64(vsubq_f64(raw[norm], raw[mixed[0]]), raw[mixed[1]]);
            let o = vsubq_f64(vsubq_f64(raw[first], raw[odd[0]]), raw[odd[1]]);
            pop[pos] = vmulq_f64(half, vaddq_f64(even, o));
            pop[pos + 1] = vmulq_f64(half, vsubq_f64(even, o));
        }
        for (first, even, odd1, odd2, cross) in
            [(7, 16, 12, 10, 7), (11, 17, 14, 11, 8), (15, 18, 15, 13, 9)]
        {
            let (same, opp) = (vaddq_f64(raw[even], raw[cross]), vsubq_f64(raw[even], raw[cross]));
            let (sum, diff) = (vaddq_f64(raw[odd1], raw[odd2]), vsubq_f64(raw[odd1], raw[odd2]));
            pop[first] = vmulq_f64(quarter, vaddq_f64(same, sum));
            pop[first + 1] = vmulq_f64(quarter, vsubq_f64(same, sum));
            pop[first + 2] = vmulq_f64(quarter, vaddq_f64(opp, diff));
            pop[first + 3] = vmulq_f64(quarter, vsubq_f64(opp, diff));
        }
        pop
    }
}

unsafe fn kernel_neon(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    params: MomentParams,
) {
    // SAFETY: offsets are multiples of two below TILE_CELLS=64.
    unsafe {
        let (zero, one, three) = (vdupq_n_f64(0.0), vdupq_n_f64(1.0), vdupq_n_f64(3.0));
        let (c45, c15) = (vdupq_n_f64(4.5), vdupq_n_f64(1.5));
        let (cs2, cs4) = (vdupq_n_f64(1.0 / 3.0), vdupq_n_f64((1.0 / 3.0) * (1.0 / 3.0)));
        let mut rate_v = [zero; Q3];
        for (dst, &rate) in rate_v.iter_mut().zip(&params.rates) {
            *dst = vdupq_n_f64(rate);
        }
        let bulk_delta_v = match params.bulk_delta {
            Some(delta) => Some(vdupq_n_f64(delta)),
            None => None,
        };
        for offset in (0..TILE_CELLS).step_by(2) {
            let chunk_solid = (solid_mask >> offset) & 0b11;
            if chunk_solid == 0b11 {
                continue;
            }
            let keep_old = mask2(chunk_solid);
            let chunk_forced = (macros.forced_mask >> offset) & 0b11;
            let forced_sel = mask2(chunk_forced);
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
            let (mut phys, mut eq, mut half_src) = ([zero; Q3], [zero; Q3], [zero; Q3]);
            let (mut px, mut py, mut pz) = ([[one; 3]; Q3], [[one; 3]; Q3], [[one; 3]; Q3]);
            for d in 0..Q3 {
                let f_in = vld1q_f64(input[d].as_ptr().add(offset));
                let ex = vdupq_n_f64(f64::from(E3[d].0));
                let ey = vdupq_n_f64(f64::from(E3[d].1));
                let ez = vdupq_n_f64(f64::from(E3[d].2));
                let (ex_ux, ey_uy, ez_uz) = (vmulq_f64(ex, ux), vmulq_f64(ey, uy), vmulq_f64(ez, uz));
                let eu_eq = vaddq_f64(vaddq_f64(ex_ux, ey_uy), ez_uz);
                let poly = vsubq_f64(
                    vaddq_f64(vaddq_f64(one, vmulq_f64(three, eu_eq)), vmulq_f64(vmulq_f64(c45, eu_eq), eu_eq)),
                    vmulq_f64(c15, usq),
                );
                eq[d] = vmulq_f64(vmulq_f64(vdupq_n_f64(W3[d]), rho), poly);
                if chunk_forced != 0 {
                    let eu_f = vaddq_f64(vaddq_f64(vaddq_f64(zero, ex_ux), ey_uy), ez_uz);
                    let tx = vmulq_f64(vaddq_f64(vdivq_f64(vsubq_f64(ex, ux), cs2), vdivq_f64(vmulq_f64(eu_f, ex), cs4)), fx);
                    let ty = vmulq_f64(vaddq_f64(vdivq_f64(vsubq_f64(ey, uy), cs2), vdivq_f64(vmulq_f64(eu_f, ey), cs4)), fy);
                    let tz = vmulq_f64(vaddq_f64(vdivq_f64(vsubq_f64(ez, uz), cs2), vdivq_f64(vmulq_f64(eu_f, ez), cs4)), fz);
                    let proj = vaddq_f64(vaddq_f64(vaddq_f64(zero, tx), ty), tz);
                    half_src[d] = vmulq_f64(vdupq_n_f64(0.5 * W3[d]), proj);
                    phys[d] = vbslq_f64(forced_sel, vaddq_f64(f_in, half_src[d]), f_in);
                } else {
                    phys[d] = f_in;
                }
                let (cx, cy, cz) = (vsubq_f64(ex, ux), vsubq_f64(ey, uy), vsubq_f64(ez, uz));
                (px[d][1], px[d][2]) = (cx, vmulq_f64(cx, cx));
                (py[d][1], py[d][2]) = (cy, vmulq_f64(cy, cy));
                (pz[d][1], pz[d][2]) = (cz, vmulq_f64(cz, cz));
            }
            let (mut mom, mut eq_mom) = ([zero; Q3], [zero; Q3]);
            for m in 0..Q3 {
                let [e0, e1, e2] = CENTRAL_MOMENT_EXPONENTS3[m];
                let (mut ap, mut ae) = (zero, zero);
                for d in 0..Q3 {
                    let c = vmulq_f64(vmulq_f64(px[d][usize::from(e0)], py[d][usize::from(e1)]), pz[d][usize::from(e2)]);
                    ap = fma(c, phys[d], ap);
                    ae = fma(c, eq[d], ae);
                }
                (mom[m], eq_mom[m]) = (ap, ae);
            }
            if params.use_cumulants {
                cumulant_transform(&mut mom, true);
                cumulant_transform(&mut eq_mom, true);
            }
            let mut relaxed = mom;
            for m in 4..Q3 {
                relaxed[m] = fma(rate_v[m], vsubq_f64(eq_mom[m], mom[m]), mom[m]);
            }
            if let Some(delta_v) = bulk_delta_v {
                let td = vaddq_f64(vaddq_f64(vsubq_f64(eq_mom[4], mom[4]), vsubq_f64(eq_mom[5], mom[5])), vsubq_f64(eq_mom[6], mom[6]));
                let corr = vmulq_f64(delta_v, vdivq_f64(td, three));
                for normal in &mut relaxed[4..7] {
                    *normal = vaddq_f64(*normal, corr);
                }
            }
            if params.use_cumulants {
                cumulant_transform(&mut relaxed, false);
            }
            let post = invert_central_moments(&mut relaxed, [ux, uy, uz]);
            for d in 0..Q3 {
                let val = if chunk_forced != 0 {
                    vbslq_f64(forced_sel, vaddq_f64(post[d], half_src[d]), post[d])
                } else {
                    post[d]
                };
                let out_ptr = output[d].as_mut_ptr().add(offset);
                if chunk_solid == 0 {
                    vst1q_f64(out_ptr, val);
                } else {
                    let old = vld1q_f64(out_ptr);
                    vst1q_f64(out_ptr, vbslq_f64(keep_old, old, val));
                }
            }
        }
    }
}
