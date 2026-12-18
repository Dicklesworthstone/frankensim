//! AVX2 + hardware-FMA lane capsule for D3Q19 central-moment, split-bulk
//! central-moment, and Geier (2015) reduced-cumulant tile collision.
//!
//! Four vector lanes are four independent cells. Every `.mul_add` chain maps to
//! `_mm256_fmadd_pd` for bitwise parity with `collide_cell3`.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::x86_64::{
    __m256d, _mm256_add_pd, _mm256_blendv_pd, _mm256_div_pd, _mm256_fmadd_pd, _mm256_loadu_pd,
    _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm256_xor_pd,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::{
    D3q19MomentSimdTier, MomentKernel, MomentParams, scalar_kernel, selected_x86_tier_for,
    validate_output,
};
use crate::d3q19::{
    CENTRAL_MOMENT_EXPONENTS3, CollisionError3, E3, LOWER_MOMENT3, Q3, TILE_CELLS, W3,
};

pub(super) fn select_kernel() -> (MomentKernel, D3q19MomentSimdTier) {
    let tier = selected_x86_tier_for(
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma"),
    );
    if tier == D3q19MomentSimdTier::Avx2 {
        (selected_kernel, tier)
    } else {
        (scalar_kernel, D3q19MomentSimdTier::Scalar)
    }
}

fn selected_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    params: MomentParams,
) -> Result<(), (usize, CollisionError3)> {
    assert!(
        TILE_CELLS.is_multiple_of(4),
        "D3Q19 AVX2 tile extent must be a multiple of four"
    );
    // SAFETY: `selected_kernel` enters dispatch only after AVX2+FMA detection.
    unsafe { kernel_256(input, output, macros, solid_mask, params) };
    validate_output(output, solid_mask)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn mask4(bits: u64) -> __m256d {
    let all_ones = f64::from_bits(u64::MAX);
    let raw: [f64; 4] = [
        if (bits & 1) != 0 { all_ones } else { 0.0 },
        if (bits & 2) != 0 { all_ones } else { 0.0 },
        if (bits & 4) != 0 { all_ones } else { 0.0 },
        if (bits & 8) != 0 { all_ones } else { 0.0 },
    ];
    // SAFETY: `raw` is four contiguous `f64` values; AVX2 is enabled by caller.
    unsafe { _mm256_loadu_pd(raw.as_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn cumulant_transform(m: &mut [__m256d; Q3], forward: bool) {
    // SAFETY: caller established AVX2+FMA.
    unsafe {
        let two = _mm256_set1_pd(2.0);
        let sign = _mm256_set1_pd(-0.0);
        let inv = _mm256_div_pd(_mm256_set1_pd(1.0), m[0]);
        let xy = _mm256_fmadd_pd(m[4], m[5], _mm256_mul_pd(_mm256_mul_pd(two, m[7]), m[7]));
        let xz = _mm256_fmadd_pd(m[4], m[6], _mm256_mul_pd(_mm256_mul_pd(two, m[8]), m[8]));
        let yz = _mm256_fmadd_pd(m[5], m[6], _mm256_mul_pd(_mm256_mul_pd(two, m[9]), m[9]));
        let (ax, ay, az) = if forward {
            (
                _mm256_xor_pd(xy, sign),
                _mm256_xor_pd(xz, sign),
                _mm256_xor_pd(yz, sign),
            )
        } else {
            (xy, xz, yz)
        };
        m[16] = _mm256_fmadd_pd(ax, inv, m[16]);
        m[17] = _mm256_fmadd_pd(ay, inv, m[17]);
        m[18] = _mm256_fmadd_pd(az, inv, m[18]);
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn invert_central_moments(raw: &mut [__m256d; Q3], u: [__m256d; 3]) -> [__m256d; Q3] {
    // SAFETY: caller established AVX2+FMA.
    unsafe {
        let (two, half, quarter) = (_mm256_set1_pd(2.0), _mm256_set1_pd(0.5), _mm256_set1_pd(0.25));
        for (axis, shift) in u.into_iter().enumerate() {
            let (twice, square) = (_mm256_mul_pd(two, shift), _mm256_mul_pd(shift, shift));
            for m in (1..Q3).rev() {
                let lower = LOWER_MOMENT3[m][axis];
                raw[m] = match CENTRAL_MOMENT_EXPONENTS3[m][axis] {
                    0 => raw[m],
                    1 => _mm256_fmadd_pd(shift, raw[lower], raw[m]),
                    2 => _mm256_fmadd_pd(
                        square,
                        raw[LOWER_MOMENT3[lower][axis]],
                        _mm256_fmadd_pd(twice, raw[lower], raw[m]),
                    ),
                    _ => unreachable!(),
                };
            }
        }
        let mut pop = [_mm256_set1_pd(0.0); Q3];
        pop[0] = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_sub_pd(_mm256_sub_pd(_mm256_sub_pd(raw[0], raw[4]), raw[5]), raw[6]),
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
            let even = _mm256_sub_pd(_mm256_sub_pd(raw[norm], raw[mixed[0]]), raw[mixed[1]]);
            let o = _mm256_sub_pd(_mm256_sub_pd(raw[first], raw[odd[0]]), raw[odd[1]]);
            pop[pos] = _mm256_mul_pd(half, _mm256_add_pd(even, o));
            pop[pos + 1] = _mm256_mul_pd(half, _mm256_sub_pd(even, o));
        }
        for (first, even, odd1, odd2, cross) in
            [(7, 16, 12, 10, 7), (11, 17, 14, 11, 8), (15, 18, 15, 13, 9)]
        {
            let (same, opp) = (_mm256_add_pd(raw[even], raw[cross]), _mm256_sub_pd(raw[even], raw[cross]));
            let (sum, diff) = (_mm256_add_pd(raw[odd1], raw[odd2]), _mm256_sub_pd(raw[odd1], raw[odd2]));
            pop[first] = _mm256_mul_pd(quarter, _mm256_add_pd(same, sum));
            pop[first + 1] = _mm256_mul_pd(quarter, _mm256_sub_pd(same, sum));
            pop[first + 2] = _mm256_mul_pd(quarter, _mm256_add_pd(opp, diff));
            pop[first + 3] = _mm256_mul_pd(quarter, _mm256_sub_pd(opp, diff));
        }
        pop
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
    params: MomentParams,
) {
    // SAFETY: offsets are multiples of four below TILE_CELLS=64.
    unsafe {
        let (zero, one, three) = (_mm256_set1_pd(0.0), _mm256_set1_pd(1.0), _mm256_set1_pd(3.0));
        let (c45, c15) = (_mm256_set1_pd(4.5), _mm256_set1_pd(1.5));
        let (cs2, cs4) = (_mm256_set1_pd(1.0 / 3.0), _mm256_set1_pd((1.0 / 3.0) * (1.0 / 3.0)));
        let mut rate_v = [zero; Q3];
        for (dst, &rate) in rate_v.iter_mut().zip(&params.rates) {
            *dst = _mm256_set1_pd(rate);
        }
        let bulk_delta_v = match params.bulk_delta {
            Some(delta) => Some(_mm256_set1_pd(delta)),
            None => None,
        };
        for offset in (0..TILE_CELLS).step_by(4) {
            let chunk_solid = (solid_mask >> offset) & 0b1111;
            if chunk_solid == 0b1111 {
                continue;
            }
            let keep_old = mask4(chunk_solid);
            let chunk_forced = (macros.forced_mask >> offset) & 0b1111;
            let forced_sel = mask4(chunk_forced);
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
            let (mut phys, mut eq, mut half_src) = ([zero; Q3], [zero; Q3], [zero; Q3]);
            let (mut px, mut py, mut pz) = ([[one; 3]; Q3], [[one; 3]; Q3], [[one; 3]; Q3]);
            for d in 0..Q3 {
                let f_in = _mm256_loadu_pd(input[d].as_ptr().add(offset));
                let ex = _mm256_set1_pd(f64::from(E3[d].0));
                let ey = _mm256_set1_pd(f64::from(E3[d].1));
                let ez = _mm256_set1_pd(f64::from(E3[d].2));
                let (ex_ux, ey_uy, ez_uz) = (_mm256_mul_pd(ex, ux), _mm256_mul_pd(ey, uy), _mm256_mul_pd(ez, uz));
                let eu_eq = _mm256_add_pd(_mm256_add_pd(ex_ux, ey_uy), ez_uz);
                let poly = _mm256_sub_pd(
                    _mm256_add_pd(_mm256_add_pd(one, _mm256_mul_pd(three, eu_eq)), _mm256_mul_pd(_mm256_mul_pd(c45, eu_eq), eu_eq)),
                    _mm256_mul_pd(c15, usq),
                );
                eq[d] = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(W3[d]), rho), poly);
                if chunk_forced != 0 {
                    let eu_f = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(zero, ex_ux), ey_uy), ez_uz);
                    let tx = _mm256_mul_pd(_mm256_add_pd(_mm256_div_pd(_mm256_sub_pd(ex, ux), cs2), _mm256_div_pd(_mm256_mul_pd(eu_f, ex), cs4)), fx);
                    let ty = _mm256_mul_pd(_mm256_add_pd(_mm256_div_pd(_mm256_sub_pd(ey, uy), cs2), _mm256_div_pd(_mm256_mul_pd(eu_f, ey), cs4)), fy);
                    let tz = _mm256_mul_pd(_mm256_add_pd(_mm256_div_pd(_mm256_sub_pd(ez, uz), cs2), _mm256_div_pd(_mm256_mul_pd(eu_f, ez), cs4)), fz);
                    let proj = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(zero, tx), ty), tz);
                    half_src[d] = _mm256_mul_pd(_mm256_set1_pd(0.5 * W3[d]), proj);
                    phys[d] = _mm256_blendv_pd(f_in, _mm256_add_pd(f_in, half_src[d]), forced_sel);
                } else {
                    phys[d] = f_in;
                }
                let (cx, cy, cz) = (_mm256_sub_pd(ex, ux), _mm256_sub_pd(ey, uy), _mm256_sub_pd(ez, uz));
                (px[d][1], px[d][2]) = (cx, _mm256_mul_pd(cx, cx));
                (py[d][1], py[d][2]) = (cy, _mm256_mul_pd(cy, cy));
                (pz[d][1], pz[d][2]) = (cz, _mm256_mul_pd(cz, cz));
            }
            let (mut mom, mut eq_mom) = ([zero; Q3], [zero; Q3]);
            for m in 0..Q3 {
                let [e0, e1, e2] = CENTRAL_MOMENT_EXPONENTS3[m];
                let (mut ap, mut ae) = (zero, zero);
                for d in 0..Q3 {
                    let c = _mm256_mul_pd(_mm256_mul_pd(px[d][usize::from(e0)], py[d][usize::from(e1)]), pz[d][usize::from(e2)]);
                    ap = _mm256_fmadd_pd(c, phys[d], ap);
                    ae = _mm256_fmadd_pd(c, eq[d], ae);
                }
                (mom[m], eq_mom[m]) = (ap, ae);
            }
            if params.use_cumulants {
                cumulant_transform(&mut mom, true);
                cumulant_transform(&mut eq_mom, true);
            }
            let mut relaxed = mom;
            for m in 4..Q3 {
                relaxed[m] = _mm256_fmadd_pd(rate_v[m], _mm256_sub_pd(eq_mom[m], mom[m]), mom[m]);
            }
            if let Some(delta_v) = bulk_delta_v {
                let td = _mm256_add_pd(_mm256_add_pd(_mm256_sub_pd(eq_mom[4], mom[4]), _mm256_sub_pd(eq_mom[5], mom[5])), _mm256_sub_pd(eq_mom[6], mom[6]));
                let corr = _mm256_mul_pd(delta_v, _mm256_div_pd(td, three));
                for normal in &mut relaxed[4..7] {
                    *normal = _mm256_add_pd(*normal, corr);
                }
            }
            if params.use_cumulants {
                cumulant_transform(&mut relaxed, false);
            }
            let post = invert_central_moments(&mut relaxed, [ux, uy, uz]);
            for d in 0..Q3 {
                let val = if chunk_forced != 0 {
                    _mm256_blendv_pd(post[d], _mm256_add_pd(post[d], half_src[d]), forced_sel)
                } else {
                    post[d]
                };
                let out_ptr = output[d].as_mut_ptr().add(offset);
                if chunk_solid == 0 {
                    _mm256_storeu_pd(out_ptr, val);
                } else {
                    let old = _mm256_loadu_pd(out_ptr);
                    _mm256_storeu_pd(out_ptr, _mm256_blendv_pd(val, old, keep_old));
                }
            }
        }
    }
}
