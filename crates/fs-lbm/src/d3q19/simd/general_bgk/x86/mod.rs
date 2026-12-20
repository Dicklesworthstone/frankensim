//! AVX2 lane capsule for general-force, solid-masked D3Q19 BGK tile collision.
//!
//! Four vector lanes are four independent cells. Every arithmetic operation
//! reproduces `collide_cell3(Bgk)` bit-for-bit, including `.sum::<f64>()`'s
//! `+0.0` fold start in `eu` and `guo_projection3`, and preserves masked solid
//! output lanes verbatim.
#![allow(unsafe_code)] // registered capsule; SAFETY.md is adjacent

use core::arch::x86_64::{
    __m256d, _CMP_GT_OQ, _mm256_add_pd, _mm256_and_pd, _mm256_blendv_pd, _mm256_castpd_si256,
    _mm256_cmp_pd, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_or_pd,
    _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm256_testz_si256, _mm256_xor_pd,
};

use super::super::{MaskedTileMacros, TileInput, TileOutput};
use super::{
    D3q19GeneralBgkSimdTier, GeneralBgkKernel, UnforcedBgkKernel, scalar_kernel,
    selected_x86_tier_for, validate_output,
};
use crate::d3q19::{CollisionError3, E3, Q3, TILE_CELLS, W3};

#[derive(Clone, Copy)]
struct Avx2BgkConsts {
    zero: __m256d,
    one: __m256d,
    three: __m256d,
    four_point_five: __m256d,
    tau_v: __m256d,
}

pub(super) fn select_kernel() -> (
    GeneralBgkKernel,
    Option<UnforcedBgkKernel>,
    D3q19GeneralBgkSimdTier,
) {
    let avx2_available = std::arch::is_x86_feature_detected!("avx2");
    let fma_available = std::arch::is_x86_feature_detected!("fma");
    let tier = selected_x86_tier_for(avx2_available, fma_available);
    if tier == D3q19GeneralBgkSimdTier::Avx2 {
        (selected_kernel, Some(unforced_kernel), tier)
    } else {
        (scalar_kernel, None, D3q19GeneralBgkSimdTier::Scalar)
    }
}

fn unforced_kernel(input: &TileInput<'_>, output: &mut TileOutput<'_>, tau: f64) -> bool {
    assert!(
        TILE_CELLS.is_multiple_of(4),
        "D3Q19 AVX2 tile extent must be a multiple of four"
    );
    // SAFETY: `unforced_kernel` enters the dispatch table only through
    // `select_kernel` after AVX2+FMA feature detection.
    unsafe { collide_unforced_256(input, output, tau) }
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

#[target_feature(enable = "avx2,fma")]
#[inline(always)]
unsafe fn relax_unforced(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    w_rho: __m256d,
    eu: __m256d,
    usq15: __m256d,
    c: Avx2BgkConsts,
    nonfinite: &mut __m256d,
) {
    // SAFETY: caller guarantees AVX2+FMA and that `in_ptr`/`out_ptr` cover
    // four contiguous in-bounds `f64` lanes inside `[f64; 64]`.
    unsafe {
        let pop = _mm256_loadu_pd(in_ptr);
        let poly = _mm256_sub_pd(
            _mm256_add_pd(
                _mm256_add_pd(c.one, _mm256_mul_pd(c.three, eu)),
                _mm256_mul_pd(_mm256_mul_pd(c.four_point_five, eu), eu),
            ),
            usq15,
        );
        let eq = _mm256_mul_pd(w_rho, poly);
        let rel = _mm256_div_pd(_mm256_sub_pd(eq, pop), c.tau_v);
        // Adding `+0.0` reproduces `+ forcing` bit-for-bit including `-0.0`.
        let val = _mm256_add_pd(_mm256_add_pd(pop, rel), c.zero);
        *nonfinite = _mm256_or_pd(*nonfinite, _mm256_sub_pd(val, val));
        _mm256_storeu_pd(out_ptr, val);
    }
}

/// Fused AVX2 moment-reduction + unforced unmasked BGK collision.
///
/// Processes four cells at a time directly from `input` to `output` with zero
/// intermediate `MaskedTileMacros` or scratch-array traffic, preserving exact
/// ascending `E3[0..19]` reduction order and IEEE-754 rounding.
#[target_feature(enable = "avx2,fma")]
unsafe fn collide_unforced_256(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    tau: f64,
) -> bool {
    const LANES: usize = 4;
    // SAFETY: offsets iterate 0, 4, ..., 60 inside fixed 64-lane arrays.
    unsafe {
        let c = Avx2BgkConsts {
            zero: _mm256_set1_pd(0.0),
            one: _mm256_set1_pd(1.0),
            three: _mm256_set1_pd(3.0),
            four_point_five: _mm256_set1_pd(4.5),
            tau_v: _mm256_set1_pd(tau),
        };
        let neg_zero = _mm256_set1_pd(-0.0);
        let one_point_five = _mm256_set1_pd(1.5);
        let w0 = _mm256_set1_pd(W3[0]);
        let wf = _mm256_set1_pd(W3[1]);
        let we = _mm256_set1_pd(W3[7]);
        let mut nonfinite = c.zero;
        let mut rho_ok = _mm256_cmp_pd::<_CMP_GT_OQ>(c.one, c.zero);

        for offset in (0..TILE_CELLS).step_by(LANES) {
            let ld = |q: usize| _mm256_loadu_pd(input[q].as_ptr().add(offset));
            let f0 = ld(0);
            let mut rho = _mm256_add_pd(c.zero, f0);
            let (mut mx, mut my, mut mz) = (c.zero, c.zero, c.zero);
            macro_rules! acc {
                ($q:expr, $ex:expr, $ey:expr, $ez:expr) => {{
                    let v = ld($q);
                    rho = _mm256_add_pd(rho, v);
                    if $ex == 1 { mx = _mm256_add_pd(mx, v); } else if $ex == -1 { mx = _mm256_sub_pd(mx, v); }
                    if $ey == 1 { my = _mm256_add_pd(my, v); } else if $ey == -1 { my = _mm256_sub_pd(my, v); }
                    if $ez == 1 { mz = _mm256_add_pd(mz, v); } else if $ez == -1 { mz = _mm256_sub_pd(mz, v); }
                }};
            }
            acc!(1, 1, 0, 0);   acc!(2, -1, 0, 0);  acc!(3, 0, 1, 0);   acc!(4, 0, -1, 0);
            acc!(5, 0, 0, 1);   acc!(6, 0, 0, -1);  acc!(7, 1, 1, 0);   acc!(8, -1, -1, 0);
            acc!(9, 1, -1, 0);  acc!(10, -1, 1, 0); acc!(11, 1, 0, 1);  acc!(12, -1, 0, -1);
            acc!(13, 1, 0, -1); acc!(14, -1, 0, 1); acc!(15, 0, 1, 1);  acc!(16, 0, -1, -1);
            acc!(17, 0, 1, -1); acc!(18, 0, -1, 1);

            rho_ok = _mm256_and_pd(rho_ok, _mm256_cmp_pd::<_CMP_GT_OQ>(rho, c.zero));
            nonfinite = _mm256_or_pd(nonfinite, _mm256_sub_pd(rho, rho));
            let ux = _mm256_div_pd(_mm256_add_pd(mx, c.zero), rho);
            let uy = _mm256_div_pd(_mm256_add_pd(my, c.zero), rho);
            let uz = _mm256_div_pd(_mm256_add_pd(mz, c.zero), rho);
            let u_nf = _mm256_or_pd(_mm256_sub_pd(ux, ux), _mm256_or_pd(_mm256_sub_pd(uy, uy), _mm256_sub_pd(uz, uz)));
            nonfinite = _mm256_or_pd(nonfinite, u_nf);

            let usq = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(ux, ux), _mm256_mul_pd(uy, uy)), _mm256_mul_pd(uz, uz));
            let u15 = _mm256_mul_pd(one_point_five, usq);
            let eq0 = _mm256_mul_pd(_mm256_mul_pd(w0, rho), _mm256_sub_pd(c.one, u15));
            let val0 = _mm256_add_pd(_mm256_add_pd(f0, _mm256_div_pd(_mm256_sub_pd(eq0, f0), c.tau_v)), c.zero);
            nonfinite = _mm256_or_pd(nonfinite, _mm256_sub_pd(val0, val0));
            _mm256_storeu_pd(output[0].as_mut_ptr().add(offset), val0);

            let (wrf, wre) = (_mm256_mul_pd(wf, rho), _mm256_mul_pd(we, rho));
            let (nux, nuy, nuz) = (_mm256_xor_pd(ux, neg_zero), _mm256_xor_pd(uy, neg_zero), _mm256_xor_pd(uz, neg_zero));
            macro_rules! rel {
                ($q:expr, $wr:expr, $eu:expr) => {
                    relax_unforced(input[$q].as_ptr().add(offset), output[$q].as_mut_ptr().add(offset), $wr, $eu, u15, c, &mut nonfinite);
                };
            }
            rel!(1, wrf, ux);  rel!(2, wrf, nux); rel!(3, wrf, uy);  rel!(4, wrf, nuy);
            rel!(5, wrf, uz);  rel!(6, wrf, nuz);
            rel!(7, wre, _mm256_add_pd(ux, uy));   rel!(8, wre, _mm256_add_pd(nux, nuy));
            rel!(9, wre, _mm256_add_pd(ux, nuy));  rel!(10, wre, _mm256_add_pd(nux, uy));
            rel!(11, wre, _mm256_add_pd(ux, uz));  rel!(12, wre, _mm256_add_pd(nux, nuz));
            rel!(13, wre, _mm256_add_pd(ux, nuz)); rel!(14, wre, _mm256_add_pd(nux, uz));
            rel!(15, wre, _mm256_add_pd(uy, uz));  rel!(16, wre, _mm256_add_pd(nuy, nuz));
            rel!(17, wre, _mm256_add_pd(uy, nuz)); rel!(18, wre, _mm256_add_pd(nuy, uz));
        }
        let bits = _mm256_castpd_si256(nonfinite);
        _mm256_testz_si256(bits, bits) != 0 && _mm256_movemask_pd(rho_ok) == 0b1111
    }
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
    // SAFETY: every offset is a multiple of four below TILE_CELLS=64.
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
            let chunk_forced = (macros.forced_mask >> offset) & 0b1111;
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
            let usq = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(ux, ux), _mm256_mul_pd(uy, uy)),
                _mm256_mul_pd(uz, uz),
            );
            let usq15 = _mm256_mul_pd(one_point_five, usq);
            let fx = _mm256_loadu_pd(macros.force[0].as_ptr().add(offset));
            let fy = _mm256_loadu_pd(macros.force[1].as_ptr().add(offset));
            let fz = _mm256_loadu_pd(macros.force[2].as_ptr().add(offset));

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
                    usq15,
                );
                let equilibrium = _mm256_mul_pd(_mm256_mul_pd(weight, rho), polynomial);
                let forcing = if chunk_forced == 0 {
                    zero
                } else {
                    let eu_f =
                        _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(zero, ex_ux), ey_uy), ez_uz);
                    let proj = |e, u, f| {
                        let a = _mm256_div_pd(_mm256_sub_pd(e, u), cs2_v);
                        let b = _mm256_div_pd(_mm256_mul_pd(eu_f, e), cs4_v);
                        _mm256_mul_pd(_mm256_add_pd(a, b), f)
                    };
                    let (tx, ty, tz) = (proj(ex, ux, fx), proj(ey, uy, fy), proj(ez, uz, fz));
                    let p = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(zero, tx), ty), tz);
                    _mm256_mul_pd(_mm256_mul_pd(coefficient, weight), p)
                };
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
