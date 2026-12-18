//! Bit-neutral SIMD dispatch for general-force, solid-masked D3Q19 TRT
//! (two-relaxation-time) tile collision (`BoundaryGrid3` and `SparseGrid3`).
//!
//! Matches [`crate::d3q19::collide_cell3`] bit-for-bit for every fluid lane
//! while preserving masked solid output lanes verbatim.

use std::sync::OnceLock;

use super::{
    MaskedTileMacros, TileInput, TileOutput, prepare_masked_tile, validate_masked_output,
};
use crate::d3q19::{CollisionError3, CollisionModel3, E3, OPP3, Q3, TILE_CELLS, W3, equilibrium3};

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86;

pub(super) type TrtKernel = for<'input, 'output> fn(
    &TileInput<'input>,
    &mut TileOutput<'output>,
    &MaskedTileMacros,
    u64,
    f64,
    f64,
) -> Result<(), (usize, CollisionError3)>;

/// Effective implementation selected for general-force masked D3Q19 TRT tile
/// collision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3q19TrtSimdTier {
    /// Portable scalar twin.
    Scalar,
    /// AArch64 NEON, two independent cells per vector.
    Neon,
    /// x86-64 AVX2, four independent cells per vector.
    Avx2,
}

impl D3q19TrtSimdTier {
    /// Stable lowercase name for receipts, ledger rows, and tune keys.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Neon => "neon",
            Self::Avx2 => "avx2",
        }
    }
}

struct Dispatch {
    tier: D3q19TrtSimdTier,
    kernel: TrtKernel,
}

static DISPATCH: OnceLock<Dispatch> = OnceLock::new();

/// Tier selected once for general-force masked D3Q19 TRT collision.
#[must_use]
pub fn d3q19_trt_simd_tier() -> D3q19TrtSimdTier {
    dispatch().tier
}

pub(super) fn collide_trt_tile(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    solid_mask: u64,
    tau: f64,
    magic: f64,
    force_for_lane: impl Fn(usize) -> [f64; 3],
) -> Result<(), (usize, CollisionError3)> {
    if solid_mask == u64::MAX {
        return Ok(());
    }
    if let Err(err) = (CollisionModel3::Trt { tau, magic }).validate() {
        let first_fluid = (!solid_mask).trailing_zeros() as usize;
        return Err((first_fluid, err));
    }
    let macros = prepare_masked_tile(input, solid_mask, force_for_lane)?;
    (dispatch().kernel)(input, output, &macros, solid_mask, tau, magic)
}

#[cfg(any(test, miri, not(target_arch = "aarch64")))]
pub(super) fn scalar_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
    magic: f64,
) -> Result<(), (usize, CollisionError3)> {
    let even_rate = 1.0 / tau;
    let odd_rate = 1.0 / (0.5 + magic / (tau - 0.5));
    let even_source_factor = 1.0 - 0.5 * even_rate;
    let odd_source_factor = 1.0 - 0.5 * odd_rate;
    for lane in 0..TILE_CELLS {
        if solid_mask & (1u64 << lane) != 0 {
            continue;
        }
        let velocity = [
            macros.velocity[0][lane],
            macros.velocity[1][lane],
            macros.velocity[2][lane],
        ];
        let force = [
            macros.force[0][lane],
            macros.force[1][lane],
            macros.force[2][lane],
        ];
        let equilibrium = equilibrium3(macros.rho[lane], velocity);
        let uf: f64 = velocity.iter().zip(force).map(|(u, f)| u * f).sum();
        let mut post = [0.0; Q3];
        post[0] = input[0][lane]
            - even_rate * (input[0][lane] - equilibrium[0])
            - even_source_factor * 3.0 * W3[0] * uf;
        for q in (1..Q3).step_by(2) {
            let opposite = OPP3[q];
            let neq = input[q][lane] - equilibrium[q];
            let neq_opposite = input[opposite][lane] - equilibrium[opposite];
            let even = 0.5 * (neq + neq_opposite);
            let odd = 0.5 * (neq - neq_opposite);
            let e = [f64::from(E3[q].0), f64::from(E3[q].1), f64::from(E3[q].2)];
            let eu: f64 = e.iter().zip(velocity).map(|(e, u)| e * u).sum();
            let ef: f64 = e.iter().zip(force).map(|(e, f)| e * f).sum();
            let source_even = W3[q] * (9.0 * eu * ef - 3.0 * uf);
            let source_odd = 3.0 * W3[q] * ef;
            let even_change = -even_rate * even + even_source_factor * source_even;
            let odd_change = -odd_rate * odd + odd_source_factor * source_odd;
            post[q] = input[q][lane] + even_change + odd_change;
            post[opposite] = input[opposite][lane] + even_change - odd_change;
        }
        for (direction, value) in post.into_iter().enumerate() {
            if !value.is_finite() {
                return Err((lane, CollisionError3::NonFiniteOutput { direction, value }));
            }
            output[direction][lane] = value;
        }
    }
    Ok(())
}

#[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(super) fn validate_output(
    output: &TileOutput<'_>,
    solid_mask: u64,
) -> Result<(), (usize, CollisionError3)> {
    validate_masked_output(output, solid_mask)
}

fn dispatch() -> &'static Dispatch {
    DISPATCH.get_or_init(build_dispatch)
}

#[cfg(miri)]
fn build_dispatch() -> Dispatch {
    Dispatch {
        tier: D3q19TrtSimdTier::Scalar,
        kernel: scalar_kernel,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
fn build_dispatch() -> Dispatch {
    Dispatch {
        tier: D3q19TrtSimdTier::Neon,
        kernel: neon::selected_kernel,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
fn build_dispatch() -> Dispatch {
    let (kernel, tier) = x86::select_kernel();
    Dispatch { tier, kernel }
}

#[cfg(all(not(miri), not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn build_dispatch() -> Dispatch {
    Dispatch {
        tier: D3q19TrtSimdTier::Scalar,
        kernel: scalar_kernel,
    }
}

#[cfg(any(test, target_arch = "x86_64"))]
pub(super) const fn selected_x86_tier_for(
    avx2_available: bool,
    fma_available: bool,
) -> D3q19TrtSimdTier {
    if avx2_available && fma_available {
        D3q19TrtSimdTier::Avx2
    } else {
        D3q19TrtSimdTier::Scalar
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3q19::collide_cell3;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit_signed(state: &mut u64) -> f64 {
        let bits = splitmix64(state) >> 11;
        2.0 * ((bits as f64) * (1.0 / ((1u64 << 53) as f64))) - 1.0
    }

    #[test]
    fn trt_active_tier_matches_collide_cell3_bitwise_across_masks() {
        let masks = [0u64, u64::MAX, 0xAAAA_5555_F0F0_0F0F, 1u64 << 17, !(1u64 << 5)];
        for (idx, &mask) in masks.iter().enumerate() {
            let mut rng = 0x4BE2_1001 + idx as u64;
            let mut pop = [[0.0; TILE_CELLS]; Q3];
            let mut forces = [[0.0; 3]; TILE_CELLS];
            for lane in 0..TILE_CELLS {
                if mask & (1u64 << lane) != 0 {
                    for direction in 0..Q3 {
                        pop[direction][lane] = f64::NAN;
                    }
                    continue;
                }
                let rho = 0.85 + 0.4 * (0.5 + 0.5 * unit_signed(&mut rng));
                let u = [
                    0.07 * unit_signed(&mut rng),
                    0.07 * unit_signed(&mut rng),
                    0.07 * unit_signed(&mut rng),
                ];
                let eq = equilibrium3(rho, u);
                for direction in 0..Q3 {
                    pop[direction][lane] = eq[direction] + 1.0e-3 * unit_signed(&mut rng);
                }
                forces[lane] = [
                    1.5e-4 * unit_signed(&mut rng),
                    1.5e-4 * unit_signed(&mut rng),
                    1.5e-4 * unit_signed(&mut rng),
                ];
            }
            let input: TileInput<'_> = core::array::from_fn(|q| &pop[q]);
            let mut actual_buf = [[0.0_f64; TILE_CELLS]; Q3];
            for direction in 0..Q3 {
                for lane in 0..TILE_CELLS {
                    actual_buf[direction][lane] = if mask & (1u64 << lane) != 0 {
                        f64::from_bits(
                            0x4011_0000_0000_0000u64 | ((direction as u64) << 8) | (lane as u64),
                        )
                    } else {
                        f64::NAN
                    };
                }
            }
            let expected_solid = actual_buf;
            let mut output: TileOutput<'_> =
                actual_buf.each_mut().map(|slice| slice as &mut [f64; TILE_CELLS]);
            let tau = 0.72;
            let magic = 0.25;
            collide_trt_tile(&input, &mut output, mask, tau, magic, |lane| forces[lane])
                .expect("valid TRT tile must collide cleanly");

            for lane in 0..TILE_CELLS {
                if mask & (1u64 << lane) != 0 {
                    for direction in 0..Q3 {
                        assert_eq!(
                            actual_buf[direction][lane].to_bits(),
                            expected_solid[direction][lane].to_bits(),
                            "solid lane clobbered in TRT at mask={mask:#x} lane={lane} q={direction}"
                        );
                    }
                    continue;
                }
                let cell_pop = core::array::from_fn(|q| pop[q][lane]);
                let expected =
                    collide_cell3(cell_pop, CollisionModel3::Trt { tau, magic }, forces[lane])
                        .unwrap();
                for direction in 0..Q3 {
                    assert_eq!(
                        actual_buf[direction][lane].to_bits(),
                        expected[direction].to_bits(),
                        "TRT bit divergence tier={} mask={mask:#x} lane={lane} q={direction}",
                        d3q19_trt_simd_tier().name(),
                    );
                }
            }
        }
    }

    #[test]
    fn trt_x86_tier_table_requires_avx2_and_fma() {
        assert_eq!(selected_x86_tier_for(true, true), D3q19TrtSimdTier::Avx2);
        assert_eq!(selected_x86_tier_for(true, false), D3q19TrtSimdTier::Scalar);
        assert_eq!(selected_x86_tier_for(false, true), D3q19TrtSimdTier::Scalar);
        assert_eq!(selected_x86_tier_for(false, false), D3q19TrtSimdTier::Scalar);
    }
}
