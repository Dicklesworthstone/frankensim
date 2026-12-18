//! Bit-neutral SIMD dispatch for D3Q19 central-moment, split-bulk central-moment,
//! and Geier (2015) reduced-cumulant tile collision (`BoundaryGrid3` and
//! `SparseGrid3`).
//!
//! Hardware FMA (`vfmaq_f64` on AArch64 NEON, `_mm256_fmadd_pd` on x86-64
//! AVX2+FMA) matches every explicit `.mul_add(...)` chain in
//! [`crate::d3q19::collide_cell3`] bit-for-bit across all 19 moments, including
//! zero-force elision and solid-mask lane preservation.

use std::sync::OnceLock;

use super::{
    MaskedTileMacros, TileInput, TileOutput, prepare_masked_tile, validate_masked_output,
};
use crate::d3q19::{CollisionError3, CollisionModel3, Q3, TILE_CELLS};
#[cfg(any(test, miri, not(target_arch = "aarch64")))]
use crate::d3q19::collide_cell3;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86;

#[derive(Clone, Copy)]
pub(super) struct MomentParams {
    pub(super) model: CollisionModel3,
    pub(super) rates: [f64; Q3],
    pub(super) bulk_delta: Option<f64>,
    pub(super) use_cumulants: bool,
}

impl MomentParams {
    fn from_model(model: CollisionModel3) -> Self {
        match model {
            CollisionModel3::CentralMoment {
                second_order_rate,
                higher_order_rate,
            } => Self {
                model,
                rates: core::array::from_fn(|m| {
                    if m < 4 {
                        0.0
                    } else if m < 10 {
                        second_order_rate
                    } else {
                        higher_order_rate
                    }
                }),
                bulk_delta: None,
                use_cumulants: false,
            },
            CollisionModel3::CentralMomentBulk {
                shear_rate,
                bulk_rate,
                higher_order_rate,
            } => Self {
                model,
                rates: core::array::from_fn(|m| {
                    if m < 4 {
                        0.0
                    } else if m < 10 {
                        shear_rate
                    } else {
                        higher_order_rate
                    }
                }),
                bulk_delta: if bulk_rate != shear_rate {
                    Some(bulk_rate - shear_rate)
                } else {
                    None
                },
                use_cumulants: false,
            },
            CollisionModel3::ReducedCumulant {
                second_order_rate,
                third_order_rate,
                fourth_order_rate,
            } => Self {
                model,
                rates: core::array::from_fn(|m| {
                    if m < 4 {
                        0.0
                    } else if m < 10 {
                        second_order_rate
                    } else if m < 16 {
                        third_order_rate
                    } else {
                        fourth_order_rate
                    }
                }),
                bulk_delta: None,
                use_cumulants: true,
            },
            CollisionModel3::Bgk { .. } | CollisionModel3::Trt { .. } => {
                unreachable!("moment SIMD kernel handles only moment/cumulant models")
            }
        }
    }
}

pub(super) type MomentKernel = for<'input, 'output> fn(
    &TileInput<'input>,
    &mut TileOutput<'output>,
    &MaskedTileMacros,
    u64,
    MomentParams,
) -> Result<(), (usize, CollisionError3)>;

/// Effective implementation selected for D3Q19 central-moment and reduced-cumulant
/// tile collision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3q19MomentSimdTier {
    /// Portable scalar twin.
    Scalar,
    /// AArch64 NEON + hardware FMA, two independent cells per vector.
    Neon,
    /// x86-64 AVX2 + hardware FMA, four independent cells per vector.
    Avx2,
}

impl D3q19MomentSimdTier {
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
    tier: D3q19MomentSimdTier,
    kernel: MomentKernel,
}

static DISPATCH: OnceLock<Dispatch> = OnceLock::new();

/// Tier selected once for D3Q19 central-moment and reduced-cumulant collision.
#[must_use]
pub fn d3q19_moment_simd_tier() -> D3q19MomentSimdTier {
    dispatch().tier
}

pub(super) fn collide_moment_tile(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    solid_mask: u64,
    model: CollisionModel3,
    force_for_lane: impl Fn(usize) -> [f64; 3],
) -> Result<(), (usize, CollisionError3)> {
    if solid_mask == u64::MAX {
        return Ok(());
    }
    if let Err(err) = model.validate() {
        let first_fluid = (!solid_mask).trailing_zeros() as usize;
        return Err((first_fluid, err));
    }
    let macros = prepare_masked_tile(input, solid_mask, force_for_lane)?;
    let params = MomentParams::from_model(model);
    (dispatch().kernel)(input, output, &macros, solid_mask, params)
}

#[cfg(any(test, miri, not(target_arch = "aarch64")))]
pub(super) fn scalar_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    params: MomentParams,
) -> Result<(), (usize, CollisionError3)> {
    for lane in 0..TILE_CELLS {
        if solid_mask & (1u64 << lane) != 0 {
            continue;
        }
        let populations = core::array::from_fn(|q| input[q][lane]);
        let force = [
            macros.force[0][lane],
            macros.force[1][lane],
            macros.force[2][lane],
        ];
        let post = collide_cell3(populations, params.model, force).map_err(|err| (lane, err))?;
        for direction in 0..Q3 {
            output[direction][lane] = post[direction];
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
        tier: D3q19MomentSimdTier::Scalar,
        kernel: scalar_kernel,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
fn build_dispatch() -> Dispatch {
    Dispatch {
        tier: D3q19MomentSimdTier::Neon,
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
        tier: D3q19MomentSimdTier::Scalar,
        kernel: scalar_kernel,
    }
}

#[cfg(any(test, target_arch = "x86_64"))]
pub(super) const fn selected_x86_tier_for(
    avx2_available: bool,
    fma_available: bool,
) -> D3q19MomentSimdTier {
    if avx2_available && fma_available {
        D3q19MomentSimdTier::Avx2
    } else {
        D3q19MomentSimdTier::Scalar
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3q19::equilibrium3;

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
    fn moment_and_cumulant_active_tier_matches_collide_cell3_bitwise() {
        let models = [
            CollisionModel3::CentralMoment {
                second_order_rate: 1.45,
                higher_order_rate: 1.15,
            },
            CollisionModel3::CentralMomentBulk {
                shear_rate: 1.55,
                bulk_rate: 0.92,
                higher_order_rate: 1.1,
            },
            CollisionModel3::CentralMomentBulk {
                shear_rate: 1.35,
                bulk_rate: 1.35,
                higher_order_rate: 1.05,
            },
            CollisionModel3::ReducedCumulant {
                second_order_rate: 1.68,
                third_order_rate: 1.22,
                fourth_order_rate: 0.94,
            },
        ];
        let masks = [0u64, u64::MAX, 0xA5A5_5A5A_0F0F_F0F0, 1u64 << 3, !(1u64 << 62)];

        for (m_idx, &model) in models.iter().enumerate() {
            for (k_idx, &mask) in masks.iter().enumerate() {
                let mut rng = 0x4BE2_2000 + (m_idx as u64) * 16 + k_idx as u64;
                let mut pop = [[0.0; TILE_CELLS]; Q3];
                let mut forces = [[0.0; 3]; TILE_CELLS];
                for lane in 0..TILE_CELLS {
                    if mask & (1u64 << lane) != 0 {
                        for direction in 0..Q3 {
                            pop[direction][lane] = f64::NAN;
                        }
                        continue;
                    }
                    let rho = 0.85 + 0.35 * (0.5 + 0.5 * unit_signed(&mut rng));
                    let u = [
                        0.09 * unit_signed(&mut rng),
                        0.09 * unit_signed(&mut rng),
                        0.09 * unit_signed(&mut rng),
                    ];
                    let eq = equilibrium3(rho, u);
                    for direction in 0..Q3 {
                        pop[direction][lane] = eq[direction] + 1.2e-3 * unit_signed(&mut rng);
                    }
                    // Mix strictly-zero and nonzero forces inside the same 4-lane chunks.
                    forces[lane] = if lane % 3 == 0 {
                        [0.0, 0.0, 0.0]
                    } else {
                        [
                            1.8e-4 * unit_signed(&mut rng),
                            1.8e-4 * unit_signed(&mut rng),
                            1.8e-4 * unit_signed(&mut rng),
                        ]
                    };
                }
                let input: TileInput<'_> = core::array::from_fn(|q| &pop[q]);
                let mut actual_buf = [[0.0_f64; TILE_CELLS]; Q3];
                for direction in 0..Q3 {
                    for lane in 0..TILE_CELLS {
                        actual_buf[direction][lane] = if mask & (1u64 << lane) != 0 {
                            f64::from_bits(
                                0x4022_0000_0000_0000u64
                                    | ((direction as u64) << 8)
                                    | (lane as u64),
                            )
                        } else {
                            f64::NAN
                        };
                    }
                }
                let expected_solid = actual_buf;
                let mut output: TileOutput<'_> =
                    actual_buf.each_mut().map(|slice| slice as &mut [f64; TILE_CELLS]);

                collide_moment_tile(&input, &mut output, mask, model, |lane| forces[lane])
                    .expect("valid moment tile must collide cleanly");

                for lane in 0..TILE_CELLS {
                    if mask & (1u64 << lane) != 0 {
                        for direction in 0..Q3 {
                            assert_eq!(
                                actual_buf[direction][lane].to_bits(),
                                expected_solid[direction][lane].to_bits(),
                                "solid lane clobbered in moment model={model:?} lane={lane} q={direction}"
                            );
                        }
                        continue;
                    }
                    let cell_pop = core::array::from_fn(|q| pop[q][lane]);
                    let expected = collide_cell3(cell_pop, model, forces[lane]).unwrap();
                    for direction in 0..Q3 {
                        assert_eq!(
                            actual_buf[direction][lane].to_bits(),
                            expected[direction].to_bits(),
                            "moment bit divergence tier={} model={model:?} mask={mask:#x} lane={lane} q={direction}",
                            d3q19_moment_simd_tier().name(),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn moment_x86_tier_table_requires_avx2_and_fma() {
        assert_eq!(selected_x86_tier_for(true, true), D3q19MomentSimdTier::Avx2);
        assert_eq!(selected_x86_tier_for(true, false), D3q19MomentSimdTier::Scalar);
        assert_eq!(selected_x86_tier_for(false, true), D3q19MomentSimdTier::Scalar);
        assert_eq!(selected_x86_tier_for(false, false), D3q19MomentSimdTier::Scalar);
    }
}
