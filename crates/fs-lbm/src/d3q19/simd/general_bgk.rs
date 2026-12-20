//! Bit-neutral SIMD dispatch for general-force, solid-masked D3Q19 BGK
//! tile collision (`BoundaryGrid3` and `SparseGrid3`).
//!
//! Unlike the frozen axial-z `Duct` kernel in `super`, this dispatcher matches
//! [`crate::d3q19::collide_cell3`] for arbitrary 3-axis per-cell or uniform
//! body forces (`guo_projection3`) and arbitrary 64-bit tile solid masks.

use std::sync::OnceLock;

use super::{
    MaskedTileMacros, TileInput, TileOutput, prepare_masked_tile, validate_masked_output,
};
use crate::d3q19::{CollisionError3, CollisionModel3, E3, Q3, TILE_CELLS, W3, equilibrium3, guo_projection3};

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;
#[cfg(all(target_arch = "x86_64", not(miri)))]
mod x86;

pub(super) type GeneralBgkKernel = for<'input, 'output> fn(
    &TileInput<'input>,
    &mut TileOutput<'output>,
    &MaskedTileMacros,
    u64,
    f64,
) -> Result<(), (usize, CollisionError3)>;

pub(super) type UnforcedBgkKernel =
    for<'input, 'output> fn(&TileInput<'input>, &mut TileOutput<'output>, f64) -> bool;

/// Effective implementation selected for general-force masked D3Q19 BGK tile
/// collision (`BoundaryGrid3` and `SparseGrid3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum D3q19GeneralBgkSimdTier {
    /// Portable scalar twin.
    Scalar,
    /// AArch64 NEON, two independent cells per vector.
    Neon,
    /// x86-64 AVX2, four independent cells per vector.
    Avx2,
}

impl D3q19GeneralBgkSimdTier {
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
    tier: D3q19GeneralBgkSimdTier,
    kernel: GeneralBgkKernel,
    unforced_kernel: Option<UnforcedBgkKernel>,
}

static DISPATCH: OnceLock<Dispatch> = OnceLock::new();

/// Tier selected once for general-force masked D3Q19 BGK collision.
#[must_use]
pub fn d3q19_general_bgk_simd_tier() -> D3q19GeneralBgkSimdTier {
    dispatch().tier
}

pub(super) fn collide_general_bgk_tile(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    solid_mask: u64,
    tau: f64,
    force_for_lane: impl Fn(usize) -> [f64; 3],
) -> Result<(), (usize, CollisionError3)> {
    if solid_mask == u64::MAX {
        return Ok(());
    }
    if let Err(err) = (CollisionModel3::Bgk { tau }).validate() {
        let first_fluid = (!solid_mask).trailing_zeros() as usize;
        return Err((first_fluid, err));
    }
    let table = dispatch();
    if solid_mask == 0 {
        if let Some(fast) = table.unforced_kernel {
            let all_pos_zero_force = (0..TILE_CELLS).all(|lane| {
                let f = force_for_lane(lane);
                f[0].to_bits() == 0 && f[1].to_bits() == 0 && f[2].to_bits() == 0
            });
            if all_pos_zero_force && fast(input, output, tau) {
                return Ok(());
            }
        }
    }
    let macros = prepare_masked_tile(input, solid_mask, force_for_lane)?;
    (table.kernel)(input, output, &macros, solid_mask, tau)
}

#[cfg(any(test, miri, not(target_arch = "aarch64")))]
pub(super) fn scalar_kernel(
    input: &TileInput<'_>,
    output: &mut TileOutput<'_>,
    macros: &MaskedTileMacros,
    solid_mask: u64,
    tau: f64,
) -> Result<(), (usize, CollisionError3)> {
    let coefficient = 1.0 - 0.5 / tau;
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
        for direction in 0..Q3 {
            let e = [
                f64::from(E3[direction].0),
                f64::from(E3[direction].1),
                f64::from(E3[direction].2),
            ];
            let eu: f64 = e
                .iter()
                .zip(velocity)
                .map(|(component, u)| *component * u)
                .sum();
            let projection = guo_projection3(e, velocity, eu, force);
            let forcing = coefficient * W3[direction] * projection;
            let value = input[direction][lane]
                + (equilibrium[direction] - input[direction][lane]) / tau
                + forcing;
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
        tier: D3q19GeneralBgkSimdTier::Scalar,
        kernel: scalar_kernel,
        unforced_kernel: None,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
fn build_dispatch() -> Dispatch {
    Dispatch {
        tier: D3q19GeneralBgkSimdTier::Neon,
        kernel: neon::selected_kernel,
        unforced_kernel: Some(neon::unforced_kernel),
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
fn build_dispatch() -> Dispatch {
    let (kernel, unforced_kernel, tier) = x86::select_kernel();
    Dispatch {
        tier,
        kernel,
        unforced_kernel,
    }
}

#[cfg(all(not(miri), not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
fn build_dispatch() -> Dispatch {
    Dispatch {
        tier: D3q19GeneralBgkSimdTier::Scalar,
        kernel: scalar_kernel,
        unforced_kernel: None,
    }
}

#[cfg(any(test, target_arch = "x86_64"))]
pub(super) const fn selected_x86_tier_for(
    avx2_available: bool,
    fma_available: bool,
) -> D3q19GeneralBgkSimdTier {
    if avx2_available && fma_available {
        D3q19GeneralBgkSimdTier::Avx2
    } else {
        D3q19GeneralBgkSimdTier::Scalar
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
        let fraction = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * fraction - 1.0
    }

    fn seeded_tile(seed: u64) -> ([[f64; TILE_CELLS]; Q3], [[f64; 3]; TILE_CELLS]) {
        let mut rng = seed;
        let mut pop = [[0.0; TILE_CELLS]; Q3];
        let mut forces = [[0.0; 3]; TILE_CELLS];
        for lane in 0..TILE_CELLS {
            let rho = 0.8 + 0.5 * (0.5 + 0.5 * unit_signed(&mut rng));
            let u = [
                0.08 * unit_signed(&mut rng),
                0.08 * unit_signed(&mut rng),
                0.08 * unit_signed(&mut rng),
            ];
            let eq = equilibrium3(rho, u);
            for direction in 0..Q3 {
                pop[direction][lane] = eq[direction] + 1.5e-3 * unit_signed(&mut rng);
            }
            forces[lane] = [
                2.0e-4 * unit_signed(&mut rng),
                2.0e-4 * unit_signed(&mut rng),
                2.0e-4 * unit_signed(&mut rng),
            ];
        }
        // Include exact -0.0 velocity / force corner case on lane 0.
        let eq0 = equilibrium3(1.0, [-0.0, 0.0, -0.0]);
        for direction in 0..Q3 {
            pop[direction][0] = eq0[direction];
        }
        forces[0] = [-0.0, 0.0, -0.0];
        (pop, forces)
    }

    #[test]
    fn general_bgk_active_tier_matches_collide_cell3_bitwise_across_masks() {
        let masks = [
            0u64,
            u64::MAX,
            0xAAAA_AAAA_AAAA_AAAA,
            0x5555_5555_5555_5555,
            0x0F0F_F0F0_1234_5678,
            1u64 << 0,
            1u64 << 63,
            !1u64,
        ];
        for (idx, &mask) in masks.iter().enumerate() {
            let (mut pop, forces) = seeded_tile(0x4BE2_0001 + idx as u64);
            // Poison solid input lanes with NaN to ensure solid inputs never corrupt fluid lanes.
            for lane in 0..TILE_CELLS {
                if mask & (1u64 << lane) != 0 {
                    for direction in 0..Q3 {
                        pop[direction][lane] = f64::NAN;
                    }
                }
            }
            let input: TileInput<'_> = core::array::from_fn(|q| &pop[q]);
            let mut actual_buf = [[0.0_f64; TILE_CELLS]; Q3];
            for direction in 0..Q3 {
                for lane in 0..TILE_CELLS {
                    // Unique sentinel bits per (direction, lane) for solid-lane preservation proof.
                    actual_buf[direction][lane] = if mask & (1u64 << lane) != 0 {
                        f64::from_bits(
                            0x4009_0000_0000_0000u64 | ((direction as u64) << 8) | (lane as u64),
                        )
                    } else {
                        f64::NAN
                    };
                }
            }
            let expected_solid = actual_buf;
            let mut output: TileOutput<'_> =
                actual_buf.each_mut().map(|slice| slice as &mut [f64; TILE_CELLS]);
            let tau = 0.625;
            collide_general_bgk_tile(&input, &mut output, mask, tau, |lane| forces[lane])
                .expect("valid tile must collide cleanly");

            for lane in 0..TILE_CELLS {
                if mask & (1u64 << lane) != 0 {
                    for direction in 0..Q3 {
                        assert_eq!(
                            actual_buf[direction][lane].to_bits(),
                            expected_solid[direction][lane].to_bits(),
                            "solid lane clobbered at mask={mask:#x} lane={lane} q={direction}"
                        );
                    }
                    continue;
                }
                let cell_pop = core::array::from_fn(|q| pop[q][lane]);
                let expected =
                    collide_cell3(cell_pop, CollisionModel3::Bgk { tau }, forces[lane]).unwrap();
                for direction in 0..Q3 {
                    assert_eq!(
                        actual_buf[direction][lane].to_bits(),
                        expected[direction].to_bits(),
                        "BGK bit divergence tier={} mask={mask:#x} lane={lane} q={direction}",
                        d3q19_general_bgk_simd_tier().name(),
                    );
                }
            }
        }
    }

    #[test]
    fn g2_unforced_bgk_reports_first_nonfinite_lane_then_direction() {
        // BoundaryGrid3 rejects nonfinite inputs at the setter. Exercise the
        // dispatcher's checked fallback directly, before any grid validation.
        let (mut pop, _) = seeded_tile(0x4BEB);
        pop[0][11] = f64::NAN;
        pop[1][6] = f64::INFINITY;
        pop[2][6] = f64::NEG_INFINITY;
        let mut out = [[0.0; TILE_CELLS]; Q3];
        let err =
            collide_general_bgk_tile(&pop.each_ref(), &mut out.each_mut(), 0, 0.8, |_| [0.0; 3])
                .expect_err("opposing infinities must not be reported as invalid density");
        assert!(
            matches!(
                err,
                (6, CollisionError3::NonFinitePopulation { direction: 1, value })
                    if value == f64::INFINITY
            ),
            "{err:?}"
        );
    }

    #[test]
    fn general_bgk_x86_tier_table_requires_avx2_and_fma() {
        assert_eq!(
            selected_x86_tier_for(true, true),
            D3q19GeneralBgkSimdTier::Avx2
        );
        assert_eq!(
            selected_x86_tier_for(true, false),
            D3q19GeneralBgkSimdTier::Scalar
        );
        assert_eq!(
            selected_x86_tier_for(false, true),
            D3q19GeneralBgkSimdTier::Scalar
        );
        assert_eq!(
            selected_x86_tier_for(false, false),
            D3q19GeneralBgkSimdTier::Scalar
        );
    }
}
