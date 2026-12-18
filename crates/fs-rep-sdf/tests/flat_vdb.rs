//! Gauntlet G0–G5 verification suite for `FlatVdbGrid`, `splat_quartic_conserving`,
//! `VdbBudgetTracker`, and `NarrowBand::compile_flat` (bead
//! `frankensim-physika-uplift-root-0vyf4.11`).

#![deny(unsafe_code)]

use asupersync::types::Budget;
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::Point3;
use fs_geom::fixtures::SphereChart;
use fs_rep_sdf::{
    FLAT_VDB_TILE_DIM, FLAT_VDB_TILE_VOLUME, Face6, FlatVdbError, FlatVdbGrid, FlatVdbTile,
    MAX_FLAT_VDB_TILES, MAX_SPLAT_GRID_COORD, NarrowBand, SplatParticle, TILE_ABSENT,
    VdbBudgetError, VdbBudgetTracker, VdbGrid, flat_lookup_slots, is_tile_aligned,
    local_voxel_index, splat_quartic_conserving, splat_quartic_into_existing,
    splat_quartic_weights_1d, stencil_27_index, tile_fingerprint, tile_key_zyx, tile_origin_of,
};
use std::collections::BTreeMap;
use std::time::Instant;

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0xF1A7_0B11,
                kernel_id: 11,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Deterministic splitmix64 PRNG for repeatable Gauntlet tests.
struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit_f64()
    }

    fn range_i32(&mut self, lo: i32, hi_inclusive: i32) -> i32 {
        let span = (i64::from(hi_inclusive) - i64::from(lo) + 1) as u64;
        (i64::from(lo) + (self.next_u64() % span) as i64) as i32
    }
}

// ---------------------------------------------------------------------------
// G0: Empty grid, bitwise VdbGrid <-> FlatVdbGrid round-trip, direct validation
// ---------------------------------------------------------------------------

#[test]
fn g0_empty_grid_compile_lookup_and_roundtrip() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let vdb: VdbGrid<f32> = VdbGrid::new(-4.5);
        let mut budget = VdbBudgetTracker::unlimited();
        let flat = FlatVdbGrid::compile_from(&vdb, &mut budget, cx).expect("empty compile");

        assert!(flat.is_empty());
        assert_eq!(flat.tile_count(), 0);
        assert_eq!(flat.active_count(), 0);
        assert_eq!(flat.background().to_bits(), (-4.5f32).to_bits());
        assert_eq!(flat.lookup_table(), &[(0, TILE_ABSENT)]);
        assert_eq!(flat.tile_row([0, 0, 0]), None);
        assert_eq!(flat.tile_row([-8, -8, -8]), None);
        assert_eq!(flat.tile_row([i32::MIN, 0, i32::MAX & !7]), None);
        assert_eq!(flat.neighbor_tile(0, Face6::PosX), None);
        assert_eq!(flat.stencil_26_neighbor_tiles(0), [TILE_ABSENT; 27]);
        assert!(!flat.is_active([0, 0, 0]));
        assert_eq!(flat.get([0, 0, 0]).to_bits(), (-4.5f32).to_bits());
        assert_eq!(flat.iter_active().count(), 0);
        assert_eq!(
            flat.resident_bytes(),
            VdbBudgetTracker::flat_grid_bytes::<f32>(0).expect("empty bytes")
        );
        assert_eq!(budget.flat_bytes(), flat.resident_bytes());

        let rt = flat.decompile_to_vdb();
        assert_eq!(rt.background().to_bits(), (-4.5f32).to_bits());
        assert_eq!(rt.active_count(), 0);
        assert_eq!(rt.memory_stats().leaves, 0);
        assert_eq!(rt.memory_stats().internals, 0);
    });
}

#[test]
fn g0_bitwise_vdb_flat_roundtrip_positive_negative_and_deactivated() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let bg = -12.75f32;
        let mut vdb = VdbGrid::new(bg);
        let mut rng = Rng64(0x1234_5678_9ABC_DEF0);
        let mut oracle: BTreeMap<[i32; 3], f32> = BTreeMap::new();

        // Clustered negative/positive voxels + stray distant voxels across multiple 256^3 internals.
        let special_coords = [
            [-1, -1, -1],
            [-8, -8, -8],
            [-9, -16, -257],
            [0, 0, 0],
            [7, 7, 7],
            [8, 0, 0],
            [255, 256, -256],
            [-513, 512, 1023],
        ];
        let special_vals = [
            -0.0f32,
            0.0f32,
            f32::from_bits(1), // smallest positive subnormal
            1.25f32,
            -99.5f32,
            42.0f32,
            1.0e-20f32,
            1.0e20f32,
        ];
        for (c, v) in special_coords.into_iter().zip(special_vals) {
            vdb.set(c, v);
            oracle.insert(c, v);
        }

        for _ in 0..2_500 {
            let c = [
                rng.range_i32(-300, 300),
                rng.range_i32(-300, 300),
                rng.range_i32(-300, 300),
            ];
            let v = rng.range_f64(-100.0, 100.0) as f32;
            vdb.set(c, v);
            oracle.insert(c, v);
        }

        // Deactivate a subset (including some leaving active siblings and some emptying a leaf).
        let to_deactivate: Vec<[i32; 3]> = oracle.keys().step_by(7).copied().collect();
        for c in &to_deactivate {
            vdb.deactivate(*c);
            oracle.remove(c);
        }
        vdb.set([4096, -4096, 4096], 3.5);
        vdb.deactivate([4096, -4096, 4096]);

        let mut budget = VdbBudgetTracker::unlimited();
        let flat = FlatVdbGrid::compile_from(&vdb, &mut budget, cx).expect("compile_from");

        // Canonical (z, y, x) strict sorting and 8-alignment.
        assert_eq!(flat.tile_count(), vdb.memory_stats().leaves as usize);
        for (idx, &k) in flat.keys().iter().enumerate() {
            assert!(is_tile_aligned(k), "tile {idx} key {k:?} must be 8-aligned");
            if idx > 0 {
                assert!(
                    tile_key_zyx(flat.keys()[idx - 1]) < tile_key_zyx(k),
                    "keys must be strictly sorted in (z, y, x) order"
                );
            }
            assert_eq!(flat.tile_row(k), Some(idx as u32));
        }
        assert!(flat.memory_stats().load_factor <= 0.5);
        assert_eq!(flat.active_count(), oracle.len() as u64);
        assert_eq!(flat.active_count(), vdb.active_count());
        assert_eq!(flat.background().to_bits(), bg.to_bits());

        // Exact bitwise value & active agreement on every active, deactivated, and miss voxel.
        let mut flat_map: BTreeMap<[i32; 3], u32> = BTreeMap::new();
        for (c, v) in flat.iter_active() {
            let prev = flat_map.insert(c, v.to_bits());
            assert!(prev.is_none(), "duplicate active coord {c:?}");
            assert!(flat.is_active(c));
            assert_eq!(flat.get(c).to_bits(), v.to_bits());
            assert_eq!(vdb.get(c).to_bits(), v.to_bits());
            assert!(vdb.is_active(c));
        }
        assert_eq!(flat_map.len(), oracle.len());
        for (&c, &v) in &oracle {
            assert_eq!(flat_map.get(&c).copied(), Some(v.to_bits()));
        }
        for &c in &to_deactivate {
            assert!(!flat.is_active(c));
            assert_eq!(flat.get(c).to_bits(), bg.to_bits());
        }
        assert!(!flat.is_active([4096, -4096, 4096]));
        assert_eq!(flat.get([4096, -4096, 4096]).to_bits(), bg.to_bits());
        assert_eq!(flat.get([999_999, -999_999, 123_456]).to_bits(), bg.to_bits());

        // Lossless decompile_to_vdb and decompile_to_vdb_budgeted round-trip.
        let rt1 = flat.decompile_to_vdb();
        let rt2 = flat
            .decompile_to_vdb_budgeted(&mut budget, cx)
            .expect("budgeted decompile");

        for rt in [&rt1, &rt2] {
            assert_eq!(rt.background().to_bits(), vdb.background().to_bits());
            assert_eq!(rt.memory_stats(), vdb.memory_stats());
            let a: Vec<([i32; 3], u32)> = vdb.iter_active().map(|(c, v)| (c, v.to_bits())).collect();
            let b: Vec<([i32; 3], u32)> = rt.iter_active().map(|(c, v)| (c, v.to_bits())).collect();
            assert_eq!(a, b, "decompiled VdbGrid must match original bitwise");
        }
        assert_eq!(budget.vdb_bytes(), vdb.memory_stats().resident_bytes);
        assert_eq!(budget.flat_bytes(), flat.resident_bytes());
    });
}

#[test]
fn g0_compile_from_tiles_refuses_misaligned_duplicate_and_unsorted() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let mk = |origin: [i32; 3]| FlatVdbTile {
            origin,
            mask: [1u64; 8],
            values: [1.0f32; FLAT_VDB_TILE_VOLUME],
        };
        let mut budget = VdbBudgetTracker::unlimited();

        // Misaligned positive & negative.
        assert_eq!(
            FlatVdbGrid::compile_from_tiles(0.0, &[mk([1, 0, 0])], &mut budget, cx),
            Err(FlatVdbError::MisalignedTileOrigin {
                tile_index: 0,
                origin: [1, 0, 0]
            })
        );
        assert_eq!(
            FlatVdbGrid::compile_from_tiles(0.0, &[mk([0, -1, 0])], &mut budget, cx),
            Err(FlatVdbError::MisalignedTileOrigin {
                tile_index: 0,
                origin: [0, -1, 0]
            })
        );

        // Duplicate.
        assert_eq!(
            FlatVdbGrid::compile_from_tiles(0.0, &[mk([-8, 0, 0]), mk([-8, 0, 0])], &mut budget, cx),
            Err(FlatVdbError::DuplicateTileOrigin {
                tile_index: 1,
                origin: [-8, 0, 0]
            })
        );

        // Unsorted along Z, Y, and X.
        assert_eq!(
            FlatVdbGrid::compile_from_tiles(0.0, &[mk([0, 0, 8]), mk([0, 0, 0])], &mut budget, cx),
            Err(FlatVdbError::UnsortedTileOrigins {
                tile_index: 1,
                previous: [0, 0, 8],
                current: [0, 0, 0]
            })
        );
        assert_eq!(
            FlatVdbGrid::compile_from_tiles(0.0, &[mk([0, 8, 0]), mk([8, 0, 0])], &mut budget, cx),
            Err(FlatVdbError::UnsortedTileOrigins {
                tile_index: 1,
                previous: [0, 8, 0],
                current: [8, 0, 0]
            })
        );
        assert_eq!(
            FlatVdbGrid::compile_from_tiles(0.0, &[mk([8, 0, 0]), mk([0, 0, 0])], &mut budget, cx),
            Err(FlatVdbError::UnsortedTileOrigins {
                tile_index: 1,
                previous: [8, 0, 0],
                current: [0, 0, 0]
            })
        );

        // Zero budget mutated on refusals.
        assert_eq!(budget.used_bytes(), 0);

        // Valid canonical (z, y, x) order succeeds.
        let valid = [mk([0, 0, -8]), mk([8, 0, -8]), mk([0, 8, -8]), mk([-8, 0, 0])];
        let flat = FlatVdbGrid::compile_from_tiles(0.0, &valid, &mut budget, cx)
            .expect("canonical tiles succeed");
        assert_eq!(flat.tile_count(), 4);
        assert_eq!(flat.tile_row([1, 0, 0]), None); // misaligned probe returns None
    });
}

// ---------------------------------------------------------------------------
// G0: 6-neighbor & 26-neighbor exact parity (negative coords, diagonals, i32 bounds)
// ---------------------------------------------------------------------------

#[test]
fn g0_neighbor_6_and_26_parity_negative_diagonals_and_i32_bounds() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let mut vdb: VdbGrid<i32> = VdbGrid::new(0);

        // 1) Dense 4x4x4 cluster centered on negative-to-positive origin [-16..=8].
        for tz in [-16, -8, 0, 8] {
            for ty in [-16, -8, 0, 8] {
                for tx in [-16, -8, 0, 8] {
                    // Punch a couple of interior holes to test missing face bridges.
                    if (tx, ty, tz) == (0, 0, 0) || (tx, ty, tz) == (-8, 0, 0) {
                        continue;
                    }
                    vdb.set([tx, ty, tz], tx ^ ty ^ tz);
                }
            }
        }

        // 2) Purely disconnected diagonal & corner tiles (no shared face neighbors).
        vdb.set([1000, 1000, 1000], 1);
        vdb.set([1008, 1008, 1000], 2); // XY edge only
        vdb.set([1008, 1008, 1008], 3); // XYZ corner only (bridged via XY edge)
        vdb.set([2000, 2000, 2000], 4);
        vdb.set([2008, 2008, 2008], 5); // isolated XYZ corner (all 3 edges absent!)

        // 3) Extreme i32::MIN and i32::MAX & !7 boundary tiles + adjacent tiles.
        let max_tile = i32::MAX & !7; // 2_147_483_640
        let min_tile = i32::MIN; // -2_147_483_648
        let extreme_origins = [
            [min_tile, min_tile, min_tile],
            [min_tile + 8, min_tile, min_tile],
            [min_tile, min_tile + 8, min_tile],
            [min_tile + 8, min_tile + 8, min_tile + 8],
            [max_tile, max_tile, max_tile],
            [max_tile - 8, max_tile, max_tile],
            [max_tile, max_tile - 8, max_tile],
            [max_tile - 8, max_tile - 8, max_tile - 8],
            [min_tile, 0, max_tile],
            [max_tile, min_tile, 0],
        ];
        for (i, &o) in extreme_origins.iter().enumerate() {
            // Confirm fingerprint never overflows/panics in debug mode.
            let _fp = tile_fingerprint(o);
            vdb.set(o, i as i32 + 100);
        }

        let mut budget = VdbBudgetTracker::unlimited();
        let flat = FlatVdbGrid::compile_from(&vdb, &mut budget, cx).expect("compile");

        // Verify 100% 6-face parity + exact symmetry on every tile.
        for (row_idx, &origin) in flat.keys().iter().enumerate() {
            let row = row_idx as u32;
            for face in Face6::ALL {
                let expected = face
                    .checked_neighbor_origin(origin)
                    .and_then(|o| flat.tile_row(o));
                let got = flat.neighbor_tile(row, face);
                assert_eq!(
                    got, expected,
                    "6-neighbor mismatch for tile {row} origin {origin:?} face {face:?}"
                );
                if let Some(nbr_row) = got {
                    assert_eq!(
                        flat.neighbor_tile(nbr_row, face.opposite()),
                        Some(row),
                        "6-neighbor symmetry failed for {origin:?} face {face:?}"
                    );
                }
            }

            // Verify 100% 27-entry (center + 26-neighbor) parity on every tile.
            let n27 = flat.stencil_26_neighbor_tiles(row);
            assert_eq!(n27[stencil_27_index(0, 0, 0)], row);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let expected = origin[0]
                            .checked_add(dx * FLAT_VDB_TILE_DIM)
                            .and_then(|ox| {
                                origin[1]
                                    .checked_add(dy * FLAT_VDB_TILE_DIM)
                                    .and_then(|oy| {
                                        origin[2]
                                            .checked_add(dz * FLAT_VDB_TILE_DIM)
                                            .map(|oz| [ox, oy, oz])
                                    })
                            })
                            .and_then(|o| flat.tile_row(o))
                            .unwrap_or(TILE_ABSENT);
                        let got = n27[stencil_27_index(dx, dy, dz)];
                        assert_eq!(
                            got, expected,
                            "26-neighbor mismatch at tile {row} origin {origin:?} offset ({dx},{dy},{dz})"
                        );
                    }
                }
            }
        }

        // Explicitly verify i32 overflow boundary faces are TILE_ABSENT.
        let min_row = flat.tile_row([min_tile, min_tile, min_tile]).expect("min tile");
        assert_eq!(flat.neighbor_tile(min_row, Face6::NegX), None);
        assert_eq!(flat.neighbor_tile(min_row, Face6::NegY), None);
        assert_eq!(flat.neighbor_tile(min_row, Face6::NegZ), None);
        assert!(flat.neighbor_tile(min_row, Face6::PosX).is_some());

        let max_row = flat.tile_row([max_tile, max_tile, max_tile]).expect("max tile");
        assert_eq!(flat.neighbor_tile(max_row, Face6::PosX), None);
        assert_eq!(flat.neighbor_tile(max_row, Face6::PosY), None);
        assert_eq!(flat.neighbor_tile(max_row, Face6::PosZ), None);
        assert!(flat.neighbor_tile(max_row, Face6::NegX).is_some());

        // Explicitly verify isolated diagonal corner tile found accurately.
        let iso_row = flat.tile_row([2000, 2000, 2000]).expect("iso tile");
        let iso_corner = flat.tile_row([2008, 2008, 2008]).expect("iso corner");
        let iso_n27 = flat.stencil_26_neighbor_tiles(iso_row);
        assert_eq!(iso_n27[stencil_27_index(1, 1, 1)], iso_corner);
    });
}

// ---------------------------------------------------------------------------
// G0: Quartic splatting conservation + tile-lookup count <= 8
// ---------------------------------------------------------------------------

#[test]
fn g0_quartic_weights_1d_partition_of_unity_and_symmetry() {
    for i in 0..=1000 {
        let t = (i as f64) / 1000.0;
        let w = splat_quartic_weights_1d(t);
        let w_sym = splat_quartic_weights_1d(1.0 - t);
        let sum = (w[0] + w[1]) + (w[2] + w[3]);
        assert!(
            (sum - 1.0).abs() < 1.0e-15,
            "1D quartic weights failed partition of unity at t={t}: sum={sum}"
        );
        for j in 0..4 {
            assert!(w[j] >= 0.0, "negative weight at t={t} j={j}: {}", w[j]);
            assert!(
                (w[j] - w_sym[3 - j]).abs() < 1.0e-14,
                "symmetry failed at t={t} j={j}: {} vs {}",
                w[j],
                w_sym[3 - j]
            );
        }
    }
}

#[test]
fn g0_splat_quartic_single_particle_boundaries_and_lookup_counts() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let h = 0.5;
        let h3 = h * h * h;
        let mass = 3.7;
        // (position_in_voxels, expected_exact_tile_lookups)
        let cases: [([f64; 3], u32); 7] = [
            ([3.3, 4.1, 2.7], 1),             // strictly inside tile [0, 0, 0]
            ([7.999, 3.5, 3.5], 2),           // straddles X tile seam [0, 8]
            ([7.999, -0.001, 3.5], 4),        // straddles X and Y tile seams
            ([7.999, -0.001, -8.001], 8),     // straddles X, Y, Z tile corners (negative!)
            ([-0.001, -0.001, -0.001], 8),    // straddles origin corner in all 8 octants
            ([0.0, 0.0, 0.0], 8),             // exact integer origin (w[3] == 0, still spans [-1..=1])
            ([-1.0e-17, -1.0e-17, -1.0e-17], 8), // negative sub-ulp rounding edge case (t == 1.0)
        ];

        for (vpos, expected_lookups) in cases {
            let p = SplatParticle {
                position: [vpos[0] * h, vpos[1] * h, vpos[2] * h],
                mass,
            };
            let mut budget = VdbBudgetTracker::unlimited();
            let (grid, report) =
                splat_quartic_conserving(&[p], h, &mut budget, cx).expect("splat");
            assert_eq!(report.particles, 1);
            assert_eq!(
                report.max_tile_lookups_per_particle, expected_lookups,
                "unexpected tile lookup count for vpos {vpos:?}"
            );
            assert_eq!(report.tile_lookups, u64::from(expected_lookups));
            assert!(report.max_tile_lookups_per_particle <= 8);

            let integral: f64 = grid.iter_active().map(|(_, rho)| rho).sum::<f64>() * h3;
            let rel_err = (integral - mass).abs() / mass;
            assert!(
                rel_err < 1.0e-14,
                "single-particle conservation failed at {vpos:?}: integral={integral}, mass={mass}, rel_err={rel_err:e}"
            );
            assert_eq!(budget.flat_bytes(), grid.resident_bytes());
            assert_eq!(budget.vdb_bytes(), 0);
        }
    });
}

#[test]
fn g0_splat_quartic_10000_particles_conservation_and_lookup_cap() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let h = 0.25;
        let h3 = h * h * h;
        let mut rng = Rng64(0x5A17_C0DE_BEEF_0011);
        let n_particles = 10_000usize;
        let mut particles = Vec::with_capacity(n_particles);
        let mut total_mass = 0.0f64;

        for i in 0..n_particles {
            // Mix wide negative/positive range with deliberate tile-corner straddlers.
            let pos = if i % 4 == 0 {
                // Directly near 8-voxel tile corners in [-1000, 1000] voxels.
                let tx = f64::from(rng.range_i32(-125, 125) * 8);
                let ty = f64::from(rng.range_i32(-125, 125) * 8);
                let tz = f64::from(rng.range_i32(-125, 125) * 8);
                [
                    (tx + rng.range_f64(-0.05, 0.05)) * h,
                    (ty + rng.range_f64(-0.05, 0.05)) * h,
                    (tz + rng.range_f64(-0.05, 0.05)) * h,
                ]
            } else {
                [
                    rng.range_f64(-1000.0, 1000.0) * h,
                    rng.range_f64(-1000.0, 1000.0) * h,
                    rng.range_f64(-1000.0, 1000.0) * h,
                ]
            };
            let mass = rng.range_f64(0.1, 10.0);
            total_mass += mass;
            particles.push(SplatParticle {
                position: pos,
                mass,
            });
        }

        let mut budget = VdbBudgetTracker::unlimited();
        let (grid, report) =
            splat_quartic_conserving(&particles, h, &mut budget, cx).expect("10k splat");

        assert_eq!(report.particles, n_particles as u64);
        assert!(
            report.max_tile_lookups_per_particle <= 8,
            "exceeded 8 tile lookups per particle: {}",
            report.max_tile_lookups_per_particle
        );
        assert!(
            report.tile_lookups <= 8 * (n_particles as u64),
            "total lookups {} exceeded 8 * N",
            report.tile_lookups
        );
        // Average lookups must be dramatically below the 64 naive voxel lookups.
        assert!(
            report.tile_lookups < 8 * (n_particles as u64),
            "expected interior particles to require fewer than 8 lookups on average"
        );
        assert_eq!(report.tiles_touched, grid.tile_count());

        let integral: f64 = grid.iter_active().map(|(_, rho)| rho).sum::<f64>() * h3;
        let rel_err = (integral - total_mass).abs() / total_mass;
        assert!(
            rel_err < 1.0e-13,
            "10k-particle mass conservation failed: integral={integral}, total_mass={total_mass}, rel_err={rel_err:e}"
        );

        // Verify splat_quartic_into_existing matches bitwise when given the same tile topology.
        let zero_tiles: Vec<FlatVdbTile<f64>> = grid
            .keys()
            .iter()
            .map(|&origin| FlatVdbTile {
                origin,
                mask: [0u64; 8],
                values: [0.0f64; FLAT_VDB_TILE_VOLUME],
            })
            .collect();
        let mut budget2 = VdbBudgetTracker::unlimited();
        let mut fixed = FlatVdbGrid::compile_from_tiles(0.0, &zero_tiles, &mut budget2, cx)
            .expect("compile zero topology");
        let report_fixed =
            splat_quartic_into_existing(&mut fixed, &particles, h, cx).expect("splat into fixed");
        assert_eq!(report_fixed.tile_lookups, report.tile_lookups);
        assert_eq!(
            report_fixed.max_tile_lookups_per_particle,
            report.max_tile_lookups_per_particle
        );
        let a_bits: Vec<u64> = grid.values().iter().map(|v| v.to_bits()).collect();
        let b_bits: Vec<u64> = fixed.values().iter().map(|v| v.to_bits()).collect();
        assert_eq!(a_bits, b_bits);
        assert_eq!(grid.masks(), fixed.masks());

        // Missing tile refusal leaves fixed grid unchanged.
        let stray = [SplatParticle {
            position: [50_000.0 * h, 50_000.0 * h, 50_000.0 * h],
            mass: 1.0,
        }];
        let err = splat_quartic_into_existing(&mut fixed, &stray, h, cx)
            .expect_err("stray particle must refuse missing tile");
        assert!(matches!(err, FlatVdbError::MissingTile { particle_index: 0, .. }));
        let c_bits: Vec<u64> = fixed.values().iter().map(|v| v.to_bits()).collect();
        assert_eq!(b_bits, c_bits);
    });
}

// ---------------------------------------------------------------------------
// G1: 7-point Laplacian oracle = 6.0 on x^2+y^2+z^2 + NarrowBand parity + speedup
// ---------------------------------------------------------------------------

#[test]
fn g1_laplacian_7pt_oracle_exact_parity_vdb_vs_flat() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let h = 0.5f64;
        let inv_h2 = 1.0 / (h * h);
        let mut vdb = VdbGrid::new(0.0f64);

        // Span negative and positive coordinates crossing multiple 8³ tile seams:
        // [-12..=11] => 24^3 = 13,824 voxels across 4x4x4 tiles (straddling -16, -8, 0, 8).
        for k in -12..=11 {
            let z = f64::from(k) * h;
            for j in -12..=11 {
                let y = f64::from(j) * h;
                for i in -12..=11 {
                    let x = f64::from(i) * h;
                    vdb.set([i, j, k], x * x + y * y + z * z);
                }
            }
        }

        let mut budget = VdbBudgetTracker::unlimited();
        let flat = FlatVdbGrid::compile_from(&vdb, &mut budget, cx).expect("compile");

        // Compute 7-point Laplacian on VdbGrid.
        let mut vdb_lap: BTreeMap<[i32; 3], f64> = BTreeMap::new();
        for (c, v0) in vdb.iter_active() {
            let nbrs = [
                [c[0] - 1, c[1], c[2]],
                [c[0] + 1, c[1], c[2]],
                [c[0], c[1] - 1, c[2]],
                [c[0], c[1] + 1, c[2]],
                [c[0], c[1], c[2] - 1],
                [c[0], c[1], c[2] + 1],
            ];
            if nbrs.iter().all(|&n| vdb.is_active(n)) {
                let sum: f64 = nbrs.iter().map(|&n| vdb.get(n)).sum();
                let lap = (sum - 6.0 * v0) * inv_h2;
                vdb_lap.insert(c, lap);
            }
        }

        // Compute 7-point Laplacian on FlatVdbGrid via zero-hash stencil_6_for_each_tile.
        let mut flat_lap: BTreeMap<[i32; 3], f64> = BTreeMap::new();
        flat.stencil_6_for_each_tile(|view| {
            view.for_each_active_voxel(|lx, ly, lz, v0| {
                if let Some(n) = view.neighbors_6_if_all_active(lx, ly, lz) {
                    let sum = ((((n[0] + n[1]) + n[2]) + n[3]) + n[4]) + n[5];
                    let lap = (sum - 6.0 * v0) * inv_h2;
                    let c = [
                        view.origin[0] + lx as i32,
                        view.origin[1] + ly as i32,
                        view.origin[2] + lz as i32,
                    ];
                    flat_lap.insert(c, lap);
                }
            });
        });

        // Expect exact interior count (22^3 = 10,648), exact = 6.0, and bitwise Vdb == Flat parity!
        assert_eq!(vdb_lap.len(), 22 * 22 * 22);
        assert_eq!(flat_lap.len(), vdb_lap.len());
        for (&c, &v_val) in &vdb_lap {
            let f_val = *flat_lap.get(&c).expect("interior coord present in flat");
            assert_eq!(
                v_val.to_bits(),
                f_val.to_bits(),
                "bitwise Laplacian mismatch at {c:?}: vdb={v_val} vs flat={f_val}"
            );
            assert!(
                (f_val - 6.0).abs() < 1.0e-11,
                "Laplacian oracle != 6.0 at {c:?}: got {f_val}"
            );
        }
    });
}

#[test]
fn g1_narrow_band_compile_flat_stencil_parity() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let sphere = SphereChart {
            center: Point3::new(0.1, -0.2, 0.05),
            radius: 1.0,
        };
        let band = NarrowBand::from_chart(&sphere, 0.2, 3, cx).expect("narrow band");
        let mut budget = VdbBudgetTracker::unlimited();
        let flat = band.compile_flat(&mut budget, cx).expect("compile_flat");

        assert_eq!(flat.active_count(), band.grid().active_count());
        let h = band.h();
        let mut flat_interior = 0u64;
        let mut flat_dev_sum = 0.0f64;

        flat.stencil_6_for_each_tile(|view| {
            view.for_each_active_voxel(|lx, ly, lz, v0| {
                if let Some(n) = view.neighbors_6_if_all_active(lx, ly, lz) {
                    flat_interior += 1;
                    let phi = f64::from(v0);
                    let mut acc = 0.0f64;
                    for axis in 0..3 {
                        let dm = (phi - f64::from(n[axis * 2])) / h;
                        let dp = (f64::from(n[axis * 2 + 1]) - phi) / h;
                        let d = if phi >= 0.0 {
                            let a = dm.max(0.0);
                            let b = dp.min(0.0);
                            (a * a).max(b * b)
                        } else {
                            let a = dp.max(0.0);
                            let b = dm.min(0.0);
                            (a * a).max(b * b)
                        };
                        acc += d;
                    }
                    flat_dev_sum += (acc.sqrt() - 1.0).abs();
                }
            });
        });

        let band_stats = band.stats();
        let flat_mean_dev = flat_dev_sum / flat_interior.max(1) as f64;
        assert!(flat_interior > 0);
        assert!(
            (flat_mean_dev - band_stats.mean_eikonal_dev).abs() < 1.0e-12,
            "NarrowBand eikonal stencil parity failed: flat={flat_mean_dev} vs vdb={}",
            band_stats.mean_eikonal_dev
        );
    });
}

#[test]
fn g1_stencil_7pt_throughput_1000_tiles_flat_beats_vdb() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        // Build 1,000 sparse active 8³ tiles (10x10x10 = 1,000 tiles = 512,000 voxels)
        // cleanly via canonical FlatVdbTile blocks, then decompile to VdbGrid so
        // setup itself finishes in milliseconds even in debug mode.
        let mut tiles = Vec::with_capacity(1_000);
        for tz in 0..10 {
            for ty in 0..10 {
                for tx in 0..10 {
                    let origin = [tx * 8, ty * 8, tz * 8];
                    let mut values = [0.0f64; FLAT_VDB_TILE_VOLUME];
                    for lz in 0..8 {
                        let z = f64::from(origin[2] + lz as i32);
                        for ly in 0..8 {
                            let y = f64::from(origin[1] + ly as i32);
                            for lx in 0..8 {
                                let x = f64::from(origin[0] + lx as i32);
                                values[local_voxel_index([
                                    origin[0] + lx as i32,
                                    origin[1] + ly as i32,
                                    origin[2] + lz as i32,
                                ])] = x * x + y * y + z * z;
                            }
                        }
                    }
                    tiles.push(FlatVdbTile {
                        origin,
                        mask: [u64::MAX; 8],
                        values,
                    });
                }
            }
        }
        assert_eq!(tiles.len(), 1_000);

        let mut budget = VdbBudgetTracker::unlimited();
        let flat = FlatVdbGrid::compile_from_tiles(0.0, &tiles, &mut budget, cx)
            .expect("compile 1000 tiles");
        assert_eq!(flat.tile_count(), 1_000);
        assert_eq!(flat.active_count(), 512_000);

        let vdb = flat.decompile_to_vdb();
        assert_eq!(vdb.memory_stats().leaves, 1_000);
        assert_eq!(vdb.active_count(), 512_000);

        // Timed 7-point Laplacian pass over all 512,000 voxels on FlatVdbGrid.
        let t_flat = Instant::now();
        let mut flat_sum = 0.0f64;
        let mut flat_count = 0u64;
        flat.stencil_6_for_each_tile(|view| {
            // All 1,000 tiles have full active masks; still exercise full mask + neighbor checks.
            for lz in 0..8 {
                let z_off = lz << 6;
                for ly in 0..8 {
                    let zy_off = z_off | (ly << 3);
                    for lx in 0..8 {
                        let v0 = view.values[zy_off | lx];
                        if let Some(n) = view.neighbors_6_if_all_active(lx, ly, lz) {
                            let lap = ((((n[0] + n[1]) + n[2]) + n[3]) + n[4]) + n[5] - 6.0 * v0;
                            flat_sum += lap;
                            flat_count += 1;
                        }
                    }
                }
            }
        });
        let flat_elapsed = t_flat.elapsed();

        // Timed 7-point Laplacian pass over the exact same 512,000 voxels on VdbGrid.
        let t_vdb = Instant::now();
        let mut vdb_sum = 0.0f64;
        let mut vdb_count = 0u64;
        for (c, v0) in vdb.iter_active() {
            let n0 = [c[0] - 1, c[1], c[2]];
            let n1 = [c[0] + 1, c[1], c[2]];
            let n2 = [c[0], c[1] - 1, c[2]];
            let n3 = [c[0], c[1] + 1, c[2]];
            let n4 = [c[0], c[1], c[2] - 1];
            let n5 = [c[0], c[1], c[2] + 1];
            if vdb.is_active(n0)
                && vdb.is_active(n1)
                && vdb.is_active(n2)
                && vdb.is_active(n3)
                && vdb.is_active(n4)
                && vdb.is_active(n5)
            {
                let lap = ((((vdb.get(n0) + vdb.get(n1)) + vdb.get(n2)) + vdb.get(n3))
                    + vdb.get(n4))
                    + vdb.get(n5)
                    - 6.0 * v0;
                vdb_sum += lap;
                vdb_count += 1;
            }
        }
        let vdb_elapsed = t_vdb.elapsed();

        // Expected interior count: (80 - 2)^3 = 78^3 = 474,552, each with lap = 6.0.
        assert_eq!(flat_count, 78 * 78 * 78);
        assert_eq!(vdb_count, flat_count);
        let expected_sum = 6.0 * (flat_count as f64);
        assert!((flat_sum - expected_sum).abs() < 1.0e-6);
        assert!((vdb_sum - expected_sum).abs() < 1.0e-6);
        assert!(
            flat_elapsed < vdb_elapsed,
            "FlatVdbGrid ({flat_elapsed:?}) should run measurably faster than VdbGrid ({vdb_elapsed:?}) on 1,000-tile 7-point Laplacian"
        );
    });
}

// ---------------------------------------------------------------------------
// G3: Metamorphic translation invariance by 8 * k voxels
// ---------------------------------------------------------------------------

#[test]
fn g3_metamorphic_tile_shift_invariance_vdb_and_splat() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let shift_tiles = [-17i32, 23i32, -5i32];
        let shift_vox = [shift_tiles[0] * 8, shift_tiles[1] * 8, shift_tiles[2] * 8];

        // 1) VdbGrid -> FlatVdbGrid translation invariance.
        let mut rng = Rng64(0x63_0001_CAFE);
        let mut vdb_a = VdbGrid::new(-1.0f64);
        let mut vdb_b = VdbGrid::new(-1.0f64);
        for _ in 0..800 {
            let c = [
                rng.range_i32(-40, 40),
                rng.range_i32(-40, 40),
                rng.range_i32(-40, 40),
            ];
            let v = rng.range_f64(-50.0, 50.0);
            vdb_a.set(c, v);
            vdb_b.set([c[0] + shift_vox[0], c[1] + shift_vox[1], c[2] + shift_vox[2]], v);
        }

        let mut b_a = VdbBudgetTracker::unlimited();
        let mut b_b = VdbBudgetTracker::unlimited();
        let flat_a = FlatVdbGrid::compile_from(&vdb_a, &mut b_a, cx).expect("flat_a");
        let flat_b = FlatVdbGrid::compile_from(&vdb_b, &mut b_b, cx).expect("flat_b");

        assert_eq!(flat_a.tile_count(), flat_b.tile_count());
        let shifted_keys: Vec<[i32; 3]> = flat_a
            .keys()
            .iter()
            .map(|&k| [k[0] + shift_vox[0], k[1] + shift_vox[1], k[2] + shift_vox[2]])
            .collect();
        assert_eq!(flat_b.keys(), shifted_keys.as_slice());
        assert_eq!(flat_a.masks(), flat_b.masks());
        assert_eq!(flat_a.neighbors(), flat_b.neighbors());
        let a_bits: Vec<u64> = flat_a.values().iter().map(|v| v.to_bits()).collect();
        let b_bits: Vec<u64> = flat_b.values().iter().map(|v| v.to_bits()).collect();
        assert_eq!(a_bits, b_bits);

        // 2) splat_quartic_conserving translation invariance (exact dyadic spacing h = 0.25).
        let h = 0.25f64;
        let shift_world = [
            f64::from(shift_vox[0]) * h,
            f64::from(shift_vox[1]) * h,
            f64::from(shift_vox[2]) * h,
        ];
        // Use exact dyadic particle fractions (multiples of 1/16 voxel) so adding an integer
        // tile shift produces identical fractional offsets `t` with zero rounding drift.
        let mut p_a = Vec::with_capacity(200);
        let mut p_b = Vec::with_capacity(200);
        for _ in 0..200 {
            let vx = f64::from(rng.range_i32(-320, 320)) / 16.0;
            let vy = f64::from(rng.range_i32(-320, 320)) / 16.0;
            let vz = f64::from(rng.range_i32(-320, 320)) / 16.0;
            let mass = rng.range_f64(0.5, 5.0);
            p_a.push(SplatParticle {
                position: [vx * h, vy * h, vz * h],
                mass,
            });
            p_b.push(SplatParticle {
                position: [
                    vx * h + shift_world[0],
                    vy * h + shift_world[1],
                    vz * h + shift_world[2],
                ],
                mass,
            });
        }

        let mut bs_a = VdbBudgetTracker::unlimited();
        let mut bs_b = VdbBudgetTracker::unlimited();
        let (sa, ra) = splat_quartic_conserving(&p_a, h, &mut bs_a, cx).expect("splat a");
        let (sb, rb) = splat_quartic_conserving(&p_b, h, &mut bs_b, cx).expect("splat b");

        assert_eq!(ra.tile_lookups, rb.tile_lookups);
        let shifted_skeys: Vec<[i32; 3]> = sa
            .keys()
            .iter()
            .map(|&k| [k[0] + shift_vox[0], k[1] + shift_vox[1], k[2] + shift_vox[2]])
            .collect();
        assert_eq!(sb.keys(), shifted_skeys.as_slice());
        assert_eq!(sa.masks(), sb.masks());
        assert_eq!(sa.neighbors(), sb.neighbors());
        let sa_bits: Vec<u64> = sa.values().iter().map(|v| v.to_bits()).collect();
        let sb_bits: Vec<u64> = sb.values().iter().map(|v| v.to_bits()).collect();
        assert_eq!(sa_bits, sb_bits);
    });
}

// ---------------------------------------------------------------------------
// G4: Budget accounting & refusal, extreme coordinate refusal, Cx cancellation
// ---------------------------------------------------------------------------

#[test]
fn g4_budget_tracker_matches_vdb_stats_and_refuses_before_exceeding() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        // Cross-check VdbBudgetTracker against VdbStats::resident_bytes across f32, f64, u8.
        let mut g_f32: VdbGrid<f32> = VdbGrid::new(0.0);
        let mut g_f64: VdbGrid<f64> = VdbGrid::new(0.0);
        let mut g_u8: VdbGrid<u8> = VdbGrid::new(0);

        // Spread across 4 distinct 256^3 internal nodes and 7 distinct 8^3 leaves.
        let coords = [
            [0, 0, 0],
            [8, 0, 0],
            [16, 8, 0],
            [-1, -1, -1],
            [-256, 0, 0],
            [-257, 0, 0],
            [512, -512, 256],
        ];
        for (i, &c) in coords.iter().enumerate() {
            g_f32.set(c, i as f32);
            g_f64.set(c, i as f64);
            g_u8.set(c, i as u8);
        }

        let s32 = g_f32.memory_stats();
        let s64 = g_f64.memory_stats();
        let s8 = g_u8.memory_stats();
        assert_eq!(s32.leaves, 7);
        assert!(s32.internals >= 4);
        assert_eq!(
            VdbBudgetTracker::vdb_resident_bytes::<f32>(s32.internals, s32.leaves),
            Ok(s32.resident_bytes)
        );
        assert_eq!(
            VdbBudgetTracker::vdb_resident_bytes::<f64>(s64.internals, s64.leaves),
            Ok(s64.resident_bytes)
        );
        assert_eq!(
            VdbBudgetTracker::vdb_resident_bytes::<u8>(s8.internals, s8.leaves),
            Ok(s8.resident_bytes)
        );

        // Refusal 1 byte below exact VdbGrid requirement leaves tracker untouched.
        let mut tight_vdb = VdbBudgetTracker::new(s64.resident_bytes - 1);
        assert!(matches!(
            tight_vdb.account_vdb_grid(&g_f64),
            Err(VdbBudgetError::LimitExceeded {
                kind: "vdb_topology",
                used_bytes: 0,
                ..
            })
        ));
        assert_eq!(tight_vdb.used_bytes(), 0);
        assert_eq!(tight_vdb.vdb_internals(), 0);
        assert_eq!(tight_vdb.vdb_leaves(), 0);

        // Exact cap succeeds.
        let mut exact_vdb = VdbBudgetTracker::new(s64.resident_bytes);
        let acc_stats = exact_vdb
            .account_vdb_grid(&g_f64)
            .expect("exact VDB cap succeeds");
        assert_eq!(acc_stats, s64);
        assert_eq!(exact_vdb.used_bytes(), s64.resident_bytes);
        assert_eq!(exact_vdb.remaining_bytes(), 0);

        // Refusal 1 byte below exact FlatVdbGrid requirement on compile_from.
        let flat_need = VdbBudgetTracker::flat_grid_bytes::<f64>(7).expect("7 tiles bytes");
        let mut tight_flat = VdbBudgetTracker::new(flat_need - 1);
        assert!(matches!(
            FlatVdbGrid::compile_from(&g_f64, &mut tight_flat, cx),
            Err(FlatVdbError::Budget(VdbBudgetError::LimitExceeded {
                kind: "flat_vdb",
                used_bytes: 0,
                requested_bytes,
                ..
            })) if requested_bytes == flat_need
        ));
        assert_eq!(tight_flat.used_bytes(), 0);

        // Exact flat cap succeeds.
        let mut exact_flat = VdbBudgetTracker::new(flat_need);
        let flat = FlatVdbGrid::compile_from(&g_f64, &mut exact_flat, cx)
            .expect("exact flat cap succeeds");
        assert_eq!(flat.resident_bytes(), flat_need);
        assert_eq!(exact_flat.used_bytes(), flat_need);

        // Tight cap refuses decompile_to_vdb_budgeted before allocating.
        let mut tight_decomp = VdbBudgetTracker::new(s64.resident_bytes - 1);
        assert!(matches!(
            flat.decompile_to_vdb_budgeted(&mut tight_decomp, cx),
            Err(FlatVdbError::Budget(VdbBudgetError::LimitExceeded { .. }))
        ));
        assert_eq!(tight_decomp.used_bytes(), 0);

        // Tight cap refuses splat_quartic_conserving and rolls back accumulator reservation.
        let p = [SplatParticle {
            position: [0.0, 0.0, 0.0],
            mass: 1.0,
        }];
        let mut tight_splat = VdbBudgetTracker::new(1024);
        assert!(matches!(
            splat_quartic_conserving(&p, 1.0, &mut tight_splat, cx),
            Err(FlatVdbError::Budget(VdbBudgetError::LimitExceeded { .. }))
        ));
        assert_eq!(tight_splat.used_bytes(), 0);
        assert_eq!(tight_splat.vdb_internals(), 0);
        assert_eq!(tight_splat.vdb_leaves(), 0);

        // Tile count overflow refusal.
        assert_eq!(flat_lookup_slots(MAX_FLAT_VDB_TILES + 1), None);
        assert_eq!(
            VdbBudgetTracker::flat_grid_bytes::<f64>(MAX_FLAT_VDB_TILES + 1),
            Err(VdbBudgetError::CountOverflow {
                tiles: MAX_FLAT_VDB_TILES + 1,
                max_tiles: MAX_FLAT_VDB_TILES
            })
        );
    });
}

#[test]
fn g4_splat_refuses_invalid_spacing_and_extreme_or_nonfinite_coords() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let mut budget = VdbBudgetTracker::unlimited();
        let ok_p = [SplatParticle {
            position: [1.0, 2.0, 3.0],
            mass: 1.0,
        }];

        // Invalid spacings.
        for bad_h in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e-200] {
            assert!(
                matches!(
                    splat_quartic_conserving(&ok_p, bad_h, &mut budget, cx),
                    Err(FlatVdbError::InvalidSpacing { .. })
                ),
                "expected InvalidSpacing for h={bad_h}"
            );
        }

        // Extreme coordinates |p/h| >= 1e9 and non-finite positions/masses.
        let h = 0.5;
        let bad_particles = [
            SplatParticle {
                position: [MAX_SPLAT_GRID_COORD * h, 0.0, 0.0],
                mass: 1.0,
            },
            SplatParticle {
                position: [0.0, -MAX_SPLAT_GRID_COORD * h, 0.0],
                mass: 1.0,
            },
            SplatParticle {
                position: [0.0, 0.0, 1.0e12 * h],
                mass: 1.0,
            },
            SplatParticle {
                position: [f64::NAN, 0.0, 0.0],
                mass: 1.0,
            },
            SplatParticle {
                position: [0.0, f64::INFINITY, 0.0],
                mass: 1.0,
            },
            SplatParticle {
                position: [0.0, 0.0, 0.0],
                mass: f64::NAN,
            },
            SplatParticle {
                position: [0.0, 0.0, 0.0],
                mass: f64::INFINITY,
            },
        ];
        for p in bad_particles {
            assert!(
                matches!(
                    splat_quartic_conserving(&[p], h, &mut budget, cx),
                    Err(FlatVdbError::InvalidSplatParticle {
                        particle_index: 0,
                        ..
                    })
                ),
                "expected InvalidSplatParticle for {p:?}"
            );
        }
        assert_eq!(budget.used_bytes(), 0);
    });
}

#[test]
fn g4_precancelled_cx_aborts_cleanly_without_leaking_budget() {
    let gate = CancelGate::new();
    let mut vdb = VdbGrid::new(0.0f64);
    for i in 0..20 {
        vdb.set([i * 8, 0, 0], f64::from(i));
    }
    let mut ok_budget = VdbBudgetTracker::unlimited();
    let flat_live = with_cx(&gate, |cx| {
        FlatVdbGrid::compile_from(&vdb, &mut ok_budget, cx).expect("live compile")
    });

    gate.request();
    with_cx(&gate, |cx| {
        let mut budget = VdbBudgetTracker::unlimited();
        assert_eq!(budget.poll_cx(cx), Err(VdbBudgetError::Cancelled));

        assert_eq!(
            FlatVdbGrid::compile_from(&vdb, &mut budget, cx),
            Err(FlatVdbError::Cancelled)
        );
        assert_eq!(budget.used_bytes(), 0);

        let tile = FlatVdbTile {
            origin: [0, 0, 0],
            mask: [1u64; 8],
            values: [1.0f64; FLAT_VDB_TILE_VOLUME],
        };
        assert_eq!(
            FlatVdbGrid::compile_from_tiles(0.0, &[tile], &mut budget, cx),
            Err(FlatVdbError::Cancelled)
        );
        assert_eq!(budget.used_bytes(), 0);

        // VdbGrid has neither PartialEq nor Debug: match the exact error variant.
        assert!(
            matches!(
                flat_live.decompile_to_vdb_budgeted(&mut budget, cx),
                Err(FlatVdbError::Cancelled)
            ),
            "decompile under a requested cancel must return Err(Cancelled)"
        );
        assert_eq!(budget.used_bytes(), 0);

        let p = [SplatParticle {
            position: [1.0, 2.0, 3.0],
            mass: 2.0,
        }];
        assert_eq!(
            splat_quartic_conserving(&p, 0.5, &mut budget, cx),
            Err(FlatVdbError::Cancelled)
        );
        assert_eq!(budget.used_bytes(), 0);

        let mut flat_copy = flat_live.clone();
        assert_eq!(
            splat_quartic_into_existing(&mut flat_copy, &p, 0.5, cx),
            Err(FlatVdbError::Cancelled)
        );
    });
}

// ---------------------------------------------------------------------------
// G5: Bitwise determinism across repeated builds and splat runs
// ---------------------------------------------------------------------------

#[test]
fn g5_bitwise_determinism_compile_and_splat() {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let mut rng = Rng64(0x65_DE7E_1234);
        let mut entries: Vec<([i32; 3], f64)> = Vec::with_capacity(1_000);
        for _ in 0..1_000 {
            entries.push((
                [
                    rng.range_i32(-200, 200),
                    rng.range_i32(-200, 200),
                    rng.range_i32(-200, 200),
                ],
                rng.range_f64(-100.0, 100.0),
            ));
        }

        // Deduplicate by coordinate so forward and reverse insertion represent the same field.
        let unique: BTreeMap<[i32; 3], f64> = entries.into_iter().collect();
        let mut vdb_fwd = VdbGrid::new(-2.0f64);
        for (&c, &v) in &unique {
            vdb_fwd.set(c, v);
        }
        let mut vdb_rev = VdbGrid::new(-2.0f64);
        for (&c, &v) in unique.iter().rev() {
            vdb_rev.set(c, v);
        }

        let mut b1 = VdbBudgetTracker::unlimited();
        let mut b2 = VdbBudgetTracker::unlimited();
        let f1 = FlatVdbGrid::compile_from(&vdb_fwd, &mut b1, cx).expect("f1");
        let f2 = FlatVdbGrid::compile_from(&vdb_rev, &mut b2, cx).expect("f2");

        assert_eq!(f1.keys(), f2.keys());
        assert_eq!(f1.masks(), f2.masks());
        assert_eq!(f1.neighbors(), f2.neighbors());
        assert_eq!(f1.lookup_table(), f2.lookup_table());
        let bits1: Vec<u64> = f1.values().iter().map(|v| v.to_bits()).collect();
        let bits2: Vec<u64> = f2.values().iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits1, bits2);

        // Repeated splat runs produce bitwise identical flat grids & reports.
        let particles: Vec<SplatParticle> = (0..500)
            .map(|_| SplatParticle {
                position: [
                    rng.range_f64(-50.0, 50.0),
                    rng.range_f64(-50.0, 50.0),
                    rng.range_f64(-50.0, 50.0),
                ],
                mass: rng.range_f64(0.25, 4.0),
            })
            .collect();
        let mut bs1 = VdbBudgetTracker::unlimited();
        let mut bs2 = VdbBudgetTracker::unlimited();
        let (s1, r1) = splat_quartic_conserving(&particles, 0.5, &mut bs1, cx).expect("s1");
        let (s2, r2) = splat_quartic_conserving(&particles, 0.5, &mut bs2, cx).expect("s2");

        assert_eq!(r1, r2);
        assert_eq!(s1.keys(), s2.keys());
        assert_eq!(s1.masks(), s2.masks());
        assert_eq!(s1.neighbors(), s2.neighbors());
        assert_eq!(s1.lookup_table(), s2.lookup_table());
        let sb1: Vec<u64> = s1.values().iter().map(|v| v.to_bits()).collect();
        let sb2: Vec<u64> = s2.values().iter().map(|v| v.to_bits()).collect();
        assert_eq!(sb1, sb2);
        assert_eq!(tile_origin_of([-1, -8, -9]), [-8, -8, -16]);
    });
}
