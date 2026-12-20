//! Bit-neutral D3Q19 SIMD capsule battery (bead frankensim-4be2):
//! verifies NEON (aarch64) and AVX2+FMA (x86_64) general-force masked BGK,
//! TRT, central-moment, split-bulk central-moment, and Geier (2015)
//! reduced-cumulant tile kernels through `BoundaryGrid3` (serial + pooled)
//! and `SparseGrid3` (serial + pooled) against an independent scalar
//! `collide_cell3` oracle to exact `f64::to_bits()` equality.

use fs_exec::{CancelGate, TilePool};
use fs_lbm::d3q19::sparse::SparseGrid3;
use fs_lbm::d3q19::{
    BoundaryStepError3, CollisionModel3, D3q19BgkSimdTier, D3q19GeneralBgkSimdTier,
    D3q19MomentSimdTier, D3q19StreamSimdTier, D3q19TrtSimdTier, E3, Q3, collide_cell3,
    d3q19_bgk_simd_tier, d3q19_general_bgk_simd_tier, d3q19_moment_simd_tier,
    d3q19_stream_simd_tier, d3q19_trt_simd_tier,
};
use fs_lbm::{BoundaryGrid3, BoundarySpec3, FaceBoundary3};

fn all_five_models() -> [CollisionModel3; 5] {
    [
        CollisionModel3::Bgk { tau: 0.72 },
        CollisionModel3::Trt {
            tau: 0.72,
            magic: 0.25,
        },
        CollisionModel3::CentralMoment {
            second_order_rate: 1.42,
            higher_order_rate: 1.12,
        },
        CollisionModel3::CentralMomentBulk {
            shear_rate: 1.48,
            bulk_rate: 0.91,
            higher_order_rate: 1.15,
        },
        CollisionModel3::ReducedCumulant {
            second_order_rate: 1.62,
            third_order_rate: 1.24,
            fourth_order_rate: 0.95,
        },
    ]
}

fn periodic_box_spec() -> BoundarySpec3 {
    BoundarySpec3::periodic()
}

fn periodic_scalar_step(
    state: &mut Vec<[f64; Q3]>,
    nx: usize,
    ny: usize,
    nz: usize,
    model: CollisionModel3,
    force_at: impl Fn(usize, usize, usize) -> [f64; 3],
) {
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut post = vec![[0.0; Q3]; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let id = idx(x, y, z);
                post[id] = collide_cell3(state[id], model, force_at(x, y, z))
                    .expect("scalar reference collision must succeed");
            }
        }
    }
    let mut next = vec![[0.0; Q3]; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let dst = idx(x, y, z);
                for q in 0..Q3 {
                    let sx = ((x as isize - E3[q].0 as isize).rem_euclid(nx as isize)) as usize;
                    let sy = ((y as isize - E3[q].1 as isize).rem_euclid(ny as isize)) as usize;
                    let sz = ((z as isize - E3[q].2 as isize).rem_euclid(nz as isize)) as usize;
                    next[dst][q] = post[idx(sx, sy, sz)][q];
                }
            }
        }
    }
    *state = next;
}

#[test]
fn g0_all_d3q19_simd_tiers_match_host_isa() {
    let names = [
        d3q19_bgk_simd_tier().name(),
        d3q19_stream_simd_tier().name(),
        d3q19_general_bgk_simd_tier().name(),
        d3q19_trt_simd_tier().name(),
        d3q19_moment_simd_tier().name(),
    ];
    for name in names {
        assert!(
            matches!(name, "scalar" | "neon" | "avx2"),
            "unexpected SIMD tier name {name}"
        );
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        assert_eq!(d3q19_bgk_simd_tier(), D3q19BgkSimdTier::Neon);
        assert_eq!(d3q19_stream_simd_tier(), D3q19StreamSimdTier::Neon);
        assert_eq!(d3q19_general_bgk_simd_tier(), D3q19GeneralBgkSimdTier::Neon);
        assert_eq!(d3q19_trt_simd_tier(), D3q19TrtSimdTier::Neon);
        assert_eq!(d3q19_moment_simd_tier(), D3q19MomentSimdTier::Neon);
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        let expected_avx2 =
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
        if expected_avx2 {
            assert_eq!(d3q19_bgk_simd_tier(), D3q19BgkSimdTier::Avx2);
            assert_eq!(d3q19_general_bgk_simd_tier(), D3q19GeneralBgkSimdTier::Avx2);
            assert_eq!(d3q19_trt_simd_tier(), D3q19TrtSimdTier::Avx2);
            assert_eq!(d3q19_moment_simd_tier(), D3q19MomentSimdTier::Avx2);
        } else {
            assert_eq!(d3q19_general_bgk_simd_tier(), D3q19GeneralBgkSimdTier::Scalar);
            assert_eq!(d3q19_trt_simd_tier(), D3q19TrtSimdTier::Scalar);
            assert_eq!(d3q19_moment_simd_tier(), D3q19MomentSimdTier::Scalar);
        }
    }
    #[cfg(miri)]
    {
        assert_eq!(d3q19_general_bgk_simd_tier(), D3q19GeneralBgkSimdTier::Scalar);
        assert_eq!(d3q19_trt_simd_tier(), D3q19TrtSimdTier::Scalar);
        assert_eq!(d3q19_moment_simd_tier(), D3q19MomentSimdTier::Scalar);
    }
}

#[test]
fn g1_boundary_grid3_periodic_all_five_models_match_scalar_oracle_bitwise() {
    let (nx, ny, nz) = (8, 8, 8);
    let uniform_force = [2.5e-5, -1.5e-5, 3.0e-5];
    let local_force = |[x, y, z]: [usize; 3]| -> [f64; 3] {
        // Mix strictly-zero total force cells with nonzero 3-axis force cells
        // inside the same 4-lane SIMD chunks.
        if (x + y + z) % 5 == 0 {
            [-uniform_force[0], -uniform_force[1], -uniform_force[2]]
        } else {
            [
                1.0e-5 * (x as f64 - 3.5),
                -0.8e-5 * (y as f64 - 3.5),
                1.2e-5 * (z as f64 - 3.5),
            ]
        }
    };
    let total_force = |x: usize, y: usize, z: usize| {
        let local = local_force([x, y, z]);
        [
            uniform_force[0] + local[0],
            uniform_force[1] + local[1],
            uniform_force[2] + local[2],
        ]
    };

    let pool = TilePool::for_host(4, 0x4BE2);
    let gate = CancelGate::new();

    for (model_idx, model) in all_five_models().into_iter().enumerate() {
        let mut grid_serial = BoundaryGrid3::with_collision_model(
            nx,
            ny,
            nz,
            model,
            uniform_force,
            periodic_box_spec(),
        );
        grid_serial.set_force_field(local_force);
        grid_serial.perturb(0x4BE2_7000 + model_idx as u64, 5.0e-3);

        let mut grid_pooled = BoundaryGrid3::with_collision_model(
            nx,
            ny,
            nz,
            model,
            uniform_force,
            periodic_box_spec(),
        );
        grid_pooled.set_force_field(local_force);

        let mut oracle = vec![[0.0; Q3]; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let pop = grid_serial.populations(x, y, z);
                    grid_pooled.set_populations(x, y, z, &pop);
                    oracle[(z * ny + y) * nx + x] = pop;
                }
            }
        }

        for step in 0..5 {
            grid_serial.step();
            grid_pooled
                .step_pooled(&pool, &gate)
                .expect("pooled step must succeed");
            periodic_scalar_step(&mut oracle, nx, ny, nz, model, total_force);

            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let expected = oracle[(z * ny + y) * nx + x];
                        let serial_pop = grid_serial.populations(x, y, z);
                        let pooled_pop = grid_pooled.populations(x, y, z);
                        for q in 0..Q3 {
                            assert_eq!(
                                serial_pop[q].to_bits(),
                                expected[q].to_bits(),
                                "serial SIMD divergence model={model:?} step={step} cell=({x},{y},{z}) q={q}"
                            );
                            assert_eq!(
                                pooled_pop[q].to_bits(),
                                expected[q].to_bits(),
                                "pooled SIMD divergence model={model:?} step={step} cell=({x},{y},{z}) q={q}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn g2_obstructed_electronics_channel_serial_vs_pooled_bitwise_all_five_models() {
    let (nx, ny, nz) = (8, 8, 8);
    let wall = FaceBoundary3::stationary_wall();
    let spec = BoundarySpec3::new([
        FaceBoundary3::Velocity {
            velocity: [0.02, 0.0, 0.0],
        },
        FaceBoundary3::Pressure { density: 1.0 },
        wall,
        wall,
        wall,
        wall,
    ]);

    let uniform_force = [0.0, -1.0e-5, 0.5e-5];
    let buoyancy = |[x, y, z]: [usize; 3]| -> [f64; 3] {
        [
            0.0,
            2.0e-5 * ((x as f64) / (nx as f64) - 0.5),
            -1.0e-5 * ((z as f64 + y as f64) / (ny as f64 + nz as f64)),
        ]
    };
    let fin_sdf = |[x, y, z]: [f64; 3]| -> f64 {
        // Interior heatsink fin occupying [2.5, 5.5] x [1.5, 4.5] x [2.5, 5.5],
        // creating mixed solid/fluid chunks and solid-wall bounce-back links.
        let dx = (x - 4.0).abs() - 1.5;
        let dy = (y - 3.0).abs() - 1.5;
        let dz = (z - 4.0).abs() - 1.5;
        dx.max(dy).max(dz)
    };

    let pool = TilePool::for_host(4, 0x4BE3);
    let gate = CancelGate::new();

    for (model_idx, model) in all_five_models().into_iter().enumerate() {
        let mut serial =
            BoundaryGrid3::with_collision_model(nx, ny, nz, model, uniform_force, spec);
        serial.voxelize_sdf(fin_sdf);
        serial.set_force_field(buoyancy);
        serial.perturb(0x4BE2_8000 + model_idx as u64, 2.0e-3);

        let mut pooled =
            BoundaryGrid3::with_collision_model(nx, ny, nz, model, uniform_force, spec);
        pooled.voxelize_sdf(fin_sdf);
        pooled.set_force_field(buoyancy);
        pooled.perturb(0x4BE2_8000 + model_idx as u64, 2.0e-3);

        let mut solid_count = 0usize;
        let mut fluid_count = 0usize;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if serial.is_solid(x, y, z) {
                        solid_count += 1;
                    } else {
                        fluid_count += 1;
                    }
                }
            }
        }
        assert!(solid_count > 0 && fluid_count > 0);

        for _ in 0..8 {
            serial.step();
            pooled
                .step_pooled(&pool, &gate)
                .expect("pooled obstructed step must succeed");
        }

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if serial.is_solid(x, y, z) {
                        continue;
                    }
                    let ps = serial.populations(x, y, z);
                    let pp = pooled.populations(x, y, z);
                    for q in 0..Q3 {
                        assert_eq!(
                            ps[q].to_bits(),
                            pp[q].to_bits(),
                            "obstructed channel serial/pooled divergence model={model:?} cell=({x},{y},{z}) q={q}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn g2_sparse_grid3_simd_serial_vs_pooled_bitwise_and_mass_conserved() {
    let force = [2.0e-5, -1.5e-5, 2.5e-5];
    let active = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)];
    let pool = TilePool::for_host(4, 0x4BE4);
    let gate = CancelGate::new();

    let mut serial = SparseGrid3::new(8, 8, 8, 0.78, force).expect("sparse serial must build");
    serial.activate_tiles(&active).unwrap();
    serial.perturb(0x4BE2_9001, 4.0e-3);

    let mut pooled = SparseGrid3::new(8, 8, 8, 0.78, force).expect("sparse pooled must build");
    pooled.activate_tiles(&active).unwrap();
    pooled.perturb(0x4BE2_9001, 4.0e-3);

    let initial_mass = serial.total_mass();
    for _ in 0..8 {
        serial.step_serial().expect("sparse serial step must succeed");
        pooled
            .step_pooled(&pool, &gate)
            .expect("sparse pooled step must succeed");
    }

    assert_eq!(serial.state_bits(), pooled.state_bits());
    let final_mass = serial.total_mass();
    assert!(
        (final_mass - initial_mass).abs() < 1.0e-11,
        "sparse closed-wall mass drifted: init={initial_mass} final={final_mass}"
    );
}

#[test]
fn g2_unforced_bgk_fast_path_matches_scalar_oracle_including_negative_zero() {
    let (nx, ny, nz) = (8, 8, 8);
    let model = CollisionModel3::Bgk { tau: 0.72 };
    let pool = TilePool::for_host(4, 0x4BE9);
    let gate = CancelGate::new();

    for zero_force in [[0.0, 0.0, 0.0], [-0.0, 0.0, -0.0], [-0.0, -0.0, -0.0]] {
        let mut grid_serial =
            BoundaryGrid3::with_collision_model(nx, ny, nz, model, zero_force, periodic_box_spec());
        grid_serial.perturb(0x4BE2_A001, 5.0e-3);

        let mut grid_pooled =
            BoundaryGrid3::with_collision_model(nx, ny, nz, model, zero_force, periodic_box_spec());
        let mut oracle = vec![[0.0; Q3]; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let pop = grid_serial.populations(x, y, z);
                    grid_pooled.set_populations(x, y, z, &pop);
                    oracle[(z * ny + y) * nx + x] = pop;
                }
            }
        }

        for step in 0..5 {
            grid_serial.step();
            grid_pooled
                .step_pooled(&pool, &gate)
                .expect("unforced pooled step must succeed");
            periodic_scalar_step(&mut oracle, nx, ny, nz, model, |_, _, _| zero_force);

            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let expected = oracle[(z * ny + y) * nx + x];
                        let serial_pop = grid_serial.populations(x, y, z);
                        let pooled_pop = grid_pooled.populations(x, y, z);
                        for q in 0..Q3 {
                            assert_eq!(
                                serial_pop[q].to_bits(),
                                expected[q].to_bits(),
                                "unforced serial BGK divergence force={zero_force:?} step={step} cell=({x},{y},{z}) q={q}"
                            );
                            assert_eq!(
                                pooled_pop[q].to_bits(),
                                expected[q].to_bits(),
                                "unforced pooled BGK divergence force={zero_force:?} step={step} cell=({x},{y},{z}) q={q}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn g2_unforced_bgk_refuses_nonfinite_output_in_canonical_lane_order() {
    let mut grid = BoundaryGrid3::with_collision_model(
        4,
        4,
        4,
        CollisionModel3::Bgk { tau: 0.8 },
        [0.0; 3],
        periodic_box_spec(),
    );
    // Finite populations summing to rho = 1.0 > 0 with finite ux = 2e200,
    // so prepare_masked_tile admits the tile while usq = ux^2 overflows inside
    // the unforced SIMD kernel. Poison two cells to confirm canonical first-cell
    // error ordering through the inline non-finite fallback path.
    let mut overflowing = [0.0; Q3];
    overflowing[1] = 1.0e200;
    overflowing[2] = -1.0e200;
    overflowing[3] = 1.0;
    grid.set_populations(2, 1, 0, &overflowing);
    grid.set_populations(1, 1, 0, &overflowing);

    let pool = TilePool::for_host(1, 0x4BEA);
    let gate = CancelGate::new();
    let err = grid
        .step_pooled(&pool, &gate)
        .expect_err("overflowing unforced BGK step must refuse");
    assert!(
        matches!(
            err,
            BoundaryStepError3::Collision {
                cell: [1, 1, 0],
                source: fs_lbm::d3q19::CollisionError3::NonFiniteOutput { direction: 0, .. }
            }
        ),
        "expected canonical [1,1,0] NonFiniteOutput at direction 0, got {err:?}"
    );
}

#[test]
fn g2_unforced_bgk_refuses_macroscopic_errors_in_canonical_lane_order() {
    let pool = TilePool::for_host(1, 0x4BEB);
    let gate = CancelGate::new();

    // 1. NonFinitePopulation (including +Inf / -Inf cancellation in rho)
    let mut g_inf = BoundaryGrid3::with_collision_model(
        4,
        4,
        4,
        CollisionModel3::Bgk { tau: 0.8 },
        [0.0; 3],
        periodic_box_spec(),
    );
    let mut inf_cancel = [0.0; Q3];
    inf_cancel[1] = f64::INFINITY;
    inf_cancel[2] = f64::NEG_INFINITY;
    inf_cancel[3] = 1.0;
    g_inf.set_populations(3, 2, 0, &inf_cancel);
    g_inf.set_populations(2, 1, 0, &inf_cancel);
    let err = g_inf
        .step_pooled(&pool, &gate)
        .expect_err("non-finite unforced input must refuse");
    assert!(
        matches!(
            err,
            BoundaryStepError3::Collision {
                cell: [2, 1, 0],
                source: fs_lbm::d3q19::CollisionError3::NonFinitePopulation { direction: 1, .. }
            }
        ),
        "expected canonical [2,1,0] NonFinitePopulation at direction 1, got {err:?}"
    );

    // 2. NonPositiveDensity (rho == 0.0 and rho < 0.0)
    let mut g_zero = BoundaryGrid3::with_collision_model(
        4,
        4,
        4,
        CollisionModel3::Bgk { tau: 0.8 },
        [0.0; 3],
        periodic_box_spec(),
    );
    g_zero.set_populations(3, 0, 1, &[0.0; Q3]);
    g_zero.set_populations(1, 2, 0, &[-0.0; Q3]);
    let err = g_zero
        .step_pooled(&pool, &gate)
        .expect_err("zero-density unforced input must refuse");
    assert!(
        matches!(
            err,
            BoundaryStepError3::Collision {
                cell: [1, 2, 0],
                source: fs_lbm::d3q19::CollisionError3::NonPositiveDensity { .. }
            }
        ),
        "expected canonical [1,2,0] NonPositiveDensity, got {err:?}"
    );

    // 3. NonFiniteVelocity (positive subnormal rho with finite momentum overflowing mx/rho)
    let mut g_vel = BoundaryGrid3::with_collision_model(
        4,
        4,
        4,
        CollisionModel3::Bgk { tau: 0.8 },
        [0.0; 3],
        periodic_box_spec(),
    );
    let mut huge_vel = [0.0; Q3];
    huge_vel[0] = 1.0e-300;
    huge_vel[1] = 1.0e100;
    huge_vel[2] = -1.0e100;
    // Note: 1e100 - 1e100 = 0.0 in rho, while 1e-300 + 1e100 - 1e100 drops 1e-300;
    // put positive residual in q=3 after cancellation so rho = 1e-300 > 0 and mx = 2e100!
    huge_vel[0] = 0.0;
    huge_vel[3] = 1.0e-300;
    g_vel.set_populations(2, 0, 0, &huge_vel);
    let err = g_vel
        .step_pooled(&pool, &gate)
        .expect_err("overflowing velocity must refuse");
    assert!(
        matches!(
            err,
            BoundaryStepError3::Collision {
                cell: [2, 0, 0],
                source: fs_lbm::d3q19::CollisionError3::NonFiniteVelocity { axis: 0, .. }
            }
        ),
        "expected canonical [2,0,0] NonFiniteVelocity at axis 0, got {err:?}"
    );
}

#[test]
fn g4_cancelled_pooled_step_preserves_state_bitwise() {
    let (nx, ny, nz) = (8, 4, 4);
    let model = CollisionModel3::ReducedCumulant {
        second_order_rate: 1.5,
        third_order_rate: 1.2,
        fourth_order_rate: 0.9,
    };
    let mut grid = BoundaryGrid3::with_collision_model(
        nx,
        ny,
        nz,
        model,
        [1.0e-5, 0.0, 0.0],
        periodic_box_spec(),
    );
    grid.perturb(0x4BE2_CAFE, 3.0e-3);
    let before: Vec<[f64; Q3]> = (0..nz)
        .flat_map(|z| (0..ny).flat_map(move |y| (0..nx).map(move |x| (x, y, z))))
        .map(|(x, y, z)| grid.populations(x, y, z))
        .collect();

    let pool = TilePool::for_host(2, 0x4BE5);
    let gate = CancelGate::new();
    gate.request();
    let err = grid
        .step_pooled(&pool, &gate)
        .expect_err("pre-cancelled pooled step must refuse");
    assert_eq!(err, BoundaryStepError3::Cancelled);

    let mut idx = 0;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let after = grid.populations(x, y, z);
                for q in 0..Q3 {
                    assert_eq!(after[q].to_bits(), before[idx][q].to_bits());
                }
                idx += 1;
            }
        }
    }
}

#[test]
fn g5_forced_duct_symmetry_and_mass_conservation_across_bgk_trt_cumulant() {
    let (nx, ny, nz) = (4, 8, 8);
    let wall = FaceBoundary3::stationary_wall();
    let spec = BoundarySpec3::new([
        FaceBoundary3::Periodic,
        FaceBoundary3::Periodic,
        wall,
        wall,
        wall,
        wall,
    ]);

    let models = [
        CollisionModel3::Bgk { tau: 0.8 },
        CollisionModel3::Trt {
            tau: 0.8,
            magic: 0.25,
        },
        CollisionModel3::ReducedCumulant {
            second_order_rate: 1.25,
            third_order_rate: 1.15,
            fourth_order_rate: 0.95,
        },
    ];
    let cell_summed_mass = |grid: &BoundaryGrid3| -> f64 {
        let mut total = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let pops = grid.populations(x, y, z);
                    total += pops.iter().sum::<f64>();
                }
            }
        }
        total
    };
    for model in models {
        let mut grid =
            BoundaryGrid3::with_collision_model(nx, ny, nz, model, [1.0e-5, 0.0, 0.0], spec);
        let initial_cell_mass = cell_summed_mass(&grid);
        let initial_mass = grid.total_mass();
        grid.run(16);
        let final_cell_mass = cell_summed_mass(&grid);
        let final_mass = grid.total_mass();
        // Per-cell density summation isolates true physical mass conservation
        // without the -1.5e-11 uniform-W3 4864-term scalar-fold rounding bias
        // inherent to `BoundaryGrid3::total_mass()` on an unperturbed rest grid.
        assert!(
            (final_cell_mass - initial_cell_mass).abs() < 1.0e-12,
            "duct per-cell mass drift model={model:?}: init={initial_cell_mass} final={final_cell_mass}"
        );
        // `BoundaryGrid3::total_mass()` accumulates 256 * 19 = 4864 populations
        // into ~256 (ULP = 2.84e-14), giving a worst-case relative rounding
        // envelope of 4864 * 0.5 * 2.84e-14 / 256 ~= 2.7e-13 (observed ~6.4e-14).
        assert!(
            (final_mass - initial_mass).abs() / initial_mass < 1.0e-12,
            "duct relative total_mass drift model={model:?}: init={initial_mass} final={final_mass}"
        );
        // Verify positive axial flow and exact cross-section symmetry.
        let center_u = grid.velocity(2, 4, 4)[0];
        assert!(
            center_u > 0.0,
            "forced duct axial velocity must be positive for {model:?}, got {center_u}"
        );
        for y in 0..ny {
            for z in 0..nz {
                let u_a = grid.velocity(1, y, z)[0];
                let u_b = grid.velocity(1, ny - 1 - y, nz - 1 - z)[0];
                assert!(
                    (u_a - u_b).abs() < 1.0e-12,
                    "duct symmetry broken for {model:?} at ({y},{z}): {u_a} vs {u_b}"
                );
            }
        }
    }
}
