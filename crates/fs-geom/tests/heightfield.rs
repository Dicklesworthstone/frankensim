//! Gauntlet G0/G3 integration tests for [`fs_geom::heightfield::HeightFieldChart`]
//! (bead `frankensim-mujoco-robotics-k6d9k.16`).
//!
//! Covers constructor admission & refusals, CCW prism winding & mutual O(1)
//! adjacency, exact subgrid bounds (including grid-line expansion & single-cell
//! footprints), 2-bit `zmin` masks, min/max pyramid exactness vs brute force,
//! piecewise-linear & bilinear sampling oracles, pyramid-pruned raycast vs
//! brute force, internal-edge / vertex-star normal-cone clamping, and `Chart`
//! trait laws (including cancellation).

#![forbid(unsafe_code)]

use asupersync::types::Budget;
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::heightfield::{
    EdgeClampOutcome, FLAT_SEAM_TOLERANCE, HeightFieldChart, HeightFieldError, HeightFieldExtent,
    PrismSurface, SubgridBounds, TriangleFeature, TriangleId, closest_point_on_triangle,
};
use fs_geom::{Aabb, Axis, BettiBounds, Chart, Differentiability, Point3, TraceStepClaim, Vec3};

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0016_C4A7,
                kernel_id: 16,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = norm(a);
    [a[0] / l, a[1] / l, a[2] / l]
}

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit_f64()
    }
}

fn inclined_plane_chart(
    nrow: usize,
    ncol: usize,
    sx: f64,
    sy: f64,
    a: f64,
    b: f64,
    c0: f64,
    base_thickness: f64,
) -> HeightFieldChart {
    let nr = nrow - 1;
    let nc = ncol - 1;
    let dx = (2.0 * sx) / (nc as f64);
    let dy = (2.0 * sy) / (nr as f64);
    let mut elev = Vec::with_capacity(nrow * ncol);
    for r in 0..nrow {
        let y = if r == 0 {
            -sy
        } else if r == nr {
            sy
        } else {
            dy * (r as f64) - sy
        };
        for c in 0..ncol {
            let x = if c == 0 {
                -sx
            } else if c == nc {
                sx
            } else {
                dx * (c as f64) - sx
            };
            elev.push(a * x + b * y + c0);
        }
    }
    HeightFieldChart::from_meters(nrow, ncol, sx, sy, base_thickness, elev).expect("admits plane")
}

// ---------------------------------------------------------------------------
// G0/G3: Validation & Refusals
// ---------------------------------------------------------------------------

#[test]
fn constructor_refuses_malformed_dimensions_extents_and_elevations() {
    let ok_ext = HeightFieldExtent::new(1.0, 1.0, 1.0, 0.5);

    assert_eq!(
        HeightFieldChart::new(1, 2, ok_ext, vec![0.0; 2]),
        Err(HeightFieldError::TooFewRows { nrow: 1 })
    );
    assert_eq!(
        HeightFieldChart::new(0, 4, ok_ext, vec![]),
        Err(HeightFieldError::TooFewRows { nrow: 0 })
    );
    assert_eq!(
        HeightFieldChart::new(2, 1, ok_ext, vec![0.0; 2]),
        Err(HeightFieldError::TooFewCols { ncol: 1 })
    );
    assert_eq!(
        HeightFieldChart::new(usize::MAX, 2, ok_ext, vec![]),
        Err(HeightFieldError::GridSizeOverflow {
            nrow: usize::MAX,
            ncol: 2,
        })
    );
    assert_eq!(
        HeightFieldChart::new(3, 3, ok_ext, vec![0.0; 8]),
        Err(HeightFieldError::ElevationCountMismatch {
            expected: 9,
            actual: 8,
        })
    );

    // Invalid extents: zero, negative, NaN, infinite, span overflow.
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            HeightFieldChart::new(
                2,
                2,
                HeightFieldExtent::new(bad, 1.0, 1.0, 0.5),
                vec![0.0; 4]
            ),
            Err(HeightFieldError::InvalidExtent {
                field: "size_x_m",
                ..
            })
        ));
        assert!(matches!(
            HeightFieldChart::new(
                2,
                2,
                HeightFieldExtent::new(1.0, bad, 1.0, 0.5),
                vec![0.0; 4]
            ),
            Err(HeightFieldError::InvalidExtent {
                field: "size_y_m",
                ..
            })
        ));
        assert!(matches!(
            HeightFieldChart::new(
                2,
                2,
                HeightFieldExtent::new(1.0, 1.0, 1.0, bad),
                vec![0.0; 4]
            ),
            Err(HeightFieldError::InvalidExtent {
                field: "base_thickness_m",
                ..
            })
        ));
    }
    for bad in [-1.0e-9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            HeightFieldChart::new(
                2,
                2,
                HeightFieldExtent::new(1.0, 1.0, bad, 0.5),
                vec![0.0; 4]
            ),
            Err(HeightFieldError::InvalidExtent {
                field: "elev_scale_m",
                ..
            })
        ));
    }
    assert!(matches!(
        HeightFieldChart::new(
            2,
            2,
            HeightFieldExtent::new(f64::MAX, 1.0, 1.0, 0.5),
            vec![0.0; 4]
        ),
        Err(HeightFieldError::InvalidExtent {
            field: "size_x_m",
            ..
        })
    ));

    // Zero elev_scale_m is admitted and collapses samples to flat z = +0.0.
    let zero_scale = HeightFieldChart::new(
        2,
        2,
        HeightFieldExtent::new(1.0, 1.0, 0.0, 0.5),
        vec![-3.0, 2.0, 5.0, -1.0],
    )
    .expect("zero elev_scale_m yields flat terrain");
    for &z in zero_scale.elevations_m() {
        assert_eq!(z.to_bits(), 0.0_f64.to_bits());
    }

    // Non-finite elevation sample, scaled overflow, and below-base elevation.
    assert!(matches!(
        HeightFieldChart::new(2, 2, ok_ext, vec![0.0, f64::NAN, 0.0, 0.0]),
        Err(HeightFieldError::NonFiniteElevation { row: 0, col: 1, .. })
    ));
    assert!(matches!(
        HeightFieldChart::new(2, 2, ok_ext, vec![0.0, 0.0, f64::INFINITY, 0.0]),
        Err(HeightFieldError::NonFiniteElevation { row: 1, col: 0, .. })
    ));
    assert!(matches!(
        HeightFieldChart::from_f32(2, 2, ok_ext, &[0.0, 0.0, 0.0, f32::NAN]),
        Err(HeightFieldError::NonFiniteElevation { row: 1, col: 1, .. })
    ));
    assert_eq!(
        HeightFieldChart::new(
            2,
            2,
            HeightFieldExtent::new(1.0, 1.0, 1.0e200, 1.0),
            vec![0.0, 0.0, 0.0, 1.0e200]
        ),
        Err(HeightFieldError::NonFiniteScaledElevation { row: 1, col: 1 })
    );
    assert!(matches!(
        HeightFieldChart::new(2, 2, ok_ext, vec![0.0, 0.0, -0.5001, 0.0]),
        Err(HeightFieldError::ElevationBelowBase { row: 1, col: 0, .. })
    ));
    // Subnormal half-extent whose spacing collapses under multi-cell division.
    assert_eq!(
        HeightFieldChart::new(
            2,
            5,
            HeightFieldExtent::new(f64::MIN_POSITIVE, 1.0, 1.0, 0.5),
            vec![0.0; 10]
        ),
        Ok(HeightFieldChart::new(
            2,
            5,
            HeightFieldExtent::new(f64::MIN_POSITIVE, 1.0, 1.0, 0.5),
            vec![0.0; 10]
        )
        .expect("MIN_POSITIVE / 2 is representable subnormal"))
    );
    assert_eq!(
        HeightFieldChart::new(
            2,
            5,
            HeightFieldExtent::new(f64::from_bits(1), 1.0, 1.0, 0.5),
            vec![0.0; 10]
        ),
        Err(HeightFieldError::UnrepresentableGridSpacing { axis: Axis::X })
    );
}

#[test]
fn subgrid_and_ray_queries_refuse_malformed_inputs() {
    let hf = HeightFieldChart::from_meters(2, 2, 1.0, 1.0, 0.5, vec![0.0; 4]).expect("admits");
    assert!(matches!(
        hf.aabb_to_subgrid([f64::NAN, 0.0, 0.0], [0.5, 0.5, 0.5]),
        Err(HeightFieldError::InvalidSubgridQuery { .. })
    ));
    assert!(matches!(
        hf.aabb_to_subgrid([0.5, 0.0, 0.0], [0.1, 0.5, 0.5]),
        Err(HeightFieldError::InvalidSubgridQuery { .. })
    ));
    assert!(matches!(
        hf.raycast(
            Point3::new(f64::NAN, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
            5.0
        ),
        Err(HeightFieldError::InvalidRay { .. })
    ));
    assert!(matches!(
        hf.raycast(Point3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.0), 5.0),
        Err(HeightFieldError::InvalidRay { .. })
    ));
    assert!(matches!(
        hf.raycast(Point3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, -1.0), -0.1),
        Err(HeightFieldError::InvalidRay { .. })
    ));
    assert!(matches!(
        hf.raycast(
            Point3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
            f64::INFINITY
        ),
        Err(HeightFieldError::InvalidRay { .. })
    ));
}

// ---------------------------------------------------------------------------
// G0: CCW Winding, Normals, O(1) Adjacency & Prism IDs
// ---------------------------------------------------------------------------

#[test]
fn prism_winding_normals_and_mutual_adjacency_are_exact() {
    let nrow = 6;
    let ncol = 7;
    let mut rng = Lcg(0xA11C_E16);
    let elev: Vec<f64> = (0..nrow * ncol).map(|_| rng.range(-0.4, 1.2)).collect();
    let hf = HeightFieldChart::from_meters(nrow, ncol, 2.5, 1.8, 1.0, elev).expect("admits");

    let nc = hf.ncell_cols();
    for r in 0..hf.ncell_rows() {
        for c in 0..nc {
            for tri in 0..=1_u8 {
                let id = TriangleId::new(r, c, tri);
                let pid = id.prism_id(nc).expect("valid prism id");
                assert_eq!(TriangleId::from_prism_id(pid, nc), Some(id));

                let prism = hf.prism(id).expect("valid prism");
                let e0 = sub(prism.top[1], prism.top[0]);
                let e1 = sub(prism.top[2], prism.top[0]);
                let cr = cross(e0, e1);
                assert!(cr[2] > 0.0, "top triangle {id:?} must be CCW from +z");
                assert!(
                    norm(sub(unit(cr), prism.top_normal)) <= 1.0e-14,
                    "normal mismatch on {id:?}"
                );
                assert!((norm(prism.top_normal) - 1.0).abs() <= 1.0e-15);

                // Bottom vertices sit directly beneath top at -base_thickness_m.
                for k in 0..3 {
                    assert_eq!(prism.bottom[k][0], prism.top[k][0]);
                    assert_eq!(prism.bottom[k][1], prism.top[k][1]);
                    assert_eq!(prism.bottom[k][2], -1.0);
                }

                // Every neighbor relationship is symmetric with reversed shared edge.
                let gv = prism.grid_vertices;
                for edge in 0..3_u8 {
                    let k = usize::from(edge);
                    let a = gv[k];
                    let b = gv[(k + 1) % 3];
                    let side_n = prism.side_normals[k];
                    assert_eq!(side_n[2], 0.0);
                    assert!((norm(side_n) - 1.0).abs() <= 1.0e-15);
                    // Side normal points away from opposite vertex (k + 2) % 3.
                    let opp = prism.top[(k + 2) % 3];
                    assert!(dot(sub(opp, prism.top[k]), side_n) < 0.0);

                    if let Some(nbr) = prism.neighbors[k] {
                        let ngv = hf.triangle_grid_vertices(nbr).expect("nbr valid");
                        let matches: Vec<u8> = (0..3_u8)
                            .filter(|&ke| {
                                let idx = usize::from(ke);
                                ngv[idx] == b && ngv[(idx + 1) % 3] == a
                            })
                            .collect();
                        assert_eq!(matches.len(), 1, "edge {edge} of {id:?} -> {nbr:?}");
                        assert_eq!(hf.neighbor_triangle(nbr, matches[0]), Some(id));
                        assert_eq!(hf.neighbor_normal(id, edge), hf.triangle_normal(nbr));
                    } else {
                        // Must genuinely lie on the outer perimeter.
                        let on_left = a.1 == 0 && b.1 == 0;
                        let on_right = a.1 == nc && b.1 == nc;
                        let on_bottom = a.0 == 0 && b.0 == 0;
                        let on_top = a.0 == hf.ncell_rows() && b.0 == hf.ncell_rows();
                        assert!(on_left || on_right || on_bottom || on_top);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// G0: Subgrid Bounds & 2-Bit zmin Mask
// ---------------------------------------------------------------------------

#[test]
fn subgrid_extraction_handles_disjoint_single_cell_and_grid_lines() {
    let hf = HeightFieldChart::from_meters(5, 5, 2.0, 2.0, 1.0, vec![0.25; 25]).expect("admits");
    // Outside on each of the 6 faces -> None.
    assert_eq!(
        hf.aabb_to_subgrid([2.01, 0.0, 0.0], [3.0, 1.0, 0.5]),
        Ok(None)
    );
    assert_eq!(
        hf.aabb_to_subgrid([-3.0, 0.0, 0.0], [-2.01, 1.0, 0.5]),
        Ok(None)
    );
    assert_eq!(
        hf.aabb_to_subgrid([0.0, 2.01, 0.0], [1.0, 3.0, 0.5]),
        Ok(None)
    );
    assert_eq!(
        hf.aabb_to_subgrid([0.0, -3.0, 0.0], [1.0, -2.01, 0.5]),
        Ok(None)
    );
    assert_eq!(
        hf.aabb_to_subgrid([0.0, 0.0, 0.26], [0.5, 0.5, 1.0]),
        Ok(None)
    );
    assert_eq!(
        hf.aabb_to_subgrid([0.0, 0.0, -2.0], [0.5, 0.5, -1.01]),
        Ok(None)
    );

    // Exact interior grid line x = 0, y = 0 expands symmetrically to cells [1, 3) x [1, 3).
    assert_eq!(
        hf.aabb_to_subgrid([0.0, 0.0, 0.0], [0.0, 0.0, 0.25]),
        Ok(Some(SubgridBounds {
            rmin: 1,
            rmax: 3,
            cmin: 1,
            cmax: 3,
        }))
    );
    // Outer corners clamp inward to the sole adjacent cell.
    assert_eq!(
        hf.aabb_to_subgrid([-2.0, -2.0, 0.0], [-2.0, -2.0, 0.1]),
        Ok(Some(SubgridBounds {
            rmin: 0,
            rmax: 1,
            cmin: 0,
            cmax: 1,
        }))
    );
    assert_eq!(
        hf.aabb_to_subgrid([2.0, 2.0, 0.0], [2.0, 2.0, 0.1]),
        Ok(Some(SubgridBounds {
            rmin: 3,
            rmax: 4,
            cmin: 3,
            cmax: 4,
        }))
    );

    // Single-cell 2x2 heightfield.
    let single = HeightFieldChart::from_meters(2, 2, 0.5, 0.5, 0.2, vec![0.0, 0.1, 0.2, 0.0])
        .expect("single cell");
    assert_eq!(
        single.aabb_to_subgrid([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        Ok(Some(SubgridBounds {
            rmin: 0,
            rmax: 1,
            cmin: 0,
            cmax: 1,
        }))
    );

    // 2-bit zmin mask: v00=0.0, v01=0.1, v10=0.2, v11=0.0.
    // tri 0 = [v10(0.2), v00(0.0), v11(0.0)], tri 1 = [v00(0.0), v01(0.1), v11(0.0)].
    assert_eq!(single.cell_zmin_mask(0, 0, 0.25), 0b00);
    assert_eq!(single.cell_zmin_mask(0, 0, 0.2), 0b01);
    assert_eq!(single.cell_zmin_mask(0, 0, 0.15), 0b01);
    assert_eq!(single.cell_zmin_mask(0, 0, 0.1), 0b11);
    assert_eq!(single.cell_zmin_mask(0, 0, f64::NAN), 0b11);
    assert_eq!(single.cell_zmin_mask(1, 0, 0.0), 0b00);

    // Reverse case: only tri 1 above zmin.
    let single_rev =
        HeightFieldChart::from_meters(2, 2, 0.5, 0.5, 0.2, vec![0.0, 0.3, 0.05, 0.0]).expect("ok");
    assert_eq!(single_rev.cell_zmin_mask(0, 0, 0.2), 0b10);
}

// ---------------------------------------------------------------------------
// G0: Min/Max Pyramid Exactness vs Brute Force
// ---------------------------------------------------------------------------

#[test]
fn minmax_pyramid_matches_brute_force_across_odd_and_even_grids() {
    let mut rng = Lcg(0xBADC_0FFE);
    for (nrow, ncol) in [(2, 2), (2, 7), (3, 5), (8, 8), (13, 19), (33, 27)] {
        let elev: Vec<f64> = (0..nrow * ncol).map(|_| rng.range(-1.5, 4.5)).collect();
        let hf = HeightFieldChart::from_meters(nrow, ncol, 4.0, 3.0, 2.0, elev).expect("admits");
        let nr = hf.ncell_rows();
        let nc = hf.ncell_cols();

        // Root node equals global min/max elevation.
        let top_lvl = hf.pyramid_levels() - 1;
        assert_eq!(hf.pyramid_level_dims(top_lvl), Some((1, 1)));
        assert_eq!(
            hf.pyramid_node_bounds(top_lvl, 0, 0),
            Some((hf.min_elevation_m(), hf.max_elevation_m()))
        );

        // Compare 120 random subgrids against brute-force scan.
        for _ in 0..120 {
            let r_a = (rng.next_u64() as usize) % nr;
            let r_b = (rng.next_u64() as usize) % nr;
            let c_a = (rng.next_u64() as usize) % nc;
            let c_b = (rng.next_u64() as usize) % nc;
            let q = SubgridBounds {
                rmin: r_a.min(r_b),
                rmax: r_a.max(r_b) + 1,
                cmin: c_a.min(c_b),
                cmax: c_a.max(c_b) + 1,
            };
            let mut brute_lo = f64::INFINITY;
            let mut brute_hi = f64::NEG_INFINITY;
            for r in q.rmin..=q.rmax {
                for c in q.cmin..=q.cmax {
                    let z = hf.elevation_at_grid(r, c).expect("valid");
                    brute_lo = brute_lo.min(z);
                    brute_hi = brute_hi.max(z);
                }
            }
            assert_eq!(
                hf.subgrid_elevation_bounds(q),
                Some((brute_lo, brute_hi)),
                "grid {nrow}x{ncol}, subgrid {q:?}"
            );

            // Also verify `aabb_overlaps_surface` & `aabb_overlaps_solid`.
            let z_lo = rng.range(-2.5, 5.0);
            let z_hi = z_lo + rng.range(0.0, 1.5);
            let aabb = Aabb::new(
                Point3::new(
                    hf.grid_x(q.cmin).expect("x") + 1.0e-9,
                    hf.grid_y(q.rmin).expect("y") + 1.0e-9,
                    z_lo,
                ),
                Point3::new(
                    hf.grid_x(q.cmax).expect("x") - 1.0e-9,
                    hf.grid_y(q.rmax).expect("y") - 1.0e-9,
                    z_hi,
                ),
            );
            let mut brute_surf = false;
            for r in q.rmin..q.rmax {
                for c in q.cmin..q.cmax {
                    let (clo, chi) = hf.pyramid_node_bounds(0, r, c).expect("leaf");
                    if chi >= z_lo && clo <= z_hi {
                        brute_surf = true;
                    }
                }
            }
            assert_eq!(hf.aabb_overlaps_surface(aabb), Ok(brute_surf));
            let brute_solid = brute_hi >= z_lo && -2.0 <= z_hi;
            assert_eq!(hf.aabb_overlaps_solid(aabb), Ok(brute_solid));
        }
    }
}

// ---------------------------------------------------------------------------
// G1: Elevation, Normal & Raycast Oracles
// ---------------------------------------------------------------------------

#[test]
fn sampling_matches_analytic_inclined_plane_and_saddle_bilinear_oracle() {
    let (a, b, c0) = (0.37, -0.51, 0.13);
    let hf = inclined_plane_chart(11, 13, 2.0, 1.5, a, b, c0, 3.0);
    let n_ref = unit([-a, -b, 1.0]);
    let mut rng = Lcg(0x5A39_1E);
    for _ in 0..250 {
        let x = rng.range(-2.0, 2.0);
        let y = rng.range(-1.5, 1.5);
        let z_ref = a * x + b * y + c0;
        let (zt, nt, _) = hf.sample_triangle(x, y).expect("inside");
        let (zb, nb) = hf.sample_bilinear(x, y).expect("inside");
        assert!((zt - z_ref).abs() <= 1.0e-13);
        assert!((zb - z_ref).abs() <= 1.0e-13);
        assert!(norm(sub([nt.x, nt.y, nt.z], n_ref)) <= 1.0e-13);
        assert!(norm(sub([nb.x, nb.y, nb.z], n_ref)) <= 1.0e-13);
    }
    // Out of bounds & non-finite return None.
    assert!(hf.sample_triangle(2.0001, 0.0).is_none());
    assert!(hf.sample_triangle(0.0, -1.5001).is_none());
    assert!(hf.sample_bilinear(f64::NAN, 0.0).is_none());

    // Saddle cell z00=0, z01=1, z10=1, z11=0 on [-1, 1]^2 (dx = dy = 2).
    // At center (0, 0) -> (u, v) = (0.5, 0.5):
    //   diagonal is v00(0)--v11(0), so triangle elevation is 0.0;
    //   bilinear elevation is 0.25*(0 + 1 + 1 + 0) = 0.5 with normal (0, 0, 1).
    let saddle =
        HeightFieldChart::from_meters(2, 2, 1.0, 1.0, 1.0, vec![0.0, 1.0, 1.0, 0.0]).expect("ok");
    let (zt, _, _) = saddle.sample_triangle(0.0, 0.0).expect("center");
    let (zb, nb) = saddle.sample_bilinear(0.0, 0.0).expect("center");
    assert!((zt - 0.0).abs() <= 1.0e-15);
    assert!((zb - 0.5).abs() <= 1.0e-15);
    assert_eq!(nb, Vec3::new(0.0, 0.0, 1.0));
}

#[test]
fn raycast_matches_analytic_plane_walls_bottom_and_step() {
    // 1. Inclined plane vertical and oblique rays.
    let (a, b, c0) = (0.25, -0.4, 0.2);
    let hf = inclined_plane_chart(15, 17, 2.0, 2.0, a, b, c0, 2.5);
    let n_ref = unit([-a, -b, 1.0]);
    let mut rng = Lcg(0xAA4C_A57);
    for _ in 0..100 {
        let tx = rng.range(-1.5, 1.5);
        let ty = rng.range(-1.5, 1.5);
        let tz = a * tx + b * ty + c0;
        let d = unit([rng.range(-0.3, 0.3), rng.range(-0.3, 0.3), -1.0]);
        let dist_true = rng.range(0.5, 4.0);
        let origin = Point3::new(
            tx - d[0] * dist_true,
            ty - d[1] * dist_true,
            tz - d[2] * dist_true,
        );
        let hit = hf
            .raycast(origin, Vec3::new(d[0], d[1], d[2]), 10.0)
            .expect("valid ray")
            .expect("hits plane");
        assert_eq!(hit.surface, PrismSurface::Top);
        assert!((hit.t - dist_true).abs() <= 1.0e-12);
        assert!(norm(sub([hit.normal.x, hit.normal.y, hit.normal.z], n_ref)) <= 1.0e-13);
        // Short t_max misses.
        assert!(
            hf.raycast(origin, Vec3::new(d[0], d[1], d[2]), dist_true * 0.5)
                .expect("valid ray")
                .is_none()
        );
    }

    // 2. Outer perimeter wall hit (-x cliff).
    let flat = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 0.8, vec![0.0; 25]).expect("flat");
    let wall_hit = flat
        .raycast(Point3::new(-2.5, 0.15, -0.3), Vec3::new(1.0, 0.0, 0.0), 5.0)
        .expect("ok")
        .expect("wall hit");
    assert!(matches!(wall_hit.surface, PrismSurface::OuterWall(_)));
    assert!((wall_hit.t - 1.5).abs() <= 1.0e-14);
    assert_eq!(wall_hit.normal, Vec3::new(-1.0, 0.0, 0.0));

    // 3. Bottom face hit from underneath.
    let bot_hit = flat
        .raycast(Point3::new(0.2, -0.3, -2.0), Vec3::new(0.0, 0.0, 1.0), 5.0)
        .expect("ok")
        .expect("bottom hit");
    assert_eq!(bot_hit.surface, PrismSurface::Bottom);
    assert!((bot_hit.t - 1.2).abs() <= 1.0e-14);
    assert_eq!(bot_hit.normal, Vec3::new(0.0, 0.0, -1.0));

    // 4. Ray parallel above surface misses.
    assert!(
        flat.raycast(Point3::new(-2.0, 0.0, 0.01), Vec3::new(1.0, 0.0, 0.0), 10.0)
            .expect("ok")
            .is_none()
    );
}

// ---------------------------------------------------------------------------
// G0/G2: Internal-Edge & Vertex-Star Normal-Cone Clamping
// ---------------------------------------------------------------------------

#[test]
fn internal_edge_and_vertex_cone_clamping_covers_flat_convex_concave_and_boundary() {
    // Flat interior diagonal seam.
    let flat = HeightFieldChart::from_meters(4, 4, 1.5, 1.5, 1.0, vec![0.0; 16]).expect("flat");
    let t0 = TriangleId::new(1, 1, 0);
    assert!(flat.is_interior_flat_edge(t0, 1));
    assert!(flat.is_interior_flat_vertex(1, 1));
    // Tilted outward across diagonal (toward lower-right: +x, -y) -> rejected into neighbor.
    let tilt_out = unit([0.2, -0.2, 0.96]);
    assert_eq!(
        flat.clamp_feature_normal(t0, TriangleFeature::Edge(1), tilt_out),
        Some(EdgeClampOutcome::RejectedIntoNeighbor {
            clamped_normal: [0.0, 0.0, 1.0],
        })
    );
    // Pointing underground -> rejected into neighbor.
    assert_eq!(
        flat.clamp_feature_normal(t0, TriangleFeature::Edge(1), [0.0, 0.0, -1.0]),
        Some(EdgeClampOutcome::RejectedIntoNeighbor {
            clamped_normal: [0.0, 0.0, 1.0],
        })
    );
    // Upright -> exact [0, 0, 1].
    assert_eq!(
        flat.clamp_feature_normal(t0, TriangleFeature::Edge(1), [0.0, 0.0, 1.0]),
        Some(EdgeClampOutcome::Clamped([0.0, 0.0, 1.0]))
    );
    // Interior flat vertex: tilted normal rejected, upright clamped to exact +z.
    assert_eq!(
        flat.clamp_feature_normal(t0, TriangleFeature::Vertex(1), unit([0.1, 0.0, 0.99])),
        Some(EdgeClampOutcome::RejectedIntoNeighbor {
            clamped_normal: [0.0, 0.0, 1.0],
        })
    );
    assert_eq!(
        flat.clamp_feature_normal(t0, TriangleFeature::Vertex(1), [0.0, 0.0, 1.0]),
        Some(EdgeClampOutcome::Clamped([0.0, 0.0, 1.0]))
    );

    // Outer perimeter edge preserves genuine convex normal between +z and -x.
    let border = TriangleId::new(1, 0, 0);
    assert!(!flat.is_interior_flat_edge(border, 0));
    let corner_n = unit([-1.0, 0.0, 1.0]);
    let border_out = flat
        .clamp_feature_normal(border, TriangleFeature::Edge(0), corner_n)
        .expect("valid");
    assert!(!border_out.is_rejected());
    assert!(norm(sub(border_out.normal(), corner_n)) <= FLAT_SEAM_TOLERANCE);

    // Convex ridge along x = 0: z = 0 for x <= 0, z = -x for x >= 0.
    let mut ridge_z = Vec::new();
    for _r in 0..5 {
        for c in 0..5 {
            let x = -1.0 + 0.5 * (c as f64);
            ridge_z.push(if x <= 0.0 { 0.0 } else { -x });
        }
    }
    let ridge = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 2.0, ridge_z).expect("ridge");
    // Cell (1, 1) tri 1 has right edge (edge 1) along x = 0 (n_a = (0,0,1), n_b = (1,0,1)/sqrt(2)).
    let left_tri = TriangleId::new(1, 1, 1);
    let mid_ridge = unit([0.3, 0.0, 0.95]); // angle ~17.5 deg in (0, 45 deg)
    let mid_out = ridge
        .clamp_edge_normal(left_tri, 1, mid_ridge)
        .expect("valid");
    assert!(matches!(mid_out, EdgeClampOutcome::Unchanged(_)));
    assert!(
        norm(sub(mid_out.normal(), mid_ridge)) <= 1.0e-15,
        "mid_out={mid_out:?} vs mid_ridge={mid_ridge:?}"
    );
    // Straight ridge vertex (2, 2): normal tilted laterally in y gets projected to y = 0.
    let lat_tilt = unit([0.3, 0.2, 0.93]);
    let v_out = ridge
        .clamp_vertex_normal(left_tri, 2, lat_tilt)
        .expect("valid");
    assert!(v_out.is_rejected());
    assert!(v_out.normal()[1].abs() <= 1.0e-13);

    // Concave V-valley along x = 0: z = |x|.
    let mut valley_z = Vec::new();
    for _r in 0..5 {
        for c in 0..5 {
            let x = -1.0 + 0.5 * (c as f64);
            valley_z.push(x.abs());
        }
    }
    let valley = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 1.0, valley_z).expect("valley");
    let v_left = TriangleId::new(1, 1, 1); // n_a = (1, 0, 1)/sqrt(2)
    let ghost = unit([0.95, 0.0, 0.31]); // tilts past n_a toward x > 0
    let clamped = valley.clamp_edge_normal(v_left, 1, ghost).expect("valid");
    let n_left = valley.triangle_normal(v_left).expect("n");
    assert_eq!(clamped, EdgeClampOutcome::Clamped(n_left));

    // Closest point sanity on a single triangle.
    let (q, feat, bary) = closest_point_on_triangle(
        [0.5, 0.5, 2.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    );
    assert_eq!(feat, TriangleFeature::Edge(1));
    assert!(norm(sub(q, [0.5, 0.5, 0.0])) <= 1.0e-15);
    assert!((bary[0] + bary[1] + bary[2] - 1.0).abs() <= 1.0e-15);
}

// ---------------------------------------------------------------------------
// G0: Chart Trait Contract & Cancellation
// ---------------------------------------------------------------------------

#[test]
fn chart_trait_reports_honest_claims_exact_flat_sdf_and_cancellation() {
    let hf = HeightFieldChart::from_meters(9, 9, 2.0, 2.0, 1.0, vec![0.0; 81]).expect("flat");
    assert_eq!(hf.name(), "geom/heightfield");
    assert_eq!(hf.differentiability(), Differentiability::C0);
    assert_eq!(hf.trace_step_claim(), TraceStepClaim::NoClaim);
    assert_eq!(hf.topology_hint(), BettiBounds::exact(1, 0, 0));
    assert_eq!(
        hf.support(),
        Aabb::new(Point3::new(-2.0, -2.0, -1.0), Point3::new(2.0, 2.0, 0.0))
    );

    // Pinched heightfield touching -base_thickness_m stays honest with unknown topology.
    let pinched =
        HeightFieldChart::from_meters(2, 2, 1.0, 1.0, 0.5, vec![-0.5, 0.0, 0.0, 0.0]).expect("ok");
    assert_eq!(pinched.topology_hint(), BettiBounds::unknown());

    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        let above = hf.eval(Point3::new(0.3, -0.4, 0.25), cx);
        assert!((above.signed_distance - 0.25).abs() <= 1.0e-14);
        assert!(!hf.inside(Point3::new(0.3, -0.4, 0.25), cx));

        let inside = hf.eval(Point3::new(0.3, -0.4, -0.15), cx);
        assert!((inside.signed_distance + 0.15).abs() <= 1.0e-14);
        assert!(hf.inside(Point3::new(0.3, -0.4, -0.15), cx));

        let side = hf.eval(Point3::new(2.3, 0.0, -0.5), cx);
        assert!((side.signed_distance - 0.3).abs() <= 1.0e-14);

        let below = hf.eval(Point3::new(0.0, 0.0, -1.4), cx);
        assert!((below.signed_distance - 0.4).abs() <= 1.0e-14);

        let nan_q = hf.eval(Point3::new(f64::NAN, 0.0, 0.0), cx);
        assert!(nan_q.signed_distance.is_nan());
    });

    gate.request();
    with_cx(&gate, |cx| {
        let cancelled = hf.eval(Point3::new(0.0, 0.0, 0.5), cx);
        assert!(cancelled.signed_distance.is_nan());
    });
}
