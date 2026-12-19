//! Gauntlet G0–G5 integration tests for `fs_rep_mesh::voronoi_cut`
//! (bead `frankensim-physika-uplift-root-0vyf4.9`).
//!
//! Covers:
//! - G0: Topological manifoldness (`HalfEdgeMesh::from_triangles` + `check_invariants` +
//!   `euler_characteristic`), volume conservation (`<= 1e-9` across cube, hollow pipe,
//!   L-bracket, and thin glass pane up to 500 shards), exterior area conservation,
//!   symmetric shared bond area checks, and `Corners` non-collapse invariants.
//! - G1: Analytic oracles (2-, 4-, and 8-site symmetric cube splits with exact
//!   `1.0 / 0.5 / 0.25 m^2` bond areas and bitwise-identical mating vertices;
//!   `ThroughPaneRadial` pure through-thickness bonds; coplanar face cuts on both
//!   foot-up and overhang-down L-brackets; `subtract_convex_polyhedron` concave crater).
//! - G2: Non-convex source geometries (L-bracket, notched beam, hollow pipe),
//!   `DisconnectedPiecePolicy::{SplitIntoSeparatePieces, Refuse}`, and hierarchical
//!   window subdivision `>= 4x` speedup over unwindowed clipping on a 10,092-triangle
//!   source cut into 200 cells.
//! - G3: Metamorphic uniform scaling (`s^3` volume, `s^2` bond area) and large rigid
//!   translation invariance (`1e5 m` offset).
//! - G4: Resource budgets (`max_sites`, `max_output_triangles`, `max_bytes`),
//!   malformed/open/inverted/disconnected/duplicate-site refusals, and pre-cancelled `Cx`.
//! - G5: Bitwise determinism across repeated runs for all fracture patterns.

use std::collections::{BTreeMap, BTreeSet};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Point3, Vec3};
use fs_math::det::sin_cos as det_sin_cos;
use fs_rep_mesh::{
    Axis, Corners, CutPlane, DisconnectedPiecePolicy, FracturePattern, HalfEdgeMesh, NO_FACE, Soup,
    TaggedMesh, VoronoiCutConfig, VoronoiCutError, VoronoiCutResult, clip_mesh_by_plane, shapes,
    split_mesh_by_plane, subtract_convex_polyhedron, triangulate_polygon, voronoi_cut,
    winding_exact,
};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    with_gate_cx(&gate, f)
}

fn with_gate_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0909_2026_1217,
                kernel_id: 9,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

// ---------------------------------------------------------------------------
// Geometry fixture builders (all closed, outward-oriented, manifold verified)
// ---------------------------------------------------------------------------

fn box_soup(min: Point3, max: Point3) -> Soup {
    let positions = vec![
        Point3::new(min.x, min.y, min.z),
        Point3::new(max.x, min.y, min.z),
        Point3::new(max.x, max.y, min.z),
        Point3::new(min.x, max.y, min.z),
        Point3::new(min.x, min.y, max.z),
        Point3::new(max.x, min.y, max.z),
        Point3::new(max.x, max.y, max.z),
        Point3::new(min.x, max.y, max.z),
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    Soup {
        positions,
        triangles,
    }
}

fn unit_cube() -> Soup {
    box_soup(Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 1.0))
}

fn thin_glass_pane() -> Soup {
    box_soup(Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 1.0, 0.004))
}

fn extruded_prism_2d(poly_ccw: &[[f64; 2]], z0: f64, z1: f64) -> Soup {
    let n = poly_ccw.len();
    let mut positions = Vec::with_capacity(2 * n);
    for &[x, y] in poly_ccw {
        positions.push(Point3::new(x, y, z0));
    }
    for &[x, y] in poly_ccw {
        positions.push(Point3::new(x, y, z1));
    }
    let bottom_ids: Vec<u32> = (0..n as u32).collect();
    let base_tris = triangulate_polygon(&positions, &bottom_ids)
        .expect("fixture 2D polygon must triangulate cleanly");
    let mut triangles = Vec::with_capacity(2 * base_tris.len() + 2 * n);
    // Bottom face (-z outward): reverse CCW base triangles.
    for &[a, b, c] in &base_tris {
        triangles.push([a, c, b]);
    }
    // Top face (+z outward): shift by +n.
    let n32 = n as u32;
    for &[a, b, c] in &base_tris {
        triangles.push([a + n32, b + n32, c + n32]);
    }
    // Side walls (outward normal = (p_j - p_i) x +z).
    for i in 0..n32 {
        let j = (i + 1) % n32;
        triangles.push([i, j, j + n32]);
        triangles.push([i, j + n32, i + n32]);
    }
    Soup {
        positions,
        triangles,
    }
}

fn l_bracket() -> Soup {
    extruded_prism_2d(
        &[
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.4],
            [0.4, 0.4],
            [0.4, 1.0],
            [0.0, 1.0],
        ],
        0.0,
        0.5,
    )
}

fn overhang_l_bracket() -> Soup {
    extruded_prism_2d(
        &[
            [0.0, 0.0],
            [0.4, 0.0],
            [0.4, 0.6],
            [1.0, 0.6],
            [1.0, 1.0],
            [0.0, 1.0],
        ],
        0.0,
        0.5,
    )
}

fn notched_beam() -> Soup {
    extruded_prism_2d(
        &[
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 0.6],
            [1.3, 0.6],
            [1.3, 0.3],
            [0.7, 0.3],
            [0.7, 0.6],
            [0.0, 0.6],
        ],
        0.0,
        0.4,
    )
}

fn hollow_pipe(r_inner: f64, r_outer: f64, height: f64, segs: usize) -> Soup {
    let mut positions = Vec::with_capacity(4 * segs);
    let two_pi = 2.0 * core::f64::consts::PI;
    // Ring 0: outer bottom
    for k in 0..segs {
        let (s, c) = det_sin_cos(two_pi * (k as f64) / (segs as f64));
        positions.push(Point3::new(r_outer * c, r_outer * s, 0.0));
    }
    // Ring 1: outer top
    for k in 0..segs {
        let (s, c) = det_sin_cos(two_pi * (k as f64) / (segs as f64));
        positions.push(Point3::new(r_outer * c, r_outer * s, height));
    }
    // Ring 2: inner bottom
    for k in 0..segs {
        let (s, c) = det_sin_cos(two_pi * (k as f64) / (segs as f64));
        positions.push(Point3::new(r_inner * c, r_inner * s, 0.0));
    }
    // Ring 3: inner top
    for k in 0..segs {
        let (s, c) = det_sin_cos(two_pi * (k as f64) / (segs as f64));
        positions.push(Point3::new(r_inner * c, r_inner * s, height));
    }
    let s32 = segs as u32;
    let o0 = |k: u32| k;
    let o1 = |k: u32| s32 + k;
    let i0 = |k: u32| 2 * s32 + k;
    let i1 = |k: u32| 3 * s32 + k;

    let mut triangles = Vec::with_capacity(8 * segs);
    for k in 0..s32 {
        let kn = (k + 1) % s32;
        // Outer wall (+r outward)
        triangles.push([o0(k), o0(kn), o1(kn)]);
        triangles.push([o0(k), o1(kn), o1(k)]);
        // Inner wall (-r outward toward bore axis)
        triangles.push([i0(kn), i0(k), i1(k)]);
        triangles.push([i0(kn), i1(k), i1(kn)]);
        // Top annulus (+z outward)
        triangles.push([o1(k), o1(kn), i1(kn)]);
        triangles.push([o1(k), i1(kn), i1(k)]);
        // Bottom annulus (-z outward)
        triangles.push([o0(kn), o0(k), i0(k)]);
        triangles.push([o0(kn), i0(k), i0(kn)]);
    }
    Soup {
        positions,
        triangles,
    }
}

fn subdivided_cube(n: usize) -> Soup {
    let mut grid_id: BTreeMap<(usize, usize, usize), u32> = BTreeMap::new();
    let mut positions: Vec<Point3> = Vec::new();
    let mut get_v = |ix: usize, iy: usize, iz: usize| -> u32 {
        *grid_id.entry((ix, iy, iz)).or_insert_with(|| {
            let id = positions.len() as u32;
            positions.push(Point3::new(
                ix as f64 / n as f64,
                iy as f64 / n as f64,
                iz as f64 / n as f64,
            ));
            id
        })
    };
    let mut triangles = Vec::with_capacity(12 * n * n);
    for u in 0..n {
        for v in 0..n {
            // -z (iz = 0, outward -z)
            let (a, b, c, d) = (
                get_v(u, v, 0),
                get_v(u + 1, v, 0),
                get_v(u + 1, v + 1, 0),
                get_v(u, v + 1, 0),
            );
            triangles.push([a, c, b]);
            triangles.push([a, d, c]);
            // +z (iz = n, outward +z)
            let (a, b, c, d) = (
                get_v(u, v, n),
                get_v(u + 1, v, n),
                get_v(u + 1, v + 1, n),
                get_v(u, v + 1, n),
            );
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            // -y (iy = 0, outward -y)
            let (a, b, c, d) = (
                get_v(u, 0, v),
                get_v(u + 1, 0, v),
                get_v(u + 1, 0, v + 1),
                get_v(u, 0, v + 1),
            );
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
            // +y (iy = n, outward +y)
            let (a, b, c, d) = (
                get_v(u, n, v),
                get_v(u + 1, n, v),
                get_v(u + 1, n, v + 1),
                get_v(u, n, v + 1),
            );
            triangles.push([a, c, b]);
            triangles.push([a, d, c]);
            // -x (ix = 0, outward -x)
            let (a, b, c, d) = (
                get_v(0, u, v),
                get_v(0, u + 1, v),
                get_v(0, u + 1, v + 1),
                get_v(0, u, v + 1),
            );
            triangles.push([a, c, b]);
            triangles.push([a, d, c]);
            // +x (ix = n, outward +x)
            let (a, b, c, d) = (
                get_v(n, u, v),
                get_v(n, u + 1, v),
                get_v(n, u + 1, v + 1),
                get_v(n, u, v + 1),
            );
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
    }
    Soup {
        positions,
        triangles,
    }
}

fn assert_closed_manifold(mesh: &TaggedMesh, expect_euler: Option<i64>, label: &str) {
    assert_eq!(
        mesh.triangles.len(),
        mesh.source_face.len(),
        "{label}: source_face length mismatch"
    );
    let vol = mesh.signed_volume();
    assert!(
        vol.is_finite() && vol > 0.0,
        "{label}: expected positive volume, got {vol:e}"
    );
    let he = HalfEdgeMesh::from_triangles(mesh.positions.clone(), &mesh.triangles)
        .unwrap_or_else(|e| panic!("{label}: non-manifold piece: {e}"));
    assert_eq!(
        he.check_invariants(),
        None,
        "{label}: half-edge invariant failed"
    );
    let boundary = he.half_edges.iter().filter(|h| h.face == NO_FACE).count();
    assert_eq!(
        boundary, 0,
        "{label}: piece has {boundary} open boundary half-edges"
    );
    if let Some(chi) = expect_euler {
        assert_eq!(
            he.euler_characteristic(),
            chi,
            "{label}: unexpected Euler characteristic"
        );
    }
}

fn assert_cut_invariants(res: &VoronoiCutResult, expect_convex_euler: bool, label: &str) {
    assert!(
        !res.pieces.is_empty(),
        "{label}: produced zero Voronoi pieces"
    );
    assert!(
        res.receipt.volume_rel_error <= 1e-9,
        "{label}: volume conservation rel error {:e} > 1e-9",
        res.receipt.volume_rel_error
    );
    let ext_area_err = (res.receipt.exterior_surface_area_m2 - res.receipt.source_surface_area_m2)
        .abs()
        / res.receipt.source_surface_area_m2;
    assert!(
        ext_area_err <= 1e-9,
        "{label}: exterior surface area rel error {ext_area_err:e} > 1e-9"
    );
    for p in &res.pieces {
        assert_closed_manifold(
            &p.mesh,
            if expect_convex_euler { Some(2) } else { None },
            &format!("{label}/piece_{}", p.piece_id),
        );
    }
    // Check bond symmetry and exact matching interior cut areas on both adjacent pieces.
    for bond in &res.bonds {
        assert!(
            bond.piece_a < bond.piece_b,
            "{label}: bond ordering violated"
        );
        assert!(
            bond.area_m2.is_finite() && bond.area_m2 > 0.0,
            "{label}: non-positive bond area"
        );
        let pa = &res.pieces[bond.piece_a];
        let pb = &res.pieces[bond.piece_b];
        let plane = CutPlane::from_point_normal(bond.anchor_m, bond.normal).unwrap();
        let aabb = pa.mesh.aabb().unwrap().union(&pb.mesh.aabb().unwrap());
        let diag = aabb.max.delta_from(aabb.min).norm().max(1e-12);
        let tol = diag * 1e-6;
        let area_on_a = interior_area_on_plane(
            &pa.mesh,
            plane,
            Vec3::new(-bond.normal.x, -bond.normal.y, -bond.normal.z),
            tol,
        );
        let area_on_b = interior_area_on_plane(&pb.mesh, plane, bond.normal, tol);
        assert!(
            area_on_a + 1e-9 >= bond.area_m2 && area_on_b + 1e-9 >= bond.area_m2,
            "{label}: bond ({}, {}) area {:e} missing on sides (a={:e}, b={:e})",
            bond.piece_a,
            bond.piece_b,
            bond.area_m2,
            area_on_a,
            area_on_b
        );
    }
}

fn interior_area_on_plane(
    mesh: &TaggedMesh,
    plane: CutPlane,
    outward_dir: Vec3,
    tol: f64,
) -> f64 {
    let mut sum = 0.0;
    for (fi, &[ia, ib, ic]) in mesh.triangles.iter().enumerate() {
        if mesh.source_face[fi].is_some() {
            continue;
        }
        let pa = mesh.positions[ia as usize];
        let pb = mesh.positions[ib as usize];
        let pc = mesh.positions[ic as usize];
        if plane.distance_eft(pa).abs() >= tol
            || plane.distance_eft(pb).abs() >= tol
            || plane.distance_eft(pc).abs() >= tol
        {
            continue;
        }
        let ab = pb.delta_from(pa);
        let ac = pc.delta_from(pa);
        let n2 = Vec3::new(
            ab.y * ac.z - ab.z * ac.y,
            ab.z * ac.x - ab.x * ac.z,
            ab.x * ac.y - ab.y * ac.x,
        );
        if n2.dot(outward_dir) > 0.0 {
            sum += 0.5 * n2.norm();
        }
    }
    sum
}

// ---------------------------------------------------------------------------
// G0: Topological & Conservation Invariants across geometries, patterns, and 20/100/500 shards
// ---------------------------------------------------------------------------

#[test]
fn g0_conservation_and_manifold_across_geometries_and_patterns_20_100_500() {
    let cube = unit_cube();
    let pipe = hollow_pipe(0.3, 0.5, 1.0, 24);
    let lbr = l_bracket();
    let pane = thin_glass_pane();

    with_cx(|cx| {
        // Cube across all 3 patterns at 20, 100, and 500 shards.
        for &n in &[20usize, 100, 500] {
            let cfg_iso = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: n }, 42);
            let res_iso = voronoi_cut(&cube, &cfg_iso, cx).expect("isotropic cube cut");
            assert_cut_invariants(&res_iso, true, &format!("cube_iso_{n}"));

            let cfg_grain = VoronoiCutConfig::new(
                FracturePattern::anisotropic_grain_default(n, Axis::X),
                43,
            );
            let res_grain = voronoi_cut(&cube, &cfg_grain, cx).expect("anisotropic cube cut");
            assert_cut_invariants(&res_grain, true, &format!("cube_grain_{n}"));
        }

        // Thin glass pane across ThroughPaneRadial at 20, 100, and 500 shards.
        for &n in &[20usize, 100, 500] {
            let cfg_pane = VoronoiCutConfig::new(
                FracturePattern::through_pane_radial_default(n, Axis::Z),
                101,
            );
            let res_pane = voronoi_cut(&pane, &cfg_pane, cx).expect("glass pane radial cut");
            assert_cut_invariants(&res_pane, true, &format!("pane_radial_{n}"));
            // Every bond must be strictly through-thickness (normal perpendicular to Z).
            for b in &res_pane.bonds {
                assert!(
                    b.normal.z.abs() < 1e-12,
                    "pane_radial_{n}: non-vertical crack normal z={:e}",
                    b.normal.z
                );
            }
        }

        // Non-convex L-bracket and hollow pipe at 20, 100, and 500 shards.
        for &n in &[20usize, 100, 500] {
            let cfg_l = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: n }, 77);
            let res_l = voronoi_cut(&lbr, &cfg_l, cx).expect("L-bracket cut");
            assert_cut_invariants(&res_l, false, &format!("l_bracket_iso_{n}"));

            let cfg_pipe = VoronoiCutConfig::new(
                FracturePattern::anisotropic_grain_default(n, Axis::Z),
                88,
            );
            let res_pipe = voronoi_cut(&pipe, &cfg_pipe, cx).expect("hollow pipe cut");
            assert_cut_invariants(&res_pipe, false, &format!("hollow_pipe_grain_{n}"));
        }
    });
}

#[test]
fn g0_corners_non_collapse_and_large_coordinate_sharing() {
    // Verify `Corners` works at `1e9 m` coordinates (i64 bin keys, zero overflow),
    // never merges two distinct vertices of the same piece, never snaps to a grid,
    // and unifies cross-piece vertices within `0.001 * bin` bitwise identically.
    // At 1.0e9 m, 1 ULP of f64 is ~2.38e-7 m; choose bin = 1e-3 so 0.001 * bin = 1e-6 m > 4 ULPs.
    let origin = Point3::new(1.0e9, -2.0e9, 3.0e9);
    let bin = 1.0e-3;
    let mut corners = Corners::new(origin, bin).unwrap();

    let p_a0 = Point3::new(1.0e9 + 0.123_456_7, -2.0e9 + 0.5, 3.0e9 + 0.25);
    let p_a1 = Point3::new(p_a0.x + 5.0e-7, p_a0.y, p_a0.z); // distinct in f64 AND < 0.001*bin = 1e-6!
    let c_a0 = corners.canonicalize(0, p_a0);
    let c_a1 = corners.canonicalize(0, p_a1);
    // Same piece: MUST NOT collapse!
    assert_eq!(c_a0.x.to_bits(), p_a0.x.to_bits());
    assert_eq!(c_a1.x.to_bits(), p_a1.x.to_bits());
    assert_ne!(c_a0.x.to_bits(), c_a1.x.to_bits());
    assert_eq!(corners.merges(), 0);

    // Distinct piece within 0.001*bin of p_a0 (and strictly closer to p_a0 than to p_a1):
    // MUST unify bitwise identically to p_a0!
    let p_b0 = Point3::new(p_a0.x - 2.5e-7, p_a0.y - 2.5e-7, p_a0.z);
    let c_b0 = corners.canonicalize(1, p_b0);
    assert_eq!(c_b0.x.to_bits(), p_a0.x.to_bits());
    assert_eq!(c_b0.y.to_bits(), p_a0.y.to_bits());
    assert_eq!(c_b0.z.to_bits(), p_a0.z.to_bits());
    assert_eq!(corners.merges(), 1);
}

// ---------------------------------------------------------------------------
// G1: Exact Analytic Oracles (2/4/8-site cube splits, coplanar cuts, crater subtraction)
// ---------------------------------------------------------------------------

#[test]
fn g1_symmetric_cube_2_4_8_site_exact_volumes_bonds_and_bitwise_corners() {
    let cube = unit_cube();
    with_cx(|cx| {
        // 2-site symmetric split along x = 0.5.
        let cfg2 = VoronoiCutConfig::new(
            FracturePattern::ExplicitSites {
                sites: vec![Point3::new(0.25, 0.5, 0.5), Point3::new(0.75, 0.5, 0.5)],
                metric: [1.0, 1.0, 1.0],
            },
            0,
        );
        let res2 = voronoi_cut(&cube, &cfg2, cx).expect("2-site cube split");
        assert_cut_invariants(&res2, true, "cube_2site");
        assert_eq!(res2.pieces.len(), 2);
        assert_eq!(res2.bonds.len(), 1);
        for p in &res2.pieces {
            assert!((p.volume_m3 - 0.5).abs() < 1e-13);
        }
        let b = res2.bonds[0];
        assert!((b.area_m2 - 1.0).abs() < 1e-12, "expected 1.0, got {}", b.area_m2);
        assert!((b.anchor_m.x - 0.5).abs() < 1e-12);
        assert!((b.anchor_m.y - 0.5).abs() < 1e-12);
        assert!((b.anchor_m.z - 0.5).abs() < 1e-12);

        // Verify mating vertices on x = 0.5 are BITWISE IDENTICAL across the two shards.
        let cut_verts = |mesh: &TaggedMesh| -> BTreeSet<[u64; 3]> {
            mesh.positions
                .iter()
                .filter(|p| (p.x - 0.5).abs() < 1e-9)
                .map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()])
                .collect()
        };
        let va = cut_verts(&res2.pieces[0].mesh);
        let vb = cut_verts(&res2.pieces[1].mesh);
        // 4 cube corner crossings + 4 side-face diagonal midpoints on x = 0.5.
        assert_eq!(va.len(), 8);
        assert_eq!(va, vb, "mating cut vertices must be bitwise identical");

        // 4-site symmetric split (2x2 in XY).
        let cfg4 = VoronoiCutConfig::new(
            FracturePattern::ExplicitSites {
                sites: vec![
                    Point3::new(0.25, 0.25, 0.5),
                    Point3::new(0.75, 0.25, 0.5),
                    Point3::new(0.25, 0.75, 0.5),
                    Point3::new(0.75, 0.75, 0.5),
                ],
                metric: [1.0, 1.0, 1.0],
            },
            0,
        );
        let res4 = voronoi_cut(&cube, &cfg4, cx).expect("4-site cube split");
        assert_cut_invariants(&res4, true, "cube_4site");
        assert_eq!(res4.pieces.len(), 4);
        assert_eq!(res4.bonds.len(), 4);
        for p in &res4.pieces {
            assert!((p.volume_m3 - 0.25).abs() < 1e-13);
        }
        for bond in &res4.bonds {
            assert!(
                (bond.area_m2 - 0.5).abs() < 1e-12,
                "4-site bond expected 0.5, got {}",
                bond.area_m2
            );
        }

        // 8-site symmetric split (2x2x2 octants).
        let mut sites8 = Vec::with_capacity(8);
        for &x in &[0.25, 0.75] {
            for &y in &[0.25, 0.75] {
                for &z in &[0.25, 0.75] {
                    sites8.push(Point3::new(x, y, z));
                }
            }
        }
        let cfg8 = VoronoiCutConfig::new(
            FracturePattern::ExplicitSites {
                sites: sites8,
                metric: [1.0, 1.0, 1.0],
            },
            0,
        );
        let res8 = voronoi_cut(&cube, &cfg8, cx).expect("8-site cube split");
        assert_cut_invariants(&res8, true, "cube_8site");
        assert_eq!(res8.pieces.len(), 8);
        assert_eq!(res8.bonds.len(), 12);
        for p in &res8.pieces {
            assert!((p.volume_m3 - 0.125).abs() < 1e-13);
        }
        for bond in &res8.bonds {
            assert!(
                (bond.area_m2 - 0.25).abs() < 1e-12,
                "8-site bond expected 0.25, got {}",
                bond.area_m2
            );
        }
    });
}

#[test]
fn g1_coplanar_source_face_splits_both_orientations_and_hollow_pipe_slice() {
    with_cx(|cx| {
        // 1. Cube coplanar cut at x = 0.0: full cube on +x side, None on -x side.
        let cube = TaggedMesh::from_soup(&unit_cube());
        let p_x0 = CutPlane::from_unit_normal_offset(Vec3::new(1.0, 0.0, 0.0), 0.0);
        let (pos, neg) = split_mesh_by_plane(&cube, p_x0, cx).unwrap();
        let pos = pos.expect("pos side must keep full cube");
        assert!(neg.is_none(), "neg side must be empty");
        assert_closed_manifold(&pos, Some(2), "cube_coplanar_x0");
        assert!((pos.signed_volume() - 1.0).abs() < 1e-13);

        // 2. L-bracket foot-top coplanar cut at y = 0.4 (outward normal +y).
        let lbr = TaggedMesh::from_soup(&l_bracket());
        let p_y04 = CutPlane::from_unit_normal_offset(Vec3::new(0.0, 1.0, 0.0), 0.4);
        let (pos, neg) = split_mesh_by_plane(&lbr, p_y04, cx).unwrap();
        let pos = pos.expect("upper leg y >= 0.4");
        let neg = neg.expect("lower base y <= 0.4");
        assert_closed_manifold(&pos, Some(2), "lbr_coplanar_pos");
        assert_closed_manifold(&neg, Some(2), "lbr_coplanar_neg");
        assert!((pos.signed_volume() - (0.4 * 0.6 * 0.5)).abs() < 1e-12);
        assert!((neg.signed_volume() - (1.0 * 0.4 * 0.5)).abs() < 1e-12);

        // 3. Overhang L-bracket bottom-face coplanar cut at y = 0.6 (outward normal -y).
        let over = TaggedMesh::from_soup(&overhang_l_bracket());
        let p_y06 = CutPlane::from_unit_normal_offset(Vec3::new(0.0, 1.0, 0.0), 0.6);
        let (pos, neg) = split_mesh_by_plane(&over, p_y06, cx).unwrap();
        let pos = pos.expect("upper overhang y >= 0.6");
        let neg = neg.expect("lower leg y <= 0.6");
        assert_closed_manifold(&pos, Some(2), "overhang_coplanar_pos");
        assert_closed_manifold(&neg, Some(2), "overhang_coplanar_neg");
        assert!((pos.signed_volume() - (1.0 * 0.4 * 0.5)).abs() < 1e-12);
        assert!((neg.signed_volume() - (0.4 * 0.6 * 0.5)).abs() < 1e-12);

        // 4. Hollow pipe sliced horizontally at z = 0.5 (ring-with-hole planar cap!).
        let pipe = TaggedMesh::from_soup(&hollow_pipe(0.3, 0.5, 1.0, 32));
        let orig_v = pipe.signed_volume();
        let p_z05 = CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, 1.0), 0.5);
        let (top, bot) = split_mesh_by_plane(&pipe, p_z05, cx).unwrap();
        let top = top.expect("top half pipe");
        let bot = bot.expect("bottom half pipe");
        assert_closed_manifold(&top, Some(0), "pipe_top_half");
        assert_closed_manifold(&bot, Some(0), "pipe_bot_half");
        assert!((top.signed_volume() - 0.5 * orig_v).abs() < 1e-12);
        assert!((bot.signed_volume() - 0.5 * orig_v).abs() < 1e-12);
    });
}

#[test]
fn g1_subtract_convex_polyhedron_open_concave_crater() {
    // Punch an open pit `[0.25, 0.75] x [0.25, 0.75] x [0.5, 1.5]` out of unit cube `[0, 1]^3`.
    let cube = TaggedMesh::from_soup(&unit_cube());
    let crater_planes = [
        CutPlane::from_unit_normal_offset(Vec3::new(-1.0, 0.0, 0.0), -0.25), // x >= 0.25
        CutPlane::from_unit_normal_offset(Vec3::new(1.0, 0.0, 0.0), 0.75),   // x <= 0.75
        CutPlane::from_unit_normal_offset(Vec3::new(0.0, -1.0, 0.0), -0.25), // y >= 0.25
        CutPlane::from_unit_normal_offset(Vec3::new(0.0, 1.0, 0.0), 0.75),   // y <= 0.75
        CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, -1.0), -0.5),  // z >= 0.5
        CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, 1.0), 1.5),    // z <= 1.5
    ];

    with_cx(|cx| {
        let (core, remainders) = subtract_convex_polyhedron(&cube, &crater_planes, cx)
            .expect("subtract_convex_polyhedron must succeed");
        let core = core.expect("core must be non-empty");
        assert_eq!(remainders.len(), 1, "cratered cube must stay 1 connected shell");
        let shell = &remainders[0];

        assert_closed_manifold(&core, Some(2), "crater_core");
        assert_closed_manifold(shell, Some(2), "crater_concave_shell");
        assert!((core.signed_volume() - 0.125).abs() < 1e-12);
        assert!((shell.signed_volume() - 0.875).abs() < 1e-12);

        // Verify the crater cavity is genuinely open on `shell` and occupied on `core`.
        let cavity_pt = Point3::new(0.5, 0.5, 0.75);
        let w_core = winding_exact(&core.to_soup(), cavity_pt);
        let w_shell = winding_exact(&shell.to_soup(), cavity_pt);
        assert!((w_core - 1.0).abs() < 1e-9, "cavity point must be inside core");
        assert!(w_shell.abs() < 1e-9, "cavity point must be outside concave remainder");

        // Also test a diagonal/tilted crater box (non-axis-aligned T-junction rim resolution).
        let tilted_planes = [
            CutPlane::from_point_normal(Point3::new(0.75, 0.5, 0.75), Vec3::new(1.0, 1.0, 0.0)).unwrap(),
            CutPlane::from_point_normal(Point3::new(0.25, 0.5, 0.75), Vec3::new(-1.0, -1.0, 0.0)).unwrap(),
            CutPlane::from_point_normal(Point3::new(0.5, 0.75, 0.75), Vec3::new(-1.0, 1.0, 0.0)).unwrap(),
            CutPlane::from_point_normal(Point3::new(0.5, 0.25, 0.75), Vec3::new(1.0, -1.0, 0.0)).unwrap(),
            CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, -1.0), -0.45),
            CutPlane::from_unit_normal_offset(Vec3::new(0.0, 0.0, 1.0), 1.5),
        ];
        let (tcore, trems) = subtract_convex_polyhedron(&cube, &tilted_planes, cx).unwrap();
        let tcore = tcore.expect("tilted core");
        assert_eq!(trems.len(), 1);
        assert_closed_manifold(&tcore, Some(2), "tilted_core");
        assert_closed_manifold(&trems[0], Some(2), "tilted_shell");
        assert!(
            ((tcore.signed_volume() + trems[0].signed_volume()) - 1.0).abs() < 1e-11,
            "tilted crater volume must conserve to < 1e-11"
        );
    });
}

// ---------------------------------------------------------------------------
// G2: Non-Convex Disconnected Shards & Hierarchical Window >= 4x Speedup
// ---------------------------------------------------------------------------

#[test]
fn g2_nonconvex_notched_beam_disconnected_shard_policies() {
    let beam = notched_beam();
    // Place 2 sites along Y so the upper site (`y = 0.55`) spans BOTH arms on left/right
    // of the central notch (`x in [0.7, 1.3], y in [0.3, 0.6]`) — producing 2 disconnected
    // components inside site 1's single Voronoi cell!
    let pattern = FracturePattern::ExplicitSites {
        sites: vec![Point3::new(1.0, 0.15, 0.2), Point3::new(1.0, 0.55, 0.2)],
        metric: [1.0, 1.0, 1.0],
    };
    with_cx(|cx| {
        let cfg_split = VoronoiCutConfig {
            disconnected_policy: DisconnectedPiecePolicy::SplitIntoSeparatePieces,
            ..VoronoiCutConfig::new(pattern.clone(), 0)
        };
        let res = voronoi_cut(&beam, &cfg_split, cx).expect("split policy must succeed");
        assert_cut_invariants(&res, false, "notched_beam_split");
        assert_eq!(
            res.pieces.len(),
            3,
            "lower base + 2 disconnected upper notch arms = 3 pieces"
        );
        assert_eq!(res.bonds.len(), 2, "each upper arm bonds to the lower base");

        let cfg_refuse = VoronoiCutConfig {
            disconnected_policy: DisconnectedPiecePolicy::Refuse,
            ..VoronoiCutConfig::new(pattern, 0)
        };
        let err = voronoi_cut(&beam, &cfg_refuse, cx)
            .expect_err("Refuse policy must reject disconnected shard");
        assert!(
            matches!(
                err,
                VoronoiCutError::DisconnectedShard {
                    site_id: 1,
                    component_count: 2
                }
            ),
            "unexpected error: {err:?}"
        );
    });
}

#[test]
fn g2_hierarchical_window_subdivision_achieves_at_least_4x_speedup_on_10k_tri_200_cells() {
    // 29 x 29 x 2 x 6 = 10,092 triangles on a closed unit cube.
    let mesh_10k = subdivided_cube(29);
    assert!(mesh_10k.triangles.len() >= 10_000);

    let cfg_windowed = VoronoiCutConfig {
        use_hierarchical_windows: true,
        ..VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 200 }, 2026)
    };
    let cfg_flat = VoronoiCutConfig {
        use_hierarchical_windows: false,
        ..VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 200 }, 2026)
    };

    with_cx(|cx| {
        let res_win = voronoi_cut(&mesh_10k, &cfg_windowed, cx).expect("windowed 10k cut");
        let res_flat = voronoi_cut(&mesh_10k, &cfg_flat, cx).expect("unwindowed 10k cut");

        assert!(
            res_win.receipt.window_clips_performed > 0,
            "hierarchical mode must perform window clips"
        );
        assert_eq!(res_flat.receipt.window_clips_performed, 0);
        assert_eq!(res_win.pieces.len(), res_flat.pieces.len());
        assert_eq!(res_win.bonds.len(), res_flat.bonds.len());
        assert!(res_win.receipt.volume_rel_error <= 1e-9);
        assert!(res_flat.receipt.volume_rel_error <= 1e-9);
        assert!(
            (res_win.receipt.total_bond_area_m2 - res_flat.receipt.total_bond_area_m2).abs() < 1e-9
        );

        let work_ratio = (res_flat.receipt.clip_face_tests as f64)
            / (res_win.receipt.clip_face_tests.max(1) as f64);
        assert!(
            work_ratio >= 4.0,
            "expected >= 4.0x hierarchical window face-clip work reduction on 10k-tri/200-cell cut, got {work_ratio:.2}x (windowed_face_clips={}, flat_face_clips={})",
            res_win.receipt.clip_face_tests,
            res_flat.receipt.clip_face_tests
        );
    });
}

// ---------------------------------------------------------------------------
// G3: Metamorphic Scaling & Large Rigid Translation Invariance
// ---------------------------------------------------------------------------

#[test]
fn g3_metamorphic_uniform_scaling_and_rigid_translation() {
    let base_mesh = l_bracket();
    let base_sites = vec![
        Point3::new(0.2, 0.2, 0.25),
        Point3::new(0.8, 0.2, 0.25),
        Point3::new(0.2, 0.8, 0.25),
        Point3::new(0.15, 0.55, 0.1),
        Point3::new(0.65, 0.18, 0.4),
        Point3::new(0.25, 0.82, 0.42),
    ];
    let scale = 3.5;
    let shift = Vec3::new(12_345.5, -67_890.25, 42_000.125);

    let xform_pt = |p: Point3| Point3::new(p.x * scale + shift.x, p.y * scale + shift.y, p.z * scale + shift.z);
    let xform_mesh = Soup {
        positions: base_mesh.positions.iter().copied().map(xform_pt).collect(),
        triangles: base_mesh.triangles.clone(),
    };
    let xform_sites: Vec<Point3> = base_sites.iter().copied().map(xform_pt).collect();

    with_cx(|cx| {
        let res_base = voronoi_cut(
            &base_mesh,
            &VoronoiCutConfig::new(
                FracturePattern::ExplicitSites {
                    sites: base_sites,
                    metric: [1.0, 1.0, 1.0],
                },
                0,
            ),
            cx,
        )
        .expect("base cut");
        let res_xform = voronoi_cut(
            &xform_mesh,
            &VoronoiCutConfig::new(
                FracturePattern::ExplicitSites {
                    sites: xform_sites,
                    metric: [1.0, 1.0, 1.0],
                },
                0,
            ),
            cx,
        )
        .expect("transformed cut");

        assert_cut_invariants(&res_base, false, "g3_base");
        assert_cut_invariants(&res_xform, false, "g3_xform");
        assert_eq!(res_base.pieces.len(), res_xform.pieces.len());
        assert_eq!(res_base.bonds.len(), res_xform.bonds.len());

        let s3 = scale * scale * scale;
        let s2 = scale * scale;
        for (pb, px) in res_base.pieces.iter().zip(res_xform.pieces.iter()) {
            assert_eq!(pb.site_id, px.site_id);
            let rel = (px.volume_m3 - pb.volume_m3 * s3).abs() / (pb.volume_m3 * s3);
            assert!(rel < 1e-9, "volume scaling mismatch: rel={rel:e}");
        }
        for (bb, bx) in res_base.bonds.iter().zip(res_xform.bonds.iter()) {
            assert_eq!((bb.piece_a, bb.piece_b), (bx.piece_a, bx.piece_b));
            let rel = (bx.area_m2 - bb.area_m2 * s2).abs() / (bb.area_m2 * s2);
            assert!(rel < 1e-9, "bond area scaling mismatch: rel={rel:e}");
        }
    });
}

// ---------------------------------------------------------------------------
// G4: Budgets, Refusals, and Cooperative Cancellation
// ---------------------------------------------------------------------------

#[test]
fn g4_budgets_malformed_inputs_and_cancellation_refuse_cleanly() {
    let cube = unit_cube();

    with_cx(|cx| {
        // 1. Site count < 2.
        let err = voronoi_cut(
            &cube,
            &VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 1 }, 1),
            cx,
        )
        .unwrap_err();
        assert!(matches!(err, VoronoiCutError::InvalidSiteCount { count: 1, .. }));

        // 2. Site count exceeds budget.max_sites.
        let mut cfg = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 25 }, 1);
        cfg.budget.max_sites = 10;
        let err = voronoi_cut(&cube, &cfg, cx).unwrap_err();
        assert!(matches!(
            err,
            VoronoiCutError::BudgetExceeded {
                resource: "max_sites",
                limit: 10,
                observed: 25
            }
        ));

        // 3. Tight max_output_triangles budget refuses cleanly.
        let mut cfg_tri = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 20 }, 1);
        cfg_tri.budget.max_output_triangles = 50;
        let err = voronoi_cut(&cube, &cfg_tri, cx).unwrap_err();
        assert!(matches!(
            err,
            VoronoiCutError::BudgetExceeded {
                resource: "max_output_triangles",
                ..
            }
        ));

        // 4. Duplicate metric-projected explicit sites refuse cleanly.
        let cfg_dup = VoronoiCutConfig::new(
            FracturePattern::ExplicitSites {
                sites: vec![Point3::new(0.25, 0.5, 0.1), Point3::new(0.25, 0.5, 0.9)],
                metric: [1.0, 1.0, 0.0], // z metric is 0 => coincident under metric!
            },
            0,
        );
        let err = voronoi_cut(&cube, &cfg_dup, cx).unwrap_err();
        assert!(matches!(
            err,
            VoronoiCutError::DuplicateMetricSites {
                first: 0,
                second: 1
            }
        ));

        // 5. Open mesh (cube missing one triangle) refuses with OpenSource.
        let mut open_cube = cube.clone();
        open_cube.triangles.pop();
        let err = voronoi_cut(
            &open_cube,
            &VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 4 }, 1),
            cx,
        )
        .unwrap_err();
        assert!(matches!(err, VoronoiCutError::OpenSource { .. }));

        // 6. Inverted mesh (negative volume) refuses with NonPositiveVolume.
        let mut inv_cube = cube.clone();
        for t in &mut inv_cube.triangles {
            t.swap(1, 2);
        }
        let err = voronoi_cut(
            &inv_cube,
            &VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 4 }, 1),
            cx,
        )
        .unwrap_err();
        assert!(matches!(err, VoronoiCutError::NonPositiveVolume { .. }));

        // 7. Disconnected source mesh (two disjoint cubes) refuses with DisconnectedSource.
        let c2 = shapes::cube(Point3::new(5.0, 0.0, 0.0), 0.5);
        let base_v = cube.positions.len() as u32;
        let mut two_cubes = cube.clone();
        two_cubes.positions.extend(c2.positions);
        two_cubes
            .triangles
            .extend(c2.triangles.iter().map(|t| [t[0] + base_v, t[1] + base_v, t[2] + base_v]));
        let err = voronoi_cut(
            &two_cubes,
            &VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 4 }, 1),
            cx,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            VoronoiCutError::DisconnectedSource { component_count: 2 }
        ));

        // 8. Non-finite vertex refuses cleanly.
        let mut nan_cube = cube.clone();
        nan_cube.positions[0].x = f64::NAN;
        let err = voronoi_cut(
            &nan_cube,
            &VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 4 }, 1),
            cx,
        )
        .unwrap_err();
        assert!(matches!(err, VoronoiCutError::InvalidMesh(_)));
    });

    // 9. Pre-cancelled Cx returns Cancelled immediately.
    let gate = CancelGate::new();
    gate.request();
    with_gate_cx(&gate, |cx| {
        let err = voronoi_cut(
            &cube,
            &VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 10 }, 1),
            cx,
        )
        .unwrap_err();
        assert_eq!(err, VoronoiCutError::Cancelled);

        let tagged = TaggedMesh::from_soup(&cube);
        let plane = CutPlane::from_unit_normal_offset(Vec3::new(1.0, 0.0, 0.0), 0.5);
        assert_eq!(
            clip_mesh_by_plane(&tagged, plane, cx).unwrap_err(),
            VoronoiCutError::Cancelled
        );
    });
}

// ---------------------------------------------------------------------------
// G5: Bitwise Determinism
// ---------------------------------------------------------------------------

#[test]
fn g5_bitwise_determinism_across_repeated_runs() {
    let cube = unit_cube();
    let pane = thin_glass_pane();
    let patterns = [
        (&cube, FracturePattern::Isotropic { site_count: 32 }, 9991u64),
        (
            &cube,
            FracturePattern::anisotropic_grain_default(32, Axis::Y),
            9992u64,
        ),
        (
            &pane,
            FracturePattern::through_pane_radial_default(32, Axis::Z),
            9993u64,
        ),
    ];

    with_cx(|cx| {
        for (mesh, pattern, seed) in patterns {
            let cfg = VoronoiCutConfig::new(pattern, seed);
            let a = voronoi_cut(mesh, &cfg, cx).unwrap();
            let b = voronoi_cut(mesh, &cfg, cx).unwrap();
            assert_eq!(a.pieces.len(), b.pieces.len());
            assert_eq!(a.bonds.len(), b.bonds.len());
            for (pa, pb) in a.pieces.iter().zip(b.pieces.iter()) {
                assert_eq!(pa.piece_id, pb.piece_id);
                assert_eq!(pa.site_id, pb.site_id);
                assert_eq!(pa.component_id, pb.component_id);
                assert_eq!(pa.mesh.positions.len(), pb.mesh.positions.len());
                for (va, vb) in pa.mesh.positions.iter().zip(pb.mesh.positions.iter()) {
                    assert_eq!(va.x.to_bits(), vb.x.to_bits());
                    assert_eq!(va.y.to_bits(), vb.y.to_bits());
                    assert_eq!(va.z.to_bits(), vb.z.to_bits());
                }
                assert_eq!(pa.mesh.triangles, pb.mesh.triangles);
                assert_eq!(pa.mesh.source_face, pb.mesh.source_face);
                assert_eq!(pa.volume_m3.to_bits(), pb.volume_m3.to_bits());
            }
            for (ba, bb) in a.bonds.iter().zip(b.bonds.iter()) {
                assert_eq!((ba.piece_a, ba.piece_b), (bb.piece_a, bb.piece_b));
                assert_eq!(ba.area_m2.to_bits(), bb.area_m2.to_bits());
                assert_eq!(ba.anchor_m.x.to_bits(), bb.anchor_m.x.to_bits());
                assert_eq!(ba.anchor_m.y.to_bits(), bb.anchor_m.y.to_bits());
                assert_eq!(ba.anchor_m.z.to_bits(), bb.anchor_m.z.to_bits());
                assert_eq!(ba.normal.x.to_bits(), bb.normal.x.to_bits());
                assert_eq!(ba.normal.y.to_bits(), bb.normal.y.to_bits());
                assert_eq!(ba.normal.z.to_bits(), bb.normal.z.to_bits());
            }
        }
    });
}
