//! Conformance tests for `fs_rep_sdf::octree_sdf` (bead `frankensim-mujoco-robotics-k6d9k.41`).
//!
//! Covers:
//! - G0: `C^0` continuity across octree level transitions (both 2:1 balanced and unbalanced)
//!   and across the padded root AABB boundary;
//! - G1: Concave peg-in-hole (square-ring block) and U-bracket signed-distance accuracy
//!   (positive inside open cavities, negative inside solid walls);
//! - G0: Exact analytic trilinear gradient inside root AABB and central FD gradient outside;
//! - G5: Bit-exact build and query determinism;
//! - Typed admission refusals on malformed meshes and invalid configs.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use fs_rep_sdf::octree_sdf::{
    OCTREE_SDF_MAX_ALLOWED_DEPTH, OctreeSdf, OctreeSdfConfig, OctreeSdfError, TriangleBvh,
};

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Verifies every directed half-edge has exactly one opposite twin (watertight closed
/// orientable 2-manifold) and returns the signed volume.
fn assert_watertight_manifold(verts: &[[f64; 3]], tris: &[[usize; 3]]) -> f64 {
    let mut half_edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut vol6 = 0.0;
    for &[i0, i1, i2] in tris {
        for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
            *half_edges.entry((u, v)).or_insert(0) += 1;
        }
        vol6 += dot3(verts[i0], cross3(verts[i1], verts[i2]));
    }
    for (&(u, v), &count) in &half_edges {
        assert_eq!(count, 1, "duplicate directed half-edge ({u}, {v})");
        assert_eq!(
            half_edges.get(&(v, u)).copied().unwrap_or(0),
            1,
            "missing opposite half-edge ({v}, {u})"
        );
    }
    vol6 / 6.0
}

/// Watertight CCW axis-aligned box `[-hx, hx] x [-hy, hy] x [-hz, hz]`.
fn make_box_mesh(hx: f64, hy: f64, hz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let verts = vec![
        [-hx, -hy, -hz], // 0
        [hx, -hy, -hz],  // 1
        [hx, hy, -hz],   // 2
        [-hx, hy, -hz],  // 3
        [-hx, -hy, hz],  // 4
        [hx, -hy, hz],   // 5
        [hx, hy, hz],    // 6
        [-hx, hy, hz],   // 7
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2], // -z
        [4, 5, 6],
        [4, 6, 7], // +z
        [0, 1, 5],
        [0, 5, 4], // -y
        [2, 3, 7],
        [2, 7, 6], // +y
        [0, 4, 7],
        [0, 7, 3], // -x
        [1, 2, 6],
        [1, 6, 5], // +x
    ];
    (verts, tris)
}

/// Watertight closed-manifold square-ring block (through-hole peg-in-hole cavity):
/// outer `[-outer, outer]^2`, inner hole `[-inner, inner]^2`, height `[-hz, hz]`.
fn make_square_hole_block(outer: f64, inner: f64, hz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let ring = |r: f64| [[-r, -r], [r, -r], [r, r], [-r, r]];
    let ob = ring(outer);
    let ib = ring(inner);
    let mut verts = Vec::with_capacity(16);
    for [x, y] in ob {
        verts.push([x, y, -hz]); // 0..4: outer bottom
    }
    for [x, y] in ib {
        verts.push([x, y, -hz]); // 4..8: inner bottom
    }
    for [x, y] in ob {
        verts.push([x, y, hz]); // 8..12: outer top
    }
    for [x, y] in ib {
        verts.push([x, y, hz]); // 12..16: inner top
    }

    let mut tris = Vec::with_capacity(32);
    for i in 0..4usize {
        let j = (i + 1) % 4;
        let ob0 = i;
        let ob1 = j;
        let ib0 = 4 + i;
        let ib1 = 4 + j;
        let ot0 = 8 + i;
        let ot1 = 8 + j;
        let it0 = 12 + i;
        let it1 = 12 + j;

        // Outer side walls (outward normal away from origin).
        tris.push([ob0, ob1, ot1]);
        tris.push([ob0, ot1, ot0]);
        // Inner cavity walls (outward normal pointing INTO the hole).
        tris.push([ib0, it1, ib1]);
        tris.push([ib0, it0, it1]);
        // Top annulus (+z normal).
        tris.push([ot0, ot1, it1]);
        tris.push([ot0, it1, it0]);
        // Bottom annulus (-z normal).
        tris.push([ob0, ib1, ob1]);
        tris.push([ob0, ib0, ib1]);
    }
    (verts, tris)
}

/// Watertight extruded U-bracket:
/// outer `[-0.4, 0.4] x [-0.4, 0.4]`, open concave slot `(-0.15, 0.15) x (-0.15, 0.4]`.
fn make_u_bracket_mesh(hz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let poly: [[f64; 2]; 8] = [
        [-0.40, -0.40], // 0
        [0.40, -0.40],  // 1
        [0.40, 0.40],   // 2
        [0.15, 0.40],   // 3
        [0.15, -0.15],  // 4
        [-0.15, -0.15], // 5
        [-0.15, 0.40],  // 6
        [-0.40, 0.40],  // 7
    ];
    let mut verts = Vec::with_capacity(16);
    for [x, y] in poly {
        verts.push([x, y, -hz]); // 0..8 bottom
    }
    for [x, y] in poly {
        verts.push([x, y, hz]); // 8..16 top
    }

    let cap_tris = [
        [0usize, 1, 4],
        [0, 4, 5],
        [1, 2, 3],
        [1, 3, 4],
        [0, 5, 6],
        [0, 6, 7],
    ];
    let mut tris = Vec::with_capacity(28);
    for [a, b, c] in cap_tris {
        // Top (+z normal).
        tris.push([8 + a, 8 + b, 8 + c]);
        // Bottom (-z normal).
        tris.push([a, c, b]);
    }
    for i in 0..8usize {
        let j = (i + 1) % 8;
        tris.push([i, j, 8 + j]);
        tris.push([i, 8 + j, 8 + i]);
    }
    (verts, tris)
}

#[test]
fn g0_octree_sdf_c0_continuity_across_level_transitions() {
    let (verts, tris) = make_box_mesh(0.35, 0.25, 0.40);
    let vol = assert_watertight_manifold(&verts, &tris);
    assert!((vol - 0.28).abs() < 1.0e-12);

    // Verify both 2:1 balanced (default) and unbalanced modes achieve strict C^0 continuity.
    for balance in [true, false] {
        let config = OctreeSdfConfig {
            max_depth: 4,
            aabb_padding_factor: 1.1,
            max_nodes: 65_536,
            balance_2_to_1: balance,
            exterior_fd_eps: 1.0e-8,
        };
        let oct = OctreeSdf::from_triangle_mesh(&verts, &tris, config).expect("octree build");
        let stats = oct.stats();
        assert!(
            stats.min_leaf_depth < stats.max_leaf_depth,
            "expected adaptive depth variation (balance={balance}), got {stats:?}"
        );
        assert!(
            stats.hanging_vertex_count > 0,
            "expected hanging vertices to be constrained (balance={balance}), got {stats:?}"
        );

        let (rmin, rmax) = oct.root_aabb();
        let full = [rmax[0] - rmin[0], rmax[1] - rmin[1], rmax[2] - rmin[2]];
        let inv_n = 1.0 / f64::from(oct.grid_resolution());
        let eps = 1.0e-9;

        let mut transitions_checked = 0usize;
        let mut max_jump = 0.0f64;

        for node in oct.nodes() {
            if !node.is_leaf() {
                continue;
            }
            let step = 1u32 << (config.max_depth - node.depth);
            for axis in 0..3usize {
                for side in [0u32, step] {
                    let g_axis = node.origin[axis] + side;
                    if g_axis == 0 || g_axis == oct.grid_resolution() {
                        continue;
                    }
                    let face_coord = rmin[axis] + f64::from(g_axis) * inv_n * full[axis];
                    let a1 = (axis + 1) % 3;
                    let a2 = (axis + 2) % 3;
                    for &s1 in &[0.13, 0.37, 0.50, 0.79] {
                        for &s2 in &[0.19, 0.50, 0.67, 0.88] {
                            let mut p_minus = [0.0; 3];
                            let mut p_plus = [0.0; 3];
                            p_minus[axis] = face_coord - eps;
                            p_plus[axis] = face_coord + eps;
                            let c1 = rmin[a1]
                                + (f64::from(node.origin[a1]) + s1 * f64::from(step))
                                    * inv_n
                                    * full[a1];
                            let c2 = rmin[a2]
                                + (f64::from(node.origin[a2]) + s2 * f64::from(step))
                                    * inv_n
                                    * full[a2];
                            p_minus[a1] = c1;
                            p_plus[a1] = c1;
                            p_minus[a2] = c2;
                            p_plus[a2] = c2;

                            let d_minus = oct.leaf_depth_at(p_minus);
                            let d_plus = oct.leaf_depth_at(p_plus);
                            if d_minus != d_plus {
                                transitions_checked += 1;
                                let jump = (oct.distance(p_plus) - oct.distance(p_minus)).abs();
                                if jump > max_jump {
                                    max_jump = jump;
                                }
                            }
                        }
                    }
                }
            }
        }

        assert!(
            transitions_checked > 50,
            "expected > 50 cross-level face probes (balance={balance}), got {transitions_checked}"
        );
        // Lipschitz-1 distance across 2*eps = 2e-9 must have jump << 1e-7 (no crack!).
        assert!(
            max_jump < 1.0e-7,
            "C^0 crack detected across octree level transition (balance={balance}): max_jump = {max_jump:.3e}"
        );

        // Also check continuity across the padded root AABB boundary itself.
        let p_in = [rmax[0] - eps, 0.05, -0.07];
        let p_out = [rmax[0] + eps, 0.05, -0.07];
        let bnd_jump = (oct.distance(p_out) - oct.distance(p_in)).abs();
        assert!(
            bnd_jump < 1.0e-7,
            "discontinuity across root AABB boundary: {bnd_jump:.3e}"
        );
    }
}

#[test]
fn g1_concave_peg_in_hole_and_u_bracket_signed_distance() {
    // 1. Peg-in-hole square-ring block: outer 0.40, inner hole 0.18, half-height 0.25.
    let (hole_v, hole_t) = make_square_hole_block(0.40, 0.18, 0.25);
    let hole_vol = assert_watertight_manifold(&hole_v, &hole_t);
    let expected_vol = ((0.80 * 0.80) - (0.36 * 0.36)) * 0.50;
    assert!((hole_vol - expected_vol).abs() < 1.0e-12);

    let cfg = OctreeSdfConfig {
        max_depth: 5,
        ..OctreeSdfConfig::default()
    };
    let hole_bvh = TriangleBvh::from_mesh(&hole_v, &hole_t).expect("hole bvh");
    let hole_oct = OctreeSdf::from_bvh(&hole_bvh, cfg).expect("hole octree");

    // Verify 1.1x symmetric padding around origin.
    let rh = hole_oct.root_half_extents();
    assert!((rh[0] - 0.44).abs() < 1.0e-12);
    assert!((rh[1] - 0.44).abs() < 1.0e-12);
    assert!((rh[2] - 0.275).abs() < 1.0e-12);

    // Center of inner cavity must be POSITIVE (~+0.18 m to inner walls).
    let d_center_exact = hole_bvh.signed_distance([0.0, 0.0, 0.0]);
    let d_center_oct = hole_oct.distance([0.0, 0.0, 0.0]);
    assert!((d_center_exact - 0.18).abs() < 1.0e-12);
    assert!(
        d_center_oct > 0.12,
        "center of hole must be positive, got {d_center_oct}"
    );

    // Near inner cavity wall (+x = 0.15 -> 0.03 m outside wall, inside hole).
    let d_near_hole = hole_oct.distance([0.15, 0.0, 0.0]);
    assert!(
        (d_near_hole - 0.03).abs() < 0.015,
        "expected ~+0.03 inside cavity near wall, got {d_near_hole}"
    );

    // Near inner cavity wall (solid side, +x = 0.21 -> -0.03 m inside refined surface leaf).
    let d_near_solid = hole_oct.distance([0.21, 0.0, 0.0]);
    assert!(
        (d_near_solid + 0.03).abs() < 0.005,
        "expected ~-0.03 inside wall near cavity surface, got {d_near_solid}"
    );

    // Deep inside solid ring wall on the exact medial ridge (+x = 0.29 -> exact -0.11 m;
    // surface-refined octree leaves straddling the ridge stay coarse and safely negative).
    let d_solid_exact = hole_bvh.signed_distance([0.29, 0.0, 0.0]);
    let d_solid_oct = hole_oct.distance([0.29, 0.0, 0.0]);
    assert!((d_solid_exact + 0.11).abs() < 1.0e-12);
    assert!(
        d_solid_oct < -0.07 && (d_solid_oct + 0.11).abs() < 0.035,
        "expected safely negative value near medial ridge (-0.11 exact), got {d_solid_oct}"
    );

    // Diagonally inside solid past concave corner (0.24, 0.24, 0.0): tests edge pseudonormal!
    let d_corner_solid = hole_bvh.signed_distance([0.24, 0.24, 0.0]);
    let expected_corner = -((0.06f64 * 0.06 + 0.06 * 0.06).sqrt());
    assert!(
        (d_corner_solid - expected_corner).abs() < 1.0e-12,
        "concave edge pseudonormal failed: got {d_corner_solid}, expected {expected_corner}"
    );
    assert!(hole_oct.distance([0.24, 0.24, 0.0]) < -0.05);

    // Outside padded root AABB (box_projection path).
    let d_far = hole_oct.distance([1.0, 0.0, 0.0]);
    assert!(
        d_far > 0.55 && d_far < 0.65,
        "unexpected exterior distance {d_far}"
    );

    // 2. Concave U-bracket: open slot (-0.15, 0.15) x (-0.15, 0.40).
    let (u_v, u_t) = make_u_bracket_mesh(0.20);
    let u_vol = assert_watertight_manifold(&u_v, &u_t);
    assert!((u_vol - 0.475 * 0.40).abs() < 1.0e-12);

    let u_bvh = TriangleBvh::from_mesh(&u_v, &u_t).expect("u bvh");
    let u_oct = OctreeSdf::from_bvh(&u_bvh, cfg).expect("u octree");

    // Open slot center (0.0, 0.15, 0.0): +0.15 m from left/right arm walls.
    assert!((u_bvh.signed_distance([0.0, 0.15, 0.0]) - 0.15).abs() < 1.0e-12);
    assert!(
        (u_oct.distance([0.0, 0.15, 0.0]) - 0.15).abs() < 0.02,
        "slot center got {}",
        u_oct.distance([0.0, 0.15, 0.0])
    );
    // Close to slot floor (0.0, -0.10, 0.0): +0.05 m above y = -0.15.
    assert!((u_bvh.signed_distance([0.0, -0.10, 0.0]) - 0.05).abs() < 1.0e-12);
    assert!(
        (u_oct.distance([0.0, -0.10, 0.0]) - 0.05).abs() < 0.015,
        "near slot floor got {}",
        u_oct.distance([0.0, -0.10, 0.0])
    );
    // Inside left arm near inner slot wall (-0.18, 0.10, 0.0 -> -0.03 m) and on medial ridge (-0.275).
    assert!(
        (u_oct.distance([-0.18, 0.10, 0.0]) + 0.03).abs() < 0.005,
        "near arm inner wall got {}",
        u_oct.distance([-0.18, 0.10, 0.0])
    );
    assert!((u_bvh.signed_distance([-0.275, 0.10, 0.0]) + 0.125).abs() < 1.0e-12);
    assert!(
        u_oct.distance([-0.275, 0.10, 0.0]) < -0.06,
        "arm medial ridge got {}",
        u_oct.distance([-0.275, 0.10, 0.0])
    );
    // Inside solid base on medial ridge (0.0, -0.275, 0.0 -> -0.125 m exact).
    assert!((u_bvh.signed_distance([0.0, -0.275, 0.0]) + 0.125).abs() < 1.0e-12);
    assert!(
        u_oct.distance([0.0, -0.275, 0.0]) < -0.06,
        "base medial ridge got {}",
        u_oct.distance([0.0, -0.275, 0.0])
    );
}

#[test]
fn g0_analytic_trilinear_gradient_matches_central_fd() {
    let (verts, tris) = make_box_mesh(0.30, 0.25, 0.20);
    let oct = OctreeSdf::from_triangle_mesh(
        &verts,
        &tris,
        OctreeSdfConfig {
            max_depth: 4,
            ..OctreeSdfConfig::default()
        },
    )
    .expect("octree");

    // Pick interior leaf points off cell faces, plus exterior box_projection points.
    let probes = [
        [0.213, 0.071, -0.043],
        [-0.291, 0.117, 0.063],
        [0.083, -0.241, 0.097],
        [0.017, 0.029, 0.193],
        [0.58, -0.11, 0.04], // exterior face region
        [0.52, 0.47, -0.41], // exterior corner region
        [-0.49, 0.03, 0.39], // exterior edge region
    ];
    let h = 1.0e-7;
    for p in probes {
        let (d, g) = oct.distance_and_gradient(p);
        assert_eq!(d.to_bits(), oct.distance(p).to_bits());
        assert_eq!(g[0].to_bits(), oct.gradient(p)[0].to_bits());
        for k in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[k] += h;
            pm[k] -= h;
            let fd = (oct.distance(pp) - oct.distance(pm)) / (2.0 * h);
            let err = (g[k] - fd).abs();
            assert!(
                err < 1.0e-6,
                "gradient mismatch at {p:?} axis {k}: analytic={}, fd={fd}, err={err:.3e}",
                g[k]
            );
        }
    }
}

#[test]
fn g5_octree_sdf_build_and_query_determinism() {
    let (verts, tris) = make_u_bracket_mesh(0.18);
    let cfg = OctreeSdfConfig {
        max_depth: 4,
        ..OctreeSdfConfig::default()
    };
    let a = OctreeSdf::from_triangle_mesh(&verts, &tris, cfg).expect("build a");
    let b = OctreeSdf::from_triangle_mesh(&verts, &tris, cfg).expect("build b");

    assert_eq!(a.stats(), b.stats());
    assert_eq!(a.nodes(), b.nodes());
    assert_eq!(a.vertex_values().len(), b.vertex_values().len());
    for (va, vb) in a.vertex_values().iter().zip(b.vertex_values().iter()) {
        assert_eq!(va.to_bits(), vb.to_bits());
    }

    let queries = [
        [0.0, 0.1, 0.0],
        [-0.25, -0.25, 0.05],
        [0.14, -0.12, -0.07],
        [0.9, -0.7, 0.5],
    ];
    for q in queries {
        let (da, ga) = a.distance_and_gradient(q);
        let (db, gb) = b.distance_and_gradient(q);
        assert_eq!(da.to_bits(), db.to_bits());
        for k in 0..3 {
            assert_eq!(ga[k].to_bits(), gb[k].to_bits());
        }
    }
}

#[test]
fn octree_sdf_refuses_invalid_inputs() {
    assert_eq!(
        OctreeSdf::from_triangle_mesh(&[], &[], OctreeSdfConfig::default()).unwrap_err(),
        OctreeSdfError::EmptyMesh
    );

    let bad_verts = [[0.0, f64::NAN, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    assert_eq!(
        OctreeSdf::from_triangle_mesh(&bad_verts, &[[0, 1, 2]], OctreeSdfConfig::default())
            .unwrap_err(),
        OctreeSdfError::NonFiniteVertex { index: 0 }
    );

    let ok_verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    assert_eq!(
        OctreeSdf::from_triangle_mesh(&ok_verts, &[[0, 1, 9]], OctreeSdfConfig::default())
            .unwrap_err(),
        OctreeSdfError::VertexIndexOutOfBounds {
            triangle: 0,
            corner: 2,
            index: 9,
            vertex_count: 3,
        }
    );

    let deg_verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    assert_eq!(
        OctreeSdf::from_triangle_mesh(&deg_verts, &[[0, 1, 2]], OctreeSdfConfig::default())
            .unwrap_err(),
        OctreeSdfError::AllTrianglesDegenerate
    );

    let (bv, bt) = make_box_mesh(0.2, 0.2, 0.2);
    assert!(matches!(
        OctreeSdf::from_triangle_mesh(
            &bv,
            &bt,
            OctreeSdfConfig {
                max_depth: OCTREE_SDF_MAX_ALLOWED_DEPTH + 1,
                ..OctreeSdfConfig::default()
            }
        ),
        Err(OctreeSdfError::InvalidConfig { .. })
    ));
    assert!(matches!(
        OctreeSdf::from_triangle_mesh(
            &bv,
            &bt,
            OctreeSdfConfig {
                aabb_padding_factor: 0.9,
                ..OctreeSdfConfig::default()
            }
        ),
        Err(OctreeSdfError::InvalidConfig { .. })
    ));
    assert!(matches!(
        OctreeSdf::from_triangle_mesh(
            &bv,
            &bt,
            OctreeSdfConfig {
                max_depth: 4,
                max_nodes: 5,
                ..OctreeSdfConfig::default()
            }
        ),
        Err(OctreeSdfError::NodeBudgetExceeded { max_nodes: 5 })
    ));
}
