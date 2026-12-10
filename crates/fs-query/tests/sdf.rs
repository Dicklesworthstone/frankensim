//! Conformance tests for `fs_query::sdf` (bead `frankensim-mujoco-robotics-k6d9k.41`).
//!
//! Covers:
//! - Analytic SDF values and analytic gradients vs central FD for `Plane`, `Sphere`,
//!   `Capsule`, `Cylinder`, `Ellipsoid` (IQ `k0 * (k0 - 1) / k1`), and exterior `Box`;
//! - Smoothness of MuJoCo `radialField3d` inside `Box` across diagonal medial planes
//!   (where exact box gradient jumps by `90°`);
//! - Composite operators `Single`, `Intersection`, `Midsurface`, and `Collision`
//!   under rotated and translated relative poses;
//! - Re-exported `fs_query::sdf::octree_sdf` interoperability and `halton` bounds.

#![forbid(unsafe_code)]

use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_query::sdf::octree_sdf::{OctreeSdf, OctreeSdfConfig};
use fs_query::sdf::{
    CompositeSdf, CompositeSdfOp, ParametricSdf, PosedSdf, SdfGeometry, box_distance_exact,
    box_gradient_exact, halton, primitive_distance, primitive_gradient,
};

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn central_fd(f: impl Fn([f64; 3]) -> f64, p: [f64; 3], h: f64) -> [f64; 3] {
    let inv = 0.5 / h;
    [
        (f([p[0] + h, p[1], p[2]]) - f([p[0] - h, p[1], p[2]])) * inv,
        (f([p[0], p[1] + h, p[2]]) - f([p[0], p[1] - h, p[2]])) * inv,
        (f([p[0], p[1], p[2] + h]) - f([p[0], p[1], p[2] - h])) * inv,
    ]
}

#[test]
fn analytic_primitive_distances_and_gradients_match_central_fd() {
    let h = 1.0e-7;

    let cases: &[(ColliderShape, &[[f64; 3]])] = &[
        (
            ColliderShape::Plane,
            &[[0.0, 0.0, 0.25], [1.2, -3.4, -0.17], [0.5, 0.5, 0.0]],
        ),
        (
            ColliderShape::Sphere { radius: 0.45 },
            &[[0.3, -0.2, 0.1], [0.7, 0.4, -0.5], [-0.15, 0.05, 0.22]],
        ),
        (
            ColliderShape::Capsule {
                radius: 0.20,
                half_length: 0.50,
            },
            &[
                [0.35, -0.15, 0.10],  // barrel exterior
                [0.08, -0.06, -0.20], // barrel interior
                [0.12, 0.09, 0.85],   // top cap exterior
                [-0.05, 0.04, -0.61], // bottom cap interior
            ],
        ),
        (
            ColliderShape::Cylinder {
                radius: 0.30,
                half_length: 0.40,
            },
            &[
                [0.50, -0.20, 0.10],  // barrel exterior
                [0.10, 0.05, 0.65],   // cap exterior
                [0.45, 0.30, -0.58],  // rim corner exterior
                [0.24, -0.10, 0.05],  // interior radial-dominant
                [0.04, -0.03, -0.35], // interior cap-dominant
            ],
        ),
        (
            ColliderShape::Ellipsoid {
                radii: [0.60, 0.35, 0.25],
            },
            &[
                [0.90, -0.25, 0.18], // exterior
                [0.25, 0.12, -0.09], // interior
                [-0.55, 0.14, 0.07], // near surface
                [0.60, 0.0, 0.0],    // on +x pole
            ],
        ),
        (
            ColliderShape::Box {
                half_extents: [0.50, 0.35, 0.25],
            },
            &[
                [0.72, 0.10, -0.05],  // exterior face
                [0.64, -0.49, 0.04],  // exterior edge
                [-0.62, 0.48, -0.41], // exterior corner
            ],
        ),
    ];

    for (shape, points) in cases {
        for &p in *points {
            let g = primitive_gradient(shape, p);
            let fd = central_fd(|q| primitive_distance(shape, q), p, h);
            for k in 0..3 {
                let err = (g[k] - fd[k]).abs();
                assert!(
                    err < 1.0e-6,
                    "shape={shape:?} p={p:?} axis={k}: grad={}, fd={}, err={err:.3e}",
                    g[k],
                    fd[k]
                );
            }
        }
    }

    // Spot-check exact IQ ellipsoid value at origin & surface.
    let ell = ColliderShape::Ellipsoid {
        radii: [0.60, 0.35, 0.25],
    };
    assert!((primitive_distance(&ell, [0.0, 0.0, 0.0]) + 0.25).abs() < 1.0e-14);
    assert!(primitive_distance(&ell, [0.60, 0.0, 0.0]).abs() < 1.0e-14);
    assert!((primitive_gradient(&ell, [0.60, 0.0, 0.0])[0] - 1.0).abs() < 1.0e-14);
    assert!(!SdfGeometry::Primitive(ell).is_exact_exterior_distance());
    assert!(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 1.0 }).is_exact_signed_distance()
    );
    assert!(
        SdfGeometry::Primitive(ColliderShape::Box {
            half_extents: [1.0, 1.0, 1.0]
        })
        .is_exact_exterior_distance()
    );
    assert!(
        !SdfGeometry::Primitive(ColliderShape::Box {
            half_extents: [1.0, 1.0, 1.0]
        })
        .is_exact_signed_distance()
    );
}

#[test]
fn box_interior_radial_field_is_smooth_across_diagonal_medial_plane() {
    let half = [0.50, 0.50, 0.50];
    let shape = ColliderShape::Box { half_extents: half };

    // On either side of the diagonal medial plane x == y (far from z faces).
    let eps = 1.0e-4;
    let p_a = [0.35 + eps, 0.35 - eps, 0.05];
    let p_b = [0.35 - eps, 0.35 + eps, 0.05];

    // Exact box gradient jumps by 90 degrees across x == y.
    let ge_a = box_gradient_exact(p_a, half);
    let ge_b = box_gradient_exact(p_b, half);
    assert!(dot3(ge_a, ge_b).abs() < 1.0e-12);

    // Smooth radialField3d gradient rotates continuously across x == y and stays unit length.
    let gs_a = primitive_gradient(&shape, p_a);
    let gs_b = primitive_gradient(&shape, p_b);
    assert!((norm3(gs_a) - 1.0).abs() < 1.0e-13);
    assert!((norm3(gs_b) - 1.0).abs() < 1.0e-13);
    assert!(
        dot3(gs_a, gs_b) > 0.9999,
        "radialField3d jumped across medial plane: gs_a={gs_a:?}, gs_b={gs_b:?}"
    );

    // Interior distance must stay strictly negative and agree with box_distance_exact
    // to high accuracy right beneath a face center.
    let near_face = [0.499, 0.02, -0.01];
    let d_smooth = primitive_distance(&shape, near_face);
    let d_exact = box_distance_exact(near_face, half);
    assert!(d_smooth < 0.0);
    assert!((d_exact + 0.001).abs() < 1.0e-14);
    assert!((d_smooth - d_exact).abs() < 1.0e-6);

    // Very close to face (1e-18): scale-safe formula must stay finite with unit norm.
    let ultra_near = [0.50 - 1.0e-15, 0.1, 0.1];
    let gu = primitive_gradient(&shape, ultra_near);
    assert!(gu.iter().all(|v| v.is_finite()));
    assert!((norm3(gu) - 1.0).abs() < 1.0e-13);
    assert!((gu[0] - 1.0).abs() < 1.0e-12);
}

#[test]
fn composite_sdf_operators_match_identities_and_fd_under_rigid_pose() {
    let pose_a =
        ColliderPose::from_axis_angle([0.2, -0.1, 0.3], [0.0, 0.0, 1.0], 0.45).expect("pose a");
    let pose_b =
        ColliderPose::from_axis_angle([0.75, 0.05, 0.32], [1.0, 2.0, -1.0], 0.8).expect("pose b");

    let sdf_a = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.40 }),
        pose_a,
    )
    .expect("sdf a");
    let sdf_b = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Capsule {
            radius: 0.25,
            half_length: 0.30,
        }),
        pose_b,
    )
    .expect("sdf b");

    let comp = CompositeSdf::new(sdf_a, sdf_b);
    let h = 1.0e-7;

    // Test both overlapping (max(A, B) < 0) and separated/outside (max(A, B) > 0) points,
    // staying away from the switching surface A == B and max(A, B) == 0.
    let probes = [
        [0.10, 0.05, 0.01],  // inside A, check A != B
        [0.32, 0.08, -0.02], // inside overlap lens (A < 0, B < 0)
        [0.65, 0.40, 0.20],  // outside both (A > 0, B > 0)
        [0.45, -0.18, 0.04], // outside A, inside/near B
    ];

    for p in probes {
        let (a, b) = comp.pair_distances(p);
        assert!((comp.distance(CompositeSdfOp::Single, p) - a).abs() < 1.0e-15);
        assert!((comp.distance(CompositeSdfOp::Intersection, p) - a.max(b)).abs() < 1.0e-15);
        assert!((comp.distance(CompositeSdfOp::Midsurface, p) - (a - b)).abs() < 1.0e-15);
        assert!(
            (comp.distance(CompositeSdfOp::Collision, p) - (a + b + a.max(b).abs())).abs()
                < 1.0e-15
        );

        // Skip FD only if right on the non-smooth kink.
        for op in [
            CompositeSdfOp::Single,
            CompositeSdfOp::Intersection,
            CompositeSdfOp::Collision,
        ] {
            if op != CompositeSdfOp::Single && ((a - b).abs() < 1.0e-4 || a.max(b).abs() < 1.0e-4) {
                continue;
            }
            let g = comp.gradient(op, p);
            let fd = central_fd(|q| comp.distance(op, q), p, h);
            for k in 0..3 {
                assert!(
                    (g[k] - fd[k]).abs() < 1.0e-6,
                    "op={op:?} p={p:?} axis={k}: g={}, fd={}",
                    g[k],
                    fd[k]
                );
            }
        }

        // Midsurface raw gradient matches FD of (A - B); unit gradient is normalized.
        let g_raw = comp.midsurface_raw_gradient(p);
        let fd_mid = central_fd(|q| comp.distance(CompositeSdfOp::Midsurface, q), p, h);
        for k in 0..3 {
            assert!((g_raw[k] - fd_mid[k]).abs() < 1.0e-6);
        }
        let g_unit = comp.gradient(CompositeSdfOp::Midsurface, p);
        assert!((norm3(g_unit) - 1.0).abs() < 1.0e-13);
    }

    // Verify Midsurface normal sign points from first (A) toward second (B).
    let sa = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.5 }),
        ColliderPose::IDENTITY,
    )
    .expect("sa");
    let sb = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.5 }),
        ColliderPose::from_translation([0.9, 0.0, 0.0]),
    )
    .expect("sb");
    let c_pair = CompositeSdf::new(sa, sb);
    let n = c_pair.gradient(CompositeSdfOp::Midsurface, [0.45, 0.0, 0.0]);
    assert!((n[0] - 1.0).abs() < 1.0e-14 && n[1].abs() < 1.0e-14 && n[2].abs() < 1.0e-14);
}

#[test]
fn reexported_octree_and_halton_work() {
    let verts = [
        [-0.2, -0.2, -0.2],
        [0.2, -0.2, -0.2],
        [0.2, 0.2, -0.2],
        [-0.2, 0.2, -0.2],
        [-0.2, -0.2, 0.2],
        [0.2, -0.2, 0.2],
        [0.2, 0.2, 0.2],
        [-0.2, 0.2, 0.2],
    ];
    let tris = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let oct = OctreeSdf::from_triangle_mesh(
        &verts,
        &tris,
        OctreeSdfConfig {
            max_depth: 3,
            ..OctreeSdfConfig::default()
        },
    )
    .expect("oct");
    let posed = PosedSdf::from_octree(&oct, ColliderPose::from_translation([1.0, 0.0, 0.0]))
        .expect("posed oct");
    assert!(!posed.geometry().is_exact_exterior_distance());
    assert!(posed.distance_world([1.0, 0.0, 0.0]) < -0.15);
    assert!(posed.distance_world([1.3, 0.0, 0.0]) > 0.05);

    assert_eq!(halton(0, 2), 0.0);
    assert!((halton(1, 2) - 0.5).abs() < 1.0e-15);
    assert!((halton(2, 2) - 0.25).abs() < 1.0e-15);
    assert!((halton(3, 2) - 0.75).abs() < 1.0e-15);
    assert!((halton(1, 3) - (1.0 / 3.0)).abs() < 1.0e-15);
    assert!((halton(1, 5) - 0.2).abs() < 1.0e-15);
}

#[test]
fn parametric_torus_and_bowl_exact_distance_and_analytic_gradient() {
    let torus = ParametricSdf::Torus {
        major_radius_m: 0.12,
        minor_radius_m: 0.03,
    };
    torus.validate().expect("valid torus");
    assert!(SdfGeometry::Parametric(torus).is_exact_signed_distance());
    assert!(SdfGeometry::Parametric(torus).is_exact_exterior_distance());

    // Exact surface, centerline, hole-center, and exterior probes.
    assert!((torus.distance_local([0.15, 0.0, 0.0])).abs() < 1e-15);
    assert!((torus.distance_local([0.09, 0.0, 0.0])).abs() < 1e-15);
    assert!((torus.distance_local([0.12, 0.0, 0.03])).abs() < 1e-15);
    assert!((torus.distance_local([0.12, 0.0, 0.0]) + 0.03).abs() < 1e-15);
    assert!((torus.distance_local([0.0, 0.0, 0.0]) - 0.09).abs() < 1e-15);

    let h = 1.0e-7;
    for p in [
        [0.14, 0.05, 0.02],
        [0.08, -0.06, -0.015],
        [0.12, 0.01, 0.01],
        [0.20, 0.10, -0.04],
    ] {
        let g = torus.gradient_local(p);
        let fd = central_fd(|q| torus.distance_local(q), p, h);
        assert!((norm3(g) - 1.0).abs() < 1e-13);
        for k in 0..3 {
            assert!(
                (g[k] - fd[k]).abs() < 1e-7,
                "torus grad mismatch at {p:?} axis {k}: {} vs {}",
                g[k],
                fd[k]
            );
        }
    }

    // Hollow hemispherical bowl (open above z = 0.02, R = 0.10, wall thickness = 0.01).
    let bowl = ParametricSdf::Bowl {
        radius_m: 0.10,
        rim_height_m: 0.02,
        wall_half_thickness_m: 0.005,
    };
    bowl.validate().expect("valid bowl");
    assert!(SdfGeometry::Parametric(bowl).is_exact_signed_distance());

    // Bottom wall mid-surface is at -t = -0.005; outer bottom at 0; inner cavity at > 0.
    assert!((bowl.distance_local([0.0, 0.0, -0.10]) + 0.005).abs() < 1e-15);
    assert!((bowl.distance_local([0.0, 0.0, -0.105])).abs() < 1e-15);
    assert!((bowl.distance_local([0.0, 0.0, -0.095])).abs() < 1e-15);
    assert!((bowl.distance_local([0.0, 0.0, 0.0]) - 0.095).abs() < 1e-15);

    // Check analytic gradient in BOTH rim-cone region (above rim) and sphere region (below rim).
    for p in [
        [0.04, 0.03, -0.08], // interior cavity (below rim)
        [0.06, -0.05, -0.11], // exterior shell (below rim)
        [0.05, 0.04, 0.08], // above rim opening (rim-closest region)
        [0.12, 0.02, 0.04], // outside rim lip
    ] {
        let g = bowl.gradient_local(p);
        let fd = central_fd(|q| bowl.distance_local(q), p, h);
        assert!((norm3(g) - 1.0).abs() < 1e-13);
        for k in 0..3 {
            assert!(
                (g[k] - fd[k]).abs() < 1e-7,
                "bowl grad mismatch at {p:?} axis {k}: {} vs {}",
                g[k],
                fd[k]
            );
        }
    }
}

#[test]
fn parametric_bolt_nut_helical_mating_and_involute_gear_mesh_oracles() {
    let pitch = 0.004; // 4 mm thread pitch
    let depth = 0.002; // 2 mm radial thread depth
    let clearance = 0.0004; // 0.4 mm radial clearance
    let (bolt, nut) = ParametricSdf::matched_bolt_and_nut(
        0.010, // pitch radius 10 mm
        pitch,
        depth,
        0.040, // 40 mm shank
        0.016, // 32 mm across-flats hex
        0.008, // 8 mm head height
        0.010, // 10 mm nut height
        clearance,
        0.0005, // 0.5 mm chamfer
        true,
    );
    bolt.validate().expect("valid bolt");
    nut.validate().expect("valid nut");

    // Helical mating oracle: rotating the nut by phi and translating by z = z0 + pitch*phi/(2*pi)
    // keeps strict clearance (no simultaneous bolt<0 && nut<0) across a full revolution.
    let z_base = -0.020;
    for step in 0..12 {
        let phi = (step as f64) * (std::f64::consts::TAU / 12.0);
        let z_nut = z_base + pitch * (phi / std::f64::consts::TAU);
        let c = phi.cos();
        let s = phi.sin();
        let nut_pose = ColliderPose::from_rotation_matrix(
            [0.0, 0.0, z_nut],
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        )
        .expect("nut pose");
        let posed_nut = PosedSdf::from_parametric(nut, nut_pose).expect("posed nut");

        // Sample points around the thread pitch cylinder inside the nut height.
        for k in 0..16 {
            let ang = (k as f64) * (std::f64::consts::TAU / 16.0);
            for dz in [-0.002, 0.0, 0.002] {
                let p_world = [
                    0.010 * ang.cos(),
                    0.010 * ang.sin(),
                    z_nut + dz,
                ];
                let d_bolt = bolt.distance_local(p_world);
                let d_nut = posed_nut.distance_world(p_world);
                assert!(
                    d_bolt + d_nut > 0.0,
                    "helical mating overlap at phi={phi}, p={p_world:?}: d_bolt={d_bolt}, d_nut={d_nut}"
                );
            }
        }
    }

    // Axial half-pitch misalignment WITHOUT rotation MUST cause physical thread crest interference.
    let misaligned_nut = PosedSdf::from_parametric(
        nut,
        ColliderPose::from_translation([0.0, 0.0, z_base + 0.5 * pitch]),
    )
    .expect("misaligned nut");
    let mut found_overlap = false;
    for k in 0..64 {
        let z_probe = z_base + 0.5 * pitch - 0.003 + 0.006 * (k as f64 / 63.0);
        let p = [0.0105, 0.0, z_probe];
        if bolt.distance_local(p) < -1e-5 && misaligned_nut.distance_world(p) < -1e-5 {
            found_overlap = true;
            break;
        }
    }
    assert!(
        found_overlap,
        "half-pitch axial misalignment without rotation should cause thread interference"
    );

    // Involute spur gear oracle: explicit 20° pressure angle, exact N-fold rotational symmetry,
    // solid hub vs bore, AND high-tooth (N = 120) gear where root_radius > base_radius.
    let gear = ParametricSdf::iso_involute_gear(0.08, 16, 0.012, 0.016);
    gear.validate().expect("valid 16-tooth gear");
    // Center bore is empty (distance > 0), pitch-circle material alternates tooth/gap cleanly.
    assert!((gear.distance_local([0.0, 0.0, 0.0]) - 0.008).abs() < 1e-12);

    // Verify exact 16-fold rotational periodicity around +z on the pitch circle.
    let stride = std::f64::consts::TAU / 16.0;
    let r_pitch = 0.04;
    let mut min_pitch = f64::INFINITY;
    let mut max_pitch = f64::NEG_INFINITY;
    for s in 0..64 {
        let theta = (s as f64) * (stride / 64.0);
        let d0 = gear.distance_local([r_pitch * theta.cos(), r_pitch * theta.sin(), 0.0]);
        let d1 = gear.distance_local([
            r_pitch * (theta + stride).cos(),
            r_pitch * (theta + stride).sin(),
            0.0,
        ]);
        assert!(
            (d0 - d1).abs() < 1e-12,
            "gear rotational symmetry violated: {d0} vs {d1}"
        );
        min_pitch = min_pitch.min(d0);
        max_pitch = max_pitch.max(d0);
    }
    assert!(
        min_pitch < -1e-3 && max_pitch > 1e-3,
        "pitch circle must traverse both solid teeth ({min_pitch}) and open valleys ({max_pitch})"
    );

    // High-tooth gear (N = 120, root_radius > base_radius) must also alternate teeth & valleys cleanly.
    let bull_gear = ParametricSdf::iso_involute_gear(0.24, 120, 0.015, 0.04);
    bull_gear.validate().expect("valid 120-tooth gear");
    let bull_stride = std::f64::consts::TAU / 120.0;
    let mut b_min = f64::INFINITY;
    let mut b_max = f64::NEG_INFINITY;
    for s in 0..32 {
        let th = (s as f64) * (bull_stride / 32.0);
        let d = bull_gear.distance_local([0.12 * th.cos(), 0.12 * th.sin(), 0.0]);
        b_min = b_min.min(d);
        b_max = b_max.max(d);
    }
    assert!(
        b_min < -1e-4 && b_max > 1e-4,
        "120-tooth gear pitch circle must have distinct teeth ({b_min}) and gaps ({b_max})"
    );
}
