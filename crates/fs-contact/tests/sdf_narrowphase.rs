//! Conformance tests for `fs_contact::sdf` (bead `frankensim-mujoco-robotics-k6d9k.41`).
//!
//! Covers:
//! - G1: Analytic parity vs `fs_contact::primitives::collide` (`<= 1e-4 m`) for
//!   sphere-vs-sphere, sphere-vs-box, and capsule-vs-box;
//! - G1: Concave peg-in-hole (square-ring block) and U-bracket inner-cavity contacts
//!   (no convex-hull blocking when centered; inward-cavity contact when shifted);
//! - G0: MuJoCo 4.1.1 bug fix #2 — additive `margin + gap` admission (`margin = 0.01`
//!   activates at `dist = +0.005` with `includemargin = 0.01`) in both `collide_sdf`
//!   and `collide_mesh_sdf`;
//! - G0: MuJoCo 4.1.1 bug fix #1 — dense 500+ triangle patch triggers live deterministic
//!   greedy FPS with wide spatial coverage across both axes;
//! - G0: Authority labeling (`Estimate` for SDF contacts and inexact `Ellipsoid`/`Octree`
//!   separation; `Verified` lower bound for separated exact exterior distance charts);
//! - G5: Bit-exact determinism and warm zero-allocation scratch invariance (zero `unsafe`).

#![forbid(unsafe_code)]

use fs_contact::primitives::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, MAX_PRIMITIVE_CONTACTS,
    PosedPrimitive, collide as collide_primitives,
};
use fs_contact::sdf::{
    SdfCollisionConfig, SdfCollisionError, SdfContact, SdfContactAuthority, SdfContactScratch,
    collide_mesh_sdf, collide_mesh_sdf_into, collide_sdf, collide_sdf_into,
};
use fs_query::sdf::octree_sdf::{OctreeSdf, OctreeSdfConfig, TriangleBvh};
use fs_query::sdf::{PosedSdf, SdfGeometry};

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Watertight square-ring block (peg-in-hole cavity):
/// outer `[-outer, outer]^2`, inner hole `[-inner, inner]^2`, height `[-hz, hz]`.
fn make_square_hole_block(outer: f64, inner: f64, hz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let ring = |r: f64| [[-r, -r], [r, -r], [r, r], [-r, r]];
    let ob = ring(outer);
    let ib = ring(inner);
    let mut verts = Vec::with_capacity(16);
    for [x, y] in ob {
        verts.push([x, y, -hz]);
    }
    for [x, y] in ib {
        verts.push([x, y, -hz]);
    }
    for [x, y] in ob {
        verts.push([x, y, hz]);
    }
    for [x, y] in ib {
        verts.push([x, y, hz]);
    }
    let mut tris = Vec::with_capacity(32);
    for i in 0..4usize {
        let j = (i + 1) % 4;
        tris.push([i, j, 8 + j]);
        tris.push([i, 8 + j, 8 + i]);
        tris.push([4 + i, 12 + j, 4 + j]);
        tris.push([4 + i, 12 + i, 12 + j]);
        tris.push([8 + i, 8 + j, 12 + j]);
        tris.push([8 + i, 12 + j, 12 + i]);
        tris.push([i, 4 + j, j]);
        tris.push([i, 4 + i, 4 + j]);
    }
    (verts, tris)
}

/// Watertight extruded U-bracket:
/// outer `[-0.4, 0.4] x [-0.4, 0.4]`, open concave slot `(-0.15, 0.15) x (-0.15, 0.4]`.
fn make_u_bracket_mesh(hz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let poly: [[f64; 2]; 8] = [
        [-0.40, -0.40],
        [0.40, -0.40],
        [0.40, 0.40],
        [0.15, 0.40],
        [0.15, -0.15],
        [-0.15, -0.15],
        [-0.15, 0.40],
        [-0.40, 0.40],
    ];
    let mut verts = Vec::with_capacity(16);
    for [x, y] in poly {
        verts.push([x, y, -hz]);
    }
    for [x, y] in poly {
        verts.push([x, y, hz]);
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
        tris.push([8 + a, 8 + b, 8 + c]);
        tris.push([a, c, b]);
    }
    for i in 0..8usize {
        let j = (i + 1) % 8;
        tris.push([i, j, 8 + j]);
        tris.push([i, 8 + j, 8 + i]);
    }
    (verts, tris)
}

/// Flat horizontal `nx * ny * 2` triangle grid patch spanning `[-half_x, half_x] x [-half_y, half_y]`
/// at local `z = 0.0`, with outward normal `-z`.
fn make_grid_patch_mesh(
    nx: usize,
    ny: usize,
    half_x: f64,
    half_y: f64,
    dip_center_z: f64,
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
    for iy in 0..=ny {
        let fy = (iy as f64) / (ny as f64);
        let y = -half_y + 2.0 * half_y * fy;
        for ix in 0..=nx {
            let fx = (ix as f64) / (nx as f64);
            let x = -half_x + 2.0 * half_x * fx;
            // Optional gentle central dip so one unambiguous deepest contact exists.
            let r2 = (x / half_x) * (x / half_x) + (y / half_y) * (y / half_y);
            let z = dip_center_z * (1.0 - 0.5 * r2).max(0.0);
            verts.push([x, y, z]);
        }
    }
    let stride = nx + 1;
    let mut tris = Vec::with_capacity(nx * ny * 2);
    for iy in 0..ny {
        for ix in 0..nx {
            let v00 = iy * stride + ix;
            let v10 = v00 + 1;
            let v01 = v00 + stride;
            let v11 = v01 + 1;
            tris.push([v00, v01, v10]);
            tris.push([v10, v01, v11]);
        }
    }
    (verts, tris)
}

#[test]
fn g1_analytic_parity_sphere_sphere_sphere_box_capsule_box_vs_primitives() {
    let cfg = SdfCollisionConfig {
        sdf_init_points: 64,
        sdf_iterations: 28,
        armijo_alpha_min: 1.0e-5,
        ..SdfCollisionConfig::default()
    };

    let pairs: &[(&str, PosedPrimitive, PosedPrimitive)] = &[
        (
            "sphere-sphere",
            PosedPrimitive::new(
                ColliderShape::Sphere { radius: 0.35 },
                ColliderPose::from_translation([0.1, -0.2, 0.3]),
            )
            .expect("ss a"),
            PosedPrimitive::new(
                ColliderShape::Sphere { radius: 0.25 },
                ColliderPose::from_translation([0.1 + 0.36, -0.2 + 0.42, 0.3 - 0.05]),
            )
            .expect("ss b"),
        ),
        (
            "sphere-box",
            PosedPrimitive::new(
                ColliderShape::Sphere { radius: 0.25 },
                ColliderPose::from_translation([0.62, 0.11, -0.06]),
            )
            .expect("sb a"),
            PosedPrimitive::new(
                ColliderShape::Box {
                    half_extents: [0.40, 0.35, 0.30],
                },
                ColliderPose::IDENTITY,
            )
            .expect("sb b"),
        ),
        (
            "sphere-box-rotated",
            PosedPrimitive::new(
                ColliderShape::Sphere { radius: 0.20 },
                ColliderPose::from_translation([0.46, 0.46, 0.02]),
            )
            .expect("sbr a"),
            PosedPrimitive::new(
                ColliderShape::Box {
                    half_extents: [0.50, 0.35, 0.30],
                },
                ColliderPose::from_axis_angle(
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    0.785_398_163_397_448_3,
                )
                .expect("rot"),
            )
            .expect("sbr b"),
        ),
        (
            "capsule-box",
            PosedPrimitive::new(
                ColliderShape::Capsule {
                    radius: 0.15,
                    half_length: 0.30,
                },
                ColliderPose::from_axis_angle([0.52, 0.04, 0.05], [1.0, 0.0, 0.0], 0.35)
                    .expect("cap pose"),
            )
            .expect("cb a"),
            PosedPrimitive::new(
                ColliderShape::Box {
                    half_extents: [0.40, 0.45, 0.50],
                },
                ColliderPose::IDENTITY,
            )
            .expect("cb b"),
        ),
    ];

    let mut ref_buf = [ContactPoint::ZERO; MAX_PRIMITIVE_CONTACTS];
    for (label, pa, pb) in pairs {
        let n_ref = collide_primitives(pa, pb, &ContactQuery::EXACT, &mut ref_buf)
            .expect("primitive collide");
        assert!(n_ref >= 1, "{label}: expected analytic contact");
        let deepest_ref = ref_buf[..n_ref]
            .iter()
            .min_by(|x, y| x.distance.total_cmp(&y.distance))
            .copied()
            .expect("ref contact");

        let sdf_a = PosedSdf::from_primitive(pa);
        let sdf_b = PosedSdf::from_primitive(pb);
        let (contacts, receipt) = collide_sdf(&sdf_a, &sdf_b, &cfg).expect("sdf collide");
        assert!(
            !contacts.is_empty(),
            "{label}: expected SDF contact (ref dist = {})",
            deepest_ref.distance
        );
        let deepest_sdf = contacts[0];
        assert_eq!(deepest_sdf.authority, SdfContactAuthority::Estimate);
        assert_eq!(receipt.authority, SdfContactAuthority::Estimate);

        let depth_err = (deepest_sdf.distance - deepest_ref.distance).abs();
        assert!(
            depth_err <= 1.0e-4,
            "{label}: depth mismatch > 1e-4 m: sdf={}, ref={}, err={depth_err:.3e}",
            deepest_sdf.distance,
            deepest_ref.distance
        );
        let align = dot3(deepest_sdf.normal, deepest_ref.normal);
        assert!(
            align > 0.999,
            "{label}: normal mismatch: sdf={:?}, ref={:?}, dot={align}",
            deepest_sdf.normal,
            deepest_ref.normal
        );
        // Orthonormal frame check.
        assert!((norm3(deepest_sdf.normal) - 1.0).abs() < 1.0e-12);
        assert!(dot3(deepest_sdf.normal, deepest_sdf.tangent1).abs() < 1.0e-12);
        assert!(dot3(deepest_sdf.normal, deepest_sdf.tangent2).abs() < 1.0e-12);
        assert!(dot3(deepest_sdf.tangent1, deepest_sdf.tangent2).abs() < 1.0e-12);
    }
}

#[test]
fn g1_concave_peg_in_hole_and_u_bracket_inner_cavity_contacts() {
    let oct_cfg = OctreeSdfConfig {
        max_depth: 5,
        ..OctreeSdfConfig::default()
    };
    let col_cfg = SdfCollisionConfig {
        sdf_init_points: 64,
        sdf_iterations: 20,
        ..SdfCollisionConfig::default()
    };

    // 1. Peg-in-hole: hole spans [-0.18, 0.18]^2, peg sphere has radius 0.08.
    let (hv, ht) = make_square_hole_block(0.40, 0.18, 0.25);
    let hole_oct = OctreeSdf::from_triangle_mesh(&hv, &ht, oct_cfg).expect("hole oct");
    let hole_sdf = PosedSdf::from_octree(&hole_oct, ColliderPose::IDENTITY).expect("hole sdf");

    // Centered inside the cavity: 0.10 m clearance all around -> MUST emit 0 contacts
    // (a convex hull would falsely trap the peg at -0.25 m!).
    let peg_centered = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.08 }),
        ColliderPose::IDENTITY,
    )
    .expect("peg centered");
    let (free_contacts, free_receipt) =
        collide_sdf(&peg_centered, &hole_sdf, &col_cfg).expect("centered query");
    assert!(
        free_contacts.is_empty(),
        "centered peg inside concave hole falsely collided: {free_contacts:?}"
    );
    assert_eq!(free_receipt.authority, SdfContactAuthority::Estimate);

    // Shifted toward inner +x = 0.18 cavity wall: center x = 0.125, r = 0.08 -> 0.025 m penetration.
    let peg_hit = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.08 }),
        ColliderPose::from_translation([0.125, 0.0, 0.0]),
    )
    .expect("peg hit");
    let (hit_contacts, _) = collide_sdf(&peg_hit, &hole_sdf, &col_cfg).expect("hit query");
    assert!(
        !hit_contacts.is_empty(),
        "expected inner-cavity contact when peg touches +x wall"
    );
    let c = hit_contacts[0];
    assert!(
        (c.distance + 0.025).abs() < 0.012,
        "expected ~-0.025 m depth on inner wall, got {}",
        c.distance
    );
    // Normal points from peg (shape A) toward inner +x wall (shape B), i.e., +x!
    assert!(
        c.normal[0] > 0.90,
        "expected +x normal toward inner cavity wall, got {:?}",
        c.normal
    );
    assert!(
        c.position[0] > 0.15 && c.position[0] < 0.22,
        "expected contact position on inner +x=0.18 wall, got {:?}",
        c.position
    );

    // 2. Concave U-bracket: open slot x in (-0.15, 0.15), y in (-0.15, 0.40).
    let (uv, ut) = make_u_bracket_mesh(0.20);
    let u_oct = OctreeSdf::from_triangle_mesh(&uv, &ut, oct_cfg).expect("u oct");
    let u_sdf = PosedSdf::from_octree(&u_oct, ColliderPose::IDENTITY).expect("u sdf");

    let ball_free = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.06 }),
        ColliderPose::from_translation([0.0, 0.15, 0.0]),
    )
    .expect("ball free");
    let (u_free, _) = collide_sdf(&ball_free, &u_sdf, &col_cfg).expect("u free");
    assert!(
        u_free.is_empty(),
        "ball centered in U-bracket slot falsely collided: {u_free:?}"
    );

    // Push ball into the bottom slot floor y = -0.15 (center y = -0.11, r = 0.06 -> -0.02 m).
    let ball_floor = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.06 }),
        ColliderPose::from_translation([0.0, -0.11, 0.0]),
    )
    .expect("ball floor");
    let (u_hit, _) = collide_sdf(&ball_floor, &u_sdf, &col_cfg).expect("u floor");
    assert!(
        !u_hit.is_empty(),
        "expected contact against U-bracket inner floor"
    );
    assert!(
        u_hit[0].normal[1] < -0.90,
        "expected -y normal from ball toward slot floor, got {:?}",
        u_hit[0].normal
    );
    assert!(
        (u_hit[0].distance + 0.02).abs() < 0.012,
        "expected ~-0.02 m depth on slot floor, got {}",
        u_hit[0].distance
    );
}

#[test]
fn g0_mujoco_bug_fix_margin_and_gap_activation() {
    // Two spheres separated by exact dist = +0.005 m (R1 = 0.25, R2 = 0.25, L = 0.505).
    let sa = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.25 }),
        ColliderPose::IDENTITY,
    )
    .expect("sa");
    let sb = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.25 }),
        ColliderPose::from_translation([0.505, 0.0, 0.0]),
    )
    .expect("sb");

    // Zero margin: MUST NOT activate.
    let (c_zero, _) = collide_sdf(&sa, &sb, &SdfCollisionConfig::default()).expect("zero margin");
    assert!(c_zero.is_empty());

    // margin = 0.01, gap = 0.0: MUST activate at dist = +0.005 with includemargin == 0.01.
    let cfg_margin = SdfCollisionConfig {
        sdf_init_points: 64,
        sdf_iterations: 24,
        margin: 0.01,
        gap: 0.0,
        ..SdfCollisionConfig::default()
    };
    let (c_sdf, r_sdf) = collide_sdf(&sa, &sb, &cfg_margin).expect("margin sdf");
    assert!(
        !c_sdf.is_empty(),
        "expected collide_sdf margin=0.01 contact at dist=+0.005"
    );
    assert!(
        (c_sdf[0].distance - 0.005).abs() < 1.0e-4,
        "got {}",
        c_sdf[0].distance
    );
    assert_eq!(c_sdf[0].includemargin, 0.01);
    assert_eq!(r_sdf.detect_threshold, 0.01);
    assert_eq!(r_sdf.includemargin, 0.01);

    // mjc_MeshSDF: triangle patch hovering at z = +0.005 m above z = 0 Plane SDF.
    let (gv, gt) = make_grid_patch_mesh(2, 2, 0.15, 0.15, 0.0);
    let mesh = TriangleBvh::from_mesh(&gv, &gt).expect("patch bvh");
    let plane_sdf = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Plane),
        ColliderPose::IDENTITY,
    )
    .expect("plane");
    let patch_pose = ColliderPose::from_translation([0.0, 0.0, 0.005]);

    // Zero margin -> 0 contacts.
    let (m_zero, _) = collide_mesh_sdf(
        &mesh,
        &patch_pose,
        &plane_sdf,
        &SdfCollisionConfig::default(),
    )
    .expect("mesh zero");
    assert!(m_zero.is_empty());

    // margin = 0.01 -> activates at +0.005 with includemargin == 0.01 (fixes MuJoCo bug!).
    let (m_hit, rm_hit) =
        collide_mesh_sdf(&mesh, &patch_pose, &plane_sdf, &cfg_margin).expect("mesh margin");
    assert!(
        !m_hit.is_empty(),
        "expected collide_mesh_sdf margin=0.01 contact at dist=+0.005"
    );
    assert!((m_hit[0].distance - 0.005).abs() < 1.0e-12);
    assert_eq!(m_hit[0].includemargin, 0.01);
    assert!((m_hit[0].normal[2] + 1.0).abs() < 1.0e-12); // mesh (above) -> plane (below) is -z
    assert_eq!(rm_hit.detect_threshold, 0.01);

    // Additive margin + gap test: margin = 0.004, gap = 0.006 -> detect_threshold = 0.010,
    // activates at z = +0.008 with includemargin == 0.004.
    let cfg_gap = SdfCollisionConfig {
        margin: 0.004,
        gap: 0.006,
        ..SdfCollisionConfig::default()
    };
    let (m_gap, rm_gap) = collide_mesh_sdf(
        &mesh,
        &ColliderPose::from_translation([0.0, 0.0, 0.008]),
        &plane_sdf,
        &cfg_gap,
    )
    .expect("mesh gap");
    assert!(
        !m_gap.is_empty(),
        "expected activation under margin+gap=0.010 at +0.008"
    );
    assert!((m_gap[0].distance - 0.008).abs() < 1.0e-12);
    assert_eq!(m_gap[0].includemargin, 0.004);
    assert!((rm_gap.detect_threshold - 0.010).abs() < 1.0e-15);
}

#[test]
fn g0_mujoco_bug_fix_dense_500_triangle_patch_live_fps_spread() {
    // 16 x 16 x 2 = 512 triangles spanning [-0.5, 0.5] x [-0.5, 0.5] penetrating Plane z = 0.
    // Center dips by an extra -0.005 m so deepest seed is unambiguously at (0, 0).
    let (gv, gt) = make_grid_patch_mesh(16, 16, 0.50, 0.50, -0.005);
    assert_eq!(gt.len(), 512);
    let mesh = TriangleBvh::from_mesh(&gv, &gt).expect("512-tri bvh");
    let patch_pose = ColliderPose::from_translation([0.0, 0.0, -0.02]);
    let plane_sdf = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Plane),
        ColliderPose::IDENTITY,
    )
    .expect("plane");

    let cfg = SdfCollisionConfig {
        max_contacts_per_pair: 8,
        candidate_buffer_capacity: 64, // 8x > 4x minimum
        mesh_init_points_per_triangle: 2,
        sdf_iterations: 6,
        dedup_distance: 1.0e-4,
        ..SdfCollisionConfig::default()
    };

    let (contacts, receipt) =
        collide_mesh_sdf(&mesh, &patch_pose, &plane_sdf, &cfg).expect("dense patch");

    assert_eq!(contacts.len(), 8);
    assert!(receipt.fps_reduced, "greedy FPS must fire on 512-tri patch");
    assert!(receipt.fps_invocations >= 1);
    assert!(
        receipt.raw_candidates_seen > 100,
        "expected > 100 raw candidates from 512-tri patch, got {}",
        receipt.raw_candidates_seen
    );

    // Deepest contact (-0.025 m at center) must be preserved by FPS seeding.
    assert!(
        (contacts[0].distance + 0.025).abs() < 1.0e-3,
        "expected deepest contact near -0.025 m, got {}",
        contacts[0].distance
    );

    // Selected contacts must span >= 80% of the 1.0 m patch width in BOTH x and y.
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for c in &contacts {
        min_x = min_x.min(c.position[0]);
        max_x = max_x.max(c.position[0]);
        min_y = min_y.min(c.position[1]);
        max_y = max_y.max(c.position[1]);
    }
    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    assert!(
        span_x >= 0.80 && span_y >= 0.80,
        "FPS failed to spread contacts across patch: span_x={span_x:.3}, span_y={span_y:.3}"
    );
}

#[test]
fn g0_separation_certificate_verified_vs_estimate_authority() {
    let cfg = SdfCollisionConfig::default();

    // 1. Exact charts (Sphere vs Sphere separated by exact 0.20 m) -> Verified lower bound <= 0.20.
    let s1 = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.30 }),
        ColliderPose::IDENTITY,
    )
    .expect("s1");
    let s2 = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Sphere { radius: 0.20 }),
        ColliderPose::from_translation([0.70, 0.0, 0.0]),
    )
    .expect("s2");
    let (contacts, receipt) = collide_sdf(&s1, &s2, &cfg).expect("sep spheres");
    assert!(contacts.is_empty());
    let cert = receipt.separation.expect("expected separation certificate");
    assert_eq!(cert.authority, SdfContactAuthority::Verified);
    assert_eq!(receipt.authority, SdfContactAuthority::Verified);
    assert!(
        cert.lower_bound_m > 0.199_999 && cert.lower_bound_m <= 0.20,
        "unsound or loose lower bound: {}",
        cert.lower_bound_m
    );

    // 2. Exact charts (Box vs Box separated along x by 0.15 m) -> Verified via separating plane.
    let b1 = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Box {
            half_extents: [0.25, 0.40, 0.40],
        }),
        ColliderPose::IDENTITY,
    )
    .expect("b1");
    let b2 = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Box {
            half_extents: [0.25, 0.40, 0.40],
        }),
        ColliderPose::from_translation([0.65, 0.0, 0.0]),
    )
    .expect("b2");
    let (b_contacts, b_receipt) = collide_sdf(&b1, &b2, &cfg).expect("sep boxes");
    assert!(b_contacts.is_empty());
    let b_cert = b_receipt.separation.expect("expected box separation cert");
    assert_eq!(b_cert.authority, SdfContactAuthority::Verified);
    assert!(b_cert.lower_bound_m > 0.149_999 && b_cert.lower_bound_m <= 0.15);

    // 3. Inexact IQ Ellipsoid separated -> MUST NOT mint Verified authority!
    let ell = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Ellipsoid {
            radii: [0.40, 0.25, 0.20],
        }),
        ColliderPose::from_translation([0.72, 0.0, 0.0]),
    )
    .expect("ell");
    let (_, e_receipt) = collide_sdf(
        &s1,
        &ell,
        &SdfCollisionConfig {
            margin: 0.0,
            gap: 0.0,
            ..cfg
        },
    )
    .expect("sep ellipsoid");
    assert_eq!(e_receipt.authority, SdfContactAuthority::Estimate);
    if let Some(ec) = e_receipt.separation {
        assert_eq!(ec.authority, SdfContactAuthority::Estimate);
    }

    // 4. Two unbounded planes must be refused cleanly.
    let pl = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Plane),
        ColliderPose::IDENTITY,
    )
    .expect("pl");
    assert_eq!(
        collide_sdf(&pl, &pl, &cfg).unwrap_err(),
        SdfCollisionError::TwoUnboundedPlanes
    );
}

#[test]
fn g5_determinism_and_warm_zero_alloc_scratch_invariance() {
    // 1. collide_sdf_into determinism & warm zero-alloc check.
    let sa = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Capsule {
            radius: 0.18,
            half_length: 0.30,
        }),
        ColliderPose::from_axis_angle([0.45, 0.05, -0.02], [0.0, 1.0, 0.0], 0.3).expect("pa"),
    )
    .expect("sa");
    let sb = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Box {
            half_extents: [0.35, 0.40, 0.45],
        }),
        ColliderPose::IDENTITY,
    )
    .expect("sb");
    let cfg = SdfCollisionConfig::default();

    let mut scratch = SdfContactScratch::default();
    let mut out_a: Vec<SdfContact> = Vec::new();
    let r1 = collide_sdf_into(&sa, &sb, &cfg, &mut scratch, &mut out_a).expect("warm 1");
    assert!(!out_a.is_empty());
    let first_run = out_a.clone();
    let snap_after_warm = scratch.snapshot();
    let out_ptr = out_a.as_ptr();
    let out_cap = out_a.capacity();

    for _ in 0..5 {
        let r2 = collide_sdf_into(&sa, &sb, &cfg, &mut scratch, &mut out_a).expect("warm repeat");
        assert_eq!(r1, r2);
        assert_eq!(
            scratch.snapshot(),
            snap_after_warm,
            "scratch reallocated on warm call"
        );
        assert_eq!(
            out_a.as_ptr(),
            out_ptr,
            "out buffer reallocated on warm call"
        );
        assert_eq!(out_a.capacity(), out_cap);
        assert_eq!(out_a.len(), first_run.len());
        for (x, y) in out_a.iter().zip(first_run.iter()) {
            assert_eq!(x.distance.to_bits(), y.distance.to_bits());
            assert_eq!(x.includemargin.to_bits(), y.includemargin.to_bits());
            for k in 0..3 {
                assert_eq!(x.position[k].to_bits(), y.position[k].to_bits());
                assert_eq!(x.normal[k].to_bits(), y.normal[k].to_bits());
                assert_eq!(x.tangent1[k].to_bits(), y.tangent1[k].to_bits());
                assert_eq!(x.tangent2[k].to_bits(), y.tangent2[k].to_bits());
            }
        }
    }

    // 2. collide_mesh_sdf_into determinism & warm zero-alloc check on 512-tri patch.
    let (gv, gt) = make_grid_patch_mesh(16, 16, 0.5, 0.5, -0.005);
    let mesh = TriangleBvh::from_mesh(&gv, &gt).expect("bvh");
    let patch_pose = ColliderPose::from_translation([0.0, 0.0, -0.02]);
    let plane = PosedSdf::new(
        SdfGeometry::Primitive(ColliderShape::Plane),
        ColliderPose::IDENTITY,
    )
    .expect("plane");
    let mcfg = SdfCollisionConfig {
        max_contacts_per_pair: 8,
        candidate_buffer_capacity: 64,
        ..SdfCollisionConfig::default()
    };

    let mut m_scratch = SdfContactScratch::default();
    let mut m_out: Vec<SdfContact> = Vec::new();
    let mr1 = collide_mesh_sdf_into(
        &mesh,
        &patch_pose,
        &plane,
        &mcfg,
        &mut m_scratch,
        &mut m_out,
    )
    .expect("mesh warm 1");
    let m_first = m_out.clone();
    let m_snap = m_scratch.snapshot();
    let m_ptr = m_out.as_ptr();
    let m_cap = m_out.capacity();

    for _ in 0..3 {
        let mr2 = collide_mesh_sdf_into(
            &mesh,
            &patch_pose,
            &plane,
            &mcfg,
            &mut m_scratch,
            &mut m_out,
        )
        .expect("mesh warm repeat");
        assert_eq!(mr1, mr2);
        assert_eq!(
            m_scratch.snapshot(),
            m_snap,
            "mesh scratch reallocated on warm call"
        );
        assert_eq!(
            m_out.as_ptr(),
            m_ptr,
            "mesh out buffer reallocated on warm call"
        );
        assert_eq!(m_out.capacity(), m_cap);
        assert_eq!(m_out.len(), m_first.len());
        for (x, y) in m_out.iter().zip(m_first.iter()) {
            assert_eq!(x.distance.to_bits(), y.distance.to_bits());
            for k in 0..3 {
                assert_eq!(x.position[k].to_bits(), y.position[k].to_bits());
                assert_eq!(x.normal[k].to_bits(), y.normal[k].to_bits());
            }
        }
    }
}
