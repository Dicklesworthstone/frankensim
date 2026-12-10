//! Narrowphase integration tests for `fs_contact::multiccd`: all general-convex
//! primitive pairs, `ConvexHull`/`HFieldPrism`/rounded-core contacts, analytic
//! parity, exact argument-swap symmetry, and zero-chatter flat-foot patch stability.
#![forbid(unsafe_code)]

use fs_contact::multiccd::{
    CcdWarmStart, ColliderPose, ColliderShape, ContactPoint, ContactQuery, ConvexCollider,
    ConvexHull, GeneralContactConfig, GeneralContactError, GjkEpaError, GjkEpaScratch,
    MAX_MULTICCD_CONTACTS, PatchKind, PosedConvexCollider, PrimitiveError, classify_pair,
    collide_convex,
};
use fs_contact::primitives::PairRoute;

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

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn assert_valid_frame(c: &ContactPoint) {
    assert!((norm3(c.normal) - 1.0).abs() <= 1.0e-12);
    assert!((norm3(c.tangent1) - 1.0).abs() <= 1.0e-12);
    assert!((norm3(c.tangent2) - 1.0).abs() <= 1.0e-12);
    assert!(dot3(c.normal, c.tangent1).abs() <= 1.0e-12);
    assert!(dot3(c.normal, c.tangent2).abs() <= 1.0e-12);
    assert!(dot3(c.tangent1, c.tangent2).abs() <= 1.0e-12);
    let det = dot3(cross3(c.normal, c.tangent1), c.tangent2);
    assert!((det - 1.0).abs() <= 1.0e-12, "frame det = {det}");
    assert!(c.distance.is_finite());
    assert!(c.position.iter().all(|v| v.is_finite()));
}

fn robot_foot_hull() -> ConvexHull {
    // 16-vertex beveled octagonal robotic foot (0.24 m long × 0.14 m wide × 0.04 m tall).
    let mut pts = Vec::with_capacity(16);
    for (z, sx, sy) in [(-0.02, 0.12, 0.07), (0.02, 0.10, 0.06)] {
        for i in 0..8 {
            let t = 2.0 * core::f64::consts::PI * (i as f64) / 8.0;
            pts.push([sx * t.cos(), sy * t.sin(), z]);
        }
    }
    ConvexHull::from_points(&pts).expect("robot foot hull")
}

fn sample_prism() -> [[f64; 3]; 6] {
    [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [0.0, 1.5, 0.0],
        [-1.0, -1.0, -0.4],
        [1.0, -1.0, -0.4],
        [0.0, 1.5, -0.4],
    ]
}

#[test]
fn g0_general_convex_pairs_complete_dispatch_table() {
    let cap = ColliderShape::Capsule {
        radius: 0.2,
        half_length: 0.35,
    };
    let ell = ColliderShape::Ellipsoid {
        radii: [0.4, 0.3, 0.25],
    };
    let cyl = ColliderShape::Cylinder {
        radius: 0.3,
        half_length: 0.4,
    };
    let bx = ColliderShape::Box {
        half_extents: [0.35, 0.3, 0.25],
    };

    let p_a = ColliderPose::IDENTITY;
    let p_b =
        ColliderPose::from_axis_angle([0.45, 0.02, -0.01], [0.2, 0.7, -0.3], 0.2).expect("pb");
    let cfg = GeneralContactConfig::default();
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let mut out = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];

    // All 7 pairs classified as GeneralConvex in fs-contact::primitives now resolve cleanly.
    let pairs = [
        ("cap-ell", cap, ell),
        ("cap-cyl", cap, cyl),
        ("ell-ell", ell, ell),
        ("ell-cyl", ell, cyl),
        ("ell-box", ell, bx),
        ("cyl-cyl", cyl, cyl),
        ("cyl-box", cyl, bx),
    ];
    for (name, sa, sb) in pairs {
        let ca = ConvexCollider::Primitive(sa);
        let cb = ConvexCollider::Primitive(sb);
        assert_eq!(
            classify_pair(&ca, &cb, true),
            PairRoute::GeneralConvex,
            "{name}"
        );
        let rec = collide_convex(
            &PosedConvexCollider::from_shape(sa, p_a),
            &PosedConvexCollider::from_shape(sb, p_b),
            &ContactQuery::EXACT,
            &cfg,
            &mut scratch,
            None,
            &mut out,
        )
        .expect(name);
        assert!(!rec.used_analytic, "{name}");
        assert!(rec.count >= 1, "{name}: expected overlapping contact");
        for c in &out[..rec.count] {
            assert_valid_frame(c);
            assert!(
                c.distance <= 0.0,
                "{name}: expected penetration, got {}",
                c.distance
            );
            // Normal points from A (at origin) toward B (at +x).
            assert!(c.normal[0] > 0.2, "{name}: normal={:?}", c.normal);
        }
    }

    // Hull & HFieldPrism pairs also resolve cleanly.
    let foot = robot_foot_hull();
    let prism = sample_prism();
    let plane = PosedConvexCollider::from_shape(ColliderShape::Plane, ColliderPose::IDENTITY);
    let foot_posed =
        PosedConvexCollider::from_hull(&foot, ColliderPose::from_translation([0.0, 0.0, 0.015]));
    let prism_posed = PosedConvexCollider::from_hfield_prism(prism, ColliderPose::IDENTITY);

    let r_pf = collide_convex(
        &plane,
        &foot_posed,
        &ContactQuery::EXACT,
        &cfg,
        &mut scratch,
        None,
        &mut out,
    )
    .expect("plane-foot");
    assert_eq!(r_pf.count, 4);
    assert_eq!(r_pf.patch_kind, PatchKind::PlaneConvex);
    for c in &out[..4] {
        assert_valid_frame(c);
        assert!((c.distance + 0.005).abs() <= 1.0e-12);
    }

    let r_hf = collide_convex(
        &prism_posed,
        &foot_posed,
        &ContactQuery::EXACT,
        &cfg,
        &mut scratch,
        None,
        &mut out,
    )
    .expect("prism-foot");
    assert_eq!(r_hf.count, 4);
    assert_eq!(r_hf.patch_kind, PatchKind::FaceFace);
    for c in &out[..4] {
        assert_valid_frame(c);
        assert!((c.distance + 0.005).abs() <= 1.0e-12);
    }
}

#[test]
fn g0_analytic_vs_gjk_epa_parity_in_contact_adapter() {
    let mut cfg_analytic = GeneralContactConfig::default();
    cfg_analytic.max_contacts = 8;
    let cfg_gjk = GeneralContactConfig {
        max_iterations: 256,
        tolerance: 1.0e-12,
        max_contacts: 4,
        enable_multiccd: true,
        prefer_analytic_primitives: false,
        fix_smooth_normals: true,
    };
    let mut scratch = GjkEpaScratch::new(cfg_gjk.max_iterations);
    let mut out_a = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];
    let mut out_g = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];
    let query = ContactQuery::new(0.2);

    let cases = [
        (
            "sphere-box-shallow",
            ColliderShape::Sphere { radius: 0.3 },
            ColliderPose::from_translation([1.15, 0.1, -0.05]),
            ColliderShape::Box {
                half_extents: [1.0, 0.8, 0.6],
            },
            ColliderPose::IDENTITY,
            true,
        ),
        (
            "capsule-box-shallow",
            ColliderShape::Capsule {
                radius: 0.2,
                half_length: 0.3,
            },
            ColliderPose::from_axis_angle([1.1, 0.0, 0.0], [1.0, 0.2, 0.0], 0.3).expect("cap"),
            ColliderShape::Box {
                half_extents: [1.0, 0.8, 0.6],
            },
            ColliderPose::IDENTITY,
            true,
        ),
        (
            "sphere-cyl-shallow",
            ColliderShape::Sphere { radius: 0.25 },
            ColliderPose::from_translation([0.9, 0.0, 0.1]),
            ColliderShape::Cylinder {
                radius: 0.8,
                half_length: 0.6,
            },
            ColliderPose::IDENTITY,
            true,
        ),
        (
            "box-box-rot",
            ColliderShape::Box {
                half_extents: [0.5, 0.4, 0.3],
            },
            ColliderPose::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.2).expect("b1"),
            ColliderShape::Box {
                half_extents: [0.4, 0.35, 0.25],
            },
            ColliderPose::from_axis_angle([0.75, 0.04, 0.01], [0.2, -0.5, 0.8], 0.4).expect("b2"),
            false,
        ),
    ];

    for (name, sa, pa, sb, pb, expect_shrunk) in cases {
        let a = PosedConvexCollider::from_shape(sa, pa);
        let b = PosedConvexCollider::from_shape(sb, pb);
        let ra = collide_convex(
            &a,
            &b,
            &query,
            &cfg_analytic,
            &mut scratch,
            None,
            &mut out_a,
        )
        .expect(name);
        let rg =
            collide_convex(&a, &b, &query, &cfg_gjk, &mut scratch, None, &mut out_g).expect(name);
        assert!(ra.used_analytic && !rg.used_analytic, "{name}");
        assert!(ra.count >= 1 && rg.count >= 1, "{name}");
        let da = out_a[..ra.count]
            .iter()
            .map(|c| c.distance)
            .fold(f64::INFINITY, f64::min);
        let dg = out_g[..rg.count]
            .iter()
            .map(|c| c.distance)
            .fold(f64::INFINITY, f64::min);
        assert!(
            (da - dg).abs() <= 1.0e-12,
            "{name}: analytic={da} gjk={dg} err={:e}",
            (da - dg).abs()
        );
        if expect_shrunk {
            assert!(rg.used_shrunk_core, "{name}");
            assert_eq!(rg.epa_iterations, 0, "{name}");
        }
    }
}

#[test]
fn g2_swap_symmetry_exact_mirror_contacts() {
    let foot = robot_foot_hull();
    let box_hull = ConvexHull::box_hull([0.2, 0.15, 0.1]).expect("box hull");
    let prism = sample_prism();
    let cfg = GeneralContactConfig::default();
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let mut ab = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];
    let mut ba = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];

    let pairs: [(&str, PosedConvexCollider<'_>, PosedConvexCollider<'_>); 5] = [
        (
            "cyl-box",
            PosedConvexCollider::from_shape(
                ColliderShape::Cylinder {
                    radius: 0.3,
                    half_length: 0.4,
                },
                ColliderPose::from_axis_angle([0.0, 0.0, 0.0], [1.0, 0.3, 0.0], 0.15).expect("c"),
            ),
            PosedConvexCollider::from_shape(
                ColliderShape::Box {
                    half_extents: [0.35, 0.25, 0.3],
                },
                ColliderPose::from_translation([0.5, 0.05, 0.0]),
            ),
        ),
        (
            "ell-cap",
            PosedConvexCollider::from_shape(
                ColliderShape::Ellipsoid {
                    radii: [0.4, 0.25, 0.3],
                },
                ColliderPose::IDENTITY,
            ),
            PosedConvexCollider::from_shape(
                ColliderShape::Capsule {
                    radius: 0.15,
                    half_length: 0.25,
                },
                ColliderPose::from_axis_angle([0.45, 0.04, 0.02], [0.0, 1.0, 0.0], 0.4).expect("k"),
            ),
        ),
        (
            "plane-hull",
            PosedConvexCollider::from_shape(ColliderShape::Plane, ColliderPose::IDENTITY),
            PosedConvexCollider::from_hull(
                &foot,
                ColliderPose::from_translation([0.1, -0.1, 0.012]),
            ),
        ),
        (
            "hull-prism",
            PosedConvexCollider::from_hull(
                &foot,
                ColliderPose::from_translation([0.0, 0.0, 0.014]),
            ),
            PosedConvexCollider::from_hfield_prism(prism, ColliderPose::IDENTITY),
        ),
        (
            "hull-hull-identical",
            PosedConvexCollider::from_hull(
                &box_hull,
                ColliderPose::from_translation([0.0, 0.0, 0.0]),
            ),
            PosedConvexCollider::from_hull(
                &box_hull,
                ColliderPose::from_translation([0.0, 0.0, 0.16]),
            ),
        ),
    ];

    for hint in [None, Some([0.3, 0.9, -0.1])] {
        let query = ContactQuery {
            margin: 0.01,
            tangent_hint_world: hint,
        };
        for (name, a, b) in &pairs {
            let rab = collide_convex(a, b, &query, &cfg, &mut scratch, None, &mut ab).expect(name);
            let rba = collide_convex(b, a, &query, &cfg, &mut scratch, None, &mut ba).expect(name);
            assert_eq!(rab.count, rba.count, "{name} count");
            assert!(rab.count >= 1, "{name} nonempty");
            assert_ne!(rab.swapped, rba.swapped, "{name} canonical swap");
            for i in 0..rab.count {
                let flipped = ba[i].flipped();
                assert_eq!(ab[i].position, flipped.position, "{name}[{i}] position");
                assert_eq!(ab[i].distance, flipped.distance, "{name}[{i}] distance");
                assert_eq!(ab[i].normal, flipped.normal, "{name}[{i}] normal");
                assert_eq!(ab[i].tangent1, flipped.tangent1, "{name}[{i}] tangent1");
                assert_eq!(ab[i].tangent2, flipped.tangent2, "{name}[{i}] tangent2");
                assert!(norm3(sub3(ab[i].witness_1(), ba[i].witness_2())) <= 1.0e-15);
                assert!(norm3(sub3(ab[i].witness_2(), ba[i].witness_1())) <= 1.0e-15);
            }
        }
    }
}

#[test]
fn g2_flat_foot_zero_chatter_patch_stability() {
    let foot = robot_foot_hull();
    let prism = PosedConvexCollider::from_hfield_prism(sample_prism(), ColliderPose::IDENTITY);
    let plane = PosedConvexCollider::from_shape(ColliderShape::Plane, ColliderPose::IDENTITY);
    let cfg = GeneralContactConfig::default();
    let query = ContactQuery::new(0.008);
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let fp = scratch.allocation_fingerprint();
    let mut warm_prism = CcdWarmStart::default();
    let mut out = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];

    for frame in 0..20 {
        let t = frame as f64;
        let tilt = (1.2_f64 * (0.4 * t).sin()).to_radians();
        let yaw = 0.05 * t;
        let q_yaw =
            ColliderPose::from_axis_angle([0.02 * t - 0.2, 0.01 * t, 0.016], [0.0, 0.0, 1.0], yaw)
                .expect("yaw");
        let q_tilt = ColliderPose::from_axis_angle([0.0; 3], [0.0, 1.0, 0.0], tilt).expect("tilt");
        let foot_posed = PosedConvexCollider::from_hull(&foot, q_yaw.compose(&q_tilt));

        for (label, ground, use_warm) in [("plane", &plane, false), ("prism", &prism, true)] {
            let rec = collide_convex(
                ground,
                &foot_posed,
                &query,
                &cfg,
                &mut scratch,
                if use_warm {
                    Some(&mut warm_prism)
                } else {
                    None
                },
                &mut out,
            )
            .expect(label);
            assert_eq!(
                rec.count, 4,
                "{label} frame {frame}: chatter drop to {}",
                rec.count
            );
            for c in &out[..4] {
                assert_valid_frame(c);
                assert!(c.distance <= query.margin + 1.0e-12);
            }
            // Non-degenerate support polygon area on every frame.
            let ca = sub3(out[0].position, out[2].position);
            let db = sub3(out[1].position, out[3].position);
            let area = 0.5 * norm3(cross3(ca, db));
            assert!(
                area > 0.01,
                "{label} frame {frame}: collapsed patch area {area:e}"
            );
        }
        assert_eq!(
            scratch.allocation_fingerprint(),
            fp,
            "reallocated on frame {frame}"
        );
    }
}

#[test]
fn g3_contact_adapter_refusals() {
    let plane = PosedConvexCollider::from_shape(ColliderShape::Plane, ColliderPose::IDENTITY);
    let sph = PosedConvexCollider::from_shape(
        ColliderShape::Sphere { radius: 0.2 },
        ColliderPose::IDENTITY,
    );
    let cfg = GeneralContactConfig::default();
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let mut out = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];

    assert_eq!(
        classify_pair(&plane.collider, &plane.collider, true),
        PairRoute::NoContactModel
    );
    assert_eq!(
        collide_convex(
            &plane,
            &plane,
            &ContactQuery::EXACT,
            &cfg,
            &mut scratch,
            None,
            &mut out
        ),
        Err(GeneralContactError::NoContactModel)
    );
    for bad_cfg in [
        GeneralContactConfig {
            max_iterations: 0,
            ..cfg
        },
        GeneralContactConfig {
            max_iterations: 1001,
            ..cfg
        },
        GeneralContactConfig {
            max_contacts: 0,
            ..cfg
        },
        GeneralContactConfig {
            max_contacts: 9,
            ..cfg
        },
        GeneralContactConfig {
            tolerance: 0.0,
            ..cfg
        },
    ] {
        assert!(matches!(
            collide_convex(
                &sph,
                &sph,
                &ContactQuery::EXACT,
                &bad_cfg,
                &mut scratch,
                None,
                &mut out
            ),
            Err(GeneralContactError::InvalidConfig(_))
        ));
    }

    let cyl = PosedConvexCollider::from_shape(
        ColliderShape::Cylinder {
            radius: 0.2,
            half_length: 0.3,
        },
        ColliderPose::IDENTITY,
    );
    let mut tiny_out = [ContactPoint::ZERO; 2];
    assert!(matches!(
        collide_convex(
            &cyl,
            &cyl,
            &ContactQuery::EXACT,
            &cfg,
            &mut scratch,
            None,
            &mut tiny_out
        ),
        Err(GeneralContactError::Geometry(
            PrimitiveError::ContactBufferTooSmall {
                needed: 4,
                available: 2
            }
        ))
    ));
    let mut tiny_scratch = GjkEpaScratch::new(8);
    assert!(matches!(
        collide_convex(
            &cyl,
            &cyl,
            &ContactQuery::EXACT,
            &cfg,
            &mut tiny_scratch,
            None,
            &mut out
        ),
        Err(GeneralContactError::Ccd(GjkEpaError::ScratchTooSmall {
            needed_iterations: 128,
            capacity_iterations: 8
        }))
    ));
}

#[test]
fn epa_smooth_normal_refinement_eliminates_rolling_cylinder_and_ellipsoid_jitter() {
    let mut scratch = GjkEpaScratch::default();
    let mut out = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];
    let cfg = GeneralContactConfig {
        prefer_analytic_primitives: false,
        fix_smooth_normals: true,
        ..GeneralContactConfig::default()
    };

    // Tilted ellipsoid deeply penetrating a box face -> EPA runs and smooth normal refines
    // accurately along the true outward normal (no polytope facet jitter, swap-symmetric).
    let ell = PosedConvexCollider::from_shape(
        ColliderShape::Ellipsoid {
            radii: [0.30, 0.20, 0.15],
        },
        ColliderPose::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.35).unwrap(),
    );
    let box_b = PosedConvexCollider::from_shape(
        ColliderShape::Box {
            half_extents: [0.5, 0.5, 0.5],
        },
        ColliderPose::from_translation([0.0, 0.0, -0.64]),
    );
    let rec_ab = collide_convex(&ell, &box_b, &ContactQuery::EXACT, &cfg, &mut scratch, None, &mut out)
        .expect("ellipsoid-box");
    assert!(rec_ab.count >= 1);
    assert_eq!(rec_ab.epa_status, fs_contact::multiccd::EpaStatus::Success);
    // Outward normal from ellipsoid toward box below must point along -z to high accuracy!
    assert!(
        (out[0].normal[2] + 1.0).abs() < 1.0e-6,
        "expected refined normal [0,0,-1], got {:?}",
        out[0].normal
    );

    // Argument-swap symmetry holds identically with fix_smooth_normals enabled.
    let mut out_ba = [ContactPoint::ZERO; MAX_MULTICCD_CONTACTS];
    let rec_ba = collide_convex(&box_b, &ell, &ContactQuery::EXACT, &cfg, &mut scratch, None, &mut out_ba)
        .expect("box-ellipsoid");
    assert_eq!(rec_ba.count, rec_ab.count);
    for k in 0..3 {
        assert!((out[0].normal[k] + out_ba[0].normal[k]).abs() < 1.0e-12);
    }
}
