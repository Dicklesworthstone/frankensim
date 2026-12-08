//! Primitive-geometry battery (bead `frankensim-mujoco-robotics-k6d9k.15`).
//!
//! - frame law: `make_contact_frame` is orthonormal and right handed to
//!   1e-14 for 10,000 random normals and hints, at extreme scales, with
//!   exactly and nearly parallel hints, and on tilted planes (MuJoCo
//!   4.1.0 double-cross fix `ce23b6e70` / `#1949`);
//! - roller hints: `tangent1` is the hint's projection onto the tangent
//!   plane (mecanum +/-45 deg, omni 90 deg rollers);
//! - support maps: every bounded shape's support point maximizes `d . x`
//!   over dense boundary samples and lies on the boundary (ellipsoid:
//!   scale -> normalize -> scale);
//! - signed distance: the closest boundary point is on the boundary, at
//!   distance |sd|, along the outward normal, and no sampled boundary point
//!   is closer (ellipsoid via Eberly's bisection, including interior points
//!   on principal planes);
//! - segment closest points: Lagrange / Binet-Cauchy stabilization keeps
//!   near-parallel crossing segments exact; parallel segments yield the two
//!   overlap ends;
//! - the certified support-map bridge encloses analytic distances.

use asupersync::types::Budget;
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_query::convex_separation;
use fs_query::primitives::{
    ColliderPose, ColliderShape, PosedPrimitive, PrimitiveError, ShapeKind,
    ellipsoid_closest_point, make_contact_frame, segment_closest_weights,
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn direction(&mut self) -> [f64; 3] {
        loop {
            let v = [
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            ];
            let n2 = dot(v, v);
            if n2 > 1e-4 && n2 <= 1.0 {
                let inv = 1.0 / n2.sqrt();
                return [v[0] * inv, v[1] * inv, v[2] * inv];
            }
        }
    }

    fn quaternion(&mut self) -> [f64; 4] {
        let d = self.direction();
        let w = self.range(-1.0, 1.0);
        [w, d[0], d[1], d[2]]
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn assert_frame_law(f: &[[f64; 3]; 3], context: &str) {
    for row in f {
        assert!((norm(*row) - 1.0).abs() <= 1e-14, "{context}: unit {f:?}");
    }
    assert!(dot(f[0], f[1]).abs() <= 1e-14, "{context}: n.t1 {f:?}");
    assert!(dot(f[0], f[2]).abs() <= 1e-14, "{context}: n.t2 {f:?}");
    assert!(dot(f[1], f[2]).abs() <= 1e-14, "{context}: t1.t2 {f:?}");
    let det = dot(cross(f[0], f[1]), f[2]);
    assert!((det - 1.0).abs() <= 1e-14, "{context}: det {det} {f:?}");
}

#[test]
fn contact_frames_obey_the_frame_law_for_ten_thousand_normals() {
    let mut rng = Rng(0x15_F4A3);
    for case in 0..10_000 {
        let n = rng.direction();
        let scale = [1e-200, 1e-8, 1.0, 3.7, 1e150][case % 5];
        let normal = [n[0] * scale, n[1] * scale, n[2] * scale];
        let hint = match case % 4 {
            0 => None,
            1 => Some(rng.direction()),
            // Exactly parallel (either sign) to the normal.
            2 => Some([-n[0] * 2.0, -n[1] * 2.0, -n[2] * 2.0]),
            // Nearly parallel: a 1e-9 rad tilt.
            _ => {
                let off = rng.direction();
                Some([
                    n[0] + 1e-9 * off[0],
                    n[1] + 1e-9 * off[1],
                    n[2] + 1e-9 * off[2],
                ])
            }
        };
        let f = make_contact_frame(normal, hint).expect("nonzero finite normal");
        assert_frame_law(&f, &format!("case {case}"));
        for k in 0..3 {
            assert!((f[0][k] - n[k]).abs() <= 1e-15, "case {case}: normal kept");
        }
        // Sign symmetry: t1 depends only on the line of n.
        let g = make_contact_frame([-normal[0], -normal[1], -normal[2]], hint).expect("frame");
        for k in 0..3 {
            assert_eq!(g[0][k], -f[0][k], "case {case}");
            assert_eq!(g[1][k], f[1][k], "case {case}");
            assert_eq!(g[2][k], -f[2][k], "case {case}");
        }
    }
    assert_eq!(
        make_contact_frame([0.0; 3], None),
        Err(PrimitiveError::DegenerateNormal)
    );
    assert_eq!(
        make_contact_frame([f64::NAN, 0.0, 1.0], None),
        Err(PrimitiveError::DegenerateNormal)
    );
}

#[test]
fn tilted_plane_normals_get_orthonormal_frames() {
    // The #1949 regression: a plane tilted by arbitrary angles about an
    // arbitrary axis. Its normal is the rotated z axis; with the default
    // tangent (no hint) and with the plane's own x axis as hint, the frame
    // must stay orthonormal.
    let mut rng = Rng(1949);
    for case in 0..2_000 {
        let pose = ColliderPose::from_quaternion([0.0; 3], rng.quaternion()).expect("pose");
        let n = pose.axis(2);
        for hint in [None, Some(pose.axis(0)), Some([0.0, 1.0, 0.0])] {
            let f = make_contact_frame(n, hint).expect("frame");
            assert_frame_law(&f, &format!("tilt {case} hint {hint:?}"));
        }
    }
}

#[test]
fn roller_hints_set_the_first_tangent() {
    // Mecanum rollers at +/-45 deg and an omni roller at 90 deg to the
    // wheel plane: t1 must be the roller axis projected onto the tangent
    // plane, so an anisotropic friction cone can be written in this frame.
    let normal = [0.1, -0.2, 0.97];
    let n = {
        let l = norm(normal);
        [normal[0] / l, normal[1] / l, normal[2] / l]
    };
    let s = core::f64::consts::FRAC_1_SQRT_2;
    for roller in [[s, s, 0.0], [s, -s, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.3]] {
        let f = make_contact_frame(normal, Some(roller)).expect("frame");
        assert_frame_law(&f, "roller");
        let along = dot(roller, n);
        let p = [
            roller[0] - along * n[0],
            roller[1] - along * n[1],
            roller[2] - along * n[2],
        ];
        let l = norm(p);
        for k in 0..3 {
            assert!((f[1][k] - p[k] / l).abs() <= 1e-15, "roller {roller:?}");
        }
    }
}

fn shapes() -> Vec<ColliderShape> {
    vec![
        ColliderShape::Sphere { radius: 0.37 },
        ColliderShape::Capsule {
            radius: 0.21,
            half_length: 0.55,
        },
        ColliderShape::Ellipsoid {
            radii: [0.6, 0.25, 0.4],
        },
        ColliderShape::Cylinder {
            radius: 0.33,
            half_length: 0.45,
        },
        ColliderShape::Box {
            half_extents: [0.5, 0.2, 0.35],
        },
    ]
}

/// Dense boundary samples of a bounded shape (local frame).
fn boundary_samples(shape: &ColliderShape, rng: &mut Rng, count: usize) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let d = rng.direction();
        // Parametric boundary points, generated independently of the
        // support and distance code under test.
        match *shape {
            ColliderShape::Plane => unreachable!("bounded shapes only"),
            ColliderShape::Sphere { radius } => {
                out.push([d[0] * radius, d[1] * radius, d[2] * radius]);
            }
            ColliderShape::Ellipsoid { radii } => {
                out.push([d[0] * radii[0], d[1] * radii[1], d[2] * radii[2]]);
            }
            ColliderShape::Capsule {
                radius,
                half_length,
            } => {
                if rng.unit() < 0.5 {
                    let end = if d[2] >= 0.0 {
                        half_length
                    } else {
                        -half_length
                    };
                    out.push([d[0] * radius, d[1] * radius, d[2] * radius + end]);
                } else {
                    let t = rng.range(0.0, core::f64::consts::TAU);
                    out.push([
                        radius * t.cos(),
                        radius * t.sin(),
                        rng.range(-half_length, half_length),
                    ]);
                }
            }
            ColliderShape::Box { half_extents: h } => {
                let axis = (rng.next_u64() % 3) as usize;
                let mut p = [
                    rng.range(-h[0], h[0]),
                    rng.range(-h[1], h[1]),
                    rng.range(-h[2], h[2]),
                ];
                p[axis] = if rng.unit() < 0.5 { -h[axis] } else { h[axis] };
                out.push(p);
            }
            ColliderShape::Cylinder {
                radius,
                half_length,
            } => {
                if rng.unit() < 0.5 {
                    let r = radius * rng.unit().sqrt();
                    let t = rng.range(0.0, core::f64::consts::TAU);
                    let z = if rng.unit() < 0.5 {
                        -half_length
                    } else {
                        half_length
                    };
                    out.push([r * t.cos(), r * t.sin(), z]);
                } else {
                    let t = rng.range(0.0, core::f64::consts::TAU);
                    out.push([
                        radius * t.cos(),
                        radius * t.sin(),
                        rng.range(-half_length, half_length),
                    ]);
                }
            }
        }
    }
    out
}

#[test]
fn support_points_maximize_and_lie_on_the_boundary() {
    let mut rng = Rng(0x5EED);
    for shape in shapes() {
        let samples = boundary_samples(&shape, &mut rng, 4_000);
        for _ in 0..300 {
            let d = rng.direction();
            let s = shape.support_local(d).expect("bounded");
            assert!(
                shape.signed_distance_local(s).abs() <= 1e-12,
                "{:?}: support off boundary",
                shape.kind()
            );
            let best = dot(s, d);
            for x in &samples {
                assert!(
                    dot(*x, d) <= best + 1e-12,
                    "{:?}: support not maximal",
                    shape.kind()
                );
            }
        }
    }
}

#[test]
fn ellipsoid_support_is_scale_normalize_scale() {
    let radii = [0.6, 0.25, 0.4];
    let shape = ColliderShape::Ellipsoid { radii };
    let mut rng = Rng(77);
    for _ in 0..1_000 {
        let d = rng.direction();
        let s = shape.support_local(d).expect("bounded");
        let scaled = [d[0] * radii[0], d[1] * radii[1], d[2] * radii[2]];
        let l = norm(scaled);
        for k in 0..3 {
            assert!((s[k] - scaled[k] / l * radii[k]).abs() <= 1e-15);
        }
        // On the surface: (x/a)^2 + (y/b)^2 + (z/c)^2 = 1.
        let level: f64 = (0..3).map(|k| (s[k] / radii[k]) * (s[k] / radii[k])).sum();
        assert!((level - 1.0).abs() <= 1e-14);
    }
}

#[test]
fn signed_distance_closest_points_are_exact_and_minimal() {
    let mut rng = Rng(0xD15);
    for shape in shapes() {
        let samples = boundary_samples(&shape, &mut rng, 6_000);
        let reach = shape.bounding_radius().expect("bounded");
        for case in 0..400 {
            let p = {
                let d = rng.direction();
                let r = rng.range(0.0, 1.6 * reach);
                [d[0] * r, d[1] * r, d[2] * r]
            };
            let (closest, sd) = shape.closest_boundary_local(p);
            let ctx = format!("{:?} case {case} p {p:?}", shape.kind());
            // On the boundary.
            assert!(shape.signed_distance_local(closest).abs() <= 1e-12, "{ctx}");
            // At distance |sd|.
            assert!((norm(sub(p, closest)) - sd.abs()).abs() <= 1e-12, "{ctx}");
            // No sampled boundary point is strictly closer.
            for x in &samples {
                assert!(norm(sub(p, *x)) >= sd.abs() - 1e-12, "{ctx}: sample closer");
            }
        }
    }
}

#[test]
fn ellipsoid_closest_point_satisfies_the_lagrange_condition() {
    let mut rng = Rng(0xE11);
    for case in 0..3_000 {
        let radii = [
            rng.range(0.1, 1.0),
            rng.range(0.1, 1.0),
            rng.range(0.1, 1.0),
        ];
        let mut p = [
            rng.range(-1.5, 1.5),
            rng.range(-1.5, 1.5),
            rng.range(-1.5, 1.5),
        ];
        // Exercise every planar special case, inside and out.
        match case % 5 {
            1 => p[2] = 0.0,
            2 => p[1] = 0.0,
            3 => {
                p[0] = 0.0;
                p[2] = 0.0;
            }
            4 => p = [p[0] * 0.05, p[1] * 0.05, 0.0],
            _ => {}
        }
        let (x, sd) = ellipsoid_closest_point(radii, p);
        let level: f64 = (0..3).map(|k| (x[k] / radii[k]) * (x[k] / radii[k])).sum();
        assert!((level - 1.0).abs() <= 1e-12, "case {case}: level {level}");
        let gap = sub(p, x);
        assert!((norm(gap) - sd.abs()).abs() <= 1e-12, "case {case}");
        let inside_level: f64 = (0..3).map(|k| (p[k] / radii[k]) * (p[k] / radii[k])).sum();
        assert_eq!(sd < 0.0, inside_level < 1.0, "case {case}: sign");
        // The gap is parallel to the outward normal at x (Lagrange).
        if norm(gap) > 1e-9 {
            let g = [
                x[0] / (radii[0] * radii[0]),
                x[1] / (radii[1] * radii[1]),
                x[2] / (radii[2] * radii[2]),
            ];
            let c = cross(gap, g);
            assert!(
                norm(c) <= 1e-9 * norm(gap) * norm(g),
                "case {case}: not normal"
            );
            let outward = dot(gap, g) * sd >= 0.0;
            assert!(outward, "case {case}: gap must point along sd * normal");
        }
    }
    // The centre of a prolate ellipsoid exits through the shortest semi-axis.
    let (x, sd) = ellipsoid_closest_point([0.5, 0.3, 0.2], [0.0; 3]);
    assert_eq!(x, [0.0, 0.0, 0.2]);
    assert!((sd + 0.2).abs() <= 1e-15);
}

#[test]
fn near_parallel_segments_keep_their_exact_closest_distance() {
    // Segment 1 along x at z = 0; segment 2 rotated by `angle` about z at
    // height dz. Their projections cross at the origin, so the minimum
    // distance is dz for every nonzero angle (and for angle 0, where the
    // overlap ends are the two closest pairs).
    let dz = 0.1;
    let half = 1.0;
    for angle in [0.0, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 0.5] {
        let (s, c) = f64::sin_cos(angle);
        let a = [-half, 0.0, 0.0];
        let b = [half, 0.0, 0.0];
        let cc = [-half * c, -half * s, dz];
        let d = [half * c, half * s, dz];
        let w = segment_closest_weights(a, b, cc, d);
        let parallel = (s * s) <= 1e-8 * (1.0 - 1e-12);
        if parallel {
            assert_eq!(w.count, 2, "angle {angle}");
        }
        let mut best = f64::INFINITY;
        for pair in w.weights.iter().take(w.count) {
            let p = [a[0] + pair[0] * (b[0] - a[0]), 0.0, 0.0];
            let q = [
                cc[0] + pair[1] * (d[0] - cc[0]),
                cc[1] + pair[1] * (d[1] - cc[1]),
                dz,
            ];
            best = best.min(norm(sub(q, p)));
        }
        // Non-parallel: exact. Parallel cut-off: the overlap ends sit at
        // most (half * sin)^2 / (2 dz) above the true minimum.
        let bound = if w.count == 2 {
            (half * s) * (half * s) / dz + 1e-15
        } else {
            1e-15
        };
        assert!((best - dz).abs() <= bound, "angle {angle}: {best} vs {dz}");
    }
    // Exactly parallel overlapping segments: the two overlap ends.
    let w = segment_closest_weights([0.0; 3], [2.0, 0.0, 0.0], [1.0, 0.5, 0.0], [3.0, 0.5, 0.0]);
    assert_eq!(w.count, 2);
    assert_eq!(w.weights[0], [0.5, 0.0]);
    assert_eq!(w.weights[1], [1.0, 0.5]);
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x15,
                kernel_id: 15,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

#[test]
fn support_map_bridge_encloses_the_analytic_distance() {
    let ball = PosedPrimitive::new(
        ColliderShape::Sphere { radius: 0.25 },
        ColliderPose::from_translation([2.0, 0.0, 0.0]),
    )
    .expect("sphere");
    let tilted = ColliderPose::from_axis_angle([0.0; 3], [0.3, 0.9, -0.2], 0.7).expect("pose");
    let cube = PosedPrimitive::new(
        ColliderShape::Box {
            half_extents: [0.4, 0.3, 0.2],
        },
        tilted,
    )
    .expect("box");
    let a = ball.support_map().expect("bounded");
    let b = cube.support_map().expect("bounded");
    let exact = cube.signed_distance([2.0, 0.0, 0.0]) - 0.25;
    let sep = with_cx(|cx| convex_separation(&a, &b, 4_096, cx)).expect("separation");
    assert!(sep.lo <= exact && exact <= sep.hi, "{sep:?} vs {exact}");
    assert!(sep.separation_proven);
    // A box is nonsmooth: the width is honest and bounded, not tight.
    assert!(sep.hi - sep.lo < 0.05, "{sep:?}");

    let plane = PosedPrimitive::new(ColliderShape::Plane, ColliderPose::IDENTITY).expect("plane");
    assert!(
        plane.support_map().is_none(),
        "an infinite plane has no support map"
    );
    assert_eq!(plane.kind(), ShapeKind::Plane);
}

#[test]
fn malformed_shapes_and_poses_are_refused_by_name() {
    assert!(matches!(
        ColliderShape::Capsule {
            radius: 0.1,
            half_length: 0.0
        }
        .validate(),
        Err(PrimitiveError::InvalidShape {
            kind: ShapeKind::Capsule,
            ..
        })
    ));
    assert!(matches!(
        ColliderShape::Ellipsoid {
            radii: [0.1, f64::NAN, 0.2]
        }
        .validate(),
        Err(PrimitiveError::InvalidShape { .. })
    ));
    assert!(ColliderPose::from_quaternion([0.0; 3], [0.0; 4]).is_err());
    assert!(
        ColliderPose::from_quaternion([f64::INFINITY, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]).is_err()
    );
    assert!(ColliderPose::from_axis_angle([0.0; 3], [0.0; 3], 1.0).is_err());
    let unnormalized = ColliderPose::from_quaternion([0.0; 3], [2.0, 0.0, 0.0, 2.0]).expect("pose");
    unnormalized.validate().expect("normalized on construction");
}

#[test]
fn g0_ellipsoid_closest_point_near_axis_no_cancellation() {
    let radii = [3.0, 2.0, 1.0];
    // Interior points inside the evolute with tiny minor-axis coordinates
    // where unshifted `s + 1.0` loses precision (1e-14 -> 1.34e-2 error) or
    // divides by zero (1e-18 -> NaN/inf).
    for &z in &[1.0e-14_f64, 1.0e-18, 1.0e-30, 1.0e-200] {
        let (pt, sd) = ellipsoid_closest_point(radii, [0.5, 0.4, z]);
        assert!(pt.iter().all(|v| v.is_finite()) && sd.is_finite() && sd < 0.0);
        let level = (pt[0] / radii[0]) * (pt[0] / radii[0])
            + (pt[1] / radii[1]) * (pt[1] / radii[1])
            + (pt[2] / radii[2]) * (pt[2] / radii[2]);
        assert!(
            (level - 1.0).abs() <= 1.0e-14,
            "z={z:e}: pt={pt:?}, level-1={:e}",
            level - 1.0
        );
        // Planar ellipse path (y[0] == 0) must also stay cancellation-free.
        let (pt2, sd2) = ellipsoid_closest_point(radii, [0.0, 0.4, z]);
        assert!(pt2.iter().all(|v| v.is_finite()) && sd2.is_finite() && sd2 < 0.0);
        let level2 =
            (pt2[1] / radii[1]) * (pt2[1] / radii[1]) + (pt2[2] / radii[2]) * (pt2[2] / radii[2]);
        assert!(
            (level2 - 1.0).abs() <= 1.0e-14,
            "ellipse z={z:e}: pt={pt2:?}, level-1={:e}",
            level2 - 1.0
        );
    }
}
