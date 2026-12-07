//! Full-`SO(3)` scene bodies (bead `frankensim-mujoco-robotics-k6d9k.15`).
//!
//! - a `SceneBody::Primitive` at any rotation reports the exact sphere
//!   overlap (radius minus signed distance), checked against closed forms
//!   computed here per shape;
//! - legacy yawed boxes and half-spaces lower to the same shape + pose the
//!   shared narrowphase consumes, with identical overlap depths;
//! - `fs-ga` quaternion and `SE(3)` construction agree with
//!   `fs_ga::Quat::rotate`;
//! - the scene scan, its prepared form and the bounding-sphere reject agree
//!   for rotated primitives;
//! - malformed shapes and poses are refused with a named error.

use fs_query::primitives::{ColliderPose, ColliderShape, PrimitiveError};
use fs_scene::{BodyRole, SceneBody, SceneError, StaticScene};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
        lo + (hi - lo) * unit
    }

    fn quaternion(&mut self) -> [f64; 4] {
        loop {
            let q = [
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            ];
            let n2: f64 = q.iter().map(|v| v * v).sum();
            if n2 > 1e-3 && n2 <= 1.0 {
                return q;
            }
        }
    }

    fn point(&mut self, spread: f64) -> [f64; 3] {
        [
            self.range(-spread, spread),
            self.range(-spread, spread),
            self.range(-spread, spread),
        ]
    }
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Exact signed distance to a centred, axis-aligned shape, written out
/// independently of `fs-query` (ellipsoids excluded: no closed form).
fn closed_form_sd(shape: &ColliderShape, p: [f64; 3]) -> f64 {
    match *shape {
        ColliderShape::Plane => p[2],
        ColliderShape::Sphere { radius } => norm(p) - radius,
        ColliderShape::Capsule {
            radius,
            half_length,
        } => {
            let z = p[2].clamp(-half_length, half_length);
            norm([p[0], p[1], p[2] - z]) - radius
        }
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => {
            let radial = (p[0] * p[0] + p[1] * p[1]).sqrt() - radius;
            let axial = p[2].abs() - half_length;
            let outside =
                (radial.max(0.0) * radial.max(0.0) + axial.max(0.0) * axial.max(0.0)).sqrt();
            outside + radial.max(axial).min(0.0)
        }
        ColliderShape::Box { half_extents: h } => {
            let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
            let outside = norm([q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)]);
            outside + q[0].max(q[1]).max(q[2]).min(0.0)
        }
        ColliderShape::Ellipsoid { .. } => unreachable!("no closed form"),
    }
}

#[test]
fn rotated_primitives_report_the_exact_sphere_overlap() {
    let shapes = [
        ColliderShape::Plane,
        ColliderShape::Sphere { radius: 0.4 },
        ColliderShape::Capsule {
            radius: 0.15,
            half_length: 0.5,
        },
        ColliderShape::Cylinder {
            radius: 0.3,
            half_length: 0.45,
        },
        ColliderShape::Box {
            half_extents: [0.6, 0.2, 0.35],
        },
    ];
    let mut rng = Rng(0x15_5C);
    for shape in shapes {
        for case in 0..2_000 {
            let pose =
                ColliderPose::from_quaternion(rng.point(1.0), rng.quaternion()).expect("pose");
            let body = SceneBody::primitive(shape, pose);
            let centre = {
                let local = rng.point(1.0);
                pose.transform_point(local)
            };
            let radius = rng.range(0.01, 0.5);
            let local = pose.inverse_transform_point(centre);
            let expected = (radius - closed_form_sd(&shape, local)).max(0.0);
            let depth = body.sphere_overlap_depth(&centre, radius);
            assert!(
                (depth - expected).abs() <= 1e-12,
                "{:?} case {case}: {depth} vs {expected}",
                shape.kind()
            );
        }
    }
}

#[test]
fn rotated_ellipsoid_overlap_matches_its_principal_axes() {
    // On a principal axis the closest boundary point is the axis end when
    // that semi-axis is the shortest one through the point's direction.
    let radii = [0.6, 0.35, 0.2];
    let pose =
        ColliderPose::from_axis_angle([0.3, -0.1, 0.8], [1.0, 2.0, -0.5], 1.1).expect("pose");
    let body = SceneBody::primitive(ColliderShape::Ellipsoid { radii }, pose);
    for (k, r) in radii.iter().enumerate() {
        let axis = pose.axis(k);
        for offset in [0.05, 0.3] {
            let centre = [
                pose.position[0] + axis[0] * (r + offset),
                pose.position[1] + axis[1] * (r + offset),
                pose.position[2] + axis[2] * (r + offset),
            ];
            let depth = body.sphere_overlap_depth(&centre, 0.4);
            assert!(
                (depth - (0.4 - offset).max(0.0)).abs() <= 1e-12,
                "axis {k} offset {offset}: {depth}"
            );
        }
    }
    // The centre exits through the shortest semi-axis.
    let depth = body.sphere_overlap_depth(&pose.position, 0.1);
    assert!((depth - 0.3).abs() <= 1e-12, "{depth}");
}

#[test]
fn legacy_bodies_lower_to_the_same_primitive() {
    let mut rng = Rng(0xB0);
    for case in 0..500 {
        let yaw = rng.range(-4.0, 4.0);
        let legacy = SceneBody::Box {
            center_m: rng.point(2.0),
            half_extents_m: [
                rng.range(0.1, 1.0),
                rng.range(0.1, 1.0),
                rng.range(0.1, 1.0),
            ],
            yaw_rad: yaw,
        };
        let (shape, pose) = legacy.collider();
        pose.validate().expect("yaw rotation is orthonormal");
        let lowered = SceneBody::primitive(shape, pose);
        assert!(
            lowered.convex_support_map().is_some(),
            "box keeps its support map"
        );
        assert!(lowered.primitive_support_map().is_some());
        for _ in 0..20 {
            let centre = rng.point(2.5);
            let radius = rng.range(0.01, 0.6);
            let a = legacy.sphere_overlap_depth(&centre, radius);
            let b = lowered.sphere_overlap_depth(&centre, radius);
            assert!((a - b).abs() <= 1e-12, "box case {case}: {a} vs {b}");
            assert!(
                (legacy.signed_distance_m(&centre) - lowered.signed_distance_m(&centre)).abs()
                    <= 1e-12
            );
        }
    }
    for case in 0..500 {
        let mut normal = rng.point(1.0);
        let l = norm(normal);
        if l < 1e-3 {
            continue;
        }
        normal = [normal[0] / l, normal[1] / l, normal[2] / l];
        let offset = rng.range(-1.0, 1.0);
        let legacy = SceneBody::HalfSpace {
            normal_m: normal,
            offset_m: offset,
        };
        let (shape, pose) = legacy.collider();
        assert_eq!(shape, ColliderShape::Plane);
        pose.validate()
            .expect("frame from make_contact_frame is a rotation");
        let lowered = SceneBody::primitive(shape, pose);
        for _ in 0..20 {
            let centre = rng.point(2.0);
            let radius = rng.range(0.01, 0.6);
            let a = legacy.sphere_overlap_depth(&centre, radius);
            let b = lowered.sphere_overlap_depth(&centre, radius);
            assert!((a - b).abs() <= 1e-12, "half-space case {case}: {a} vs {b}");
        }
        assert_eq!(lowered.center_m(), None, "a plane is unbounded");
        assert_eq!(lowered.bounding_radius_m(), None);
    }
}

#[test]
fn fs_ga_rotations_build_the_same_pose() {
    let mut rng = Rng(0x6A);
    let shape = ColliderShape::Box {
        half_extents: [0.5, 0.25, 0.1],
    };
    let mut se3_cases = 0;
    for case in 0..1_000 {
        let q = rng.quaternion();
        let quat = fs_ga::Quat {
            w: q[0],
            x: q[1],
            y: q[2],
            z: q[3],
        };
        let centre = rng.point(1.0);
        let body = SceneBody::primitive_from_quat(shape, centre, quat).expect("admits");
        let SceneBody::Primitive { pose, .. } = body else {
            panic!("primitive expected");
        };
        for k in 0..3 {
            let mut e = [0.0; 3];
            e[k] = 1.0;
            let r = quat.rotate(fs_ga::Vec3::new(e[0], e[1], e[2]));
            let axis = pose.axis(k);
            let err = (axis[0] - r.x)
                .abs()
                .max((axis[1] - r.y).abs())
                .max((axis[2] - r.z).abs());
            assert!(err <= 1e-14, "case {case} axis {k}: {err}");
        }
        assert_eq!(pose.position, centre);

        // The same rotation as an SE(3) motion.
        let n = (q.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let unit = fs_ga::Quat {
            w: q[0] / n,
            x: q[1] / n,
            y: q[2] / n,
            z: q[3] / n,
        };
        let Ok(so3) = fs_ga::So3::try_from_quat(unit) else {
            continue;
        };
        let motion = fs_ga::Se3::from_parts(so3, fs_ga::Vec3::new(centre[0], centre[1], centre[2]))
            .expect("motion");
        let from_motion = SceneBody::primitive_from_se3(shape, motion).expect("admits");
        let SceneBody::Primitive { pose: pose2, .. } = from_motion else {
            panic!("primitive expected");
        };
        for k in 0..3 {
            let (a, b) = (pose.axis(k), pose2.axis(k));
            let err = (a[0] - b[0])
                .abs()
                .max((a[1] - b[1]).abs())
                .max((a[2] - b[2]).abs());
            assert!(err <= 1e-12, "case {case} se3 axis {k}: {err}");
        }
        for k in 0..3 {
            assert!(
                (pose2.position[k] - centre[k]).abs() <= 1e-12,
                "case {case} se3 translation"
            );
        }
        se3_cases += 1;
    }
    assert!(se3_cases >= 900, "only {se3_cases} SE(3) cases admitted");
}

#[test]
fn scene_scan_prepared_scan_and_reject_agree_for_rotated_primitives() {
    let mut scene = StaticScene::new();
    let tilted =
        ColliderPose::from_axis_angle([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.2).expect("pose");
    scene
        .push(
            SceneBody::primitive(ColliderShape::Plane, tilted),
            BodyRole::Support,
            0.002,
        )
        .expect("ground");
    let column =
        ColliderPose::from_axis_angle([1.0, 0.5, 0.6], [0.3, 1.0, 0.2], 0.9).expect("pose");
    scene
        .push(
            SceneBody::primitive(
                ColliderShape::Cylinder {
                    radius: 0.2,
                    half_length: 0.6,
                },
                column,
            ),
            BodyRole::KeepOut,
            0.0,
        )
        .expect("column");
    let cabinet =
        ColliderPose::from_axis_angle([-1.0, 0.0, 0.5], [0.0, 1.0, 1.0], -0.7).expect("pose");
    scene
        .push(
            SceneBody::primitive(
                ColliderShape::Box {
                    half_extents: [0.4, 0.3, 0.5],
                },
                cabinet,
            ),
            BodyRole::KeepOut,
            0.001,
        )
        .expect("cabinet");
    let prepared = scene.prepare();
    let mut rng = Rng(0x5C4);
    let mut hits = 0;
    for _ in 0..5_000 {
        let centre = [
            rng.range(-2.0, 2.0),
            rng.range(-1.5, 1.5),
            rng.range(-0.2, 1.5),
        ];
        let radius = rng.range(0.02, 0.3);
        let colliders = [(centre, radius)];
        let scan = scene.deepest_sphere_penetration(&colliders);
        // Reference: the exact depth for every body, no reject.
        let mut best: Option<(usize, f64)> = None;
        for (index, entry) in scene.entries().iter().enumerate() {
            let depth = entry.body.sphere_overlap_depth(&centre, radius);
            if depth > entry.skin_m {
                let excess = depth - entry.skin_m;
                if best.is_none_or(|(_, e)| excess > e) {
                    best = Some((index, excess));
                }
            }
            let fast = prepared[index].sphere_overlap_depth(&centre, radius);
            assert!((fast - depth).abs() <= 1e-15, "prepared depth");
            if depth > 0.0 {
                assert!(
                    prepared[index].may_breach(&centre, radius),
                    "reject dropped a hit"
                );
            }
        }
        match (scan, best) {
            (None, None) => {}
            (Some(hit), Some((index, excess))) => {
                hits += 1;
                assert_eq!(hit.body_index, index);
                assert!((hit.excess_m - excess).abs() <= 1e-15);
            }
            other => panic!("scan and reference disagree: {other:?}"),
        }
    }
    assert!(hits > 300, "only {hits} violations exercised");
}

#[test]
fn malformed_primitive_bodies_are_refused_by_name() {
    let mut scene = StaticScene::new();
    let skew = ColliderPose {
        position: [0.0; 3],
        rotation: [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    let refused = scene.push(
        SceneBody::primitive(ColliderShape::Sphere { radius: 0.1 }, skew),
        BodyRole::KeepOut,
        0.0,
    );
    assert!(matches!(
        refused,
        Err(SceneError::Primitive(PrimitiveError::InvalidPose { .. }))
    ));
    let mirror = ColliderPose {
        position: [0.0; 3],
        rotation: [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    assert!(matches!(
        scene.push(
            SceneBody::primitive(ColliderShape::Sphere { radius: 0.1 }, mirror),
            BodyRole::KeepOut,
            0.0
        ),
        Err(SceneError::Primitive(PrimitiveError::InvalidPose { .. }))
    ));
    assert!(matches!(
        scene.push(
            SceneBody::primitive(
                ColliderShape::Box {
                    half_extents: [0.1, -0.2, 0.3]
                },
                ColliderPose::IDENTITY
            ),
            BodyRole::KeepOut,
            0.0
        ),
        Err(SceneError::Primitive(PrimitiveError::InvalidShape { .. }))
    ));
    let zero = fs_ga::Quat {
        w: 0.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    assert!(matches!(
        SceneBody::primitive_from_quat(ColliderShape::Sphere { radius: 0.1 }, [0.0; 3], zero),
        Err(SceneError::Primitive(_))
    ));
    assert!(scene.is_empty(), "nothing refused was admitted");
}
