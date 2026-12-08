//! Gauntlet G0/G1/G2/G3 integration tests for [`fs_contact::heightfield`]
//! (bead `frankensim-mujoco-robotics-k6d9k.16`).
//!
//! Covers:
//! - G0 flat-seam ghost-catch regression across 20+ grid seams for all 5
//!   bounded primitives (`Sphere`, `Capsule`, `Box`, `Cylinder`, `Ellipsoid`),
//!   verifying `n == [0, 0, 1]` to `<= 1e-14` and exact zero ghost impulse;
//! - G1 inclined-plane oracle vs `fs_contact::primitives::collide` (`Plane`)
//!   including arbitrary `SO(3)` rotated heightfields and frictionless sliding
//!   trajectory equivalence to `<= 1e-12`;
//! - G2 12 mm vertical step / convex ridge contact preservation (including zero
//!   lateral `y`-tilt at step ridge vertices and no upward curb-pop on boxes);
//! - G2 sinusoidal terrain, concave V-valley clamping, pyramid peak, outer
//!   perimeter cliff, bottom underside, and thin-plate non-inversion;
//! - G0 greedy FPS cap determinism, deepest-contact preservation, canonical
//!   `(row, col, tri, vert_idx)` slot order, and permutation invariance;
//! - G1 `SE(3)` rigid-motion invariance across all 5 primitives;
//! - G0/G3 single-cell bounds, out-of-bounds, pyramid/mask culling, and typed
//!   refusals;
//! - G0 zero-reallocation warm [`HeightFieldWorkspace`] verification.

#![forbid(unsafe_code)]

use fs_contact::heightfield::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, DEFAULT_MAX_CONTACTS_PER_PAIR,
    HeightFieldContactError, HeightFieldWorkspace, PosedPrimitive, PrismContactKey, ShapeKind,
    TaggedContact, collide_heightfield, extract_tight_subgrid, reduce_contacts_fps,
};
use fs_contact::primitives::{
    MAX_PRIMITIVE_CONTACTS, PrimitiveError, collide as collide_primitive, make_contact_frame,
};
use fs_geom::heightfield::HeightFieldChart;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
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

fn posed(shape: ColliderShape, pose: ColliderPose) -> PosedPrimitive {
    PosedPrimitive::new(shape, pose).expect("valid posed primitive")
}

fn assert_valid_frame(c: &ContactPoint) {
    let f = c.frame();
    for row in f {
        assert!((norm(row) - 1.0).abs() <= 1.0e-14, "non-unit row: {f:?}");
    }
    assert!(dot(f[0], f[1]).abs() <= 1.0e-14, "n.t1 != 0: {f:?}");
    assert!(dot(f[0], f[2]).abs() <= 1.0e-14, "n.t2 != 0: {f:?}");
    assert!(dot(f[1], f[2]).abs() <= 1.0e-14, "t1.t2 != 0: {f:?}");
    let det = dot(cross(f[0], f[1]), f[2]);
    assert!((det - 1.0).abs() <= 1.0e-14, "not right-handed: {det}");
    // Midpoint/witness identity.
    let mid = scale(add(c.witness_1(), c.witness_2()), 0.5);
    assert!(norm(sub(mid, c.position)) <= 1.0e-14);
    assert!((dot(sub(c.witness_2(), c.witness_1()), c.normal) - c.distance).abs() <= 1.0e-14);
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
    HeightFieldChart::from_meters(nrow, ncol, sx, sy, base_thickness, elev).expect("plane chart")
}

/// Build an `SO(3)` pose for an infinite `ColliderShape::Plane` whose local
/// `+z` axis equals `world_normal` and whose origin is `world_origin`.
fn plane_pose_from_normal(world_origin: [f64; 3], world_normal: [f64; 3]) -> ColliderPose {
    let frame = make_contact_frame(world_normal, None).expect("unit normal");
    // Column 0 = t1, column 1 = t2, column 2 = n  => det = (t1 x t2) . n = +1.
    let n = frame[0];
    let t1 = frame[1];
    let t2 = frame[2];
    let rotation = [
        [t1[0], t2[0], n[0]],
        [t1[1], t2[1], n[1]],
        [t1[2], t2[2], n[2]],
    ];
    ColliderPose::from_rotation_matrix(world_origin, rotation).expect("orthonormal plane pose")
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
}

// ---------------------------------------------------------------------------
// G0: Flat-seam ghost-catch regression across 20+ grid seams
// ---------------------------------------------------------------------------

#[test]
fn flat_seam_sweep_has_zero_ghost_catch_and_zero_impulse_for_all_primitives() {
    // 25x25 vertices -> 24x24 cells (dx = dy = 0.20 m) spanning [-2.4, 2.4]^2.
    // Diagonal sweep from -1.8 to +1.8 crosses 18 x-seams, 18 y-seams, and 18+ diagonals (> 20 seams).
    let hf =
        HeightFieldChart::from_meters(25, 25, 2.4, 2.4, 1.0, vec![0.0; 25 * 25]).expect("flat");
    let hf_pose = ColliderPose::IDENTITY;
    let query = ContactQuery::EXACT;
    let mut out = [ContactPoint::ZERO; DEFAULT_MAX_CONTACTS_PER_PAIR];
    let mut ws = HeightFieldWorkspace::with_capacity(512, DEFAULT_MAX_CONTACTS_PER_PAIR);

    let slide_vel = [1.75, 0.95, 0.0];
    let mass = 2.5_f64;

    let check_contacts = |label: &str, contacts: &[ContactPoint], expected_depth: f64| {
        assert!(!contacts.is_empty(), "{label}: missed flat ground contact");
        let mut deepest = f64::INFINITY;
        for c in contacts {
            assert_valid_frame(c);
            assert!(
                c.normal[0].abs() <= 1.0e-14
                    && c.normal[1].abs() <= 1.0e-14
                    && (c.normal[2] - 1.0).abs() <= 1.0e-14,
                "{label}: ghost normal tilt {:?}",
                c.normal
            );
            assert_eq!(c.normal, [0.0, 0.0, 1.0], "{label}: non-exact +z normal");
            // Pure horizontal sliding impulse check: v . n == 0 => delta_v == 0.
            let vn = dot(slide_vel, c.normal);
            let impulse = if vn < 0.0 { -mass * vn } else { 0.0 };
            let dv_z = (impulse / mass) * c.normal[2];
            assert_eq!(vn, 0.0, "{label}: nonzero normal approach velocity");
            assert_eq!(dv_z, 0.0, "{label}: nonzero ghost vertical delta_v");
            deepest = deepest.min(c.distance);
        }
        assert!(
            (deepest - (-expected_depth)).abs() <= 1.0e-13,
            "{label}: depth {deepest} vs -{}",
            expected_depth
        );
    };

    for step in 0..=120 {
        let t = -1.8 + 3.6 * (step as f64) / 120.0;
        let angle = 0.13 * (step as f64);
        for (px, py) in [(t, t), (t, 0.37 * t + 0.05), (t, 0.0)] {
            // 1. Sphere (shallow and deeply buried center).
            for depth in [0.008, 0.135] {
                let s = posed(
                    ColliderShape::Sphere { radius: 0.12 },
                    ColliderPose::from_translation([px, py, 0.12 - depth]),
                );
                let rep = collide_heightfield(
                    &hf,
                    &hf_pose,
                    &s,
                    &query,
                    DEFAULT_MAX_CONTACTS_PER_PAIR,
                    &mut out,
                    &mut ws,
                )
                .expect("sphere");
                assert_eq!(rep.count, 1, "sphere should emit 1 deduplicated contact");
                check_contacts("sphere", &out[..rep.count], depth);
            }

            // 2. Rolling horizontal cylinder/wheel (axle along y, spinning smoothly).
            let wheel_base = ColliderPose::from_axis_angle(
                [px, py, 0.14],
                [1.0, 0.0, 0.0],
                core::f64::consts::FRAC_PI_2,
            )
            .expect("pose");
            let spin =
                ColliderPose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], angle).expect("spin");
            let wheel = posed(
                ColliderShape::Cylinder {
                    radius: 0.15,
                    half_length: 0.06,
                },
                wheel_base.compose(&spin),
            );
            let rep = collide_heightfield(
                &hf,
                &hf_pose,
                &wheel,
                &query,
                DEFAULT_MAX_CONTACTS_PER_PAIR,
                &mut out,
                &mut ws,
            )
            .expect("rolling wheel");
            check_contacts("rolling_wheel", &out[..rep.count], 0.01);

            // 3. Standing cylinder (flat disk cap).
            let puck = posed(
                ColliderShape::Cylinder {
                    radius: 0.18,
                    half_length: 0.05,
                },
                ColliderPose::from_axis_angle([px, py, 0.042], [0.0, 0.0, 1.0], angle)
                    .expect("pose"),
            );
            let rep = collide_heightfield(
                &hf,
                &hf_pose,
                &puck,
                &query,
                DEFAULT_MAX_CONTACTS_PER_PAIR,
                &mut out,
                &mut ws,
            )
            .expect("standing cylinder");
            check_contacts("standing_cylinder", &out[..rep.count], 0.008);

            // 4. Horizontal capsule spanning multiple diagonal seams.
            let cap_pose = ColliderPose::from_axis_angle(
                [px, py, 0.072],
                [0.0, 1.0, 0.0],
                core::f64::consts::FRAC_PI_2,
            )
            .expect("pose");
            let yaw = ColliderPose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], 0.48).expect("yaw");
            let cap = posed(
                ColliderShape::Capsule {
                    radius: 0.08,
                    half_length: 0.24,
                },
                ColliderPose::from_translation([px, py, 0.072])
                    .compose(&yaw)
                    .compose(&ColliderPose {
                        position: [0.0; 3],
                        rotation: cap_pose.rotation,
                    }),
            );
            let rep = collide_heightfield(
                &hf,
                &hf_pose,
                &cap,
                &query,
                DEFAULT_MAX_CONTACTS_PER_PAIR,
                &mut out,
                &mut ws,
            )
            .expect("capsule");
            check_contacts("capsule", &out[..rep.count], 0.008);

            // 5. Flat sliding box (rotated in yaw across cell seams).
            let flat_box = posed(
                ColliderShape::Box {
                    half_extents: [0.22, 0.14, 0.06],
                },
                ColliderPose::from_axis_angle([px, py, 0.05], [0.0, 0.0, 1.0], 0.47).expect("pose"),
            );
            let rep = collide_heightfield(
                &hf,
                &hf_pose,
                &flat_box,
                &query,
                DEFAULT_MAX_CONTACTS_PER_PAIR,
                &mut out,
                &mut ws,
            )
            .expect("flat box");
            check_contacts("flat_box", &out[..rep.count], 0.01);

            // 6. Rotated ellipsoid.
            let ellip_shape = ColliderShape::Ellipsoid {
                radii: [0.20, 0.13, 0.09],
            };
            let ellip_rot =
                ColliderPose::from_quaternion([0.0; 3], [0.85, 0.25, -0.35, 0.30]).expect("q");
            let low_local = ellip_shape
                .support_local(ellip_rot.inverse_transform_vector([0.0, 0.0, -1.0]))
                .expect("support");
            let low_z = ellip_rot.transform_vector(low_local)[2];
            let ellip = posed(
                ellip_shape,
                ColliderPose {
                    position: [px, py, -low_z - 0.007],
                    rotation: ellip_rot.rotation,
                },
            );
            let rep = collide_heightfield(
                &hf,
                &hf_pose,
                &ellip,
                &query,
                DEFAULT_MAX_CONTACTS_PER_PAIR,
                &mut out,
                &mut ws,
            )
            .expect("ellipsoid");
            assert_eq!(rep.count, 1, "ellipsoid should emit 1 exact contact");
            check_contacts("ellipsoid", &out[..rep.count], 0.007);
        }
    }

    // Explicit classic SAT ghost-catch trap: flat box penetrates z by 10 mm
    // while overlapping the next cell column (x >= 0.0) by ONLY 2 mm.
    let trap_box = posed(
        ColliderShape::Box {
            half_extents: [0.15, 0.15, 0.05],
        },
        ColliderPose::from_translation([-0.148, 0.05, 0.04]), // x in [-0.298, +0.002], z in [-0.01, 0.09]
    );
    let rep = collide_heightfield(
        &hf,
        &hf_pose,
        &trap_box,
        &query,
        DEFAULT_MAX_CONTACTS_PER_PAIR,
        &mut out,
        &mut ws,
    )
    .expect("trap box");
    check_contacts("sat_seam_trap_box", &out[..rep.count], 0.01);
    assert!(
        rep.rejected_ghost_contacts > 0,
        "expected internal-edge SAT ghost axis rejection to fire"
    );
}

// ---------------------------------------------------------------------------
// G1: Inclined-plane oracle (including arbitrary SO(3) rotation + trajectory)
// ---------------------------------------------------------------------------

#[test]
fn inclined_plane_oracle_matches_analytic_plane_under_so3_rotation() {
    let slopes = [
        (0.25_f64, -0.15_f64, 0.05_f64),
        (0.37, -0.51, 0.13),
        (-1.1, 0.65, -0.10),
    ];
    let hf_poses = [
        ColliderPose::IDENTITY,
        ColliderPose::from_quaternion([1.7, -2.3, 0.85], [0.42, -0.31, 0.67, 0.52]).expect("q"),
    ];
    let margins = [0.0_f64, 0.025];

    let mut hf_out = [ContactPoint::ZERO; DEFAULT_MAX_CONTACTS_PER_PAIR];
    let mut pl_out = [ContactPoint::ZERO; MAX_PRIMITIVE_CONTACTS];
    let mut ws = HeightFieldWorkspace::with_capacity(512, DEFAULT_MAX_CONTACTS_PER_PAIR);

    for &(a, b, c0) in &slopes {
        let hf = inclined_plane_chart(15, 17, 2.5, 2.5, a, b, c0, 6.0);
        let n_local = unit([-a, -b, 1.0]);
        let anchor_local = [0.15, -0.22, a * 0.15 + b * (-0.22) + c0];

        for &hf_pose in &hf_poses {
            let n_world = hf_pose.transform_vector(n_local);
            let plane_origin = hf_pose.transform_point([0.0, 0.0, c0]);
            let plane = posed(
                ColliderShape::Plane,
                plane_pose_from_normal(plane_origin, n_world),
            );
            let local_frame = plane_pose_from_normal(anchor_local, n_local);

            let shapes_and_rel: Vec<(&str, ColliderShape, ColliderPose)> = vec![
                (
                    "sphere",
                    ColliderShape::Sphere { radius: 0.16 },
                    ColliderPose::from_translation(add(anchor_local, scale(n_local, 0.145))),
                ),
                (
                    "capsule_parallel",
                    ColliderShape::Capsule {
                        radius: 0.09,
                        half_length: 0.25,
                    },
                    local_frame.compose(
                        &ColliderPose::from_axis_angle(
                            [0.0, 0.0, 0.08],
                            [0.0, 1.0, 0.0],
                            core::f64::consts::FRAC_PI_2,
                        )
                        .expect("pose"),
                    ),
                ),
                (
                    "capsule_tilted",
                    ColliderShape::Capsule {
                        radius: 0.09,
                        half_length: 0.22,
                    },
                    local_frame.compose(
                        &ColliderPose::from_axis_angle([0.05, -0.04, 0.17], [1.0, 0.4, 0.0], 0.55)
                            .expect("pose"),
                    ),
                ),
                (
                    "ellipsoid",
                    ColliderShape::Ellipsoid {
                        radii: [0.22, 0.14, 0.10],
                    },
                    local_frame.compose(
                        &ColliderPose::from_quaternion([0.02, 0.03, 0.11], [0.7, -0.3, 0.5, 0.4])
                            .expect("q"),
                    ),
                ),
                (
                    "cylinder_standing",
                    ColliderShape::Cylinder {
                        radius: 0.18,
                        half_length: 0.07,
                    },
                    local_frame.compose(&ColliderPose::from_translation([0.0, 0.0, 0.062])),
                ),
                (
                    "cylinder_rolling",
                    ColliderShape::Cylinder {
                        radius: 0.14,
                        half_length: 0.09,
                    },
                    local_frame.compose(
                        &ColliderPose::from_axis_angle(
                            [-0.1, 0.08, 0.132],
                            [1.0, 0.0, 0.0],
                            core::f64::consts::FRAC_PI_2,
                        )
                        .expect("pose"),
                    ),
                ),
                (
                    "cylinder_tilted",
                    ColliderShape::Cylinder {
                        radius: 0.15,
                        half_length: 0.10,
                    },
                    local_frame.compose(
                        &ColliderPose::from_axis_angle([0.0, 0.0, 0.14], [0.3, 1.0, 0.0], 0.42)
                            .expect("pose"),
                    ),
                ),
                (
                    "box_flat",
                    ColliderShape::Box {
                        half_extents: [0.24, 0.16, 0.08],
                    },
                    local_frame.compose(
                        &ColliderPose::from_axis_angle([0.0, 0.0, 0.071], [0.0, 0.0, 1.0], 0.63)
                            .expect("pose"),
                    ),
                ),
                (
                    "box_tilted",
                    ColliderShape::Box {
                        half_extents: [0.20, 0.15, 0.12],
                    },
                    local_frame.compose(
                        &ColliderPose::from_quaternion([0.0, 0.0, 0.21], [0.8, 0.35, -0.4, 0.25])
                            .expect("q"),
                    ),
                ),
            ];

            for &margin in &margins {
                let q = ContactQuery::new(margin);
                for (name, shape, rel) in &shapes_and_rel {
                    let geom = posed(*shape, hf_pose.compose(rel));
                    let pn = collide_primitive(&plane, &geom, &q, &mut pl_out).expect("plane");
                    let rep = collide_heightfield(
                        &hf,
                        &hf_pose,
                        &geom,
                        &q,
                        DEFAULT_MAX_CONTACTS_PER_PAIR,
                        &mut hf_out,
                        &mut ws,
                    )
                    .expect("hfield");

                    assert!(
                        pn > 0 && rep.count > 0,
                        "{name} slope=({a},{b}) margin={margin}: pn={pn}, hfn={}",
                        rep.count
                    );

                    // Every contact normal matches the rotated analytic plane normal <= 1e-12.
                    for c in &hf_out[..rep.count] {
                        assert_valid_frame(c);
                        assert!(
                            norm(sub(c.normal, n_world)) <= 1.0e-12,
                            "{name}: normal err {:.3e}",
                            norm(sub(c.normal, n_world))
                        );
                        // Witness 1 lies strictly on the analytic plane.
                        let w1_err = dot(sub(c.witness_1(), plane_origin), n_world).abs();
                        assert!(
                            w1_err <= 1.0e-12,
                            "{name}: witness_1 plane err {w1_err:.3e}"
                        );
                    }

                    // Deepest signed distance matches analytic plane <= 1e-12.
                    let min_pl = pl_out[..pn]
                        .iter()
                        .map(|c| c.distance)
                        .fold(f64::INFINITY, f64::min);
                    let min_hf = hf_out[..rep.count]
                        .iter()
                        .map(|c| c.distance)
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        (min_hf - min_pl).abs() <= 1.0e-12,
                        "{name} slope=({a},{b}) margin={margin}: depth hf={min_hf} vs pl={min_pl}"
                    );

                    // Exact count + position agreement for Sphere, Capsule, Ellipsoid, Cylinder.
                    if !matches!(shape, ColliderShape::Box { .. }) {
                        assert_eq!(
                            rep.count, pn,
                            "{name} slope=({a},{b}): count mismatch hf={} vs pl={pn}",
                            rep.count
                        );
                        for pc in &pl_out[..pn] {
                            let best_pos_err = hf_out[..rep.count]
                                .iter()
                                .map(|hc| norm(sub(hc.position, pc.position)))
                                .fold(f64::INFINITY, f64::min);
                            assert!(
                                best_pos_err <= 1.0e-12,
                                "{name}: pos err {best_pos_err:.3e}"
                            );
                        }
                    } else {
                        // Every analytic box corner contact appears inside the clipped heightfield set.
                        for pc in &pl_out[..pn] {
                            let best_pos_err = hf_out[..rep.count]
                                .iter()
                                .map(|hc| norm(sub(hc.position, pc.position)))
                                .fold(f64::INFINITY, f64::min);
                            assert!(
                                best_pos_err <= 1.0e-12,
                                "{name}: missing box corner (err {best_pos_err:.3e})"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn frictionless_sliding_trajectory_on_rotated_inclined_plane_matches_analytic() {
    let (a, b, c0) = (0.35, -0.20, 0.0);
    let hf = inclined_plane_chart(21, 21, 3.0, 3.0, a, b, c0, 4.0);
    let hf_pose =
        ColliderPose::from_axis_angle([0.5, -0.3, 1.0], [0.2, 0.9, -0.3], 0.18).expect("p");
    let n_world = hf_pose.transform_vector(unit([-a, -b, 1.0]));
    let plane_origin = hf_pose.transform_point([0.0, 0.0, c0]);
    let plane = posed(
        ColliderShape::Plane,
        plane_pose_from_normal(plane_origin, n_world),
    );

    let radius = 0.12;
    let start_local = [-0.8, 0.6, a * (-0.8) + b * 0.6 + c0];
    let start_world = add(hf_pose.transform_point(start_local), scale(n_world, radius));

    let dt = 0.005;
    let g = [0.0, 0.0, -9.81];
    let shape = ColliderShape::Sphere { radius };
    let q = ContactQuery::EXACT;

    let mut pos_hf = start_world;
    let mut vel_hf = [0.2, -0.1, 0.0];
    let mut pos_pl = start_world;
    let mut vel_pl = [0.2, -0.1, 0.0];
    let mut hf_buf = [ContactPoint::ZERO; 8];
    let mut pl_buf = [ContactPoint::ZERO; 1];
    let mut ws = HeightFieldWorkspace::with_capacity(64, 8);

    for _ in 0..80 {
        // Heightfield step.
        vel_hf = add(vel_hf, scale(g, dt));
        pos_hf = add(pos_hf, scale(vel_hf, dt));
        let g_hf = posed(shape, ColliderPose::from_translation(pos_hf));
        let rep =
            collide_heightfield(&hf, &hf_pose, &g_hf, &q, 8, &mut hf_buf, &mut ws).expect("hf");
        if rep.count > 0 {
            let c = hf_buf[0];
            if c.distance < 0.0 {
                pos_hf = add(pos_hf, scale(c.normal, -c.distance));
            }
            let vn = dot(vel_hf, c.normal);
            if vn < 0.0 {
                vel_hf = add(vel_hf, scale(c.normal, -vn));
            }
        }

        // Analytic plane step.
        vel_pl = add(vel_pl, scale(g, dt));
        pos_pl = add(pos_pl, scale(vel_pl, dt));
        let g_pl = posed(shape, ColliderPose::from_translation(pos_pl));
        let pn = collide_primitive(&plane, &g_pl, &q, &mut pl_buf).expect("pl");
        if pn > 0 {
            let c = pl_buf[0];
            if c.distance < 0.0 {
                pos_pl = add(pos_pl, scale(c.normal, -c.distance));
            }
            let vn = dot(vel_pl, c.normal);
            if vn < 0.0 {
                vel_pl = add(vel_pl, scale(c.normal, -vn));
            }
        }
    }

    assert!(
        norm(sub(pos_hf, pos_pl)) <= 1.0e-12,
        "trajectory position drift: {:.3e}",
        norm(sub(pos_hf, pos_pl))
    );
    assert!(
        norm(sub(vel_hf, vel_pl)) <= 1.0e-12,
        "trajectory velocity drift: {:.3e}",
        norm(sub(vel_hf, vel_pl))
    );
}

// ---------------------------------------------------------------------------
// G2: 12 mm convex vertical stair step & ridge bridging
// ---------------------------------------------------------------------------

#[test]
fn convex_12mm_step_exposes_genuine_obstacle_normals_for_all_primitives() {
    // 1 mm horizontal resolution along x in [-0.020, +0.020] (41 cols -> dx = 0.001 m).
    // Step rises 12 mm from x = 0.000 (col 20) to x = 0.001 (col 21).
    let nrow = 15;
    let ncol = 41;
    let mut elev = Vec::with_capacity(nrow * ncol);
    for _r in 0..nrow {
        for c in 0..ncol {
            elev.push(if c >= 21 { 0.012 } else { 0.0 });
        }
    }
    let hf = HeightFieldChart::from_meters(nrow, ncol, 0.020, 0.070, 0.1, elev).expect("step");
    let hf_pose = ColliderPose::IDENTITY;
    let q = ContactQuery::EXACT;
    let mut out = [ContactPoint::ZERO; DEFAULT_MAX_CONTACTS_PER_PAIR];
    let mut ws = HeightFieldWorkspace::with_capacity(512, DEFAULT_MAX_CONTACTS_PER_PAIR);

    // 1. Sphere (r = 50 mm) rolling on z = 0 hitting lip at x = 0.001, z = 0.012, y = 0 (grid vertex!).
    let r = 0.05;
    let x_touch = 0.001 - (r * r - 0.038 * 0.038_f64).sqrt();
    let sphere = posed(
        ColliderShape::Sphere { radius: r },
        ColliderPose::from_translation([x_touch + 0.001, 0.0, r]),
    );
    let rep = collide_heightfield(&hf, &hf_pose, &sphere, &q, 50, &mut out, &mut ws).expect("ok");
    assert!(
        out[..rep.count]
            .iter()
            .any(|c| c.normal[0] < -0.5 && c.normal[2] > 0.5 && c.distance < 0.0),
        "sphere missed 12 mm convex step: {:?}",
        &out[..rep.count]
    );
    for c in &out[..rep.count] {
        assert_valid_frame(c);
        assert!(
            c.normal[1].abs() <= 1.0e-13,
            "ghost lateral y-tilt on step vertex: {:?}",
            c.normal
        );
    }

    // 2. Rolling cylinder wheel (axle along y) hitting the 12 mm step lip.
    let wheel = posed(
        ColliderShape::Cylinder {
            radius: r,
            half_length: 0.025,
        },
        ColliderPose::from_axis_angle(
            [x_touch + 0.001, 0.0, r],
            [1.0, 0.0, 0.0],
            core::f64::consts::FRAC_PI_2,
        )
        .expect("pose"),
    );
    let rep = collide_heightfield(&hf, &hf_pose, &wheel, &q, 50, &mut out, &mut ws).expect("ok");
    assert!(
        out[..rep.count]
            .iter()
            .any(|c| c.normal[0] < -0.5 && c.normal[2] > 0.5 && c.distance < 0.0),
        "wheel missed 12 mm convex step: {:?}",
        &out[..rep.count]
    );

    // 3. Sliding box with bottom 8 mm below the 12 mm step top (x_max = 0.002).
    //    Must push BACK horizontally (`n_x < -0.9`), NOT pop upward with `[0, 0, 1]`!
    let box_geom = posed(
        ColliderShape::Box {
            half_extents: [0.008, 0.015, 0.010],
        },
        ColliderPose::from_translation([-0.006, 0.0, 0.014]), // z in [0.004, 0.024], x in [-0.014, 0.002]
    );
    let rep = collide_heightfield(&hf, &hf_pose, &box_geom, &q, 50, &mut out, &mut ws).expect("ok");
    assert!(rep.count > 0, "box missed 12 mm step");
    for c in &out[..rep.count] {
        assert_valid_frame(c);
        assert!(
            c.normal[0] < -0.9,
            "box suffered upward curb-pop instead of horizontal step normal: {:?}",
            c.normal
        );
    }

    // 4. Ellipsoid striking the 12 mm step lip.
    let ellip = posed(
        ColliderShape::Ellipsoid {
            radii: [0.04, 0.025, 0.03],
        },
        ColliderPose::from_translation([-0.026, 0.0, 0.032]),
    );
    let rep = collide_heightfield(&hf, &hf_pose, &ellip, &q, 50, &mut out, &mut ws).expect("ok");
    assert!(
        out[..rep.count]
            .iter()
            .any(|c| c.normal[0] < -0.4 && c.normal[2] > 0.2 && c.distance < 0.0),
        "ellipsoid missed 12 mm step: {:?}",
        &out[..rep.count]
    );

    // 5. Horizontal capsule bridging a sharp convex roof ridge (both endpoints in air!).
    let mut roof_z = Vec::new();
    for _r in 0..5 {
        for c in 0..5 {
            let x = -1.0 + 0.5 * (c as f64);
            roof_z.push(0.5 - 0.8 * x.abs());
        }
    }
    let roof = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 1.0, roof_z).expect("roof");
    let bridge_cap = posed(
        ColliderShape::Capsule {
            radius: 0.05,
            half_length: 0.35,
        },
        ColliderPose::from_axis_angle(
            [0.0, 0.12, 0.542],
            [0.0, 1.0, 0.0],
            core::f64::consts::FRAC_PI_2,
        )
        .expect("pose"),
    );
    let rep =
        collide_heightfield(&roof, &hf_pose, &bridge_cap, &q, 50, &mut out, &mut ws).expect("ok");
    assert!(rep.count >= 1, "bridging capsule missed roof ridge");
    assert!(
        out[..rep.count]
            .iter()
            .any(|c| c.position[0].abs() <= 1.0e-12 && (c.distance + 0.008).abs() <= 1.0e-12),
        "unexpected ridge bridge contact: {:?}",
        &out[..rep.count]
    );
}

// ---------------------------------------------------------------------------
// G2: Sinusoidal terrain, concave V-valley, pyramid peak, outer wall & thin plate
// ---------------------------------------------------------------------------

#[test]
fn sinusoidal_valley_peak_outer_wall_bottom_and_thin_plate_behave_honestly() {
    let hf_pose = ColliderPose::IDENTITY;
    let q = ContactQuery::hinted(0.005, [0.6, 0.8, 0.0]);
    let mut out = [ContactPoint::ZERO; DEFAULT_MAX_CONTACTS_PER_PAIR];
    let mut ws = HeightFieldWorkspace::with_capacity(512, DEFAULT_MAX_CONTACTS_PER_PAIR);

    // 1. Sinusoidal terrain with all 5 shapes + tangent hint check.
    let n = 17;
    let mut sin_z = Vec::with_capacity(n * n);
    for r in 0..n {
        let y = -1.0 + 2.0 * (r as f64) / ((n - 1) as f64);
        for c in 0..n {
            let x = -1.0 + 2.0 * (c as f64) / ((n - 1) as f64);
            sin_z.push(
                0.04 * (core::f64::consts::TAU * x).sin() * (core::f64::consts::TAU * y).cos(),
            );
        }
    }
    let wavy = HeightFieldChart::from_meters(n, n, 1.0, 1.0, 0.5, sin_z).expect("wavy");
    let geoms = [
        posed(
            ColliderShape::Sphere { radius: 0.12 },
            ColliderPose::from_translation([0.2, -0.1, 0.11]),
        ),
        posed(
            ColliderShape::Capsule {
                radius: 0.06,
                half_length: 0.18,
            },
            ColliderPose::from_axis_angle([0.0, 0.1, 0.06], [1.0, 0.5, 0.0], 1.2).expect("p"),
        ),
        posed(
            ColliderShape::Box {
                half_extents: [0.18, 0.14, 0.06],
            },
            ColliderPose::from_translation([-0.1, 0.05, 0.045]),
        ),
        posed(
            ColliderShape::Cylinder {
                radius: 0.14,
                half_length: 0.07,
            },
            ColliderPose::from_translation([0.1, 0.2, 0.07]),
        ),
        posed(
            ColliderShape::Ellipsoid {
                radii: [0.16, 0.11, 0.08],
            },
            ColliderPose::from_quaternion([-0.2, -0.15, 0.08], [0.9, 0.2, -0.3, 0.1]).expect("q"),
        ),
    ];
    for g in &geoms {
        let rep = collide_heightfield(&wavy, &hf_pose, g, &q, 50, &mut out, &mut ws).expect("ok");
        assert!(rep.count > 0, "missed wavy terrain for {:?}", g.kind());
        for c in &out[..rep.count] {
            assert_valid_frame(c);
            assert!(c.distance <= q.margin + 1.0e-12);
            assert!(c.normal[2] > 0.0);
        }
    }

    // 2. Concave V-valley z = 0.5 * |x|: only genuine left/right wall normals appear.
    let mut val_z = Vec::new();
    for _r in 0..5 {
        for c in 0..5 {
            let x = -1.0 + 0.5 * (c as f64);
            val_z.push(0.5 * x.abs());
        }
    }
    let valley = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 1.0, val_z).expect("valley");
    let n_l = unit([0.5, 0.0, 1.0]);
    let n_r = unit([-0.5, 0.0, 1.0]);
    let v_ball = posed(
        ColliderShape::Sphere { radius: 0.12 },
        ColliderPose::from_translation([0.0, 0.0, 0.10]),
    );
    let rep = collide_heightfield(
        &valley,
        &hf_pose,
        &v_ball,
        &ContactQuery::EXACT,
        50,
        &mut out,
        &mut ws,
    )
    .expect("ok");
    assert!(rep.count >= 2);
    for c in &out[..rep.count] {
        let err = norm(sub(c.normal, n_l)).min(norm(sub(c.normal, n_r)));
        assert!(
            err <= 1.0e-13,
            "unexpected concave valley normal {:?}",
            c.normal
        );
    }

    // 3. Convex pyramid peak poked into a standing cylinder flat cap & box bottom.
    let mut peak_z = vec![0.0; 25];
    peak_z[2 * 5 + 2] = 0.15;
    let peak = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 1.0, peak_z).expect("peak");
    let cap_cyl = posed(
        ColliderShape::Cylinder {
            radius: 0.40,
            half_length: 0.05,
        },
        ColliderPose::from_translation([0.0, 0.0, 0.19]), // cap at z = 0.14 < peak 0.15
    );
    let rep = collide_heightfield(
        &peak,
        &hf_pose,
        &cap_cyl,
        &ContactQuery::EXACT,
        50,
        &mut out,
        &mut ws,
    )
    .expect("ok");
    assert!(
        rep.count >= 1,
        "standing cylinder missed interior pyramid peak"
    );
    assert!(
        out[..rep.count]
            .iter()
            .any(|c| (c.distance + 0.01).abs() <= 1.0e-12
                && norm(sub(c.normal, [0.0, 0.0, 1.0])) <= 1.0e-12)
    );

    // 4. Outer perimeter vertical cliff (-x) and underside bottom face (-z).
    let block = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 1.0, vec![0.0; 25]).expect("block");
    for shape in [
        ColliderShape::Sphere { radius: 0.15 },
        ColliderShape::Box {
            half_extents: [0.15, 0.15, 0.15],
        },
        ColliderShape::Cylinder {
            radius: 0.15,
            half_length: 0.15,
        },
        ColliderShape::Ellipsoid {
            radii: [0.15, 0.12, 0.14],
        },
    ] {
        let cliff_g = posed(shape, ColliderPose::from_translation([-1.14, 0.1, -0.5]));
        let rep = collide_heightfield(
            &block,
            &hf_pose,
            &cliff_g,
            &ContactQuery::EXACT,
            50,
            &mut out,
            &mut ws,
        )
        .expect("cliff");
        assert!(rep.count >= 1, "missed outer cliff for {:?}", shape.kind());
        for c in &out[..rep.count] {
            assert!(
                norm(sub(c.normal, [-1.0, 0.0, 0.0])) <= 1.0e-12,
                "{:?} cliff normal {:?}",
                shape.kind(),
                c.normal
            );
            assert!((c.distance + 0.01).abs() <= 1.0e-12);
        }

        let under_z = match shape {
            ColliderShape::Ellipsoid { radii } => -1.0 - radii[2] + 0.01,
            _ => -1.14,
        };
        let under_g = posed(shape, ColliderPose::from_translation([0.1, -0.1, under_z]));
        let rep = collide_heightfield(
            &block,
            &hf_pose,
            &under_g,
            &ContactQuery::EXACT,
            50,
            &mut out,
            &mut ws,
        )
        .expect("underside");
        assert!(rep.count >= 1, "missed underside for {:?}", shape.kind());
        for c in &out[..rep.count] {
            assert!(
                norm(sub(c.normal, [0.0, 0.0, -1.0])) <= 1.0e-12,
                "{:?} underside normal {:?}",
                shape.kind(),
                c.normal
            );
            assert!((c.distance + 0.01).abs() <= 1.0e-12);
        }
    }

    // 5. Thin 5 mm plate: resting body whose bottom pokes past -base_thickness
    //    must ONLY emit upward `[0, 0, +1]` top contacts (no bottom inversion!).
    let thin = HeightFieldChart::from_meters(5, 5, 1.0, 1.0, 0.005, vec![0.0; 25]).expect("thin");
    for shape in [
        ColliderShape::Sphere { radius: 0.20 },
        ColliderShape::Box {
            half_extents: [0.20, 0.20, 0.20],
        },
        ColliderShape::Cylinder {
            radius: 0.20,
            half_length: 0.20,
        },
        ColliderShape::Ellipsoid {
            radii: [0.20, 0.18, 0.20],
        },
    ] {
        let top_g = posed(shape, ColliderPose::from_translation([0.0, 0.0, 0.19]));
        let rep = collide_heightfield(
            &thin,
            &hf_pose,
            &top_g,
            &ContactQuery::EXACT,
            50,
            &mut out,
            &mut ws,
        )
        .expect("thin top");
        assert!(rep.count >= 1);
        for c in &out[..rep.count] {
            assert_eq!(
                c.normal,
                [0.0, 0.0, 1.0],
                "{:?} inverted on thin plate",
                shape.kind()
            );
            assert!((c.distance + 0.01).abs() <= 1.0e-12);
        }
    }
}

// ---------------------------------------------------------------------------
// G0: Greedy FPS cap determinism, deepest preservation & canonical slot order
// ---------------------------------------------------------------------------

#[test]
fn fps_cap_reduces_large_box_deterministically_preserving_deepest_and_order() {
    // 15x15 vertices -> 14x14 cells over [-1.4, 1.4]^2 (dx = dy = 0.2 m).
    let hf =
        HeightFieldChart::from_meters(15, 15, 1.4, 1.4, 1.0, vec![0.0; 15 * 15]).expect("flat");
    // Slightly tilted 2m x 2m box spanning 10x10 cells with one uniquely deepest corner.
    let tilt =
        ColliderPose::from_quaternion([0.0, 0.0, 0.085], [1.0, 0.002, -0.003, 0.0]).expect("q");
    let big_box = posed(
        ColliderShape::Box {
            half_extents: [1.0, 1.0, 0.1],
        },
        tilt,
    );

    let mut full_out = vec![ContactPoint::ZERO; 2048];
    let mut ws_full = HeightFieldWorkspace::new();
    let full_rep = collide_heightfield(
        &hf,
        &ColliderPose::IDENTITY,
        &big_box,
        &ContactQuery::EXACT,
        2048,
        &mut full_out,
        &mut ws_full,
    )
    .expect("full");
    assert!(!full_rep.reduced_by_fps);
    assert!(
        full_rep.count > 100,
        "expected >100 contacts across 10x10 cells, got {}",
        full_rep.count
    );
    let global_min_dist = full_out[..full_rep.count]
        .iter()
        .map(|c| c.distance)
        .fold(f64::INFINITY, f64::min);

    for cap in [4_usize, 16, 50] {
        let mut out_a = vec![ContactPoint::ZERO; cap];
        let mut out_b = vec![ContactPoint::ZERO; cap];
        let mut ws_a = HeightFieldWorkspace::new();
        let mut ws_b = HeightFieldWorkspace::new();
        let rep_a = collide_heightfield(
            &hf,
            &ColliderPose::IDENTITY,
            &big_box,
            &ContactQuery::EXACT,
            cap,
            &mut out_a,
            &mut ws_a,
        )
        .expect("fps a");
        let rep_b = collide_heightfield(
            &hf,
            &ColliderPose::IDENTITY,
            &big_box,
            &ContactQuery::EXACT,
            cap,
            &mut out_b,
            &mut ws_b,
        )
        .expect("fps b");

        assert!(rep_a.reduced_by_fps);
        assert_eq!(rep_a, rep_b, "FPS report must be identical across runs");
        assert_eq!(rep_a.count, cap);
        assert_eq!(rep_a.candidates_before_reduction, full_rep.count);
        assert_eq!(out_a, out_b, "FPS output must be bit-identical");
        assert_eq!(ws_a.emitted_keys(), ws_b.emitted_keys());

        // Canonical ascending `(row, col, tri, vert_idx)` slot order preserved.
        let keys = ws_a.emitted_keys();
        assert_eq!(keys.len(), cap);
        for w in keys.windows(2) {
            assert!(w[0] < w[1], "keys not strictly canonical: {w:?}");
        }

        // Deepest contact anchored as FPS seed MUST be present.
        let kept_min = out_a
            .iter()
            .map(|c| c.distance)
            .fold(f64::INFINITY, f64::min);
        assert_eq!(kept_min.to_bits(), global_min_dist.to_bits());

        // Well-spread: pairwise diameter covers nearly the full 2*sqrt(2) ≈ 2.828 m diagonal.
        let mut max_span = 0.0_f64;
        for i in 0..cap {
            for j in (i + 1)..cap {
                max_span = max_span.max(norm(sub(out_a[i].position, out_a[j].position)));
            }
        }
        assert!(max_span >= 2.5, "cap={cap}: poor FPS spread {max_span}");
    }
}

#[test]
fn standalone_fps_tie_break_and_permutation_invariance() {
    let mut base = Vec::new();
    for r in 0..10_u32 {
        for c in 0..10_u32 {
            // Exact 4-way tie for deepest penetration (-0.05).
            let dist = if (r == 2 || r == 7) && (c == 3 || c == 8) {
                -0.05
            } else {
                -0.01
            };
            let mut cp = ContactPoint::ZERO;
            cp.position = [f64::from(c) * 0.1, f64::from(r) * 0.1, 0.0];
            cp.normal = [0.0, 0.0, 1.0];
            cp.tangent1 = [1.0, 0.0, 0.0];
            cp.tangent2 = [0.0, 1.0, 0.0];
            cp.distance = dist;
            base.push(TaggedContact {
                key: PrismContactKey::new(r, c, 0, 0),
                contact: cp,
            });
        }
    }

    let cap = 16;
    let mut ws = HeightFieldWorkspace::with_capacity(128, cap);
    let mut ref_in = base.clone();
    let mut ref_out = vec![base[0]; cap];
    let n = reduce_contacts_fps(&mut ref_in, cap, &mut ref_out, &mut ws).expect("fps");
    assert_eq!(n, cap);
    // Smallest canonical key among deepest ties (2, 3, 0, 0) must be selected.
    assert!(
        ref_out
            .iter()
            .any(|tc| tc.key == PrismContactKey::new(2, 3, 0, 0))
    );
    for w in ref_out.windows(2) {
        assert!(w[0].key < w[1].key);
    }

    // 25 deterministic Fisher-Yates shuffles yield bit-identical output.
    let mut rng = Lcg(0xF95_DE7E);
    let mut shuf_out = vec![base[0]; cap];
    for _ in 0..25 {
        let mut perm = base.clone();
        for i in (1..perm.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let m = reduce_contacts_fps(&mut perm, cap, &mut shuf_out, &mut ws).expect("fps");
        assert_eq!(m, cap);
        assert_eq!(shuf_out, ref_out);
    }
}

// ---------------------------------------------------------------------------
// G1: Rigid-motion SE(3) invariance across all 5 shapes
// ---------------------------------------------------------------------------

#[test]
fn se3_rigid_motion_invariance_holds_for_all_five_primitives() {
    let n = 9;
    let mut elev = Vec::with_capacity(n * n);
    for r in 0..n {
        let y = -0.8 + 1.6 * (r as f64) / ((n - 1) as f64);
        for c in 0..n {
            let x = -0.8 + 1.6 * (c as f64) / ((n - 1) as f64);
            elev.push(0.05 * (3.0 * x).sin() + 0.03 * (2.5 * y).cos());
        }
    }
    let hf = HeightFieldChart::from_meters(n, n, 0.8, 0.8, 0.5, elev).expect("hf");
    let base_hf_pose = ColliderPose::IDENTITY;
    let rigid =
        ColliderPose::from_quaternion([-3.2, 4.5, -1.7], [0.51, -0.42, 0.63, 0.40]).expect("q");
    let moved_hf_pose = rigid.compose(&base_hf_pose);

    let cases = [
        posed(
            ColliderShape::Sphere { radius: 0.14 },
            ColliderPose::from_translation([0.12, -0.18, 0.13]),
        ),
        posed(
            ColliderShape::Capsule {
                radius: 0.07,
                half_length: 0.20,
            },
            ColliderPose::from_quaternion([-0.05, 0.10, 0.09], [0.8, 0.4, -0.3, 0.3]).expect("q"),
        ),
        posed(
            ColliderShape::Box {
                half_extents: [0.20, 0.13, 0.08],
            },
            ColliderPose::from_quaternion([0.08, 0.04, 0.09], [0.9, -0.1, 0.2, 0.35]).expect("q"),
        ),
        posed(
            ColliderShape::Cylinder {
                radius: 0.15,
                half_length: 0.08,
            },
            ColliderPose::from_quaternion([-0.12, -0.07, 0.11], [0.75, 0.5, 0.2, -0.35])
                .expect("q"),
        ),
        posed(
            ColliderShape::Ellipsoid {
                radii: [0.18, 0.12, 0.09],
            },
            ColliderPose::from_quaternion([0.15, 0.11, 0.10], [0.6, -0.4, 0.5, 0.45]).expect("q"),
        ),
    ];

    let q = ContactQuery::new(0.01);
    let mut out_a = [ContactPoint::ZERO; DEFAULT_MAX_CONTACTS_PER_PAIR];
    let mut out_b = [ContactPoint::ZERO; DEFAULT_MAX_CONTACTS_PER_PAIR];
    let mut ws_a = HeightFieldWorkspace::new();
    let mut ws_b = HeightFieldWorkspace::new();

    for g in &cases {
        let g_moved = posed(*g.shape(), rigid.compose(g.pose()));
        let rep_a = collide_heightfield(&hf, &base_hf_pose, g, &q, 50, &mut out_a, &mut ws_a)
            .expect("base");
        let rep_b =
            collide_heightfield(&hf, &moved_hf_pose, &g_moved, &q, 50, &mut out_b, &mut ws_b)
                .expect("moved");

        assert!(rep_a.count > 0);
        assert_eq!(rep_a.count, rep_b.count, "{:?} count drifted", g.kind());
        assert_eq!(ws_a.emitted_keys(), ws_b.emitted_keys());
        for i in 0..rep_a.count {
            let p_exp = rigid.transform_point(out_a[i].position);
            let n_exp = rigid.transform_vector(out_a[i].normal);
            let p_err = norm(sub(out_b[i].position, p_exp));
            let n_err = norm(sub(out_b[i].normal, n_exp));
            let d_err = (out_b[i].distance - out_a[i].distance).abs();
            let key = ws_a.emitted_keys()[i];
            assert!(
                p_err <= 1.0e-12,
                "{:?} contact {i} key={key:?}: pos err {p_err:.3e} (got {:?}, exp {:?})",
                g.kind(),
                out_b[i].position,
                p_exp
            );
            assert!(
                n_err <= 1.0e-12,
                "{:?} contact {i} key={key:?}: normal err {n_err:.3e} (got {:?}, exp {:?})",
                g.kind(),
                out_b[i].normal,
                n_exp
            );
            assert!(
                d_err <= 1.0e-12,
                "{:?} contact {i} key={key:?}: dist err {d_err:.3e} (got {}, exp {})",
                g.kind(),
                out_b[i].distance,
                out_a[i].distance
            );
        }
    }
}

// ---------------------------------------------------------------------------
// G0/G3: Single-cell bounds, out-of-bounds, culling, refusals & warm workspace
// ---------------------------------------------------------------------------

#[test]
fn single_cell_out_of_bounds_pyramid_culling_and_refusals() {
    // Single-cell 2x2 terrain.
    let single = HeightFieldChart::from_meters(2, 2, 0.5, 0.5, 0.4, vec![0.0; 4]).expect("2x2");
    let mut out = [ContactPoint::ZERO; 16];
    let mut ws = HeightFieldWorkspace::new();

    let hit_ball = posed(
        ColliderShape::Sphere { radius: 0.1 },
        ColliderPose::from_translation([0.0, 0.0, 0.09]),
    );
    let rep = collide_heightfield(
        &single,
        &ColliderPose::IDENTITY,
        &hit_ball,
        &ContactQuery::EXACT,
        16,
        &mut out,
        &mut ws,
    )
    .expect("hit");
    assert_eq!(rep.count, 1);
    assert_eq!(out[0].normal, [0.0, 0.0, 1.0]);
    assert!((out[0].distance + 0.01).abs() <= 1.0e-14);

    // Out-of-bounds outside footprint returns 0 contacts and None subgrid.
    for pos in [
        [2.0, 0.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.0, 0.0, 0.5],
        [0.0, 0.0, -1.0],
    ] {
        let far = posed(
            ColliderShape::Sphere { radius: 0.1 },
            ColliderPose::from_translation(pos),
        );
        let rep = collide_heightfield(
            &single,
            &ColliderPose::IDENTITY,
            &far,
            &ContactQuery::EXACT,
            16,
            &mut out,
            &mut ws,
        )
        .expect("disjoint");
        assert_eq!(rep.count, 0);
        assert_eq!(rep.subgrid, None);
        assert_eq!(rep.tested_triangles, 0);
    }

    // Pyramid & 2-bit zmin mask culling skips low valley cells below a hovering wide box.
    let mut elev = vec![0.0; 17 * 17];
    elev[8 * 17 + 8] = 1.0; // Single tall spike in the center.
    let spiked = HeightFieldChart::from_meters(17, 17, 2.0, 2.0, 0.5, elev).expect("spiked");
    let high_box = posed(
        ColliderShape::Box {
            half_extents: [1.5, 1.5, 0.1],
        },
        ColliderPose::from_translation([0.0, 0.0, 1.08]), // zmin = 0.98 > 0.0 everywhere else!
    );
    let sg = extract_tight_subgrid(&spiked, &ColliderPose::IDENTITY, &high_box, 0.0)
        .expect("ok")
        .expect("overlaps");
    let rep = collide_heightfield(
        &spiked,
        &ColliderPose::IDENTITY,
        &high_box,
        &ContactQuery::EXACT,
        16,
        &mut out,
        &mut ws,
    )
    .expect("spiked");
    assert_eq!(rep.count, 1);
    assert_eq!(out[0].normal, [0.0, 0.0, 1.0]);
    assert!((out[0].distance + 0.02).abs() <= 1.0e-12);
    assert_eq!(rep.tested_triangles, 6);
    assert!(rep.tested_triangles < 2 * sg.subgrid.cell_count());

    // Typed refusals.
    let plane = posed(ColliderShape::Plane, ColliderPose::IDENTITY);
    assert_eq!(
        collide_heightfield(
            &single,
            &ColliderPose::IDENTITY,
            &plane,
            &ContactQuery::EXACT,
            16,
            &mut out,
            &mut ws,
        ),
        Err(HeightFieldContactError::UnsupportedShape(ShapeKind::Plane))
    );
    assert_eq!(
        collide_heightfield(
            &single,
            &ColliderPose::IDENTITY,
            &hit_ball,
            &ContactQuery::EXACT,
            0,
            &mut out,
            &mut ws,
        ),
        Err(HeightFieldContactError::InvalidContactCap)
    );
    assert_eq!(
        collide_heightfield(
            &single,
            &ColliderPose::IDENTITY,
            &hit_ball,
            &ContactQuery::EXACT,
            8,
            &mut out[..4],
            &mut ws,
        ),
        Err(HeightFieldContactError::ContactBufferTooSmall {
            needed: 8,
            available: 4,
        })
    );
    assert!(matches!(
        collide_heightfield(
            &single,
            &ColliderPose::IDENTITY,
            &hit_ball,
            &ContactQuery::new(-0.01),
            16,
            &mut out,
            &mut ws,
        ),
        Err(HeightFieldContactError::Geometry(
            PrimitiveError::InvalidQuery { .. }
        ))
    ));
    assert!(matches!(
        collide_heightfield(
            &single,
            &ColliderPose::IDENTITY,
            &hit_ball,
            &ContactQuery::hinted(0.0, [f64::NAN, 0.0, 0.0]),
            16,
            &mut out,
            &mut ws,
        ),
        Err(HeightFieldContactError::Geometry(
            PrimitiveError::InvalidQuery { .. }
        ))
    ));
    let reflection = ColliderPose {
        position: [0.0; 3],
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
    };
    assert!(matches!(
        collide_heightfield(
            &single,
            &reflection,
            &hit_ball,
            &ContactQuery::EXACT,
            16,
            &mut out,
            &mut ws,
        ),
        Err(HeightFieldContactError::Geometry(
            PrimitiveError::InvalidPose { .. }
        ))
    ));
}

#[test]
fn warm_workspace_performs_zero_reallocations_across_all_shapes_and_fps() {
    let n = 15;
    let mut elev = Vec::with_capacity(n * n);
    for r in 0..n {
        let y = -1.4 + 2.8 * (r as f64) / ((n - 1) as f64);
        for c in 0..n {
            let x = -1.4 + 2.8 * (c as f64) / ((n - 1) as f64);
            elev.push(0.02 * (2.5 * x).sin() * (2.5 * y).cos());
        }
    }
    let hf = HeightFieldChart::from_meters(n, n, 1.4, 1.4, 1.0, elev).expect("hf");
    let mut ws = HeightFieldWorkspace::with_capacity(4096, 64);
    let caps_before = ws.capacities();

    let geoms = [
        posed(
            ColliderShape::Sphere { radius: 0.15 },
            ColliderPose::from_translation([0.1, -0.2, 0.13]),
        ),
        posed(
            ColliderShape::Capsule {
                radius: 0.08,
                half_length: 0.25,
            },
            ColliderPose::from_axis_angle([0.0, 0.0, 0.08], [0.0, 1.0, 0.0], 1.4).expect("p"),
        ),
        posed(
            ColliderShape::Box {
                half_extents: [1.0, 1.0, 0.1],
            },
            ColliderPose::from_translation([0.0, 0.0, 0.09]), // triggers FPS across 10x10 cells!
        ),
        posed(
            ColliderShape::Cylinder {
                radius: 0.25,
                half_length: 0.08,
            },
            ColliderPose::from_axis_angle([0.2, 0.1, 0.23], [1.0, 0.0, 0.0], 1.57).expect("p"),
        ),
        posed(
            ColliderShape::Ellipsoid {
                radii: [0.22, 0.14, 0.10],
            },
            ColliderPose::from_quaternion([-0.2, 0.15, 0.09], [0.8, 0.3, -0.4, 0.3]).expect("q"),
        ),
    ];

    let mut out = [ContactPoint::ZERO; 16];
    let mut total_contacts = 0_usize;
    let mut saw_fps = false;
    for _ in 0..20 {
        for g in &geoms {
            let rep = collide_heightfield(
                &hf,
                &ColliderPose::IDENTITY,
                g,
                &ContactQuery::new(0.01),
                16,
                &mut out,
                &mut ws,
            )
            .expect("ok");
            total_contacts += rep.count;
            saw_fps |= rep.reduced_by_fps;
        }
    }

    assert!(total_contacts > 100);
    assert!(saw_fps, "expected FPS reduction to be exercised");
    assert_eq!(
        ws.capacities(),
        caps_before,
        "warm workspace grew capacities unexpectedly"
    );
}
