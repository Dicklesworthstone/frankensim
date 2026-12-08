//! Gauntlet G0/G2 conformance tests for arc-aware `swept_body_aabb` /
//! `swept_sphere_arc_aabb` and opt-in `Estimate`-authority speculative CCD
//! (bead `frankensim-mujoco-robotics-k6d9k.21`).

#![forbid(unsafe_code)]

use fs_contact::broad_phase::filter::BodyPairExclude;
use fs_contact::broad_phase::{
    SweepError, rotational_chord_bound, rotational_sagitta_bound, spatial_step_sweep,
    swept_body_aabb, swept_sphere_aabb, swept_sphere_arc_aabb,
};
use fs_contact::primitives::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, MAX_PRIMITIVE_CONTACTS,
    PosedPrimitive, collide as collide_primitives,
};
use fs_contact::speculative::{
    AdvanceOutcome, ContactKind, FilterOutcome, MAX_SPECULATIVE_CONTACTS, SPECULATIVE_ESTIMATOR_ID,
    SpeculativeConfig, SpeculativeContact, SpeculativeDistanceMode, SpeculativeError,
    SpeculativeGeom, SpeculativeScratch, advance_pose, filter_swept_sphere, is_ray_occluded,
    ray_segment_hits_convex, speculative_advance_pair, speculative_advance_pair_into,
};
use fs_evidence::{Color, ColorRank, NumericalKind};
use fs_geom::{Aabb, Point3};
use fs_query::gjk_epa::ConvexGeom;

struct Xorshift64(u64);

impl Xorshift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64_unit(&mut self) -> f64 {
        // Uniform in [0, 1) using top 53 bits.
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64_unit()
    }

    fn vec3(&mut self, lo: f64, hi: f64) -> [f64; 3] {
        let x = self.range(lo, hi);
        let y = self.range(lo, hi);
        let z = self.range(lo, hi);
        [x, y, z]
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn rotate_axis_angle(v: [f64; 3], dw: [f64; 3], t: f64) -> [f64; 3] {
    let theta = norm3(dw);
    let ang = theta * t;
    if ang < 1.0e-15 {
        return v;
    }
    let inv = 1.0 / theta;
    let u = [dw[0] * inv, dw[1] * inv, dw[2] * inv];
    let (s, c) = ang.sin_cos();
    let udv = dot3(u, v);
    let ucv = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let omc = 1.0 - c;
    [
        v[0] * c + ucv[0] * s + u[0] * (udv * omc),
        v[1] * c + ucv[1] * s + u[1] * (udv * omc),
        v[2] * c + ucv[2] * s + u[2] * (udv * omc),
    ]
}

fn aabb_contains(aabb: Aabb, p: [f64; 3]) -> bool {
    p[0] >= aabb.min.x
        && p[0] <= aabb.max.x
        && p[1] >= aabb.min.y
        && p[1] <= aabb.max.y
        && p[2] >= aabb.min.z
        && p[2] <= aabb.max.z
}

fn box_corners_world(pose: &ColliderPose, h: [f64; 3]) -> [[f64; 3]; 8] {
    let mut out = [[0.0; 3]; 8];
    for (i, slot) in out.iter_mut().enumerate() {
        let sx = if (i & 1) == 0 { -h[0] } else { h[0] };
        let sy = if (i & 2) == 0 { -h[1] } else { h[1] };
        let sz = if (i & 4) == 0 { -h[2] } else { h[2] };
        *slot = pose.transform_point([sx, sy, sz]);
    }
    out
}

fn aabb_from_points(pts: &[[f64; 3]]) -> Aabb {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Aabb {
        min: Point3::new(lo[0], lo[1], lo[2]),
        max: Point3::new(hi[0], hi[1], hi[2]),
    }
}

#[test]
fn g0_arc_bound_soundness_across_10000_random_rotating_links() {
    let mut rng = Xorshift64(0x2026_1207_C5CC_D021);
    let sample_ts = [
        0.0, 0.05, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 0.95, 1.0,
    ];

    for case in 0..10_000usize {
        let pivot = rng.vec3(-10.0, 10.0);
        // Arbitrary off-COM link offset up to 2.5 m from pivot!
        let offset = rng.vec3(-1.5, 1.5);
        let half = [
            rng.range(0.005, 0.6),
            rng.range(0.005, 0.6),
            rng.range(0.005, 0.6),
        ];
        let raw_axis = rng.vec3(-1.0, 1.0);
        let init_angle = rng.range(0.0, core::f64::consts::TAU);
        let axis = if norm3(raw_axis) > 1.0e-6 {
            raw_axis
        } else {
            [0.0, 0.0, 1.0]
        };
        let pose0 =
            ColliderPose::from_axis_angle(add3(pivot, offset), axis, init_angle).expect("pose0");

        let dx = rng.vec3(-2.0, 2.0);
        // Cover tiny angles, moderate angles, pi, 2*pi, and fast multi-turn angles (> 2*pi)!
        let rot_axis_raw = rng.vec3(-1.0, 1.0);
        let rot_axis = if norm3(rot_axis_raw) > 1.0e-6 {
            let inv = 1.0 / norm3(rot_axis_raw);
            [
                rot_axis_raw[0] * inv,
                rot_axis_raw[1] * inv,
                rot_axis_raw[2] * inv,
            ]
        } else {
            [0.0, 1.0, 0.0]
        };
        let spin_mag = match case % 5 {
            0 => rng.range(0.0, 0.05),
            1 => rng.range(0.05, core::f64::consts::FRAC_PI_2),
            2 => rng.range(core::f64::consts::FRAC_PI_2, core::f64::consts::PI),
            3 => rng.range(core::f64::consts::PI, core::f64::consts::TAU),
            _ => rng.range(core::f64::consts::TAU, 10.0),
        };
        let dw = [
            rot_axis[0] * spin_mag,
            rot_axis[1] * spin_mag,
            rot_axis[2] * spin_mag,
        ];

        let corners0 = box_corners_world(&pose0, half);
        let mut r_bound = 0.0_f64;
        let mut corners1 = [[0.0; 3]; 8];
        for i in 0..8 {
            let rel = sub3(corners0[i], pivot);
            r_bound = r_bound.max(norm3(rel));
            let rot_rel = rotate_axis_angle(rel, dw, 1.0);
            corners1[i] = add3(add3(pivot, dx), rot_rel);
        }
        // Small outward slack for exact corner-norm computation inside the test fixture.
        let r_bound_out = (r_bound * (1.0 + 16.0 * f64::EPSILON)).next_up();
        let aabb0 = aabb_from_points(&corners0);
        let aabb1 = aabb_from_points(&corners1);
        let endpoint_slack = (norm3(pivot) + norm3(dx) + r_bound_out) * (64.0 * f64::EPSILON);

        let bound_sag = swept_body_aabb(
            aabb0,
            Some(aabb1),
            dx,
            dw,
            r_bound_out,
            false,
            endpoint_slack,
        )
        .expect("sagitta aabb");
        let bound_chord = swept_body_aabb(aabb0, None, dx, dw, r_bound_out, false, endpoint_slack)
            .expect("chord aabb");

        let sph_radius = rng.range(0.01, 0.5);
        let bound_sph = swept_sphere_arc_aabb(pose0.position, pivot, dx, dw, sph_radius, 0.0)
            .expect("sphere arc aabb");

        for &t in &sample_ts {
            let piv_t = [
                pivot[0] + dx[0] * t,
                pivot[1] + dx[1] * t,
                pivot[2] + dx[2] * t,
            ];
            for c0 in &corners0 {
                let rel = sub3(*c0, pivot);
                let q_t = add3(piv_t, rotate_axis_angle(rel, dw, t));
                assert!(
                    aabb_contains(bound_sag, q_t),
                    "case {case} t={t} spin={spin_mag}: sagitta bound missed {q_t:?} (box {bound_sag:?})"
                );
                assert!(
                    aabb_contains(bound_chord, q_t),
                    "case {case} t={t} spin={spin_mag}: chord bound missed {q_t:?} (box {bound_chord:?})"
                );
            }
            let c_sph_t = add3(piv_t, rotate_axis_angle(offset, dw, t));
            for axis_k in 0..3 {
                for sign in [-1.0, 1.0] {
                    let mut extremum = c_sph_t;
                    extremum[axis_k] += sign * sph_radius;
                    assert!(
                        aabb_contains(bound_sph, extremum),
                        "case {case} t={t}: sphere arc bound missed {extremum:?}"
                    );
                }
            }
        }
    }

    // Tightness & centered-sphere rotation invariance checks.
    assert!(rotational_sagitta_bound(0.5, 1.0) < rotational_chord_bound(0.5, 1.0));
    assert!(rotational_chord_bound(1.0, 1.0) < 1.0); // 2*sin(0.5) < 1.0
    assert_eq!(
        spatial_step_sweep([3.0, 4.0, 0.0], [10.0, 0.0, 0.0], 2.0, true),
        5.0
    );
    assert_eq!(
        spatial_step_sweep([3.0, 4.0, 0.0], [1.0, 0.0, 0.0], 2.0, false),
        7.0
    );

    // Centered sphere skips dw completely and matches straight swept_sphere_aabb closely.
    let straight = swept_sphere_aabb([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.25, 0.0).expect("s");
    let arc_centered = swept_sphere_arc_aabb(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 5.0],
        0.25,
        0.0,
    )
    .expect("ac");
    assert!((arc_centered.max.y - straight.max.y).abs() < 1.0e-12);

    // Show straight swept_sphere_aabb alone MISSES an off-pivot rotating tip, while arc catches it!
    let tip_mid = rotate_axis_angle([1.0, 0.0, 0.0], [0.0, 0.0, core::f64::consts::PI], 0.5); // (0, 1, 0)
    let naive = swept_sphere_aabb([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 0.05, 0.0).expect("naive");
    let exact_arc = swept_sphere_arc_aabb(
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, core::f64::consts::PI],
        0.05,
        0.0,
    )
    .expect("arc");
    assert!(!aabb_contains(naive, tip_mid));
    assert!(aabb_contains(exact_arc, tip_mid));

    // Invalid inputs refuse cleanly.
    assert!(matches!(
        swept_body_aabb(
            straight,
            None,
            [f64::NAN, 0.0, 0.0],
            [0.0; 3],
            1.0,
            false,
            0.0
        ),
        Err(SweepError::InvalidSphere(_))
    ));
    assert!(matches!(
        swept_body_aabb(straight, None, [0.0; 3], [0.0; 3], -0.1, false, 0.0),
        Err(SweepError::InvalidSphere(_))
    ));
}

#[test]
fn g2_thin_2mm_wall_fast_swinging_link_halted_vs_discrete_tunnel() {
    // 2 mm thin static wall at y in [0.0028, 0.0048] (center y = 0.0038, half_y = 0.001 m).
    let wall_half = [0.40, 0.001, 0.40];
    let wall_pose = ColliderPose::from_translation([0.40, 0.0038, 0.0]);
    let wall_geom = SpeculativeGeom::static_world(
        1,
        ConvexGeom::Box {
            half_extents: wall_half,
        },
        wall_pose,
        1,
        1,
    );

    // Thin swinging manipulator blade: length L = 0.50 m (half_x = 0.25), half_y = 0.0008 m,
    // hinged at origin [0, 0, 0], center at [0.25, 0, 0]. Initial top face y = 0.0008 (2 mm gap!).
    let link_half = [0.25, 0.0008, 0.01];
    let dt = 0.01;
    let wall_thickness = 2.0 * wall_half[1]; // 0.002 m
    let v_tip_step = 3.5 * wall_thickness; // 0.007 m = 3.5x wall thickness!
    let omega_z = v_tip_step / (0.50 * dt); // 1.4 rad/s
    let link_pose0 = ColliderPose::from_translation([0.25, 0.0, 0.0]);

    // 1. Prove DISCRETE endpoint check TUNNELS completely past the 2 mm wall!
    let link_pose_discrete_t1 = ColliderPose::from_axis_angle(
        rotate_axis_angle([0.25, 0.0, 0.0], [0.0, 0.0, omega_z * dt], 1.0),
        [0.0, 0.0, 1.0],
        omega_z * dt,
    )
    .expect("t1 pose");
    let wall_prim = PosedPrimitive::new(
        ColliderShape::Box {
            half_extents: wall_half,
        },
        wall_pose,
    )
    .expect("wall prim");
    let link_tip_prim_t1 = PosedPrimitive::new(
        ColliderShape::Box {
            half_extents: [0.02, link_half[1], link_half[2]],
        },
        ColliderPose::from_axis_angle(
            rotate_axis_angle([0.48, 0.0, 0.0], [0.0, 0.0, omega_z * dt], 1.0),
            [0.0, 0.0, 1.0],
            omega_z * dt,
        )
        .expect("tip t1"),
    )
    .expect("tip prim");
    let mut discrete_buf = [ContactPoint::ZERO; MAX_PRIMITIVE_CONTACTS];
    let n_discrete = collide_primitives(
        &link_tip_prim_t1,
        &wall_prim,
        &ContactQuery::EXACT,
        &mut discrete_buf,
    )
    .expect("discrete");
    assert_eq!(
        n_discrete, 0,
        "expected unconstrained tip blade to tunnel completely past 2 mm wall at t=1"
    );
    assert!(
        link_tip_prim_t1.pose().position[1] - link_half[1] > wall_pose.position[1] + wall_half[1],
        "tip did not exit far side of 2 mm wall"
    );
    let _ = link_pose_discrete_t1;

    // 2. Run opt-in speculative CCD on the exact swinging manipulator tip (and full link)!
    let link_spec = SpeculativeGeom::from_spatial_velocity(
        2,
        2,
        ConvexGeom::Box {
            half_extents: link_half,
        },
        link_pose0,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, omega_z],
        dt,
    );
    let cfg = SpeculativeConfig {
        condim: 6, // Verify full condim is preserved (NOT downgraded to 1)!
        ..SpeculativeConfig::default()
    };
    let (contacts, receipt) =
        speculative_advance_pair(&link_spec, &wall_geom, &[], &[], &cfg).expect("speculative");

    assert_eq!(receipt.outcome, AdvanceOutcome::Emitted);
    assert!(!contacts.is_empty() && contacts.len() <= MAX_SPECULATIVE_CONTACTS);
    assert_eq!(receipt.color_rank, ColorRank::Estimated);
    assert_eq!(receipt.authority, NumericalKind::Estimate);

    let c = contacts[0];
    assert_eq!(c.kind, ContactKind::Speculative);
    assert_eq!(c.color_rank, ColorRank::Estimated);
    assert_eq!(c.authority, NumericalKind::Estimate);
    assert_eq!(c.condim, 6);
    assert!(matches!(
        c.evidence_color(),
        Color::Estimated { ref estimator, dispersion }
            if estimator == SPECULATIVE_ESTIMATOR_ID && dispersion.is_infinite()
    ));
    // Normal points from link (y < wall) toward wall (+y).
    assert!(c.normal[1] > 0.99, "expected +y normal, got {:?}", c.normal);
    assert!(
        c.toi_fraction > 0.0 && c.toi_fraction < 0.6,
        "expected early TOI (~0.28), got {}",
        c.toi_fraction
    );
    assert!(
        (c.gap_at_t0 - 0.002).abs() < 2.0e-4,
        "expected ~2 mm initial gap, got {}",
        c.gap_at_t0
    );

    // 3. Apply velocity-level speculative hinge inequality across every emitted contact:
    //    (r_i x k) . n * omega <= gap_i / dt (i.e. x_i * omega <= gap_i / dt).
    let mut omega_clamped = omega_z;
    for con in &contacts {
        let lever_x = con.witness_1_t0[0];
        if lever_x > 1.0e-6 {
            let max_w = con.gap_at_t0.max(0.0) / (lever_x * dt);
            omega_clamped = omega_clamped.min(max_w);
        }
    }
    let tip_top_y_after =
        0.50 * (omega_clamped * dt).sin() + link_half[1] * (omega_clamped * dt).cos();
    let wall_entry_y = wall_pose.position[1] - wall_half[1]; // 0.0028 m
    assert!(
        tip_top_y_after <= wall_entry_y + 1.0e-4,
        "link penetrated past entry face: tip_y={tip_top_y_after:.6} vs wall_entry={wall_entry_y:.6}"
    );
    assert!(
        tip_top_y_after >= wall_entry_y - 5.0e-4,
        "link halted prematurely: tip_y={tip_top_y_after:.6} vs wall_entry={wall_entry_y:.6}"
    );

    // 4. Also verify MuJoCoSolref distance mode yields negative virtual penetration (margin - delta).
    let solref_cfg = SpeculativeConfig {
        distance_mode: SpeculativeDistanceMode::MuJoCoSolref {
            timestep: dt,
            timeconst: 0.02,
            dampratio: 1.0,
        },
        ..cfg
    };
    let (sc, _) =
        speculative_advance_pair(&link_spec, &wall_geom, &[], &[], &solref_cfg).expect("solref");
    assert!(!sc.is_empty());
    assert!(sc[0].distance.is_finite());
}

#[test]
fn g2_two_parallel_thin_walls_5mm_apart_behind_wall_occlusion_filter() {
    // Fast projectile sphere: r = 2 mm, center at x = -5 mm (front face at -3 mm),
    // moving +25 mm along +x in one step (sweeps past BOTH parallel walls!).
    let projectile = SpeculativeGeom::dynamic(
        1,
        1,
        ConvexGeom::Sphere { radius: 0.002 },
        ColliderPose::from_translation([-0.005, 0.0, 0.0]),
        [0.025, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    );

    // Two parallel 2 mm static walls spaced 5 mm apart (clear gap x in [0.002, 0.007]):
    // Near wall: x in [0.000, 0.002]; Far wall: x in [0.007, 0.009].
    let wall_half = [0.001, 0.25, 0.25];
    let near_wall = SpeculativeGeom::static_world(
        10,
        ConvexGeom::Box {
            half_extents: wall_half,
        },
        ColliderPose::from_translation([0.001, 0.0, 0.0]),
        1,
        1,
    );
    let far_wall = SpeculativeGeom::static_world(
        11,
        ConvexGeom::Box {
            half_extents: wall_half,
        },
        ColliderPose::from_translation([0.008, 0.0, 0.0]),
        1,
        1,
    );
    let scene_occluders = [near_wall, far_wall];
    let cfg = SpeculativeConfig::default();

    // Near wall MUST activate (nothing occludes it).
    let (c_near, r_near) =
        speculative_advance_pair(&projectile, &near_wall, &scene_occluders, &[], &cfg)
            .expect("near");
    assert_eq!(r_near.outcome, AdvanceOutcome::Emitted);
    assert_eq!(c_near.len(), 1);
    assert_eq!(r_near.occluded_contacts, 0);
    assert!(c_near[0].normal[0] > 0.999);
    assert!((c_near[0].gap_at_t0 - 0.003).abs() < 1.0e-5);

    // Without occlusion filtering, far wall WOULD produce a phantom speculative contact.
    let (c_far_unfilt, r_far_unfilt) =
        speculative_advance_pair(&projectile, &far_wall, &[], &[], &cfg).expect("far unfilt");
    assert_eq!(r_far_unfilt.outcome, AdvanceOutcome::Emitted);
    assert!(!c_far_unfilt.is_empty());

    // WITH behind-wall 3-segment ray occlusion, far wall MUST be discarded!
    let (c_far, r_far) =
        speculative_advance_pair(&projectile, &far_wall, &scene_occluders, &[], &cfg)
            .expect("far filt");
    assert_eq!(r_far.outcome, AdvanceOutcome::AllOccluded);
    assert!(c_far.is_empty());
    assert!(r_far.occluded_contacts >= 1);

    // If near wall has a non-colliding bitmask, it MUST NOT occlude far wall.
    let mut ghost_wall = near_wall;
    ghost_wall.contype = 0b100;
    ghost_wall.conaffinity = 0b100;
    let (c_far_ghost, r_far_ghost) =
        speculative_advance_pair(&projectile, &far_wall, &[ghost_wall, far_wall], &[], &cfg)
            .expect("ghost");
    assert_eq!(r_far_ghost.outcome, AdvanceOutcome::Emitted);
    assert!(!c_far_ghost.is_empty());

    // Excluded body pair must also not occlude.
    let mut excl_wall = near_wall;
    excl_wall.body_id = 77;
    let excludes = [BodyPairExclude::new(projectile.body_id, 77)];
    assert!(!is_ray_occluded(
        &projectile,
        &far_wall,
        [-0.003, 0.0, 0.0],
        [0.007, 0.0, 0.0],
        &[excl_wall],
        &excludes,
        true,
        1.0e-5,
        1.0e-6,
        64,
    ));

    // Self-contained ray-segment checks across Plane, Sphere, Ellipsoid, Cylinder, Capsule.
    let a = [-1.0, 0.0, 0.0];
    let ab = [2.0, 0.0, 0.0];
    assert!(ray_segment_hits_convex(
        &ConvexGeom::Sphere { radius: 0.2 },
        &ColliderPose::IDENTITY,
        a,
        ab,
        a,
        ab,
        1.0e-5
    ));
    assert!(ray_segment_hits_convex(
        &ConvexGeom::Ellipsoid {
            radii: [0.3, 0.2, 0.1]
        },
        &ColliderPose::IDENTITY,
        a,
        ab,
        a,
        ab,
        1.0e-5
    ));
    assert!(ray_segment_hits_convex(
        &ConvexGeom::Cylinder {
            radius: 0.2,
            half_length: 0.4
        },
        &ColliderPose::IDENTITY,
        a,
        ab,
        a,
        ab,
        1.0e-5
    ));
    assert!(ray_segment_hits_convex(
        &ConvexGeom::Capsule {
            radius: 0.15,
            half_length: 0.3
        },
        &ColliderPose::IDENTITY,
        a,
        ab,
        a,
        ab,
        1.0e-5
    ));
    assert!(ray_segment_hits_convex(
        &ConvexGeom::Plane,
        &ColliderPose::from_axis_angle([0.0; 3], [0.0, 1.0, 0.0], core::f64::consts::FRAC_PI_2)
            .expect("plane"),
        a,
        ab,
        a,
        ab,
        1.0e-5
    ));
    assert!(!ray_segment_hits_convex(
        &ConvexGeom::Sphere { radius: 0.2 },
        &ColliderPose::from_translation([0.0, 0.5, 0.0]),
        a,
        ab,
        a,
        ab,
        1.0e-5
    ));
}

#[test]
fn g0_no_false_activation_on_slow_receding_or_overlapping_pairs_and_extrapolation() {
    let cfg = SpeculativeConfig::default();

    // 1. Slow approaching pair (sweep = 0.02 < pair_min_size = 0.10): pre-filter skips!
    let slow_a = SpeculativeGeom::dynamic(
        1,
        1,
        ConvexGeom::Sphere { radius: 0.10 },
        ColliderPose::from_translation([0.0, 0.0, 0.0]),
        [0.02, 0.0, 0.0],
        [0.0; 3],
    );
    let wall = SpeculativeGeom::static_world(
        2,
        ConvexGeom::Box {
            half_extents: [0.10, 0.5, 0.5],
        },
        ColliderPose::from_translation([0.21, 0.0, 0.0]),
        1,
        1,
    );
    let filt_slow = filter_swept_sphere(&slow_a, &wall, 0.0, 1.0).expect("filt");
    assert_eq!(filt_slow.outcome, FilterOutcome::BelowSpeedThreshold);
    let (cs, rs) = speculative_advance_pair(&slow_a, &wall, &[], &[], &cfg).expect("slow");
    assert!(cs.is_empty());
    assert_eq!(rs.outcome, AdvanceOutcome::SkippedSlowOrStatic);

    // 2. Fast RECEDING pair (both pre-filter enabled and disabled!): 0 speculative contacts!
    let receding_a = SpeculativeGeom::dynamic(
        1,
        1,
        ConvexGeom::Sphere { radius: 0.05 },
        ColliderPose::from_translation([0.0, 0.0, 0.0]),
        [-0.40, 0.0, 0.0],
        [0.0; 3],
    );
    let receding_b = SpeculativeGeom::dynamic(
        2,
        2,
        ConvexGeom::Sphere { radius: 0.05 },
        ColliderPose::from_translation([0.12, 0.0, 0.0]),
        [0.40, 0.0, 0.0],
        [0.0; 3],
    );
    let (cr1, rr1) =
        speculative_advance_pair(&receding_a, &receding_b, &[], &[], &cfg).expect("rec1");
    assert!(cr1.is_empty());
    assert_eq!(rr1.outcome, AdvanceOutcome::SkippedSpherePrefilter);

    let cfg_nofilt = SpeculativeConfig {
        use_sphere_prefilter: false,
        ..cfg
    };
    let (cr2, rr2) =
        speculative_advance_pair(&receding_a, &receding_b, &[], &[], &cfg_nofilt).expect("rec2");
    assert!(cr2.is_empty());
    assert_eq!(rr2.outcome, AdvanceOutcome::Receding);

    // 3. Fast pair ALREADY overlapping at t = 0: handled by discrete, NOT speculative.
    let overlap_a = SpeculativeGeom::dynamic(
        1,
        1,
        ConvexGeom::Sphere { radius: 0.05 },
        ColliderPose::from_translation([0.0, 0.0, 0.0]),
        [0.40, 0.0, 0.0],
        [0.0; 3],
    );
    let overlap_b = SpeculativeGeom::static_world(
        2,
        ConvexGeom::Sphere { radius: 0.05 },
        ColliderPose::from_translation([0.08, 0.0, 0.0]),
        1,
        1,
    );
    let (co, ro) =
        speculative_advance_pair(&overlap_a, &overlap_b, &[], &[], &cfg).expect("overlap");
    assert!(co.is_empty());
    assert_eq!(ro.outcome, AdvanceOutcome::AlreadyInContact);

    // 4. Plane vs fast approaching box yields multi-contact patch (up to 4) + linear extrap check.
    let plane = SpeculativeGeom::static_world(10, ConvexGeom::Plane, ColliderPose::IDENTITY, 1, 1);
    let falling_box = SpeculativeGeom::dynamic(
        11,
        11,
        ConvexGeom::Box {
            half_extents: [0.05, 0.05, 0.05],
        },
        ColliderPose::from_translation([0.0, 0.0, 0.08]),
        [0.0, 0.0, -0.15],
        [0.0, 0.0, 0.4], // axial spin makes rot_sweep > 0 so 1 iter stops early -> linear extrap!
    );
    let (cp, rp) = speculative_advance_pair(
        &plane,
        &falling_box,
        &[],
        &[],
        &SpeculativeConfig {
            max_advance_iterations: 1,
            ..cfg
        },
    )
    .expect("plane box");
    assert_eq!(rp.outcome, AdvanceOutcome::Emitted);
    assert!(rp.used_linear_extrapolation);
    assert_eq!(
        cp.len(),
        4,
        "flat box vs plane should emit 4 MultiCCD contacts"
    );
    for c in &cp {
        assert_eq!(c.kind, ContactKind::Speculative);
        assert_eq!(c.color_rank, ColorRank::Estimated);
        assert!(c.normal[2] > 0.999);
    }

    // Sanity check advance_pose unit rotation.
    let p_adv = advance_pose(
        &ColliderPose::IDENTITY,
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 0.5],
        0.5,
    );
    assert!(p_adv.validate().is_ok());
    assert!((p_adv.position[0] - 0.5).abs() < 1.0e-15);
}

#[test]
fn g5_warm_zero_alloc_determinism_and_typed_refusals() {
    let box_a = SpeculativeGeom::dynamic(
        1,
        1,
        ConvexGeom::Box {
            half_extents: [0.04, 0.04, 0.04],
        },
        ColliderPose::from_translation([0.0, 0.0, 0.0]),
        [0.12, 0.0, 0.0],
        [0.0, 0.0, 0.2],
    );
    let box_b = SpeculativeGeom::static_world(
        2,
        ConvexGeom::Box {
            half_extents: [0.04, 0.2, 0.2],
        },
        ColliderPose::from_translation([0.11, 0.0, 0.0]),
        1,
        1,
    );
    let cfg = SpeculativeConfig::default();

    let mut scratch = SpeculativeScratch::default();
    let mut out: Vec<SpeculativeContact> = Vec::with_capacity(MAX_SPECULATIVE_CONTACTS);

    let r1 = speculative_advance_pair_into(&box_a, &box_b, &[], &[], &cfg, &mut scratch, &mut out)
        .expect("warm 1");
    assert_eq!(r1.outcome, AdvanceOutcome::Emitted);
    let first = out.clone();
    let fp = scratch.allocation_fingerprint();
    let out_ptr = out.as_ptr();
    let out_cap = out.capacity();

    for _ in 0..8 {
        let r2 =
            speculative_advance_pair_into(&box_a, &box_b, &[], &[], &cfg, &mut scratch, &mut out)
                .expect("warm repeat");
        assert_eq!(r1, r2);
        assert_eq!(scratch.allocation_fingerprint(), fp, "scratch reallocated");
        assert_eq!(out.as_ptr(), out_ptr, "out buffer reallocated");
        assert_eq!(out.capacity(), out_cap);
        assert_eq!(out.len(), first.len());
        for (a, b) in out.iter().zip(first.iter()) {
            assert_eq!(a.distance.to_bits(), b.distance.to_bits());
            assert_eq!(a.toi_fraction.to_bits(), b.toi_fraction.to_bits());
            for k in 0..3 {
                assert_eq!(a.position[k].to_bits(), b.position[k].to_bits());
                assert_eq!(a.normal[k].to_bits(), b.normal[k].to_bits());
            }
        }
    }

    // Typed refusals: two planes, bad condim, bad target_fraction, non-finite motion.
    let pl = SpeculativeGeom::static_world(1, ConvexGeom::Plane, ColliderPose::IDENTITY, 1, 1);
    assert_eq!(
        speculative_advance_pair(&pl, &pl, &[], &[], &cfg).unwrap_err(),
        SpeculativeError::TwoUnboundedPlanes
    );
    assert!(matches!(
        speculative_advance_pair(
            &box_a,
            &box_b,
            &[],
            &[],
            &SpeculativeConfig { condim: 2, ..cfg }
        ),
        Err(SpeculativeError::InvalidConfig { .. })
    ));
    assert!(matches!(
        speculative_advance_pair(
            &box_a,
            &box_b,
            &[],
            &[],
            &SpeculativeConfig {
                target_fraction: 1.5,
                ..cfg
            }
        ),
        Err(SpeculativeError::InvalidConfig { .. })
    ));
    let mut bad_box = box_a;
    bad_box.linear_step[1] = f64::INFINITY;
    assert!(matches!(
        speculative_advance_pair(&bad_box, &box_b, &[], &[], &cfg),
        Err(SpeculativeError::InvalidGeom { .. })
    ));
}
