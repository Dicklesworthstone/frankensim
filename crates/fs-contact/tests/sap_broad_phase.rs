//! Gauntlet G0/G3/G4/G5 verification for covariance-aligned radix-sort SAP,
//! 4-layer robotics `CollisionFilter`, and dual-BVH 6-axis OBB midphase
//! (bead `frankensim-mujoco-robotics-k6d9k.20`).

#![forbid(unsafe_code)]

use fs_contact::broad_phase::{
    AAMM_EPS_F32, AAMM_EPS_F64, BodyBvh, BodyFilterState, BodyPairExclude, BodyTreeRef,
    BroadPhaseBudgetExceeded, CanonicalPair, CollisionFilter, FilterError, GeomLocalBounds,
    MidPhaseGeom, MidPhasePair, MidPhasePairKind, MidPhaseWorkspace, ObbRelativeFrame,
    PairOverride, SAP_RADIX_MIN, SapBodyInput, SapBroadPhase, SapCompositeBody, SapConfig,
    SapEndpoint, SapError, SapFrame, SapGeomInput, SapGeomShape, SapWorkspace, SleepState,
    aamm_slack_f32, aamm_slack_f64, bitmask_allows, collide_body_trees_into, collide_obb_aabb,
    collide_obb_frame, collide_obb_leaf, float_to_radix_key, leaf_sphere_overlap, make_aamm,
    make_sap_frame, radix_key_to_float, sap_radix_sort, sap_sort_endpoints, sort_midphase_pairs,
};
use fs_contact::primitives::{
    ContactPoint, ContactQuery, MAX_PRIMITIVE_CONTACTS, PairRoute, PosedPrimitive, collide, route,
};
use fs_query::primitives::{ColliderPose, ColliderShape};

/// Deterministic SplitMix64 PRNG (zero external dependencies).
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

    fn usize_below(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn pose(&mut self, pos: [f64; 3]) -> ColliderPose {
        loop {
            let q = [
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            ];
            let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            if n2 > 1e-3 && n2 <= 1.0 {
                return ColliderPose::from_quaternion(pos, q).expect("valid quaternion");
            }
        }
    }

    fn bounded_shape(&mut self) -> SapGeomShape {
        match self.usize_below(6) {
            0 => SapGeomShape::Sphere {
                radius: self.range(0.05, 0.45),
            },
            1 => SapGeomShape::Capsule {
                radius: self.range(0.04, 0.25),
                half_length: self.range(0.05, 0.5),
            },
            2 => SapGeomShape::Ellipsoid {
                radii: [
                    self.range(0.05, 0.4),
                    self.range(0.05, 0.4),
                    self.range(0.05, 0.4),
                ],
            },
            3 => SapGeomShape::Cylinder {
                radius: self.range(0.05, 0.35),
                half_length: self.range(0.05, 0.45),
            },
            4 => SapGeomShape::Box {
                half_extents: [
                    self.range(0.05, 0.4),
                    self.range(0.05, 0.4),
                    self.range(0.05, 0.4),
                ],
            },
            _ => {
                let c = [
                    self.range(-0.1, 0.1),
                    self.range(-0.1, 0.1),
                    self.range(-0.1, 0.1),
                ];
                let h = [
                    self.range(0.05, 0.25),
                    self.range(0.05, 0.25),
                    self.range(0.05, 0.25),
                ];
                // Sphere about origin guaranteed to enclose shifted local box `c +/- h`.
                let mx = c[0].abs() + h[0];
                let my = c[1].abs() + h[1];
                let mz = c[2].abs() + h[2];
                let r = (mx * mx + my * my + mz * mz).sqrt();
                SapGeomShape::Bounded {
                    local_center: c,
                    local_half_extents: h,
                    bounding_radius: r,
                }
            }
        }
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize_below(i + 1);
            slice.swap(i, j);
        }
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

fn to_collider_shape(shape: SapGeomShape) -> Option<ColliderShape> {
    match shape {
        SapGeomShape::Plane => Some(ColliderShape::Plane),
        SapGeomShape::Sphere { radius } => Some(ColliderShape::Sphere { radius }),
        SapGeomShape::Capsule {
            radius,
            half_length,
        } => Some(ColliderShape::Capsule {
            radius,
            half_length,
        }),
        SapGeomShape::Ellipsoid { radii } => Some(ColliderShape::Ellipsoid { radii }),
        SapGeomShape::Cylinder {
            radius,
            half_length,
        } => Some(ColliderShape::Cylinder {
            radius,
            half_length,
        }),
        SapGeomShape::Box { half_extents } => Some(ColliderShape::Box { half_extents }),
        SapGeomShape::Bounded { .. } => None,
    }
}

/// True narrowphase contact oracle using `fs_contact::primitives::collide`
/// when an analytic kernel exists for the pair.
fn analytic_pair_collides(
    s1: SapGeomShape,
    p1: ColliderPose,
    s2: SapGeomShape,
    p2: ColliderPose,
    margin: f64,
) -> Option<bool> {
    let c1 = to_collider_shape(s1)?;
    let c2 = to_collider_shape(s2)?;
    if !matches!(route(c1.kind(), c2.kind()), PairRoute::Analytic { .. }) {
        return None;
    }
    let pp1 = PosedPrimitive::new(c1, p1).ok()?;
    let pp2 = PosedPrimitive::new(c2, p2).ok()?;
    let mut cbuf = [ContactPoint::ZERO; MAX_PRIMITIVE_CONTACTS];
    let n = collide(&pp1, &pp2, &ContactQuery::new(margin), &mut cbuf).ok()?;
    Some(n > 0)
}

fn intervals_overlap_3d(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> bool {
    a.0[0] <= b.1[0]
        && b.0[0] <= a.1[0]
        && a.0[1] <= b.1[1]
        && b.0[1] <= a.1[1]
        && a.0[2] <= b.1[2]
        && b.0[2] <= a.1[2]
}

/// Independent brute-force reference for geom-pair overlap inside a body pair
/// using the exact same sphere + 6-axis OBB / plane-OBB conditions.
fn brute_force_geom_overlap(g1: &MidPhaseGeom, g2: &MidPhaseGeom) -> bool {
    if !bitmask_allows(g1.contype, g1.conaffinity, g2.contype, g2.conaffinity) {
        return false;
    }
    if g1.shape.is_plane() && g2.shape.is_plane() {
        return false;
    }
    let bound = g1.margin + g1.gap + g2.margin + g2.gap;
    if !leaf_sphere_overlap(g1, g2, bound) {
        return false;
    }
    if g1.shape.is_plane() || g2.shape.is_plane() {
        let (plane, other) = if g1.shape.is_plane() {
            (g1, g2)
        } else {
            (g2, g1)
        };
        if matches!(other.shape, SapGeomShape::Sphere { .. }) {
            return true;
        }
        let n = [
            plane.world_pose.rotation[0][2],
            plane.world_pose.rotation[1][2],
            plane.world_pose.rotation[2][2],
        ];
        let b = GeomLocalBounds::from_shape_local(&other.shape);
        let rot = other.world_pose.rotation;
        let c = b.center;
        let wc = [
            other.world_pose.position[0] + rot[0][0] * c[0] + rot[0][1] * c[1] + rot[0][2] * c[2],
            other.world_pose.position[1] + rot[1][0] * c[0] + rot[1][1] * c[1] + rot[1][2] * c[2],
            other.world_pose.position[2] + rot[2][0] * c[0] + rot[2][1] * c[1] + rot[2][2] * c[2],
        ];
        let d = [
            wc[0] - plane.world_pose.position[0],
            wc[1] - plane.world_pose.position[1],
            wc[2] - plane.world_pose.position[2],
        ];
        let sd = dot(n, d);
        let h = b.half_extents;
        let ext = (n[0] * rot[0][0] + n[1] * rot[1][0] + n[2] * rot[2][0]).abs() * h[0]
            + (n[0] * rot[0][1] + n[1] * rot[1][1] + n[2] * rot[2][1]).abs() * h[1]
            + (n[0] * rot[0][2] + n[1] * rot[1][2] + n[2] * rot[2][2]).abs() * h[2];
        let limit = ext + bound;
        let tol =
            AAMM_EPS_F64 * (1.0 + limit.abs().max(d[0].abs()).max(d[1].abs()).max(d[2].abs()));
        return sd <= limit + tol;
    }
    let s1 = matches!(g1.shape, SapGeomShape::Sphere { .. });
    let s2 = matches!(g2.shape, SapGeomShape::Sphere { .. });
    if s1 && s2 {
        return true;
    }
    let b1 = GeomLocalBounds::from_shape_local(&g1.shape);
    let b2 = GeomLocalBounds::from_shape_local(&g2.shape);
    collide_obb_leaf(&b1, &b2, &g1.world_pose, &g2.world_pose, bound, None)
}

#[test]
fn covariance_aligned_sap_frame_diagonal_and_axis_aligned_fallback() {
    // 1) Diagonal 2D corridor along (1, 1, 0) -> covariance-aligned frame.
    let mut pts = Vec::new();
    for i in 0..100 {
        let t = (i as f64 - 50.0) * 0.5;
        let w = ((i % 5) as f64 - 2.0) * 0.05;
        pts.push([t - w, t + w, ((i % 3) as f64 - 1.0) * 0.02]);
    }
    let (frame, axis) = make_sap_frame(&pts).expect("non-empty points");
    assert!(!frame.axis_aligned, "diagonal corridor should rotate frame");
    assert_eq!(axis, 0, "rotated frame always sweeps row 0 (e0)");
    let expected_dir = [
        core::f64::consts::FRAC_1_SQRT_2,
        core::f64::consts::FRAC_1_SQRT_2,
        0.0,
    ];
    assert!(
        dot(frame.rows[0], expected_dir).abs() > 0.9999,
        "e0={:?} should align with diagonal",
        frame.rows[0]
    );
    // Right-handed orthonormal basis check.
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot(frame.rows[i], frame.rows[j]) - target).abs() < 1e-13,
                "frame not orthonormal at ({i}, {j})"
            );
        }
    }
    let det = dot(cross(frame.rows[0], frame.rows[1]), frame.rows[2]);
    assert!((det - 1.0).abs() < 1e-13, "det={det} must be +1");

    // 2) 3D diagonal corridor along (2, -1, 1.5).
    let raw_dir = [2.0_f64, -1.0, 1.5];
    let dir_len = dot(raw_dir, raw_dir).sqrt();
    let dir = [
        raw_dir[0] / dir_len,
        raw_dir[1] / dir_len,
        raw_dir[2] / dir_len,
    ];
    let pts3: Vec<[f64; 3]> = (0..80)
        .map(|i| {
            let t = i as f64 * 0.7;
            [
                t * dir[0] + ((i % 3) as f64) * 0.01,
                t * dir[1] - ((i % 5) as f64) * 0.01,
                t * dir[2] + ((i % 7) as f64) * 0.01,
            ]
        })
        .collect();
    let (frame3, axis3) = make_sap_frame(&pts3).expect("non-empty");
    assert!(!frame3.axis_aligned);
    assert_eq!(axis3, 0);
    assert!(dot(frame3.rows[0], dir).abs() > 0.999);

    // 3) Axis-aligned fallback picks the largest-variance axis when off_diag <= 0.1 * d_max.
    for dominant in 0..3 {
        let mut aa_pts = Vec::new();
        for i in 0..40 {
            let mut p = [0.0; 3];
            p[dominant] = i as f64 * 2.0;
            p[(dominant + 1) % 3] = ((i % 2) as f64) * 0.05;
            p[(dominant + 2) % 3] = ((i % 3) as f64) * 0.05;
            aa_pts.push(p);
        }
        let (f, ax) = make_sap_frame(&aa_pts).expect("non-empty");
        assert!(
            f.axis_aligned,
            "dominant axis {dominant} should stay world-aligned"
        );
        assert_eq!(ax, dominant);
    }

    // 4) Empty points return None; single point falls back to identity axis 0.
    assert!(make_sap_frame(&[]).is_none());
    let (single, ax_s) = make_sap_frame(&[[42.0, -7.0, 13.0]]).expect("single point");
    assert!(single.axis_aligned);
    assert_eq!(ax_s, 0);
    assert_eq!(single.origin, [42.0, -7.0, 13.0]);
}

#[test]
fn shifted_p0_covariance_invariance_far_from_origin() {
    let mut rng = Rng(0x5EED_FA40_0001);
    let base_pts: Vec<[f64; 3]> = (0..120)
        .map(|i| {
            let t = i as f64 * 0.4;
            [
                t + rng.range(-0.3, 0.3),
                0.7 * t + rng.range(-0.2, 0.2),
                -0.5 * t + rng.range(-0.15, 0.15),
            ]
        })
        .collect();
    let (f0, ax0) = make_sap_frame(&base_pts).expect("base frame");
    assert!(!f0.axis_aligned);

    for offset in [[1.0e4, -5.0e3, 200.0], [1.0e7, -5.0e6, 2.0e5]] {
        let shifted: Vec<[f64; 3]> = base_pts
            .iter()
            .map(|p| [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]])
            .collect();
        let (fs, axs) = make_sap_frame(&shifted).expect("shifted frame");
        assert_eq!(axs, ax0);
        assert!(!fs.axis_aligned);
        for row in 0..3 {
            let align = dot(f0.rows[row], fs.rows[row]).abs();
            assert!(
                align > 1.0 - 1e-10,
                "offset {offset:?} row {row} alignment degraded to {align}"
            );
        }
    }

    // Full SAP pair-set invariance with flush zero-margin rotated stack at (1e4, -5e3, 200).
    let q_rot = ColliderPose::from_axis_angle([0.0; 3], [1.0, 2.0, -0.5], 0.73).expect("rot");
    let up = [
        q_rot.rotation[0][2],
        q_rot.rotation[1][2],
        q_rot.rotation[2][2],
    ];
    let half = [0.4, 0.3, 0.25];
    let step = 2.0 * half[2];

    let build_stack = |origin: [f64; 3]| -> (Vec<BodyFilterState>, Vec<[SapGeomInput; 1]>) {
        let mut filters = Vec::new();
        let mut geoms = Vec::new();
        for k in 0..30u32 {
            let pos = [
                origin[0] + up[0] * (k as f64 * step),
                origin[1] + up[1] * (k as f64 * step),
                origin[2] + up[2] * (k as f64 * step),
            ];
            filters.push(BodyFilterState::dynamic(k + 1, 1, 1));
            geoms.push([SapGeomInput {
                geom_id: k + 1,
                shape: SapGeomShape::Box { half_extents: half },
                pose: ColliderPose {
                    position: pos,
                    rotation: q_rot.rotation,
                },
                contype: 1,
                conaffinity: 1,
                margin: 0.0,
                gap: 0.0,
            }]);
        }
        (filters, geoms)
    };

    let filter = CollisionFilter::new(false, false);
    let mut sap = SapBroadPhase::new(SapConfig::default());
    let mut out_origin = Vec::new();
    let mut out_far = Vec::new();

    let (f_o, g_o) = build_stack([0.0; 3]);
    let b_o: Vec<_> = f_o
        .iter()
        .zip(g_o.iter())
        .map(|(&flt, gs)| SapBodyInput {
            filter: flt,
            geoms: gs,
            always_colliding: false,
        })
        .collect();
    sap.detect_body_pairs(&b_o, &filter, &mut out_origin)
        .expect("origin stack");

    let (f_f, g_f) = build_stack([1.0e4, -5.0e3, 200.0]);
    let b_f: Vec<_> = f_f
        .iter()
        .zip(g_f.iter())
        .map(|(&flt, gs)| SapBodyInput {
            filter: flt,
            geoms: gs,
            always_colliding: false,
        })
        .collect();
    sap.detect_body_pairs(&b_f, &filter, &mut out_far)
        .expect("far stack");

    // Every adjacent flush touching pair (k, k+1) MUST be detected at both origins.
    for k in 1..30u32 {
        let pair = CanonicalPair::new(k, k + 1);
        assert!(
            out_origin.contains(&pair),
            "missing origin flush pair {pair:?}"
        );
        assert!(out_far.contains(&pair), "missing far flush pair {pair:?}");
    }
    assert_eq!(out_origin, out_far);
}

#[test]
fn tightened_sphere_intersect_obb_aamm_and_ulp_slack() {
    // Rotated disc-like cylinder at 45 deg: OBB projection exceeds bounding sphere
    // along the diagonal, while bounding sphere exceeds OBB perpendicular to disc.
    let cyl = SapGeomShape::Cylinder {
        radius: 1.0,
        half_length: 0.1,
    };
    let r_bound = cyl.bounding_radius().expect("bounded");
    let pose_45 =
        ColliderPose::from_axis_angle([0.0; 3], [0.0, 0.0, 1.0], core::f64::consts::FRAC_PI_4)
            .expect("pose");
    let geom = SapGeomInput {
        geom_id: 1,
        shape: cyl,
        pose: pose_45,
        contype: 1,
        conaffinity: 1,
        margin: 0.0,
        gap: 0.0,
    };
    let (lo, hi) = make_aamm(&[geom], &SapFrame::IDENTITY, false).expect("aamm");
    let obb_only_x = core::f64::consts::SQRT_2; // |cos45|*1 + |sin45|*1
    // X tightened by sphere (`sqrt(1.01) ~ 1.005 < 1.414`), Z tightened by OBB (`0.1 < 1.005`).
    assert!(
        hi[0] < obb_only_x - 0.3,
        "expected sphere tightening on x: {}",
        hi[0]
    );
    assert!((hi[0] - r_bound).abs() < 1e-10);
    assert!(
        hi[2] < r_bound - 0.8,
        "expected OBB tightening on z: {}",
        hi[2]
    );
    assert!((hi[2] - 0.1).abs() < 1e-10);
    assert_eq!(lo[0], -hi[0]);

    // Check relative ULP slack helpers.
    assert!((aamm_slack_f64(-100.0, 100.0) - AAMM_EPS_F64 * 101.0).abs() < 1e-24);
    assert!((aamm_slack_f32(-100.0, 100.0) - AAMM_EPS_F32 * 101.0).abs() < 1e-10);

    // Every exact support point of all 5 bounded primitives stays inside make_aamm.
    let mut rng = Rng(0xA4AA_51AC_0002);
    let shapes = [
        ColliderShape::Sphere { radius: 0.4 },
        ColliderShape::Capsule {
            radius: 0.25,
            half_length: 0.35,
        },
        ColliderShape::Ellipsoid {
            radii: [0.5, 0.2, 0.3],
        },
        ColliderShape::Cylinder {
            radius: 0.4,
            half_length: 0.15,
        },
        ColliderShape::Box {
            half_extents: [0.45, 0.2, 0.35],
        },
    ];
    let frame_pts = [[0.0, 0.0, 0.0], [10.0, 7.0, -4.0], [20.0, 14.5, -7.8]];
    let (frame, _) = make_sap_frame(&frame_pts).expect("frame");
    for shape in shapes {
        let pose = rng.pose([1234.5, -678.9, 42.1]);
        let g = SapGeomInput {
            geom_id: 7,
            shape: SapGeomShape::from(shape),
            pose,
            contype: 1,
            conaffinity: 1,
            margin: 0.0,
            gap: 0.0,
        };
        let (lo, hi) = make_aamm(&[g], &frame, false).expect("bounded");
        for axis in 0..3 {
            for sign in [-1.0_f64, 1.0] {
                let world_dir = [
                    sign * frame.rows[axis][0],
                    sign * frame.rows[axis][1],
                    sign * frame.rows[axis][2],
                ];
                let r = pose.rotation;
                let local_dir = [
                    r[0][0] * world_dir[0] + r[1][0] * world_dir[1] + r[2][0] * world_dir[2],
                    r[0][1] * world_dir[0] + r[1][1] * world_dir[1] + r[2][1] * world_dir[2],
                    r[0][2] * world_dir[0] + r[1][2] * world_dir[1] + r[2][2] * world_dir[2],
                ];
                let sp_local = shape.support_local(local_dir).expect("bounded support");
                let sp_world = [
                    pose.position[0]
                        + r[0][0] * sp_local[0]
                        + r[0][1] * sp_local[1]
                        + r[0][2] * sp_local[2],
                    pose.position[1]
                        + r[1][0] * sp_local[0]
                        + r[1][1] * sp_local[1]
                        + r[1][2] * sp_local[2],
                    pose.position[2]
                        + r[2][0] * sp_local[0]
                        + r[2][1] * sp_local[1]
                        + r[2][2] * sp_local[2],
                ];
                let proj = frame.project_point(sp_world);
                assert!(
                    proj[axis] >= lo[axis] && proj[axis] <= hi[axis],
                    "shape {shape:?} axis {axis} support {} outside [{}, {}]",
                    proj[axis],
                    lo[axis],
                    hi[axis]
                );
            }
        }
    }

    // Plane bypass skips SAP and still pairs against distant dynamic body.
    let plane_geom = [SapGeomInput {
        geom_id: 1,
        shape: SapGeomShape::Plane,
        pose: ColliderPose::IDENTITY,
        contype: 1,
        conaffinity: 1,
        margin: 0.0,
        gap: 0.0,
    }];
    assert!(make_aamm(&plane_geom, &SapFrame::IDENTITY, false).is_none());
    let dyn_geom = [SapGeomInput {
        geom_id: 2,
        shape: SapGeomShape::Sphere { radius: 0.5 },
        pose: ColliderPose::from_translation([9999.0, -8888.0, 0.25]),
        contype: 1,
        conaffinity: 1,
        margin: 0.0,
        gap: 0.0,
    }];
    let bodies = [
        SapBodyInput {
            filter: BodyFilterState::static_world(0, 1, 1),
            geoms: &plane_geom,
            always_colliding: false,
        },
        SapBodyInput {
            filter: BodyFilterState::dynamic(1, 1, 1),
            geoms: &dyn_geom,
            always_colliding: false,
        },
    ];
    let mut sap = SapBroadPhase::new(SapConfig::default());
    let mut pairs = Vec::new();
    let report = sap
        .detect_body_pairs(&bodies, &CollisionFilter::default(), &mut pairs)
        .expect("plane bypass");
    assert_eq!(report.always_colliding_count, 1);
    assert_eq!(report.sap_body_count, 1);
    assert_eq!(pairs, vec![CanonicalPair::new(0, 1)]);
}

#[test]
fn radix_sort_4pass_float_keys_signed_zero_subnormals_and_fallback() {
    // Ordered IEEE-754 f32 ladder covering extremes, subnormals, and signed zeros.
    let ordered = [
        f32::NEG_INFINITY,
        -f32::MAX,
        -1.0e12_f32,
        -1.5_f32,
        -f32::MIN_POSITIVE,
        f32::from_bits(0x8000_0002),
        f32::from_bits(0x8000_0001), // largest negative subnormal (-min_subnormal)
        -0.0_f32,
        0.0_f32,
        f32::from_bits(0x0000_0001), // smallest positive subnormal
        f32::from_bits(0x0000_0002),
        f32::MIN_POSITIVE,
        1.5_f32,
        1.0e12_f32,
        f32::MAX,
        f32::INFINITY,
    ];
    assert_eq!(float_to_radix_key(-0.0_f32), float_to_radix_key(0.0_f32));
    assert_eq!(
        radix_key_to_float(float_to_radix_key(-0.0_f32)).to_bits(),
        0x0000_0000,
        "-0.0 must decode to +0.0"
    );
    for win in ordered.windows(2) {
        let k0 = float_to_radix_key(win[0]);
        let k1 = float_to_radix_key(win[1]);
        if win[0] == 0.0 && win[1] == 0.0 {
            assert_eq!(k0, k1);
        } else {
            assert!(
                k0 < k1,
                "{} ({k0:#x}) must sort < {} ({k1:#x})",
                win[0],
                win[1]
            );
        }
        let dec = radix_key_to_float(k0);
        if win[0] == 0.0 {
            assert_eq!(dec.to_bits(), 0);
        } else {
            assert_eq!(dec.to_bits(), win[0].to_bits());
        }
    }

    // Constant-byte skipping (0, 1, 2, 3, and 4 active byte passes) + stability.
    let n = 140usize;
    let mut sortbuf = vec![SapEndpoint::default(); n];
    let mut scratch = vec![SapEndpoint::default(); n];

    // 0 active passes: all identical (-0.0 and +0.0 mixed -> all decode to +0.0, stable ids).
    let zeros: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
        .collect();
    sap_radix_sort(&mut sortbuf, &mut scratch, &zeros);
    for (i, ep) in sortbuf.iter().enumerate() {
        assert_eq!(ep.id as usize, i, "stability broken on signed zeros");
        assert_eq!(ep.value.to_bits(), 0);
    }

    // 1 active pass (only low byte varies), 2 active passes, 3 active passes, 4 active passes.
    for active_bytes in 1..=4usize {
        let mut rng = Rng(0xAD1A_0000 + active_bytes as u64);
        let vals: Vec<f64> = (0..n)
            .map(|_| {
                let mut bits = 1.0_f32.to_bits();
                for b in 0..active_bytes {
                    if b == 3 {
                        // Flip sign randomly without creating NaN/Inf.
                        if rng.usize_below(2) == 0 {
                            bits ^= 0x8000_0000;
                        }
                    } else {
                        let byte = (rng.next_u64() & 0xFF) as u32;
                        bits = (bits & !(0xFF << (8 * b))) | (byte << (8 * b));
                    }
                }
                f64::from(f32::from_bits(bits))
            })
            .collect();
        sap_radix_sort(&mut sortbuf, &mut scratch, &vals);
        let mut expected: Vec<(u32, u32)> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| (float_to_radix_key(v as f32), i as u32))
            .collect();
        expected.sort();
        for (i, (&ep, &(ek, eid))) in sortbuf.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                (ep.key, ep.id),
                (ek, eid),
                "active_bytes={active_bytes} pos={i}"
            );
            assert_eq!(ep.value.to_bits(), radix_key_to_float(ek).to_bits());
        }
    }

    // Threshold check: n = SAP_RADIX_MIN - 1 uses insertion fallback; n = SAP_RADIX_MIN uses radix.
    let mut rng = Rng(0x742E_5401);
    for (len, expect_radix) in [(SAP_RADIX_MIN - 1, false), (SAP_RADIX_MIN, true)] {
        let vals: Vec<f64> = (0..len)
            .map(|i| {
                if i % 11 == 0 {
                    -0.0
                } else if i % 11 == 1 {
                    0.0
                } else {
                    rng.range(-500.0, 500.0)
                }
            })
            .collect();
        let mut buf = vec![SapEndpoint::default(); len];
        let mut tmp = vec![SapEndpoint::default(); len];
        let used = sap_sort_endpoints(&mut buf, &mut tmp, &vals);
        assert_eq!(used, expect_radix);
        let mut expected: Vec<(u32, u32)> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| (float_to_radix_key(v as f32), i as u32))
            .collect();
        expected.sort();
        let actual: Vec<(u32, u32)> = buf.iter().map(|e| (e.key, e.id)).collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn collision_filter_4_layer_matrix() {
    // 1) One-way bitmask rule.
    assert!(bitmask_allows(0b01, 0b00, 0b00, 0b01)); // ct1 & ca2 != 0
    assert!(bitmask_allows(0b00, 0b10, 0b10, 0b00)); // ct2 & ca1 != 0
    assert!(!bitmask_allows(0, 0, 0, 0)); // both zero blocked
    assert!(!bitmask_allows(0, 0, 0xFF, 0xFF)); // one side zero blocked
    assert!(!bitmask_allows(0b01, 0b01, 0b10, 0b10)); // disjoint nonzero blocked

    // 2) Body topology & sleep rules.
    let f_parent_sleep = CollisionFilter::new(true, true);
    let f_noparent_sleep = CollisionFilter::new(false, true);

    let world = BodyFilterState::static_world(0, 1, 1);
    let static_fix = BodyFilterState {
        body_id: 10,
        weld_id: 10,
        parent_weld_id: 0,
        weld_dof_count: 0,
        is_mocap: false,
        sleep_state: SleepState::Static,
        contype: 1,
        conaffinity: 1,
    };
    let mocap = BodyFilterState::mocap(20, 1, 1);
    let awake_parent = BodyFilterState::dynamic(1, 1, 1);
    let awake_child = BodyFilterState {
        parent_weld_id: 1,
        ..BodyFilterState::dynamic(2, 1, 1)
    };
    let welded_sibling = BodyFilterState {
        weld_id: 1,
        ..BodyFilterState::dynamic(3, 1, 1)
    };
    let asleep_a = BodyFilterState {
        sleep_state: SleepState::Asleep,
        ..BodyFilterState::dynamic(4, 1, 1)
    };
    let asleep_b = BodyFilterState {
        sleep_state: SleepState::Asleep,
        ..BodyFilterState::dynamic(5, 1, 1)
    };

    // World parent (weld_id == 0) is NOT filtered out against dynamic child!
    assert!(f_parent_sleep.allows_body_pair(&world, &awake_parent));
    // Same weld_id skipped.
    assert!(!f_parent_sleep.allows_body_pair(&awake_parent, &welded_sibling));
    // Both DOF-less skipped (static-static, static-mocap, mocap-mocap).
    assert!(!f_parent_sleep.allows_body_pair(&world, &static_fix));
    assert!(!f_parent_sleep.allows_body_pair(&world, &mocap));
    assert!(!f_parent_sleep.allows_body_pair(&static_fix, &mocap));
    // Sleep: asleep-asleep skipped, asleep-world skipped, asleep-static skipped,
    // asleep-mocap KEPT, asleep-awake KEPT!
    assert!(!f_parent_sleep.allows_body_pair(&asleep_a, &asleep_b));
    assert!(!f_parent_sleep.allows_body_pair(&asleep_a, &world));
    assert!(!f_parent_sleep.allows_body_pair(&asleep_a, &static_fix));
    assert!(f_parent_sleep.allows_body_pair(&asleep_a, &mocap));
    assert!(f_parent_sleep.allows_body_pair(&asleep_a, &awake_parent));
    // Parent-child skip + override via filter_parent = false.
    assert!(!f_parent_sleep.allows_body_pair(&awake_parent, &awake_child));
    assert!(f_noparent_sleep.allows_body_pair(&awake_parent, &awake_child));

    // End-to-end SAP check with ZERO awake bodies: sleeping-vs-mocap STILL emitted!
    let sphere_geom = |gid: u32, x: f64| {
        [SapGeomInput {
            geom_id: gid,
            shape: SapGeomShape::Sphere { radius: 0.5 },
            pose: ColliderPose::from_translation([x, 0.0, 0.0]),
            contype: 1,
            conaffinity: 1,
            margin: 0.0,
            gap: 0.0,
        }]
    };
    let g_a = sphere_geom(1, 0.0);
    let g_b = sphere_geom(2, 0.2);
    let g_m = sphere_geom(3, 0.1);
    let g_w = sphere_geom(4, 0.0);
    let sleep_bodies = [
        SapBodyInput {
            filter: world,
            geoms: &g_w,
            always_colliding: false,
        },
        SapBodyInput {
            filter: asleep_a,
            geoms: &g_a,
            always_colliding: false,
        },
        SapBodyInput {
            filter: asleep_b,
            geoms: &g_b,
            always_colliding: false,
        },
        SapBodyInput {
            filter: mocap,
            geoms: &g_m,
            always_colliding: false,
        },
    ];
    let mut sap = SapBroadPhase::new(SapConfig::default());
    let mut bp_out = Vec::new();
    sap.detect_body_pairs(&sleep_bodies, &f_parent_sleep, &mut bp_out)
        .expect("sleep sap");
    assert_eq!(
        bp_out,
        vec![CanonicalPair::new(4, 20), CanonicalPair::new(5, 20)]
    );

    // 3) `<exclude>` + explicit `<pair>` merge & duplicate suppression on composite bodies.
    // Body 1 has geoms 10 (mask 1/1), 11 (mask 1/1), 12 (mask 0/0).
    // Body 2 has geom 20 (mask 1/1).
    // Body 3 (parent = 1) has geom 30 (mask 0/0).
    // Body 4 (excluded with 1) has geom 40 (mask 1/1), 41 (mask 1/1).
    let pose_id = ColliderPose::IDENTITY;
    let mk_geom = |gid: u32, ct: u32, ca: u32| {
        MidPhaseGeom::from_body_and_local(
            gid,
            SapGeomShape::Sphere { radius: 0.5 },
            &pose_id,
            pose_id,
            ct,
            ca,
            0.0,
            0.0,
        )
    };
    let g1 = [mk_geom(10, 1, 1), mk_geom(11, 1, 1), mk_geom(12, 0, 0)];
    let g2 = [mk_geom(20, 1, 1)];
    let g3 = [mk_geom(30, 0, 0)];
    let g4 = [mk_geom(40, 1, 1), mk_geom(41, 1, 1)];
    let bvh1 = BodyBvh::build(&g1).expect("bvh1");
    let bvh2 = BodyBvh::build(&g2).expect("bvh2");
    let bvh3 = BodyBvh::build(&g3).expect("bvh3");
    let bvh4 = BodyBvh::build(&g4).expect("bvh4");

    let comp = [
        SapCompositeBody {
            filter: BodyFilterState::dynamic(1, 1, 1),
            body_pose: pose_id,
            geoms: &g1,
            bvh: &bvh1,
            always_colliding: false,
        },
        SapCompositeBody {
            filter: BodyFilterState::dynamic(2, 1, 1),
            body_pose: pose_id,
            geoms: &g2,
            bvh: &bvh2,
            always_colliding: false,
        },
        SapCompositeBody {
            filter: BodyFilterState {
                parent_weld_id: 1,
                ..BodyFilterState::dynamic(3, 0, 0)
            },
            body_pose: pose_id,
            geoms: &g3,
            bvh: &bvh3,
            always_colliding: false,
        },
        SapCompositeBody {
            filter: BodyFilterState::dynamic(4, 1, 1),
            body_pose: pose_id,
            geoms: &g4,
            bvh: &bvh4,
            always_colliding: false,
        },
    ];

    // Exclude (1, 4) and (2, 4); add explicit pairs:
    // - (10, 20) on (1, 2): must override dynamic (10, 20) with ZERO duplicate, keeping dynamic (11, 20)!
    // - (12, 30) on (1, 3): overrides BOTH parent-child AND 0/0 bitmask!
    // - (10, 40) on (1, 4): overrides `<exclude>` (1, 4) while (11, 40), (10, 41), (11, 41) stay blocked!
    let filter = CollisionFilter::try_new(
        true,
        false,
        &[
            BodyPairExclude::new(4, 1),
            BodyPairExclude::new(1, 4), // duplicate exclude deduplicated
            BodyPairExclude::new(2, 4),
        ],
        &[
            PairOverride::new(4, 1, 40, 10, 102),
            PairOverride::new(1, 2, 10, 20, 100),
            PairOverride::new(3, 1, 30, 12, 101),
        ],
    )
    .expect("valid filter");

    let mut geom_pairs = Vec::new();
    sap.detect_geom_pairs(&comp, &filter, &mut geom_pairs)
        .expect("detect_geom_pairs");
    assert_eq!(
        geom_pairs,
        vec![
            MidPhasePair::geom_geom(10, 20, Some(100)),
            MidPhasePair::geom_geom(10, 40, Some(102)),
            MidPhasePair::geom_geom(11, 20, None),
            MidPhasePair::geom_geom(12, 30, Some(101)),
        ]
    );

    // 4) FilterError refusals.
    assert_eq!(
        CollisionFilter::try_new(true, false, &[], &[PairOverride::new(1, 1, 5, 5, 0)]),
        Err(FilterError::SelfGeomPair { geom_id: 5 })
    );
    assert_eq!(
        CollisionFilter::try_new(
            true,
            false,
            &[],
            &[
                PairOverride::new(1, 2, 5, 6, 0),
                PairOverride::new(2, 1, 6, 5, 1),
            ]
        ),
        Err(FilterError::DuplicateExplicitPair {
            geom_a: 5,
            geom_b: 6
        })
    );
    assert_eq!(
        CollisionFilter::try_new(
            true,
            false,
            &[],
            &[PairOverride::new(1, 2, 5, 6, 9).with_margin(-0.01)]
        ),
        Err(FilterError::InvalidMargin { pair_index: 9 })
    );
}

#[test]
fn dual_bvh_midphase_composite_bodies_and_bypass() {
    // 1) Single-geom bypass (including visual 0/0 geoms on the same body).
    let p_a = ColliderPose::from_translation([0.0, 0.0, 0.0]);
    let p_b = ColliderPose::from_translation([0.7, 0.0, 0.0]);
    let ga = [
        MidPhaseGeom::from_body_and_local(
            1,
            SapGeomShape::Sphere { radius: 0.4 },
            &p_a,
            ColliderPose::IDENTITY,
            1,
            1,
            0.0,
            0.0,
        ),
        MidPhaseGeom::from_body_and_local(
            2,
            SapGeomShape::Box {
                half_extents: [2.0, 2.0, 2.0],
            },
            &p_a,
            ColliderPose::IDENTITY,
            0,
            0, // non-collidable visual geom
            0.0,
            0.0,
        ),
    ];
    let gb = [MidPhaseGeom::from_body_and_local(
        3,
        SapGeomShape::Sphere { radius: 0.4 },
        &p_b,
        ColliderPose::IDENTITY,
        1,
        1,
        0.0,
        0.0,
    )];
    let bvha = BodyBvh::build(&ga).expect("bvha");
    let bvhb = BodyBvh::build(&gb).expect("bvhb");
    assert_eq!(bvha.single_collidable_geom(), Some(0));
    assert_eq!(bvhb.single_collidable_geom(), Some(0));
    let mut mp_ws = MidPhaseWorkspace::new();
    let mut mp_out = Vec::new();
    let stats = collide_body_trees_into(
        BodyTreeRef {
            bvh: &bvha,
            geoms: &ga,
            pose: &p_a,
        },
        BodyTreeRef {
            bvh: &bvhb,
            geoms: &gb,
            pose: &p_b,
        },
        &[],
        usize::MAX,
        &mut mp_ws,
        &mut mp_out,
    )
    .expect("bypass");
    assert!(stats.bypassed_to_single_geom);
    assert_eq!(stats.nodes_visited, 0);
    assert_eq!(mp_out, vec![MidPhasePair::geom_geom(1, 3, None)]);

    // 2) Composite 24-geom body vs 64-geom body (incl. a Plane on body 2) across 40 poses
    //    (including far-from-origin coordinates).
    let mut rng = Rng(0xB74B_7400_0003);
    let mut g1: Vec<MidPhaseGeom> = (0..24u32)
        .map(|i| {
            let pos = [
                rng.range(-3.0, 3.0),
                rng.range(-2.0, 2.0),
                rng.range(-1.5, 1.5),
            ];
            let local = rng.pose(pos);
            let mask = 1u32 << (i % 3);
            MidPhaseGeom::from_body_and_local(
                100 + i,
                rng.bounded_shape(),
                &ColliderPose::IDENTITY,
                local,
                mask,
                if i % 7 == 0 { 0 } else { mask | 1 },
                rng.range(0.0, 0.04),
                rng.range(0.0, 0.02),
            )
        })
        .collect();
    let mut g2: Vec<MidPhaseGeom> = (0..63u32)
        .map(|i| {
            let pos = [
                rng.range(-4.0, 4.0),
                rng.range(-4.0, 4.0),
                rng.range(-2.0, 2.0),
            ];
            let local = rng.pose(pos);
            let mask = 1u32 << (i % 3);
            MidPhaseGeom::from_body_and_local(
                500 + i,
                rng.bounded_shape(),
                &ColliderPose::IDENTITY,
                local,
                mask,
                mask,
                rng.range(0.0, 0.04),
                rng.range(0.0, 0.02),
            )
        })
        .collect();
    // Add an unbounded ground plane to body 2 (at local z = -1.2).
    g2.push(MidPhaseGeom::from_body_and_local(
        999,
        SapGeomShape::Plane,
        &ColliderPose::IDENTITY,
        ColliderPose::from_translation([0.0, 0.0, -1.2]),
        1,
        1,
        0.01,
        0.0,
    ));

    let bvh1 = BodyBvh::build(&g1).expect("bvh1");
    let bvh2 = BodyBvh::build(&g2).expect("bvh2");
    assert_eq!(bvh2.unbounded_leaves().len(), 1);
    assert_eq!(bvh2.collidable_count(), 64);

    let mut total_obb_pruned = 0usize;
    let mut total_nodes = 0usize;
    for trial in 0..40usize {
        let base = if trial % 4 == 0 {
            [1.0e4, -5.0e3, 200.0]
        } else {
            [0.0; 3]
        };
        let pos1 = [
            base[0] + rng.range(-2.0, 2.0),
            base[1] + rng.range(-2.0, 2.0),
            base[2] + rng.range(-1.0, 1.0),
        ];
        let pose1 = rng.pose(pos1);
        let pos2 = [
            base[0] + rng.range(-2.0, 2.0),
            base[1] + rng.range(-2.0, 2.0),
            base[2] + rng.range(-1.0, 1.0),
        ];
        let pose2 = rng.pose(pos2);
        for g in &mut g1 {
            g.sync_world_pose(&pose1);
        }
        for g in &mut g2 {
            g.sync_world_pose(&pose2);
        }

        mp_out.clear();
        let st = collide_body_trees_into(
            BodyTreeRef {
                bvh: &bvh1,
                geoms: &g1,
                pose: &pose1,
            },
            BodyTreeRef {
                bvh: &bvh2,
                geoms: &g2,
                pose: &pose2,
            },
            &[],
            usize::MAX,
            &mut mp_ws,
            &mut mp_out,
        )
        .expect("dual bvh");
        assert!(!st.bypassed_to_single_geom);
        total_obb_pruned += st.obb_pruned;
        total_nodes += st.nodes_visited;

        // 1) Output is strictly sorted & deduplicated and every emitted pair passes leaf filter.
        assert!(
            mp_out.windows(2).all(|w| w[0] < w[1]),
            "trial {trial} unsorted"
        );
        let mut leaf_superset = Vec::new();
        for a in &g1 {
            for b in &g2 {
                if brute_force_geom_overlap(a, b) {
                    leaf_superset.push(MidPhasePair::geom_geom(a.geom_id, b.geom_id, None));
                }
                // 2) Zero false negatives: every true analytic narrowphase contact MUST be emitted!
                if bitmask_allows(a.contype, a.conaffinity, b.contype, b.conaffinity) {
                    let margin = a.margin + a.gap + b.margin + b.gap;
                    if analytic_pair_collides(a.shape, a.world_pose, b.shape, b.world_pose, margin)
                        == Some(true)
                    {
                        let pair = MidPhasePair::geom_geom(a.geom_id, b.geom_id, None);
                        assert!(
                            mp_out.binary_search(&pair).is_ok(),
                            "trial {trial}: dual-BVH FALSE NEGATIVE on analytic contact {pair:?}"
                        );
                    }
                }
            }
        }
        leaf_superset.sort();
        for pair in &mp_out {
            assert!(
                leaf_superset.binary_search(pair).is_ok(),
                "trial {trial}: unexpected pair {pair:?} failed leaf check"
            );
        }
    }
    assert!(total_obb_pruned > 0, "expected OBB pruning during dual-BVH");
    assert!(
        total_nodes < 40 * g1.len() * g2.len(),
        "expected sub-quadratic traversal"
    );

    // 2b) When all leaves are body-aligned boxes (`matches_body_rotation == true`),
    //     dual-BVH matches brute-force 6-axis OBB leaf test with exact set equality.
    let mut aligned1: Vec<MidPhaseGeom> = (0..16u32)
        .map(|i| {
            let local = ColliderPose::from_translation([
                rng.range(-2.0, 2.0),
                rng.range(-2.0, 2.0),
                rng.range(-1.0, 1.0),
            ]);
            MidPhaseGeom::from_body_and_local(
                1000 + i,
                SapGeomShape::Box {
                    half_extents: [0.3, 0.25, 0.2],
                },
                &ColliderPose::IDENTITY,
                local,
                1,
                1,
                0.01,
                0.0,
            )
        })
        .collect();
    let mut aligned2: Vec<MidPhaseGeom> = (0..20u32)
        .map(|i| {
            let local = ColliderPose::from_translation([
                rng.range(-2.0, 2.0),
                rng.range(-2.0, 2.0),
                rng.range(-1.0, 1.0),
            ]);
            MidPhaseGeom::from_body_and_local(
                2000 + i,
                SapGeomShape::Box {
                    half_extents: [0.25, 0.35, 0.2],
                },
                &ColliderPose::IDENTITY,
                local,
                1,
                1,
                0.01,
                0.0,
            )
        })
        .collect();
    let abvh1 = BodyBvh::build(&aligned1).expect("abvh1");
    let abvh2 = BodyBvh::build(&aligned2).expect("abvh2");
    for trial in 0..15usize {
        let pos1 = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), 0.0];
        let p1 = rng.pose(pos1);
        let pos2 = [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), 0.0];
        let p2 = rng.pose(pos2);
        for g in &mut aligned1 {
            g.sync_world_pose(&p1);
        }
        for g in &mut aligned2 {
            g.sync_world_pose(&p2);
        }
        mp_out.clear();
        collide_body_trees_into(
            BodyTreeRef {
                bvh: &abvh1,
                geoms: &aligned1,
                pose: &p1,
            },
            BodyTreeRef {
                bvh: &abvh2,
                geoms: &aligned2,
                pose: &p2,
            },
            &[],
            usize::MAX,
            &mut mp_ws,
            &mut mp_out,
        )
        .expect("aligned dual bvh");
        let mut expected = Vec::new();
        for a in &aligned1 {
            for b in &aligned2 {
                if brute_force_geom_overlap(a, b) {
                    expected.push(MidPhasePair::geom_geom(a.geom_id, b.geom_id, None));
                }
            }
        }
        expected.sort();
        assert_eq!(mp_out, expected, "aligned trial {trial} mismatch");
    }

    // 3) Direct OBB SAT helpers: flush vs separated + world AABB + infinite mask.
    let box_a = GeomLocalBounds {
        center: [0.0; 3],
        half_extents: [0.5, 0.5, 0.5],
    };
    let box_b = GeomLocalBounds {
        center: [0.0; 3],
        half_extents: [0.5, 0.5, 0.5],
    };
    let r_pose =
        ColliderPose::from_axis_angle([100.0, -50.0, 25.0], [1.0, 1.0, 1.0], 0.9).expect("pose");
    let ax_x = [
        r_pose.rotation[0][0],
        r_pose.rotation[1][0],
        r_pose.rotation[2][0],
    ];
    let flush_pose = ColliderPose {
        position: [
            r_pose.position[0] + ax_x[0],
            r_pose.position[1] + ax_x[1],
            r_pose.position[2] + ax_x[2],
        ],
        rotation: r_pose.rotation,
    };
    let sep_pose = ColliderPose {
        position: [
            r_pose.position[0] + ax_x[0] * 1.0001,
            r_pose.position[1] + ax_x[1] * 1.0001,
            r_pose.position[2] + ax_x[2] * 1.0001,
        ],
        rotation: r_pose.rotation,
    };
    let f_flush = ObbRelativeFrame::between(Some(&r_pose), Some(&flush_pose));
    let f_sep = ObbRelativeFrame::between(Some(&r_pose), Some(&sep_pose));
    assert!(collide_obb_frame(&box_a, &box_b, 0.0, &f_flush));
    assert!(!collide_obb_frame(&box_a, &box_b, 0.0, &f_sep));
    assert!(collide_obb_frame(&box_a, &box_b, 0.0002, &f_sep));
    assert!(collide_obb_frame(
        &GeomLocalBounds::INFINITE,
        &box_b,
        0.0,
        &f_sep
    ));

    let waabb_hit = GeomLocalBounds {
        center: [100.4, -50.0, 25.0],
        half_extents: [0.2, 0.2, 0.2],
    };
    let waabb_miss = GeomLocalBounds {
        center: [103.0, -50.0, 25.0],
        half_extents: [0.2, 0.2, 0.2],
    };
    assert!(collide_obb_aabb(&box_a, &r_pose, &waabb_hit, 0.0));
    assert!(!collide_obb_aabb(&box_a, &r_pose, &waabb_miss, 0.0));

    // 4) Canonical `(group, kind, obj1, obj2, sub1, sub2)` sort order.
    let mut mixed = vec![
        MidPhasePair {
            group: 1,
            kind: MidPhasePairKind::GeomGeom,
            obj1: 1,
            obj2: 2,
            sub1: -1,
            sub2: -1,
            explicit_pair_index: None,
        },
        MidPhasePair {
            group: -1,
            kind: MidPhasePairKind::GeomElem,
            obj1: 0,
            obj2: 1,
            sub1: 2,
            sub2: -1,
            explicit_pair_index: None,
        },
        MidPhasePair {
            group: -1,
            kind: MidPhasePairKind::GeomGeom,
            obj1: 2,
            obj2: 5,
            sub1: 1,
            sub2: 0,
            explicit_pair_index: None,
        },
        MidPhasePair {
            group: -1,
            kind: MidPhasePairKind::GeomGeom,
            obj1: 2,
            obj2: 5,
            sub1: 0,
            sub2: 9,
            explicit_pair_index: None,
        },
    ];
    sort_midphase_pairs(&mut mixed);
    assert!(mixed.windows(2).all(|w| w[0].sort_key() < w[1].sort_key()));
}

#[test]
fn g0_randomized_1000_scenes_zero_false_negatives_vs_brute_force() {
    let mut rng = Rng(0x60A7_1000_C4E5);
    let mut ws = SapWorkspace::new();
    let mut sap_pairs = Vec::new();
    let mut saw_radix = false;
    let mut saw_insertion = false;
    let mut saw_rotated_frame = false;
    let mut saw_plane = false;

    for scene_idx in 0..1000usize {
        // Cover N = 2..=512 across all 1,000 scenes (hitting both < 96 insertion
        // fallback and >= 96 4-pass LSD radix sort, plus 512 upper bound).
        let n = match scene_idx {
            999 => 512,
            s if s % 50 == 0 => 128 + (s % 257),
            s if s % 20 == 0 => 96 + (s % 40),
            s => 2 + (s % 31),
        };
        let mode = scene_idx % 5;
        let far_offset = match mode {
            3 => [1.0e4, -5.0e3, 200.0],
            4 => [-1.0e4, 8.5e3, -900.0],
            _ => [0.0; 3],
        };
        let include_plane = scene_idx % 7 == 0;
        let sleep_filter = scene_idx % 4 == 0;
        let filter_parent = scene_idx % 3 != 0;

        let mut filters: Vec<BodyFilterState> = Vec::with_capacity(n);
        let mut geom_storage: Vec<Vec<SapGeomInput>> = Vec::with_capacity(n);
        let mut next_gid = 1u32;

        for i in 0..n {
            let body_id = (i as u32) * 3 + 1;
            let ct = if i % 13 == 0 {
                0
            } else {
                1u32 << (rng.usize_below(3))
            };
            let ca = if i % 13 == 0 {
                0
            } else {
                (rng.next_u64() as u32) & 0b111
            };
            let is_plane_body = include_plane && i == 0;
            let b_filter = if is_plane_body {
                BodyFilterState::static_world(0, 0b111, 0b111)
            } else if i % 11 == 1 {
                BodyFilterState::mocap(body_id, ct, ca)
            } else if i % 9 == 2 {
                BodyFilterState::static_world(body_id, ct, ca)
            } else {
                let sleep_state = if sleep_filter && i % 3 == 0 {
                    SleepState::Asleep
                } else {
                    SleepState::Awake
                };
                let parent_weld_id = if i > 2 && i % 5 == 0 {
                    filters[i - 1].weld_id
                } else {
                    0
                };
                BodyFilterState {
                    body_id,
                    weld_id: if i > 3 && i % 17 == 0 {
                        filters[i - 1].weld_id
                    } else {
                        body_id
                    },
                    parent_weld_id,
                    weld_dof_count: 6,
                    is_mocap: false,
                    sleep_state,
                    contype: ct,
                    conaffinity: ca,
                }
            };
            filters.push(b_filter);

            if is_plane_body {
                saw_plane = true;
                geom_storage.push(vec![SapGeomInput {
                    geom_id: next_gid,
                    shape: SapGeomShape::Plane,
                    pose: rng.pose(far_offset),
                    contype: 0b111,
                    conaffinity: 0b111,
                    margin: 0.0,
                    gap: 0.0,
                }]);
                next_gid += 1;
                continue;
            }

            let pos = match mode {
                // Diagonal corridor
                1 => {
                    let t = (i as f64) * 0.45;
                    [
                        far_offset[0] + t + rng.range(-0.3, 0.3),
                        far_offset[1] + 0.85 * t + rng.range(-0.3, 0.3),
                        far_offset[2] - 0.6 * t + rng.range(-0.2, 0.2),
                    ]
                }
                // Flush zero-margin stack along Z with tiny clusters
                2 => [
                    far_offset[0] + ((i / 8) as f64) * 1.0,
                    far_offset[1],
                    far_offset[2] + ((i % 8) as f64) * 0.5,
                ],
                // General 3D scattered boxes/primitives (local or +/- 10_000 m)
                _ => {
                    let spread = (n as f64).cbrt() * 1.1;
                    [
                        far_offset[0] + rng.range(-spread, spread),
                        far_offset[1] + rng.range(-spread, spread),
                        far_offset[2] + rng.range(-spread, spread),
                    ]
                }
            };

            let shape = if mode == 2 {
                SapGeomShape::Box {
                    half_extents: [0.25, 0.25, 0.25],
                }
            } else {
                rng.bounded_shape()
            };
            let pose = if mode == 2 {
                ColliderPose::from_translation(pos)
            } else {
                rng.pose(pos)
            };
            let margin = if mode == 2 { 0.0 } else { rng.range(0.0, 0.05) };
            geom_storage.push(vec![SapGeomInput {
                geom_id: next_gid,
                shape,
                pose,
                contype: b_filter.contype,
                conaffinity: b_filter.conaffinity,
                margin,
                gap: 0.0,
            }]);
            next_gid += 1;
        }

        let mut excludes = Vec::new();
        if n >= 4 {
            excludes.push(BodyPairExclude::new(filters[1].body_id, filters[2].body_id));
            excludes.push(BodyPairExclude::new(
                filters[n - 1].body_id,
                filters[n - 2].body_id,
            ));
        }
        let filter = CollisionFilter::new(filter_parent, sleep_filter).with_excludes(&excludes);

        let bodies: Vec<_> = filters
            .iter()
            .zip(geom_storage.iter())
            .map(|(&flt, gs)| SapBodyInput {
                filter: flt,
                geoms: gs.as_slice(),
                always_colliding: false,
            })
            .collect();

        let report = SapBroadPhase::detect_body_pairs_into(
            &bodies,
            &filter,
            SapConfig {
                validate_poses: false, // poses come from validated ColliderPose::from_quaternion
                ..SapConfig::default()
            },
            &mut ws,
            &mut sap_pairs,
        )
        .expect("sap scene");

        if report.used_radix_sort {
            saw_radix = true;
        } else if report.sap_body_count >= 2 {
            saw_insertion = true;
        }
        if !report.frame.axis_aligned {
            saw_rotated_frame = true;
        }

        // Verify strictly sorted and deduplicated canonical (hi, lo) output.
        assert!(
            sap_pairs.iter().all(|p| p.hi < p.lo),
            "scene {scene_idx}: non-canonical pair"
        );
        assert!(
            sap_pairs.windows(2).all(|w| w[0] < w[1]),
            "scene {scene_idx}: output not strictly sorted"
        );

        // Exact O(N^2) brute-force check in the same SapFrame + independent world OBB check.
        let mut expected_frame_pairs = Vec::new();
        let aamms: Vec<Option<([f64; 3], [f64; 3])>> = bodies
            .iter()
            .map(|b| make_aamm(b.geoms, &report.frame, false))
            .collect();
        let is_plane: Vec<bool> = bodies
            .iter()
            .map(|b| {
                b.geoms
                    .iter()
                    .any(|g| g.shape.is_plane() && (g.contype != 0 || g.conaffinity != 0))
            })
            .collect();

        for i in 0..n {
            if !bodies[i].filter.is_collidable() {
                continue;
            }
            for j in (i + 1)..n {
                if !bodies[j].filter.is_collidable() {
                    continue;
                }
                if !filter.allows_body_pair(&bodies[i].filter, &bodies[j].filter) {
                    continue;
                }
                let cp = CanonicalPair::new(bodies[i].filter.body_id, bodies[j].filter.body_id);
                if filter.is_excluded(cp) {
                    continue;
                }
                let hit = if is_plane[i] || is_plane[j] {
                    true
                } else if let (Some(ai), Some(aj)) = (aamms[i], aamms[j]) {
                    intervals_overlap_3d(ai, aj)
                } else {
                    false
                };
                if hit {
                    expected_frame_pairs.push(cp);
                }

                // Independent frame-free true narrowphase check: every genuinely colliding
                // analytic primitive pair MUST be present in `sap_pairs` (zero false negatives!).
                if !is_plane[i] && !is_plane[j] && n <= 120 {
                    let g1 = &bodies[i].geoms[0];
                    let g2 = &bodies[j].geoms[0];
                    let m = g1.margin + g1.gap + g2.margin + g2.gap;
                    if analytic_pair_collides(g1.shape, g1.pose, g2.shape, g2.pose, m) == Some(true)
                    {
                        assert!(
                            sap_pairs.binary_search(&cp).is_ok(),
                            "scene {scene_idx} (mode={mode}, n={n}): FALSE NEGATIVE {cp:?}"
                        );
                    }
                }
            }
        }
        expected_frame_pairs.sort_unstable();
        assert_eq!(
            sap_pairs, expected_frame_pairs,
            "scene {scene_idx} (mode={mode}, n={n}) disagreed with brute-force frame AAMM"
        );
    }

    assert!(
        saw_radix,
        "must exercise 4-pass LSD radix sort path (n >= 96)"
    );
    assert!(
        saw_insertion,
        "must exercise insertion fallback path (n < 96)"
    );
    assert!(
        saw_rotated_frame,
        "must exercise covariance-aligned rotated frame"
    );
    assert!(saw_plane, "must exercise Plane always-colliding bypass");
}

#[test]
fn g5_permutation_determinism_and_zero_warm_allocations() {
    let mut rng = Rng(0x6500_DE7E_4A1A);
    let n = 120usize; // >= SAP_RADIX_MIN so radix sort + pair radix sort are active
    let mut body_data: Vec<(BodyFilterState, ColliderPose, Vec<MidPhaseGeom>, BodyBvh)> =
        Vec::with_capacity(n);
    let mut next_gid = 10u32;

    for i in 0..n {
        let bid = (i as u32) * 7 + 5;
        let t = (i as f64) * 0.35;
        let bpos = [
            1000.0 + t + rng.range(-0.5, 0.5),
            -500.0 + 0.9 * t + rng.range(-0.5, 0.5),
            40.0 + rng.range(-0.4, 0.4),
        ];
        let bpose = rng.pose(bpos);
        let gcount = 1 + (i % 3);
        let mut geoms = Vec::with_capacity(gcount);
        for _ in 0..gcount {
            let lpos = [
                rng.range(-0.25, 0.25),
                rng.range(-0.25, 0.25),
                rng.range(-0.25, 0.25),
            ];
            let local = rng.pose(lpos);
            geoms.push(MidPhaseGeom::from_body_and_local(
                next_gid,
                rng.bounded_shape(),
                &bpose,
                local,
                1,
                1,
                0.02,
                0.0,
            ));
            next_gid += 1;
        }
        let bvh = BodyBvh::build(&geoms).expect("bvh");
        body_data.push((BodyFilterState::dynamic(bid, 1, 1), bpose, geoms, bvh));
    }

    let filter = CollisionFilter::try_new(
        true,
        false,
        &[BodyPairExclude::new(
            body_data[0].0.body_id,
            body_data[1].0.body_id,
        )],
        &[PairOverride::new(
            body_data[0].0.body_id,
            body_data[1].0.body_id,
            body_data[0].2[0].geom_id,
            body_data[1].2[0].geom_id,
            0,
        )],
    )
    .expect("filter");

    let mut sap = SapBroadPhase::new(SapConfig::default());
    sap.preallocate(n, 4096, next_gid as usize, 32);
    let mut baseline = Vec::with_capacity(4096);
    let refs: Vec<_> = body_data
        .iter()
        .map(|(flt, pose, geoms, bvh)| SapCompositeBody {
            filter: *flt,
            body_pose: *pose,
            geoms: geoms.as_slice(),
            bvh,
            always_colliding: false,
        })
        .collect();
    let base_report = sap
        .detect_geom_pairs(&refs, &filter, &mut baseline)
        .expect("baseline");
    assert!(base_report.used_radix_sort);
    assert!(!base_report.frame.axis_aligned);
    assert!(!baseline.is_empty());

    // Capture all 20 internal workspace buffer signatures + output buffer signature.
    let warm_snap = sap.workspace().snapshot();
    let out_sig = (baseline.as_ptr() as usize, baseline.capacity());
    let expected = baseline.clone();

    // Run 20 random body-order permutations: verify BIT-IDENTICAL SapFrame,
    // identical output pair list, AND zero workspace/output reallocations!
    let mut perm: Vec<usize> = (0..n).collect();
    for p in 0..20usize {
        rng.shuffle(&mut perm);
        let permuted_refs: Vec<_> = perm
            .iter()
            .map(|&idx| {
                let (flt, pose, geoms, bvh) = &body_data[idx];
                SapCompositeBody {
                    filter: *flt,
                    body_pose: *pose,
                    geoms: geoms.as_slice(),
                    bvh,
                    always_colliding: false,
                }
            })
            .collect();
        let rep = sap
            .detect_geom_pairs(&permuted_refs, &filter, &mut baseline)
            .expect("permuted");
        assert_eq!(rep.sweep_axis, base_report.sweep_axis, "perm {p}");
        assert_eq!(rep.frame, base_report.frame, "perm {p} SapFrame drifted");
        assert_eq!(baseline, expected, "perm {p} pair list drifted");
        assert_eq!(
            sap.workspace().snapshot(),
            warm_snap,
            "perm {p} triggered a warm workspace reallocation!"
        );
        assert_eq!(
            (baseline.as_ptr() as usize, baseline.capacity()),
            out_sig,
            "perm {p} triggered an output Vec reallocation!"
        );
    }

    // Permute geom order inside every composite body and rebuild BVHs: output still identical!
    let mut rev_data = body_data.clone();
    for (_, _, geoms, bvh) in &mut rev_data {
        geoms.reverse();
        *bvh = BodyBvh::build(geoms).expect("rev bvh");
    }
    let rev_refs: Vec<_> = rev_data
        .iter()
        .map(|(flt, pose, geoms, bvh)| SapCompositeBody {
            filter: *flt,
            body_pose: *pose,
            geoms: geoms.as_slice(),
            bvh,
            always_colliding: false,
        })
        .collect();
    let mut rev_out = Vec::new();
    sap.detect_geom_pairs(&rev_refs, &filter, &mut rev_out)
        .expect("rev geoms");
    assert_eq!(rev_out, expected);
}

#[test]
fn budget_safety_and_malformed_input_refusals() {
    // 4 mutually overlapping bodies => 6 dynamic pairs; exclude 2 => 4 surviving pairs.
    let g_template = |gid: u32| {
        [SapGeomInput {
            geom_id: gid,
            shape: SapGeomShape::Sphere { radius: 1.0 },
            pose: ColliderPose::IDENTITY,
            contype: 1,
            conaffinity: 1,
            margin: 0.0,
            gap: 0.0,
        }]
    };
    let gs = [g_template(1), g_template(2), g_template(3), g_template(4)];
    let bodies: Vec<_> = (0..4u32)
        .map(|i| SapBodyInput {
            filter: BodyFilterState::dynamic(i + 1, 1, 1),
            geoms: &gs[i as usize],
            always_colliding: false,
        })
        .collect();
    let filter = CollisionFilter::new(false, false)
        .with_excludes(&[BodyPairExclude::new(1, 2), BodyPairExclude::new(3, 4)]);

    let mut ws = SapWorkspace::new();
    let mut out = Vec::new();

    // Exact cap (4) succeeds.
    SapBroadPhase::detect_body_pairs_into(
        &bodies,
        &filter,
        SapConfig {
            max_pairs: 4,
            ..SapConfig::default()
        },
        &mut ws,
        &mut out,
    )
    .expect("exact budget should succeed");
    assert_eq!(out.len(), 4);

    // Cap minus 1 (3) returns typed BroadPhaseBudgetExceeded and clears `out`.
    let err = SapBroadPhase::detect_body_pairs_into(
        &bodies,
        &filter,
        SapConfig {
            max_pairs: 3,
            ..SapConfig::default()
        },
        &mut ws,
        &mut out,
    )
    .unwrap_err();
    assert_eq!(
        err,
        SapError::BudgetExceeded(BroadPhaseBudgetExceeded {
            max_pairs: 3,
            observed_at_least: 4,
        })
    );
    assert!(
        out.is_empty(),
        "budget error must not leave truncated output"
    );

    // Zero budget succeeds on empty overlap set, refuses on non-empty.
    SapBroadPhase::detect_body_pairs_into(
        &bodies[..1],
        &CollisionFilter::default(),
        SapConfig {
            max_pairs: 0,
            ..SapConfig::default()
        },
        &mut ws,
        &mut out,
    )
    .expect("0 pairs under 0 budget");
    assert!(matches!(
        SapBroadPhase::detect_body_pairs_into(
            &bodies[..2],
            &CollisionFilter::new(false, false),
            SapConfig {
                max_pairs: 0,
                ..SapConfig::default()
            },
            &mut ws,
            &mut out,
        ),
        Err(SapError::BudgetExceeded(BroadPhaseBudgetExceeded {
            max_pairs: 0,
            observed_at_least: 1,
        }))
    ));

    // Duplicate body_id refused.
    let dup = [bodies[0], bodies[0]];
    assert_eq!(
        SapBroadPhase::detect_body_pairs_into(
            &dup,
            &CollisionFilter::default(),
            SapConfig::default(),
            &mut ws,
            &mut out,
        ),
        Err(SapError::DuplicateBodyId { body_id: 1 })
    );

    // Non-finite position, reflection matrix, negative margin refused.
    let bad_pose_g = [SapGeomInput {
        geom_id: 99,
        shape: SapGeomShape::Sphere { radius: 0.5 },
        pose: ColliderPose {
            position: [0.0; 3],
            rotation: [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], // det = -1
        },
        contype: 1,
        conaffinity: 1,
        margin: 0.0,
        gap: 0.0,
    }];
    assert!(matches!(
        SapBroadPhase::detect_body_pairs_into(
            &[SapBodyInput {
                filter: BodyFilterState::dynamic(1, 1, 1),
                geoms: &bad_pose_g,
                always_colliding: false,
            }],
            &CollisionFilter::default(),
            SapConfig::default(),
            &mut ws,
            &mut out,
        ),
        Err(SapError::InvalidInput {
            body_index: 0,
            geom_index: Some(0),
            ..
        })
    ));

    // Unknown explicit `<pair>` body_id refused with cleared `out`.
    let bad_filter =
        CollisionFilter::try_new(false, false, &[], &[PairOverride::new(1, 999, 1, 999, 7)])
            .expect("filter admits");
    assert!(matches!(
        SapBroadPhase::detect_body_pairs_into(
            &bodies,
            &bad_filter,
            SapConfig::default(),
            &mut ws,
            &mut out,
        ),
        Err(SapError::UnknownExplicitTarget { pair_index: 7, .. })
    ));
    assert!(out.is_empty());
}

#[test]
fn dynamic_bvh_reverse_preorder_refit_and_3way_self_collision_match_brute_force() {
    use fs_contact::broad_phase::BvhError;

    // Build a 6x6 triangulated 2D cloth grid (36 vertices, 50 triangles) laid flat in XY.
    let nx = 6usize;
    let ny = 6usize;
    let mut rest_verts = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            rest_verts.push([(ix as f64) * 0.1, (iy as f64) * 0.1, 0.0]);
        }
    }
    let mut tris = Vec::new();
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let v00 = iy * nx + ix;
            let v10 = v00 + 1;
            let v01 = v00 + nx;
            let v11 = v01 + 1;
            tris.push([v00, v10, v11]);
            tris.push([v00, v11, v01]);
        }
    }
    let shares_vertex = |a: u32, b: u32| -> bool {
        let ta = tris[a as usize];
        let tb = tris[b as usize];
        ta.iter().any(|va| tb.contains(va))
    };

    let pad = 0.004;
    let mut bvh = BodyBvh::build_from_fixed_elements(&rest_verts, &tris, pad, 1, 1)
        .expect("build cloth BVH");
    assert_eq!(bvh.collidable_count(), tris.len());

    // Flat sheet: verify 3-way BVH self-collision matches exact O(N^2) brute-force bit-for-bit
    // (only cell-edge-adjacent non-vertex-sharing AABBs overlap on the flat grid).
    let mut self_stack = Vec::with_capacity(64);
    let mut flat_pairs = Vec::new();
    bvh.query_self_overlaps_with_scratch(0.0, shares_vertex, &mut self_stack, &mut flat_pairs)
        .expect("flat self query");
    let flat_bounds: Vec<GeomLocalBounds> = tris
        .iter()
        .map(|t| {
            GeomLocalBounds::from_points(
                &[rest_verts[t[0]], rest_verts[t[1]], rest_verts[t[2]]],
                pad,
            )
            .unwrap()
        })
        .collect();
    let mut flat_brute = Vec::new();
    for i in 0..tris.len() {
        for j in (i + 1)..tris.len() {
            if !shares_vertex(i as u32, j as u32) && flat_bounds[i].overlaps(&flat_bounds[j], 0.0) {
                flat_brute.push((i as u32, j as u32));
            }
        }
    }
    assert_eq!(
        flat_pairs, flat_brute,
        "flat 3-way BVH self-collision must match brute-force O(N^2) identically"
    );

    // Fold the right half (x >= 0.3) 180 degrees back onto the left half (z = 0.005 m)
    // and refit the BVH in place with zero rebuilds!
    let mut folded = rest_verts.clone();
    for p in &mut folded {
        if p[0] > 0.25 {
            p[0] = 0.50 - p[0];
            p[2] = 0.005;
        }
    }
    bvh.refit_from_fixed_elements(&folded, &tris, pad)
        .expect("refit folded cloth BVH");

    // Verify 3-way BVH self-collision matches exact O(N^2) brute-force bit-for-bit
    // and finds strictly more overlaps once folded!
    let mut self_pairs = Vec::new();
    bvh.query_self_overlaps_with_scratch(0.0, shares_vertex, &mut self_stack, &mut self_pairs)
        .expect("folded self query");
    let leaf_bounds: Vec<GeomLocalBounds> = tris
        .iter()
        .map(|t| {
            GeomLocalBounds::from_points(&[folded[t[0]], folded[t[1]], folded[t[2]]], pad).unwrap()
        })
        .collect();
    let mut brute_pairs = Vec::new();
    for i in 0..tris.len() {
        for j in (i + 1)..tris.len() {
            if !shares_vertex(i as u32, j as u32) && leaf_bounds[i].overlaps(&leaf_bounds[j], 0.0) {
                brute_pairs.push((i as u32, j as u32));
            }
        }
    }
    assert!(
        self_pairs.len() > flat_pairs.len(),
        "folding cloth onto itself must increase self-overlap count ({} vs {})",
        self_pairs.len(),
        flat_pairs.len()
    );
    assert_eq!(
        self_pairs, brute_pairs,
        "folded 3-way dynamic BVH self-collision must match brute-force O(N^2) identically"
    );

    // Verify AABB query against refitted BVH also matches brute-force identically!
    let probe = GeomLocalBounds::from_min_max([0.05, 0.15, -0.01], [0.18, 0.35, 0.02]);
    let mut aabb_stack = Vec::with_capacity(64);
    let mut bvh_hits = Vec::new();
    bvh.query_aabb_overlaps_with_scratch(&probe, 0.002, &mut aabb_stack, &mut bvh_hits)
        .expect("aabb query");
    let brute_hits: Vec<u32> = leaf_bounds
        .iter()
        .enumerate()
        .filter(|(_, b)| b.overlaps(&probe, 0.002))
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(bvh_hits, brute_hits);

    // Atomic fail-closed validation: bad NaN vertex leaves BVH untouched!
    let snapshot_nodes = bvh.nodes().to_vec();
    let mut bad_verts = folded.clone();
    bad_verts[7][1] = f64::NAN;
    assert!(matches!(
        bvh.refit_from_fixed_elements(&bad_verts, &tris, pad),
        Err(BvhError::InvalidGeom { .. })
    ));
    assert_eq!(
        bvh.nodes(),
        snapshot_nodes.as_slice(),
        "failed refit must not mutate BVH nodes"
    );
    assert!(matches!(
        bvh.refit_from_fixed_elements(&folded, &tris, -0.001),
        Err(BvhError::InvalidPadding { .. })
    ));
    assert!(matches!(
        bvh.refit_from_bounds(&leaf_bounds[..tris.len() - 1]),
        Err(BvhError::RefitOutOfBounds { .. })
    ));
}
