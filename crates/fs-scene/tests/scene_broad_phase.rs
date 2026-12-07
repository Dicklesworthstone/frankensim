//! Broad-phase BVH verification for `fs-scene::StaticScene` and `IndexedScene`
//! (bead `frankensim-mujoco-robotics-k6d9k.20`).
//!
//! Verifies bitwise equivalence with exhaustive `O(N)` brute-force scans across
//! full-`SO(3)` rotated analytic primitives, legacy yawed boxes, half-spaces,
//! `Plane` geoms, diagonal corridors, far-from-origin offsets, flush contacts,
//! tie-breaking order, AVL height invariants, and zero warm query allocations.

#![forbid(unsafe_code)]

use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_scene::{BodyRole, SceneBody, ScenePenetration, StaticScene};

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

    fn bounded_body(&mut self, pos: [f64; 3]) -> SceneBody {
        match self.usize_below(6) {
            0 => SceneBody::Box {
                center_m: pos,
                half_extents_m: [
                    self.range(0.08, 0.5),
                    self.range(0.08, 0.5),
                    self.range(0.08, 0.5),
                ],
                yaw_rad: self.range(-core::f64::consts::PI, core::f64::consts::PI),
            },
            1 => SceneBody::primitive(
                ColliderShape::Sphere {
                    radius: self.range(0.08, 0.45),
                },
                self.pose(pos),
            ),
            2 => SceneBody::primitive(
                ColliderShape::Capsule {
                    radius: self.range(0.05, 0.25),
                    half_length: self.range(0.08, 0.55),
                },
                self.pose(pos),
            ),
            3 => SceneBody::primitive(
                ColliderShape::Ellipsoid {
                    radii: [
                        self.range(0.08, 0.45),
                        self.range(0.08, 0.45),
                        self.range(0.08, 0.45),
                    ],
                },
                self.pose(pos),
            ),
            4 => SceneBody::primitive(
                ColliderShape::Cylinder {
                    radius: self.range(0.06, 0.35),
                    half_length: self.range(0.08, 0.45),
                },
                self.pose(pos),
            ),
            _ => SceneBody::primitive(
                ColliderShape::Box {
                    half_extents: [
                        self.range(0.08, 0.45),
                        self.range(0.08, 0.45),
                        self.range(0.08, 0.45),
                    ],
                },
                self.pose(pos),
            ),
        }
    }
}

/// Exact unindexed `O(N * M)` reference scan matching original `StaticScene`
/// declaration-order outer loop + collider-order inner loop + strict `>` tie break.
fn brute_force_deepest(
    scene: &StaticScene,
    colliders: &[([f64; 3], f64)],
) -> Option<ScenePenetration> {
    let mut worst: Option<ScenePenetration> = None;
    for (body_index, entry) in scene.entries().iter().enumerate() {
        for (collider_index, (center, radius)) in colliders.iter().enumerate() {
            let depth = entry.body.sphere_overlap_depth(center, *radius);
            if depth <= entry.skin_m {
                continue;
            }
            let excess = depth - entry.skin_m;
            if worst.is_none_or(|c| excess > c.excess_m) {
                worst = Some(ScenePenetration {
                    body_index,
                    depth_m: depth,
                    excess_m: excess,
                    role: entry.role,
                    collider_index,
                });
            }
        }
    }
    worst
}

fn assert_penetration_bitwise_eq(
    actual: Option<ScenePenetration>,
    expected: Option<ScenePenetration>,
    context: &str,
) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(e)) => {
            assert_eq!(a.body_index, e.body_index, "{context}: body_index");
            assert_eq!(
                a.collider_index, e.collider_index,
                "{context}: collider_index"
            );
            assert_eq!(a.role, e.role, "{context}: role");
            assert_eq!(
                a.depth_m.to_bits(),
                e.depth_m.to_bits(),
                "{context}: depth_m {} != {}",
                a.depth_m,
                e.depth_m
            );
            assert_eq!(
                a.excess_m.to_bits(),
                e.excess_m.to_bits(),
                "{context}: excess_m {} != {}",
                a.excess_m,
                e.excess_m
            );
        }
        (a, e) => panic!("{context}: mismatch actual={a:?} vs expected={e:?}"),
    }
}

#[test]
fn indexed_scene_matches_brute_force_bitwise_across_rotated_primitives() {
    let mut rng = Rng(0x5CE4_E001_2026);
    let mut scene = StaticScene::new();

    // Mix all 6 bounded forms, both BodyRoles, varied skin_m (including 0.0),
    // plus a HalfSpace and a tilted Primitive::Plane.
    scene
        .push(SceneBody::ground_plane(-2.5), BodyRole::Support, 0.02)
        .expect("ground");
    for i in 0..180usize {
        let pos = [
            rng.range(-8.0, 8.0),
            rng.range(-8.0, 8.0),
            rng.range(-2.0, 4.0),
        ];
        let body = rng.bounded_body(pos);
        let role = if i % 4 == 0 {
            BodyRole::Support
        } else {
            BodyRole::KeepOut
        };
        let skin = if i % 5 == 0 {
            0.0
        } else {
            rng.range(0.0, 0.08)
        };
        scene.push(body, role, skin).expect("admits");
    }
    let tilted_plane = SceneBody::primitive(
        ColliderShape::Plane,
        ColliderPose::from_axis_angle([0.0, 0.0, -3.5], [1.0, 0.4, 0.0], 0.25).expect("pose"),
    );
    scene
        .push(tilted_plane, BodyRole::KeepOut, 0.01)
        .expect("plane");
    scene
        .bvh()
        .verify_invariants()
        .expect("incremental invariants");

    let queries: Vec<Vec<([f64; 3], f64)>> = (0..120)
        .map(|_| {
            let m = 1 + rng.usize_below(6);
            (0..m)
                .map(|_| {
                    (
                        [
                            rng.range(-9.0, 9.0),
                            rng.range(-9.0, 9.0),
                            rng.range(-3.0, 4.5),
                        ],
                        rng.range(0.01, 0.55),
                    )
                })
                .collect()
        })
        .collect();

    let mut hits = 0usize;
    for (qi, cols) in queries.iter().enumerate() {
        let expected = brute_force_deepest(&scene, cols);
        if expected.is_some() {
            hits += 1;
        }
        let inc = scene.deepest_sphere_penetration(cols);
        assert_penetration_bitwise_eq(inc, expected, &format!("incremental q={qi}"));
    }
    assert!(
        hits > 20,
        "expected plenty of overlapping queries, got {hits}"
    );

    // Rebuild covariance-aligned SAH index + build IndexedScene snapshot.
    let before_rebuild = scene.clone();
    scene.rebuild_index();
    assert_eq!(
        scene, before_rebuild,
        "PartialEq ignores index rebuild state"
    );
    scene.bvh().verify_invariants().expect("rebuilt invariants");
    let indexed = scene.prepare_indexed();
    assert_eq!(indexed.len(), scene.len());

    for (qi, cols) in queries.iter().enumerate() {
        let expected = brute_force_deepest(&scene, cols);
        assert_penetration_bitwise_eq(
            scene.deepest_sphere_penetration(cols),
            expected,
            &format!("rebuilt q={qi}"),
        );
        assert_penetration_bitwise_eq(
            indexed.deepest_sphere_penetration(cols),
            expected,
            &format!("indexed q={qi}"),
        );
    }
}

#[test]
fn diagonal_corridor_covariance_alignment_and_pruning() {
    let mut scene = StaticScene::new();
    let yaw = core::f64::consts::FRAC_PI_4;
    let raw_dir = [1.0_f64, 1.0, 0.25];
    let len = (raw_dir[0] * raw_dir[0] + raw_dir[1] * raw_dir[1] + raw_dir[2] * raw_dir[2]).sqrt();
    let dir = [raw_dir[0] / len, raw_dir[1] / len, raw_dir[2] / len];

    // 250 long thin wall segments lining a 45-degree diagonal corridor.
    for i in 0..250usize {
        let t = (i as f64) * 1.2;
        let side = if i % 2 == 0 { 1.5 } else { -1.5 };
        let center = [
            t * dir[0] - side * core::f64::consts::FRAC_1_SQRT_2,
            t * dir[1] + side * core::f64::consts::FRAC_1_SQRT_2,
            t * dir[2],
        ];
        scene
            .push(
                SceneBody::Box {
                    center_m: center,
                    half_extents_m: [0.55, 0.08, 1.0],
                    yaw_rad: yaw,
                },
                BodyRole::KeepOut,
                0.0,
            )
            .expect("wall");
    }
    scene.rebuild_index();
    scene
        .bvh()
        .verify_invariants()
        .expect("corridor invariants");
    assert!(
        !scene.bvh().frame().axis_aligned,
        "diagonal corridor should produce covariance-aligned frame"
    );
    let e0 = scene.bvh().frame().rows[0];
    let align = (e0[0] * dir[0] + e0[1] * dir[1] + e0[2] * dir[2]).abs();
    assert!(
        align > 0.999,
        "expected e0 aligned with corridor, got {align}"
    );

    // Query spheres walking down the center and grazing walls.
    let mut cand = Vec::new();
    let mut max_candidates = 0usize;
    for step in 0..80usize {
        let t = (step as f64) * 3.7;
        let offset = ((step % 5) as f64 - 2.0) * 0.72;
        let p = [
            t * dir[0] - offset * core::f64::consts::FRAC_1_SQRT_2,
            t * dir[1] + offset * core::f64::consts::FRAC_1_SQRT_2,
            t * dir[2],
        ];
        scene.query_sphere_candidates(p, 0.25, &mut cand);
        max_candidates = max_candidates.max(cand.len());
        let expected = brute_force_deepest(&scene, &[(p, 0.25)]);
        assert_penetration_bitwise_eq(
            scene.deepest_sphere_penetration(&[(p, 0.25)]),
            expected,
            &format!("corridor step {step}"),
        );
    }
    assert!(
        max_candidates < 15,
        "expected tight BVH culling in diagonal corridor, got max {max_candidates} / 250"
    );
}

#[test]
fn far_from_origin_offset_and_flush_zero_margin_contacts() {
    let mut rng = Rng(0xFA40_F403_9999);
    for origin in [[1.0e4, -5.0e3, 200.0], [-1.0e4, 1.0e4, -500.0]] {
        let mut scene = StaticScene::new();
        for i in 0..64usize {
            let pos = [
                origin[0] + (i as f64) * 1.0,
                origin[1] + ((i % 4) as f64) * 1.0,
                origin[2],
            ];
            // Unit cubes touching flush at `x = origin[0] + i + 0.5`.
            scene
                .push(
                    SceneBody::Box {
                        center_m: pos,
                        half_extents_m: [0.5, 0.5, 0.5],
                        yaw_rad: 0.0,
                    },
                    BodyRole::KeepOut,
                    0.0,
                )
                .expect("cube");
        }
        // Add rotated primitive boxes far from origin.
        for i in 0..32usize {
            let pos = [
                origin[0] + (i as f64) * 1.5,
                origin[1] + 5.0 + (i as f64) * 0.9,
                origin[2] + rng.range(-0.5, 0.5),
            ];
            scene
                .push(rng.bounded_body(pos), BodyRole::KeepOut, 0.0)
                .expect("prim");
        }

        // Barely breaching sphere right at a flush face (1e-10 m penetration!).
        // Note: cube `i` sits at `(origin[0] + i, origin[1] + (i % 4), origin[2])`:
        //   i = 10 -> y = origin[1] + 2.0
        //   i = 12 -> y = origin[1] + 0.0
        //   i = 25 -> y = origin[1] + 1.0
        let eps_pen = 1.0e-10;
        let test_cols = [
            (
                [
                    origin[0] + 10.0,
                    origin[1] + 2.0,
                    origin[2] + 0.5 + 0.25 - eps_pen,
                ],
                0.25,
            ),
            ([origin[0] + 10.5, origin[1] + 2.0, origin[2] + 0.75], 0.25), // exact flush touching cube 10
            (
                [origin[0] + 25.0, origin[1] + 1.0, origin[2] + 0.75 - 1e-11],
                0.25,
            ),
            (
                [origin[0] + 12.0, origin[1], origin[2] + 0.75 - eps_pen],
                0.25,
            ),
        ];

        for &(c, r) in &test_cols {
            let expected = brute_force_deepest(&scene, &[(c, r)]);
            assert_penetration_bitwise_eq(
                scene.deepest_sphere_penetration(&[(c, r)]),
                expected,
                "far incremental",
            );
        }
        // Flush contact MUST appear in `query_sphere_candidates`.
        let mut cands = Vec::new();
        scene.query_sphere_candidates(test_cols[1].0, test_cols[1].1, &mut cands);
        assert!(cands.contains(&10), "flush cube 10 pruned at {origin:?}");

        scene.rebuild_index();
        scene.bvh().verify_invariants().expect("far rebuilt");
        for &(c, r) in &test_cols {
            let expected = brute_force_deepest(&scene, &[(c, r)]);
            assert_penetration_bitwise_eq(
                scene.deepest_sphere_penetration(&[(c, r)]),
                expected,
                "far rebuilt",
            );
        }
        scene.query_sphere_candidates(test_cols[1].0, test_cols[1].1, &mut cands);
        assert!(cands.contains(&10), "flush cube 10 pruned after rebuild");
    }
}

#[test]
fn unbounded_planes_and_halfspaces_never_pruned_or_bloat_tree() {
    let mut scene = StaticScene::new();
    let idx_ground = scene
        .push(SceneBody::ground_plane(0.0), BodyRole::Support, 0.01)
        .expect("ground");
    for i in 0..200usize {
        scene
            .push(
                SceneBody::Box {
                    center_m: [i as f64 * 2.0, 0.0, 2.0],
                    half_extents_m: [0.25, 0.25, 0.25],
                    yaw_rad: 0.0,
                },
                BodyRole::KeepOut,
                0.0,
            )
            .expect("box");
    }
    let idx_plane = scene
        .push(
            SceneBody::primitive(
                ColliderShape::Plane,
                ColliderPose::from_translation([0.0, 0.0, -1.0]),
            ),
            BodyRole::KeepOut,
            0.0,
        )
        .expect("plane");

    assert_eq!(scene.bvh().unbounded(), &[idx_ground, idx_plane]);
    assert_eq!(scene.bvh().leaf_count(), 200);

    // Query far away from all 200 boxes, right into the ground plane.
    let mut cands = Vec::new();
    scene.query_sphere_candidates([-900.0, 800.0, 0.05], 0.2, &mut cands);
    assert_eq!(cands, vec![idx_ground, idx_plane]);
    let hit = scene
        .deepest_sphere_penetration(&[([-900.0, 800.0, 0.05], 0.2)])
        .expect("hits ground plane");
    assert_eq!(hit.body_index, idx_ground);
    assert!((hit.depth_m - 0.15).abs() < 1e-12);

    scene.rebuild_index();
    assert_eq!(scene.bvh().unbounded(), &[idx_ground, idx_plane]);
    assert_eq!(scene.bvh().leaf_count(), 200);
    scene.query_sphere_candidates([-900.0, 800.0, 0.05], 0.2, &mut cands);
    assert_eq!(cands, vec![idx_ground, idx_plane]);
}

#[test]
fn exact_tie_breaking_preserves_declaration_and_collider_order() {
    let mut scene = StaticScene::new();
    // Place 40 identical overlapping boxes at varied indices, plus decoys elsewhere.
    for i in 0..40usize {
        let pos = if i % 5 == 2 {
            [0.0, 0.0, 0.0] // identical cubes at indices 2, 7, 12, 17, 22, 27, 32, 37
        } else {
            [100.0 + i as f64 * 3.0, 0.0, 0.0]
        };
        scene
            .push(
                SceneBody::Box {
                    center_m: pos,
                    half_extents_m: [0.5, 0.5, 0.5],
                    yaw_rad: 0.0,
                },
                BodyRole::KeepOut,
                0.0,
            )
            .expect("box");
    }
    // Use exact dyadic binary fractions (`0.625 = 5/8`, `0.25 = 1/4`, `0.5 = 1/2`)
    // so `190.625 - 190.0 == 0.625` has zero floating-point drift relative to `0.625 - 0.0`,
    // yielding bitwise-equal `depth_m == 0.125` on body 30 and body 2.
    let colliders = [
        ([100.0 + 30.0 * 3.0 + 0.625, 0.0, 0.0], 0.25), // hits body 30, depth 0.125 exact
        ([0.625, 0.0, 0.0], 0.25), // hits body 2 (smaller body_index!), depth 0.125 exact
        ([-0.625, 0.0, 0.0], 0.25), // hits body 2, depth 0.125 exact (larger collider_index)
    ];
    let expected = brute_force_deepest(&scene, &colliders);
    assert_eq!(expected.expect("hit").body_index, 2);
    assert_eq!(expected.expect("hit").collider_index, 1);

    assert_penetration_bitwise_eq(
        scene.deepest_sphere_penetration(&colliders),
        expected,
        "tie break incremental",
    );
    scene.rebuild_index();
    assert_penetration_bitwise_eq(
        scene.deepest_sphere_penetration(&colliders),
        expected,
        "tie break rebuilt",
    );
    assert_penetration_bitwise_eq(
        scene
            .prepare_indexed()
            .deepest_sphere_penetration(&colliders),
        expected,
        "tie break indexed",
    );
}

#[test]
fn avl_invariants_under_sorted_and_random_insertions_plus_post_rebuild_push() {
    let mut scene = StaticScene::new();
    // Sorted sequential diagonal insertion (worst case for unbalanced trees!).
    for i in 0..512usize {
        let t = i as f64 * 0.5;
        scene
            .push(
                SceneBody::Box {
                    center_m: [t, t, 0.5 * t],
                    half_extents_m: [0.2, 0.2, 0.2],
                    yaw_rad: 0.0,
                },
                BodyRole::KeepOut,
                (i % 7) as f64 * 0.005,
            )
            .expect("box");
    }
    scene
        .bvh()
        .verify_invariants()
        .expect("sorted 512 AVL invariants");
    // AVL bound: height <= 1.44 * log2(512 + 2) ~ 13.
    assert!(
        scene.bvh().height() <= 14,
        "AVL height {} exceeded logarithmic bound",
        scene.bvh().height()
    );

    scene.rebuild_index();
    scene
        .bvh()
        .verify_invariants()
        .expect("rebuilt SAH invariants");

    // Push 64 more bodies AFTER covariance-aligned rebuild.
    let mut rng = Rng(0xA71B_7456);
    for _ in 0..64 {
        let p = [
            rng.range(-50.0, 300.0),
            rng.range(-50.0, 300.0),
            rng.range(-25.0, 150.0),
        ];
        scene
            .push(rng.bounded_body(p), BodyRole::KeepOut, 0.0)
            .expect("extra body");
    }
    scene
        .bvh()
        .verify_invariants()
        .expect("post-rebuild push invariants");
    assert_eq!(scene.bvh().leaf_count(), 576);

    for step in 0..40 {
        let p = [step as f64 * 6.4, step as f64 * 6.4, step as f64 * 3.2];
        assert_penetration_bitwise_eq(
            scene.deepest_sphere_penetration(&[(p, 0.35)]),
            brute_force_deepest(&scene, &[(p, 0.35)]),
            &format!("post-rebuild step {step}"),
        );
    }
}

#[test]
fn query_aabb_and_all_penetrations_match_brute_force_with_zero_warm_allocs() {
    let mut rng = Rng(0xAABB_C4ED_1111);
    let mut scene = StaticScene::new();
    scene
        .push(SceneBody::ground_plane(-1.0), BodyRole::Support, 0.0)
        .expect("ground");
    for _ in 0..100 {
        let p = [
            rng.range(-6.0, 6.0),
            rng.range(-6.0, 6.0),
            rng.range(-0.5, 3.0),
        ];
        scene
            .push(rng.bounded_body(p), BodyRole::KeepOut, rng.range(0.0, 0.03))
            .expect("body");
    }
    scene.rebuild_index();

    let mut all_out = Vec::with_capacity(256);
    let all_sig = (all_out.as_ptr() as usize, all_out.capacity());
    let mut aabb_out = Vec::with_capacity(256);
    let aabb_sig = (aabb_out.as_ptr() as usize, aabb_out.capacity());
    let mut sph_out = Vec::with_capacity(256);
    let sph_sig = (sph_out.as_ptr() as usize, sph_out.capacity());

    for _ in 0..50 {
        let cols = [
            (
                [
                    rng.range(-5.0, 5.0),
                    rng.range(-5.0, 5.0),
                    rng.range(-1.2, 2.5),
                ],
                0.35,
            ),
            (
                [
                    rng.range(-5.0, 5.0),
                    rng.range(-5.0, 5.0),
                    rng.range(-1.2, 2.5),
                ],
                0.25,
            ),
        ];
        scene.all_sphere_penetrations_into(&cols, &mut all_out);
        let mut expected = Vec::new();
        for (bi, entry) in scene.entries().iter().enumerate() {
            for (ci, (c, r)) in cols.iter().enumerate() {
                let d = entry.body.sphere_overlap_depth(c, *r);
                if d > entry.skin_m {
                    expected.push(ScenePenetration {
                        body_index: bi,
                        depth_m: d,
                        excess_m: d - entry.skin_m,
                        role: entry.role,
                        collider_index: ci,
                    });
                }
            }
        }
        assert_eq!(all_out, expected);

        let c = cols[0].0;
        let r = cols[0].1;
        scene.query_sphere_candidates(c, r, &mut sph_out);
        scene.query_aabb_candidates(
            [c[0] - r, c[1] - r, c[2] - r],
            [c[0] + r, c[1] + r, c[2] + r],
            &mut aabb_out,
        );
        assert!(sph_out.windows(2).all(|w| w[0] < w[1]));
        assert!(aabb_out.windows(2).all(|w| w[0] < w[1]));
        for (bi, entry) in scene.entries().iter().enumerate() {
            if entry.body.sphere_overlap_depth(&c, r) > 0.0 {
                assert!(
                    sph_out.binary_search(&bi).is_ok(),
                    "sphere missed body {bi}"
                );
                assert!(aabb_out.binary_search(&bi).is_ok(), "aabb missed body {bi}");
            }
        }

        // Output capacities & pointers remain completely stable (zero warm reallocations).
        assert_eq!((all_out.as_ptr() as usize, all_out.capacity()), all_sig);
        assert_eq!((aabb_out.as_ptr() as usize, aabb_out.capacity()), aabb_sig);
        assert_eq!((sph_out.as_ptr() as usize, sph_out.capacity()), sph_sig);
    }

    // Inverted AABB yields empty set.
    scene.query_aabb_candidates([1.0, 0.0, 0.0], [0.0, 1.0, 1.0], &mut aabb_out);
    assert!(aabb_out.is_empty());

    // Non-finite query fails closed without panic.
    let nan_res = scene.deepest_sphere_penetration(&[([f64::NAN, 0.0, 0.0], 0.2)]);
    assert_penetration_bitwise_eq(
        nan_res,
        brute_force_deepest(&scene, &[([f64::NAN, 0.0, 0.0], 0.2)]),
        "nan fail-closed",
    );
}
