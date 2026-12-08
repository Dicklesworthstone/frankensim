//! G0/G1/G2/G3/G5 tests for `ConvexHull`/`HullEdgeBlocks4`, shrunk-core
//! Montanari GJK, zero-allocation scratch EPA (including degeneracy recovery
//! and packed 3×10-bit indices), and MultiCCD `hull4` patch clipping.
#![forbid(unsafe_code)]

use fs_evidence::NumericalKind;
use fs_query::gjk_epa::{
    CcdConfig, CcdWarmStart, ConvexGeom, EpaStatus, GjkEpaError, GjkEpaScratch, MAX_EPA_ITERATIONS,
    PosedConvex, SimplexWitness, ccd_query, epa_from_simplex, gjk_distance, pack_face_verts,
    unpack_face_verts,
};
use fs_query::hull::{ConvexHull, HILLCLIMB_MIN_VERTICES, HullEdgeBlocks4, HullError};
use fs_query::multiccd::{
    PatchKind, PatchWitness, hull4, multi_contact_patch, plane_convex_contacts,
};
use fs_query::primitives::{
    BOX_BOX_MAX_CONTACTS, ColliderPose, ColliderShape, ContactPoint, ContactQuery, box_box,
    capsule_box, sphere_box, sphere_cylinder,
};

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64;
        (bits + 0.5) / ((1u64 << 53) as f64)
    }

    fn unit_vec3(&mut self) -> [f64; 3] {
        loop {
            let z = 2.0 * self.uniform_open01() - 1.0;
            let phi = 2.0 * core::f64::consts::PI * self.uniform_open01();
            let r = (1.0 - z * z).max(0.0).sqrt();
            let v = [r * phi.cos(), r * phi.sin(), z];
            let l = norm3(v);
            if l > 0.5 {
                return [v[0] / l, v[1] / l, v[2] / l];
            }
        }
    }
}

fn fibonacci_ellipsoid_points(count: usize, radii: [f64; 3]) -> Vec<[f64; 3]> {
    let golden = 2.399_963_229_728_653_3_f64;
    (0..count)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / (count as f64);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let phi = (i as f64) * golden;
            [
                radii[0] * r * phi.cos(),
                radii[1] * y,
                radii[2] * r * phi.sin(),
            ]
        })
        .collect()
}

fn octagonal_foot_hull(rx: f64, ry: f64, half_h: f64) -> ConvexHull {
    let mut pts = Vec::with_capacity(16);
    for z in [-half_h, half_h] {
        for i in 0..8 {
            let theta = 2.0 * core::f64::consts::PI * (i as f64) / 8.0;
            pts.push([rx * theta.cos(), ry * theta.sin(), z]);
        }
    }
    ConvexHull::from_points(&pts).expect("octagonal foot hull")
}

#[test]
fn g0_hull_hillclimb_exact_parity_10_50_500_vertices() {
    // Small hull (< 10 vertices): subdivided 27-point cube collapses to 8 vertices,
    // 12 triangles, 6 merged quad faces, and uses exhaustive scan (`edge_blocks == None`).
    let mut cube_pts = Vec::with_capacity(27);
    for sx in [-1.0, 0.0, 1.0] {
        for sy in [-1.0, 0.0, 1.0] {
            for sz in [-1.0, 0.0, 1.0] {
                cube_pts.push([sx * 0.5, sy * 0.7, sz * 0.3]);
            }
        }
    }
    let cube_hull = ConvexHull::from_points(&cube_pts).expect("cube hull");
    assert_eq!(cube_hull.vertices().len(), 8);
    assert_eq!(cube_hull.triangles().len(), 12);
    assert_eq!(cube_hull.polygons().len(), 6);
    assert!(cube_hull.edge_blocks().is_none());
    for v in 0..8 {
        assert_eq!(cube_hull.vertex_polygons(v).len(), 3);
    }

    // 10-, 50-, and 500-vertex polytopes: verify 4-wide SoA owner-vertex tail padding,
    // 27 cube extrema, polymap completeness, and exact argmax parity over 10,000 random unit dirs.
    let mut rng = SplitMix64(0x19_00_C0DE);
    let dirs: Vec<[f64; 3]> = (0..10_000).map(|_| rng.unit_vec3()).collect();

    for target_v in [10usize, 50, 500] {
        let pts = fibonacci_ellipsoid_points(target_v, [1.3, 0.85, 1.1]);
        let hull = ConvexHull::from_points(&pts).expect("ellipsoid hull");
        assert!(hull.vertices().len() >= HILLCLIMB_MIN_VERTICES);
        assert_eq!(hull.vertices().len(), target_v);
        let blocks = hull
            .edge_blocks()
            .expect("HullEdgeBlocks4 present for V >= 10");
        assert_eq!(blocks.extrema.len(), 27);
        assert_eq!(blocks.hull_blk.len(), target_v);
        assert_eq!(blocks.to_f32_edge_blocks().len(), blocks.edge_vert.len());

        // Check owner-vertex tail padding invariant explicitly.
        let mut saw_padded_tail = false;
        for u in 0..target_v {
            let deg = hull.vertex_neighbors(u).len();
            let [b0, b1] = blocks.hull_blk[u];
            assert_eq!((b1 - b0) as usize, deg.div_ceil(4));
            let rem = deg % 4;
            if rem != 0 {
                saw_padded_tail = true;
                let last = (b1 - 1) as usize;
                let owner = hull.vertices()[u];
                for lane in rem..4 {
                    assert_eq!(blocks.edge_id[last][lane], u as u32);
                    assert_eq!(blocks.edge_vert[last][lane], owner[0]);
                    assert_eq!(blocks.edge_vert[last][4 + lane], owner[1]);
                    assert_eq!(blocks.edge_vert[last][8 + lane], owner[2]);
                }
            }
            // Verify polymap is non-empty and sorted ascending.
            let polys = hull.vertex_polygons(u);
            assert!(!polys.is_empty());
            assert!(polys.windows(2).all(|w| w[0] < w[1]));
        }
        assert!(
            saw_padded_tail,
            "expected at least one vertex with deg % 4 != 0"
        );

        // Verify all 27 cube directions directly.
        let mut slot = 0usize;
        for cx in [-1.0, 0.0, 1.0] {
            for cy in [-1.0, 0.0, 1.0] {
                for cz in [-1.0, 0.0, 1.0] {
                    let d = [cx, cy, cz];
                    let ext_v = hull.vertices()[blocks.extrema[slot] as usize];
                    let (_, bf_v) = hull.brute_force_support(d);
                    assert_eq!(dot3(d, ext_v), dot3(d, bf_v));
                    slot += 1;
                }
            }
        }
        assert_eq!(
            HullEdgeBlocks4::quantize_direction([1.0, -1.0, 0.0]),
            2 * 9 + 1
        );

        // Exact argmax dot-product equality over 10,000 random unit directions (cold + warm).
        let mut warm: Option<u32> = None;
        for (i, &d) in dirs.iter().enumerate() {
            let seed = if i % 2 == 0 { None } else { warm };
            let (hi_idx, hi_pt) = hull.hillclimb_support(d, seed);
            warm = Some(hi_idx);
            let (_, bf_pt) = hull.brute_force_support(d);
            let diff = (dot3(d, hi_pt) - dot3(d, bf_pt)).abs();
            assert_eq!(
                diff, 0.0,
                "V={target_v} dir #{i}: hillclimb dot mismatch {diff:e}"
            );
        }
    }
}

#[test]
fn g0_g1_analytic_parity_box_sphere_capsule_cylinder() {
    let cfg = CcdConfig {
        max_iterations: 256,
        tolerance: 1.0e-12,
        dist_cutoff: f64::INFINITY,
        run_epa: true,
    };
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let mut contacts = [ContactPoint::ZERO; BOX_BOX_MAX_CONTACTS];
    let wide_query = ContactQuery::new(10.0);

    // 1. Sphere-Box: separated, grazing, shallow (shrunk-core skips EPA!), deep interior (EPA).
    let box_pose =
        ColliderPose::from_axis_angle([0.2, -0.1, 0.3], [0.3, 0.7, -0.5], 0.45).expect("pose");
    let box_he = [1.0, 0.8, 0.6];
    let box_obj = PosedConvex::new(
        ConvexGeom::Box {
            half_extents: box_he,
        },
        box_pose,
    );
    let r_sph = 0.35;

    for (label, local_pos, expect_shrunk) in [
        ("separated_face", [1.6, 0.1, -0.2], true),
        ("separated_corner", [1.3, 1.1, 0.9], true),
        ("grazing_face", [1.0 + r_sph, 0.0, 0.0], true),
        ("shallow_face", [1.0 + 0.12, -0.2, 0.15], true),
        ("shallow_edge", [1.0 + 0.1, 0.8 + 0.1, 0.0], true),
        ("deep_interior", [0.78, 0.05, -0.05], false),
    ] {
        let sph_pose = ColliderPose::from_translation(box_pose.transform_point(local_pos));
        let sph_obj = PosedConvex::new(ConvexGeom::Sphere { radius: r_sph }, sph_pose);
        let n = sphere_box(
            &mut contacts,
            &wide_query,
            &sph_pose,
            r_sph,
            &box_pose,
            box_he,
        )
        .expect("analytic sphere_box");
        assert_eq!(n, 1, "{label}");
        let res = ccd_query(&sph_obj, &box_obj, &cfg, &mut scratch, None).expect("ccd");
        assert!(
            (res.distance - contacts[0].distance).abs() <= 1.0e-12,
            "{label}: dist got={} expect={} err={:e}",
            res.distance,
            contacts[0].distance,
            (res.distance - contacts[0].distance).abs()
        );
        assert!(
            norm3(sub3(res.normal, contacts[0].normal)) <= 1.0e-11,
            "{label}: normal got={:?} expect={:?}",
            res.normal,
            contacts[0].normal
        );
        if expect_shrunk {
            assert!(res.used_shrunk_core, "{label}: should use shrunk core");
            assert_eq!(res.epa_iterations, 0, "{label}: should skip EPA");
        } else {
            assert_eq!(res.epa_status, EpaStatus::Success, "{label}: EPA success");
            assert!(res.epa_iterations > 0, "{label}: deep should run EPA");
        }
    }

    // 2. Capsule-Box: separated, shallow (shrunk-core skips EPA!), and deep interior (EPA).
    let r_cap = 0.2;
    let hl_cap = 0.3;
    for (label, cap_local, axis, angle, expect_shrunk) in [
        ("cap_sep", [1.55, 0.1, 0.0], [0.0, 1.0, 0.0], 0.3, true),
        (
            "cap_shallow",
            [1.12, -0.1, 0.05],
            [1.0, 1.0, 0.0],
            0.2,
            true,
        ),
        ("cap_deep", [0.76, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, false),
    ] {
        let rel = ColliderPose::from_axis_angle(cap_local, axis, angle).expect("rel");
        let cap_pose = box_pose.compose(&rel);
        let cap_obj = PosedConvex::new(
            ConvexGeom::Capsule {
                radius: r_cap,
                half_length: hl_cap,
            },
            cap_pose,
        );
        let n = capsule_box(
            &mut contacts,
            &wide_query,
            &cap_pose,
            r_cap,
            hl_cap,
            &box_pose,
            box_he,
        )
        .expect("analytic capsule_box");
        assert!(n >= 1, "{label}");
        let analytic_min = contacts[..n]
            .iter()
            .map(|c| c.distance)
            .fold(f64::INFINITY, f64::min);
        let res = ccd_query(&cap_obj, &box_obj, &cfg, &mut scratch, None).expect("ccd");
        assert!(
            (res.distance - analytic_min).abs() <= 1.0e-12,
            "{label}: dist got={} expect={analytic_min} err={:e}",
            res.distance,
            (res.distance - analytic_min).abs()
        );
        if expect_shrunk {
            assert!(res.used_shrunk_core, "{label}");
            assert_eq!(res.epa_iterations, 0, "{label}");
        } else {
            assert_eq!(res.epa_status, EpaStatus::Success, "{label}");
        }
    }

    // 3. Sphere-Cylinder: separated rim, shallow barrel (shrunk core), deep cap, deep curved barrel.
    let cyl_pose =
        ColliderPose::from_axis_angle([-0.3, 0.4, 0.1], [1.0, -0.4, 0.2], 0.6).expect("cyl");
    let cyl_r = 1.0;
    let cyl_hl = 1.0;
    let cyl_obj = PosedConvex::new(
        ConvexGeom::Cylinder {
            radius: cyl_r,
            half_length: cyl_hl,
        },
        cyl_pose,
    );
    for (label, local_pos, expect_shrunk) in [
        ("cyl_sep_rim", [1.3, 0.0, 1.4], true),
        ("cyl_shallow_barrel", [1.15, 0.0, 0.2], true),
        ("cyl_deep_cap", [0.1, -0.1, 0.8], false),
        ("cyl_deep_barrel", [0.6, 0.2, 0.0], false),
    ] {
        let sp = ColliderPose::from_translation(cyl_pose.transform_point(local_pos));
        let so = PosedConvex::new(ConvexGeom::Sphere { radius: 0.5 }, sp);
        let n = sphere_cylinder(
            &mut contacts,
            &wide_query,
            &sp,
            0.5,
            &cyl_pose,
            cyl_r,
            cyl_hl,
        )
        .expect("analytic sphere_cylinder");
        assert_eq!(n, 1, "{label}");
        let res = ccd_query(&so, &cyl_obj, &cfg, &mut scratch, None).expect("ccd");
        assert!(
            (res.distance - contacts[0].distance).abs() <= 1.0e-12,
            "{label}: got={} expect={} err={:e}",
            res.distance,
            contacts[0].distance,
            (res.distance - contacts[0].distance).abs()
        );
        if expect_shrunk {
            assert_eq!(res.epa_iterations, 0, "{label}");
        } else {
            assert_eq!(res.epa_status, EpaStatus::Success, "{label}");
        }
    }

    // 4. Box-Box & Hull-Hull: separated and penetrating parity vs analytic box_box.
    let h1 = [0.5, 0.4, 0.3];
    let h2 = [0.45, 0.35, 0.25];
    let p1 = ColliderPose::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.25).expect("p1");
    let p2 = ColliderPose::from_axis_angle([0.75, 0.05, 0.02], [0.2, -0.3, 0.9], 0.5).expect("p2");
    let n = box_box(&mut contacts, &wide_query, &p1, h1, &p2, h2).expect("box_box");
    assert!(n >= 1);
    let min_bb = contacts[..n]
        .iter()
        .map(|c| c.distance)
        .fold(f64::INFINITY, f64::min);
    let b1 = PosedConvex::new(ConvexGeom::Box { half_extents: h1 }, p1);
    let b2 = PosedConvex::new(ConvexGeom::Box { half_extents: h2 }, p2);
    let res_bb = ccd_query(&b1, &b2, &cfg, &mut scratch, None).expect("bb ccd");
    assert!(
        (res_bb.distance - min_bb).abs() <= 1.0e-12,
        "box-box got={} expect={min_bb} err={:e}",
        res_bb.distance,
        (res_bb.distance - min_bb).abs()
    );
    let hull1 = ConvexHull::box_hull(h1).expect("h1");
    let hull2 = ConvexHull::box_hull(h2).expect("h2");
    let res_hh = ccd_query(
        &PosedConvex::new(ConvexGeom::Hull(&hull1), p1),
        &PosedConvex::new(ConvexGeom::Hull(&hull2), p2),
        &cfg,
        &mut scratch,
        None,
    )
    .expect("hh ccd");
    assert!((res_hh.distance - min_bb).abs() <= 1.0e-12);
}

#[test]
fn g0_epa_degeneracy_deck_and_bit_packing() {
    // 1. Packed 3x10-bit vertex indices cover the full kmax=1000 range (max index 1004 <= 1023).
    let max_idx = (5 + MAX_EPA_ITERATIONS - 1) as u16;
    assert_eq!(max_idx, 1004);
    for (a, b, c) in [(0, 1, 2), (7, 511, max_idx), (1023, 0, 1022)] {
        let packed = pack_face_verts(a, b, c);
        assert_eq!(
            unpack_face_verts(packed),
            [a as usize, b as usize, c as usize]
        );
    }

    let cfg = CcdConfig {
        max_iterations: 128,
        tolerance: 1.0e-12,
        dist_cutoff: f64::INFINITY,
        run_epa: true,
    };
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let unit_box = ConvexGeom::Box {
        half_extents: [1.0, 1.0, 1.0],
    };
    let b_origin = PosedConvex::new(unit_box, ColliderPose::IDENTITY);

    // 2. Coaxial identical unit boxes: exact depth 2.0, zero NaNs.
    let coax = ccd_query(&b_origin, &b_origin, &cfg, &mut scratch, None).expect("coax");
    assert_eq!(coax.epa_status, EpaStatus::Success);
    assert!(
        (coax.distance + 2.0).abs() <= 1.0e-12,
        "got {}",
        coax.distance
    );
    assert!((norm3(coax.normal) - 1.0).abs() <= 1.0e-12);

    // 3. Grazing boxes (origin right on first vertex s0 == 0).
    let b_touch = PosedConvex::new(unit_box, ColliderPose::from_translation([2.0, 0.0, 0.0]));
    let touch = ccd_query(&b_origin, &b_touch, &cfg, &mut scratch, None).expect("touch");
    assert_eq!(touch.distance, 0.0);
    assert_eq!(touch.epa_status, EpaStatus::NoContact);
    assert!((touch.normal[0] - 1.0).abs() <= 1.0e-12);

    // 4. Origin strictly on edge midpoint (2-simplex -> polytope2).
    let b_shift = PosedConvex::new(unit_box, ColliderPose::from_translation([0.5, 0.0, 0.0]));
    let mut edge_s = SimplexWitness {
        count: 2,
        ..SimplexWitness::default()
    };
    edge_s.vert1[0] = [1.0, 1.0, 1.0];
    edge_s.vert2[0] = [-0.5, 1.0, 1.0]; // diff = (+1.5, 0, 0)
    edge_s.index1[0] = 7;
    edge_s.index2[0] = 6;
    edge_s.vert1[1] = [-1.0, 1.0, 1.0];
    edge_s.vert2[1] = [1.5, 1.0, 1.0]; // diff = (-2.5, 0, 0)
    edge_s.index1[1] = 6;
    edge_s.index2[1] = 7;
    let res_edge = epa_from_simplex(&b_origin, &b_shift, &edge_s, &cfg, &mut scratch).expect("p2");
    assert_eq!(res_edge.epa_status, EpaStatus::Success);
    assert!((res_edge.distance + 1.5).abs() <= 1.0e-12);

    // 5. Origin directly on triangle face center (3-simplex -> polytope3).
    let mut tri_s = SimplexWitness {
        count: 3,
        ..SimplexWitness::default()
    };
    tri_s.vert1[0] = [1.0, 0.0, 0.0];
    tri_s.vert2[0] = [-0.5, 0.0, 0.0]; // (1.5, 0, 0)
    tri_s.vert1[1] = [-1.0, 1.0, 0.0];
    tri_s.vert2[1] = [0.5, -1.0, 0.0]; // (-1.5, 2, 0)
    tri_s.vert1[2] = [-1.0, -1.0, 0.0];
    tri_s.vert2[2] = [0.5, 1.0, 0.0]; // (-1.5, -2, 0)
    let res_tri = epa_from_simplex(&b_origin, &b_shift, &tri_s, &cfg, &mut scratch).expect("p3");
    assert_eq!(res_tri.epa_status, EpaStatus::Success);
    assert!((res_tri.distance + 1.5).abs() <= 1.0e-12);

    // 6. Degenerate collinear 3-simplex -> clean P3BadNormal, zero NaNs.
    let mut bad_tri = tri_s;
    bad_tri.vert1[2] = bad_tri.vert1[1];
    bad_tri.vert2[2] = bad_tri.vert2[1];
    let res_bad =
        epa_from_simplex(&b_origin, &b_shift, &bad_tri, &cfg, &mut scratch).expect("bad3");
    assert_eq!(res_bad.epa_status, EpaStatus::P3BadNormal);
    assert!(res_bad.distance.is_finite());

    // 7. Thin sliver 4-simplex with origin on a face -> falls back to polytope3 cleanly.
    let mut sliver = tri_s;
    sliver.count = 4;
    sliver.vert1[3] = [0.0, 0.0, 1.0];
    sliver.vert2[3] = [0.0, 0.0, -1.0]; // (0, 0, 2)
    let res_sliver =
        epa_from_simplex(&b_origin, &b_shift, &sliver, &cfg, &mut scratch).expect("p4");
    assert_eq!(res_sliver.epa_status, EpaStatus::Success);
    assert!((res_sliver.distance + 1.5).abs() <= 1.0e-12);

    // 8a. 4-simplex missing the origin, with a face affine plane passing through
    //     the origin *outside* the closed triangle -> clean P4MissingOrigin.
    let mut miss4 = SimplexWitness {
        count: 4,
        ..SimplexWitness::default()
    };
    miss4.vert1 = [
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 0.0, 1.0],
    ];
    miss4.vert2 = [[0.0; 3]; 4];
    let res_miss = epa_from_simplex(&b_origin, &b_origin, &miss4, &cfg, &mut scratch).expect("m4");
    assert_eq!(res_miss.epa_status, EpaStatus::P4MissingOrigin);

    // 8b. 4-simplex strictly off all four face planes missing the origin -> P4MissingOrigin.
    let mut miss4_off = SimplexWitness {
        count: 4,
        ..SimplexWitness::default()
    };
    miss4_off.vert1 = [
        [2.0, 2.0, 2.0],
        [3.0, 2.0, 2.0],
        [2.0, 3.0, 2.0],
        [2.0, 2.0, 3.0],
    ];
    miss4_off.vert2 = [[0.0; 3]; 4];
    let res_miss_off =
        epa_from_simplex(&b_origin, &b_origin, &miss4_off, &cfg, &mut scratch).expect("m4_off");
    assert_eq!(res_miss_off.epa_status, EpaStatus::P4MissingOrigin);

    // 9. Concentric identical spheres: deep fallthrough, honest dual bracket around -1.0.
    let s = PosedConvex::new(ConvexGeom::Sphere { radius: 0.5 }, ColliderPose::IDENTITY);
    let cs = ccd_query(&s, &s, &cfg, &mut scratch, None).expect("concentric spheres");
    assert_eq!(cs.epa_status, EpaStatus::Success);
    assert!(cs.lower_bound <= -1.0 + 1.0e-12 && -1.0 <= cs.upper_bound + 1.0e-12);
    assert_eq!(cs.authority, NumericalKind::Estimate);
}

#[test]
fn g2_multiccd_hull4_foot_on_plane_hfield_and_cylinder_caps() {
    // 1. hull4 finds the exact globally optimal square on a regular 16-gon.
    let cap16: Vec<[f64; 3]> = (0..16)
        .map(|i| {
            let t = 2.0 * core::f64::consts::PI * (i as f64) / 16.0;
            [t.cos(), t.sin(), 0.0]
        })
        .collect();
    let idx = hull4(&cap16);
    assert_eq!(idx, [0, 4, 8, 12]);
    let ca = sub3(cap16[idx[0]], cap16[idx[2]]);
    let db = sub3(cap16[idx[1]], cap16[idx[3]]);
    let area = 0.5 * norm3(cross3(ca, db));
    assert!((area - 2.0).abs() <= 1.0e-14);

    let cfg = CcdConfig::default();
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let mut witnesses = [PatchWitness::default(); 8];

    // 2. Flat & slightly tilted (2 deg) octagonal convex foot hull on infinite Plane -> 4-pt quad.
    let foot = octagonal_foot_hull(0.12, 0.07, 0.02);
    for tilt_deg in [0.0_f64, 2.0] {
        let foot_pose = ColliderPose::from_axis_angle(
            [0.3, -0.2, 0.012],
            [0.0, 1.0, 0.0],
            tilt_deg.to_radians(),
        )
        .expect("foot pose");
        let patch = plane_convex_contacts(
            &ColliderPose::IDENTITY,
            &PosedConvex::new(ConvexGeom::Hull(&foot), foot_pose),
            0.005,
            4,
            &mut scratch,
            &mut witnesses,
        )
        .expect("plane-foot");
        assert_eq!(patch.kind, PatchKind::PlaneConvex);
        assert_eq!(patch.count, 4, "tilt={tilt_deg} deg must yield 4-pt quad");
        assert!((patch.normal[2] - 1.0).abs() <= 1.0e-14);
        for w in &witnesses[..4] {
            assert!(w.x1[2].abs() <= 1.0e-14);
            assert!((w.x2[2] - w.distance).abs() <= 1.0e-14);
        }
    }

    // 3. Convex foot hull resting on HFieldPrism -> 4-pt FaceFace quad.
    let prism = ConvexGeom::HFieldPrism {
        vertices: [
            [-1.5, -1.5, 0.0],
            [1.5, -1.5, 0.0],
            [0.0, 2.0, 0.0],
            [-1.5, -1.5, -0.5],
            [1.5, -1.5, -0.5],
            [0.0, 2.0, -0.5],
        ],
    };
    let prism_obj = PosedConvex::new(prism, ColliderPose::IDENTITY);
    let foot_pose =
        ColliderPose::from_axis_angle([0.0, 0.0, 0.015], [1.0, 0.0, 0.0], 0.02).expect("foot tilt");
    let foot_obj = PosedConvex::new(ConvexGeom::Hull(&foot), foot_pose);
    let ccd_fp = ccd_query(&prism_obj, &foot_obj, &cfg, &mut scratch, None).expect("fp ccd");
    assert!(ccd_fp.distance < 0.0);
    let patch_fp = multi_contact_patch(
        &prism_obj,
        &foot_obj,
        &ccd_fp,
        0.005,
        4,
        &mut scratch,
        &mut witnesses,
    );
    assert_eq!(patch_fp.kind, PatchKind::FaceFace);
    assert_eq!(patch_fp.count, 4);

    // 4. Cylinder cap on Cylinder cap -> symmetric 4-pt square patch.
    let cyl_geom = ConvexGeom::Cylinder {
        radius: 0.5,
        half_length: 0.4,
    };
    let c1 = PosedConvex::new(cyl_geom, ColliderPose::from_translation([0.0, 0.0, 0.0]));
    let c2 = PosedConvex::new(cyl_geom, ColliderPose::from_translation([0.0, 0.0, 0.72]));
    let ccd_cc = ccd_query(&c1, &c2, &cfg, &mut scratch, None).expect("cyl-cyl");
    assert!((ccd_cc.distance + 0.08).abs() <= 1.0e-12);
    let patch_cc = multi_contact_patch(&c1, &c2, &ccd_cc, 0.0, 4, &mut scratch, &mut witnesses);
    assert_eq!(patch_cc.kind, PatchKind::FaceFace);
    assert_eq!(patch_cc.count, 4);
    for w in &witnesses[..4] {
        assert!((w.distance + 0.08).abs() <= 1.0e-12);
        let r = (w.x1[0] * w.x1[0] + w.x1[1] * w.x1[1]).sqrt();
        assert!((r - 0.5).abs() <= 1.0e-12);
    }

    // 5. Horizontal Capsule resting on Box top face -> 2-pt FaceEdge patch (shallow shrunk core).
    let cap_pose = ColliderPose::from_axis_angle(
        [0.0, 0.0, 1.05],
        [0.0, 1.0, 0.0],
        core::f64::consts::FRAC_PI_2,
    )
    .expect("horiz cap");
    let cap = PosedConvex::new(
        ConvexGeom::Capsule {
            radius: 0.1,
            half_length: 0.4,
        },
        cap_pose,
    );
    let bx = PosedConvex::new(
        ConvexGeom::Box {
            half_extents: [1.0, 1.0, 1.0],
        },
        ColliderPose::IDENTITY,
    );
    let ccd_cb = ccd_query(&cap, &bx, &cfg, &mut scratch, None).expect("cap-box");
    assert!(ccd_cb.used_shrunk_core);
    assert_eq!(ccd_cb.epa_iterations, 0);
    let patch_cb = multi_contact_patch(&cap, &bx, &ccd_cb, 0.0, 4, &mut scratch, &mut witnesses);
    assert_eq!(patch_cb.kind, PatchKind::FaceEdge);
    assert_eq!(patch_cb.count, 2);
    for w in &witnesses[..2] {
        assert!((w.distance + 0.05).abs() <= 1.0e-12);
    }
}

#[test]
fn g3_refusals_and_dual_bounds_authority() {
    assert!(matches!(
        ConvexHull::from_points(&[[0.0; 3]; 3]),
        Err(HullError::TooFewPoints { got: 3 })
    ));
    assert!(matches!(
        ConvexHull::from_points(&[
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, f64::NAN, 0.0],
            [0.0, 0.0, 1.0]
        ]),
        Err(HullError::NonFinite { index: 2 })
    ));
    assert!(matches!(
        ConvexHull::from_points_with_options(
            &[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            -0.1,
        ),
        Err(HullError::InvalidAngleTolerance { .. })
    ));
    // Coplanar point cloud refused.
    assert!(matches!(
        ConvexHull::from_points(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ]),
        Err(HullError::DegeneratePointCloud { .. })
    ));
    // Collinear point cloud refused.
    assert!(matches!(
        ConvexHull::from_points(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ]),
        Err(HullError::DegeneratePointCloud { .. })
    ));

    let s = PosedConvex::new(ConvexGeom::Sphere { radius: 0.5 }, ColliderPose::IDENTITY);
    let pl = PosedConvex::new(ConvexGeom::Plane, ColliderPose::IDENTITY);
    let mut small_scratch = GjkEpaScratch::new(16);
    assert!(matches!(
        ccd_query(
            &pl,
            &s,
            &CcdConfig {
                max_iterations: 16,
                ..CcdConfig::default()
            },
            &mut small_scratch,
            None
        ),
        Err(GjkEpaError::UnboundedPlane)
    ));
    assert!(matches!(
        ccd_query(
            &s,
            &s,
            &CcdConfig {
                max_iterations: 64,
                ..CcdConfig::default()
            },
            &mut small_scratch,
            None
        ),
        Err(GjkEpaError::ScratchTooSmall {
            needed_iterations: 64,
            capacity_iterations: 16
        })
    ));
    assert!(matches!(
        gjk_distance(
            &s,
            &s,
            &CcdConfig {
                max_iterations: 1001,
                ..CcdConfig::default()
            },
            None
        ),
        Err(GjkEpaError::InvalidConfig { .. })
    ));
    assert!(matches!(
        PosedConvex::new(
            ConvexGeom::HFieldPrism {
                // CW top triangle (wrong orientation)
                vertices: [
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, -1.0],
                    [1.0, 0.0, -1.0],
                ],
            },
            ColliderPose::IDENTITY,
        )
        .validate(),
        Err(GjkEpaError::InvalidPrism { .. })
    ));

    // Tight iteration budget reports honest dual gap and NumericalKind::Estimate.
    let cyl = PosedConvex::new(
        ConvexGeom::Cylinder {
            radius: 1.0,
            half_length: 1.0,
        },
        ColliderPose::IDENTITY,
    );
    let sp = PosedConvex::new(
        ConvexGeom::Sphere { radius: 0.5 },
        ColliderPose::from_translation([0.6, 0.2, 0.0]),
    );
    let tight = CcdConfig {
        max_iterations: 4,
        tolerance: 1.0e-12,
        dist_cutoff: f64::INFINITY,
        run_epa: true,
    };
    let unc = ccd_query(&sp, &cyl, &tight, &mut small_scratch, None).expect("tight");
    assert_eq!(unc.authority, NumericalKind::Estimate);
    assert!(unc.dual_gap >= 0.0 && unc.dual_gap.is_finite());
    assert!(unc.lower_bound <= unc.upper_bound + 1.0e-15);
    assert!(!unc.converged);
}

#[test]
fn g5_warm_start_determinism_and_zero_alloc_scratch() {
    let h1 = ConvexHull::from_points(&fibonacci_ellipsoid_points(64, [0.5, 0.4, 0.6])).expect("h1");
    let h2 = octagonal_foot_hull(0.45, 0.35, 0.25);
    let cfg = CcdConfig {
        max_iterations: 128,
        tolerance: 1.0e-12,
        dist_cutoff: f64::INFINITY,
        run_epa: true,
    };
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let mut witnesses = [PatchWitness::default(); 8];
    let fp_before = scratch.allocation_fingerprint();

    let p1 = ColliderPose::from_axis_angle([0.0, 0.0, 0.0], [0.2, 0.5, 0.8], 0.3).expect("p1");
    let p2 = ColliderPose::from_axis_angle([0.65, 0.1, -0.05], [0.7, -0.2, 0.4], 0.5).expect("p2");
    let o1 = PosedConvex::new(ConvexGeom::Hull(&h1), p1);
    let o2 = PosedConvex::new(ConvexGeom::Hull(&h2), p2);

    let ref_res = ccd_query(&o1, &o2, &cfg, &mut scratch, None).expect("cold");
    assert_eq!(ref_res.epa_status, EpaStatus::Success);
    assert!(ref_res.distance < 0.0);

    // 100 repeated warm + cold EPA + MultiCCD queries must keep scratch pointers/capacities
    // strictly unchanged (zero reallocations) and produce bit-identical cold replay.
    let mut warm = CcdWarmStart::default();
    for step in 0..100 {
        let cold_again = ccd_query(&o1, &o2, &cfg, &mut scratch, None).expect("replay");
        assert_eq!(cold_again.distance.to_bits(), ref_res.distance.to_bits());
        assert_eq!(cold_again.normal, ref_res.normal);

        let shift = (step as f64) * 1.0e-4;
        let o2_moved = PosedConvex::new(
            ConvexGeom::Hull(&h2),
            ColliderPose::from_translation([0.65 + shift, 0.1, -0.05]),
        );
        let w_res = ccd_query(&o1, &o2_moved, &cfg, &mut scratch, Some(&mut warm)).expect("warm");
        let _ = multi_contact_patch(
            &o1,
            &o2_moved,
            &w_res,
            0.01,
            4,
            &mut scratch,
            &mut witnesses,
        );
        assert!(warm.valid);
        assert_eq!(
            scratch.allocation_fingerprint(),
            fp_before,
            "scratch reallocated on step {step}"
        );
    }

    // Distance query with warm start on separated polytopes.
    let o2_sep = PosedConvex::new(
        ConvexGeom::Hull(&h2),
        ColliderPose::from_translation([2.0, 0.2, -0.1]),
    );
    let mut sep_warm = CcdWarmStart::default();
    let d1 = gjk_distance(&o1, &o2_sep, &cfg, Some(&mut sep_warm)).expect("d1");
    let d2 = gjk_distance(&o1, &o2_sep, &cfg, Some(&mut sep_warm)).expect("d2");
    assert!(d1.separated && d2.separated);
    assert!((d1.distance - d2.distance).abs() <= 1.0e-13);
    assert!(d2.gjk_iterations <= d1.gjk_iterations);
    assert_eq!(scratch.allocation_fingerprint(), fp_before);
    // Keep ColliderShape import exercised with exact box check.
    let _ = ColliderShape::Box {
        half_extents: [1.0, 1.0, 1.0],
    };
}

#[test]
fn gjk_epa_scratch_default_for_config_and_ensure_capacity() {
    let default_cfg = CcdConfig::default();
    let s_def = GjkEpaScratch::default();
    assert_eq!(s_def.capacity_iterations(), default_cfg.max_iterations);
    let s_cfg = GjkEpaScratch::for_config(&default_cfg);
    assert_eq!(s_cfg.capacity_iterations(), default_cfg.max_iterations);

    // Undersized scratch grows once via ensure_capacity, then stays zero-alloc.
    let mut s = GjkEpaScratch::new(64);
    let cyl = PosedConvex::new(
        ConvexGeom::Cylinder {
            radius: 0.12,
            half_length: 0.04,
        },
        ColliderPose::identity(),
    );
    let bx = PosedConvex::new(
        ConvexGeom::Box {
            half_extents: [0.5, 0.5, 0.05],
        },
        ColliderPose::from_translation([0.0, 0.0, -0.07]),
    );
    let err = ccd_query(&cyl, &bx, &default_cfg, &mut s, None).expect_err("64 < 128");
    assert!(err.to_string().contains("GjkEpaScratch::for_config"));

    s.ensure_capacity(default_cfg.max_iterations);
    let fp = s.allocation_fingerprint();
    let res = ccd_query(&cyl, &bx, &default_cfg, &mut s, None).expect("sized scratch succeeds");
    assert!(!res.separated && res.distance < 0.0);
    s.ensure_capacity(default_cfg.max_iterations);
    assert_eq!(s.allocation_fingerprint(), fp);
}
