//! Gauntlet G0–G5 verification for propagated oriented thin-axis secondary
//! slabs ([`BvhWithSlabs`], [`OrientedSlab`]) and two-sided separate-BVH thin
//! sheets ([`DualWindingMeshBvh`]) (`frankensim-physika-uplift-root-0vyf4.2`).

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Aabb, Point3, Vec3};
use fs_rep_mesh::{
    Bvh, BvhBuildError, BvhHit, BvhWithSlabs, DegeneratePolicy, DualWindingError,
    DualWindingMeshBvh, ExactBvhHit, OrientedSlab, SahBuildBudget, Side, SideFilter, SlabBvhError,
    Soup, ray_triangle_exact_volume_classified, ray_triangle_watertight,
};
use std::collections::{BTreeMap, BTreeSet};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    with_gate_cx(&gate, f)
}

fn with_gate_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0202_2026_1218,
                kernel_id: 2,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

/// Build a synthetic 64-slat 45°-rotated louver/fin array:
/// each slat spans `u in [-20, +20]` along `(1/sqrt(2), 1/sqrt(2), 0)`,
/// `z in [-1, +1]` (subdivided into `1 × 2` quads in `z` = 4 triangles per slat,
/// 256 triangles total), and sits at offset `s_k = k * 0.15` along normal
/// `(1/sqrt(2), -1/sqrt(2), 0)` (`k = 0..64`, total width `9.45 m` vs `40 m` blade
/// length so diagonal world AABBs overlap deeply across all 64 fins while SAH
/// cleanly partitions along the fin stack and oriented slabs stay tight at every
/// internal BVH level).
fn build_rotated_64_slat_louver() -> Soup {
    let inv_sqrt2 = 0.5_f64.sqrt();
    let tangent = [inv_sqrt2, inv_sqrt2, 0.0];
    let normal = [inv_sqrt2, -inv_sqrt2, 0.0];
    let half_len = 35.0;
    let half_z = 1.0;
    let spacing = 0.06;
    let nz = 2usize;

    let mut positions = Vec::with_capacity(64 * (nz + 1) * 2);
    let mut triangles = Vec::with_capacity(64 * nz * 2);

    for k in 0..64usize {
        let s = (k as f64) * spacing;
        let base = positions.len() as u32;
        for iz in 0..=nz {
            let frac = (iz as f64) / (nz as f64);
            let z = -half_z + 2.0 * half_z * frac;
            for u in [-half_len, half_len] {
                positions.push(Point3::new(
                    u * tangent[0] + s * normal[0],
                    u * tangent[1] + s * normal[1],
                    z,
                ));
            }
        }
        for iz in 0..nz as u32 {
            let v00 = base + 2 * iz;
            let v10 = v00 + 1;
            let v01 = v00 + 2;
            let v11 = v00 + 3;
            triangles.push([v00, v10, v11]);
            triangles.push([v00, v11, v01]);
        }
    }

    Soup {
        positions,
        triangles,
    }
}

/// Build an `nx × ny` subdivided triangulated thin sheet (flat if `amplitude == 0`,
/// smooth doubly-curved wave if `amplitude > 0`).
fn build_thin_sheet_grid(nx: usize, ny: usize, width: f64, amplitude: f64) -> Soup {
    let mut positions = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut triangles = Vec::with_capacity(nx * ny * 2);
    for iy in 0..=ny {
        let v = (iy as f64) / (ny as f64);
        let y = (v - 0.5) * width;
        for ix in 0..=nx {
            let u = (ix as f64) / (nx as f64);
            let x = (u - 0.5) * width;
            let z = if amplitude == 0.0 {
                0.0
            } else {
                let (su, _) = fs_math::det::sin_cos(2.0 * core::f64::consts::PI * u);
                let (_, cv) = fs_math::det::sin_cos(2.0 * core::f64::consts::PI * v);
                amplitude * su * cv
            };
            positions.push(Point3::new(x, y, z));
        }
    }
    let stride = (nx + 1) as u32;
    for iy in 0..ny as u32 {
        for ix in 0..nx as u32 {
            let v00 = iy * stride + ix;
            let v10 = v00 + 1;
            let v01 = (iy + 1) * stride + ix;
            let v11 = v01 + 1;
            triangles.push([v00, v10, v11]);
            triangles.push([v00, v11, v01]);
        }
    }
    Soup {
        positions,
        triangles,
    }
}

/// Build a folded U-channel sheet (bottom z=0, back-facing fold at z=1, front-facing fold at z=2)
/// so rays crossing vertically encounter opposite-facing folds in sequence.
fn build_folded_u_sheet() -> Soup {
    // Two parallel plates stacked in Z with OPPOSITE windings:
    // Lower plate at z = 0.0: normal +Z (front faces +Z)
    // Upper plate at z = 1.0: normal +Z (front faces +Z)
    // A ray from z = -1 moving +Z strikes lower plate's BACK first, then upper plate's BACK;
    // flip the upper plate winding so lower plate has normal -Z (front faces -Z) and upper has +Z (front faces +Z):
    // Wait: let lower plate (z=0.0) have normal +Z (so ray from z=-1 moving +Z hits lower BACK at z=0),
    // and upper plate (z=1.0) have normal -Z (so ray from z=-1 moving +Z hits upper FRONT at z=1)!
    // That tests that `front_bvh` does NOT let the nearer backface at z=0 shadow the farther frontface at z=1!
    let positions = vec![
        // Lower plate z = 0.0, normal +Z
        Point3::new(-1.0, -1.0, 0.0),
        Point3::new(1.0, -1.0, 0.0),
        Point3::new(1.0, 1.0, 0.0),
        Point3::new(-1.0, 1.0, 0.0),
        // Upper plate z = 1.0, normal -Z (reversed winding)
        Point3::new(-1.0, -1.0, 1.0),
        Point3::new(1.0, -1.0, 1.0),
        Point3::new(1.0, 1.0, 1.0),
        Point3::new(-1.0, 1.0, 1.0),
    ];
    let triangles = vec![
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
    ];
    Soup {
        positions,
        triangles,
    }
}

fn brute_force_woop(soup: &Soup, origin: Point3, dir: Vec3, t_max: f64) -> Option<BvhHit> {
    let mut best: Option<BvhHit> = None;
    for ti in 0..soup.triangles.len() {
        let [a, b, c] = soup.tri(ti);
        if let Some(t) = ray_triangle_watertight(origin, dir, a, b, c) {
            if t <= t_max {
                let accept = match best {
                    None => true,
                    Some(prev) => t < prev.t || (t == prev.t && (ti as u32) < prev.tri_index),
                };
                if accept {
                    best = Some(BvhHit {
                        t,
                        tri_index: ti as u32,
                    });
                }
            }
        }
    }
    best
}

fn brute_force_exact(
    soup: &Soup,
    origin: Point3,
    dir: Vec3,
    t_min: f64,
    t_max: f64,
) -> Option<ExactBvhHit> {
    let mut best: Option<ExactBvhHit> = None;
    for ti in 0..soup.triangles.len() {
        let [a, b, c] = soup.tri(ti);
        if let Some(h) = ray_triangle_exact_volume_classified(origin, dir, a, b, c, t_min, t_max) {
            let accept = match best {
                None => true,
                Some(prev) => h.t < prev.t || (h.t == prev.t && (ti as u32) < prev.tri_index),
            };
            if accept {
                best = Some(ExactBvhHit {
                    t: h.t,
                    tri_index: ti as u32,
                    kind: h.kind,
                    orientation_sign: h.orientation_sign,
                });
            }
        }
    }
    best
}

fn collect_subtree_tris(
    nodes: &[fs_rep_mesh::BvhFlatNode],
    order: &[u32],
    ni: usize,
    out: &mut Vec<u32>,
) {
    let n = nodes[ni];
    if n.leaf_count > 0 {
        let start = n.a as usize;
        let end = start + n.leaf_count as usize;
        out.extend_from_slice(&order[start..end]);
    } else {
        collect_subtree_tris(nodes, order, n.a as usize, out);
        collect_subtree_tris(nodes, order, n.b as usize, out);
    }
}

fn rotation_matrix_rodrigues(axis: [f64; 3], angle_rad: f64) -> [[f64; 3]; 3] {
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let ux = axis[0] / len;
    let uy = axis[1] / len;
    let uz = axis[2] / len;
    let (s, c) = fs_math::det::sin_cos(angle_rad);
    let t = 1.0 - c;
    [
        [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
        [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
        [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
    ]
}

fn rot_point(r: &[[f64; 3]; 3], p: Point3) -> Point3 {
    Point3::new(
        r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z,
        r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z,
        r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z,
    )
}

fn rot_vec(r: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )
}

#[test]
fn g0_slab_containment_canonicalization_and_dual_winding_edge_valence() {
    // 1. Canonical axis sign invariance under near-zero 1e-17 noise and 45-degree 1-ULP skew.
    let y_plus = OrientedSlab::canonicalize_axis([1.0e-17, 1.0, 0.0]).expect("unit");
    let y_minus = OrientedSlab::canonicalize_axis([-1.0e-17, -1.0, 0.0]).expect("unit");
    assert!(y_plus[1] > 0.999_999_999);
    assert_eq!(y_plus[0].to_bits(), y_minus[0].to_bits());
    assert_eq!(y_plus[1].to_bits(), y_minus[1].to_bits());
    assert_eq!(y_plus[2].to_bits(), y_minus[2].to_bits());

    let z_a = OrientedSlab::canonicalize_axis([1.0e-17, -2.0e-17, -1.0]).expect("unit");
    let z_b = OrientedSlab::canonicalize_axis([-1.0e-17, 2.0e-17, 1.0]).expect("unit");
    assert!(z_a[2] > 0.999_999_999);
    assert_eq!(z_a, z_b);

    let inv_s2 = 0.5_f64.sqrt();
    let d_a = OrientedSlab::canonicalize_axis([inv_s2, -f64::from_bits(inv_s2.to_bits() + 1), 0.0])
        .expect("unit");
    let d_b = OrientedSlab::canonicalize_axis([-f64::from_bits(inv_s2.to_bits() + 1), inv_s2, 0.0])
        .expect("unit");
    assert!(d_a[0] > 0.0 && d_b[0] > 0.0);
    assert!((d_a[0] * d_b[0] + d_a[1] * d_b[1] + d_a[2] * d_b[2]) >= 1.0 - 1.0e-14);

    // 2. Every descendant vertex satisfies `slab.low <= v · slab.axis <= slab.high`
    // for EVERY ancestor slab in `BvhWithSlabs`.
    let louver = build_rotated_64_slat_louver();
    let (slab_bvh, _cert) = with_cx(|cx| {
        BvhWithSlabs::build_sah_veb(&louver, SahBuildBudget::default(), cx)
            .expect("64-slat louver slab BVH builds")
    });
    let flat_nodes = slab_bvh.bvh.export_flat_nodes();
    let order = slab_bvh.bvh.order();
    assert!(slab_bvh.slab_count() > slab_bvh.bvh.leaf_count());

    let mut tris = Vec::new();
    for (ni, slab_opt) in slab_bvh.slabs.iter().enumerate() {
        let Some(slab) = slab_opt else { continue };
        tris.clear();
        collect_subtree_tris(&flat_nodes, order, ni, &mut tris);
        for &ti in &tris {
            let [a, b, c] = louver.tri(ti as usize);
            for v in [a, b, c] {
                let proj = v.x * slab.axis[0] + v.y * slab.axis[1] + v.z * slab.axis[2];
                assert!(
                    proj >= slab.low && proj <= slab.high,
                    "node {ni} slab [{}, {}] failed to contain vertex proj {proj}",
                    slab.low,
                    slab.high
                );
            }
        }
    }

    // 3. DualWindingMeshBvh preserves true manifold edge valence <= 2 in BOTH
    // front and back halves on flat and curved sheets (contrast: single-mesh
    // duplication would turn interior edges to valence 4).
    for amplitude in [0.0, 0.35] {
        let sheet = build_thin_sheet_grid(12, 12, 4.0, amplitude);
        let dw = with_cx(|cx| {
            DualWindingMeshBvh::new(&sheet, DegeneratePolicy::Refuse, SahBuildBudget::default(), cx)
                .expect("dual-winding sheet builds")
        });
        let report = dw.edge_valence_report();
        assert_eq!(report.front_max_edge_valence, 2);
        assert_eq!(report.back_max_edge_valence, 2);
        assert_eq!(report.front_non_manifold_edges, 0);
        assert_eq!(report.back_non_manifold_edges, 0);
        assert!(report.front_interior_edges > 0);
        assert_eq!(report.front_interior_edges, report.back_interior_edges);
        assert_eq!(report.front_boundary_edges, report.back_boundary_edges);

        // Prove that naive single-mesh duplication creates valence-4 edges.
        let mut edge_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for &[a, b, c] in sheet
            .triangles
            .iter()
            .chain(dw.back_soup().triangles.iter())
        {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let k = if u <= v { (u, v) } else { (v, u) };
                *edge_counts.entry(k).or_insert(0) += 1;
            }
        }
        assert_eq!(edge_counts.values().copied().max(), Some(4));
    }

    // 4. Admission refusals and DegeneratePolicy::Skip vs Refuse.
    let mut bad_soup = build_thin_sheet_grid(2, 2, 1.0, 0.0);
    // Insert a collinear zero-area triangle at index 0.
    let p0 = bad_soup.positions[0];
    let p1 = bad_soup.positions[1];
    let p_mid = Point3::new(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y), 0.5 * (p0.z + p1.z));
    let mid_idx = bad_soup.positions.len() as u32;
    bad_soup.positions.push(p_mid);
    bad_soup.triangles.insert(0, [0, 1, mid_idx]);

    let refused = with_cx(|cx| {
        DualWindingMeshBvh::new(&bad_soup, DegeneratePolicy::Refuse, SahBuildBudget::default(), cx)
    });
    assert!(matches!(
        refused,
        Err(DualWindingError::DegenerateTriangle { tri_index: 0 })
    ));

    let skipped = with_cx(|cx| {
        DualWindingMeshBvh::new(&bad_soup, DegeneratePolicy::Skip, SahBuildBudget::default(), cx)
            .expect("skip policy accepts valid remainder")
    });
    assert_eq!(skipped.skipped_degenerate_triangles(), 1);
    assert_eq!(skipped.triangle_count(), 8);
    assert_eq!(skipped.source_tri_index(0), Some(1));

    let nan_soup = Soup {
        positions: vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(f64::NAN, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ],
        triangles: vec![[0, 1, 2]],
    };
    let nan_res = with_cx(|cx| {
        DualWindingMeshBvh::new(&nan_soup, DegeneratePolicy::Skip, SahBuildBudget::default(), cx)
    });
    assert!(matches!(
        nan_res,
        Err(DualWindingError::NonFiniteVertex { vertex_index: 1 })
    ));

    let oob_soup = Soup {
        positions: vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        triangles: vec![[0, 1, 9]],
    };
    let oob_res = with_cx(|cx| {
        DualWindingMeshBvh::new(&oob_soup, DegeneratePolicy::Skip, SahBuildBudget::default(), cx)
    });
    assert!(matches!(
        oob_res,
        Err(DualWindingError::OutOfBoundsIndex {
            tri_index: 0,
            vertex_index: 9,
            position_count: 2
        })
    ));
}

#[test]
fn g2_rotated_64_slat_louver_pruning_gain_and_brute_force_parity() {
    let louver = build_rotated_64_slat_louver();
    let budget = SahBuildBudget::default();
    let (plain_bvh, _) = Bvh::build_sah_veb_budgeted(&louver, budget).expect("plain SAH BVH");
    let (slab_bvh, _) = with_cx(|cx| {
        BvhWithSlabs::build_sah_veb(&louver, budget, cx).expect("slab SAH BVH")
    });

    let inv_s2 = 0.5_f64.sqrt();
    let tangent = Vec3::new(inv_s2, inv_s2, 0.0);
    let normal = Vec3::new(inv_s2, -inv_s2, 0.0);

    let mut rng = SplitMix64::new(0xC0DE_6451_A700);
    let mut plain_visits_rays = 0u64;
    let mut slab_visits_rays = 0u64;
    let mut slab_culls_rays = 0u64;
    let mut ray_hits = 0usize;

    // 400 rays sweeping parallel/near-parallel and oblique across the 64 rotated slats.
    for i in 0..400usize {
        let s = if i < 260 {
            // Rays passing along channels between slats or skimming a slat.
            rng.range(-0.15, 3.93)
        } else {
            // Oblique rays entering the louver array.
            rng.range(0.0, 3.78)
        };
        let z = rng.range(-0.9, 0.9);
        let origin = Point3::new(
            -36.0 * tangent.x + s * normal.x,
            -36.0 * tangent.y + s * normal.y,
            z,
        );
        let cross_slope = if i < 260 {
            rng.range(-0.0025, 0.0025)
        } else {
            rng.range(-0.10, 0.10)
        };
        let dir = Vec3::new(
            tangent.x + cross_slope * normal.x,
            tangent.y + cross_slope * normal.y,
            rng.range(-0.015, 0.015),
        );
        let t_max = 74.0;

        let bf = brute_force_woop(&louver, origin, dir, t_max);
        let (plain_hit, plain_stats) = plain_bvh.raycast_with_stats(&louver, origin, dir, t_max);
        let (slab_hit, slab_stats) = slab_bvh.raycast_with_stats(&louver, origin, dir, t_max);

        assert_eq!(plain_hit, bf, "plain BVH mismatch on ray {i}");
        assert_eq!(slab_hit, bf, "slab BVH mismatch on ray {i}");
        if let (Some(a), Some(b)) = (slab_hit, bf) {
            assert_eq!(a.t.to_bits(), b.t.to_bits());
            assert_eq!(a.tri_index, b.tri_index);
            ray_hits += 1;
        }

        // Exact-volume parity check on every 5th ray.
        if i % 5 == 0 {
            let bf_ex = brute_force_exact(&louver, origin, dir, 0.0, t_max);
            let (slab_ex, _) =
                slab_bvh.raycast_exact_with_stats(&louver, origin, dir, 0.0, t_max, false);
            assert_eq!(slab_ex, bf_ex, "exact-volume slab parity mismatch on ray {i}");
        }

        plain_visits_rays += plain_stats.node_visits;
        slab_visits_rays += slab_stats.base.node_visits;
        slab_culls_rays += slab_stats.slab_culls;
    }

    assert!(ray_hits > 100, "expected substantial ray hits, got {ray_hits}");
    assert!(slab_culls_rays > 0, "expected oriented slab culls");
    let ray_speedup = (plain_visits_rays as f64) / (slab_visits_rays.max(1) as f64);
    assert!(
        ray_speedup >= 3.0,
        "expected >= 3x node-visit reduction on 64-slat 45° louver rays: plain={plain_visits_rays}, slab={slab_visits_rays}, speedup={ray_speedup:.2}x"
    );

    // 400 finite segments (both exact and Woop) sweeping through the louver channels.
    let mut plain_visits_segs = 0u64;
    let mut slab_visits_segs = 0u64;
    for i in 0..400usize {
        let s0 = rng.range(0.02, 3.76);
        let s1 = s0 + rng.range(-0.05, 0.05);
        let z0 = rng.range(-0.85, 0.85);
        let z1 = rng.range(-0.85, 0.85);
        let start = Point3::new(
            -34.0 * tangent.x + s0 * normal.x,
            -34.0 * tangent.y + s0 * normal.y,
            z0,
        );
        let end = Point3::new(
            34.0 * tangent.x + s1 * normal.x,
            34.0 * tangent.y + s1 * normal.y,
            z1,
        );
        let delta = end.delta_from(start);
        let bf = brute_force_woop(&louver, start, delta, 1.0);
        let (_, plain_stats) = plain_bvh.raycast_with_stats(&louver, start, delta, 1.0);
        let (seg_hit, seg_stats) = slab_bvh.segment_hit_with_stats(&louver, start, end, false, false);
        assert_eq!(seg_hit, bf, "segment Woop parity mismatch on segment {i}");

        let bf_ex = brute_force_exact(&louver, start, delta, 0.0, 1.0)
            .map(|h| BvhHit { t: h.t, tri_index: h.tri_index });
        let (seg_ex, _) = slab_bvh.segment_hit_with_stats(&louver, start, end, true, false);
        assert_eq!(seg_ex, bf_ex, "segment exact parity mismatch on segment {i}");

        plain_visits_segs += plain_stats.node_visits;
        slab_visits_segs += seg_stats.base.node_visits;
    }

    let seg_speedup = (plain_visits_segs as f64) / (slab_visits_segs.max(1) as f64);
    assert!(
        seg_speedup >= 3.0,
        "expected >= 3x node-visit reduction on 64-slat 45° louver segments: plain={plain_visits_segs}, slab={slab_visits_segs}, speedup={seg_speedup:.2}x"
    );
}

#[test]
fn g3_rigid_3d_rotation_invariance_and_two_sided_direction_flip() {
    // 1. Rigid 3D rotation invariance on the 64-slat louver array.
    let louver = build_rotated_64_slat_louver();
    let rot = rotation_matrix_rodrigues([0.37, -0.79, 0.49], 1.13);
    let rot_louver = Soup {
        positions: louver.positions.iter().map(|&p| rot_point(&rot, p)).collect(),
        triangles: louver.triangles.clone(),
    };
    let (bvh_orig, _) = with_cx(|cx| {
        BvhWithSlabs::build_sah_veb(&louver, SahBuildBudget::default(), cx).expect("orig")
    });
    let (bvh_rot, _) = with_cx(|cx| {
        BvhWithSlabs::build_sah_veb(&rot_louver, SahBuildBudget::default(), cx).expect("rot")
    });

    let inv_s2 = 0.5_f64.sqrt();
    let normal = Vec3::new(inv_s2, -inv_s2, 0.0);
    let tangent = Vec3::new(inv_s2, inv_s2, 0.0);
    let mut rng = SplitMix64::new(0x3333_7777_9999);
    let mut matched = 0usize;
    for _ in 0..80 {
        let u = rng.range(-4.0, 4.0);
        let z = rng.range(-0.8, 0.8);
        let origin = Point3::new(
            u * tangent.x - 1.0 * normal.x,
            u * tangent.y - 1.0 * normal.y,
            z,
        );
        let dir = Vec3::new(
            normal.x + rng.range(-0.1, 0.1) * tangent.x,
            normal.y + rng.range(-0.1, 0.1) * tangent.y,
            rng.range(-0.05, 0.05),
        );
        let h0 = bvh_orig.raycast_hit(&louver, origin, dir, 30.0);
        let h1 = bvh_rot.raycast_hit(
            &rot_louver,
            rot_point(&rot, origin),
            rot_vec(&rot, dir),
            30.0,
        );
        match (h0, h1) {
            (Some(a), Some(b)) => {
                assert_eq!(a.tri_index, b.tri_index);
                assert!((a.t - b.t).abs() <= 1.0e-11, "t drift: {} vs {}", a.t, b.t);
                matched += 1;
            }
            (None, None) => {}
            _ => panic!("rotation hit/miss mismatch: orig={h0:?}, rot={h1:?}"),
        }
    }
    assert!(matched > 50, "expected > 50 rotated ray hits, got {matched}");

    // 2. Parallel-to-slab rays (`d · axis == 0`) inside and outside slab never divide by zero.
    let single_slab = OrientedSlab::from_points_and_axis(
        &[
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
        ],
        [1.0, -1.0, 0.0],
    )
    .expect("slab");
    let parallel_in = single_slab.intersect_ray_interval(
        Point3::new(0.5, 0.5, 0.5),
        Vec3::new(1.0, 1.0, 0.0),
        0.0,
        10.0,
    );
    assert_eq!(parallel_in, Some((0.0, 10.0)));
    let parallel_out = single_slab.intersect_ray_interval(
        Point3::new(2.0, 0.0, 0.5),
        Vec3::new(1.0, 1.0, 0.0),
        0.0,
        10.0,
    );
    assert_eq!(parallel_out, None);

    // 3. DualWindingMeshBvh two-sided hits + direction flip on flat and curved sheets.
    for amplitude in [0.0, 0.30] {
        let sheet = build_thin_sheet_grid(10, 10, 4.0, amplitude);
        let dw = with_cx(|cx| {
            DualWindingMeshBvh::new(&sheet, DegeneratePolicy::Refuse, SahBuildBudget::default(), cx)
                .expect("dual-winding sheet")
        });

        for exact in [false, true] {
            for ix in 0..8 {
                for iy in 0..8 {
                    let x = -1.75 + 0.5 * (ix as f64);
                    let y = -1.75 + 0.5 * (iy as f64);
                    let top = Point3::new(x, y, 2.0);
                    let bot = Point3::new(x, y, -2.0);
                    let down = bot.delta_from(top);
                    let up = top.delta_from(bot);

                    let h_front = dw
                        .raycast_segment_both_sides(top, down, exact)
                        .expect("front hit must not miss");
                    assert_eq!(h_front.side, Side::Front);
                    assert!(h_front.normal.dot(down) < 0.0);
                    assert!((h_front.normal.norm() - 1.0).abs() <= 1.0e-12);

                    let h_back = dw
                        .raycast_segment_both_sides(bot, up, exact)
                        .expect("back hit must not miss");
                    assert_eq!(h_back.side, Side::Back);
                    assert!(h_back.normal.dot(up) < 0.0);
                    assert!((h_back.normal.norm() - 1.0).abs() <= 1.0e-12);

                    // Direction flip hits the same triangle from the back with negated normal.
                    assert_eq!(h_front.tri_index, h_back.tri_index);
                    assert!((h_front.t + h_back.t - 1.0).abs() <= 1.0e-11);
                    let n_sum = Vec3::new(
                        h_front.normal.x + h_back.normal.x,
                        h_front.normal.y + h_back.normal.y,
                        h_front.normal.z + h_back.normal.z,
                    );
                    assert!(n_sum.norm() <= 1.0e-12, "flipped normals must be opposite");
                }
            }
        }

        // Strict-positive excludes exact `t == 0.0` surface-origin crossing on flat sheet.
        if amplitude == 0.0 {
            let on_surface = Point3::new(0.13, 0.27, 0.0);
            let down = Vec3::new(0.0, 0.0, -1.0);
            assert!(
                dw.raycast_segment_both_sides(on_surface, down, true)
                    .is_some()
            );
            assert!(
                dw.raycast_segment_both_sides_strict(on_surface, down, true, true)
                    .is_none()
            );
        }

        // query_aabb_leaves respects SideFilter and finds overlapping leaves.
        let query = Aabb::new(Point3::new(-0.3, -0.3, -1.0), Point3::new(0.3, 0.3, 1.0));
        let mut front_seen = BTreeSet::new();
        let mut back_seen = BTreeSet::new();
        dw.query_aabb_leaves(&query, SideFilter::Both, |side, tris| match side {
            Side::Front => front_seen.extend(tris.iter().copied()),
            Side::Back => back_seen.extend(tris.iter().copied()),
        });
        assert!(!front_seen.is_empty());
        assert_eq!(front_seen, back_seen);

        let mut front_only = 0usize;
        dw.query_aabb_leaves(&query, SideFilter::FrontOnly, |side, _| {
            assert_eq!(side, Side::Front);
            front_only += 1;
        });
        assert!(front_only > 0);
    }

    // 4. Folded U-sheet: nearer backface on `front_bvh` must never shadow a
    // farther frontface, and unified query must return the true earliest side.
    let u_sheet = build_folded_u_sheet();
    let dw_u = with_cx(|cx| {
        DualWindingMeshBvh::new(&u_sheet, DegeneratePolicy::Refuse, SahBuildBudget::default(), cx)
            .expect("folded U sheet")
    });
    for exact in [false, true] {
        // Ray from z = -1 to z = +2 hits lower plate BACK at z=0 (t=1/3), then upper FRONT at z=1 (t=2/3).
        let h_up = dw_u
            .raycast_segment_both_sides(Point3::new(0.1, 0.2, -1.0), Vec3::new(0.0, 0.0, 3.0), exact)
            .expect("must hit lower back face first");
        assert_eq!(h_up.side, Side::Back);
        assert!((h_up.point.z - 0.0).abs() <= 1.0e-12);
        assert!(h_up.normal.z < -0.999_999);

        // Ray starting between plates (z = 0.5 -> z = 1.5) hits upper plate FRONT at z=1.0.
        let h_mid = dw_u
            .raycast_segment_both_sides(Point3::new(0.1, 0.2, 0.5), Vec3::new(0.0, 0.0, 1.0), exact)
            .expect("must hit upper front face");
        assert_eq!(h_mid.side, Side::Front);
        assert!((h_mid.point.z - 1.0).abs() <= 1.0e-12);
        assert!(h_mid.normal.z < -0.999_999);
    }
}

#[test]
fn g4_cancellation_and_tight_memory_budget_refusals() {
    let louver = build_rotated_64_slat_louver();

    // Pre-cancelled Cx refuses both builders immediately.
    let gate = CancelGate::new();
    gate.request();
    let slab_cancelled = with_gate_cx(&gate, |cx| {
        BvhWithSlabs::build_sah_veb(&louver, SahBuildBudget::default(), cx)
    });
    assert!(matches!(slab_cancelled, Err(SlabBvhError::Cancelled)));

    let dw_cancelled = with_gate_cx(&gate, |cx| {
        DualWindingMeshBvh::new(&louver, DegeneratePolicy::Refuse, SahBuildBudget::default(), cx)
    });
    assert!(matches!(dw_cancelled, Err(DualWindingError::Cancelled)));

    // Tight max_bytes refuses cleanly before allocation.
    let tight = SahBuildBudget {
        max_bytes: 256,
        ..SahBuildBudget::default()
    };
    let slab_oom = with_cx(|cx| BvhWithSlabs::build_sah_veb(&louver, tight, cx));
    assert!(matches!(
        slab_oom,
        Err(SlabBvhError::Build(BvhBuildError::BudgetExceeded { .. }))
    ));

    let dw_oom = with_cx(|cx| {
        DualWindingMeshBvh::new(&louver, DegeneratePolicy::Refuse, tight, cx)
    });
    assert!(matches!(
        dw_oom,
        Err(DualWindingError::SlabBuild(SlabBvhError::Build(
            BvhBuildError::BudgetExceeded { .. }
        )))
    ));

    // Invalid budget refuses cleanly.
    let invalid = SahBuildBudget {
        num_bins: 1,
        ..SahBuildBudget::default()
    };
    let slab_inv = with_cx(|cx| BvhWithSlabs::build_sah_veb(&louver, invalid, cx));
    assert!(matches!(
        slab_inv,
        Err(SlabBvhError::Build(BvhBuildError::InvalidBudget(_)))
    ));
}

#[test]
fn g5_bitwise_determinism_across_repeated_builds_and_queries() {
    let louver = build_rotated_64_slat_louver();
    let sheet = build_thin_sheet_grid(10, 10, 4.0, 0.25);
    let budget = SahBuildBudget::default();

    let (bvh_a, cert_a) = with_cx(|cx| BvhWithSlabs::build_sah_veb(&louver, budget, cx).unwrap());
    let (bvh_b, cert_b) = with_cx(|cx| BvhWithSlabs::build_sah_veb(&louver, budget, cx).unwrap());
    assert_eq!(cert_a, cert_b);
    assert_eq!(bvh_a.slabs.len(), bvh_b.slabs.len());
    for (sa, sb) in bvh_a.slabs.iter().zip(bvh_b.slabs.iter()) {
        match (sa, sb) {
            (Some(a), Some(b)) => {
                for k in 0..3 {
                    assert_eq!(a.axis[k].to_bits(), b.axis[k].to_bits());
                }
                assert_eq!(a.low.to_bits(), b.low.to_bits());
                assert_eq!(a.high.to_bits(), b.high.to_bits());
            }
            (None, None) => {}
            _ => panic!("slab presence mismatch between repeated builds"),
        }
    }

    let dw_a = with_cx(|cx| {
        DualWindingMeshBvh::new(&sheet, DegeneratePolicy::Refuse, budget, cx).unwrap()
    });
    let dw_b = with_cx(|cx| {
        DualWindingMeshBvh::new(&sheet, DegeneratePolicy::Refuse, budget, cx).unwrap()
    });
    assert_eq!(dw_a.edge_valence_report(), dw_b.edge_valence_report());

    let mut rng = SplitMix64::new(0x5555_AAAA_1234);
    for _ in 0..100 {
        let o = Point3::new(rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), rng.range(-2.0, 2.0));
        let d = Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-3.0, 3.0));
        let (ha, sta) = bvh_a.raycast_with_stats(&louver, o, d, 25.0);
        let (hb, stb) = bvh_b.raycast_with_stats(&louver, o, d, 25.0);
        assert_eq!(sta, stb);
        match (ha, hb) {
            (Some(x), Some(y)) => {
                assert_eq!(x.t.to_bits(), y.t.to_bits());
                assert_eq!(x.tri_index, y.tri_index);
            }
            (None, None) => {}
            _ => panic!("raycast nondeterminism"),
        }

        let (da, dsa) = dw_a.raycast_segment_with_stats(o, d, true, false);
        let (db, dsb) = dw_b.raycast_segment_with_stats(o, d, true, false);
        assert_eq!(dsa, dsb);
        match (da, db) {
            (Some(x), Some(y)) => {
                assert_eq!(x.t.to_bits(), y.t.to_bits());
                assert_eq!(x.tri_index, y.tri_index);
                assert_eq!(x.source_tri_index, y.source_tri_index);
                assert_eq!(x.side, y.side);
                assert_eq!(x.normal.x.to_bits(), y.normal.x.to_bits());
                assert_eq!(x.normal.y.to_bits(), y.normal.y.to_bits());
                assert_eq!(x.normal.z.to_bits(), y.normal.z.to_bits());
            }
            (None, None) => {}
            _ => panic!("dual-winding nondeterminism"),
        }
    }
}
