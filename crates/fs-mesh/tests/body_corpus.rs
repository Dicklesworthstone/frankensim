//! Body corpus for facet recovery (bridge plan B4 / C3): bodies that are not
//! the axis-aligned comb must volumetricize under the default policy with
//! the exact analytic volume and a clean independent audit. Each body here is
//! a falsifier of the recovery machinery; a refusal is a finding, not a
//! tolerance question. MEASURED 2026-09-02 after the fixes this corpus forced:
//!
//! * the two-fin comb rotated out of axis alignment (0.61 rad about z, 0.37
//!   rad about x, translated; non-dyadic coordinates, every facet oblique):
//!   247 tets, 99 vertices, 60/60 facets recovered with 43 Steiner points,
//!   min dihedral 2.5°, max radius-edge 34, exact volume, no flat tets. It
//!   found three defects: the kernel's coplanar-ghost apex rounding onto the
//!   plane (a swallowed hull vertex), the flat-tet repair's blanket refusal
//!   of wall-touching flats, and a boundary sliver that only a boundary drop
//!   removes (CONTRACT items 18 and 19);
//! * a plate with a rectangular through-hole (genus one: inner walls whose
//!   outward normal points into the hole, annular top and bottom): 180 tets,
//!   72 vertices, 5 Steiner points, exact volume;
//! * the tracked four-fin heatsink shell and its rotated twin
//!   (`examples/heatsink-fan/heatsink.stl`, `heatsink-rotated.stl`): the
//!   twin found three more defects — facet tilings that did not meet along a
//!   shared segment (a hole the seed flood walked through), a segment
//!   midpoint the mesh kept beside its own edge, and coplanar face sets that
//!   were double covers (CONTRACT items 20 and 21). 377 tets, 154 vertices,
//!   108/108 facets, exact volume, no flat tet after items 22-23;
//! * a vented enclosure (box shell, interior void reaching the outside
//!   through a slot, thin walls): 188 facets, 1136 tets, 368 vertices,
//!   exact volume, smallest dihedral 2.0°.

use asupersync::types::Budget;
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_mesh::{
    RecoveryOptions, RegionId, RegionKind, RegionSpec, UnverifiedPlc, VolumetricPolicy,
    match_joined_faces, volumetricize,
};
use std::collections::{BTreeMap, BTreeSet};

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0xB0_D1,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

struct Builder {
    verts: Vec<[f64; 3]>,
    index: BTreeMap<[u64; 3], u32>,
    tris: Vec<[u32; 3]>,
}

impl Builder {
    fn new() -> Self {
        Builder {
            verts: Vec::new(),
            index: BTreeMap::new(),
            tris: Vec::new(),
        }
    }
    fn vid(&mut self, p: [f64; 3]) -> u32 {
        let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        if let Some(&id) = self.index.get(&key) {
            return id;
        }
        let id = u32::try_from(self.verts.len()).expect("vertex count");
        self.verts.push(p);
        self.index.insert(key, id);
        id
    }
    /// A quad split into two triangles, wound so the normal points along
    /// `outward`.
    fn quad(&mut self, corners: [[f64; 3]; 4], outward: [f64; 3]) {
        let [a, b, c, d] = corners;
        let n = cross(sub(b, a), sub(c, a));
        let (a, b, c, d) = if dot(n, outward) > 0.0 {
            (a, b, c, d)
        } else {
            (a, d, c, b)
        };
        let (ia, ib, ic, id) = (self.vid(a), self.vid(b), self.vid(c), self.vid(d));
        self.tris.push([ia, ib, ic]);
        self.tris.push([ia, ic, id]);
    }
}

const BASE_X: f64 = 0.080;
const BASE_Y: f64 = 0.060;
const BASE_Z: f64 = 0.005;
const FIN_W: f64 = 0.006;
const FIN_H: f64 = 0.020;

/// The grid-triangulated comb prism of `comb_prism.rs`.
fn comb(fins: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let fin_x: Vec<(f64, f64)> = (0..fins)
        .map(|k| {
            let x0 = 0.008 + 0.018 * k as f64;
            (x0, x0 + FIN_W)
        })
        .collect();
    let mut xs = vec![0.0];
    for &(x0, x1) in &fin_x {
        xs.push(x0);
        xs.push(x1);
    }
    xs.push(BASE_X);
    let top = BASE_Z + FIN_H;
    let mut b = Builder::new();
    let is_fin = |i: usize| i % 2 == 1;
    for i in 0..xs.len() - 1 {
        let (x0, x1) = (xs[i], xs[i + 1]);
        b.quad(
            [
                [x0, 0.0, 0.0],
                [x1, 0.0, 0.0],
                [x1, BASE_Y, 0.0],
                [x0, BASE_Y, 0.0],
            ],
            [0.0, 0.0, -1.0],
        );
        let z_top = if is_fin(i) { top } else { BASE_Z };
        b.quad(
            [
                [x0, 0.0, z_top],
                [x1, 0.0, z_top],
                [x1, BASE_Y, z_top],
                [x0, BASE_Y, z_top],
            ],
            [0.0, 0.0, 1.0],
        );
        for (y, ny) in [(0.0, -1.0), (BASE_Y, 1.0)] {
            b.quad(
                [[x0, y, 0.0], [x1, y, 0.0], [x1, y, BASE_Z], [x0, y, BASE_Z]],
                [0.0, ny, 0.0],
            );
            if is_fin(i) {
                b.quad(
                    [[x0, y, BASE_Z], [x1, y, BASE_Z], [x1, y, top], [x0, y, top]],
                    [0.0, ny, 0.0],
                );
            }
        }
        if is_fin(i) {
            b.quad(
                [
                    [x0, 0.0, BASE_Z],
                    [x0, BASE_Y, BASE_Z],
                    [x0, BASE_Y, top],
                    [x0, 0.0, top],
                ],
                [-1.0, 0.0, 0.0],
            );
            b.quad(
                [
                    [x1, 0.0, BASE_Z],
                    [x1, BASE_Y, BASE_Z],
                    [x1, BASE_Y, top],
                    [x1, 0.0, top],
                ],
                [1.0, 0.0, 0.0],
            );
        }
    }
    b.quad(
        [
            [0.0, 0.0, 0.0],
            [0.0, BASE_Y, 0.0],
            [0.0, BASE_Y, BASE_Z],
            [0.0, 0.0, BASE_Z],
        ],
        [-1.0, 0.0, 0.0],
    );
    b.quad(
        [
            [BASE_X, 0.0, 0.0],
            [BASE_X, BASE_Y, 0.0],
            [BASE_X, BASE_Y, BASE_Z],
            [BASE_X, 0.0, BASE_Z],
        ],
        [1.0, 0.0, 0.0],
    );
    (b.verts, b.tris)
}

fn comb_volume(fins: usize) -> f64 {
    BASE_X * BASE_Y * BASE_Z + fins as f64 * FIN_W * BASE_Y * FIN_H
}

/// Rotate by `angle_z` about z, then `angle_x` about x, then translate.
fn rotate(p: [f64; 3], angle_z: f64, angle_x: f64, shift: [f64; 3]) -> [f64; 3] {
    let (sz, cz) = angle_z.sin_cos();
    let (sx, cx) = angle_x.sin_cos();
    let q = [cz * p[0] - sz * p[1], sz * p[0] + cz * p[1], p[2]];
    let r = [q[0], cx * q[1] - sx * q[2], sx * q[1] + cx * q[2]];
    [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]
}

/// Plate `X×Y×Z` with a rectangular through-hole `[hx0,hx1]×[hy0,hy1]`.
fn plate_with_hole() -> (Vec<[f64; 3]>, Vec<[u32; 3]>, f64, [f64; 3]) {
    let (x, y, z) = (0.080, 0.060, 0.005);
    let (hx0, hx1, hy0, hy1) = (0.030, 0.050, 0.020, 0.040);
    let mut b = Builder::new();
    // Outer walls, split where the annular grid puts vertices on them.
    for (xx, nx) in [(0.0, -1.0), (x, 1.0)] {
        for (y0, y1) in [(0.0, hy0), (hy0, hy1), (hy1, y)] {
            b.quad(
                [[xx, y0, 0.0], [xx, y1, 0.0], [xx, y1, z], [xx, y0, z]],
                [nx, 0.0, 0.0],
            );
        }
    }
    for (yy, ny) in [(0.0, -1.0), (y, 1.0)] {
        for (x0, x1) in [(0.0, hx0), (hx0, hx1), (hx1, x)] {
            b.quad(
                [[x0, yy, 0.0], [x1, yy, 0.0], [x1, yy, z], [x0, yy, z]],
                [0.0, ny, 0.0],
            );
        }
    }
    // Hole walls: outward (from the solid) points INTO the hole.
    b.quad(
        [
            [hx0, hy0, 0.0],
            [hx0, hy1, 0.0],
            [hx0, hy1, z],
            [hx0, hy0, z],
        ],
        [1.0, 0.0, 0.0],
    );
    b.quad(
        [
            [hx1, hy0, 0.0],
            [hx1, hy1, 0.0],
            [hx1, hy1, z],
            [hx1, hy0, z],
        ],
        [-1.0, 0.0, 0.0],
    );
    b.quad(
        [
            [hx0, hy0, 0.0],
            [hx1, hy0, 0.0],
            [hx1, hy0, z],
            [hx0, hy0, z],
        ],
        [0.0, 1.0, 0.0],
    );
    b.quad(
        [
            [hx0, hy1, 0.0],
            [hx1, hy1, 0.0],
            [hx1, hy1, z],
            [hx0, hy1, z],
        ],
        [0.0, -1.0, 0.0],
    );
    // Annular top and bottom as a 3x3 grid minus the centre cell, so every
    // edge meets its neighbours at shared vertices (full-height side strips
    // would leave T-junctions at the hole corners).
    for (zz, nz) in [(0.0, -1.0), (z, 1.0)] {
        for (x0, x1, y0, y1) in [
            (0.0, hx0, 0.0, hy0),
            (0.0, hx0, hy0, hy1),
            (0.0, hx0, hy1, y),
            (hx1, x, 0.0, hy0),
            (hx1, x, hy0, hy1),
            (hx1, x, hy1, y),
            (hx0, hx1, 0.0, hy0),
            (hx0, hx1, hy1, y),
        ] {
            b.quad(
                [[x0, y0, zz], [x1, y0, zz], [x1, y1, zz], [x0, y1, zz]],
                [0.0, 0.0, nz],
            );
        }
    }
    let volume = x * y * z - (hx1 - hx0) * (hy1 - hy0) * z;
    (b.verts, b.tris, volume, [0.010, 0.010, 0.0025])
}

/// A closed box shell of wall thickness `t` with one full-height slot vent
/// through the `x = bx` wall: the solid is the shell, and its interior void
/// reaches the outside through the vent, so nothing is a sealed cavity and
/// every wall is a thin feature. Returns points, triangles, the exact
/// analytic volume and a seed inside the `x = 0` wall.
fn vented_enclosure() -> (Vec<[f64; 3]>, Vec<[u32; 3]>, f64, [f64; 3]) {
    let (bx, by, bz, t) = (0.060f64, 0.040f64, 0.030f64, 0.005f64);
    let vent = (0.014f64, 0.026f64, t, bz - t);
    // Breakpoints shared by EVERY face of both boxes: a face that carries a
    // vent edge subdivides its neighbours' shared edges too, or the shell has
    // T-junctions and is not a closed manifold.
    let sorted = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    };
    let xs = sorted(vec![0.0, t, bx - t, bx]);
    let ys = sorted(vec![0.0, t, vent.0, vent.1, by - t, by]);
    let zs = sorted(vec![0.0, t, vent.2, vent.3, bz - t, bz]);
    let clip = |v: &[f64], lo: f64, hi: f64| -> Vec<f64> {
        v.iter()
            .copied()
            .filter(|x| *x >= lo - 1e-12 && *x <= hi + 1e-12)
            .collect()
    };
    let mut b = Builder::new();
    let grid_face = |b: &mut Builder,
                     axis: usize,
                     fixed: f64,
                     outward: [f64; 3],
                     us: &[f64],
                     vs: &[f64],
                     skip_vent: bool| {
        for wu in us.windows(2) {
            for wv in vs.windows(2) {
                if skip_vent
                    && wu[0] >= vent.0 - 1e-12
                    && wu[1] <= vent.1 + 1e-12
                    && wv[0] >= vent.2 - 1e-12
                    && wv[1] <= vent.3 + 1e-12
                {
                    continue;
                }
                let at = |u: f64, v: f64| match axis {
                    0 => [fixed, u, v],
                    1 => [u, fixed, v],
                    _ => [u, v, fixed],
                };
                b.quad(
                    [
                        at(wu[0], wv[0]),
                        at(wu[1], wv[0]),
                        at(wu[1], wv[1]),
                        at(wu[0], wv[1]),
                    ],
                    outward,
                );
            }
        }
    };
    grid_face(&mut b, 0, 0.0, [-1.0, 0.0, 0.0], &ys, &zs, false);
    grid_face(&mut b, 0, bx, [1.0, 0.0, 0.0], &ys, &zs, true);
    grid_face(&mut b, 1, 0.0, [0.0, -1.0, 0.0], &xs, &zs, false);
    grid_face(&mut b, 1, by, [0.0, 1.0, 0.0], &xs, &zs, false);
    grid_face(&mut b, 2, 0.0, [0.0, 0.0, -1.0], &xs, &ys, false);
    grid_face(&mut b, 2, bz, [0.0, 0.0, 1.0], &xs, &ys, false);
    let (xi, yi, zi) = (
        clip(&xs, t, bx - t),
        clip(&ys, t, by - t),
        clip(&zs, t, bz - t),
    );
    // Outward from the SOLID points INTO the void.
    grid_face(&mut b, 0, t, [1.0, 0.0, 0.0], &yi, &zi, false);
    grid_face(&mut b, 0, bx - t, [-1.0, 0.0, 0.0], &yi, &zi, true);
    grid_face(&mut b, 1, t, [0.0, 1.0, 0.0], &xi, &zi, false);
    grid_face(&mut b, 1, by - t, [0.0, -1.0, 0.0], &xi, &zi, false);
    grid_face(&mut b, 2, t, [0.0, 0.0, 1.0], &xi, &yi, false);
    grid_face(&mut b, 2, bz - t, [0.0, 0.0, -1.0], &xi, &yi, false);
    // The vent tube's four walls, from x = bx - t to x = bx.
    let (vy0, vy1, vz0, vz1) = vent;
    b.quad(
        [
            [bx - t, vy0, vz0],
            [bx, vy0, vz0],
            [bx, vy0, vz1],
            [bx - t, vy0, vz1],
        ],
        [0.0, 1.0, 0.0],
    );
    b.quad(
        [
            [bx - t, vy1, vz0],
            [bx, vy1, vz0],
            [bx, vy1, vz1],
            [bx - t, vy1, vz1],
        ],
        [0.0, -1.0, 0.0],
    );
    b.quad(
        [
            [bx - t, vy0, vz0],
            [bx, vy0, vz0],
            [bx, vy1, vz0],
            [bx - t, vy1, vz0],
        ],
        [0.0, 0.0, 1.0],
    );
    b.quad(
        [
            [bx - t, vy0, vz1],
            [bx, vy0, vz1],
            [bx, vy1, vz1],
            [bx - t, vy1, vz1],
        ],
        [0.0, 0.0, -1.0],
    );
    let void = (bx - 2.0 * t) * (by - 2.0 * t) * (bz - 2.0 * t);
    let tube = (vy1 - vy0) * (vz1 - vz0) * t;
    (
        b.verts,
        b.tris,
        bx * by * bz - void - tube,
        [t / 2.0, by / 2.0, bz / 2.0],
    )
}

fn solve_body(
    verts: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
    seed: [f64; 3],
) -> Result<fs_mesh::AuditedLabeledTetComplex, fs_mesh::VolumetricError> {
    let spec = RegionSpec {
        id: RegionId(1),
        kind: RegionKind::Solid,
        seed,
        triangles: tris,
    };
    let policy = VolumetricPolicy {
        length_unit: "m".to_string(),
        recovery: RecoveryOptions::default(),
        max_vertices: verts.len(),
        max_tets: 4_000_000,
        refinement: None,
    };
    with_cx(|cx| volumetricize(UnverifiedPlc::new(verts, vec![spec]), policy, cx))
}

fn region_volume(audited: &fs_mesh::AuditedLabeledTetComplex) -> f64 {
    audited
        .witness()
        .per_region_auditor
        .iter()
        .map(|(_, v)| *v)
        .sum()
}

#[test]
fn the_rotated_two_fin_comb_volumetricizes_with_the_exact_volume() {
    let (verts, tris) = comb(2);
    let angle_z = 0.61;
    let angle_x = 0.37;
    let shift = [0.1, 0.2, 0.05];
    let rotated: Vec<[f64; 3]> = verts
        .iter()
        .map(|p| rotate(*p, angle_z, angle_x, shift))
        .collect();
    let seed = rotate([0.04, 0.03, 0.0025], angle_z, angle_x, shift);
    let audited = solve_body(rotated, tris, seed).expect("the rotated comb volumetricizes");
    let volume = region_volume(&audited);
    let expected = comb_volume(2);
    assert!(
        ((volume - expected) / expected).abs() < 1e-9,
        "rotated comb volume {volume} vs analytic {expected}"
    );
    let census = audited.labeled().quality();
    assert_eq!(census.flat_tets, 0, "{}", census.to_json());
    eprintln!(
        "rotated comb: tets {} vertices {} min_dihedral {:.3} max_radius_edge {:.3}; recovery {}",
        census.tets,
        census.vertices,
        census.min_dihedral_deg,
        census.max_radius_edge,
        audited.labeled().recovery().facets.to_json()
    );
}

#[test]
fn a_plate_with_a_through_hole_volumetricizes_with_the_exact_volume() {
    let (verts, tris, expected, seed) = plate_with_hole();
    let audited = solve_body(verts, tris, seed).expect("the plate with a hole volumetricizes");
    let volume = region_volume(&audited);
    assert!(
        ((volume - expected) / expected).abs() < 1e-9,
        "plate volume {volume} vs analytic {expected}"
    );
    let census = audited.labeled().quality();
    assert_eq!(census.flat_tets, 0, "{}", census.to_json());
    eprintln!(
        "plate with hole: tets {} vertices {} min_dihedral {:.3} max_radius_edge {:.3}; recovery {}",
        census.tets,
        census.vertices,
        census.min_dihedral_deg,
        census.max_radius_edge,
        audited.labeled().recovery().facets.to_json()
    );
}

/// Regression for the coplanar-ghost apex defect (fs-mesh CONTRACT item 18):
/// the Delaunay of the rotated comb's point set keeps every input vertex and
/// passes the FULL exact audit. Before the fix it silently dropped hull vertex
/// 9 and carried 227 local-Delaunay violations, which downstream surfaced as
/// 14 unrecoverable segments.
#[test]
fn the_rotated_comb_point_set_keeps_every_input_vertex_and_audits_clean() {
    use fs_geom::Point3;
    let (verts, _) = comb(2);
    for (label, angle_z, angle_x) in [("axis-aligned", 0.0, 0.0), ("rotated", 0.61, 0.37)] {
        let pts: Vec<Point3> = verts
            .iter()
            .map(|p| {
                let q = rotate(*p, angle_z, angle_x, [0.1, 0.2, 0.05]);
                Point3::new(q[0], q[1], q[2])
            })
            .collect();
        let tetra = with_cx(|cx| fs_mesh::delaunay(&pts, cx)).expect("delaunay");
        let mut incidence = vec![0usize; pts.len()];
        for tet in tetra.tets() {
            for &v in &tet {
                if (v as usize) < pts.len() {
                    incidence[v as usize] += 1;
                }
            }
        }
        let absent: Vec<usize> = (0..pts.len()).filter(|&i| incidence[i] == 0).collect();
        let audit = tetra.audit(true);
        eprintln!(
            "{label}: {} input vertices, {} tets, absent vertices {:?}; exact audit violations {}: {:?}",
            pts.len(),
            tetra.tets().len(),
            absent,
            audit.violations.len(),
            audit.violations.iter().take(3).collect::<Vec<_>>()
        );
        for &i in absent.iter().take(4) {
            eprintln!("  absent {i}: {:?}", verts[i]);
        }
        assert!(
            absent.is_empty(),
            "{label}: every input vertex must be a vertex of the Delaunay tetrahedralization; absent {absent:?}"
        );
    }
}

/// Minimal ASCII-STL reader for the tracked example shells (no parser crate
/// in this crate's dev-dependencies): vertices deduplicated by bits, one
/// triangle per facet, winding as written.
fn read_ascii_stl(path: &std::path::Path) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let text = std::fs::read_to_string(path).expect("tracked STL is readable");
    let mut b = Builder::new();
    let mut current: Vec<[f64; 3]> = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        if words.next() == Some("vertex") {
            let mut v = [0.0f64; 3];
            for k in 0..3 {
                v[k] = words
                    .next()
                    .and_then(|w| w.parse::<f64>().ok())
                    .expect("vertex coordinate");
            }
            current.push(v);
            if current.len() == 3 {
                let ids = [b.vid(current[0]), b.vid(current[1]), b.vid(current[2])];
                b.tris.push(ids);
                current.clear();
            }
        }
    }
    (b.verts, b.tris)
}

/// A vented enclosure: a box shell whose interior void reaches the outside
/// through a slot, so the flood must keep the void OUTSIDE the solid without
/// any of it being a sealed cavity, and every wall is a thin feature between
/// two constraint surfaces. MEASURED 2026-09-03: 188 facets recovered with a
/// single Steiner point, 1136 tets, 368 vertices, EXACT volume, no flat tet,
/// smallest dihedral 2.0°.
#[test]
fn a_vented_enclosure_volumetricizes_with_the_exact_volume() {
    let (verts, tris, expected, seed) = vented_enclosure();
    assert_eq!(tris.len(), 188, "the tracked coarse shell");
    let audited = solve_body(verts, tris, seed).expect("the vented enclosure volumetricizes");
    let volume = region_volume(&audited);
    assert!(
        ((volume - expected) / expected).abs() < 1e-9,
        "volume {volume} vs analytic {expected}"
    );
    let facets = audited.labeled().recovery().facets;
    assert_eq!(facets.recovered, 188, "{}", facets.to_json());
    let census = audited.labeled().quality();
    assert_eq!(
        (census.tets, census.vertices, census.flat_tets),
        (1136, 368, 0),
        "{}",
        census.to_json()
    );
    assert!(
        census.min_dihedral_deg > 1.0,
        "above the conduction floor: {}",
        census.to_json()
    );
    eprintln!(
        "vented enclosure: tets {} vertices {} min_dihedral {:.3} max_radius_edge {:.3}; recovery {}",
        census.tets,
        census.vertices,
        census.min_dihedral_deg,
        census.max_radius_edge,
        facets.to_json()
    );
}

/// The tracked heatsink shell (generated by `examples/heatsink-fan/
/// generate_heatsink_stl.py`, 108 facets, 52.8 cm³) volumetricizes with the
/// exact volume from its tracked bytes.
#[test]
fn the_tracked_heatsink_shell_volumetricizes_with_the_exact_volume() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/heatsink-fan");
    let expected = 0.080 * 0.060 * 0.005 + 4.0 * 0.006 * 0.060 * 0.020;
    let (verts, tris) = read_ascii_stl(&root.join("heatsink.stl"));
    assert_eq!(tris.len(), 108, "one closed 108-facet shell");
    let audited =
        solve_body(verts, tris, [0.04, 0.03, 0.0025]).expect("the tracked shell volumetricizes");
    let volume = region_volume(&audited);
    assert!(
        ((volume - expected) / expected).abs() < 1e-9,
        "volume {volume} vs analytic {expected}"
    );
    let census = audited.labeled().quality();
    assert_eq!(census.flat_tets, 0, "{}", census.to_json());
    eprintln!(
        "heatsink.stl: tets {} vertices {} min_dihedral {:.3} max_radius_edge {:.3}; recovery {}",
        census.tets,
        census.vertices,
        census.min_dihedral_deg,
        census.max_radius_edge,
        audited.labeled().recovery().facets.to_json()
    );
}

/// The rotated twin of the tracked shell (`generate_heatsink_stl.py OUT
/// --rotate 35 21 --shift 0.1 0.2 0.05`, tracked as `heatsink-rotated.stl`):
/// four fins, every facet oblique, round-trip-exact coordinates, the seed the
/// tracked `heatsink-fan-rotated.fsim` declares. MEASURED 2026-09-03 after the
/// fixes it forced (CONTRACT items 20–23): 377 tets, 154 vertices (98 Steiner
/// points), 108/108 facets, exact volume, no zero-volume tet left — the two
/// coplanar-cluster flats the flip repair could not clear go in two rounds
/// of Steiner perturbation, and the smallest dihedral is 2.74°. The counts
/// are pinned so a change in recovery is a visible event, not a silent drift.
#[test]
fn the_rotated_heatsink_shell_volumetricizes_with_the_exact_volume() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/heatsink-fan");
    let expected = 0.080 * 0.060 * 0.005 + 4.0 * 0.006 * 0.060 * 0.020;
    let (verts, tris) = read_ascii_stl(&root.join("heatsink-rotated.stl"));
    assert_eq!(tris.len(), 108, "one closed 108-facet shell");
    let seed = [0.1155587886810283, 0.2434655989354321, 0.06936274267667861];
    let audited = solve_body(verts, tris, seed).expect("the rotated shell volumetricizes");
    let volume = region_volume(&audited);
    assert!(
        ((volume - expected) / expected).abs() < 1e-9,
        "volume {volume} vs analytic {expected}"
    );
    let facets = audited.labeled().recovery().facets;
    assert_eq!(facets.recovered, 108, "{}", facets.to_json());
    let census = audited.labeled().quality();
    assert_eq!(
        (census.tets, census.vertices, census.flat_tets),
        (377, 154, 0),
        "{}",
        census.to_json()
    );
    assert!(
        census.min_dihedral_deg > 1.0,
        "above the conduction floor: {}",
        census.to_json()
    );
    assert_eq!(
        audited.labeled().flat_repair().perturbation_rounds,
        2,
        "two rounds of Steiner perturbation clear the remaining coplanar-cluster flats"
    );
    eprintln!(
        "heatsink-rotated.stl: tets {} vertices {} min_dihedral {:.3} max_radius_edge {:.3}; recovery {}; repair {}",
        census.tets,
        census.vertices,
        census.min_dihedral_deg,
        census.max_radius_edge,
        facets.to_json(),
        audited.labeled().flat_repair().to_json()
    );
}

/// A wall `thickness` thick whose surface is gridded in 5 mm squares.
fn gridded_wall(thickness: f64, ny: u32, nz: u32) -> Builder {
    let mut b = Builder::new();
    let at = |i: u32| 0.005 * f64::from(i);
    let (y1, z1) = (at(ny), at(nz));
    for i in 0..ny {
        let (a, c) = (at(i), at(i + 1));
        for (z, nz) in [(0.0, -1.0), (z1, 1.0)] {
            let quad = [
                [0.0, a, z],
                [thickness, a, z],
                [thickness, c, z],
                [0.0, c, z],
            ];
            b.quad(quad, [0.0, 0.0, nz]);
        }
        for j in 0..nz {
            let (d, e) = (at(j), at(j + 1));
            for (x, nx) in [(0.0, -1.0), (thickness, 1.0)] {
                b.quad([[x, a, d], [x, c, d], [x, c, e], [x, a, e]], [nx, 0.0, 0.0]);
            }
        }
    }
    for j in 0..nz {
        let (d, e) = (at(j), at(j + 1));
        for (y, ny) in [(0.0, -1.0), (y1, 1.0)] {
            let quad = [
                [0.0, y, d],
                [thickness, y, d],
                [thickness, y, e],
                [0.0, y, e],
            ];
            b.quad(quad, [0.0, ny, 0.0]);
        }
    }
    b
}

/// An ordinary part at an ordinary angle: a gridded wall, turned, at f64 and
/// at the f32 precision of an STL file. Every grid line is a row of points
/// nearly in line and every grid square has co-circular corners. MEASURED
/// 2026-12-22 over 168 walls at each precision: 49 and 4 could be solved on
/// before CONTRACT items 25 and 26, all of them after.
#[test]
fn a_gridded_wall_volumetricizes_at_any_angle() {
    for thickness in [0.0015, 0.006, 0.009] {
        for (ny, nz) in [(4, 3), (7, 5)] {
            for degrees in [0.0f64, 11.0, 31.0, 58.0] {
                for single in [false, true] {
                    let wall = gridded_wall(thickness, ny, nz);
                    let turn = |p: [f64; 3]| {
                        let q = rotate(
                            p,
                            degrees.to_radians(),
                            degrees.to_radians() / 2.0,
                            [0.0; 3],
                        );
                        if single {
                            q.map(|x| f64::from(x as f32))
                        } else {
                            q
                        }
                    };
                    let (y1, z1) = (0.005 * f64::from(ny), 0.005 * f64::from(nz));
                    let seed = turn([thickness / 2.0, y1 / 2.0 + 3e-4, z1 / 2.0 + 2e-4]);
                    let verts = wall.verts.iter().map(|p| turn(*p)).collect();
                    let name = format!("{thickness} m, {ny}x{nz}, {degrees} deg, single {single}");
                    let audited = solve_body(verts, wall.tris, seed)
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let expected = thickness * y1 * z1;
                    let tolerance = if single { 1e-5 } else { 1e-9 };
                    let volume = region_volume(&audited);
                    assert!(
                        ((volume - expected) / expected).abs() < tolerance,
                        "{name}: volume {volume} vs analytic {expected}"
                    );
                    let census = audited.labeled().quality();
                    assert!(
                        census.flat_tets == 0 && census.min_dihedral_deg >= 1.0,
                        "{name}: {}",
                        census.to_json()
                    );
                }
            }
        }
    }
}

/// `n` corners on a circle.
fn circle(radius: f64, n: u32) -> Vec<[f64; 2]> {
    (0..n)
        .map(|k| {
            let (sin, cos) = (f64::from(k) * std::f64::consts::TAU / f64::from(n)).sin_cos();
            [radius * cos, radius * sin]
        })
        .collect()
}

/// An upright prism over `outer`, with a hole of as many corners. The caps are
/// cut the way a file cuts them: from the first corner, or as a strip between
/// the two rings.
fn prism(outer: &[[f64; 2]], hole: Option<&[[f64; 2]]>, height: f64) -> Builder {
    let mut b = Builder::new();
    let n = outer.len();
    let up = |p: [f64; 2], z: f64| [p[0], p[1], z];
    for k in 0..n {
        let next = (k + 1) % n;
        for (ring, sign) in [(Some(outer), 1.0), (hole, -1.0)] {
            let Some(ring) = ring else { continue };
            let (p, q) = (ring[k], ring[next]);
            let away = [sign * (q[1] - p[1]), sign * (p[0] - q[0]), 0.0];
            b.quad([up(p, 0.0), up(q, 0.0), up(q, height), up(p, height)], away);
        }
        for (z, sign) in [(0.0, -1.0), (height, 1.0)] {
            if let Some(hole) = hole {
                let strip = [outer[k], outer[next], hole[next], hole[k]];
                b.quad(strip.map(|p| up(p, z)), [0.0, 0.0, sign]);
            } else if k > 0 && next > 0 {
                let ids = [outer[0], outer[k], outer[next]].map(|p| b.vid(up(p, z)));
                b.tris.push(if sign > 0.0 {
                    ids
                } else {
                    [ids[0], ids[2], ids[1]]
                });
            }
        }
    }
    b
}

/// The volume a closed outward surface encloses.
fn enclosed(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> f64 {
    let corner = |v: u32| sub(verts[v as usize], verts[0]);
    tris.iter()
        .map(|t| dot(corner(t[0]), cross(corner(t[1]), corner(t[2]))) / 6.0)
        .sum()
}

fn allowing_whole_walls(
    verts: Vec<[f64; 3]>,
    regions: Vec<RegionSpec>,
    patches: Vec<Vec<[u32; 3]>>,
) -> Result<fs_mesh::AuditedLabeledTetComplex, fs_mesh::VolumetricError> {
    let policy = VolumetricPolicy {
        length_unit: "m".to_string(),
        recovery: RecoveryOptions::default(),
        max_vertices: verts.len(),
        max_tets: 4_000_000,
        refinement: None,
    };
    let plc = UnverifiedPlc::new(verts, regions).allowing_whole_walls(patches);
    with_cx(|cx| volumetricize(plc, policy, cx))
}

fn solid(triangles: Vec<[u32; 3]>, seed: [f64; 3]) -> Vec<RegionSpec> {
    vec![RegionSpec {
        id: RegionId(1),
        kind: RegionKind::Solid,
        seed,
        triangles,
    }]
}

/// Pins, discs, tubes and drilled plates, straight and turned, at f64 and at
/// the f32 precision of an STL file, near the origin and half a metre away.
/// Recovering their own triangles splits the round faces again and again: only
/// the tube, straight and at f64, is meshed that way at any budget (CONTRACT
/// item 27).
#[test]
fn round_parts_volumetricize_at_any_angle() {
    // A square seen from its middle along 32 rays, so that its ring matches
    // the hole's.
    let square: Vec<[f64; 2]> = circle(0.02, 32)
        .into_iter()
        .map(|p| {
            let reach = p[0].abs().max(p[1].abs());
            [0.02 * p[0] / reach, 0.02 * p[1] / reach]
        })
        .collect();
    let (pin, disc) = (circle(0.005, 32), circle(0.02, 48));
    let (tube, bore) = (circle(0.010, 32), circle(0.007, 32));
    let parts = [
        ("pin", prism(&pin, None, 0.020), [0.0003, 0.0002, 0.009]),
        ("disc", prism(&disc, None, 0.003), [0.0003, 0.0002, 0.0014]),
        (
            "tube",
            prism(&tube, Some(&bore), 0.025),
            [0.0084, 0.0002, 0.011],
        ),
        (
            "plate",
            prism(&square, Some(&pin), 0.004),
            [0.012, 0.0011, 0.0017],
        ),
    ];
    for (part, body, seed) in &parts {
        let own = solve_body(body.verts.clone(), body.tris.clone(), *seed);
        assert_eq!(own.is_ok(), *part == "tube", "{part}: its own triangles");
        for (degrees, away) in [(0.0f64, 0.0), (31.0, 0.0), (58.0, 0.5)] {
            for single in [false, true] {
                let place = |p: [f64; 3]| {
                    let (a, b) = (degrees.to_radians(), degrees.to_radians() / 2.0);
                    let q = rotate(p, a, b, [away; 3]);
                    if single {
                        q.map(|x| f64::from(x as f32))
                    } else {
                        q
                    }
                };
                let name = format!("{part}, {degrees} deg, {away} m away, single {single}");
                let verts: Vec<[f64; 3]> = body.verts.iter().map(|p| place(*p)).collect();
                let expected = enclosed(&verts, &body.tris);
                let regions = solid(body.tris.clone(), place(*seed));
                let audited = allowing_whole_walls(verts, regions, Vec::new())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let census = audited.labeled().quality();
                assert!(
                    census.flat_tets == 0 && census.min_dihedral_deg >= 1.0,
                    "{name}: {}",
                    census.to_json()
                );
                let whole = audited.labeled().recovery().whole_walls;
                let whole = whole.unwrap_or_else(|| panic!("{name}: no whole walls"));
                // Only the rounding of the coordinates may be taken out.
                let rounding = f64::from(f32::EPSILON) * (away + 0.03);
                let allowed = if single { 4.0 * rounding } else { 0.0 };
                assert!(whole.largest_move <= allowed, "{name}: {}", whole.to_json());
                let volume = region_volume(&audited);
                let tolerance = if single { 1e-4 } else { 1e-9 };
                assert!(
                    ((volume - expected) / expected).abs() < tolerance,
                    "{name}: volume {volume} vs enclosed {expected}"
                );
                let bytes = audited.encode_bytes();
                let read = fs_mesh::AuditedLabeledTetComplex::decode_bytes(&bytes);
                assert_eq!(read.as_ref(), Ok(&audited), "{name}: read back");
            }
        }
    }
}

/// `body` with points `spacing` apart on its walls and inside.
fn points_apart(
    body: &Builder,
    seed: [f64; 3],
    spacing: f64,
) -> Result<fs_mesh::AuditedLabeledTetComplex, fs_mesh::VolumetricError> {
    let policy = VolumetricPolicy {
        length_unit: "m".to_string(),
        recovery: RecoveryOptions::default(),
        max_vertices: body.verts.len(),
        max_tets: 4_000_000,
        refinement: None,
    };
    let regions = solid(body.tris.clone(), seed);
    let plc = UnverifiedPlc::new(body.verts.clone(), regions).with_points_apart(spacing);
    with_cx(|cx| volumetricize(plc, policy, cx))
}

/// A strip 100 x 10 x 2 mm comes out of a CAD program as twelve triangles. With
/// points as far apart as the caller asks, no edge of the mesh is much longer,
/// no point is added closer, and the solid is the same one.
#[test]
fn points_lie_as_far_apart_as_asked() {
    let corners = [[0.0, 0.0], [0.1, 0.0], [0.1, 0.01], [0.0, 0.01]];
    let strip = prism(&corners, None, 0.002);
    let mesh = |spacing: f64| points_apart(&strip, [0.031, 0.0043, 0.0011], spacing);
    let mut counts = Vec::new();
    for spacing in [0.005, 0.0025] {
        let audited = mesh(spacing).unwrap_or_else(|error| panic!("{spacing}: {error}"));
        let labeled = audited.labeled();
        let census = labeled.quality();
        assert!(
            census.flat_tets == 0 && census.min_dihedral_deg >= 1.0,
            "{spacing}: {}",
            census.to_json()
        );
        assert!((region_volume(&audited) / 2e-6 - 1.0).abs() < 1e-9);
        let at = labeled.positions();
        let longest = labeled
            .tets()
            .iter()
            .flat_map(|t| [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]].map(|e| e.map(|k| t[k])))
            .map(|[a, b]| sub(at[a as usize], at[b as usize]))
            .map(|side| dot(side, side).sqrt())
            .fold(0.0, f64::max);
        assert!(
            longest > spacing && longest < 2.5 * spacing,
            "{spacing}: {longest}"
        );
        counts.push(census.vertices);
    }
    // 2,440 mm^2 of surface at one point per 0.866 spacings squared.
    assert!(
        (60..=250).contains(&counts[0]) && counts[1] > 2 * counts[0],
        "{counts:?}"
    );
    for wrong in [0.0, -0.001, f64::NAN, 1e-7] {
        assert!(mesh(wrong).is_err(), "{wrong}");
    }
}

/// Corners of a quarter circle around `middle`, in `strips` steps of equal
/// angle from `degrees`; against the clock where `turn` is 1, with it for -1.
fn quarter(middle: [f64; 2], radius: f64, degrees: f64, turn: f64, strips: u32) -> Vec<[f64; 2]> {
    (0..=strips)
        .map(|k| {
            let angle = degrees + turn * 90.0 * f64::from(k) / f64::from(strips);
            let (sin, cos) = angle.to_radians().sin_cos();
            [middle[0] + radius * cos, middle[1] + radius * sin]
        })
        .collect()
}

/// A bracket with an L profile of two legs and a fillet in its inner corner.
/// The fillet is `strips` flat strips from end to end. Its first rim has a
/// corner part of the way along, as where a CAD program divides one of the two
/// faces and not the other.
fn bracket([leg, thick, long, radius]: [f64; 4], strips: u32) -> Builder {
    let inner = thick + radius;
    let mut outline = vec![[0.0, 0.0], [leg, 0.0], [leg, thick]];
    outline.extend(quarter([inner, inner], radius, 270.0, -1.0, strips));
    outline.extend([[thick, leg], [0.0, leg]]);
    let mut body = prism(&outline, None, long);
    let [u, v, half] = [0.0, long, 0.37 * long].map(|z| {
        let [x, y] = outline[3];
        body.vid([x, y, z])
    });
    let cut = |t: [u32; 3]| {
        let with = |old: u32| t.map(|corner| if corner == old { half } else { corner });
        if t.contains(&u) && t.contains(&v) {
            vec![with(u), with(v)]
        } else {
            vec![t]
        }
    };
    body.tris = body.tris.iter().copied().flat_map(cut).collect();
    body
}

/// Meshes `body` at `spacing` and at two thirds of it. Both meshes fill it
/// exactly and have no tet with a dihedral below `thinnest_deg`. Returns the
/// number of tets at `spacing`.
fn fills_exactly(body: &Builder, seed: [f64; 3], spacing: f64, thinnest_deg: f64) -> usize {
    let expected = enclosed(&body.verts, &body.tris);
    let [tets, _] = [spacing, spacing / 1.5].map(|spacing| {
        let audited =
            points_apart(body, seed, spacing).unwrap_or_else(|error| panic!("{spacing}: {error}"));
        let census = audited.labeled().quality();
        assert!(
            census.flat_tets == 0 && census.min_dihedral_deg >= thinnest_deg,
            "{spacing}: {}",
            census.to_json()
        );
        let volume = region_volume(&audited);
        assert!(
            ((volume - expected) / expected).abs() < 1e-9,
            "{spacing}: volume {volume} vs enclosed {expected}"
        );
        census.tets
    });
    tets
}

/// Strips 0.1 mm wide and 40 mm long, with points 3.5 mm apart (CONTRACT item
/// 30).
#[test]
fn a_bracket_with_a_small_fillet_volumetricizes() {
    let body = bracket([0.020, 0.004, 0.040, 0.0004], 6);
    fills_exactly(&body, [0.0021, 0.0083, 0.0171], 0.0035, 1.0);
}

/// Twice as many strips, so that each has more neighbours to disturb.
#[test]
fn a_bracket_with_a_finely_divided_fillet_volumetricizes() {
    let body = bracket([0.030, 0.005, 0.050, 0.001], 12);
    fills_exactly(&body, [0.0026, 0.0123, 0.0211], 0.00475, 1.0);
}

/// The points on the parallel edges of rounded corners, evenly spaced, lie on
/// circles across the bar, and tets between them have no volume. The search for
/// a spacing without them ended at about a third of this one, with 29,310 tets.
/// Strips 0.09 mm wide between points 6 mm apart still leave thin tets, but none
/// is flat (CONTRACT item 30).
#[test]
fn a_bar_with_rounded_edges_volumetricizes() {
    let (wide, high, radius) = (0.060, 0.010, 0.0003);
    let outline: Vec<[f64; 2]> = [
        ([wide - radius, radius], 270.0),
        ([wide - radius, high - radius], 0.0),
        ([radius, high - radius], 90.0),
        ([radius, radius], 180.0),
    ]
    .into_iter()
    .flat_map(|(middle, degrees)| quarter(middle, radius, degrees, 1.0, 5))
    .collect();
    let body = prism(&outline, None, 0.060);
    let tets = fills_exactly(&body, [0.0271, 0.0047, 0.0283], 0.0061, 1e-3);
    assert!(tets < 5_000, "{tets} tets: a finer spacing than asked");
}

/// A surface the caller addresses keeps its exact area when the flat face it
/// is part of is recovered whole.
#[test]
fn a_patch_of_a_round_face_keeps_its_area() {
    let body = prism(&circle(0.005, 32), None, 0.020);
    let area = |verts: &[[f64; 3]], t: [u32; 3]| {
        let [a, b, c] = t.map(|v| verts[v as usize]);
        let n = cross(sub(b, a), sub(c, a));
        0.5 * dot(n, n).sqrt()
    };
    let on_top = |t: &[u32; 3]| t.iter().all(|&v| body.verts[v as usize][2] > 0.019);
    let mut patch: Vec<[u32; 3]> = body.tris.iter().copied().filter(on_top).collect();
    patch.truncate(9);
    let expected: f64 = patch.iter().map(|t| area(&body.verts, *t)).sum();
    let sorted = |mut t: [u32; 3]| {
        t.sort_unstable();
        t
    };
    let mut table: Vec<[u32; 3]> = body.tris.iter().map(|t| sorted(*t)).collect();
    table.sort_unstable();
    let patch_ids: Vec<u32> = (0u32..)
        .zip(&table)
        .filter(|(_, t)| patch.iter().any(|p| sorted(*p) == **t))
        .map(|(id, _)| id)
        .collect();
    let regions = solid(body.tris.clone(), [0.0003, 0.0002, 0.009]);
    let audited = allowing_whole_walls(body.verts.clone(), regions, vec![patch])
        .expect("a pin with a patch on its end volumetricizes");
    let labeled = audited.labeled();
    assert!(labeled.recovery().whole_walls.is_some());
    let got: f64 = labeled
        .source_faces()
        .iter()
        .filter(|(_, facet)| patch_ids.contains(facet))
        .map(|(face, _)| area(labeled.positions(), *face))
        .sum();
    assert!(
        ((got - expected) / expected).abs() < 1e-9,
        "{got} vs {expected}"
    );
}

/// A round cavity closed in a block. Its volume is not part of the solid, and
/// its walls get points like the block's own.
#[test]
fn a_block_around_a_round_cavity_volumetricizes() {
    let corners = [
        [-0.015, -0.015],
        [0.015, -0.015],
        [0.015, 0.015],
        [-0.015, 0.015],
    ];
    let block = prism(&corners, None, 0.020);
    let inner = prism(&circle(0.010, 24), None, 0.010);
    let mut verts = block.verts.clone();
    let base = u32::try_from(verts.len()).expect("vertex count");
    verts.extend(inner.verts.iter().map(|p| [p[0], p[1], p[2] + 0.005]));
    let wall: Vec<[u32; 3]> = inner.tris.iter().map(|t| t.map(|v| v + base)).collect();
    let mut surface = block.tris.clone();
    surface.extend(wall.iter().map(|t| [t[0], t[2], t[1]]));
    let mut regions = solid(surface, [0.0131, 0.0002, 0.009]);
    regions.push(RegionSpec {
        id: RegionId(2),
        kind: RegionKind::Cavity,
        seed: [0.0003, 0.0002, 0.009],
        triangles: wall,
    });
    let audited = allowing_whole_walls(verts, regions, Vec::new())
        .expect("a block with a round cavity volumetricizes");
    let expected = enclosed(&block.verts, &block.tris) - enclosed(&inner.verts, &inner.tris);
    let volume = region_volume(&audited);
    assert!(
        ((volume - expected) / expected).abs() < 1e-9,
        "{volume} vs {expected}"
    );
    let census = audited.labeled().quality();
    assert!(census.min_dihedral_deg >= 1.0, "{}", census.to_json());
    assert!(audited.labeled().recovery().whole_walls.is_some());
}

/// Allowing whole walls changes nothing for a body whose own triangles can be
/// recovered.
#[test]
fn a_body_meshed_by_its_own_triangles_keeps_its_mesh() {
    let (verts, tris) = comb(2);
    let seed = [0.04, 0.03, 0.0025];
    let own = solve_body(verts.clone(), tris.clone(), seed).expect("the comb volumetricizes");
    let allowed = allowing_whole_walls(verts, solid(tris, seed), Vec::new());
    let allowed = allowed.expect("the comb still volumetricizes");
    assert_eq!(allowed.encode_bytes(), own.encode_bytes());
}

#[test]
fn plate_with_through_hole_top_and_bottom_recover_as_holed_polygonal_facets() {
    use fs_geom::Point3;
    let (verts, _, _, _) = plate_with_hole();
    let pts: Vec<Point3> = verts
        .iter()
        .map(|p| Point3::new(p[0], p[1], p[2]))
        .collect();
    let (x, y, z) = (0.080, 0.060, 0.005);
    let (hx0, hx1, hy0, hy1) = (0.030, 0.050, 0.020, 0.040);
    let vid = |q: [f64; 3]| -> u32 {
        u32::try_from(
            verts
                .iter()
                .position(|v| v == &q)
                .expect("plate vertex exists"),
        )
        .expect("u32")
    };
    let bot = fs_mesh::PolygonalFacet::with_holes(
        vec![
            vid([0.0, 0.0, 0.0]),
            vid([x, 0.0, 0.0]),
            vid([x, y, 0.0]),
            vid([0.0, y, 0.0]),
        ],
        vec![vec![
            vid([hx0, hy0, 0.0]),
            vid([hx1, hy0, 0.0]),
            vid([hx1, hy1, 0.0]),
            vid([hx0, hy1, 0.0]),
        ]],
    );
    let top = fs_mesh::PolygonalFacet::with_holes(
        vec![
            vid([0.0, 0.0, z]),
            vid([x, 0.0, z]),
            vid([x, y, z]),
            vid([0.0, y, z]),
        ],
        vec![vec![
            vid([hx0, hy0, z]),
            vid([hx1, hy0, z]),
            vid([hx1, hy1, z]),
            vid([hx0, hy1, z]),
        ]],
    );
    let mut segs = Vec::new();
    for f in [&bot, &top] {
        for i in 0..4 {
            segs.push([f.outer[i], f.outer[(i + 1) % 4]]);
            segs.push([f.holes[0][i], f.holes[0][(i + 1) % 4]]);
        }
    }
    with_cx(|cx| {
        let mut t = fs_mesh::delaunay(&pts, cx).expect("delaunay");
        let (sstats, _) =
            fs_mesh::recover_segments(&mut t, &segs, fs_mesh::RecoveryOptions::default(), cx)
                .expect("segments");
        assert_eq!(sstats.unrecovered, 0);
        let (fstats, fcorr) = fs_mesh::recover_polygonal_facets(
            &mut t,
            &[bot, top],
            fs_mesh::RecoveryOptions::default(),
            cx,
        )
        .expect("holed facets");
        assert_eq!(fstats.recovered, 2);
        assert_eq!(fstats.unrecovered, 0);
        assert!(!fcorr.rows.is_empty());
        assert!(t.audit(true).clean());
    });
}

fn rectangle(x: [f64; 2], y: [f64; 2]) -> Vec<[f64; 2]> {
    vec![[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]]
}

/// Upright prisms `(outline, bottom, height)` as separate files give them:
/// corners at the same place are one vertex, and every body has triangles of
/// its own.
fn standing(parts: &[(&[[f64; 2]], f64, f64)]) -> (Vec<[f64; 3]>, Vec<RegionSpec>) {
    let mut all = Builder::new();
    let mut regions = Vec::new();
    for (index, &(outline, bottom, height)) in parts.iter().enumerate() {
        let body = prism(outline, None, height);
        let place = |p: &[f64; 3]| all.vid([p[0], p[1], p[2] + bottom]);
        let ids: Vec<u32> = body.verts.iter().map(place).collect();
        let corners = outline.len() as f64;
        let middle = [0, 1].map(|k| outline.iter().map(|p| p[k]).sum::<f64>() / corners);
        regions.push(RegionSpec {
            id: RegionId(u32::try_from(index).expect("few bodies") + 1),
            kind: RegionKind::Solid,
            seed: [middle[0] + 3e-4, middle[1] + 2e-4, bottom + 0.45 * height],
            triangles: body
                .tris
                .iter()
                .map(|t| t.map(|v| ids[v as usize]))
                .collect(),
        });
    }
    (all.verts, regions)
}

fn surface(verts: &[[f64; 3]], tris: &[[u32; 3]]) -> f64 {
    let area = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|v| verts[v as usize]);
        let n = cross(sub(b, a), sub(c, a));
        dot(n, n).sqrt() / 2.0
    };
    tris.iter().map(area).sum()
}

/// The area two bodies have as the same facets.
fn shared(verts: &[[f64; 3]], a: &RegionSpec, b: &RegionSpec) -> f64 {
    let key = |mut t: [u32; 3]| {
        t.sort_unstable();
        t
    };
    let theirs: BTreeSet<_> = b.triangles.iter().copied().map(key).collect();
    let mut both = a.triangles.clone();
    both.retain(|&t| theirs.contains(&key(t)));
    surface(verts, &both)
}

/// The area of a convex outline inside a rectangle, by cutting the outline
/// along the four sides.
fn covered(outline: &[[f64; 2]], x: [f64; 2], y: [f64; 2]) -> f64 {
    let mut rest = outline.to_vec();
    for (axis, limit, sign) in [
        (0, x[0], 1.0),
        (0, x[1], -1.0),
        (1, y[0], 1.0),
        (1, y[1], -1.0),
    ] {
        let within = |p: [f64; 2]| sign * (p[axis] - limit);
        let mut kept = Vec::new();
        for k in 0..rest.len() {
            let (p, q) = (rest[k], rest[(k + 1) % rest.len()]);
            let (a, b) = (within(p), within(q));
            if a >= 0.0 {
                kept.push(p);
            }
            if (a > 0.0 && b < 0.0) || (a < 0.0 && b > 0.0) {
                let t = a / (a - b);
                kept.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
        rest = kept;
    }
    let next = |k: usize| rest[(k + 1) % rest.len()];
    let twice = |(k, p): (usize, &[f64; 2])| p[0] * next(k)[1] - p[1] * next(k)[0];
    rest.iter().enumerate().map(twice).sum::<f64>() / 2.0
}

type Measure = fn(&[[f64; 3]], &[[u32; 3]]) -> f64;

/// The bodies after the cut, each checked against itself before: a closed
/// surface around the same volume, with the same area.
fn matched(
    verts: &[[f64; 3]],
    regions: &[RegionSpec],
    joined: &[(u32, u32)],
    name: &str,
) -> (Vec<[f64; 3]>, Vec<RegionSpec>) {
    matched_to(1e-12, verts, regions, joined, name)
}

/// `matched`, with volume and area kept to a part in `1 / within`.
fn matched_to(
    within: f64,
    verts: &[[f64; 3]],
    regions: &[RegionSpec],
    joined: &[(u32, u32)],
    name: &str,
) -> (Vec<[f64; 3]>, Vec<RegionSpec>) {
    let joined: Vec<_> = joined
        .iter()
        .map(|&(a, b)| (RegionId(a), RegionId(b)))
        .collect();
    let cut = with_cx(|cx| match_joined_faces(verts, regions, &[], &joined, cx))
        .expect("nothing cancels it");
    assert!(!cut.is_empty(), "{name}: nothing was cut");
    let mut all = verts.to_vec();
    all.extend(&cut.crossings);
    let mut after = regions.to_vec();
    for (region, old) in after.iter_mut().zip(regions) {
        region.triangles = cut.surface(region.id, &old.triangles);
        let sides = |t: &[u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        let listed: Vec<(u32, u32)> = region.triangles.iter().flat_map(sides).collect();
        let once: BTreeSet<(u32, u32)> = listed.iter().copied().collect();
        assert_eq!(listed.len(), once.len(), "{name}: a side used twice");
        assert!(
            once.iter().all(|&(u, v)| once.contains(&(v, u))),
            "{name}: body {:?} is open",
            region.id
        );
        let measures: [(&str, Measure); 2] = [("volume", enclosed), ("surface", surface)];
        for (what, measure) in measures {
            let before = measure(verts, &old.triangles);
            let now = measure(&all, &region.triangles);
            assert!(
                (now / before - 1.0).abs() < within,
                "{name}: {what} of {:?} was {before}, is {now}",
                region.id
            );
        }
    }
    (all, after)
}

/// G0. However a part lies on a board, both get the covered area as the same
/// facets, and nothing else, and the pair can be meshed.
#[test]
fn bodies_that_touch_share_exactly_the_covered_area() {
    let (x, y) = ([0.0, 0.06], [0.0, 0.04]);
    let board = rectangle(x, y);
    // Starting at another corner turns the diagonals of its two faces.
    let mut turned = board.clone();
    turned.rotate_left(1);
    let round = |at: [f64; 2]| -> Vec<[f64; 2]> {
        let there = |p: [f64; 2]| [p[0] + at[0], p[1] + at[1]];
        circle(0.008, 24).into_iter().map(there).collect()
    };
    for (name, part) in [
        ("inside", rectangle([0.02, 0.04], [0.0125, 0.0275])),
        ("along an edge", rectangle([0.0, 0.02], [0.0125, 0.0275])),
        ("in a corner", rectangle([0.0, 0.02], [0.0, 0.015])),
        ("from edge to edge", rectangle([0.02, 0.04], [0.0, 0.04])),
        ("the same outline", turned),
        ("over an edge", rectangle([-0.01, 0.02], [0.0125, 0.0275])),
        ("over a corner", rectangle([0.045, 0.07], [0.025, 0.05])),
        ("over all edges", rectangle([-0.01, 0.07], [-0.01, 0.05])),
        ("over two edges", rectangle([0.02, 0.03], [-0.01, 0.05])),
        ("round, inside", round([0.031, 0.021])),
        ("round, over an edge", round([0.0575, 0.021])),
    ] {
        let (verts, regions) = standing(&[(&board, 0.0, 0.002), (&part, 0.002, 0.003)]);
        let (verts, regions) = matched(&verts, &regions, &[(1, 2)], name);
        let area = shared(&verts, &regions[0], &regions[1]);
        let expected = covered(&part, x, y);
        assert!(
            (area / expected - 1.0).abs() < 1e-12,
            "{name}: {area} m2 in common, by the outlines {expected}"
        );
        let volumes: f64 = regions
            .iter()
            .map(|region| enclosed(&verts, &region.triangles))
            .sum();
        let audited = allowing_whole_walls(verts, regions, Vec::new())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let volume = region_volume(&audited);
        assert!((volume / volumes - 1.0).abs() < 1e-9, "{name}: {volume}");
    }
}

/// G0. Files hold coordinates in single precision, so the corner of a part that
/// ends flush with a board is hardly ever on the board's edge. Less than that
/// rounding off, it counts as on it: the edge goes through the corner, and the
/// pair can be meshed.
#[test]
fn a_corner_just_off_an_edge_is_on_it() {
    let board = rectangle([0.0, 0.06], [0.0, 0.04]);
    for off in [1e-10, -1e-10, 2e-9] {
        let part = rectangle([off, 0.02], [0.0125, 0.0275]);
        let (verts, regions) = standing(&[(&board, 0.0, 0.002), (&part, 0.002, 0.003)]);
        let (verts, regions) = matched_to(5e-8, &verts, &regions, &[(1, 2)], "nearly flush");
        let area = shared(&verts, &regions[0], &regions[1]);
        let expected = (0.02 - off) * 0.015;
        assert!(
            (area / expected - 1.0).abs() < 1e-12,
            "{off}: {area} m2 in common, the part has {expected}"
        );
        let volumes: f64 = regions
            .iter()
            .map(|region| enclosed(&verts, &region.triangles))
            .sum();
        let audited = allowing_whole_walls(verts, regions, Vec::new())
            .unwrap_or_else(|error| panic!("{off}: {error}"));
        let volume = region_volume(&audited);
        assert!((volume / volumes - 1.0).abs() < 5e-8, "{off}: {volume}");
    }
}

/// G0. A face carries any number of joints, and what two bodies already share
/// stays shared when a third one's outline ends on it.
#[test]
fn one_face_carries_several_joints() {
    let board = rectangle([0.0, 0.06], [0.0, 0.04]);
    let left = rectangle([0.01, 0.022], [0.0125, 0.0275]);
    let right = rectangle([0.022, 0.05], [0.0125, 0.0275]);
    let lid = rectangle([0.005, 0.055], [0.01, 0.03]);
    let (verts, regions) = standing(&[
        (&board, 0.0, 0.002),
        (&left, 0.002, 0.003),
        (&right, 0.002, 0.003),
        (&lid, 0.005, 0.001),
    ]);
    let joints = [(1, 2), (1, 3), (2, 3), (4, 2), (3, 4)];
    let (verts, regions) = matched(&verts, &regions, &joints, "two chips under a lid");
    let common = |a: usize, b: usize| shared(&verts, &regions[a - 1], &regions[b - 1]);
    for (a, b, expected) in [
        (1, 2, 0.012 * 0.015),
        (1, 3, 0.028 * 0.015),
        (2, 3, 0.003 * 0.015),
        (2, 4, 0.012 * 0.015),
        (3, 4, 0.028 * 0.015),
        (1, 4, 0.0),
    ] {
        assert!((common(a, b) - expected).abs() < 1e-15, "{a} and {b}");
    }

    let beside = rectangle([0.06, 0.12], [0.0, 0.04]);
    let across = rectangle([0.05, 0.07], [0.0125, 0.0275]);
    let (verts, regions) = standing(&[
        (&board, 0.0, 0.002),
        (&beside, 0.0, 0.002),
        (&across, 0.002, 0.003),
    ]);
    let (verts, regions) = matched(&verts, &regions, &[(1, 2)], "two boards");
    let (verts, regions) = matched(&verts, &regions, &[(1, 3), (2, 3)], "a chip on both");
    let common = |a: usize, b: usize| shared(&verts, &regions[a - 1], &regions[b - 1]);
    for (a, b, expected) in [
        (1, 2, 0.04 * 0.002),
        (1, 3, 0.01 * 0.015),
        (2, 3, 0.01 * 0.015),
    ] {
        assert!((common(a, b) - expected).abs() < 1e-15, "{a} and {b}");
    }
}

/// G0. The part of a face that a caller addresses as one surface keeps its
/// area when the common part lies across its edge.
#[test]
fn a_patch_keeps_its_area_when_its_face_is_cut() {
    let board = rectangle([0.0, 0.06], [0.0, 0.04]);
    let part = rectangle([0.045, 0.07], [0.025, 0.05]);
    let (verts, regions) = standing(&[(&board, 0.0, 0.002), (&part, 0.002, 0.003)]);
    let on_top = |t: &&[u32; 3]| t.iter().all(|&v| verts[v as usize][2] == 0.002);
    let halves: Vec<Vec<[u32; 3]>> = regions[0]
        .triangles
        .iter()
        .filter(on_top)
        .map(|&triangle| vec![triangle])
        .collect();
    assert_eq!(halves.len(), 2);
    let joined = [(RegionId(1), RegionId(2))];
    let cut = with_cx(|cx| match_joined_faces(&verts, &regions, &halves, &joined, cx))
        .expect("nothing cancels it");
    let mut all = verts.clone();
    all.extend(&cut.crossings);
    let body = cut.surface(RegionId(1), &regions[0].triangles);
    let mut pieces = 0;
    for half in &halves {
        let now = cut.patch(half);
        pieces += now.len();
        assert!(now.iter().all(|triangle| body.contains(triangle)));
        assert!((surface(&all, &now) / 0.0012 - 1.0).abs() < 1e-12);
    }
    assert!(pieces > 2, "neither half is cut");
    // A list that names the whole body is the body.
    assert_eq!(cut.patch(&regions[0].triangles), body);
}

/// G0. Nothing is cut without a joint, across a gap, along a mere edge, where
/// the facets already match, or where two corners miss each other by less than
/// the coordinates of a file can tell.
#[test]
fn faces_that_do_not_touch_or_already_match_stay_as_they_are() {
    let board = rectangle([0.0, 0.06], [0.0, 0.04]);
    let inside = rectangle([0.02, 0.04], [0.0125, 0.0275]);
    let beside = rectangle([0.06, 0.08], [0.0, 0.04]);
    let nearly = rectangle([1e-10, 0.02], [1e-10, 0.015]);
    let joint = [(RegionId(1), RegionId(2))];
    for (name, part, bottom, joined) in [
        ("no joint", &inside, 0.002, &joint[..0]),
        ("a gap", &inside, 0.002 + 1e-9, &joint[..]),
        ("one edge", &beside, 0.002, &joint[..]),
        ("the same facets", &board, 0.002, &joint[..]),
        ("nearly in the corner", &nearly, 0.002, &joint[..]),
    ] {
        let (verts, regions) = standing(&[(&board, 0.0, 0.002), (part, bottom, 0.003)]);
        let cut = with_cx(|cx| match_joined_faces(&verts, &regions, &[], joined, cx));
        assert!(cut.expect("nothing cancels it").is_empty(), "{name}");
    }
    let (verts, regions) = standing(&[(&board, 0.0, 0.002), (&inside, 0.002, 0.003)]);
    let (verts, regions) = matched(&verts, &regions, &[(1, 2)], "once");
    let again = with_cx(|cx| match_joined_faces(&verts, &regions, &[], &joint, cx));
    assert!(again.expect("nothing cancels it").is_empty(), "twice");
}
