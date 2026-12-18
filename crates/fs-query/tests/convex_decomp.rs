//! Gauntlet G0–G5 conformance battery for cancellation-free `MeshMoments`,
//! scale-normalized `ConvexHull::from_points_scale_normalized`, and
//! concavity-preserving `decompose_concave_mesh` (bead
//! `frankensim-physika-uplift-root-0vyf4.3`).

use asupersync::types::Budget;
use fs_evidence::NumericalKind;
use fs_exec::{CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::Point3;
use fs_query::hull::{ConvexHull, HullError};
use fs_query::{
    DecompBudget, DecompConfig, DecompError, DecomposedSolid, DecompositionSurfaceFallback,
    MeshMoments, OrientationPolicy, decompose_concave_indexed, decompose_concave_mesh,
    shell_winding_det,
};
use fs_rep_mesh::{Soup, winding_exact};
use std::f64::consts::PI;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x03C0_DE03,
                kernel_id: 3,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn with_cancelled_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    gate.request();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0x03C0_DE04,
                kernel_id: 4,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn to_soup(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Soup {
    Soup {
        positions: positions
            .iter()
            .map(|&p| Point3::new(p[0], p[1], p[2]))
            .collect(),
        triangles: triangles.to_vec(),
    }
}

fn box_mesh(min: [f64; 3], max: [f64; 3], flip: bool) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let [x0, y0, z0] = min;
    let [x1, y1, z1] = max;
    let pos = vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let raw = [
        [0u32, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let tris = raw
        .into_iter()
        .map(|[a, b, c]| if flip { [a, c, b] } else { [a, b, c] })
        .collect();
    (pos, tris)
}

fn append_mesh(
    dst_pos: &mut Vec<[f64; 3]>,
    dst_tris: &mut Vec<[u32; 3]>,
    src_pos: &[[f64; 3]],
    src_tris: &[[u32; 3]],
) {
    let base = dst_pos.len() as u32;
    dst_pos.extend_from_slice(src_pos);
    for &[a, b, c] in src_tris {
        dst_tris.push([a + base, b + base, c + base]);
    }
}

fn extrude_polygon(
    ring: &[[f64; 2]],
    cap_tris_ccw: &[[u32; 3]],
    z0: f64,
    z1: f64,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let n = ring.len() as u32;
    let mut pos = Vec::with_capacity(ring.len() * 2);
    for &[x, y] in ring {
        pos.push([x, y, z0]);
    }
    for &[x, y] in ring {
        pos.push([x, y, z1]);
    }
    let mut tris = Vec::with_capacity(cap_tris_ccw.len() * 2 + ring.len() * 2);
    // Bottom cap (-z, reversed CW).
    for &[a, b, c] in cap_tris_ccw {
        tris.push([a, c, b]);
    }
    // Top cap (+z, CCW).
    for &[a, b, c] in cap_tris_ccw {
        tris.push([a + n, b + n, c + n]);
    }
    // Side walls around the CCW perimeter ring.
    for i in 0..n {
        let j = (i + 1) % n;
        tris.push([i, j, j + n]);
        tris.push([i, j + n, i + n]);
    }
    (pos, tris)
}

fn extrude_star_polygon(ring: &[[f64; 2]], z0: f64, z1: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let n = ring.len() as u32;
    let mut pos = Vec::with_capacity(ring.len() * 2 + 2);
    for &[x, y] in ring {
        pos.push([x, y, z0]);
    }
    for &[x, y] in ring {
        pos.push([x, y, z1]);
    }
    let c_bot = 2 * n;
    let c_top = 2 * n + 1;
    pos.push([0.0, 0.0, z0]);
    pos.push([0.0, 0.0, z1]);

    let mut tris = Vec::with_capacity(ring.len() * 4);
    for i in 0..n {
        let j = (i + 1) % n;
        // Bottom fan (-z).
        tris.push([c_bot, j, i]);
        // Top fan (+z).
        tris.push([c_top, i + n, j + n]);
        // Side quad.
        tris.push([i, j, j + n]);
        tris.push([i, j + n, i + n]);
    }
    (pos, tris)
}

fn l_bracket_mesh() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let ring = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.3],
        [0.3, 0.3],
        [0.3, 1.0],
        [0.0, 1.0],
    ];
    let caps = [[0u32, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
    extrude_polygon(&ring, &caps, 0.0, 0.2)
}

fn c_channel_mesh() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let ring = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.2],
        [0.2, 0.2],
        [0.2, 0.8],
        [1.0, 0.8],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    let caps = [
        [0u32, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 7],
        [7, 4, 5],
        [7, 5, 6],
    ];
    extrude_polygon(&ring, &caps, 0.0, 0.5)
}

fn spur_gear_12_mesh(r_root: f64, r_tip: f64, half_h: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let teeth = 12usize;
    let step = 2.0 * PI / (teeth as f64);
    let mut ring = Vec::with_capacity(teeth * 5);
    for k in 0..teeth {
        let base = (k as f64) * step;
        let pts = [
            (base + 0.00 * step, r_root),
            (base + 0.30 * step, r_root),
            (base + 0.40 * step, r_tip),
            (base + 0.70 * step, r_tip),
            (base + 0.80 * step, r_root),
        ];
        for (theta, r) in pts {
            let (s, c) = fs_math::det::sin_cos(theta);
            ring.push([r * c, r * s]);
        }
    }
    extrude_star_polygon(&ring, -half_h, half_h)
}

fn escapement_wheel_mesh(
    notches: usize,
    r_root: f64,
    r_tip: f64,
    half_h: f64,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let step = 2.0 * PI / (notches as f64);
    let mut ring = Vec::with_capacity(notches * 4);
    for k in 0..notches {
        let base = (k as f64) * step;
        let pts = [
            (base + 0.00 * step, r_root),
            (base + 0.35 * step, r_root),
            (base + 0.42 * step, r_tip),
            (base + 0.88 * step, r_tip * 0.92),
        ];
        for (theta, r) in pts {
            let (s, c) = fs_math::det::sin_cos(theta);
            ring.push([r * c, r * s]);
        }
    }
    extrude_star_polygon(&ring, -half_h, half_h)
}

fn hollow_cylinder_mesh(
    r_out: f64,
    r_in: f64,
    z0: f64,
    z1: f64,
    segments: usize,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let n = segments as u32;
    let mut pos = Vec::with_capacity(segments * 4);
    for ring_idx in 0..4 {
        let (r, z) = match ring_idx {
            0 => (r_out, z0),
            1 => (r_out, z1),
            2 => (r_in, z0),
            _ => (r_in, z1),
        };
        for i in 0..segments {
            let theta = 2.0 * PI * (i as f64) / (segments as f64);
            let (s, c) = fs_math::det::sin_cos(theta);
            pos.push([r * c, r * s, z]);
        }
    }
    let ob = 0;
    let ot = n;
    let ib = 2 * n;
    let it = 3 * n;
    let mut tris = Vec::with_capacity(segments * 8);
    for i in 0..n {
        let j = (i + 1) % n;
        // Outer wall (+r).
        tris.push([ob + i, ob + j, ot + j]);
        tris.push([ob + i, ot + j, ot + i]);
        // Inner bore wall (-r).
        tris.push([ib + j, ib + i, it + i]);
        tris.push([ib + j, it + i, it + j]);
        // Top annulus (+z).
        tris.push([ot + i, ot + j, it + j]);
        tris.push([ot + i, it + j, it + i]);
        // Bottom annulus (-z).
        tris.push([ob + j, ob + i, ib + i]);
        tris.push([ob + j, ib + i, ib + j]);
    }
    (pos, tris)
}

fn concave_crater_mesh(grid_n: usize, r_crater: f64, slab_h: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let m = grid_n + 1;
    let mut pos = Vec::with_capacity(2 * m * m);
    for iy in 0..m {
        let y = -1.0 + 2.0 * (iy as f64) / (grid_n as f64);
        for ix in 0..m {
            let x = -1.0 + 2.0 * (ix as f64) / (grid_n as f64);
            pos.push([x, y, 0.0]);
        }
    }
    for iy in 0..m {
        let y = -1.0 + 2.0 * (iy as f64) / (grid_n as f64);
        for ix in 0..m {
            let x = -1.0 + 2.0 * (ix as f64) / (grid_n as f64);
            let r2 = x * x + y * y;
            let z = if r2 < r_crater * r_crater {
                slab_h - (r_crater * r_crater - r2).sqrt()
            } else {
                slab_h
            };
            pos.push([x, y, z]);
        }
    }
    let top_off = (m * m) as u32;
    let idx = |ix: usize, iy: usize| -> u32 { (iy * m + ix) as u32 };
    let mut tris = Vec::new();
    // Bottom (-z) and top (+z) grids.
    for iy in 0..grid_n {
        for ix in 0..grid_n {
            let b00 = idx(ix, iy);
            let b10 = idx(ix + 1, iy);
            let b11 = idx(ix + 1, iy + 1);
            let b01 = idx(ix, iy + 1);
            tris.push([b00, b11, b10]);
            tris.push([b00, b01, b11]);

            let t00 = top_off + b00;
            let t10 = top_off + b10;
            let t11 = top_off + b11;
            let t01 = top_off + b01;
            tris.push([t00, t10, t11]);
            tris.push([t00, t11, t01]);
        }
    }
    // 4 perimeter side walls.
    for ix in 0..grid_n {
        // South (y = -1, normal -y).
        let b0 = idx(ix, 0);
        let b1 = idx(ix + 1, 0);
        tris.push([b0, b1, top_off + b1]);
        tris.push([b0, top_off + b1, top_off + b0]);
        // North (y = +1, normal +y).
        let nb0 = idx(ix + 1, grid_n);
        let nb1 = idx(ix, grid_n);
        tris.push([nb0, nb1, top_off + nb1]);
        tris.push([nb0, top_off + nb1, top_off + nb0]);
    }
    for iy in 0..grid_n {
        // East (x = +1, normal +x).
        let b0 = idx(grid_n, iy);
        let b1 = idx(grid_n, iy + 1);
        tris.push([b0, b1, top_off + b1]);
        tris.push([b0, top_off + b1, top_off + b0]);
        // West (x = -1, normal -x).
        let wb0 = idx(0, iy + 1);
        let wb1 = idx(0, iy);
        tris.push([wb0, wb1, top_off + wb1]);
        tris.push([wb0, top_off + wb1, top_off + wb0]);
    }
    (pos, tris)
}

fn transform_positions(pos: &[[f64; 3]], scale: f64, shift: [f64; 3]) -> Vec<[f64; 3]> {
    pos.iter()
        .map(|p| {
            [
                p[0] * scale + shift[0],
                p[1] * scale + shift[1],
                p[2] * scale + shift[2],
            ]
        })
        .collect()
}

fn assert_solid_invariants(solid: &DecomposedSolid, label: &str) {
    assert_eq!(solid.authority, NumericalKind::Estimate, "{label} authority");
    assert!(!solid.parts.is_empty(), "{label} must emit at least one part");
    assert!(
        solid.achieved_max_ray_exit_error_m <= solid.tolerance_m + 1.0e-12,
        "{label}: achieved error {:.6e} exceeded tolerance {:.6e}",
        solid.achieved_max_ray_exit_error_m,
        solid.tolerance_m
    );
    let mut part_vol_sum = 0.0_f64;
    for (pi, part) in solid.parts.iter().enumerate() {
        assert!(
            part.moments.volume > 0.0 && part.moments.volume.is_finite(),
            "{label} part {pi} non-positive volume {}",
            part.moments.volume
        );
        assert!(
            part.max_ray_exit_error_m <= solid.tolerance_m + 1.0e-12,
            "{label} part {pi} ray-exit error {:.6e} > tol {:.6e}",
            part.max_ray_exit_error_m,
            solid.tolerance_m
        );
        part_vol_sum += part.moments.volume;
    }
    assert!(
        part_vol_sum > 0.0,
        "{label} union of parts must have positive volume"
    );
}

// ===========================================================================
// G0: Algebraic & Geometric Invariants + Cavity Winding Parity + Orientation
// ===========================================================================

#[test]
fn g0_winding_parity_with_fs_rep_mesh_and_cavity_vs_disjoint_pairing() {
    let (outer_p, outer_t) = box_mesh([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0], false);
    let outer_soup = to_soup(&outer_p, &outer_t);
    let outer_explicit: Vec<[[f64; 3]; 3]> = outer_t
        .iter()
        .map(|&[a, b, c]| [outer_p[a as usize], outer_p[b as usize], outer_p[c as usize]])
        .collect();

    for probe in [
        [0.0, 0.0, 0.0],
        [0.7, -1.1, 0.4],
        [3.5, 0.0, 0.0],
        [-2.5, 2.5, -2.5],
    ] {
        let w_det = shell_winding_det(&outer_explicit, probe);
        let w_ref = winding_exact(&outer_soup, Point3::new(probe[0], probe[1], probe[2]));
        assert!(
            (w_det - w_ref).abs() < 1.0e-13,
            "winding mismatch at {probe:?}: det={w_det} vs fs_rep_mesh={w_ref}"
        );
        let expected_inside = probe[0].abs() < 2.0 && probe[1].abs() < 2.0 && probe[2].abs() < 2.0;
        assert_eq!(w_det.abs() > 0.5, expected_inside);
    }

    // Two disjoint positive boxes -> 2 solid components, 0 cavities.
    let (b1_p, b1_t) = box_mesh([-3.0, -1.0, -1.0], [-1.0, 1.0, 1.0], false);
    let (b2_p, b2_t) = box_mesh([1.0, -1.0, -1.0], [3.0, 1.0, 1.0], false);
    let mut dis_p = Vec::new();
    let mut dis_t = Vec::new();
    append_mesh(&mut dis_p, &mut dis_t, &b1_p, &b1_t);
    append_mesh(&mut dis_p, &mut dis_t, &b2_p, &b2_t);
    let solid = with_cx(|cx| {
        decompose_concave_indexed(&dis_p, &dis_t, &DecompConfig::default(), cx)
            .expect("disjoint positive boxes")
    });
    assert_solid_invariants(&solid, "disjoint-boxes");
    assert_eq!(solid.shell_count, 2);
    assert_eq!(solid.solid_component_count, 2);
    assert_eq!(solid.cavity_count, 0);
    assert_eq!(solid.parts.len(), 2);
    assert!((solid.moments.volume - 16.0).abs() < 1.0e-12);

    // UV-split flat-shaded cube (24 distinct vertices, 3 per triangle corner)
    // must unify by exact coordinates and decompose as 1 manifold convex shell.
    let (c_p, c_t) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], false);
    let mut split_p = Vec::new();
    let mut split_t = Vec::new();
    for &[a, b, c] in &c_t {
        let base = split_p.len() as u32;
        split_p.push(c_p[a as usize]);
        split_p.push(c_p[b as usize]);
        split_p.push(c_p[c as usize]);
        split_t.push([base, base + 1, base + 2]);
    }
    let uv_solid = with_cx(|cx| {
        decompose_concave_indexed(&split_p, &split_t, &DecompConfig::default(), cx)
            .expect("UV-split cube")
    });
    assert_solid_invariants(&uv_solid, "uv-split-cube");
    assert_eq!(uv_solid.shell_count, 1);
    assert_eq!(uv_solid.parts.len(), 1);
    assert!((uv_solid.moments.volume - 8.0).abs() < 1.0e-12);
}

#[test]
fn g0_orientation_policy_refuses_inverted_by_default_and_flips_on_opt_in() {
    let (inv_p, inv_t) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], true);
    let err = with_cx(|cx| {
        decompose_concave_indexed(&inv_p, &inv_t, &DecompConfig::default(), cx)
            .expect_err("default policy must refuse standalone inverted shell")
    });
    assert!(matches!(
        err,
        DecompError::InvertedShell {
            shell_index: 0,
            signed_volume
        } if (signed_volume + 8.0).abs() < 1.0e-12
    ));

    let opt_in = DecompConfig {
        orientation_policy: OrientationPolicy::FlipInverted,
        ..DecompConfig::default()
    };
    let flipped = with_cx(|cx| {
        decompose_concave_indexed(&inv_p, &inv_t, &opt_in, cx)
            .expect("FlipInverted opt-in must succeed")
    });
    assert_solid_invariants(&flipped, "flipped-box");
    assert_eq!(flipped.flipped_shell_count, 1);
    assert!((flipped.moments.volume - 8.0).abs() < 1.0e-12);
}

// ===========================================================================
// G1: Analytical Oracles (MeshMoments & Scale-Normalized ConvexHull)
// ===========================================================================

#[test]
fn g1_mesh_moments_analytical_oracles_box_hollow_and_shifted_slender_rod() {
    // 1. Shifted asymmetric box (2 x 3 x 5) at (1000, -2000, 3000).
    let shift = [1000.0, -2000.0, 3000.0];
    let (lx, ly, lz) = (2.0, 3.0, 5.0);
    let (bp, bt) = box_mesh(
        [shift[0] - 1.0, shift[1] - 1.5, shift[2] - 2.5],
        [shift[0] + 1.0, shift[1] + 1.5, shift[2] + 2.5],
        false,
    );
    let bm = MeshMoments::from_indexed(&bp, &bt).expect("box moments");
    assert!((bm.volume - 30.0).abs() < 1.0e-12);
    assert!((bm.com[0] - shift[0]).abs() < 1.0e-12);
    assert!((bm.com[1] - shift[1]).abs() < 1.0e-12);
    assert!((bm.com[2] - shift[2]).abs() < 1.0e-12);
    assert!((bm.unit_mass_inertia[0][0] - (ly * ly + lz * lz) / 12.0).abs() < 1.0e-13);
    assert!((bm.unit_mass_inertia[1][1] - (lx * lx + lz * lz) / 12.0).abs() < 1.0e-13);
    assert!((bm.unit_mass_inertia[2][2] - (lx * lx + ly * ly) / 12.0).abs() < 1.0e-13);

    // 2. Hollow cube (outer [-1, 1]^3 minus inner [-0.5, 0.5]^3).
    let (op, ot) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], false);
    let (ip, it) = box_mesh([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], true);
    let mut hp = Vec::new();
    let mut ht = Vec::new();
    append_mesh(&mut hp, &mut ht, &op, &ot);
    append_mesh(&mut hp, &mut ht, &ip, &it);
    let hm = MeshMoments::from_soup(&to_soup(&hp, &ht)).expect("hollow box moments");
    assert!((hm.volume - 7.0).abs() < 1.0e-13);
    let true_i_dens = 8.0 * (8.0 / 12.0) - 1.0 * (2.0 / 12.0);
    for k in 0..3 {
        assert!(hm.com[k].abs() < 1.0e-14);
        assert!((hm.unit_density_inertia[k][k] - true_i_dens).abs() < 1.0e-13);
    }

    // 3. 100:1 slender prism shifted by (1e5, -2e5, 3e5) m -> < 1e-11 rel error
    //    on volume, COM, and ALL principal moments including tiny axial I_xx!
    let rshift = [1.0e5, -2.0e5, 3.0e5];
    let (rlx, rly, rlz) = (100.0, 1.0, 1.0);
    let (rp, rt) = box_mesh(
        [
            rshift[0] - 0.5 * rlx,
            rshift[1] - 0.5 * rly,
            rshift[2] - 0.5 * rlz,
        ],
        [
            rshift[0] + 0.5 * rlx,
            rshift[1] + 0.5 * rly,
            rshift[2] + 0.5 * rlz,
        ],
        false,
    );
    let rm = MeshMoments::from_indexed(&rp, &rt).expect("slender rod moments");
    let true_v = rlx * rly * rlz;
    let true_ixx = (rly * rly + rlz * rlz) / 12.0;
    let true_iyy = (rlx * rlx + rlz * rlz) / 12.0;
    let true_izz = (rlx * rlx + rly * rly) / 12.0;
    assert!((rm.volume - true_v).abs() / true_v < 1.0e-11);
    for k in 0..3 {
        assert!((rm.com[k] - rshift[k]).abs() / rshift[k].abs() < 1.0e-11);
    }
    assert!(
        (rm.unit_mass_inertia[0][0] - true_ixx).abs() / true_ixx < 1.0e-11,
        "axial moment rel err exceeded 1e-11: got {}",
        rm.unit_mass_inertia[0][0]
    );
    assert!((rm.unit_mass_inertia[1][1] - true_iyy).abs() / true_iyy < 1.0e-11);
    assert!((rm.unit_mass_inertia[2][2] - true_izz).abs() / true_izz < 1.0e-11);
}

#[test]
fn g1_scale_normalized_hull_micro_macro_and_large_offset() {
    let base = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let micro: Vec<[f64; 3]> = base.iter().map(|p| [p[0] * 1.0e-5, p[1] * 1.0e-5, p[2] * 1.0e-5]).collect();
    let macro_pts: Vec<[f64; 3]> = base.iter().map(|p| [p[0] * 1.0e3, p[1] * 1.0e3, p[2] * 1.0e3]).collect();
    let offset_micro: Vec<[f64; 3]> = base
        .iter()
        .map(|p| [1.0e8 + p[0] * 1.0e-5, 1.0e8 + p[1] * 1.0e-5, 1.0e8 + p[2] * 1.0e-5])
        .collect();

    let (h_micro, mid_mi, sz_mi) = ConvexHull::from_points_scale_normalized(&micro).expect("micro hull");
    let (h_macro, mid_ma, sz_ma) = ConvexHull::from_points_scale_normalized(&macro_pts).expect("macro hull");
    let (h_off, mid_off, sz_off) = ConvexHull::from_points_scale_normalized(&offset_micro).expect("offset micro hull");

    assert_eq!(h_micro.vertices().len(), 8);
    assert_eq!(h_macro.vertices().len(), 8);
    assert_eq!(h_off.vertices().len(), 8);
    assert_eq!(h_micro.polygons().len(), 6);
    assert_eq!(h_macro.polygons().len(), 6);
    assert_eq!(h_off.polygons().len(), 6);
    assert!((sz_mi - 1.0e-5).abs() < 1.0e-18);
    assert!((sz_ma - 1.0e3).abs() < 1.0e-10);
    assert!((sz_off - 1.0e-5).abs() < 1.0e-7);
    assert_eq!(mid_mi, [0.0, 0.0, 0.0]);
    assert_eq!(mid_ma, [0.0, 0.0, 0.0]);
    assert!((mid_off[0] - 1.0e8).abs() < 1.0e-6);

    // Coplanar cloud refuses cleanly.
    let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    assert!(matches!(
        ConvexHull::from_points_scale_normalized(&flat),
        Err(HullError::DegeneratePointCloud { .. })
    ));
}

// ===========================================================================
// G2: Canonical Engineering Fixtures + Probe Clearance Inside EVERY Recess
// ===========================================================================

#[test]
fn g2_l_bracket_and_c_channel_preserve_recess_clearance() {
    // L-bracket.
    let (lp, lt) = l_bracket_mesh();
    let l_solid = with_cx(|cx| {
        decompose_concave_mesh(&to_soup(&lp, &lt), &DecompConfig::default(), cx)
            .expect("L-bracket decomposition")
    });
    assert_solid_invariants(&l_solid, "L-bracket");
    assert!(l_solid.parts.len() <= 4, "L-bracket should split cleanly, got {} parts", l_solid.parts.len());
    assert!(
        l_solid.probe_sphere_clears_all([0.65, 0.65, 0.1], 0.25),
        "probe sphere inside L-bracket inner cutout collided with a convex part!"
    );
    assert!(
        l_solid.probe_ray_clears_all([0.65, 0.65, -1.0], [0.0, 0.0, 1.0], 0.0, 2.0),
        "probe ray through L-bracket cutout collided with a convex part!"
    );

    // C-channel.
    let (cp, ct) = c_channel_mesh();
    let c_solid = with_cx(|cx| {
        decompose_concave_mesh(&to_soup(&cp, &ct), &DecompConfig::default(), cx)
            .expect("C-channel decomposition")
    });
    assert_solid_invariants(&c_solid, "C-channel");
    assert!(c_solid.parts.len() <= 6, "C-channel should split cleanly, got {} parts", c_solid.parts.len());
    assert!(
        c_solid.probe_sphere_clears_all([0.6, 0.5, 0.25], 0.22),
        "probe sphere inside C-channel recess collided with a convex part!"
    );
    assert!(
        c_solid.probe_ray_clears_all([0.6, 0.5, -1.0], [0.0, 0.0, 1.0], 0.0, 3.0),
        "axial probe ray through C-channel opening collided!"
    );
    assert!(
        c_solid.probe_ray_clears_all([1.5, 0.5, 0.25], [-1.0, 0.0, 0.0], 0.0, 1.25),
        "entry probe ray into C-channel opening collided before reaching web!"
    );
}

#[test]
fn g2_hollow_box_with_internal_cavity_preserves_interior_void() {
    let (op, ot) = box_mesh([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], false);
    let (ip, it) = box_mesh([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], true);
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    append_mesh(&mut pos, &mut tris, &op, &ot);
    append_mesh(&mut pos, &mut tris, &ip, &it);

    let solid = with_cx(|cx| {
        decompose_concave_mesh(&to_soup(&pos, &tris), &DecompConfig::default(), cx)
            .expect("hollow box decomposition")
    });
    assert_solid_invariants(&solid, "hollow-box");
    assert_eq!(solid.shell_count, 2);
    assert_eq!(solid.solid_component_count, 1);
    assert_eq!(solid.cavity_count, 1);
    assert!((solid.moments.volume - 7.0).abs() < 1.0e-12);
    assert!(
        solid.probe_sphere_clears_all([0.0, 0.0, 0.0], 0.42),
        "probe sphere inside hollow box cavity collided with a decomposed wall!"
    );
}

#[test]
fn g2_spur_gear_12_tooth_preserves_every_tooth_gullet() {
    let (r_root, r_tip, half_h) = (0.78, 1.0, 0.1);
    let (gp, gt) = spur_gear_12_mesh(r_root, r_tip, half_h);
    let solid = with_cx(|cx| {
        decompose_concave_mesh(&to_soup(&gp, &gt), &DecompConfig::default(), cx)
            .expect("12-tooth spur gear decomposition")
    });
    assert_solid_invariants(&solid, "12-tooth-spur-gear");
    assert!(solid.parts.len() >= 12, "12-tooth gear needs >= 12 convex pieces");

    let step = 2.0 * PI / 12.0;
    let r_probe = 0.5 * (r_root + r_tip); // 0.89 m, centered radially in each gullet
    for k in 0..12 {
        // Center of gullet k lies at `base + 0.15 * step`.
        let theta = (k as f64 + 0.15) * step;
        let (s, c) = fs_math::det::sin_cos(theta);
        let center = [r_probe * c, r_probe * s, 0.0];
        assert!(
            solid.probe_sphere_clears_all(center, 0.04),
            "12-tooth spur gear gullet {k} was bridged! probe at {center:?} hit a part"
        );
        assert!(
            solid.probe_ray_clears_all([center[0], center[1], -1.0], [0.0, 0.0, 1.0], 0.0, 2.0),
            "axial ray through spur gear gullet {k} hit a part"
        );
    }
}

#[test]
fn g2_escapement_wheel_hollow_tube_and_concave_crater_preserve_recesses() {
    // 1. Escapement-like notched wheel (8 asymmetric ratchet notches).
    let (ep, et) = escapement_wheel_mesh(8, 0.72, 1.0, 0.08);
    let esc = with_cx(|cx| {
        decompose_concave_mesh(&to_soup(&ep, &et), &DecompConfig::default(), cx)
            .expect("escapement wheel decomposition")
    });
    assert_solid_invariants(&esc, "escapement-wheel");
    let step = 2.0 * PI / 8.0;
    for k in 0..8 {
        let theta = (k as f64 + 0.18) * step;
        let (s, c) = fs_math::det::sin_cos(theta);
        let probe = [0.86 * c, 0.86 * s, 0.0];
        assert!(
            esc.probe_sphere_clears_all(probe, 0.05),
            "escapement notch {k} collided with decomposed part"
        );
    }

    // 2. Hollow cylinder / tube (smooth bore exercises principal-axis fallback).
    let (tp, tt) = hollow_cylinder_mesh(1.0, 0.6, -0.5, 0.5, 24);
    let tube = with_cx(|cx| {
        decompose_concave_mesh(&to_soup(&tp, &tt), &DecompConfig::default(), cx)
            .expect("hollow cylinder decomposition")
    });
    assert_solid_invariants(&tube, "hollow-cylinder");
    assert!(
        tube.probe_ray_clears_all([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 0.0, 4.0),
        "axial probe ray through hollow cylinder bore collided!"
    );
    for z in [-0.3, 0.0, 0.3] {
        assert!(
            tube.probe_sphere_clears_all([0.0, 0.0, z], 0.45),
            "bore probe sphere at z={z} collided with tube wall!"
        );
    }

    // 3. Smooth concave impact crater slab.
    let (cp, ct) = concave_crater_mesh(12, 0.45, 0.6);
    let crater = with_cx(|cx| {
        decompose_concave_mesh(&to_soup(&cp, &ct), &DecompConfig::default(), cx)
            .expect("concave crater decomposition")
    });
    assert_solid_invariants(&crater, "concave-crater");
    // Crater bottom is at z = 0.6 - 0.45 = 0.15, rim at z = 0.6:
    // a sphere of radius 0.18 at (0, 0, 0.45) sits well inside the crater dish.
    assert!(
        crater.probe_sphere_clears_all([0.0, 0.0, 0.45], 0.18),
        "probe sphere inside impact crater dish collided with a decomposed part!"
    );
}

// ===========================================================================
// G3: Metamorphic (Uniform Scaling 1e-4 / 1e4 & Rigid World Translation)
// ===========================================================================

#[test]
fn g3_uniform_scaling_and_world_translation_invariance() {
    let (base_p, base_t) = c_channel_mesh();
    let cfg = DecompConfig::default();

    let base = with_cx(|cx| decompose_concave_indexed(&base_p, &base_t, &cfg, cx).expect("base"));
    assert_solid_invariants(&base, "c-channel-base");

    for &s in &[1.0e-4_f64, 1.0e4_f64] {
        let sp = transform_positions(&base_p, s, [0.0, 0.0, 0.0]);
        let scaled =
            with_cx(|cx| decompose_concave_indexed(&sp, &base_t, &cfg, cx).expect("scaled"));
        assert_solid_invariants(&scaled, "c-channel-scaled");
        assert_eq!(
            scaled.parts.len(),
            base.parts.len(),
            "part count must match across scale {s}"
        );
        let s2 = s * s;
        let s3 = s2 * s;
        let s5 = s3 * s2;
        assert!((scaled.moments.volume - base.moments.volume * s3).abs() / (base.moments.volume * s3) < 1.0e-12);
        assert!((scaled.moments.surface_area - base.moments.surface_area * s2).abs() / (base.moments.surface_area * s2) < 1.0e-12);
        assert!((scaled.tolerance_m - base.tolerance_m * s).abs() / (base.tolerance_m * s) < 1.0e-12);
        for k in 0..3 {
            assert!((scaled.moments.com[k] - base.moments.com[k] * s).abs() <= 1.0e-12 * s);
            assert!(
                (scaled.moments.unit_mass_inertia[k][k] - base.moments.unit_mass_inertia[k][k] * s2).abs()
                    / (base.moments.unit_mass_inertia[k][k] * s2)
                    < 1.0e-12
            );
            assert!(
                (scaled.moments.unit_density_inertia[k][k] - base.moments.unit_density_inertia[k][k] * s5).abs()
                    / (base.moments.unit_density_inertia[k][k] * s5)
                    < 1.0e-12
            );
        }
    }

    // Rigid world translation by (1e5, -2e5, 3e5) m.
    let shift = [1.0e5, -2.0e5, 3.0e5];
    let tp = transform_positions(&base_p, 1.0, shift);
    let shifted = with_cx(|cx| decompose_concave_indexed(&tp, &base_t, &cfg, cx).expect("shifted"));
    assert_solid_invariants(&shifted, "c-channel-shifted");
    assert_eq!(shifted.parts.len(), base.parts.len());
    assert!((shifted.moments.volume - base.moments.volume).abs() / base.moments.volume < 1.0e-10);
    for k in 0..3 {
        assert!((shifted.moments.com[k] - (base.moments.com[k] + shift[k])).abs() < 1.0e-9);
        assert!(
            (shifted.moments.unit_mass_inertia[k][k] - base.moments.unit_mass_inertia[k][k]).abs()
                / base.moments.unit_mass_inertia[k][k]
                < 1.0e-10
        );
    }
}

// ===========================================================================
// G4: Chaos, Cancellation, Budgets, Open / Non-Manifold / Self-Intersecting
// ===========================================================================

#[test]
fn g4_cancellation_budgets_and_non_solid_refusals() {
    let (lp, lt) = l_bracket_mesh();

    // 1. Pre-cancelled Cx returns Cancelled.
    let cancel_err = with_cancelled_cx(|cx| {
        decompose_concave_indexed(&lp, &lt, &DecompConfig::default(), cx)
            .expect_err("pre-cancelled Cx must refuse")
    });
    assert_eq!(cancel_err, DecompError::Cancelled);

    // 2. Tiny max_parts refuses cleanly with BudgetExceeded.
    let tight_parts = DecompConfig {
        budget: DecompBudget {
            max_parts: 1,
            ..DecompBudget::default()
        },
        ..DecompConfig::default()
    };
    let parts_err = with_cx(|cx| {
        decompose_concave_indexed(&lp, &lt, &tight_parts, cx)
            .expect_err("L-bracket requires >1 convex part")
    });
    assert!(matches!(
        parts_err,
        DecompError::BudgetExceeded {
            limit: "max_parts",
            ..
        }
    ));

    // 3. Tiny max_work_units refuses cleanly.
    let tight_work = DecompConfig {
        budget: DecompBudget {
            max_work_units: 5,
            ..DecompBudget::default()
        },
        ..DecompConfig::default()
    };
    let work_err = with_cx(|cx| {
        decompose_concave_indexed(&lp, &lt, &tight_work, cx)
            .expect_err("tiny work budget must refuse")
    });
    assert!(matches!(
        work_err,
        DecompError::BudgetExceeded {
            limit: "max_work_units",
            ..
        }
    ));

    // 4. Tiny max_bytes refuses cleanly.
    let tight_bytes = DecompConfig {
        budget: DecompBudget {
            max_bytes: 32,
            ..DecompBudget::default()
        },
        ..DecompConfig::default()
    };
    let bytes_err = with_cx(|cx| {
        decompose_concave_indexed(&lp, &lt, &tight_bytes, cx)
            .expect_err("tiny byte budget must refuse")
    });
    assert!(matches!(
        bytes_err,
        DecompError::BudgetExceeded {
            limit: "max_bytes",
            ..
        }
    ));

    // 5. Open mesh (box with 1 triangle removed) -> OpenBoundary refusal.
    let (bp, mut bt) = box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], false);
    bt.pop();
    let open_err = with_cx(|cx| {
        decompose_concave_indexed(&bp, &bt, &DecompConfig::default(), cx)
            .expect_err("open box must refuse")
    });
    assert_eq!(
        open_err,
        DecompError::NonSolidSurface(DecompositionSurfaceFallback::OpenBoundary {
            unpaired_half_edges: 3
        })
    );

    // 6. Non-manifold / local winding flip -> NonManifoldEdge refusal.
    let (bp2, mut bt2) = box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], false);
    bt2[0].swap(1, 2);
    let nm_err = with_cx(|cx| {
        decompose_concave_indexed(&bp2, &bt2, &DecompConfig::default(), cx)
            .expect_err("flipped triangle must refuse as non-manifold")
    });
    assert!(matches!(
        nm_err,
        DecompError::NonSolidSurface(DecompositionSurfaceFallback::NonManifoldEdge { .. })
    ));

    // 7. Self-intersecting overlapping boxes -> SelfIntersecting refusal.
    let (a_p, a_t) = box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], false);
    let (b_p, b_t) = box_mesh([0.5, 0.5, 0.5], [1.5, 1.5, 1.5], false);
    let mut ov_p = Vec::new();
    let mut ov_t = Vec::new();
    append_mesh(&mut ov_p, &mut ov_t, &a_p, &a_t);
    append_mesh(&mut ov_p, &mut ov_t, &b_p, &b_t);
    let si_err = with_cx(|cx| {
        decompose_concave_indexed(&ov_p, &ov_t, &DecompConfig::default(), cx)
            .expect_err("overlapping intersecting boxes must refuse")
    });
    assert!(matches!(
        si_err,
        DecompError::NonSolidSurface(DecompositionSurfaceFallback::SelfIntersecting { .. })
    ));

    // 8. Invalid config refuses cleanly.
    let bad_cfg = DecompConfig {
        concavity_tolerance_m: Some(f64::NAN),
        ..DecompConfig::default()
    };
    let cfg_err = with_cx(|cx| {
        decompose_concave_indexed(&lp, &lt, &bad_cfg, cx).expect_err("NaN tol must refuse")
    });
    assert!(matches!(cfg_err, DecompError::InvalidConfig { .. }));
}

// ===========================================================================
// G5: Cross-Run Bitwise Determinism
// ===========================================================================

#[test]
fn g5_bitwise_determinism_across_repeated_runs() {
    let (gp, gt) = spur_gear_12_mesh(0.78, 1.0, 0.1);
    let soup = to_soup(&gp, &gt);
    let cfg = DecompConfig::default();

    let run1 = with_cx(|cx| decompose_concave_mesh(&soup, &cfg, cx).expect("run1"));
    let run2 = with_cx(|cx| decompose_concave_mesh(&soup, &cfg, cx).expect("run2"));

    assert_eq!(run1.parts.len(), run2.parts.len());
    assert_eq!(
        run1.achieved_max_ray_exit_error_m.to_bits(),
        run2.achieved_max_ray_exit_error_m.to_bits()
    );
    assert_eq!(run1.moments.volume.to_bits(), run2.moments.volume.to_bits());
    assert_eq!(run1.work_units_used, run2.work_units_used);
    for k in 0..3 {
        assert_eq!(run1.moments.com[k].to_bits(), run2.moments.com[k].to_bits());
        for j in 0..3 {
            assert_eq!(
                run1.moments.unit_mass_inertia[k][j].to_bits(),
                run2.moments.unit_mass_inertia[k][j].to_bits()
            );
            assert_eq!(
                run1.moments.unit_density_inertia[k][j].to_bits(),
                run2.moments.unit_density_inertia[k][j].to_bits()
            );
        }
    }
    for (p1, p2) in run1.parts.iter().zip(run2.parts.iter()) {
        assert_eq!(p1.world_vertices.len(), p2.world_vertices.len());
        for (v1, v2) in p1.world_vertices.iter().zip(p2.world_vertices.iter()) {
            assert_eq!(v1[0].to_bits(), v2[0].to_bits());
            assert_eq!(v1[1].to_bits(), v2[1].to_bits());
            assert_eq!(v1[2].to_bits(), v2[2].to_bits());
        }
        assert_eq!(p1.hull.triangles(), p2.hull.triangles());
        assert_eq!(
            p1.max_ray_exit_error_m.to_bits(),
            p2.max_ray_exit_error_m.to_bits()
        );
    }
}
