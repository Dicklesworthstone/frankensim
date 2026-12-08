#![deny(unsafe_code)]
//! Gauntlet G0/G1/G3/G5 verification for `fs_solid::contact_weights`
//! (`flexvert_weight0`) and feature-gated `fs_solid::der_rod`
//! (`DerCableComponent`, Bergou et al. 2008 / 2010), bead
//! `frankensim-mujoco-robotics-k6d9k.38`.
//!
//! Compiles and passes cleanly under:
//! - default features (`contact_weights` tests),
//! - `--features der-rods` (`contact_weights` + full DER rod G0/G1/G3/G5 suite),
//! - `--features "der-rods,component"` / `--all-features` (adds frozen
//!   `fs_ports::component::Component` v1 conformance & zero-alloc `propose`).
//!
//! Note: `#![deny(unsafe_code)]` is used strictly so the `#[cfg(feature = "der-rods")]`
//! test binary may install a forwarding thread-local `GlobalAlloc` counter with
//! `#[allow(unsafe_code)]`. Both production modules carry `#![forbid(unsafe_code)]`.

use fs_solid::contact_weights::{
    ContactMeshTopology, ContactWeightError, canonical_contact_pair, canonical_face_triple,
    divide_contiguous_pair_stiffness_by_multiplicity, divide_pair_stiffness_by_multiplicity,
    extract_tet_boundary_faces, rest_surface_contact_weights,
};

// ---------------------------------------------------------------------------
// Deterministic structured mesh builders for contact quadrature tests
// ---------------------------------------------------------------------------

fn make_2d_tri_grid(xs: &[f64], ys: &[f64]) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let vid = |i: usize, j: usize| j * (nx + 1) + i;
    let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
    for &y in ys {
        for &x in xs {
            verts.push([x, y, 0.0_f64]);
        }
    }
    let mut tris = Vec::with_capacity(2 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let v00 = vid(i, j);
            let v10 = vid(i + 1, j);
            let v01 = vid(i, j + 1);
            let v11 = vid(i + 1, j + 1);
            tris.push([v00, v10, v11]);
            tris.push([v00, v11, v01]);
        }
    }
    (verts, tris)
}

/// Strictly conforming Kuhn 6-tetrahedra-per-hexahedron structured grid builder.
fn make_3d_tet_grid(xs: &[f64], ys: &[f64], zs: &[f64]) -> (Vec<[f64; 3]>, Vec<[usize; 4]>) {
    let nx = xs.len() - 1;
    let ny = ys.len() - 1;
    let nz = zs.len() - 1;
    let vid = |i: usize, j: usize, k: usize| (k * (ny + 1) + j) * (nx + 1) + i;
    let mut verts = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for &z in zs {
        for &y in ys {
            for &x in xs {
                verts.push([x, y, z]);
            }
        }
    }
    let mut tets = Vec::with_capacity(6 * nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let v000 = vid(i, j, k);
                let v100 = vid(i + 1, j, k);
                let v010 = vid(i, j + 1, k);
                let v110 = vid(i + 1, j + 1, k);
                let v001 = vid(i, j, k + 1);
                let v101 = vid(i + 1, j, k + 1);
                let v011 = vid(i, j + 1, k + 1);
                let v111 = vid(i + 1, j + 1, k + 1);
                tets.push([v000, v100, v110, v111]);
                tets.push([v000, v110, v010, v111]);
                tets.push([v000, v010, v011, v111]);
                tets.push([v000, v011, v001, v111]);
                tets.push([v000, v001, v101, v111]);
                tets.push([v000, v101, v100, v111]);
            }
        }
    }
    (verts, tets)
}

fn uniform_axis(max_val: f64, n: usize) -> Vec<f64> {
    (0..=n).map(|i| max_val * (i as f64) / (n as f64)).collect()
}

/// Recursively subdivide triangle 0 around its centroid to synthesize extreme
/// local non-uniform triangulation density on a single corner patch.
fn barycentric_refine_corner(verts: &mut Vec<[f64; 3]>, tris: &mut Vec<[usize; 3]>, rounds: usize) {
    for round in 0..rounds {
        let [a, b, c] = if round == 0 {
            tris.swap_remove(0)
        } else {
            tris.pop().expect("non-empty triangle list")
        };
        let pa = verts[a];
        let pb = verts[b];
        let pc = verts[c];
        let mid = [
            (pa[0] + pb[0] + pc[0]) / 3.0_f64,
            (pa[1] + pb[1] + pc[1]) / 3.0_f64,
            (pa[2] + pb[2] + pc[2]) / 3.0_f64,
        ];
        let m = verts.len();
        verts.push(mid);
        tris.push([a, b, m]);
        tris.push([b, c, m]);
        tris.push([c, a, m]);
    }
}

// ---------------------------------------------------------------------------
// Always-compiled contact_weights (flexvert_weight0) tests
// ---------------------------------------------------------------------------

#[test]
fn g0_rest_contact_weights_1d_2d_3d_exact_and_refusals() {
    // Canonical triple & pair helpers.
    assert_eq!(canonical_face_triple(9, 2, 5), [2, 5, 9]);
    assert_eq!(canonical_face_triple(1, 4, 3), [1, 3, 4]);
    assert_eq!(canonical_contact_pair(7_u64, 3_u64), (3_u64, 7_u64));
    assert_eq!(canonical_contact_pair(2_u64, 8_u64), (2_u64, 8_u64));

    // 1D non-uniform chain: [0.0, 0.2, 0.5, 1.0] -> lengths 0.2, 0.3, 0.5 (total 1.0).
    let v1 = [
        [0.0_f64, 0.0_f64, 0.0_f64],
        [0.2_f64, 0.0_f64, 0.0_f64],
        [0.5_f64, 0.0_f64, 0.0_f64],
        [1.0_f64, 0.0_f64, 0.0_f64],
    ];
    let e1 = [[0, 1], [1, 2], [2, 3]];
    let w1 = rest_surface_contact_weights(&v1, ContactMeshTopology::Edges(&e1)).unwrap();
    assert!((w1.total_surface_measure - 1.0_f64).abs() <= 1.0e-15);
    assert_eq!(w1.total_volume, None);
    assert_eq!(w1.boundary_face_count, 0);
    let expected_v1 = [0.10_f64, 0.25_f64, 0.40_f64, 0.25_f64];
    for (got, exp) in w1.vertex_weights.iter().zip(expected_v1) {
        assert!((got - exp).abs() <= 1.0e-15, "got {got}, expected {exp}");
    }
    let expected_e1 = [0.20_f64, 0.30_f64, 0.50_f64];
    for (got, exp) in w1.element_weights.iter().zip(expected_e1) {
        assert!((got - exp).abs() <= 1.0e-15, "got {got}, expected {exp}");
    }
    assert!((w1.boundary_vertex_weight_sum() - 1.0_f64).abs() <= 1.0e-15);
    assert!((w1.boundary_element_weight_sum() - 1.0_f64).abs() <= 1.0e-15);

    // 2D non-uniform triangle pair forming unit square split through (0.25, 0.0)-(1.0, 1.0).
    let v2 = [
        [0.0_f64, 0.0_f64, 0.0_f64],
        [1.0_f64, 0.0_f64, 0.0_f64],
        [1.0_f64, 1.0_f64, 0.0_f64],
        [0.0_f64, 1.0_f64, 0.0_f64],
        [0.25_f64, 0.0_f64, 0.0_f64],
    ];
    let t2 = [[0, 4, 3], [4, 2, 3], [4, 1, 2]];
    // Areas: 0.125, 0.5, 0.375 (total 1.0).
    let w2 = rest_surface_contact_weights(&v2, ContactMeshTopology::Triangles(&t2)).unwrap();
    assert!((w2.total_surface_measure - 1.0_f64).abs() <= 1.0e-15);
    assert_eq!(w2.boundary_face_count, 3);
    assert!((w2.vertex_weights[0] - 0.125_f64 / 3.0_f64).abs() <= 1.0e-15);
    assert!((w2.vertex_weights[1] - 0.375_f64 / 3.0_f64).abs() <= 1.0e-15);
    assert!((w2.vertex_weights[4] - 1.0_f64 / 3.0_f64).abs() <= 1.0e-15);
    assert!((w2.boundary_vertex_weight_sum() - 1.0_f64).abs() <= 1.0e-15);
    assert!((w2.contact_vertex_stiffness(300.0_f64, 4).unwrap() - 100.0_f64).abs() <= 1.0e-12);
    assert!((w2.contact_element_stiffness(80.0_f64, 0).unwrap() - 10.0_f64).abs() <= 1.0e-12);

    // 3D 3x3x3 Kuhn-6 unit cube: 64 vertices (8 strictly interior), 162 tets (72 interior).
    let axis3 = uniform_axis(1.0_f64, 3);
    let (v3, t3) = make_3d_tet_grid(&axis3, &axis3, &axis3);
    let w3 = rest_surface_contact_weights(&v3, ContactMeshTopology::Tetrahedra(&t3)).unwrap();
    assert_eq!(w3.boundary_face_count, 6 * 2 * 3 * 3);
    assert!((w3.total_surface_measure - 6.0_f64).abs() <= 1.0e-13);
    assert!((w3.total_volume.unwrap() - 1.0_f64).abs() <= 1.0e-13);
    assert_eq!(w3.interior_vertex_count(), 8);
    assert_eq!(w3.interior_element_count(), 72);
    assert!((w3.boundary_vertex_weight_sum() - 1.0_f64).abs() <= 1.0e-14);
    assert!((w3.boundary_element_weight_sum() - 1.0_f64).abs() <= 1.0e-14);
    // Every uniform Kuhn tet has identical volume 1 / 162.
    for (e, &is_b) in w3.is_boundary_element.iter().enumerate() {
        if !is_b {
            assert!(
                (w3.element_weights[e] - 1.0_f64 / 162.0_f64).abs() <= 1.0e-15,
                "interior tet {e} weight mismatch: {}",
                w3.element_weights[e]
            );
        }
    }
    // Every interior vertex has strictly positive vol/4/total_vol fallback weight.
    for (v, &is_b) in w3.is_boundary_vertex.iter().enumerate() {
        if !is_b {
            assert!(w3.vertex_weights[v] > 0.0_f64);
            // In a 3x3x3 Kuhn grid, each interior vertex touches 24 equal tets of vol 1/162:
            // 24 * (1/4) / 162 = 6 / 162 = 1 / 27.
            assert!(
                (w3.vertex_weights[v] - 1.0_f64 / 27.0_f64).abs() <= 1.0e-14,
                "interior vert {v} weight {}",
                w3.vertex_weights[v]
            );
        }
    }
    let bfaces = extract_tet_boundary_faces(v3.len(), &t3).unwrap();
    assert_eq!(bfaces.len(), 108);
    assert!(bfaces.windows(2).all(|w| w[0] < w[1]));

    // Pair multiplicity division (both non-contiguous BTreeMap and contiguous scan).
    let pairs_nc = [(1_u32, 2_u32), (3, 4), (1, 2), (5, 6), (1, 2), (3, 4)];
    let mut k_nc = [90.0_f64, 40.0_f64, 60.0_f64, 25.0_f64, 30.0_f64, 20.0_f64];
    let mults = divide_pair_stiffness_by_multiplicity(&pairs_nc, &mut k_nc).unwrap();
    assert_eq!(mults, vec![3, 2, 3, 1, 3, 2]);
    let expected_k_nc = [30.0_f64, 20.0_f64, 20.0_f64, 25.0_f64, 10.0_f64, 10.0_f64];
    for (got, exp) in k_nc.iter().zip(expected_k_nc) {
        assert!((got - exp).abs() <= 1.0e-14, "got {got}, expected {exp}");
    }

    let pairs_sorted = [(1_u32, 2_u32), (1, 2), (1, 2), (3, 4), (3, 4), (5, 6)];
    let mut k_a = [10.0_f64, 20.0_f64, 30.0_f64, 40.0_f64, 50.0_f64, 60.0_f64];
    let mut k_b = k_a;
    divide_pair_stiffness_by_multiplicity(&pairs_sorted, &mut k_a).unwrap();
    divide_contiguous_pair_stiffness_by_multiplicity(&pairs_sorted, &mut k_b).unwrap();
    for (a, b) in k_a.iter().zip(k_b) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Typed error refusals.
    assert_eq!(
        rest_surface_contact_weights(&[], ContactMeshTopology::Edges(&e1)),
        Err(ContactWeightError::EmptyVertices)
    );
    assert_eq!(
        rest_surface_contact_weights(&v1, ContactMeshTopology::Edges(&[])),
        Err(ContactWeightError::EmptyElements)
    );
    assert!(matches!(
        rest_surface_contact_weights(
            &[[0.0_f64, f64::NAN, 0.0_f64], [1.0_f64, 0.0_f64, 0.0_f64]],
            ContactMeshTopology::Edges(&[[0, 1]])
        ),
        Err(ContactWeightError::NonFiniteVertex { vertex: 0, .. })
    ));
    assert!(matches!(
        rest_surface_contact_weights(&v1, ContactMeshTopology::Edges(&[[0, 9]])),
        Err(ContactWeightError::IndexOutOfBounds {
            element: 0,
            slot: 1,
            index: 9,
            vertex_count: 4
        })
    ));
    assert_eq!(
        rest_surface_contact_weights(&v1, ContactMeshTopology::Edges(&[[2, 2]])),
        Err(ContactWeightError::DuplicateElementVertex {
            element: 0,
            vertex: 2
        })
    );
    assert!(matches!(
        rest_surface_contact_weights(
            &[[0.0_f64; 3], [0.0_f64; 3]],
            ContactMeshTopology::Edges(&[[0, 1]])
        ),
        Err(ContactWeightError::DegenerateElement {
            element: 0,
            measure_kind: "length",
            ..
        })
    ));
    assert!(matches!(
        rest_surface_contact_weights(
            &[
                [0.0_f64, 0.0_f64, 0.0_f64],
                [1.0_f64, 0.0_f64, 0.0_f64],
                [2.0_f64, 0.0_f64, 0.0_f64]
            ],
            ContactMeshTopology::Triangles(&[[0, 1, 2]])
        ),
        Err(ContactWeightError::DegenerateElement {
            element: 0,
            measure_kind: "area",
            ..
        })
    ));
    assert!(matches!(
        rest_surface_contact_weights(
            &[
                [0.0_f64, 0.0_f64, 0.0_f64],
                [1.0_f64, 0.0_f64, 0.0_f64],
                [0.0_f64, 1.0_f64, 0.0_f64],
                [1.0_f64, 1.0_f64, 0.0_f64]
            ],
            ContactMeshTopology::Tetrahedra(&[[0, 1, 2, 3]])
        ),
        Err(ContactWeightError::DegenerateElement {
            element: 0,
            measure_kind: "volume",
            ..
        })
    ));
    // Non-manifold face [0, 1, 2] shared by 3 tets.
    let v_nm = [
        [0.0_f64, 0.0_f64, 0.0_f64],
        [1.0_f64, 0.0_f64, 0.0_f64],
        [0.0_f64, 1.0_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 1.0_f64],
        [0.0_f64, 0.0_f64, -1.0_f64],
        [0.5_f64, 0.5_f64, 2.0_f64],
    ];
    let t_nm = [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]];
    assert_eq!(
        rest_surface_contact_weights(&v_nm, ContactMeshTopology::Tetrahedra(&t_nm)),
        Err(ContactWeightError::NonManifoldFace {
            face: [0, 1, 2],
            incidence: 3
        })
    );
    // Atomic refusal on negative stiffness (slice untouched).
    let mut k_bad = [12.0_f64, -1.0_f64];
    assert!(matches!(
        divide_pair_stiffness_by_multiplicity(&[0_u8, 0_u8], &mut k_bad),
        Err(ContactWeightError::InvalidStiffness { index: Some(1), .. })
    ));
    assert_eq!(k_bad[0].to_bits(), 12.0_f64.to_bits());
    assert!(matches!(
        divide_contiguous_pair_stiffness_by_multiplicity(&[0_u8], &mut k_bad),
        Err(ContactWeightError::MismatchedSliceLength {
            pairs: 1,
            stiffnesses: 2
        })
    ));
    assert!(matches!(
        w1.contact_vertex_stiffness(10.0_f64, 99),
        Err(ContactWeightError::VertexOutOfBounds { vertex: 99, .. })
    ));
    assert!(matches!(
        w1.contact_element_stiffness(10.0_f64, 99),
        Err(ContactWeightError::ElementOutOfBounds { element: 99, .. })
    ));
}

#[test]
fn g1_contact_weights_mesh_refinement_invariance_1d_2d_3d() {
    let k_base = 1.0e4_f64;
    let weight_n = 9.81_f64;

    // 1D resting cable: 1x (4 edges), 2x (8 edges), 4x (16 edges) + heavily graded non-uniform.
    let mut indents_1d_w = Vec::new();
    let mut indents_1d_const = Vec::new();
    for &n in &[4_usize, 8, 16] {
        let xs = uniform_axis(1.0_f64, n);
        let verts: Vec<[f64; 3]> = xs.iter().map(|&x| [x, 0.0_f64, 0.0_f64]).collect();
        let edges: Vec<[usize; 2]> = (0..n).map(|i| [i, i + 1]).collect();
        let w = rest_surface_contact_weights(&verts, ContactMeshTopology::Edges(&edges)).unwrap();
        let k_w: f64 = w.scaled_vertex_stiffnesses(k_base).unwrap().iter().sum();
        let k_c = (k_base / 5.0_f64) * (verts.len() as f64);
        indents_1d_w.push(weight_n / k_w);
        indents_1d_const.push(weight_n / k_c);
    }
    let graded_1d = [0.0_f64, 0.02, 0.05, 0.11, 0.25, 0.55, 1.0];
    let v1g: Vec<[f64; 3]> = graded_1d.iter().map(|&x| [x, 0.0_f64, 0.0_f64]).collect();
    let e1g: Vec<[usize; 2]> = (0..graded_1d.len() - 1).map(|i| [i, i + 1]).collect();
    let w1g = rest_surface_contact_weights(&v1g, ContactMeshTopology::Edges(&e1g)).unwrap();
    indents_1d_w.push(weight_n / (k_base * w1g.boundary_vertex_weight_sum()));
    for &d in &indents_1d_w {
        assert!((d - weight_n / k_base).abs() <= 1.0e-14);
    }
    assert!(indents_1d_const[0] > indents_1d_const[1] && indents_1d_const[1] > indents_1d_const[2]);

    // 2D resting cloth: 1x, 2x, 4x uniform + heavy corner barycentric refinement (10 rounds).
    let mut indents_2d_const = Vec::new();
    for &n in &[1_usize, 2, 4] {
        let ax = uniform_axis(1.0_f64, n);
        let (verts, tris) = make_2d_tri_grid(&ax, &ax);
        let w =
            rest_surface_contact_weights(&verts, ContactMeshTopology::Triangles(&tris)).unwrap();
        let k_w: f64 = w.scaled_vertex_stiffnesses(k_base).unwrap().iter().sum();
        assert!(((weight_n / k_w) - (weight_n / k_base)).abs() <= 1.0e-14);
        indents_2d_const.push(weight_n / ((k_base / 4.0_f64) * (verts.len() as f64)));
    }
    assert!(indents_2d_const[0] > indents_2d_const[1] && indents_2d_const[1] > indents_2d_const[2]);

    // Local patch density bias check: refining one corner 12 times shifts unweighted CoP
    // sharply away from (0.5, 0.5), while flexvert_weight0 keeps CoP EXACT at (0.5, 0.5)!
    let ax2 = uniform_axis(1.0_f64, 2);
    let (mut v_loc, mut t_loc) = make_2d_tri_grid(&ax2, &ax2);
    barycentric_refine_corner(&mut v_loc, &mut t_loc, 12);
    let w_loc =
        rest_surface_contact_weights(&v_loc, ContactMeshTopology::Triangles(&t_loc)).unwrap();
    let mut cop_w = [0.0_f64; 2];
    let mut cop_u = [0.0_f64; 2];
    for (p, &wv) in v_loc.iter().zip(&w_loc.vertex_weights) {
        cop_w[0] += wv * p[0];
        cop_w[1] += wv * p[1];
        cop_u[0] += p[0];
        cop_u[1] += p[1];
    }
    cop_u[0] /= v_loc.len() as f64;
    cop_u[1] /= v_loc.len() as f64;
    assert!((cop_w[0] - 0.5_f64).abs() <= 1.0e-14);
    assert!((cop_w[1] - 0.5_f64).abs() <= 1.0e-14);
    let bias_unweighted = (cop_u[0] - 0.5_f64).abs().max((cop_u[1] - 0.5_f64).abs());
    assert!(
        bias_unweighted > 0.12_f64,
        "expected strong unweighted CoP bias, got {bias_unweighted}"
    );

    // 3D resting deformable slab (1.0 x 1.0 x 0.01) refined 1x, 2x, 4x in (x, y, z)
    // PLUS non-uniform graded 4x4x2 slab with interior vertices.
    let thickness = 0.01_f64;
    let mut indents_3d_w = Vec::new();
    let mut indents_3d_const_kv = Vec::new();
    let mut indents_3d_inv_n = Vec::new();
    for &n in &[1_usize, 2, 4] {
        let xs = uniform_axis(1.0_f64, n);
        let ys = uniform_axis(1.0_f64, n);
        let zs = uniform_axis(thickness, n);
        let (verts, tets) = make_3d_tet_grid(&xs, &ys, &zs);
        let w =
            rest_surface_contact_weights(&verts, ContactMeshTopology::Tetrahedra(&tets)).unwrap();
        let mut sum_bot_w = 0.0_f64;
        let mut count_bot = 0_usize;
        for (idx, p) in verts.iter().enumerate() {
            if p[2] <= 1.0e-15_f64 {
                sum_bot_w += w.vertex_weights[idx];
                count_bot += 1;
            }
        }
        indents_3d_w.push(weight_n / (k_base * sum_bot_w));
        indents_3d_const_kv.push(weight_n / ((k_base / 4.0_f64) * (count_bot as f64)));
        indents_3d_inv_n.push(weight_n / (k_base * (count_bot as f64) / (verts.len() as f64)));
    }
    let xs_g = [0.0_f64, 0.04, 0.12, 0.45, 1.0];
    let ys_g = [0.0_f64, 0.05, 0.18, 0.55, 1.0];
    let zs_g = [0.0_f64, 0.0025, thickness];
    let (v3g, t3g) = make_3d_tet_grid(&xs_g, &ys_g, &zs_g);
    let w3g = rest_surface_contact_weights(&v3g, ContactMeshTopology::Tetrahedra(&t3g)).unwrap();
    assert!(w3g.interior_vertex_count() > 0);
    let sum_bot_g: f64 = v3g
        .iter()
        .enumerate()
        .filter(|(_, p)| p[2] <= 1.0e-15_f64)
        .map(|(i, _)| w3g.vertex_weights[i])
        .sum();
    indents_3d_w.push(weight_n / (k_base * sum_bot_g));

    let d_min = indents_3d_w.iter().copied().fold(f64::INFINITY, f64::min);
    let d_max = indents_3d_w.iter().copied().fold(0.0_f64, f64::max);
    let rel_spread = (d_max - d_min) / d_min;
    assert!(
        rel_spread <= 0.02_f64,
        "3D weighted indentation spread {rel_spread:.4} exceeded 2%: {indents_3d_w:?}"
    );
    // Without flexvert_weight0, constant k_v shrinks indentation monotonically (> 5x drop)
    // and uniform 1/N_total grows/softens indentation monotonically (> 2x growth).
    assert!(
        indents_3d_const_kv[0] > indents_3d_const_kv[1]
            && indents_3d_const_kv[1] > indents_3d_const_kv[2]
            && indents_3d_const_kv[0] / indents_3d_const_kv[2] > 5.0_f64
    );
    assert!(
        indents_3d_inv_n[0] < indents_3d_inv_n[1]
            && indents_3d_inv_n[1] < indents_3d_inv_n[2]
            && indents_3d_inv_n[2] / indents_3d_inv_n[0] > 2.0_f64
    );

    // 3D unit cube: weighted bottom stiffness stays strictly bounded above A_bot/A_total = 1/6,
    // while uniform 1/N_total decays toward 0; pair multiplicity preserves total contact stiffness.
    let mut prev_cube_k = f64::INFINITY;
    for &n in &[1_usize, 2, 4] {
        let ax = uniform_axis(1.0_f64, n);
        let (v, t) = make_3d_tet_grid(&ax, &ax, &ax);
        let w = rest_surface_contact_weights(&v, ContactMeshTopology::Tetrahedra(&t)).unwrap();
        let frac: f64 = v
            .iter()
            .enumerate()
            .filter(|(_, p)| p[2] <= 1.0e-15_f64)
            .map(|(i, _)| w.vertex_weights[i])
            .sum();
        assert!(frac > 1.0_f64 / 6.0_f64 && frac < prev_cube_k);
        prev_cube_k = frac;
    }
    for &mult in &[1_usize, 2, 4, 8] {
        let pairs = vec![canonical_contact_pair(10_u64, 2_u64); mult];
        let mut ks = vec![k_base; mult];
        divide_pair_stiffness_by_multiplicity(&pairs, &mut ks).unwrap();
        let sum_k: f64 = ks.iter().sum();
        assert!((sum_k - k_base).abs() <= 1.0e-11);
    }
}

// ---------------------------------------------------------------------------
// Feature-gated 1D Discrete Elastic Rod (`der-rods`) Gauntlet G0/G1/G3/G5 tests
// ---------------------------------------------------------------------------

#[cfg(feature = "der-rods")]
mod der_rod_tests {
    use core::f64::consts::{FRAC_PI_2, PI};
    use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
    use std::cell::Cell;

    use fs_math::det;
    use fs_solid::der_rod::{
        CLAMPED_CLAMPED_TORSION_BUCKLING_COEFF, DER_CABLE_STATE_CHARTER, DerBoundaryConditions,
        DerCableComponent, DerCableSpec, DerDamping, DerMaterial, DerRodError, DerTipLoads,
        ROD_STRAIGHT_TOL, RodCrossSection, SEMI_TANGENTIAL_PINNED_COEFF, curvature_binormal,
        curvature_binormal_with_jacobian, make_orthonormal_frame, parallel_transport,
    };

    // Thread-local allocation counter (immune to parallel test execution).
    struct Counting;

    thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
        static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    }

    fn record_alloc() {
        if TRACKING.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        }
    }

    pub(crate) fn allocations_of(work: &mut dyn FnMut()) -> usize {
        ALLOCATIONS.with(|c| c.set(0));
        TRACKING.with(|t| t.set(true));
        work();
        TRACKING.with(|t| t.set(false));
        ALLOCATIONS.with(Cell::get)
    }

    // SAFETY: pure forwarding wrapper over `std::alloc::System` with thread-local
    // allocation counting; never inspects or retains delegated memory.
    #[allow(unsafe_code)]
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record_alloc();
            unsafe { SystemAllocator.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record_alloc();
            unsafe { SystemAllocator.alloc_zeroed(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { SystemAllocator.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record_alloc();
            unsafe { SystemAllocator.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;

    /// Independent RK4 shooting oracle for the inextensible cantilever Euler elastica
    /// `theta''(s) = -alpha * cos(theta(s))`, `theta(0) = 0`, `theta'(1) = 0`,
    /// where `alpha = P * L^2 / (E * I)`.
    fn euler_elastica_tip(alpha: f64) -> (f64, f64, f64) {
        let shoot = |k0: f64| -> (f64, f64, f64, f64) {
            let m = 400_usize;
            let ds = 1.0_f64 / (m as f64);
            let (mut th, mut dth, mut x, mut y) = (0.0_f64, k0, 0.0_f64, 0.0_f64);
            let rhs = |t: f64, dt: f64| -> (f64, f64, f64, f64) {
                let (st, ct) = det::sin_cos(t);
                (dt, -alpha * ct, ct, st)
            };
            for _ in 0..m {
                let k1 = rhs(th, dth);
                let k2 = rhs(th + 0.5_f64 * ds * k1.0, dth + 0.5_f64 * ds * k1.1);
                let k3 = rhs(th + 0.5_f64 * ds * k2.0, dth + 0.5_f64 * ds * k2.1);
                let k4 = rhs(th + ds * k3.0, dth + ds * k3.1);
                th += ds * (k1.0 + 2.0_f64 * k2.0 + 2.0_f64 * k3.0 + k4.0) / 6.0_f64;
                dth += ds * (k1.1 + 2.0_f64 * k2.1 + 2.0_f64 * k3.1 + k4.1) / 6.0_f64;
                x += ds * (k1.2 + 2.0_f64 * k2.2 + 2.0_f64 * k3.2 + k4.2) / 6.0_f64;
                y += ds * (k1.3 + 2.0_f64 * k2.3 + 2.0_f64 * k3.3 + k4.3) / 6.0_f64;
            }
            (dth, x, y, th)
        };
        let mut lo = 0.0_f64;
        let mut hi = alpha;
        for _ in 0..64 {
            let mid = 0.5_f64 * (lo + hi);
            if shoot(mid).0 > 0.0_f64 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let (_, x, y, th) = shoot(0.5_f64 * (lo + hi));
        (x, y, th)
    }

    #[test]
    fn g0_der_kinematics_sections_exact_gradient_and_refusals() {
        // 1. Curvature binormal exact magnitude 2*tan(phi/2) & scale-invariant antiparallel guard.
        let phi = 0.73_f64;
        let (sp, cp) = det::sin_cos(phi);
        let (kb, l0, l1, jac) = curvature_binormal_with_jacobian(
            [-1.2_f64, 0.0_f64, 0.0_f64],
            [0.0_f64, 0.0_f64, 0.0_f64],
            [0.8_f64 * cp, 0.8_f64 * sp, 0.0_f64],
        )
        .unwrap();
        assert!((l0 - 1.2_f64).abs() <= 1.0e-15);
        assert!((l1 - 0.8_f64).abs() <= 1.0e-15);
        let expected_kb = 2.0_f64 * det::tan(0.5_f64 * phi);
        assert!(kb[0].abs() <= 1.0e-15 && kb[1].abs() <= 1.0e-15);
        assert!((kb[2] - expected_kb).abs() <= 1.0e-14);

        // Verify 3x9 Jacobian against central finite differences on a 3D hinge.
        let pts = [
            [0.1_f64, -0.2_f64, 0.3_f64],
            [0.45_f64, 0.12_f64, 0.18_f64],
            [0.62_f64, 0.48_f64, 0.55_f64],
        ];
        let (_, _, _, jac3) = curvature_binormal_with_jacobian(pts[0], pts[1], pts[2]).unwrap();
        let eps = 1.0e-6_f64;
        let mut max_j_err = 0.0_f64;
        for vi in 0..3 {
            for c in 0..3 {
                let mut pp = pts;
                let mut pm = pts;
                pp[vi][c] += eps;
                pm[vi][c] -= eps;
                let (kbp, _, _) = curvature_binormal(pp[0], pp[1], pp[2]).unwrap();
                let (kbm, _, _) = curvature_binormal(pm[0], pm[1], pm[2]).unwrap();
                for r in 0..3 {
                    let fd = (kbp[r] - kbm[r]) / (2.0_f64 * eps);
                    max_j_err = max_j_err.max((jac3[r][3 * vi + c] - fd).abs());
                }
            }
        }
        assert!(max_j_err < 1.0e-9_f64, "kb Jacobian err {max_j_err:.3e}");
        let _ = jac;

        // Straight rod accepted & hairpin (< 1e-4 guard) rejected at BOTH macro & micro scales.
        for &scale in &[1.0_f64, 1.0e-4_f64] {
            let (kbs, _, _) = curvature_binormal(
                [0.0_f64, 0.0_f64, 0.0_f64],
                [scale, 0.0_f64, 0.0_f64],
                [2.0_f64 * scale, 0.0_f64, 0.0_f64],
            )
            .unwrap();
            assert!(kbs.iter().all(|&c| c.abs() <= 1.0e-15_f64));
            let fold = curvature_binormal(
                [0.0_f64, 0.0_f64, 0.0_f64],
                [scale, 0.0_f64, 0.0_f64],
                [0.0_f64, 1.0e-4_f64 * scale, 0.0_f64],
            );
            assert!(matches!(fold, Err(DerRodError::AntiparallelHinge { .. })));
        }
        assert!((ROD_STRAIGHT_TOL - 1.0e-4_f64).abs() <= f64::EPSILON);

        // Parallel transport orthonormality and antipodal refusal.
        let (t0, u0, _) = make_orthonormal_frame([1.0_f64, 0.2_f64, -0.3_f64], 0.4_f64).unwrap();
        let (t1, _, _) = make_orthonormal_frame([0.3_f64, 0.9_f64, 0.4_f64], 0.0_f64).unwrap();
        let (u1, v1) = parallel_transport(t0, t1, u0).unwrap();
        let dot_tu = t1[0] * u1[0] + t1[1] * u1[1] + t1[2] * u1[2];
        let norm_u = det::sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
        let norm_v = det::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
        assert!(dot_tu.abs() <= 1.0e-15);
        assert!((norm_u - 1.0_f64).abs() <= 1.0e-15);
        assert!((norm_v - 1.0_f64).abs() <= 1.0e-15);
        assert!(matches!(
            parallel_transport(
                [1.0_f64, 0.0_f64, 0.0_f64],
                [-1.0_f64, 0.0_f64, 0.0_f64],
                [0.0_f64, 1.0_f64, 0.0_f64]
            ),
            Err(DerRodError::AntiparallelTransport { .. })
        ));

        // 2. Cross-section invariants (circular & rectangular St. Venant torsion).
        let sq = RodCrossSection::Rectangular {
            half_width_x_m: 0.5_f64,
            half_width_y_m: 0.5_f64,
        }
        .properties()
        .unwrap();
        assert!((sq.area_m2 - 1.0_f64).abs() <= 1.0e-15);
        assert!((sq.i1_m4 - 1.0_f64 / 12.0_f64).abs() <= 1.0e-15);
        assert!((sq.i2_m4 - 1.0_f64 / 12.0_f64).abs() <= 1.0e-15);
        // Exact Timoshenko infinite-series torsion constant for unit square: 0.140577.
        assert!((sq.j_torsion_m4 - 0.140_577_f64).abs() / 0.140_577_f64 < 0.002_f64);

        let strip = RodCrossSection::Rectangular {
            half_width_x_m: 10.0_f64,
            half_width_y_m: 0.05_f64,
        }
        .properties()
        .unwrap();
        let j_thin = (1.0_f64 / 3.0_f64) * 20.0_f64 * 0.1_f64 * 0.1_f64 * 0.1_f64;
        assert!((strip.j_torsion_m4 - j_thin).abs() / j_thin < 0.005_f64);

        let rect_a = RodCrossSection::Rectangular {
            half_width_x_m: 0.02_f64,
            half_width_y_m: 0.008_f64,
        }
        .properties()
        .unwrap();
        let rect_b = RodCrossSection::Rectangular {
            half_width_x_m: 0.008_f64,
            half_width_y_m: 0.02_f64,
        }
        .properties()
        .unwrap();
        assert_eq!(rect_a.i1_m4.to_bits(), rect_b.i1_m4.to_bits());
        assert_eq!(rect_a.i2_m4.to_bits(), rect_b.i2_m4.to_bits());
        assert_eq!(rect_a.j_torsion_m4.to_bits(), rect_b.j_torsion_m4.to_bits());
        assert_eq!(
            rect_a.principal_angle_offset_rad.to_bits(),
            0.0_f64.to_bits()
        );
        assert!((rect_b.principal_angle_offset_rad - FRAC_PI_2).abs() <= 1.0e-15);

        // 3. Exact analytical potential_energy_and_gradient vs central FD on a 3D non-planar,
        //    pre-curved, anisotropic rectangular rod with NON-ZERO tangent change from ref_state!
        let rest_curved = vec![
            [0.0_f64, 0.0_f64, 0.0_f64],
            [0.20_f64, 0.01_f64, 0.01_f64],
            [0.38_f64, 0.11_f64, 0.05_f64],
            [0.55_f64, 0.15_f64, 0.22_f64],
            [0.74_f64, 0.20_f64, 0.30_f64],
        ];
        let spec = DerCableSpec {
            rest_positions: rest_curved,
            section: RodCrossSection::Rectangular {
                half_width_x_m: 0.015_f64,
                half_width_y_m: 0.008_f64,
            },
            material: DerMaterial::from_young_poisson(2.0e6_f64, 0.3_f64, 1100.0_f64).unwrap(),
            damping: DerDamping::zero(),
            gravity_m_s2: [0.5_f64, -1.2_f64, -9.81_f64],
            boundary: DerBoundaryConditions::FreeFree,
        };
        let rod = DerCableComponent::new(&spec).unwrap();
        let ref_state = rod.initial_state();
        let def_pos = vec![
            [0.01_f64, -0.01_f64, 0.0_f64],
            [0.21_f64, 0.04_f64, -0.02_f64],
            [0.39_f64, 0.15_f64, 0.09_f64],
            [0.52_f64, 0.12_f64, 0.28_f64],
            [0.71_f64, 0.25_f64, 0.34_f64],
        ];
        let def_tw = vec![0.25_f64, -0.40_f64, 0.85_f64, 1.30_f64];
        let mut grad = Vec::new();
        rod.potential_energy_and_gradient(&def_pos, &def_tw, &ref_state, &mut grad)
            .unwrap();
        assert_eq!(grad.len(), rod.dof_count());

        let mut tmp_g = Vec::new();
        let mut max_rel_err = 0.0_f64;
        for j in 0..rod.dof_count() {
            let mut pp = def_pos.clone();
            let mut pm = def_pos.clone();
            let mut tp = def_tw.clone();
            let mut tm = def_tw.clone();
            if j % 4 < 3 {
                pp[j / 4][j % 4] += eps;
                pm[j / 4][j % 4] -= eps;
            } else {
                tp[j / 4] += eps;
                tm[j / 4] -= eps;
            }
            let ep = rod
                .potential_energy_and_gradient(&pp, &tp, &ref_state, &mut tmp_g)
                .unwrap();
            let em = rod
                .potential_energy_and_gradient(&pm, &tm, &ref_state, &mut tmp_g)
                .unwrap();
            let fd = (ep - em) / (2.0_f64 * eps);
            let rel = (grad[j] - fd).abs() / fd.abs().max(1.0_f64);
            max_rel_err = max_rel_err.max(rel);
        }
        assert!(
            max_rel_err < 1.0e-8_f64,
            "DER exact gradient vs FD rel err {max_rel_err:.3e}"
        );

        // 4. Typed parameter & state refusals.
        assert!(
            RodCrossSection::Circular { radius_m: 0.0_f64 }
                .validate()
                .is_err()
        );
        assert!(
            RodCrossSection::Rectangular {
                half_width_x_m: -0.01_f64,
                half_width_y_m: 0.01_f64
            }
            .validate()
            .is_err()
        );
        assert!(DerMaterial::from_young_poisson(1.0e6_f64, 0.5_f64, 1000.0_f64).is_err());
        assert!(DerMaterial::from_young_poisson(1.0e6_f64, -1.0_f64, 1000.0_f64).is_err());
        let mut bad_state = rod.initial_state();
        bad_state.ref_u[0] = [2.0_f64, 0.0_f64, 0.0_f64];
        assert!(matches!(
            rod.validate_state(&bad_state),
            Err(DerRodError::InvalidBishopFrame { edge: 0, .. })
        ));
    }

    #[test]
    fn g1_cantilever_euler_elastica_large_deflection_and_anisotropy() {
        let span = 1.0_f64;
        let radius = 0.005_f64;
        let mat = DerMaterial::from_young_poisson(1.0e7_f64, 0.3_f64, 1200.0_f64).unwrap();
        let spec = DerCableSpec::straight_cantilever(
            span,
            24,
            0.01_f64,
            RodCrossSection::Circular { radius_m: radius },
            mat,
            DerDamping::new(1.6_f64, 2.0e-3_f64).unwrap(),
            [0.0_f64; 3],
        )
        .unwrap();
        let rod = DerCableComponent::new(&spec).unwrap();
        let (ei, _) = rod.bending_rigidities_nm2();

        // Large-deflection benchmark: alpha = P * L^2 / EI = 2.0 (~44.8 deg tip rotation!).
        let alpha = 2.0_f64;
        let p_tip = alpha * ei / (span * span);
        let (x_ref, y_ref, th_ref) = euler_elastica_tip(alpha);
        assert!(th_ref > 0.75_f64, "expected large finite deflection");

        let mut st = rod.initial_state();
        for step in 1..=4 {
            let load = DerTipLoads {
                force_n: [0.0_f64, p_tip * (step as f64) / 4.0_f64, 0.0_f64],
                twist_torque_nm: 0.0_f64,
            };
            let rep = rod
                .solve_equilibrium(&mut st, &load, 120, 1.0e-10_f64)
                .unwrap();
            assert!(rep.residual_inf <= 1.0e-10_f64);
        }
        let tip = *st.positions.last().unwrap();
        let rel_x = (tip[0] / span - x_ref).abs() / x_ref;
        let rel_y = (tip[1] / span - y_ref).abs() / y_ref;
        assert!(
            rel_x < 0.005_f64 && rel_y < 0.005_f64,
            "elastica mismatch: got ({:.6}, {:.6}), ref ({:.6}, {:.6})",
            tip[0] / span,
            tip[1] / span,
            x_ref,
            y_ref
        );
        assert!(tip[2].abs() <= 1.0e-13_f64);

        // Dynamic discrete-metric damped step settling to static equilibrium at alpha = 0.5.
        let p_mod = 0.5_f64 * ei / (span * span);
        let load_mod = DerTipLoads {
            force_n: [0.0_f64, p_mod, 0.0_f64],
            twist_torque_nm: 0.0_f64,
        };
        let mut st_eq = rod.initial_state();
        rod.solve_equilibrium(&mut st_eq, &load_mod, 100, 1.0e-10_f64)
            .unwrap();
        let mut cur = rod.initial_state();
        let mut nxt = rod.initial_state();
        for _ in 0..450 {
            let rep = rod.step_into(&cur, 0.02_f64, &load_mod, &mut nxt).unwrap();
            assert!(rep.dissipated_j >= 0.0_f64);
            core::mem::swap(&mut cur, &mut nxt);
        }
        let y_dyn = cur.positions.last().unwrap()[1];
        let y_eq = st_eq.positions.last().unwrap()[1];
        assert!(
            (y_dyn - y_eq).abs() / y_eq < 0.02_f64,
            "dynamic settled y={y_dyn:.6} vs equilibrium y={y_eq:.6}"
        );

        // Anisotropic rectangular cantilever: hx = 2 * hy => I2 / I1 = 4.0.
        let rect_spec = DerCableSpec::straight_cantilever(
            span,
            16,
            0.01_f64,
            RodCrossSection::Rectangular {
                half_width_x_m: 0.012_f64,
                half_width_y_m: 0.006_f64,
            },
            mat,
            DerDamping::zero(),
            [0.0_f64; 3],
        )
        .unwrap();
        let rect_rod = DerCableComponent::new(&rect_spec).unwrap();
        let (ei1, ei2) = rect_rod.bending_rigidities_nm2();
        assert!((ei2 / ei1 - 4.0_f64).abs() <= 1.0e-14);
        // Load along principal axes of edge 0's rest frame (small-deflection linear regime).
        let u0 = rect_rod.initial_state().ref_u[0];
        let v0 = rect_rod.initial_state().ref_v[0];
        let f_small = 1.0e-3_f64 * ei1 / (span * span);
        let mut st_u = rect_rod.initial_state();
        rect_rod
            .solve_equilibrium(
                &mut st_u,
                &DerTipLoads {
                    force_n: [f_small * u0[0], f_small * u0[1], f_small * u0[2]],
                    twist_torque_nm: 0.0_f64,
                },
                80,
                2.0e-11_f64,
            )
            .unwrap();
        let mut st_v = rect_rod.initial_state();
        rect_rod
            .solve_equilibrium(
                &mut st_v,
                &DerTipLoads {
                    force_n: [f_small * v0[0], f_small * v0[1], f_small * v0[2]],
                    twist_torque_nm: 0.0_f64,
                },
                80,
                2.0e-11_f64,
            )
            .unwrap();
        let tip_u = *st_u.positions.last().unwrap();
        let tip_v = *st_v.positions.last().unwrap();
        let defl_u = det::hypot(tip_u[1], tip_u[2]);
        let defl_v = det::hypot(tip_v[1], tip_v[2]);
        let ratio = defl_v.max(defl_u) / defl_v.min(defl_u);
        assert!(
            (ratio - 4.0_f64).abs() / 4.0_f64 < 0.01_f64,
            "expected 4:1 anisotropic deflection ratio, got {ratio:.6}"
        );
    }

    #[test]
    fn g1_circular_and_rectangular_torsion_and_michell_buckling() {
        let span = 1.2_f64;
        let mat = DerMaterial::from_young_poisson(1.0e6_f64, 0.3_f64, 1000.0_f64).unwrap();

        // 1. Exact circular torsion: tau = G * J * phi / L to machine precision.
        let circ_spec = DerCableSpec::straight_cantilever(
            span,
            12,
            1.0_f64,
            RodCrossSection::Circular { radius_m: 0.01_f64 },
            mat,
            DerDamping::zero(),
            [0.0_f64; 3],
        )
        .unwrap();
        let circ = DerCableComponent::new(&circ_spec).unwrap();
        assert!((circ.twist_span_length_m() - span).abs() <= 1.0e-14);
        let tau_applied = 0.025_f64;
        let mut st_c = circ.initial_state();
        circ.solve_equilibrium(
            &mut st_c,
            &DerTipLoads {
                force_n: [0.0_f64; 3],
                twist_torque_nm: tau_applied,
            },
            20,
            1.0e-14_f64,
        )
        .unwrap();
        let phi_got = *st_c.twist.last().unwrap();
        let j_exact = 0.5_f64 * PI * det::powi(0.01_f64, 4);
        let tau_recovered = mat.shear_modulus_pa * j_exact * phi_got / span;
        assert!(
            (tau_recovered - tau_applied).abs() / tau_applied <= 1.0e-12_f64,
            "circular torsion mismatch: recovered {tau_recovered:.15e} vs {tau_applied:.15e}"
        );
        let eb = circ.energy_breakdown(&st_c).unwrap();
        assert!(
            (eb.twist_j - 0.5_f64 * tau_applied * phi_got).abs() <= 1.0e-14_f64,
            "twist strain energy mismatch"
        );

        // 2. Exact rectangular St. Venant torsion.
        let box_spec = DerCableSpec::straight_cantilever(
            span,
            12,
            1.0_f64,
            RodCrossSection::Rectangular {
                half_width_x_m: 0.015_f64,
                half_width_y_m: 0.007_f64,
            },
            mat,
            DerDamping::zero(),
            [0.0_f64; 3],
        )
        .unwrap();
        let box_rod = DerCableComponent::new(&box_spec).unwrap();
        let mut st_b = box_rod.initial_state();
        box_rod
            .solve_equilibrium(
                &mut st_b,
                &DerTipLoads {
                    force_n: [0.0_f64; 3],
                    twist_torque_nm: tau_applied,
                },
                20,
                1.0e-14_f64,
            )
            .unwrap();
        let phi_box = *st_b.twist.last().unwrap();
        let phi_box_exact = tau_applied * span / box_rod.torsional_rigidity_nm2();
        assert!((phi_box - phi_box_exact).abs() / phi_box_exact <= 1.0e-12_f64);

        // 3. Michell / Greenhill clamped-clamped torsion buckling via Sylvester inertia (LDLT).
        let l_buck = 1.0_f64;
        let cc_spec = DerCableSpec::straight_clamped_clamped(
            l_buck,
            24,
            0.05_f64,
            RodCrossSection::Circular { radius_m: 0.01_f64 },
            mat,
            DerDamping::zero(),
            0.0_f64,
            0.0_f64,
            false,
        )
        .unwrap();
        let cc = DerCableComponent::new(&cc_spec).unwrap();
        let (ei_b, _) = cc.bending_rigidities_nm2();
        let m_cc_exact = CLAMPED_CLAMPED_TORSION_BUCKLING_COEFF * ei_b / l_buck;
        let m_cc_num = cc
            .estimate_critical_twist_torque(0.5_f64 * m_cc_exact, 1.5_f64 * m_cc_exact, 28, 1.0e-6)
            .unwrap()
            .expect("expected clamped-clamped buckling root");
        let cc_rel = (m_cc_num - m_cc_exact).abs() / m_cc_exact;
        assert!(
            cc_rel < 0.015_f64,
            "clamped-clamped M_cr={m_cc_num:.6e} vs exact {m_cc_exact:.6e} (rel {cc_rel:.4})"
        );
        let (stable_lo, neg_lo) = cc
            .tangent_stability_inertia(
                &cc.uniform_torque_state(0.8_f64 * m_cc_exact).unwrap(),
                1.0e-6,
            )
            .unwrap();
        let (stable_hi, neg_hi) = cc
            .tangent_stability_inertia(
                &cc.uniform_torque_state(1.2_f64 * m_cc_exact).unwrap(),
                1.0e-6,
            )
            .unwrap();
        assert!(stable_lo && neg_lo == 0);
        assert!(!stable_hi && neg_hi >= 2);

        // 4. Pinned-pinned semi-tangential (Ziegler) torsion buckling threshold.
        let pp_spec = DerCableSpec::straight_uniform(
            l_buck,
            24,
            RodCrossSection::Circular { radius_m: 0.01_f64 },
            mat,
            DerDamping::zero(),
            [0.0_f64; 3],
            DerBoundaryConditions::PinnedPinned {
                root_twist_rad: 0.0_f64,
                tip_twist_rad: 0.0_f64,
                allow_tip_axial_slide: true,
            },
        )
        .unwrap();
        let pp = DerCableComponent::new(&pp_spec).unwrap();
        let m_pp_exact = SEMI_TANGENTIAL_PINNED_COEFF * ei_b / l_buck;
        let m_pp_num = pp
            .estimate_critical_twist_torque(0.5_f64 * m_pp_exact, 1.5_f64 * m_pp_exact, 26, 1.0e-6)
            .unwrap()
            .expect("expected pinned-pinned semi-tangential buckling root");
        assert!(
            (m_pp_num - m_pp_exact).abs() / m_pp_exact < 0.04_f64,
            "pinned-pinned M_cr={m_pp_num:.6e} vs Ziegler exact {m_pp_exact:.6e}"
        );

        // 5. Dynamic 3D helical buckling instability: decay at 0.70*M_cr, growth at 1.35*M_cr!
        let n_dyn = 16_usize;
        let dyn_spec = DerCableSpec::straight_clamped_clamped(
            l_buck,
            n_dyn,
            0.05_f64,
            RodCrossSection::Circular { radius_m: 0.01_f64 },
            mat,
            DerDamping::new(0.2_f64, 0.0_f64).unwrap(),
            0.0_f64,
            0.0_f64,
            false,
        )
        .unwrap();
        let dyn_rod = DerCableComponent::new(&dyn_spec).unwrap();
        let run_buckling = |torque_factor: f64| -> (f64, f64, f64, f64) {
            let mut cur = dyn_rod
                .uniform_torque_state(torque_factor * m_cc_exact)
                .unwrap();
            for i in 1..n_dyn {
                let s = (i as f64) / (n_dyn as f64);
                let sv = det::sin(PI * s);
                let env = sv * sv;
                let (sh, ch) = det::sin_cos(2.0_f64 * PI * s);
                cur.positions[i + 1][1] = 1.0e-4_f64 * env * ch;
                cur.positions[i + 1][2] = 1.0e-4_f64 * env * sh;
            }
            // Align initial Bishop frames with the perturbed edges.
            for e in 0..dyn_rod.edge_count() {
                let p0 = cur.positions[e];
                let p1 = cur.positions[e + 1];
                let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let len = det::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                let te = [d[0] / len, d[1] / len, d[2] / len];
                let (ue, ve) = parallel_transport(cur.ref_tangents[e], te, cur.ref_u[e]).unwrap();
                cur.ref_tangents[e] = te;
                cur.ref_u[e] = ue;
                cur.ref_v[e] = ve;
            }
            let init_amp = cur
                .positions
                .iter()
                .map(|p| det::hypot(p[1], p[2]))
                .fold(0.0_f64, f64::max);
            let init_bend = dyn_rod.energy_breakdown(&cur).unwrap().bend_j;
            let mut nxt = cur.clone();
            let zero_load = DerTipLoads::default();
            for _ in 0..400 {
                dyn_rod
                    .step_into(&cur, 0.002_f64, &zero_load, &mut nxt)
                    .unwrap();
                core::mem::swap(&mut cur, &mut nxt);
            }
            let final_amp = cur
                .positions
                .iter()
                .map(|p| det::hypot(p[1], p[2]))
                .fold(0.0_f64, f64::max);
            let final_bend = dyn_rod.energy_breakdown(&cur).unwrap().bend_j;
            (init_amp, final_amp, init_bend, final_bend)
        };

        let (a0_sub, a1_sub, _, _) = run_buckling(0.70_f64);
        let (a0_sup, a1_sup, b0_sup, b1_sup) = run_buckling(1.35_f64);
        assert!(
            a1_sub < 0.75_f64 * a0_sub,
            "subcritical mode should decay: {a0_sub:.3e} -> {a1_sub:.3e}"
        );
        assert!(
            a1_sup > 5.0_f64 * a0_sup && b1_sup > 10.0_f64 * b0_sup,
            "supercritical mode should buckle helically: amp {a0_sup:.3e} -> {a1_sup:.3e}, bend {b0_sup:.3e} -> {b1_sup:.3e}"
        );
    }

    #[test]
    fn g3_uniform_2x_frame_scale_law_circular_and_rectangular() {
        let mat = DerMaterial::from_young_poisson(3.5e6_f64, 0.33_f64, 1450.0_f64).unwrap();
        let sections = [
            RodCrossSection::Circular {
                radius_m: 0.012_f64,
            },
            RodCrossSection::Rectangular {
                half_width_x_m: 0.020_f64,
                half_width_y_m: 0.008_f64,
            },
        ];

        for sec in sections {
            let spec1 = DerCableSpec::straight_cantilever(
                0.8_f64,
                10,
                1.0_f64,
                sec,
                mat,
                DerDamping::zero(),
                [0.0_f64; 3],
            )
            .unwrap();
            let spec2 = spec1.scale_uniform(2.0_f64).unwrap();
            let r1 = DerCableComponent::new(&spec1).unwrap();
            let r2 = DerCableComponent::new(&spec2).unwrap();

            let p1 = r1.section_properties();
            let p2 = r2.section_properties();
            assert!((p2.area_m2 / p1.area_m2 - 4.0_f64).abs() <= 1.0e-14);
            assert!((p2.i1_m4 / p1.i1_m4 - 16.0_f64).abs() <= 1.0e-14);
            assert!((p2.i2_m4 / p1.i2_m4 - 16.0_f64).abs() <= 1.0e-14);
            assert!((p2.j_torsion_m4 / p1.j_torsion_m4 - 16.0_f64).abs() <= 1.0e-14);
            assert!((p2.polar_inertia_m4 / p1.polar_inertia_m4 - 16.0_f64).abs() <= 1.0e-14);
            assert!((r2.total_length_m() / r1.total_length_m() - 2.0_f64).abs() <= 1.0e-15);
            assert!((r2.total_mass_kg() / r1.total_mass_kg() - 8.0_f64).abs() <= 1.0e-14);
            assert!((r2.axial_rigidity_n() / r1.axial_rigidity_n() - 4.0_f64).abs() <= 1.0e-14);
            assert!(
                (r2.torsional_rigidity_nm2() / r1.torsional_rigidity_nm2() - 16.0_f64).abs()
                    <= 1.0e-14
            );
            assert!(
                (r2.analytical_torsional_stiffness_nm_per_rad()
                    / r1.analytical_torsional_stiffness_nm_per_rad()
                    - 8.0_f64)
                    .abs()
                    <= 1.0e-14
            );

            // Solved equilibrium torsional stiffness tau / phi = G * J / L scales by EXACT 8x
            // (catching MuJoCo 4.1.1's fixed 4x twist-scale defect!).
            let tau1 = 0.05_f64;
            let tau2 = 8.0_f64 * tau1;
            let mut s1 = r1.initial_state();
            let mut s2 = r2.initial_state();
            r1.solve_equilibrium(
                &mut s1,
                &DerTipLoads {
                    force_n: [0.0_f64; 3],
                    twist_torque_nm: tau1,
                },
                20,
                1.0e-14_f64,
            )
            .unwrap();
            r2.solve_equilibrium(
                &mut s2,
                &DerTipLoads {
                    force_n: [0.0_f64; 3],
                    twist_torque_nm: tau2,
                },
                20,
                1.0e-14_f64,
            )
            .unwrap();
            let k_tor1 = tau1 / *s1.twist.last().unwrap();
            let k_tor2 = tau2 / *s2.twist.last().unwrap();
            assert!(
                (k_tor2 / k_tor1 - 8.0_f64).abs() <= 1.0e-12_f64,
                "expected exact 8x torsional stiffness scaling under 2x frame scale, got {:.12}",
                k_tor2 / k_tor1
            );
            // Inferred shear modulus G = (tau / phi) * L / J is invariant!
            let g1 = k_tor1 * r1.twist_span_length_m() / p1.j_torsion_m4;
            let g2 = k_tor2 * r2.twist_span_length_m() / p2.j_torsion_m4;
            assert!((g1 - mat.shear_modulus_pa).abs() / mat.shear_modulus_pa <= 1.0e-12_f64);
            assert!((g2 - mat.shear_modulus_pa).abs() / mat.shear_modulus_pa <= 1.0e-12_f64);

            // Solved nonlinear equilibrium bending stiffness F / y_tip ~ EI / L^3 scales by EXACT 2x!
            // Use alpha = 2.0 (4-step continuation) so tip load (~0.15 N) sits ~1e10x above the
            // IEEE-754 axial stretching force floor (~3e-12 N for r1, ~1.2e-11 N for r2).
            let (ei1, _) = r1.bending_rigidities_nm2();
            let f1 = 2.0_f64 * ei1 / (0.8_f64 * 0.8_f64);
            let f2 = 4.0_f64 * f1; // scales tip deflection by exact 2x (identical dimensionless y/L!)
            let mut b1 = r1.initial_state();
            let mut b2 = r2.initial_state();
            for step in 1_u32..=4 {
                let frac = f64::from(step) / 4.0_f64;
                r1.solve_equilibrium(
                    &mut b1,
                    &DerTipLoads {
                        force_n: [0.0_f64, f1 * frac, 0.0_f64],
                        twist_torque_nm: 0.0_f64,
                    },
                    120,
                    1.0e-11_f64,
                )
                .unwrap();
                r2.solve_equilibrium(
                    &mut b2,
                    &DerTipLoads {
                        force_n: [0.0_f64, f2 * frac, 0.0_f64],
                        twist_torque_nm: 0.0_f64,
                    },
                    120,
                    4.0e-11_f64,
                )
                .unwrap();
            }
            let y1 = b1.positions.last().unwrap()[1];
            let y2 = b2.positions.last().unwrap()[1];
            assert!(
                (y2 / y1 - 2.0_f64).abs() <= 1.0e-10_f64,
                "bending similarity broken: y2/y1 = {:.12}",
                y2 / y1
            );
            let k_bend_ratio = (f2 / y2) / (f1 / y1);
            assert!((k_bend_ratio - 2.0_f64).abs() <= 1.0e-10_f64);
        }

        // Critical buckling torque M_cr ~ EI / L scales by exact 8x; critical twist angle is 1x.
        let cc1 = DerCableSpec::straight_clamped_clamped(
            1.0_f64,
            12,
            0.05_f64,
            RodCrossSection::Circular { radius_m: 0.01_f64 },
            mat,
            DerDamping::zero(),
            0.0_f64,
            0.0_f64,
            false,
        )
        .unwrap();
        let cc2 = cc1.scale_uniform(2.0_f64).unwrap();
        let rc1 = DerCableComponent::new(&cc1).unwrap();
        let rc2 = DerCableComponent::new(&cc2).unwrap();
        let m1_est = CLAMPED_CLAMPED_TORSION_BUCKLING_COEFF * rc1.bending_rigidities_nm2().0;
        let mcr1 = rc1
            .estimate_critical_twist_torque(0.5_f64 * m1_est, 1.5_f64 * m1_est, 24, 1.0e-6)
            .unwrap()
            .unwrap();
        let mcr2 = rc2
            .estimate_critical_twist_torque(4.0_f64 * m1_est, 12.0_f64 * m1_est, 24, 2.0e-6)
            .unwrap()
            .unwrap();
        assert!(
            (mcr2 / mcr1 - 8.0_f64).abs() < 1.0e-3_f64,
            "buckling torque 2x scale ratio = {:.6}",
            mcr2 / mcr1
        );
    }

    #[test]
    fn g5_bishop_frame_checkpoint_resume_bit_exact_and_zero_warm_alloc() {
        assert_eq!(DER_CABLE_STATE_CHARTER.codec_version, 1);
        assert_eq!(
            DER_CABLE_STATE_CHARTER.state_family,
            "der-bishop-cable-rod-1d-v1"
        );

        let mat = DerMaterial::from_young_poisson(1.5e6_f64, 0.3_f64, 1200.0_f64).unwrap();
        let spec = DerCableSpec::straight_cantilever(
            0.9_f64,
            10,
            0.5_f64,
            RodCrossSection::Rectangular {
                half_width_x_m: 0.014_f64,
                half_width_y_m: 0.008_f64,
            },
            mat,
            DerDamping::new(1.5_f64, 5.0e-4_f64).unwrap(),
            [0.0_f64, 0.0_f64, -9.81_f64],
        )
        .unwrap();
        let rod = DerCableComponent::new(&spec).unwrap();
        let dt = 0.004_f64;
        let load = DerTipLoads {
            force_n: [0.05_f64, 0.35_f64, -0.22_f64],
            twist_torque_nm: 0.08_f64,
        };

        let mut cur = rod.initial_state();
        let mut nxt = rod.initial_state();
        for step in 0..25_usize {
            let ang = 0.1_f64 * (step as f64);
            let (sa, ca) = det::sin_cos(ang);
            let rot_load = DerTipLoads {
                force_n: [0.05_f64, 0.35_f64 * ca, -0.35_f64 * sa],
                twist_torque_nm: 0.08_f64,
            };
            rod.step_into(&cur, dt, &rot_load, &mut nxt).unwrap();
            core::mem::swap(&mut cur, &mut nxt);
        }

        // Confirm genuine non-planar 3D motion & non-trivial reference twist accumulated.
        let max_dpsi = cur
            .ref_twist
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dpsi > 1.0e-5_f64,
            "expected non-zero 3D Bishop reference twist, got {max_dpsi:.3e}"
        );

        // Clearing transient scratch does NOT affect PartialEq, bit_eq, or codec words.
        let mut stripped = cur.clone();
        stripped.clear_scratch();
        assert_eq!(cur, stripped);
        assert!(cur.bit_eq(&stripped));

        let mut words_a = Vec::new();
        let mut words_b = Vec::new();
        assert!(rod.encode_state_words(&cur, &mut words_a));
        assert!(rod.encode_state_words(&stripped, &mut words_b));
        assert_eq!(words_a, words_b);

        // Corrupt tag / truncated slice refused cleanly.
        let mut bad_tag = words_a.clone();
        bad_tag[0] ^= 1;
        assert!(rod.decode_state_words(&bad_tag).is_none());
        assert!(
            rod.decode_state_words(&words_a[..words_a.len() - 1])
                .is_none()
        );

        // Checkpoint/resume bit-exactness across 25 subsequent coupled 3D steps!
        let mut resumed = rod
            .decode_state_words(&words_a)
            .expect("valid state decode");
        assert!(resumed.bit_eq(&cur));
        let mut resumed_nxt = resumed.clone();
        let load2 = DerTipLoads {
            force_n: [-0.08_f64, -0.25_f64, 0.30_f64],
            twist_torque_nm: -0.06_f64,
        };
        for _ in 0..25 {
            rod.step_into(&cur, dt, &load2, &mut nxt).unwrap();
            core::mem::swap(&mut cur, &mut nxt);
            rod.step_into(&resumed, dt, &load2, &mut resumed_nxt)
                .unwrap();
            core::mem::swap(&mut resumed, &mut resumed_nxt);
        }
        assert!(
            resumed.bit_eq(&cur),
            "checkpoint/resume diverged at bit level on Bishop frames or kinematics"
        );
        // Material frames remain strictly orthonormal after 50 3D steps.
        for e in 0..rod.edge_count() {
            let (m1, m2) = cur.material_frame(e).unwrap();
            let n1 = det::sqrt(m1[0] * m1[0] + m1[1] * m1[1] + m1[2] * m1[2]);
            let n2 = det::sqrt(m2[0] * m2[0] + m2[1] * m2[1] + m2[2] * m2[2]);
            let d12 = m1[0] * m2[0] + m1[1] * m2[1] + m1[2] * m2[2];
            assert!((n1 - 1.0_f64).abs() <= 1.0e-13);
            assert!((n2 - 1.0_f64).abs() <= 1.0e-13);
            assert!(d12.abs() <= 1.0e-13);
        }

        // Identity words are deterministic.
        let mut id1 = Vec::new();
        let mut id2 = Vec::new();
        rod.identity_words_into(&mut id1);
        rod.identity_words_into(&mut id2);
        assert_eq!(id1, id2);

        // Zero warm heap allocations across 32 consecutive step_into calls!
        let mut warm_cur = cur;
        let mut warm_nxt = nxt;
        warm_cur.warm_scratch();
        warm_nxt.warm_scratch();
        let allocs = allocations_of(&mut || {
            for _ in 0..32 {
                let _ = rod.step_into(&warm_cur, dt, &load, &mut warm_nxt).unwrap();
                core::mem::swap(&mut warm_cur, &mut warm_nxt);
            }
        });
        assert_eq!(allocs, 0, "expected 0 warm heap allocations, saw {allocs}");
    }
}

// ---------------------------------------------------------------------------
// Frozen Component v1 conformance suite (`der-rods` + `component`)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "der-rods", feature = "component"))]
mod component_conformance {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
    use fs_ports::component::Component;
    use fs_ports::component::conformance::{Case, check_component, check_zero_alloc_propose};
    use fs_solid::der_rod::{
        DerBoundaryConditions, DerCableComponent, DerCableSpec, DerDamping, DerMaterial,
        DerTipLoads, RodCrossSection,
    };

    use super::der_rod_tests::allocations_of;

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
            f(&Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 38,
                    kernel_id: 38,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            ))
        })
    }

    #[test]
    fn g0_g5_der_cable_component_v1_conformance_and_zero_alloc() {
        let charter = DerCableComponent::STATE_CHARTER.expect("STATE_CHARTER present");
        assert_eq!(charter.codec_version, 1);
        assert_eq!(charter.state_family, "der-bishop-cable-rod-1d-v1");

        let mat = DerMaterial::from_young_poisson(2.0e6_f64, 0.3_f64, 1200.0_f64).unwrap();

        // Case 1: circular cantilever under gravity, damping, 3D force & axial torque.
        let circ_spec = DerCableSpec::straight_cantilever(
            0.8_f64,
            8,
            0.5_f64,
            RodCrossSection::Circular { radius_m: 0.01_f64 },
            mat,
            DerDamping::new(1.2_f64, 4.0e-4_f64).unwrap(),
            [0.0_f64, 0.0_f64, -9.81_f64],
        )
        .unwrap();
        let circ = DerCableComponent::new(&circ_spec).unwrap();
        let mut s_circ = circ.initial_state();
        let mut s_circ_stale = circ.initial_state();
        let init_load = DerTipLoads {
            force_n: [0.04_f64, 0.25_f64, -0.15_f64],
            twist_torque_nm: 0.05_f64,
        };
        for _ in 0..5 {
            circ.step_into(&s_circ, 0.003_f64, &init_load, &mut s_circ_stale)
                .unwrap();
            core::mem::swap(&mut s_circ, &mut s_circ_stale);
        }
        // Perturb stale slot differently (and clear its scratch to prove independence).
        circ.step_into(
            &s_circ,
            0.003_f64,
            &DerTipLoads {
                force_n: [-0.3_f64, 0.1_f64, 0.4_f64],
                twist_torque_nm: -0.09_f64,
            },
            &mut s_circ_stale,
        )
        .unwrap();
        s_circ_stale.clear_scratch();

        // Case 2: pre-curved 3D anisotropic rectangular free-free rod.
        let rect_spec = DerCableSpec {
            rest_positions: vec![
                [0.0_f64, 0.0_f64, 0.0_f64],
                [0.18_f64, 0.03_f64, 0.01_f64],
                [0.35_f64, 0.10_f64, 0.06_f64],
                [0.52_f64, 0.14_f64, 0.16_f64],
                [0.70_f64, 0.22_f64, 0.24_f64],
            ],
            section: RodCrossSection::Rectangular {
                half_width_x_m: 0.015_f64,
                half_width_y_m: 0.007_f64,
            },
            material: mat,
            damping: DerDamping::new(0.8_f64, 2.0e-4_f64).unwrap(),
            gravity_m_s2: [0.0_f64, -2.0_f64, -9.81_f64],
            boundary: DerBoundaryConditions::FreeFree,
        };
        let rect = DerCableComponent::new(&rect_spec).unwrap();
        let s_rect = rect.initial_state();
        let mut s_rect_stale = rect.initial_state();
        rect.step_into(&s_rect, 0.002_f64, &init_load, &mut s_rect_stale)
            .unwrap();

        with_cx(|cx| {
            let in_circ = [0.10_f64, 0.30_f64, -0.20_f64, 0.06_f64, 300.0_f64];
            let case_circ = Case {
                state: &s_circ,
                stale: &s_circ_stale,
                dt_s: 0.003_f64,
                inputs: &in_circ,
            };
            check_component(&circ, &case_circ, cx).expect("circular Component v1 conformance");
            check_zero_alloc_propose(&circ, &case_circ, 2, 16, allocations_of, cx)
                .expect("circular zero-alloc warm propose");

            let in_rect = [-0.05_f64, 0.22_f64, 0.18_f64, -0.04_f64, 295.0_f64];
            let case_rect = Case {
                state: &s_rect,
                stale: &s_rect_stale,
                dt_s: 0.002_f64,
                inputs: &in_rect,
            };
            check_component(&rect, &case_rect, cx).expect("rectangular Component v1 conformance");
            check_zero_alloc_propose(&rect, &case_rect, 2, 16, allocations_of, cx)
                .expect("rectangular zero-alloc warm propose");

            // Component codec & identity checks.
            let mut words = Vec::new();
            assert!(circ.encode_state(&s_circ, &mut words));
            let decoded = circ.decode_state(&words).expect("decode_state");
            assert!(decoded.bit_eq(&s_circ));
            let mut id_w = Vec::new();
            circ.identity_words(&mut id_w);
            assert!(!id_w.is_empty());

            // Domain refusals on propose (non-positive Kelvin sink, dt <= 0, wrong slice len).
            let mut cand = circ.initial_state();
            let mut out = [0.0_f64; 9];
            assert!(
                circ.propose(
                    &s_circ,
                    0.003_f64,
                    &[0.0, 0.0, 0.0, 0.0, 0.0],
                    &mut cand,
                    &mut out,
                    cx
                )
                .is_err()
            );
            assert!(
                circ.propose(&s_circ, 0.0_f64, &in_circ, &mut cand, &mut out, cx)
                    .is_err()
            );
            assert!(
                circ.propose(&s_circ, 0.003_f64, &in_circ[..4], &mut cand, &mut out, cx)
                    .is_err()
            );
            assert!(
                circ.propose(&s_circ, 0.003_f64, &in_circ, &mut cand, &mut out[..8], cx)
                    .is_err()
            );
        });
    }
}
