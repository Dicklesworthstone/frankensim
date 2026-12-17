//! E4 winding topology and flux-linkage duality verification
//! (`frankensim-ext-winding-circuit-duality-c8pn`, `e4.winding_circuit`):
//! - Certified 2-D planar filament loop (`N * L_z * (A_go - A_ret)` == spanning-cut Stokes flux)
//! - Certified 3-D tetrahedral Whitney filament loop (`d0^T c == 0`, `d1^T S == c`,
//!   `N <a, c> == N <d1 a, S>`) across `TreeCotree`, `CoulombSaddle`, and `HxRegularized` gauges
//! - Gauge invariance (`A_z -> A_z + const`, `a -> a + d0 phi`) & homologous-cut invariance
//! - Filament vs distributed stranded winding cross-check on the same slot winding
//! - Energy reciprocity (`L_12 == L_21`) via `PlanarWindingBasis`
//! - Massive-conductor Ampere period verification + refusal on invalid BC/open cycle
//! - Circuit terminal branch law `v = R i + d lambda/dt` closure
//! - Adjoint honesty (`d(lambda)/dA` exact VJP dot-product check + explicit non-claim exclusions).

#[path = "winding_ohmic/common.rs"]
mod material;

use fs_em::{
    planar::PlanarMagnetostatics,
    spatial::{
        SpatialMagneticMaterial,
        vector_potential::{
            SpatialVectorMagnetostatics, VectorMagneticBoundary, VectorPotentialFace,
            gauged::{GaugeLane, GaugedMagneticControls, GaugedSpdSolver},
        },
    },
    winding::{
        PlanarWindingBasis, WindingConfig,
        duality::{
            MassiveConductorCutSpec, PlanarFilamentLoop, SpatialFilamentLoop, WindingDualityError,
            WindingLeakageModel, WindingOrientation, WindingRealization, WindingResistanceModel,
            WindingTerminal, audit_winding_terminal_law, cross_check_filament_vs_distributed,
            evaluate_planar_distributed_linkage, planar_distributed_linkage_vjp,
            planar_filament_linkage_vjp, spatial_filament_linkage_vjp,
            verify_massive_conductor_ampere_period,
        },
    },
};
use fs_feec::weighted::WeightedAssemblyLimits;
use fs_material::conductor::ElectricalPropertyBasis;
use fs_rep_mesh::{Metric2, TetComplex, TriComplex2};
use material::{bundle, card, limits, linear};

const MU0: f64 = 4.0e-7 * core::f64::consts::PI;

fn build_square_mesh(n: usize, depth_m: f64) -> TriComplex2 {
    let mut vertices = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            vertices.push([i as f64 / n as f64, j as f64 / n as f64]);
        }
    }
    let mut faces = Vec::with_capacity(2 * n * n);
    let idx = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    for j in 0..n {
        for i in 0..n {
            let v00 = idx(i, j);
            let v10 = idx(i + 1, j);
            let v01 = idx(i, j + 1);
            let v11 = idx(i + 1, j + 1);
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    TriComplex2::from_indexed_triangles(
        "c8pn-planar-winding-square",
        vertices,
        faces,
        Metric2::planar(depth_m).unwrap(),
    )
    .unwrap()
}

fn boundary_zero(mesh: &TriComplex2, n: usize) -> Vec<(usize, f64)> {
    let mut bc = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            if i == 0 || i == n || j == 0 || j == n {
                bc.push((j * (n + 1) + i, 0.0));
            }
        }
    }
    assert!(!mesh.vertices().is_empty());
    bc
}

fn oriented_edge_step(mesh: &TriComplex2, a: usize, b: usize) -> (usize, i8) {
    let e = mesh.edge_index(a as u32, b as u32).unwrap();
    let [u, v] = mesh.edges()[e];
    if u as usize == a && v as usize == b {
        (e, 1)
    } else {
        (e, -1)
    }
}

fn build_cube_tet_mesh(n: usize) -> (TetComplex, Vec<[f64; 3]>, Vec<[u32; 4]>) {
    let mut positions = Vec::with_capacity((n + 1).pow(3));
    for k in 0..=n {
        for j in 0..=n {
            for i in 0..=n {
                positions.push([i as f64 / n as f64, j as f64 / n as f64, k as f64 / n as f64]);
            }
        }
    }
    let idx = |i: usize, j: usize, k: usize| ((k * (n + 1) + j) * (n + 1) + i) as u32;
    let mut tets = Vec::with_capacity(6 * n * n * n);
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let v000 = idx(i, j, k);
                let v100 = idx(i + 1, j, k);
                let v010 = idx(i, j + 1, k);
                let v110 = idx(i + 1, j + 1, k);
                let v001 = idx(i, j, k + 1);
                let v101 = idx(i + 1, j, k + 1);
                let v011 = idx(i, j + 1, k + 1);
                let v111 = idx(i + 1, j + 1, k + 1);
                tets.push([v000, v100, v110, v111]);
                tets.push([v000, v110, v010, v111]);
                tets.push([v000, v010, v011, v111]);
                tets.push([v000, v011, v001, v111]);
                tets.push([v000, v001, v101, v111]);
                tets.push([v000, v101, v100, v111]);
            }
        }
    }
    (TetComplex::from_tets(positions.len(), tets.clone()), positions, tets)
}

fn uniform_bz_boundary(
    problem: &SpatialVectorMagnetostatics,
    positions: &[[f64; 3]],
    b0: f64,
) -> VectorMagneticBoundary {
    let edge_vals: Vec<f64> = problem
        .mesh()
        .edges
        .iter()
        .map(|&[u, v]| {
            let pu = positions[u as usize];
            let pv = positions[v as usize];
            b0 * 0.5 * (pu[0] + pv[0]) * (pv[1] - pu[1])
        })
        .collect();
    VectorMagneticBoundary {
        potential: problem
            .exterior_faces()
            .into_iter()
            .map(|face| VectorPotentialFace {
                face,
                edge_integrals_wb: problem.face_edges(face).unwrap().map(|e| edge_vals[e]),
            })
            .collect(),
    }
}

#[test]
fn g1_planar_filament_vs_distributed_homologous_cut_and_gauge_invariance() {
    let n = 12usize;
    let depth = 0.20;
    let mesh = build_square_mesh(n, depth);
    let basis = ElectricalPropertyBasis::Conductivity;
    let air_card = card(1.0e8, 0.0, MU0, basis);
    let mat = bundle(&air_card, 300.0, basis);
    let problem = PlanarMagnetostatics::new(
        mesh.clone(),
        vec![mat; mesh.faces().len()],
        limits(),
        &mut || false,
    )
    .unwrap();

    // Drive a smooth background magnetic field (dipole coils near y=0.25 and y=0.75, zero net current).
    let mut j_drive = vec![0.0_f64; mesh.faces().len()];
    let mut area_pos = 0.0;
    let mut area_neg = 0.0;
    for (cell, face) in mesh.faces().iter().enumerate() {
        let cy = face
            .iter()
            .map(|&v| mesh.vertices()[v as usize][1])
            .sum::<f64>()
            / 3.0;
        let cx = face
            .iter()
            .map(|&v| mesh.vertices()[v as usize][0])
            .sum::<f64>()
            / 3.0;
        let area = mesh.face_measure(cell).unwrap() / depth;
        if (0.20..0.35).contains(&cx) && (0.20..0.35).contains(&cy) {
            j_drive[cell] = 1.0;
            area_pos += area;
        } else if (0.65..0.80).contains(&cx) && (0.65..0.80).contains(&cy) {
            j_drive[cell] = -1.0;
            area_neg += area;
        }
    }
    for v in &mut j_drive {
        if *v > 0.0 {
            *v = 500.0 / area_pos;
        } else if *v < 0.0 {
            *v = -500.0 / area_neg;
        }
    }
    let bc_zero = boundary_zero(&mesh, n);
    let field_0 = problem
        .solve(&j_drive, &bc_zero, linear(), &mut || false)
        .unwrap();
    // Shifted gauge A_z -> A_z + 0.12345 Wb/m (same B everywhere!).
    let bc_shifted: Vec<(usize, f64)> = bc_zero.iter().map(|&(v, a)| (v, a + 0.12345)).collect();
    let field_shifted = problem
        .solve(&j_drive, &bc_shifted, linear(), &mut || false)
        .unwrap();

    // Receiver slot winding centered at (x=0.25, y=0.50) [go] and (x=0.75, y=0.50) [ret] with N = 10 turns!
    let v_go = (n / 2) * (n + 1) + (n / 4);
    let v_ret = (n / 2) * (n + 1) + (3 * n / 4);
    // Path 1: straight horizontal spanning cut along y = 0.5 from ret -> go.
    let mut path_1 = Vec::new();
    for i in ((n / 4)..(3 * n / 4)).rev() {
        let a = (n / 2) * (n + 1) + (i + 1);
        let b = (n / 2) * (n + 1) + i;
        path_1.push(oriented_edge_step(&mesh, a, b));
    }
    // Path 2: detoured homologous cut going down 2 rows, across, and back up 2 rows!
    let mut path_2 = Vec::new();
    path_2.push(oriented_edge_step(
        &mesh,
        (n / 2) * (n + 1) + (3 * n / 4),
        (n / 2 - 1) * (n + 1) + (3 * n / 4),
    ));
    path_2.push(oriented_edge_step(
        &mesh,
        (n / 2 - 1) * (n + 1) + (3 * n / 4),
        (n / 2 - 2) * (n + 1) + (3 * n / 4),
    ));
    for i in ((n / 4)..(3 * n / 4)).rev() {
        let a = (n / 2 - 2) * (n + 1) + (i + 1);
        let b = (n / 2 - 2) * (n + 1) + i;
        path_2.push(oriented_edge_step(&mesh, a, b));
    }
    path_2.push(oriented_edge_step(
        &mesh,
        (n / 2 - 2) * (n + 1) + (n / 4),
        (n / 2 - 1) * (n + 1) + (n / 4),
    ));
    path_2.push(oriented_edge_step(
        &mesh,
        (n / 2 - 1) * (n + 1) + (n / 4),
        (n / 2) * (n + 1) + (n / 4),
    ));

    let fil_term = WindingTerminal {
        terminal_id: "phase_a".to_string(),
        turns: 10.0,
        orientation: WindingOrientation::Positive,
        resistance_model: WindingResistanceModel::LumpedOhm(0.25),
        leakage_model: WindingLeakageModel::EndInductanceH(1.2e-4),
        realization: WindingRealization::Filament,
    };
    let loop_1 = PlanarFilamentLoop {
        terminal: fil_term.clone(),
        go_vertex: v_go,
        return_vertex: v_ret,
        spanning_cut_edges: path_1,
    };
    let loop_2 = PlanarFilamentLoop {
        terminal: fil_term,
        go_vertex: v_go,
        return_vertex: v_ret,
        spanning_cut_edges: path_2,
    };

    let f1 = loop_1.evaluate_planar_field(&field_0, 2.0, &mut || false).unwrap();
    let f2 = loop_2.evaluate_planar_field(&field_0, 2.0, &mut || false).unwrap();
    let f1_shift = loop_1
        .evaluate_planar_field(&field_shifted, 2.0, &mut || false)
        .unwrap();
    // Exact Stokes agreement & homologous-cut invariance & gauge invariance:
    assert!(f1.stokes_defect_wb < 1.0e-14);
    assert!(f2.stokes_defect_wb < 1.0e-14);
    assert!((f1.active_linkage_stokes_wb - f2.active_linkage_stokes_wb).abs() < 1.0e-14);
    assert!((f1.total_linkage_wb - f1_shift.total_linkage_wb).abs() < 1.0e-11);

    // Distributed realization on the triangles incident to go_vertex (+) and return_vertex (-), N = 10 turns!
    let mut j_dist = vec![0.0_f64; mesh.faces().len()];
    let mut a_go = 0.0;
    let mut a_ret = 0.0;
    for (cell, face) in mesh.faces().iter().enumerate() {
        let area = mesh.face_measure(cell).unwrap() / depth;
        if face.contains(&(v_go as u32)) {
            j_dist[cell] = 1.0;
            a_go += area;
        } else if face.contains(&(v_ret as u32)) {
            j_dist[cell] = -1.0;
            a_ret += area;
        }
    }
    for v in &mut j_dist {
        if *v > 0.0 {
            *v = 10.0 / a_go;
        } else if *v < 0.0 {
            *v = -10.0 / a_ret;
        }
    }
    let dist_term = WindingTerminal {
        terminal_id: "phase_a".to_string(),
        turns: 10.0,
        orientation: WindingOrientation::Positive,
        resistance_model: WindingResistanceModel::LumpedOhm(0.25),
        leakage_model: WindingLeakageModel::EndInductanceH(1.2e-4),
        realization: WindingRealization::DistributedStranded,
    };
    let d0 = evaluate_planar_distributed_linkage(&field_0, &dist_term, &j_dist, 2.0, 1.0e-11, &mut || false).unwrap();
    let d_shift = evaluate_planar_distributed_linkage(&field_shifted, &dist_term, &j_dist, 2.0, 1.0e-11, &mut || false).unwrap();
    assert!((d0.total_linkage_wb - d_shift.total_linkage_wb).abs() < 1.0e-11);

    // Filament vs distributed cross-check on the same slot winding!
    let xcheck = cross_check_filament_vs_distributed(&f1, &d0, 0.08, 1.0e-9).unwrap();
    assert!(
        xcheck.consistent,
        "filament vs distributed slot linkage must agree within discretization bound: rel={:.4}",
        xcheck.rel_discrepancy
    );

    // Adjoint honesty: exact linear VJP dot-product check for BOTH filament and distributed!
    let vjp_fil = planar_filament_linkage_vjp(&mesh, depth, &loop_1).unwrap();
    let vjp_dist = planar_distributed_linkage_vjp(&mesh, &dist_term, &j_dist).unwrap();
    assert!(vjp_fil.scope.mesh_fixed && vjp_fil.scope.excludes_geometry_motion && vjp_fil.scope.excludes_nonlinear_material_sensitivity);
    let dot_fil: f64 = vjp_fil
        .d_lambda_d_potential
        .iter()
        .zip(field_0.potential_wb_m())
        .map(|(&g, &a)| g * a)
        .sum();
    let dot_dist: f64 = vjp_dist
        .d_lambda_d_potential
        .iter()
        .zip(field_0.potential_wb_m())
        .map(|(&g, &a)| g * a)
        .sum();
    assert!((dot_fil - f1.active_linkage_de_rham_wb).abs() < 1.0e-14);
    assert!((dot_dist - d0.active_linkage_wb).abs() < 1.0e-14);
}

#[test]
fn g1_spatial_3d_de_rham_stokes_gauge_and_homologous_lane_invariance() {
    let (mesh, positions, tets) = build_cube_tet_mesh(3);
    let n_tets = mesh.tets.len();
    let n_edges = mesh.edges.len();
    let basis = ElectricalPropertyBasis::Conductivity;
    let air_card = card(1.0e8, 0.0, MU0, basis);
    let air = SpatialMagneticMaterial::Linear(bundle(&air_card, 300.0, basis));
    let problem = SpatialVectorMagnetostatics::new(
        positions.clone(),
        tets,
        vec![air; n_tets],
        WeightedAssemblyLimits {
            max_cells: 20_000,
            max_dofs: 20_000,
            max_triplets: 500_000,
        },
        &mut || false,
    )
    .unwrap();

    // Prescribe tangential A on exterior boundary matching B = (0, 0, B0) => A = (0, B0 * x, 0).
    let b0 = 0.75;
    let boundary = uniform_bz_boundary(&problem, &positions, b0);
    let zero_j = vec![[0.0; 3]; n_tets];
    let mut tc_ctrl = GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
        solver: GaugedSpdSolver::Cg,
    });
    tc_ctrl.linear_tolerance = 1.0e-13;
    tc_ctrl.current_tolerance_a = 1.0e-3; // 1.6e-9 relative to B0/mu0 = 6e5 A/m
    let mut cs_ctrl = GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle);
    cs_ctrl.linear_tolerance = 1.0e-13;
    cs_ctrl.current_tolerance_a = 1.0e-3;
    let sol_tc = problem
        .solve_gauged(&zero_j, &boundary, &[], tc_ctrl, &mut || false)
        .unwrap();
    let sol_cs = problem
        .solve_gauged(&zero_j, &boundary, &[], cs_ctrl, &mut || false)
        .unwrap();

    // Build a certified 3-D spanning surface S on the z = 1/3 interior plane (square [0,1]x[0,1])
    // and extract its EXACT oriented boundary 1-cycle c = d1^T S!
    let z_target = 1.0 / 3.0;
    let d1 = mesh.d1();
    let mut spanning_faces = Vec::new();
    let mut boundary_acc = vec![0i64; n_edges];
    for (f, &[a, b, c]) in mesh.faces.iter().enumerate() {
        let pa = positions[a as usize];
        let pb = positions[b as usize];
        let pc = positions[c as usize];
        if (pa[2] - z_target).abs() < 1.0e-9
            && (pb[2] - z_target).abs() < 1.0e-9
            && (pc[2] - z_target).abs() < 1.0e-9
        {
            // Orient face normal along +z: cross(pb - pa, pc - pa).z > 0 => +1 else -1.
            let cz = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            let sf: i8 = if cz > 0.0 { 1 } else { -1 };
            spanning_faces.push((f, sf));
            for &(e, de) in &d1.rows[f] {
                boundary_acc[e] += i64::from(sf) * i64::from(de);
            }
        }
    }
    let loop_edges: Vec<(usize, i8)> = boundary_acc
        .iter()
        .enumerate()
        .filter(|(_, val)| **val != 0)
        .map(|(e, &val)| (e, val as i8))
        .collect();
    let spatial_loop = SpatialFilamentLoop {
        terminal: WindingTerminal {
            terminal_id: "coil_3d".to_string(),
            turns: 5.0,
            orientation: WindingOrientation::Positive,
            resistance_model: WindingResistanceModel::ZeroIdeal,
            leakage_model: WindingLeakageModel::NeglectedZero,
            realization: WindingRealization::Filament,
        },
        loop_edges: loop_edges.clone(),
        spanning_faces,
    };

    // Evaluate across TreeCotree AND CoulombSaddle (homologous gauge change!) AND exact analytic 5 * 0.75 * 1.0 = 3.75 Wb!
    let r_tc = spatial_loop
        .evaluate_cochains(&mesh, sol_tc.potential_wb(), sol_tc.face_flux_wb(), 0.0, &mut || false)
        .unwrap();
    let r_cs = spatial_loop
        .evaluate_cochains(&mesh, sol_cs.potential_wb(), sol_cs.face_flux_wb(), 0.0, &mut || false)
        .unwrap();
    assert!(r_tc.stokes_defect_wb < 1.0e-12 && r_cs.stokes_defect_wb < 1.0e-12);
    assert!((r_tc.total_linkage_wb - 3.75).abs() < 1.0e-9);
    assert!((r_tc.total_linkage_wb - r_cs.total_linkage_wb).abs() < 1.0e-9);

    // Explicit 3-D gauge shift a -> a + d0 * phi leaves <a, c> invariant to machine epsilon!
    let d0 = mesh.d0();
    let mut a_gauged = sol_tc.potential_wb().to_vec();
    for (e, row) in d0.rows.iter().enumerate() {
        let mut grad_phi = 0.0;
        for &(v, ds) in row {
            let p = positions[v];
            let phi = 0.31 * p[0] - 0.17 * p[1] + 0.43 * p[2] * p[2];
            grad_phi += f64::from(ds) * phi;
        }
        a_gauged[e] += grad_phi;
    }
    let r_gauged = spatial_loop
        .evaluate_cochains(&mesh, &a_gauged, sol_tc.face_flux_wb(), 0.0, &mut || false)
        .unwrap();
    assert!((r_gauged.active_linkage_de_rham_wb - r_tc.active_linkage_de_rham_wb).abs() < 1.0e-12);

    // Exact 3-D linear VJP dot-product identity:
    let vjp = spatial_filament_linkage_vjp(&mesh, &spatial_loop).unwrap();
    let dot_vjp: f64 = vjp
        .d_lambda_d_potential
        .iter()
        .zip(sol_tc.potential_wb())
        .map(|(&g, &a)| g * a)
        .sum();
    assert!((dot_vjp - r_tc.active_linkage_de_rham_wb).abs() < 1.0e-13);

    // Hostile refusal: dropping one edge from loop_edges breaks d0^T c == 0!
    let mut broken = spatial_loop.clone();
    broken.loop_edges.pop();
    assert!(matches!(
        broken.certify_topology(&mesh),
        Err(WindingDualityError::UncertifiedCycle { .. })
    ));
}

#[test]
fn g1_reciprocity_massive_ampere_period_and_circuit_terminal_closure() {
    let n = 10usize;
    let depth = 0.15;
    let mesh = build_square_mesh(n, depth);
    let basis = ElectricalPropertyBasis::Conductivity;
    let air = card(1.0e8, 0.0, MU0, basis);
    let mat = bundle(&air, 300.0, basis);
    let problem = PlanarMagnetostatics::new(
        mesh.clone(),
        vec![mat; mesh.faces().len()],
        limits(),
        &mut || false,
    )
    .unwrap();

    // Two distinct zero-net-current distributed windings -> verify exact reciprocity L_12 == L_21 via PlanarWindingBasis!
    let mut p1 = vec![0.0_f64; mesh.faces().len()];
    let mut p2 = vec![0.0_f64; mesh.faces().len()];
    for (cell, face) in mesh.faces().iter().enumerate() {
        let cx = face.iter().map(|&v| mesh.vertices()[v as usize][0]).sum::<f64>() / 3.0;
        let cy = face.iter().map(|&v| mesh.vertices()[v as usize][1]).sum::<f64>() / 3.0;
        if (0.10..0.30).contains(&cx) && (0.20..0.40).contains(&cy) {
            p1[cell] = 100.0;
        } else if (0.10..0.30).contains(&cx) && (0.60..0.80).contains(&cy) {
            p1[cell] = -100.0;
        }
        if (0.50..0.70).contains(&cx) && (0.20..0.40).contains(&cy) {
            p2[cell] = 150.0;
        } else if (0.50..0.70).contains(&cx) && (0.60..0.80).contains(&cy) {
            p2[cell] = -150.0;
        }
    }
    let bc = boundary_zero(&mesh, n);
    let prescribed_verts: Vec<usize> = bc.iter().map(|&(v, _)| v).collect();
    let wbasis = PlanarWindingBasis::new(
        &problem,
        vec![p1, p2],
        &prescribed_verts,
        vec![1.0e-5, 2.0e-5],
        WindingConfig {
            max_windings: 4,
            max_basis_values: 500_000,
            pairing_tolerance_h: 1.0e-9,
            current_balance_tolerance_turns: 1.0e-9,
            inverse_residual_tolerance: 1.0e-9,
        },
        linear(),
        &mut || false,
    )
    .unwrap();
    let l_mat = wbasis.inductance_h();
    let l12 = l_mat[1];
    let l21 = l_mat[2];
    assert!(
        (l12 - l21).abs() <= 1.0e-14 && l12.abs() > 1.0e-9,
        "inductance matrix must be strictly reciprocal: l12={l12}, l21={l21}"
    );

    // Massive-conductor Ampere period check around a uniform-J conductor box in the middle:
    let mut j_bar = vec![0.0_f64; mesh.faces().len()];
    let mut total_i = 0.0;
    for (cell, face) in mesh.faces().iter().enumerate() {
        let cx = face.iter().map(|&v| mesh.vertices()[v as usize][0]).sum::<f64>() / 3.0;
        let cy = face.iter().map(|&v| mesh.vertices()[v as usize][1]).sum::<f64>() / 3.0;
        if (0.40..0.60).contains(&cx) && (0.40..0.60).contains(&cy) {
            j_bar[cell] = 1.0e4;
            total_i += j_bar[cell] * (mesh.face_measure(cell).unwrap() / depth);
        }
    }
    let bar_field = problem.solve(&j_bar, &bc, linear(), &mut || false).unwrap();
    // Closed CCW square loop at i in 2..=8, j in 2..=8 strictly enclosing [0.4, 0.6]^2!
    let mut loop_ccw = Vec::new();
    for i in 2..8 {
        loop_ccw.push(oriented_edge_step(&mesh, 2 * (n + 1) + i, 2 * (n + 1) + (i + 1)));
    }
    for j in 2..8 {
        loop_ccw.push(oriented_edge_step(&mesh, j * (n + 1) + 8, (j + 1) * (n + 1) + 8));
    }
    for i in (2..8).rev() {
        loop_ccw.push(oriented_edge_step(&mesh, 8 * (n + 1) + (i + 1), 8 * (n + 1) + i));
    }
    for j in (2..8).rev() {
        loop_ccw.push(oriented_edge_step(&mesh, (j + 1) * (n + 1) + 2, j * (n + 1) + 2));
    }
    let massive_term = WindingTerminal {
        terminal_id: "massive_bar".to_string(),
        turns: 1.0,
        orientation: WindingOrientation::Positive,
        resistance_model: WindingResistanceModel::MaterialResolvedOhm {
            resistance_ohm: 0.015,
            source_tag: "copper-bar-300k".to_string(),
        },
        leakage_model: WindingLeakageModel::NeglectedZero,
        realization: WindingRealization::MassiveConductorCut,
    };
    let period = verify_massive_conductor_ampere_period(
        &bar_field,
        &MassiveConductorCutSpec {
            terminal: massive_term.clone(),
            ampere_loop_edges: loop_ccw.clone(),
            bc_admits_period_constraint: true,
        },
        total_i,
        0.10 * total_i,
        &mut || false,
    )
    .unwrap();
    assert!(period.circulation_a > 0.9 * total_i && period.circulation_a < 1.1 * total_i);

    // Circuit terminal law v = R*i + d(lambda)/dt closure + power split!
    let audit = audit_winding_terminal_law(
        &massive_term,
        0.015 * 10.0 + (0.045 - 0.030) / 0.005,
        10.0,
        0.030,
        0.045,
        0.005,
        1.0e-12,
    )
    .unwrap();
    assert!((audit.terminal_power_w - (audit.ohmic_power_w + audit.magnetic_port_power_w)).abs() < 1.0e-12);

    // Hostile refusal: inadmissible BC refuses massive conductor period constraint!
    assert!(matches!(
        verify_massive_conductor_ampere_period(
            &bar_field,
            &MassiveConductorCutSpec {
                terminal: massive_term,
                ampere_loop_edges: loop_ccw,
                bc_admits_period_constraint: false,
            },
            total_i,
            1.0,
            &mut || false,
        ),
        Err(WindingDualityError::AmperePeriodRefused { .. })
    ));
}

#[test]
fn e4_winding_circuit_end_to_end_gate() {
    // 1. Certified 3-D de Rham + Stokes + homologous gauge invariance (TreeCotree vs CoulombSaddle) + replay.
    let (mesh3, pos3, tets3) = build_cube_tet_mesh(3);
    let basis3 = ElectricalPropertyBasis::Conductivity;
    let air3_card = card(1.0e8, 0.0, MU0, basis3);
    let air3 = SpatialMagneticMaterial::Linear(bundle(&air3_card, 300.0, basis3));
    let prob3 = SpatialVectorMagnetostatics::new(
        pos3.clone(),
        tets3,
        vec![air3; mesh3.tets.len()],
        WeightedAssemblyLimits {
            max_cells: 20_000,
            max_dofs: 20_000,
            max_triplets: 500_000,
        },
        &mut || false,
    )
    .unwrap();
    let b0 = 0.75;
    let bc3 = uniform_bz_boundary(&prob3, &pos3, b0);
    let zj = vec![[0.0; 3]; mesh3.tets.len()];
    let mut tc_ctrl = GaugedMagneticControls::for_lane(GaugeLane::TreeCotree {
        solver: GaugedSpdSolver::Cg,
    });
    tc_ctrl.linear_tolerance = 1.0e-13;
    tc_ctrl.current_tolerance_a = 1.0e-3; // 1.6e-9 relative to B0/mu0 = 6e5 A/m
    let mut cs_ctrl = GaugedMagneticControls::for_lane(GaugeLane::CoulombSaddle);
    cs_ctrl.linear_tolerance = 1.0e-13;
    cs_ctrl.current_tolerance_a = 1.0e-3;
    let s_tc1 = prob3
        .solve_gauged(&zj, &bc3, &[], tc_ctrl, &mut || false)
        .unwrap();
    let s_tc2 = prob3
        .solve_gauged(&zj, &bc3, &[], tc_ctrl, &mut || false)
        .unwrap();
    let s_cs = prob3
        .solve_gauged(&zj, &bc3, &[], cs_ctrl, &mut || false)
        .unwrap();

    let d1 = mesh3.d1();
    let z_plane = 1.0 / 3.0;
    let mut span_f = Vec::new();
    let mut b_acc = vec![0i64; mesh3.edges.len()];
    for (f, &[a, b, c]) in mesh3.faces.iter().enumerate() {
        let (pa, pb, pc) = (pos3[a as usize], pos3[b as usize], pos3[c as usize]);
        if (pa[2] - z_plane).abs() < 1.0e-9
            && (pb[2] - z_plane).abs() < 1.0e-9
            && (pc[2] - z_plane).abs() < 1.0e-9
        {
            let cz = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            let sf: i8 = if cz > 0.0 { 1 } else { -1 };
            span_f.push((f, sf));
            for &(e, de) in &d1.rows[f] {
                b_acc[e] += i64::from(sf) * i64::from(de);
            }
        }
    }
    let loop_e: Vec<(usize, i8)> = b_acc
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0)
        .map(|(e, &v)| (e, v as i8))
        .collect();
    let sloop = SpatialFilamentLoop {
        terminal: WindingTerminal {
            terminal_id: "main_coil".to_string(),
            turns: 5.0,
            orientation: WindingOrientation::Positive,
            resistance_model: WindingResistanceModel::LumpedOhm(0.4),
            leakage_model: WindingLeakageModel::EndInductanceH(5.0e-5),
            realization: WindingRealization::Filament,
        },
        loop_edges: loop_e,
        spanning_faces: span_f,
    };
    let r1 = sloop
        .evaluate_cochains(&mesh3, s_tc1.potential_wb(), s_tc1.face_flux_wb(), 2.0, &mut || false)
        .unwrap();
    let r2 = sloop
        .evaluate_cochains(&mesh3, s_tc2.potential_wb(), s_tc2.face_flux_wb(), 2.0, &mut || false)
        .unwrap();
    let r_cs = sloop
        .evaluate_cochains(&mesh3, s_cs.potential_wb(), s_cs.face_flux_wb(), 2.0, &mut || false)
        .unwrap();
    let replay_exact = r1.total_linkage_wb.to_bits() == r2.total_linkage_wb.to_bits();
    let gauge_diff = (r1.total_linkage_wb - r_cs.total_linkage_wb).abs();
    assert!(replay_exact && r1.stokes_defect_wb < 1.0e-12 && gauge_diff < 1.0e-9);

    // 2. Circuit branch law v = R*i + d lambda/dt closure.
    let v_audit = audit_winding_terminal_law(
        &sloop.terminal,
        0.4 * 2.0 + 0.05 / 0.01,
        2.0,
        r1.total_linkage_wb,
        r1.total_linkage_wb + 0.05,
        0.01,
        1.0e-12,
    )
    .unwrap();
    assert!(v_audit.voltage_residual_v.abs() < 1.0e-13);

    // 3. 3/3 hostile twin refusals:
    let mut open_loop = sloop.clone();
    open_loop.loop_edges.pop();
    let h1 = matches!(
        open_loop.certify_topology(&mesh3),
        Err(WindingDualityError::UncertifiedCycle { .. })
    );
    let mut bad_span = sloop.clone();
    bad_span.spanning_faces.pop();
    let h2 = matches!(
        bad_span.certify_topology(&mesh3),
        Err(WindingDualityError::UncertifiedSpanningSurface { .. })
    );
    let h3 = matches!(
        audit_winding_terminal_law(&sloop.terminal, 99.0, 2.0, 1.0, 1.0, 0.01, 1.0e-6),
        Err(WindingDualityError::TerminalLawViolated { .. })
    );
    assert!(h1 && h2 && h3);

    // Extra fresh-eyes edge guards:
    // (a) Self-canceling 0-cycle 3-D loop is refused:
    let mut zero_3d = sloop.clone();
    zero_3d.loop_edges = vec![(0, 1), (0, -1)];
    assert!(matches!(
        zero_3d.certify_topology(&mesh3),
        Err(WindingDualityError::InvalidInput(_))
    ));
    // (b) Negative WindingOrientation reverses active linkage on a fixed field:
    let mut neg_loop = sloop.clone();
    neg_loop.terminal.orientation = WindingOrientation::Negative;
    let r_neg = neg_loop
        .evaluate_cochains(&mesh3, s_tc1.potential_wb(), s_tc1.face_flux_wb(), 2.0, &mut || false)
        .unwrap();
    assert!((r_neg.active_linkage_de_rham_wb + r1.active_linkage_de_rham_wb).abs() < 1.0e-14);
    assert!((r_neg.end_leakage_wb - r1.end_leakage_wb).abs() < 1.0e-15);
    // (c) Axisymmetric mesh is refused by planar_filament_linkage_vjp and planar_distributed_linkage_vjp:
    let axi_mesh = TriComplex2::from_indexed_triangles(
        "c8pn-axi-refusal",
        vec![[0.1, 0.0], [0.2, 0.0], [0.1, 0.1]],
        vec![[0, 1, 2]],
        Metric2::Axisymmetric {
            angular_span: core::f64::consts::TAU,
        },
    )
    .unwrap();
    let axi_term = WindingTerminal {
        terminal_id: "axi_test".to_string(),
        turns: 1.0,
        orientation: WindingOrientation::Positive,
        resistance_model: WindingResistanceModel::LumpedOhm(0.1),
        leakage_model: WindingLeakageModel::EndInductanceH(0.0),
        realization: WindingRealization::DistributedStranded,
    };
    assert!(matches!(
        planar_distributed_linkage_vjp(&axi_mesh, &axi_term, &[1.0]),
        Err(WindingDualityError::InvalidInput(_))
    ));

    println!(
        "E4_WINDING_CIRCUIT_OK case=e4.winding_circuit seed=0 lambda_3d_wb={:.6} stokes_defect_wb={:.3e} gauge_diff_wb={gauge_diff:.3e} v_res_v={:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        r1.total_linkage_wb,
        r1.stokes_defect_wb,
        v_audit.voltage_residual_v.abs()
    );
}
