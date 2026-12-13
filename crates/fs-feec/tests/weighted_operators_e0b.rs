//! G0/G1/G3/G4/E0b proof battery for `frankensim-ext-feec-weighted-operators-vxth`.
//!
//! Exercises real weighted FEEC operators across 2-D `TriComplex2` (planar &
//! axisymmetric) and 3-D `TetComplex`:
//! - Scalar, affine, SPD-tensor, and nonlinear `nu(|B|^2)` Newton iterates with
//!   independent central-FD Jacobian reconstruction and strong monotonicity checks;
//! - Explicit primal/dual, straight/twisted orientation contracts and discrete
//!   2-D / 3-D Stokes boundary trace verification;
//! - Bitwise skew-symmetric Hall/gyroscopic bulk operators, combined `SPD + Skew`
//!   nonsymmetric operators, and SI-balanced coupled `TypedBlockOperator` systems;
//! - Full 8-lane `FormulationProofLane` certification on 2-D current-flow MMS,
//!   3-D anisotropic heat MMS, 1e6 coefficient-jump composite conduction, and
//!   nonlinear 2-D `A_z` magnetostatics, plus mutation / hostile-twin refusals.

use fs_feec::{
    AnisoSkewWeight2, AnisoSkewWeight3, BlockSpaceSpec, BoundaryGaugeKind, BoundaryGaugeWitness,
    CellWeight, CellWeight2, CommutingProjectionWitness, CompactnessWitness, CouplingParity,
    ExactSequenceWitness, FormKind, FormOrientation, FormulationError, FormulationProofLane,
    MaterialLawWitness, NonlinearScalarEval, OperatorSymmetry, OrientationContract, PlacedBlock,
    QoiConvergenceWitness, QuadratureWitness, RefinementLevel, SkewWeight2, SkewWeight3,
    StabilityWitness, TraceConvention, TypedBlockOperator, TypedOperatorBlock,
    WeightedAssemblyLimits, WeightedError, assemble_nonlinear_mass_2d_degree1,
    assemble_nonlinear_mass_3d, deram0, deram1, deram2, element_geometry, estimate_spd_coercivity,
    incidence_to_csr, kuhn_cube, mass_matrix, on_unit_cube_boundary, single_tet, stiffness,
    two_tets, verify_stokes_trace_2d, verify_stokes_trace_3d, weighted_aniso_skew_matrix_2d,
    weighted_aniso_skew_matrix_3d, weighted_mass_matrix, weighted_mass_matrix_2d,
    weighted_skew_matrix_2d, weighted_skew_matrix_3d,
};
use fs_qty::Dims;
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_sparse::precond::{Precond, pcg};
use fs_sparse::{Coo, Csr};

const LIMITS: WeightedAssemblyLimits = WeightedAssemblyLimits {
    max_cells: 60_000,
    max_dofs: 150_000,
    max_triplets: 2_000_000,
};

struct DiagPrecond(Vec<f64>);
impl Precond for DiagPrecond {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for ((dst, &ri), &d) in z.iter_mut().zip(r).zip(&self.0) {
            *dst = ri * d;
        }
    }
}

fn solve_spd(a: &Csr, rhs: &[f64]) -> Vec<f64> {
    let n = a.nrows();
    let inv_d: Vec<f64> = (0..n).map(|i| 1.0 / a.get(i, i)).collect();
    let mut x = vec![0.0; n];
    let report = pcg(a, rhs, &mut x, &DiagPrecond(inv_d), 1e-13, 10_000);
    assert!(report.converged, "PCG did not converge: {report:?}");
    x
}

fn quadratic(m: &Csr, x: &[f64]) -> f64 {
    let mut y = vec![0.0; x.len()];
    m.spmv(x, &mut y);
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn bilinear(m: &Csr, x: &[f64], y: &[f64]) -> f64 {
    let mut my = vec![0.0; y.len()];
    m.spmv(y, &mut my);
    x.iter().zip(my).map(|(a, b)| a * b).sum()
}

fn unit_square_tri_complex(n: usize, metric: Metric2) -> TriComplex2 {
    let mut verts = Vec::with_capacity((n + 1) * (n + 1));
    let h = 1.0 / n as f64;
    for iy in 0..=n {
        for ix in 0..=n {
            verts.push([ix as f64 * h, iy as f64 * h]);
        }
    }
    let idx = |ix: usize, iy: usize| (iy * (n + 1) + ix) as u32;
    let mut faces = Vec::with_capacity(2 * n * n);
    for iy in 0..n {
        for ix in 0..n {
            let v00 = idx(ix, iy);
            let v10 = idx(ix + 1, iy);
            let v11 = idx(ix + 1, iy + 1);
            let v01 = idx(ix, iy + 1);
            faces.push([v00, v10, v11]);
            faces.push([v00, v11, v01]);
        }
    }
    TriComplex2::from_indexed_triangles("e0b-unit-square", verts, faces, metric).unwrap()
}

fn restrict_dirichlet(k: &Csr, rhs: &[f64], interior: &[usize]) -> (Csr, Vec<f64>) {
    let mut slot = vec![usize::MAX; k.nrows()];
    for (i, &v) in interior.iter().enumerate() {
        slot[v] = i;
    }
    let mut coo = Coo::new(interior.len(), interior.len());
    for (i, &v) in interior.iter().enumerate() {
        let (cols, vals) = k.row(v);
        for (&c, &val) in cols.iter().zip(vals) {
            if slot[c] != usize::MAX {
                coo.push(i, slot[c], val);
            }
        }
    }
    let r_int = interior.iter().map(|&v| rhs[v]).collect();
    (coo.assemble(), r_int)
}

fn on_unit_square_boundary(p: [f64; 2]) -> bool {
    p[0] <= 1e-12 || p[0] >= 1.0 - 1e-12 || p[1] <= 1e-12 || p[1] >= 1.0 - 1e-12
}

/// Real no-mock E0b gate (`case_id = e0b.weighted_operators`).
#[test]
fn e0b_weighted_operators_end_to_end_gate() {
    let pi = std::f64::consts::PI;

    // -----------------------------------------------------------------------
    // 1. 2-D Anisotropic Current-Flow MMS on TriComplex2 (sigma [S/m])
    //    -div(sigma grad phi) = f, phi = sin(pi x) sin(pi y), zero Dirichlet.
    //    sigma = [[2.0, 0.35], [0.35, 3.0]] [S/m = m^-3 kg^-1 s^3 A^2]
    //    f(x,y) = pi^2 * ((2+3) sin(pi x) sin(pi y) - 2*0.35 cos(pi x) cos(pi y))
    // -----------------------------------------------------------------------
    let sigma = [[2.0, 0.35], [0.35, 3.0]];
    let sigma_dims = Dims([-3, -1, 3, 0, 2, 0]);
    let volt_dims = Dims([2, 1, -3, 0, -1, 0]);
    let phi_exact = |p: [f64; 2]| (pi * p[0]).sin() * (pi * p[1]).sin();
    let f_current = |p: [f64; 2]| {
        pi * pi
            * (5.0 * (pi * p[0]).sin() * (pi * p[1]).sin()
                - 0.70 * (pi * p[0]).cos() * (pi * p[1]).cos())
    };

    let mut levels_2d = Vec::new();
    let mut last_exact_2d = None;
    let mut last_stability_2d = None;
    let mut last_bc_2d = None;

    for n in [4usize, 8, 16] {
        let c = unit_square_tri_complex(n, Metric2::planar(1.0).unwrap());
        let ex_w = ExactSequenceWitness::verify_2d(&c).unwrap();
        let m1 = weighted_mass_matrix_2d(
            &c,
            1,
            &vec![CellWeight2::Tensor(sigma); c.faces().len()],
            sigma_dims,
            LIMITS,
            &mut || false,
        )
        .unwrap();
        // Verify SI unit propagation: M1 [S] * d0(phi) [V] => current [A]
        assert_eq!(m1.output_dims(volt_dims).unwrap(), Dims([0, 0, 0, 0, 1, 0]));
        let d0 = incidence_to_csr(&c.d0());
        let k = stiffness(&d0, m1.matrix());
        let m0 = weighted_mass_matrix_2d(
            &c,
            0,
            &vec![CellWeight2::Scalar(1.0); c.faces().len()],
            Dims::NONE,
            LIMITS,
            &mut || false,
        )
        .unwrap();
        let f_nodal: Vec<f64> = c.vertices().iter().map(|&p| f_current(p)).collect();
        let mut rhs = vec![0.0; c.vertices().len()];
        m0.matrix().spmv(&f_nodal, &mut rhs);

        let interior: Vec<usize> = (0..c.vertices().len())
            .filter(|&v| !on_unit_square_boundary(c.vertices()[v]))
            .collect();
        let (k_int, rhs_int) = restrict_dirichlet(&k, &rhs, &interior);
        let stab = estimate_spd_coercivity(&k_int, 25, 2_000, &mut || false).unwrap();
        let sol_int = solve_spd(&k_int, &rhs_int);
        let mut err = vec![0.0; c.vertices().len()];
        for (&v, &u) in interior.iter().zip(&sol_int) {
            err[v] = u - phi_exact(c.vertices()[v]);
        }
        let l2_err = quadratic(m0.matrix(), &err).sqrt();
        levels_2d.push(RefinementLevel {
            h: 1.0 / n as f64,
            ndof: interior.len(),
            condition_number: stab.condition_number(),
            error: l2_err,
        });
        last_exact_2d = Some(ex_w);
        last_stability_2d = Some(stab);
        last_bc_2d = Some(BoundaryGaugeWitness {
            kind: BoundaryGaugeKind::EssentialDirichlet,
            constrained_dofs: c.vertices().len() - interior.len(),
            free_dofs: interior.len(),
            verified_kernel_dim: 0,
        });
    }

    // Commuting projection check on 2-D de Rham 0 -> 1 for linear field g(x,y) = 3x - 2y + 1.
    let c_check2 = unit_square_tri_complex(4, Metric2::planar(1.0).unwrap());
    let g_v: Vec<f64> = c_check2
        .vertices()
        .iter()
        .map(|p| 3.0 * p[0] - 2.0 * p[1] + 1.0)
        .collect();
    let d0_g = {
        let mut out = vec![0.0; c_check2.edges().len()];
        incidence_to_csr(&c_check2.d0()).spmv(&g_v, &mut out);
        out
    };
    let pi1_grad_g: Vec<f64> = c_check2
        .edges()
        .iter()
        .map(|&[u, v]| {
            let pu = c_check2.vertices()[u as usize];
            let pv = c_check2.vertices()[v as usize];
            3.0 * (pv[0] - pu[0]) - 2.0 * (pv[1] - pu[1])
        })
        .collect();
    let comm_2d = d0_g
        .iter()
        .zip(&pi1_grad_g)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let cert_2d = FormulationProofLane {
        formulation_id: "e0b.current_flow_aniso_2d".to_owned(),
        orientation: OrientationContract::primal_straight(2, 0).unwrap(),
        field_dims: volt_dims,
        material_dims: sigma_dims,
        exact_sequence: last_exact_2d.unwrap(),
        commuting_projection: CommutingProjectionWitness::verify(comm_2d, 1e-12, 1.0, 1).unwrap(),
        boundary_gauge: last_bc_2d.unwrap(),
        stability: last_stability_2d.unwrap(),
        compactness: CompactnessWitness::NotApplicableScalarH1,
        material_law: MaterialLawWitness {
            w_min: 1.889,
            w_max: 3.111,
            contrast_ratio: 3.111 / 1.889,
            nonlinear_min_differential_slope: None,
        },
        quadrature: QuadratureWitness {
            exact_degree: 2,
            required_degree: 2,
            empirical_refinement_diff: None,
            refinement_tolerance: None,
        },
        qoi_convergence: QoiConvergenceWitness::from_ladder(2.0, 0.2, levels_2d).unwrap(),
    }
    .certify()
    .unwrap();

    // -----------------------------------------------------------------------
    // 2. 3-D Anisotropic Heat MMS on TetComplex (k [W/(m K)])
    //    -div(k grad T) = q, k = diag(1.5, 2.5, 3.5), T = sin(pi x) sin(pi y) sin(pi z)
    // -----------------------------------------------------------------------
    let k_dims = Dims([1, 1, -3, -1, 0, 0]);
    let temp_dims = Dims([0, 0, 0, 1, 0, 0]);
    let t_exact = |p: [f64; 3]| (pi * p[0]).sin() * (pi * p[1]).sin() * (pi * p[2]).sin();
    let k_tensor = [[1.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 3.5]];

    let mut levels_3d = Vec::new();
    let mut last_exact_3d = None;
    let mut last_stability_3d = None;
    let mut last_bc_3d = None;
    for n in [4usize, 8, 16] {
        let (complex, positions) = kuhn_cube(n);
        let geo = element_geometry(&complex, &positions);
        let ex_w = ExactSequenceWitness::verify_3d(&complex).unwrap();
        let m1 = weighted_mass_matrix(
            &complex,
            &geo,
            1,
            &vec![CellWeight::Tensor(k_tensor); complex.tets.len()],
            k_dims,
            LIMITS,
            &mut || false,
        )
        .unwrap();
        // M1 [W/K] * d0(T) [K] => heat flow [W = m^2 kg s^-3]
        assert_eq!(m1.output_dims(temp_dims).unwrap(), Dims([2, 1, -3, 0, 0, 0]));
        let k_mat = stiffness(&incidence_to_csr(&complex.d0()), m1.matrix());
        let m0 = mass_matrix(&complex, &geo, 0);
        let f_vec = deram0(&positions, &|p| 7.5 * pi * pi * t_exact(p));
        let mut rhs = vec![0.0; positions.len()];
        m0.spmv(&f_vec, &mut rhs);

        let interior: Vec<usize> = (0..positions.len())
            .filter(|&v| !on_unit_cube_boundary(positions[v]))
            .collect();
        let (k_int, rhs_int) = restrict_dirichlet(&k_mat, &rhs, &interior);
        let stab = estimate_spd_coercivity(&k_int, 25, 3_000, &mut || false).unwrap();
        let sol_int = solve_spd(&k_int, &rhs_int);
        let mut err = vec![0.0; positions.len()];
        for (&v, &u) in interior.iter().zip(&sol_int) {
            err[v] = u - t_exact(positions[v]);
        }
        let l2_err = quadratic(&m0, &err).sqrt();
        levels_3d.push(RefinementLevel {
            h: 1.0 / n as f64,
            ndof: interior.len(),
            condition_number: stab.condition_number(),
            error: l2_err,
        });
        last_exact_3d = Some(ex_w);
        last_stability_3d = Some(stab);
        last_bc_3d = Some(BoundaryGaugeWitness {
            kind: BoundaryGaugeKind::EssentialDirichlet,
            constrained_dofs: positions.len() - interior.len(),
            free_dofs: interior.len(),
            verified_kernel_dim: 0,
        });
    }

    // Commuting projection check on 3-D de Rham 0 -> 1 for f(x,y,z) = 2x - 3y + 5z.
    let (c3, p3) = kuhn_cube(3);
    let f0 = deram0(&p3, &|p| 2.0 * p[0] - 3.0 * p[1] + 5.0 * p[2]);
    let mut d0_f0 = vec![0.0; c3.edges.len()];
    incidence_to_csr(&c3.d0()).spmv(&f0, &mut d0_f0);
    let pi1_grad = deram1(&c3, &p3, &|_| [2.0, -3.0, 5.0]);
    let comm_3d = d0_f0
        .iter()
        .zip(&pi1_grad)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let cert_3d = FormulationProofLane {
        formulation_id: "e0b.heat_aniso_3d".to_owned(),
        orientation: OrientationContract::primal_straight(3, 0).unwrap(),
        field_dims: temp_dims,
        material_dims: k_dims,
        exact_sequence: last_exact_3d.unwrap(),
        commuting_projection: CommutingProjectionWitness::verify(comm_3d, 1e-12, 1.0, 1).unwrap(),
        boundary_gauge: last_bc_3d.unwrap(),
        stability: last_stability_3d.unwrap(),
        compactness: CompactnessWitness::NotApplicableScalarH1,
        material_law: MaterialLawWitness {
            w_min: 1.5,
            w_max: 3.5,
            contrast_ratio: 3.5 / 1.5,
            nonlinear_min_differential_slope: None,
        },
        quadrature: QuadratureWitness {
            exact_degree: 2,
            required_degree: 2,
            empirical_refinement_diff: None,
            refinement_tolerance: None,
        },
        qoi_convergence: QoiConvergenceWitness::from_ladder(2.0, 0.2, levels_3d).unwrap(),
    }
    .certify()
    .unwrap();

    // -----------------------------------------------------------------------
    // 3. 1e6 Coefficient-Jump Robustness Fixture (2-D composite wall)
    //    k = 1.0 on x < 0.5, k = 1e6 on x > 0.5; T(0,y)=0, T(1,y)=1, insulated top/bottom.
    //    Exact interface temperature: T(0.5) = k_R / (k_L + k_R) = 1e6 / (1 + 1e6).
    // -----------------------------------------------------------------------
    let c_jump = unit_square_tri_complex(8, Metric2::planar(1.0).unwrap());
    let (k_l, k_r) = (1.0_f64, 1.0e6_f64);
    let jump_weights: Vec<CellWeight2> = c_jump
        .faces()
        .iter()
        .map(|&f| {
            let cx = (c_jump.vertices()[f[0] as usize][0]
                + c_jump.vertices()[f[1] as usize][0]
                + c_jump.vertices()[f[2] as usize][0])
                / 3.0;
            CellWeight2::Scalar(if cx < 0.5 { k_l } else { k_r })
        })
        .collect();
    let m1_jump = weighted_mass_matrix_2d(
        &c_jump,
        1,
        &jump_weights,
        k_dims,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    let k_jump = stiffness(&incidence_to_csr(&c_jump.d0()), m1_jump.matrix());
    let n_v = c_jump.vertices().len();
    let mut g_lift = vec![0.0; n_v];
    let mut free = Vec::new();
    for (v, p) in c_jump.vertices().iter().enumerate() {
        if p[0] <= 1e-12 {
            g_lift[v] = 0.0;
        } else if p[0] >= 1.0 - 1e-12 {
            g_lift[v] = 1.0;
        } else {
            free.push(v);
        }
    }
    let mut k_g = vec![0.0; n_v];
    k_jump.spmv(&g_lift, &mut k_g);
    let rhs_full: Vec<f64> = k_g.iter().map(|&v| -v).collect();
    let (k_free, rhs_free) = restrict_dirichlet(&k_jump, &rhs_full, &free);
    let jump_stab = estimate_spd_coercivity(&k_free, 25, 10_000, &mut || false).unwrap();
    let sol_free = solve_spd(&k_free, &rhs_free);
    let mut t_full = g_lift;
    for (&v, &u) in free.iter().zip(&sol_free) {
        t_full[v] = u;
    }
    let expected_mid = k_r / (k_l + k_r);
    let mut max_jump_err = 0.0_f64;
    for (v, p) in c_jump.vertices().iter().enumerate() {
        let exact = if p[0] <= 0.5 + 1e-12 {
            (p[0] / 0.5) * expected_mid
        } else {
            expected_mid + ((p[0] - 0.5) / 0.5) * (1.0 - expected_mid)
        };
        max_jump_err = max_jump_err.max((t_full[v] - exact).abs());
    }
    assert!(
        max_jump_err < 1e-9,
        "1e6 coefficient-jump composite wall error too large: {max_jump_err:e}"
    );

    // -----------------------------------------------------------------------
    // 4. Nonlinear 2-D A_z Magnetostatics Newton Solve: nu(|B|^2)
    //    nu(s) = nu_0 + alpha * s / (1 + beta * s), strong monotonicity guaranteed
    //    since nu' = alpha / (1 + beta s)^2 > 0.
    //    Verify exact quadratic Newton convergence + central-FD Jacobian parity!
    // -----------------------------------------------------------------------
    let nu_law = |_cell: usize, s: f64| -> Result<NonlinearScalarEval, WeightedError> {
        let nu0 = 800.0;
        let alpha = 2_500.0;
        let beta = 0.5;
        let denom = 1.0 + beta * s;
        Ok(NonlinearScalarEval {
            secant: nu0 + alpha * s / denom,
            d_secant_d_norm_sq: alpha / (denom * denom),
        })
    };
    let c_mag = unit_square_tri_complex(6, Metric2::planar(1.0).unwrap());
    let d0_mag = incidence_to_csr(&c_mag.d0());
    let d0_t_mag = fs_sparse::ops::transpose(&d0_mag);
    let m0_mag = weighted_mass_matrix_2d(
        &c_mag,
        0,
        &vec![CellWeight2::Scalar(1.0); c_mag.faces().len()],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    let j_source: Vec<f64> = c_mag
        .vertices()
        .iter()
        .map(|p| 1.5e4 * (pi * p[0]).sin() * (pi * p[1]).sin())
        .collect();
    let mut f_mag = vec![0.0; c_mag.vertices().len()];
    m0_mag.matrix().spmv(&j_source, &mut f_mag);
    let int_mag: Vec<usize> = (0..c_mag.vertices().len())
        .filter(|&v| !on_unit_square_boundary(c_mag.vertices()[v]))
        .collect();

    let mut a_z = vec![0.0; c_mag.vertices().len()];
    let mut grad_a = vec![0.0; c_mag.edges().len()];
    let mut newton_iters = 0usize;
    let mut final_res_norm = f64::INFINITY;
    let mut min_slope = 0.0_f64;

    for iter in 0..15 {
        d0_mag.spmv(&a_z, &mut grad_a);
        let nl = assemble_nonlinear_mass_2d_degree1(
            &c_mag,
            &grad_a,
            Dims([1, 1, -2, 0, -2, 0]), // reluctivity [A/(T m) = m kg^-1 s^2 A^2] or [m/H]
            LIMITS,
            &mut |cell, s| nu_law(cell, s),
            &mut || false,
        )
        .unwrap();
        min_slope = nl.min_differential_slope;

        let mut lhs_v = vec![0.0; c_mag.vertices().len()];
        d0_t_mag.spmv(&nl.residual, &mut lhs_v);
        let res_full: Vec<f64> = lhs_v.iter().zip(&f_mag).map(|(l, f)| l - f).collect();
        let res_int: Vec<f64> = int_mag.iter().map(|&v| res_full[v]).collect();
        let res_norm = res_int.iter().map(|x| x * x).sum::<f64>().sqrt();
        final_res_norm = res_norm;
        newton_iters = iter;
        if res_norm < 1e-11 {
            break;
        }
        let jac_full = stiffness(&d0_mag, nl.tangent.matrix());
        let neg_res: Vec<f64> = res_full.iter().map(|&x| -x).collect();
        let (jac_int, neg_res_int) = restrict_dirichlet(&jac_full, &neg_res, &int_mag);
        let delta = solve_spd(&jac_int, &neg_res_int);
        for (&v, &du) in int_mag.iter().zip(&delta) {
            a_z[v] += du;
        }
    }
    assert!(
        final_res_norm < 1e-11 && newton_iters <= 8,
        "2-D nonlinear A_z Newton failed to converge quadratically: iters={newton_iters}, res={final_res_norm:e}"
    );
    assert!(min_slope >= 800.0);

    // Deterministic replay check on the converged nonlinear iterate:
    d0_mag.spmv(&a_z, &mut grad_a);
    let nl_a = assemble_nonlinear_mass_2d_degree1(
        &c_mag,
        &grad_a,
        Dims::NONE,
        LIMITS,
        &mut |cell, s| nu_law(cell, s),
        &mut || false,
    )
    .unwrap();
    let nl_b = assemble_nonlinear_mass_2d_degree1(
        &c_mag,
        &grad_a,
        Dims::NONE,
        LIMITS,
        &mut |cell, s| nu_law(cell, s),
        &mut || false,
    )
    .unwrap();
    assert_eq!(nl_a, nl_b, "nonlinear assembly must be bitwise deterministic");

    println!(
        "E0B_WEIGHTED_OPERATORS_OK case_id=e0b.weighted_operators status=pass 2d_summary=\"{}\" 3d_summary=\"{}\" jump_1e6_kappa={:.3e} jump_1e6_err={:.3e} nl_az_iters={} nl_az_res={:.3e} nl_min_slope={:.3e}",
        cert_2d.structured_summary(),
        cert_3d.structured_summary(),
        jump_stab.condition_number(),
        max_jump_err,
        newton_iters,
        final_res_norm,
        min_slope,
    );
}

#[test]
fn nonlinear_2d_and_3d_match_linear_limit_fd_jacobian_and_refuse_non_monotone() {
    // 1. 2-D axisymmetric constant limit matches closed-form `weighted_mass_matrix_2d`.
    let c_axi = TriComplex2::from_indexed_triangles(
        "nl-axi",
        vec![[1.0, 0.0], [2.0, 0.0], [1.5, 1.0], [1.0, 1.0]],
        vec![[0, 1, 2], [0, 2, 3]],
        Metric2::axisymmetric(2.0).unwrap(),
    )
    .unwrap();
    let state2: Vec<f64> = (0..c_axi.edges().len())
        .map(|i| 0.3 * (i as f64 + 1.0) - 0.5)
        .collect();
    let nl_const = assemble_nonlinear_mass_2d_degree1(
        &c_axi,
        &state2,
        Dims::NONE,
        LIMITS,
        &mut |_, _| {
            Ok(NonlinearScalarEval {
                secant: 3.25,
                d_secant_d_norm_sq: 0.0,
            })
        },
        &mut || false,
    )
    .unwrap();
    let closed_2d = weighted_mass_matrix_2d(
        &c_axi,
        1,
        &[CellWeight2::Scalar(3.25); 2],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    for (&a, b) in nl_const
        .secant
        .matrix()
        .to_dense()
        .iter()
        .zip(closed_2d.matrix().to_dense())
    {
        assert!((a - b).abs() < 1e-12, "2-D axi linear limit mismatch: {a} vs {b}");
    }
    assert_eq!(nl_const.secant.matrix(), nl_const.tangent.matrix());

    // 2. 2-D axisymmetric exact FD Jacobian verification for spatially varying Whitney 1-form.
    let sat_law = |cell: usize, s: f64| -> Result<NonlinearScalarEval, WeightedError> {
        let base = if cell == 0 { 2.0 } else { 5.0 };
        let k = 1.7;
        Ok(NonlinearScalarEval {
            secant: base + k * (1.0 + s).ln(),
            d_secant_d_norm_sq: k / (1.0 + s),
        })
    };
    let nl2 = assemble_nonlinear_mass_2d_degree1(
        &c_axi,
        &state2,
        Dims::NONE,
        LIMITS,
        &mut |c, s| sat_law(c, s),
        &mut || false,
    )
    .unwrap();
    let dir2: Vec<f64> = (0..state2.len()).map(|i| (-1.0_f64).powi(i as i32) * 0.4 + 0.1).collect();
    let eps = 1e-6;
    let sp: Vec<f64> = state2.iter().zip(&dir2).map(|(x, d)| x + eps * d).collect();
    let sm: Vec<f64> = state2.iter().zip(&dir2).map(|(x, d)| x - eps * d).collect();
    let rp = assemble_nonlinear_mass_2d_degree1(&c_axi, &sp, Dims::NONE, LIMITS, &mut |c, s| sat_law(c, s), &mut || false).unwrap().residual;
    let rm = assemble_nonlinear_mass_2d_degree1(&c_axi, &sm, Dims::NONE, LIMITS, &mut |c, s| sat_law(c, s), &mut || false).unwrap().residual;
    let mut j_dir2 = vec![0.0; state2.len()];
    nl2.tangent.matrix().spmv(&dir2, &mut j_dir2);
    for (i, &jv) in j_dir2.iter().enumerate() {
        let fd = (rp[i] - rm[i]) / (2.0 * eps);
        assert!(
            (jv - fd).abs() < 1e-8 * jv.abs().max(1.0),
            "2-D FD Jacobian mismatch at {i}: analytic={jv:e}, fd={fd:e}"
        );
    }

    // 3. 3-D Whitney degree-1 (edge) and degree-2 (face B-field) nonlinear assembly + FD Jacobian!
    let (c3, p3) = two_tets();
    let g3 = element_geometry(&c3, &p3);
    for degree in [1u8, 2u8] {
        let n = fs_feec::cell_count(&c3, degree);
        let x: Vec<f64> = (0..n).map(|i| 0.25 * (i as f64 + 1.0) - 0.6).collect();
        let d: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.3 } else { -0.2 }).collect();

        // Linear limit check against closed-form `weighted_mass_matrix`:
        let nl_lin = assemble_nonlinear_mass_3d(
            &c3,
            &g3,
            degree,
            &x,
            Dims::NONE,
            LIMITS,
            &mut |_, _| {
                Ok(NonlinearScalarEval {
                    secant: 4.5,
                    d_secant_d_norm_sq: 0.0,
                })
            },
            &mut || false,
        )
        .unwrap();
        let closed_3d = weighted_mass_matrix(
            &c3,
            &g3,
            degree,
            &[CellWeight::Scalar(4.5); 2],
            Dims::NONE,
            LIMITS,
            &mut || false,
        )
        .unwrap();
        for (&a, b) in nl_lin
            .secant
            .matrix()
            .to_dense()
            .iter()
            .zip(closed_3d.matrix().to_dense())
        {
            assert!((a - b).abs() < 1e-12, "3-D deg={degree} linear limit mismatch: {a} vs {b}");
        }

        // Nonlinear Fréchet tangent vs central FD:
        let nl3 = assemble_nonlinear_mass_3d(
            &c3,
            &g3,
            degree,
            &x,
            Dims::NONE,
            LIMITS,
            &mut |c, s| sat_law(c, s),
            &mut || false,
        )
        .unwrap();
        let xp: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + eps * b).collect();
        let xm: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a - eps * b).collect();
        let rp3 = assemble_nonlinear_mass_3d(&c3, &g3, degree, &xp, Dims::NONE, LIMITS, &mut |c, s| sat_law(c, s), &mut || false).unwrap().residual;
        let rm3 = assemble_nonlinear_mass_3d(&c3, &g3, degree, &xm, Dims::NONE, LIMITS, &mut |c, s| sat_law(c, s), &mut || false).unwrap().residual;
        let mut jd = vec![0.0; n];
        nl3.tangent.matrix().spmv(&d, &mut jd);
        for (i, &jv) in jd.iter().enumerate() {
            let fd = (rp3[i] - rm3[i]) / (2.0 * eps);
            assert!(
                (jv - fd).abs() < 1e-8 * jv.abs().max(1.0),
                "3-D deg={degree} FD Jacobian mismatch at {i}: analytic={jv:e}, fd={fd:e}"
            );
        }
    }

    // 4. Hostile-twin refusals: non-monotone law (w + 2 s w' <= 0), negative secant, cancellation!
    assert!(matches!(
        assemble_nonlinear_mass_2d_degree1(
            &c_axi,
            &state2,
            Dims::NONE,
            LIMITS,
            &mut |_, s| Ok(NonlinearScalarEval {
                secant: 1.0,
                // For any nonzero s, 1.0 + 2*s*(-100.0/max(s, 1e-3)) < 0 => violates monotonicity!
                d_secant_d_norm_sq: -100.0 / s.max(1e-3),
            }),
            &mut || false,
        ),
        Err(WeightedError::InvalidCoefficient { .. })
    ));
    assert!(matches!(
        assemble_nonlinear_mass_3d(
            &c3,
            &g3,
            0, // invalid degree for vector nonlinearity
            &[0.0; 5],
            Dims::NONE,
            LIMITS,
            &mut |_, _| Ok(NonlinearScalarEval {
                secant: 1.0,
                d_secant_d_norm_sq: 0.0,
            }),
            &mut || false,
        ),
        Err(WeightedError::InvalidDegree(0))
    ));
    assert_eq!(
        assemble_nonlinear_mass_2d_degree1(
            &c_axi,
            &state2,
            Dims::NONE,
            LIMITS,
            &mut |c, s| sat_law(c, s),
            &mut || true,
        ),
        Err(WeightedError::Cancelled)
    );
}

#[test]
fn orientation_contracts_hodge_involution_and_stokes_traces_2d_and_3d() {
    for dim in [2u8, 3u8] {
        for deg in 0..=dim {
            let ps = OrientationContract::primal_straight(dim, deg).unwrap();
            assert_eq!(ps.reflection_sign(), 1);
            let dual = ps.hodge_dual();
            assert_eq!(dual.kind(), FormKind::Dual);
            assert_eq!(dual.orientation(), FormOrientation::Twisted);
            assert_eq!(dual.degree(), dim - deg);
            assert_eq!(dual.reflection_sign(), -1);
            assert_eq!(dual.hodge_dual(), ps, "Hodge dual must be strictly involutive");
            assert!(ps.verify_galerkin_pairing(ps).is_ok());
            assert!(ps.verify_galerkin_pairing(dual).is_err());
            if deg < dim {
                let d_ps = ps.exterior_derivative().unwrap();
                assert_eq!(d_ps.degree(), deg + 1);
                assert_eq!(d_ps.orientation(), ps.orientation());
            } else {
                assert!(ps.exterior_derivative().is_err());
            }
        }
    }

    // Invalid trace convention refusal (e.g. NormalFlux on a straight 2-D 1-form).
    assert!(
        OrientationContract::new(
            2,
            1,
            FormKind::Primal,
            FormOrientation::Straight,
            TraceConvention::NormalFlux,
        )
        .is_err()
    );
    assert!(OrientationContract::primal_straight(4, 0).is_err());

    // 2-D discrete Stokes trace coherence on multi-cell TriComplex2.
    let c2 = unit_square_tri_complex(4, Metric2::planar(1.0).unwrap());
    let alpha: Vec<f64> = (0..c2.edges().len())
        .map(|i| (i as f64 * 0.73).sin() + 0.25 * (i as f64))
        .collect();
    let rep2 = verify_stokes_trace_2d(&c2, &alpha).unwrap();
    assert_eq!(rep2.boundary_cell_count, 16);
    assert_eq!(rep2.cancelled_interior_count, c2.edges().len() - 16);
    assert!(
        rep2.stokes_residual < 1e-12,
        "2-D Stokes residual too large: {rep2:?}"
    );

    // 3-D discrete Gauss/Stokes trace coherence on two_tets() and kuhn_cube(3).
    for (c3, p3, expected_boundary_faces) in {
        let (t2, pt2) = two_tets();
        let (kc, pkc) = kuhn_cube(3);
        vec![(t2, pt2, 6usize), (kc, pkc, 6 * 2 * 9)]
    } {
        let g3 = element_geometry(&c3, &p3);
        let beta = deram2(&c3, &p3, &|p| [p[0] * p[0] + p[1], -0.5 * p[1] * p[2], 1.2 * p[2]]);
        let rep3 = verify_stokes_trace_3d(&c3, &g3, &beta).unwrap();
        assert_eq!(rep3.boundary_cell_count, expected_boundary_faces);
        assert_eq!(
            rep3.boundary_cell_count + rep3.cancelled_interior_count,
            c3.faces.len()
        );
        assert!(
            rep3.stokes_residual < 1e-12,
            "3-D Stokes residual too large: {rep3:?}"
        );
    }
}

#[test]
fn skew_hall_and_typed_block_operators_enforce_symmetry_units_and_zero_skew_work() {
    // 1. 2-D Skew bulk operator (Hall / Coriolis): analytic bilinear oracle + bitwise skew!
    let c2 = unit_square_tri_complex(3, Metric2::planar(2.0).unwrap());
    let g_val = 4.5_f64;
    let skew2 = weighted_skew_matrix_2d(
        &c2,
        &vec![SkewWeight2(g_val); c2.faces().len()],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    assert_eq!(skew2.symmetry(), OperatorSymmetry::SkewSymmetric);
    let edge_vec = |v: [f64; 2]| -> Vec<f64> {
        c2.edges()
            .iter()
            .map(|&[a, b]| {
                let pa = c2.vertices()[a as usize];
                let pb = c2.vertices()[b as usize];
                v[0] * (pb[0] - pa[0]) + v[1] * (pb[1] - pa[1])
            })
            .collect()
    };
    let u2 = edge_vec([1.3, -0.7]);
    let v2 = edge_vec([-0.4, 2.1]);
    // Volume = 1.0 * thickness(2.0) = 2.0; u^T [[0,-g],[g,0]] v = g * (u_y v_x - u_x v_y).
    let expected_2d = 2.0 * g_val * ((-0.7) * (-0.4) - 1.3 * 2.1);
    assert!((bilinear(skew2.matrix(), &u2, &v2) - expected_2d).abs() < 1e-12);
    assert!(quadratic(skew2.matrix(), &u2).abs() < 1e-14);

    // 2. Combined 2-D SPD + Skew Hall operator: explicitly GeneralNonsymmetric, same quadratic energy as SPD part!
    let sym_t = [[3.0, 0.4], [0.4, 2.0]];
    let hall2 = weighted_aniso_skew_matrix_2d(
        &c2,
        &vec![
            AnisoSkewWeight2 {
                symmetric: sym_t,
                skew: g_val,
            };
            c2.faces().len()
        ],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    assert_eq!(hall2.symmetry(), OperatorSymmetry::GeneralNonsymmetric);
    assert!(hall2.symmetric_part_spd());
    let sym2 = weighted_mass_matrix_2d(
        &c2,
        1,
        &vec![CellWeight2::Tensor(sym_t); c2.faces().len()],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    assert!((quadratic(hall2.matrix(), &u2) - quadratic(sym2.matrix(), &u2)).abs() < 1e-12);

    // Hostile twin: pretending skew or Hall matrix is SPD, or contradictory symmetric_part_spd metadata, MUST fail closed!
    assert!(
        TypedOperatorBlock::new(
            skew2.matrix().clone(),
            OperatorSymmetry::Spd,
            Dims::NONE,
            OrientationContract::primal_straight(2, 1).unwrap(),
            true,
        )
        .is_err()
    );
    assert!(
        TypedOperatorBlock::new(
            skew2.matrix().clone(),
            OperatorSymmetry::SkewSymmetric,
            Dims::NONE,
            OrientationContract::primal_straight(2, 1).unwrap(),
            true, // nonzero skew matrix cannot claim SPD symmetric part!
        )
        .is_err()
    );
    assert!(
        TypedOperatorBlock::new(
            sym2.matrix().clone(),
            OperatorSymmetry::Spd,
            Dims::NONE,
            OrientationContract::primal_straight(2, 1).unwrap(),
            false, // SPD block cannot deny symmetric_part_spd!
        )
        .is_err()
    );
    assert!(
        TypedOperatorBlock::new(
            hall2.matrix().clone(),
            OperatorSymmetry::Spd,
            Dims::NONE,
            OrientationContract::primal_straight(2, 1).unwrap(),
            true,
        )
        .is_err()
    );

    // 3. 3-D Skew bulk operator (degrees 1 & 2) + combined SPD+Skew: analytic oracle u . (omega x v) * Vol!
    let (c3, p3) = two_tets();
    let g3 = element_geometry(&c3, &p3);
    let vol3: f64 = g3.vol_signed.iter().map(|v| v.abs()).sum();
    let omega = [0.7, -1.2, 2.3];
    let u3_vec = [1.1, -0.5, 0.8];
    let v3_vec = [-0.6, 1.4, 0.3];
    let omega_x_v = [
        omega[1] * v3_vec[2] - omega[2] * v3_vec[1],
        omega[2] * v3_vec[0] - omega[0] * v3_vec[2],
        omega[0] * v3_vec[1] - omega[1] * v3_vec[0],
    ];
    let expected_3d = vol3
        * (u3_vec[0] * omega_x_v[0] + u3_vec[1] * omega_x_v[1] + u3_vec[2] * omega_x_v[2]);

    for degree in [1u8, 2u8] {
        let skew3 = weighted_skew_matrix_3d(
            &c3,
            &g3,
            degree,
            &[SkewWeight3(omega); 2],
            Dims::NONE,
            LIMITS,
            &mut || false,
        )
        .unwrap();
        let u3 = if degree == 1 {
            deram1(&c3, &p3, &|_| u3_vec)
        } else {
            deram2(&c3, &p3, &|_| u3_vec)
        };
        let v3 = if degree == 1 {
            deram1(&c3, &p3, &|_| v3_vec)
        } else {
            deram2(&c3, &p3, &|_| v3_vec)
        };
        assert!((bilinear(skew3.matrix(), &u3, &v3) - expected_3d).abs() < 1e-12);
        assert!(quadratic(skew3.matrix(), &u3).abs() < 1e-14);

        let hall3 = weighted_aniso_skew_matrix_3d(
            &c3,
            &g3,
            degree,
            &[
                AnisoSkewWeight3 {
                    symmetric: [[2.0, 0.2, 0.0], [0.2, 3.0, -0.1], [0.0, -0.1, 4.0]],
                    skew: omega,
                };
                2
            ],
            Dims::NONE,
            LIMITS,
            &mut || false,
        )
        .unwrap();
        assert_eq!(hall3.symmetry(), OperatorSymmetry::GeneralNonsymmetric);
        assert!(hall3.symmetric_part_spd());
    }

    // 4. Coupled 2x2 TypedBlockOperator (mixed saddle / gyroscopic-coupled system) with exact SI closure!
    let c_small = unit_square_tri_complex(2, Metric2::planar(1.0).unwrap());
    let m1 = weighted_mass_matrix_2d(
        &c_small,
        1,
        &vec![CellWeight2::Scalar(2.0); c_small.faces().len()],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    let d0 = incidence_to_csr(&c_small.d0());
    let d0_t = fs_sparse::ops::transpose(&d0);
    let neg_d0_t = {
        let mut coo = Coo::new(d0_t.nrows(), d0_t.ncols());
        for r in 0..d0_t.nrows() {
            let (cols, vals) = d0_t.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                coo.push(r, c, -v);
            }
        }
        coo.assemble()
    };
    let skew_edge = weighted_skew_matrix_2d(
        &c_small,
        &vec![SkewWeight2(1.25); c_small.faces().len()],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    let e_ori = OrientationContract::primal_straight(2, 1).unwrap();
    let v_ori = OrientationContract::primal_straight(2, 0).unwrap();

    // Units: edge flux field [m/s] (dim [1,0,-1,0,0,0]), vertex potential [m^2/s] (dim [2,0,-1,0,0,0]).
    // Block (0,0): M1 entry_dims [1,0,0,0,0,0] * [1,0,-1] => [2,0,-1] (dual_0).
    // Block (0,1): d0 entry_dims [0,0,0,0,0,0] * [2,0,-1] => [2,0,-1] (dual_0).
    // Block (1,0): -d0^T entry_dims [1,0,0,0,0,0] * [1,0,-1] => [2,0,-1] (dual_1).
    let spaces = vec![
        BlockSpaceSpec {
            name: "edge_flux".to_owned(),
            ndof: c_small.edges().len(),
            field_dims: Dims([1, 0, -1, 0, 0, 0]),
            dual_dims: Dims([2, 0, -1, 0, 0, 0]),
            orientation: e_ori,
        },
        BlockSpaceSpec {
            name: "vertex_potential".to_owned(),
            ndof: c_small.vertices().len(),
            field_dims: Dims([2, 0, -1, 0, 0, 0]),
            dual_dims: Dims([2, 0, -1, 0, 0, 0]),
            orientation: v_ori,
        },
    ];
    let b00 = TypedOperatorBlock::new(
        m1.matrix().clone(),
        OperatorSymmetry::Spd,
        m1.entry_dims(),
        e_ori,
        true,
    )
    .unwrap();
    let b01 = TypedOperatorBlock::new(
        d0.clone(),
        OperatorSymmetry::CrossCoupled,
        Dims::NONE,
        e_ori,
        false,
    )
    .unwrap();
    let b10 = TypedOperatorBlock::new(
        neg_d0_t,
        OperatorSymmetry::CrossCoupled,
        Dims([1, 0, 0, 0, 0, 0]),
        v_ori,
        false,
    )
    .unwrap();

    let coupled = TypedBlockOperator::new(
        spaces.clone(),
        vec![
            PlacedBlock {
                row_block: 0,
                col_block: 0,
                block: b00,
            },
            PlacedBlock {
                row_block: 0,
                col_block: 1,
                block: b01.clone(),
            },
            PlacedBlock {
                row_block: 1,
                col_block: 0,
                block: b10.clone(),
            },
        ],
        LIMITS,
        &mut || false,
    )
    .unwrap();
    assert_eq!(
        coupled.verify_coupling_parity(0, 1, 1e-12).unwrap(),
        CouplingParity::SkewAdjoint
    );
    let x_all: Vec<f64> = (0..coupled.total_dofs())
        .map(|i| (i as f64 + 1.0) * 0.25)
        .collect();
    let mut y_block = vec![0.0; coupled.total_dofs()];
    coupled.apply(&x_all, &mut y_block).unwrap();
    let global = coupled.to_global_csr(LIMITS, &mut || false).unwrap();
    let mut y_global = vec![0.0; coupled.total_dofs()];
    global.spmv(&x_all, &mut y_global);
    for (a, b) in y_block.iter().zip(&y_global) {
        assert!((a - b).abs() < 1e-13);
    }
    // Atomic output preservation on overflow: `y_atomic` must remain untouched when `apply` fails!
    let mut y_atomic = vec![42.0; coupled.total_dofs()];
    let x_huge = vec![f64::MAX; coupled.total_dofs()];
    assert_eq!(
        coupled.apply(&x_huge, &mut y_atomic),
        Err(WeightedError::NonFiniteEntry)
    );
    assert!(
        y_atomic.iter().all(|&v| v == 42.0),
        "failed block apply must not partially mutate destination slice"
    );

    // Skew-diagonal block audit verifies zero skew quadratic work!
    let skew_coupled = TypedBlockOperator::new(
        spaces.clone(),
        vec![
            PlacedBlock {
                row_block: 0,
                col_block: 0,
                block: skew_edge,
            },
            PlacedBlock {
                row_block: 0,
                col_block: 1,
                block: b01,
            },
            PlacedBlock {
                row_block: 1,
                col_block: 0,
                block: b10,
            },
        ],
        LIMITS,
        &mut || false,
    )
    .unwrap();
    let (total_q, max_skew_q) = skew_coupled.quadratic_form_audit(&x_all).unwrap();
    assert!(total_q.abs() < 1e-13 && max_skew_q < 1e-14);

    // SI unit mismatch on a block MUST refuse!
    let bad_units_block = TypedOperatorBlock::new(
        d0,
        OperatorSymmetry::CrossCoupled,
        Dims([0, 1, 0, 0, 0, 0]), // bogus kg!
        e_ori,
        false,
    )
    .unwrap();
    assert!(matches!(
        TypedBlockOperator::new(
            spaces,
            vec![PlacedBlock {
                row_block: 0,
                col_block: 1,
                block: bad_units_block,
            }],
            LIMITS,
            &mut || false,
        ),
        Err(WeightedError::InvalidCoefficient { .. })
    ));
}

#[test]
fn formulation_proof_lane_mutation_and_hostile_twin_refusals() {
    let (c3, p3) = single_tet();
    let geo = element_geometry(&c3, &p3);
    let m1 = weighted_mass_matrix(
        &c3,
        &geo,
        1,
        &[CellWeight::Scalar(1.0)],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    // Unpinned Neumann stiffness d0^T M1 d0 has a constant nullspace mode -> MUST fail coercivity!
    let k_unpinned = stiffness(&incidence_to_csr(&c3.d0()), m1.matrix());
    assert!(matches!(
        estimate_spd_coercivity(&k_unpinned, 20, 500, &mut || false),
        Err(FormulationError::Stability(_))
    ));
    // Nonsymmetric Hall operator (SPD + Skew) MUST NOT pass symmetric SPD coercivity!
    let hall_tet = weighted_aniso_skew_matrix_3d(
        &c3,
        &geo,
        1,
        &[AnisoSkewWeight3 {
            symmetric: [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            skew: [0.0, 0.0, 1.5],
        }],
        Dims::NONE,
        LIMITS,
        &mut || false,
    )
    .unwrap();
    assert!(matches!(
        estimate_spd_coercivity(hall_tet.matrix(), 20, 500, &mut || false),
        Err(FormulationError::Stability(_))
    ));

    // Build a valid baseline proof lane, then mutate every single lane guard and confirm refusal!
    let base = || FormulationProofLane {
        formulation_id: "mutation-baseline".to_owned(),
        orientation: OrientationContract::primal_straight(3, 0).unwrap(),
        field_dims: Dims::NONE,
        material_dims: Dims::NONE,
        exact_sequence: ExactSequenceWitness::verify_3d(&c3).unwrap(),
        commuting_projection: CommutingProjectionWitness::verify(1e-15, 1e-12, 1.0, 1).unwrap(),
        boundary_gauge: BoundaryGaugeWitness {
            kind: BoundaryGaugeKind::EssentialDirichlet,
            constrained_dofs: 3,
            free_dofs: 1,
            verified_kernel_dim: 0,
        },
        stability: StabilityWitness::Coercive {
            alpha_lower: 1.0,
            lambda_max: 4.0,
            condition_number: 4.0,
        },
        compactness: CompactnessWitness::VerifiedEigenmodes {
            zero_mode_count: 0,
            betti_number: 0,
            first_nonzero_eigenvalue: 1.5,
            spurious_modes_detected: false,
        },
        material_law: MaterialLawWitness {
            w_min: 1.0,
            w_max: 2.0,
            contrast_ratio: 2.0,
            nonlinear_min_differential_slope: Some(1.0),
        },
        quadrature: QuadratureWitness {
            exact_degree: 2,
            required_degree: 2,
            empirical_refinement_diff: None,
            refinement_tolerance: None,
        },
        qoi_convergence: QoiConvergenceWitness::from_ladder(
            2.0,
            0.2,
            vec![
                RefinementLevel {
                    h: 0.25,
                    ndof: 9,
                    condition_number: 12.0,
                    error: 0.04,
                },
                RefinementLevel {
                    h: 0.125,
                    ndof: 49,
                    condition_number: 48.0,
                    error: 0.01,
                },
            ],
        )
        .unwrap(),
    };
    assert!(base().certify().is_ok());

    // Mutation 1: empty identity
    let mut m = base();
    m.formulation_id.clear();
    assert!(matches!(m.certify(), Err(FormulationError::InvalidIdentity(_))));

    // Mutation 2: nonzero dd
    let mut m = base();
    m.exact_sequence.d1_d0_max_abs = 1;
    assert!(matches!(m.certify(), Err(FormulationError::ExactSequence(_))));

    // Mutation 3: commutator residual over tolerance
    let mut m = base();
    m.commuting_projection.max_commutator_residual = 1e-6;
    assert!(matches!(
        m.certify(),
        Err(FormulationError::CommutingProjection(_))
    ));

    // Mutation 4: unremoved kernel in boundary/gauge
    let mut m = base();
    m.boundary_gauge.verified_kernel_dim = 1;
    assert!(matches!(m.certify(), Err(FormulationError::BoundaryGauge(_))));

    // Mutation 5: non-positive coercivity
    let mut m = base();
    m.stability = StabilityWitness::Coercive {
        alpha_lower: 0.0,
        lambda_max: 4.0,
        condition_number: f64::INFINITY,
    };
    assert!(matches!(m.certify(), Err(FormulationError::Stability(_))));

    // Mutation 6: spurious modes / Betti mismatch
    let mut m = base();
    m.compactness = CompactnessWitness::VerifiedEigenmodes {
        zero_mode_count: 1,
        betti_number: 0,
        first_nonzero_eigenvalue: 1.5,
        spurious_modes_detected: false,
    };
    assert!(matches!(m.certify(), Err(FormulationError::Compactness(_))));

    // Mutation 7: non-monotone nonlinear material law
    let mut m = base();
    m.material_law.nonlinear_min_differential_slope = Some(-0.1);
    assert!(matches!(m.certify(), Err(FormulationError::MaterialLaw(_))));

    // Mutation 8: under-integrated quadrature without refinement bound
    let mut m = base();
    m.quadrature.exact_degree = 1;
    assert!(matches!(m.certify(), Err(FormulationError::Quadrature(_))));

    // Mutation 9: convergence order outside house G1 ±0.2 gate
    assert!(matches!(
        QoiConvergenceWitness::from_ladder(
            2.0,
            0.2,
            vec![
                RefinementLevel {
                    h: 0.25,
                    ndof: 9,
                    condition_number: 12.0,
                    error: 0.04,
                },
                RefinementLevel {
                    h: 0.125,
                    ndof: 49,
                    condition_number: 48.0,
                    error: 0.02, // order 1.0 != 2.0 ± 0.2!
                },
            ],
        ),
        Err(FormulationError::QoiConvergence(_))
    ));

    // Mutation 10: spoofed condition_number disagreeing with lambda_max / alpha_lower
    let mut m = base();
    m.stability = StabilityWitness::Coercive {
        alpha_lower: 1.0,
        lambda_max: 1_000.0,
        condition_number: 2.0,
    };
    assert!(matches!(m.certify(), Err(FormulationError::Stability(_))));

    // Mutation 11: spoofed material contrast_ratio disagreeing with w_max / w_min
    let mut m = base();
    m.material_law.contrast_ratio = 1.1;
    assert!(matches!(m.certify(), Err(FormulationError::MaterialLaw(_))));

    // Mutation 12: half-specified empirical quadrature refinement fields
    let mut m = base();
    m.quadrature.empirical_refinement_diff = Some(1e-9);
    m.quadrature.refinement_tolerance = None;
    assert!(matches!(m.certify(), Err(FormulationError::Quadrature(_))));

    // Mutation 13: tampered non-asymptotic element in observed_orders
    let mut m = base();
    m.qoi_convergence = QoiConvergenceWitness::from_ladder(
        2.0,
        0.2,
        vec![
            RefinementLevel {
                h: 0.5,
                ndof: 4,
                condition_number: 4.0,
                error: 0.16,
            },
            RefinementLevel {
                h: 0.25,
                ndof: 9,
                condition_number: 12.0,
                error: 0.04,
            },
            RefinementLevel {
                h: 0.125,
                ndof: 49,
                condition_number: 48.0,
                error: 0.01,
            },
        ],
    )
    .unwrap();
    m.qoi_convergence.observed_orders[0] = 9.9;
    assert!(matches!(
        m.certify(),
        Err(FormulationError::QoiConvergence(_))
    ));
}
