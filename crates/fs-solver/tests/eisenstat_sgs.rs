//! Gauntlet G0 integration tests for zero-extra-memory Eisenstat Symmetric
//! Gauss--Seidel (SGS / SSOR) preconditioning and split-preconditioned CG
//! (`bead frankensim-mujoco-robotics-k6d9k.39`, `[S]` Solid).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use fs_math::det;
use fs_solver::precond::eisenstat_sgs::{
    CsrStorage, DEFAULT_OMEGA, DEFAULT_SYMMETRY_TOL, EisenstatError, EisenstatSgs,
    EisenstatWorkspace, RawCsrView, pcg_eisenstat_sgs, pcg_jacobi,
};
use fs_solver::{dot, norm2};
use fs_sparse::precond::Precond;
use fs_sparse::{Coo, Csr};

/// Assemble an isotropic 3D Q1 (8-node hexahedral) linear elasticity stiffness matrix
/// on an `nx x ny x nz` cube with the bottom face `iz == 0` clamped (eliminated).
fn assemble_3d_elastic_cube(
    nx: usize,
    ny: usize,
    nz: usize,
    young_modulus: f64,
    poisson_ratio: f64,
    lower_only: bool,
) -> Csr {
    let lam = young_modulus * poisson_ratio
        / ((1.0_f64 + poisson_ratio) * (1.0_f64 - 2.0_f64 * poisson_ratio));
    let mu = young_modulus / (2.0_f64 * (1.0_f64 + poisson_ratio));
    let mut c_mat = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c_mat[i][j] = lam;
        }
        c_mat[i][i] += 2.0_f64 * mu;
    }
    c_mat[3][3] = mu;
    c_mat[4][4] = mu;
    c_mat[5][5] = mu;

    let hx = 1.0_f64 / (nx as f64);
    let hy = 1.0_f64 / (ny as f64);
    let hz = 1.0_f64 / (nz as f64);
    let det_j = (hx * hy * hz) / 8.0_f64;
    let inv_jx = 2.0_f64 / hx;
    let inv_jy = 2.0_f64 / hy;
    let inv_jz = 2.0_f64 / hz;

    let g = 1.0_f64 / det::sqrt(3.0_f64);
    let gauss = [-g, g];
    let local_nodes: [(f64, f64, f64); 8] = [
        (-1.0_f64, -1.0_f64, -1.0_f64),
        (1.0_f64, -1.0_f64, -1.0_f64),
        (-1.0_f64, 1.0_f64, -1.0_f64),
        (1.0_f64, 1.0_f64, -1.0_f64),
        (-1.0_f64, -1.0_f64, 1.0_f64),
        (1.0_f64, -1.0_f64, 1.0_f64),
        (-1.0_f64, 1.0_f64, 1.0_f64),
        (1.0_f64, 1.0_f64, 1.0_f64),
    ];

    let mut ke = [[0.0_f64; 24]; 24];
    for &xi in &gauss {
        for &eta in &gauss {
            for &zeta in &gauss {
                let mut b_mat = [[0.0_f64; 24]; 6];
                for (a, &(sx, sy, sz)) in local_nodes.iter().enumerate() {
                    let dn_dx =
                        0.125_f64 * sx * (1.0_f64 + sy * eta) * (1.0_f64 + sz * zeta) * inv_jx;
                    let dn_dy =
                        0.125_f64 * (1.0_f64 + sx * xi) * sy * (1.0_f64 + sz * zeta) * inv_jy;
                    let dn_dz =
                        0.125_f64 * (1.0_f64 + sx * xi) * (1.0_f64 + sy * eta) * sz * inv_jz;
                    let c0 = 3 * a;
                    b_mat[0][c0] = dn_dx;
                    b_mat[1][c0 + 1] = dn_dy;
                    b_mat[2][c0 + 2] = dn_dz;
                    b_mat[3][c0] = dn_dy;
                    b_mat[3][c0 + 1] = dn_dx;
                    b_mat[4][c0 + 1] = dn_dz;
                    b_mat[4][c0 + 2] = dn_dy;
                    b_mat[5][c0] = dn_dz;
                    b_mat[5][c0 + 2] = dn_dx;
                }
                let mut cb = [[0.0_f64; 24]; 6];
                for r in 0..6 {
                    for c in 0..24 {
                        let mut sum = 0.0_f64;
                        for k in 0..6 {
                            sum += c_mat[r][k] * b_mat[k][c];
                        }
                        cb[r][c] = sum;
                    }
                }
                for i in 0..24 {
                    for j in 0..24 {
                        let mut sum = 0.0_f64;
                        for r in 0..6 {
                            sum += b_mat[r][i] * cb[r][j];
                        }
                        ke[i][j] += det_j * sum;
                    }
                }
            }
        }
    }

    let mut free_map = BTreeMap::new();
    let mut next_free = 0_usize;
    for iz in 1..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                free_map.insert((ix, iy, iz), next_free);
                next_free += 1;
            }
        }
    }
    let n_dof = 3 * next_free;
    let mut coo = Coo::new(n_dof, n_dof);
    for ez in 0..nz {
        for ey in 0..ny {
            for ex in 0..nx {
                let mut g_dofs = [None; 24];
                let mut slot = 0_usize;
                for dz in 0..=1 {
                    for dy in 0..=1 {
                        for dx in 0..=1 {
                            if let Some(&fi) = free_map.get(&(ex + dx, ey + dy, ez + dz)) {
                                g_dofs[3 * slot] = Some(3 * fi);
                                g_dofs[3 * slot + 1] = Some(3 * fi + 1);
                                g_dofs[3 * slot + 2] = Some(3 * fi + 2);
                            }
                            slot += 1;
                        }
                    }
                }
                for (i, row_opt) in g_dofs.iter().enumerate() {
                    let Some(gi) = *row_opt else {
                        continue;
                    };
                    for (j, col_opt) in g_dofs.iter().enumerate() {
                        let Some(gj) = *col_opt else {
                            continue;
                        };
                        if lower_only && gj > gi {
                            continue;
                        }
                        let v = ke[i][j];
                        if v != 0.0_f64 {
                            coo.push(gi, gj, v);
                        }
                    }
                }
            }
        }
    }
    coo.assemble()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn eisenstat_operator_identity_and_symmetry_full_and_lower() {
    let csr_full = assemble_3d_elastic_cube(3, 3, 3, 1.0e6_f64, 0.33_f64, false);
    let csr_lower = assemble_3d_elastic_cube(3, 3, 3, 1.0e6_f64, 0.33_f64, true);
    let n = csr_full.nrows();
    let y: Vec<f64> = (0..n)
        .map(|i| det::sin(0.37_f64 * (i as f64) + 0.1_f64))
        .collect();
    let v: Vec<f64> = (0..n)
        .map(|i| det::cos(0.53_f64 * (i as f64) - 0.2_f64))
        .collect();

    for omega in [0.6_f64, 1.0_f64, 1.35_f64, 1.75_f64] {
        let sgs_full = EisenstatSgs::from_csr(&csr_full, omega).expect("valid full CSR");
        let sgs_lower = EisenstatSgs::from_csr_with_storage(
            &csr_lower,
            CsrStorage::LowerTriangle,
            omega,
            DEFAULT_SYMMETRY_TOL,
        )
        .expect("valid lower CSR");
        assert_eq!(sgs_full.extra_matrix_bytes(), 0);
        assert_eq!(sgs_lower.extra_matrix_bytes(), 0);

        let mut ah_y_full = vec![0.0_f64; n];
        let mut ah_y_lower = vec![0.0_f64; n];
        let mut ah_v_full = vec![0.0_f64; n];
        let mut scratch = vec![0.0_f64; n];
        sgs_full
            .apply_eisenstat_op(&y, &mut ah_y_full, &mut scratch)
            .expect("apply full");
        sgs_lower
            .apply_eisenstat_op(&y, &mut ah_y_lower, &mut scratch)
            .expect("apply lower");
        sgs_full
            .apply_eisenstat_op(&v, &mut ah_v_full, &mut scratch)
            .expect("apply full v");

        // Reference: E^{-1} * (A * (E^{-T} * y))
        let mut t = y.clone();
        sgs_full.backward_solve_in_place(&mut t).expect("bwd");
        let mut at = vec![0.0_f64; n];
        sgs_full.spmv(&t, &mut at).expect("spmv");
        sgs_full.forward_solve_in_place(&mut at).expect("fwd");

        let ref_norm = norm2(&at);
        let diff_full: Vec<f64> = ah_y_full.iter().zip(&at).map(|(a, b)| a - b).collect();
        let diff_lower: Vec<f64> = ah_y_lower.iter().zip(&at).map(|(a, b)| a - b).collect();
        assert!(
            norm2(&diff_full) / ref_norm <= 1.0e-14_f64,
            "full identity mismatch for omega={omega}"
        );
        assert!(
            norm2(&diff_lower) / ref_norm <= 1.0e-14_f64,
            "lower identity mismatch for omega={omega}"
        );

        // Symmetry: <A_hat y, v> == <y, A_hat v>
        let lhs = dot(&ah_y_full, &v);
        let rhs = dot(&y, &ah_v_full);
        let denom = norm2(&ah_y_full) * norm2(&v);
        assert!(
            (lhs - rhs).abs() / denom <= 1.0e-14_f64,
            "symmetry mismatch for omega={omega}: lhs={lhs}, rhs={rhs}"
        );

        // Standalone apply_sgs & Precond trait match across full and lower storage.
        let mut z_full = vec![0.0_f64; n];
        let mut z_lower = vec![0.0_f64; n];
        Precond::apply(&sgs_full, &y, &mut z_full);
        Precond::apply(&sgs_lower, &y, &mut z_lower);
        let z_diff: Vec<f64> = z_full.iter().zip(&z_lower).map(|(a, b)| a - b).collect();
        assert!(
            norm2(&z_diff) / norm2(&z_full) <= 1.0e-14_f64,
            "Precond full vs lower mismatch for omega={omega}"
        );
    }
}

#[test]
fn g0_eisenstat_sgs_beats_jacobi_on_3d_elastic_cube_zero_extra_matrix_memory() {
    for (cells, min_speedup) in [(4_usize, 1.8_f64), (5_usize, 2.0_f64)] {
        let csr_full = assemble_3d_elastic_cube(cells, cells, cells, 1.0e6_f64, 0.33_f64, false);
        let csr_lower = assemble_3d_elastic_cube(cells, cells, cells, 1.0e6_f64, 0.33_f64, true);
        let n = csr_full.nrows();

        let sgs_full = EisenstatSgs::from_csr(&csr_full, DEFAULT_OMEGA).expect("valid full CSR");
        let sgs_lower = EisenstatSgs::from_csr_with_storage(
            &csr_lower,
            CsrStorage::LowerTriangle,
            DEFAULT_OMEGA,
            DEFAULT_SYMMETRY_TOL,
        )
        .expect("valid lower CSR");
        assert_eq!(sgs_full.extra_matrix_bytes(), 0);
        assert_eq!(sgs_lower.extra_matrix_bytes(), 0);

        let x_exact: Vec<f64> = (0..n)
            .map(|i| {
                0.01_f64 * det::sin(0.21_f64 * (i as f64) + 0.3_f64)
                    + 0.005_f64 * ((i % 3) as f64 - 1.0_f64)
            })
            .collect();
        let mut b = vec![0.0_f64; n];
        sgs_full.spmv(&x_exact, &mut b).expect("spmv");

        let mut ws = EisenstatWorkspace::new(n);
        assert_eq!(ws.extra_matrix_bytes(), 0);
        let cap_before = ws.allocated_vector_bytes();

        let tol = 1.0e-13_f64;
        let mut x_jac = vec![0.0_f64; n];
        let rep_jac = pcg_jacobi(&sgs_full, &b, &mut x_jac, tol, 4000, &mut ws).expect("jacobi");
        assert!(rep_jac.converged, "jacobi failed on {cells}^3 cube");
        assert_eq!(rep_jac.extra_matrix_bytes, 0);

        let mut x_sgs = vec![0.0_f64; n];
        let rep_sgs =
            pcg_eisenstat_sgs(&sgs_full, &b, &mut x_sgs, tol, 2000, &mut ws).expect("eisenstat");
        assert!(rep_sgs.converged, "eisenstat failed on {cells}^3 cube");
        assert_eq!(rep_sgs.extra_matrix_bytes, 0);
        assert!(rep_sgs.true_rel_residual <= tol);

        let mut x_low = vec![0.0_f64; n];
        let rep_low =
            pcg_eisenstat_sgs(&sgs_lower, &b, &mut x_low, tol, 2000, &mut ws).expect("lower");
        assert!(
            rep_low.converged,
            "lower eisenstat failed on {cells}^3 cube"
        );
        assert_eq!(rep_low.extra_matrix_bytes, 0);
        assert_eq!(ws.allocated_vector_bytes(), cap_before);

        let speedup = (rep_jac.iters as f64) / (rep_sgs.iters as f64);
        assert!(
            speedup >= min_speedup,
            "{cells}^3 cube speedup {speedup:.2}x < {min_speedup:.2}x (jacobi={}, sgs={})",
            rep_jac.iters,
            rep_sgs.iters
        );
        assert!(
            max_abs_diff(&x_sgs, &x_exact) <= 1.0e-12_f64,
            "sgs vs exact error exceeded 1e-12"
        );
        assert!(
            max_abs_diff(&x_sgs, &x_jac) <= 1.0e-12_f64,
            "sgs vs jacobi error exceeded 1e-12"
        );
        assert!(
            max_abs_diff(&x_sgs, &x_low) <= 1.0e-12_f64,
            "full vs lower sgs error exceeded 1e-12"
        );
        assert_eq!(rep_sgs.iters, rep_low.iters);
    }
}

#[test]
fn eisenstat_handles_graded_diagonal_nonzero_guess_zero_rhs_and_empty() {
    let base = assemble_3d_elastic_cube(3, 3, 3, 1.0e6_f64, 0.30_f64, false);
    let n = base.nrows();
    // Apply diagonal congruence S * A * S spanning 4 orders of magnitude in diagonal entries.
    let scale: Vec<f64> = (0..n)
        .map(|i| det::powi(10.0_f64, (i % 3) as i32))
        .collect();
    let mut coo = Coo::new(n, n);
    for r in 0..n {
        let (cols, vals) = base.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            coo.push(r, c, scale[r] * v * scale[c]);
        }
    }
    let graded = coo.assemble();
    let sgs = EisenstatSgs::from_csr(&graded, 1.2_f64).expect("graded SPD");
    let x_exact: Vec<f64> = (0..n)
        .map(|i| det::sin(0.17_f64 * (i as f64)) / scale[i])
        .collect();
    let mut b = vec![0.0_f64; n];
    sgs.spmv(&x_exact, &mut b).expect("spmv");

    let mut ws = EisenstatWorkspace::new(n);
    let mut x = x_exact.iter().map(|&v| 0.5_f64 * v).collect::<Vec<f64>>();
    let rep = pcg_eisenstat_sgs(&sgs, &b, &mut x, 1.0e-13_f64, 1000, &mut ws).expect("solve");
    assert!(rep.converged);
    assert!(max_abs_diff(&x, &x_exact) <= 1.0e-12_f64);

    // Zero RHS returns immediately with x = 0.
    let zero_b = vec![0.0_f64; n];
    let rep_zero = pcg_eisenstat_sgs(&sgs, &zero_b, &mut x, 1.0e-12_f64, 100, &mut ws).expect("0");
    assert!(rep_zero.converged);
    assert_eq!(rep_zero.iters, 0);
    assert!(x.iter().all(|&v| v == 0.0_f64));

    // Empty 0x0 matrix succeeds trivially.
    let empty = Csr::identity(0);
    let sgs_empty = EisenstatSgs::from_csr(&empty, 1.0_f64).expect("empty");
    let rep_empty =
        pcg_eisenstat_sgs(&sgs_empty, &[], &mut [], 1.0e-12_f64, 10, &mut ws).expect("empty solve");
    assert!(rep_empty.converged);
    assert_eq!(rep_empty.iters, 0);
}

#[test]
fn eisenstat_refuses_invalid_csr_parameters_and_non_spd_inputs() {
    let eye = Csr::identity(2);
    for bad_omega in [0.0_f64, -0.5_f64, 2.0_f64, 2.5_f64, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            EisenstatSgs::from_csr(&eye, bad_omega),
            Err(EisenstatError::InvalidOmega { .. })
        ));
    }
    assert!(matches!(
        EisenstatSgs::from_csr_with_storage(&eye, CsrStorage::FullSymmetric, 1.0_f64, -1.0_f64),
        Err(EisenstatError::InvalidSymmetryTolerance { .. })
    ));

    // Raw CSR structural checks.
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 3, &[0, 1, 2], &[0, 1], &[1.0_f64, 1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::NonSquare { nrows: 2, ncols: 3 })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 1], &[0], &[1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::InvalidRowPtrLength {
            expected: 3,
            actual: 2
        })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[1, 1, 2], &[0, 1], &[1.0_f64, 1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::RowPtrDoesNotStartAtZero { first: 1 })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 2, 1], &[0], &[1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::RowPtrNotMonotone {
            row: 1,
            start: 2,
            end: 1
        })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 1, 3], &[0, 1], &[1.0_f64, 1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::RowPtrEndMismatch {
            row_ptr_end: 3,
            col_idx_len: 2
        })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 1, 2], &[0, 1], &[1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::ColValLengthMismatch {
            col_idx_len: 2,
            values_len: 1
        })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 1, 2], &[0, 2], &[1.0_f64, 1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::ColumnOutOfBounds {
            row: 1,
            col: 2,
            ncols: 2
        })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 2, 3], &[1, 0, 1], &[0.1_f64, 1.0_f64, 1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::ColumnsNotStrictlyAscending {
            row: 0,
            prev: 1,
            next: 0
        })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 2, 3], &[0, 1, 1], &[1.0_f64, 0.2_f64, 1.0_f64]),
            CsrStorage::LowerTriangle,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::UpperEntryInLowerStorage { row: 0, col: 1 })
    ));

    // Missing diagonal, non-positive diagonal, non-finite entry, asymmetric entry.
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 0, 1], &[1], &[2.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::MissingDiagonal { row: 0 })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 1, 2], &[0, 1], &[2.0_f64, -1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::NonPositiveDiagonal { row: 1, .. })
    ));
    assert!(matches!(
        EisenstatSgs::from_raw_csr(
            RawCsrView::new(2, 2, &[0, 1, 2], &[0, 1], &[f64::NAN, 1.0_f64]),
            CsrStorage::FullSymmetric,
            1.0_f64,
            1.0e-12_f64
        ),
        Err(EisenstatError::NonFiniteEntry { row: 0, col: 0, .. })
    ));
    let asym = Csr::from_parts(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![4.0_f64, 1.0_f64, 0.5_f64, 4.0_f64],
    );
    assert!(matches!(
        EisenstatSgs::from_csr(&asym, 1.0_f64),
        Err(EisenstatError::AsymmetricEntry { row: 0, col: 1, .. })
    ));

    // Symmetric matrix with positive diagonal but negative eigenvalue: [[1, 3], [3, 1]].
    let indef = Csr::from_parts(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![1.0_f64, 3.0_f64, 3.0_f64, 1.0_f64],
    );
    let sgs_indef = EisenstatSgs::from_csr(&indef, 1.0_f64).expect("positive diag & symmetric");
    let mut ws = EisenstatWorkspace::new(2);
    let mut x = [0.0_f64; 2];
    let b = [1.0_f64, -1.0_f64];
    assert!(matches!(
        pcg_eisenstat_sgs(&sgs_indef, &b, &mut x, 1.0e-12_f64, 10, &mut ws),
        Err(EisenstatError::NotPositiveDefinite { .. })
    ));

    // Vector validation refusals.
    let sgs_eye = EisenstatSgs::from_csr(&eye, 1.0_f64).expect("eye");
    assert!(matches!(
        pcg_eisenstat_sgs(&sgs_eye, &[1.0_f64], &mut x, 1.0e-12_f64, 10, &mut ws),
        Err(EisenstatError::DimensionMismatch { buffer: "b", .. })
    ));
    assert!(matches!(
        pcg_eisenstat_sgs(
            &sgs_eye,
            &[1.0_f64, f64::INFINITY],
            &mut x,
            1.0e-12_f64,
            10,
            &mut ws
        ),
        Err(EisenstatError::NonFiniteVector {
            buffer: "b",
            index: 1,
            ..
        })
    ));
    assert!(matches!(
        pcg_eisenstat_sgs(&sgs_eye, &[1.0_f64, 1.0_f64], &mut x, 0.0_f64, 10, &mut ws),
        Err(EisenstatError::InvalidSolveTolerance { .. })
    ));
}
