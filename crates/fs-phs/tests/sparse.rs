//! Structural admission, polarized energy, and exact transpose tests for
//! `fs_phs::sparse::SparsePortHamiltonian`.

use fs_phs::sparse::{SparsePhsError, SparsePortHamiltonian};
use fs_sparse::{Coo, Csr};

fn sparse_chain(masses: usize, stiffness: f64, damping: f64) -> SparsePortHamiltonian {
    let n = 2 * masses;
    let mut j_coo = Coo::new(n, n);
    let mut r_coo = Coo::new(n, n);
    let mut q_coo = Coo::new(n, n);
    let mut g_coo = Coo::new(n, 2);

    for k in 0..masses {
        let q_idx = 2 * k;
        let p_idx = 2 * k + 1;
        // dq_k/dt = p_k / m_k, dp_k/dt = -dH/dq_k - damping * v_k + F_k
        j_coo.push(q_idx, p_idx, 1.0);
        j_coo.push(p_idx, q_idx, -1.0);
        r_coo.push(p_idx, p_idx, damping);
        // Unit masses -> Q_{p,p} = 1.0; nearest-neighbor stiffness springs -> tridiagonal Q_{q,q}.
        q_coo.push(p_idx, p_idx, 1.0);
        q_coo.push(q_idx, q_idx, 2.0 * stiffness);
        if k + 1 < masses {
            let q_next = 2 * (k + 1);
            q_coo.push(q_idx, q_next, -stiffness);
            q_coo.push(q_next, q_idx, -stiffness);
        }
    }
    // Ports on first and last momenta.
    g_coo.push(1, 0, 1.0);
    g_coo.push(2 * (masses - 1) + 1, 1, 1.0);

    SparsePortHamiltonian::new(
        j_coo.assemble(),
        r_coo.assemble(),
        q_coo.assemble(),
        g_coo.assemble(),
    )
    .expect("valid sparse chain must admit")
}

#[test]
fn sparse_admission_accepts_gershgorin_and_non_diagonally_dominant_psd_and_refuses_invalid() {
    // 1. Standard chain (Q is tridiagonal SPD, R is diagonal PSD with zero diagonal on q slots).
    let chain = sparse_chain(128, 25.0, 0.4);
    assert_eq!(chain.state_dim(), 256);
    assert_eq!(chain.port_dim(), 2);
    assert!(
        chain.nnz_total() < 2000,
        "sparse chain should store O(n) nonzeros, got {}",
        chain.nnz_total()
    );

    // 2. Non-diagonally-dominant PSD R (exercises sparse SymbolicLdlt inertia fallback):
    //    R = v v^T with v = [1, 1, 1] -> diag = 1, off_abs = 2 > 1 (fails Gershgorin),
    //    eigenvalues {3, 0, 0} -> genuinely PSD!
    let mut r_coo = Coo::new(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            r_coo.push(i, j, 1.0);
        }
    }
    let j = Coo::new(3, 3).assemble();
    let q = Csr::identity(3);
    let mut g_coo = Coo::new(3, 1);
    g_coo.push(0, 0, 1.0);
    let rank1 = SparsePortHamiltonian::new(j.clone(), r_coo.assemble(), q.clone(), g_coo.assemble())
        .expect("rank-1 PSD R must admit via sparse LDLT inertia");
    assert_eq!(rank1.state_dim(), 3);

    // 3. Indefinite R with positive diagonals (diag = 1, off-diag = 2 -> eigenvalues {3, -1})
    //    must refuse as NotPsd!
    let bad_r = SparsePortHamiltonian::from_dense(
        2,
        1,
        &[0.0, 1.0, -1.0, 0.0],
        &[1.0, 2.0, 2.0, 1.0],
        &[1.0, 0.0, 0.0, 1.0],
        &[0.0, 1.0],
    );
    assert!(matches!(
        bad_r,
        Err(SparsePhsError::NotPsd { what: "R" })
    ));

    // 4. Negative diagonal R refuses immediately.
    let neg_diag_r = SparsePortHamiltonian::from_dense(
        2,
        1,
        &[0.0, 1.0, -1.0, 0.0],
        &[0.0, 0.0, 0.0, -0.1],
        &[1.0, 0.0, 0.0, 1.0],
        &[0.0, 1.0],
    );
    assert!(matches!(
        neg_diag_r,
        Err(SparsePhsError::NotPsd { what: "R" })
    ));

    // 5. Non-skew J refuses as NotSymmetric.
    let bad_j = SparsePortHamiltonian::from_dense(
        2,
        1,
        &[0.0, 1.0, 1.0, 0.0],
        &[0.0, 0.0, 0.0, 0.1],
        &[1.0, 0.0, 0.0, 1.0],
        &[0.0, 1.0],
    );
    assert!(matches!(
        bad_j,
        Err(SparsePhsError::NotSymmetric { what: "J" })
    ));

    // 6. Asymmetric Q refuses as NotSymmetric.
    let bad_q = SparsePortHamiltonian::from_dense(
        2,
        1,
        &[0.0, 1.0, -1.0, 0.0],
        &[0.0, 0.0, 0.0, 0.1],
        &[1.0, 0.2, 0.0, 1.0],
        &[0.0, 1.0],
    );
    assert!(matches!(
        bad_q,
        Err(SparsePhsError::NotSymmetric { what: "Q" })
    ));

    // 7. Non-finite entry refuses.
    let nan_g = SparsePortHamiltonian::from_dense(
        2,
        1,
        &[0.0, 1.0, -1.0, 0.0],
        &[0.0, 0.0, 0.0, 0.1],
        &[1.0, 0.0, 0.0, 1.0],
        &[0.0, f64::NAN],
    );
    assert!(matches!(
        nan_g,
        Err(SparsePhsError::NonFinite { what: "G" })
    ));
}

#[test]
fn midpoint_operator_transpose_polarized_energy_and_cancellation_hold() {
    let chain = sparse_chain(64, 15.0, 0.35);
    let n = chain.state_dim();
    let dt_s = 0.005;

    let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
    let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.53 + 0.2).cos()).collect();
    let mut mv = vec![0.0; n];
    let mut mtw = vec![0.0; n];
    chain
        .apply_midpoint_operator(dt_s, &v, &mut mv, || false)
        .unwrap();
    chain
        .apply_midpoint_operator_transpose(dt_s, &w, &mut mtw, || false)
        .unwrap();
    let lhs: f64 = mv.iter().zip(&w).map(|(a, b)| a * b).sum();
    let rhs: f64 = v.iter().zip(&mtw).map(|(a, b)| a * b).sum();
    let scale = lhs.abs().max(rhs.abs()).max(1.0);
    assert!(
        (lhs - rhs).abs() < 1e-13 * scale,
        "midpoint transpose mismatch: lhs={lhs}, rhs={rhs}"
    );

    // Polarized energy difference matches H(b) - H(a) tightly.
    let delta = chain.delta_hamiltonian_polarized(&v, &w).unwrap();
    let direct = chain.hamiltonian(&w).unwrap() - chain.hamiltonian(&v).unwrap();
    assert!((delta - direct).abs() < 1e-12 * direct.abs().max(1.0));

    // Cooperative cancellation inside sparse apply refuses without modifying out.
    let mut untouched = vec![42.0; n];
    let mut polls = 0;
    let err = chain.apply_midpoint_operator(dt_s, &v, &mut untouched, || {
        polls += 1;
        polls >= 2
    });
    assert_eq!(err, Err(SparsePhsError::Cancelled));
    assert!(untouched.iter().all(|&x| x == 42.0));
}
