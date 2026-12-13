//! Battery for symmetry harvesting (addendum Proposal 13). Covers the cyclic
//! character table, the circulant matvec/solve round-trip (block-diagonal DFT
//! solve, including a non-symmetric operator to pin the eigenvalue sign),
//! singular detection, the certified asymmetry residual, isotypic
//! symmetrization, and the certified perturbation bound for approximate
//! symmetry, plus determinism.

use fs_symmetry::{
    CyclicGroup, SymmetryError, circulant_matvec, cyclic_residual, solve_circulant, symmetrize,
    symmetrized_solve,
};

fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn the_cyclic_character_table_is_roots_of_unity() {
    let g = CyclicGroup::new(4);
    // trivial irrep is 1 everywhere.
    for e in 0..4 {
        let (re, im) = g.character(0, e);
        assert!((re - 1.0).abs() < 1e-12 && im.abs() < 1e-12);
    }
    // irrep 1 at element 1 = i.
    let (re, im) = g.character(1, 1);
    assert!(re.abs() < 1e-12 && (im - 1.0).abs() < 1e-12);
    // irrep 2 at element 1 = -1.
    let (re, im) = g.character(2, 1);
    assert!((re + 1.0).abs() < 1e-12 && im.abs() < 1e-12);
}

#[test]
fn the_block_diagonal_solve_inverts_the_circulant() {
    // a NON-symmetric, diagonally-dominant circulant (pins the eigenvalue sign).
    let c = [4.0, 1.0, 2.0, 0.0];
    let b = [1.0, -2.0, 3.0, 0.5];
    let x = solve_circulant(&c, &b).unwrap();
    // C x must reproduce b (the symmetry-adapted solve equals the full solve).
    let cx = circulant_matvec(&c, &x).unwrap();
    assert!(dist(&cx, &b) < 1e-9, "residual {}", dist(&cx, &b));
}

#[test]
fn the_solve_scales_to_a_larger_ring() {
    // a 12-node ring (3-fold friendly): symmetric, diagonally dominant.
    let mut c = vec![0.0; 12];
    c[0] = 6.0;
    c[1] = -1.0;
    c[11] = -1.0;
    let b: Vec<f64> = (0..12).map(|i| (f64::from(i) - 5.0).sin()).collect();
    let x = solve_circulant(&c, &b).unwrap();
    assert!(dist(&circulant_matvec(&c, &x).unwrap(), &b) < 1e-9);
}

#[test]
fn a_singular_circulant_is_rejected() {
    // all-ones first row -> a zero eigenvalue.
    assert_eq!(
        solve_circulant(&[1.0, 1.0, 1.0, 1.0], &[1.0, 0.0, 0.0, 0.0]),
        Err(SymmetryError::Singular)
    );
    // shape errors.
    assert!(matches!(
        solve_circulant(&[1.0, 2.0], &[1.0]),
        Err(SymmetryError::LengthMismatch { .. })
    ));
    assert_eq!(solve_circulant(&[], &[]), Err(SymmetryError::EmptyInput));
}

#[test]
fn the_asymmetry_residual_is_certified() {
    // exactly 2-fold symmetric: [1,2,1,2] is invariant under a shift by 2.
    let r = cyclic_residual(&[1.0, 2.0, 1.0, 2.0], 2).unwrap();
    assert!(r.is_exact && r.residual < 1e-12);
    // not symmetric -> a positive residual.
    let a = cyclic_residual(&[1.0, 2.0, 3.0, 4.0], 2).unwrap();
    assert!(!a.is_exact && a.residual > 0.0);
    // error paths.
    assert_eq!(cyclic_residual(&[], 2), Err(SymmetryError::EmptyInput));
    assert_eq!(
        cyclic_residual(&[1.0, 2.0, 3.0], 2),
        Err(SymmetryError::NotDivisible { len: 3, k_fold: 2 })
    );
    assert_eq!(
        cyclic_residual(&[1.0, 2.0], 0),
        Err(SymmetryError::ZeroFold)
    );
}

#[test]
fn the_exact_symmetry_verdict_is_scale_invariant() {
    // Regression: `is_exact` must gate on RELATIVE asymmetry. The old absolute
    // `residual <= 1e-12` certified a tiny wildly-asymmetric field as exactly
    // symmetric (false positive), and rejected a large field symmetric to full
    // double precision (false negative).
    // (a) A tiny but grossly asymmetric field must NOT read as exact.
    let tiny_asym = cyclic_residual(&[1e-13, 2e-13, 0.0, 0.0], 2).unwrap();
    assert!(
        tiny_asym.relative > 1.0,
        "sanity: this field is ~141% asymmetric"
    );
    assert!(
        !tiny_asym.is_exact,
        "a tiny asymmetric field must never be certified exactly symmetric"
    );
    // (b) A large field that IS 2-fold symmetric must read as exact.
    let big_sym = cyclic_residual(&[1e12, 3e12, 1e12, 3e12], 2).unwrap();
    assert!(
        big_sym.is_exact,
        "a large 2-fold-symmetric field must be exact"
    );
    // (c) The verdict matches its unit-scale twin (scale invariance).
    let unit_sym = cyclic_residual(&[1.0, 3.0, 1.0, 3.0], 2).unwrap();
    assert_eq!(unit_sym.is_exact, big_sym.is_exact);
}

#[test]
fn symmetrize_projects_onto_the_symmetric_subspace() {
    let (sym, asym) = symmetrize(&[1.0, 2.0, 3.0, 4.0], 2).unwrap();
    assert_eq!(sym, vec![2.0, 3.0, 2.0, 3.0]);
    assert_eq!(asym, vec![-1.0, -1.0, 1.0, 1.0]);
    // the symmetric part is now EXACTLY 2-fold symmetric.
    assert!(cyclic_residual(&sym, 2).unwrap().is_exact);
    // sym + asym reconstructs the original.
    for i in 0..4 {
        assert!((sym[i] + asym[i] - [1.0, 2.0, 3.0, 4.0][i]).abs() < 1e-12);
    }
}

#[test]
fn approximate_symmetry_yields_a_bound_that_contains_the_true_correction() {
    let c = [4.0, 1.0, 2.0, 1.0]; // symmetric, well-conditioned (lambda_min = 2)
    let rhs = [1.0, 2.0, 3.0, 8.0]; // NOT 2-fold symmetric
    let pb = symmetrized_solve(&c, &rhs, 2).unwrap();
    // the true full solution and the symmetric-part solution.
    let x_full = solve_circulant(&c, &rhs).unwrap();
    let true_correction = dist(&x_full, &pb.symmetric_solution);
    assert!(pb.asymmetry_residual > 0.0);
    // the certificate must CONTAIN the true correction.
    assert!(
        true_correction <= pb.correction_bound + 1e-9,
        "correction {true_correction} exceeded bound {}",
        pb.correction_bound
    );
}

#[test]
fn solving_is_deterministic() {
    let c = [4.0, 1.0, 2.0, 0.0];
    let b = [1.0, -2.0, 3.0, 0.5];
    assert_eq!(solve_circulant(&c, &b), solve_circulant(&c, &b));
}

#[test]
fn bloch_sector_phases_dihedral_and_representation_residual_check() {
    use fs_symmetry::{
        ComplexSectorPhase, DihedralGroup, bloch_cyclic_residual, bloch_cyclic_residual_complex,
        dihedral_residual, representation_residual_check,
    };
    use std::f64::consts::TAU;

    // 4-pole alternating N-S rotor wave cos(2 * theta) over 16 nodes:
    // 4 sectors -> anti-periodic (-1) under shift by pi/2 (4 samples), periodic (+1) under pi (8 samples)!
    let n = 16usize;
    let pole_wave: Vec<f64> = (0..n)
        .map(|i| (2.0 * TAU * (i as f64) / (n as f64)).cos())
        .collect();
    let anti = bloch_cyclic_residual(&pole_wave, 4, ComplexSectorPhase::antiperiodic()).unwrap();
    assert!(anti.is_exact && anti.relative < 1e-12);
    let per = bloch_cyclic_residual(&pole_wave, 4, ComplexSectorPhase::periodic()).unwrap();
    assert!(!per.is_exact && per.relative > 1.0);

    // Complex Bloch wave e^{i * 3 * theta} over 12 nodes with k=4 -> sector phase e^{i * 3*pi/2} = -i!
    let c_wave: Vec<(f64, f64)> = (0..12)
        .map(|i| {
            let t = 3.0 * TAU * (i as f64) / 12.0;
            (t.cos(), t.sin())
        })
        .collect();
    let phase_3 = ComplexSectorPhase::from_sector_harmonic(4, 3).unwrap();
    let c_res = bloch_cyclic_residual_complex(&c_wave, 4, phase_3).unwrap();
    assert!(c_res.is_exact && c_res.relative < 1e-12);

    // Dihedral D_4 symmetry on even cosine wave cos(4 theta):
    let d4_wave: Vec<f64> = (0..16)
        .map(|i| (4.0 * TAU * (i as f64) / 16.0).cos())
        .collect();
    let d4 = dihedral_residual(&d4_wave, 4).unwrap();
    assert!(d4.is_exact && d4.cyclic.is_exact && d4.reflection.is_exact);
    assert_eq!(DihedralGroup::new(4).order(), 8);

    // Legal vs deliberately illegal (broken magnet pole) representation residual check:
    let legal = representation_residual_check(&pole_wave, 4, &[2], 1e-10).unwrap();
    assert!(legal.is_legal && legal.relative_residual < 1e-12);

    let mut broken_magnet = pole_wave.clone();
    broken_magnet[0] *= 0.65; // demagnetized pole breaks 4-sector anti-periodic symmetry!
    broken_magnet[1] *= 0.65;
    let illegal = representation_residual_check(&broken_magnet, 4, &[2], 1e-6).unwrap();
    assert!(!illegal.is_legal && illegal.relative_residual > 0.05);
    assert!(illegal.dominant_forbidden_harmonic.is_some());

    // Exact scale invariance at extreme sub-nano (1e-200) and extreme large (1e200) amplitudes:
    for &scale in &[1.0e-200_f64, 1.0e200_f64] {
        let scaled_legal: Vec<f64> = pole_wave.iter().map(|&x| x * scale).collect();
        let scaled_broken: Vec<f64> = broken_magnet.iter().map(|&x| x * scale).collect();
        let s_anti =
            bloch_cyclic_residual(&scaled_legal, 4, ComplexSectorPhase::antiperiodic()).unwrap();
        assert!(s_anti.is_exact && s_anti.relative < 1e-12);
        let s_leg = representation_residual_check(&scaled_legal, 4, &[2], 1e-10).unwrap();
        assert!(s_leg.is_legal && s_leg.relative_residual < 1e-12);
        let s_ill = representation_residual_check(&scaled_broken, 4, &[2], 1e-6).unwrap();
        assert!(
            !s_ill.is_legal && (s_ill.relative_residual - illegal.relative_residual).abs() < 1e-12,
            "scale {scale:e} broke illegal-symmetry detection: {:?}",
            s_ill
        );
        let s_d4_wave: Vec<f64> = d4_wave.iter().map(|&x| x * scale).collect();
        let s_d4 = dihedral_residual(&s_d4_wave, 4).unwrap();
        assert!(s_d4.is_exact && s_d4.reflection.is_exact);
    }
}
