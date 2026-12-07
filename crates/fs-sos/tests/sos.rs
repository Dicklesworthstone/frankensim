//! Battery for proof-carrying optimization (fs-sos). The load-bearing split is
//! between coefficient-residual diagnostics and sound value claims: exact
//! non-constant cancellation admits a global bound, while arbitrary residuals
//! are enclosed only on an explicit finite radius.

use fs_sos::{
    Poly, SosCertificate, certify_quadratic, is_psd, lyapunov_certifies_stability, square,
};

#[test]
fn polynomial_arithmetic_is_correct() {
    // (1+x)(1-x) = 1 - x².
    let prod = Poly::new(vec![1.0, 1.0]).mul(&Poly::new(vec![1.0, -1.0]));
    assert_eq!(prod.coeffs(), &[1.0, 0.0, -1.0]);
    assert!((prod.eval(2.0) - (-3.0)).abs() < 1e-12);
    assert_eq!(prod.degree(), 2);
    // (x-2)² = x² - 4x + 4.
    assert_eq!(
        square(&Poly::new(vec![-2.0, 1.0])).coeffs(),
        &[4.0, -4.0, 1.0]
    );
}

#[test]
fn a_quadratic_certificate_is_exact_and_sound() {
    // p(x) = x² - 4x + 7, global min 3 at x = 2.
    let p = Poly::new(vec![7.0, -4.0, 1.0]);
    let cert = certify_quadratic(1.0, -4.0, 7.0).unwrap();
    assert!(cert.verify(&p, 1e-9));
    // Radius-scoped value claim (bead wa8i S2: the old tol-based global
    // claim was forgeable): sound and barely degraded for an honest cert.
    let bound = cert.certified_bound_on(&p, 1e3).unwrap();
    assert!(bound <= 3.0 + 1e-12 && bound > 3.0 - 1e-6, "bound {bound}");
    // the certified bound is a true lower bound everywhere.
    for k in -50..=50 {
        let x = f64::from(k) * 0.2;
        assert!(p.eval(x) >= 3.0 - 1e-9, "p({x}) = {} < 3", p.eval(x));
    }
}

#[test]
fn a_multi_square_certificate_proves_a_tight_bound() {
    // p(x) = x⁴ + 2x² + 1, min 1 at x = 0; p - 1 = (x²)² + (√2 x)².
    let p = Poly::new(vec![1.0, 0.0, 2.0, 0.0, 1.0]);
    let cert = SosCertificate {
        squares: vec![
            Poly::new(vec![0.0, 0.0, 1.0]),
            Poly::new(vec![0.0, 2.0_f64.sqrt()]),
        ],
        lower_bound: 1.0,
    };
    assert!(cert.verify(&p, 1e-9));
    let bound = cert.certified_bound_on(&p, 1e3).unwrap();
    assert!(bound <= 1.0 + 1e-12 && bound > 1.0 - 1e-6, "bound {bound}");
    for k in -50..=50 {
        let x = f64::from(k) * 0.2;
        assert!(p.eval(x) >= 1.0 - 1e-9);
    }
}

#[test]
fn there_are_zero_false_certificates() {
    let p = Poly::new(vec![7.0, -4.0, 1.0]); // min 3
    // a certificate claiming a bound ABOVE the true minimum does not verify.
    let liar = SosCertificate {
        squares: vec![Poly::new(vec![-2.0, 1.0])], // the correct square (x-2)
        lower_bound: 5.0,                          // but a false, too-high bound
    };
    assert!(!liar.verify(&p, 1e-9));
    // The liar cannot extract a false value claim from ANY door — and
    // the global door does something better than refuse: this liar's
    // residual is EXACTLY the constant −2 (dyadic arithmetic), so the
    // exact absorption CORRECTS the lie: p − 5 = (x−2)² − 2 ⇒ p ≥ 3,
    // the TRUE minimum. The claimed 5.0 is never repeated.
    let corrected = liar.certified_bound_global(&p).unwrap();
    assert!(
        corrected < liar.lower_bound && corrected <= 3.0 + 1e-12 && corrected > 3.0 - 1e-9,
        "the lie is corrected to the true bound, not repeated: {corrected}"
    );
    let liar_bound = liar.certified_bound_on(&p, 1e3).unwrap();
    assert!(
        liar_bound <= 3.0 + 1e-12,
        "radius door also never exceeds truth: {liar_bound}"
    );
    // a bogus square set does not verify either.
    let bogus = SosCertificate {
        squares: vec![Poly::new(vec![0.0, 1.0])], // x², missing the +1
        lower_bound: 0.0,
    };
    assert!(!bogus.verify(&Poly::new(vec![1.0, 0.0, 1.0]), 1e-9)); // p = x² + 1
}

#[test]
fn maximum_finite_residual_degrades_to_an_unbounded_claim() {
    // Bead frankensim-mujoco-robotics-k6d9k.3: outward-rounded `0.0 - f64::MAX`
    // overflows to `-inf`, and certified bound doors now refuse non-finite
    // results cleanly (`None`) instead of returning `Some(-inf)`.
    let p = Poly::constant(f64::MAX);
    let cert = SosCertificate {
        squares: Vec::new(),
        lower_bound: 0.0,
    };
    assert_eq!(cert.certified_bound_global(&p), None);
    assert_eq!(cert.certified_bound_on(&p, 1.0), None);
}

#[test]
fn certify_quadratic_rejects_unbounded_forms() {
    assert!(certify_quadratic(-1.0, 0.0, 0.0).is_none()); // opens downward
    assert!(certify_quadratic(0.0, 1.0, 0.0).is_none()); // linear
    assert!(certify_quadratic(f64::NAN, 0.0, 0.0).is_none());
    assert!(certify_quadratic(1.0, f64::INFINITY, 0.0).is_none());
    assert!(certify_quadratic(f64::MIN_POSITIVE, f64::MAX, 0.0).is_none());
}

#[test]
fn psd_feasibility_is_decided_correctly() {
    assert!(is_psd(&[vec![2.0, 0.0], vec![0.0, 3.0]], 1e-9));
    assert!(is_psd(&[vec![2.0, 1.0], vec![1.0, 2.0]], 1e-9)); // eigenvalues 1, 3
    assert!(is_psd(&[vec![0.0, 0.0], vec![0.0, 0.0]], 1e-9)); // boundary
    assert!(!is_psd(&[vec![1.0, 2.0], vec![2.0, 1.0]], 1e-9)); // eigenvalues 3, -1
    assert!(!is_psd(&[vec![1.0, 0.0], vec![0.0, -0.5]], 1e-9));
}

#[test]
fn a_lyapunov_certificate_decides_linear_stability() {
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    // stable: ẋ = diag(-1,-2) x, V = xᵀx certifies stability.
    assert!(lyapunov_certifies_stability(
        [[-1.0, 0.0], [0.0, -2.0]],
        identity
    ));
    // unstable: an eigenvalue at +1 -> no quadratic certificate with P = I.
    assert!(!lyapunov_certifies_stability(
        [[1.0, 0.0], [0.0, -1.0]],
        identity
    ));
}

#[test]
fn non_symmetric_input_cannot_forge_a_certificate() {
    // A = [[0,-1],[-1,0]] has eigenvalues ±1 → UNSTABLE. A quadratic form
    // xᵀPx depends only on the SYMMETRIC part (P+Pᵀ)/2, so a non-symmetric P
    // must never forge a certificate the symmetric part cannot support. Here
    // (P+Pᵀ)/2 = [[1, 1.5],[1.5, 1]] is INDEFINITE (eigenvalues 2.5, −0.5).
    let a = [[0.0, -1.0], [-1.0, 0.0]];
    let p = [[1.0, 0.0], [3.0, 1.0]];
    assert!(
        !lyapunov_certifies_stability(a, p),
        "forged a stability certificate for an UNSTABLE system via non-symmetric P"
    );
    // is_psd must judge the quadratic form (its symmetric part), which is
    // indefinite → NOT PSD.
    assert!(
        !is_psd(&[vec![1.0, 0.0], vec![3.0, 1.0]], 1e-9),
        "non-symmetric matrix falsely judged PSD (symmetric part is indefinite)"
    );
    // A genuinely PSD form given non-symmetrically must still read PSD
    // (symmetric part [[2,1],[1,2]], eigenvalues 1,3).
    assert!(is_psd(&[vec![2.0, 0.0], vec![2.0, 2.0]], 1e-9));
}

#[test]
fn certification_is_deterministic() {
    let p = Poly::new(vec![7.0, -4.0, 1.0]);
    let a = certify_quadratic(1.0, -4.0, 7.0).unwrap();
    let b = certify_quadratic(1.0, -4.0, 7.0).unwrap();
    assert_eq!(a.residual(&p).to_bits(), b.residual(&p).to_bits());
}

#[test]
fn s2_counterexample_cannot_forge_a_value_claim() {
    // Bead wa8i S2: squares = [x − 10⁶], lower_bound = 0,
    // p = (x − 10⁶)² − 1e−9 − 1e−9·x. The coefficient residual is
    // ~9.3e−10 ≤ 1e−9, so the IDENTITY check passes — but
    // p(10⁶) ≈ −9.8e−4 < 0, so a global "p ≥ 0" claim is a FORGERY.
    let q = Poly::new(vec![-1e6, 1.0]);
    let sq = fs_sos::square(&q);
    let c = sq.coeffs().to_vec();
    let p = Poly::new(vec![c[0] - 1e-9, c[1] - 1e-9, c[2]]);
    let cert = SosCertificate {
        squares: vec![q],
        lower_bound: 0.0,
    };
    // The identity check is honest about what it checks…
    assert!(
        cert.verify(&p, 1e-9),
        "the decomposition identity DOES hold to tol"
    );
    // …but no value claim is available: global requires exactly-zero
    // non-constant residual coefficients.
    assert_eq!(
        cert.certified_bound_global(&p),
        None,
        "a nonzero linear residual coefficient must block the global claim"
    );
    // The radius-scoped bound is a TRUE statement that correctly does
    // not certify p ≥ 0: at radius 2e6 the envelope exceeds |p(10⁶)|.
    let bound = cert.certified_bound_on(&p, 2e6).expect("finite radius");
    let p_at_root: f64 = p
        .coeffs()
        .iter()
        .rev()
        .fold(0.0, |acc, &ck| acc.mul_add(1e6, ck));
    assert!(
        p_at_root < 0.0,
        "the counterexample dips negative: {p_at_root:.3e}"
    );
    assert!(
        bound <= p_at_root,
        "the rigorous bound must sit at or below the true dip: {bound:.3e} vs {p_at_root:.3e}"
    );
}

#[test]
fn radius_bound_is_sound_and_useful_for_honest_certs() {
    // certify_quadratic's own certificates: the float residual is a few
    // ulps, so the radius bound degrades lower_bound only negligibly —
    // and stays SOUND (≤ the true minimum + nothing).
    let cert = certify_quadratic(1.0, -4.0, 7.0).expect("a > 0"); // min 3 at x=2
    let p = Poly::new(vec![7.0, -4.0, 1.0]);
    let bound = cert.certified_bound_on(&p, 1e3).expect("finite radius");
    assert!(
        bound <= 3.0 + 1e-12,
        "never above the true minimum: {bound}"
    );
    assert!(
        bound > 3.0 - 1e-6,
        "an honest cert must not be degraded into uselessness: {bound}"
    );
    // A LIAR certificate (claims a bound above the true minimum) stays
    // structurally unable to forge: its residual is large, so the
    // radius bound lands far BELOW its claim (the lie becomes visible
    // as degradation, never as a false claim).
    let liar = SosCertificate {
        squares: vec![Poly::new(vec![-2.0, 1.0])],
        lower_bound: 5.0,
    };
    let liar_bound = liar.certified_bound_on(&p, 1e3).expect("finite radius");
    assert!(
        liar_bound < 3.0,
        "the liar's rigorous bound must fall below the true minimum: {liar_bound}"
    );
}

#[test]
fn exact_zero_residual_certifies_globally() {
    // A certificate built from EXACT dyadic coefficients: p = (x − 1)²
    // + 2 with q = x − 1 (all coefficients and products exactly
    // representable) ⇒ the residual is identically zero and the GLOBAL
    // claim is a theorem.
    let q = Poly::new(vec![-1.0, 1.0]);
    let p = Poly::new(vec![3.0, -2.0, 1.0]); // (x−1)² + 2
    let cert = SosCertificate {
        squares: vec![q],
        lower_bound: 2.0,
    };
    let bound = cert
        .certified_bound_global(&p)
        .expect("exact dyadic cert must certify globally");
    assert_eq!(
        bound.to_bits(),
        2.0_f64.to_bits(),
        "the global bound is the exact lower bound: {bound}"
    );
}

#[test]
fn poly_trims_only_exact_zero_trailing_terms() {
    // Exact +0.0 and -0.0 trailing terms are trimmed down to at least one term.
    let p_zero = Poly::new(vec![1.0, 0.0, -0.0, 0.0]);
    assert_eq!(p_zero.coeffs(), &[1.0]);
    assert_eq!(p_zero.degree(), 0);

    let all_zero = Poly::new(vec![0.0, -0.0, 0.0]);
    assert_eq!(all_zero.coeffs(), &[0.0]);
    assert_eq!(all_zero.degree(), 0);

    // Every nonzero trailing coefficient (including < 1e-15 and subnormals) is preserved.
    let min_subnormal = f64::from_bits(1);
    for tiny in [
        -2.0_f64.powi(-50),
        2.0_f64.powi(-50),
        1e-16,
        -1e-100,
        1e-300,
        f64::MIN_POSITIVE,
        min_subnormal,
        -min_subnormal,
    ] {
        let p = Poly::new(vec![1.0, tiny, 0.0, -0.0]);
        assert_eq!(p.degree(), 1, "tiny coefficient {tiny:e} was dropped");
        assert_eq!(p.coeffs().len(), 2);
        assert_eq!(p.coeffs()[1].to_bits(), tiny.to_bits());
    }

    // Exact cancellation trims, while nonzero floating residual < 1e-15 stays.
    let exact_cancel = Poly::new(vec![1.0, 1.0]).sub(&Poly::new(vec![0.0, 1.0]));
    assert_eq!(exact_cancel.coeffs(), &[1.0]);
    let sqrt2_sq = square(&Poly::new(vec![0.0, 2.0_f64.sqrt()]));
    let residual_poly = sqrt2_sq.sub(&Poly::new(vec![0.0, 0.0, 2.0]));
    assert_eq!(residual_poly.degree(), 2);
    assert_ne!(residual_poly.coeffs()[2], 0.0);
}

#[test]
fn adversarial_tiny_linear_term_on_large_domain_cannot_forge_certificate() {
    // p(x) = 1 - 2^-50 * x; previously Poly::new dropped -2^-50 (< 1e-15) and
    // falsely certified p(x) >= 1.0 globally and on |x| <= 2^28, even though
    // p(2^28) = 1 - 2^-22 < 1.0 exactly.
    let slope = -2.0_f64.powi(-50);
    let p = Poly::new(vec![1.0, slope]);
    assert_eq!(p.degree(), 1);
    assert_eq!(p.coeffs()[1].to_bits(), slope.to_bits());

    let cert = SosCertificate {
        squares: Vec::new(),
        lower_bound: 1.0,
    };
    assert_eq!(
        cert.certified_bound_global(&p),
        None,
        "nonzero linear term -2^-50*x cannot admit a global bound"
    );

    let radius = 2.0_f64.powi(28);
    let exact_at_radius = 1.0 - 2.0_f64.powi(-22);
    // Sanity check: 1 - 2^-22 is exact in IEEE-754 binary64.
    assert_eq!(
        fs_ivl::expansion::expansion_sign(&fs_ivl::expansion::expansion_diff(
            &fs_ivl::expansion::diff_expansion(1.0, 2.0_f64.powi(-22)),
            &[exact_at_radius]
        )),
        0
    );

    let bound = cert
        .certified_bound_on(&p, radius)
        .expect("finite bound on |x| <= 2^28");
    assert!(bound < 1.0, "must not certify >= 1.0; got {bound:.17e}");
    assert!(
        bound <= exact_at_radius,
        "bound {bound:.17e} exceeded exact p(2^28) = {exact_at_radius:.17e}"
    );
    assert!(
        bound >= exact_at_radius - 1e-14,
        "bound {bound:.17e} degraded excessively below {exact_at_radius:.17e}"
    );
}

#[test]
fn sub_ulp_residual_rounds_downward_not_to_nearest() {
    // Radius-scoped: p(x) = 1 - 2^-100 * x on |x| <= 1 has p(1) = 1 - 2^-100 < 1.
    // Round-to-nearest `1.0 - 2^-100` rounds back up to 1.0 (unsound).
    let p_lin = Poly::new(vec![1.0, -2.0_f64.powi(-100)]);
    let cert_lin = SosCertificate {
        squares: Vec::new(),
        lower_bound: 1.0,
    };
    let lb_lin = cert_lin
        .certified_bound_on(&p_lin, 1.0)
        .expect("finite bound");
    assert!(
        lb_lin <= 1.0_f64.next_down(),
        "sub-ULP linear residual rounded up to {lb_lin:.17e}"
    );

    // Global: p(x) = x^2 + 2^-29*x + 1 = (x + 2^-30)^2 + (1 - 2^-60).
    // True global minimum at x = -2^-30 is 1 - 2^-60 < 1.0.
    let q = Poly::new(vec![2.0_f64.powi(-30), 1.0]);
    let p_quad = Poly::new(vec![1.0, 2.0_f64.powi(-29), 1.0]);
    let cert_quad = SosCertificate {
        squares: vec![q],
        lower_bound: 1.0,
    };
    let lb_global = cert_quad
        .certified_bound_global(&p_quad)
        .expect("exact non-constant cancellation");
    assert!(
        lb_global <= 1.0_f64.next_down(),
        "sub-ULP constant residual rounded up to {lb_global:.17e}"
    );
    let lb_rad = cert_quad
        .certified_bound_on(&p_quad, 1.0)
        .expect("finite radius bound");
    assert!(
        lb_rad <= 1.0_f64.next_down(),
        "sub-ULP constant residual on radius rounded up to {lb_rad:.17e}"
    );
}

#[test]
fn multi_limb_expansion_residual_is_enclosed_outward() {
    // 12 squares generating 12 distinct non-overlapping limbs spanning 2^-54..2^-494.
    let squares_const: Vec<Poly> = (0..12)
        .map(|k| Poly::constant(2.0_f64.powi(-27 - 20 * k)))
        .collect();
    let p_const = Poly::constant(1.0);
    let cert_const = SosCertificate {
        squares: squares_const,
        lower_bound: 1.0,
    };
    let gb = cert_const
        .certified_bound_global(&p_const)
        .expect("multi-limb constant residual stays finite");
    assert!(gb <= 1.0_f64.next_down(), "got {gb:.17e}");

    // Non-constant multi-limb residual: 12 squares of (2^-2*x + 2^(-27-20k)).
    let squares_lin: Vec<Poly> = (0..12)
        .map(|k| Poly::new(vec![2.0_f64.powi(-27 - 20 * k), 0.25]))
        .collect();
    let p_lin = Poly::new(vec![1.0, 2.0_f64.powi(-28), 3.0]);
    let cert_lin = SosCertificate {
        squares: squares_lin,
        lower_bound: 1.0,
    };
    assert_eq!(cert_lin.certified_bound_global(&p_lin), None);
    let rb = cert_lin
        .certified_bound_on(&p_lin, 1.0)
        .expect("multi-limb radius bound stays finite");
    // Exact lower bound envelope is 1 - sum_{k=0..11} 2^(-54-40k) - sum_{k=1..11} 2^(-28-20k)
    // < 1 - 2^-48.
    assert!(
        rb <= 1.0 - 2.0_f64.powi(-48),
        "multi-limb bound {rb:.17e} exceeded 1 - 2^-48"
    );
}

#[test]
fn certified_bounds_refuse_invalid_radii_non_finite_and_overflow() {
    let p_ok = Poly::new(vec![1.0, 0.0, 1.0]);
    let cert_ok = SosCertificate {
        squares: vec![Poly::new(vec![0.0, 1.0])],
        lower_bound: 1.0,
    };
    for bad_radius in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        -1.0,
        -1e-300,
        -f64::MAX,
    ] {
        assert_eq!(
            cert_ok.certified_bound_on(&p_ok, bad_radius),
            None,
            "radius {bad_radius:?} must be refused"
        );
    }

    // Non-finite lower_bound.
    for bad_lb in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cert = SosCertificate {
            squares: Vec::new(),
            lower_bound: bad_lb,
        };
        assert_eq!(cert.certified_bound_global(&p_ok), None);
        assert_eq!(cert.certified_bound_on(&p_ok, 1.0), None);
    }

    // Non-finite polynomial and square coefficients must refuse without panic.
    for bad_c in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let p_bad = Poly::new(vec![1.0, bad_c]);
        let cert_empty = SosCertificate {
            squares: Vec::new(),
            lower_bound: 0.0,
        };
        assert_eq!(cert_empty.certified_bound_global(&p_bad), None);
        assert_eq!(cert_empty.certified_bound_on(&p_bad, 1.0), None);

        let cert_bad_sq = SosCertificate {
            squares: vec![Poly::new(vec![bad_c])],
            lower_bound: 0.0,
        };
        assert_eq!(cert_bad_sq.certified_bound_global(&p_ok), None);
        assert_eq!(cert_bad_sq.certified_bound_on(&p_ok, 1.0), None);
    }

    // Exact residual EFT overflow (p0 - lb, two_prod, expansion_diff) refuses cleanly.
    let cert_diff_ovf = SosCertificate {
        squares: Vec::new(),
        lower_bound: -f64::MAX,
    };
    assert_eq!(
        cert_diff_ovf.certified_bound_global(&Poly::constant(f64::MAX)),
        None
    );
    assert_eq!(
        cert_diff_ovf.certified_bound_on(&Poly::constant(f64::MAX), 1.0),
        None
    );

    let cert_prod_ovf = SosCertificate {
        squares: vec![Poly::constant(1e200)],
        lower_bound: 0.0,
    };
    assert_eq!(cert_prod_ovf.certified_bound_global(&p_ok), None);
    assert_eq!(cert_prod_ovf.certified_bound_on(&p_ok, 1.0), None);

    let cert_sum_ovf = SosCertificate {
        squares: vec![Poly::constant(1e154)],
        lower_bound: 0.0,
    };
    assert_eq!(
        cert_sum_ovf.certified_bound_global(&Poly::constant(-f64::MAX)),
        None
    );
    assert_eq!(
        cert_sum_ovf.certified_bound_on(&Poly::constant(-f64::MAX), 1.0),
        None
    );

    // Subnormal two_prod tail loss (|qi * qj| ~ 2^-1000 < 2^-968) refuses cleanly.
    let qi = 2.0_f64.powi(-500) * (1.0 + 2.0_f64.powi(-40));
    let qj = -2.0_f64.powi(-500) * (1.0 - 2.0_f64.powi(-40));
    let cert_subnormal = SosCertificate {
        squares: vec![Poly::new(vec![qi, qj])],
        lower_bound: 0.0,
    };
    let p_subnormal = Poly::new(vec![qi * qi, 2.0 * (qi * qj), qj * qj]);
    assert_eq!(cert_subnormal.certified_bound_global(&p_subnormal), None);
    assert_eq!(cert_subnormal.certified_bound_on(&p_subnormal, 1.0), None);

    // Overflowing degree-radius combinations refuse cleanly.
    let mut high_deg = vec![0.0; 401];
    high_deg[0] = 1.0;
    high_deg[400] = 1.0;
    let p_high = Poly::new(high_deg);
    let cert_zero = SosCertificate {
        squares: Vec::new(),
        lower_bound: 0.0,
    };
    assert_eq!(cert_zero.certified_bound_on(&p_high, 10.0), None);

    let mut tiny_high_deg = vec![0.0; 401];
    tiny_high_deg[0] = 1.0;
    tiny_high_deg[400] = 1e-100;
    assert_eq!(
        cert_zero.certified_bound_on(&Poly::new(tiny_high_deg), 1e10),
        None
    );

    let p_big_quad = Poly::new(vec![0.0, 0.0, 1e200]);
    assert_eq!(cert_zero.certified_bound_on(&p_big_quad, 1e100), None);

    let cert_neg_max = SosCertificate {
        squares: Vec::new(),
        lower_bound: -f64::MAX,
    };
    assert_eq!(
        cert_neg_max.certified_bound_on(&Poly::new(vec![-f64::MAX, 1.0]), 1.0),
        None
    );

    // Exact cancellation at f64::MAX retains a valid finite exact certificate.
    let cert_exact_max = SosCertificate {
        squares: Vec::new(),
        lower_bound: f64::MAX,
    };
    assert_eq!(
        cert_exact_max.certified_bound_global(&Poly::constant(f64::MAX)),
        Some(f64::MAX)
    );
    assert_eq!(
        cert_exact_max.certified_bound_on(&Poly::constant(f64::MAX), 1.0),
        Some(f64::MAX)
    );
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_unit(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn rand_signed(state: &mut u64) -> f64 {
    2.0 * rand_unit(state) - 1.0
}

fn eval_poly_exact(p: &Poly, x: f64) -> Vec<f64> {
    use fs_ivl::expansion::{fast_expansion_sum_zeroelim, scale_expansion_zeroelim};
    let mut acc: Vec<f64> = Vec::new();
    for &c in p.coeffs().iter().rev() {
        if !acc.is_empty() {
            acc = if x == 0.0 {
                Vec::new()
            } else {
                scale_expansion_zeroelim(&acc, x)
            };
        }
        if c != 0.0 {
            acc = fast_expansion_sum_zeroelim(&acc, &[c]);
        }
    }
    acc
}

#[test]
fn randomized_spot_check_certified_bound_on_500_polynomials() {
    use fs_ivl::expansion::{expansion_diff, expansion_sign};
    // G0 "Certifying the Certifiers": 500 random polynomials across scales
    // radius in [1e-4, 1e8], verifying every returned Some(lb) satisfies
    // lb <= p(x) in exact expansion arithmetic at 100 sampled & extreme points.
    let mut rng = 0x5050_C3B7_2026_1206_u64;
    let mut certified_cases = 0_usize;

    for case_idx in 0..500_usize {
        // Log-uniform radius in [1e-4, 1e8].
        let log10_r = -4.0 + 12.0 * rand_unit(&mut rng);
        let radius = 10.0_f64.powf(log10_r);
        let deg = (splitmix64(&mut rng) % 7) as usize; // degree 0..=6

        let mut coeffs = Vec::with_capacity(deg + 1);
        for _ in 0..=deg {
            let mode = splitmix64(&mut rng) % 5;
            let c = match mode {
                0 => 0.0,
                1 => {
                    // Adversarial tiny nonzero terms below the old 1e-15 cutoff.
                    let exp = -60 + (splitmix64(&mut rng) % 16) as i32; // 2^-60..2^-45
                    let sign = if splitmix64(&mut rng) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    sign * 2.0_f64.powi(exp)
                }
                _ => {
                    let scale = 10.0_f64.powf(-6.0 + 10.0 * rand_unit(&mut rng)); // 1e-6..1e4
                    rand_signed(&mut rng) * scale
                }
            };
            coeffs.push(c);
        }
        let p = Poly::new(coeffs);

        // Mix honest quadratic, near-honest perturbed, overstated, empty, and multi-square certs.
        let cert = match case_idx % 4 {
            0 if p.degree() == 2 && p.coeffs()[2] > 0.0 => {
                certify_quadratic(p.coeffs()[2], p.coeffs()[1], p.coeffs()[0]).unwrap_or(
                    SosCertificate {
                        squares: Vec::new(),
                        lower_bound: p.coeffs()[0],
                    },
                )
            }
            1 => {
                // Deliberately overstated lower bound with no squares (forces envelope absorption).
                let c0 = p.coeffs().first().copied().unwrap_or(0.0);
                SosCertificate {
                    squares: Vec::new(),
                    lower_bound: c0 + rand_unit(&mut rng) * 10.0,
                }
            }
            2 => {
                // Perturbed square sum close to a positive polynomial.
                let n_sq = 1 + (splitmix64(&mut rng) % 3) as usize;
                let sq_deg = (deg / 2).min(3);
                let squares = (0..n_sq)
                    .map(|_| {
                        let qc = (0..=sq_deg)
                            .map(|_| {
                                let scale = 10.0_f64.powf(-4.0 + 6.0 * rand_unit(&mut rng));
                                rand_signed(&mut rng) * scale
                            })
                            .collect();
                        Poly::new(qc)
                    })
                    .collect();
                let c0 = p.coeffs().first().copied().unwrap_or(0.0);
                SosCertificate {
                    squares,
                    lower_bound: c0 + rand_signed(&mut rng) * 1e-3,
                }
            }
            _ => {
                // Tiny-residual perturbation around exact SOS squares to stress outward rounding.
                let q = Poly::new(vec![
                    rand_signed(&mut rng) * 10.0,
                    rand_signed(&mut rng) * 2.0,
                ]);
                let shift = rand_signed(&mut rng) * 100.0;
                let base = square(&q).add(&Poly::constant(shift));
                let mut perturb = base.coeffs().to_vec();
                let tiny_exp = -60 + (splitmix64(&mut rng) % 15) as i32;
                perturb.push(-2.0_f64.powi(tiny_exp));
                let p_adv = Poly::new(perturb);
                let cert_adv = SosCertificate {
                    squares: vec![q],
                    lower_bound: shift,
                };
                if let Some(lb) = cert_adv.certified_bound_on(&p_adv, radius) {
                    assert!(lb.is_finite(), "case {case_idx}: non-finite lb {lb}");
                    certified_cases += 1;
                    let lb_exp: &[f64] = if lb == 0.0 { &[] } else { &[lb] };
                    for s in 0..100_usize {
                        let x = match s {
                            0 => -radius,
                            1 => radius,
                            2 => 0.0,
                            3 => -radius.next_down(),
                            4 => radius.next_down(),
                            _ => rand_signed(&mut rng) * radius,
                        };
                        let exact_px = eval_poly_exact(&p_adv, x);
                        let diff = expansion_diff(&exact_px, lb_exp);
                        assert!(
                            expansion_sign(&diff) >= 0,
                            "case {case_idx} (adv, radius={radius:.3e}): lb={lb:.17e} > exact p({x:.17e})"
                        );
                    }
                }
                continue;
            }
        };

        if let Some(lb) = cert.certified_bound_on(&p, radius) {
            assert!(lb.is_finite(), "case {case_idx}: non-finite lb {lb}");
            certified_cases += 1;
            let lb_exp: &[f64] = if lb == 0.0 { &[] } else { &[lb] };
            for s in 0..100_usize {
                let x = match s {
                    0 => -radius,
                    1 => radius,
                    2 => 0.0,
                    3 => -radius.next_down(),
                    4 => radius.next_down(),
                    _ => rand_signed(&mut rng) * radius,
                };
                let exact_px = eval_poly_exact(&p, x);
                let diff = expansion_diff(&exact_px, lb_exp);
                assert!(
                    expansion_sign(&diff) >= 0,
                    "case {case_idx} (deg={}, radius={radius:.3e}): lb={lb:.17e} > exact p({x:.17e})",
                    p.degree()
                );
            }
        }
    }

    assert!(
        certified_cases >= 490,
        "expected almost all bounded-scale cases to certify finitely, got {certified_cases}/500"
    );
}
