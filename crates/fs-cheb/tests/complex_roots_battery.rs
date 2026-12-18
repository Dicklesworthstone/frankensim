//! Gauntlet G0–G5 verification battery for `frankensim-sj31i.47`:
//! certified real/complex root isolation, 2-D complex Krawczyk contraction,
//! open-half-plane Argument-Principle algebraic multiplicity, explicit real vs
//! complex completeness, independent certifier-of-certifier checking, budgets,
//! cancellation, and bitwise determinism.

use fs_cheb::Cheb1;
use fs_cheb::colleague::RootPolynomialClass;
use fs_cheb::complex_roots::{
    ComplexRootConfig, ComplexRootError, MultiplicityAuthority, RootCompleteness, RootDomain,
    certified_complex_roots, verify_complex_root_report,
};
use fs_exec::CancelGate;
use fs_ivl::Interval;

/// G0: Exact polynomial classification (identically zero -> WholeDomainRoots,
/// nonzero constant -> NoRoots, trailing-zero degree drops) and invalid inputs.
#[test]
fn g0_polynomial_classification_and_refusals() {
    let gate = CancelGate::new();
    let cfg = ComplexRootConfig::default();
    let box_domain = RootDomain::ComplexRegion {
        re: Interval::new(-1.5, 1.5),
        im: Interval::new(-1.5, 1.5),
    };

    // Identically zero polynomial (with multiple trailing zeros).
    let zero_poly = Cheb1::from_coeffs(-1.0, 1.0, vec![0.0, 0.0, 0.0]);
    let rep_zero = certified_complex_roots(&zero_poly, box_domain, cfg, &gate).expect("zero poly");
    assert_eq!(rep_zero.polynomial_class, RootPolynomialClass::IdenticallyZero);
    assert_eq!(rep_zero.completeness, RootCompleteness::WholeDomainRoots);
    assert_eq!(rep_zero.certified_total_multiplicity(), None);
    assert!(verify_complex_root_report(&zero_poly, &rep_zero, &gate).expect("verify zero"));

    // Nonzero constant polynomial (with trailing zero).
    let const_poly = Cheb1::from_coeffs(-1.0, 1.0, vec![3.25, 0.0, 0.0]);
    let rep_const = certified_complex_roots(&const_poly, box_domain, cfg, &gate).expect("const poly");
    assert_eq!(rep_const.polynomial_class, RootPolynomialClass::NonzeroConstant);
    assert_eq!(rep_const.completeness, RootCompleteness::NoRoots);
    assert_eq!(rep_const.certified_total_multiplicity(), Some(0));
    assert!(verify_complex_root_report(&const_poly, &rep_const, &gate).expect("verify const"));

    // Non-positive min_ref_width refused.
    let mut bad_cfg = cfg;
    bad_cfg.min_ref_width = 0.0;
    assert!(matches!(
        certified_complex_roots(&const_poly, box_domain, bad_cfg, &gate),
        Err(ComplexRootError::InvalidInput(_))
    ));
}

/// G1: Complex-conjugate roots (`z^2 + 0.25 = 0` => `z = ±0.5i`) and mixed
/// real + complex-conjugate roots (`(z - 0.5)(z^2 + 0.25) = 0`) certified with
/// `ExactSimpleKrawczyk`, proving `CompleteReal` vs `CompleteComplex` distinction!
#[test]
fn g1_real_vs_complex_completeness_and_conjugate_pairing() {
    let gate = CancelGate::new();
    let cfg = ComplexRootConfig::default();

    // p(t) = t^2 + 0.25 = 0.5*(T_2(t) + T_0(t)) + 0.25*T_0(t) = 0.75*T_0 + 0*T_1 + 0.5*T_2
    // Roots: z = ±0.5i (NO real roots, TWO complex-conjugate roots).
    let p_imag = Cheb1::from_coeffs(-1.0, 1.0, vec![0.75, 0.0, 0.5]);

    // Real-only search must certify NoRoots on [-1, 1] (says nothing about non-real roots).
    let rep_real = certified_complex_roots(
        &p_imag,
        RootDomain::RealInterval {
            bounds: Interval::new(-1.0, 1.0),
            include_endpoints: true,
        },
        cfg,
        &gate,
    )
    .expect("real search");
    assert_eq!(rep_real.completeness, RootCompleteness::NoRoots);
    assert_eq!(rep_real.certified_total_multiplicity(), Some(0));
    assert!(verify_complex_root_report(&p_imag, &rep_real, &gate).expect("verify real"));

    // Complex-region search must isolate BOTH ±0.5i with ExactSimpleKrawczyk & CompleteComplex(2).
    let rep_cplx = certified_complex_roots(
        &p_imag,
        RootDomain::ComplexRegion {
            re: Interval::new(-1.0, 1.0),
            im: Interval::new(-1.0, 1.0),
        },
        cfg,
        &gate,
    )
    .expect("complex search");
    assert_eq!(
        rep_cplx.completeness,
        RootCompleteness::CompleteComplex {
            total_multiplicity: 2
        }
    );
    assert_eq!(rep_cplx.clusters.len(), 2);
    assert!(rep_cplx.conjugate_pairing_consistent);
    for c in &rep_cplx.clusters {
        assert_eq!(c.multiplicity, MultiplicityAuthority::ExactSimpleKrawczyk);
        assert!(c.physical_box.re.lo() <= 0.0 && c.physical_box.re.hi() >= 0.0);
        let im_mid = 0.5 * (c.physical_box.im.lo() + c.physical_box.im.hi());
        assert!((im_mid.abs() - 0.5).abs() < 1.0e-10);
    }
    assert!(verify_complex_root_report(&p_imag, &rep_cplx, &gate).expect("verify cplx"));
}

/// G2: Repeated roots `(t - 0.25)^2` (multiplicity 2), `(t + 0.3)^3` (multiplicity 3),
/// and a tight Wilkinson-style cluster `(t - 0.1)(t - 0.1005)` certified by the
/// open-half-plane Argument Principle with exact total algebraic multiplicity!
#[test]
fn g2_repeated_roots_and_tight_clusters_certified_by_winding_multiplicity() {
    let gate = CancelGate::new();
    let cfg = ComplexRootConfig {
        min_ref_width: 1.0e-3,
        max_boxes: 4_096,
        max_winding_segments: 4_096,
    };
    let domain = RootDomain::ComplexRegion {
        re: Interval::new(-1.0, 1.0),
        im: Interval::new(-0.8, 0.8),
    };

    // 1. Double root: (t - 0.25)^2 = t^2 - 0.5 t + 0.0625
    //    = (0.5 + 0.0625) T_0 - 0.5 T_1 + 0.5 T_2 = 0.5625 T_0 - 0.5 T_1 + 0.5 T_2.
    let p_double = Cheb1::from_coeffs(-1.0, 1.0, vec![0.5625, -0.5, 0.5]);
    let rep_double = certified_complex_roots(&p_double, domain, cfg, &gate).expect("double root");
    assert_eq!(
        rep_double.completeness,
        RootCompleteness::CompleteComplex {
            total_multiplicity: 2
        }
    );
    assert_eq!(rep_double.clusters.len(), 1);
    assert_eq!(
        rep_double.clusters[0].multiplicity,
        MultiplicityAuthority::ExactClusterWinding {
            total_multiplicity: 2
        }
    );
    let b2 = rep_double.clusters[0].physical_box;
    assert!(b2.re.lo() <= 0.25 && 0.25 <= b2.re.hi());
    assert!(b2.im.lo() <= 0.0 && 0.0 <= b2.im.hi());
    assert!(verify_complex_root_report(&p_double, &rep_double, &gate).expect("verify double"));

    // 2. Triple root: (t + 0.25)^3 = t^3 + 0.75 t^2 + 0.1875 t + 0.015625
    //    t^3 = 0.25 T_3 + 0.75 T_1
    //    0.75 t^2 = 0.375 T_2 + 0.375 T_0
    //    Total: c0 = 0.390625, c1 = 0.9375, c2 = 0.375, c3 = 0.25.
    let p_triple = Cheb1::from_coeffs(-1.0, 1.0, vec![0.390_625, 0.9375, 0.375, 0.25]);
    let rep_triple = certified_complex_roots(&p_triple, domain, cfg, &gate).expect("triple root");
    assert_eq!(
        rep_triple.completeness,
        RootCompleteness::CompleteComplex {
            total_multiplicity: 3
        }
    );
    assert_eq!(rep_triple.clusters.len(), 1);
    assert_eq!(
        rep_triple.clusters[0].multiplicity,
        MultiplicityAuthority::ExactClusterWinding {
            total_multiplicity: 3
        }
    );
    let b3 = rep_triple.clusters[0].physical_box;
    assert!(b3.re.lo() <= -0.25 && -0.25 <= b3.re.hi());
    assert!(verify_complex_root_report(&p_triple, &rep_triple, &gate).expect("verify triple"));

    // 3. Tight pair (t - 0.1)(t - 0.1004) with `min_ref_width = 5e-3` (coarser
    //    than the 4e-4 separation): forms one set-valued cluster with exact
    //    total algebraic multiplicity 2 (never guessing distinct count!).
    let r1 = 0.1_f64;
    let r2 = 0.1004_f64;
    // t^2 - (r1+r2)t + r1*r2 = (0.5 + r1*r2) T_0 - (r1+r2) T_1 + 0.5 T_2
    let p_cluster = Cheb1::from_coeffs(-1.0, 1.0, vec![0.5 + r1 * r2, -(r1 + r2), 0.5]);
    let cfg_coarse = ComplexRootConfig {
        min_ref_width: 5.0e-3,
        max_boxes: 2_048,
        max_winding_segments: 4_096,
    };
    let rep_cluster =
        certified_complex_roots(&p_cluster, domain, cfg_coarse, &gate).expect("tight cluster");
    assert_eq!(
        rep_cluster.completeness,
        RootCompleteness::CompleteComplex {
            total_multiplicity: 2
        }
    );
    assert!(verify_complex_root_report(&p_cluster, &rep_cluster, &gate).expect("verify cluster"));
}

/// G3: Physical affine domain scaling (`[10.0, 30.0]`) preserves exact root
/// enclosures, multiplicities, and verifier acceptance.
#[test]
fn g3_affine_domain_scaling_invariance() {
    let gate = CancelGate::new();
    let cfg = ComplexRootConfig::default();

    // T_3(t) = 4t^3 - 3t on [10.0, 30.0] has roots at t = {-sqrt(3)/2, 0, +sqrt(3)/2}
    // => physical x = 20.0 + 10.0 * t = {11.33974596..., 20.0, 28.66025403...}.
    let p_scaled = Cheb1::from_coeffs(10.0, 30.0, vec![0.0, 0.0, 0.0, 1.0]);
    let domain = RootDomain::ComplexRegion {
        re: Interval::new(10.0, 30.0),
        im: Interval::new(-5.0, 5.0),
    };
    let rep = certified_complex_roots(&p_scaled, domain, cfg, &gate).expect("scaled T3");
    assert_eq!(
        rep.completeness,
        RootCompleteness::CompleteComplex {
            total_multiplicity: 3
        }
    );
    assert_eq!(rep.clusters.len(), 3);
    let expected = [20.0 - 5.0 * 3.0_f64.sqrt(), 20.0, 20.0 + 5.0 * 3.0_f64.sqrt()];
    for (cluster, &x_true) in rep.clusters.iter().zip(&expected) {
        assert_eq!(cluster.multiplicity, MultiplicityAuthority::ExactSimpleKrawczyk);
        assert!(
            cluster.physical_box.re.lo() <= x_true && x_true <= cluster.physical_box.re.hi(),
            "exact root {x_true} outside {:?}",
            cluster.physical_box
        );
    }
    assert!(verify_complex_root_report(&p_scaled, &rep, &gate).expect("verify scaled"));
}

/// G4 + G5: Budget exhaustion returns honest `Partial` (never laundered into
/// `Complete`), forged `Complete` fails `verify_complex_root_report`,
/// cancellation returns `Cancelled`, and repeated runs are bit-identical.
#[test]
fn g4_g5_budget_exhaustion_forgery_refusal_cancellation_and_determinism() {
    let p = Cheb1::from_coeffs(-1.0, 1.0, vec![0.5625, -0.5, 0.5]);
    let domain = RootDomain::ComplexRegion {
        re: Interval::new(-1.0, 1.0),
        im: Interval::new(-1.0, 1.0),
    };

    // 1. Pre-cancelled gate returns Cancelled.
    let cancelled = CancelGate::new();
    cancelled.request();
    assert!(matches!(
        certified_complex_roots(&p, domain, ComplexRootConfig::default(), &cancelled),
        Err(ComplexRootError::Cancelled)
    ));

    // 2. Tiny box budget exhausts honestly as Partial (never Complete!).
    let gate = CancelGate::new();
    let tiny_cfg = ComplexRootConfig {
        min_ref_width: 1.0e-6,
        max_boxes: 4,
        max_winding_segments: 256,
    };
    let partial = certified_complex_roots(&p, domain, tiny_cfg, &gate).expect("partial report");
    assert!(partial.budget_exhausted);
    assert!(matches!(partial.completeness, RootCompleteness::Partial { .. }));
    assert_eq!(partial.certified_total_multiplicity(), None);
    assert!(verify_complex_root_report(&p, &partial, &gate).expect("verify honest partial"));

    // 3. Forging CompleteComplex on a budget-exhausted report is caught by verifier!
    let mut forged = partial.clone();
    forged.completeness = RootCompleteness::CompleteComplex {
        total_multiplicity: 2,
    };
    assert!(
        !verify_complex_root_report(&p, &forged, &gate).expect("verifier catches forgery"),
        "verifier must reject forged CompleteComplex on budget-exhausted report"
    );

    // 4. Bitwise determinism across repeated invocations.
    let r1 = certified_complex_roots(&p, domain, ComplexRootConfig::default(), &gate).expect("r1");
    let r2 = certified_complex_roots(&p, domain, ComplexRootConfig::default(), &gate).expect("r2");
    assert_eq!(r1, r2);
}
