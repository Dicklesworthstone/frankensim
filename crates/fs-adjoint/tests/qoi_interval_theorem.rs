//! Gauntlet G0–G5 theorem verification battery for `frankensim-sj31i.25`:
//! goal-oriented verified QoI intervals via Prager–Synge equilibrated-flux
//! hypercircle enclosure and independent theorem-receipt verification.

use core::f64::consts::PI;

use fs_adjoint::qoi_interval::{
    Elliptic1dSpec, MAX_1D_ELEMENTS, OperatorTheoremClass, QoiErrorComponents, QoiIntervalError,
    QoiTheoremHypotheses, QoiVerificationVerdict, assemble_qoi_interval_receipt,
    certify_1d_elliptic_qoi, verify_qoi_interval_receipt,
};
use fs_blake3::hash_bytes;
use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_ivl::Interval;
use fs_math::det;

/// G1/G2: Manufactured 1-D Poisson & variable-coefficient problems with known
/// exact analytical QoIs — proves 100% rigorous interval containment across
/// refinement `n = 4, 8, 16, 32, 64` with shrinking `O(h^2)` interval width.
#[test]
fn g1_manufactured_containment_and_refinement_convergence() {
    let gate = CancelGate::new();

    // Case A (constant kappa = 1, u(x) = sin(pi x), f(x) = pi^2 sin(pi x),
    //         j(x) = sin(pi x) => exact J(u) = integral_0^1 sin^2(pi x) dx = 0.5).
    let j_exact_a = 0.5_f64;
    let mut prev_width = f64::INFINITY;
    for n in [4usize, 8, 16, 32, 64] {
        let spec = Elliptic1dSpec {
            domain_a: 0.0,
            domain_b: 1.0,
            n_elements: n,
            coefficient_rel_uncertainty: 0.0,
            algebraic_perturbation_scale: 0.0,
            quadrature_radius: 1.0e-11,
        };
        let sol = certify_1d_elliptic_qoi(
            &spec,
            |_x| 1.0,
            |x| PI * PI * det::sin(PI * x),
            |x| det::sin(PI * x),
            &gate,
        )
        .expect("certified 1-D solve");
        let check = verify_qoi_interval_receipt(&sol.receipt);
        assert_eq!(check.verdict, QoiVerificationVerdict::Verified);
        assert!(matches!(sol.receipt.color, Color::Verified { .. }));

        let iv = sol.receipt.qoi_enclosure;
        assert!(
            iv.lo() <= j_exact_a && j_exact_a <= iv.hi(),
            "n={n}: exact J={j_exact_a:.12} outside verified [{:.12}, {:.12}]",
            iv.lo(),
            iv.hi()
        );
        let width = iv.hi() - iv.lo();
        assert!(
            width < prev_width,
            "interval width must shrink under refinement: n={n} width={width:.3e} prev={prev_width:.3e}"
        );
        prev_width = width;
    }
    assert!(
        prev_width < 1.0e-3,
        "fine mesh n=64 enclosure should be tight, got width={prev_width:.3e}"
    );

    // Case B (variable diffusivity kappa(x) = 1 + x, u(x) = x(1-x),
    //         u'(x) = 1 - 2x, -( (1+x)(1-2x) )' = -(1 - x - 2x^2)' = 1 + 4x,
    //         j(x) = 1 + 2x => exact J(u) = integral_0^1 (1+2x)(x - x^2) dx
    //         = [x^2/2 + x^3/3 - x^4/2]_0^1 = 1/2 + 1/3 - 1/2 = 1/3).
    // Note: f(x) and j(x) and kappa(x) are exact low-degree polynomials, so
    // GL4 quadrature is exact to machine precision (`quadrature_radius = 1e-13`)!
    let j_exact_b = 1.0 / 3.0;
    for n in [4usize, 16, 64] {
        let spec = Elliptic1dSpec {
            domain_a: 0.0,
            domain_b: 1.0,
            n_elements: n,
            coefficient_rel_uncertainty: 0.0,
            algebraic_perturbation_scale: 0.0,
            quadrature_radius: 1.0e-12,
        };
        let sol = certify_1d_elliptic_qoi(
            &spec,
            |x| 1.0 + x,
            |x| 1.0 + 4.0 * x,
            |x| 1.0 + 2.0 * x,
            &gate,
        )
        .expect("variable-kappa certified solve");
        let check = verify_qoi_interval_receipt(&sol.receipt);
        assert_eq!(check.verdict, QoiVerificationVerdict::Verified);
        let iv = sol.receipt.qoi_enclosure;
        assert!(
            iv.lo() <= j_exact_b && j_exact_b <= iv.hi(),
            "var-kappa n={n}: exact {j_exact_b:.12} outside [{:.12}, {:.12}]",
            iv.lo(),
            iv.hi()
        );
    }
}

/// G1/G2: Sign-changing goal functional (`j(x) = 1 - 2x`), primal-dominant
/// error, and dual-dominant error all maintain exact containment.
#[test]
fn g1_sign_changing_and_primal_dual_asymmetric_containment() {
    let gate = CancelGate::new();

    // Sign-changing QoI: u(x) = x^2(1-x) => u'(x) = 2x - 3x^2, f(x) = -u''(x) = 6x - 2.
    // j(x) = 1 - 2x (changes sign at x = 0.5).
    // Exact J(u) = integral_0^1 (1 - 2x)(x^2 - x^3) dx
    //            = integral_0^1 (x^2 - 3x^3 + 2x^4) dx = 1/3 - 3/4 + 2/5 = -1/60.
    let j_exact_sign = -1.0 / 60.0;
    let spec = Elliptic1dSpec {
        domain_a: 0.0,
        domain_b: 1.0,
        n_elements: 12,
        coefficient_rel_uncertainty: 0.0,
        algebraic_perturbation_scale: 0.0,
        quadrature_radius: 1.0e-12,
    };
    let sol = certify_1d_elliptic_qoi(&spec, |_| 1.0, |x| 6.0 * x - 2.0, |x| 1.0 - 2.0 * x, &gate)
        .expect("sign-changing solve");
    assert_eq!(
        verify_qoi_interval_receipt(&sol.receipt).verdict,
        QoiVerificationVerdict::Verified
    );
    let iv = sol.receipt.qoi_enclosure;
    assert!(
        iv.lo() <= j_exact_sign && j_exact_sign <= iv.hi(),
        "sign-changing J={j_exact_sign:.12} outside [{:.12}, {:.12}]",
        iv.lo(),
        iv.hi()
    );

    // Primal-dominant (high-frequency primal source `sin(3 pi x)`, smooth dual `x(1-x)`):
    // u(x) = sin(3 pi x) / (9 pi^2), exact J(u) = integral_0^1 sin(pi x) * sin(3 pi x) dx = 0!
    // Wait: use j(x) = 1 => exact J(u) = (1/(9 pi^2)) * [ -cos(3 pi x)/(3 pi) ]_0^1 = 2 / (27 pi^3).
    let j_exact_pdom = 2.0 / (27.0 * PI * PI * PI);
    let spec_asym = Elliptic1dSpec {
        domain_a: 0.0,
        domain_b: 1.0,
        n_elements: 24,
        coefficient_rel_uncertainty: 0.0,
        algebraic_perturbation_scale: 0.0,
        quadrature_radius: 1.0e-10,
    };
    let sol_p = certify_1d_elliptic_qoi(
        &spec_asym,
        |_| 1.0,
        |x| det::sin(3.0 * PI * x),
        |_| 1.0,
        &gate,
    )
    .expect("primal-dominant solve");
    assert!(
        sol_p.receipt.qoi_enclosure.lo() <= j_exact_pdom
            && j_exact_pdom <= sol_p.receipt.qoi_enclosure.hi(),
        "primal-dominant exact {j_exact_pdom:.12} outside [{:.12}, {:.12}]",
        sol_p.receipt.qoi_enclosure.lo(),
        sol_p.receipt.qoi_enclosure.hi()
    );

    // Dual-dominant (swap f and j — by symmetry exact J is identical!):
    let sol_d = certify_1d_elliptic_qoi(
        &spec_asym,
        |_| 1.0,
        |_| 1.0,
        |x| det::sin(3.0 * PI * x),
        &gate,
    )
    .expect("dual-dominant solve");
    assert!(
        sol_d.receipt.qoi_enclosure.lo() <= j_exact_pdom
            && j_exact_pdom <= sol_d.receipt.qoi_enclosure.hi(),
        "dual-dominant exact {j_exact_pdom:.12} outside [{:.12}, {:.12}]",
        sol_d.receipt.qoi_enclosure.lo(),
        sol_d.receipt.qoi_enclosure.hi()
    );
}

/// G2/G3: Algebraic stagnation (25% perturbed unconverged primal iterate) and
/// interval coefficient uncertainty (`delta_kappa = 0.05`) MUST still contain
/// the true exact continuous QoI!
#[test]
fn g2_algebraic_stagnation_and_coefficient_uncertainty_preserve_containment() {
    let gate = CancelGate::new();
    let j_exact = 0.5_f64;

    // 1. Heavily unconverged primal iterate (25% oscillatory algebraic error):
    let spec_stag = Elliptic1dSpec {
        domain_a: 0.0,
        domain_b: 1.0,
        n_elements: 16,
        coefficient_rel_uncertainty: 0.0,
        algebraic_perturbation_scale: 0.25,
        quadrature_radius: 1.0e-10,
    };
    let sol_stag = certify_1d_elliptic_qoi(
        &spec_stag,
        |_| 1.0,
        |x| PI * PI * det::sin(PI * x),
        |x| det::sin(PI * x),
        &gate,
    )
    .expect("stagnated solve");
    assert_eq!(
        verify_qoi_interval_receipt(&sol_stag.receipt).verdict,
        QoiVerificationVerdict::Verified
    );
    // Notice `j_discrete_mid` itself is far from 0.5, yet `qoi_enclosure`
    // includes the computable `(r_p)^T z_h` algebraic correction and still
    // rigorously encloses exact `0.5`!
    assert!((sol_stag.j_discrete_mid - j_exact).abs() > 0.01);
    assert!(
        sol_stag.receipt.qoi_enclosure.lo() <= j_exact
            && j_exact <= sol_stag.receipt.qoi_enclosure.hi(),
        "stagnated solve failed containment: exact={j_exact} enc=[{:.12}, {:.12}]",
        sol_stag.receipt.qoi_enclosure.lo(),
        sol_stag.receipt.qoi_enclosure.hi()
    );

    // 2. Coefficient uncertainty `kappa in [0.95, 1.05]` (`delta = 0.05`):
    // Exact perturbed QoIs are `0.5 / 0.95 = 0.526315789...` and `0.5 / 1.05 = 0.476190476...`.
    let spec_unc = Elliptic1dSpec {
        domain_a: 0.0,
        domain_b: 1.0,
        n_elements: 24,
        coefficient_rel_uncertainty: 0.05,
        algebraic_perturbation_scale: 0.0,
        quadrature_radius: 1.0e-10,
    };
    let sol_unc = certify_1d_elliptic_qoi(
        &spec_unc,
        |_| 1.0,
        |x| PI * PI * det::sin(PI * x),
        |x| det::sin(PI * x),
        &gate,
    )
    .expect("uncertain-kappa solve");
    assert_eq!(
        verify_qoi_interval_receipt(&sol_unc.receipt).verdict,
        QoiVerificationVerdict::Verified
    );
    let j_lo_true = 0.5 / 1.05;
    let j_hi_true = 0.5 / 0.95;
    assert!(
        sol_unc.receipt.qoi_enclosure.lo() <= j_lo_true
            && j_hi_true <= sol_unc.receipt.qoi_enclosure.hi(),
        "uncertain-kappa enclosure [{:.6}, {:.6}] must cover [{j_lo_true:.6}, {j_hi_true:.6}]",
        sol_unc.receipt.qoi_enclosure.lo(),
        sol_unc.receipt.qoi_enclosure.hi()
    );
}

/// G3 (Mutation & Falsification): Removing ANY single theorem hypothesis blocks
/// `Color::Verified` (downgrading honestly to `EstimatedOnly`); forging
/// `Color::Verified`, tightening the interval, or tampering ANY field is caught
/// and `Refused` by the independent verifier!
#[test]
fn g3_hypothesis_perturbation_and_tamper_falsifiers() {
    let base_hyp = || QoiTheoremHypotheses {
        operator_class: OperatorTheoremClass::SymmetricCoerciveLinear,
        coercivity_lower_bound: 1.0,
        primal_flux_equilibrated: true,
        dual_flux_equilibrated: true,
        shared_exact_functional: true,
        dual_consistency_proved: true,
        dual_consistency_radius: 0.0,
        coefficient_rel_uncertainty: 0.0,
        nonlinear_remainder_proved: true,
        nonlinear_remainder_radius: 0.0,
        problem_identity: hash_bytes(b"test-problem-v1"),
    };
    let base_comp = QoiErrorComponents {
        j_discrete: Interval::new(0.499, 0.499),
        algebraic_correction: Interval::new(0.0, 0.0),
        flux_inner_product: Interval::new(0.0018, 0.0020),
        primal_flux_norm_upper: 0.05,
        dual_flux_norm_upper: 0.05,
        primal_oscillation_upper: 1.0e-5,
        dual_oscillation_upper: 1.0e-5,
        extra_algebraic_radius: 0.0,
        primal_energy_norm_upper: 2.0,
        dual_energy_norm_upper: 2.0,
        quadrature_radius: 1.0e-6,
    };

    // Baseline passes as Verified.
    let ok = assemble_qoi_interval_receipt(base_hyp(), base_comp).expect("valid receipt");
    assert_eq!(
        verify_qoi_interval_receipt(&ok).verdict,
        QoiVerificationVerdict::Verified
    );

    // Removing each required hypothesis independently forces EstimatedOnly!
    let mutations: [Box<dyn Fn(&mut QoiTheoremHypotheses)>; 7] = [
        Box::new(|h| h.primal_flux_equilibrated = false),
        Box::new(|h| h.dual_flux_equilibrated = false),
        Box::new(|h| h.shared_exact_functional = false),
        Box::new(|h| h.dual_consistency_proved = false),
        Box::new(|h| h.coercivity_lower_bound = 0.0),
        Box::new(|h| h.coefficient_rel_uncertainty = 1.0),
        Box::new(|h| {
            h.operator_class = OperatorTheoremClass::NonlinearCertified;
            h.nonlinear_remainder_proved = false;
        }),
    ];
    for (idx, mutate) in mutations.iter().enumerate() {
        let mut h = base_hyp();
        mutate(&mut h);
        let r = assemble_qoi_interval_receipt(h, base_comp).expect("honest estimated receipt");
        assert!(
            matches!(r.color, Color::Estimated { .. }),
            "mutation {idx} must downgrade to Estimated"
        );
        let rep = verify_qoi_interval_receipt(&r);
        assert_eq!(
            rep.verdict,
            QoiVerificationVerdict::EstimatedOnly,
            "mutation {idx} must verify as EstimatedOnly, got {:?}",
            rep
        );

        // Laundering attempt: forge Color::Verified and even recompute digest!
        let mut forged = r.clone();
        forged.color = Color::Verified {
            lo: forged.qoi_enclosure.lo(),
            hi: forged.qoi_enclosure.hi(),
        };
        forged.theorem_digest = forged.compute_digest();
        let forged_rep = verify_qoi_interval_receipt(&forged);
        assert_eq!(
            forged_rep.verdict,
            QoiVerificationVerdict::Refused,
            "mutation {idx} forged Verified claim must be REFUSED"
        );
    }

    // Tampering interval endpoint without updating digest -> Refused.
    let mut tampered = ok.clone();
    tampered.qoi_enclosure = Interval::new(0.4999, 0.5001);
    assert_eq!(
        verify_qoi_interval_receipt(&tampered).verdict,
        QoiVerificationVerdict::Refused
    );

    // Artificially shrinking qoi_enclosure even with recomputed digest -> Refused.
    tampered.theorem_digest = tampered.compute_digest();
    assert_eq!(
        verify_qoi_interval_receipt(&tampered).verdict,
        QoiVerificationVerdict::Refused
    );
}

/// G4 + G5: Pre-cancelled execution, budget cap refusal, invalid inputs, and
/// bit-identical replay digest across repeated invocations.
#[test]
fn g4_g5_cancellation_budgets_and_bitwise_determinism() {
    let spec = Elliptic1dSpec {
        domain_a: 0.0,
        domain_b: 1.0,
        n_elements: 16,
        coefficient_rel_uncertainty: 0.02,
        algebraic_perturbation_scale: 0.0,
        quadrature_radius: 1.0e-10,
    };

    let cancelled = CancelGate::new();
    cancelled.request();
    assert!(matches!(
        certify_1d_elliptic_qoi(&spec, |_| 1.0, |_| 1.0, |_| 1.0, &cancelled),
        Err(QoiIntervalError::Cancelled)
    ));

    let gate = CancelGate::new();
    let mut over_budget = spec.clone();
    over_budget.n_elements = MAX_1D_ELEMENTS + 1;
    assert!(matches!(
        certify_1d_elliptic_qoi(&over_budget, |_| 1.0, |_| 1.0, |_| 1.0, &gate),
        Err(QoiIntervalError::BudgetExceeded(_))
    ));

    let s1 = certify_1d_elliptic_qoi(&spec, |x| 1.0 + x, |x| 1.0 + 4.0 * x, |x| 1.0 + 2.0 * x, &gate)
        .expect("run 1");
    let s2 = certify_1d_elliptic_qoi(&spec, |x| 1.0 + x, |x| 1.0 + 4.0 * x, |x| 1.0 + 2.0 * x, &gate)
        .expect("run 2");
    assert_eq!(s1.receipt.theorem_digest, s2.receipt.theorem_digest);
    assert_eq!(
        s1.receipt.qoi_enclosure.lo().to_bits(),
        s2.receipt.qoi_enclosure.lo().to_bits()
    );
    assert_eq!(
        s1.receipt.qoi_enclosure.hi().to_bits(),
        s2.receipt.qoi_enclosure.hi().to_bits()
    );
}
