//! Gauntlet G0–G5 verification battery for `frankensim-rc-root-q61wp.19`:
//! 3-D adaptive octree CutFEM topology optimization on raw SDFs with DWR
//! refinement, exact self-adjoint FD audit, equal-material feasible baseline,
//! Goodhart finer-rung cross-check, independent body-fitted CSR Q1 cross-solve,
//! certified Lipschitz sphere-traced turntable over the exact same SDF bytes,
//! solver-free verdict checking, negative falsifiers, cancellation, and
//! bit-exact replay.

#![cfg(feature = "marquee")]

use std::ops::ControlFlow;

use fs_marquee::study3d::{
    CertificateTermColor, Study3dConfig, Study3dVerdict, Verdict3dPolicy, run_study_3d,
    verify_study_3d_verdict,
};
use fs_topols::topopt3d::{DomainGeometry3d, TopOpt3dError};

fn never_cancel() -> ControlFlow<()> {
    ControlFlow::Continue(())
}

/// G0: Invalid inputs and budget violations refuse fail-closed before any
/// CutFEM allocation or solve.
#[test]
fn g0_refusals_fail_closed_before_solver() {
    let mut bad_vf = Study3dConfig::canonical_cantilever();
    bad_vf.topopt.target_volume_fraction = 1.05;
    assert!(matches!(
        run_study_3d(&bad_vf, &mut || ControlFlow::Continue(())),
        Err(TopOpt3dError::InvalidInput(_))
    ));

    let mut bad_levels = Study3dConfig::canonical_cantilever();
    bad_levels.topopt.base_level = 4;
    bad_levels.topopt.max_level = 3;
    assert!(matches!(
        run_study_3d(&bad_levels, &mut || ControlFlow::Continue(())),
        Err(TopOpt3dError::InvalidInput(_))
    ));

    let mut bad_load = Study3dConfig::canonical_cantilever();
    bad_load.topopt.body_force_density = [0.0, 0.0, 0.0];
    assert!(matches!(
        run_study_3d(&bad_load, &mut || ControlFlow::Continue(())),
        Err(TopOpt3dError::InvalidInput(_))
    ));

    let mut bad_hole = Study3dConfig::canonical_cantilever();
    bad_hole.topopt.geometry = DomainGeometry3d::BoxWithThroughHole {
        cx: 1.0,
        cy: 0.5,
        radius: -0.2,
    };
    assert!(matches!(
        run_study_3d(&bad_hole, &mut || ControlFlow::Continue(())),
        Err(TopOpt3dError::InvalidInput(_))
    ));
}

/// G1 + G2: Canonical 3-D cantilever topology optimization with DWR octree
/// refinement beats the equal-material/equal-load feasible baseline, passes
/// exact self-adjoint FD audit, passes Goodhart finer-rung and independent
/// body-fitted CSR Q1 cross-solve, renders non-empty sphere-traced turntable
/// views from the exact same SDF bytes, and earns `CertifiedL3` from the
/// independently reproducible solver-free verdict checker.
#[test]
fn g1_g2_canonical_3d_cantilever_certifies_l3_with_same_bytes_turntable() {
    let mut cfg = Study3dConfig::canonical_cantilever();
    cfg.topopt.iterations = 10;
    cfg.topopt.dwr_refine_at_iter = Some(5);
    cfg.render_width = 20;
    cfg.render_height = 14;

    let mut nc = never_cancel;
    let report = run_study_3d(&cfg, &mut nc).expect("3-D marquee study must succeed");

    // Equal-material / equal-load feasible baseline vs final compliance.
    assert!(
        report.baseline.volume_residual < 1.0e-4,
        "baseline must be feasible: {}",
        report.baseline.volume_residual
    );
    assert!(
        report.certificate.final_volume_residual < 1.0e-4,
        "final design must satisfy binding volume budget: {}",
        report.certificate.final_volume_residual
    );
    assert!(
        report.certificate.final_compliance < report.baseline.compliance,
        "optimized 3-D bracket must reduce compliance vs equal-material baseline: final={} base={}",
        report.certificate.final_compliance,
        report.baseline.compliance
    );
    assert!(
        report.certificate.baseline_improvement_frac > 0.15,
        "expected substantial compliance reduction (>15%), got {:.4}",
        report.certificate.baseline_improvement_frac
    );

    // Exact self-adjoint + symmetric Helmholtz filter FD audit.
    assert!(report.adjoint_fd_audit.probes_checked >= 2);
    assert!(
        report.adjoint_fd_audit.all_signs_match,
        "adjoint gradient sign must match centered FD"
    );
    assert!(
        report.adjoint_fd_audit.max_rel_error < 1.0e-4,
        "adjoint FD rel err too large: {:.3e}",
        report.adjoint_fd_audit.max_rel_error
    );

    // DWR octree refinement actually increased cell count via 2:1-balanced octree.
    assert!(report.dwr_refinement.executed);
    assert!(report.dwr_refinement.fine_cells > report.dwr_refinement.coarse_cells);
    assert!(report.dwr_refinement.total_dwr_indicator > 0.0);

    // Independent matched-PDE body-fitted CSR Q1 cross-solve agrees tightly.
    let bf = report
        .body_fitted_cross_solve
        .as_ref()
        .expect("body-fitted cross-solve present");
    assert!(
        bf.relative_delta < 1.0e-5,
        "CutFEM vs independent CSR Q1 body-fitted hex mismatch: {:.3e}",
        bf.relative_delta
    );

    // Goodhart finer-rung check is present and bounded.
    let gh = report.goodhart_rung.as_ref().expect("Goodhart rung present");
    assert!(gh.fine_cells > 0);
    assert!(gh.relative_delta.is_finite() && gh.relative_delta < 0.35);

    // "Marketing shot and physics are the same bytes": sphere-traced turntable
    // shares the exact `sdf_digest` and hits the optimized 3-D solid from every
    // cardinal angle.
    assert_eq!(report.turntable.sdf_digest, report.sdf_digest);
    assert_eq!(report.turntable.frames.len(), 4);
    assert!(report.turntable.certified_lipschitz_bound > 0.0);
    for frame in &report.turntable.frames {
        assert!(
            frame.hit_pixels > 0,
            "turntable azimuth {} deg produced empty silhouette",
            frame.azimuth_deg
        );
    }

    // Solver-free verdict checker independently certifies L3.
    let verdict = verify_study_3d_verdict(&report, &Verdict3dPolicy::default());
    assert_eq!(
        verdict.verdict,
        Study3dVerdict::CertifiedL3,
        "expected CertifiedL3, got {:?}: {:?}",
        verdict.verdict,
        verdict.reasons
    );
    assert_eq!(verdict.geometric_color, CertificateTermColor::Certified);
    assert_eq!(verdict.adjoint_color, CertificateTermColor::Certified);
    assert_eq!(verdict.body_fitted_color, CertificateTermColor::Certified);
    assert_eq!(verdict.feasibility_color, CertificateTermColor::Certified);
    assert_eq!(verdict.render_identity_color, CertificateTermColor::Certified);
}

/// G2b: Non-trivial implicit 3-D cut geometry (box with cylindrical through-hole)
/// exercises real `quad3` Saye cut-cell integration and conservative interval
/// domain-volume enclosure (`lo < hi`) with zero remeshing in the loop.
#[test]
fn g2_implicit_cut_through_hole_bracket_optimizes_without_remeshing() {
    let mut cfg = Study3dConfig::canonical_cantilever();
    cfg.topopt.geometry = DomainGeometry3d::BoxWithThroughHole {
        cx: 1.0,
        cy: 0.5,
        radius: 0.22,
    };
    cfg.topopt.iterations = 6;
    cfg.topopt.dwr_refine_at_iter = None;
    cfg.topopt.run_goodhart_rung = false;
    cfg.topopt.run_body_fitted_cross_solve = false;
    cfg.render_width = 16;
    cfg.render_height = 12;

    let mut nc = never_cancel;
    let report = run_study_3d(&cfg, &mut nc)
        .expect("cut through-hole 3-D bracket optimization must succeed");
    let (v_lo, v_hi) = report
        .certificate
        .geometric_volume_enclosure
        .expect("geometric enclosure present");
    // Analytical volume of 2x1x1 box minus cylinder of radius 0.22 and height 1.0:
    // V_exact = 2.0 - pi * 0.22^2 ≈ 1.847947...
    let v_exact = 2.0 - core::f64::consts::PI * 0.22 * 0.22;
    assert!(
        v_lo <= v_exact + 1.0e-9 && v_hi >= v_exact - 1.0e-9,
        "certified quad3 interval [{v_lo:.6}, {v_hi:.6}] must enclose exact cut volume {v_exact:.6}"
    );
    assert!(
        report.certificate.final_compliance < report.baseline.compliance,
        "cut bracket must improve compliance vs equal-material baseline"
    );
    assert!(report.adjoint_fd_audit.all_signs_match);
    assert!(report.adjoint_fd_audit.max_rel_error < 1.0e-4);
}

/// G3 (Falsifiers):
/// 1. Disabling geometric certification (`certify_geometry = false`) drops the
///    geometric term to `Estimated` and blocks `CertifiedL3` promotion.
/// 2. Tampering any retained certificate field is caught by the solver-free
///    verdict checker (`InfeasibleOrFalsified`).
/// 3. Missing/falsified gradient sign or mismatched SDF render digest is
///    rejected without invoking any solver.
#[test]
fn g3_falsifiers_uncertified_geometry_and_tampered_artifacts_block_l3() {
    let mut cfg = Study3dConfig::canonical_cantilever();
    cfg.topopt.iterations = 6;
    cfg.topopt.dwr_refine_at_iter = None;
    cfg.topopt.certify_geometry = false;
    cfg.render_width = 12;
    cfg.render_height = 10;

    let mut nc = never_cancel;
    let uncertified =
        run_study_3d(&cfg, &mut nc).expect("uncertified run completes numerically");
    let v_uncert = verify_study_3d_verdict(&uncertified, &Verdict3dPolicy::default());
    assert_eq!(v_uncert.geometric_color, CertificateTermColor::Estimated);
    assert_eq!(
        v_uncert.verdict,
        Study3dVerdict::EstimatedOnly,
        "disabling geometric certification must block L3 promotion: {:?}",
        v_uncert.reasons
    );

    // Build a certified baseline report, then apply negative-twin mutations.
    cfg.topopt.certify_geometry = true;
    let certified = run_study_3d(&cfg, &mut nc).expect("certified run succeeds");
    let v_ok = verify_study_3d_verdict(&certified, &Verdict3dPolicy::default());
    assert_eq!(v_ok.verdict, Study3dVerdict::CertifiedL3);

    // Negative twin A: tamper final_compliance without updating integrity digest.
    let mut tampered = certified.clone();
    tampered.certificate.final_compliance *= 0.5;
    let v_tampered = verify_study_3d_verdict(&tampered, &Verdict3dPolicy::default());
    assert_eq!(v_tampered.verdict, Study3dVerdict::InfeasibleOrFalsified);

    // Negative twin B: flip gradient sign (even with recomputed digest).
    let mut bad_grad = certified.clone();
    bad_grad.certificate.adjoint_fd_all_signs_match = false;
    bad_grad.certificate.integrity_digest = bad_grad.certificate.compute_integrity_digest();
    let v_bad_grad = verify_study_3d_verdict(&bad_grad, &Verdict3dPolicy::default());
    assert_eq!(v_bad_grad.verdict, Study3dVerdict::InfeasibleOrFalsified);
    assert_eq!(v_bad_grad.adjoint_color, CertificateTermColor::Falsified);

    // Negative twin C: mutate SDF bytes so turntable no longer matches physics bytes.
    let mut swapped_sdf = certified.clone();
    swapped_sdf.final_sdf_grid.samples[0] += 0.123;
    let v_swapped = verify_study_3d_verdict(&swapped_sdf, &Verdict3dPolicy::default());
    assert_eq!(v_swapped.verdict, Study3dVerdict::InfeasibleOrFalsified);
    assert_eq!(
        v_swapped.render_identity_color,
        CertificateTermColor::Falsified
    );
}

/// G4 + G5: Pre-cancelled execution aborts cleanly with `TopOpt3dError::Cancelled`,
/// and two repeated runs reproduce bit-identical `trace_hash`, `sdf_digest`,
/// and turntable `artifact_digest`.
#[test]
fn g4_g5_cancellation_and_bitwise_deterministic_replay() {
    let mut cfg = Study3dConfig::canonical_cantilever();
    cfg.topopt.iterations = 5;
    cfg.topopt.dwr_refine_at_iter = None;
    cfg.topopt.run_goodhart_rung = false;
    cfg.topopt.run_body_fitted_cross_solve = false;
    cfg.render_width = 12;
    cfg.render_height = 10;

    let mut cancelled = || ControlFlow::Break(());
    assert!(matches!(
        run_study_3d(&cfg, &mut cancelled),
        Err(TopOpt3dError::Cancelled)
    ));

    let mut nc = never_cancel;
    let run_a = run_study_3d(&cfg, &mut nc).expect("run A");
    let run_b = run_study_3d(&cfg, &mut nc).expect("run B");
    assert_eq!(run_a.trace_hash, run_b.trace_hash);
    assert_eq!(run_a.sdf_digest, run_b.sdf_digest);
    assert_eq!(
        run_a.turntable.artifact_digest,
        run_b.turntable.artifact_digest
    );
    assert_eq!(
        run_a.certificate.integrity_digest,
        run_b.certificate.integrity_digest
    );
    assert_eq!(
        run_a.certificate.final_compliance.to_bits(),
        run_b.certificate.final_compliance.to_bits()
    );
}
