//! Feature-gated verification suite for Pareto-front sheaf, simplicial
//! topology, and KKT continuation theorem ratchets (`7tv.24.18`).
//!
//! Covers:
//! - Frozen registry specs (exact statements, assumptions, domain, TCB, feature gate)
//! - Analytic connected fronts (2D convex arc, 3D filled simplex patch)
//! - Adversarial / obstructed fronts (disconnected strata, punctured hole annulus + hole filling)
//! - Perturbation & scale-near-degenerate-edge executable NoClaim
//! - Cellular sheaf 0-cocycle gluing & 1-cocycle holonomy (SO(2) glued vs Mobius twist vs mismatch vs disconnected cover)
//! - KKT continuation (regular branch, fold singularity, determinant orientation flip, branch jump, dominance break, KKT residual, Kantorovich margin)
//! - Invalid assumptions, cancellation, and explicit resource budget caps
//! - Empirical non-promotion enforcement (green profiles cannot mint theorems)
//! - Identity/version mismatch, stale tamper, and resealed forgery rejection via independent checker
//! - Byte-exact deterministic replay

#![cfg(feature = "pareto-topology-ratchets")]
#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use fs_dfo::pareto_topology::{
    CellularSheafInput, CechTopologyInput, ContinuationBranchInput, ContinuationCheckpoint,
    EmpiricalProfileSummary, NoClaimReason, ObstructionWitness, RATCHET_FEATURE_GATE,
    RECEIPT_SCHEMA_VERSION, RatchetBudget, RatchetError, RatchetId, RatchetInput, RatchetOutcome,
    SheafChart, SheafOverlap, TheoremCertificate, attempt_empirical_promotion,
    compute_receipt_seal, counterexample_branch_jump_intersection,
    counterexample_disconnected_front, counterexample_fold_singularity_branch,
    counterexample_punctured_annulus_front, counterexample_twisted_sheaf_cocycle,
    evaluate_cech_topology, evaluate_cellular_sheaf, evaluate_kkt_continuation,
    frozen_ratchet_registry, ratchet_spec, spec_digest, verify_ratchet_receipt_independently,
};

fn analytic_convex_arc_2d(n: usize) -> CechTopologyInput {
    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let x = t;
        let y = (1.0 - t) * (1.0 - t);
        points.push(vec![x, y]);
    }
    CechTopologyInput {
        points,
        scale_r: 0.30,
        edge_stability_margin: 1e-4,
        density_assumption_verified: true,
        verified_hausdorff_radius: 0.12,
    }
}

fn valid_so2_sheaf_3charts() -> CellularSheafInput {
    // Three charts with local frames rotated by 0, +pi/4, +pi/2 around the same global section [1, 0].
    // s_0 = [1, 0], s_1 = R(-pi/4) s_0, s_2 = R(-pi/2) s_0 = [0, -1].
    // Transitions: G_01 = R(+pi/4), G_12 = R(+pi/4), G_02 = R(+pi/2) = G_01 * G_12, G_20 = R(-pi/2).
    let rot = |theta: f64| -> Vec<f64> {
        let c = theta.cos();
        let s = theta.sin();
        vec![c, -s, s, c]
    };
    let frac_pi_4 = core::f64::consts::FRAC_PI_4;
    let frac_pi_2 = core::f64::consts::FRAC_PI_2;
    let s0 = vec![1.0, 0.0];
    let s1 = vec![frac_pi_4.cos(), -frac_pi_4.sin()];
    let s2 = vec![0.0, -1.0];

    CellularSheafInput {
        fiber_dim: 2,
        charts: vec![
            SheafChart {
                section: s0,
                full_rank_verified: true,
            },
            SheafChart {
                section: s1,
                full_rank_verified: true,
            },
            SheafChart {
                section: s2,
                full_rank_verified: true,
            },
        ],
        overlaps: vec![
            SheafOverlap {
                chart_a: 0,
                chart_b: 1,
                transition_row_major: rot(frac_pi_4),
            },
            SheafOverlap {
                chart_a: 1,
                chart_b: 2,
                transition_row_major: rot(frac_pi_4),
            },
            SheafOverlap {
                chart_a: 0,
                chart_b: 2,
                transition_row_major: rot(frac_pi_2),
            },
            SheafOverlap {
                chart_a: 2,
                chart_b: 0,
                transition_row_major: rot(-frac_pi_2),
            },
        ],
        det_floor: 0.5,
        eps_glue: 1e-12,
        eps_cocycle: 1e-12,
    }
}

fn valid_regular_kkt_continuation(steps: usize) -> ContinuationBranchInput {
    // Bi-objective quadratic trade-off: min f1(x) = ||x||^2, f2(x) = ||x - [1, 1]||^2.
    // Weighted scalarization s * f1 + (1 - s) * f2 gives exact Pareto branch x(s) = (1 - s) * [1, 1],
    // KKT Jacobian H_x = 2 * I_2 (sigma_min = 2.0, det = +4.0 constant), tangent t = [-1, -1] / sqrt(2).
    let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
    let mut checkpoints = Vec::with_capacity(steps);
    for k in 0..steps {
        let s = (k as f64) / ((steps - 1) as f64);
        let x0 = 1.0 - s;
        let x1 = 1.0 - s;
        let f1 = x0 * x0 + x1 * x1;
        let f2 = (x0 - 1.0) * (x0 - 1.0) + (x1 - 1.0) * (x1 - 1.0);
        checkpoints.push(ContinuationCheckpoint {
            s,
            x: vec![x0, x1],
            objectives: vec![f1, f2],
            kkt_residual: vec![0.0, 0.0],
            jacobian_row_major: vec![2.0, 0.0, 0.0, 2.0],
            tangent: vec![-inv_sqrt2, -inv_sqrt2],
        });
    }
    ContinuationBranchInput {
        checkpoints,
        lipschitz_verified: true,
        lipschitz_constant: 1.0,
        eps_kkt: 1e-9,
        sigma_floor: 0.5,
        max_step: 0.5,
        cos_min: 0.9,
    }
}

#[test]
fn g0_frozen_registry_spec_invariants_and_empirical_non_promotion() {
    let reg = frozen_ratchet_registry();
    assert_eq!(reg.len(), 3);
    let mut ids = BTreeSet::new();
    let mut digests = BTreeSet::new();
    for spec in &reg {
        assert!(ids.insert(spec.id));
        assert_eq!(spec.feature_gate, RATCHET_FEATURE_GATE);
        assert_eq!(spec.version, spec.id.version());
        assert!(spec.exact_statement.len() >= 80);
        assert!(spec.assumptions.len() >= 4);
        assert!(spec.domain.len() >= 25);
        assert!(spec.tcb_boundary.len() >= 40);
        assert!(spec.activation_criteria.len() >= 25);
        assert!(spec.kill_criteria.len() >= 25);
        let d = spec_digest(spec);
        assert!(digests.insert(d), "every ratchet spec must have a distinct BLAKE3 digest");
        assert_eq!(d, spec_digest(&ratchet_spec(spec.id)));
    }

    // Empirical profile or green harness MUST NEVER promote a theorem.
    let green_profile = EmpiricalProfileSummary {
        suite_id: "wfg1-9-matched-budget".to_string(),
        empirical_score: 0.9999,
        harness_green: true,
    };
    for id in [
        RatchetId::CechConnectednessAndHomology,
        RatchetId::CellularSheafGluingCocycle,
        RatchetId::KktContinuationBranch,
    ] {
        assert_eq!(
            attempt_empirical_promotion(&green_profile, id),
            Err(RatchetError::EmpiricalPromotionForbidden)
        );
    }
}

#[test]
fn g1_cech_connected_front_disconnected_strata_hole_annulus_and_hole_filling() {
    let budget = RatchetBudget::default();

    // 1. Analytic smooth convex 2D front -> RestrictedTheoremVerified(beta_0=1, beta_1=0).
    let convex = analytic_convex_arc_2d(12);
    let r_convex_a = evaluate_cech_topology(&convex, budget, || false);
    let r_convex_b = evaluate_cech_topology(&convex, budget, || false);
    assert_eq!(r_convex_a, r_convex_b, "bit-exact deterministic replay");
    assert!(matches!(
        r_convex_a.outcome,
        RatchetOutcome::RestrictedTheoremVerified(
            TheoremCertificate::CechSingleComponentSimplyConnected {
                vertices: 12,
                beta_0: 1,
                beta_1: 0,
                ..
            }
        )
    ));
    verify_ratchet_receipt_independently(&r_convex_a, &RatchetInput::Cech(convex), budget, || false)
        .expect("independent checker verifies analytic convex front");

    // 2. Disconnected WFG2-like front -> ObstructionRefuted(DisconnectedComponents, beta_0=2).
    let disc = counterexample_disconnected_front();
    let r_disc = evaluate_cech_topology(&disc, budget, || false);
    match &r_disc.outcome {
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::DisconnectedComponents {
            beta_0,
            component_sizes,
            min_inter_component_gap,
            witness_pair,
        }) => {
            assert_eq!(*beta_0, 2);
            assert_eq!(component_sizes, &vec![4, 4]);
            assert!(*min_inter_component_gap > disc.scale_r);
            assert!(witness_pair.0 < 4 && witness_pair.1 >= 4);
        }
        other => panic!("expected DisconnectedComponents obstruction, got {other:?}"),
    }
    verify_ratchet_receipt_independently(&r_disc, &RatchetInput::Cech(disc), budget, || false)
        .expect("independent checker verifies disconnected front obstruction");

    // 3. Punctured 3D annulus on x+y+z=3 -> ObstructionRefuted(TopologicalHoleCycle, beta_1=1).
    let mut annulus = counterexample_punctured_annulus_front();
    let r_hole = evaluate_cech_topology(&annulus, budget, || false);
    match &r_hole.outcome {
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::TopologicalHoleCycle {
            beta_0,
            beta_1,
            cycle_edges,
        }) => {
            assert_eq!(*beta_0, 1);
            assert_eq!(*beta_1, 1);
            assert_eq!(cycle_edges.len(), 8, "exact 8-edge perimeter 1-cycle witness");
        }
        other => panic!("expected TopologicalHoleCycle obstruction, got {other:?}"),
    }
    verify_ratchet_receipt_independently(
        &r_hole,
        &RatchetInput::Cech(annulus.clone()),
        budget,
        || false,
    )
    .expect("independent checker verifies 1-cycle witness d_1(c)=0 mod 2");

    // 4. Filling the central hole with center point [1, 1, 1] (distance 0.60 -> use scale_r = 0.72)
    //    triangulates the disk cleanly and removes the 1-cycle (beta_0=1, beta_1=0)!
    annulus.points.push(vec![1.0, 1.0, 1.0]);
    annulus.scale_r = 0.72;
    annulus.verified_hausdorff_radius = 0.30;
    let r_filled = evaluate_cech_topology(&annulus, budget, || false);
    assert!(matches!(
        r_filled.outcome,
        RatchetOutcome::RestrictedTheoremVerified(
            TheoremCertificate::CechSingleComponentSimplyConnected {
                vertices: 9,
                beta_0: 1,
                beta_1: 0,
                triangles: 8,
                ..
            }
        )
    ));
    verify_ratchet_receipt_independently(
        &r_filled,
        &RatchetInput::Cech(annulus),
        budget,
        || false,
    )
    .expect("independent checker verifies hole-filled simplex patch");
}

#[test]
fn g1_cellular_sheaf_gluing_cocycle_mutants_and_obstructions() {
    let budget = RatchetBudget::default();

    // 1. Valid 3-chart SO(2) cover -> RestrictedTheoremVerified.
    let valid = valid_so2_sheaf_3charts();
    let r_ok = evaluate_cellular_sheaf(&valid, budget, || false);
    match &r_ok.outcome {
        RatchetOutcome::RestrictedTheoremVerified(TheoremCertificate::CellularSheafGlued {
            charts,
            overlaps,
            triples,
            max_gluing_residual,
            max_cocycle_error,
        }) => {
            assert_eq!(*charts, 3);
            assert_eq!(*overlaps, 4);
            assert!(*triples >= 2);
            assert!(*max_gluing_residual < 1e-12);
            assert!(*max_cocycle_error < 1e-12);
        }
        other => panic!("expected CellularSheafGlued certificate, got {other:?}"),
    }
    verify_ratchet_receipt_independently(&r_ok, &RatchetInput::Sheaf(valid.clone()), budget, || false)
        .expect("independent checker verifies SO(2) sheaf gluing");

    // 2. Mobius twisted 1-cocycle -> ObstructionRefuted(CocycleObstruction).
    let mobius = counterexample_twisted_sheaf_cocycle();
    let r_mob = evaluate_cellular_sheaf(&mobius, budget, || false);
    assert!(matches!(
        r_mob.outcome,
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::CocycleObstruction {
            holonomy_error,
            ..
        }) if (holonomy_error - 2.0).abs() < 1e-12
    ));
    verify_ratchet_receipt_independently(&r_mob, &RatchetInput::Sheaf(mobius), budget, || false)
        .expect("independent checker verifies Mobius cocycle obstruction");

    // 3. Pairwise 0-cocycle gluing mismatch mutant -> ObstructionRefuted(GluingMismatch).
    let mut mismatch = valid.clone();
    mismatch.charts[1].section[0] += 0.25;
    let r_mis = evaluate_cellular_sheaf(&mismatch, budget, || false);
    assert!(matches!(
        r_mis.outcome,
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::GluingMismatch {
            residual,
            ..
        }) if residual > 0.2
    ));
    verify_ratchet_receipt_independently(&r_mis, &RatchetInput::Sheaf(mismatch), budget, || false)
        .expect("independent checker verifies gluing mismatch");

    // 4. Disconnected cover nerve mutant -> ObstructionRefuted(DisconnectedCoverNerve).
    let mut disconnected = valid.clone();
    disconnected.charts.push(SheafChart {
        section: vec![1.0, 0.0],
        full_rank_verified: true,
    });
    let r_dis = evaluate_cellular_sheaf(&disconnected, budget, || false);
    assert!(matches!(
        r_dis.outcome,
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::DisconnectedCoverNerve {
            beta_0: 2,
            ..
        })
    ));
    verify_ratchet_receipt_independently(
        &r_dis,
        &RatchetInput::Sheaf(disconnected),
        budget,
        || false,
    )
    .expect("independent checker verifies disconnected cover nerve");
}

#[test]
fn g1_kkt_continuation_regular_fold_bifurcation_jump_and_kantorovich() {
    let budget = RatchetBudget::default();

    // 1. Regular smooth quadratic KKT continuation branch -> RestrictedTheoremVerified.
    let regular = valid_regular_kkt_continuation(10);
    let r_reg = evaluate_kkt_continuation(&regular, budget, || false);
    match &r_reg.outcome {
        RatchetOutcome::RestrictedTheoremVerified(TheoremCertificate::KktContinuationRegular {
            steps,
            min_sigma_min,
            det_sign,
            max_kkt_residual,
            max_kantorovich_ratio,
        }) => {
            assert_eq!(*steps, 10);
            assert!((*min_sigma_min - 2.0).abs() < 1e-12);
            assert_eq!(*det_sign, 1);
            assert!(*max_kkt_residual <= 1e-12);
            assert!(*max_kantorovich_ratio < 0.5);
        }
        other => panic!("expected KktContinuationRegular certificate, got {other:?}"),
    }
    verify_ratchet_receipt_independently(
        &r_reg,
        &RatchetInput::Continuation(regular.clone()),
        budget,
        || false,
    )
    .expect("independent checker verifies regular KKT continuation");

    // 2. Fold singularity -> ObstructionRefuted(FoldOrBifurcationSingularity).
    let fold = counterexample_fold_singularity_branch();
    let r_fold = evaluate_kkt_continuation(&fold, budget, || false);
    assert!(matches!(
        r_fold.outcome,
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::FoldOrBifurcationSingularity {
            step: 2,
            ..
        })
    ));
    verify_ratchet_receipt_independently(&r_fold, &RatchetInput::Continuation(fold), budget, || false)
        .expect("independent checker verifies fold singularity");

    // 3. Determinant sign flip -> ObstructionRefuted(OrientationReversalBifurcation).
    let mut flip = regular.clone();
    flip.checkpoints[5].jacobian_row_major = vec![-2.0, 0.0, 0.0, 2.0];
    let r_flip = evaluate_kkt_continuation(&flip, budget, || false);
    assert!(matches!(
        r_flip.outcome,
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::OrientationReversalBifurcation {
            step: 5,
            ..
        })
    ));
    verify_ratchet_receipt_independently(&r_flip, &RatchetInput::Continuation(flip), budget, || false)
        .expect("independent checker verifies orientation reversal bifurcation");

    // 4. Branch jump / intersecting stratum -> ObstructionRefuted(ContinuationBranchJump).
    let jump = counterexample_branch_jump_intersection();
    let r_jump = evaluate_kkt_continuation(&jump, budget, || false);
    assert!(matches!(
        r_jump.outcome,
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::ContinuationBranchJump {
            step: 2,
            reason: "secant_tangent_alignment_broken",
            ..
        })
    ));
    verify_ratchet_receipt_independently(&r_jump, &RatchetInput::Continuation(jump), budget, || false)
        .expect("independent checker verifies branch jump obstruction");

    // 5. KKT residual violation -> ObstructionRefuted(KktResidualViolation).
    let mut bad_kkt = regular.clone();
    bad_kkt.checkpoints[3].kkt_residual = vec![1e-3, 0.0];
    let r_kkt = evaluate_kkt_continuation(&bad_kkt, budget, || false);
    assert!(matches!(
        r_kkt.outcome,
        RatchetOutcome::ObstructionRefuted(ObstructionWitness::KktResidualViolation {
            step: 3,
            ..
        })
    ));

    // 6. Coarse step violating Kantorovich contraction (< 0.5) -> ExecutableNoClaim(KantorovichMarginUnmet).
    let mut coarse = valid_regular_kkt_continuation(10);
    coarse.lipschitz_constant = 20.0;
    let r_coarse = evaluate_kkt_continuation(&coarse, budget, || false);
    assert!(matches!(
        r_coarse.outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::KantorovichMarginUnmet { .. })
    ));
}

#[test]
fn g4_invalid_assumptions_perturbation_ambiguity_budgets_and_cancellation_emit_noclaim() {
    let budget = RatchetBudget::default();

    // 1. Dominated point in R1 -> ExecutableNoClaim(DominatedPointsPresent).
    let mut dom = analytic_convex_arc_2d(6);
    dom.points.push(vec![0.8, 0.9]);
    let r_dom = evaluate_cech_topology(&dom, budget, || false);
    assert!(matches!(
        r_dom.outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::DominatedPointsPresent { .. })
    ));

    // 2. Unverified Hausdorff density assumption -> ExecutableNoClaim(DensityAssumptionUnverified).
    let mut nodens = analytic_convex_arc_2d(6);
    nodens.density_assumption_verified = false;
    let r_nodens = evaluate_cech_topology(&nodens, budget, || false);
    assert!(matches!(
        r_nodens.outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::DensityAssumptionUnverified {
            verified: false,
            ..
        })
    ));

    // 3. Perturbation / scale near degenerate edge -> ExecutableNoClaim(ScaleNearDegenerateEdge).
    let mut near = analytic_convex_arc_2d(6);
    let dx = near.points[1][0] - near.points[0][0];
    let dy = near.points[1][1] - near.points[0][1];
    let exact_edge_len = (dx * dx + dy * dy).sqrt();
    near.scale_r = exact_edge_len + 1e-6;
    near.edge_stability_margin = 1e-4;
    near.verified_hausdorff_radius = 0.25 * near.scale_r;
    let r_near = evaluate_cech_topology(&near, budget, || false);
    assert!(matches!(
        r_near.outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::ScaleNearDegenerateEdge {
            vertex_a: 0,
            vertex_b: 1,
            ..
        })
    ));

    // 4. Unverified local chart rank in R2 -> ExecutableNoClaim(ChartAssumptionUnverified).
    let mut unranked = valid_so2_sheaf_3charts();
    unranked.charts[2].full_rank_verified = false;
    let r_unranked = evaluate_cellular_sheaf(&unranked, budget, || false);
    assert!(matches!(
        r_unranked.outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::ChartAssumptionUnverified { .. })
    ));

    // 5. Unverified Lipschitz bound and non-monotone parameter in R3 -> ExecutableNoClaim.
    let mut no_lip = valid_regular_kkt_continuation(5);
    no_lip.lipschitz_verified = false;
    assert!(matches!(
        evaluate_kkt_continuation(&no_lip, budget, || false).outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::LipschitzAssumptionUnverified)
    ));
    let mut non_mono = valid_regular_kkt_continuation(5);
    non_mono.checkpoints[3].s = non_mono.checkpoints[2].s;
    assert!(matches!(
        evaluate_kkt_continuation(&non_mono, budget, || false).outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::NonMonotoneContinuationParameter {
            step: 3,
            ..
        })
    ));

    // 6. Resource budget caps across R1, R2, R3 -> ExecutableNoClaim(BudgetExceeded).
    let tight_budget = RatchetBudget {
        max_vertices: 4,
        max_simplices: 4,
        max_charts: 2,
        max_steps: 3,
        max_ops: 2,
    };
    assert!(matches!(
        evaluate_cech_topology(&analytic_convex_arc_2d(8), tight_budget, || false).outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
            resource: "vertices",
            ..
        })
    ));
    assert!(matches!(
        evaluate_cellular_sheaf(&valid_so2_sheaf_3charts(), tight_budget, || false).outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
            resource: "charts",
            ..
        })
    ));
    assert!(matches!(
        evaluate_kkt_continuation(&valid_regular_kkt_continuation(6), tight_budget, || false)
            .outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::BudgetExceeded {
            resource: "steps",
            ..
        })
    ));

    // 7. Cooperative cancellation across all 3 ratchets -> ExecutableNoClaim(Cancelled).
    assert!(matches!(
        evaluate_cech_topology(&analytic_convex_arc_2d(8), budget, || true).outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled)
    ));
    assert!(matches!(
        evaluate_cellular_sheaf(&valid_so2_sheaf_3charts(), budget, || true).outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled)
    ));
    assert!(matches!(
        evaluate_kkt_continuation(&valid_regular_kkt_continuation(6), budget, || true).outcome,
        RatchetOutcome::ExecutableNoClaim(NoClaimReason::Cancelled)
    ));
}

#[test]
fn g0_identity_version_changes_stale_tamper_and_resealed_forgery_are_refused() {
    let budget = RatchetBudget::default();
    let hole = counterexample_punctured_annulus_front();
    let valid_receipt = evaluate_cech_topology(&hole, budget, || false);
    assert_eq!(valid_receipt.schema_version, RECEIPT_SCHEMA_VERSION);

    // 1. Schema version drift refused.
    let mut bad_schema = valid_receipt.clone();
    bad_schema.schema_version = "frankensim.fs-dfo.pareto-topology-ratchet.v999".to_string();
    assert!(matches!(
        verify_ratchet_receipt_independently(&bad_schema, &RatchetInput::Cech(hole.clone()), budget, || false),
        Err(RatchetError::SchemaVersionMismatch { .. })
    ));

    // 2. Ratchet semantic version drift refused.
    let mut bad_ver = valid_receipt.clone();
    bad_ver.ratchet_version = "2.0.0".to_string();
    assert!(matches!(
        verify_ratchet_receipt_independently(&bad_ver, &RatchetInput::Cech(hole.clone()), budget, || false),
        Err(RatchetError::IdentityVersionMismatch { .. })
    ));

    // 3. Feature gate tampering refused.
    let mut bad_gate = valid_receipt.clone();
    bad_gate.feature_gate = "default".to_string();
    assert!(matches!(
        verify_ratchet_receipt_independently(&bad_gate, &RatchetInput::Cech(hole.clone()), budget, || false),
        Err(RatchetError::FeatureGateMismatch { .. })
    ));

    // 4. Spec digest tampering refused.
    let mut bad_spec = valid_receipt.clone();
    bad_spec.spec_digest[0] ^= 0xFF;
    assert_eq!(
        verify_ratchet_receipt_independently(&bad_spec, &RatchetInput::Cech(hole.clone()), budget, || false),
        Err(RatchetError::SpecDigestMismatch)
    );

    // 5. Stale un-resealed outcome tamper refused by SealDigestMismatch.
    let mut stale = valid_receipt.clone();
    stale.ops_used += 1;
    assert_eq!(
        verify_ratchet_receipt_independently(&stale, &RatchetInput::Cech(hole.clone()), budget, || false),
        Err(RatchetError::SealDigestMismatch)
    );

    // 6. RESEALED FORGERY: attacker lies that the punctured hole annulus is a verified
    //    single-component simply-connected theorem AND recomputes the BLAKE3 seal!
    //    Independent checker MUST catch the mathematical fraud!
    let mut forged = valid_receipt.clone();
    forged.outcome = RatchetOutcome::RestrictedTheoremVerified(
        TheoremCertificate::CechSingleComponentSimplyConnected {
            vertices: hole.points.len(),
            edges: 8,
            triangles: 0,
            beta_0: 1,
            beta_1: 0,
            scale_r: hole.scale_r,
            min_edge_margin_distance: 0.1,
        },
    );
    forged.seal_digest = compute_receipt_seal(&forged);
    assert!(matches!(
        verify_ratchet_receipt_independently(&forged, &RatchetInput::Cech(hole.clone()), budget, || false),
        Err(RatchetError::IndependentVerificationDiverged { .. })
    ));

    // 7. RESEALED INVALID CYCLE WITNESS: attacker provides an open 3-edge path (odd vertex degrees,
    //    d_1(c) != 0 mod 2) and reseals -> rejected by InvalidWitnessStructure!
    let mut bad_cycle = valid_receipt;
    bad_cycle.outcome = RatchetOutcome::ObstructionRefuted(ObstructionWitness::TopologicalHoleCycle {
        beta_0: 1,
        beta_1: 1,
        cycle_edges: vec![(0, 1), (1, 2), (2, 3)],
    });
    bad_cycle.seal_digest = compute_receipt_seal(&bad_cycle);
    assert!(matches!(
        verify_ratchet_receipt_independently(&bad_cycle, &RatchetInput::Cech(hole), budget, || false),
        Err(RatchetError::InvalidWitnessStructure { .. })
    ));
}
