//! 3-D elasticity marquee pipeline & Addendum Proposal D Goodhart guard tests
//! (bead `frankensim-5k88`; runs under `cutfem-marquee`).
//!
//! Covers:
//! 1. Full 3-D cantilever-from-raw-SDF adaptive CutFEM elasticity continuation:
//!    - strict compliance decrease at fixed volume within every stage,
//!    - structural zero body-fitted mesh rebuilds (`total_mesh_rebuilds == 0`),
//!    - DWR-driven background octree refinement concentrating on highest-mass cells,
//!    - runtime FD gradient check passing at every stage baseline,
//!    - Proposal D Goodhart guard passing (rung climb + N seeded perturbations +
//!      endpoint & perturbed-family topology/thickness witness oracles),
//!    - deterministic schema-versioned JSONL telemetry + bit-exact BLAKE3 replay.
//! 2. Seeded Goodhart negative twins:
//!    - spurious/suboptimal endpoint beaten by feasible perturbation -> REFUSED,
//!    - coarse-discretization rung discrepancy past bound -> REFUSED,
//!    - disconnected 2-component island endpoint -> REFUSED by witness oracle,
//!    - skipped escalation -> strictly capped at `Estimated` (no laundering).
//! 3. Witness unit/boundary tests, invalid-config refusals, and cancellation
//!    with exact incoming-scale preservation.
#![cfg(feature = "cutfem-marquee")]
#![deny(unsafe_code)]

use std::ops::ControlFlow;

use fs_cutfem::elastic3::adaptive::AdaptiveElasticity3;
use fs_cutfem::elastic3::surface::ReferenceLoad3;
use fs_cutfem::elastic3::{ElasticityError3, ElasticityOptions3};
use fs_cutfem::octree3::Octree3;
use fs_cutfem::quad3::{QuadratureControl3, QuadratureOptions3};
use fs_cutfem::{CutSdf3, HeightAxis, HexCell};
use fs_ivl::Interval;
use fs_material::IsotropicElastic;
use fs_topopt::pipeline::LoadCase;
use fs_topopt::sdf3::adaptive_continuation::AdaptiveContinuationOptions3;
use fs_topopt::sdf3::marquee::{
    ElasticityMarqueeConfig3, GoodhartEvidenceGrade3, GoodhartGuardOptions3,
    GoodhartRefusalReason3, GoodhartVerdict3, compute_design_witness3, evaluate_goodhart_guard3,
    run_elasticity_marquee3,
};
use fs_topopt::sdf3::CutDensityStudy3;
use fs_topopt::sdf3_goal::{GoalReferenceLoad3, GoalRefinementError3, GoalRefinementOptions3};
use fs_topopt::{
    ContinuationTermination, EvaluationStop, GradientCheckOptions, MultiLoadOcOptions, SimpParams,
    SolveBudget, SolveControl, SolveProgress,
};

/// Smoothly cut 3-D cantilever slab (`z <= 0.73` inside `[0,1]^3`), clamped at
/// `x = 0` and loaded near the free tip (`x >= 0.5`).
struct CantileverSlabSdf;

impl CutSdf3 for CantileverSlabSdf {
    fn value(&self, p: [f64; 3]) -> f64 {
        p[2] - 0.73
    }

    fn enclose(&self, lo: [f64; 3], hi: [f64; 3]) -> Interval {
        Interval::new(lo[2], hi[2]) - Interval::new(0.73, 0.73)
    }

    fn derivative_enclose(&self, _: [f64; 3], _: [f64; 3], axis: HeightAxis) -> Interval {
        let d = if axis == HeightAxis::Z { 1.0 } else { 0.0 };
        Interval::new(d, d)
    }
}

fn build_cantilever(
    tree: &Octree3,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<AdaptiveElasticity3, GoalRefinementError3> {
    let mut poll = |_| checkpoint();
    let mut qc = QuadratureControl3::new(
        QuadratureOptions3 {
            depth: 1,
            ..Default::default()
        },
        &mut poll,
    )
    .map_err(ElasticityError3::from)?;
    Ok(AdaptiveElasticity3::build(
        HexCell::try_new([0.0; 3], [1.0; 3]).unwrap(),
        tree,
        &CantileverSlabSdf,
        &IsotropicElastic::new(10_000.0, 0.3, 0.05).unwrap(),
        &|p| p[0] == 0.0,
        ElasticityOptions3::default(),
        &mut qc,
    )?)
}

fn cantilever_load_fn(p: [f64; 3]) -> [f64; 3] {
    if p[0] >= 0.5 {
        [0.0, 0.0, -1.0]
    } else {
        [0.0, 0.0, -0.1]
    }
}

fn run_canonical_marquee(
    goodhart: GoodhartGuardOptions3,
) -> fs_topopt::sdf3::marquee::ElasticityMarqueeReport3 {
    let mut tree = Octree3::uniform(1, 4, 1_000).unwrap();
    let op = build_cantilever(&tree, &mut || ControlFlow::Continue(())).unwrap();
    let mut study = CutDensityStudy3::new(op, 0.15, SimpParams::default());
    let rho0 = vec![0.6; study.cells()];
    let schedule = [
        SimpParams {
            penal: 1.0,
            beta: 1.0,
            ..Default::default()
        },
        SimpParams {
            penal: 2.0,
            beta: 2.0,
            ..Default::default()
        },
    ];
    let config = ElasticityMarqueeConfig3 {
        continuation: AdaptiveContinuationOptions3 {
            optimization: MultiLoadOcOptions {
                volume_fraction: 0.65,
                max_iterations: 4,
                change_tolerance: 1e-4,
                ..Default::default()
            },
            gradient: GradientCheckOptions::default(),
            enrichment: GoalRefinementOptions3::default(),
            marking_fraction: 0.5,
            max_marks: 1,
        },
        goodhart,
    };
    let loads = [GoalReferenceLoad3 {
        load: ReferenceLoad3::body(&cantilever_load_fn),
        weight: 1.0,
    }];
    let mut poll = |_| ControlFlow::Continue(());
    let mut control = SolveControl::new(SolveBudget::default(), &mut poll);
    run_elasticity_marquee3(
        &mut study,
        &mut tree,
        &loads,
        &rho0,
        &schedule,
        config,
        &mut control,
        build_cantilever,
    )
    .expect("canonical 3-D elasticity marquee completes")
}

#[test]
fn e3d_001_cantilever_marquee_zero_remesh_dwr_goodhart_and_replay() {
    let guard = GoodhartGuardOptions3 {
        enable_escalation: true,
        seed: 0x5EED_5A88_0000_0001,
        perturbation_samples: 4,
        perturbation_delta: 0.02,
        max_perturbation_improvement: 0.02,
        max_rung_relative_discrepancy: 0.5,
        witness_threshold: 0.5,
        max_solid_components: 1,
        min_feature_cells: 1,
    };
    let report = run_canonical_marquee(guard);

    assert_eq!(
        report.adaptive.continuation.termination,
        ContinuationTermination::ScheduleComplete
    );
    assert_eq!(report.total_mesh_rebuilds, 0, "zero body-fitted remeshes");
    assert!(
        report.total_background_splits >= 1,
        "DWR background octree refinement must occur between stages"
    );
    assert_eq!(report.stage_summaries.len(), 2);

    // Every continuation stage decreases compliance at fixed volume with passing FD gradient check.
    for stage in &report.stage_summaries {
        assert_eq!(stage.mesh_rebuilds, 0);
        assert!(stage.gradient_passed, "stage {} gradient gate passed", stage.stage);
        assert!(
            stage.end_compliance < stage.start_compliance,
            "stage {} must strictly reduce compliance: {} -> {}",
            stage.stage,
            stage.start_compliance,
            stage.end_compliance
        );
        assert!(
            stage.volume_fraction <= 0.65 + 1e-6,
            "stage {} volume cap honored: {}",
            stage.stage,
            stage.volume_fraction
        );
    }

    // DWR refinement concentrated on the highest marking-mass cell.
    assert_eq!(report.adaptive.refinements.len(), 1);
    let ref0 = &report.adaptive.refinements[0];
    assert!(ref0.installed);
    let marked = ref0.marking.marked[0];
    let marked_mass = ref0.estimate.marking_mass[&marked];
    assert!(marked_mass > 0.0);
    assert!(
        ref0.estimate
            .marking_mass
            .values()
            .all(|&m| m <= marked_mass + 1e-15)
    );

    // Proposal D Goodhart guard passed all 3 escalated checks.
    let goodhart = report.goodhart.as_ref().expect("goodhart report present");
    assert_eq!(
        goodhart.verdict,
        GoodhartVerdict3::Passed,
        "canonical converged cantilever must pass Goodhart guard: {:?}",
        goodhart.verdict
    );
    assert_eq!(
        report.evidence_grade,
        GoodhartEvidenceGrade3::EscalatedNumericalEstimate
    );
    assert_eq!(goodhart.perturbations.len(), 4);
    assert!(goodhart.rung_fine_compliance.unwrap() > 0.0);
    assert!(goodhart.endpoint_witness.solid_components == 1);
    assert!(goodhart.endpoint_witness.min_feature_cells >= 1);

    // Artifact-only replay verification and bit-identical second run.
    assert!(report.verify_replay_receipt());
    let repeat = run_canonical_marquee(guard);
    assert_eq!(report.semantic_receipt, repeat.semantic_receipt);
    assert_eq!(report.format_jsonl(), repeat.format_jsonl());

    let jsonl = report.format_jsonl();
    assert!(jsonl.contains("\"mesh_rebuilds\":0"));
    assert!(jsonl.contains("\"goodhart_passed\":true"));
    assert!(jsonl.contains("\"evidence_grade\":\"escalated_numerical_estimate\""));
    assert!(jsonl.contains("\"physical_validation\":false"));
    assert!(jsonl.contains("\"remesh_free\":true"));
    println!(
        "E3D_MARQUEE_ELASTICITY_OK stages={} splits={} mesh_rebuilds={} goodhart_passed=true replay_exact=true",
        report.stage_summaries.len(),
        report.total_background_splits,
        report.total_mesh_rebuilds
    );
}

#[test]
fn e3d_002_goodhart_guard_refuses_spurious_optimum_rung_gap_disconnected_and_skipped() {
    // 1. Escalation skipped MUST stay Estimated (no evidence laundering).
    let skipped = run_canonical_marquee(GoodhartGuardOptions3 {
        enable_escalation: false,
        ..Default::default()
    });
    assert_eq!(skipped.evidence_grade, GoodhartEvidenceGrade3::Estimated);
    assert_eq!(
        skipped.goodhart.as_ref().unwrap().verdict,
        GoodhartVerdict3::Refused(vec![GoodhartRefusalReason3::EscalationSkipped])
    );

    // 2. Seeded Goodhart Negative Twin A: rung-discrepancy exceeds tight bound -> REFUSED.
    let rung_refused = run_canonical_marquee(GoodhartGuardOptions3 {
        max_rung_relative_discrepancy: 1e-9,
        ..Default::default()
    });
    assert_eq!(rung_refused.evidence_grade, GoodhartEvidenceGrade3::Estimated);
    assert!(matches!(
        &rung_refused.goodhart.as_ref().unwrap().verdict,
        GoodhartVerdict3::Refused(reasons)
            if reasons.iter().any(|r| matches!(r, GoodhartRefusalReason3::RungDiscrepancyExceeded { .. }))
    ));

    // 3. Seeded Goodhart Negative Twin B: spurious/anti-optimal density distribution
    //    (put mass on unloaded tip corner and void at the clamped root!).
    //    Small feasible perturbations toward the clamped root improve compliance -> REFUSED!
    let tree = Octree3::uniform(1, 4, 1_000).unwrap();
    let op = build_cantilever(&tree, &mut || ControlFlow::Continue(())).unwrap();
    let mut study = CutDensityStudy3::new(
        op,
        0.15,
        SimpParams {
            penal: 3.0,
            beta: 2.0,
            ..Default::default()
        },
    );
    // Deliberately bad spurious design: weak at clamped root (x < 0.5), dense at tip (x >= 0.5).
    let mut spurious_rho = Vec::with_capacity(study.cells());
    for leaf in study.operator().leaves() {
        let [ix, _, _] = leaf.index();
        if ix == 0 {
            spurious_rho.push(0.25);
        } else {
            spurious_rho.push(0.95);
        }
    }
    let loads = [GoalReferenceLoad3 {
        load: ReferenceLoad3::body(&cantilever_load_fn),
        weight: 1.0,
    }];
    let force = study
        .operator()
        .reference_load(loads[0].load, || ControlFlow::Continue(()))
        .unwrap();
    let mut poll = |_| ControlFlow::Continue(());
    let mut control = SolveControl::new(SolveBudget::default(), &mut poll);
    let eval = study
        .evaluate(
            &spurious_rho,
            &[LoadCase {
                force: &force,
                weight: 1.0,
            }],
            &mut control,
        )
        .unwrap();
    let scales_before = study.operator().scales().to_vec();

    let guard_res = evaluate_goodhart_guard3(
        &mut study,
        &tree,
        &loads,
        &spurious_rho,
        &eval.projected_rho,
        &eval.objective.displacements,
        eval.objective.compliance,
        eval.volume_fraction + 1e-6,
        1e-8,
        GoalRefinementOptions3::default(),
        GoodhartGuardOptions3 {
            enable_escalation: true,
            seed: 0xBAD0_C0DE,
            perturbation_samples: 8,
            perturbation_delta: 0.15,
            max_perturbation_improvement: 0.005,
            max_rung_relative_discrepancy: 1.0,
            witness_threshold: 0.5,
            max_solid_components: 1,
            min_feature_cells: 1,
        },
        &mut control,
        build_cantilever,
    )
    .expect("goodhart guard executes cleanly on spurious design");

    assert_eq!(study.operator().scales(), scales_before);
    assert_eq!(guard_res.evidence_grade, GoodhartEvidenceGrade3::Estimated);
    assert!(
        matches!(
            &guard_res.verdict,
            GoodhartVerdict3::Refused(reasons)
                if reasons.iter().any(|r| matches!(r, GoodhartRefusalReason3::PerturbationImprovedObjective { .. }))
        ),
        "spurious anti-optimal design MUST be refused by perturbation guard: {:?}",
        guard_res.verdict
    );

    // 4. Seeded Goodhart Negative Twin C: disconnected 2-island density field refused by witness.
    //    On 2x2x2 active cells, cells at diagonal opposite corners [0,0,0] and [1,1,1] share no face.
    let mut island_proj = vec![0.1; study.cells()];
    for (idx, leaf) in study.operator().leaves().iter().enumerate() {
        if leaf.index() == [0, 0, 0] || leaf.index() == [1, 1, 1] {
            island_proj[idx] = 0.95;
        }
    }
    let w_island = compute_design_witness3(study.operator(), &island_proj, 0.5).unwrap();
    assert_eq!(w_island.solid_components, 2);
    assert_eq!(w_island.min_feature_cells, 1);

    let island_guard = evaluate_goodhart_guard3(
        &mut study,
        &tree,
        &loads,
        &spurious_rho,
        &island_proj,
        &eval.objective.displacements,
        eval.objective.compliance,
        eval.volume_fraction + 1e-6,
        1e-8,
        GoalRefinementOptions3::default(),
        GoodhartGuardOptions3 {
            enable_escalation: true,
            seed: 1,
            perturbation_samples: 1,
            perturbation_delta: 0.01,
            max_perturbation_improvement: 1.0,
            max_rung_relative_discrepancy: 1.0,
            witness_threshold: 0.5,
            max_solid_components: 1,
            min_feature_cells: 1,
        },
        &mut control,
        build_cantilever,
    )
    .expect("island witness refusal completes");
    assert_eq!(island_guard.evidence_grade, GoodhartEvidenceGrade3::Estimated);
    assert!(matches!(
        &island_guard.verdict,
        GoodhartVerdict3::Refused(reasons)
            if reasons.iter().any(|r| matches!(r, GoodhartRefusalReason3::EndpointWitnessFailed { .. }))
    ));
}

#[test]
fn e3d_003_witness_boundaries_invalid_options_and_cancellation_restore_scales() {
    let tree = Octree3::uniform(1, 4, 1_000).unwrap();
    let op = build_cantilever(&tree, &mut || ControlFlow::Continue(())).unwrap();
    let mut study = CutDensityStudy3::new(op, 0.15, SimpParams::default());

    // Witness unit boundaries: empty solid, all solid, length mismatch, NaN, bad threshold.
    let w_empty = compute_design_witness3(study.operator(), &vec![0.1; study.cells()], 0.5).unwrap();
    assert_eq!(w_empty.solid_cells, 0);
    assert_eq!(w_empty.solid_components, 0);
    assert_eq!(w_empty.min_feature_cells, 0);

    let w_full = compute_design_witness3(study.operator(), &vec![0.9; study.cells()], 0.5).unwrap();
    assert_eq!(w_full.solid_cells, study.cells());
    assert_eq!(w_full.solid_components, 1);
    assert!(w_full.min_feature_cells >= 1);

    assert!(compute_design_witness3(study.operator(), &[], 0.5).is_err());
    assert!(compute_design_witness3(study.operator(), &vec![f64::NAN; study.cells()], 0.5).is_err());
    assert!(compute_design_witness3(study.operator(), &vec![0.9; study.cells()], 1.0).is_err());

    // Invalid Goodhart config refuses before solver work.
    let loads = [GoalReferenceLoad3 {
        load: ReferenceLoad3::body(&cantilever_load_fn),
        weight: 1.0,
    }];
    let rho0 = vec![0.6; study.cells()];
    let force = study
        .operator()
        .reference_load(loads[0].load, || ControlFlow::Continue(()))
        .unwrap();
    let mut poll = |_| ControlFlow::Continue(());
    let mut control = SolveControl::new(SolveBudget::default(), &mut poll);
    let eval = study
        .evaluate(
            &rho0,
            &[LoadCase {
                force: &force,
                weight: 1.0,
            }],
            &mut control,
        )
        .unwrap();
    let work_before = control.work();
    let invalid_err = evaluate_goodhart_guard3(
        &mut study,
        &tree,
        &loads,
        &rho0,
        &eval.projected_rho,
        &eval.objective.displacements,
        eval.objective.compliance,
        0.65,
        1e-8,
        GoalRefinementOptions3::default(),
        GoodhartGuardOptions3 {
            perturbation_samples: 0,
            ..Default::default()
        },
        &mut control,
        build_cantilever,
    )
    .expect_err("zero perturbation_samples refuses");
    assert!(matches!(invalid_err, GoalRefinementError3::Invalid(_)));
    assert_eq!(control.work(), work_before);

    // Cooperative cancellation during Goodhart perturbation preserves incoming scales.
    let scales_before = study.operator().scales().to_vec();
    let mut cancel_poll = |p: SolveProgress| {
        if p.stage == "sdf3-goodhart-perturbation" {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let mut cancel_ctrl = SolveControl::new(SolveBudget::default(), &mut cancel_poll);
    let cancelled = evaluate_goodhart_guard3(
        &mut study,
        &tree,
        &loads,
        &rho0,
        &eval.projected_rho,
        &eval.objective.displacements,
        eval.objective.compliance,
        0.65,
        1e-8,
        GoalRefinementOptions3::default(),
        GoodhartGuardOptions3::default(),
        &mut cancel_ctrl,
        build_cantilever,
    );
    assert!(matches!(
        cancelled,
        Err(GoalRefinementError3::Evaluation(EvaluationStop::Cancelled))
    ));
    assert_eq!(study.operator().scales(), scales_before);
}
