//! 3-D elasticity marquee pipeline on raw SDFs with zero body-fitted remeshing,
//! 3-D topology/thickness witnesses, and Addendum Proposal D's Goodhart endpoint
//! falsification guard (bead `frankensim-5k88`).
//!
//! Composition:
//! - Background octree + CutFEM vector elasticity (`AdaptiveElasticity3`), built
//!   on the raw implicit SDF (`CutSdf3`) and refined strictly via octree splits
//!   (`mesh_rebuilds == 0`, zero body-fitted remeshing).
//! - Filtered SIMP + Heaviside projection + DWR-driven adaptive continuation
//!   (`controlled_adaptive_sdf3_continuation`) with runtime FD gradient checks
//!   at every stage baseline.
//! - 3-D topology and medial-axis-class thickness witness oracles
//!   (`compute_design_witness3`) over the exact active-cell face adjacency graph
//!   (`Sdf3Elasticity::filter_edges`), valid on both uniform and graded octrees.
//! - Proposal D Goodhart guard (`evaluate_goodhart_guard3`): every optimization
//!   endpoint is auto-treated as an adversarial candidate before promotion:
//!   (a) re-solve at one refinement rung higher via real DWR two-grid enrichment
//!       and check compliance discrepancy against the declared bound;
//!   (b) test `N` seeded feasible density perturbations (each volume-restored
//!       to the exact volume cap) and refuse if any perturbation improves
//!       compliance beyond tolerance;
//!   (c) run topology/thickness witness oracles on BOTH the endpoint AND every
//!       perturbed design.
//! - Honest evidence grading: skipping escalation or failing any falsifier caps
//!   evidence at [`GoodhartEvidenceGrade3::Estimated`]. Passing escalation earns
//!   [`GoodhartEvidenceGrade3::EscalatedNumericalEstimate`], which remains
//!   explicitly numerical and never claims physical validation or global
//!   optimality.
#![deny(unsafe_code)]

use core::fmt::Write as _;
use std::collections::VecDeque;
use std::ops::ControlFlow;

use fs_blake3::hash_domain;
use fs_cutfem::octree3::Octree3;

use crate::continuation::ContinuationTermination;
use crate::pipeline::{LoadCase, SimpParams};
use crate::sdf3::adaptive_continuation::{
    AdaptiveContinuationOptions3, AdaptiveContinuationReport3,
    controlled_adaptive_sdf3_continuation,
};
use crate::sdf3::{AdaptiveSdf3Elasticity, CutDensityStudy3, Sdf3Elasticity};
use crate::sdf3_goal::{ComplianceRefinement3, GoalReferenceLoad3, GoalRefinementError3};
use crate::{EvaluationStop, SolveControl};

/// Schema version for 3-D elasticity marquee JSONL records and replay receipts.
pub const MARQUEE_ELASTICITY_3D_SCHEMA_VERSION: u32 = 1;

/// Maximum deterministic perturbation samples admitted by one Goodhart guard run.
pub const MAX_GOODHART_PERTURBATION_SAMPLES: usize = 64;

/// 3-D topology and medial-axis-class thickness witness over active CutFEM cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DesignWitness3 {
    /// Solid-classification threshold applied to projected densities.
    pub threshold: f64,
    /// Number of active cells classified solid (`projected_rho > threshold`).
    pub solid_cells: usize,
    /// Number of face-connected solid components on the active-cell graph.
    pub solid_components: usize,
    /// Minimum local feature thickness in active cells across solid components.
    ///
    /// Derived from the exact BFS graph distance transform from void cells
    /// (`dist(void) = 0`, adjacent solid = `1`, deeper interior = `2, ...`):
    /// each solid component's inscribed radius is `max_dist`, yielding
    /// `2 * min_radius - 1` (so a 1-cell thin strut reports `1`, a 3-cell
    /// slab reports `3`, and an empty solid reports `0`). When no void cell
    /// exists, boundary cells (degree `< 6`) seed distance `1` so a solid
    /// connected block reports at least `1`.
    pub min_feature_cells: usize,
    /// Maximum interior graph distance across all solid cells.
    pub max_interior_depth: usize,
}

/// Compute 3-D topology and thickness witnesses over the operator's active-cell
/// face-adjacency graph (`Sdf3Elasticity::filter_edges`).
///
/// Deterministic and independent of hash-map randomization; works identically on
/// uniform Cartesian grids and graded adaptive octrees.
///
/// # Errors
/// Returns [`EvaluationStop::Breakdown`] if `projected_rho` length mismatches
/// `operator.cells()`, contains non-finite values, or `threshold` is invalid.
pub fn compute_design_witness3<O: Sdf3Elasticity>(
    operator: &O,
    projected_rho: &[f64],
    threshold: f64,
) -> Result<DesignWitness3, EvaluationStop> {
    let n = operator.cells();
    if n == 0
        || projected_rho.len() != n
        || !threshold.is_finite()
        || !(0.0..1.0).contains(&threshold)
        || projected_rho.iter().any(|r| !r.is_finite())
    {
        return Err(EvaluationStop::Breakdown {
            stage: "sdf3-witness-invalid-input",
        });
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, v, _) in operator.filter_edges() {
        if u < n && v < n && u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    for neighbors in &mut adj {
        neighbors.sort_unstable();
        neighbors.dedup();
    }

    let solid: Vec<bool> = projected_rho.iter().map(|&r| r > threshold).collect();
    let solid_cells = solid.iter().filter(|&&s| s).count();
    if solid_cells == 0 {
        return Ok(DesignWitness3 {
            threshold,
            solid_cells: 0,
            solid_components: 0,
            min_feature_cells: 0,
            max_interior_depth: 0,
        });
    }

    // BFS distance transform from void cells (dist = 0), or from outer boundary
    // cells (dist = 1) when every active cell is classified solid.
    let mut dist = vec![usize::MAX; n];
    let mut queue = VecDeque::new();
    let has_void = solid_cells < n;
    if has_void {
        for (i, &is_solid) in solid.iter().enumerate() {
            if !is_solid {
                dist[i] = 0;
                queue.push_back(i);
            }
        }
    } else {
        for (i, neighbors) in adj.iter().enumerate() {
            if neighbors.len() < 6 {
                dist[i] = 1;
                queue.push_back(i);
            }
        }
        if queue.is_empty() {
            // Completely periodic/closed graph fallback.
            for d in &mut dist {
                *d = 1;
            }
        }
    }

    while let Some(u) = queue.pop_front() {
        let next_d = dist[u].saturating_add(1);
        for &v in &adj[u] {
            if dist[v] == usize::MAX {
                dist[v] = next_d;
                queue.push_back(v);
            }
        }
    }

    // Connected components over solid cells and per-component maximal depth.
    let mut seen = vec![false; n];
    let mut solid_components = 0usize;
    let mut min_component_radius = usize::MAX;
    let mut max_interior_depth = 0usize;

    for start in 0..n {
        if seen[start] || !solid[start] {
            continue;
        }
        solid_components += 1;
        let mut comp_radius = 0usize;
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(u) = stack.pop() {
            let d = if dist[u] == usize::MAX { 1 } else { dist[u] };
            comp_radius = comp_radius.max(d);
            max_interior_depth = max_interior_depth.max(d);
            for &v in &adj[u] {
                if !seen[v] && solid[v] {
                    seen[v] = true;
                    stack.push(v);
                }
            }
        }
        min_component_radius = min_component_radius.min(comp_radius);
    }

    let min_feature_cells = if min_component_radius == usize::MAX || min_component_radius == 0 {
        0
    } else {
        min_component_radius.saturating_mul(2).saturating_sub(1)
    };

    Ok(DesignWitness3 {
        threshold,
        solid_cells,
        solid_components,
        min_feature_cells,
        max_interior_depth,
    })
}

/// Configuration for Addendum Proposal D's Goodhart endpoint falsification guard.
#[derive(Debug, Clone, Copy)]
pub struct GoodhartGuardOptions3 {
    /// Whether to run the escalated falsification battery. Setting `false`
    /// caps the emitted evidence grade at [`GoodhartEvidenceGrade3::Estimated`].
    pub enable_escalation: bool,
    /// Deterministic PRNG seed for delta-perturbation trials.
    pub seed: u64,
    /// Number of seeded feasible density perturbations to test (`1..=64`).
    pub perturbation_samples: usize,
    /// Maximum raw-density perturbation half-amplitude in `(0, 0.5]`.
    pub perturbation_delta: f64,
    /// Maximum allowed relative compliance improvement `(J_end - J_pert) / J_end`
    /// under any feasible perturbation. Larger improvement indicates a Goodhart
    /// or non-local-optimum endpoint and refuses promotion.
    pub max_perturbation_improvement: f64,
    /// Maximum allowed relative compliance discrepancy `|J_fine - J_coarse| / J_coarse`
    /// when re-solving the endpoint one refinement rung higher.
    pub max_rung_relative_discrepancy: f64,
    /// Solid-classification threshold for witness checks (default `0.5`).
    pub witness_threshold: f64,
    /// Maximum admitted solid connected components (default `1`).
    pub max_solid_components: usize,
    /// Minimum admitted feature thickness in active cells (default `1`).
    pub min_feature_cells: usize,
}

impl Default for GoodhartGuardOptions3 {
    fn default() -> Self {
        Self {
            enable_escalation: true,
            seed: 0x5EED_5A88_0000_0001,
            perturbation_samples: 4,
            perturbation_delta: 0.03,
            max_perturbation_improvement: 0.02,
            max_rung_relative_discrepancy: 0.25,
            witness_threshold: 0.5,
            max_solid_components: 1,
            min_feature_cells: 1,
        }
    }
}

impl GoodhartGuardOptions3 {
    fn validate(&self) -> Result<(), GoalRefinementError3> {
        if !self.enable_escalation {
            return Ok(());
        }
        if self.perturbation_samples == 0
            || self.perturbation_samples > MAX_GOODHART_PERTURBATION_SAMPLES
        {
            return Err(GoalRefinementError3::Invalid(
                "goodhart perturbation_samples must lie in 1..=64",
            ));
        }
        if !self.perturbation_delta.is_finite()
            || self.perturbation_delta <= 0.0
            || self.perturbation_delta > 0.5
        {
            return Err(GoalRefinementError3::Invalid(
                "goodhart perturbation_delta must be finite and lie in (0, 0.5]",
            ));
        }
        if !self.max_perturbation_improvement.is_finite()
            || self.max_perturbation_improvement < 0.0
        {
            return Err(GoalRefinementError3::Invalid(
                "goodhart max_perturbation_improvement must be finite and nonnegative",
            ));
        }
        if !self.max_rung_relative_discrepancy.is_finite()
            || self.max_rung_relative_discrepancy <= 0.0
        {
            return Err(GoalRefinementError3::Invalid(
                "goodhart max_rung_relative_discrepancy must be finite and positive",
            ));
        }
        if !self.witness_threshold.is_finite() || !(0.0..1.0).contains(&self.witness_threshold) {
            return Err(GoalRefinementError3::Invalid(
                "goodhart witness_threshold must be finite and lie in [0, 1)",
            ));
        }
        if self.max_solid_components == 0 {
            return Err(GoalRefinementError3::Invalid(
                "goodhart max_solid_components must be at least 1",
            ));
        }
        Ok(())
    }
}

/// Honest evidence grade for a 3-D elasticity marquee endpoint.
///
/// Mirrors the workspace no-laundering invariant: skipping escalation or failing
/// any falsifier always stays at `Estimated`. Even a passed escalated falsifier
/// records strictly numerical verification scope — never physical validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoodhartEvidenceGrade3 {
    /// Escalation was skipped or a falsifier refused promotion.
    Estimated,
    /// Passed rung-climb DWR refinement check, seeded perturbation robustness,
    /// and endpoint + perturbed-family topology/thickness witnesses.
    EscalatedNumericalEstimate,
}

impl GoodhartEvidenceGrade3 {
    /// Stable machine-readable tag for JSONL logs and receipts.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Estimated => "estimated",
            Self::EscalatedNumericalEstimate => "escalated_numerical_estimate",
        }
    }
}

/// Specific reason the Goodhart endpoint guard refused promotion.
#[derive(Debug, Clone, PartialEq)]
pub enum GoodhartRefusalReason3 {
    /// Escalation was explicitly skipped by configuration.
    EscalationSkipped,
    /// Re-solving one refinement rung higher diverged past the declared bound.
    RungDiscrepancyExceeded {
        /// Observed `|J_fine - J_coarse| / max(|J_coarse|, 1e-30)`.
        observed: f64,
        /// Configured upper bound.
        limit: f64,
    },
    /// A feasible small perturbation improved compliance past tolerance.
    PerturbationImprovedObjective {
        /// Zero-based perturbation sample index.
        sample_index: usize,
        /// Observed relative improvement `(J_end - J_pert) / J_end`.
        relative_improvement: f64,
        /// Configured tolerance.
        limit: f64,
    },
    /// The endpoint itself violated topology or minimum-feature witness bounds.
    EndpointWitnessFailed {
        /// Observed endpoint witness.
        witness: DesignWitness3,
    },
    /// One perturbed family member violated topology or thickness witness bounds.
    PerturbedWitnessFailed {
        /// Zero-based perturbation sample index.
        sample_index: usize,
        /// Observed perturbed witness.
        witness: DesignWitness3,
    },
}

/// Pass/refuse verdict from the Proposal D Goodhart guard.
#[derive(Debug, Clone, PartialEq)]
pub enum GoodhartVerdict3 {
    /// All escalated falsifiers passed.
    Passed,
    /// Promotion refused; every collected reason is retained in order.
    Refused(Vec<GoodhartRefusalReason3>),
}

impl GoodhartVerdict3 {
    /// True iff all escalated falsifiers passed.
    #[must_use]
    pub fn passed(&self) -> bool {
        matches!(self, Self::Passed)
    }
}

/// Result of one seeded feasible perturbation probe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoodhartPerturbationSample3 {
    /// Zero-based sample index.
    pub index: usize,
    /// Evaluated weighted compliance of the feasible perturbed design.
    pub compliance: f64,
    /// Volume fraction of the feasible perturbed design.
    pub volume_fraction: f64,
    /// Positive when the perturbed design beat the endpoint.
    pub relative_improvement: f64,
    /// Topology and thickness witness of the perturbed design.
    pub witness: DesignWitness3,
}

/// Complete Proposal D Goodhart falsification report for an optimization endpoint.
#[derive(Debug, Clone)]
pub struct GoodhartReport3 {
    /// Final verdict (Pass or Refused with concrete reasons).
    pub verdict: GoodhartVerdict3,
    /// Honest evidence grade (never promoted past `Estimated` on skip/refusal).
    pub evidence_grade: GoodhartEvidenceGrade3,
    /// Endpoint compliance evaluated on the accepted grid.
    pub endpoint_compliance: f64,
    /// Enriched compliance from one refinement rung higher (when escalated).
    pub rung_fine_compliance: Option<f64>,
    /// Relative discrepancy `|J_fine - J_coarse| / max(|J_coarse|, 1e-30)`.
    pub rung_relative_discrepancy: Option<f64>,
    /// Full DWR enrichment estimate from the rung-climb check (when escalated).
    pub rung_estimate: Option<ComplianceRefinement3>,
    /// Endpoint topology/thickness witness.
    pub endpoint_witness: DesignWitness3,
    /// All evaluated feasible perturbation probes.
    pub perturbations: Vec<GoodhartPerturbationSample3>,
    /// Largest relative compliance improvement observed across perturbations.
    pub max_observed_perturbation_improvement: f64,
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn splitmix64_unit_signed(state: &mut u64) -> f64 {
    // 53-bit uniform mantissa mapped cleanly into [-1.0, 1.0].
    let bits = splitmix64_next(state) >> 11;
    #[allow(clippy::cast_precision_loss)]
    let u01 = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u01 - 1.0
}

fn witness_passes(w: DesignWitness3, opts: GoodhartGuardOptions3) -> bool {
    w.solid_cells > 0
        && w.solid_components <= opts.max_solid_components
        && w.min_feature_cells >= opts.min_feature_cells
}

/// Evaluate Addendum Proposal D's Goodhart endpoint falsification battery on an
/// accepted 3-D CutFEM elasticity design.
///
/// Restores `study`'s incoming operator stiffness scales before returning on
/// every path (pass, refusal, cancellation, or error).
///
/// # Errors
/// Returns [`GoalRefinementError3`] if configuration is invalid, the operator
/// does not match `tree`, cancellation fires, or a real physics solve fails.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_goodhart_guard3<O: AdaptiveSdf3Elasticity>(
    study: &mut CutDensityStudy3<O>,
    tree: &Octree3,
    loads: &[GoalReferenceLoad3<'_>],
    endpoint_rho: &[f64],
    endpoint_projected: &[f64],
    endpoint_displacements: &[Vec<f64>],
    endpoint_compliance: f64,
    volume_cap: f64,
    volume_tolerance: f64,
    enrichment_options: crate::sdf3_goal::GoalRefinementOptions3,
    guard_options: GoodhartGuardOptions3,
    control: &mut SolveControl<'_>,
    mut build: impl FnMut(&Octree3, &mut dyn FnMut() -> ControlFlow<()>) -> Result<O, GoalRefinementError3>,
) -> Result<GoodhartReport3, GoalRefinementError3> {
    control.checkpoint("sdf3-goodhart-start")?;
    guard_options.validate()?;
    if !endpoint_compliance.is_finite() || endpoint_compliance <= 0.0 {
        return Err(GoalRefinementError3::Invalid(
            "goodhart endpoint_compliance must be finite and positive",
        ));
    }
    if endpoint_rho.len() != study.cells() || endpoint_projected.len() != study.cells() {
        return Err(GoalRefinementError3::Invalid(
            "goodhart endpoint density length mismatches active cells",
        ));
    }

    let endpoint_witness = compute_design_witness3(
        study.operator(),
        endpoint_projected,
        guard_options.witness_threshold,
    )?;

    if !guard_options.enable_escalation {
        return Ok(GoodhartReport3 {
            verdict: GoodhartVerdict3::Refused(vec![GoodhartRefusalReason3::EscalationSkipped]),
            evidence_grade: GoodhartEvidenceGrade3::Estimated,
            endpoint_compliance,
            rung_fine_compliance: None,
            rung_relative_discrepancy: None,
            rung_estimate: None,
            endpoint_witness,
            perturbations: Vec::new(),
            max_observed_perturbation_improvement: 0.0,
        });
    }

    let saved_scales = study.operator().scales().to_vec();
    let result = (|| -> Result<GoodhartReport3, GoalRefinementError3> {
        let mut refusals = Vec::new();
        if !witness_passes(endpoint_witness, guard_options) {
            refusals.push(GoodhartRefusalReason3::EndpointWitnessFailed {
                witness: endpoint_witness,
            });
        }

        // (a) Rung-climb check: refine every active leaf by one octree level
        // and evaluate real two-grid CutFEM compliance enrichment.
        let mut stopped = false;
        let probe_tree = tree.refined(study.operator().adaptive().leaves(), || {
            match control.checkpoint("sdf3-goodhart-rung-tree") {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => {
                    stopped = true;
                    ControlFlow::Break(())
                }
            }
        })?;
        if stopped {
            return Err(EvaluationStop::Cancelled.into());
        }
        let mut build_stopped = false;
        let probe_op = build(&probe_tree, &mut || {
            match control.checkpoint("sdf3-goodhart-rung-geometry") {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => {
                    build_stopped = true;
                    ControlFlow::Break(())
                }
            }
        })?;
        if build_stopped {
            return Err(EvaluationStop::Cancelled.into());
        }

        let rung_estimate = if study.has_material_body_load() {
            study.estimate_reference_compliance_enrichment_with_occupancy_and_coarse_levels(
                probe_op.into_adaptive(),
                &[],
                loads,
                endpoint_displacements,
                endpoint_projected,
                enrichment_options,
                control,
            )?
        } else {
            study.estimate_reference_compliance_enrichment_with_coarse_levels(
                probe_op.into_adaptive(),
                &[],
                loads,
                endpoint_displacements,
                enrichment_options,
                control,
            )?
        };
        let rung_rel = (rung_estimate.fine_value - rung_estimate.coarse_value).abs()
            / rung_estimate.coarse_value.abs().max(1.0e-30);
        if !rung_rel.is_finite() || rung_rel > guard_options.max_rung_relative_discrepancy {
            refusals.push(GoodhartRefusalReason3::RungDiscrepancyExceeded {
                observed: rung_rel,
                limit: guard_options.max_rung_relative_discrepancy,
            });
        }

        // (b) & (c) Seeded feasible perturbation robustness + perturbed witnesses.
        let mut assembled_forces = Vec::with_capacity(loads.len());
        for load in loads {
            control.checkpoint("sdf3-goodhart-perturbation-load")?;
            let mut load_stopped = false;
            let force = study.operator().adaptive().reference_load(load.load, || {
                match control.checkpoint("sdf3-goodhart-perturbation-load") {
                    Ok(()) => ControlFlow::Continue(()),
                    Err(_) => {
                        load_stopped = true;
                        ControlFlow::Break(())
                    }
                }
            })?;
            if load_stopped {
                return Err(EvaluationStop::Cancelled.into());
            }
            assembled_forces.push(force);
        }
        let nodal_loads: Vec<LoadCase<'_>> = loads
            .iter()
            .zip(&assembled_forces)
            .map(|(load, force)| LoadCase {
                force,
                weight: load.weight,
            })
            .collect();

        let mut rng_state = guard_options.seed ^ 0xA5A5_5A5A_1234_5678;
        let mut perturbations = Vec::with_capacity(guard_options.perturbation_samples);
        let mut max_improvement = 0.0_f64;

        for sample_index in 0..guard_options.perturbation_samples {
            control.checkpoint("sdf3-goodhart-perturbation")?;
            let raw_perturbed: Vec<f64> = endpoint_rho
                .iter()
                .map(|&r| {
                    let jitter = splitmix64_unit_signed(&mut rng_state) * guard_options.perturbation_delta;
                    (r + jitter).clamp(1.0e-3, 1.0)
                })
                .collect();
            let feasible = study.feasible_start(
                &raw_perturbed,
                volume_cap,
                volume_tolerance.max(1.0e-9),
                control,
            )?;
            let eval = study.evaluate(&feasible, &nodal_loads, control)?;
            let pert_witness = compute_design_witness3(
                study.operator(),
                &eval.projected_rho,
                guard_options.witness_threshold,
            )?;
            let rel_imp =
                (endpoint_compliance - eval.objective.compliance) / endpoint_compliance.max(1.0e-30);
            if rel_imp > max_improvement {
                max_improvement = rel_imp;
            }
            if rel_imp > guard_options.max_perturbation_improvement {
                refusals.push(GoodhartRefusalReason3::PerturbationImprovedObjective {
                    sample_index,
                    relative_improvement: rel_imp,
                    limit: guard_options.max_perturbation_improvement,
                });
            }
            if !witness_passes(pert_witness, guard_options) {
                refusals.push(GoodhartRefusalReason3::PerturbedWitnessFailed {
                    sample_index,
                    witness: pert_witness,
                });
            }
            perturbations.push(GoodhartPerturbationSample3 {
                index: sample_index,
                compliance: eval.objective.compliance,
                volume_fraction: eval.volume_fraction,
                relative_improvement: rel_imp,
                witness: pert_witness,
            });
        }

        let (verdict, evidence_grade) = if refusals.is_empty() {
            (
                GoodhartVerdict3::Passed,
                GoodhartEvidenceGrade3::EscalatedNumericalEstimate,
            )
        } else {
            (
                GoodhartVerdict3::Refused(refusals),
                GoodhartEvidenceGrade3::Estimated,
            )
        };

        Ok(GoodhartReport3 {
            verdict,
            evidence_grade,
            endpoint_compliance,
            rung_fine_compliance: Some(rung_estimate.fine_value),
            rung_relative_discrepancy: Some(rung_rel),
            rung_estimate: Some(rung_estimate),
            endpoint_witness,
            perturbations,
            max_observed_perturbation_improvement: max_improvement,
        })
    })();

    // Always restore incoming scales so Goodhart probes never pollute the
    // accepted design's operator state.
    let _ = study.operator.set_scales(&saved_scales);
    result
}

/// Complete configuration for the 3-D elasticity marquee pipeline.
#[derive(Debug, Clone, Copy)]
pub struct ElasticityMarqueeConfig3 {
    /// Adaptive DWR continuation options (OC, gradient check, enrichment, marking).
    pub continuation: AdaptiveContinuationOptions3,
    /// Proposal D Goodhart endpoint falsification guard options.
    pub goodhart: GoodhartGuardOptions3,
}

impl Default for ElasticityMarqueeConfig3 {
    fn default() -> Self {
        Self {
            continuation: AdaptiveContinuationOptions3::default(),
            goodhart: GoodhartGuardOptions3::default(),
        }
    }
}

/// Per-stage telemetry row retained for structured JSONL logs and replay receipts.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticityMarqueeStageSummary3 {
    /// Zero-based continuation stage index.
    pub stage: usize,
    /// SIMP penalization exponent.
    pub penal: f64,
    /// Heaviside sharpness beta.
    pub beta: f64,
    /// Baseline weighted compliance at stage start.
    pub start_compliance: f64,
    /// Accepted weighted compliance at stage end.
    pub end_compliance: f64,
    /// Accepted physical volume fraction at stage end.
    pub volume_fraction: f64,
    /// Worst relative compliance gradient-check residual at stage start.
    pub max_gradient_relative_error: f64,
    /// Whether the runtime FD gradient check passed at stage start.
    pub gradient_passed: bool,
    /// Number of octree background splits installed before this stage (0 for stage 0).
    pub background_splits: usize,
    /// Body-fitted mesh rebuild count (structurally 0 for the marquee path).
    pub mesh_rebuilds: usize,
}

/// End-to-end report from [`run_elasticity_marquee3`].
#[derive(Debug, Clone)]
pub struct ElasticityMarqueeReport3 {
    /// Underlying adaptive continuation report.
    pub adaptive: AdaptiveContinuationReport3,
    /// Structured per-stage summaries.
    pub stage_summaries: Vec<ElasticityMarqueeStageSummary3>,
    /// Structural count of body-fitted mesh rebuilds (always 0).
    pub total_mesh_rebuilds: usize,
    /// Total background octree leaf splits across all installed refinements.
    pub total_background_splits: usize,
    /// Proposal D Goodhart falsification report (present when continuation
    /// finished with an accepted endpoint).
    pub goodhart: Option<GoodhartReport3>,
    /// Honest evidence grade of the returned endpoint.
    pub evidence_grade: GoodhartEvidenceGrade3,
    /// Deterministic BLAKE3 semantic receipt over stage metrics, endpoint state,
    /// zero-remesh accounting, and Goodhart verdict.
    pub semantic_receipt: [u8; 32],
}

impl ElasticityMarqueeReport3 {
    /// Recompute the BLAKE3 semantic receipt purely from retained report fields
    /// (artifact-only replay verification).
    #[must_use]
    pub fn recompute_receipt(&self) -> [u8; 32] {
        compute_marquee_receipt(
            &self.stage_summaries,
            self.total_mesh_rebuilds,
            self.total_background_splits,
            self.adaptive.continuation.last.as_ref().map(|r| r.rho.as_slice()),
            self.goodhart.as_ref(),
            self.evidence_grade,
        )
    }

    /// True iff the stored semantic receipt matches independent recomputation.
    #[must_use]
    pub fn verify_replay_receipt(&self) -> bool {
        self.semantic_receipt == self.recompute_receipt()
    }

    /// Emit bounded, deterministic, schema-versioned JSONL telemetry covering
    /// every continuation stage, zero-remesh count, Goodhart verdict, evidence
    /// grade, and semantic receipt hash.
    #[must_use]
    pub fn format_jsonl(&self) -> String {
        let mut out = String::with_capacity(1_024);
        for s in &self.stage_summaries {
            let _ = writeln!(
                out,
                "{{\"schema_version\":{MARQUEE_ELASTICITY_3D_SCHEMA_VERSION},\"event\":\"stage\",\"stage\":{},\"penal\":{:.6},\"beta\":{:.6},\"start_compliance\":{:.12e},\"end_compliance\":{:.12e},\"volume\":{:.12e},\"gradient_rel_err\":{:.6e},\"gradient_passed\":{},\"background_splits\":{},\"mesh_rebuilds\":{}}}",
                s.stage,
                s.penal,
                s.beta,
                s.start_compliance,
                s.end_compliance,
                s.volume_fraction,
                s.max_gradient_relative_error,
                s.gradient_passed,
                s.background_splits,
                s.mesh_rebuilds,
            );
        }
        let receipt_hex = hex32(&self.semantic_receipt);
        let (goodhart_passed, rung_rel, pert_imp, comps, min_feat) = match &self.goodhart {
            Some(g) => (
                g.verdict.passed(),
                g.rung_relative_discrepancy.unwrap_or(-1.0),
                g.max_observed_perturbation_improvement,
                g.endpoint_witness.solid_components,
                g.endpoint_witness.min_feature_cells,
            ),
            None => (false, -1.0, 0.0, 0, 0),
        };
        let _ = writeln!(
            out,
            "{{\"schema_version\":{MARQUEE_ELASTICITY_3D_SCHEMA_VERSION},\"event\":\"summary\",\"total_mesh_rebuilds\":{},\"total_background_splits\":{},\"goodhart_passed\":{},\"rung_rel_discrepancy\":{:.6e},\"max_perturbation_improvement\":{:.6e},\"solid_components\":{},\"min_feature_cells\":{},\"evidence_grade\":\"{}\",\"claims\":{{\"physical_validation\":false,\"global_optimum\":false,\"remesh_free\":true}},\"semantic_receipt\":\"{receipt_hex}\"}}",
            self.total_mesh_rebuilds,
            self.total_background_splits,
            goodhart_passed,
            rung_rel,
            pert_imp,
            comps,
            min_feat,
            self.evidence_grade.tag(),
        );
        out
    }
}

/// Run the full 3-D raw-SDF CutFEM elasticity marquee pipeline:
/// adaptive DWR continuation with zero body-fitted remeshing followed by
/// Proposal D's Goodhart endpoint falsification guard.
///
/// # Errors
/// Returns [`GoalRefinementError3`] if Goodhart configuration is invalid or the
/// Goodhart falsification pass stops due to cancellation or solver failure.
#[allow(clippy::too_many_arguments)]
pub fn run_elasticity_marquee3<O: AdaptiveSdf3Elasticity>(
    study: &mut CutDensityStudy3<O>,
    tree: &mut Octree3,
    loads: &[GoalReferenceLoad3<'_>],
    rho0: &[f64],
    schedule: &[SimpParams],
    config: ElasticityMarqueeConfig3,
    control: &mut SolveControl<'_>,
    mut build: impl FnMut(&Octree3, &mut dyn FnMut() -> ControlFlow<()>) -> Result<O, GoalRefinementError3>,
) -> Result<ElasticityMarqueeReport3, GoalRefinementError3> {
    config.goodhart.validate()?;

    let adaptive = controlled_adaptive_sdf3_continuation(
        study,
        tree,
        loads,
        rho0,
        schedule,
        config.continuation,
        control,
        &mut build,
    );

    let mut stage_summaries = Vec::with_capacity(adaptive.continuation.stages.len());
    let mut total_background_splits = 0usize;
    for stage_rep in &adaptive.continuation.stages {
        let start_c = stage_rep.history.first().map_or(0.0, |h| h.compliance);
        let end_c = stage_rep.history.last().map_or(0.0, |h| h.compliance);
        let vol = stage_rep.history.last().map_or(0.0, |h| h.volume_fraction);
        let (grad_err, grad_ok) = match &stage_rep.gradient_check {
            Some(gc) => {
                let worst = gc
                    .probes
                    .iter()
                    .map(|p| p.compliance_relative_error)
                    .fold(0.0_f64, f64::max);
                (worst, gc.passed())
            }
            None => (0.0, false),
        };
        let stage_splits = adaptive
            .refinements
            .iter()
            .find(|r| r.destination_stage == stage_rep.stage && r.installed)
            .map_or(0, |r| r.marking.marked.len());
        total_background_splits += stage_splits;

        stage_summaries.push(ElasticityMarqueeStageSummary3 {
            stage: stage_rep.stage,
            penal: stage_rep.params.penal,
            beta: stage_rep.params.beta,
            start_compliance: start_c,
            end_compliance: end_c,
            volume_fraction: vol,
            max_gradient_relative_error: grad_err,
            gradient_passed: grad_ok,
            background_splits: stage_splits,
            mesh_rebuilds: 0,
        });
    }

    let (goodhart, evidence_grade) = if adaptive.continuation.termination
        == ContinuationTermination::ScheduleComplete
        && let Some(last) = adaptive.continuation.last.as_ref()
        && let Some(final_row) = last.history.last()
    {
        let report = evaluate_goodhart_guard3(
            study,
            tree,
            loads,
            &last.rho,
            &last.projected_rho,
            &last.displacements,
            final_row.compliance,
            config.continuation.optimization.volume_fraction,
            config.continuation.optimization.volume_tolerance,
            config.continuation.enrichment,
            config.goodhart,
            control,
            &mut build,
        )?;
        let grade = report.evidence_grade;
        (Some(report), grade)
    } else {
        (None, GoodhartEvidenceGrade3::Estimated)
    };

    let total_mesh_rebuilds = 0;
    let semantic_receipt = compute_marquee_receipt(
        &stage_summaries,
        total_mesh_rebuilds,
        total_background_splits,
        adaptive.continuation.last.as_ref().map(|r| r.rho.as_slice()),
        goodhart.as_ref(),
        evidence_grade,
    );

    Ok(ElasticityMarqueeReport3 {
        adaptive,
        stage_summaries,
        total_mesh_rebuilds,
        total_background_splits,
        goodhart,
        evidence_grade,
        semantic_receipt,
    })
}

fn push_f64(buf: &mut Vec<u8>, v: f64) {
    let canonical = if v == 0.0 { 0.0_f64 } else { v };
    buf.extend_from_slice(&canonical.to_bits().to_le_bytes());
}

fn compute_marquee_receipt(
    stages: &[ElasticityMarqueeStageSummary3],
    mesh_rebuilds: usize,
    background_splits: usize,
    final_rho: Option<&[f64]>,
    goodhart: Option<&GoodhartReport3>,
    grade: GoodhartEvidenceGrade3,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(&MARQUEE_ELASTICITY_3D_SCHEMA_VERSION.to_le_bytes());
    buf.extend_from_slice(&(mesh_rebuilds as u64).to_le_bytes());
    buf.extend_from_slice(&(background_splits as u64).to_le_bytes());
    buf.extend_from_slice(&(stages.len() as u64).to_le_bytes());
    for s in stages {
        buf.extend_from_slice(&(s.stage as u64).to_le_bytes());
        push_f64(&mut buf, s.penal);
        push_f64(&mut buf, s.beta);
        push_f64(&mut buf, s.start_compliance);
        push_f64(&mut buf, s.end_compliance);
        push_f64(&mut buf, s.volume_fraction);
        push_f64(&mut buf, s.max_gradient_relative_error);
        buf.push(u8::from(s.gradient_passed));
        buf.extend_from_slice(&(s.background_splits as u64).to_le_bytes());
        buf.extend_from_slice(&(s.mesh_rebuilds as u64).to_le_bytes());
    }
    if let Some(rho) = final_rho {
        buf.extend_from_slice(&(rho.len() as u64).to_le_bytes());
        for &r in rho {
            push_f64(&mut buf, r);
        }
    } else {
        buf.extend_from_slice(&0_u64.to_le_bytes());
    }
    match goodhart {
        None => buf.push(0),
        Some(g) => {
            buf.push(1);
            buf.push(u8::from(g.verdict.passed()));
            push_f64(&mut buf, g.endpoint_compliance);
            push_f64(&mut buf, g.rung_fine_compliance.unwrap_or(-1.0));
            push_f64(&mut buf, g.rung_relative_discrepancy.unwrap_or(-1.0));
            push_f64(&mut buf, g.max_observed_perturbation_improvement);
            buf.extend_from_slice(&(g.endpoint_witness.solid_cells as u64).to_le_bytes());
            buf.extend_from_slice(&(g.endpoint_witness.solid_components as u64).to_le_bytes());
            buf.extend_from_slice(&(g.endpoint_witness.min_feature_cells as u64).to_le_bytes());
            buf.extend_from_slice(&(g.perturbations.len() as u64).to_le_bytes());
            for p in &g.perturbations {
                push_f64(&mut buf, p.compliance);
                push_f64(&mut buf, p.volume_fraction);
                buf.extend_from_slice(&(p.witness.solid_components as u64).to_le_bytes());
                buf.extend_from_slice(&(p.witness.min_feature_cells as u64).to_le_bytes());
            }
        }
    }
    buf.extend_from_slice(grade.tag().as_bytes());
    *hash_domain("org.frankensim.fs-topopt.sdf3-marquee-elasticity.v1", &buf).as_bytes()
}

fn hex32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}
