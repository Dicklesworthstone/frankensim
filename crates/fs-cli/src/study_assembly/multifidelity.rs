//! Live coarse-to-fine multifidelity candidate pruning with real `Cx`
//! cancellation, constraint early-out, audit verification, counted solver work
//! (steps & unknowns), mid-race interrupt/resume, and `compare` support
//! (bead `frankensim-rc-1109-root-3gc12.29.13`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::ContentHash;
use fs_dfo::neldermead::state::{NelderMeadConfig, NelderMeadState, NelderMeadStop};
use fs_evidence::uncertainty::RequirementRelation;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_fsim::codec::{AdmittedAssembly, AssemblyAnalysisMode};
use fs_ledger::Ledger;
use fs_scenario::assembly::draft::{ProbeKind, StepPolicy, TimeHistory};

use crate::assembly_run::StudyEvalOutcome;
use crate::assembly_run::budget::BudgetEvalOut;
use crate::assembly_run::report::{EntitySample, plan_step_s};
use crate::json_read::JsonValue;
use crate::report::open_export_ledger;
use crate::{CommandOutput, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string};

use super::engine::{
    BudgetSummary, DesignCheckpoint, DesignIterate, DesignRunOutcome, DfoReplayEntry,
    discrete_combo, generate_doe_lhs_points,
};
use super::eval::{
    DesignEvalPoint, ResolutionEvalOutcome, ResolutionOverride, apply_resolution_override,
    constraint_residual, estimate_zero_crossing_frequency, evaluate_design_at_resolution,
    evaluate_optimum_verdict_table, scalarize_objective,
};
use super::goodhart::evaluate_design_goodhart;
use super::spec::{
    AdmittedStudy, ConstraintSpec, Failure, ObjectiveSense, ObjectiveSpec, OptimizerMethod,
    ProbeStatistic, Result,
};
use super::{DRIVER, MAX_ARTIFACT_BYTES, RECEIPT_KIND};

pub(crate) const MULTIFIDELITY_RACE_SCHEMA: &str = "frankensim.cli.study-multifidelity-race.v1";
pub(crate) const MULTIFIDELITY_RACE_KIND: &str = "study-multifidelity-race";
pub(crate) const MULTIFIDELITY_SOLVER_NAME: &str = "multifidelity-race";

/// CLI options governing live multifidelity pruning on `frankensim study`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PruneOptions {
    /// Enable live coarse-to-fine candidate cancellation via `Cx`.
    pub(crate) enabled: bool,
    /// Audit mode: after cancelling losing candidates, also finish every
    /// cancelled candidate at fine resolution and report any that would have won.
    pub(crate) audit: bool,
}

impl PruneOptions {
    #[must_use]
    pub(crate) const fn mode_label(self) -> &'static str {
        if !self.enabled {
            "exhaustive"
        } else if self.audit {
            "multifidelity-audit"
        } else {
            "multifidelity"
        }
    }
}

/// One resolution level in a detected study fidelity ladder.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ResolutionRung {
    pub(crate) index: usize,
    pub(crate) label: String,
    pub(crate) override_spec: ResolutionOverride,
    pub(crate) expected_steps: u64,
    pub(crate) expected_unknowns: u64,
    pub(crate) is_fine: bool,
}

/// Detected resolution ladder for an admitted assembly study.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ResolutionLadder {
    pub(crate) axis: String,
    pub(crate) rungs: Vec<ResolutionRung>,
}

impl ResolutionLadder {
    /// Detect a physically coarsenable resolution ladder (voxel grid and/or
    /// fixed transient time step) directly from the admitted assembly's draft.
    /// Every coarse rung is admission-checked via `DraftAssembly::admit`.
    #[must_use]
    pub(super) fn detect(study: &AdmittedStudy) -> Option<Self> {
        let inp = study.base_assembly.draft.input();
        let fine_dt = plan_step_s(&inp.time_plan);
        let horizon = inp.time_plan.horizon.value;
        let fine_steps = fine_dt
            .filter(|&dt| dt > 0.0 && horizon.is_finite() && horizon > 0.0)
            .map(|dt| (horizon / dt).round().max(1.0) as u64)
            .unwrap_or(1);

        // 1. Voxel CHT spatial grid (+ optional backward-euler coarse dt).
        let mut nx = None;
        let mut ny_f = None;
        let mut ny_s = None;
        let mut nz = None;
        for src in &inp.sources {
            if let TimeHistory::Constant(q) = &src.history {
                let v = q.value;
                if v.is_finite() && v >= 1.0 && (v - v.round()).abs() <= 1e-9 {
                    let n = v.round() as usize;
                    let port_name = match &src.target {
                        fs_scenario::assembly::draft::SourceTarget::Port { port, .. } => {
                            port.as_str()
                        }
                        _ => "",
                    };
                    match port_name {
                        "nx" => nx = Some(n),
                        "ny-fluid" => ny_f = Some(n),
                        "ny-solid" => ny_s = Some(n),
                        "nz" => nz = Some(n),
                        _ => {}
                    }
                }
            }
        }
        if let (Some(nx), Some(ny_f), Some(ny_s), Some(nz)) = (nx, ny_f, ny_s, nz)
            && nx >= 8
            && ny_f >= 2
            && ny_s >= 1
            && nz >= 6
        {
            let fine_unknowns = (nx * (ny_f + ny_s) * nz) as u64;
            let pick_dt = |min_steps: u64| -> Option<(f64, u64)> {
                let dt_f = fine_dt?;
                if study.spec.analysis != AssemblyAnalysisMode::Transient || fine_steps < min_steps
                {
                    return None;
                }
                let mut best = None;
                for mult in [5u64, 4, 3, 2] {
                    let cand_dt = dt_f * mult as f64;
                    let steps = (horizon / cand_dt).round().max(1.0) as u64;
                    if steps >= min_steps
                        && (steps as f64 * cand_dt - horizon).abs() <= 1e-6 * horizon
                    {
                        best = Some((cand_dt, steps));
                        break;
                    }
                }
                if best.is_none() {
                    let cand_dt = horizon / (min_steps as f64);
                    if cand_dt > dt_f * 1.1 {
                        best = Some((cand_dt, min_steps));
                    }
                }
                best
            };

            let r0_nx = (nx / 2).max(4);
            let r0_nyf = (ny_f / 2).max(2);
            let r0_nys = (ny_s / 2).max(1);
            let r0_nz = (nz / 2).max(3);
            let (r0_dt, r0_steps) = match pick_dt(2) {
                Some((d, s)) => (Some(d), s),
                None => (None, fine_steps),
            };
            let r0_spec = ResolutionOverride::VoxelGrid {
                nx: r0_nx,
                ny_fluid: r0_nyf,
                ny_solid: r0_nys,
                nz: r0_nz,
                dt_s: r0_dt,
            };

            let r1_nx = ((nx * 2) / 3).max(r0_nx + 1).min(nx);
            let r1_nyf = ((ny_f * 3) / 4).max(r0_nyf).min(ny_f);
            let r1_nys = r0_nys.min(ny_s);
            let r1_nz = ((nz * 2) / 3).max(r0_nz + 1).min(nz);
            let (r1_dt, r1_steps) = match pick_dt(4) {
                Some((d, s)) => (Some(d), s),
                None => (None, fine_steps),
            };
            let r1_spec = ResolutionOverride::VoxelGrid {
                nx: r1_nx,
                ny_fluid: r1_nyf,
                ny_solid: r1_nys,
                nz: r1_nz,
                dt_s: r1_dt,
            };

            let mut rungs = Vec::new();
            if apply_resolution_override(&study.base_assembly, &r0_spec).is_ok() {
                rungs.push(ResolutionRung {
                    index: rungs.len(),
                    label: format!(
                        "coarse({r0_nx}x{}x{r0_nz},steps={r0_steps})",
                        r0_nyf + r0_nys
                    ),
                    override_spec: r0_spec,
                    expected_steps: r0_steps,
                    expected_unknowns: (r0_nx * (r0_nyf + r0_nys) * r0_nz) as u64,
                    is_fine: false,
                });
            }
            if (r1_nx < nx || r1_nyf < ny_f || r1_nys < ny_s || r1_nz < nz)
                && apply_resolution_override(&study.base_assembly, &r1_spec).is_ok()
            {
                rungs.push(ResolutionRung {
                    index: rungs.len(),
                    label: format!(
                        "medium({r1_nx}x{}x{r1_nz},steps={r1_steps})",
                        r1_nyf + r1_nys
                    ),
                    override_spec: r1_spec,
                    expected_steps: r1_steps,
                    expected_unknowns: (r1_nx * (r1_nyf + r1_nys) * r1_nz) as u64,
                    is_fine: false,
                });
            }
            if !rungs.is_empty() {
                rungs.push(ResolutionRung {
                    index: rungs.len(),
                    label: format!("fine({nx}x{}x{nz},steps={fine_steps})", ny_f + ny_s),
                    override_spec: ResolutionOverride::DeclaredFine,
                    expected_steps: fine_steps,
                    expected_unknowns: fine_unknowns,
                    is_fine: true,
                });
                return Some(Self {
                    axis: "voxel-grid".to_owned(),
                    rungs,
                });
            }
        }

        // 2. Transient fixed time-step ladder.
        if study.spec.analysis == AssemblyAnalysisMode::Transient
            && let StepPolicy::Fixed { dt } = inp.time_plan.step_policy
            && fine_steps >= 32
        {
            let dt_f = dt.value;
            let uses_beat = study
                .spec
                .objective
                .as_ref()
                .is_some_and(|o| o.stat == ProbeStatistic::BeatFrequency)
                || study
                    .spec
                    .constraints
                    .iter()
                    .any(|c| c.stat == ProbeStatistic::BeatFrequency);
            let min_steps = if uses_beat { 80u64 } else { 8u64 };

            let mut chosen_mults: Vec<u64> = Vec::new();
            for mult in [8u64, 5, 4, 2] {
                let cand_dt = dt_f * mult as f64;
                let steps = (horizon / cand_dt).round() as u64;
                if steps >= min_steps
                    && (steps as f64 * cand_dt - horizon).abs() <= 1e-6 * horizon
                {
                    if chosen_mults.is_empty() {
                        chosen_mults.push(mult);
                    } else if chosen_mults.len() == 1 && mult * 2 <= chosen_mults[0] {
                        chosen_mults.push(mult);
                        break;
                    }
                }
            }
            let mut rungs = Vec::new();
            for (k, mult) in chosen_mults.into_iter().enumerate() {
                let cand_dt = dt_f * mult as f64;
                let steps = (horizon / cand_dt).round().max(1.0) as u64;
                let spec = ResolutionOverride::TimeStep { dt_s: cand_dt };
                if apply_resolution_override(&study.base_assembly, &spec).is_ok() {
                    let prefix = if k == 0 { "coarse" } else { "medium" };
                    rungs.push(ResolutionRung {
                        index: rungs.len(),
                        label: format!("{prefix}(dt={cand_dt:.4}s,steps={steps})"),
                        override_spec: spec,
                        expected_steps: steps,
                        expected_unknowns: 1,
                        is_fine: false,
                    });
                }
            }
            if !rungs.is_empty() {
                rungs.push(ResolutionRung {
                    index: rungs.len(),
                    label: format!("fine(dt={dt_f:.4}s,steps={fine_steps})"),
                    override_spec: ResolutionOverride::DeclaredFine,
                    expected_steps: fine_steps,
                    expected_unknowns: 1,
                    is_fine: true,
                });
                return Some(Self {
                    axis: "time-step".to_owned(),
                    rungs,
                });
            }
        }
        None
    }

    #[must_use]
    pub(crate) fn fine_index(&self) -> usize {
        self.rungs.len().saturating_sub(1)
    }
}

/// Exact interval propagation of `[q_lo, q_hi]` through `ObjectiveSpec`.
#[must_use]
pub(super) fn scalar_interval_for_raw(obj: &ObjectiveSpec, q_lo: f64, q_hi: f64) -> [f64; 2] {
    let lo = q_lo.min(q_hi);
    let hi = q_lo.max(q_hi);
    match obj.sense {
        ObjectiveSense::Minimize => [lo, hi],
        ObjectiveSense::Maximize => [-hi, -lo],
        ObjectiveSense::Target => {
            let t = obj.target.map_or(0.0, |v| v.value);
            let d_lo = if lo <= t && t <= hi {
                0.0
            } else {
                (lo - t).abs().min((hi - t).abs())
            };
            let d_hi = (lo - t).abs().max((hi - t).abs());
            [0.5 * d_lo * d_lo, 0.5 * d_hi * d_hi]
        }
    }
}

/// Exact interval propagation of `[c_lo, c_hi]` through a signed constraint
/// residual `g(x) <= 0` (feasible) vs `g(x) > 0` (violated).
#[must_use]
pub(super) fn violation_interval_for_raw(c: &ConstraintSpec, c_lo: f64, c_hi: f64) -> [f64; 2] {
    let lo = c_lo.min(c_hi);
    let hi = c_lo.max(c_hi);
    match c.relation {
        RequirementRelation::AtMost => [lo - c.limit.value, hi - c.limit.value],
        RequirementRelation::AtLeast => [c.limit.value - hi, c.limit.value - lo],
    }
}

/// Online calibration state for ONE scalar quantity (objective or constraint)
/// fitted purely from THIS study's own coarse/medium/fine refinements.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ScalarRefinementCal {
    /// Observed `(q_r0, q_r1_opt, q_fine_opt)` anchor measurements.
    pub(crate) anchors: Vec<(f64, Option<f64>, Option<f64>)>,
    /// Observed Richardson ratio `(q_fine - q_r1) / (q_r1 - q_r0)` (mean across fine anchors).
    pub(crate) alpha_r1_to_fine: Option<f64>,
    /// Maximum observed absolute residual `|q_fine - q_hat_r0|` across all fine points.
    pub(crate) max_resid_r0: f64,
    /// Maximum observed absolute residual `|q_fine - q_hat_r1|` across all fine points.
    pub(crate) max_resid_r1: f64,
}

impl ScalarRefinementCal {
    fn record_anchor(&mut self, q0: f64, q1: Option<f64>, q_fine: Option<f64>) {
        // Before adding the new fine anchor, measure out-of-sample residual against
        // our prior prediction so unexpected discrepancies automatically widen bounds.
        if let Some(qf) = q_fine
            && !self.anchors.is_empty()
        {
            if let Some((hat0, _)) = self.predict_from_r0(q0) {
                self.max_resid_r0 = self.max_resid_r0.max((qf - hat0).abs());
            }
            if let Some(v1) = q1
                && let Some((hat1, _)) = self.predict_from_r1(q0, v1)
            {
                self.max_resid_r1 = self.max_resid_r1.max((qf - hat1).abs());
            }
        }
        self.anchors.push((q0, q1, q_fine));
        self.recompute();
    }

    fn recompute(&mut self) {
        let mut alphas = Vec::new();
        for &(q0, q1_opt, qf_opt) in &self.anchors {
            if let (Some(q1), Some(qf)) = (q1_opt, qf_opt) {
                let d01 = q1 - q0;
                if d01.abs() > 1e-12 {
                    let a = ((qf - q1) / d01).clamp(0.0, 2.0);
                    if a.is_finite() {
                        alphas.push(a);
                    }
                }
            }
        }
        if !alphas.is_empty() {
            let sum: f64 = alphas.iter().sum();
            self.alpha_r1_to_fine = Some(sum / alphas.len() as f64);
        }
        // Recompute in-sample residuals for every fine anchor.
        for &(q0, q1_opt, qf_opt) in &self.anchors {
            let Some(qf) = qf_opt else { continue };
            if let Some((hat0, _)) = self.affine_r0_model(q0) {
                self.max_resid_r0 = self.max_resid_r0.max((qf - hat0).abs());
            }
            if let Some(q1) = q1_opt {
                let a = self.alpha_r1_to_fine.unwrap_or(0.33);
                let hat1 = q1 + a * (q1 - q0);
                self.max_resid_r1 = self.max_resid_r1.max((qf - hat1).abs());
            }
        }
    }

    /// Collect `(q0, q_fine_or_richardson)` pairs for affine bias fitting.
    fn r0_pairs(&self) -> Vec<(f64, f64, bool)> {
        let a = self.alpha_r1_to_fine.unwrap_or(1.0 / 3.0);
        let mut out = Vec::new();
        for &(q0, q1_opt, qf_opt) in &self.anchors {
            if let Some(qf) = qf_opt {
                out.push((q0, qf, true));
            } else if let Some(q1) = q1_opt {
                out.push((q0, q1 + a * (q1 - q0), false));
            }
        }
        out
    }

    /// Affine prediction `(q_hat_fine, slope)` from `q0` alone.
    fn affine_r0_model(&self, q0: f64) -> Option<(f64, f64)> {
        let pairs = self.r0_pairs();
        if pairs.is_empty() {
            return None;
        }
        if pairs.len() == 1 {
            let (x0, y0, _) = pairs[0];
            return Some((q0 + (y0 - x0), 0.0));
        }
        let n = pairs.len() as f64;
        let mx = pairs.iter().map(|(x, _, _)| *x).sum::<f64>() / n;
        let mb = pairs.iter().map(|(x, y, _)| *y - *x).sum::<f64>() / n;
        let mut num = 0.0;
        let mut den = 0.0;
        for &(x, y, _) in &pairs {
            let dx = x - mx;
            let db = (y - x) - mb;
            num += dx * db;
            den += dx * dx;
        }
        let slope = if den > 1e-24 {
            (num / den).clamp(-2.0, 2.0)
        } else {
            0.0
        };
        let b_hat = mb + slope * (q0 - mx);
        Some((q0 + b_hat, slope))
    }

    /// Predict `(q_hat, half_width)` for a candidate evaluated ONLY at Rung 0.
    #[must_use]
    pub(crate) fn predict_from_r0(&self, q0: f64) -> Option<(f64, f64)> {
        let (q_hat, slope) = self.affine_r0_model(q0)?;
        let pairs = self.r0_pairs();
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_b0 = f64::INFINITY;
        let mut max_b0 = f64::NEG_INFINITY;
        let mut max_b0_abs = 0.0_f64;
        for &(x, y, _) in &pairs {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            let b = y - x;
            min_b0 = min_b0.min(b);
            max_b0 = max_b0.max(b);
            max_b0_abs = max_b0_abs.max(b.abs());
        }
        let b0_var = if max_b0 >= min_b0 { max_b0 - min_b0 } else { 0.0 };
        let mut max_b1_abs = 0.0_f64;
        let mut max_jump01 = 0.0_f64;
        for &(a0, a1_opt, af_opt) in &self.anchors {
            if let Some(a1) = a1_opt {
                max_jump01 = max_jump01.max((a1 - a0).abs());
                if let Some(af) = af_opt {
                    max_b1_abs = max_b1_abs.max((af - a1).abs());
                }
            }
        }
        let extrap = if q0 < min_x {
            min_x - q0
        } else if q0 > max_x {
            q0 - max_x
        } else {
            0.0
        };
        let base_hw = (3.0 * self.max_resid_r0)
            .max(0.60 * b0_var)
            .max(0.50 * max_b1_abs)
            .max(0.25 * max_jump01)
            .max(0.05 * max_b0_abs)
            .max(1e-9 * (1.0 + q_hat.abs()));
        let hw = base_hw + 0.50 * slope.abs().max(0.10) * extrap;
        Some((q_hat, hw))
    }

    /// Predict `(q_hat, half_width)` for a candidate evaluated at BOTH Rung 0 and Rung 1,
    /// using THAT candidate's OWN local refinement jump `|q1 - q0|`!
    #[must_use]
    pub(crate) fn predict_from_r1(&self, q0: f64, q1: f64) -> Option<(f64, f64)> {
        let a = self.alpha_r1_to_fine?;
        let jump = q1 - q0;
        let q_hat = q1 + a * jump;
        let mut min_b1 = f64::INFINITY;
        let mut max_b1 = f64::NEG_INFINITY;
        for &(_, a1_opt, af_opt) in &self.anchors {
            if let (Some(a1), Some(af)) = (a1_opt, af_opt) {
                let b1 = af - a1;
                min_b1 = min_b1.min(b1);
                max_b1 = max_b1.max(b1);
            }
        }
        let b1_var = if max_b1 >= min_b1 { max_b1 - min_b1 } else { 0.0 };
        // Crucial: half-width scales directly with THIS candidate's OWN `|q1 - q0|` jump,
        // so any candidate whose coarse value was anomalously under-resolved keeps a wide
        // interval and promotes to fine rather than getting falsely cancelled!
        let hw = (3.0 * self.max_resid_r1)
            .max(0.30 * a.abs().max(0.25) * jump.abs())
            .max(0.20 * b1_var)
            .max(1e-9 * (1.0 + q_hat.abs()));
        Some((q_hat, hw))
    }
}

/// Combined calibration for objective and all study constraints.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RaceCalibration {
    pub(crate) objective: ScalarRefinementCal,
    pub(crate) constraints: Vec<ScalarRefinementCal>,
}

impl RaceCalibration {
    fn new(num_constraints: usize) -> Self {
        Self {
            objective: ScalarRefinementCal::default(),
            constraints: vec![ScalarRefinementCal::default(); num_constraints],
        }
    }
}

/// Lifecycle state of one candidate design in the multifidelity race.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CandidateStatus {
    /// Eligible for evaluation / refinement at `next_rung`.
    Active,
    /// Completed the fine resolution rung.
    Finished,
    /// Cancelled via `Cx` checkpoint (either between rungs or mid-solve).
    Cancelled,
}

impl CandidateStatus {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Finished => "finished",
            Self::Cancelled => "cancelled",
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "active" => Ok(Self::Active),
            "finished" => Ok(Self::Finished),
            "cancelled" => Ok(Self::Cancelled),
            other => Err(Failure::refused(
                "cli-assembly-study-resume-corrupt",
                format!("unknown multifidelity candidate status `{other}`"),
            )),
        }
    }
}

/// Recorded observation of one candidate at one resolution rung.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RungObservation {
    pub(crate) rung_index: usize,
    pub(crate) resolution_label: String,
    pub(crate) raw_objective: f64,
    pub(crate) scalar_objective: f64,
    pub(crate) constraint_values: Vec<f64>,
    pub(crate) constraint_violations: Vec<f64>,
    pub(crate) max_violation: f64,
    pub(crate) feasible: bool,
    pub(crate) steps: u64,
    pub(crate) unknowns: u64,
    pub(crate) energy_residual_j: Option<f64>,
    pub(crate) plan_hash: String,
}

/// Full retained record for one design candidate in the race.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct RaceCandidate {
    pub(crate) id: usize,
    pub(crate) x: Vec<f64>,
    pub(crate) discrete: Vec<usize>,
    pub(crate) status: CandidateStatus,
    pub(crate) next_rung: usize,
    pub(crate) observations: Vec<RungObservation>,
    pub(crate) objective_interval: Option<[f64; 2]>,
    pub(crate) leader_interval_at_cancel: Option<[f64; 2]>,
    pub(crate) constraint_intervals: Vec<[f64; 2]>,
    pub(crate) cancel_rung: Option<usize>,
    pub(crate) cancel_reason: Option<String>,
    pub(crate) cancelled_mid_solve: bool,
    pub(crate) steps_used: u64,
    pub(crate) unknown_steps_used: u64,
    pub(crate) fine_point: Option<DesignEvalPoint>,
    /// Populated only when `--audit-prune` finishes a cancelled candidate at fine.
    pub(crate) audit_fine_raw_objective: Option<f64>,
    pub(crate) audit_fine_scalar_objective: Option<f64>,
    pub(crate) audit_fine_feasible: Option<bool>,
    pub(crate) audit_would_have_won: Option<bool>,
}

/// One structured audit-log event (candidate, resolution, interval, action, steps).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RaceLogEntry {
    pub(crate) candidate_id: usize,
    pub(crate) resolution: String,
    pub(crate) interval: Option<[f64; 2]>,
    pub(crate) action: String,
    pub(crate) reason: String,
    pub(crate) steps: u64,
    pub(crate) unknowns: u64,
    pub(crate) unknown_steps: u64,
}

/// Phase of the deterministic multifidelity race state machine (resumable across `--budget`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RacePhase {
    CoarseDiscovery,
    Calibration,
    Tournament,
    Audit,
    Complete,
}

impl RacePhase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::CoarseDiscovery => "coarse-discovery",
            Self::Calibration => "calibration",
            Self::Tournament => "tournament",
            Self::Audit => "audit",
            Self::Complete => "complete",
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "coarse-discovery" => Ok(Self::CoarseDiscovery),
            "calibration" => Ok(Self::Calibration),
            "tournament" => Ok(Self::Tournament),
            "audit" => Ok(Self::Audit),
            "complete" => Ok(Self::Complete),
            other => Err(Failure::refused(
                "cli-assembly-study-resume-corrupt",
                format!("unknown multifidelity race phase `{other}`"),
            )),
        }
    }
}

/// Complete resumable state of a live multifidelity design race.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct MultifidelityRaceState {
    pub(crate) audit_enabled: bool,
    pub(crate) ladder: ResolutionLadder,
    pub(crate) phase: RacePhase,
    pub(crate) objective_unit: String,
    pub(crate) constraint_units: Vec<String>,
    pub(crate) candidates: Vec<RaceCandidate>,
    pub(crate) calibration: RaceCalibration,
    pub(crate) leader_id: Option<usize>,
    pub(crate) leader_interval: Option<[f64; 2]>,
    pub(crate) dfo_coarse_combo_idx: usize,
    pub(crate) dfo_coarse_entries: Vec<DfoReplayEntry>,
    pub(crate) planned_queue: Vec<(Vec<f64>, Vec<usize>)>,
    pub(crate) planned_cursor: usize,
    pub(crate) total_steps: u64,
    pub(crate) total_unknown_steps: u64,
    pub(crate) audit_steps: u64,
    pub(crate) audit_unknown_steps: u64,
    pub(crate) fine_unit_steps: u64,
    pub(crate) fine_unit_unknowns: u64,
    pub(crate) rung_evals_used: usize,
    pub(crate) event_log: Vec<RaceLogEntry>,
}

/// Summary report emitted in study receipts, ledger artifact, and CLI output.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct MultifidelityRaceReport {
    pub(crate) axis: String,
    pub(crate) rungs: Vec<String>,
    pub(crate) audit_enabled: bool,
    pub(crate) total_designs: usize,
    pub(crate) finished_designs: usize,
    pub(crate) cancelled_designs: usize,
    pub(crate) mid_solve_cancellations: usize,
    pub(crate) constraint_cancellations: usize,
    pub(crate) total_steps: u64,
    pub(crate) total_unknown_steps: u64,
    pub(crate) fine_unit_steps: u64,
    pub(crate) fine_unit_unknowns: u64,
    pub(crate) exhaustive_equivalent_steps: u64,
    pub(crate) exhaustive_equivalent_unknown_steps: u64,
    pub(crate) step_savings_ratio: f64,
    pub(crate) step_savings_pct: f64,
    pub(crate) work_savings_ratio: f64,
    pub(crate) work_savings_pct: f64,
    pub(crate) audit_checked: usize,
    pub(crate) wrong_cancellations: usize,
    pub(crate) would_have_won_ids: Vec<usize>,
    pub(crate) winner_id: Option<usize>,
    pub(crate) summary: String,
    pub(crate) candidates: Vec<RaceCandidate>,
    pub(crate) event_log: Vec<RaceLogEntry>,
}

impl MultifidelityRaceState {
    #[must_use]
    pub(crate) fn to_report(&self) -> MultifidelityRaceReport {
        let total_designs = self.candidates.len();
        let finished_designs = self
            .candidates
            .iter()
            .filter(|c| c.status == CandidateStatus::Finished)
            .count();
        let cancelled_designs = self
            .candidates
            .iter()
            .filter(|c| c.status == CandidateStatus::Cancelled)
            .count();
        let mid_solve_cancellations = self
            .candidates
            .iter()
            .filter(|c| c.status == CandidateStatus::Cancelled && c.cancelled_mid_solve)
            .count();
        let constraint_cancellations = self
            .candidates
            .iter()
            .filter(|c| {
                c.status == CandidateStatus::Cancelled
                    && c.cancel_reason
                        .as_deref()
                        .is_some_and(|r| r.contains("constraint"))
            })
            .count();
        let fine_unit_steps = self
            .fine_unit_steps
            .max(self.ladder.rungs.last().map_or(1, |r| r.expected_steps));
        let fine_unit_unknowns = self.fine_unit_unknowns.max(
            self.ladder
                .rungs
                .last()
                .map_or(1, |r| r.expected_unknowns),
        );
        let equiv_steps = (total_designs as u64).saturating_mul(fine_unit_steps);
        let equiv_unk_steps = equiv_steps.saturating_mul(fine_unit_unknowns);
        let step_ratio = if self.total_steps > 0 {
            equiv_steps as f64 / self.total_steps as f64
        } else {
            1.0
        };
        let step_pct = if equiv_steps > 0 {
            100.0 * (1.0 - self.total_steps as f64 / equiv_steps as f64)
        } else {
            0.0
        };
        let work_ratio = if self.total_unknown_steps > 0 {
            equiv_unk_steps as f64 / self.total_unknown_steps as f64
        } else {
            1.0
        };
        let work_pct = if equiv_unk_steps > 0 {
            100.0 * (1.0 - self.total_unknown_steps as f64 / equiv_unk_steps as f64)
        } else {
            0.0
        };
        let audit_checked = self
            .candidates
            .iter()
            .filter(|c| c.audit_fine_scalar_objective.is_some())
            .count();
        let would_have_won_ids: Vec<usize> = self
            .candidates
            .iter()
            .filter(|c| c.audit_would_have_won == Some(true))
            .map(|c| c.id)
            .collect();
        let wrong_cancellations = would_have_won_ids.len();
        let audit_note = if self.audit_enabled {
            format!(
                "; audit: checked {audit_checked} cancelled, {wrong_cancellations} wrong cancellations"
            )
        } else {
            String::new()
        };
        let summary = format!(
            "Evaluated {total_designs} designs, finished {finished_designs}, cancelled {cancelled_designs}, saved {work_pct:.1} % of solver work ({work_ratio:.2}x; {} steps / {} unknown-steps vs {equiv_steps} / {equiv_unk_steps} exhaustive){audit_note}",
            self.total_steps, self.total_unknown_steps
        );
        MultifidelityRaceReport {
            axis: self.ladder.axis.clone(),
            rungs: self.ladder.rungs.iter().map(|r| r.label.clone()).collect(),
            audit_enabled: self.audit_enabled,
            total_designs,
            finished_designs,
            cancelled_designs,
            mid_solve_cancellations,
            constraint_cancellations,
            total_steps: self.total_steps,
            total_unknown_steps: self.total_unknown_steps,
            fine_unit_steps,
            fine_unit_unknowns,
            exhaustive_equivalent_steps: equiv_steps,
            exhaustive_equivalent_unknown_steps: equiv_unk_steps,
            step_savings_ratio: step_ratio,
            step_savings_pct: step_pct,
            work_savings_ratio: work_ratio,
            work_savings_pct: work_pct,
            audit_checked,
            wrong_cancellations,
            would_have_won_ids,
            winner_id: self.leader_id,
            summary,
            candidates: self.candidates.clone(),
            event_log: self.event_log.clone(),
        }
    }
}

impl MultifidelityRaceReport {
    /// Compact summary JSON embedded directly inside study receipts and reports.
    #[must_use]
    pub(crate) fn to_summary_json(&self) -> String {
        let mut out = String::from("{");
        let _ = write!(
            out,
            "\"schema\":{MULTIFIDELITY_RACE_SCHEMA:?},\"axis\":{},\"audit_enabled\":{},\"total_designs\":{},\"finished_designs\":{},\"cancelled_designs\":{},\"mid_solve_cancellations\":{},\"constraint_cancellations\":{},\"total_steps\":{},\"total_unknown_steps\":{},\"exhaustive_equivalent_steps\":{},\"exhaustive_equivalent_unknown_steps\":{},\"step_savings_ratio\":{},\"step_savings_pct\":{},\"work_savings_ratio\":{},\"work_savings_pct\":{},\"audit_checked\":{},\"wrong_cancellations\":{},\"would_have_won_ids\":[",
            quoted(&self.axis),
            self.audit_enabled,
            self.total_designs,
            self.finished_designs,
            self.cancelled_designs,
            self.mid_solve_cancellations,
            self.constraint_cancellations,
            self.total_steps,
            self.total_unknown_steps,
            self.exhaustive_equivalent_steps,
            self.exhaustive_equivalent_unknown_steps,
            fmt_f64_json(self.step_savings_ratio),
            fmt_f64_json(self.step_savings_pct),
            fmt_f64_json(self.work_savings_ratio),
            fmt_f64_json(self.work_savings_pct),
            self.audit_checked,
            self.wrong_cancellations,
        );
        for (i, id) in self.would_have_won_ids.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{id}");
        }
        let _ = write!(
            out,
            "],\"winner_id\":{},\"summary\":{}}}",
            self.winner_id
                .map_or_else(|| "null".to_owned(), |id| id.to_string()),
            quoted(&self.summary),
        );
        out
    }

    /// Render canonical JSON retained in the ledger under `study-multifidelity-race`.
    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let mut out = String::from("{");
        let _ = write!(
            out,
            "\"schema\":{MULTIFIDELITY_RACE_SCHEMA:?},\"axis\":{},\"rungs\":[",
            quoted(&self.axis)
        );
        for (i, r) in self.rungs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&quoted(r));
        }
        let _ = write!(
            out,
            "],\"audit_enabled\":{},\"total_designs\":{},\"finished_designs\":{},\"cancelled_designs\":{},\"mid_solve_cancellations\":{},\"constraint_cancellations\":{},\"total_steps\":{},\"total_unknown_steps\":{},\"fine_unit_steps\":{},\"fine_unit_unknowns\":{},\"exhaustive_equivalent_steps\":{},\"exhaustive_equivalent_unknown_steps\":{},\"step_savings_ratio\":{},\"step_savings_pct\":{},\"work_savings_ratio\":{},\"work_savings_pct\":{},\"audit_checked\":{},\"wrong_cancellations\":{},\"would_have_won_ids\":[",
            self.audit_enabled,
            self.total_designs,
            self.finished_designs,
            self.cancelled_designs,
            self.mid_solve_cancellations,
            self.constraint_cancellations,
            self.total_steps,
            self.total_unknown_steps,
            self.fine_unit_steps,
            self.fine_unit_unknowns,
            self.exhaustive_equivalent_steps,
            self.exhaustive_equivalent_unknown_steps,
            fmt_f64_json(self.step_savings_ratio),
            fmt_f64_json(self.step_savings_pct),
            fmt_f64_json(self.work_savings_ratio),
            fmt_f64_json(self.work_savings_pct),
            self.audit_checked,
            self.wrong_cancellations,
        );
        for (i, id) in self.would_have_won_ids.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{id}");
        }
        let _ = write!(
            out,
            "],\"winner_id\":{},\"summary\":{},\"cancelled_candidates\":[",
            self.winner_id
                .map_or_else(|| "null".to_owned(), |id| id.to_string()),
            quoted(&self.summary),
        );
        let mut first_c = true;
        for c in &self.candidates {
            if c.status != CandidateStatus::Cancelled {
                continue;
            }
            if !first_c {
                out.push(',');
            }
            first_c = false;
            out.push_str(&serialize_race_candidate(c));
        }
        out.push_str("],\"candidates\":[");
        for (i, c) in self.candidates.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&serialize_race_candidate(c));
        }
        out.push_str("],\"event_log\":[");
        for (i, e) in self.event_log.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let iv = e.interval.map_or_else(
                || "null".to_owned(),
                |[a, b]| format!("[{},{}]", fmt_f64_json(a), fmt_f64_json(b)),
            );
            let _ = write!(
                out,
                "{{\"candidate_id\":{},\"resolution\":{},\"interval\":{iv},\"action\":{},\"reason\":{},\"steps\":{},\"unknowns\":{},\"unknown_steps\":{}}}",
                e.candidate_id,
                quoted(&e.resolution),
                quoted(&e.action),
                quoted(&e.reason),
                e.steps,
                e.unknowns,
                e.unknown_steps,
            );
        }
        out.push_str("]}");
        out
    }
}

/// Abstract multifidelity evaluator seam (live `assembly_run` in production;
/// injectable in tests to plant a misleading coarse candidate cleanly).
pub(super) trait MultifidelityEvaluator {
    fn evaluate_at_rung(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        rung: &ResolutionRung,
        gate: &Arc<CancelGate>,
        leader_hi: Option<f64>,
        constraint_err_half_widths: &[f64],
    ) -> Result<ResolutionEvalOutcome>;

    fn evaluate_optimum_budget(
        &mut self,
        study: &AdmittedStudy,
        best: &DesignEvalPoint,
        best_artifacts: Option<&(AdmittedAssembly, StudyEvalOutcome)>,
        consumed_wall_s: f64,
    ) -> Result<Option<BudgetEvalOut>>;

    fn probe_goodhart(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
    ) -> Result<Option<DesignEvalPoint>>;
}

/// Production evaluator executing the real `assembly_run` physics engine at
/// each resolution rung with real `CancelGate`/`Cx` mid-solve cancellation.
pub(crate) struct LiveMultifidelityEvaluator {
    parent_gate: Arc<CancelGate>,
}

impl LiveMultifidelityEvaluator {
    pub(crate) fn new(parent_gate: Arc<CancelGate>) -> Self {
        Self { parent_gate }
    }
}

impl MultifidelityEvaluator for LiveMultifidelityEvaluator {
    fn evaluate_at_rung(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
        rung: &ResolutionRung,
        gate: &Arc<CancelGate>,
        leader_hi: Option<f64>,
        constraint_err_half_widths: &[f64],
    ) -> Result<ResolutionEvalOutcome> {
        if self.parent_gate.is_requested() {
            gate.request();
        }
        let inp = study.base_assembly.draft.input();
        let horizon = inp.time_plan.horizon.value;
        let obj = study.spec.objective.as_ref();

        // Resolve probe -> target part name + sample extractor once for mid-solve guard.
        let mut mono_checks: Vec<(String, &'static str, RequirementRelation, f64, f64)> = Vec::new();
        for (ci, c) in study.spec.constraints.iter().enumerate() {
            let err_hw = constraint_err_half_widths.get(ci).copied().unwrap_or(0.0);
            if let Some((entity_key, field_tag)) = resolve_probe_entity_field(inp, &c.probe) {
                match (c.stat, c.relation) {
                    (ProbeStatistic::Max, RequirementRelation::AtMost)
                    | (ProbeStatistic::Min, RequirementRelation::AtLeast) => {
                        mono_checks.push((entity_key, field_tag, c.relation, c.limit.value, err_hw));
                    }
                    _ => {}
                }
            }
        }
        let beat_check = obj.and_then(|o| {
            if o.stat == ProbeStatistic::BeatFrequency && leader_hi.is_some() && rung.is_fine {
                resolve_probe_entity_field(inp, &o.probe)
                    .map(|(ek, ft)| (ek, ft, o.clone(), leader_hi.unwrap()))
            } else {
                None
            }
        });

        let has_mid_guard = !mono_checks.is_empty() || beat_check.is_some();
        let parent_gate = self.parent_gate.clone();
        let mut step_counter = 0usize;
        let mut observer = |times_s: &[f64],
                            entities: &BTreeMap<String, Vec<EntitySample>>,
                            cand_gate: &CancelGate| {
            if parent_gate.is_requested() {
                cand_gate.request();
                return;
            }
            step_counter += 1;
            // 1. Monotonic constraint certain-violation early-out via Cx.
            for (ek, ft, rel, limit, err_hw) in &mono_checks {
                if let Some(series) = entities.get(ek)
                    && let Some(last) = series.last()
                    && let Some(val) = extract_entity_field(last, ft)
                    && val.is_finite()
                {
                    let certain = match rel {
                        RequirementRelation::AtMost => val - *err_hw > *limit,
                        RequirementRelation::AtLeast => val + *err_hw < *limit,
                    };
                    if certain {
                        cand_gate.request();
                        return;
                    }
                }
            }
            // 2. Running beat-frequency dominance early-out during fine solve.
            if let Some((ref ek, ft, ref obj_spec, l_hi)) = beat_check
                && step_counter >= 450
                && step_counter.is_multiple_of(50)
                && let Some(&t_now) = times_s.last()
                && t_now >= 0.45 * horizon
                && let Some(series) = entities.get(ek)
                && series.len() == times_s.len()
            {
                let vals: Vec<f64> = series
                    .iter()
                    .filter_map(|s| extract_entity_field(s, ft))
                    .collect();
                if vals.len() == times_s.len()
                    && let Ok(f_now) = estimate_zero_crossing_frequency(times_s, &vals)
                {
                    let dt_est = times_s[1] - times_s[0];
                    // Conservative half-cycle / finite-window uncertainty envelope.
                    let err_f = (2.0 * dt_est * f_now * f_now).max(0.02 * f_now);
                    let [s_lo, _] = scalar_interval_for_raw(obj_spec, f_now - err_f, f_now + err_f);
                    if s_lo > l_hi {
                        cand_gate.request();
                    }
                }
            }
        };

        let obs_opt: Option<
            &mut dyn FnMut(&[f64], &BTreeMap<String, Vec<EntitySample>>, &CancelGate),
        > = if has_mid_guard {
            Some(&mut observer)
        } else {
            None
        };
        evaluate_design_at_resolution(study, x, discrete, &rung.override_spec, gate, obs_opt)
    }

    fn evaluate_optimum_budget(
        &mut self,
        study: &AdmittedStudy,
        best: &DesignEvalPoint,
        best_artifacts: Option<&(AdmittedAssembly, StudyEvalOutcome)>,
        consumed_wall_s: f64,
    ) -> Result<Option<BudgetEvalOut>> {
        if let Some((asm, eval)) = best_artifacts {
            return evaluate_optimum_verdict_table(asm, study.spec.analysis, eval, consumed_wall_s);
        }
        let start = Instant::now();
        let gate = Arc::new(CancelGate::new_clock_free());
        match evaluate_design_at_resolution(
            study,
            &best.x,
            &best.discrete,
            &ResolutionOverride::DeclaredFine,
            &gate,
            None,
        )? {
            ResolutionEvalOutcome::Completed {
                artifacts: Some((assembly, outcome)),
                ..
            } => {
                let spent = consumed_wall_s + start.elapsed().as_secs_f64();
                if spent >= study.effective_wall_budget_s {
                    return Ok(None);
                }
                evaluate_optimum_verdict_table(&assembly, study.spec.analysis, &outcome, spent)
            }
            ResolutionEvalOutcome::Completed { artifacts: None, .. }
            | ResolutionEvalOutcome::Cancelled { .. } => Ok(None),
        }
    }

    fn probe_goodhart(
        &mut self,
        study: &AdmittedStudy,
        x: &[f64],
        discrete: &[usize],
    ) -> Result<Option<DesignEvalPoint>> {
        let gate = Arc::new(CancelGate::new_clock_free());
        match evaluate_design_at_resolution(
            study,
            x,
            discrete,
            &ResolutionOverride::DeclaredFine,
            &gate,
            None,
        )? {
            ResolutionEvalOutcome::Completed { point, .. } => Ok(Some(point)),
            ResolutionEvalOutcome::Cancelled { .. } => Ok(None),
        }
    }
}

fn resolve_probe_entity_field(
    inp: &fs_scenario::assembly::draft::DraftAssemblyInput,
    probe_name: &str,
) -> Option<(String, &'static str)> {
    let p = inp.probes.iter().find(|p| p.name == probe_name)?;
    let entity_name = |eid: fs_scenario::EntityId| -> Option<String> {
        inp.parts
            .iter()
            .find(|pt| pt.entity == eid)
            .map(|pt| pt.name.clone())
    };
    match &p.kind {
        ProbeKind::Thermocouple { location, .. } => Some((entity_name(*location)?, "temperature_k")),
        ProbeKind::FieldQuantity {
            target, quantity, ..
        } => {
            let ek = entity_name(*target)?;
            let field = match quantity.name.as_str() {
                "angle" | "turn" => "turn_rad",
                "angular-velocity" => "angular_velocity_rad_s",
                "position" | "displacement" => "position_m",
                "velocity" => "velocity_m_s",
                "temperature" => "temperature_k",
                "heat_rate" => "heat_rate_w",
                _ => return None,
            };
            Some((ek, field))
        }
        _ => None,
    }
}

fn extract_entity_field(s: &EntitySample, field: &str) -> Option<f64> {
    match field {
        "turn_rad" => s.turn_rad,
        "angular_velocity_rad_s" => s.angular_velocity_rad_s,
        "position_m" => s.position_m,
        "velocity_m_s" => s.velocity_m_s,
        "temperature_k" => s.temperature_k,
        "heat_rate_w" => s.heat_rate_w,
        _ => None,
    }
}

fn same_coords(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(&x, &y)| (x - y).abs() <= 1e-13 * (1.0 + x.abs().max(y.abs())))
}

/// Run or resume a live multifidelity pruned design study on the production engine.
pub(super) fn run_multifidelity_design_study(
    study: &AdmittedStudy,
    opts: PruneOptions,
    resume_from: Option<DesignCheckpoint>,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
) -> Result<DesignRunOutcome> {
    let gate = Arc::new(CancelGate::new_clock_free());
    let remaining = study.effective_wall_budget_s - consumed_wall_s - wall_elapsed_fn();
    crate::assembly_run::with_wall_limit(&gate, remaining, || {
        let mut eval = LiveMultifidelityEvaluator::new(gate.clone());
        run_multifidelity_design_study_with_evaluator(
            study,
            opts,
            resume_from,
            step_limit_this_invocation,
            consumed_wall_s,
            wall_elapsed_fn,
            &mut eval,
        )
    })
}

/// Run or resume a live multifidelity pruned design study against an explicit
/// [`MultifidelityEvaluator`] (production or test harness).
#[allow(clippy::too_many_lines)]
pub(super) fn run_multifidelity_design_study_with_evaluator<E: MultifidelityEvaluator>(
    study: &AdmittedStudy,
    opts: PruneOptions,
    resume_from: Option<DesignCheckpoint>,
    step_limit_this_invocation: Option<usize>,
    consumed_wall_s: f64,
    wall_elapsed_fn: &dyn Fn() -> f64,
    evaluator: &mut E,
) -> Result<DesignRunOutcome> {
    let obj = study.spec.objective.as_ref().ok_or_else(|| {
        Failure::refused("cli-assembly-study-eval", "design study missing objective")
    })?;
    let n = study.spec.continuous_vars.len();
    let m = study.spec.constraints.len();
    let lo: Vec<f64> = study
        .spec
        .continuous_vars
        .iter()
        .map(|v| v.lower.value)
        .collect();
    let hi: Vec<f64> = study
        .spec
        .continuous_vars
        .iter()
        .map(|v| v.upper.value)
        .collect();
    let x_init: Vec<f64> = study
        .spec
        .continuous_vars
        .iter()
        .map(|v| v.initial.value)
        .collect();
    let d_init: Vec<usize> = study
        .spec
        .discrete_vars
        .iter()
        .map(|v| v.initial_index)
        .collect();

    let ladder = match resume_from
        .as_ref()
        .and_then(|c| c.multifidelity.as_ref())
        .map(|mf| mf.ladder.clone())
    {
        Some(l) => l,
        None => ResolutionLadder::detect(study).unwrap_or_else(|| ResolutionLadder {
            axis: "none".to_owned(),
            rungs: vec![ResolutionRung {
                index: 0,
                label: "fine(declared)".to_owned(),
                override_spec: ResolutionOverride::DeclaredFine,
                expected_steps: 1,
                expected_unknowns: 1,
                is_fine: true,
            }],
        }),
    };
    let fine_idx = ladder.fine_index();
    let has_coarse = ladder.rungs.len() >= 2;

    let mut state = match resume_from.as_ref().and_then(|c| c.multifidelity.clone()) {
        Some(prev) => prev,
        None => {
            let mut planned_queue = Vec::new();
            if study.spec.optimizer.method == OptimizerMethod::Doe || lo.is_empty() {
                let combo_count = study.discrete_combos.max(1);
                let scenario_cost = study.spec.scenarios.len().max(1);
                let max_pts = (study.spec.max_evals / scenario_cost).max(1);
                let total_planned = if lo.is_empty() {
                    combo_count.min(max_pts)
                } else {
                    study.spec.optimizer.max_iters.min(max_pts)
                };
                let samples_per_combo = total_planned.div_ceil(combo_count).max(1);
                let lhs = generate_doe_lhs_points(study, &lo, &hi, samples_per_combo)?;
                for cursor in 0..total_planned {
                    let combo_idx = cursor % combo_count;
                    let sample_idx = cursor / combo_count;
                    let disc = discrete_combo(study, combo_idx);
                    let x = lhs.get(sample_idx).cloned().unwrap_or_default();
                    planned_queue.push((x, disc));
                }
            }
            MultifidelityRaceState {
                audit_enabled: opts.audit,
                ladder: ladder.clone(),
                phase: RacePhase::CoarseDiscovery,
                objective_unit: obj.resolved_unit.clone(),
                constraint_units: study
                    .spec
                    .constraints
                    .iter()
                    .map(|c| c.resolved_unit.clone())
                    .collect(),
                candidates: Vec::new(),
                calibration: RaceCalibration::new(m),
                leader_id: None,
                leader_interval: None,
                dfo_coarse_combo_idx: 0,
                dfo_coarse_entries: Vec::new(),
                planned_queue,
                planned_cursor: 0,
                total_steps: 0,
                total_unknown_steps: 0,
                audit_steps: 0,
                audit_unknown_steps: 0,
                fine_unit_steps: ladder.rungs.last().map_or(1, |r| r.expected_steps),
                fine_unit_unknowns: ladder.rungs.last().map_or(1, |r| r.expected_unknowns),
                rung_evals_used: 0,
                event_log: Vec::new(),
            }
        }
    };

    let mut evals_this_call = 0usize;
    let mut best_artifacts: Option<(AdmittedAssembly, StudyEvalOutcome)> = None;
    let wall_total = || {
        let now = wall_elapsed_fn();
        consumed_wall_s + if now.is_finite() && now > 0.0 { now } else { 0.0 }
    };
    let check_can_step = |evals_this_call: usize| -> std::result::Result<(), (&'static str, String)> {
        if wall_total() >= study.effective_wall_budget_s {
            return Err(("budget-exhausted", "wall-time budget exhausted".to_owned()));
        }
        if let Some(lim) = step_limit_this_invocation
            && evals_this_call >= lim
        {
            return Err(("paused", "evaluation-limit-this-invocation".to_owned()));
        }
        Ok(())
    };

    // Helper: run one candidate at a specific rung index (idempotent if already observed).
    let mut run_candidate_rung = |state: &mut MultifidelityRaceState,
                                  cand_idx: usize,
                                  rung_idx: usize,
                                  is_audit: bool,
                                  evals_this_call: &mut usize,
                                  best_artifacts: &mut Option<(
        AdmittedAssembly,
        StudyEvalOutcome,
    )>|
     -> std::result::Result<bool, Result<(&'static str, String)>> {
        if !is_audit
            && state.candidates[cand_idx]
                .observations
                .iter()
                .any(|o| o.rung_index == rung_idx)
        {
            return Ok(true);
        }
        if let Err(stop) = check_can_step(*evals_this_call) {
            return Err(Ok(stop));
        }
        let rung = state.ladder.rungs[rung_idx].clone();
        let x = state.candidates[cand_idx].x.clone();
        let discrete = state.candidates[cand_idx].discrete.clone();
        let cand_id = state.candidates[cand_idx].id;
        let cand_gate = Arc::new(CancelGate::new_clock_free());

        // Constraint error half-widths for mid-solve monotonic cancellation.
        let mut c_errs = vec![0.0_f64; m];
        if !is_audit && rung_idx > 0 {
            for (ci, cal) in state.calibration.constraints.iter().enumerate() {
                let q0 = state.candidates[cand_idx]
                    .observations
                    .iter()
                    .find(|o| o.rung_index == 0)
                    .and_then(|o| o.constraint_values.get(ci).copied());
                if let Some(v0) = q0
                    && let Some((_, hw)) = cal.predict_from_r0(v0)
                {
                    c_errs[ci] = hw;
                }
            }
        }
        let leader_hi_for_guard = if is_audit {
            None
        } else {
            state.leader_interval.map(|[_, hi]| hi)
        };

        *evals_this_call += 1;
        if !is_audit {
            state.rung_evals_used += 1;
        }
        let eval_res = evaluator.evaluate_at_rung(
            study,
            &x,
            &discrete,
            &rung,
            &cand_gate,
            leader_hi_for_guard,
            &c_errs,
        );
        let outcome = match eval_res {
            Ok(v) => v,
            Err(e) => return Err(Err(e)),
        };

        match outcome {
            ResolutionEvalOutcome::Cancelled {
                steps,
                unknowns,
                detail,
            } => {
                let st = steps as u64;
                let unk = (unknowns.max(1)) as u64;
                let unk_st = st.saturating_mul(unk);
                if is_audit {
                    state.audit_steps = state.audit_steps.saturating_add(st);
                    state.audit_unknown_steps = state.audit_unknown_steps.saturating_add(unk_st);
                } else {
                    state.total_steps = state.total_steps.saturating_add(st);
                    state.total_unknown_steps = state.total_unknown_steps.saturating_add(unk_st);
                    let cand = &mut state.candidates[cand_idx];
                    cand.steps_used = cand.steps_used.saturating_add(st);
                    cand.unknown_steps_used = cand.unknown_steps_used.saturating_add(unk_st);
                    cand.status = CandidateStatus::Cancelled;
                    cand.cancel_rung = Some(rung_idx);
                    cand.cancel_reason = Some(format!("mid-solve-cx-cancelled: {detail}"));
                    cand.cancelled_mid_solve = true;
                    cand.leader_interval_at_cancel = state.leader_interval;
                    state.event_log.push(RaceLogEntry {
                        candidate_id: cand_id,
                        resolution: rung.label.clone(),
                        interval: cand.objective_interval,
                        action: "cancelled-mid-solve".to_owned(),
                        reason: format!("cx-checkpoint: {detail}"),
                        steps: st,
                        unknowns: unk,
                        unknown_steps: unk_st,
                    });
                }
                Ok(false)
            }
            ResolutionEvalOutcome::Completed {
                point,
                artifacts,
                unknowns,
            } => {
                let st = point.steps.max(1) as u64;
                let unk = (unknowns.max(1)) as u64;
                let unk_st = st.saturating_mul(unk);
                if state.objective_unit.is_empty() {
                    state.objective_unit.clone_from(&point.objective_unit);
                }
                if state.constraint_units.is_empty() && !point.constraint_units.is_empty() {
                    state.constraint_units.clone_from(&point.constraint_units);
                }
                if rung.is_fine {
                    state.fine_unit_steps = st;
                    state.fine_unit_unknowns = unk;
                }
                if is_audit {
                    state.audit_steps = state.audit_steps.saturating_add(st);
                    state.audit_unknown_steps = state.audit_unknown_steps.saturating_add(unk_st);
                    let winner_pt = state
                        .leader_id
                        .and_then(|lid| state.candidates.iter().find(|c| c.id == lid))
                        .and_then(|c| c.fine_point.as_ref());
                    let would_win = match winner_pt {
                        None => point.feasible,
                        Some(wp) => {
                            (point.feasible && !wp.feasible)
                                || (point.feasible == wp.feasible
                                    && point.scalar_objective + 1e-12 < wp.scalar_objective)
                        }
                    };
                    let cand = &mut state.candidates[cand_idx];
                    cand.audit_fine_raw_objective = Some(point.raw_objective_qoi);
                    cand.audit_fine_scalar_objective = Some(point.scalar_objective);
                    cand.audit_fine_feasible = Some(point.feasible);
                    cand.audit_would_have_won = Some(would_win);
                    state.event_log.push(RaceLogEntry {
                        candidate_id: cand_id,
                        resolution: rung.label.clone(),
                        interval: Some([point.scalar_objective, point.scalar_objective]),
                        action: if would_win {
                            "audit-wrong-cancellation".to_owned()
                        } else {
                            "audit-confirmed-loser".to_owned()
                        },
                        reason: if would_win {
                            "fine-audit-beat-winner".to_owned()
                        } else {
                            "fine-audit-confirmed".to_owned()
                        },
                        steps: st,
                        unknowns: unk,
                        unknown_steps: unk_st,
                    });
                    return Ok(true);
                }

                state.total_steps = state.total_steps.saturating_add(st);
                state.total_unknown_steps = state.total_unknown_steps.saturating_add(unk_st);

                let obs = RungObservation {
                    rung_index: rung_idx,
                    resolution_label: rung.label.clone(),
                    raw_objective: point.raw_objective_qoi,
                    scalar_objective: point.scalar_objective,
                    constraint_values: point.constraint_values.clone(),
                    constraint_violations: point.constraint_violations.clone(),
                    max_violation: point.max_violation,
                    feasible: point.feasible,
                    steps: st,
                    unknowns: unk,
                    energy_residual_j: point.energy_residual_j,
                    plan_hash: point.plan_hash.clone(),
                };
                let cand = &mut state.candidates[cand_idx];
                cand.steps_used = cand.steps_used.saturating_add(st);
                cand.unknown_steps_used = cand.unknown_steps_used.saturating_add(unk_st);
                cand.observations.push(obs);
                cand.next_rung = (rung_idx + 1).min(fine_idx + 1);

                // Update online calibration whenever we have multi-rung data on a candidate.
                let q0_opt = cand
                    .observations
                    .iter()
                    .find(|o| o.rung_index == 0)
                    .map(|o| o.raw_objective);
                let q1_opt = if fine_idx >= 2 {
                    cand.observations
                        .iter()
                        .find(|o| o.rung_index == 1)
                        .map(|o| o.raw_objective)
                } else {
                    None
                };
                let qf_opt = if rung.is_fine {
                    Some(point.raw_objective_qoi)
                } else {
                    None
                };
                if let Some(q0) = q0_opt
                    && (q1_opt.is_some() || qf_opt.is_some())
                {
                    state.calibration.objective.record_anchor(q0, q1_opt, qf_opt);
                    for ci in 0..m {
                        let c0 = cand
                            .observations
                            .iter()
                            .find(|o| o.rung_index == 0)
                            .and_then(|o| o.constraint_values.get(ci).copied());
                        let c1 = if fine_idx >= 2 {
                            cand.observations
                                .iter()
                                .find(|o| o.rung_index == 1)
                                .and_then(|o| o.constraint_values.get(ci).copied())
                        } else {
                            None
                        };
                        let cf = if rung.is_fine {
                            point.constraint_values.get(ci).copied()
                        } else {
                            None
                        };
                        if let Some(v0) = c0 {
                            state.calibration.constraints[ci].record_anchor(v0, c1, cf);
                        }
                    }
                }

                if rung.is_fine {
                    let eps = 1e-12 * (1.0 + point.scalar_objective.abs());
                    let iv = [
                        (point.scalar_objective - eps).max(0.0_f64.min(point.scalar_objective - eps)),
                        point.scalar_objective + eps,
                    ];
                    cand.status = CandidateStatus::Finished;
                    cand.objective_interval = Some(iv);
                    cand.constraint_intervals = point
                        .constraint_violations
                        .iter()
                        .map(|&g| [g - 1e-12, g + 1e-12])
                        .collect();
                    cand.fine_point = Some(point.clone());

                    let replaces_leader = match state.leader_id {
                        None => true,
                        Some(lid) => {
                            let cur = state
                                .candidates
                                .iter()
                                .find(|c| c.id == lid)
                                .and_then(|c| c.fine_point.as_ref());
                            match cur {
                                None => true,
                                Some(lp) => {
                                    (point.feasible && !lp.feasible)
                                        || (point.feasible == lp.feasible
                                            && point.scalar_objective < lp.scalar_objective)
                                        || (!point.feasible
                                            && !lp.feasible
                                            && point.max_violation < lp.max_violation)
                                }
                            }
                        }
                    };
                    if replaces_leader {
                        state.leader_id = Some(cand_id);
                        state.leader_interval = if point.feasible { Some(iv) } else { None };
                        *best_artifacts = artifacts;
                    }
                    state.event_log.push(RaceLogEntry {
                        candidate_id: cand_id,
                        resolution: rung.label,
                        interval: Some(iv),
                        action: if replaces_leader {
                            "finished-new-leader".to_owned()
                        } else {
                            "finished".to_owned()
                        },
                        reason: if point.feasible {
                            "fine-complete".to_owned()
                        } else {
                            "fine-infeasible".to_owned()
                        },
                        steps: st,
                        unknowns: unk,
                        unknown_steps: unk_st,
                    });
                } else {
                    state.event_log.push(RaceLogEntry {
                        candidate_id: cand_id,
                        resolution: rung.label,
                        interval: None,
                        action: "evaluated-coarse".to_owned(),
                        reason: format!("rung-{rung_idx}-complete"),
                        steps: st,
                        unknowns: unk,
                        unknown_steps: unk_st,
                    });
                }
                Ok(true)
            }
        }
    };

    let mut run_status: (&'static str, String) = ("completed", "multifidelity-race-complete".to_owned());

    // -------------------------------------------------------------------------
    // Phase 1: Coarse Discovery (at Rung 0)
    // -------------------------------------------------------------------------
    if state.phase == RacePhase::CoarseDiscovery {
        if !state.planned_queue.is_empty() {
            // DOE / discrete candidate pool: evaluate each candidate at Rung 0.
            while state.planned_cursor < state.planned_queue.len() {
                let (x, disc) = state.planned_queue[state.planned_cursor].clone();
                let cid = state.candidates.len() + 1;
                state.candidates.push(RaceCandidate {
                    id: cid,
                    x,
                    discrete: disc,
                    status: CandidateStatus::Active,
                    next_rung: 0,
                    observations: Vec::new(),
                    objective_interval: None,
                    leader_interval_at_cancel: None,
                    constraint_intervals: Vec::new(),
                    cancel_rung: None,
                    cancel_reason: None,
                    cancelled_mid_solve: false,
                    steps_used: 0,
                    unknown_steps_used: 0,
                    fine_point: None,
                    audit_fine_raw_objective: None,
                    audit_fine_scalar_objective: None,
                    audit_fine_feasible: None,
                    audit_would_have_won: None,
                });
                let idx = state.candidates.len() - 1;
                match run_candidate_rung(
                    &mut state,
                    idx,
                    0,
                    false,
                    &mut evals_this_call,
                    &mut best_artifacts,
                ) {
                    Ok(_) => {
                        state.planned_cursor += 1;
                    }
                    Err(Ok(stop)) => {
                        state.candidates.pop();
                        run_status = stop;
                        break;
                    }
                    Err(Err(e)) => return Err(e),
                }
            }
            if state.planned_cursor >= state.planned_queue.len() && run_status.0 == "completed" {
                state.phase = if has_coarse {
                    RacePhase::Calibration
                } else {
                    RacePhase::Complete
                };
            }
        } else {
            // DFO / Auto: run exact Nelder-Mead over bias-corrected Rung-0 evaluations!
            // Initial simplex vertices also get Rung 1 (when >= 3 rungs) to build a
            // Richardson-calibrated Rung-0 bias model with ZERO wasted fine solves.
            let steps_init: Vec<f64> = (0..n)
                .map(|j| {
                    let span = (hi[j] - lo[j]).abs();
                    let mut h = 0.15 * span;
                    if x_init[j] + h > hi[j] {
                        h = -h;
                    }
                    if ((x_init[j] + h).clamp(lo[j], hi[j]) - x_init[j]).abs() <= 1.0e-15 {
                        h = 0.25 * (lo[j] - x_init[j]);
                    }
                    h
                })
                .collect();
            let scenario_cost = study.spec.scenarios.len().max(1);
            let dfo_total_budget = (study.spec.max_evals / scenario_cost).max(1);
            let bounds: Vec<[f64; 2]> = lo.iter().zip(&hi).map(|(&a, &b)| [a, b]).collect();
            let x_tol = study.spec.optimizer.kkt_tol.max(1.0e-9);
            let combos = study.discrete_combos.max(1);
            let mut stopped_early: Option<Result<(&'static str, String)>> = None;

            while state.dfo_coarse_combo_idx < combos && stopped_early.is_none() {
                let combo_idx = state.dfo_coarse_combo_idx;
                let disc = discrete_combo(study, combo_idx);
                let combo_budget = {
                    let base = dfo_total_budget / combos;
                    let rem = dfo_total_budget % combos;
                    base + usize::from(combo_idx < rem)
                };
                if combo_budget == 0 {
                    break;
                }
                let cfg = NelderMeadConfig {
                    max_evaluations: combo_budget,
                    max_simplex_entries: (n + 1) * n + 16,
                    target: None,
                    x_tolerance: x_tol,
                    f_tolerance: x_tol,
                    bounds: Some(bounds.clone()),
                };
                let mut nm = NelderMeadState::new(&x_init, &steps_init, cfg)
                    .map_err(|e| Failure::refused("cli-assembly-study-dfo", e.to_string()))?;

                // Replay already-completed coarse NM steps deterministically (zero solver work).
                if !state.dfo_coarse_entries.is_empty() {
                    let gate = CancelGate::new_clock_free();
                    let replay_res: Result<()> =
                        ArenaPool::new(ArenaConfig::default()).scope(|arena| {
                            let cx = Cx::new(
                                &gate,
                                arena,
                                StreamKey {
                                    seed: study.spec.seed,
                                    kernel_id: 2913,
                                    tile: 0,
                                    iteration: combo_idx as u64,
                                },
                                Budget::INFINITE,
                                ExecMode::Deterministic,
                            );
                            for entry in &state.dfo_coarse_entries {
                                let _ = nm
                                    .advance(&cx, 1, &mut |_: &[f64]| {
                                        Ok::<f64, String>(entry.merit)
                                    })
                                    .map_err(|e| {
                                        Failure::refused(
                                            "cli-assembly-study-resume",
                                            format!("multifidelity NM replay failed: {e}"),
                                        )
                                    })?;
                            }
                            Ok(())
                        });
                    replay_res?;
                }

                let rem_evals = combo_budget.saturating_sub(nm.evaluations());
                if rem_evals == 0 {
                    state.dfo_coarse_combo_idx += 1;
                    state.dfo_coarse_entries.clear();
                    continue;
                }

                let gate = CancelGate::new_clock_free();
                let adv = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
                    let cx = Cx::new(
                        &gate,
                        arena,
                        StreamKey {
                            seed: study.spec.seed,
                            kernel_id: 2913,
                            tile: 1,
                            iteration: state.candidates.len() as u64,
                        },
                        Budget::INFINITE,
                        ExecMode::Deterministic,
                    );
                    nm.advance(
                        &cx,
                        rem_evals,
                        &mut |cand_x: &[f64]| -> std::result::Result<f64, String> {
                            // Deduplicate identical clamped points (zero extra solver work!).
                            let existing_idx = state
                                .candidates
                                .iter()
                                .position(|c| c.discrete == disc && same_coords(&c.x, cand_x));
                            let idx = if let Some(i) = existing_idx {
                                i
                            } else {
                                let cid = state.candidates.len() + 1;
                                state.candidates.push(RaceCandidate {
                                    id: cid,
                                    x: cand_x.to_vec(),
                                    discrete: disc.clone(),
                                    status: CandidateStatus::Active,
                                    next_rung: 0,
                                    observations: Vec::new(),
                                    objective_interval: None,
                                    leader_interval_at_cancel: None,
                                    constraint_intervals: Vec::new(),
                                    cancel_rung: None,
                                    cancel_reason: None,
                                    cancelled_mid_solve: false,
                                    steps_used: 0,
                                    unknown_steps_used: 0,
                                    fine_point: None,
                                    audit_fine_raw_objective: None,
                                    audit_fine_scalar_objective: None,
                                    audit_fine_feasible: None,
                                    audit_would_have_won: None,
                                });
                                let new_i = state.candidates.len() - 1;
                                if let Err(err_or_stop) = run_candidate_rung(
                                    &mut state,
                                    new_i,
                                    0,
                                    false,
                                    &mut evals_this_call,
                                    &mut best_artifacts,
                                ) {
                                    state.candidates.pop();
                                    stopped_early = Some(err_or_stop);
                                    return Err("paused-or-failed".to_owned());
                                }
                                new_i
                            };
                            // On the first 2 initial simplex vertices, also run Rung 1
                            // (when >= 3 rungs exist) so Richardson `(R0, R1)` calibrates
                            // the coarse bias before NM takes contraction steps.
                            // Checked outside the `else` branch so pause/resume between
                            // R0 and R1 is bit-for-bit idempotent.
                            if fine_idx >= 2
                                && idx < (n + 1).min(2)
                                && !state.candidates[idx]
                                    .observations
                                    .iter()
                                    .any(|o| o.rung_index == 1)
                                && let Err(err_or_stop) = run_candidate_rung(
                                    &mut state,
                                    idx,
                                    1,
                                    false,
                                    &mut evals_this_call,
                                    &mut best_artifacts,
                                )
                            {
                                stopped_early = Some(err_or_stop);
                                return Err("paused-or-failed".to_owned());
                            }

                            // Compute bias-corrected merit at Rung 0 (or Rung 1 if evaluated).
                            let obs0 = &state.candidates[idx].observations[0];
                            let q_est = if let Some(obs1) =
                                state.candidates[idx].observations.iter().find(|o| o.rung_index == 1)
                            {
                                let a = state.calibration.objective.alpha_r1_to_fine.unwrap_or(1.0 / 3.0);
                                obs1.raw_objective + a * (obs1.raw_objective - obs0.raw_objective)
                            } else if let Some((hat, _)) =
                                state.calibration.objective.predict_from_r0(obs0.raw_objective)
                            {
                                hat
                            } else {
                                obs0.raw_objective
                            };
                            let (scalar_est, _) = scalarize_objective(obj, q_est);
                            let mut max_v = 0.0_f64;
                            for (ci, cspec) in study.spec.constraints.iter().enumerate() {
                                if let Some(&c0) = obs0.constraint_values.get(ci) {
                                    let c_est = state.calibration.constraints[ci]
                                        .predict_from_r0(c0)
                                        .map_or(c0, |(h, _)| h);
                                    max_v = max_v.max(constraint_residual(cspec, c_est).max(0.0));
                                }
                            }
                            let merit = scalar_est + 1.0e4 * max_v * max_v;
                            state.dfo_coarse_entries.push(DfoReplayEntry {
                                coords: cand_x.to_vec(),
                                merit,
                            });
                            Ok(merit)
                        },
                    )
                });

                if let Some(early) = stopped_early.take() {
                    match early {
                        Ok(stop) => {
                            run_status = stop;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                match adv {
                    Ok(rep) => {
                        if rep.stop != NelderMeadStop::Paused {
                            state.dfo_coarse_combo_idx += 1;
                            state.dfo_coarse_entries.clear();
                        }
                    }
                    Err(e) => {
                        return Err(Failure::refused("cli-assembly-study-dfo", e.to_string()));
                    }
                }
            }

            // Only top up if NM explored fewer than 3 distinct points (e.g. a
            // degenerate initial simplex), never inflating normal NM candidate pools.
            if run_status.0 == "completed" && n > 0 && state.candidates.len() < 3 {
                let target_pool = 3usize.min(dfo_total_budget);
                let extras = build_box_spread_points(&lo, &hi);
                for x_cand in extras {
                    if state.candidates.len() >= target_pool {
                        break;
                    }
                    if state
                        .candidates
                        .iter()
                        .any(|c| c.discrete == d_init && same_coords(&c.x, &x_cand))
                    {
                        continue;
                    }
                    let cid = state.candidates.len() + 1;
                    state.candidates.push(RaceCandidate {
                        id: cid,
                        x: x_cand,
                        discrete: d_init.clone(),
                        status: CandidateStatus::Active,
                        next_rung: 0,
                        observations: Vec::new(),
                        objective_interval: None,
                        leader_interval_at_cancel: None,
                        constraint_intervals: Vec::new(),
                        cancel_rung: None,
                        cancel_reason: None,
                        cancelled_mid_solve: false,
                        steps_used: 0,
                        unknown_steps_used: 0,
                        fine_point: None,
                        audit_fine_raw_objective: None,
                        audit_fine_scalar_objective: None,
                        audit_fine_feasible: None,
                        audit_would_have_won: None,
                    });
                    let idx = state.candidates.len() - 1;
                    if let Err(err_or_stop) = run_candidate_rung(
                        &mut state,
                        idx,
                        0,
                        false,
                        &mut evals_this_call,
                        &mut best_artifacts,
                    ) {
                        state.candidates.pop();
                        match err_or_stop {
                            Ok(stop) => {
                                run_status = stop;
                                break;
                            }
                            Err(e) => return Err(e),
                        }
                    }
                }
            }

            if run_status.0 == "completed" {
                state.phase = if has_coarse {
                    RacePhase::Calibration
                } else {
                    RacePhase::Complete
                };
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Leader Promotion & Refinement Calibration
    // -------------------------------------------------------------------------
    if state.phase == RacePhase::Calibration && run_status.0 == "completed" {
        // Pick the best Rung-0 candidate (lowest bias-corrected merit) as the first
        // candidate to promote through R_1 -> R_fine so we establish a true fine leader
        // and measure exact (R0, R1, R_fine) refinement error on THIS study.
        let best_coarse_idx = pick_best_coarse_candidate(&state, study, obj);
        if let Some(lead_idx) = best_coarse_idx {
            for r in 1..=fine_idx {
                if state.candidates[lead_idx].status != CandidateStatus::Active {
                    break;
                }
                if let Err(err_or_stop) = run_candidate_rung(
                    &mut state,
                    lead_idx,
                    r,
                    false,
                    &mut evals_this_call,
                    &mut best_artifacts,
                ) {
                    match err_or_stop {
                        Ok(stop) => {
                            run_status = stop;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        // Ensure at least one spread companion has Rung 1 (when >= 3 rungs) so the
        // affine bias variation across the design space is measured, not assumed zero.
        if run_status.0 == "completed" && fine_idx >= 2 {
            let r1_count = state
                .candidates
                .iter()
                .filter(|c| c.observations.iter().any(|o| o.rung_index == 1))
                .count();
            if r1_count < 2
                && let Some(spread_idx) = pick_furthest_coarse_candidate(&state, best_coarse_idx)
                && state.candidates[spread_idx].status == CandidateStatus::Active
            {
                if let Err(err_or_stop) = run_candidate_rung(
                    &mut state,
                    spread_idx,
                    1,
                    false,
                    &mut evals_this_call,
                    &mut best_artifacts,
                ) {
                    match err_or_stop {
                        Ok(stop) => {
                            run_status = stop;
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        if run_status.0 == "completed" {
            state.phase = RacePhase::Tournament;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Interleaved Interval Tournament & Real Cx Cancellation
    // -------------------------------------------------------------------------
    if state.phase == RacePhase::Tournament && run_status.0 == "completed" {
        loop {
            // Recompute every active candidate's current error intervals from the latest
            // calibration and cancel any provably losing or constraint-violating candidate
            // via a real CancelGate/Cx trip!
            let mut active_with_priority: Vec<(usize, f64, usize)> = Vec::new();
            for idx in 0..state.candidates.len() {
                if state.candidates[idx].status != CandidateStatus::Active {
                    continue;
                }
                let (obj_iv, c_ivs) =
                    compute_candidate_intervals(&state.candidates[idx], &state.calibration, study, obj);
                state.candidates[idx].objective_interval = Some(obj_iv);
                state.candidates[idx].constraint_intervals = c_ivs.clone();

                // Rule 3: Cancel if ANY constraint violation is certain (`v_lo > 0`).
                if let Some((ci, v_iv)) = c_ivs
                    .iter()
                    .enumerate()
                    .find(|(_, [v_lo, _])| *v_lo > 0.0)
                {
                    let cancel_gate = Arc::new(CancelGate::new_clock_free());
                    cancel_gate.request();
                    // Trip the real `Cx` checkpoint before cancelling further rungs.
                    let cx_cancelled = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
                        let cx = Cx::new(
                            &cancel_gate,
                            arena,
                            StreamKey {
                                seed: study.spec.seed,
                                kernel_id: 2913,
                                tile: 3,
                                iteration: state.candidates[idx].id as u64,
                            },
                            Budget::INFINITE,
                            ExecMode::Deterministic,
                        );
                        cx.checkpoint().is_err()
                    });
                    debug_assert!(cx_cancelled);
                    let cur_rung = state.candidates[idx]
                        .observations
                        .last()
                        .map_or(0, |o| o.rung_index);
                    let cname = study.spec.constraints[ci].name.clone();
                    let reason = format!(
                        "constraint-certain-violation({cname}: [{:.4e}, {:.4e}])",
                        v_iv[0], v_iv[1]
                    );
                    state.candidates[idx].status = CandidateStatus::Cancelled;
                    state.candidates[idx].cancel_rung = Some(cur_rung);
                    state.candidates[idx].cancel_reason = Some(reason.clone());
                    state.candidates[idx].leader_interval_at_cancel = state.leader_interval;
                    state.event_log.push(RaceLogEntry {
                        candidate_id: state.candidates[idx].id,
                        resolution: state.ladder.rungs[cur_rung].label.clone(),
                        interval: Some(*v_iv),
                        action: "cancelled".to_owned(),
                        reason,
                        steps: 0,
                        unknowns: 0,
                        unknown_steps: 0,
                    });
                    continue;
                }

                // Rule 2: Cancel if best end of candidate interval is strictly worse than
                // worst end of feasible leader's interval (`obj_lo > leader_hi`).
                if let Some([l_lo, l_hi]) = state.leader_interval
                    && obj_iv[0] > l_hi
                {
                    let cancel_gate = Arc::new(CancelGate::new_clock_free());
                    cancel_gate.request();
                    let cx_cancelled = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
                        let cx = Cx::new(
                            &cancel_gate,
                            arena,
                            StreamKey {
                                seed: study.spec.seed,
                                kernel_id: 2913,
                                tile: 2,
                                iteration: state.candidates[idx].id as u64,
                            },
                            Budget::INFINITE,
                            ExecMode::Deterministic,
                        );
                        cx.checkpoint().is_err()
                    });
                    debug_assert!(cx_cancelled);
                    let cur_rung = state.candidates[idx]
                        .observations
                        .last()
                        .map_or(0, |o| o.rung_index);
                    let reason = format!(
                        "dominated-by-leader(cand_lo={:.6e} > leader_hi={:.6e}; leader=[{:.6e}, {:.6e}])",
                        obj_iv[0], l_hi, l_lo, l_hi
                    );
                    state.candidates[idx].status = CandidateStatus::Cancelled;
                    state.candidates[idx].cancel_rung = Some(cur_rung);
                    state.candidates[idx].cancel_reason = Some(reason.clone());
                    state.candidates[idx].leader_interval_at_cancel = Some([l_lo, l_hi]);
                    state.event_log.push(RaceLogEntry {
                        candidate_id: state.candidates[idx].id,
                        resolution: state.ladder.rungs[cur_rung].label.clone(),
                        interval: Some(obj_iv),
                        action: "cancelled".to_owned(),
                        reason,
                        steps: 0,
                        unknowns: 0,
                        unknown_steps: 0,
                    });
                    continue;
                }

                active_with_priority.push((idx, obj_iv[0], state.candidates[idx].id));
            }

            if active_with_priority.is_empty() {
                break;
            }
            // Refine the most promising remaining contender (lowest best-end `obj_lo`) by 1 rung!
            active_with_priority.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
            let pick_idx = active_with_priority[0].0;
            let next_rung = state.candidates[pick_idx].next_rung.min(fine_idx);
            state.event_log.push(RaceLogEntry {
                candidate_id: state.candidates[pick_idx].id,
                resolution: state.ladder.rungs[next_rung].label.clone(),
                interval: state.candidates[pick_idx].objective_interval,
                action: "promoted".to_owned(),
                reason: "interval-overlaps-leader".to_owned(),
                steps: 0,
                unknowns: 0,
                unknown_steps: 0,
            });
            if let Err(err_or_stop) = run_candidate_rung(
                &mut state,
                pick_idx,
                next_rung,
                false,
                &mut evals_this_call,
                &mut best_artifacts,
            ) {
                match err_or_stop {
                    Ok(stop) => {
                        run_status = stop;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        if run_status.0 == "completed" {
            state.phase = if state.audit_enabled {
                RacePhase::Audit
            } else {
                RacePhase::Complete
            };
        }
    }

    // -------------------------------------------------------------------------
    // Phase 4: Optional Audit (finish every cancelled candidate at fine!)
    // -------------------------------------------------------------------------
    if state.phase == RacePhase::Audit && run_status.0 == "completed" {
        for idx in 0..state.candidates.len() {
            if state.candidates[idx].status != CandidateStatus::Cancelled
                || state.candidates[idx].audit_fine_scalar_objective.is_some()
            {
                continue;
            }
            if let Err(err_or_stop) = run_candidate_rung(
                &mut state,
                idx,
                fine_idx,
                true,
                &mut evals_this_call,
                &mut best_artifacts,
            ) {
                match err_or_stop {
                    Ok(stop) => {
                        run_status = stop;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        if run_status.0 == "completed" {
            state.phase = RacePhase::Complete;
        }
    }

    // Build canonical `DesignCheckpoint` & `DesignRunOutcome` so existing
    // `report`, `package`, `explain`, `GoodhartGuard`, and `resume` work cleanly.
    let mut iterates: Vec<DesignIterate> = Vec::new();
    let mut best_point: Option<DesignEvalPoint> = None;
    if let Some(lid) = state.leader_id
        && let Some(lc) = state.candidates.iter().find(|c| c.id == lid)
    {
        best_point = lc.fine_point.clone();
    }
    for c in &state.candidates {
        if let Some(fp) = &c.fine_point {
            iterates.push(DesignIterate {
                iter: iterates.len() + 1,
                evals_used: iterates.len() + 1,
                x: fp.x.clone(),
                discrete: fp.discrete.clone(),
                raw_objective_qoi: fp.raw_objective_qoi,
                scalar_objective: fp.scalar_objective,
                max_violation: fp.max_violation,
                feasible: fp.feasible,
                kkt_residual: None,
                kkt_state: None,
                step_norm: 0.0,
                energy_residual_j: fp.energy_residual_j,
                worst_scenario: fp.worst_scenario.clone(),
            });
        }
    }

    let x_cur = best_point
        .as_ref()
        .map(|b| b.x.clone())
        .or_else(|| state.candidates.last().map(|c| c.x.clone()))
        .unwrap_or(x_init);
    let discrete_cur = best_point
        .as_ref()
        .map(|b| b.discrete.clone())
        .or_else(|| state.candidates.last().map(|c| c.discrete.clone()))
        .unwrap_or(d_init);

    let (optimum_budget, optimum_budget_target, incumbent_rebuilt) = if run_status.0 == "completed"
        && let Some(best) = &best_point
    {
        let rebuilt = best_artifacts.is_none();
        let qb = evaluator.evaluate_optimum_budget(
            study,
            best,
            best_artifacts.as_ref(),
            wall_total(),
        )?;
        let target = qb.as_ref().map(|_| "accepted-incumbent");
        (qb, target, rebuilt)
    } else {
        (None, None, false)
    };

    let mut goodhart_probes = 0usize;
    let initial_obj = iterates.first().map(|r| r.scalar_objective);
    let goodhart = evaluate_design_goodhart(
        &study.spec.name,
        run_status.0,
        &run_status.1,
        &lo,
        &hi,
        initial_obj,
        best_point.as_ref(),
        optimum_budget.as_ref().map(|(qb, _, _)| qb),
        0,
        wall_total() >= study.effective_wall_budget_s,
        |probe_x| {
            if wall_total() >= study.effective_wall_budget_s {
                return Ok(None);
            }
            let Some(best) = &best_point else {
                return Ok(None);
            };
            goodhart_probes += 1;
            evaluator
                .probe_goodhart(study, probe_x, &best.discrete)
                .map_err(|e| format!("{}: {}", e.code, e.message))
        },
    );
    let _ = goodhart_probes;

    let wall_consumed_s = wall_total();
    let total_finished = iterates.len();
    let report = state.to_report();
    let total_steps = state.total_steps;
    let total_unknown_steps = state.total_unknown_steps;
    let fine_unit_steps = state.fine_unit_steps;
    let fine_unit_unknowns = state.fine_unit_unknowns;

    let ckpt = DesignCheckpoint {
        study_id: study.study_id.to_hex(),
        solver_used: MULTIFIDELITY_SOLVER_NAME.to_owned(),
        adjoint_refusal_reason: None,
        gradient_verification: None,
        probe_gradient_verifications: Vec::new(),
        x_cur,
        discrete_cur,
        cur_pt: None,
        multipliers: vec![0.0_f64; m],
        rho: 0.0,
        outer_updates: 0,
        prev_outer_kkt: None,
        prev_x: None,
        prev_grad: None,
        cached_al_grad: None,
        cached_lag_grad: None,
        dfo_combo_idx: 0,
        dfo_combo_entries: Vec::new(),
        completed_iters: total_finished,
        evals_used: total_finished.min(study.spec.max_evals),
        verification_evals: 0,
        failed_trial_evals: 0,
        rejected_trial_count: 0,
        last_rejected_trial: None,
        iterates,
        best_point,
        incumbent_kkt: None,
        total_steps,
        total_unknown_steps,
        fine_unit_steps,
        fine_unit_unknowns,
        multifidelity: Some(state),
    };

    let budget = BudgetSummary {
        max_evals: study.spec.max_evals,
        evals_used: ckpt.evals_used,
        evals_remaining: study.spec.max_evals.saturating_sub(ckpt.evals_used),
        verification_evals: 0,
        failed_trial_evals: 0,
        effective_wall_budget_s: study.effective_wall_budget_s,
        wall_consumed_s,
        wall_remaining_s: (study.effective_wall_budget_s - wall_consumed_s).max(0.0),
        effective_mem_budget_bytes: study.effective_mem_budget_bytes,
        estimated_mem_bytes: study.estimated_mem_bytes,
    };

    Ok(DesignRunOutcome {
        status: run_status.0,
        stop_reason: run_status.1,
        checkpoint: ckpt,
        optimum_budget,
        optimum_budget_target,
        incumbent_rebuilt,
        budget,
        goodhart,
        pruning_mode: opts.mode_label(),
        multifidelity_report: Some(report),
    })
}

fn build_box_spread_points(lo: &[f64], hi: &[f64]) -> Vec<Vec<f64>> {
    let fracs = [0.0_f64, 1.0, 0.5, 0.25, 0.75, 0.15, 0.85];
    fracs
        .iter()
        .map(|&f| {
            lo.iter()
                .zip(hi)
                .map(|(&a, &b)| a + f * (b - a))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn pick_best_coarse_candidate(
    state: &MultifidelityRaceState,
    study: &AdmittedStudy,
    obj: &ObjectiveSpec,
) -> Option<usize> {
    let mut best: Option<(usize, bool, f64, f64)> = None;
    for (idx, c) in state.candidates.iter().enumerate() {
        let Some(obs0) = c.observations.first() else {
            continue;
        };
        let q_est = if let Some(obs1) = c.observations.iter().find(|o| o.rung_index == 1) {
            let a = state
                .calibration
                .objective
                .alpha_r1_to_fine
                .unwrap_or(1.0 / 3.0);
            obs1.raw_objective + a * (obs1.raw_objective - obs0.raw_objective)
        } else if let Some((h, _)) = state
            .calibration
            .objective
            .predict_from_r0(obs0.raw_objective)
        {
            h
        } else {
            obs0.raw_objective
        };
        let (sc, _) = scalarize_objective(obj, q_est);
        let mut max_v = 0.0_f64;
        for (ci, cs) in study.spec.constraints.iter().enumerate() {
            if let Some(&v0) = obs0.constraint_values.get(ci) {
                let c_est = state.calibration.constraints[ci]
                    .predict_from_r0(v0)
                    .map_or(v0, |(h, _)| h);
                max_v = max_v.max(constraint_residual(cs, c_est).max(0.0));
            }
        }
        let feas = max_v == 0.0;
        let better = match best {
            None => true,
            Some((_, bf, bsc, bv)) => {
                (feas && !bf)
                    || (feas && bf && sc < bsc)
                    || (!feas && !bf && (max_v < bv || (max_v == bv && sc < bsc)))
            }
        };
        if better {
            best = Some((idx, feas, sc, max_v));
        }
    }
    best.map(|(idx, _, _, _)| idx)
}

fn pick_furthest_coarse_candidate(
    state: &MultifidelityRaceState,
    leader_idx: Option<usize>,
) -> Option<usize> {
    let l_q0 = leader_idx
        .and_then(|i| state.candidates.get(i))
        .and_then(|c| c.observations.first())
        .map(|o| o.raw_objective)?;
    let mut best: Option<(usize, f64)> = None;
    for (idx, c) in state.candidates.iter().enumerate() {
        if Some(idx) == leader_idx || c.observations.iter().any(|o| o.rung_index == 1) {
            continue;
        }
        let Some(obs0) = c.observations.first() else {
            continue;
        };
        let d = (obs0.raw_objective - l_q0).abs();
        if best.is_none_or(|(_, bd)| d > bd) {
            best = Some((idx, d));
        }
    }
    best.map(|(i, _)| i)
}

/// Compute objective scalar interval `[obj_lo, obj_hi]` and per-constraint
/// violation intervals `[v_lo, v_hi]` for a candidate at its current rung.
pub(super) fn compute_candidate_intervals(
    cand: &RaceCandidate,
    cal: &RaceCalibration,
    study: &AdmittedStudy,
    obj: &ObjectiveSpec,
) -> ([f64; 2], Vec<[f64; 2]>) {
    let obs0 = cand.observations.iter().find(|o| o.rung_index == 0);
    let obs1 = cand.observations.iter().find(|o| o.rung_index == 1);
    let obj_iv = match (obs0, obs1) {
        (Some(o0), Some(o1)) => {
            if let Some((hat, hw)) = cal.objective.predict_from_r1(o0.raw_objective, o1.raw_objective)
            {
                scalar_interval_for_raw(obj, hat - hw, hat + hw)
            } else {
                let hw = (o1.raw_objective - o0.raw_objective).abs().max(1e-6);
                scalar_interval_for_raw(obj, o1.raw_objective - hw, o1.raw_objective + hw)
            }
        }
        (Some(o0), None) => {
            if let Some((hat, hw)) = cal.objective.predict_from_r0(o0.raw_objective) {
                scalar_interval_for_raw(obj, hat - hw, hat + hw)
            } else {
                [f64::NEG_INFINITY, f64::INFINITY]
            }
        }
        _ => [f64::NEG_INFINITY, f64::INFINITY],
    };

    let mut c_ivs = Vec::with_capacity(study.spec.constraints.len());
    for (ci, cs) in study.spec.constraints.iter().enumerate() {
        let c0 = obs0.and_then(|o| o.constraint_values.get(ci).copied());
        let c1 = obs1.and_then(|o| o.constraint_values.get(ci).copied());
        let iv = match (c0, c1) {
            (Some(v0), Some(v1)) => {
                if let Some((hat, hw)) = cal.constraints[ci].predict_from_r1(v0, v1) {
                    violation_interval_for_raw(cs, hat - hw, hat + hw)
                } else {
                    let hw = (v1 - v0).abs().max(1e-6);
                    violation_interval_for_raw(cs, v1 - hw, v1 + hw)
                }
            }
            (Some(v0), None) => {
                if let Some((hat, hw)) = cal.constraints[ci].predict_from_r0(v0) {
                    violation_interval_for_raw(cs, hat - hw, hat + hw)
                } else {
                    [f64::NEG_INFINITY, f64::INFINITY]
                }
            }
            _ => [f64::NEG_INFINITY, f64::INFINITY],
        };
        c_ivs.push(iv);
    }
    (obj_iv, c_ivs)
}

// ---------------------------------------------------------------------------
// Exact JSON serialization & deserialization for checkpoint resume & ledger
// ---------------------------------------------------------------------------

fn quoted(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn fmt_f64_json(v: f64) -> String {
    if v.is_finite() {
        format!("{:.17e}", if v == 0.0 { 0.0 } else { v })
    } else {
        "null".to_owned()
    }
}

fn f64_bits_hex(v: f64) -> String {
    format!("{:016x}", v.to_bits())
}

fn parse_f64_bits_hex(s: &str) -> Result<f64> {
    let bits = u64::from_str_radix(s, 16).map_err(|_| {
        Failure::refused(
            "cli-assembly-study-resume-corrupt",
            format!("invalid f64 bit hex `{s}`"),
        )
    })?;
    Ok(f64::from_bits(bits))
}

fn serialize_interval(iv: Option<[f64; 2]>) -> String {
    iv.map_or_else(
        || "null".to_owned(),
        |[a, b]| format!("[{},{}]", fmt_f64_json(a), fmt_f64_json(b)),
    )
}

fn serialize_race_candidate(c: &RaceCandidate) -> String {
    let mut out = String::from("{");
    let _ = write!(out, "\"id\":{},\"x\":[", c.id);
    for (i, &v) in c.x.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&fmt_f64_json(v));
    }
    out.push_str("],\"x_bits\":[");
    for (i, &v) in c.x.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&quoted(&f64_bits_hex(v)));
    }
    out.push_str("],\"discrete\":[");
    for (i, &d) in c.discrete.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{d}");
    }
    let _ = write!(
        out,
        "],\"status\":{},\"next_rung\":{},\"objective_interval\":{},\"leader_interval_at_cancel\":{},\"constraint_intervals\":[",
        quoted(c.status.as_str()),
        c.next_rung,
        serialize_interval(c.objective_interval),
        serialize_interval(c.leader_interval_at_cancel),
    );
    for (i, &iv) in c.constraint_intervals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&serialize_interval(Some(iv)));
    }
    let _ = write!(
        out,
        "],\"cancel_rung\":{},\"cancel_reason\":{},\"cancelled_mid_solve\":{},\"steps_used\":{},\"unknown_steps_used\":{},\"audit_fine_raw_objective\":{},\"audit_fine_scalar_objective\":{},\"audit_fine_feasible\":{},\"audit_would_have_won\":{},\"observations\":[",
        c.cancel_rung
            .map_or_else(|| "null".to_owned(), |r| r.to_string()),
        c.cancel_reason
            .as_deref()
            .map_or_else(|| "null".to_owned(), quoted),
        c.cancelled_mid_solve,
        c.steps_used,
        c.unknown_steps_used,
        c.audit_fine_raw_objective
            .map_or_else(|| "null".to_owned(), fmt_f64_json),
        c.audit_fine_scalar_objective
            .map_or_else(|| "null".to_owned(), fmt_f64_json),
        c.audit_fine_feasible
            .map_or_else(|| "null".to_owned(), |b| b.to_string()),
        c.audit_would_have_won
            .map_or_else(|| "null".to_owned(), |b| b.to_string()),
    );
    for (i, o) in c.observations.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"rung_index\":{},\"resolution_label\":{},\"raw_bits\":{},\"scalar_bits\":{},\"max_viol_bits\":{},\"feasible\":{},\"steps\":{},\"unknowns\":{},\"energy_bits\":{},\"plan_hash\":{},\"c_val_bits\":[",
            o.rung_index,
            quoted(&o.resolution_label),
            quoted(&f64_bits_hex(o.raw_objective)),
            quoted(&f64_bits_hex(o.scalar_objective)),
            quoted(&f64_bits_hex(o.max_violation)),
            o.feasible,
            o.steps,
            o.unknowns,
            o.energy_residual_j
                .map_or_else(|| "null".to_owned(), |e| quoted(&f64_bits_hex(e))),
            quoted(&o.plan_hash),
        );
        for (j, &cv) in o.constraint_values.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&quoted(&f64_bits_hex(cv)));
        }
        out.push_str("],\"c_viol_bits\":[");
        for (j, &gv) in o.constraint_violations.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&quoted(&f64_bits_hex(gv)));
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

pub(super) fn serialize_race_state(s: &MultifidelityRaceState) -> String {
    let mut out = String::from("{");
    let _ = write!(
        out,
        "\"audit_enabled\":{},\"phase\":{},\"axis\":{},\"objective_unit\":{},\"constraint_units\":[",
        s.audit_enabled,
        quoted(s.phase.as_str()),
        quoted(&s.ladder.axis),
        quoted(&s.objective_unit),
    );
    for (i, u) in s.constraint_units.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&quoted(u));
    }
    out.push_str("],\"rungs\":[");
    for (i, r) in s.ladder.rungs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let spec_json = match &r.override_spec {
            ResolutionOverride::DeclaredFine => "{\"kind\":\"fine\"}".to_owned(),
            ResolutionOverride::TimeStep { dt_s } => {
                format!(
                    "{{\"kind\":\"time-step\",\"dt_bits\":{}}}",
                    quoted(&f64_bits_hex(*dt_s))
                )
            }
            ResolutionOverride::VoxelGrid {
                nx,
                ny_fluid,
                ny_solid,
                nz,
                dt_s,
            } => format!(
                "{{\"kind\":\"voxel-grid\",\"nx\":{nx},\"ny_fluid\":{ny_fluid},\"ny_solid\":{ny_solid},\"nz\":{nz},\"dt_bits\":{}}}",
                dt_s.map_or_else(|| "null".to_owned(), |d| quoted(&f64_bits_hex(d)))
            ),
        };
        let _ = write!(
            out,
            "{{\"index\":{},\"label\":{},\"spec\":{spec_json},\"expected_steps\":{},\"expected_unknowns\":{},\"is_fine\":{}}}",
            r.index,
            quoted(&r.label),
            r.expected_steps,
            r.expected_unknowns,
            r.is_fine,
        );
    }
    out.push_str("],\"candidates\":[");
    for (i, c) in s.candidates.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&serialize_race_candidate(c));
    }
    let _ = write!(
        out,
        "],\"leader_id\":{},\"leader_interval\":{},\"dfo_coarse_combo_idx\":{},\"dfo_coarse_entries\":[",
        s.leader_id
            .map_or_else(|| "null".to_owned(), |id| id.to_string()),
        serialize_interval(s.leader_interval),
        s.dfo_coarse_combo_idx,
    );
    for (i, e) in s.dfo_coarse_entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"coords_bits\":[");
        for (j, &v) in e.coords.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&quoted(&f64_bits_hex(v)));
        }
        let _ = write!(out, "],\"merit_bits\":{}}}", quoted(&f64_bits_hex(e.merit)));
    }
    out.push_str("],\"planned_queue\":[");
    for (i, (xs, ds)) in s.planned_queue.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"x_bits\":[");
        for (j, &v) in xs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&quoted(&f64_bits_hex(v)));
        }
        out.push_str("],\"discrete\":[");
        for (j, &d) in ds.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d}");
        }
        out.push_str("]}");
    }
    let _ = write!(
        out,
        "],\"planned_cursor\":{},\"total_steps\":{},\"total_unknown_steps\":{},\"audit_steps\":{},\"audit_unknown_steps\":{},\"fine_unit_steps\":{},\"fine_unit_unknowns\":{},\"rung_evals_used\":{},\"event_log\":[",
        s.planned_cursor,
        s.total_steps,
        s.total_unknown_steps,
        s.audit_steps,
        s.audit_unknown_steps,
        s.fine_unit_steps,
        s.fine_unit_unknowns,
        s.rung_evals_used,
    );
    for (i, e) in s.event_log.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"candidate_id\":{},\"resolution\":{},\"interval\":{},\"action\":{},\"reason\":{},\"steps\":{},\"unknowns\":{},\"unknown_steps\":{}}}",
            e.candidate_id,
            quoted(&e.resolution),
            serialize_interval(e.interval),
            quoted(&e.action),
            quoted(&e.reason),
            e.steps,
            e.unknowns,
            e.unknown_steps,
        );
    }
    out.push_str("]}");
    out
}

pub(super) fn parse_race_state(v: &JsonValue) -> Result<MultifidelityRaceState> {
    let bad = |msg: &str| Failure::refused("cli-assembly-study-resume-corrupt", msg.to_owned());
    let audit_enabled = matches!(v.get("audit_enabled"), Some(JsonValue::Bool(true)));
    let phase = RacePhase::from_str(v.str_field("phase").ok_or_else(|| bad("missing phase"))?)?;
    let axis = v.str_field("axis").unwrap_or("none").to_owned();
    let objective_unit = v.str_field("objective_unit").unwrap_or("SI").to_owned();
    let constraint_units: Vec<String> = v
        .get("constraint_units")
        .and_then(JsonValue::as_array)
        .map(|a| {
            a.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let parse_u64 = |obj: &JsonValue, k: &str| -> Result<u64> {
        obj.f64_field(k)
            .filter(|n| n.is_finite() && *n >= 0.0)
            .map(|n| n.round() as u64)
            .ok_or_else(|| bad(&format!("missing/bad u64 `{k}`")))
    };
    let parse_iv = |val: Option<&JsonValue>| -> Option<[f64; 2]> {
        let arr = val?.as_array()?;
        if arr.len() != 2 {
            return None;
        }
        Some([arr[0].as_f64()?, arr[1].as_f64()?])
    };
    let parse_bits_vec = |obj: &JsonValue, k: &str| -> Result<Vec<f64>> {
        let arr = obj
            .get(k)
            .and_then(JsonValue::as_array)
            .ok_or_else(|| bad(&format!("missing `{k}`")))?;
        let mut out = Vec::with_capacity(arr.len());
        for it in arr {
            let s = it.as_str().ok_or_else(|| bad(&format!("bad hex in `{k}`")))?;
            out.push(parse_f64_bits_hex(s)?);
        }
        Ok(out)
    };

    let rungs_arr = v
        .get("rungs")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| bad("missing rungs"))?;
    let mut rungs = Vec::with_capacity(rungs_arr.len());
    for item in rungs_arr {
        let sp = item.get("spec").ok_or_else(|| bad("missing rung spec"))?;
        let override_spec = match sp.str_field("kind").ok_or_else(|| bad("missing spec kind"))? {
            "fine" => ResolutionOverride::DeclaredFine,
            "time-step" => ResolutionOverride::TimeStep {
                dt_s: parse_f64_bits_hex(
                    sp.str_field("dt_bits").ok_or_else(|| bad("missing dt_bits"))?,
                )?,
            },
            "voxel-grid" => ResolutionOverride::VoxelGrid {
                nx: parse_u64(sp, "nx")? as usize,
                ny_fluid: parse_u64(sp, "ny_fluid")? as usize,
                ny_solid: parse_u64(sp, "ny_solid")? as usize,
                nz: parse_u64(sp, "nz")? as usize,
                dt_s: match sp.str_field("dt_bits") {
                    Some(h) => Some(parse_f64_bits_hex(h)?),
                    None => None,
                },
            },
            other => return Err(bad(&format!("unknown rung kind `{other}`"))),
        };
        rungs.push(ResolutionRung {
            index: parse_u64(item, "index")? as usize,
            label: item.str_field("label").unwrap_or("").to_owned(),
            override_spec,
            expected_steps: parse_u64(item, "expected_steps")?,
            expected_unknowns: parse_u64(item, "expected_unknowns")?,
            is_fine: matches!(item.get("is_fine"), Some(JsonValue::Bool(true))),
        });
    }
    let ladder = ResolutionLadder { axis, rungs };
    let fine_idx = ladder.fine_index();

    let cands_arr = v
        .get("candidates")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| bad("missing candidates"))?;
    let mut candidates = Vec::with_capacity(cands_arr.len());
    let mut cal = RaceCalibration::new(constraint_units.len());

    for item in cands_arr {
        let id = parse_u64(item, "id")? as usize;
        let x = parse_bits_vec(item, "x_bits")?;
        let discrete: Vec<usize> = item
            .get("discrete")
            .and_then(JsonValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(JsonValue::as_f64)
                    .map(|n| n.round() as usize)
                    .collect()
            })
            .unwrap_or_default();
        let status =
            CandidateStatus::from_str(item.str_field("status").ok_or_else(|| bad("missing status"))?)?;
        let next_rung = parse_u64(item, "next_rung")? as usize;
        let obs_arr = item
            .get("observations")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| bad("missing observations"))?;
        let mut observations = Vec::with_capacity(obs_arr.len());
        for o in obs_arr {
            observations.push(RungObservation {
                rung_index: parse_u64(o, "rung_index")? as usize,
                resolution_label: o.str_field("resolution_label").unwrap_or("").to_owned(),
                raw_objective: parse_f64_bits_hex(
                    o.str_field("raw_bits").ok_or_else(|| bad("missing raw_bits"))?,
                )?,
                scalar_objective: parse_f64_bits_hex(
                    o.str_field("scalar_bits")
                        .ok_or_else(|| bad("missing scalar_bits"))?,
                )?,
                constraint_values: parse_bits_vec(o, "c_val_bits")?,
                constraint_violations: parse_bits_vec(o, "c_viol_bits")?,
                max_violation: parse_f64_bits_hex(
                    o.str_field("max_viol_bits")
                        .ok_or_else(|| bad("missing max_viol_bits"))?,
                )?,
                feasible: matches!(o.get("feasible"), Some(JsonValue::Bool(true))),
                steps: parse_u64(o, "steps")?,
                unknowns: parse_u64(o, "unknowns")?,
                energy_residual_j: match o.str_field("energy_bits") {
                    Some(h) => Some(parse_f64_bits_hex(h)?),
                    None => None,
                },
                plan_hash: o.str_field("plan_hash").unwrap_or("").to_owned(),
            });
        }
        // Reconstruct online calibration deterministically from observed multi-rung anchors.
        let q0 = observations
            .iter()
            .find(|o| o.rung_index == 0)
            .map(|o| o.raw_objective);
        let q1 = if fine_idx >= 2 {
            observations
                .iter()
                .find(|o| o.rung_index == 1)
                .map(|o| o.raw_objective)
        } else {
            None
        };
        let qf = observations
            .iter()
            .find(|o| o.rung_index == fine_idx)
            .map(|o| o.raw_objective);
        if let Some(v0) = q0
            && (q1.is_some() || qf.is_some())
        {
            cal.objective.record_anchor(v0, q1, qf);
            for ci in 0..cal.constraints.len() {
                let c0 = observations
                    .iter()
                    .find(|o| o.rung_index == 0)
                    .and_then(|o| o.constraint_values.get(ci).copied());
                let c1 = if fine_idx >= 2 {
                    observations
                        .iter()
                        .find(|o| o.rung_index == 1)
                        .and_then(|o| o.constraint_values.get(ci).copied())
                } else {
                    None
                };
                let cf = observations
                    .iter()
                    .find(|o| o.rung_index == fine_idx)
                    .and_then(|o| o.constraint_values.get(ci).copied());
                if let Some(cv0) = c0 {
                    cal.constraints[ci].record_anchor(cv0, c1, cf);
                }
            }
        }
        let fine_point = observations
            .iter()
            .find(|o| o.rung_index == fine_idx)
            .map(|fo| DesignEvalPoint {
                x: x.clone(),
                discrete: discrete.clone(),
                raw_objective_qoi: fo.raw_objective,
                objective_unit: objective_unit.clone(),
                scalar_objective: fo.scalar_objective,
                constraint_values: fo.constraint_values.clone(),
                constraint_units: constraint_units.clone(),
                constraint_violations: fo.constraint_violations.clone(),
                max_violation: fo.max_violation,
                feasible: fo.feasible,
                energy_residual_j: fo.energy_residual_j,
                steps: fo.steps as usize,
                plan_hash: fo.plan_hash.clone(),
                worst_scenario: None,
                scenario_results: Vec::new(),
            });
        let constraint_intervals = item
            .get("constraint_intervals")
            .and_then(JsonValue::as_array)
            .map(|a| a.iter().filter_map(|iv| parse_iv(Some(iv))).collect())
            .unwrap_or_default();
        candidates.push(RaceCandidate {
            id,
            x,
            discrete,
            status,
            next_rung,
            observations,
            objective_interval: parse_iv(item.get("objective_interval")),
            leader_interval_at_cancel: parse_iv(item.get("leader_interval_at_cancel")),
            constraint_intervals,
            cancel_rung: item.f64_field("cancel_rung").map(|n| n.round() as usize),
            cancel_reason: item.str_field("cancel_reason").map(str::to_owned),
            cancelled_mid_solve: matches!(
                item.get("cancelled_mid_solve"),
                Some(JsonValue::Bool(true))
            ),
            steps_used: parse_u64(item, "steps_used")?,
            unknown_steps_used: parse_u64(item, "unknown_steps_used")?,
            fine_point,
            audit_fine_raw_objective: item.f64_field("audit_fine_raw_objective"),
            audit_fine_scalar_objective: item.f64_field("audit_fine_scalar_objective"),
            audit_fine_feasible: match item.get("audit_fine_feasible") {
                Some(JsonValue::Bool(b)) => Some(*b),
                _ => None,
            },
            audit_would_have_won: match item.get("audit_would_have_won") {
                Some(JsonValue::Bool(b)) => Some(*b),
                _ => None,
            },
        });
    }

    let dfo_coarse_entries = v
        .get("dfo_coarse_entries")
        .and_then(JsonValue::as_array)
        .map(|arr| -> Result<Vec<DfoReplayEntry>> {
            let mut out = Vec::with_capacity(arr.len());
            for it in arr {
                out.push(DfoReplayEntry {
                    coords: parse_bits_vec(it, "coords_bits")?,
                    merit: parse_f64_bits_hex(
                        it.str_field("merit_bits")
                            .ok_or_else(|| bad("missing merit_bits"))?,
                    )?,
                });
            }
            Ok(out)
        })
        .transpose()?
        .unwrap_or_default();

    let planned_queue = v
        .get("planned_queue")
        .and_then(JsonValue::as_array)
        .map(|arr| -> Result<Vec<(Vec<f64>, Vec<usize>)>> {
            let mut out = Vec::with_capacity(arr.len());
            for it in arr {
                let xs = parse_bits_vec(it, "x_bits")?;
                let ds: Vec<usize> = it
                    .get("discrete")
                    .and_then(JsonValue::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(JsonValue::as_f64)
                            .map(|n| n.round() as usize)
                            .collect()
                    })
                    .unwrap_or_default();
                out.push((xs, ds));
            }
            Ok(out)
        })
        .transpose()?
        .unwrap_or_default();

    let event_log = v
        .get("event_log")
        .and_then(JsonValue::as_array)
        .map(|arr| -> Result<Vec<RaceLogEntry>> {
            let mut out = Vec::with_capacity(arr.len());
            for it in arr {
                out.push(RaceLogEntry {
                    candidate_id: parse_u64(it, "candidate_id")? as usize,
                    resolution: it.str_field("resolution").unwrap_or("").to_owned(),
                    interval: parse_iv(it.get("interval")),
                    action: it.str_field("action").unwrap_or("").to_owned(),
                    reason: it.str_field("reason").unwrap_or("").to_owned(),
                    steps: parse_u64(it, "steps")?,
                    unknowns: parse_u64(it, "unknowns")?,
                    unknown_steps: parse_u64(it, "unknown_steps")?,
                });
            }
            Ok(out)
        })
        .transpose()?
        .unwrap_or_default();

    Ok(MultifidelityRaceState {
        audit_enabled,
        ladder,
        phase,
        objective_unit,
        constraint_units,
        candidates,
        calibration: cal,
        leader_id: v.f64_field("leader_id").map(|n| n.round() as usize),
        leader_interval: parse_iv(v.get("leader_interval")),
        dfo_coarse_combo_idx: parse_u64(v, "dfo_coarse_combo_idx")? as usize,
        dfo_coarse_entries,
        planned_queue,
        planned_cursor: parse_u64(v, "planned_cursor")? as usize,
        total_steps: parse_u64(v, "total_steps")?,
        total_unknown_steps: parse_u64(v, "total_unknown_steps")?,
        audit_steps: parse_u64(v, "audit_steps")?,
        audit_unknown_steps: parse_u64(v, "audit_unknown_steps")?,
        fine_unit_steps: parse_u64(v, "fine_unit_steps")?,
        fine_unit_unknowns: parse_u64(v, "fine_unit_unknowns")?,
        rung_evals_used: parse_u64(v, "rung_evals_used")? as usize,
        event_log,
    })
}

// ---------------------------------------------------------------------------
// `frankensim compare <study-a> <study-b> [<ledger.db>]`
// ---------------------------------------------------------------------------

struct StudySideSummary {
    pointer: String,
    study_id: String,
    name: String,
    status: String,
    solver: String,
    pruning_mode: String,
    winner_x: Vec<f64>,
    raw_objective: Option<f64>,
    objective_unit: String,
    total_steps: u64,
    total_unknown_steps: u64,
    total_designs: Option<u64>,
    finished_designs: Option<u64>,
    cancelled_designs: Option<u64>,
    wrong_cancellations: Option<u64>,
}

fn load_study_side(ledger: &Ledger, pointer: &str) -> std::result::Result<StudySideSummary, String> {
    let hex = pointer
        .strip_prefix("study-")
        .ok_or_else(|| format!("`{pointer}` is not a `study-<hash>` run id"))?;
    let hash = ContentHash::from_hex(hex)
        .ok_or_else(|| format!("`{pointer}` does not carry a 64-hex receipt hash"))?;
    let bytes = ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)
        .map_err(|e| format!("ledger read failed for `{pointer}`: {e}"))?
        .ok_or_else(|| format!("study receipt `{pointer}` not found in ledger"))?;
    let text =
        std::str::from_utf8(&bytes).map_err(|_| format!("study receipt `{pointer}` is not UTF-8"))?;
    let val = JsonValue::parse(text)
        .map_err(|e| format!("study receipt `{pointer}` JSON parse failed: {e}"))?;
    if val.str_field("driver") != Some(DRIVER) {
        return Err(format!(
            "`{pointer}` is not an assembly study receipt (`driver` mismatch)"
        ));
    }
    let best = val.get("best_design");
    let winner_x: Vec<f64> = best
        .and_then(|b| b.get("x"))
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().filter_map(JsonValue::as_f64).collect())
        .unwrap_or_default();
    let raw_objective = best.and_then(|b| b.f64_field("raw_objective_qoi"));
    let objective_unit = best
        .and_then(|b| b.str_field("objective_unit"))
        .unwrap_or("SI")
        .to_owned();
    let evals_used = val.f64_field("evaluations_used").unwrap_or(0.0).round() as u64;
    let sw = val.get("solver_work");
    let best_steps = best
        .and_then(|b| b.f64_field("steps"))
        .unwrap_or(1.0)
        .round() as u64;
    let total_steps = sw
        .and_then(|s| s.f64_field("steps"))
        .map(|n| n.round() as u64)
        .unwrap_or_else(|| evals_used.saturating_mul(best_steps));
    let total_unknown_steps = sw
        .and_then(|s| s.f64_field("unknown_steps"))
        .map(|n| n.round() as u64)
        .unwrap_or(total_steps);

    let (mut total_designs, mut finished_designs, mut cancelled_designs, mut wrong_cancellations) =
        (None, None, None, None);
    if let Some(race_hex) = val.str_field("multifidelity_race")
        && let Some(rh) = ContentHash::from_hex(race_hex)
        && let Ok(Some(rb)) = ledger.get_artifact_bounded(&rh, MAX_ARTIFACT_BYTES)
        && let Ok(rt) = std::str::from_utf8(&rb)
        && let Ok(rv) = JsonValue::parse(rt)
    {
        total_designs = rv.f64_field("total_designs").map(|n| n.round() as u64);
        finished_designs = rv.f64_field("finished_designs").map(|n| n.round() as u64);
        cancelled_designs = rv.f64_field("cancelled_designs").map(|n| n.round() as u64);
        wrong_cancellations = rv
            .f64_field("wrong_cancellations")
            .map(|n| n.round() as u64);
    }
    let _ = RECEIPT_KIND;
    Ok(StudySideSummary {
        pointer: pointer.to_owned(),
        study_id: val.str_field("study_id").unwrap_or("").to_owned(),
        name: val.str_field("name").unwrap_or("").to_owned(),
        status: val.str_field("status").unwrap_or("unknown").to_owned(),
        solver: val.str_field("solver_used").unwrap_or("").to_owned(),
        pruning_mode: val
            .str_field("pruning_mode")
            .unwrap_or("exhaustive")
            .to_owned(),
        winner_x,
        raw_objective,
        objective_unit,
        total_steps,
        total_unknown_steps,
        total_designs,
        finished_designs,
        cancelled_designs,
        wrong_cancellations,
    })
}

/// Compare two completed `study-<hash>` runs retained in the ledger without
/// replaying physics (supporting exhaustive vs `--multifidelity-prune` comparison).
pub(crate) fn compare_study_runs(
    left_run: &str,
    right_run: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let subject = format!("{left_run}..{right_run}");
    let (ledger, _) = match open_export_ledger("compare", &subject, ledger_path, mode) {
        Ok(v) => v,
        Err(out) => return out,
    };
    let left = match load_study_side(&ledger, left_run) {
        Ok(s) => s,
        Err(why) => {
            return crate::refusal(
                mode,
                exit::REFUSED,
                &crate::Diagnostic::new(
                    "compare",
                    "cli-compare-study-load",
                    why,
                    "pass two `study-<hash>` run ids retained in the same ledger",
                )
                .with_subject(&subject),
                None,
            );
        }
    };
    let right = match load_study_side(&ledger, right_run) {
        Ok(s) => s,
        Err(why) => {
            return crate::refusal(
                mode,
                exit::REFUSED,
                &crate::Diagnostic::new(
                    "compare",
                    "cli-compare-study-load",
                    why,
                    "pass two `study-<hash>` run ids retained in the same ledger",
                )
                .with_subject(&subject),
                None,
            );
        }
    };

    let same_study = left.study_id == right.study_id;
    let winner_same = left.winner_x.len() == right.winner_x.len()
        && left
            .winner_x
            .iter()
            .zip(&right.winner_x)
            .all(|(&a, &b)| (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs())));
    let obj_delta = match (left.raw_objective, right.raw_objective) {
        (Some(a), Some(b)) => Some(b - a),
        _ => None,
    };
    let step_ratio = if right.total_steps > 0 {
        left.total_steps as f64 / right.total_steps as f64
    } else {
        1.0
    };
    let step_pct = if left.total_steps > 0 {
        100.0 * (1.0 - right.total_steps as f64 / left.total_steps as f64)
    } else {
        0.0
    };
    let work_ratio = if right.total_unknown_steps > 0 {
        left.total_unknown_steps as f64 / right.total_unknown_steps as f64
    } else {
        1.0
    };
    let work_pct = if left.total_unknown_steps > 0 {
        100.0 * (1.0 - right.total_unknown_steps as f64 / left.total_unknown_steps as f64)
    } else {
        0.0
    };
    let summary = format!(
        "study {}: {} ({} steps / {} unknown-steps) vs {} ({} steps / {} unknown-steps); winner {}; saved {:.1}% steps ({:.2}x) and {:.1}% solver work ({:.2}x)",
        left.name,
        left.pruning_mode,
        left.total_steps,
        left.total_unknown_steps,
        right.pruning_mode,
        right.total_steps,
        right.total_unknown_steps,
        if winner_same { "identical" } else { "changed" },
        step_pct,
        step_ratio,
        work_pct,
        work_ratio,
    );

    let stdout = match mode {
        OutputMode::Text => {
            let mut s = String::new();
            let _ = writeln!(s, "status=ok");
            let _ = writeln!(s, "command=compare");
            let _ = writeln!(s, "kind=study");
            let _ = writeln!(s, "subject={}", escape_text(&subject));
            let _ = writeln!(s, "study_name={}", escape_text(&left.name));
            let _ = writeln!(s, "same_study={same_study}");
            let _ = writeln!(s, "left_run={}", escape_text(&left.pointer));
            let _ = writeln!(s, "right_run={}", escape_text(&right.pointer));
            let _ = writeln!(s, "left_mode={}", escape_text(&left.pruning_mode));
            let _ = writeln!(s, "right_mode={}", escape_text(&right.pruning_mode));
            let _ = writeln!(s, "winner_same={winner_same}");
            if let (Some(a), Some(b)) = (left.raw_objective, right.raw_objective) {
                let _ = writeln!(
                    s,
                    "objective={a:.12} -> {b:.12} {} (delta={:.3e})",
                    left.objective_unit,
                    b - a
                );
            }
            let _ = writeln!(s, "left_steps={}", left.total_steps);
            let _ = writeln!(s, "right_steps={}", right.total_steps);
            let _ = writeln!(s, "step_savings_ratio={step_ratio:.4}");
            let _ = writeln!(s, "step_savings_pct={step_pct:.2}");
            let _ = writeln!(s, "left_unknown_steps={}", left.total_unknown_steps);
            let _ = writeln!(s, "right_unknown_steps={}", right.total_unknown_steps);
            let _ = writeln!(s, "work_savings_ratio={work_ratio:.4}");
            let _ = writeln!(s, "work_savings_pct={work_pct:.2}");
            if let Some(c) = right.cancelled_designs {
                let _ = writeln!(s, "right_cancelled_designs={c}");
            }
            if let Some(f) = right.finished_designs {
                let _ = writeln!(s, "right_finished_designs={f}");
            }
            if let Some(w) = right.wrong_cancellations {
                let _ = writeln!(s, "right_wrong_cancellations={w}");
            }
            let _ = writeln!(s, "summary={}", escape_text(&summary));
            s
        }
        OutputMode::Json => {
            let mut s = String::from("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            let _ = write!(
                s,
                ",\"command\":\"compare\",\"status\":\"ok\",\"kind\":\"study\",\"subject\":{},\"study_name\":{},\"same_study\":{same_study},\"left_run\":{},\"right_run\":{},\"left_mode\":{},\"right_mode\":{},\"left_solver\":{},\"right_solver\":{},\"left_status\":{},\"right_status\":{},\"winner_same\":{winner_same},\"left_raw_objective\":{},\"right_raw_objective\":{},\"objective_delta\":{},\"objective_unit\":{},\"left_steps\":{},\"right_steps\":{},\"step_savings_ratio\":{},\"step_savings_pct\":{},\"left_unknown_steps\":{},\"right_unknown_steps\":{},\"work_savings_ratio\":{},\"work_savings_pct\":{},\"right_total_designs\":{},\"right_finished_designs\":{},\"right_cancelled_designs\":{},\"right_wrong_cancellations\":{},\"summary\":{}}}\n",
                quoted(&subject),
                quoted(&left.name),
                quoted(&left.pointer),
                quoted(&right.pointer),
                quoted(&left.pruning_mode),
                quoted(&right.pruning_mode),
                quoted(&left.solver),
                quoted(&right.solver),
                quoted(&left.status),
                quoted(&right.status),
                left.raw_objective
                    .map_or_else(|| "null".to_owned(), fmt_f64_json),
                right
                    .raw_objective
                    .map_or_else(|| "null".to_owned(), fmt_f64_json),
                obj_delta.map_or_else(|| "null".to_owned(), fmt_f64_json),
                quoted(&left.objective_unit),
                left.total_steps,
                right.total_steps,
                fmt_f64_json(step_ratio),
                fmt_f64_json(step_pct),
                left.total_unknown_steps,
                right.total_unknown_steps,
                fmt_f64_json(work_ratio),
                fmt_f64_json(work_pct),
                right
                    .total_designs
                    .map_or_else(|| "null".to_owned(), |n| n.to_string()),
                right
                    .finished_designs
                    .map_or_else(|| "null".to_owned(), |n| n.to_string()),
                right
                    .cancelled_designs
                    .map_or_else(|| "null".to_owned(), |n| n.to_string()),
                right
                    .wrong_cancellations
                    .map_or_else(|| "null".to_owned(), |n| n.to_string()),
                quoted(&summary),
            );
            s
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct PlantedMisleadingEval {
        /// Index of candidate (in LHS order) whose coarse value is severely
        /// misleading (looks terrible at R0) while R1 reveals a sharp downward
        /// jump and R_fine wins outright.
        misleading_x: f64,
        rung_calls: Vec<(usize, f64)>,
        fine_calls: usize,
        coarse_calls: usize,
        mid_calls: usize,
    }

    impl PlantedMisleadingEval {
        fn eval_raw(&self, x: f64, rung_index: usize) -> f64 {
            // Realistic coarse-grid rank inversion:
            // Across the domain x in [0.70mm, 1.10mm], the smooth base objective
            // rises from 320 K to 345 K with a spatially varying O(h) coarse bias
            // (around +1.5 K to +3.5 K on R0, shrinking by 4x on R1).
            // At `misleading_x` (planted true winner):
            // - At R0: coarse value is 322.6 K — strictly WORSE than the decoy leader
            //   near x=0.70mm (~321.5 K at R0), so the decoy promotes FIRST and sets
            //   the initial fine leader (~320.8 K)!
            // - Because the study's own coarse refinement bias scale covers the ~1.8 K
            //   gap, the planted candidate's R0 interval overlaps the decoy leader;
            //   it survives R0, promotes to R1 (where its value drops sharply to 319.3 K!),
            //   then promotes to R_fine (318.5 K) and BEATS the decoy leader — while
            //   genuinely bad designs (327..345 K) are cancelled at R0!
            let frac = ((x - 0.0007) / 0.0004).clamp(0.0, 1.0);
            let is_planted = (x - self.misleading_x).abs() < 1e-6;
            let base_fine = 320.0 + 25.0 * frac;
            // Spatially varying coarse error: +1.2 K at low x up to +3.6 K at high x.
            let coarse_err = 1.2 + 2.4 * frac;
            match rung_index {
                0 => {
                    if is_planted {
                        323.8 // Misleadingly WORSE than the low-x decoy (~323.08 K) at R0!
                    } else {
                        base_fine + coarse_err
                    }
                }
                1 => {
                    if is_planted {
                        319.3 // R1 reveals sharp downward convergence toward 318.5 K!
                    } else {
                        base_fine + 0.25 * coarse_err
                    }
                }
                _ => {
                    if is_planted {
                        318.5 // True fine global winner (beats decoy ~320.8 K)!
                    } else {
                        base_fine
                    }
                }
            }
        }
    }

    impl MultifidelityEvaluator for PlantedMisleadingEval {
        fn evaluate_at_rung(
            &mut self,
            study: &AdmittedStudy,
            x: &[f64],
            discrete: &[usize],
            rung: &ResolutionRung,
            gate: &Arc<CancelGate>,
            _leader_hi: Option<f64>,
            _constraint_err_half_widths: &[f64],
        ) -> Result<ResolutionEvalOutcome> {
            if gate.is_requested() {
                return Ok(ResolutionEvalOutcome::Cancelled {
                    steps: 0,
                    unknowns: rung.expected_unknowns as usize,
                    detail: "pre-cancelled".to_owned(),
                });
            }
            self.rung_calls.push((rung.index, x[0]));
            match rung.index {
                0 => self.coarse_calls += 1,
                1 => self.mid_calls += 1,
                _ => self.fine_calls += 1,
            }
            let obj = study.spec.objective.as_ref().unwrap();
            let raw = self.eval_raw(x[0], rung.index);
            let (scalar, _) = scalarize_objective(obj, raw);
            let pt = DesignEvalPoint {
                x: x.to_vec(),
                discrete: discrete.to_vec(),
                raw_objective_qoi: raw,
                objective_unit: "K".to_owned(),
                scalar_objective: scalar,
                constraint_values: Vec::new(),
                constraint_units: Vec::new(),
                constraint_violations: Vec::new(),
                max_violation: 0.0,
                feasible: true,
                energy_residual_j: Some(0.0),
                steps: rung.expected_steps as usize,
                plan_hash: "0".repeat(64),
                worst_scenario: None,
                scenario_results: Vec::new(),
            };
            Ok(ResolutionEvalOutcome::Completed {
                point: pt,
                artifacts: None,
                unknowns: rung.expected_unknowns as usize,
            })
        }

        fn evaluate_optimum_budget(
            &mut self,
            _study: &AdmittedStudy,
            _best: &DesignEvalPoint,
            _best_artifacts: Option<&(AdmittedAssembly, StudyEvalOutcome)>,
            _consumed_wall_s: f64,
        ) -> Result<Option<BudgetEvalOut>> {
            Ok(None)
        }

        fn probe_goodhart(
            &mut self,
            _study: &AdmittedStudy,
            _x: &[f64],
            _discrete: &[usize],
        ) -> Result<Option<DesignEvalPoint>> {
            Ok(None)
        }
    }

    #[test]
    fn planted_misleading_coarse_candidate_survives_and_wins() {
        // Load the real heatsink study (converted to 8-candidate DOE) so the real
        // 3-rung voxel-grid ResolutionLadder is detected from the admitted assembly.
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let study_src = std::fs::read_to_string(
            root.join("examples/studies/heatsink_fin_spacing_study.fsim"),
        )
        .expect("read heatsink study")
        .replace(
            "../assemblies/",
            &format!("{}/examples/assemblies/", root.display()),
        )
        .replace("(allow \"fs-dfo\")", "(allow \"fs-uq\")")
        .replace(":method auto", ":method doe")
        .replace(":max-iters 6", ":max-iters 8")
        .replace("(max-evals 10)", "(max-evals 12)");
        let tmp = std::env::temp_dir().join(format!(
            "fs_29_13_planted_misleading_{}.fsim",
            std::process::id()
        ));
        std::fs::write(&tmp, study_src).expect("write temp study");
        let admitted = super::super::spec::load_study_from_path(
            &tmp,
            crate::MAX_PROJECT_BYTES,
        )
        .expect("admit study");

        // Precompute the exact 8 LHS candidate coordinates to plant the trap on a
        // candidate that has the WORST R0 value when promoted or evaluated.
        let lo = vec![admitted.spec.continuous_vars[0].lower.value];
        let hi = vec![admitted.spec.continuous_vars[0].upper.value];
        let pts = generate_doe_lhs_points(&admitted, &lo, &hi, 8).expect("lhs points");
        // Pick the 5th LHS point to be our planted misleading-coarse winner:
        // at R0 it looks terrible (326 K vs 320..345 K), at R1 it jumps by -13 K,
        // and at R_fine it is the true 310 K global winner!
        let planted_x = pts[4][0];
        let mut eval = PlantedMisleadingEval {
            misleading_x: planted_x,
            rung_calls: Vec::new(),
            fine_calls: 0,
            coarse_calls: 0,
            mid_calls: 0,
        };
        let zero_clk = || 0.0_f64;
        let out = run_multifidelity_design_study_with_evaluator(
            &admitted,
            PruneOptions {
                enabled: true,
                audit: true,
            },
            None,
            None,
            0.0,
            &zero_clk,
            &mut eval,
        )
        .expect("run multifidelity race");

        let report = out
            .multifidelity_report
            .as_ref()
            .expect("multifidelity report");
        let best = out.checkpoint.best_point.as_ref().expect("best design");
        // Verify the decoy really DID look better than the planted winner at R0!
        let planted_r0 = eval.eval_raw(planted_x, 0);
        let best_other_r0 = pts
            .iter()
            .filter(|p| (p[0] - planted_x).abs() >= 1e-6)
            .map(|p| eval.eval_raw(p[0], 0))
            .fold(f64::INFINITY, f64::min);
        assert!(
            planted_r0 > best_other_r0,
            "test setup must plant a genuine R0 inversion: planted_r0={planted_r0} <= best_other_r0={best_other_r0}"
        );
        assert!(
            (best.x[0] - planted_x).abs() < 1e-12,
            "planted misleading coarse candidate ({planted_x}) must survive and win; got x={} raw={}",
            best.x[0],
            best.raw_objective_qoi
        );
        assert!(
            (best.raw_objective_qoi - 318.5).abs() < 1e-9,
            "winner must achieve true fine optimum 318.5 K; got {}",
            best.raw_objective_qoi
        );
        assert_eq!(
            report.wrong_cancellations, 0,
            "audit must confirm zero wrong cancellations"
        );
        assert!(
            report.cancelled_designs >= 4,
            "losing designs must still be cancelled; got cancelled={}/{}",
            report.cancelled_designs,
            report.total_designs
        );
        assert!(
            report.work_savings_ratio > 1.5,
            "must save > 1.5x solver work even while rescuing the misleading candidate; got {:.2}x",
            report.work_savings_ratio
        );
    }

    #[test]
    fn planted_severe_misleading_candidate_without_r1_probe_audit_reports_wrong_cancellation() {
        // Negative / audit-honesty test: when a candidate's R0 value is planted
        // 100 K above the smooth curve AND stays bad at R1, only jumping at R_fine
        // (an unobservable discontinuity invisible to both R0 and R1), the race
        // legitimately cancels it at R0 — and `--audit-prune` MUST detect and report
        // `wrong_cancellations == 1` rather than hiding it!
        struct HiddenFineSpikeEval {
            spike_x: f64,
        }
        impl MultifidelityEvaluator for HiddenFineSpikeEval {
            fn evaluate_at_rung(
                &mut self,
                study: &AdmittedStudy,
                x: &[f64],
                discrete: &[usize],
                rung: &ResolutionRung,
                gate: &Arc<CancelGate>,
                _leader_hi: Option<f64>,
                _constraint_err_half_widths: &[f64],
            ) -> Result<ResolutionEvalOutcome> {
                if gate.is_requested() {
                    return Ok(ResolutionEvalOutcome::Cancelled {
                        steps: 0,
                        unknowns: 1,
                        detail: "pre-cancelled".to_owned(),
                    });
                }
                let obj = study.spec.objective.as_ref().unwrap();
                let is_spike = (x[0] - self.spike_x).abs() < 1e-6;
                let base = 320.0 + 30.0 * ((x[0] - 0.0007) / 0.0004);
                let raw = match rung.index {
                    0 => {
                        if is_spike {
                            420.0
                        } else {
                            base - 0.05
                        }
                    }
                    1 => {
                        if is_spike {
                            420.0
                        } else {
                            base - 0.01
                        }
                    }
                    _ => {
                        if is_spike {
                            200.0 // Hidden discontinuity only at R_fine!
                        } else {
                            base
                        }
                    }
                };
                let (scalar, _) = scalarize_objective(obj, raw);
                let pt = DesignEvalPoint {
                    x: x.to_vec(),
                    discrete: discrete.to_vec(),
                    raw_objective_qoi: raw,
                    objective_unit: "K".to_owned(),
                    scalar_objective: scalar,
                    constraint_values: Vec::new(),
                    constraint_units: Vec::new(),
                    constraint_violations: Vec::new(),
                    max_violation: 0.0,
                    feasible: true,
                    energy_residual_j: Some(0.0),
                    steps: rung.expected_steps as usize,
                    plan_hash: "0".repeat(64),
                    worst_scenario: None,
                    scenario_results: Vec::new(),
                };
                Ok(ResolutionEvalOutcome::Completed {
                    point: pt,
                    artifacts: None,
                    unknowns: rung.expected_unknowns as usize,
                })
            }
            fn evaluate_optimum_budget(
                &mut self,
                _study: &AdmittedStudy,
                _best: &DesignEvalPoint,
                _best_artifacts: Option<&(AdmittedAssembly, StudyEvalOutcome)>,
                _consumed_wall_s: f64,
            ) -> Result<Option<BudgetEvalOut>> {
                Ok(None)
            }
            fn probe_goodhart(
                &mut self,
                _study: &AdmittedStudy,
                _x: &[f64],
                _discrete: &[usize],
            ) -> Result<Option<DesignEvalPoint>> {
                Ok(None)
            }
        }

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let study_src = std::fs::read_to_string(
            root.join("examples/studies/heatsink_fin_spacing_study.fsim"),
        )
        .expect("read heatsink study")
        .replace(
            "../assemblies/",
            &format!("{}/examples/assemblies/", root.display()),
        )
        .replace("(allow \"fs-dfo\")", "(allow \"fs-uq\")")
        .replace(":method auto", ":method doe")
        .replace("(max-evals 10)", "(max-evals 12)");
        let tmp = std::env::temp_dir().join(format!(
            "fs_29_13_audit_detect_{}.fsim",
            std::process::id()
        ));
        std::fs::write(&tmp, study_src).expect("write temp study");
        let admitted = super::super::spec::load_study_from_path(
            &tmp,
            crate::MAX_PROJECT_BYTES,
        )
        .expect("admit study");
        let lo = vec![admitted.spec.continuous_vars[0].lower.value];
        let hi = vec![admitted.spec.continuous_vars[0].upper.value];
        let pts = generate_doe_lhs_points(&admitted, &lo, &hi, 6).expect("lhs points");
        let mut eval = HiddenFineSpikeEval { spike_x: pts[3][0] };
        let zero_clk = || 0.0_f64;
        let out = run_multifidelity_design_study_with_evaluator(
            &admitted,
            PruneOptions {
                enabled: true,
                audit: true,
            },
            None,
            None,
            0.0,
            &zero_clk,
            &mut eval,
        )
        .expect("run audit race");
        let rep = out.multifidelity_report.as_ref().expect("report");
        assert_eq!(
            rep.wrong_cancellations, 1,
            "audit mode must expose an unobservable fine-only spike as wrong_cancellations == 1; got {:?}",
            rep.would_have_won_ids
        );
    }
}
