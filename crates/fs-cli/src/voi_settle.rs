//! Value-of-information (VOI) settlement planning, cost estimation from
//! measured stage timings, human-readable advice with exact commands, and the
//! `--until-decided [--within <time>] [--memory <size>]` escalation driver
//! (bead `frankensim-rc-1109-root-3gc12.29.64`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use fs_blake3::{ContentHash, hash_bytes};
use fs_evidence::action::ActionKind;
use fs_evidence::uncertainty::{
    ComplianceVerdict, EngineeringUncertaintyBudget, EngineeringUncertaintyKind as Uk,
    EngineeringUncertaintyTerm, RequirementRelation, ScalarRequirement, TermValue,
    UncertaintyArtifactRef, UnknownPlausibilityBound,
};
use fs_exec::{CancelGate, Cx};
use fs_io::NamedFaceGroup;
use fs_ledger::Ledger;
use fs_project::{DecodedProject, ProjectSpec};
use fs_report::{BudgetTermItem, NextActionItem, RequirementReportItem};
use fs_voi::{
    ActionValue, RecommendedEvidence, UnknownResolutionCandidate, UnknownResolutionRecommendation,
    recommend_unknown_resolutions,
};

use crate::assembly_run::AssemblyAnalysisMode;
use crate::cards::CardPackKind;
use crate::import::{GeometryImportLimits, RawGeometryLibrary, import_project_geometry};
use crate::json_read::JsonValue;
use crate::solve::{SolveOutcome, SolveRefusal, StageSummary};
use crate::stage_driver::DRIVER_CONSUMED_WALL_S_METRIC;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Maximum automatic escalation iterations inside `--until-decided`.
pub(crate) const MAX_SETTLE_STEPS: usize = 4;

/// CLI flags controlling automatic settlement and explicit budget overrides.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct SettleOptions {
    pub(crate) until_decided: bool,
    pub(crate) within_s: Option<f64>,
    pub(crate) memory_bytes: Option<u64>,
}

/// Measured stage wall times from the current run (seconds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StageTimingSummary {
    pub(crate) total_wall_s: f64,
    pub(crate) solve_wall_s: f64,
    pub(crate) other_wall_s: f64,
}

impl StageTimingSummary {
    /// Extract conduction vs non-conduction wall times from `SolveOutcome.stages`.
    #[must_use]
    pub(crate) fn from_solve_stages(stages: &[StageSummary], primary_stage: &str) -> Option<Self> {
        if stages.is_empty() {
            return None;
        }
        let mut solve_wall_s = 0.0_f64;
        let mut other_wall_s = 0.0_f64;
        for stage in stages {
            if !stage.wall_s.is_finite() || stage.wall_s < 0.0 {
                continue;
            }
            if stage.stage == primary_stage {
                solve_wall_s += stage.wall_s;
            } else {
                other_wall_s += stage.wall_s;
            }
        }
        let total_wall_s = solve_wall_s + other_wall_s;
        (total_wall_s > 0.0 && solve_wall_s > 0.0).then_some(Self {
            total_wall_s,
            solve_wall_s,
            other_wall_s,
        })
    }

    /// Recover per-stage wall times from cumulative `driver.consumed_wall_s`
    /// metrics retained in the ledger. Works even when a run completed earlier
    /// and was re-attested idempotently.
    #[must_use]
    pub(crate) fn from_ledger_stage_ops(
        ledger: &Ledger,
        stages: &[(&str, i64, String)],
        primary_stage: &str,
    ) -> Option<Self> {
        if stages.is_empty() {
            return None;
        }
        let mut prev_cum = 0.0_f64;
        let mut solve_wall_s = 0.0_f64;
        let mut other_wall_s = 0.0_f64;
        let mut saw_any = false;
        for (stage_name, op_id, _) in stages {
            let Ok(metrics) = ledger.metrics_for_op(*op_id) else {
                continue;
            };
            let Some((_, _, cum)) = metrics
                .into_iter()
                .find(|(_, key, val)| key == DRIVER_CONSUMED_WALL_S_METRIC && val.is_finite())
            else {
                continue;
            };
            saw_any = true;
            let delta = (cum - prev_cum).max(0.0);
            prev_cum = cum.max(prev_cum);
            if *stage_name == primary_stage {
                solve_wall_s += delta;
            } else {
                other_wall_s += delta;
            }
        }
        let total_wall_s = solve_wall_s + other_wall_s;
        (saw_any && total_wall_s > 0.0).then_some(Self {
            total_wall_s,
            solve_wall_s: solve_wall_s.max(total_wall_s * 0.1).min(total_wall_s),
            other_wall_s,
        })
    }
}

/// Solver/physics context of the completed run needed to build real VOI candidates.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RunCostContext {
    Cooling {
        base_tets: usize,
        fidelity: String,
        tolerance_rel: f64,
        file_wall_budget_s: f64,
        file_memory_bytes: u64,
        is_transient: bool,
        roundoff_supported: bool,
    },
    Assembly {
        analysis: String,
        dt_s: Option<f64>,
        precision: String,
        file_wall_budget_s: f64,
        file_memory_bytes: u64,
        has_higher_fidelity_rung: bool,
    },
}

impl RunCostContext {
    #[must_use]
    pub(crate) fn file_wall_budget_s(&self) -> f64 {
        match self {
            Self::Cooling {
                file_wall_budget_s, ..
            }
            | Self::Assembly {
                file_wall_budget_s, ..
            } => *file_wall_budget_s,
        }
    }

    #[must_use]
    pub(crate) fn file_memory_bytes(&self) -> u64 {
        match self {
            Self::Cooling {
                file_memory_bytes, ..
            }
            | Self::Assembly {
                file_memory_bytes, ..
            } => *file_memory_bytes,
        }
    }
}

/// Exact CLI invocation shape used to render a copy-pasteable command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CommandTemplate {
    pub(crate) verb: &'static str,
    pub(crate) input_path: String,
    pub(crate) ledger_path: String,
    pub(crate) cards: Vec<(CardPackKind, String)>,
    pub(crate) analysis: Option<AssemblyAnalysisMode>,
}

impl CommandTemplate {
    #[must_use]
    pub(crate) fn from_cli(
        verb: &'static str,
        input: &Path,
        ledger: &Path,
        cards: &[(CardPackKind, PathBuf)],
        analysis: Option<AssemblyAnalysisMode>,
    ) -> Self {
        Self {
            verb,
            input_path: input.to_string_lossy().into_owned(),
            ledger_path: ledger.to_string_lossy().into_owned(),
            cards: cards
                .iter()
                .map(|(k, p)| (*k, p.to_string_lossy().into_owned()))
                .collect(),
            analysis,
        }
    }

    /// Render the exact command with `--until-decided` and optional `--within` / `--memory`.
    #[must_use]
    pub(crate) fn render_until_decided(
        &self,
        within_s: Option<f64>,
        memory_bytes: Option<u64>,
    ) -> String {
        let mut out = format!(
            "frankensim {} {} {}",
            self.verb, self.input_path, self.ledger_path
        );
        if let Some(analysis) = self.analysis {
            let _ = write!(out, " --analysis {}", analysis.as_str());
        }
        for (kind, path) in &self.cards {
            let flag = match kind {
                CardPackKind::Material => "--materials",
                CardPackKind::Interface => "--interfaces",
            };
            let _ = write!(out, " {flag} {path}");
        }
        out.push_str(" --until-decided");
        if let Some(secs) = within_s {
            let _ = write!(out, " --within {}", format_duration_flag(secs));
        }
        if let Some(bytes) = memory_bytes {
            let _ = write!(out, " --memory {}", format_memory_flag(bytes));
        }
        out
    }
}

/// Concrete computer action that `--until-decided` can execute automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ComputerStepKind {
    RefineMeshLadder,
    TightenSolverTolerance,
    RaiseLadderBudget,
    HalveAssemblyDt,
    PromoteAssemblyPrecision,
}

impl ComputerStepKind {
    #[must_use]
    pub(crate) const fn action_id(self) -> &'static str {
        match self {
            Self::RefineMeshLadder => "refine-mesh-ladder",
            Self::TightenSolverTolerance => "tighten-solver-tolerance",
            Self::RaiseLadderBudget => "raise-ladder-budget",
            Self::HalveAssemblyDt => "halve-time-step",
            Self::PromoteAssemblyPrecision => "promote-extended-precision",
        }
    }

    #[must_use]
    pub(crate) const fn setting_hint(self) -> &'static str {
        match self {
            Self::RefineMeshLadder => ":fidelity \"ladder\"",
            Self::TightenSolverTolerance => "tighter :tolerance-rel",
            Self::RaiseLadderBudget => "larger :solve-time and :memory-bytes for ladder",
            Self::HalveAssemblyDt => "halved :dt in (time-plan ...)",
            Self::PromoteAssemblyPrecision => "(precision f64)",
        }
    }

    #[must_use]
    pub(crate) fn parse_action_id(id: &str) -> Option<Self> {
        match id {
            "refine-mesh-ladder" => Some(Self::RefineMeshLadder),
            "tighten-solver-tolerance" => Some(Self::TightenSolverTolerance),
            "raise-ladder-budget" => Some(Self::RaiseLadderBudget),
            "halve-time-step" => Some(Self::HalveAssemblyDt),
            "promote-extended-precision" => Some(Self::PromoteAssemblyPrecision),
            _ => None,
        }
    }
}

/// One priced computer-executable resolution step.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ComputerStep {
    pub(crate) kind: ComputerStepKind,
    pub(crate) unknown: Uk,
    pub(crate) estimated_wall_s: f64,
    pub(crate) work_multiplier: f64,
    pub(crate) required_memory_bytes: u64,
    pub(crate) required_magnitude: f64,
    pub(crate) unit: String,
    pub(crate) gap_description: String,
}

/// One unpriced physical / external-data resolution step.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PhysicalStep {
    pub(crate) unknown: Uk,
    pub(crate) quantity: String,
    pub(crate) required_magnitude: f64,
    pub(crate) unit: String,
    pub(crate) test_description: String,
    pub(crate) gap_description: String,
    pub(crate) original_reason: String,
}

/// A missing term whose explicit plausibility bound is strictly smaller than
/// the decision headroom and therefore cannot flip the verdict.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NonFlippingUnknown {
    pub(crate) kind: String,
    pub(crate) bound: f64,
    pub(crate) headroom: f64,
    pub(crate) unit: String,
    pub(crate) note: String,
}

/// Ranked next step selected from `fs_voi::recommend_unknown_resolutions`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SettlementAction {
    Computer(ComputerStep),
    Physical(PhysicalStep),
    UnsupportedSolverGap {
        unknown: Uk,
        required_magnitude: f64,
        unit: String,
        gap_description: String,
        reason: String,
    },
}

/// Full VOI settlement analysis for one requirement and 8-term budget.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SettlementPlan {
    pub(crate) verdict_outcome: String,
    pub(crate) qoi_name: String,
    pub(crate) unit: String,
    pub(crate) nominal_value: Option<f64>,
    pub(crate) nominal_margin: f64,
    pub(crate) actions: Vec<SettlementAction>,
    pub(crate) non_flipping: Vec<NonFlippingUnknown>,
}

impl SettlementPlan {
    /// Cheapest computer-executable step, if any.
    #[must_use]
    pub(crate) fn cheapest_computer(&self) -> Option<&ComputerStep> {
        self.actions.iter().find_map(|action| match action {
            SettlementAction::Computer(step) => Some(step),
            _ => None,
        })
    }

    /// Primary action (cheapest computer step if any exist, else first physical/gap step).
    #[must_use]
    pub(crate) fn primary_action(&self) -> Option<&SettlementAction> {
        self.actions.first()
    }

    /// True if the requirement is already decided (`satisfied`/`violated`/`pass`/`fail`).
    #[must_use]
    pub(crate) fn is_decided(&self) -> bool {
        matches!(
            self.verdict_outcome.as_str(),
            "satisfied" | "violated" | "pass" | "fail" | "compliant" | "non-compliant"
        )
    }
}

/// Parse a CLI wall-time duration such as `30s`, `5m`, `10m`, `1.5h`, `500ms`, or `120`.
pub(crate) fn parse_duration_secs(raw: &str) -> Result<f64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("duration must not be empty".to_string());
    }
    let (num_str, scale) = if let Some(s) = trimmed.strip_suffix("ms") {
        (s, 1e-3)
    } else if let Some(s) = trimmed.strip_suffix('s') {
        (s, 1.0)
    } else if let Some(s) = trimmed.strip_suffix('m') {
        (s, 60.0)
    } else if let Some(s) = trimmed.strip_suffix('h') {
        (s, 3600.0)
    } else {
        (trimmed, 1.0)
    };
    let val = num_str
        .trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid duration `{raw}` (expected e.g. 60s, 5m, 10m, 1h)"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("duration `{raw}` must be finite and positive"));
    }
    let secs = val * scale;
    if !secs.is_finite() || secs <= 0.0 {
        return Err(format!("duration `{raw}` overflowed finite seconds"));
    }
    Ok(secs)
}

/// Parse a CLI memory size such as `64MiB`, `256MiB`, `1GiB`, `512MB`, or `67108864`.
pub(crate) fn parse_memory_bytes(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("memory size must not be empty".to_string());
    }
    let (num_str, mult): (&str, u64) = if let Some(s) = trimmed.strip_suffix("GiB") {
        (s, GIB)
    } else if let Some(s) = trimmed.strip_suffix("MiB") {
        (s, MIB)
    } else if let Some(s) = trimmed.strip_suffix("KiB") {
        (s, KIB)
    } else if let Some(s) = trimmed.strip_suffix("GB") {
        (s, 1_000_000_000)
    } else if let Some(s) = trimmed.strip_suffix("MB") {
        (s, 1_000_000)
    } else if let Some(s) = trimmed.strip_suffix("KB") {
        (s, 1_000)
    } else if let Some(s) = trimmed.strip_suffix('G') {
        (s, GIB)
    } else if let Some(s) = trimmed.strip_suffix('M') {
        (s, MIB)
    } else if let Some(s) = trimmed.strip_suffix('K') {
        (s, KIB)
    } else if let Some(s) = trimmed.strip_suffix('B') {
        (s, 1)
    } else {
        (trimmed, 1)
    };
    let num_str = num_str.trim();
    if let Ok(int_val) = num_str.parse::<u64>() {
        if int_val == 0 {
            return Err(format!("memory size `{raw}` must be positive"));
        }
        return int_val
            .checked_mul(mult)
            .ok_or_else(|| format!("memory size `{raw}` overflowed u64 bytes"));
    }
    let float_val = num_str
        .parse::<f64>()
        .map_err(|_| format!("invalid memory size `{raw}` (expected e.g. 64MiB, 256MiB, 1GiB)"))?;
    if !float_val.is_finite() || float_val <= 0.0 {
        return Err(format!("memory size `{raw}` must be finite and positive"));
    }
    let bytes = (float_val * (mult as f64)).ceil();
    if !bytes.is_finite() || bytes < 1.0 || bytes > (u64::MAX as f64) {
        return Err(format!("memory size `{raw}` is out of range"));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(bytes as u64)
}

/// Format seconds for human sentences (`about 3 minutes`, `about 45 seconds`, `about 1.4 seconds`).
#[must_use]
pub(crate) fn format_duration_human(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "less than 1 second".to_string();
    }
    if secs < 1.0 {
        format!("{:.2} s", secs)
    } else if secs < 10.0 {
        format!("{secs:.1} seconds")
    } else if secs < 90.0 {
        format!("{} seconds", secs.round() as u64)
    } else if secs < 5400.0 {
        let mins = (secs / 60.0).round() as u64;
        if mins == 1 {
            "1 minute".to_string()
        } else {
            format!("{mins} minutes")
        }
    } else {
        format!("{:.1} hours", secs / 3600.0)
    }
}

/// Format seconds compactly for file-budget clauses (`60 s`, `15 min`, `2.5 s`).
#[must_use]
pub(crate) fn format_budget_duration(secs: f64) -> String {
    if !secs.is_finite() || secs <= 0.0 {
        return "0 s".to_string();
    }
    let rounded = secs.round();
    if (secs - rounded).abs() < 1e-6 {
        format!("{} s", rounded as u64)
    } else {
        format!("{secs:.1} s")
    }
}

/// Format seconds as a clean `--within` CLI flag operand (`30s`, `6m`, `10m`, `1h`).
#[must_use]
pub(crate) fn format_duration_flag(secs: f64) -> String {
    let s = secs.ceil().max(1.0) as u64;
    if s >= 3600 && s % 3600 == 0 {
        format!("{}h", s / 3600)
    } else if s >= 120 && s % 60 == 0 {
        format!("{}m", s / 60)
    } else {
        format!("{s}s")
    }
}

/// Format bytes for human sentences (`64 MiB`, `256 MiB`, `1 GiB`).
#[must_use]
pub(crate) fn format_memory_human(bytes: u64) -> String {
    if bytes >= GIB && bytes % GIB == 0 {
        format!("{} GiB", bytes / GIB)
    } else if bytes >= MIB && bytes % MIB == 0 {
        format!("{} MiB", bytes / MIB)
    } else if bytes >= MIB {
        format!("{:.1} MiB", (bytes as f64) / (MIB as f64))
    } else if bytes >= KIB && bytes % KIB == 0 {
        format!("{} KiB", bytes / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Format bytes as a clean `--memory` CLI flag operand (`64MiB`, `256MiB`, `1GiB`).
#[must_use]
pub(crate) fn format_memory_flag(bytes: u64) -> String {
    if bytes >= GIB && bytes % GIB == 0 {
        format!("{}GiB", bytes / GIB)
    } else if bytes >= MIB && bytes % MIB == 0 {
        format!("{}MiB", bytes / MIB)
    } else if bytes >= MIB {
        format!("{}MiB", bytes.div_ceil(MIB))
    } else if bytes >= KIB && bytes % KIB == 0 {
        format!("{}KiB", bytes / KIB)
    } else {
        format!("{bytes}B")
    }
}

/// Choose a clean `--within` budget above `estimated_wall_s` (2x headroom,
/// rounded to human steps so the printed command finishes reliably).
#[must_use]
pub(crate) fn recommended_within_secs(estimated_wall_s: f64) -> f64 {
    let padded = (estimated_wall_s * 2.0).max(5.0);
    if padded <= 60.0 {
        (padded / 10.0).ceil() * 10.0
    } else if padded <= 120.0 {
        120.0
    } else if padded <= 600.0 {
        (padded / 60.0).ceil() * 60.0
    } else {
        (padded / 300.0).ceil() * 300.0
    }
}

/// Conduction-stage work multiplier for a 3-rung 3D uniform 1->8->64 h-ladder.
///
/// On a 3D tetrahedral mesh, rungs 1 and 2 have `8 * N` and `64 * N` tets with
/// `O(h^-1)` Krylov growth (`2x` and `4x` iterations), while rung 0 also pays
/// fixed volumetricization and base-mesh perturbation corners. The crossover
/// `N / (N + 30)` matches measured ratios across small (1–44 tets) and
/// heatsink-scale (713 tets) meshes right around 1.0x (well within 2x).
#[must_use]
pub(crate) fn cooling_ladder_conduction_multiplier(base_tets: usize) -> f64 {
    let n = (base_tets.max(1)) as f64;
    2.0 + 25.0 * (n / (n + 30.0))
}

/// Estimated wall seconds for running a 3-rung 3D uniform h-ladder from THIS
/// run's measured stage wall times (repeating non-conduction stages honestly
/// because `.29.30` stage reuse is not yet landed).
#[must_use]
pub(crate) fn estimate_cooling_ladder_wall_s(
    timing: &StageTimingSummary,
    base_tets: usize,
) -> f64 {
    let mult = cooling_ladder_conduction_multiplier(base_tets);
    (timing.other_wall_s + timing.solve_wall_s * mult).max(0.05)
}

/// Estimated peak memory budget required for a 3-rung 3D uniform h-ladder
/// (`64 * base_tets` finest tets at ~4 KiB/tet for mesh, CSR, CG, algebraic
/// LDL factorization, and VTU export), rounded to clean MiB increments
/// (powers of two above 64 MiB: 128 MiB, 256 MiB, 512 MiB, ...).
#[must_use]
pub(crate) fn estimate_cooling_ladder_memory_bytes(base_tets: usize) -> u64 {
    let finest_tets = (base_tets.max(1) as u64).saturating_mul(64);
    let raw = finest_tets.saturating_mul(4096).max(16 * MIB);
    if raw <= 64 * MIB {
        raw.div_ceil(16 * MIB) * (16 * MIB)
    } else {
        let mib = raw.div_ceil(MIB).next_power_of_two();
        mib.saturating_mul(MIB)
    }
}

/// Estimated wall seconds for tightening the linear/nonlinear solver tolerance.
#[must_use]
pub(crate) fn estimate_tolerance_tighten_wall_s(timing: &StageTimingSummary) -> f64 {
    (timing.other_wall_s + timing.solve_wall_s * 1.5).max(0.05)
}

/// Estimated wall seconds for halving the transient assembly time step `:dt`.
#[must_use]
pub(crate) fn estimate_assembly_dt_halve_wall_s(timing: &StageTimingSummary) -> f64 {
    (timing.other_wall_s + timing.solve_wall_s * 2.0).max(0.05)
}

/// Estimated wall seconds for promoting an assembly to extended precision.
#[must_use]
pub(crate) fn estimate_assembly_precision_wall_s(timing: &StageTimingSummary) -> f64 {
    (timing.other_wall_s + timing.solve_wall_s * 2.5).max(0.05)
}

fn plain_gap_phrase(kind: Uk, reason: &str) -> String {
    match kind {
        Uk::Discretization => "the mesh/discretization error is not measured".to_string(),
        Uk::SolverAlgebraic => "the algebraic solver error is not measured".to_string(),
        Uk::Roundoff => "the floating-point roundoff error is not measured".to_string(),
        Uk::Parameters => {
            if reason.to_ascii_lowercase().contains("unstated")
                || reason.to_ascii_lowercase().contains("no material")
            {
                "material/interface card uncertainty is unstated".to_string()
            } else {
                "parameter uncertainty is not measured".to_string()
            }
        }
        Uk::Geometry => "geometric tolerance uncertainty is not measured".to_string(),
        Uk::BoundaryConditions => "boundary-condition uncertainty is not measured".to_string(),
        Uk::ModelForm => "model-form discrepancy is not measured".to_string(),
        Uk::Measurement => "sensor/measurement uncertainty is not measured".to_string(),
        _ => format!("{} uncertainty is not measured", kind.name()),
    }
}

fn physical_test_description(kind: Uk, qoi: &str, reason: &str) -> String {
    match kind {
        Uk::Measurement => format!(
            "calibrated sensor/instrument measurement of `{qoi}` with stated expanded uncertainty"
        ),
        Uk::ModelForm => format!(
            "calibrated bench validation experiment comparing measured `{qoi}` against the solver over the declared operating range"
        ),
        Uk::Geometry => {
            "dimensional metrology (CMM / optical inspection) or declared drawing tolerances on the part geometry".to_string()
        }
        Uk::BoundaryConditions => {
            "bench flow/ambient/inlet boundary characterization (anemometer, calibrated inlet thermocouple, or heat-flux meter)".to_string()
        }
        Uk::Parameters => {
            let low = reason.to_ascii_lowercase();
            if low.contains("unstated") || low.contains("no material") || low.contains("card") {
                "supply a material or interface card with stated uncertainty bounds (or measure the governing material property via guarded hot plate / laser flash / coupon test)".to_string()
            } else {
                "material/interface property bench test (guarded hot plate, laser flash, or joint conductance measurement) with stated uncertainty".to_string()
            }
        }
        _ => format!("independent physical characterization constraining `{qoi}`"),
    }
}

/// Build real priced `UnknownResolutionCandidate`s for computer-resolvable
/// unknowns in `verdict`. Physical unknowns are deliberately omitted so
/// `fs_voi::recommend_unknown_resolutions` keeps them `Unpriced` rather than
/// inventing a cost.
///
/// When `timing` is `Some`, costs are estimated wall seconds from THIS run's
/// measured stage times. When `timing` is `None` (used for bit-identical sealed
/// report artifacts), costs are deterministic solver work multipliers.
#[must_use]
pub(crate) fn build_voi_candidates(
    verdict: &ComplianceVerdict,
    context: &RunCostContext,
    timing: Option<&StageTimingSummary>,
) -> Vec<UnknownResolutionCandidate> {
    let mut out = Vec::new();
    for unknown in verdict.flipping_unknowns() {
        let decision_value = unknown.required_magnitude().max(1.0);
        let push = |out: &mut Vec<UnknownResolutionCandidate>,
                    kind: ComputerStepKind,
                    action_kind: ActionKind,
                    cost: f64| {
            if cost.is_finite() && cost > 0.0 {
                out.push(UnknownResolutionCandidate::new(
                    unknown.kind(),
                    action_kind,
                    ActionValue {
                        action: kind.action_id().to_string(),
                        value: decision_value,
                        cost,
                        value_per_cost: decision_value / cost,
                    },
                ));
            }
        };
        match (unknown.kind(), context) {
            (
                Uk::Discretization,
                RunCostContext::Cooling {
                    base_tets,
                    fidelity,
                    ..
                },
            ) => {
                let mult = cooling_ladder_conduction_multiplier(*base_tets);
                let cost = timing
                    .map(|t| estimate_cooling_ladder_wall_s(t, *base_tets))
                    .unwrap_or(mult);
                let step_kind = if fidelity == "ladder" {
                    ComputerStepKind::RaiseLadderBudget
                } else {
                    ComputerStepKind::RefineMeshLadder
                };
                push(&mut out, step_kind, ActionKind::MeshRefinement, cost);
            }
            (
                Uk::Discretization,
                RunCostContext::Assembly {
                    analysis,
                    dt_s: Some(_),
                    ..
                },
            ) if analysis == "transient" => {
                let cost = timing
                    .map(estimate_assembly_dt_halve_wall_s)
                    .unwrap_or(2.0);
                push(
                    &mut out,
                    ComputerStepKind::HalveAssemblyDt,
                    ActionKind::TimeRefinement,
                    cost,
                );
            }
            (Uk::SolverAlgebraic, RunCostContext::Cooling { tolerance_rel, .. })
                if *tolerance_rel > 1e-12 =>
            {
                let cost = timing
                    .map(estimate_tolerance_tighten_wall_s)
                    .unwrap_or(1.5);
                push(
                    &mut out,
                    ComputerStepKind::TightenSolverTolerance,
                    ActionKind::SolverTolerance,
                    cost,
                );
            }
            (Uk::Roundoff, RunCostContext::Assembly { precision, .. })
                if precision != "f64" =>
            {
                let cost = timing
                    .map(estimate_assembly_precision_wall_s)
                    .unwrap_or(2.0);
                push(
                    &mut out,
                    ComputerStepKind::PromoteAssemblyPrecision,
                    ActionKind::RepresentationEscalation,
                    cost,
                );
            }
            // Physical terms (Measurement, ModelForm, Geometry, BoundaryConditions,
            // unstated card Parameters) and unsupported solver roundoff gaps receive
            // NO fabricated price -> `RecommendedEvidence::Unpriced`.
            _ => {}
        }
    }
    out
}

/// Construct deterministic `NextActionItem`s for sealed reports (`report_stage`
/// and `assembly_run/report.rs`) via `fs_voi::recommend_unknown_resolutions`.
#[must_use]
pub(crate) fn build_report_next_actions(
    verdict: &ComplianceVerdict,
    qoi_name: &str,
    qoi_unit: &str,
    context: &RunCostContext,
) -> Vec<NextActionItem> {
    let candidates = build_voi_candidates(verdict, context, None);
    let recs = recommend_unknown_resolutions(verdict, &candidates);
    let mut priced_items = Vec::new();
    let mut unpriced_items = Vec::new();
    for rec in recs {
        match &rec.recommended_evidence {
            RecommendedEvidence::Priced {
                action,
                cost,
                ..
            } => {
                let step_kind = ComputerStepKind::parse_action_id(action);
                let mem_req = match (step_kind, context) {
                    (
                        Some(ComputerStepKind::RefineMeshLadder | ComputerStepKind::RaiseLadderBudget),
                        RunCostContext::Cooling { base_tets, .. },
                    ) => estimate_cooling_ladder_memory_bytes(*base_tets),
                    _ => context.file_memory_bytes(),
                };
                let setting: &str = match step_kind {
                    Some(k) => k.setting_hint(),
                    None => action.as_str(),
                };
                let mem_flag = if mem_req > context.file_memory_bytes() {
                    format!(" --memory {}", format_memory_flag(mem_req))
                } else {
                    String::new()
                };
                let cmd_hint = match context {
                    RunCostContext::Cooling { .. } => format!(
                        "frankensim run <project.fsim> <ledger> --materials <pack> --until-decided --within <time>{mem_flag}"
                    ),
                    RunCostContext::Assembly { analysis, .. } => format!(
                        "frankensim run <assembly.fsim> <ledger> --analysis {analysis} --until-decided --within <time>{mem_flag}"
                    ),
                };
                let suggested_action = format!(
                    "{action} ({setting}; ~{cost:.1}x base solve work, memory {}; run `{cmd_hint}`)",
                    format_memory_human(mem_req),
                );
                priced_items.push((
                    *cost,
                    NextActionItem {
                        unknown: rec.unknown.name().to_string(),
                        required_magnitude: rec.required_magnitude,
                        unit: qoi_unit.to_string(),
                        suggested_action,
                        reason: rec.reason,
                    },
                ));
            }
            RecommendedEvidence::Unpriced { .. } => {
                let suggested_action = if is_physical_unknown(rec.unknown) {
                    let test = physical_test_description(rec.unknown, qoi_name, &rec.reason);
                    format!(
                        "Physical step (unpriced): measure `{qoi_name}` to within {:.4} {qoi_unit} via {test}",
                        rec.required_magnitude
                    )
                } else {
                    format!(
                        "No automated CLI refinement step available (unpriced; gap threshold {:.4} {qoi_unit})",
                        rec.required_magnitude
                    )
                };
                unpriced_items.push(NextActionItem {
                    unknown: rec.unknown.name().to_string(),
                    required_magnitude: rec.required_magnitude,
                    unit: qoi_unit.to_string(),
                    suggested_action,
                    reason: rec.reason,
                });
            }
        }
    }
    priced_items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut items: Vec<NextActionItem> = priced_items.into_iter().map(|(_, item)| item).collect();
    items.extend(unpriced_items);
    items
}

#[must_use]
pub(crate) const fn is_physical_unknown(kind: Uk) -> bool {
    matches!(
        kind,
        Uk::Measurement
            | Uk::ModelForm
            | Uk::Geometry
            | Uk::BoundaryConditions
            | Uk::Parameters
    )
}

fn sanitize_bounded_id(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for ch in raw.chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_lowercase() || low.is_ascii_digit() || matches!(low, '-' | '_' | '.' | ':')
        {
            out.push(low);
        } else if matches!(ch, '/' | ' ' | '^' | '*') {
            out.push('_');
        }
        if out.len() >= 64 {
            break;
        }
    }
    if out.is_empty() {
        fallback.to_string()
    } else {
        out
    }
}

/// Reconstruct an `EngineeringUncertaintyBudget` from report `BudgetTermItem`s
/// and assess it with optional `UnknownPlausibilityBound`s, then build a ranked
/// [`SettlementPlan`] using THIS run's `StageTimingSummary`.
pub(crate) fn analyze_requirement_settlement(
    req: &RequirementReportItem,
    terms: &[BudgetTermItem],
    nominal_value: Option<f64>,
    relation: RequirementRelation,
    plausibility_bounds: &[UnknownPlausibilityBound],
    context: &RunCostContext,
    timing: Option<&StageTimingSummary>,
) -> Option<SettlementPlan> {
    let mut reconstructed_terms = Vec::with_capacity(Uk::ALL.len());
    for kind in Uk::ALL {
        let matching = terms
            .iter()
            .find(|t| t.qoi == req.qoi && t.kind == kind.name());
        let (state, value, reason_str, owner) = match matching {
            Some(t) => (
                t.state.as_str(),
                t.value,
                t.reason.as_str(),
                t.owner.as_str(),
            ),
            None => ("no-data", None, "term omitted from retained budget", kind.name()),
        };
        let role_id = sanitize_bounded_id(owner, kind.name());
        let provenance =
            UncertaintyArtifactRef::new(&role_id, hash_bytes(kind.name().as_bytes())).ok()?;
        let clipped_reason = clip_reason(if reason_str.trim().is_empty() {
            "retained-budget-term"
        } else {
            reason_str
        });
        let tv = match (state, value) {
            ("negligible", _) => TermValue::negligible(clipped_reason).ok()?,
            ("no-data", _) => TermValue::unknown(clipped_reason).ok()?,
            (_, Some(hw)) if hw.is_finite() => TermValue::interval(0.0, hw.abs()).ok()?,
            _ => TermValue::unknown(clipped_reason).ok()?,
        };
        reconstructed_terms.push(EngineeringUncertaintyTerm::try_new(kind, tv, provenance).ok()?);
    }

    let qoi_id = sanitize_bounded_id(&req.qoi, "qoi");
    let unit_id = sanitize_bounded_id(&req.unit, "si");
    let budget =
        EngineeringUncertaintyBudget::try_new(&qoi_id, &unit_id, reconstructed_terms).ok()?;
    let threshold = match relation {
        RequirementRelation::AtMost => req.effective_limit - req.required_margin,
        RequirementRelation::AtLeast => req.effective_limit + req.required_margin,
    };
    let nominal = nominal_value.unwrap_or(match relation {
        RequirementRelation::AtMost => req.effective_limit - req.nominal_margin,
        RequirementRelation::AtLeast => req.effective_limit + req.nominal_margin,
    });
    if !nominal.is_finite() || !threshold.is_finite() {
        return None;
    }
    let scalar_req = ScalarRequirement::try_new(
        &hash_bytes(req.id.as_bytes()).to_hex(),
        &qoi_id,
        &unit_id,
        relation,
        threshold,
        UncertaintyArtifactRef::new("retained-requirement", hash_bytes(req.id.as_bytes())).ok()?,
    )
    .ok()?;

    let verdict = budget
        .assess_requirement(nominal, &scalar_req, plausibility_bounds)
        .ok()?;
    Some(plan_from_verdict(
        &budget,
        &verdict,
        nominal,
        req.nominal_margin,
        &req.qoi,
        &req.unit,
        plausibility_bounds,
        context,
        timing,
    ))
}

/// Build a ranked [`SettlementPlan`] directly from an `EngineeringUncertaintyBudget`
/// and its `ComplianceVerdict` (including non-flipping missing-term notes).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_from_verdict(
    budget: &EngineeringUncertaintyBudget,
    verdict: &ComplianceVerdict,
    nominal_value: f64,
    nominal_margin: f64,
    qoi_name: &str,
    unit: &str,
    plausibility_bounds: &[UnknownPlausibilityBound],
    context: &RunCostContext,
    timing: Option<&StageTimingSummary>,
) -> SettlementPlan {
    let verdict_outcome = match verdict {
        ComplianceVerdict::Compliant { .. } => "satisfied".to_string(),
        ComplianceVerdict::NonCompliant { .. } => "violated".to_string(),
        ComplianceVerdict::Indeterminate { .. } => "indeterminate".to_string(),
    };

    // Rule 3: identify any missing (`Unknown`) term bounded strictly below the
    // decision headroom so it cannot change the verdict, and NEVER recommend it.
    let mut non_flipping = Vec::new();
    let flipping_kinds: Vec<Uk> = verdict
        .flipping_unknowns()
        .iter()
        .map(|u| u.kind())
        .collect();
    let decision_headroom = match verdict {
        ComplianceVerdict::Compliant { margin, .. } => Some(*margin),
        ComplianceVerdict::NonCompliant { shortfall, .. } => Some(*shortfall),
        ComplianceVerdict::Indeterminate { .. } => None,
    };
    for pb in plausibility_bounds {
        let is_unknown = matches!(budget.term(pb.kind()).value(), TermValue::Unknown { .. });
        if !is_unknown || flipping_kinds.contains(&pb.kind()) {
            continue;
        }
        let headroom = decision_headroom
            .map(|h| h + pb.maximum_abs_effect())
            .unwrap_or_else(|| {
                verdict
                    .flipping_unknowns()
                    .first()
                    .map_or(nominal_margin.abs(), |u| u.required_magnitude())
            });
        let note = format!(
            "Missing term `{}` (bounded <= {:.4} {unit}) cannot change the `{verdict_outcome}` verdict (headroom {:.4} {unit}) and is not recommended.",
            pb.kind().name(),
            pb.maximum_abs_effect(),
            headroom
        );
        non_flipping.push(NonFlippingUnknown {
            kind: pb.kind().name().to_string(),
            bound: pb.maximum_abs_effect(),
            headroom,
            unit: unit.to_string(),
            note,
        });
    }

    if !matches!(verdict, ComplianceVerdict::Indeterminate { .. }) {
        return SettlementPlan {
            verdict_outcome,
            qoi_name: qoi_name.to_string(),
            unit: unit.to_string(),
            nominal_value: Some(nominal_value),
            nominal_margin,
            actions: Vec::new(),
            non_flipping,
        };
    }

    let candidates = build_voi_candidates(verdict, context, timing);
    let recs: Vec<UnknownResolutionRecommendation> =
        recommend_unknown_resolutions(verdict, &candidates);

    let mut computer_actions = Vec::new();
    let mut other_actions = Vec::new();

    for rec in recs {
        match rec.recommended_evidence {
            RecommendedEvidence::Priced { action, cost, .. } => {
                if let Some(step_kind) = ComputerStepKind::parse_action_id(&action) {
                    let (work_multiplier, required_memory_bytes) = match (step_kind, context) {
                        (
                            ComputerStepKind::RefineMeshLadder
                            | ComputerStepKind::RaiseLadderBudget,
                            RunCostContext::Cooling { base_tets, .. },
                        ) => (
                            cooling_ladder_conduction_multiplier(*base_tets),
                            estimate_cooling_ladder_memory_bytes(*base_tets),
                        ),
                        (ComputerStepKind::TightenSolverTolerance, _) => {
                            (1.5, context.file_memory_bytes())
                        }
                        (ComputerStepKind::HalveAssemblyDt, _) => {
                            (2.0, context.file_memory_bytes())
                        }
                        (ComputerStepKind::PromoteAssemblyPrecision, _) => {
                            (2.5, context.file_memory_bytes())
                        }
                        _ => (1.0, context.file_memory_bytes()),
                    };
                    let estimated_wall_s = if timing.is_some() {
                        cost
                    } else {
                        // Fallback if no real timing was retained: conservative 1s * multiplier.
                        work_multiplier
                    };
                    computer_actions.push((
                        estimated_wall_s,
                        SettlementAction::Computer(ComputerStep {
                            kind: step_kind,
                            unknown: rec.unknown,
                            estimated_wall_s,
                            work_multiplier,
                            required_memory_bytes,
                            required_magnitude: rec.required_magnitude,
                            unit: unit.to_string(),
                            gap_description: plain_gap_phrase(rec.unknown, &rec.reason),
                        }),
                    ));
                }
            }
            RecommendedEvidence::Unpriced { .. } => {
                if is_physical_unknown(rec.unknown) {
                    other_actions.push(SettlementAction::Physical(PhysicalStep {
                        unknown: rec.unknown,
                        quantity: qoi_name.to_string(),
                        required_magnitude: rec.required_magnitude,
                        unit: unit.to_string(),
                        test_description: physical_test_description(
                            rec.unknown,
                            qoi_name,
                            &rec.reason,
                        ),
                        gap_description: plain_gap_phrase(rec.unknown, &rec.reason),
                        original_reason: rec.reason,
                    }));
                } else {
                    other_actions.push(SettlementAction::UnsupportedSolverGap {
                        unknown: rec.unknown,
                        required_magnitude: rec.required_magnitude,
                        unit: unit.to_string(),
                        gap_description: plain_gap_phrase(rec.unknown, &rec.reason),
                        reason: rec.reason,
                    });
                }
            }
        }
    }

    // Rank computer steps cheapest-first, followed by physical/unpriced steps.
    computer_actions.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut actions: Vec<SettlementAction> =
        computer_actions.into_iter().map(|(_, a)| a).collect();
    actions.extend(other_actions);

    SettlementPlan {
        verdict_outcome,
        qoi_name: qoi_name.to_string(),
        unit: unit.to_string(),
        nominal_value: Some(nominal_value),
        nominal_margin,
        actions,
        non_flipping,
    }
}

/// Format the user-facing advice sentence and exact copy-pasteable command (if
/// a computer step can resolve the gap).
#[must_use]
pub(crate) fn format_settlement_advice(
    plan: &SettlementPlan,
    context: &RunCostContext,
    template: Option<&CommandTemplate>,
) -> (Option<String>, Option<String>) {
    if plan.is_decided() {
        if plan.non_flipping.is_empty() {
            return (None, None);
        }
        let joined = plan
            .non_flipping
            .iter()
            .map(|n| n.note.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        return (Some(joined), None);
    }

    let Some(primary) = plan.primary_action() else {
        return (
            Some(format!(
                "Cannot tell yet: `{}` is indeterminate because measured uncertainty overlaps the requirement margin.",
                plan.qoi_name
            )),
            None,
        );
    };

    match primary {
        SettlementAction::Computer(step) => {
            let file_wall_s = context.file_wall_budget_s();
            let file_mem_bytes = context.file_memory_bytes();
            let needs_more_time = step.estimated_wall_s > file_wall_s;
            let needs_more_mem = step.required_memory_bytes > file_mem_bytes;
            let within_arg = needs_more_time.then(|| recommended_within_secs(step.estimated_wall_s));
            let mem_arg = needs_more_mem.then_some(step.required_memory_bytes);
            let cmd = match template {
                Some(t) => t.render_until_decided(within_arg, mem_arg),
                None => {
                    let mut c = match context {
                        RunCostContext::Cooling { .. } => {
                            "frankensim run <project.fsim> <ledger.db> --materials <pack> --until-decided"
                                .to_string()
                        }
                        RunCostContext::Assembly { analysis, .. } => {
                            format!(
                                "frankensim run <assembly.fsim> <ledger.db> --analysis {analysis} --until-decided"
                            )
                        }
                    };
                    if let Some(secs) = within_arg {
                        let _ = write!(c, " --within {}", format_duration_flag(secs));
                    }
                    if let Some(bytes) = mem_arg {
                        let _ = write!(c, " --memory {}", format_memory_flag(bytes));
                    }
                    c
                }
            };
            let est_human = format_duration_human(step.estimated_wall_s);
            let mut sentence = format!(
                "Cannot tell yet: {}. `{cmd}` should settle it in about {est_human}.",
                step.gap_description
            );
            if needs_more_time || needs_more_mem {
                let _ = write!(
                    sentence,
                    " The file allows {} and {}.",
                    format_budget_duration(file_wall_s),
                    format_memory_human(file_mem_bytes),
                );
            }
            if !plan.non_flipping.is_empty() {
                for nf in &plan.non_flipping {
                    sentence.push(' ');
                    sentence.push_str(&nf.note);
                }
            }
            (Some(sentence), Some(cmd))
        }
        SettlementAction::Physical(step) => {
            let sentence = format!(
                "Cannot tell yet: {}. Physical measurement required (unpriced; no computer step can settle this): measure `{}` to within {:.4} {} via {}.",
                step.gap_description,
                step.quantity,
                step.required_magnitude,
                step.unit,
                step.test_description
            );
            (Some(sentence), None)
        }
        SettlementAction::UnsupportedSolverGap {
            unknown,
            required_magnitude,
            unit,
            gap_description,
            reason,
        } => {
            let sentence = format!(
                "Cannot tell yet: {gap_description}. No automated solver flag currently bounds `{}` for this physics path (threshold {:.4} {unit}; {reason}).",
                unknown.name(),
                required_magnitude
            );
            (Some(sentence), None)
        }
    }
}

/// Extract cooling run cost context from an already-parsed conduction receipt
/// JSON node, `ProjectSpec`, and/or report JSON.
#[must_use]
pub(crate) fn cooling_context_from_json(
    conduction_val: Option<&JsonValue>,
    spec: Option<&ProjectSpec>,
    report_json: Option<&JsonValue>,
) -> RunCostContext {
    let base_tets = conduction_val
        .and_then(|v| v.path(&["ladder", "rungs"]))
        .and_then(JsonValue::as_array)
        .and_then(|rows| rows.first())
        .and_then(|row| row.f64_field("tets"))
        .map(|n| (n.max(1.0)) as usize)
        .or_else(|| {
            conduction_val
                .and_then(|v| v.path(&["mesh", "tets"]))
                .and_then(JsonValue::as_f64)
                .map(|n| (n.max(1.0)) as usize)
        })
        .unwrap_or(1);
    let ladder_rungs_count = conduction_val
        .and_then(|v| v.path(&["ladder", "rungs"]))
        .and_then(JsonValue::as_array)
        .map_or(1, |rows| rows.len());
    let fidelity = spec
        .and_then(|s| s.solver.as_ref())
        .map(|s| s.fidelity.clone())
        .unwrap_or_else(|| {
            if ladder_rungs_count >= 3 {
                "ladder".to_string()
            } else {
                "auto".to_string()
            }
        });
    let tolerance_rel = spec
        .and_then(|s| s.solver.as_ref())
        .map_or(1e-6, |s| s.tolerance_rel);
    let file_wall_budget_s = spec
        .and_then(|s| s.budgets.as_ref())
        .map(|b| b.solve_time.value)
        .or_else(|| {
            report_json
                .and_then(|r| r.path(&["provenance", "wall_budget_s"]))
                .and_then(JsonValue::as_f64)
        })
        .unwrap_or(60.0);
    let file_memory_bytes = spec
        .and_then(|s| s.budgets.as_ref())
        .map(|b| b.memory_bytes)
        .or_else(|| {
            report_json
                .and_then(|r| r.path(&["provenance", "mem_budget_bytes"]))
                .and_then(JsonValue::as_f64)
                .map(|v| v.max(0.0) as u64)
        })
        .unwrap_or(64 * MIB);
    let is_transient = conduction_val.and_then(|v| v.get("transient")).is_some();
    RunCostContext::Cooling {
        base_tets,
        fidelity,
        tolerance_rel,
        file_wall_budget_s,
        file_memory_bytes,
        is_transient,
        roundoff_supported: !is_transient,
    }
}

/// Extract cooling run cost context (base mesh tet count, fidelity, tolerance,
/// file budgets) from a retained conduction receipt + `ProjectSpec` or report JSON.
#[must_use]
pub(crate) fn cooling_context_from_receipts(
    conduction_receipt_json: Option<&str>,
    spec: Option<&ProjectSpec>,
    report_json: Option<&JsonValue>,
) -> RunCostContext {
    let conduction_val = conduction_receipt_json.and_then(|s| JsonValue::parse(s).ok());
    cooling_context_from_json(conduction_val.as_ref(), spec, report_json)
}

/// Extract assembly run cost context from the retained source/report/budget.
#[must_use]
pub(crate) fn assembly_context_from_source(
    source_text: Option<&str>,
    analysis: &str,
    wall_budget_s: f64,
    mem_budget_bytes: u64,
) -> RunCostContext {
    let mut dt_s = None;
    let mut precision = "f64".to_string();
    if let Some(src) = source_text
        && let Ok(ast) = fs_ir::sexpr::parse(src)
        && let Some(items) = ast.items()
    {
        for clause in items.iter().skip(2) {
            let Some(sub) = clause.items() else { continue };
            match clause.head() {
                Some("time-plan") => {
                    for pair in sub.windows(2) {
                        if matches!(&pair[0].kind, fs_ir::ast::NodeKind::Keyword(k) if k == "dt")
                            && let fs_ir::ast::NodeKind::Qty { value, .. } = pair[1].kind
                            && value.is_finite()
                            && value > 0.0
                        {
                            dt_s = Some(value);
                        }
                    }
                }
                Some("precision") if sub.len() >= 2 => {
                    if let fs_ir::ast::NodeKind::Symbol(s) | fs_ir::ast::NodeKind::Str(s) =
                        &sub[1].kind
                    {
                        precision = s.clone();
                    }
                }
                _ => {}
            }
        }
    }
    RunCostContext::Assembly {
        analysis: analysis.to_string(),
        dt_s,
        precision,
        file_wall_budget_s: wall_budget_s,
        file_memory_bytes: mem_budget_bytes,
        has_higher_fidelity_rung: false,
    }
}

/// Inspect a completed cooling solve in `ledger` and produce its VOI
/// `SettlementPlan` and advice sentence using THIS run's retained stage timings.
pub(crate) fn inspect_completed_cooling_run(
    ledger: &Ledger,
    run_id: &str,
    spec: Option<&ProjectSpec>,
    live_stages: Option<&[StageSummary]>,
    template: Option<&CommandTemplate>,
) -> Option<(SettlementPlan, Option<String>, Option<String>, CoarseAnswer)> {
    let export = crate::solve::load_completed_run(ledger, run_id).ok()?;
    let report_str = String::from_utf8(export.report_json).ok()?;
    let report_val = JsonValue::parse(&report_str).ok()?;
    let (reqs, terms) = parse_report_requirements_and_terms(&report_val);
    let req = reqs.first()?;
    let qoi_value = report_val
        .get("qois")
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.iter().find(|q| q.str_field("name") == Some(req.qoi.as_str())))
        .and_then(|q| q.f64_field("nominal_value"));
    let conduction_json = export
        .stages
        .iter()
        .find(|(name, _, _)| *name == "conduction")
        .and_then(|(_, _, hash)| ContentHash::from_hex(hash))
        .and_then(|h| ledger.get_artifact(&h).ok().flatten())
        .and_then(|b| String::from_utf8(b).ok());
    let context = cooling_context_from_receipts(conduction_json.as_deref(), spec, Some(&report_val));
    let timing = live_stages
        .and_then(|s| StageTimingSummary::from_solve_stages(s, "conduction"))
        .or_else(|| StageTimingSummary::from_ledger_stage_ops(ledger, &export.stages, "conduction"));
    let plan = analyze_requirement_settlement(
        req,
        &terms,
        qoi_value,
        RequirementRelation::AtMost,
        &[],
        &context,
        timing.as_ref(),
    )?;
    let (advice, next_cmd) = format_settlement_advice(&plan, &context, template);
    let coarse = CoarseAnswer {
        run_id: run_id.to_string(),
        qoi_name: req.qoi.clone(),
        qoi_value: qoi_value.unwrap_or(req.effective_limit - req.nominal_margin),
        unit: req.unit.clone(),
        nominal_margin: req.nominal_margin,
        verdict: req.outcome.clone(),
        unmeasured_terms: req.unmeasured_terms.clone(),
        wall_s: timing.map_or(0.0, |t| t.total_wall_s),
    };
    Some((plan, advice, next_cmd, coarse))
}

/// Inspect a completed assembly run in `ledger` and produce its VOI
/// `SettlementPlan` and advice sentence using THIS run's retained stage timings.
pub(crate) fn inspect_completed_assembly_run(
    ledger: &Ledger,
    run_id: &str,
    source_text: Option<&str>,
    analysis: &str,
    wall_budget_s: f64,
    mem_budget_bytes: u64,
    live_stages: Option<&[StageSummary]>,
    template: Option<&CommandTemplate>,
) -> Option<(SettlementPlan, Option<String>, Option<String>, CoarseAnswer)> {
    let parsed_run = crate::solve::SolveRunId::parse_hex(run_id)?;
    let exp = crate::assembly_run::explain_assembly_run(ledger, parsed_run).ok()?;
    let raw_qb = exp.qoi_budget_json.as_deref()?;
    let qb_val = JsonValue::parse(raw_qb).ok()?;
    let qb = crate::assembly_run::budget::EvaluatedQoiBudget::from_json(raw_qb).ok()?;
    let req = qb
        .requirements
        .iter()
        .find(|r| r.outcome == "indeterminate")
        .or_else(|| qb.requirements.first())?;
    let req_json = qb_val
        .get("requirements")
        .and_then(JsonValue::as_array)
        .and_then(|arr| arr.iter().find(|r| r.str_field("id") == Some(req.id.as_str())));
    let qoi_value = req_json.and_then(|r| r.f64_field("nominal"));
    let relation = match req_json.and_then(|r| r.str_field("relation")) {
        Some("at-least") => RequirementRelation::AtLeast,
        _ => RequirementRelation::AtMost,
    };
    let eff_wall = qb_val.f64_field("wall_budget_s").unwrap_or(wall_budget_s);
    let context = assembly_context_from_source(source_text, analysis, eff_wall, mem_budget_bytes);
    let stage_refs: Vec<(&str, i64, String)> = exp
        .stages
        .iter()
        .map(|(n, op, h)| (n.as_str(), *op, h.clone()))
        .collect();
    let timing = live_stages
        .and_then(|s| StageTimingSummary::from_solve_stages(s, "run"))
        .or_else(|| StageTimingSummary::from_ledger_stage_ops(ledger, &stage_refs, "run"));
    let plan = analyze_requirement_settlement(
        req,
        &qb.terms,
        qoi_value,
        relation,
        &[],
        &context,
        timing.as_ref(),
    )?;
    let (advice, next_cmd) = format_settlement_advice(&plan, &context, template);
    let coarse = CoarseAnswer {
        run_id: run_id.to_string(),
        qoi_name: req.qoi.clone(),
        qoi_value: qoi_value.unwrap_or(req.effective_limit - req.nominal_margin),
        unit: req.unit.clone(),
        nominal_margin: req.nominal_margin,
        verdict: req.outcome.clone(),
        unmeasured_terms: req.unmeasured_terms.clone(),
        wall_s: timing.map_or(0.0, |t| t.total_wall_s),
    };
    Some((plan, advice, next_cmd, coarse))
}

/// Summary of the coarse (initial) answer shown immediately before any
/// escalation runs.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CoarseAnswer {
    pub(crate) run_id: String,
    pub(crate) qoi_name: String,
    pub(crate) qoi_value: f64,
    pub(crate) unit: String,
    pub(crate) nominal_margin: f64,
    pub(crate) verdict: String,
    pub(crate) unmeasured_terms: Vec<String>,
    pub(crate) wall_s: f64,
}

impl CoarseAnswer {
    #[must_use]
    pub(crate) fn format_line(&self) -> String {
        if self.unmeasured_terms.is_empty() {
            format!(
                "COARSE answer: qoi={} value={:.6} {} nominal_margin={:.6} {} verdict={} wall_s={:.3}",
                self.qoi_name,
                self.qoi_value,
                self.unit,
                self.nominal_margin,
                self.unit,
                self.verdict,
                self.wall_s
            )
        } else {
            format!(
                "COARSE answer: qoi={} value={:.6} {} nominal_margin={:.6} {} verdict={} unmeasured=[{}] wall_s={:.3}",
                self.qoi_name,
                self.qoi_value,
                self.unit,
                self.nominal_margin,
                self.unit,
                self.verdict,
                self.unmeasured_terms.join(","),
                self.wall_s
            )
        }
    }

    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let mut out = String::from("{");
        let _ = write!(
            out,
            "\"run\":{},\"qoi\":{},\"value\":{:.12e},\"unit\":{},\"nominal_margin\":{:.12e},\"verdict\":{},\"wall_s\":{:.6},\"unmeasured_terms\":[",
            crate::import::json_string(&self.run_id),
            crate::import::json_string(&self.qoi_name),
            self.qoi_value,
            crate::import::json_string(&self.unit),
            self.nominal_margin,
            crate::import::json_string(&self.verdict),
            self.wall_s,
        );
        for (i, u) in self.unmeasured_terms.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&crate::import::json_string(u));
        }
        out.push_str("]}");
        out
    }
}

/// One logged iteration of `--until-decided`: step, candidate, predicted cost,
/// actual cost, and resulting verdict.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SettleStepLog {
    pub(crate) step: usize,
    pub(crate) candidate: String,
    pub(crate) predicted_cost_s: Option<f64>,
    pub(crate) actual_cost_s: f64,
    pub(crate) verdict: String,
    pub(crate) qoi_value: Option<f64>,
    pub(crate) unit: String,
    pub(crate) run_id: String,
}

impl SettleStepLog {
    #[must_use]
    pub(crate) fn format_line(&self) -> String {
        let pred = self
            .predicted_cost_s
            .map_or_else(|| "none".to_string(), |v| format!("{v:.3}s"));
        let val = self
            .qoi_value
            .map_or_else(|| "none".to_string(), |v| format!("{v:.6} {}", self.unit));
        format!(
            "SETTLE step={} candidate={} predicted_cost={} actual_cost={:.3}s verdict={} value={} run={}",
            self.step, self.candidate, pred, self.actual_cost_s, self.verdict, val, self.run_id
        )
    }

    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let pred = self
            .predicted_cost_s
            .map_or_else(|| "null".to_string(), |v| format!("{v:.6}"));
        let val = self
            .qoi_value
            .map_or_else(|| "null".to_string(), |v| format!("{v:.12e}"));
        format!(
            "{{\"step\":{},\"candidate\":{},\"predicted_cost_s\":{pred},\"actual_cost_s\":{:.6},\"verdict\":{},\"qoi_value\":{val},\"unit\":{},\"run\":{}}}",
            self.step,
            crate::import::json_string(&self.candidate),
            self.actual_cost_s,
            crate::import::json_string(&self.verdict),
            crate::import::json_string(&self.unit),
            crate::import::json_string(&self.run_id),
        )
    }
}

/// Result of running a cooling project with `--until-decided` (or explicit overrides).
#[derive(Debug)]
pub(crate) struct CoolingSettleRun {
    pub(crate) final_outcome: SolveOutcome,
    pub(crate) final_progress: Vec<String>,
    pub(crate) coarse: Option<CoarseAnswer>,
    pub(crate) steps: Vec<SettleStepLog>,
    pub(crate) advice: Option<String>,
    pub(crate) next_command: Option<String>,
    pub(crate) stop_reason: &'static str,
}

/// Build an escalated [`DecodedProject`] in memory without modifying disk files.
pub(crate) fn escalate_cooling_project(
    base: &DecodedProject,
    step_kind: Option<ComputerStepKind>,
    wall_budget_s: f64,
    memory_bytes: u64,
) -> Result<DecodedProject, SolveRefusal> {
    let mut spec = base.spec.clone();
    if let Some(budgets) = spec.budgets.as_mut() {
        budgets.solve_time.value = wall_budget_s.max(1e-3);
        budgets.memory_bytes = memory_bytes.max(1024 * 1024);
    }
    if let Some(kind) = step_kind {
        let solver = spec.solver.get_or_insert(fs_project::SolverSettings {
            fidelity: "auto".to_string(),
            tolerance_rel: 1e-6,
        });
        match kind {
            ComputerStepKind::RefineMeshLadder | ComputerStepKind::RaiseLadderBudget => {
                solver.fidelity = "ladder".to_string();
            }
            ComputerStepKind::TightenSolverTolerance => {
                solver.tolerance_rel = (solver.tolerance_rel * 1e-3).max(1e-12);
            }
            ComputerStepKind::HalveAssemblyDt | ComputerStepKind::PromoteAssemblyPrecision => {}
        }
    }
    let printed = fs_project::print_sexpr(&spec).map_err(|e| {
        SolveRefusal::plain(
            "cli-settle-escalate-print",
            format!("failed to serialize escalated project: {e}"),
            "report the project serialization defect",
        )
    })?;
    fs_project::parse_sexpr_migrating(&printed)
        .map(|m| m.decoded)
        .map_err(|e| {
            SolveRefusal::plain(
                "cli-settle-escalate-parse",
                format!("escalated project failed re-admission: {e}"),
                "report the project re-admission defect",
            )
        })
}

/// Ensure `escalated` has a verified geometry import in `ledger` by replaying
/// the exact retained raw geometry bytes & import policy from `base_run_id`'s
/// verified Stage-0 `import-verify` receipt. Never alters import security checks.
pub(crate) fn ensure_escalated_geometry_imported(
    ledger: &Ledger,
    base_run_id: &str,
    escalated: &DecodedProject,
) -> Result<(), SolveRefusal> {
    let export = crate::solve::load_completed_run(ledger, base_run_id)?;
    let (_, _, import_verify_hash) = export
        .stages
        .iter()
        .find(|(name, _, _)| *name == "import-verify")
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-missing",
                "base run lacks a retained import-verify receipt",
                "re-run `frankensim import` for the base project",
            )
        })?;
    let iv_bytes = ContentHash::from_hex(import_verify_hash)
        .and_then(|h| ledger.get_artifact(&h).ok().flatten())
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-receipt",
                "cannot read base run's import-verify receipt artifact",
                "verify ledger integrity",
            )
        })?;
    let iv_text = String::from_utf8(iv_bytes).map_err(|_| {
        SolveRefusal::plain(
            "cli-settle-import-utf8",
            "base import-verify receipt is not valid UTF-8",
            "verify ledger integrity",
        )
    })?;
    let iv_val = JsonValue::parse(&iv_text).map_err(|e| {
        SolveRefusal::plain(
            "cli-settle-import-json",
            format!("cannot parse base import-verify receipt: {e}"),
            "verify ledger integrity",
        )
    })?;
    let import_op = iv_val
        .f64_field("import_op")
        .map(|v| v as i64)
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-op",
                "base import-verify receipt has no `import_op`",
                "re-run `frankensim import`",
            )
        })?;
    let verified_rows = iv_val
        .get("verified")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-verified",
                "base import-verify receipt has no `verified` array",
                "re-run `frankensim import`",
            )
        })?;
    let op_row = ledger
        .op(import_op)
        .map_err(|e| {
            SolveRefusal::plain(
                "cli-settle-import-op-read",
                format!("cannot read base import operation {import_op}: {e}"),
                "verify ledger integrity",
            )
        })?
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-op-missing",
                format!("base import operation {import_op} not found in ledger"),
                "re-run `frankensim import`",
            )
        })?;
    let ir_val = JsonValue::parse(&op_row.ir).map_err(|e| {
        SolveRefusal::plain(
            "cli-settle-import-ir",
            format!("cannot parse base import IR: {e}"),
            "re-run `frankensim import`",
        )
    })?;
    let ir_sources = ir_val
        .get("sources")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-sources",
                "base import IR has no `sources` array",
                "re-run `frankensim import`",
            )
        })?;
    let geometry = escalated.spec.geometry.as_deref().unwrap_or(&[]);
    if geometry.len() != verified_rows.len() || geometry.len() != ir_sources.len() {
        return Err(SolveRefusal::plain(
            "cli-settle-import-count",
            "escalated project geometry count does not match base import",
            "report the escalation geometry mismatch",
        ));
    }

    let mut raw = RawGeometryLibrary::new();
    for ((artifact, vrow), srow) in geometry.iter().zip(verified_rows).zip(ir_sources) {
        let raw_hash_hex = vrow.str_field("raw_source").ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-raw-hash",
                "base import-verify row lacks `raw_source`",
                "re-run `frankensim import`",
            )
        })?;
        let raw_bytes = ContentHash::from_hex(raw_hash_hex)
            .and_then(|h| ledger.get_artifact(&h).ok().flatten())
            .ok_or_else(|| {
                SolveRefusal::plain(
                    "cli-settle-raw-bytes",
                    format!("retained raw geometry `{raw_hash_hex}` is missing from ledger"),
                    "re-run `frankensim import`",
                )
            })?;
        let policy = srow.get("policy").ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-policy",
                "base import IR source row lacks `policy`",
                "re-run `frankensim import`",
            )
        })?;
        let kind = policy.str_field("kind").unwrap_or("mesh");
        let length_unit = policy.str_field("length_unit").unwrap_or("m");
        let named_groups = parse_named_groups(policy.get("named_groups"));
        let label = format!("ledger:import-op-{import_op}:{}", artifact.role);
        if kind == "faceted-step" {
            let root_id = policy.f64_field("root_id").unwrap_or(1.0) as u64;
            let target_h = policy
                .str_field("target_h_bits")
                .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                .map(f64::from_bits)
                .unwrap_or(1e-3);
            raw.insert_faceted_step(
                artifact,
                label,
                raw_bytes,
                root_id,
                length_unit,
                target_h,
                named_groups,
            );
        } else {
            let max_hole_edges = policy.f64_field("max_hole_edges").unwrap_or(0.0) as usize;
            raw.insert_mesh(
                artifact,
                label,
                raw_bytes,
                length_unit,
                max_hole_edges,
                named_groups,
            );
        }
    }

    run_import_with_cx(&escalated.spec, &raw, ledger, GeometryImportLimits::DEFAULT)
}

fn run_import_with_cx(
    spec: &ProjectSpec,
    raw: &RawGeometryLibrary,
    ledger: &Ledger,
    limits: GeometryImportLimits,
) -> Result<(), SolveRefusal> {
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    let gate = CancelGate::new_clock_free();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed,
                kernel_id: 0x66_73_63_6c_69_69_6d_70,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        import_project_geometry(spec, raw, ledger, limits, &cx)
    })
    .map_err(|e| {
        SolveRefusal::plain(
            "cli-settle-reimport",
            format!("re-importing retained geometry for escalated project failed: {e}"),
            e.fix,
        )
    })?;
    Ok(())
}

/// Drive `--until-decided` on a cooling project (`solve` or `run`):
/// 1. Run the coarse (base) solve first and capture the coarse answer.
/// 2. Compute priced VOI candidates from THIS run's real stage wall times.
/// 3. If undecided, take the cheapest computer step that fits within the
///    effective time and memory budget (file budget by default; overridden by
///    `--within` and/or `--memory`). Stop on decided, budget limit, or when
///    only physical measurement steps remain.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_cooling_until_decided(
    ledger: &Ledger,
    base_decoded: &DecodedProject,
    cards: &crate::CardPackSet,
    opts: SettleOptions,
    template: &CommandTemplate,
    live_stderr: bool,
) -> Result<CoolingSettleRun, SolveRefusal> {
    let started_all = std::time::Instant::now();
    let file_wall_s = base_decoded
        .spec
        .budgets
        .as_ref()
        .map_or(60.0, |b| b.solve_time.value);
    let file_mem_bytes = base_decoded
        .spec
        .budgets
        .as_ref()
        .map_or(64 * MIB, |b| b.memory_bytes);
    let effective_wall_s = opts.within_s.unwrap_or(file_wall_s);
    let effective_mem_bytes = opts.memory_bytes.unwrap_or(file_mem_bytes);

    // Step 0: always run the unmodified file first so it deduplicates against
    // any prior `frankensim run` in the same ledger and produces the honest
    // coarse answer under the file's own budget. `--within` and `--memory`
    // govern whether escalation steps are permitted to start.
    let step0_project = base_decoded;

    let gate = CancelGate::new_clock_free();
    let step0_start = std::time::Instant::now();
    let mut clock0 = move || step0_start.elapsed().as_secs_f64();
    let mut progress0 = Vec::new();
    let outcome0 = crate::solve::run_solve(
        ledger,
        &gate,
        &mut clock0,
        step0_project,
        cards,
        &mut progress0,
    )?;
    let step0_actual_s = step0_start.elapsed().as_secs_f64();

    if !matches!(outcome0.status, crate::solve::SolveRunStatus::Completed) {
        let stop_reason = match outcome0.status {
            crate::solve::SolveRunStatus::BudgetExceeded { .. } => "budget-exceeded-coarse",
            crate::solve::SolveRunStatus::Cancelled => "cancelled",
            crate::solve::SolveRunStatus::Completed => unreachable!(),
        };
        return Ok(CoolingSettleRun {
            final_outcome: outcome0,
            final_progress: progress0,
            coarse: None,
            steps: vec![SettleStepLog {
                step: 0,
                candidate: "coarse-initial".to_string(),
                predicted_cost_s: None,
                actual_cost_s: step0_actual_s,
                verdict: stop_reason.to_string(),
                qoi_value: None,
                unit: "kelvin".to_string(),
                run_id: String::new(),
            }],
            advice: Some(format!(
                "Stopped during the coarse run because the allowed wall budget ({}) was exceeded before a coarse verdict was reached.",
                format_budget_duration(effective_wall_s)
            )),
            next_command: None,
            stop_reason,
        });
    }

    let base_run_id = outcome0.run.clone();
    let Some((mut plan, mut advice, mut next_cmd, coarse)) = inspect_completed_cooling_run(
        ledger,
        &base_run_id,
        Some(&step0_project.spec),
        Some(&outcome0.stages),
        Some(template),
    ) else {
        return Ok(CoolingSettleRun {
            final_outcome: outcome0,
            final_progress: progress0,
            coarse: None,
            steps: Vec::new(),
            advice: None,
            next_command: None,
            stop_reason: "no-requirement",
        });
    };

    let mut steps = vec![SettleStepLog {
        step: 0,
        candidate: "coarse-initial".to_string(),
        predicted_cost_s: None,
        actual_cost_s: if coarse.wall_s > 0.0 {
            coarse.wall_s
        } else {
            step0_actual_s
        },
        verdict: coarse.verdict.clone(),
        qoi_value: Some(coarse.qoi_value),
        unit: coarse.unit.clone(),
        run_id: base_run_id.clone(),
    }];

    let mut current_outcome = outcome0;
    let mut current_progress = progress0;
    let mut current_decoded = step0_project.clone();
    let mut tried_kinds: Vec<ComputerStepKind> = Vec::new();
    let mut announced_live_coarse = false;
    let mut stop_reason = "decided";

    for step_idx in 1..=MAX_SETTLE_STEPS {
        if plan.is_decided() {
            stop_reason = "decided";
            break;
        }
        let Some(next_step) = plan.cheapest_computer().cloned() else {
            stop_reason = match plan.primary_action() {
                Some(SettlementAction::Physical(_)) => "physical-measurement-required",
                _ => "no-computer-step",
            };
            break;
        };
        if tried_kinds.contains(&next_step.kind) {
            stop_reason = "no-further-computer-step";
            break;
        }

        let elapsed_s = started_all.elapsed().as_secs_f64();
        let remaining_wall_s = (effective_wall_s - elapsed_s).max(0.0);
        let needs_more_time = next_step.estimated_wall_s > remaining_wall_s;
        let needs_more_mem = next_step.required_memory_bytes > effective_mem_bytes;
        if needs_more_time || needs_more_mem {
            stop_reason = match (needs_more_time, needs_more_mem) {
                (true, true) => "budget-time-and-memory",
                (true, false) => "budget-time",
                (false, true) => "budget-memory",
                (false, false) => unreachable!(),
            };
            // Refresh advice with explicit needed `--within` and/or `--memory`
            // (covering coarse + next step so the command works on a fresh ledger too).
            let total_needed_within =
                recommended_within_secs(elapsed_s.max(coarse.wall_s) + next_step.estimated_wall_s);
            let within_flag = (needs_more_time || total_needed_within > file_wall_s)
                .then_some(total_needed_within);
            let mem_flag = (next_step.required_memory_bytes > file_mem_bytes)
                .then_some(next_step.required_memory_bytes);
            let cmd = template.render_until_decided(within_flag, mem_flag);
            let est_human = format_duration_human(next_step.estimated_wall_s);
            let budget_clause = if (effective_wall_s - file_wall_s).abs() < 1e-6
                && effective_mem_bytes == file_mem_bytes
            {
                format!(
                    "The file allows {} and {}.",
                    format_budget_duration(file_wall_s),
                    format_memory_human(file_mem_bytes),
                )
            } else {
                format!(
                    "The allowed budget is {} and {} (file allows {} and {}).",
                    format_budget_duration(effective_wall_s),
                    format_memory_human(effective_mem_bytes),
                    format_budget_duration(file_wall_s),
                    format_memory_human(file_mem_bytes),
                )
            };
            advice = Some(format!(
                "Cannot tell yet: {}. `{cmd}` should settle it in about {est_human}. {budget_clause}",
                next_step.gap_description,
            ));
            next_cmd = Some(cmd);
            break;
        }

        // Print the coarse answer immediately in real time before a longer step begins.
        if live_stderr && !announced_live_coarse {
            eprintln!("{}", coarse.format_line());
            announced_live_coarse = true;
        }

        tried_kinds.push(next_step.kind);
        let escalated = escalate_cooling_project(
            &current_decoded,
            Some(next_step.kind),
            remaining_wall_s,
            effective_mem_bytes.max(next_step.required_memory_bytes),
        )?;
        ensure_escalated_geometry_imported(ledger, &base_run_id, &escalated)?;

        let step_start = std::time::Instant::now();
        let mut step_clock = move || step_start.elapsed().as_secs_f64();
        let mut step_progress = Vec::new();
        let next_outcome = crate::solve::run_solve(
            ledger,
            &gate,
            &mut step_clock,
            &escalated,
            cards,
            &mut step_progress,
        )?;
        let actual_s = step_start.elapsed().as_secs_f64();

        if !matches!(next_outcome.status, crate::solve::SolveRunStatus::Completed) {
            steps.push(SettleStepLog {
                step: step_idx,
                candidate: next_step.kind.action_id().to_string(),
                predicted_cost_s: Some(next_step.estimated_wall_s),
                actual_cost_s: actual_s,
                verdict: "budget-exceeded".to_string(),
                qoi_value: None,
                unit: coarse.unit.clone(),
                run_id: next_outcome.run.clone(),
            });
            stop_reason = "budget-exceeded-mid-run";
            let needed_within = recommended_within_secs(elapsed_s + actual_s * 1.5);
            let mem_flag = (next_step.required_memory_bytes > file_mem_bytes)
                .then_some(next_step.required_memory_bytes);
            let cmd = template.render_until_decided(Some(needed_within), mem_flag);
            advice = Some(format!(
                "Stopped during `{}` after {:.1}s because the wall budget ({}) was exhausted; keeping the coarse answer ({:.6} {}). Re-run `{cmd}` to finish.",
                next_step.kind.action_id(),
                actual_s,
                format_budget_duration(effective_wall_s),
                coarse.qoi_value,
                coarse.unit,
            ));
            next_cmd = Some(cmd);
            break;
        }

        current_decoded = escalated;
        current_progress = step_progress;
        let run_hex = next_outcome.run.clone();
        current_outcome = next_outcome;

        if let Some((new_plan, new_advice, new_cmd, new_answer)) = inspect_completed_cooling_run(
            ledger,
            &run_hex,
            Some(&current_decoded.spec),
            Some(&current_outcome.stages),
            Some(template),
        ) {
            steps.push(SettleStepLog {
                step: step_idx,
                candidate: next_step.kind.action_id().to_string(),
                predicted_cost_s: Some(next_step.estimated_wall_s),
                actual_cost_s: if new_answer.wall_s > 0.0 {
                    new_answer.wall_s
                } else {
                    actual_s
                },
                verdict: new_answer.verdict.clone(),
                qoi_value: Some(new_answer.qoi_value),
                unit: new_answer.unit.clone(),
                run_id: run_hex,
            });
            plan = new_plan;
            advice = new_advice;
            next_cmd = new_cmd;
            if plan.is_decided() {
                stop_reason = "decided";
                break;
            }
        } else {
            steps.push(SettleStepLog {
                step: step_idx,
                candidate: next_step.kind.action_id().to_string(),
                predicted_cost_s: Some(next_step.estimated_wall_s),
                actual_cost_s: actual_s,
                verdict: "completed".to_string(),
                qoi_value: None,
                unit: coarse.unit.clone(),
                run_id: run_hex,
            });
            stop_reason = "completed";
            break;
        }
    }

    Ok(CoolingSettleRun {
        final_outcome: current_outcome,
        final_progress: current_progress,
        coarse: Some(coarse),
        steps,
        advice,
        next_command: next_cmd,
        stop_reason,
    })
}

/// Result of running an `(assembly ...)` with `--until-decided`.
#[derive(Debug)]
pub(crate) struct AssemblySettleRun {
    pub(crate) final_outcome: SolveOutcome,
    pub(crate) final_progress: Vec<String>,
    pub(crate) coarse: Option<CoarseAnswer>,
    pub(crate) steps: Vec<SettleStepLog>,
    pub(crate) advice: Option<String>,
    pub(crate) next_command: Option<String>,
    pub(crate) stop_reason: &'static str,
}

/// Rewrite an assembly s-expression in memory for one `--until-decided` step.
pub(crate) fn escalate_assembly_source(
    source: &str,
    step_kind: Option<ComputerStepKind>,
    wall_budget_s: f64,
    memory_bytes: u64,
) -> Result<Vec<u8>, String> {
    let mut ast = fs_ir::sexpr::parse(source).map_err(|e| format!("parse error: {e}"))?;
    let fs_ir::ast::NodeKind::List(ref mut items) = ast.kind else {
        return Err("assembly root is not a list".to_string());
    };
    let wall_val = wall_budget_s.max(0.01);
    let wall_qty = fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Qty {
        value: wall_val,
        dims: fs_qty::Dims([0, 0, 1, 0, 0, 0]),
        text: format!("{wall_val}s"),
    });
    let mem_mib = memory_bytes.div_ceil(MIB).max(1);
    let mem_count = fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Count {
        value: fs_ir::ast::CountValue::Exact(u128::from(mem_mib)),
        unit: fs_ir::ast::CountUnit::MiB,
    });
    let mut saw_precision = false;
    for clause in items.iter_mut().skip(2) {
        let head = clause.head().map(str::to_string);
        let fs_ir::ast::NodeKind::List(ref mut sub) = clause.kind else {
            continue;
        };
        match head.as_deref() {
            Some("budget") => {
                for entry in sub.iter_mut().skip(1) {
                    let ehead = entry.head().map(str::to_string);
                    if let fs_ir::ast::NodeKind::List(ref mut pair) = entry.kind
                        && pair.len() == 2
                    {
                        if ehead.as_deref() == Some("wall") {
                            pair[1] = wall_qty.clone();
                        } else if ehead.as_deref() == Some("mem") {
                            pair[1] = mem_count.clone();
                        }
                    }
                }
            }
            Some("capability") => {
                for idx in 1..sub.len().saturating_sub(1) {
                    if let fs_ir::ast::NodeKind::Keyword(k) = &sub[idx].kind {
                        if k == "wall" {
                            sub[idx + 1] = wall_qty.clone();
                        } else if k == "mem" {
                            sub[idx + 1] = mem_count.clone();
                        }
                    }
                }
            }
            Some("time-plan") if step_kind == Some(ComputerStepKind::HalveAssemblyDt) => {
                for idx in 1..sub.len().saturating_sub(1) {
                    if matches!(&sub[idx].kind, fs_ir::ast::NodeKind::Keyword(k) if k == "dt")
                        && let fs_ir::ast::NodeKind::Qty { value, dims, .. } = &sub[idx + 1].kind
                    {
                        let new_dt = (*value * 0.5).max(1e-9);
                        sub[idx + 1] = fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Qty {
                            value: new_dt,
                            dims: *dims,
                            text: format!("{new_dt}s"),
                        });
                    }
                }
            }
            Some("precision") if step_kind == Some(ComputerStepKind::PromoteAssemblyPrecision) => {
                saw_precision = true;
                if sub.len() >= 2 {
                    sub[1] = fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Symbol(
                        "f64".to_string(),
                    ));
                }
            }
            _ => {}
        }
    }
    if step_kind == Some(ComputerStepKind::PromoteAssemblyPrecision) && !saw_precision {
        items.push(fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::List(
            vec![
                fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Symbol("precision".to_string())),
                fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Symbol("f64".to_string())),
            ],
        )));
    }
    fs_ir::sexpr::print_checked(&ast)
        .map(String::into_bytes)
        .map_err(|e| format!("canonical print error: {e}"))
}

/// Drive `--until-decided` on an `(assembly ...)` input.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_assembly_until_decided(
    ledger: &Ledger,
    bytes: &[u8],
    packs: &crate::CardPackSet,
    analysis: AssemblyAnalysisMode,
    opts: SettleOptions,
    template: &CommandTemplate,
    live_stderr: bool,
) -> Result<AssemblySettleRun, SolveRefusal> {
    let started_all = std::time::Instant::now();
    let header = crate::assembly_run::cli::parse_assembly_header(bytes).map_err(|e| {
        SolveRefusal::plain(
            "cli-settle-assembly-header",
            format!("cannot parse assembly header: {e}"),
            "provide a valid canonical assembly file",
        )
    })?;
    let file_wall_s = header.wall_budget_s.unwrap_or(60.0);
    let file_mem_bytes = header.mem_budget_bytes.unwrap_or(64 * MIB);
    let effective_wall_s = opts.within_s.unwrap_or(file_wall_s);
    let effective_mem_bytes = opts.memory_bytes.unwrap_or(file_mem_bytes);

    // Step 0: always run the unmodified file first so it deduplicates against
    // any prior `frankensim run` and returns the coarse answer honestly before
    // enforcing `--within`/`--memory` on escalation steps.
    let step0_start = std::time::Instant::now();
    let mut clock0 = move || step0_start.elapsed().as_secs_f64();
    let (mut current_outcome, mut current_progress) = crate::assembly_run::run_assembly(
        ledger,
        bytes,
        packs,
        analysis,
        &mut clock0,
        crate::assembly_run::AssemblyCancelPlan::default(),
    )?;
    let step0_actual_s = step0_start.elapsed().as_secs_f64();

    if !matches!(current_outcome.status, crate::solve::SolveRunStatus::Completed) {
        let stop_reason = match current_outcome.status {
            crate::solve::SolveRunStatus::BudgetExceeded { .. } => "budget-exceeded-coarse",
            crate::solve::SolveRunStatus::Cancelled => "cancelled",
            crate::solve::SolveRunStatus::Completed => unreachable!(),
        };
        return Ok(AssemblySettleRun {
            final_outcome: current_outcome,
            final_progress: current_progress,
            coarse: None,
            steps: vec![SettleStepLog {
                step: 0,
                candidate: "coarse-initial".to_string(),
                predicted_cost_s: None,
                actual_cost_s: step0_actual_s,
                verdict: stop_reason.to_string(),
                qoi_value: None,
                unit: "SI".to_string(),
                run_id: String::new(),
            }],
            advice: Some(format!(
                "Stopped during the coarse assembly run because the allowed wall budget ({}) was exceeded.",
                format_budget_duration(effective_wall_s)
            )),
            next_command: None,
            stop_reason,
        });
    }

    let mut current_source = String::from_utf8(bytes.to_vec()).unwrap_or_default();
    let Some((mut plan, mut advice, mut next_cmd, coarse)) = inspect_completed_assembly_run(
        ledger,
        &current_outcome.run,
        Some(&current_source),
        analysis.as_str(),
        file_wall_s,
        file_mem_bytes,
        Some(&current_outcome.stages),
        Some(template),
    ) else {
        return Ok(AssemblySettleRun {
            final_outcome: current_outcome,
            final_progress: current_progress,
            coarse: None,
            steps: Vec::new(),
            advice: None,
            next_command: None,
            stop_reason: "no-requirement",
        });
    };

    let mut steps = vec![SettleStepLog {
        step: 0,
        candidate: "coarse-initial".to_string(),
        predicted_cost_s: None,
        actual_cost_s: if coarse.wall_s > 0.0 {
            coarse.wall_s
        } else {
            step0_actual_s
        },
        verdict: coarse.verdict.clone(),
        qoi_value: Some(coarse.qoi_value),
        unit: coarse.unit.clone(),
        run_id: current_outcome.run.clone(),
    }];

    let mut announced_live = false;
    let mut stop_reason = "decided";

    for step_idx in 1..=MAX_SETTLE_STEPS {
        if plan.is_decided() {
            stop_reason = "decided";
            break;
        }
        let Some(next_step) = plan.cheapest_computer().cloned() else {
            stop_reason = match plan.primary_action() {
                Some(SettlementAction::Physical(_)) => "physical-measurement-required",
                _ => "no-computer-step",
            };
            break;
        };
        let elapsed_s = started_all.elapsed().as_secs_f64();
        let remaining_wall_s = (effective_wall_s - elapsed_s).max(0.0);
        let needs_more_time = next_step.estimated_wall_s > remaining_wall_s;
        let needs_more_mem = next_step.required_memory_bytes > effective_mem_bytes;
        if needs_more_time || needs_more_mem {
            stop_reason = match (needs_more_time, needs_more_mem) {
                (true, true) => "budget-time-and-memory",
                (true, false) => "budget-time",
                (false, true) => "budget-memory",
                (false, false) => unreachable!(),
            };
            let needed_within =
                recommended_within_secs(elapsed_s.max(coarse.wall_s) + next_step.estimated_wall_s);
            let within_flag = (needs_more_time || needed_within > file_wall_s).then_some(needed_within);
            let mem_flag = (next_step.required_memory_bytes > file_mem_bytes)
                .then_some(next_step.required_memory_bytes);
            let cmd = template.render_until_decided(within_flag, mem_flag);
            advice = Some(format!(
                "Cannot tell yet: {}. `{cmd}` should settle it in about {}. The allowed budget is {} and {}.",
                next_step.gap_description,
                format_duration_human(next_step.estimated_wall_s),
                format_budget_duration(effective_wall_s),
                format_memory_human(effective_mem_bytes),
            ));
            next_cmd = Some(cmd);
            break;
        }
        if live_stderr && !announced_live {
            eprintln!("{}", coarse.format_line());
            announced_live = true;
        }
        let Ok(next_bytes) = escalate_assembly_source(
            &current_source,
            Some(next_step.kind),
            remaining_wall_s,
            effective_mem_bytes.max(next_step.required_memory_bytes),
        ) else {
            stop_reason = "no-computer-step";
            break;
        };
        let step_start = std::time::Instant::now();
        let mut step_clock = move || step_start.elapsed().as_secs_f64();
        let (next_outcome, next_progress) = crate::assembly_run::run_assembly(
            ledger,
            &next_bytes,
            packs,
            analysis,
            &mut step_clock,
            crate::assembly_run::AssemblyCancelPlan::default(),
        )?;
        let actual_s = step_start.elapsed().as_secs_f64();
        if !matches!(next_outcome.status, crate::solve::SolveRunStatus::Completed) {
            steps.push(SettleStepLog {
                step: step_idx,
                candidate: next_step.kind.action_id().to_string(),
                predicted_cost_s: Some(next_step.estimated_wall_s),
                actual_cost_s: actual_s,
                verdict: "budget-exceeded".to_string(),
                qoi_value: None,
                unit: coarse.unit.clone(),
                run_id: next_outcome.run.clone(),
            });
            stop_reason = "budget-exceeded-mid-run";
            break;
        }
        current_source = String::from_utf8(next_bytes).unwrap_or_default();
        current_outcome = next_outcome;
        current_progress = next_progress;
        if let Some((new_plan, new_advice, new_cmd, new_answer)) = inspect_completed_assembly_run(
            ledger,
            &current_outcome.run,
            Some(&current_source),
            analysis.as_str(),
            file_wall_s,
            file_mem_bytes,
            Some(&current_outcome.stages),
            Some(template),
        ) {
            steps.push(SettleStepLog {
                step: step_idx,
                candidate: next_step.kind.action_id().to_string(),
                predicted_cost_s: Some(next_step.estimated_wall_s),
                actual_cost_s: if new_answer.wall_s > 0.0 {
                    new_answer.wall_s
                } else {
                    actual_s
                },
                verdict: new_answer.verdict.clone(),
                qoi_value: Some(new_answer.qoi_value),
                unit: new_answer.unit.clone(),
                run_id: current_outcome.run.clone(),
            });
            plan = new_plan;
            advice = new_advice;
            next_cmd = new_cmd;
            if plan.is_decided() {
                stop_reason = "decided";
                break;
            }
        } else {
            stop_reason = "completed";
            break;
        }
    }

    Ok(AssemblySettleRun {
        final_outcome: current_outcome,
        final_progress: current_progress,
        coarse: Some(coarse),
        steps,
        advice,
        next_command: next_cmd,
        stop_reason,
    })
}

fn clip_reason(s: &str) -> &str {
    if s.len() <= fs_evidence::uncertainty::MAX_UNCERTAINTY_TEXT_BYTES {
        return s;
    }
    let mut end = fs_evidence::uncertainty::MAX_UNCERTAINTY_TEXT_BYTES;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn parse_named_groups(val: Option<&JsonValue>) -> Vec<NamedFaceGroup> {
    let mut groups = Vec::new();
    let Some(arr) = val.and_then(JsonValue::as_array) else {
        return groups;
    };
    for g in arr {
        let Some(name) = g.str_field("name") else {
            continue;
        };
        let faces = g
            .get("faces")
            .and_then(JsonValue::as_array)
            .map(|fs| {
                fs.iter()
                    .filter_map(|f| f.as_f64().map(|n| n as u32))
                    .collect()
            })
            .unwrap_or_default();
        groups.push(NamedFaceGroup {
            name: name.to_string(),
            faces,
        });
    }
    groups
}

fn parse_report_requirements_and_terms(
    root: &JsonValue,
) -> (Vec<RequirementReportItem>, Vec<BudgetTermItem>) {
    let mut requirements = Vec::new();
    for r in root
        .get("requirements")
        .and_then(JsonValue::as_array)
        .into_iter()
        .flatten()
    {
        let unmeasured_terms = r
            .get("unmeasured_terms")
            .and_then(JsonValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        requirements.push(RequirementReportItem {
            id: r.str_field("id").unwrap_or("").to_string(),
            qoi: r.str_field("qoi").unwrap_or("").to_string(),
            region: r.str_field("region").unwrap_or("").to_string(),
            effective_limit: r.f64_field("effective_limit").unwrap_or(f64::NAN),
            required_margin: r.f64_field("required_margin").unwrap_or(0.0),
            nominal_margin: r.f64_field("nominal_margin").unwrap_or(f64::NAN),
            unit: r.str_field("unit").unwrap_or("kelvin").to_string(),
            outcome: r.str_field("outcome").unwrap_or("indeterminate").to_string(),
            unmeasured_terms,
            decision_headroom: r.f64_field("decision_headroom"),
        });
    }
    let mut terms = Vec::new();
    for t in root
        .get("budget_terms")
        .and_then(JsonValue::as_array)
        .into_iter()
        .flatten()
    {
        terms.push(BudgetTermItem {
            qoi: t.str_field("qoi").unwrap_or("").to_string(),
            kind: t.str_field("kind").unwrap_or("").to_string(),
            state: t.str_field("state").unwrap_or("no-data").to_string(),
            value: t.f64_field("value"),
            reason: t.str_field("reason").unwrap_or("").to_string(),
            owner: t.str_field("owner").unwrap_or("").to_string(),
        });
    }
    (requirements, terms)
}

/// Re-import retained geometry from `base_hash`'s existing import op in `ledger`
/// onto `target` (used when CLI `--within`/`--memory` overrides alter `project_hash`).
pub(crate) fn reimport_for_overridden_project(
    ledger: &Ledger,
    base_hash: ContentHash,
    target: &DecodedProject,
) -> Result<(), SolveRefusal> {
    if base_hash == target.hash() {
        return Ok(());
    }
    if let Ok(base_import_op) = find_any_import_op_for_project(ledger, base_hash) {
        reimport_from_op_id(ledger, base_import_op, target)?;
    }
    Ok(())
}

fn find_any_import_op_for_project(
    ledger: &Ledger,
    project_hash: ContentHash,
) -> Result<i64, SolveRefusal> {
    let want_hex = project_hash.to_hex();
    let op_ids = ledger
        .visible_op_ids(fs_ledger::MAIN_BRANCH, None)
        .map_err(|e| SolveRefusal::plain("cli-settle-ledger", e.to_string(), "check ledger"))?;
    for op_id in op_ids.into_iter().rev() {
        let Ok(Some(row)) = ledger.op(op_id) else {
            continue;
        };
        if row.outcome.as_deref() != Some("ok")
            || !row.ir.contains("frankensim.cli.geometry-import.v1")
        {
            continue;
        }
        if let Ok(edges) = ledger.op_artifact_edges_bounded(op_id, 64) {
            for edge in edges.edges {
                if edge.role != fs_ledger::EdgeRole::Out {
                    continue;
                }
                if let Ok(Some(info)) = ledger.artifact_info(&edge.artifact)
                    && info.kind == "geometry-import-run-receipt"
                    && let Ok(Some(bytes)) = ledger.get_artifact(&edge.artifact)
                    && let Ok(text) = std::str::from_utf8(&bytes)
                    && text.contains(&want_hex)
                {
                    return Ok(op_id);
                }
            }
        }
    }
    Err(SolveRefusal::plain(
        "cli-settle-import-not-found",
        format!("no completed geometry import for project `{want_hex}` found in ledger"),
        "run `frankensim import` for the project first",
    ))
}

fn reimport_from_op_id(
    ledger: &Ledger,
    import_op: i64,
    target: &DecodedProject,
) -> Result<(), SolveRefusal> {
    let op_row = ledger
        .op(import_op)
        .map_err(|e| SolveRefusal::plain("cli-settle-import-op", e.to_string(), "check ledger"))?
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-op",
                format!("import op {import_op} not found"),
                "re-run `frankensim import`",
            )
        })?;
    let ir_val = JsonValue::parse(&op_row.ir).map_err(|e| {
        SolveRefusal::plain("cli-settle-import-ir", e.to_string(), "re-run import")
    })?;
    let ir_sources = ir_val
        .get("sources")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-ir",
                "import IR missing sources",
                "re-run import",
            )
        })?;
    let edges = ledger
        .op_artifact_edges_bounded(import_op, 1024)
        .map_err(|e| SolveRefusal::plain("cli-settle-edges", e.to_string(), "check ledger"))?;
    let mut summary_text = None;
    for edge in &edges.edges {
        if edge.role == fs_ledger::EdgeRole::Out
            && let Ok(Some(info)) = ledger.artifact_info(&edge.artifact)
            && info.kind == "geometry-import-run-receipt"
            && let Ok(Some(bytes)) = ledger.get_artifact(&edge.artifact)
            && let Ok(t) = String::from_utf8(bytes)
        {
            summary_text = Some(t);
            break;
        }
    }
    let summary_val = summary_text
        .as_deref()
        .and_then(|s| JsonValue::parse(s).ok())
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-summary",
                "import summary artifact missing",
                "re-run import",
            )
        })?;
    let summary_rows = summary_val
        .get("artifacts")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-import-summary",
                "import summary missing artifacts array",
                "re-run import",
            )
        })?;
    let geometry = target.spec.geometry.as_deref().unwrap_or(&[]);
    if geometry.len() != summary_rows.len() || geometry.len() != ir_sources.len() {
        return Err(SolveRefusal::plain(
            "cli-settle-import-count",
            "geometry count mismatch on re-import",
            "re-run import",
        ));
    }
    let mut raw = RawGeometryLibrary::new();
    for ((artifact, arow), srow) in geometry.iter().zip(summary_rows).zip(ir_sources) {
        let raw_hex = arow.str_field("raw_source").ok_or_else(|| {
            SolveRefusal::plain("cli-settle-raw", "missing raw_source", "re-run import")
        })?;
        let raw_bytes = ContentHash::from_hex(raw_hex)
            .and_then(|h| ledger.get_artifact(&h).ok().flatten())
            .ok_or_else(|| {
                SolveRefusal::plain("cli-settle-raw", "missing raw bytes", "re-run import")
            })?;
        let policy = srow.get("policy").ok_or_else(|| {
            SolveRefusal::plain("cli-settle-policy", "missing policy", "re-run import")
        })?;
        let kind = policy.str_field("kind").unwrap_or("mesh");
        let length_unit = policy.str_field("length_unit").unwrap_or("m");
        let named_groups = parse_named_groups(policy.get("named_groups"));
        let label = format!("ledger:import-op-{import_op}:{}", artifact.role);
        if kind == "faceted-step" {
            let root_id = policy.f64_field("root_id").unwrap_or(1.0) as u64;
            let target_h = policy
                .str_field("target_h_bits")
                .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                .map(f64::from_bits)
                .unwrap_or(1e-3);
            raw.insert_faceted_step(
                artifact,
                label,
                raw_bytes,
                root_id,
                length_unit,
                target_h,
                named_groups,
            );
        } else {
            let max_hole_edges = policy.f64_field("max_hole_edges").unwrap_or(0.0) as usize;
            raw.insert_mesh(
                artifact,
                label,
                raw_bytes,
                length_unit,
                max_hole_edges,
                named_groups,
            );
        }
    }
    run_import_with_cx(&target.spec, &raw, ledger, GeometryImportLimits::DEFAULT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_and_memory_parsers_handle_common_units_and_reject_invalid() {
        assert_eq!(parse_duration_secs("60s").unwrap(), 60.0);
        assert_eq!(parse_duration_secs("10m").unwrap(), 600.0);
        assert_eq!(parse_duration_secs("1.5h").unwrap(), 5400.0);
        assert_eq!(parse_duration_secs("500ms").unwrap(), 0.5);
        assert_eq!(parse_duration_secs("45").unwrap(), 45.0);
        assert!(parse_duration_secs("0s").is_err());
        assert!(parse_duration_secs("-5m").is_err());
        assert!(parse_duration_secs("abc").is_err());

        assert_eq!(parse_memory_bytes("64MiB").unwrap(), 64 * MIB);
        assert_eq!(parse_memory_bytes("256MiB").unwrap(), 256 * MIB);
        assert_eq!(parse_memory_bytes("1GiB").unwrap(), GIB);
        assert_eq!(parse_memory_bytes("67108864").unwrap(), 67_108_864);
        assert!(parse_memory_bytes("0MiB").is_err());
        assert!(parse_memory_bytes("bogus").is_err());
    }

    #[test]
    fn cooling_ladder_estimator_is_within_factor_of_two_on_four_measured_examples() {
        // Empirical measurements on this repo's debug binary (both subprocess
        // and pure in-process ledger stage timings across 4 distinct examples):
        // (name, base_tets, auto_other_s, auto_cond_s, actual_ladder_total_s)
        let examples = [
            ("cooling-reference-subproc", 1usize, 0.670, 0.0178, 0.678),
            ("cooling-reference-inproc", 1, 0.080, 0.0425, 0.228),
            ("contact-pair-subproc", 44, 0.683, 0.0720, 1.373),
            ("contact-pair-inproc", 44, 0.0746, 0.0735, 1.337),
            ("heatsink-natural", 713, 0.676, 6.244, 177.362),
            ("heatsink-fan-light", 713, 1.159, 5.032, 190.873),
            ("heatsink-fan-loaded", 713, 0.070, 11.772, 174.031),
        ];
        for (name, base_tets, other, cond, actual) in examples {
            let timing = StageTimingSummary {
                total_wall_s: other + cond,
                solve_wall_s: cond,
                other_wall_s: other,
            };
            let predicted = estimate_cooling_ladder_wall_s(&timing, base_tets);
            let ratio = predicted / actual;
            assert!(
                (0.5..=2.0).contains(&ratio),
                "{name}: predicted {predicted:.3}s vs actual {actual:.3}s (ratio {ratio:.3} outside [0.5, 2.0])"
            );
        }
        assert_eq!(estimate_cooling_ladder_memory_bytes(713), 256 * MIB);
        assert_eq!(estimate_cooling_ladder_memory_bytes(44), 16 * MIB);
    }

    #[test]
    fn missing_term_bounded_below_headroom_is_decided_and_not_recommended() {
        let h = hash_bytes(b"plausibility-unit-test");
        let prov = |r: &str| UncertaintyArtifactRef::new(r, h).unwrap();
        let terms = vec![
            EngineeringUncertaintyTerm::try_new(
                Uk::Roundoff,
                TermValue::interval(0.0, 1e-6).unwrap(),
                prov("roundoff"),
            )
            .unwrap(),
            EngineeringUncertaintyTerm::try_new(
                Uk::SolverAlgebraic,
                TermValue::interval(0.0, 1e-5).unwrap(),
                prov("solver"),
            )
            .unwrap(),
            EngineeringUncertaintyTerm::try_new(
                Uk::Discretization,
                TermValue::unknown("coarse single rung only").unwrap(),
                prov("discretization"),
            )
            .unwrap(),
            EngineeringUncertaintyTerm::try_new(
                Uk::Geometry,
                TermValue::interval(0.0, 0.05).unwrap(),
                prov("geometry"),
            )
            .unwrap(),
            EngineeringUncertaintyTerm::try_new(
                Uk::Parameters,
                TermValue::interval(0.0, 0.1).unwrap(),
                prov("parameters"),
            )
            .unwrap(),
            EngineeringUncertaintyTerm::try_new(
                Uk::BoundaryConditions,
                TermValue::interval(0.0, 5.0).unwrap(),
                prov("bc"),
            )
            .unwrap(),
            EngineeringUncertaintyTerm::try_new(
                Uk::ModelForm,
                TermValue::interval(0.0, 1.0).unwrap(),
                prov("model-form"),
            )
            .unwrap(),
            EngineeringUncertaintyTerm::try_new(
                Uk::Measurement,
                TermValue::negligible("no sensor data").unwrap(),
                prov("measurement"),
            )
            .unwrap(),
        ];
        let budget =
            EngineeringUncertaintyBudget::try_new("temperature-max", "kelvin", terms).unwrap();
        let req = ScalarRequirement::try_new(
            "t-max",
            "temperature-max",
            "kelvin",
            RequirementRelation::AtMost,
            348.15,
            prov("req"),
        )
        .unwrap();
        let nominal = 302.0; // headroom = 348.15 - 302.0 - 6.150011 = ~40 K
        let pb = UnknownPlausibilityBound::try_new(Uk::Discretization, 2.0, prov("bound")).unwrap();
        let verdict = budget.assess_requirement(nominal, &req, &[pb.clone()]).unwrap();
        let ctx = RunCostContext::Cooling {
            base_tets: 713,
            fidelity: "auto".to_string(),
            tolerance_rel: 1e-6,
            file_wall_budget_s: 60.0,
            file_memory_bytes: 64 * MIB,
            is_transient: false,
            roundoff_supported: true,
        };
        let plan = plan_from_verdict(
            &budget,
            &verdict,
            nominal,
            353.15 - nominal,
            "temperature-max",
            "kelvin",
            &[pb],
            &ctx,
            None,
        );
        assert!(plan.is_decided(), "expected decided verdict, got {plan:?}");
        assert_eq!(plan.verdict_outcome, "satisfied");
        assert!(
            plan.actions.is_empty(),
            "non-flipping missing term must NOT be recommended: {:?}",
            plan.actions
        );
        assert_eq!(plan.non_flipping.len(), 1);
        assert!(plan.non_flipping[0].note.contains("cannot change"));
        let (advice, cmd) = format_settlement_advice(&plan, &ctx, None);
        assert!(cmd.is_none());
        assert!(
            advice
                .as_deref()
                .is_some_and(|s| s.contains("discretization") && s.contains("cannot change"))
        );
    }

    #[test]
    fn physical_unknown_remains_unpriced_and_names_quantity_accuracy_and_test() {
        let req = RequirementReportItem {
            id: "slab_heat_limit".into(),
            qoi: "slab_heat_rate.final".into(),
            region: "slab_heat_rate".into(),
            effective_limit: 3.35,
            required_margin: 0.0,
            nominal_margin: 0.2279,
            unit: "W".into(),
            outcome: "indeterminate".into(),
            unmeasured_terms: vec!["model-form".into()],
            decision_headroom: Some(0.0868),
        };
        let mk = |k: &str, st: &str, v: Option<f64>, r: &str| BudgetTermItem {
            qoi: "slab_heat_rate.final".into(),
            kind: k.into(),
            state: st.into(),
            value: v,
            reason: r.into(),
            owner: k.into(),
        };
        let terms = vec![
            mk("roundoff", "measured", Some(1e-12), "ok"),
            mk("solver-algebraic", "measured", Some(0.0), "ok"),
            mk("discretization", "negligible", Some(0.0), "exact 1D"),
            mk("geometry", "measured", Some(0.073), "declared"),
            mk("parameters", "measured", Some(0.047), "card"),
            mk("boundary-conditions", "measured", Some(0.016), "declared"),
            mk("model-form", "no-data", None, "SRM 1453 covers 20K only"),
            mk("measurement", "measured", Some(0.005), "declared"),
        ];
        let ctx = RunCostContext::Assembly {
            analysis: "stationary".into(),
            dt_s: None,
            precision: "f64".into(),
            file_wall_budget_s: 60.0,
            file_memory_bytes: 64 * MIB,
            has_higher_fidelity_rung: false,
        };
        let plan = analyze_requirement_settlement(
            &req,
            &terms,
            Some(3.1221),
            RequirementRelation::AtMost,
            &[],
            &ctx,
            None,
        )
        .expect("settlement plan");
        assert!(!plan.is_decided());
        assert!(plan.cheapest_computer().is_none());
        let (advice, cmd) = format_settlement_advice(&plan, &ctx, None);
        assert!(cmd.is_none());
        let msg = advice.expect("physical advice");
        assert!(msg.contains("unpriced"), "got: {msg}");
        assert!(msg.contains("slab_heat_rate.final"), "got: {msg}");
        assert!(msg.contains("0.086"), "got: {msg}");
        assert!(msg.contains("W"), "got: {msg}");
        assert!(msg.contains("validation experiment"), "got: {msg}");
    }
}
