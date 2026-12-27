//! Value-of-information (VOI) settlement planning, cost estimation from
//! measured stage timings, human-readable advice with exact commands, and the
//! `--until-decided [--within <time>] [--memory <size>]` escalation driver
//! (bead `frankensim-rc-1109-root-3gc12.29.64`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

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
use fs_report::{BudgetTermItem, DecisionOutcome, NextActionItem, RequirementReportItem};
use fs_voi::{
    ActionValue, RecommendedEvidence, UnknownResolutionCandidate, UnknownResolutionRecommendation,
    recommend_unknown_resolutions,
};

use crate::assembly_run::AssemblyAnalysisMode;
use crate::cards::CardPackKind;
use crate::import::{GeometryImportLimits, RawGeometryLibrary, import_project_geometry};
use crate::json_read::JsonValue;
use crate::recompute_fork::{RecomputeOptions, StageRecomputeRecord};
use crate::solve::{SolveOutcome, SolveRefusal, SolveRunStatus, StageSummary};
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

fn budget_refusal(detail: impl Into<String>) -> SolveRefusal {
    SolveRefusal::plain(
        "cli-solve-budget",
        detail,
        "use a representable positive --within and a whole-byte --memory allowance",
    )
}

pub(crate) fn deadline(start: Instant, seconds: f64) -> Result<Instant, SolveRefusal> {
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|d| !d.is_zero())
        .and_then(|d| start.checked_add(d))
        .ok_or_else(|| budget_refusal(format!("cannot represent a deadline of {seconds} seconds")))
}

pub(crate) fn remaining_seconds(end: Instant) -> Result<f64, SolveRefusal> {
    let left = end.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(budget_refusal(
            "the wall allowance expired before the next stage",
        ));
    }
    Ok(left.as_secs_f64())
}

/// A watchdog can interrupt a stage after an earlier stage published a
/// durable checkpoint. Keep the run, stage and retained refusal identifiers.
pub(crate) fn expired_attempt(err: SolveRefusal) -> SolveRefusal {
    if !matches!(err.code, "cli-solve-cancelled" | "cli-settle-reimport") {
        return err;
    }
    SolveRefusal {
        code: "cli-solve-budget",
        what: format!("wall allowance expired during the attempt. {}", err.what),
        fix: "increase --within or reduce the model".into(),
        ..err
    }
}

/// Stage times, cache decisions and the full attempt duration in seconds.
type LiveTimings<'a> = (&'a [StageSummary], &'a [StageRecomputeRecord], f64);

/// Measured stage wall times from the current run (seconds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StageTimingSummary {
    pub(crate) total_wall_s: f64,
    pub(crate) solve_wall_s: f64,
    pub(crate) other_wall_s: f64,
}

impl StageTimingSummary {
    fn for_refinement(
        mut self,
        primary: &str,
        records: &[StageRecomputeRecord],
        attempt_s: f64,
    ) -> Self {
        // Stage clocks exclude admission and publishing to the ledger. Count
        // that time once, before replacing a cache read by the cost of a solve.
        // Only the primary solve scales with the refinement.
        if attempt_s.is_finite() && attempt_s > self.total_wall_s {
            self.other_wall_s += attempt_s - self.total_wall_s;
            self.total_wall_s = attempt_s;
        }
        if let Some(record) = records.iter().find(|r| r.stage == primary && r.is_reused())
            && record.seconds_saved.is_finite()
            && record.seconds_saved > 0.0
        {
            self.solve_wall_s = record.seconds_saved;
            self.total_wall_s = self.other_wall_s + self.solve_wall_s;
        }
        self
    }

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
#[derive(Debug, Clone)]
pub(crate) struct CommandTemplate {
    pub(crate) verb: &'static str,
    pub(crate) input_path: String,
    pub(crate) ledger_path: String,
    pub(crate) cards: Vec<(CardPackKind, String)>,
    pub(crate) analysis: Option<AssemblyAnalysisMode>,
    limits: SettleOptions,
    reuse: RecomputeOptions,
}

impl CommandTemplate {
    #[must_use]
    pub(crate) fn from_cli(
        verb: &'static str,
        input: &Path,
        ledger: &Path,
        cards: &[(CardPackKind, PathBuf)],
        analysis: Option<AssemblyAnalysisMode>,
        limits: SettleOptions,
        reuse: &RecomputeOptions,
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
            limits,
            reuse: reuse.clone(),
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
            self.verb,
            crate::for_shell(&self.input_path),
            crate::for_shell(&self.ledger_path),
        );
        if let Some(analysis) = self.analysis {
            let _ = write!(out, " --analysis {}", analysis.as_str());
        }
        for (kind, path) in &self.cards {
            let flag = match kind {
                CardPackKind::Material => "--materials",
                CardPackKind::Interface => "--interfaces",
            };
            let _ = write!(out, " {flag} {}", crate::for_shell(path));
        }
        out.push_str(" --until-decided");
        for stage in &self.reuse.force_reuse_stages {
            let _ = write!(out, " --force-reuse {}", crate::for_shell(stage));
        }
        if self.reuse.force_slack_reuse {
            out.push_str(" --force-slack-reuse");
        }
        if let Some(secs) = within_s.or(self.limits.within_s) {
            let secs = secs.max(self.limits.within_s.unwrap_or_default());
            let _ = write!(out, " --within {}", format_duration_flag(secs));
        }
        if let Some(bytes) = memory_bytes.or(self.limits.memory_bytes) {
            let bytes = bytes.max(self.limits.memory_bytes.unwrap_or_default());
            let _ = write!(out, " --memory {}", format_memory_flag(bytes));
        }
        out
    }

    /// Price a retry against the effective grant. A lowered CLI limit can
    /// bind even when the original file could afford the next step.
    fn retry_for_shortfall(
        &self,
        step: &ComputerStep,
        elapsed_s: f64,
        allowed_s: f64,
        allowed_bytes: u64,
    ) -> Option<(&'static str, String)> {
        let need_time = step.estimated_wall_s > (allowed_s - elapsed_s).max(0.0);
        let need_memory = step.required_memory_bytes > allowed_bytes;
        let reason = match (need_time, need_memory) {
            (true, true) => "budget-time-and-memory",
            (true, false) => "budget-time",
            (false, true) => "budget-memory",
            (false, false) => return None,
        };
        let next = recommended_within_secs(elapsed_s + step.estimated_wall_s);
        let cmd = self.render_until_decided(
            need_time.then_some(next),
            need_memory.then_some(step.required_memory_bytes),
        );
        Some((reason, cmd))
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
    fn stop_reason(&self, steps_taken: usize) -> Option<&'static str> {
        if self.is_decided() {
            Some("decided")
        } else if self.verdict_outcome == "run-incomplete" {
            Some("run-incomplete")
        } else if self.verdict_outcome == "not-assessed" {
            Some("no-requirement")
        } else if self.cheapest_computer().is_none() {
            Some(match self.primary_action() {
                Some(SettlementAction::Physical(_)) => "physical-measurement-required",
                _ => "no-computer-step",
            })
        } else if steps_taken >= MAX_SETTLE_STEPS {
            Some("step-limit")
        } else {
            None
        }
    }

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
    deadline(Instant::now(), secs).map_err(|e| e.what)?;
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
    // Use the same exact decimal count conversion as .fsim admission. A
    // fractional byte or a rounded-up float must never expand a user's cap.
    let invalid = || format!("memory size `{raw}` must represent a positive whole number of bytes");
    let (digits, exponent) = match num_str.split_once(['e', 'E']) {
        Some((mantissa, e)) => (mantissa, e.parse::<i32>().map_err(|_| invalid())?),
        None => (num_str, 0),
    };
    if !digits
        .bytes()
        .all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'+'))
    {
        return Err(invalid());
    }
    let (suffix, shift) = match mult {
        GIB => ("GiB", 0),
        MIB => ("MiB", 0),
        KIB => ("KiB", 0),
        _ => ("B", mult.ilog10() as i32),
    };
    let exponent = exponent.checked_add(shift).ok_or_else(invalid)?;
    let ast = fs_ir::sexpr::parse(&format!("(mem {digits}e{exponent}{suffix})"))
        .map_err(|_| invalid())?;
    let Some(fs_ir::ast::NodeKind::Count { value, unit }) = ast
        .items()
        .and_then(|items| items.get(1))
        .map(|node| &node.kind)
    else {
        return Err(invalid());
    };
    value
        .integral_bytes(*unit)
        .filter(|&n| n > 0)
        .ok_or_else(invalid)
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
    if secs < 1.0 {
        return format!("{secs} s");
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
    if secs.fract() != 0.0 {
        return format!("{secs}s");
    }
    let s = secs as u64;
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
/// run's measured stage wall times, including the observed non-conduction work.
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

pub(crate) fn cooling_stage(
    ledger: &Ledger,
    stages: &[(&str, i64, String)],
    name: &str,
) -> Option<String> {
    let (_, _, hex) = stages.iter().find(|(stage, _, _)| *stage == name)?;
    let hash = ContentHash::from_hex(hex)?;
    let bytes = ledger
        .get_artifact_bounded(&hash, crate::solve::MAX_RECEIPT_READ_BYTES)
        .ok()??;
    (hash_bytes(&bytes) == hash).then(|| String::from_utf8(bytes).ok())?
}

/// Inspect a completed cooling solve in `ledger` and produce its VOI
/// `SettlementPlan` and advice sentence using THIS run's retained stage timings.
pub(crate) fn inspect_completed_cooling_run(
    ledger: &Ledger,
    run_id: &str,
    spec: Option<&ProjectSpec>,
    live: Option<LiveTimings<'_>>,
    template: Option<&CommandTemplate>,
) -> Option<(SettlementPlan, Option<String>, Option<String>, CoarseAnswer)> {
    let exp = crate::assembly_run::cli::load_solve_explanation(ledger, run_id, None).ok()?;
    inspect_cooling_budget(ledger, &exp, spec, live, template)
}

pub(crate) fn inspect_cooling_budget(
    ledger: &Ledger,
    exp: &crate::assembly_run::cli::SolveRunExplanation,
    spec: Option<&ProjectSpec>,
    live: Option<LiveTimings<'_>>,
    template: Option<&CommandTemplate>,
) -> Option<(SettlementPlan, Option<String>, Option<String>, CoarseAnswer)> {
    let report_val = JsonValue::parse(&exp.report_json_str).ok()?;
    let conduction_json = cooling_stage(ledger, &exp.stages, "conduction")?;
    let context = cooling_context_from_receipts(Some(&conduction_json), spec, Some(&report_val));
    let (stages, records, attempt_s) = live.unwrap_or_default();
    let timing = StageTimingSummary::from_solve_stages(stages, "conduction")
        .or_else(|| StageTimingSummary::from_ledger_stage_ops(ledger, &exp.stages, "conduction"))
        .map(|t| t.for_refinement("conduction", records, attempt_s));
    settle_requirements(
        &exp.run,
        &exp.requirements,
        &exp.terms,
        &context,
        timing,
        template,
        |req| {
            let value = exp
                .qoi
                .get("qoi")
                .and_then(JsonValue::as_array)
                .and_then(|rows| {
                    rows.iter().find(|q| {
                        q.str_field("name") == Some(req.qoi.as_str())
                            && q.str_field("region") == Some(req.region.as_str())
                    })
                })
                .and_then(|q| q.f64_field("value"));
            // ThermalLimit admission currently supports only at-most.
            (value, RequirementRelation::AtMost)
        },
    )
}

/// Inspect a completed assembly run in `ledger` and produce its VOI
/// `SettlementPlan` and advice sentence using THIS run's retained stage timings.
pub(crate) fn inspect_completed_assembly_run(
    ledger: &Ledger,
    run_id: &str,
    live: Option<LiveTimings<'_>>,
    template: Option<&CommandTemplate>,
) -> Result<Option<(SettlementPlan, Option<String>, Option<String>, CoarseAnswer)>, SolveRefusal> {
    let unreadable = || {
        SolveRefusal::plain(
            "cli-settle-receipt",
            format!("cannot read the completed assembly decision for run {run_id}"),
            "verify the retained run and its QoI receipt with explain",
        )
    };
    let parsed_run = crate::solve::SolveRunId::parse_hex(run_id).ok_or_else(unreadable)?;
    let exp = crate::assembly_run::explain_assembly_run(ledger, parsed_run)?;
    if !exp.stages.iter().any(|(name, _, _)| name == "report") {
        return Err(unreadable());
    }
    // Only a completed run without a budget has no applicable requirement.
    // A failed read or a malformed budget cannot support that conclusion.
    let Some(json) = exp.qoi_budget_json.as_deref() else {
        return Ok(None);
    };
    let qb = crate::assembly_run::budget::EvaluatedQoiBudget::from_json(json)?;
    inspect_assembly_budget(ledger, &exp, &qb, live, template)
        .map(Some)
        .ok_or_else(unreadable)
}

pub(crate) fn inspect_assembly_budget(
    ledger: &Ledger,
    exp: &crate::assembly_run::AssemblyExplanation,
    qb: &crate::assembly_run::budget::EvaluatedQoiBudget,
    live: Option<LiveTimings<'_>>,
    template: Option<&CommandTemplate>,
) -> Option<(SettlementPlan, Option<String>, Option<String>, CoarseAnswer)> {
    let qb_val = JsonValue::parse(exp.qoi_budget_json.as_deref()?).ok()?;
    let stage_refs: Vec<(&str, i64, String)> = exp
        .stages
        .iter()
        .map(|(n, op, h)| (n.as_str(), *op, h.clone()))
        .collect();
    let (stages, records, attempt_s) = live.unwrap_or_default();
    let timing = StageTimingSummary::from_solve_stages(stages, "run")
        .or_else(|| StageTimingSummary::from_ledger_stage_ops(ledger, &stage_refs, "run"))
        .map(|t| t.for_refinement("run", records, attempt_s));
    settle_requirements(
        &exp.run,
        &qb.requirements,
        &qb.terms,
        &exp.cost_context,
        timing,
        template,
        |req| {
            let row = qb_val
                .get("requirements")
                .and_then(JsonValue::as_array)
                .and_then(|rows| rows.iter().find(|r| r.str_field("id") == Some(&req.id)));
            let relation = match row.and_then(|r| r.str_field("relation")) {
                Some("at-least") => RequirementRelation::AtLeast,
                _ => RequirementRelation::AtMost,
            };
            (row.and_then(|r| r.f64_field("nominal")), relation)
        },
    )
}

/// The retained, unrounded decisions have authority. Reconstructing a budget
/// from display rows is useful for ranking actions only. Compare times across
/// probes, never signed margins in unrelated units.
pub(crate) fn settle_requirements(
    run_id: &str,
    requirements: &[RequirementReportItem],
    terms: &[BudgetTermItem],
    context: &RunCostContext,
    timing: Option<StageTimingSummary>,
    template: Option<&CommandTemplate>,
    observation: impl Fn(&RequirementReportItem) -> (Option<f64>, RequirementRelation),
) -> Option<(SettlementPlan, Option<String>, Option<String>, CoarseAnswer)> {
    let outcome = |r: &RequirementReportItem| {
        DecisionOutcome::parse_engine_str(&r.outcome).unwrap_or(DecisionOutcome::RunIncomplete)
    };
    let decision = DecisionOutcome::compose(requirements.iter().map(outcome));
    let (req, plan) = requirements
        .iter()
        .filter(|r| outcome(r) == decision)
        .map(|r| {
            let (value, relation) = observation(r);
            let proposed = if decision == DecisionOutcome::Indeterminate && value.is_some() {
                analyze_requirement_settlement(
                    r,
                    terms,
                    value,
                    relation,
                    &[],
                    context,
                    timing.as_ref(),
                )
            } else {
                None
            };
            let plan = SettlementPlan {
                verdict_outcome: decision.as_engine_str().to_string(),
                qoi_name: r.qoi.clone(),
                unit: r.unit.clone(),
                nominal_value: value,
                nominal_margin: r.nominal_margin,
                actions: proposed.map(|p| p.actions).unwrap_or_default(),
                non_flipping: Vec::new(),
            };
            (r, plan)
        })
        .min_by(|(a, pa), (b, pb)| {
            let cost = |p: &SettlementPlan| {
                p.cheapest_computer()
                    .map_or(f64::INFINITY, |s| s.estimated_wall_s)
            };
            cost(pa)
                .total_cmp(&cost(pb))
                .then_with(|| pa.actions.is_empty().cmp(&pb.actions.is_empty()))
                .then_with(|| a.id.cmp(&b.id))
        })?;
    let (advice, next_cmd) = match decision {
        DecisionOutcome::RunIncomplete | DecisionOutcome::NotAssessed => (None, None),
        _ if plan.nominal_value.is_none() && !plan.is_decided() => (
            Some(format!(
                "No nominal observation was retained for `{}`.",
                req.id
            )),
            None,
        ),
        _ => format_settlement_advice(&plan, context, template),
    };
    let mut outcomes: Vec<_> = requirements
        .iter()
        .map(|r| (r.id.clone(), outcome(r)))
        .collect();
    outcomes.sort_by(|a, b| a.0.cmp(&b.0));
    let coarse = CoarseAnswer {
        run_id: run_id.to_string(),
        requirement_id: req.id.clone(),
        outcomes,
        qoi_name: req.qoi.clone(),
        qoi_value: plan.nominal_value,
        unit: req.unit.clone(),
        nominal_margin: req.nominal_margin,
        verdict: decision.as_engine_str().to_string(),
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
    pub(crate) requirement_id: String,
    pub(crate) outcomes: Vec<(String, DecisionOutcome)>,
    pub(crate) qoi_name: String,
    pub(crate) qoi_value: Option<f64>,
    pub(crate) unit: String,
    pub(crate) nominal_margin: f64,
    pub(crate) verdict: String,
    pub(crate) unmeasured_terms: Vec<String>,
    pub(crate) wall_s: f64,
}

impl CoarseAnswer {
    fn display_value(&self) -> String {
        self.qoi_value
            .map_or_else(|| "NO-DATA".into(), |v| format!("{v:.6} {}", self.unit))
    }

    #[must_use]
    pub(crate) fn format_line(&self) -> String {
        let gaps = if self.unmeasured_terms.is_empty() {
            String::new()
        } else {
            format!(" unmeasured=[{}]", self.unmeasured_terms.join(","))
        };
        format!(
            "COARSE answer: qoi={} value={} nominal_margin={:.6} {} verdict={}{gaps} wall_s={:.3} requirement={}",
            self.qoi_name,
            self.display_value(),
            self.nominal_margin,
            self.unit,
            self.verdict,
            self.wall_s,
            self.requirement_id,
        )
    }

    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let mut out = String::from("{");
        let _ = write!(
            out,
            "\"run\":{},\"qoi\":{},\"value\":{},\"unit\":{},\"nominal_margin\":{},\"verdict\":{},\"wall_s\":{:.6},\"requirement_id\":{},\"unmeasured_terms\":[",
            crate::import::json_string(&self.run_id),
            crate::import::json_string(&self.qoi_name),
            self.qoi_value
                .map_or_else(|| "null".to_owned(), |v| v.to_string()),
            crate::import::json_string(&self.unit),
            if self.nominal_margin.is_finite() {
                self.nominal_margin.to_string()
            } else {
                "null".into()
            },
            crate::import::json_string(&self.verdict),
            self.wall_s,
            crate::import::json_string(&self.requirement_id),
        );
        for (i, u) in self.unmeasured_terms.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&crate::import::json_string(u));
        }
        out.push_str("],\"requirement_outcomes\":[");
        for (i, (id, outcome)) in self.outcomes.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{},\"outcome\":\"{}\"}}",
                crate::import::json_string(id),
                outcome.as_engine_str()
            );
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
    /// The observation belongs to the resulting witness. A retry may have
    /// been selected to settle a different requirement.
    pub(crate) requirement_id: Option<String>,
    pub(crate) action_requirement_id: Option<String>,
    pub(crate) candidate: String,
    pub(crate) predicted_cost_s: Option<f64>,
    pub(crate) actual_cost_s: f64,
    pub(crate) verdict: String,
    pub(crate) qoi_value: Option<f64>,
    pub(crate) unit: String,
    pub(crate) run_id: String,
}

impl SettleStepLog {
    fn interruption(status: &SolveRunStatus) -> Option<(&'static str, String)> {
        match *status {
            SolveRunStatus::Completed => None,
            SolveRunStatus::Cancelled => Some(("cancelled", "The run was cancelled.".into())),
            SolveRunStatus::BudgetExceeded {
                resource,
                used,
                granted,
            } => Some((
                "budget-exceeded",
                format!(
                    "The run stopped at the {resource} limit (used {used}, granted {granted})."
                ),
            )),
        }
    }

    fn interrupted_coarse(
        outcome: &SolveOutcome,
        actual_cost_s: f64,
    ) -> Option<(Self, &'static str, String)> {
        let (verdict, advice) = Self::interruption(&outcome.status)?;
        let reason = match outcome.status {
            SolveRunStatus::BudgetExceeded { .. } => "budget-exceeded-coarse",
            _ => verdict,
        };
        let log = Self {
            step: 0,
            requirement_id: None,
            action_requirement_id: None,
            candidate: "coarse-initial".into(),
            predicted_cost_s: None,
            actual_cost_s,
            verdict: reason.into(),
            qoi_value: None,
            unit: String::new(),
            run_id: outcome.run.clone(),
        };
        Some((log, reason, advice))
    }

    fn interrupted_retry(&mut self, status: &SolveRunStatus) -> Option<(&'static str, String)> {
        let (verdict, advice) = Self::interruption(status)?;
        self.verdict = verdict.into();
        let reason = match status {
            SolveRunStatus::BudgetExceeded { .. } => "budget-exceeded-mid-run",
            _ => verdict,
        };
        Some((reason, advice))
    }

    fn retry(step: usize, selected: &str, action: &ComputerStep, actual_cost_s: f64) -> Self {
        Self {
            step,
            requirement_id: None,
            action_requirement_id: Some(selected.to_owned()),
            candidate: action.kind.action_id().to_owned(),
            predicted_cost_s: Some(action.estimated_wall_s),
            actual_cost_s,
            verdict: "run-incomplete".into(),
            qoi_value: None,
            unit: String::new(),
            run_id: String::new(),
        }
    }

    fn record_result(&mut self, answer: &CoarseAnswer) {
        self.requirement_id = Some(answer.requirement_id.clone());
        self.verdict.clone_from(&answer.verdict);
        self.qoi_value = answer.qoi_value;
        self.unit.clone_from(&answer.unit);
        self.run_id.clone_from(&answer.run_id);
    }

    #[must_use]
    pub(crate) fn format_line(&self) -> String {
        let pred = self
            .predicted_cost_s
            .map_or_else(|| "none".to_string(), |v| format!("{v:.3}s"));
        let val = self
            .qoi_value
            .map_or_else(|| "none".to_string(), |v| format!("{v:.6} {}", self.unit));
        format!(
            "SETTLE step={} candidate={} predicted_cost={} actual_cost={:.3}s verdict={} value={} run={} requirement={} action_requirement={}",
            self.step,
            self.candidate,
            pred,
            self.actual_cost_s,
            self.verdict,
            val,
            self.run_id,
            self.requirement_id.as_deref().unwrap_or("none"),
            self.action_requirement_id.as_deref().unwrap_or("none")
        )
    }

    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let pred = self
            .predicted_cost_s
            .map_or_else(|| "null".to_string(), |v| format!("{v:.6}"));
        let val = self
            .qoi_value
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        format!(
            "{{\"step\":{},\"candidate\":{},\"predicted_cost_s\":{pred},\"actual_cost_s\":{:.6},\"verdict\":{},\"qoi_value\":{val},\"unit\":{},\"run\":{},\"requirement_id\":{},\"action_requirement_id\":{}}}",
            self.step,
            crate::import::json_string(&self.candidate),
            self.actual_cost_s,
            crate::import::json_string(&self.verdict),
            crate::import::json_string(&self.unit),
            crate::import::json_string(&self.run_id),
            self.requirement_id
                .as_deref()
                .map_or_else(|| "null".into(), crate::import::json_string),
            self.action_requirement_id
                .as_deref()
                .map_or_else(|| "null".into(), crate::import::json_string),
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
    let budgets = spec.budgets.as_mut().ok_or_else(|| {
        SolveRefusal::plain(
            "cli-solve-budget",
            "the project has no budget to override",
            "supply a project with explicit time and memory allowances",
        )
    })?;
    if step_kind.is_none()
        && budgets.solve_time.value == wall_budget_s
        && budgets.memory_bytes == memory_bytes
    {
        return Ok(base.clone());
    }
    budgets.solve_time.value = wall_budget_s;
    budgets.memory_bytes = memory_bytes;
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
    let project = fs_project::parse_sexpr_migrating(&printed)
        .map(|m| m.decoded)
        .map_err(|e| {
            SolveRefusal::plain(
                "cli-settle-escalate-parse",
                format!("escalated project failed re-admission: {e}"),
                "report the project re-admission defect",
            )
        })?;
    if !project
        .spec
        .budgets
        .as_ref()
        .is_some_and(|b| b.solve_time.value == wall_budget_s && b.memory_bytes == memory_bytes)
    {
        return Err(budget_refusal(
            "project cannot retain the requested time and memory",
        ));
    }
    Ok(project)
}

/// Ensure `escalated` has a verified geometry import in `ledger` by replaying
/// the exact retained raw geometry bytes & import policy from `base_run_id`'s
/// verified Stage-0 `import-verify` receipt. Never alters import security checks.
pub(crate) fn ensure_escalated_geometry_imported(
    ledger: &Ledger,
    base_run_id: &str,
    escalated: &DecodedProject,
) -> Result<(), SolveRefusal> {
    import_from_run(
        ledger,
        base_run_id,
        escalated,
        &CancelGate::new_clock_free(),
    )
}

fn import_from_run(
    ledger: &Ledger,
    base_run_id: &str,
    escalated: &DecodedProject,
    gate: &CancelGate,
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
    let mut remaining = import_limits(&escalated.spec).max_total_source_bytes;
    for ((artifact, vrow), srow) in geometry.iter().zip(verified_rows).zip(ir_sources) {
        let raw_hash_hex = vrow.str_field("raw_source").ok_or_else(|| {
            SolveRefusal::plain(
                "cli-settle-raw-hash",
                "base import-verify row lacks `raw_source`",
                "re-run `frankensim import`",
            )
        })?;
        let raw_bytes = retained_geometry(ledger, raw_hash_hex, &mut remaining, gate)?;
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

    run_import_with_cx(&escalated.spec, &raw, ledger, gate)
}

fn import_limits(spec: &ProjectSpec) -> GeometryImportLimits {
    let mut limits = GeometryImportLimits::DEFAULT;
    if let Some(budget) = &spec.budgets {
        let bytes = usize::try_from(budget.memory_bytes).unwrap_or(usize::MAX);
        limits.max_total_source_bytes = limits.max_total_source_bytes.min(bytes);
        limits.max_source_bytes = limits.max_source_bytes.min(bytes);
    }
    limits
}

// All sources stay resident until promotion. Reserve each against what
// remains before the ledger materializes its bytes, including on retries.
fn retained_geometry(
    ledger: &Ledger,
    hex: &str,
    remaining: &mut usize,
    gate: &CancelGate,
) -> Result<Vec<u8>, SolveRefusal> {
    if gate.is_requested() {
        return Err(budget_refusal(
            "the wall allowance expired before reading geometry",
        ));
    }
    let missing = || {
        SolveRefusal::plain(
            "cli-settle-raw-bytes",
            format!("retained geometry `{hex}` is missing or invalid"),
            "re-run `frankensim import`",
        )
    };
    let hash = ContentHash::from_hex(hex).ok_or_else(missing)?;
    let cap = (*remaining).min(GeometryImportLimits::DEFAULT.max_source_bytes);
    let bytes = match ledger.get_artifact_bounded(&hash, cap as u64) {
        Ok(Some(bytes)) => bytes,
        Err(fs_ledger::LedgerError::ArtifactReadLimit { observed, .. }) => {
            return Err(SolveRefusal::plain(
                "cli-solve-budget",
                format!("raw geometry needs {observed} bytes, exceeding the available {cap} bytes"),
                "increase --memory or reduce the geometry",
            ));
        }
        _ => return Err(missing()),
    };
    *remaining -= bytes.len();
    Ok(bytes)
}

fn run_import_with_cx(
    spec: &ProjectSpec,
    raw: &RawGeometryLibrary,
    ledger: &Ledger,
    gate: &CancelGate,
) -> Result<(), SolveRefusal> {
    let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
    let limits = import_limits(spec);
    if gate.is_requested() {
        return Err(budget_refusal(
            "the wall budget expired before geometry import",
        ));
    }
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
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

pub(crate) enum GeometryBasis<'a> {
    ImportedProject(ContentHash),
    CompletedRun(&'a str),
}

/// Bound geometry re-import and the solve by the same clock and cancel gate.
/// An edited budget changes project identity even at the initial fidelity.
pub(crate) fn cooling_attempt(
    ledger: &Ledger,
    project: &DecodedProject,
    cards: &crate::CardPackSet,
    base: GeometryBasis<'_>,
    reuse: &RecomputeOptions,
    end: Instant,
    progress: &mut Vec<String>,
) -> Result<SolveOutcome, SolveRefusal> {
    reuse.validate_stages(false)?;
    let gate = CancelGate::new_clock_free();
    let started = Instant::now();
    crate::assembly_run::with_wall_limit(&gate, remaining_seconds(end)?, || {
        let result = (|| {
            match base {
                GeometryBasis::CompletedRun(id) => import_from_run(ledger, id, project, &gate)?,
                GeometryBasis::ImportedProject(hash) => {
                    reimport_for_overridden_project(ledger, hash, project, &gate)?;
                }
            }
            remaining_seconds(end)?;
            crate::solve::run_solve_inner_with_recompute(
                ledger,
                &gate,
                &mut || started.elapsed().as_secs_f64(),
                project,
                cards,
                progress,
                None,
                reuse.clone(),
            )
        })();
        if gate.is_requested() && Instant::now() >= end {
            return result.map_err(expired_attempt);
        }
        result
    })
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

    let end = deadline(started_all, effective_wall_s)?;
    let step0_project =
        escalate_cooling_project(base_decoded, None, effective_wall_s, effective_mem_bytes)?;
    let mut progress0 = Vec::new();
    let outcome0 = cooling_attempt(
        ledger,
        &step0_project,
        cards,
        GeometryBasis::ImportedProject(base_decoded.hash()),
        &template.reuse,
        end,
        &mut progress0,
    )?;
    let step0_actual_s = started_all.elapsed().as_secs_f64();

    if let Some((log, stop_reason, advice)) =
        SettleStepLog::interrupted_coarse(&outcome0, step0_actual_s)
    {
        return Ok(CoolingSettleRun {
            final_outcome: outcome0,
            final_progress: progress0,
            coarse: None,
            steps: vec![log],
            advice: Some(advice),
            next_command: None,
            stop_reason,
        });
    }

    let base_run_id = outcome0.run.clone();
    let Some((mut plan, mut advice, mut next_cmd, mut coarse)) = inspect_completed_cooling_run(
        ledger,
        &base_run_id,
        Some(&step0_project.spec),
        Some((&outcome0.stages, &outcome0.recompute, step0_actual_s)),
        Some(template),
    ) else {
        return Err(SolveRefusal::plain(
            "cli-settle-receipt",
            format!("cannot read the retained cooling decision for run {base_run_id}"),
            "verify the completed run and its QoI receipt with explain",
        ));
    };

    coarse.wall_s = step0_actual_s;
    let mut steps = vec![SettleStepLog {
        step: 0,
        requirement_id: Some(coarse.requirement_id.clone()),
        action_requirement_id: None,
        candidate: "coarse-initial".to_string(),
        predicted_cost_s: None,
        actual_cost_s: step0_actual_s,
        verdict: coarse.verdict.clone(),
        qoi_value: coarse.qoi_value,
        unit: coarse.unit.clone(),
        run_id: base_run_id.clone(),
    }];

    let mut current_outcome = outcome0;
    let mut current_progress = progress0;
    let mut current_decoded = step0_project;
    let mut tried_kinds: Vec<ComputerStepKind> = Vec::new();
    let mut announced_live_coarse = false;
    let mut selected = coarse.requirement_id.clone();
    let mut stop_reason = "step-limit";

    for step_idx in 1..=MAX_SETTLE_STEPS {
        if let Some(reason) = plan.stop_reason(step_idx - 1) {
            stop_reason = reason;
            break;
        }
        let next_step = plan
            .cheapest_computer()
            .expect("continuing plan has a step")
            .clone();
        if tried_kinds.contains(&next_step.kind) {
            stop_reason = "no-further-computer-step";
            advice = Some(format!(
                "The completed {} step left {} unresolved.",
                next_step.kind.action_id(),
                selected
            ));
            next_cmd = None;
            break;
        }

        let elapsed_s = started_all.elapsed().as_secs_f64();
        let remaining_wall_s = (effective_wall_s - elapsed_s).max(0.0);
        if let Some((reason, cmd)) = template.retry_for_shortfall(
            &next_step,
            elapsed_s,
            effective_wall_s,
            effective_mem_bytes,
        ) {
            stop_reason = reason;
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
        let step_start = Instant::now();
        let escalated = escalate_cooling_project(
            &current_decoded,
            Some(next_step.kind),
            remaining_wall_s,
            effective_mem_bytes,
        )?;
        let mut step_progress = Vec::new();
        let attempt = cooling_attempt(
            ledger,
            &escalated,
            cards,
            GeometryBasis::CompletedRun(&base_run_id),
            &template.reuse,
            end,
            &mut step_progress,
        );
        let actual_s = step_start.elapsed().as_secs_f64();
        let mut log = SettleStepLog::retry(step_idx, &selected, &next_step, actual_s);
        let next_outcome = match attempt {
            Ok(outcome) => outcome,
            Err(err) if err.code == "cli-solve-budget" => {
                log.run_id = err.run.unwrap_or_default();
                log.verdict = "budget-exceeded".into();
                steps.push(log);
                stop_reason = "budget-exceeded-mid-run";
                advice = Some(err.what);
                next_cmd = None;
                break;
            }
            Err(err) => return Err(err),
        };

        log.run_id.clone_from(&next_outcome.run);
        if let Some((reason, message)) = log.interrupted_retry(&next_outcome.status) {
            steps.push(log);
            stop_reason = reason;
            if !matches!(
                next_outcome.status,
                SolveRunStatus::BudgetExceeded {
                    resource: "wall-seconds",
                    ..
                }
            ) {
                advice = Some(message);
                next_cmd = None;
                break;
            }
            let needed_within = recommended_within_secs(elapsed_s + actual_s * 1.5);
            let mem_flag = (next_step.required_memory_bytes > file_mem_bytes)
                .then_some(next_step.required_memory_bytes);
            let cmd = template.render_until_decided(Some(needed_within), mem_flag);
            advice = Some(format!(
                "Stopped during `{}` after {:.1}s at the wall budget ({}). The coarse answer is {}. Retry with `{cmd}`.",
                next_step.kind.action_id(),
                actual_s,
                format_budget_duration(effective_wall_s),
                coarse.display_value(),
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
            Some((&current_outcome.stages, &current_outcome.recompute, actual_s)),
            Some(template),
        ) {
            log.record_result(&new_answer);
            steps.push(log);
            plan = new_plan;
            selected = new_answer.requirement_id;
            advice = new_advice;
            next_cmd = new_cmd;
            if let Some(reason) = plan.stop_reason(step_idx) {
                stop_reason = reason;
                break;
            }
        } else {
            steps.push(log);
            advice = Some(format!(
                "Cannot read the retained decision for run {run_hex}."
            ));
            next_cmd = None;
            stop_reason = "run-incomplete";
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

/// The ordinary run and the first settlement attempt must admit the very
/// same bytes. Keep the original input when an override is a no-op.
pub(crate) fn assembly_input(
    bytes: &[u8],
    opts: SettleOptions,
) -> Result<std::borrow::Cow<'_, [u8]>, SolveRefusal> {
    if opts.within_s.is_none() && opts.memory_bytes.is_none() {
        return Ok(std::borrow::Cow::Borrowed(bytes));
    }
    let header = crate::assembly_run::cli::parse_assembly_header(bytes).map_err(budget_refusal)?;
    let wall = header
        .wall_budget_s
        .ok_or_else(|| budget_refusal("missing assembly wall budget"))?;
    let mem = header
        .mem_budget_bytes
        .ok_or_else(|| budget_refusal("missing assembly memory budget"))?;
    let effective = (
        opts.within_s.unwrap_or(wall),
        opts.memory_bytes.unwrap_or(mem),
    );
    if effective == (wall, mem) {
        return Ok(std::borrow::Cow::Borrowed(bytes));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| budget_refusal(e.to_string()))?;
    escalate_assembly_source(text, None, effective.0, effective.1)
        .map(std::borrow::Cow::Owned)
        .map_err(budget_refusal)
}

/// Rewrite an assembly in memory for one `--until-decided` step.
pub(crate) fn escalate_assembly_source(
    source: &str,
    step_kind: Option<ComputerStepKind>,
    wall_budget_s: f64,
    memory_bytes: u64,
) -> Result<Vec<u8>, String> {
    let mut ast = if source.trim_start().starts_with(['{', '[']) {
        fs_ir::json::parse(source)
    } else {
        fs_ir::sexpr::parse(source)
    }
    .map_err(|e| format!("parse error: {e}"))?;
    let fs_ir::ast::NodeKind::List(ref mut items) = ast.kind else {
        return Err("assembly root is not a list".to_string());
    };
    if !wall_budget_s.is_finite() || wall_budget_s <= 0.0 || memory_bytes == 0 {
        return Err("time and memory must both be positive and finite".into());
    }
    let wall_val = wall_budget_s;
    let wall_qty = fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Qty {
        value: wall_val,
        dims: fs_qty::Dims([0, 0, 1, 0, 0, 0]),
        text: format!("{wall_val}s"),
    });
    let mem_count = fs_ir::ast::Node::synthetic(fs_ir::ast::NodeKind::Count {
        value: fs_ir::ast::CountValue::Exact(u128::from(memory_bytes)),
        unit: fs_ir::ast::CountUnit::B,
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
    let rewritten = fs_ir::sexpr::print_checked(&ast)
        .map_err(|e| format!("canonical print error: {e}"))?;
    let check = crate::assembly_run::cli::parse_assembly_header(rewritten.as_bytes())?;
    if check.wall_budget_s != Some(wall_budget_s) || check.mem_budget_bytes != Some(memory_bytes) {
        return Err("the assembly cannot represent the requested wall or memory budget".into());
    }
    Ok(rewritten.into_bytes())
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

    let end = deadline(started_all, effective_wall_s)?;
    let source = assembly_input(bytes, opts)?;
    let mut clock0 = move || started_all.elapsed().as_secs_f64();
    let (mut current_outcome, mut current_progress) =
        crate::assembly_run::run_assembly_with_options(
            ledger,
            &source,
            packs,
            analysis,
            &mut clock0,
            crate::assembly_run::AssemblyCancelPlan::default(),
            template.reuse.clone(),
            Some(end),
        )?;
    let step0_actual_s = started_all.elapsed().as_secs_f64();

    if let Some((log, stop_reason, advice)) =
        SettleStepLog::interrupted_coarse(&current_outcome, step0_actual_s)
    {
        return Ok(AssemblySettleRun {
            final_outcome: current_outcome,
            final_progress: current_progress,
            coarse: None,
            steps: vec![log],
            advice: Some(advice),
            next_command: None,
            stop_reason,
        });
    }

    let mut current_source =
        String::from_utf8(source.into_owned()).map_err(|err| budget_refusal(err.to_string()))?;
    let Some((mut plan, mut advice, mut next_cmd, mut coarse)) = inspect_completed_assembly_run(
        ledger,
        &current_outcome.run,
        Some((
            &current_outcome.stages,
            &current_outcome.recompute,
            step0_actual_s,
        )),
        Some(template),
    )?
    else {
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

    coarse.wall_s = step0_actual_s;
    let mut steps = vec![SettleStepLog {
        step: 0,
        requirement_id: Some(coarse.requirement_id.clone()),
        action_requirement_id: None,
        candidate: "coarse-initial".to_string(),
        predicted_cost_s: None,
        actual_cost_s: step0_actual_s,
        verdict: coarse.verdict.clone(),
        qoi_value: coarse.qoi_value,
        unit: coarse.unit.clone(),
        run_id: current_outcome.run.clone(),
    }];

    let mut announced_live = false;
    let mut selected = coarse.requirement_id.clone();
    let mut stop_reason = "step-limit";

    for step_idx in 1..=MAX_SETTLE_STEPS {
        if let Some(reason) = plan.stop_reason(step_idx - 1) {
            stop_reason = reason;
            break;
        }
        let next_step = plan
            .cheapest_computer()
            .expect("continuing plan has a step")
            .clone();
        let elapsed_s = started_all.elapsed().as_secs_f64();
        let remaining_wall_s = (effective_wall_s - elapsed_s).max(0.0);
        if let Some((reason, cmd)) = template.retry_for_shortfall(
            &next_step,
            elapsed_s,
            effective_wall_s,
            effective_mem_bytes,
        ) {
            stop_reason = reason;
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
        let step_start = Instant::now();
        let next_bytes = escalate_assembly_source(
            &current_source,
            Some(next_step.kind),
            remaining_wall_s,
            effective_mem_bytes,
        )
        .map_err(budget_refusal)?;
        let mut step_clock = move || step_start.elapsed().as_secs_f64();
        let attempt = crate::assembly_run::run_assembly_with_options(
            ledger,
            &next_bytes,
            packs,
            analysis,
            &mut step_clock,
            crate::assembly_run::AssemblyCancelPlan::default(),
            template.reuse.clone(),
            Some(end),
        );
        let actual_s = step_start.elapsed().as_secs_f64();
        let mut log = SettleStepLog::retry(step_idx, &selected, &next_step, actual_s);
        let (next_outcome, next_progress) = match attempt {
            Ok(result) => result,
            Err(err) if err.code == "cli-solve-budget" => {
                log.run_id = err.run.unwrap_or_default();
                log.verdict = "budget-exceeded".into();
                steps.push(log);
                stop_reason = "budget-exceeded-mid-run";
                advice = Some(err.what);
                next_cmd = None;
                break;
            }
            Err(err) => return Err(err),
        };
        log.run_id.clone_from(&next_outcome.run);
        if let Some((reason, message)) = log.interrupted_retry(&next_outcome.status) {
            steps.push(log);
            stop_reason = reason;
            advice = Some(message);
            next_cmd = None;
            break;
        }
        current_source =
            String::from_utf8(next_bytes).map_err(|err| budget_refusal(err.to_string()))?;
        current_outcome = next_outcome;
        current_progress = next_progress;
        if let Ok(Some((new_plan, new_advice, new_cmd, new_answer))) =
            inspect_completed_assembly_run(
                ledger,
                &current_outcome.run,
                Some((&current_outcome.stages, &current_outcome.recompute, actual_s)),
                Some(template),
            )
        {
            log.record_result(&new_answer);
            steps.push(log);
            plan = new_plan;
            selected = new_answer.requirement_id;
            advice = new_advice;
            next_cmd = new_cmd;
            if let Some(reason) = plan.stop_reason(step_idx) {
                stop_reason = reason;
                break;
            }
        } else {
            steps.push(log);
            advice = Some(format!(
                "Cannot read the retained decision for run {}.",
                current_outcome.run
            ));
            next_cmd = None;
            stop_reason = "run-incomplete";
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

pub(crate) fn cooling_requirements(
    receipt: &JsonValue,
    report: &JsonValue,
) -> Option<(Vec<RequirementReportItem>, Vec<BudgetTermItem>)> {
    let mut requirements = Vec::new();
    let labels = report.get("requirements")?.as_array()?;
    let retained = receipt.get("requirements")?.as_array()?;
    if retained.len() != labels.len() {
        return None;
    }
    for r in retained {
        let id = r.str_field("id")?;
        let label = labels.iter().find(|row| row.str_field("id") == Some(id))?;
        if label.str_field("outcome")? != r.str_field("outcome")? {
            return None;
        }
        let unmeasured_terms = label
            .get("unmeasured_terms")
            .and_then(JsonValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        requirements.push(RequirementReportItem {
            id: id.to_string(),
            qoi: label.str_field("qoi")?.to_string(),
            region: label.str_field("region")?.to_string(),
            effective_limit: r.f64_field("effective_limit_kelvin")?,
            required_margin: r.f64_field("required_margin_kelvin")?,
            nominal_margin: r.f64_field("nominal_margin_kelvin")?,
            unit: label.str_field("unit")?.to_string(),
            outcome: r.str_field("outcome")?.to_string(),
            unmeasured_terms,
            decision_headroom: label.f64_field("decision_headroom"),
        });
    }
    let mut terms = Vec::new();
    let descriptions = report.get("budget_terms")?.as_array()?;
    // As in the report producer, the decision budget belongs to the first
    // registered output. Its physical semantic can differ from its query name.
    let outputs = receipt.get("qoi")?.as_array()?;
    for (index, budget) in receipt.get("budget")?.as_array()?.iter().enumerate() {
        let name = outputs.get(index)?.str_field("name")?;
        for t in budget.get("terms")?.as_array()? {
            let kind = t.str_field("kind")?;
            let description = descriptions
                .iter()
                .find(|d| d.str_field("qoi") == Some(name) && d.str_field("kind") == Some(kind))?;
            terms.push(BudgetTermItem {
                qoi: name.to_string(),
                kind: kind.to_string(),
                state: t.str_field("state")?.to_string(),
                value: t.f64_field("upper_kelvin").or_else(|| t.f64_field("value")),
                reason: description.str_field("reason").unwrap_or("").to_string(),
                owner: t.str_field("owner").unwrap_or("").to_string(),
            });
        }
    }
    Some((requirements, terms))
}

/// Re-import retained geometry from `base_hash`'s existing import op in `ledger`
/// onto `target` (used when CLI `--within`/`--memory` overrides alter `project_hash`).
fn reimport_for_overridden_project(
    ledger: &Ledger,
    base_hash: ContentHash,
    target: &DecodedProject,
    gate: &CancelGate,
) -> Result<(), SolveRefusal> {
    if base_hash == target.hash() {
        return Ok(());
    }
    match find_any_import_op_for_project(ledger, base_hash, gate) {
        Ok(op) => reimport_from_op_id(ledger, op, target, gate),
        Err(e) if e.code == "cli-settle-import-not-found" => Ok(()),
        Err(e) => Err(e),
    }
}

fn find_any_import_op_for_project(
    ledger: &Ledger,
    project_hash: ContentHash,
    gate: &CancelGate,
) -> Result<i64, SolveRefusal> {
    let want_hex = project_hash.to_hex();
    let op_ids = ledger
        .visible_op_ids(fs_ledger::MAIN_BRANCH, None)
        .map_err(|e| SolveRefusal::plain("cli-settle-ledger", e.to_string(), "check ledger"))?;
    for op_id in op_ids.into_iter().rev() {
        if gate.is_requested() {
            return Err(budget_refusal(
                "the wall allowance expired while finding the import",
            ));
        }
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
    gate: &CancelGate,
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
    let mut remaining = import_limits(&target.spec).max_total_source_bytes;
    for ((artifact, arow), srow) in geometry.iter().zip(summary_rows).zip(ir_sources) {
        let raw_hex = arow.str_field("raw_source").ok_or_else(|| {
            SolveRefusal::plain("cli-settle-raw", "missing raw_source", "re-run import")
        })?;
        let raw_bytes = retained_geometry(ledger, raw_hex, &mut remaining, gate)?;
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
    run_import_with_cx(&target.spec, &raw, ledger, gate)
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
        assert_eq!(parse_memory_bytes("1.5MiB").unwrap(), 1_572_864);
        assert_eq!(parse_memory_bytes("1.025KB").unwrap(), 1_025);
        assert_eq!(
            parse_memory_bytes("9007199254740993B").unwrap(),
            9_007_199_254_740_993
        );
        assert!(parse_memory_bytes("1.00000000000000001B").is_err());
        assert!(parse_memory_bytes("18446744073709551616B").is_err());
        assert!(parse_duration_secs("1e-20s").is_err());
        assert!(parse_memory_bytes("0MiB").is_err());
        assert!(parse_memory_bytes("bogus").is_err());
    }

    #[test]
    fn settlement_replays_precise_limits_and_preserves_input_identity() {
        let bytes = include_bytes!("../../../examples/assemblies/steel316_heated_bar.fsim");
        let mut opts = SettleOptions {
            until_decided: true,
            within_s: Some(120.0),
            memory_bytes: Some(128 * MIB),
        };
        assert!(matches!(
            assembly_input(bytes, opts).unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        opts.within_s = Some(0.001);
        opts.memory_bytes = Some(MIB + 1);
        let limited = assembly_input(bytes, opts).unwrap();
        let header = crate::assembly_run::cli::parse_assembly_header(&limited).unwrap();
        assert_eq!(
            (header.wall_budget_s, header.mem_budget_bytes),
            (opts.within_s, opts.memory_bytes)
        );
        assert!(assembly_input(b"(assembly \"incomplete\")", opts).is_err());
        let mut reuse = RecomputeOptions::default();
        reuse.force_reuse_stages.insert("lower".into());
        reuse.force_slack_reuse = true;
        let cmd = CommandTemplate::from_cli(
            "run",
            Path::new("case 1/bar.fsim"),
            Path::new("ledger file.db"),
            &[(CardPackKind::Material, PathBuf::from("steel pack"))],
            Some(AssemblyAnalysisMode::Transient),
            opts,
            &reuse,
        );
        assert_eq!(
            cmd.render_until_decided(None, None),
            "frankensim run 'case 1/bar.fsim' 'ledger file.db' --analysis transient --materials 'steel pack' --until-decided --force-reuse lower --force-slack-reuse --within 0.001s --memory 1048577B"
        );
        let now = Instant::now();
        assert!(remaining_seconds(now).is_err());
        assert_eq!(
            deadline(now, 0.001).unwrap() - now,
            Duration::from_millis(1)
        );
    }

    #[test]
    fn settlement_witness_is_independent_of_row_order_units_and_display_rounding() {
        let ctx = RunCostContext::Assembly {
            analysis: "stationary".into(),
            dt_s: None,
            precision: "f64".into(),
            file_wall_budget_s: 10.0,
            file_memory_bytes: MIB,
            has_higher_fidelity_rung: false,
        };
        let row = |id: &str, unit: &str, outcome: &str| RequirementReportItem {
            id: id.into(),
            qoi: format!("{id}.final"),
            region: "bar".into(),
            effective_limit: 4.0,
            required_margin: 0.0,
            nominal_margin: if unit == "W" { 1e-9 } else { 1e6 },
            unit: unit.into(),
            outcome: outcome.into(),
            unmeasured_terms: vec![],
            decision_headroom: None,
        };
        let inspect = |reqs: &[RequirementReportItem]| {
            settle_requirements("test", reqs, &[], &ctx, None, None, |_| {
                (None, RequirementRelation::AtLeast)
            })
        };
        assert!(inspect(&[]).is_none());
        for (a, b, verdict, id) in [
            ("pass", "pass", "satisfied", "heat"),
            ("pass", "fail", "violated", "temp"),
            ("fail", "indeterminate", "violated", "heat"),
            ("fail", "run-incomplete", "run-incomplete", "temp"),
            ("pass", "indeterminate", "indeterminate", "temp"),
        ] {
            let mut rows = [row("heat", "W", a), row("temp", "K", b)];
            let (plan, _, cmd, answer) = inspect(&rows).unwrap();
            assert_eq!(answer.verdict, verdict);
            assert_eq!(answer.requirement_id, id);
            assert!(answer.qoi_value.is_none() && answer.to_json().contains("\"value\":null"));
            assert_eq!(
                plan.is_decided(),
                matches!(verdict, "satisfied" | "violated")
            );
            assert!(cmd.is_none());
            rows.reverse();
            assert_eq!(inspect(&rows).unwrap().3, answer);
        }
    }

    #[test]
    fn unresolved_final_step_never_claims_a_decision() {
        let ctx = RunCostContext::Cooling {
            base_tets: 32,
            fidelity: "auto".into(),
            tolerance_rel: 1e-6,
            file_wall_budget_s: 60.0,
            file_memory_bytes: 64 * MIB,
            is_transient: false,
            roundoff_supported: false,
        };
        let req = RequirementReportItem {
            id: "limit".into(),
            qoi: "temperature".into(),
            region: "metal".into(),
            effective_limit: 302.0,
            required_margin: 0.0,
            nominal_margin: 1.0,
            unit: "K".into(),
            outcome: "indeterminate".into(),
            unmeasured_terms: vec!["discretization".into()],
            decision_headroom: Some(1.0),
        };
        let (plan, _, _, mut answer) =
            settle_requirements("test", &[req], &[], &ctx, None, None, |_| {
                (Some(301.0), RequirementRelation::AtMost)
            })
            .unwrap();
        assert_eq!(plan.stop_reason(MAX_SETTLE_STEPS - 1), None);
        assert_eq!(plan.stop_reason(MAX_SETTLE_STEPS), Some("step-limit"));
        let mut step = SettleStepLog::retry(1, "limit", plan.cheapest_computer().unwrap(), 0.7);
        assert!(step.qoi_value.is_none() && step.requirement_id.is_none());
        answer.requirement_id = "heat".into();
        answer.qoi_value = Some(3.1221007073715557);
        answer.unit = "W".into();
        step.record_result(&answer);
        let result = JsonValue::parse(&step.to_json()).unwrap();
        assert_eq!(result.str_field("action_requirement_id"), Some("limit"));
        assert_eq!(result.str_field("requirement_id"), Some("heat"));
        assert_eq!(result.str_field("unit"), Some("W"));
        assert_eq!(result.f64_field("qoi_value"), answer.qoi_value);
    }

    #[test]
    fn a_cached_solve_is_priced_at_execution_cost_for_a_new_fidelity() {
        let timing = StageTimingSummary {
            total_wall_s: 0.21,
            solve_wall_s: 0.01,
            other_wall_s: 0.2,
        };
        let records = [StageRecomputeRecord {
            stage: "conduction".into(),
            input_hash: String::new(),
            disposition: crate::recompute_fork::StageRecomputeDisposition::ReusedExact {
                source_run: "original".into(),
            },
            slack: None,
            seconds_saved: 4.0,
            mesh_reused: true,
            mesh_seconds_saved: 0.0,
        }];
        assert_eq!(timing.for_refinement("run", &records, 0.0), timing);
        let next = timing.for_refinement("conduction", &records, 0.21);
        assert_eq!(next.total_wall_s, 4.2);
        let slower_ledger = timing.for_refinement("conduction", &records, 3.21);
        assert!((slower_ledger.total_wall_s - 7.2).abs() < 1e-12);
        let extra = estimate_cooling_ladder_wall_s(&slower_ledger, 713)
            - estimate_cooling_ladder_wall_s(&next, 713);
        assert!((extra - 3.0).abs() < 1e-12);
        assert!(estimate_cooling_ladder_wall_s(&next, 713) > 60.0);
        assert!(estimate_cooling_ladder_wall_s(&timing, 713) < 1.0);
    }

    #[test]
    fn assembly_deadline_and_external_cancel_leave_only_the_authorized_prefix() {
        use crate::assembly_run::{AssemblyCancelPlan, AssemblyStage, run_assembly_with_options};
        use crate::solve::SolveRunId;
        let ledger = Ledger::open(":memory:").unwrap();
        let packs = crate::CardPackSet::admit(vec![crate::RawCardPack {
            kind: CardPackKind::Material,
            source: "steel".into(),
            bytes: include_bytes!("../../../examples/system/steel316/stainless-316-nasa.fsmcdpk")
                .to_vec(),
            expect: None,
        }])
        .unwrap();
        let bar = include_bytes!("../../../examples/assemblies/steel316_heated_bar.fsim");
        let attempt = |end, cancel, clock: &mut dyn FnMut() -> f64| {
            run_assembly_with_options(
                &ledger,
                bar,
                &packs,
                AssemblyAnalysisMode::Transient,
                clock,
                AssemblyCancelPlan {
                    cancel_pre_publish: cancel,
                    cancel_after: None,
                },
                RecomputeOptions::default(),
                Some(end),
            )
        };
        let expired = attempt(Instant::now(), None, &mut || {
            panic!("started after deadline")
        })
        .unwrap_err();
        assert_eq!(expired.code, "cli-solve-budget");
        let mut time = 0.0;
        let cancelled = attempt(
            deadline(Instant::now(), 120.0).unwrap(),
            Some(AssemblyStage::Plan),
            &mut || {
                time += 0.1;
                time
            },
        )
        .unwrap_err();
        assert_eq!(
            (cancelled.code, cancelled.stage),
            ("cli-solve-cancelled", Some("plan"))
        );
        let timed_out = expired_attempt(cancelled);
        assert_eq!(
            (timed_out.code, timed_out.stage),
            ("cli-solve-budget", Some("plan"))
        );
        let run = SolveRunId::parse_hex(&timed_out.run.unwrap()).unwrap();
        let prefix = crate::assembly_run::explain_assembly_run(&ledger, run).unwrap();
        assert_eq!(prefix.stages_completed, 2);
        assert!(prefix.plan_json.is_none() && prefix.qoi_budget_json.is_none());
        assert!(matches!(
            inspect_completed_assembly_run(&ledger, &prefix.run, None, None),
            Err(e) if e.code == "cli-settle-receipt"
        ));
    }

    #[test]
    fn interrupted_coarse_run_identifies_the_prefix_and_the_limiting_resource() {
        let mut outcome = SolveOutcome {
            run: "a5".repeat(32),
            status: SolveRunStatus::BudgetExceeded {
                resource: "memory-bytes",
                used: 1025.0,
                granted: 1024.0,
            },
            stages: vec![],
            prior_stages: 2,
            run_receipt: None,
            recompute: vec![],
        };
        let (log, stop, advice) = SettleStepLog::interrupted_coarse(&outcome, 0.25).unwrap();
        assert_eq!(log.run_id, outcome.run);
        assert!(log.qoi_value.is_none() && log.requirement_id.is_none());
        assert_eq!(stop, "budget-exceeded-coarse");
        assert!(advice.contains("memory-bytes") && advice.contains("1024"));
        outcome.status = SolveRunStatus::Cancelled;
        let (_, stop, advice) = SettleStepLog::interrupted_coarse(&outcome, 0.25).unwrap();
        assert_eq!(stop, "cancelled");
        assert!(!advice.contains("budget"));
    }

    #[test]
    fn retry_checks_remaining_time_and_respects_the_tighter_memory_override() {
        let template = CommandTemplate::from_cli(
            "solve",
            Path::new("case one.fsim"),
            Path::new("ledger db"),
            &[],
            None,
            SettleOptions {
                until_decided: true,
                within_s: Some(10.0),
                memory_bytes: Some(MIB),
            },
            &RecomputeOptions::default(),
        );
        let step = ComputerStep {
            kind: ComputerStepKind::RefineMeshLadder,
            unknown: Uk::Discretization,
            estimated_wall_s: 3.0,
            required_memory_bytes: 2 * MIB,
            required_magnitude: 1.0,
            work_multiplier: 1.0,
            unit: "K".into(),
            gap_description: "mesh".into(),
        };
        assert!(
            template
                .retry_for_shortfall(&step, 7.0, 10.0, 2 * MIB)
                .is_none()
        );
        let (reason, cmd) = template.retry_for_shortfall(&step, 7.0, 10.0, MIB).unwrap();
        assert_eq!(reason, "budget-memory");
        assert!(cmd.ends_with("--within 10s --memory 2MiB"), "{cmd}");
        let (reason, cmd) = template.retry_for_shortfall(&step, 8.0, 10.0, MIB).unwrap();
        assert_eq!(reason, "budget-time-and-memory");
        assert!(cmd.ends_with("--within 30s --memory 2MiB"), "{cmd}");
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
