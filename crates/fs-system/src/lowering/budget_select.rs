//! Budgeted fidelity-rung and precision selection over a [`LoweringRegistry`]
//! (bead `frankensim-rc-1109-root-3gc12.15.5`).
//!
//! Evaluates registered rungs in each part's declared fidelity ladder from
//! cheapest to richest against both a step wall-time budget and a relative
//! probe-discrepancy budget, reports the chosen rung alongside its measured
//! discrepancy to the next rung up and to an `f64` reference, and returns a
//! clean `t = 0` [`LoweredSystem`] restored to its initial checkpoint.

#![deny(unsafe_code)]

use core::fmt::Write as _;

use fs_scenario::assembly::draft::{DraftAssembly, FidelityRung, StepPolicy};

use super::{
    CardStore, FidelityRungKind, FidelitySelectionPolicy, LoweredSystem, LoweringError,
    LoweringRegistry, PartLoweringKey,
};
use crate::diagnostics::BlockPrecision;

/// Human-readable canonical label for a single [`FidelityRung`].
#[must_use]
pub fn format_rung_label(rung: &FidelityRung) -> String {
    match rung {
        FidelityRung::Lumped => "lumped".to_owned(),
        FidelityRung::Modal { mode_count } => format!("modal({mode_count})"),
        FidelityRung::ReducedOrder { basis_dim } => format!("reduced_order({basis_dim})"),
        FidelityRung::OneDField { cells } => format!("one_d_field({cells})"),
        FidelityRung::FiniteElement { order, h_target } => {
            format!("finite_element(p={order},h={:.3e}m)", h_target.value)
        }
        FidelityRung::LatticeBoltzmann { dx, .. } => {
            format!("lattice_boltzmann(dx={:.3e}m)", dx.value)
        }
        FidelityRung::BoundaryElement { panels } => {
            format!("boundary_element(panels={panels})")
        }
    }
}

/// Deterministic complexity ordering key `(kind_rank, resolution_score)` for
/// sorting candidate rungs from cheapest to richest.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn rung_complexity_key(rung: &FidelityRung) -> (u8, u64) {
    let kind_rank = FidelityRungKind::from(rung).rank();
    let detail = match rung {
        FidelityRung::Lumped => 0,
        FidelityRung::Modal { mode_count } => u64::from(*mode_count),
        FidelityRung::ReducedOrder { basis_dim } => u64::from(*basis_dim),
        FidelityRung::OneDField { cells } => u64::from(*cells),
        FidelityRung::FiniteElement { order, h_target } => {
            let inv_h = if h_target.value > 0.0 && h_target.value.is_finite() {
                (1.0 / h_target.value).clamp(0.0, 1.0e9) as u64
            } else {
                0
            };
            (u64::from(*order) << 32) | inv_h
        }
        FidelityRung::LatticeBoltzmann { dx, .. } => {
            if dx.value > 0.0 && dx.value.is_finite() {
                (1.0 / dx.value).clamp(0.0, 1.0e12) as u64
            } else {
                0
            }
        }
        FidelityRung::BoundaryElement { panels } => u64::from(*panels),
    };
    (kind_rank, detail)
}

/// Maximum number of registered fidelity rungs declared on any single part of
/// `draft` (`1` when every part declares a single rung).
#[must_use]
pub fn registered_ladder_depth(registry: &LoweringRegistry, draft: &DraftAssembly) -> usize {
    draft
        .input()
        .parts
        .iter()
        .map(|part| {
            let count = part
                .fidelity
                .rungs
                .iter()
                .filter(|rung| {
                    let key = PartLoweringKey {
                        kind: part.kind,
                        physics: part.physics.clone(),
                        rung: FidelityRungKind::from(*rung),
                    };
                    registry.has_part_constructor(&key)
                })
                .count();
            count.max(1)
        })
        .max()
        .unwrap_or(1)
}

/// Time and error budgets governing fidelity-rung selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FidelitySelectionBudget {
    /// Maximum allowed mean wall time per simulation step [microseconds].
    /// `None` leaves step wall time unconstrained.
    pub max_step_us: Option<f64>,
    /// Maximum allowed peak relative discrepancy against the next rung up
    /// (`|y_i - y_{i+1}|_inf / max(|y_{i+1}|_inf, 1e-15)`). `None` leaves
    /// inter-rung discrepancy unconstrained.
    pub max_relative_error: Option<f64>,
    /// Number of coupled steps run on each candidate rung to measure timing
    /// and probe discrepancy.
    pub probe_steps: usize,
}

impl FidelitySelectionBudget {
    /// Build a selection budget using the tightest `relative_tol` declared on
    /// any multi-rung part of `draft`, paired with an optional step wall-time
    /// ceiling in microseconds.
    #[must_use]
    pub fn from_draft(draft: &DraftAssembly, max_step_us: Option<f64>, probe_steps: usize) -> Self {
        let tol = draft
            .input()
            .parts
            .iter()
            .filter(|p| p.fidelity.rungs.len() > 1)
            .map(|p| p.fidelity.error_budget.relative_tol)
            .filter(|t| t.is_finite() && *t > 0.0)
            .reduce(f64::min);
        Self {
            max_step_us,
            max_relative_error: tol,
            probe_steps: probe_steps.max(1),
        }
    }
}

/// Measured timing, discrepancy, and ledger defect for one evaluated rung level.
#[derive(Debug, Clone, PartialEq)]
pub struct RungCandidateReport {
    /// Zero-based ladder rank (`0` = cheapest registered rung).
    pub level: usize,
    /// `(part_name, rung_label)` pairs lowered at this level.
    pub part_rungs: Vec<(String, String)>,
    /// Declared block precision evaluated at this level.
    pub precision: BlockPrecision,
    /// Measured mean wall time per coupled step [us/step].
    pub mean_step_us: f64,
    /// Ratio of wall time to simulated physical time (`< 1.0` = faster than real time).
    pub wall_s_per_sim_s: f64,
    /// True when `wall_s_per_sim_s < 1.0`.
    pub realtime_capable: bool,
    /// Observed window-ledger total energy defect over the probe window [J].
    pub ledger_energy_defect_j: f64,
    /// Peak absolute probe discrepancy against `level + 1` (`None` at top rung).
    pub discrepancy_to_next_abs: Option<f64>,
    /// Peak relative probe discrepancy against `level + 1` (`None` at top rung).
    pub discrepancy_to_next_rel: Option<f64>,
    /// Whether `mean_step_us` met `max_step_us`.
    pub time_budget_met: bool,
    /// Whether `discrepancy_to_next_rel` met `max_relative_error`.
    pub error_budget_met: bool,
}

/// Auditable selection report naming the rung that ran, its precision, its
/// measured discrepancy to the next rung up and to `f64`, and whether both
/// time and error budgets were met.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct BudgetedSelectionReport {
    /// Chosen zero-based ladder rank.
    pub chosen_level: usize,
    /// `(part_name, rung_label)` pairs that ran at `chosen_level`.
    pub chosen_rungs: Vec<(String, String)>,
    /// `(part_name, rung_label)` pairs of the next rung up (`None` if top rung).
    pub next_rung_up: Option<Vec<(String, String)>>,
    /// Declared block precision that ran.
    pub precision: BlockPrecision,
    /// Step size `dt_s` [s] used for the probe window.
    pub dt_s: f64,
    /// Number of steps evaluated in the probe window.
    pub probe_steps: usize,
    /// Measured mean wall time per coupled step at `chosen_level` [us/step].
    pub mean_step_us: f64,
    /// Measured real-time ratio (`wall_s / sim_s`; `< 1.0` = real-time capable).
    pub wall_s_per_sim_s: f64,
    /// True when `wall_s_per_sim_s < 1.0`.
    pub realtime_capable: bool,
    /// Peak absolute discrepancy from `chosen_level` to `next_rung_up`.
    pub discrepancy_to_next_abs: Option<f64>,
    /// Peak relative discrepancy from `chosen_level` to `next_rung_up`.
    pub discrepancy_to_next_rel: Option<f64>,
    /// Peak absolute probe difference between `precision` and `f64` at `chosen_level`.
    pub precision_discrepancy_abs: f64,
    /// Peak relative probe difference between `precision` and `f64` at `chosen_level`.
    pub precision_discrepancy_rel: f64,
    /// Window-ledger total energy defect over the probe window [J].
    pub ledger_energy_defect_j: f64,
    /// Requested step time budget [us/step], if any.
    pub time_budget_us_per_step: Option<f64>,
    /// Requested relative error budget, if any.
    pub error_budget_rel: Option<f64>,
    /// True when the chosen rung met the time budget.
    pub time_budget_met: bool,
    /// True when the chosen rung met the error budget.
    pub error_budget_met: bool,
    /// True when both declared budgets were met simultaneously.
    pub budgets_satisfied: bool,
    /// Every candidate rung evaluated across the ladder.
    pub candidates: Vec<RungCandidateReport>,
}

impl BudgetedSelectionReport {
    /// Human-readable summary stating which rung ran, its precision, timing,
    /// and disclosed discrepancies.
    #[must_use]
    pub fn explain(&self) -> String {
        let mut out = String::new();
        let rungs: Vec<String> = self
            .chosen_rungs
            .iter()
            .map(|(p, r)| format!("{p}={r}"))
            .collect();
        let _ = writeln!(
            out,
            "BudgetedSelectionReport: level={} precision={} rungs=[{}]",
            self.chosen_level,
            self.precision,
            rungs.join(", ")
        );
        let _ = writeln!(
            out,
            "  timing: {:.3} us/step (wall/sim={:.4}x, realtime_capable={}) over {} steps (dt={:.6e} s)",
            self.mean_step_us,
            self.wall_s_per_sim_s,
            self.realtime_capable,
            self.probe_steps,
            self.dt_s
        );
        if let Some(next) = &self.next_rung_up {
            let nr: Vec<String> = next.iter().map(|(p, r)| format!("{p}={r}")).collect();
            let _ = writeln!(
                out,
                "  next_rung_up=[{}] discrepancy_abs={:.3e} discrepancy_rel={:.3e}",
                nr.join(", "),
                self.discrepancy_to_next_abs.unwrap_or(f64::NAN),
                self.discrepancy_to_next_rel.unwrap_or(f64::NAN)
            );
        } else {
            let _ = writeln!(out, "  next_rung_up=none (top registered rung)");
        }
        let _ = writeln!(
            out,
            "  precision_vs_f64: abs={:.3e} rel={:.3e} ledger_defect={:.3e} J",
            self.precision_discrepancy_abs,
            self.precision_discrepancy_rel,
            self.ledger_energy_defect_j
        );
        let _ = writeln!(
            out,
            "  budgets: time_met={} error_met={} satisfied={}",
            self.time_budget_met, self.error_budget_met, self.budgets_satisfied
        );
        out
    }

    /// Deterministic canonical JSON representation for ledgers and reports.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::from("{\"schema\":\"frankensim.budgeted_selection.v1\"");
        let _ = write!(out, ",\"chosen_level\":{}", self.chosen_level);
        out.push_str(",\"precision\":\"");
        out.push_str(self.precision.as_str());
        out.push_str("\",\"chosen_rungs\":[");
        push_rungs_json(&mut out, &self.chosen_rungs);
        out.push_str("],\"next_rung_up\":");
        match &self.next_rung_up {
            Some(next) => {
                out.push('[');
                push_rungs_json(&mut out, next);
                out.push(']');
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"dt_s\":{:.17e},\"probe_steps\":{},\"mean_step_us\":{},\"wall_s_per_sim_s\":{},\"realtime_capable\":{},\"discrepancy_to_next_abs\":{},\"discrepancy_to_next_rel\":{},\"precision_discrepancy_abs\":{},\"precision_discrepancy_rel\":{},\"ledger_energy_defect_j\":{},\"time_budget_us_per_step\":{},\"error_budget_rel\":{},\"time_budget_met\":{},\"error_budget_met\":{},\"budgets_satisfied\":{},\"candidates\":[",
            self.dt_s,
            self.probe_steps,
            fmt_json_f64(self.mean_step_us),
            fmt_json_f64(self.wall_s_per_sim_s),
            self.realtime_capable,
            fmt_json_opt_f64(self.discrepancy_to_next_abs),
            fmt_json_opt_f64(self.discrepancy_to_next_rel),
            fmt_json_f64(self.precision_discrepancy_abs),
            fmt_json_f64(self.precision_discrepancy_rel),
            fmt_json_f64(self.ledger_energy_defect_j),
            fmt_json_opt_f64(self.time_budget_us_per_step),
            fmt_json_opt_f64(self.error_budget_rel),
            self.time_budget_met,
            self.error_budget_met,
            self.budgets_satisfied
        );
        for (idx, c) in self.candidates.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"level\":{},\"precision\":\"{}\",\"part_rungs\":[",
                c.level,
                c.precision.as_str()
            );
            push_rungs_json(&mut out, &c.part_rungs);
            let _ = write!(
                out,
                "],\"mean_step_us\":{},\"wall_s_per_sim_s\":{},\"realtime_capable\":{},\"ledger_energy_defect_j\":{},\"discrepancy_to_next_abs\":{},\"discrepancy_to_next_rel\":{},\"time_budget_met\":{},\"error_budget_met\":{}}}",
                fmt_json_f64(c.mean_step_us),
                fmt_json_f64(c.wall_s_per_sim_s),
                c.realtime_capable,
                fmt_json_f64(c.ledger_energy_defect_j),
                fmt_json_opt_f64(c.discrepancy_to_next_abs),
                fmt_json_opt_f64(c.discrepancy_to_next_rel),
                c.time_budget_met,
                c.error_budget_met
            );
        }
        out.push_str("]}");
        out
    }
}

fn fmt_json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{:.17e}", if v == 0.0 { 0.0 } else { v })
    } else {
        "null".to_owned()
    }
}

fn fmt_json_opt_f64(v: Option<f64>) -> String {
    v.map_or_else(|| "null".to_owned(), fmt_json_f64)
}

fn push_rungs_json(out: &mut String, rungs: &[(String, String)]) {
    for (i, (part, rung)) in rungs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"part\":");
        push_escaped(out, part);
        out.push_str(",\"rung\":");
        push_escaped(out, rung);
        out.push('}');
    }
}

fn push_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Peak `(abs_diff, rel_diff)` between candidate series `cand` and reference `ref_series`.
#[must_use]
pub fn series_discrepancy(cand: &[f64], ref_series: &[f64]) -> (f64, f64) {
    if cand.len() != ref_series.len() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let mut max_abs = 0.0_f64;
    let mut ref_peak = 0.0_f64;
    for (&a, &b) in cand.iter().zip(ref_series.iter()) {
        if a.is_finite() && b.is_finite() {
            max_abs = max_abs.max((a - b).abs());
            ref_peak = ref_peak.max(b.abs());
        } else {
            return (f64::INFINITY, f64::INFINITY);
        }
    }
    let rel = if max_abs == 0.0 {
        0.0
    } else {
        max_abs / ref_peak.max(1.0e-15)
    };
    (max_abs, rel)
}

/// Evaluate every registered fidelity rung in `draft` under `registry.precision()`,
/// select the cheapest rung satisfying both `budget.max_step_us` and
/// `budget.max_relative_error` (or disclose budget conflict cleanly), measure
/// discrepancy against the next rung up and against `f64`, and return a fresh
/// `t = 0` [`LoweredSystem`] alongside its [`BudgetedSelectionReport`].
///
/// `probe_runner` advances a lowered system for `probe_steps` steps at `dt_s`
/// and returns `(probe_series, mean_step_us)`.
///
/// # Errors
/// Propagates any lowering error, invalid budget, probe runner failure, or
/// checkpoint restore failure.
#[allow(clippy::too_many_lines)]
pub fn select_budgeted_rung_with_probe<F>(
    registry: &LoweringRegistry,
    draft: &DraftAssembly,
    cards: &CardStore,
    budget: FidelitySelectionBudget,
    mut probe_runner: F,
) -> Result<(LoweredSystem, BudgetedSelectionReport), LoweringError>
where
    F: FnMut(&mut LoweredSystem, f64, usize) -> Result<(Vec<f64>, f64), String>,
{
    struct EvalRow {
        lowered: LoweredSystem,
        checkpoint: crate::Checkpoint,
        part_rungs: Vec<(String, String)>,
        series: Vec<f64>,
        mean_step_us: f64,
        wall_s_per_sim_s: f64,
        ledger_defect_j: f64,
    }

    if budget.probe_steps == 0 {
        return Err(LoweringError::Invalid {
            item: "budgeted_selection".to_owned(),
            detail: "probe_steps must be positive".to_owned(),
        });
    }
    if let Some(t) = budget.max_step_us
        && !(t.is_finite() && t > 0.0)
    {
        return Err(LoweringError::Invalid {
            item: "budgeted_selection".to_owned(),
            detail: format!("max_step_us {t} must be positive and finite"),
        });
    }
    if let Some(e) = budget.max_relative_error
        && !(e.is_finite() && e >= 0.0)
    {
        return Err(LoweringError::Invalid {
            item: "budgeted_selection".to_owned(),
            detail: format!("max_relative_error {e} must be non-negative and finite"),
        });
    }

    let dt_s = match draft.input().time_plan.step_policy {
        StepPolicy::Fixed { dt } => dt.value,
        StepPolicy::Adaptive { dt_initial, .. } => dt_initial.value,
    };
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(LoweringError::Invalid {
            item: "budgeted_selection".to_owned(),
            detail: format!("assembly dt_s {dt_s} must be positive and finite"),
        });
    }

    let depth = registered_ladder_depth(registry, draft).max(1);
    let precision = registry.precision();

    let mut rows = Vec::with_capacity(depth);
    for level in 0..depth {
        let mut lowered = registry.lower_with(
            draft,
            cards,
            FidelitySelectionPolicy::LadderIndex(level),
            precision,
        )?;
        let checkpoint = lowered
            .system
            .checkpoint()
            .map_err(|e| LoweringError::Invalid {
                item: format!("budgeted_selection:level[{level}]"),
                detail: format!("checkpoint failed before probe: {e}"),
            })?;
        let part_rungs: Vec<(String, String)> = lowered
            .receipt
            .components
            .iter()
            .map(|c| (c.part_name.clone(), format_rung_label(&c.chosen_fidelity)))
            .collect();
        let (series, mean_step_us) =
            probe_runner(&mut lowered, dt_s, budget.probe_steps).map_err(|detail| {
                LoweringError::Invalid {
                    item: format!("budgeted_selection:level[{level}]"),
                    detail,
                }
            })?;
        if !(mean_step_us.is_finite() && mean_step_us >= 0.0) {
            return Err(LoweringError::Invalid {
                item: format!("budgeted_selection:level[{level}]"),
                detail: format!("probe_runner returned invalid mean_step_us {mean_step_us}"),
            });
        }
        let led = lowered.system.ledger();
        let ledger_defect_j = led
            .energy_residual_j()
            .abs()
            .max(led.largest_absolute_energy_defect_j())
            .max(led.numerical_loss_j().abs());
        let wall_s_per_sim_s = (mean_step_us * 1.0e-6) / dt_s;
        rows.push(EvalRow {
            lowered,
            checkpoint,
            part_rungs,
            series,
            mean_step_us,
            wall_s_per_sim_s,
            ledger_defect_j,
        });
    }

    let mut candidates = Vec::with_capacity(depth);
    for level in 0..depth {
        let (disc_abs, disc_rel) = if level + 1 < depth {
            let (a, r) = series_discrepancy(&rows[level].series, &rows[level + 1].series);
            (Some(a), Some(r))
        } else {
            (None, None)
        };
        let time_budget_met = budget.max_step_us.is_none_or(|lim| {
            rows[level].mean_step_us.is_finite() && rows[level].mean_step_us <= lim
        });
        let error_budget_met = budget
            .max_relative_error
            .is_none_or(|lim| disc_rel.is_none_or(|r| r <= lim));
        candidates.push(RungCandidateReport {
            level,
            part_rungs: rows[level].part_rungs.clone(),
            precision,
            mean_step_us: rows[level].mean_step_us,
            wall_s_per_sim_s: rows[level].wall_s_per_sim_s,
            realtime_capable: rows[level].wall_s_per_sim_s.is_finite()
                && rows[level].wall_s_per_sim_s < 1.0,
            ledger_energy_defect_j: rows[level].ledger_defect_j,
            discrepancy_to_next_abs: disc_abs,
            discrepancy_to_next_rel: disc_rel,
            time_budget_met,
            error_budget_met,
        });
    }

    // Pick the cheapest rung that satisfies BOTH budgets. If none meets both,
    // prefer the highest-accuracy rung that stays within the time budget; if
    // even the cheapest rung misses the time budget, pick the cheapest rung
    // and disclose budgets_satisfied = false.
    let chosen_level = candidates
        .iter()
        .find(|c| c.time_budget_met && c.error_budget_met)
        .or_else(|| candidates.iter().rev().find(|c| c.time_budget_met))
        .map_or(0, |c| c.level);

    let (precision_discrepancy_abs, precision_discrepancy_rel) = if precision == BlockPrecision::F64
    {
        (0.0, 0.0)
    } else {
        let mut ref_f64 = registry.lower_with(
            draft,
            cards,
            FidelitySelectionPolicy::LadderIndex(chosen_level),
            BlockPrecision::F64,
        )?;
        let (ref_series, _) =
            probe_runner(&mut ref_f64, dt_s, budget.probe_steps).map_err(|detail| {
                LoweringError::Invalid {
                    item: format!("budgeted_selection:f64_ref[{chosen_level}]"),
                    detail,
                }
            })?;
        series_discrepancy(&rows[chosen_level].series, &ref_series)
    };

    let chosen_cand = &candidates[chosen_level];
    let next_rung_up =
        (chosen_level + 1 < depth).then(|| candidates[chosen_level + 1].part_rungs.clone());
    let report = BudgetedSelectionReport {
        chosen_level,
        chosen_rungs: chosen_cand.part_rungs.clone(),
        next_rung_up,
        precision,
        dt_s,
        probe_steps: budget.probe_steps,
        mean_step_us: chosen_cand.mean_step_us,
        wall_s_per_sim_s: chosen_cand.wall_s_per_sim_s,
        realtime_capable: chosen_cand.realtime_capable,
        discrepancy_to_next_abs: chosen_cand.discrepancy_to_next_abs,
        discrepancy_to_next_rel: chosen_cand.discrepancy_to_next_rel,
        precision_discrepancy_abs,
        precision_discrepancy_rel,
        ledger_energy_defect_j: chosen_cand.ledger_energy_defect_j,
        time_budget_us_per_step: budget.max_step_us,
        error_budget_rel: budget.max_relative_error,
        time_budget_met: chosen_cand.time_budget_met,
        error_budget_met: chosen_cand.error_budget_met,
        budgets_satisfied: chosen_cand.time_budget_met && chosen_cand.error_budget_met,
        candidates,
    };

    let mut chosen_row = rows.swap_remove(chosen_level);
    chosen_row
        .lowered
        .system
        .restore(&chosen_row.checkpoint)
        .map_err(|e| LoweringError::Invalid {
            item: format!("budgeted_selection:restore[{chosen_level}]"),
            detail: format!("checkpoint restore failed: {e}"),
        })?;
    Ok((chosen_row.lowered, report))
}
