//! Decision-directed commercial kitchen active sensing planner (`KM7.2`).
//!
//! Combines `fs-voi`'s full multi-alternative [`crate::expected_opportunity_loss`]
//! EVPI evaluator over per-family `unknowns.tsv` uncertainty bounds with tropical
//! schedule slack (`fs-tropical` critical-path float in minutes) to emit **at most
//! `<= 3` highest-EVPI manual weigh-in or physical probe prompts per week** for
//! T-1 prep station packets — and executes an explicit **`STOP` gate (`0` prompts)**
//! whenever total weekly Expected Opportunity Loss satisfies `EOL < $25/wk`.
//!
//! # Operating & No-Claim Boundaries
//! - Crew-burden hard cap (`V-L9`): [`MAX_WEEKLY_PROMPTS`] `== 3` prompts/week.
//! - Global robustness gate: uses full multi-alternative [`crate::expected_opportunity_loss`]
//!   (never the top-two surrogate) to govern the `EOL < $25/wk` `STOP` gate.
//! - Every plan carries [`Color::Estimated`], [`SENSING_AUTHORITY_TAG`]
//!   (`"PreOperationalDesignScreen"`), and Law V-L16 OEM brand screening.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;

use fs_evidence::Color;

use crate::{
    Action, ActionKind, Component, DesignEstimate, Uncertainty, action_value,
    expected_opportunity_loss,
};

/// Hard weekly ceiling on manual crew weigh-in / probe prompts (`V-L9`).
pub const MAX_WEEKLY_PROMPTS: usize = 3;

/// Default weekly Expected Opportunity Loss `STOP` threshold [USD/week].
pub const DEFAULT_EOL_STOP_THRESHOLD_USD_PER_WEEK: f64 = 25.0;

/// Explicit engineering-screen authority tag for the active sensing planner.
pub const SENSING_AUTHORITY_TAG: &str = "PreOperationalDesignScreen";

/// Explicit regulatory no-claim boundary notice for the active sensing planner.
pub const SENSING_NO_CERTIFICATION_NOTICE: &str = "NoRegulatoryCertification: PreOperationalDesignScreen decision-directed sensing planner only; emits <= 3 crew prompts/week gated by full-menu EOL >= $25/wk.";

/// Whole-token OEM brand denylist (Law V-L16).
const FORBIDDEN_OEM_TOKENS: &[&str] = &[
    "alto",
    "bally",
    "beverageair",
    "blodgett",
    "captiveaire",
    concat!("fry", "mas", "ter"),
    "garland",
    "halton",
    "henny",
    "hobart",
    "hoshizaki",
    "hussmann",
    "kolpak",
    "manitowoc",
    "middleby",
    "montague",
    "pitco",
    "rational",
    "scotsman",
    "shaam",
    "southbend",
    "truemfg",
    "unox",
    "vulcan",
];

/// Physical crew measurement prompt class for T-1 station packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensingPromptKind {
    /// Manual USB pass-scale pan/portion weigh-in.
    ManualPassScaleWeighIn,
    /// Core food thermocouple temperature probe verification.
    CoreTempProbeCheck,
    /// Walk-in condenser air-on / air-off delta-T check.
    WalkInCondenserDeltaTCheck,
    /// Walk-in door gasket seal / latch compression inspection.
    DoorGasketCheck,
    /// Combi-oven chamber wet-bulb / humidity sensor verification.
    CombiHumidityVerification,
}

impl SensingPromptKind {
    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ManualPassScaleWeighIn => "manual_pass_scale_weigh_in",
            Self::CoreTempProbeCheck => "core_temp_probe_check",
            Self::WalkInCondenserDeltaTCheck => "walkin_condenser_delta_t_check",
            Self::DoorGasketCheck => "door_gasket_check",
            Self::CombiHumidityVerification => "combi_humidity_verification",
        }
    }

    /// Parse from a wire or TSV label.
    ///
    /// # Errors
    /// Returns [`KitchenSensingError::InvalidTsv`] for unrecognized labels.
    pub fn parse_label(label: &str) -> Result<Self, KitchenSensingError> {
        match label.trim() {
            "manual_pass_scale_weigh_in" => Ok(Self::ManualPassScaleWeighIn),
            "core_temp_probe_check" => Ok(Self::CoreTempProbeCheck),
            "walkin_condenser_delta_t_check" => Ok(Self::WalkInCondenserDeltaTCheck),
            "door_gasket_check" => Ok(Self::DoorGasketCheck),
            "combi_humidity_verification" => Ok(Self::CombiHumidityVerification),
            _ => Err(KitchenSensingError::InvalidTsv(
                "unrecognized sensing prompt kind in unknowns.tsv",
            )),
        }
    }
}

/// One candidate per-family uncertainty row (sourced from `unknowns.tsv` + tropical slack).
#[derive(Clone, Debug, PartialEq)]
pub struct UnknownBoundsRow {
    /// Stable unique unknown identifier.
    pub unknown_id: String,
    /// Homogeneous dish family or equipment subsystem.
    pub dish_family: String,
    /// Kitchen prep/cook station identifier (e.g., `"prep-table-1"`, `"walkin-cooler-1"`).
    pub station_id: String,
    /// Physical measurement class requested from the crew.
    pub prompt_kind: SensingPromptKind,
    /// Concise OEM-free crew action prompt for the T-1 station packet.
    pub prompt_text: String,
    /// Competing weekly operational decision alternatives (expected weekly cost USD/wk
    /// + decomposed `Uncertainty`, minimizing).
    pub decision_alternatives: Vec<DesignEstimate>,
    /// Name of the target alternative informed by this measurement.
    pub target_alternative: String,
    /// Fractional reduction in the dominant uncertainty component (`in (0, 1]`).
    pub measurement_reduction: f64,
    /// Crew labor + disruption cost of taking this measurement [USD/week].
    pub labor_cost_usd: f64,
    /// Available `fs-tropical` critical-path schedule slack on `station_id` [minutes] (`>= 0`).
    pub schedule_slack_minutes: f64,
    /// Nominal T-1 prep station window [minutes] (`> 0`).
    pub station_window_minutes: f64,
    /// Crew execution time required to collect the measurement [minutes] (`> 0`).
    pub required_measurement_minutes: f64,
}

/// Configuration for [`plan_weekly_kitchen_sensing`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KitchenSensingConfig {
    /// Maximum crew prompts emitted per week (hard-capped at [`MAX_WEEKLY_PROMPTS`] `= 3`).
    pub max_prompts_per_week: usize,
    /// Weekly Expected Opportunity Loss `STOP` threshold [USD/week] (default `$25.0/wk`).
    pub eol_stop_threshold_usd_per_week: f64,
}

impl Default for KitchenSensingConfig {
    fn default() -> Self {
        Self {
            max_prompts_per_week: MAX_WEEKLY_PROMPTS,
            eol_stop_threshold_usd_per_week: DEFAULT_EOL_STOP_THRESHOLD_USD_PER_WEEK,
        }
    }
}

/// One selected manual crew weigh-in / probe prompt for a T-1 station packet.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedSensingPrompt {
    /// 1-based priority rank (`1..=3`).
    pub rank: usize,
    /// Unknown identifier resolved.
    pub unknown_id: String,
    /// Dish family or subsystem.
    pub dish_family: String,
    /// Station packet destination.
    pub station_id: String,
    /// Physical measurement kind.
    pub prompt_kind: SensingPromptKind,
    /// Concise crew prompt text.
    pub prompt_text: String,
    /// Full-menu Expected Opportunity Loss before measurement [USD/wk].
    pub eol_before_usd_per_week: f64,
    /// Full-menu EVPI reduction bought by this measurement [USD/wk].
    pub evpi_reduction_usd_per_week: f64,
    /// Top-two surrogate EVPI reduction per unit labor cost.
    pub surrogate_value_per_cost: f64,
    /// Crew measurement labor cost [USD/wk].
    pub labor_cost_usd: f64,
    /// Available tropical schedule slack [minutes].
    pub schedule_slack_minutes: f64,
    /// Dimensionless slack-weighted priority score `(evpi / cost) * slack_factor`.
    pub priority_score: f64,
}

/// Reason a candidate unknown was not selected into the weekly `<= 3` prompt budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredUnknownReason {
    /// Global portfolio EOL fell below the `$25/wk` STOP threshold.
    GlobalEolStopGate,
    /// Station has insufficient `fs-tropical` schedule slack to absorb crew measurement time.
    InsufficientScheduleSlack,
    /// EVPI reduction does not exceed measurement labor cost.
    NonPositiveNetValue,
    /// Outranked by higher-EVPI prompts within the hard `<= 3/wk` cap.
    ExceedsWeeklyPromptCap,
}

impl DeferredUnknownReason {
    /// Stable snake_case wire label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GlobalEolStopGate => "global_eol_stop_gate",
            Self::InsufficientScheduleSlack => "insufficient_schedule_slack",
            Self::NonPositiveNetValue => "non_positive_net_value",
            Self::ExceedsWeeklyPromptCap => "exceeds_weekly_prompt_cap",
        }
    }
}

/// Audit record for an unselected candidate unknown.
#[derive(Clone, Debug, PartialEq)]
pub struct DeferredUnknown {
    /// Unknown identifier.
    pub unknown_id: String,
    /// Dish family or subsystem.
    pub dish_family: String,
    /// Full-menu EOL of this decision [USD/wk].
    pub eol_usd_per_week: f64,
    /// Reason this candidate was deferred.
    pub reason: DeferredUnknownReason,
}

/// Top-level weekly active sensing decision (`Act` with `1..=3` prompts or `Stop` with `0`).
#[derive(Clone, Debug, PartialEq)]
pub enum SensingPlanDecision {
    /// Emit `1..=3` highest-EVPI slack-feasible crew measurement prompts.
    Act {
        /// Number of prompts selected (`1..=3`).
        prompt_count: usize,
    },
    /// Stop — emit `0` prompts (robust decision `EOL < threshold` or no positive-value feasible prompt).
    Stop {
        /// Human-readable stop rationale.
        reason: String,
    },
}

/// Complete deterministic weekly commercial-kitchen active sensing plan.
#[derive(Clone, Debug, PartialEq)]
pub struct KitchenSensingPlan {
    /// Top-level Act / Stop decision.
    pub decision: SensingPlanDecision,
    /// Honest evidence color — ALWAYS [`Color::Estimated`].
    pub color: Color,
    /// Sum of full-menu weekly Expected Opportunity Loss across all evaluated unknowns [USD/wk].
    pub total_eol_usd_per_week: f64,
    /// Configured STOP threshold [USD/wk].
    pub stop_threshold_usd_per_week: f64,
    /// Selected manual crew prompts (GUARANTEED `len() <= 3`, empty on `Stop`).
    pub prompts: Vec<PlannedSensingPrompt>,
    /// Deferred candidates with explicit rationale.
    pub deferred: Vec<DeferredUnknown>,
}

/// Structured refusal reasons for the active sensing planner.
#[derive(Clone, Debug, PartialEq)]
pub enum KitchenSensingError {
    /// Invalid planner configuration (e.g., `max_prompts_per_week > 3` or negative threshold).
    InvalidConfig(&'static str),
    /// Invalid candidate unknown bounds or schedule slack input.
    InvalidCandidate(&'static str),
    /// Malformed `unknowns.tsv` input.
    InvalidTsv(&'static str),
    /// Law V-L16 violation: forbidden OEM brand token detected.
    OemBrandTokenDetected {
        /// Offending field.
        field: &'static str,
        /// Matched lowercase brand token.
        token: String,
    },
}

impl fmt::Display for KitchenSensingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "kitchen sensing invalid config: {msg}"),
            Self::InvalidCandidate(msg) => write!(f, "kitchen sensing invalid candidate: {msg}"),
            Self::InvalidTsv(msg) => write!(f, "kitchen sensing invalid unknowns.tsv: {msg}"),
            Self::OemBrandTokenDetected { field, token } => write!(
                f,
                "Law V-L16 OEM brand token `{token}` forbidden in field `{field}`"
            ),
        }
    }
}

impl std::error::Error for KitchenSensingError {}

fn assert_oem_clean(field: &'static str, text: &str) -> Result<(), KitchenSensingError> {
    for raw_token in text.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw_token.is_empty() {
            continue;
        }
        let lower = raw_token.to_ascii_lowercase();
        if FORBIDDEN_OEM_TOKENS.iter().any(|&oem| oem == lower) {
            return Err(KitchenSensingError::OemBrandTokenDetected {
                field,
                token: lower,
            });
        }
    }
    Ok(())
}

/// Parse a per-family `unknowns.tsv` table into validated [`UnknownBoundsRow`] records.
///
/// Expected 13 tab-separated columns (header row optional when first column is `unknown_id`):
/// `unknown_id`, `dish_family`, `station_id`, `prompt_kind`, `prompt_text`,
/// `baseline_cost_usd_wk`, `baseline_std_usd_wk`, `alt_cost_usd_wk`, `alt_std_usd_wk`,
/// `measurement_reduction`, `labor_cost_usd`, `schedule_slack_min`, `required_measurement_min`.
///
/// # Errors
/// Returns [`KitchenSensingError`] on malformed rows, non-finite numbers, or OEM tokens.
pub fn parse_unknowns_tsv(tsv: &str) -> Result<Vec<UnknownBoundsRow>, KitchenSensingError> {
    let mut rows = Vec::new();
    for raw_line in tsv.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols[0].trim() == "unknown_id" {
            continue;
        }
        if cols.len() != 13 {
            return Err(KitchenSensingError::InvalidTsv(
                "each unknowns.tsv data row must have exactly 13 tab-separated columns",
            ));
        }
        let parse_f = |idx: usize| -> Result<f64, KitchenSensingError> {
            cols[idx]
                .trim()
                .parse::<f64>()
                .map_err(|_| KitchenSensingError::InvalidTsv("invalid float in unknowns.tsv"))
        };
        let base_mean = parse_f(5)?;
        let base_std = parse_f(6)?;
        let alt_mean = parse_f(7)?;
        let alt_std = parse_f(8)?;
        let reduction = parse_f(9)?;
        let labor_cost = parse_f(10)?;
        let slack_min = parse_f(11)?;
        let req_min = parse_f(12)?;

        let row = UnknownBoundsRow {
            unknown_id: cols[0].trim().to_string(),
            dish_family: cols[1].trim().to_string(),
            station_id: cols[2].trim().to_string(),
            prompt_kind: SensingPromptKind::parse_label(cols[3])?,
            prompt_text: cols[4].trim().to_string(),
            decision_alternatives: vec![
                DesignEstimate::new(
                    "baseline_recipe",
                    base_mean,
                    Uncertainty {
                        numerical: 0.0,
                        statistical: 0.5 * base_std,
                        model: 0.866_025_403_784_438_6 * base_std,
                    },
                ),
                DesignEstimate::new(
                    "calibrated_adjustment",
                    alt_mean,
                    Uncertainty {
                        numerical: 0.0,
                        statistical: 0.5 * alt_std,
                        model: 0.866_025_403_784_438_6 * alt_std,
                    },
                ),
            ],
            target_alternative: "baseline_recipe".to_string(),
            measurement_reduction: reduction,
            labor_cost_usd: labor_cost,
            schedule_slack_minutes: slack_min,
            station_window_minutes: 60.0,
            required_measurement_minutes: req_min,
        };
        validate_candidate(&row)?;
        rows.push(row);
    }
    Ok(rows)
}

fn validate_candidate(row: &UnknownBoundsRow) -> Result<(), KitchenSensingError> {
    if row.unknown_id.trim().is_empty()
        || row.dish_family.trim().is_empty()
        || row.station_id.trim().is_empty()
        || row.prompt_text.trim().is_empty()
    {
        return Err(KitchenSensingError::InvalidCandidate(
            "unknown_id, dish_family, station_id, and prompt_text must be non-empty",
        ));
    }
    assert_oem_clean("unknown_id", &row.unknown_id)?;
    assert_oem_clean("dish_family", &row.dish_family)?;
    assert_oem_clean("station_id", &row.station_id)?;
    assert_oem_clean("prompt_text", &row.prompt_text)?;
    if row.decision_alternatives.len() < 2 {
        return Err(KitchenSensingError::InvalidCandidate(
            "each unknown requires at least 2 competing decision alternatives",
        ));
    }
    for alt in &row.decision_alternatives {
        if !alt.mean.is_finite()
            || !alt.uncertainty.numerical.is_finite()
            || !alt.uncertainty.statistical.is_finite()
            || !alt.uncertainty.model.is_finite()
            || alt.uncertainty.numerical < 0.0
            || alt.uncertainty.statistical < 0.0
            || alt.uncertainty.model < 0.0
        {
            return Err(KitchenSensingError::InvalidCandidate(
                "decision alternatives must have finite means and non-negative finite uncertainties",
            ));
        }
    }
    if !row
        .decision_alternatives
        .iter()
        .any(|d| d.name == row.target_alternative)
    {
        return Err(KitchenSensingError::InvalidCandidate(
            "target_alternative must name one of decision_alternatives",
        ));
    }
    if !row.measurement_reduction.is_finite() || !(0.0..=1.0).contains(&row.measurement_reduction) {
        return Err(KitchenSensingError::InvalidCandidate(
            "measurement_reduction must lie in [0, 1]",
        ));
    }
    if !row.labor_cost_usd.is_finite() || row.labor_cost_usd <= 0.0 {
        return Err(KitchenSensingError::InvalidCandidate(
            "labor_cost_usd must be finite and positive",
        ));
    }
    if !row.schedule_slack_minutes.is_finite() || row.schedule_slack_minutes < 0.0 {
        return Err(KitchenSensingError::InvalidCandidate(
            "schedule_slack_minutes must be finite and non-negative",
        ));
    }
    if !row.station_window_minutes.is_finite() || row.station_window_minutes <= 0.0 {
        return Err(KitchenSensingError::InvalidCandidate(
            "station_window_minutes must be finite and positive",
        ));
    }
    if !row.required_measurement_minutes.is_finite() || row.required_measurement_minutes <= 0.0 {
        return Err(KitchenSensingError::InvalidCandidate(
            "required_measurement_minutes must be finite and positive",
        ));
    }
    Ok(())
}

/// Evaluate weekly active sensing prompts combining full-menu `fs-voi` EVPI with
/// `fs-tropical` schedule slack, enforcing the hard `<= 3/wk` crew cap and the
/// `EOL < threshold` (`$25/wk`) `STOP` gate.
///
/// # Errors
/// Returns [`KitchenSensingError`] if `max_prompts_per_week > 3`, thresholds are
/// invalid, or any candidate row fails validation / Law V-L16 OEM screening.
#[allow(clippy::too_many_lines)]
pub fn plan_weekly_kitchen_sensing(
    candidates: &[UnknownBoundsRow],
    config: &KitchenSensingConfig,
) -> Result<KitchenSensingPlan, KitchenSensingError> {
    if config.max_prompts_per_week > MAX_WEEKLY_PROMPTS {
        return Err(KitchenSensingError::InvalidConfig(
            "max_prompts_per_week must not exceed MAX_WEEKLY_PROMPTS (3)",
        ));
    }
    if !config.eol_stop_threshold_usd_per_week.is_finite()
        || config.eol_stop_threshold_usd_per_week < 0.0
    {
        return Err(KitchenSensingError::InvalidConfig(
            "eol_stop_threshold_usd_per_week must be finite and non-negative",
        ));
    }
    for row in candidates {
        validate_candidate(row)?;
    }

    struct ScoredRow<'a> {
        row: &'a UnknownBoundsRow,
        eol_before: f64,
        evpi_reduction: f64,
        surrogate_vpc: f64,
        priority_score: f64,
        slack_ok: bool,
    }

    let mut total_eol = 0.0_f64;
    let mut scored = Vec::with_capacity(candidates.len());

    for row in candidates {
        let eol_before = expected_opportunity_loss(&row.decision_alternatives);
        total_eol += eol_before;

        // Identify the dominant uncertainty component of the target alternative.
        let target_dom = row
            .decision_alternatives
            .iter()
            .find(|d| d.name == row.target_alternative)
            .map_or(Component::Model, |d| d.uncertainty.dominant());
        let action_kind = match target_dom {
            Component::Model => ActionKind::Test,
            Component::Statistical => ActionKind::Sample,
            Component::Numerical => ActionKind::Simulate,
        };
        let action = Action {
            name: row.unknown_id.clone(),
            kind: action_kind,
            target_design: row.target_alternative.clone(),
            reduction: row.measurement_reduction,
            cost: row.labor_cost_usd,
        };
        let av = action_value(&row.decision_alternatives, &action);

        // Compute full multi-alternative EVPI reduction so 3+ alternative decisions are exact.
        let factor = (1.0 - row.measurement_reduction).clamp(0.0, 1.0);
        let reduced_alts: Vec<DesignEstimate> = row
            .decision_alternatives
            .iter()
            .map(|d| {
                if d.name == row.target_alternative {
                    let mut u = d.uncertainty;
                    match target_dom {
                        Component::Numerical => u.numerical *= factor,
                        Component::Statistical => u.statistical *= factor,
                        Component::Model => u.model *= factor,
                    }
                    DesignEstimate {
                        uncertainty: u,
                        ..d.clone()
                    }
                } else {
                    d.clone()
                }
            })
            .collect();
        let eol_after = expected_opportunity_loss(&reduced_alts);
        let evpi_reduction = (eol_before - eol_after).max(0.0);

        let slack_ok = row.schedule_slack_minutes >= row.required_measurement_minutes;
        let slack_ratio = (row.schedule_slack_minutes / row.station_window_minutes).clamp(0.0, 1.0);
        let slack_factor = 0.5 + 0.5 * slack_ratio;
        let priority_score = (evpi_reduction / row.labor_cost_usd) * slack_factor;

        scored.push(ScoredRow {
            row,
            eol_before,
            evpi_reduction,
            surrogate_vpc: av.value_per_cost,
            priority_score,
            slack_ok,
        });
    }

    let color = Color::Estimated {
        estimator: "frankensim-voi-kitchen-sensing:v1".to_string(),
        dispersion: total_eol,
    };

    // Global STOP gate: EOL < threshold (default $25/wk) emits ZERO prompts.
    if total_eol < config.eol_stop_threshold_usd_per_week || config.max_prompts_per_week == 0 {
        let deferred = scored
            .iter()
            .map(|s| DeferredUnknown {
                unknown_id: s.row.unknown_id.clone(),
                dish_family: s.row.dish_family.clone(),
                eol_usd_per_week: s.eol_before,
                reason: DeferredUnknownReason::GlobalEolStopGate,
            })
            .collect();
        return Ok(KitchenSensingPlan {
            decision: SensingPlanDecision::Stop {
                reason: format!(
                    "global weekly EOL ${total_eol:.2}/wk < stop threshold ${:.2}/wk; emit 0 crew prompts",
                    config.eol_stop_threshold_usd_per_week
                ),
            },
            color,
            total_eol_usd_per_week: total_eol,
            stop_threshold_usd_per_week: config.eol_stop_threshold_usd_per_week,
            prompts: Vec::new(),
            deferred,
        });
    }

    let mut eligible = Vec::new();
    let mut deferred = Vec::new();

    for item in scored {
        if !item.slack_ok {
            deferred.push(DeferredUnknown {
                unknown_id: item.row.unknown_id.clone(),
                dish_family: item.row.dish_family.clone(),
                eol_usd_per_week: item.eol_before,
                reason: DeferredUnknownReason::InsufficientScheduleSlack,
            });
        } else if item.evpi_reduction <= item.row.labor_cost_usd {
            deferred.push(DeferredUnknown {
                unknown_id: item.row.unknown_id.clone(),
                dish_family: item.row.dish_family.clone(),
                eol_usd_per_week: item.eol_before,
                reason: DeferredUnknownReason::NonPositiveNetValue,
            });
        } else {
            eligible.push(item);
        }
    }

    // Deterministic ranking: highest slack-weighted EVPI/cost, then raw EVPI, then lower cost, then id.
    eligible.sort_by(|a, b| {
        b.priority_score
            .total_cmp(&a.priority_score)
            .then_with(|| b.evpi_reduction.total_cmp(&a.evpi_reduction))
            .then_with(|| a.row.labor_cost_usd.total_cmp(&b.row.labor_cost_usd))
            .then_with(|| a.row.unknown_id.cmp(&b.row.unknown_id))
    });

    let cap = config.max_prompts_per_week.min(MAX_WEEKLY_PROMPTS);
    let mut prompts = Vec::with_capacity(cap);
    for (idx, item) in eligible.into_iter().enumerate() {
        if idx < cap {
            prompts.push(PlannedSensingPrompt {
                rank: idx + 1,
                unknown_id: item.row.unknown_id.clone(),
                dish_family: item.row.dish_family.clone(),
                station_id: item.row.station_id.clone(),
                prompt_kind: item.row.prompt_kind,
                prompt_text: item.row.prompt_text.clone(),
                eol_before_usd_per_week: item.eol_before,
                evpi_reduction_usd_per_week: item.evpi_reduction,
                surrogate_value_per_cost: item.surrogate_vpc,
                labor_cost_usd: item.row.labor_cost_usd,
                schedule_slack_minutes: item.row.schedule_slack_minutes,
                priority_score: item.priority_score,
            });
        } else {
            deferred.push(DeferredUnknown {
                unknown_id: item.row.unknown_id.clone(),
                dish_family: item.row.dish_family.clone(),
                eol_usd_per_week: item.eol_before,
                reason: DeferredUnknownReason::ExceedsWeeklyPromptCap,
            });
        }
    }

    let decision = if prompts.is_empty() {
        SensingPlanDecision::Stop {
            reason: "no positive-net-EVPI slack-feasible measurement prompts available".to_string(),
        }
    } else {
        SensingPlanDecision::Act {
            prompt_count: prompts.len(),
        }
    };

    Ok(KitchenSensingPlan {
        decision,
        color,
        total_eol_usd_per_week: total_eol,
        stop_threshold_usd_per_week: config.eol_stop_threshold_usd_per_week,
        prompts,
        deferred,
    })
}
