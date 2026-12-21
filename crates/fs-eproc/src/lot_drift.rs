//! Multi-lot and multi-regime anytime-valid drift detection with typed
//! staleness/recalibration consequences (bead `frankensim-extreal-program-f85xj.12.8`).
//!
//! Monitors three optional-stopping-safe e-process channels per declared
//! `(lot_id, regime_id)` segment (Mondrian-style, so one drifting manufacturing
//! lot neither poisons healthy lots nor gets hidden inside pooled statistics):
//! 1. [`DriftChannelKind::PredictionResidualPit`] — sequential two-sample PIT
//!    betting pair against a frozen reference residual sample (composite finite
//!    sample slack `delta = max(1/sqrt(n_ref), 0.02)`).
//! 2. [`DriftChannelKind::InputPopulationPit`] — sequential two-sample PIT
//!    betting pair against a frozen reference input/as-built sample.
//! 3. [`DriftChannelKind::CoverageDecay`] — anytime-valid miscoverage betting
//!    e-process (`H0: miss_rate <= nominal_alpha`).
//!
//! Determinism: uses `fs_math::det::{ln, exp, sqrt}` exclusively (cross-ISA
//! bitwise deterministic, `#![forbid(unsafe_code)]`, zero `.powi`).

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use fs_math::det;

use crate::{BettingEProcess, combine_average};

/// Maximum segments tracked simultaneously in one bounded monitor suite.
pub const MAX_DRIFT_SEGMENTS: usize = 1024;

/// Maximum frozen reference samples per channel.
pub const MAX_REFERENCE_SAMPLES: usize = 16_384;

/// Drift channel monitored per `(lot_id, regime_id)` segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriftChannelKind {
    /// Prediction-residual distribution shift via PIT e-process.
    PredictionResidualPit,
    /// Input/material/as-built population shift via PIT e-process.
    InputPopulationPit,
    /// Rolling interval-coverage decay via miscoverage betting e-process.
    CoverageDecay,
}

impl DriftChannelKind {
    /// Stable lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PredictionResidualPit => "prediction-residual-pit",
            Self::InputPopulationPit => "input-population-pit",
            Self::CoverageDecay => "coverage-decay",
        }
    }
}

/// Segment key isolating each manufacturing lot and operating regime.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SegmentKey {
    /// Manufacturing lot / build batch identifier.
    pub lot_id: String,
    /// Operating-regime bucket identifier.
    pub regime_id: String,
}

impl SegmentKey {
    /// Construct a validated non-blank segment key.
    ///
    /// # Errors
    /// Returns [`LotDriftError::BlankField`] if either identifier is blank.
    pub fn try_new(
        lot_id: impl Into<String>,
        regime_id: impl Into<String>,
    ) -> Result<Self, LotDriftError> {
        let lot_id = lot_id.into();
        let regime_id = regime_id.into();
        if lot_id.trim().is_empty() {
            return Err(LotDriftError::BlankField { field: "lot_id" });
        }
        if regime_id.trim().is_empty() {
            return Err(LotDriftError::BlankField { field: "regime_id" });
        }
        Ok(Self { lot_id, regime_id })
    }
}

/// Five-state typed operational drift response (`f85xj.12.8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriftStatus {
    /// Sufficient valid samples and all channels strictly below warning threshold.
    Stable,
    /// Early-warning e-value elevation (`log_e >= warning_fraction * drift_log_threshold`).
    Warning,
    /// Anytime-valid Ville threshold crossed: calibration marked STALE and
    /// dependent claims demoted pending explicit acknowledgement and recalibration.
    Drift,
    /// Fewer than `min_samples` valid observations in this segment so far.
    InsufficientData,
    /// Sensor/stream fault (non-finite reading or consecutive missing streak
    /// exceeded policy cap); latched until explicitly acknowledged.
    SensorFault,
}

impl DriftStatus {
    /// Canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Warning => "warning",
            Self::Drift => "drift",
            Self::InsufficientData => "insufficient-data",
            Self::SensorFault => "sensor-fault",
        }
    }
}

/// Frozen policy parameters for one [`LotDriftSuite`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LotDriftConfig {
    /// Family-wise / per-channel Ville significance level `alpha` in `(0, 1)`.
    pub alpha: f64,
    /// Nominal miscoverage level `alpha_cov` in `(0, 1)` monitored by [`DriftChannelKind::CoverageDecay`].
    pub coverage_nominal_alpha: f64,
    /// Fraction of `ln(1 / alpha_eff)` in `(0, 1)` that triggers [`DriftStatus::Warning`].
    pub warning_log_fraction: f64,
    /// Minimum valid observations per segment before [`DriftStatus::Stable`] may be reported.
    pub min_samples: u64,
    /// Maximum consecutive missing (`None`) observations on a channel before [`DriftStatus::SensorFault`].
    pub max_consecutive_missing: u64,
    /// Multiplicity divisor (`>= 1`) applied to `alpha` (`alpha_eff = alpha / multiplicity_divisor`).
    pub multiplicity_divisor: usize,
}

impl Default for LotDriftConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            coverage_nominal_alpha: 0.10,
            warning_log_fraction: 0.5,
            min_samples: 8,
            max_consecutive_missing: 3,
            multiplicity_divisor: 3,
        }
    }
}

/// One timestamped observation arriving for one `(lot_id, regime_id)` segment.
///
/// Missing sensors pass `None` on the affected channel rather than fabricating
/// zero; non-finite `Some(v)` values trigger [`DriftStatus::SensorFault`].
#[derive(Debug, Clone, PartialEq)]
pub struct LotObservation {
    /// Target `(lot_id, regime_id)` segment.
    pub segment: SegmentKey,
    /// Monotonic observation timestamp in seconds (`>= last_timestamp_s`).
    pub timestamp_s: f64,
    /// Prediction residual value (`None` = missing channel sample).
    pub prediction_residual: Option<f64>,
    /// Input/material/as-built feature value (`None` = missing channel sample).
    pub input_feature: Option<f64>,
    /// Interval coverage hit (`Some(true)` = covered, `Some(false)` = missed, `None` = unavailable).
    pub interval_covered: Option<bool>,
}

/// Immutable staleness & recalibration consequence receipt emitted whenever a
/// segment crosses its anytime-valid drift threshold (`f85xj.12.8`).
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationStalenessReceipt {
    /// Affected manufacturing lot and operating regime.
    pub segment: SegmentKey,
    /// Specific channel that crossed the Ville threshold.
    pub channel: DriftChannelKind,
    /// Log e-value at detection.
    pub log_e_value: f64,
    /// Effective significance level `alpha_eff` used for the threshold.
    pub effective_alpha: f64,
    /// Valid samples consumed in this segment when drift fired.
    pub samples_at_detection: u64,
    /// Timestamp at which drift fired.
    pub detected_at_s: f64,
    /// Machine-readable demotion cause (`"drift"`).
    pub demotion_cause: &'static str,
    /// Actionable recalibration demand naming the drifted lot, regime, and channel.
    pub recalibration_demand: String,
    /// Mandatory epistemic no-claim boundary.
    pub no_claim: &'static str,
}

/// Audit receipt emitted on explicit operator acknowledgement & reset after a
/// drift or sensor-fault latch (no silent resets allowed).
#[derive(Debug, Clone, PartialEq)]
pub struct ResetAuditReceipt {
    /// Reset segment.
    pub segment: SegmentKey,
    /// Non-blank operator / workflow acknowledgement identifier.
    pub acknowledgement_id: String,
    /// Status before reset (`Drift` or `SensorFault`).
    pub prior_status: DriftStatus,
    /// Timestamp of reset.
    pub reset_at_s: f64,
    /// Number of fresh reference residual samples loaded.
    pub fresh_residual_ref_len: usize,
    /// Number of fresh reference input samples loaded.
    pub fresh_input_ref_len: usize,
}

/// Snapshot returned after observing one [`LotObservation`].
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentVerdict {
    /// Segment evaluated.
    pub segment: SegmentKey,
    /// Typed 5-state drift status.
    pub status: DriftStatus,
    /// Valid observations processed since last explicit reset.
    pub valid_samples: u64,
    /// Current two-sided log e-value on prediction residuals.
    pub residual_log_e: f64,
    /// Current two-sided log e-value on input population.
    pub input_log_e: f64,
    /// Current one-sided log e-value on coverage decay.
    pub coverage_log_e: f64,
    /// Staleness receipt when `status == Drift`.
    pub staleness_receipt: Option<CalibrationStalenessReceipt>,
    /// Sensor-fault diagnosis when `status == SensorFault`.
    pub fault_detail: Option<String>,
}

/// Fail-closed errors for [`LotDriftSuite`] configuration, ingestion, and reset.
#[derive(Debug, Clone, PartialEq)]
pub enum LotDriftError {
    /// Invalid configuration parameter.
    InvalidConfig {
        /// Parameter name.
        field: &'static str,
        /// Reason.
        detail: &'static str,
    },
    /// Blank identifier.
    BlankField {
        /// Field name.
        field: &'static str,
    },
    /// Reference sample slice was empty, oversized, or contained non-finite values.
    InvalidReference {
        /// Channel name.
        channel: &'static str,
        /// Reason.
        detail: &'static str,
    },
    /// Segment capacity exceeded or unregistered segment queried.
    SegmentError {
        /// Diagnosis.
        detail: String,
    },
    /// Out-of-order or non-finite timestamp refused without mutating monitor state.
    ClockDisorder {
        /// Segment key.
        segment: SegmentKey,
        /// Previous accepted timestamp.
        previous_s: f64,
        /// Rejected incoming timestamp.
        incoming_s: f64,
    },
}

impl fmt::Display for LotDriftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, detail } => {
                write!(f, "invalid lot-drift config `{field}`: {detail}")
            }
            Self::BlankField { field } => write!(f, "lot-drift requires non-blank `{field}`"),
            Self::InvalidReference { channel, detail } => {
                write!(f, "invalid reference sample for `{channel}`: {detail}")
            }
            Self::SegmentError { detail } => write!(f, "lot-drift segment error: {detail}"),
            Self::ClockDisorder {
                segment,
                previous_s,
                incoming_s,
            } => write!(
                f,
                "clock disorder on ({}, {}): incoming timestamp {incoming_s} < previous {previous_s}",
                segment.lot_id, segment.regime_id
            ),
        }
    }
}

impl std::error::Error for LotDriftError {}

#[derive(Debug, Clone)]
struct TwoSidedPitChannel {
    reference_sorted: Vec<f64>,
    up: BettingEProcess,
    down: BettingEProcess,
    consecutive_missing: u64,
    valid_seen: u64,
}

impl TwoSidedPitChannel {
    fn try_new(mut reference: Vec<f64>, channel: &'static str) -> Result<Self, LotDriftError> {
        if reference.is_empty() || reference.len() > MAX_REFERENCE_SAMPLES {
            return Err(LotDriftError::InvalidReference {
                channel,
                detail: "reference sample count out of range",
            });
        }
        if reference.iter().any(|v| !v.is_finite()) {
            return Err(LotDriftError::InvalidReference {
                channel,
                detail: "reference contains non-finite value",
            });
        }
        reference.sort_by(f64::total_cmp);
        let delta = (1.0 / det::sqrt(reference.len() as f64)).max(0.02);
        let null_hi = (0.5 + delta).min(0.9);
        Ok(Self {
            reference_sorted: reference,
            up: BettingEProcess::new(null_hi),
            down: BettingEProcess::new(null_hi),
            consecutive_missing: 0,
            valid_seen: 0,
        })
    }

    fn observe(&mut self, value: f64) -> f64 {
        self.consecutive_missing = 0;
        self.valid_seen = self.valid_seen.saturating_add(1);
        let below = self.reference_sorted.partition_point(|&t| t < value);
        let u = (below as f64 + 0.5) / (self.reference_sorted.len() as f64 + 1.0);
        let _ = self.up.observe(u);
        let _ = self.down.observe(1.0 - u);
        self.log_e_value()
    }

    fn log_e_value(&self) -> f64 {
        combine_average(&[self.up.log_e_value(), self.down.log_e_value()])
    }
}

#[derive(Debug, Clone)]
struct SegmentMonitor {
    residual: TwoSidedPitChannel,
    input: TwoSidedPitChannel,
    coverage: BettingEProcess,
    coverage_missing: u64,
    valid_samples: u64,
    last_timestamp_s: Option<f64>,
    latched_staleness: Option<CalibrationStalenessReceipt>,
    latched_fault: Option<String>,
}

/// Serializable/clonable pause-resume checkpoint of one [`LotDriftSuite`].
#[derive(Debug, Clone)]
pub struct LotDriftCheckpoint {
    config: LotDriftConfig,
    segments: BTreeMap<SegmentKey, SegmentMonitor>,
    resets: Vec<ResetAuditReceipt>,
}

/// Segmented multi-lot / multi-regime anytime-valid drift monitoring suite
/// (`f85xj.12.8`).
#[derive(Debug, Clone)]
pub struct LotDriftSuite {
    config: LotDriftConfig,
    segments: BTreeMap<SegmentKey, SegmentMonitor>,
    resets: Vec<ResetAuditReceipt>,
}

impl LotDriftSuite {
    /// Construct a new empty suite with validated frozen policy parameters.
    ///
    /// # Errors
    /// Returns [`LotDriftError::InvalidConfig`] on invalid thresholds.
    pub fn try_new(config: LotDriftConfig) -> Result<Self, LotDriftError> {
        if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
            return Err(LotDriftError::InvalidConfig {
                field: "alpha",
                detail: "must be finite in (0, 1)",
            });
        }
        if !config.coverage_nominal_alpha.is_finite()
            || config.coverage_nominal_alpha <= 0.0
            || config.coverage_nominal_alpha >= 1.0
        {
            return Err(LotDriftError::InvalidConfig {
                field: "coverage_nominal_alpha",
                detail: "must be finite in (0, 1)",
            });
        }
        if !config.warning_log_fraction.is_finite()
            || config.warning_log_fraction <= 0.0
            || config.warning_log_fraction >= 1.0
        {
            return Err(LotDriftError::InvalidConfig {
                field: "warning_log_fraction",
                detail: "must be finite in (0, 1)",
            });
        }
        if config.min_samples == 0 {
            return Err(LotDriftError::InvalidConfig {
                field: "min_samples",
                detail: "must be >= 1",
            });
        }
        if config.max_consecutive_missing == 0 {
            return Err(LotDriftError::InvalidConfig {
                field: "max_consecutive_missing",
                detail: "must be >= 1",
            });
        }
        if config.multiplicity_divisor == 0 {
            return Err(LotDriftError::InvalidConfig {
                field: "multiplicity_divisor",
                detail: "must be >= 1",
            });
        }
        Ok(Self {
            config,
            segments: BTreeMap::new(),
            resets: Vec::new(),
        })
    }

    /// Register one `(lot_id, regime_id)` segment with frozen reference
    /// residual and input populations.
    ///
    /// # Errors
    /// Fails closed on blank segment IDs, capacity cap, duplicate segment, or
    /// invalid reference arrays.
    pub fn register_segment(
        &mut self,
        segment: SegmentKey,
        reference_residuals: Vec<f64>,
        reference_inputs: Vec<f64>,
    ) -> Result<(), LotDriftError> {
        if self.segments.len() >= MAX_DRIFT_SEGMENTS {
            return Err(LotDriftError::SegmentError {
                detail: format!("segment cap ({MAX_DRIFT_SEGMENTS}) reached"),
            });
        }
        if self.segments.contains_key(&segment) {
            return Err(LotDriftError::SegmentError {
                detail: format!(
                    "segment ({}, {}) already registered",
                    segment.lot_id, segment.regime_id
                ),
            });
        }
        let residual = TwoSidedPitChannel::try_new(reference_residuals, "prediction_residual")?;
        let input = TwoSidedPitChannel::try_new(reference_inputs, "input_feature")?;
        let monitor = SegmentMonitor {
            residual,
            input,
            coverage: BettingEProcess::new(self.config.coverage_nominal_alpha),
            coverage_missing: 0,
            valid_samples: 0,
            last_timestamp_s: None,
            latched_staleness: None,
            latched_fault: None,
        };
        self.segments.insert(segment, monitor);
        Ok(())
    }

    /// Effective per-channel significance level after multiplicity adjustment.
    #[must_use]
    pub fn effective_alpha(&self) -> f64 {
        (self.config.alpha / (self.config.multiplicity_divisor as f64)).max(1.0e-12)
    }

    /// Ville log e-value threshold `ln(1 / alpha_eff)`.
    #[must_use]
    pub fn drift_log_threshold(&self) -> f64 {
        -det::ln(self.effective_alpha())
    }

    /// Ingest one timestamped observation into its isolated `(lot_id, regime_id)`
    /// segment and return the updated [`SegmentVerdict`].
    ///
    /// # Errors
    /// Refuses unknown segments and out-of-order / non-finite timestamps
    /// without mutating monitor state.
    pub fn observe(&mut self, obs: &LotObservation) -> Result<SegmentVerdict, LotDriftError> {
        if !obs.timestamp_s.is_finite() {
            return Err(LotDriftError::ClockDisorder {
                segment: obs.segment.clone(),
                previous_s: 0.0,
                incoming_s: obs.timestamp_s,
            });
        }
        let eff_alpha = self.effective_alpha();
        let drift_thresh = -det::ln(eff_alpha);
        let warn_thresh = self.config.warning_log_fraction * drift_thresh;
        let max_missing = self.config.max_consecutive_missing;
        let min_samples = self.config.min_samples;

        let Some(mon) = self.segments.get_mut(&obs.segment) else {
            return Err(LotDriftError::SegmentError {
                detail: format!(
                    "unregistered segment ({}, {})",
                    obs.segment.lot_id, obs.segment.regime_id
                ),
            });
        };
        if let Some(prev) = mon.last_timestamp_s
            && obs.timestamp_s < prev
        {
            return Err(LotDriftError::ClockDisorder {
                segment: obs.segment.clone(),
                previous_s: prev,
                incoming_s: obs.timestamp_s,
            });
        }
        mon.last_timestamp_s = Some(obs.timestamp_s);

        // Once latched in SensorFault or Drift, remain latched until explicit reset!
        if mon.latched_fault.is_none() && mon.latched_staleness.is_none() {
            let mut any_valid = false;
            match obs.prediction_residual {
                Some(v) if v.is_finite() => {
                    let _ = mon.residual.observe(v);
                    any_valid = true;
                }
                Some(_) => {
                    mon.latched_fault = Some(
                        "non-finite prediction_residual observation triggered SensorFault".into(),
                    );
                }
                None => {
                    mon.residual.consecutive_missing += 1;
                    if mon.residual.consecutive_missing >= max_missing {
                        mon.latched_fault = Some(format!(
                            "prediction_residual missing for {} consecutive steps (>= {max_missing})",
                            mon.residual.consecutive_missing
                        ));
                    }
                }
            }
            if mon.latched_fault.is_none() {
                match obs.input_feature {
                    Some(v) if v.is_finite() => {
                        let _ = mon.input.observe(v);
                        any_valid = true;
                    }
                    Some(_) => {
                        mon.latched_fault = Some(
                            "non-finite input_feature observation triggered SensorFault".into(),
                        );
                    }
                    None => {
                        mon.input.consecutive_missing += 1;
                        if mon.input.consecutive_missing >= max_missing {
                            mon.latched_fault = Some(format!(
                                "input_feature missing for {} consecutive steps (>= {max_missing})",
                                mon.input.consecutive_missing
                            ));
                        }
                    }
                }
            }
            if mon.latched_fault.is_none() {
                match obs.interval_covered {
                    Some(covered) => {
                        mon.coverage_missing = 0;
                        let _ = mon.coverage.observe(if covered { 0.0 } else { 1.0 });
                        any_valid = true;
                    }
                    None => {
                        mon.coverage_missing += 1;
                        if mon.coverage_missing >= max_missing {
                            mon.latched_fault = Some(format!(
                                "interval_covered missing for {} consecutive steps (>= {max_missing})",
                                mon.coverage_missing
                            ));
                        }
                    }
                }
            }
            if mon.latched_fault.is_none() && any_valid {
                mon.valid_samples = mon.valid_samples.saturating_add(1);
                let channels = [
                    (
                        DriftChannelKind::PredictionResidualPit,
                        mon.residual.log_e_value(),
                    ),
                    (DriftChannelKind::InputPopulationPit, mon.input.log_e_value()),
                    (DriftChannelKind::CoverageDecay, mon.coverage.log_e_value()),
                ];
                if let Some((ch, log_e)) = channels
                    .into_iter()
                    .filter(|(_, le)| *le >= drift_thresh)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    mon.latched_staleness = Some(CalibrationStalenessReceipt {
                        segment: obs.segment.clone(),
                        channel: ch,
                        log_e_value: log_e,
                        effective_alpha: eff_alpha,
                        samples_at_detection: mon.valid_samples,
                        detected_at_s: obs.timestamp_s,
                        demotion_cause: "drift",
                        recalibration_demand: format!(
                            "recalibrate ({}, {}) on channel `{}` (log_e={log_e:.3} >= {drift_thresh:.3})",
                            obs.segment.lot_id,
                            obs.segment.regime_id,
                            ch.as_str()
                        ),
                        no_claim: "Anytime-valid drift alarm is evidence for investigation and calibration staleness, not automatic proof of physical cause or permission to auto-update a model.",
                    });
                }
            }
        }

        let res_le = mon.residual.log_e_value();
        let inp_le = mon.input.log_e_value();
        let cov_le = mon.coverage.log_e_value();
        let max_le = res_le.max(inp_le).max(cov_le);
        let status = if mon.latched_fault.is_some() {
            DriftStatus::SensorFault
        } else if mon.latched_staleness.is_some() {
            DriftStatus::Drift
        } else if mon.valid_samples < min_samples {
            DriftStatus::InsufficientData
        } else if max_le >= warn_thresh {
            DriftStatus::Warning
        } else {
            DriftStatus::Stable
        };

        Ok(SegmentVerdict {
            segment: obs.segment.clone(),
            status,
            valid_samples: mon.valid_samples,
            residual_log_e: res_le,
            input_log_e: inp_le,
            coverage_log_e: cov_le,
            staleness_receipt: mon.latched_staleness.clone(),
            fault_detail: mon.latched_fault.clone(),
        })
    }

    /// Explicitly acknowledge a latched `Drift` or `SensorFault`, install fresh
    /// reference distributions, and record an immutable [`ResetAuditReceipt`].
    ///
    /// # Errors
    /// Refuses blank acknowledgement IDs, unknown segments, or invalid fresh references.
    pub fn acknowledge_and_reset(
        &mut self,
        segment: &SegmentKey,
        acknowledgement_id: impl Into<String>,
        reset_at_s: f64,
        fresh_residuals: Vec<f64>,
        fresh_inputs: Vec<f64>,
    ) -> Result<ResetAuditReceipt, LotDriftError> {
        let acknowledgement_id = acknowledgement_id.into();
        if acknowledgement_id.trim().is_empty() {
            return Err(LotDriftError::BlankField {
                field: "acknowledgement_id",
            });
        }
        if !reset_at_s.is_finite() {
            return Err(LotDriftError::InvalidConfig {
                field: "reset_at_s",
                detail: "must be finite",
            });
        }
        let Some(existing) = self.segments.get(segment) else {
            return Err(LotDriftError::SegmentError {
                detail: format!(
                    "unregistered segment ({}, {})",
                    segment.lot_id, segment.regime_id
                ),
            });
        };
        let prior_status = if existing.latched_fault.is_some() {
            DriftStatus::SensorFault
        } else if existing.latched_staleness.is_some() {
            DriftStatus::Drift
        } else if existing.valid_samples < self.config.min_samples {
            DriftStatus::InsufficientData
        } else {
            DriftStatus::Stable
        };

        let residual_len = fresh_residuals.len();
        let input_len = fresh_inputs.len();
        let residual = TwoSidedPitChannel::try_new(fresh_residuals, "prediction_residual")?;
        let input = TwoSidedPitChannel::try_new(fresh_inputs, "input_feature")?;

        let new_mon = SegmentMonitor {
            residual,
            input,
            coverage: BettingEProcess::new(self.config.coverage_nominal_alpha),
            coverage_missing: 0,
            valid_samples: 0,
            last_timestamp_s: Some(reset_at_s),
            latched_staleness: None,
            latched_fault: None,
        };
        self.segments.insert(segment.clone(), new_mon);
        let receipt = ResetAuditReceipt {
            segment: segment.clone(),
            acknowledgement_id,
            prior_status,
            reset_at_s,
            fresh_residual_ref_len: residual_len,
            fresh_input_ref_len: input_len,
        };
        self.resets.push(receipt.clone());
        Ok(receipt)
    }

    /// Capture an exact pause/resume checkpoint.
    #[must_use]
    pub fn checkpoint(&self) -> LotDriftCheckpoint {
        LotDriftCheckpoint {
            config: self.config,
            segments: self.segments.clone(),
            resets: self.resets.clone(),
        }
    }

    /// Restore bit-identically from a [`LotDriftCheckpoint`].
    #[must_use]
    pub fn restore(ckpt: LotDriftCheckpoint) -> Self {
        Self {
            config: ckpt.config,
            segments: ckpt.segments,
            resets: ckpt.resets,
        }
    }

    /// All currently latched staleness receipts in deterministic segment order.
    #[must_use]
    pub fn active_staleness_receipts(&self) -> Vec<CalibrationStalenessReceipt> {
        self.segments
            .values()
            .filter_map(|m| m.latched_staleness.clone())
            .collect()
    }

    /// Complete immutable reset audit history.
    #[must_use]
    pub fn reset_audit_history(&self) -> &[ResetAuditReceipt] {
        &self.resets
    }

    /// Deterministic JSON summary of all monitored segments and active staleness alarms.
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let warn_thresh = self.config.warning_log_fraction * self.drift_log_threshold();
        let mut s = String::with_capacity(512);
        let _ = write!(
            s,
            "{{\"schema\":\"frankensim.eproc.lot-drift.v1\",\"effective_alpha\":{:.17e},\"drift_log_threshold\":{:.17e},\"segments\":[",
            self.effective_alpha(),
            self.drift_log_threshold(),
        );
        for (i, (seg, mon)) in self.segments.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let r_le = mon.residual.log_e_value();
            let i_le = mon.input.log_e_value();
            let c_le = mon.coverage.log_e_value();
            let status = if mon.latched_fault.is_some() {
                DriftStatus::SensorFault
            } else if mon.latched_staleness.is_some() {
                DriftStatus::Drift
            } else if mon.valid_samples < self.config.min_samples {
                DriftStatus::InsufficientData
            } else if r_le.max(i_le).max(c_le) >= warn_thresh {
                DriftStatus::Warning
            } else {
                DriftStatus::Stable
            };
            let _ = write!(
                s,
                "{{\"lot_id\":{},\"regime_id\":{},\"status\":{},\"valid_samples\":{},\"residual_log_e\":{:.17e},\"input_log_e\":{:.17e},\"coverage_log_e\":{:.17e},\"stale\":{}}}",
                json_escape(&seg.lot_id),
                json_escape(&seg.regime_id),
                json_escape(status.as_str()),
                mon.valid_samples,
                r_le,
                i_le,
                c_le,
                mon.latched_staleness.is_some(),
            );
        }
        let _ = write!(s, "],\"reset_count\":{}}}", self.resets.len());
        s
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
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
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_uniform_grid(n: usize) -> Vec<f64> {
        (0..n).map(|i| (i as f64 + 0.5) / (n as f64)).collect()
    }

    #[test]
    fn lot_segmented_drift_catches_residual_and_coverage_shifts_without_poisoning_healthy_lot() {
        let mut suite = LotDriftSuite::try_new(LotDriftConfig::default()).expect("valid config");
        let lot_a = SegmentKey::try_new("lot-2026-Q4-A", "steady").unwrap();
        let lot_b = SegmentKey::try_new("lot-2026-Q4-B", "steady").unwrap();
        let lot_c = SegmentKey::try_new("lot-2026-Q4-C", "high-biot").unwrap();

        let ref_res = reference_uniform_grid(200);
        let ref_inp = reference_uniform_grid(200);
        suite
            .register_segment(lot_a.clone(), ref_res.clone(), ref_inp.clone())
            .unwrap();
        suite
            .register_segment(lot_b.clone(), ref_res.clone(), ref_inp.clone())
            .unwrap();
        suite
            .register_segment(lot_c.clone(), ref_res.clone(), ref_inp.clone())
            .unwrap();

        let mut last_a = None;
        let mut last_b = None;
        let mut last_c = None;

        for t in 0..80u64 {
            // Deterministic centered draw inside [0, 1] matching reference distribution.
            let u = ((t.wrapping_mul(37) % 100) as f64 + 0.5) / 100.0;
            let cov_ok = (t % 10) != 0; // exact 90% nominal coverage (10% miss).

            // Lot A: completely healthy null stream.
            last_a = Some(
                suite
                    .observe(&LotObservation {
                        segment: lot_a.clone(),
                        timestamp_s: t as f64,
                        prediction_residual: Some(u),
                        input_feature: Some(u),
                        interval_covered: Some(cov_ok),
                    })
                    .unwrap(),
            );

            // Lot B: strong residual mean shift (+0.45 above reference).
            last_b = Some(
                suite
                    .observe(&LotObservation {
                        segment: lot_b.clone(),
                        timestamp_s: t as f64,
                        prediction_residual: Some(u + 0.45),
                        input_feature: Some(u),
                        interval_covered: Some(cov_ok),
                    })
                    .unwrap(),
            );

            // Lot C: severe coverage decay (only 50% covered vs 90% nominal).
            last_c = Some(
                suite
                    .observe(&LotObservation {
                        segment: lot_c.clone(),
                        timestamp_s: t as f64,
                        prediction_residual: Some(u),
                        input_feature: Some(u),
                        interval_covered: Some(t % 2 == 0),
                    })
                    .unwrap(),
            );
        }

        let va = last_a.unwrap();
        let vb = last_b.unwrap();
        let vc = last_c.unwrap();

        assert_eq!(va.status, DriftStatus::Stable, "healthy lot A must stay Stable");
        assert!(va.staleness_receipt.is_none());

        assert_eq!(vb.status, DriftStatus::Drift, "shifted lot B must fire Drift");
        assert_eq!(
            vb.staleness_receipt.as_ref().unwrap().channel,
            DriftChannelKind::PredictionResidualPit
        );

        assert_eq!(vc.status, DriftStatus::Drift, "miscalibrated lot C must fire Drift");
        assert_eq!(
            vc.staleness_receipt.as_ref().unwrap().channel,
            DriftChannelKind::CoverageDecay
        );

        let active = suite.active_staleness_receipts();
        assert_eq!(active.len(), 2);
        assert!(active.iter().all(|r| r.demotion_cause == "drift"));
    }

    #[test]
    fn pause_resume_checkpoint_is_bit_identical_to_unbroken_stream() {
        let seg = SegmentKey::try_new("lot-1", "nominal").unwrap();
        let r = reference_uniform_grid(100);

        let mut unbroken = LotDriftSuite::try_new(LotDriftConfig::default()).unwrap();
        unbroken
            .register_segment(seg.clone(), r.clone(), r.clone())
            .unwrap();

        let mut split = LotDriftSuite::try_new(LotDriftConfig::default()).unwrap();
        split
            .register_segment(seg.clone(), r.clone(), r.clone())
            .unwrap();

        for t in 0..40u64 {
            let obs = LotObservation {
                segment: seg.clone(),
                timestamp_s: t as f64,
                prediction_residual: Some(((t * 17) % 100) as f64 / 100.0 + 0.15),
                input_feature: Some(((t * 29) % 100) as f64 / 100.0),
                interval_covered: Some(t % 5 != 0),
            };
            let _ = unbroken.observe(&obs).unwrap();
            if t == 20 {
                let ckpt = split.checkpoint();
                split = LotDriftSuite::restore(ckpt);
            }
            let _ = split.observe(&obs).unwrap();
        }

        assert_eq!(unbroken.to_canonical_json(), split.to_canonical_json());
    }

    #[test]
    fn clock_disorder_sensor_fault_insufficient_data_and_explicit_reset_audit() {
        let seg = SegmentKey::try_new("lot-2", "cold").unwrap();
        let r = reference_uniform_grid(64);
        let mut suite = LotDriftSuite::try_new(LotDriftConfig::default()).unwrap();
        suite
            .register_segment(seg.clone(), r.clone(), r.clone())
            .unwrap();

        // 1. First sample below min_samples -> InsufficientData (never falsely Stable).
        let v0 = suite
            .observe(&LotObservation {
                segment: seg.clone(),
                timestamp_s: 10.0,
                prediction_residual: Some(0.5),
                input_feature: Some(0.5),
                interval_covered: Some(true),
            })
            .unwrap();
        assert_eq!(v0.status, DriftStatus::InsufficientData);

        // 2. Clock disorder refuses without mutating state.
        let err = suite
            .observe(&LotObservation {
                segment: seg.clone(),
                timestamp_s: 9.0,
                prediction_residual: Some(0.5),
                input_feature: Some(0.5),
                interval_covered: Some(true),
            })
            .expect_err("backwards timestamp must refuse");
        assert!(matches!(err, LotDriftError::ClockDisorder { .. }));

        // 3. Consecutive missing channel streak latches SensorFault.
        let mut fault_v = None;
        for step in 1..=3 {
            fault_v = Some(
                suite
                    .observe(&LotObservation {
                        segment: seg.clone(),
                        timestamp_s: 10.0 + step as f64,
                        prediction_residual: None,
                        input_feature: Some(0.5),
                        interval_covered: Some(true),
                    })
                    .unwrap(),
            );
        }
        assert_eq!(fault_v.unwrap().status, DriftStatus::SensorFault);

        // 4. Blank acknowledgement refuses; valid acknowledgement resets with audit receipt.
        assert!(matches!(
            suite.acknowledge_and_reset(&seg, "   ", 20.0, r.clone(), r.clone()),
            Err(LotDriftError::BlankField {
                field: "acknowledgement_id"
            })
        ));
        let receipt = suite
            .acknowledge_and_reset(&seg, "ops-ack-2026-12-20", 20.0, r.clone(), r)
            .expect("explicit reset succeeds");
        assert_eq!(receipt.prior_status, DriftStatus::SensorFault);
        assert_eq!(suite.reset_audit_history().len(), 1);
    }
}
