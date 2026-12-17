//! Adaptive Conformal Inference (ACI, Gibbs & Candès NeurIPS '21) paired with
//! an anytime-valid miscoverage betting e-process (Ramdas et al. 2023) and a
//! one-sided Page-Hinkley/CUSUM residual shift detector.
//!
//! Standard split-conformal bands lose coverage during active optimization
//! because the optimizer actively walks out-of-distribution (breaking
//! exchangeability). [`AdaptiveSurrogateGuard`] closes that gap with zero
//! external dependencies:
//! - **ACI online level update**: `alpha_{t+1} = clamp(alpha_t + gamma * (alpha - err_t), 0, 1)`
//!   automatically widens (or makes infinite) the conformal band under shift.
//! - **Anytime-valid miscoverage betting e-process**: maintains the nonnegative
//!   supermartingale `E_t = prod_{s=1}^t (1 + lambda_s (err_s - alpha))` with
//!   predictable half-Kelly bets `lambda_s`, satisfying Ville's inequality
//!   `P(exists t >= 1 : E_t >= 1/delta) <= delta` at EVERY data-dependent
//!   stopping time — no peeking penalty!
//! - **One-sided CUSUM residual magnitude guard**: flags abrupt residual
//!   blowups in a few evaluations even before binary miscoverage crosses `1/delta`.
//! - **Fail-closed decision policy**: once escalated, refuses surrogate fast-path
//!   until explicitly recalibrated from fresh truth solves.

#![forbid(unsafe_code)]

use std::collections::VecDeque;

/// Hard ceiling on rolling calibration window size.
pub const MAX_GUARD_WINDOW: usize = 256;

/// Typed refusal surface for [`AdaptiveSurrogateGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveGuardError {
    /// Invalid alpha, delta, gamma, window size, or CUSUM thresholds.
    InvalidConfig,
    /// Prediction, truth, or decision margin was nonfinite or negative where invalid.
    NonFiniteOrInvalidInput,
}

impl core::fmt::Display for AdaptiveGuardError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "adaptive surrogate guard: {self:?}")
    }
}

impl std::error::Error for AdaptiveGuardError {}

/// Explicit parameters for [`AdaptiveSurrogateGuard`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveGuardConfig {
    /// Target miscoverage rate `alpha in (0, 1)` (e.g. `0.10` for 90% coverage).
    pub target_alpha: f64,
    /// Anytime-valid false-alarm level `delta in (0, 1)` (alarm at `E_t >= 1/delta`).
    pub alarm_delta: f64,
    /// ACI step size `gamma in [0, 0.5]` (e.g. `0.05`; `0.0` freezes alpha).
    pub aci_gamma: f64,
    /// Rolling residual calibration window capacity (`1..=MAX_GUARD_WINDOW`).
    pub window_size: usize,
    /// Minimum calibration samples required before allowing surrogate fast-path.
    pub min_calibration: usize,
    /// Half-Kelly bet aggressiveness in `(0, 0.9]` for the miscoverage e-process.
    pub bet_aggressiveness: f64,
    /// CUSUM allowance slack in multiples of initial calibrated band (`> 0`).
    pub cusum_slack: f64,
    /// CUSUM alarm threshold in multiples of initial calibrated band (`> 0`).
    pub cusum_threshold: f64,
}

impl Default for AdaptiveGuardConfig {
    fn default() -> Self {
        Self {
            target_alpha: 0.10,
            alarm_delta: 0.01,
            aci_gamma: 0.05,
            window_size: 128,
            min_calibration: 16,
            bet_aggressiveness: 0.5,
            cusum_slack: 1.5,
            cusum_threshold: 6.0,
        }
    }
}

impl AdaptiveGuardConfig {
    /// Validate guard configuration bounds.
    ///
    /// # Errors
    /// Returns [`AdaptiveGuardError::InvalidConfig`] on invalid thresholds.
    pub fn validate(self) -> Result<Self, AdaptiveGuardError> {
        let all_finite = [
            self.target_alpha,
            self.alarm_delta,
            self.aci_gamma,
            self.bet_aggressiveness,
            self.cusum_slack,
            self.cusum_threshold,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !all_finite
            || !(0.0 < self.target_alpha && self.target_alpha < 1.0)
            || !(0.0 < self.alarm_delta && self.alarm_delta < 1.0)
            || !(0.0 <= self.aci_gamma && self.aci_gamma <= 0.5)
            || self.window_size == 0
            || self.window_size > MAX_GUARD_WINDOW
            || self.min_calibration == 0
            || self.min_calibration > self.window_size
            || !(0.0 < self.bet_aggressiveness && self.bet_aggressiveness <= 0.9)
            || self.cusum_slack <= 0.0
            || self.cusum_threshold <= 0.0
        {
            return Err(AdaptiveGuardError::InvalidConfig);
        }
        Ok(self)
    }
}

/// Cause of mandatory escalation to direct physics truth solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscalationReason {
    /// Calibration window has fewer than `min_calibration` residuals.
    InsufficientCalibration,
    /// Adaptive conformal band is wider than the caller's decision margin (or infinite).
    BandExceedsDecisionMargin,
    /// Anytime-valid miscoverage e-process crossed `1 / alarm_delta` (Ville bound).
    MiscoverageEProcessAlarm,
    /// One-sided CUSUM residual magnitude detector tripped.
    CusumMagnitudeShift,
}

/// Action returned by [`AdaptiveSurrogateGuard::decide`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GuardDecision {
    /// Surrogate is calibrated and its ACI interval fits inside `decision_margin`.
    UseSurrogate {
        /// Point prediction from the surrogate.
        prediction: f64,
        /// Lower bound `prediction - half_width`.
        lower: f64,
        /// Upper bound `prediction + half_width`.
        upper: f64,
        /// Current ACI symmetric half-width.
        half_width: f64,
        /// Active adaptive miscoverage level `alpha_t`.
        active_alpha: f64,
    },
    /// Escalate immediately to direct physics truth solve.
    EscalateToTruth {
        /// Causal trigger.
        reason: EscalationReason,
        /// Current log e-value of the miscoverage betting e-process.
        log_e_value: f64,
        /// Current CUSUM statistic.
        cusum_stat: f64,
    },
}

/// Diagnostic snapshot returned after recording a truth verification probe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruthProbeOutcome {
    /// Absolute prediction error `|truth - prediction|`.
    pub abs_error: f64,
    /// Whether the previous ACI band covered `truth`.
    pub covered: bool,
    /// Updated log e-value of the anytime-valid miscoverage e-process.
    pub log_e_value: f64,
    /// Updated one-sided CUSUM statistic.
    pub cusum_stat: f64,
    /// Updated ACI miscoverage level `alpha_{t+1}`.
    pub next_alpha: f64,
    /// Whether the guard is now latched in escalated-to-truth mode.
    pub escalated: bool,
    /// Escalation reason if latched.
    pub escalation_reason: Option<EscalationReason>,
}

/// Self-calibrating Adaptive Conformal + Anytime-Valid E-Process + CUSUM
/// surrogate trust-region controller.
#[derive(Debug, Clone)]
pub struct AdaptiveSurrogateGuard {
    config: AdaptiveGuardConfig,
    residuals: VecDeque<f64>,
    active_alpha: f64,
    baseline_scale: Option<f64>,
    /// Betting e-process state (log wealth, count, sum, sum_sq of binary misses).
    log_e: f64,
    e_n: u64,
    e_sum: f64,
    e_sum_sq: f64,
    /// One-sided CUSUM drift statistic.
    cusum_stat: f64,
    /// Latched escalation state (cleared only by explicit recalibration).
    escalated: Option<EscalationReason>,
}

impl AdaptiveSurrogateGuard {
    /// Construct a new guard from validated options.
    ///
    /// # Errors
    /// Returns [`AdaptiveGuardError::InvalidConfig`] on invalid config.
    pub fn new(config: AdaptiveGuardConfig) -> Result<Self, AdaptiveGuardError> {
        let config = config.validate()?;
        Ok(Self {
            config,
            residuals: VecDeque::with_capacity(config.window_size),
            active_alpha: config.target_alpha,
            baseline_scale: None,
            log_e: 0.0,
            e_n: 0,
            e_sum: 0.0,
            e_sum_sq: 0.0,
            cusum_stat: 0.0,
            escalated: None,
        })
    }

    /// Seed initial offline calibration residuals (`|y - y_hat|`) before live
    /// monitoring begins.
    ///
    /// # Errors
    /// Returns [`AdaptiveGuardError::NonFiniteOrInvalidInput`] if any residual
    /// is negative or nonfinite.
    pub fn seed_calibration(&mut self, abs_residuals: &[f64]) -> Result<(), AdaptiveGuardError> {
        if abs_residuals.iter().any(|&r| !r.is_finite() || r < 0.0) {
            return Err(AdaptiveGuardError::NonFiniteOrInvalidInput);
        }
        for &r in abs_residuals {
            if self.residuals.len() == self.config.window_size {
                self.residuals.pop_front();
            }
            self.residuals.push_back(r);
        }
        if self.residuals.len() >= self.config.min_calibration {
            let q = self.current_half_width();
            if q.is_finite() && q > 0.0 {
                self.baseline_scale = Some(q);
            } else {
                self.baseline_scale = Some(1.0e-12);
            }
        }
        Ok(())
    }

    /// Reset latched escalation, e-process wealth, CUSUM statistic, and
    /// calibration window using fresh truth residuals after a regime shift.
    ///
    /// # Errors
    /// Propagates [`AdaptiveGuardError::NonFiniteOrInvalidInput`].
    pub fn recalibrate(&mut self, fresh_abs_residuals: &[f64]) -> Result<(), AdaptiveGuardError> {
        if fresh_abs_residuals.iter().any(|&r| !r.is_finite() || r < 0.0) {
            return Err(AdaptiveGuardError::NonFiniteOrInvalidInput);
        }
        self.residuals.clear();
        self.active_alpha = self.config.target_alpha;
        self.baseline_scale = None;
        self.log_e = 0.0;
        self.e_n = 0;
        self.e_sum = 0.0;
        self.e_sum_sq = 0.0;
        self.cusum_stat = 0.0;
        self.escalated = None;
        self.seed_calibration(fresh_abs_residuals)
    }

    /// Current ACI split-conformal half-width (`f64::INFINITY` when `active_alpha`
    /// is too small for the finite sample size or calibration is insufficient).
    #[must_use]
    pub fn current_half_width(&self) -> f64 {
        let n = self.residuals.len();
        if n < self.config.min_calibration || self.active_alpha <= 0.0 {
            return f64::INFINITY;
        }
        let mut sorted: Vec<f64> = self.residuals.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = (((n + 1) as f64) * (1.0 - self.active_alpha)).ceil() as usize;
        if k == 0 {
            0.0
        } else if k > n {
            f64::INFINITY
        } else {
            sorted[k - 1]
        }
    }

    /// Current log e-value of the anytime-valid miscoverage supermartingale.
    #[must_use]
    pub fn log_e_value(&self) -> f64 {
        self.log_e
    }

    /// Current active escalation latch, if tripped.
    #[must_use]
    pub fn escalation_reason(&self) -> Option<EscalationReason> {
        self.escalated
    }

    /// Decide whether `prediction` may be used for a decision requiring accuracy
    /// margin `decision_margin >= 0`, or must escalate to a direct truth solve.
    ///
    /// # Errors
    /// Returns [`AdaptiveGuardError::NonFiniteOrInvalidInput`] on nonfinite
    /// `prediction` or negative/nonfinite `decision_margin`.
    pub fn decide(
        &self,
        prediction: f64,
        decision_margin: f64,
    ) -> Result<GuardDecision, AdaptiveGuardError> {
        if !prediction.is_finite() || !decision_margin.is_finite() || decision_margin < 0.0 {
            return Err(AdaptiveGuardError::NonFiniteOrInvalidInput);
        }
        if let Some(reason) = self.escalated {
            return Ok(GuardDecision::EscalateToTruth {
                reason,
                log_e_value: self.log_e,
                cusum_stat: self.cusum_stat,
            });
        }
        if self.residuals.len() < self.config.min_calibration {
            return Ok(GuardDecision::EscalateToTruth {
                reason: EscalationReason::InsufficientCalibration,
                log_e_value: self.log_e,
                cusum_stat: self.cusum_stat,
            });
        }
        let half_width = self.current_half_width();
        if !half_width.is_finite() || half_width > decision_margin {
            return Ok(GuardDecision::EscalateToTruth {
                reason: EscalationReason::BandExceedsDecisionMargin,
                log_e_value: self.log_e,
                cusum_stat: self.cusum_stat,
            });
        }
        Ok(GuardDecision::UseSurrogate {
            prediction,
            lower: prediction - half_width,
            upper: prediction + half_width,
            half_width,
            active_alpha: self.active_alpha,
        })
    }

    /// Observe a real physics truth check against a surrogate prediction,
    /// updating the anytime-valid miscoverage e-process, CUSUM shift monitor,
    /// ACI level `alpha_t`, and rolling residual window.
    ///
    /// # Errors
    /// Returns [`AdaptiveGuardError::NonFiniteOrInvalidInput`] on nonfinite inputs.
    pub fn observe_truth(
        &mut self,
        prediction: f64,
        truth: f64,
    ) -> Result<TruthProbeOutcome, AdaptiveGuardError> {
        if !prediction.is_finite() || !truth.is_finite() {
            return Err(AdaptiveGuardError::NonFiniteOrInvalidInput);
        }
        let abs_error = (truth - prediction).abs();
        let half_width = self.current_half_width();
        let covered = abs_error <= half_width;
        let miss = if covered { 0.0_f64 } else { 1.0_f64 };

        // 1. Predictable half-Kelly bet computed STRICTLY before observing `miss`.
        let m = self.config.target_alpha;
        let nf = self.e_n as f64;
        let mu = (self.e_sum + m) / (nf + 1.0);
        let var = ((self.e_sum_sq + m * m) / (nf + 1.0) - mu * mu).max(1.0e-4);
        let max_bet = self.config.bet_aggressiveness / m.max(1.0 - m);
        // Use a conservative minimum positive floor once empirical miss rate climbs,
        // while staying strictly predictable and in [0, max_bet].
        let raw_lambda = (mu - m) / var;
        let lambda = raw_lambda.clamp(0.0, max_bet);

        let factor = (1.0 + lambda * (miss - m)).max(1.0e-12);
        self.log_e += factor.ln();
        self.e_n = self.e_n.saturating_add(1);
        self.e_sum += miss;
        self.e_sum_sq += miss * miss;

        // 2. One-sided CUSUM on normalized residual magnitude.
        let scale = self
            .baseline_scale
            .unwrap_or_else(|| half_width.min(1.0).max(1.0e-12))
            .max(1.0e-12);
        let norm_err = abs_error / scale;
        self.cusum_stat = (self.cusum_stat + (norm_err - self.config.cusum_slack)).max(0.0);

        // 3. Check alarm thresholds (Ville bound: log E_t >= -ln(delta)).
        let ville_threshold = -self.config.alarm_delta.ln();
        if self.escalated.is_none() {
            if self.log_e >= ville_threshold {
                self.escalated = Some(EscalationReason::MiscoverageEProcessAlarm);
            } else if self.cusum_stat >= self.config.cusum_threshold {
                self.escalated = Some(EscalationReason::CusumMagnitudeShift);
            }
        }

        // 4. ACI online level update: alpha_{t+1} = clamp(alpha_t + gamma*(alpha - err_t), 0, 1).
        self.active_alpha = (self.active_alpha + self.config.aci_gamma * (m - miss)).clamp(0.0, 1.0);

        // 5. Update rolling residual window.
        if self.residuals.len() == self.config.window_size {
            self.residuals.pop_front();
        }
        self.residuals.push_back(abs_error);
        if self.baseline_scale.is_none() && self.residuals.len() >= self.config.min_calibration {
            let q = self.current_half_width();
            if q.is_finite() && q > 0.0 {
                self.baseline_scale = Some(q);
            }
        }

        Ok(TruthProbeOutcome {
            abs_error,
            covered,
            log_e_value: self.log_e,
            cusum_stat: self.cusum_stat,
            next_alpha: self.active_alpha,
            escalated: self.escalated.is_some(),
            escalation_reason: self.escalated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrated_stream_stays_active_and_below_ville_threshold() {
        let mut guard = AdaptiveSurrogateGuard::new(AdaptiveGuardConfig {
            target_alpha: 0.10,
            alarm_delta: 0.01,
            aci_gamma: 0.05,
            window_size: 100,
            min_calibration: 20,
            bet_aggressiveness: 0.5,
            cusum_slack: 2.0,
            cusum_threshold: 10.0,
        })
        .unwrap();

        // Seed 40 uniform-like calibration residuals in [0.005, 0.045].
        let seed: Vec<f64> = (0..40)
            .map(|i| 0.005 + 0.040 * ((i * 17 % 40) as f64) / 39.0)
            .collect();
        guard.seed_calibration(&seed).unwrap();

        // Stream 120 in-distribution truth checks (true miss rate ~ 5% < alpha = 10%).
        for step in 0..120 {
            let err = if step % 20 == 0 { 0.048 } else { 0.015 + 0.02 * ((step % 7) as f64) / 6.0 };
            let out = guard.observe_truth(1.0, 1.0 + err).unwrap();
            assert!(!out.escalated, "false alarm on calibrated stream at step {step}: {out:?}");
        }
        let decision = guard.decide(2.5, 0.10).unwrap();
        assert!(matches!(decision, GuardDecision::UseSurrogate { .. }));
    }

    #[test]
    fn regime_shift_triggers_fast_escalation_and_recalibration_recovers() {
        let mut guard = AdaptiveSurrogateGuard::new(AdaptiveGuardConfig {
            target_alpha: 0.10,
            alarm_delta: 0.01,
            aci_gamma: 0.05,
            window_size: 64,
            min_calibration: 16,
            bet_aggressiveness: 0.5,
            cusum_slack: 1.5,
            cusum_threshold: 6.0,
        })
        .unwrap();

        let seed: Vec<f64> = (0..32)
            .map(|i| 0.01 + 0.01 * ((i % 8) as f64) / 7.0)
            .collect();
        guard.seed_calibration(&seed).unwrap();
        assert!(matches!(
            guard.decide(1.0, 0.05).unwrap(),
            GuardDecision::UseSurrogate { .. }
        ));

        // Inject synthetic regime shift (5x error jump: optimizer walks OOD!).
        let mut detected_at = None;
        for step in 1..=25 {
            let out = guard.observe_truth(1.0, 1.12).unwrap();
            if out.escalated {
                detected_at = Some(step);
                break;
            }
        }
        assert!(
            detected_at.is_some_and(|t| t <= 10),
            "regime shift must be caught within <=10 probes, got {detected_at:?}"
        );

        // Once latched, decide() MUST refuse surrogate fast-path even for huge margin!
        assert!(matches!(
            guard.decide(1.0, 100.0).unwrap(),
            GuardDecision::EscalateToTruth { .. }
        ));

        // Explicit recalibration on fresh regime truth solves restores service cleanly.
        let fresh = vec![0.02; 20];
        guard.recalibrate(&fresh).unwrap();
        assert!(guard.escalation_reason().is_none());
        assert!(matches!(
            guard.decide(1.0, 0.05).unwrap(),
            GuardDecision::UseSurrogate { .. }
        ));
    }

    #[test]
    fn binary_miscoverage_eprocess_alarms_independently_of_cusum() {
        // Set CUSUM threshold very high so ONLY the anytime-valid miscoverage
        // betting e-process fires when miss rate jumps to 80% against alpha=10%.
        let mut guard = AdaptiveSurrogateGuard::new(AdaptiveGuardConfig {
            target_alpha: 0.10,
            alarm_delta: 0.01,
            aci_gamma: 0.0, // freeze band to isolate pure e-process alarm
            window_size: 64,
            min_calibration: 16,
            bet_aggressiveness: 0.5,
            cusum_slack: 100.0,
            cusum_threshold: 1.0e6,
        })
        .unwrap();

        guard.seed_calibration(&vec![0.02; 48]).unwrap();
        let mut fired_reason = None;
        for step in 0..40 {
            let err = if step % 5 == 0 {
                0.01
            } else {
                0.03 + 0.005 * (step as f64)
            };
            let out = guard.observe_truth(0.0, err).unwrap();
            if let Some(r) = out.escalation_reason {
                fired_reason = Some(r);
                break;
            }
        }
        assert_eq!(fired_reason, Some(EscalationReason::MiscoverageEProcessAlarm));
    }
}
