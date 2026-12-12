//! ANYTIME-VALID STOPPING (bead o5kc, Bet 5): every stochastic
//! estimate under an e-process confidence sequence — sample until the
//! CS is tight enough FOR THE DECISION AT HAND, then stop, validly,
//! automatically. Optional stopping is safe BY CONSTRUCTION (the CS
//! is valid at every stopping time), which is what lets the fragility
//! study stop itself the moment the estimate is decision-grade.

use core::fmt;
use fs_eproc::GaussianMixtureCs;

/// The stopped estimate: the point value, the anytime-valid interval
/// it stopped inside, and the samples it took to get there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnytimeEstimate {
    /// Sample mean at the stopping time.
    pub mean: f64,
    /// The confidence-sequence interval at the stop.
    pub lo: f64,
    /// Upper end.
    pub hi: f64,
    /// Samples consumed.
    pub n: u64,
    /// True iff the target half-width was reached within the cap.
    pub converged: bool,
}

/// Stopping disposition of an interruptible anytime-valid probability run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnytimeAdvanceStatus {
    /// The confidence-sequence radius reached `<= half_width`.
    Converged,
    /// Reached either the per-call allowance or the lifetime sample cap before converging.
    BudgetTruncated,
    /// Stopped on cancellation or an unfinished (`Ok(None)`) callback before observing another draw.
    Cancelled,
}

/// Result of advancing an [`AnytimeProbabilityState`] over bounded draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnytimeAdvanceOutcome {
    /// Why this advance call stopped.
    pub status: AnytimeAdvanceStatus,
    /// Number of accepted observations added during this call.
    pub draws_this_call: u64,
    /// Confidence sequence over ONLY the actually completed observations (`None` when `n == 0`).
    pub estimate: Option<AnytimeEstimate>,
}

/// Failure during an interruptible anytime-valid probability step.
#[derive(Debug, Clone, PartialEq)]
pub enum AnytimeStepError<E> {
    /// The sampler produced a non-finite value or a value outside `[0, 1]`.
    InvalidObservation(f64),
    /// The caller's sampler failed before producing an observation.
    Callback(E),
}

impl<E: fmt::Display> fmt::Display for AnytimeStepError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidObservation(x) => {
                write!(f, "probability observation must lie in [0, 1]; got {x}")
            }
            Self::Callback(e) => write!(f, "{e}"),
        }
    }
}

/// Resumable, interruptible sub-Gaussian (`sigma = 1/2`) mixture confidence
/// sequence state for bounded `[0, 1]` observations.
///
/// Unlike [`estimate_probability_anytime`], this state never synthesizes `0.0`
/// observations on cancellation or callback error, exposes `None` when zero
/// observations have completed, and replays exact observation prefixes for
/// split-run continuation.
#[derive(Debug, Clone)]
pub struct AnytimeProbabilityState {
    alpha: f64,
    half_width: f64,
    cs: GaussianMixtureCs,
    sum: f64,
    n: u64,
    converged: bool,
}

impl AnytimeProbabilityState {
    /// Create a fresh confidence-sequence accumulator.
    pub fn new(alpha: f64, half_width: f64) -> Result<Self, &'static str> {
        if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
            return Err("alpha must lie strictly in (0, 1)");
        }
        if !(half_width.is_finite() && half_width >= 0.0) {
            return Err("target half-width must be finite and non-negative");
        }
        Ok(Self {
            alpha,
            half_width,
            cs: GaussianMixtureCs::new(0.5, 1.0, alpha),
            sum: 0.0,
            n: 0,
            converged: false,
        })
    }

    /// Reconstruct exact state by replaying a previously paid-for prefix of
    /// `[0, 1]` observations in original draw order.
    pub fn from_observations(
        alpha: f64,
        half_width: f64,
        observations: &[f64],
    ) -> Result<Self, &'static str> {
        let mut state = Self::new(alpha, half_width)?;
        for &x in observations {
            state.observe(x)?;
        }
        Ok(state)
    }

    /// Configured significance level `alpha` in `(0, 1)`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Configured stopping target radius.
    #[must_use]
    pub const fn half_width(&self) -> f64 {
        self.half_width
    }

    /// Number of accepted observations accumulated so far.
    #[must_use]
    pub const fn observations_count(&self) -> u64 {
        self.n
    }

    /// True once the confidence-sequence radius has reached `<= half_width`.
    #[must_use]
    pub const fn is_converged(&self) -> bool {
        self.converged
    }

    /// Record one bounded `[0, 1]` observation without mutating state on invalid input.
    pub fn observe(&mut self, x: f64) -> Result<bool, &'static str> {
        if !(0.0..=1.0).contains(&x) {
            return Err("probability observations must lie in [0, 1]");
        }
        let next_n = self.n.checked_add(1).ok_or("observation count overflow")?;
        let next_sum = self.sum + x;
        if !next_sum.is_finite() {
            return Err("running sum overflowed");
        }
        self.cs.observe(x);
        self.n = next_n;
        self.sum = next_sum;
        if let Some((_, radius)) = self.cs.interval()
            && radius <= self.half_width
        {
            self.converged = true;
        }
        Ok(self.converged)
    }

    /// Current anytime-valid confidence sequence over completed observations
    /// only, or `None` when zero observations have been accepted.
    #[must_use]
    pub fn estimate(&self) -> Option<AnytimeEstimate> {
        if self.n == 0 {
            return None;
        }
        let (center, radius) = self.cs.interval()?;
        #[allow(clippy::cast_precision_loss)]
        let mean = self.sum / self.n as f64;
        Some(AnytimeEstimate {
            mean,
            lo: (center - radius).max(0.0),
            hi: (center + radius).min(1.0),
            n: self.n,
            converged: self.converged,
        })
    }

    /// Advance by at most `max_additional_draws` observations without exceeding
    /// `total_cap` lifetime observations. Polls `cancelled()` before every draw;
    /// returns immediately without recording any synthetic observation on
    /// cancellation (`cancelled() == true` or `Ok(None)`) or callback failure.
    pub fn advance_interruptible<F, E, C>(
        &mut self,
        max_additional_draws: u64,
        total_cap: u64,
        mut cancelled: C,
        mut sample: F,
    ) -> Result<AnytimeAdvanceOutcome, AnytimeStepError<E>>
    where
        F: FnMut(u64) -> Result<Option<f64>, E>,
        C: FnMut() -> bool,
    {
        if self.converged {
            return Ok(AnytimeAdvanceOutcome {
                status: AnytimeAdvanceStatus::Converged,
                draws_this_call: 0,
                estimate: self.estimate(),
            });
        }
        if self.n >= total_cap || max_additional_draws == 0 {
            return Ok(AnytimeAdvanceOutcome {
                status: AnytimeAdvanceStatus::BudgetTruncated,
                draws_this_call: 0,
                estimate: self.estimate(),
            });
        }
        let allowance = max_additional_draws.min(total_cap - self.n);
        let mut draws_this_call = 0_u64;
        for _ in 0..allowance {
            if cancelled() {
                return Ok(AnytimeAdvanceOutcome {
                    status: AnytimeAdvanceStatus::Cancelled,
                    draws_this_call,
                    estimate: self.estimate(),
                });
            }
            match sample(self.n) {
                Ok(None) => {
                    return Ok(AnytimeAdvanceOutcome {
                        status: AnytimeAdvanceStatus::Cancelled,
                        draws_this_call,
                        estimate: self.estimate(),
                    });
                }
                Err(err) => return Err(AnytimeStepError::Callback(err)),
                Ok(Some(x)) => {
                    if !(0.0..=1.0).contains(&x) {
                        return Err(AnytimeStepError::InvalidObservation(x));
                    }
                    let converged = self
                        .observe(x)
                        .map_err(|_| AnytimeStepError::InvalidObservation(x))?;
                    draws_this_call += 1;
                    if converged {
                        return Ok(AnytimeAdvanceOutcome {
                            status: AnytimeAdvanceStatus::Converged,
                            draws_this_call,
                            estimate: self.estimate(),
                        });
                    }
                }
            }
        }
        Ok(AnytimeAdvanceOutcome {
            status: AnytimeAdvanceStatus::BudgetTruncated,
            draws_this_call,
            estimate: self.estimate(),
        })
    }
}

/// Estimate a BOUNDED-[0,1] probability/mean with a sub-Gaussian
/// (σ = 1/2) mixture confidence sequence, stopping as soon as the CS
/// half-width is at most `half_width` (or at `max_n`). Valid at the
/// stopping time by construction — no peeking penalty.
pub fn estimate_probability_anytime(
    mut sample: impl FnMut(u64) -> f64,
    alpha: f64,
    half_width: f64,
    max_n: u64,
) -> AnytimeEstimate {
    assert!(
        half_width.is_finite() && half_width >= 0.0,
        "target half-width must be finite and non-negative"
    );
    // Bounded [0,1] variables are sub-Gaussian with sigma = 1/2
    // (Hoeffding), so the Gaussian-mixture CS applies.
    let mut cs = GaussianMixtureCs::new(0.5, 1.0, alpha);
    let mut sum = 0.0f64;
    let mut n = 0u64;
    while n < max_n {
        let x = sample(n);
        assert!(
            (0.0..=1.0).contains(&x),
            "probability observations must lie in [0,1]; got {x}"
        );
        cs.observe(x);
        sum += x;
        n += 1;
        // fs-eproc's interval() returns (CENTER, RADIUS).
        if let Some((center, radius)) = cs.interval()
            && radius <= half_width
        {
            return AnytimeEstimate {
                mean: sum / n as f64,
                lo: (center - radius).max(0.0),
                hi: (center + radius).min(1.0),
                n,
                converged: true,
            };
        }
    }
    let (center, radius) = cs.interval().unwrap_or((0.5, 0.5));
    AnytimeEstimate {
        mean: if n > 0 { sum / n as f64 } else { 0.5 },
        lo: (center - radius).max(0.0),
        hi: (center + radius).min(1.0),
        n,
        converged: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interruptible_matches_uninterrupted_and_split_resume_exactly() {
        let draws = |i: u64| if i % 3 == 0 { 0.0 } else { 1.0 };
        let direct = estimate_probability_anytime(draws, 0.05, 0.15, 256);

        let mut single = AnytimeProbabilityState::new(0.05, 0.15).unwrap();
        let out = single
            .advance_interruptible::<_, &'static str, _>(256, 256, || false, |i| Ok(Some(draws(i))))
            .unwrap();
        assert_eq!(out.status, AnytimeAdvanceStatus::Converged);
        assert_eq!(out.estimate, Some(direct));

        // Split across small chunks and reconstruct from prefix observations.
        let mut recorded = Vec::new();
        let mut st = AnytimeProbabilityState::new(0.05, 0.15).unwrap();
        loop {
            let chunk = st
                .advance_interruptible::<_, &'static str, _>(7, 256, || false, |i| {
                    let v = draws(i);
                    recorded.push(v);
                    Ok(Some(v))
                })
                .unwrap();
            if chunk.status == AnytimeAdvanceStatus::Converged {
                assert_eq!(chunk.estimate, Some(direct));
                break;
            }
            assert_eq!(chunk.status, AnytimeAdvanceStatus::BudgetTruncated);
            st = AnytimeProbabilityState::from_observations(0.05, 0.15, &recorded).unwrap();
        }
        assert_eq!(recorded.len() as u64, direct.n);
    }

    #[test]
    fn cancellation_and_errors_never_synthesize_observations() {
        // Immediate cancellation at n=0 -> None estimate, 0 draws.
        let mut st0 = AnytimeProbabilityState::new(0.05, 0.15).unwrap();
        let mut calls = 0_u64;
        let out0 = st0
            .advance_interruptible::<_, &'static str, _>(10, 10, || true, |_| {
                calls += 1;
                Ok(Some(1.0))
            })
            .unwrap();
        assert_eq!(out0.status, AnytimeAdvanceStatus::Cancelled);
        assert_eq!(out0.draws_this_call, 0);
        assert_eq!(out0.estimate, None);
        assert_eq!(calls, 0);

        // Mid-stream error at draw 3 leaves ONLY draws 0, 1, 2 (all 1.0 -> mean 1.0, n=3).
        let mut st = AnytimeProbabilityState::new(0.05, 0.15).unwrap();
        let err = st
            .advance_interruptible(
                10,
                10,
                || false,
                |i| {
                    if i < 3 {
                        Ok(Some(1.0))
                    } else {
                        Err("solver refused")
                    }
                },
            )
            .unwrap_err();
        assert_eq!(err, AnytimeStepError::Callback("solver refused"));
        let est = st.estimate().expect("3 completed draws");
        assert_eq!(est.n, 3);
        assert!((est.mean - 1.0).abs() < 1.0e-15);
        assert!(!est.converged);

        // Mid-stream Ok(None) cancellation leaves ONLY completed draws intact.
        let mut st2 = AnytimeProbabilityState::new(0.05, 0.15).unwrap();
        let out2 = st2
            .advance_interruptible::<_, &'static str, _>(
                10,
                10,
                || false,
                |i| if i < 4 { Ok(Some(1.0)) } else { Ok(None) },
            )
            .unwrap();
        assert_eq!(out2.status, AnytimeAdvanceStatus::Cancelled);
        assert_eq!(out2.draws_this_call, 4);
        let est2 = out2.estimate.expect("4 completed draws");
        assert_eq!(est2.n, 4);
        assert!((est2.mean - 1.0).abs() < 1.0e-15);
        assert!(!est2.converged);
    }
}
