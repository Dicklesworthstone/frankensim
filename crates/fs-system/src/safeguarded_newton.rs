//! Safeguarded damped-backtracking Newton workspace and domain guards for
//! looped interface blocks in `fs-system`.
//!
//! Designed for zero per-step heap allocation: [`SafeguardedNewtonWork`] is
//! allocated once at `SystemBuilder::seal` and reused across every block solve.
//!
//! # Physics & Safety Guarantees
//! - Every candidate update `x_k + alpha * dx` is validated against finiteness
//!   and temperature positivity (`T > 0 K` on every heat-effort input)
//!   **before** any component `propose` call is invoked.
//! - Uses an overflow-safe scaled `L2` merit function
//!   `phi(x) = 0.5 * ||W^{-1} F(x)||_2^2` with Armijo sufficient-decrease
//!   backtracking (`c1 = 1e-4`, up to `8` halvings).
//! - At `alpha = 1.0`, quadratically converging smooth/affine blocks accept on
//!   the first trial with zero extra `propose` evaluations.
//! - If backtracking stalls (all damped trials violate domain bounds or fail
//!   Armijo decrease), callers receive [`shorten_dt_on_stall`] (`0.5 * dt_s`)
//!   to hook into `System::step`'s step-shortening loop without panicking or
//!   mutating accepted state.

/// Armijo sufficient-decrease constant `c1` for damped Newton line search.
///
/// For the Newton direction `dx = -J^{-1} F(x)`, the directional derivative of
/// `phi(x) = 0.5 ||W^{-1} F(x)||_2^2` along `dx` is `-2 * phi(x)`, so the
/// sufficient-decrease test is `phi(x + alpha * dx) <= (1 - 2 * c1 * alpha) * phi(x)`.
pub const ARMIJO_C1: f64 = 1.0e-4;

/// Maximum number of step halvings (`alpha = 1, 1/2, ..., 2^-12`) attempted
/// during one safeguarded Newton iteration before signalling a stall.
pub const MAX_LINE_SEARCH_BACKTRACKS: u32 = 12;

/// Why a safeguarded Newton trial input was rejected before `propose`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrialDomainError {
    /// A trial input coordinate became NaN or infinite.
    NonFinite {
        /// Row index inside the looped block's unknown vector.
        row: usize,
        /// Global system input index.
        input_index: usize,
        /// Rejected candidate value.
        value: f64,
    },
    /// A heat-effort (temperature) input became non-positive (`<= 0 K`).
    NonPositiveTemperature {
        /// Row index inside the looped block's unknown vector.
        row: usize,
        /// Global system input index.
        input_index: usize,
        /// Rejected candidate temperature [K].
        temperature_k: f64,
    },
}

/// Outcome of a safeguarded damped-backtracking line search on one Newton step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LineSearchOutcome {
    /// A damped trial `alpha` satisfied domain guards and Armijo decrease (or
    /// already landed inside every row's convergence tolerance).
    Accepted {
        /// Accepted damping factor in `(0, 1]`.
        alpha: f64,
        /// Number of halvings performed (`0` means the full Newton step passed).
        backtracks: u32,
        /// Scaled merit `0.5 * ||W^{-1} F(x + alpha * dx)||_2^2` at acceptance.
        merit: f64,
    },
    /// A component requested a shorter step during a trial evaluation.
    ShortenRequested {
        /// Requested shorter step length [s].
        dt_s: f64,
    },
    /// Line search exhausted all `MAX_LINE_SEARCH_BACKTRACKS` halvings without
    /// finding an admissible decreasing trial; caller should shorten the step.
    Stalled {
        /// Recommended shortened step length (`0.5 * dt_s`), if representable.
        suggested_dt_s: Option<f64>,
        /// Last domain refusal observed, if any trial failed before evaluation.
        last_domain_error: Option<TrialDomainError>,
    },
}

/// Pre-allocated scratch buffers for zero-allocation safeguarded Newton
/// backtracking inside a looped block (`BlockWork`).
#[derive(Debug, Clone, Default)]
pub struct SafeguardedNewtonWork {
    /// Saved iterate `x_k` at the start of the line search (length `m`).
    pub trial_inputs: Vec<f64>,
    /// Trial residual `F(x_k + alpha * dx)` during backtracking (length `m`).
    pub trial_residual: Vec<f64>,
    /// Per-row positive merit scaling weights `w_i` (length `m`).
    pub merit_weights: Vec<f64>,
    /// Newton update direction `dx = -J^{-1} F(x_k)` (length `m`).
    pub step_direction: Vec<f64>,
}

impl SafeguardedNewtonWork {
    /// Allocate workspace buffers once for a block with `unknown_count` scalar
    /// interface unknowns.
    #[must_use]
    pub fn new(unknown_count: usize) -> Self {
        Self {
            trial_inputs: vec![0.0; unknown_count],
            trial_residual: vec![0.0; unknown_count],
            merit_weights: vec![1.0; unknown_count],
            step_direction: vec![0.0; unknown_count],
        }
    }

    /// Number of scalar unknowns sized in this workspace.
    #[must_use]
    pub fn len(&self) -> usize {
        self.trial_inputs.len()
    }

    /// Whether this workspace has zero unknowns.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.trial_inputs.is_empty()
    }

    /// Snapshot the current unknown values from `system_inputs` into
    /// `self.trial_inputs` without allocating.
    ///
    /// Returns `false` if slice lengths are inconsistent.
    pub fn save_current_inputs(&mut self, unknowns: &[usize], system_inputs: &[f64]) -> bool {
        if unknowns.len() != self.trial_inputs.len() {
            return false;
        }
        for (dst, &index) in self.trial_inputs.iter_mut().zip(unknowns) {
            let Some(&value) = system_inputs.get(index) else {
                return false;
            };
            *dst = value;
        }
        true
    }

    /// Restore `self.trial_inputs` back into `system_inputs` without allocating.
    ///
    /// Returns `false` if slice lengths are inconsistent.
    pub fn restore_current_inputs(&self, unknowns: &[usize], system_inputs: &mut [f64]) -> bool {
        if unknowns.len() != self.trial_inputs.len() {
            return false;
        }
        for (&src, &index) in self.trial_inputs.iter().zip(unknowns) {
            let Some(slot) = system_inputs.get_mut(index) else {
                return false;
            };
            *slot = src;
        }
        true
    }

    /// Copy the solved Newton update `dx` into `self.step_direction` without
    /// allocating.
    ///
    /// Returns `false` if `dx.len() != self.len()`.
    pub fn load_step_direction(&mut self, dx: &[f64]) -> bool {
        if dx.len() != self.step_direction.len() {
            return false;
        }
        self.step_direction.copy_from_slice(dx);
        true
    }

    /// Populate positive per-row merit weights `w_i = max(rel_tol * scale_i + allowance_i, MIN_POSITIVE)`.
    ///
    /// Returns `false` if slice lengths mismatch.
    pub fn set_merit_weights(
        &mut self,
        scale: &[f64],
        allowance: &[f64],
        relative_tolerance: f64,
    ) -> bool {
        let m = self.merit_weights.len();
        if scale.len() != m || allowance.len() != m {
            return false;
        }
        let rel = if relative_tolerance.is_finite() && relative_tolerance >= 0.0 {
            relative_tolerance
        } else {
            0.0
        };
        for row in 0..m {
            let s = if scale[row].is_finite() {
                scale[row].abs()
            } else {
                1.0
            };
            let a = if allowance[row].is_finite() {
                allowance[row].abs()
            } else {
                0.0
            };
            let w = rel * s + a;
            self.merit_weights[row] = if w.is_finite() && w > f64::MIN_POSITIVE {
                w
            } else {
                f64::MIN_POSITIVE
            };
        }
        true
    }

    /// Overflow-safe scaled `L2` merit `0.5 * sum_i (r_i / w_i)^2`.
    ///
    /// Returns `f64::INFINITY` if any residual entry is non-finite or if
    /// `residual.len() != self.merit_weights.len()`.
    #[must_use]
    pub fn weighted_merit(&self, residual: &[f64]) -> f64 {
        if residual.len() != self.merit_weights.len() {
            return f64::INFINITY;
        }
        let mut max_scaled = 0.0_f64;
        for (&r, &w) in residual.iter().zip(&self.merit_weights) {
            if !r.is_finite() || !w.is_finite() || w <= 0.0 {
                return f64::INFINITY;
            }
            let ratio = (r / w).abs();
            if !ratio.is_finite() {
                return f64::INFINITY;
            }
            if ratio > max_scaled {
                max_scaled = ratio;
            }
        }
        if max_scaled == 0.0 {
            return 0.0;
        }
        let mut sum_sq = 0.0_f64;
        for (&r, &w) in residual.iter().zip(&self.merit_weights) {
            let normalized = (r / w).abs() / max_scaled;
            sum_sq += normalized * normalized;
        }
        0.5 * max_scaled * max_scaled * sum_sq
    }

    /// Whether every row of `residual` already satisfies `|r_i| <= w_i`.
    #[must_use]
    pub fn within_weights(&self, residual: &[f64]) -> bool {
        if residual.len() != self.merit_weights.len() {
            return false;
        }
        residual
            .iter()
            .zip(&self.merit_weights)
            .all(|(&r, &w)| r.is_finite() && w.is_finite() && w > 0.0 && r.abs() <= w)
    }

    /// Validate `x_k + alpha * dx` against finiteness and temperature
    /// positivity (`input_is_temperature[idx] => candidate > 0.0`) **before**
    /// mutating `system_inputs`.
    ///
    /// On success, writes all candidate coordinates into `system_inputs` and
    /// returns `Ok(())`. On refusal, leaves `system_inputs` untouched and
    /// returns the first [`TrialDomainError`].
    ///
    /// # Errors
    /// Returns [`TrialDomainError`] if any candidate input is non-finite or
    /// would send a heat-effort temperature input to `<= 0 K`.
    pub fn apply_damped_trial(
        &self,
        unknowns: &[usize],
        input_is_temperature: &[bool],
        alpha: f64,
        system_inputs: &mut [f64],
    ) -> Result<(), TrialDomainError> {
        if !alpha.is_finite() || alpha <= 0.0 {
            let input_index = unknowns.first().copied().unwrap_or(0);
            return Err(TrialDomainError::NonFinite {
                row: 0,
                input_index,
                value: alpha,
            });
        }
        // Pass 1: validate every coordinate before mutating any slot.
        for (row, &index) in unknowns.iter().enumerate() {
            let Some(&base) = self.trial_inputs.get(row) else {
                return Err(TrialDomainError::NonFinite {
                    row,
                    input_index: index,
                    value: f64::NAN,
                });
            };
            let Some(&delta) = self.step_direction.get(row) else {
                return Err(TrialDomainError::NonFinite {
                    row,
                    input_index: index,
                    value: f64::NAN,
                });
            };
            if index >= system_inputs.len() || index >= input_is_temperature.len() {
                return Err(TrialDomainError::NonFinite {
                    row,
                    input_index: index,
                    value: f64::NAN,
                });
            }
            let candidate = base + alpha * delta;
            if !candidate.is_finite() {
                return Err(TrialDomainError::NonFinite {
                    row,
                    input_index: index,
                    value: candidate,
                });
            }
            if input_is_temperature[index] && candidate <= 0.0 {
                return Err(TrialDomainError::NonPositiveTemperature {
                    row,
                    input_index: index,
                    temperature_k: candidate,
                });
            }
        }
        // Pass 2: all coordinates passed domain guards; write atomically.
        for (row, &index) in unknowns.iter().enumerate() {
            system_inputs[index] = self.trial_inputs[row] + alpha * self.step_direction[row];
        }
        Ok(())
    }

    /// Armijo sufficient-decrease test for a Newton step `dx = -J^{-1} F(x)`.
    ///
    /// Also accepts if `base_merit` was non-finite and `trial_merit` is finite,
    /// or if `within_weights` is already true (every residual row lies inside
    /// its own convergence tolerance).
    #[must_use]
    pub fn armijo_accepts(
        base_merit: f64,
        trial_merit: f64,
        alpha: f64,
        within_weights: bool,
    ) -> bool {
        if !trial_merit.is_finite() {
            return false;
        }
        if within_weights {
            return true;
        }
        if !base_merit.is_finite() {
            return true;
        }
        let factor = (1.0 - 2.0 * ARMIJO_C1 * alpha).max(0.0);
        trial_merit <= factor * base_merit
    }

    /// Compute the shortened step `0.5 * dt_s` when safeguarded line search
    /// stalls, returning `None` if `dt_s` or its half is non-positive,
    /// non-finite, or subnormal (underflowing below `f64::MIN_POSITIVE`).
    #[must_use]
    pub fn shorten_dt_on_stall(dt_s: f64) -> Option<f64> {
        if !(dt_s.is_normal() && dt_s > 0.0) {
            return None;
        }
        let half = 0.5 * dt_s;
        if half.is_normal() && half > 0.0 && half < dt_s {
            Some(half)
        } else {
            None
        }
    }

    /// Run one zero-allocation Armijo backtracking line search from the saved
    /// iterate `self.trial_inputs` along `self.step_direction`.
    ///
    /// `evaluate` is invoked **only** after `apply_damped_trial` confirms every
    /// coordinate is finite and every temperature input is strictly positive
    /// (`> 0 K`). `evaluate` fills `trial_residual` in-place and returns:
    /// - `Ok(None)` when the trial residual was computed;
    /// - `Ok(Some(shorter_dt))` when a component asked to shorten the step;
    /// - `Err(e)` when an owner or cancellation error occurred.
    ///
    /// On stall, `system_inputs` is restored to `self.trial_inputs`.
    ///
    /// # Errors
    /// Propagates any error returned by `evaluate`.
    pub fn search<E, F>(
        &mut self,
        unknowns: &[usize],
        input_is_temperature: &[bool],
        system_inputs: &mut [f64],
        base_merit: f64,
        dt_s: f64,
        mut evaluate: F,
    ) -> Result<LineSearchOutcome, E>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<Option<f64>, E>,
    {
        let mut alpha = 1.0_f64;
        let mut last_domain_error = None;
        for backtracks in 0..=MAX_LINE_SEARCH_BACKTRACKS {
            match self.apply_damped_trial(unknowns, input_is_temperature, alpha, system_inputs) {
                Ok(()) => {}
                Err(err) => {
                    last_domain_error = Some(err);
                    alpha *= 0.5;
                    continue;
                }
            }
            match evaluate(system_inputs, &mut self.trial_residual) {
                Ok(Some(shorter)) => {
                    let _ = self.restore_current_inputs(unknowns, system_inputs);
                    return Ok(LineSearchOutcome::ShortenRequested { dt_s: shorter });
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = self.restore_current_inputs(unknowns, system_inputs);
                    return Err(err);
                }
            }
            let trial_merit = self.weighted_merit(&self.trial_residual);
            let within = self.within_weights(&self.trial_residual);
            if Self::armijo_accepts(base_merit, trial_merit, alpha, within) {
                return Ok(LineSearchOutcome::Accepted {
                    alpha,
                    backtracks,
                    merit: trial_merit,
                });
            }
            alpha *= 0.5;
        }
        let _ = self.restore_current_inputs(unknowns, system_inputs);
        Ok(LineSearchOutcome::Stalled {
            suggested_dt_s: Self::shorten_dt_on_stall(dt_s),
            last_domain_error,
        })
    }
}
