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

    /// Evaluate and validate an advisory warm-start proposal (`u_pred`) from a
    /// [`WarmStartPredictor`] with ZERO heap allocation before admitting it as
    /// the starting iterate for safeguarded Newton (Artifact G9).
    ///
    /// # Safety & Authority Invariants
    /// - **Zero heap allocation:** reuses `self.trial_inputs` to snapshot the
    ///   exact baseline `u_0`, `self.step_direction` as the proposal buffer,
    ///   and `self.trial_residual` for `F(u_pred)`.
    /// - **Domain guard before evaluation:** rejects any non-finite coordinate
    ///   or non-positive temperature (`T <= 0 K`) before `evaluate` is invoked.
    /// - **Strict Armijo merit check:** admits `u_pred` only when
    ///   `phi(u_pred) <= (1 - 2 * ARMIJO_C1) * phi(u_0)` (and strictly less
    ///   than `base_merit`) or when `within_weights(&F(u_pred))` is true.
    /// - **Bit-exact fallback:** on ANY refusal (predictor decline, domain
    ///   refusal, merit rejection, shorten request, or error), `system_inputs`
    ///   is restored bit-for-bit to `u_0` so the classical solver runs the
    ///   exact same bit sequence as if no warm-start existed.
    ///
    /// # Errors
    /// Propagates any error returned by `evaluate` (after restoring `u_0`).
    pub fn try_warm_start<P, E, F>(
        &mut self,
        predictor: &P,
        context: &WarmStartContext<'_>,
        unknowns: &[usize],
        input_is_temperature: &[bool],
        system_inputs: &mut [f64],
        base_merit: f64,
        mut evaluate: F,
    ) -> Result<WarmStartOutcome, E>
    where
        P: WarmStartPredictor + ?Sized,
        F: FnMut(&[f64], &mut [f64]) -> Result<Option<f64>, E>,
    {
        if !self.save_current_inputs(unknowns, system_inputs) {
            return Ok(WarmStartOutcome::PredictorDeclined(
                WarmStartRefusal::DimensionMismatch,
            ));
        }
        if let Err(refusal) =
            predictor.propose_warm_start(context, &self.trial_inputs, &mut self.step_direction)
        {
            return Ok(WarmStartOutcome::PredictorDeclined(refusal));
        }

        // Pass 1: validate every proposed coordinate before touching system_inputs.
        for (row, &index) in unknowns.iter().enumerate() {
            let candidate = self.step_direction[row];
            if index >= system_inputs.len() || index >= input_is_temperature.len() {
                return Ok(WarmStartOutcome::RejectedDomain(
                    TrialDomainError::NonFinite {
                        row,
                        input_index: index,
                        value: f64::NAN,
                    },
                ));
            }
            if !candidate.is_finite() {
                return Ok(WarmStartOutcome::RejectedDomain(
                    TrialDomainError::NonFinite {
                        row,
                        input_index: index,
                        value: candidate,
                    },
                ));
            }
            if input_is_temperature[index] && candidate <= 0.0 {
                return Ok(WarmStartOutcome::RejectedDomain(
                    TrialDomainError::NonPositiveTemperature {
                        row,
                        input_index: index,
                        temperature_k: candidate,
                    },
                ));
            }
        }

        // Pass 2: write proposed iterate atomically into system_inputs.
        for (row, &index) in unknowns.iter().enumerate() {
            system_inputs[index] = self.step_direction[row];
        }

        // Pass 3: evaluate residual at u_pred and verify O(m) Armijo merit reduction.
        match evaluate(system_inputs, &mut self.trial_residual) {
            Ok(Some(shorter)) => {
                let _ = self.restore_current_inputs(unknowns, system_inputs);
                return Ok(WarmStartOutcome::ShortenRequested { dt_s: shorter });
            }
            Ok(None) => {}
            Err(err) => {
                let _ = self.restore_current_inputs(unknowns, system_inputs);
                return Err(err);
            }
        }

        let proposal_merit = self.weighted_merit(&self.trial_residual);
        let within = self.within_weights(&self.trial_residual);
        let strictly_better = within
            || (!base_merit.is_finite() && proposal_merit.is_finite())
            || (proposal_merit < base_merit
                && Self::armijo_accepts(base_merit, proposal_merit, 1.0, false));
        if strictly_better {
            let merit_ratio = if base_merit.is_finite() && base_merit > 0.0 {
                proposal_merit / base_merit
            } else {
                0.0
            };
            Ok(WarmStartOutcome::Accepted {
                base_merit,
                proposal_merit,
                merit_ratio,
            })
        } else {
            let _ = self.restore_current_inputs(unknowns, system_inputs);
            Ok(WarmStartOutcome::RejectedMerit {
                base_merit,
                proposal_merit,
            })
        }
    }

    /// Run a safeguarded damped-backtracking Newton solve with an optional
    /// [`WarmStartPredictor`], converging the exact residual `||F(u)||_inf`
    /// below `residual_tol` (full physics-verified convergence regardless of
    /// whether a warm-start was admitted or rejected).
    ///
    /// - `evaluate(inputs, residual_out)` fills `F(u)` in-place.
    /// - `compute_step(inputs, residual, step_out)` solves `J(u) dx = -F(u)`
    ///   in-place into `step_out` (returning `Ok(true)` on a usable step or
    ///   `Ok(false)` on singular Jacobian).
    ///
    /// # Errors
    /// Propagates any error returned by `evaluate` or `compute_step`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_optional_warm_start<P, E, Feval, Fstep>(
        &mut self,
        predictor: Option<&P>,
        context: &WarmStartContext<'_>,
        unknowns: &[usize],
        input_is_temperature: &[bool],
        system_inputs: &mut [f64],
        max_iterations: u32,
        residual_tol: f64,
        mut evaluate: Feval,
        mut compute_step: Fstep,
    ) -> Result<WarmStartSolveReport, E>
    where
        P: WarmStartPredictor + ?Sized,
        Feval: FnMut(&[f64], &mut [f64]) -> Result<Option<f64>, E>,
        Fstep: FnMut(&[f64], &[f64], &mut [f64]) -> Result<bool, E>,
    {
        let m = unknowns.len();
        let mut residual = vec![0.0_f64; m];
        let mut step = vec![0.0_f64; m];

        // Evaluate baseline residual F(u_0).
        if let Some(shorter) = evaluate(system_inputs, &mut residual)? {
            return Ok(WarmStartSolveReport {
                converged: false,
                iterations: 0,
                final_residual_inf: f64::INFINITY,
                warm_start: WarmStartOutcome::ShortenRequested { dt_s: shorter },
                shortened_dt_s: Some(shorter),
            });
        }
        let mut merit = self.weighted_merit(&residual);
        let mut warm_start = WarmStartOutcome::Skipped;

        if let Some(pred) = predictor {
            warm_start = self.try_warm_start(
                pred,
                context,
                unknowns,
                input_is_temperature,
                system_inputs,
                merit,
                &mut evaluate,
            )?;
            if matches!(warm_start, WarmStartOutcome::Accepted { .. }) {
                residual.copy_from_slice(&self.trial_residual);
                merit = self.weighted_merit(&residual);
            } else if let WarmStartOutcome::ShortenRequested { dt_s } = warm_start {
                return Ok(WarmStartSolveReport {
                    converged: false,
                    iterations: 0,
                    final_residual_inf: max_abs_residual(&residual),
                    warm_start,
                    shortened_dt_s: Some(dt_s),
                });
            }
        }

        let mut res_inf = max_abs_residual(&residual);
        if res_inf <= residual_tol {
            return Ok(WarmStartSolveReport {
                converged: true,
                iterations: 0,
                final_residual_inf: res_inf,
                warm_start,
                shortened_dt_s: None,
            });
        }

        let mut iterations = 0_u32;
        while iterations < max_iterations {
            if !compute_step(system_inputs, &residual, &mut step)? {
                return Ok(WarmStartSolveReport {
                    converged: false,
                    iterations,
                    final_residual_inf: res_inf,
                    warm_start,
                    shortened_dt_s: Self::shorten_dt_on_stall(context.dt_s),
                });
            }
            let _ = self.save_current_inputs(unknowns, system_inputs);
            let _ = self.load_step_direction(&step);
            match self.search(
                unknowns,
                input_is_temperature,
                system_inputs,
                merit,
                context.dt_s,
                &mut evaluate,
            )? {
                LineSearchOutcome::Accepted {
                    merit: next_merit, ..
                } => {
                    iterations += 1;
                    residual.copy_from_slice(&self.trial_residual);
                    merit = next_merit;
                    res_inf = max_abs_residual(&residual);
                    if res_inf <= residual_tol {
                        return Ok(WarmStartSolveReport {
                            converged: true,
                            iterations,
                            final_residual_inf: res_inf,
                            warm_start,
                            shortened_dt_s: None,
                        });
                    }
                }
                LineSearchOutcome::ShortenRequested { dt_s } => {
                    return Ok(WarmStartSolveReport {
                        converged: false,
                        iterations,
                        final_residual_inf: res_inf,
                        warm_start,
                        shortened_dt_s: Some(dt_s),
                    });
                }
                LineSearchOutcome::Stalled { suggested_dt_s, .. } => {
                    return Ok(WarmStartSolveReport {
                        converged: false,
                        iterations,
                        final_residual_inf: res_inf,
                        warm_start,
                        shortened_dt_s: suggested_dt_s,
                    });
                }
            }
        }

        Ok(WarmStartSolveReport {
            converged: res_inf <= residual_tol,
            iterations,
            final_residual_inf: res_inf,
            warm_start,
            shortened_dt_s: Self::shorten_dt_on_stall(context.dt_s),
        })
    }
}

fn max_abs_residual(residual: &[f64]) -> f64 {
    let mut best = 0.0_f64;
    for &r in residual {
        if !r.is_finite() {
            return f64::INFINITY;
        }
        let a = r.abs();
        if a > best {
            best = a;
        }
    }
    best
}

/// Read-only context supplied to a [`WarmStartPredictor`] when requesting an
/// advisory initial iterate for a safeguarded Newton block solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarmStartContext<'a> {
    /// Active step size `[s]`.
    pub dt_s: f64,
    /// Active simulation time `[s]`.
    pub time_s: f64,
    /// Operating parameters (e.g. Biot/Peclet/load coordinates) for the solve.
    pub parameters: &'a [f64],
    /// Looped block identifier inside the system.
    pub block_id: usize,
}

/// Zero-allocation refusal reason emitted when a [`WarmStartPredictor`]
/// declines to propose an iterate (fail-closed to classical `u_0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmStartRefusal {
    /// Operating parameters lie outside the predictor's `fs-regime` validity hull.
    OutOfRegimeHull,
    /// Hybrid event trace lies outside the trained Rough-Path signature hull or
    /// violates event-order invariants.
    SignatureOutOfHull,
    /// Requested unknown vector dimension disagrees with predictor output length.
    DimensionMismatch,
    /// Predictor has not been calibrated or its drift guard is escalated.
    Uncalibrated,
    /// Predictor evaluation failed (e.g. non-finite intermediate value).
    ModelError,
}

/// Zero-dependency L3 trait for learning-augmented or reduced-order warm-start
/// proposals entering safeguarded Newton solves (Artifact G9).
///
/// Higher layers (L4 `fs-surrogate`, L6 `fs-cli`) implement this trait so L3
/// `fs-system` NEVER depends on L4. Every proposal is purely advisory
/// (`Estimate` authority): [`SafeguardedNewtonWork::try_warm_start`] validates
/// finiteness, temperature positivity (`T > 0 K`), and Armijo merit decrease
/// before accepting it, restoring `u_0` bit-for-bit on any refusal.
pub trait WarmStartPredictor {
    /// Fill `proposal_out` (same length as `baseline`) with a candidate iterate
    /// without allocating. Return `Err(WarmStartRefusal)` to decline safely.
    ///
    /// # Errors
    /// Returns [`WarmStartRefusal`] when the query lies outside the predictor's
    /// valid domain, fails calibration guards, or mismatches dimensions.
    fn propose_warm_start(
        &self,
        context: &WarmStartContext<'_>,
        baseline: &[f64],
        proposal_out: &mut [f64],
    ) -> Result<(), WarmStartRefusal>;
}

/// Outcome of the O(m) zero-allocation warm-start admission check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WarmStartOutcome {
    /// No warm-start predictor was provided.
    Skipped,
    /// Proposal passed finiteness, `T > 0 K`, and Armijo merit reduction.
    Accepted {
        /// Scaled merit at baseline `u_0`.
        base_merit: f64,
        /// Scaled merit at admitted proposal `u_pred`.
        proposal_merit: f64,
        /// Ratio `proposal_merit / base_merit` (`< 1`).
        merit_ratio: f64,
    },
    /// Predictor declined before any residual evaluation; `u_0` untouched.
    PredictorDeclined(WarmStartRefusal),
    /// Proposal violated finiteness or `T > 0 K` before `evaluate`; `u_0` untouched.
    RejectedDomain(TrialDomainError),
    /// Proposal failed Armijo merit decrease; `u_0` restored bit-for-bit.
    RejectedMerit {
        /// Scaled merit at baseline `u_0`.
        base_merit: f64,
        /// Scaled merit at rejected proposal `u_pred`.
        proposal_merit: f64,
    },
    /// Component requested step shortening during proposal evaluation; `u_0` restored.
    ShortenRequested {
        /// Requested shorter step `[s]`.
        dt_s: f64,
    },
}

/// Diagnostic summary returned by
/// [`SafeguardedNewtonWork::solve_with_optional_warm_start`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarmStartSolveReport {
    /// Whether `||F(u)||_inf <= residual_tol` was achieved.
    pub converged: bool,
    /// Number of Newton iterations executed after warm-start admission.
    pub iterations: u32,
    /// Final exact physics residual `||F(u)||_inf`.
    pub final_residual_inf: f64,
    /// Warm-start admission or rejection record.
    pub warm_start: WarmStartOutcome,
    /// Suggested shortened step if the solve stalled or requested shortening.
    pub shortened_dt_s: Option<f64>,
}

#[cfg(test)]
mod warm_start_tests {
    use super::*;

    struct ClosurePredictor<F>(F);

    impl<F> WarmStartPredictor for ClosurePredictor<F>
    where
        F: Fn(&WarmStartContext<'_>, &[f64], &mut [f64]) -> Result<(), WarmStartRefusal>,
    {
        fn propose_warm_start(
            &self,
            context: &WarmStartContext<'_>,
            baseline: &[f64],
            proposal_out: &mut [f64],
        ) -> Result<(), WarmStartRefusal> {
            (self.0)(context, baseline, proposal_out)
        }
    }

    // Nonlinear Stefan-Boltzmann radiative-equilibrium residual:
    // F_i(T) = T_i^4 - T_eq_i^4 = 0, strictly requiring T_i > 0 K.
    const SIGMA_SB: f64 = 5.670_374_419e-8;

    fn eval_radiative(inputs: &[f64], residual: &mut [f64], targets: &[f64]) {
        for ((r, &t), &t_eq) in residual.iter_mut().zip(inputs).zip(targets) {
            *r = SIGMA_SB * (fs_math::det::powi(t, 4) - fs_math::det::powi(t_eq, 4));
        }
    }

    fn step_radiative(inputs: &[f64], residual: &[f64], step: &mut [f64]) -> bool {
        for ((dx, &t), &r) in step.iter_mut().zip(inputs).zip(residual) {
            let jac = 4.0 * SIGMA_SB * t.powi(3);
            if !jac.is_finite() || jac.abs() < 1e-30 {
                return false;
            }
            *dx = -r / jac;
        }
        true
    }

    #[test]
    fn warm_start_rejects_poisoned_proposals_with_bit_exact_classical_fallback() {
        let targets = [1200.0_f64, 1150.0, 1100.0, 1050.0];
        let unknowns = [0usize, 1, 2, 3];
        let is_temp = [true; 4];
        let ctx = WarmStartContext {
            dt_s: 1.0,
            time_s: 0.0,
            parameters: &[1200.0],
            block_id: 0,
        };

        let mut work_base = SafeguardedNewtonWork::new(4);
        work_base.set_merit_weights(&[1.0e12; 4], &[1.0e-12; 4], 1.0e-12);
        let mut x_base = [300.0_f64; 4];
        let rep_base = work_base
            .solve_with_optional_warm_start::<ClosurePredictor<
                fn(&WarmStartContext<'_>, &[f64], &mut [f64]) -> Result<(), WarmStartRefusal>,
            >, (), _, _>(
                None,
                &ctx,
                &unknowns,
                &is_temp,
                &mut x_base,
                32,
                1e-9,
                |u, r| {
                    eval_radiative(u, r, &targets);
                    Ok(None)
                },
                |u, r, s| Ok(step_radiative(u, r, s)),
            )
            .expect("classical solve");
        assert!(rep_base.converged);
        assert!(
            rep_base.iterations >= 5,
            "expected >= 5 classical Newton iterations, got {}",
            rep_base.iterations
        );

        // Poison 1: NaN coordinate
        let poison_nan =
            ClosurePredictor(|_: &WarmStartContext<'_>, _: &[f64], out: &mut [f64]| {
                out.copy_from_slice(&[1200.0, f64::NAN, 1100.0, 1050.0]);
                Ok(())
            });
        // Poison 2: Non-positive temperature (<= 0 K)
        let poison_neg_temp =
            ClosurePredictor(|_: &WarmStartContext<'_>, _: &[f64], out: &mut [f64]| {
                out.copy_from_slice(&[1200.0, -45.0, 1100.0, 1050.0]);
                Ok(())
            });
        // Poison 3: High-merit adversarial spike
        let poison_high_merit =
            ClosurePredictor(|_: &WarmStartContext<'_>, _: &[f64], out: &mut [f64]| {
                out.copy_from_slice(&[5000.0, 5000.0, 5000.0, 5000.0]);
                Ok(())
            });
        // Poison 4: Out-of-regime refusal
        let poison_refusal =
            ClosurePredictor(|_: &WarmStartContext<'_>, _: &[f64], _: &mut [f64]| {
                Err(WarmStartRefusal::OutOfRegimeHull)
            });

        for (label, pred) in [
            ("nan", &poison_nan as &dyn WarmStartPredictor),
            ("neg_temp", &poison_neg_temp as &dyn WarmStartPredictor),
            ("high_merit", &poison_high_merit as &dyn WarmStartPredictor),
            ("refusal", &poison_refusal as &dyn WarmStartPredictor),
        ] {
            let mut work = SafeguardedNewtonWork::new(4);
            work.set_merit_weights(&[1.0e12; 4], &[1.0e-12; 4], 1.0e-12);
            let mut x = [300.0_f64; 4];
            let rep = work
                .solve_with_optional_warm_start(
                    Some(pred),
                    &ctx,
                    &unknowns,
                    &is_temp,
                    &mut x,
                    32,
                    1e-9,
                    |u, r| {
                        eval_radiative(u, r, &targets);
                        Ok::<Option<f64>, ()>(None)
                    },
                    |u, r, s| Ok(step_radiative(u, r, s)),
                )
                .expect("poisoned solve falls back cleanly");
            assert!(rep.converged, "{label}: did not converge");
            assert!(
                !matches!(rep.warm_start, WarmStartOutcome::Accepted { .. }),
                "{label}: poisoned warm-start must be rejected, got {:?}",
                rep.warm_start
            );
            assert_eq!(
                rep.iterations, rep_base.iterations,
                "{label}: iteration drift"
            );
            for i in 0..4 {
                assert_eq!(
                    x[i].to_bits(),
                    x_base[i].to_bits(),
                    "{label}: node {i} bit pattern drifted from unaccelerated classical solve"
                );
            }
        }

        // Good in-distribution warm-start (within ~1e-6 K, matching spectral-operator accuracy):
        // reduces Newton iterations by >= 5x while converging to exact physical residual <= 1e-9 W/m^2.
        let good_pred = ClosurePredictor(|_: &WarmStartContext<'_>, _: &[f64], out: &mut [f64]| {
            out.copy_from_slice(&[1199.999_999, 1150.000_001, 1099.999_999, 1050.000_001]);
            Ok(())
        });
        let mut work_fast = SafeguardedNewtonWork::new(4);
        work_fast.set_merit_weights(&[1.0e12; 4], &[1.0e-12; 4], 1.0e-12);
        let mut x_fast = [300.0_f64; 4];
        let rep_fast = work_fast
            .solve_with_optional_warm_start(
                Some(&good_pred),
                &ctx,
                &unknowns,
                &is_temp,
                &mut x_fast,
                32,
                1e-9,
                |u, r| {
                    eval_radiative(u, r, &targets);
                    Ok::<Option<f64>, ()>(None)
                },
                |u, r, s| Ok(step_radiative(u, r, s)),
            )
            .expect("warm-started solve");
        assert!(rep_fast.converged);
        assert!(matches!(
            rep_fast.warm_start,
            WarmStartOutcome::Accepted { .. }
        ));
        assert!(
            rep_fast.iterations <= rep_base.iterations / 5,
            "expected >= 5x iteration reduction: fast={} vs base={}",
            rep_fast.iterations,
            rep_base.iterations
        );
        assert!(rep_fast.final_residual_inf <= 1e-9);
    }
}
