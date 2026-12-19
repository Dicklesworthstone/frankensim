//! Prepared version of the canonical Gonzalez discrete-gradient step.
//!
//! Storage, operators, discrete-gradient formula and energy accounting are the
//! same as the reference path. Only scratch ownership and linear factorization
//! traversal change. No polynomial truncation, fast-math authority or linearized
//! replacement of nonlinear storage is introduced here.
use crate::{NEWTON_MAX, PhsError, PortHamiltonian, discrete_gradient_into_prefix_unchecked};
use crate::{
    NewtonSite, SolveBudget, SolveCertificate, admit_default_newton_iterate, admit_newton_iterate,
};
use fs_la::LuWorkspace;
mod structure;
mod analytic;
mod condensed;
mod dissipation;
mod relaxation;
mod backtrack;
use dissipation::Dissipation;
pub use dissipation::NonlinearPortPower;
use structure::FlowPattern;

/// Scalar ledger from a prepared step; state and port output use caller buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedStepRecord {
    /// Actual change in Hamiltonian [J].
    pub delta_h: f64,
    /// `dt * (dg^T R dg + dg^T D + nonlinear_supplied_power)` [J].
    /// Nonlinear loss/supply are zero on the original ordinary stepping APIs;
    /// passive nonlinear calls retain `nonlinear_supplied_power = 0`.
    pub dissipated: f64,
    /// Linear port work plus any declared nonlinear supplied work [J].
    pub supplied: f64,
    /// Number of Newton updates performed.
    pub newton_iters: usize,
    /// Infinity norm of the accepted equation residual.
    pub solver_residual: f64,
    /// Explicit algebraic admission; absent only on manually assembled records.
    pub solver_certificate: Option<SolveCertificate>,
}

impl PreparedStepRecord {
    /// Equation-balance diagnostic, not an independent structural passivity proof.
    #[must_use]
    pub fn balance_residual(&self) -> f64 { self.delta_h + self.dissipated - self.supplied }

    /// Independent supply-rate defect, subject to the disclosed solver residual.
    #[must_use]
    pub fn supply_defect(&self) -> f64 { self.delta_h - self.supplied }
}

/// Refusal from cooperative prepared stepping. Neither output is published.
#[derive(Debug, Clone, PartialEq)]
pub enum PreparedStepError {
    /// The caller requested cancellation at a solver boundary.
    Cancelled,
    /// The numerical owner refused the candidate.
    Solver(PhsError),
}

impl From<PhsError> for PreparedStepError {
    fn from(error: PhsError) -> Self { Self::Solver(error) }
}

impl core::fmt::Display for PreparedStepError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("prepared step cancelled"),
            Self::Solver(error) => core::fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for PreparedStepError {}

/// Reusable implicit-step scratch with transactional, caller-owned outputs.
///
/// Construction allocates. Successful or failed [`Self::step_into`] calls do not
/// allocate in the solver itself. That guarantee is conditional on the supplied
/// [`crate::Storage`] callbacks not allocating. Storage must be read-only during
/// a trial; material history belongs at the caller's accepted-step boundary.
///
/// Newton uses an available source-owned end-state Jacobian, otherwise central
/// differences or an explicitly supplied analytic storage tangent. Nonlinear
/// dissipation without its tangent retains finite-difference probes.
/// Analytic callers may opt into exact independent-pair condensation with the
/// complete Gonzalez correction; unsuitable layouts retain full dense LU.
/// Neither mode is a hard-real-time performance certificate. The LU traversal is unblocked and may differ from
/// [`crate::step`] by floating-point roundoff. Both paths use the same source-owned
/// or Gonzalez kernel. Exact nonzero J-R dependency rows are retained across Newton probes;
/// they are refreshed from the current operators before every step. No numerical
/// threshold drops couplings. The full Jacobian is retained for admission and
/// dense fallback; condensation reduces factorization work, not state dimension.
/// The integration equation is unchanged; shared certificates now govern final
/// algebraic admission, including the computed default roundoff allowance.
#[derive(Debug)]
pub struct StepWorkspace {
    n: usize,
    m: usize,
    max_iterations: usize,
    solve_budget: Option<SolveBudget>,
    backtracking_halvings: u8,
    backtracking_work: (usize, usize),
    x: Vec<f64>,
    best: Vec<f64>,
    trial: Vec<f64>,
    midpoint: Vec<f64>,
    effort: Vec<f64>,
    effort_valid: bool,
    nonlinear_loss: Vec<f64>,
    nonlinear_power: NonlinearPortPower,
    nonlinear_effort: Vec<f64>,
    residual: Vec<f64>,
    plus: Vec<f64>,
    minus: Vec<f64>,
    forcing: Vec<f64>,
    delta: Vec<f64>,
    jacobian: Vec<f64>,
    clean_jacobian_columns: Option<std::ops::Range<usize>>,
    output: Vec<f64>,
    lu: LuWorkspace,
    flow: FlowPattern,
    condensation: Option<condensed::Condensation>,
    linear_solves: (usize, usize),
    port_schur_solves: usize,
    jacobian_flow_products: usize,
}

fn dimensions(what: &'static str) -> PhsError { PhsError::Dimension { what } }

fn norm(values: &[f64]) -> Result<f64, PhsError> {
    let mut result = 0.0_f64;
    for &value in values {
        if !value.is_finite() { return Err(dimensions("nonfinite prepared-step value")); }
        result = result.max(value.abs());
    }
    Ok(result)
}

fn zeroed(len: usize) -> Result<Vec<f64>, PhsError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| dimensions("prepared workspace capacity"))?;
    values.resize(len, 0.0);
    Ok(values)
}

struct ResidualEvaluation {
    norm: f64,
    evaluated_path: crate::newton::EvaluatedDiscreteGradient,
}

#[allow(clippy::too_many_arguments)]// one residual with explicitly borrowed scratch
fn residual_into(sys: &PortHamiltonian, x0: &[f64], x: &[f64], gu: &[f64],
    dt: f64, pattern: &FlowPattern, midpoint: &mut [f64], effort: &mut [f64], out: &mut [f64],
    dissipation: Option<Dissipation<'_>>, nonlinear_loss: &mut [f64], nonlinear_power: &mut NonlinearPortPower)
    -> Result<ResidualEvaluation, PhsError>
{
    norm(x)?;
    let evaluated_path = discrete_gradient_into_prefix_unchecked(
        sys.storage.as_ref(), x0, x, midpoint, effort, x0.len(),
    );
    norm(effort)?;
    *nonlinear_power = if let Some(port) = dissipation {
        port.evaluate(midpoint, effort, nonlinear_loss)?
    } else { NonlinearPortPower::default() };
    for (row, value) in out.iter_mut().enumerate() {
        let mut flow = 0.0;
        for &col in pattern.row(row) {
            flow += (sys.j[row * sys.n + col] - sys.r[row * sys.n + col]) * effort[col];
        }
        if dissipation.is_some() { flow -= nonlinear_loss[row]; }
        *value = x[row] - x0[row] - dt * (flow + gu[row]);
    }
    Ok(ResidualEvaluation {
        norm: norm(out)?,
        evaluated_path,
    })
}

impl StepWorkspace {
    /// Prepare for systems of this fixed state and port dimension.
    /// Operators are read from `sys` at each call, never cached across models.
    ///
    /// # Errors
    /// Refuses unrepresentable dimensions, malformed raw structure or capacity failure.
    pub fn new(sys: &PortHamiltonian) -> Result<Self, PhsError> {
        let n = sys.n;
        let m = sys.m;
        let square = n.checked_mul(n).ok_or_else(|| dimensions("workspace state extent"))?;
        let ports = n.checked_mul(m).ok_or_else(|| dimensions("workspace port extent"))?;
        if sys.j.len() != square || sys.r.len() != square || sys.g.len() != ports {
            return Err(dimensions("prepared J/R/G sizes"));
        }
        Ok(Self {
            n, m, max_iterations: NEWTON_MAX, solve_budget: None,
            backtracking_halvings: 0, backtracking_work: (0, 0),
            x: zeroed(n)?, best: zeroed(n)?, trial: zeroed(n)?,
            midpoint: zeroed(n)?, effort: zeroed(n)?, effort_valid: false, residual: zeroed(n)?,
            nonlinear_loss: zeroed(n)?, nonlinear_power: NonlinearPortPower::default(), nonlinear_effort: zeroed(n)?,
            plus: zeroed(n)?, minus: zeroed(n)?, forcing: zeroed(n)?,
            delta: zeroed(n)?, jacobian: zeroed(square)?, clean_jacobian_columns: None,
            output: zeroed(m)?,
            lu: LuWorkspace::new(n).map_err(|_| dimensions("prepared LU capacity"))?,
            flow: FlowPattern::new(n)?,
            condensation: None, linear_solves: (0, 0), port_schur_solves: 0, jacobian_flow_products: 0,
        })
    }

    /// Opt into exact elimination of independent state pairs during analytic Newton.
    ///
    /// All other coordinates, plus the full Gonzalez rank-one correction, stay
    /// in a dense border. The actual Jacobian's pair-block sparsity is checked
    /// on EVERY update, without a numerical zero threshold. Unexpected coupling,
    /// singular leaf blocks or failed backward error use the original full LU
    /// on the same matrix, never an approximate equation. Finite-difference calls
    /// ignore this plan. Empty selection disables it. Preparation allocates;
    /// stepping does not allocate in this solver or the elimination workspace.
    ///
    /// # Errors
    /// Repeated/out-of-range coordinates, unrepresentable extent, or allocation
    /// failure. A refused replacement leaves the previous plan intact.
    pub fn set_condensed_pairs(&mut self, pairs: &[[usize; 2]]) -> Result<(), PhsError> {
        let next=if pairs.is_empty() { None }
            else { Some(condensed::Condensation::new(self.n,pairs)?) };
        self.flow.set_column_traversal(next.is_some())?;
        self.condensation=next;
        Ok(())
    }

    /// Planned dense border size, including the scalar Gonzalez correction.
    /// This is an algebraic work dimension, not a real-time performance claim.
    #[must_use]
    pub fn condensed_dimension(&self) -> Option<usize> {
        self.condensation.as_ref().map(condensed::Condensation::dimension)
    }

    /// (Condensed solves, full dense solves) attempted in the most recent call.
    /// Full solves include safe fallbacks from an unsuitable elimination plan.
    #[must_use]
    pub fn linear_solve_counts(&self) -> (usize, usize) { self.linear_solves }

    /// Condensed Newton solves accepted by the matrix-free port action in the
    /// most recent step call. This is a subset of the first linear-solve count.
    #[must_use]
    pub fn port_schur_solve_count(&self) -> usize { self.port_schur_solves }

    /// Scalar J-R products used in analytic Jacobian assembly during the most
    /// recent solver call, including rejected Newton attempts. Excludes Hessian
    /// work, residuals, LU and finite-difference probes; saturates at usize::MAX.
    /// This is a work count, not an elapsed-time or real-time qualification.
    pub fn jacobian_flow_product_count(&self) -> usize { self.jacobian_flow_products }

    /// Complete Gonzalez effort used by the most recent successful step.
    ///
    /// This is the same vector used in the state equation, port output and
    /// dissipation ledger, including the nonlinear storage correction. It is
    /// neither the endpoint gradient nor merely the midpoint gradient. Physical
    /// consumers can attribute existing resistance work without reconstructing
    /// another force law or allocating another gradient buffer.
    ///
    /// Returns None before the first success and after ANY unsuccessful step
    /// attempt, including cancellation or invalid input. The borrowed view adds
    /// no allocation and remains valid only until another mutable workspace call.
    /// Numerical success does not replace the consumer's physical acceptance gate.
    #[must_use]
    pub fn last_step_discrete_effort(&self) -> Option<&[f64]> {
        self.effort_valid.then_some(self.effort.as_slice())
    }

    /// Set a bounded Newton-update budget (at most the reference path's budget).
    /// Zero permits only a state already satisfying the step equation.
    ///
    /// # Errors
    /// Refuses budgets above the canonical reference maximum.
    pub fn set_iteration_limit(&mut self, limit: usize) -> Result<(), PhsError> {
        if limit > NEWTON_MAX { return Err(dimensions("prepared Newton budget")); }
        self.max_iterations = limit;
        if let Some(budget) = &mut self.solve_budget {
            budget.max_iterations = limit;
        }
        Ok(())
    }

    /// Declare absolute/relative ceilings. Unlike the default API, an explicit
    /// budget below the evaluated rounding floor refuses instead of being raised.
    ///
    /// # Errors
    /// Invalid tolerances or a Newton-update cap above the reference maximum.
    pub fn set_solve_budget(&mut self, budget: SolveBudget) -> Result<(), PhsError> {
        let budget = budget.validate()?;
        self.max_iterations = budget.max_iterations;
        self.solve_budget = Some(budget);
        Ok(())
    }

    fn constitutive_rows(
        &self,
        sys: &PortHamiltonian,
        x0: &[f64],
        dt: f64,
        iterations: usize,
        stagnant: usize,
        nonlinear_dissipation: bool,
    ) -> Result<Option<crate::newton::ConstitutiveRows>, PhsError> {
        crate::newton::constitutive_row_certificate(
            sys.storage.as_ref(),
            x0,
            &self.x,
            &self.midpoint,
            &self.effort,
            &sys.j,
            &sys.r,
            &self.forcing,
            dt,
            if nonlinear_dissipation {
                &self.nonlinear_loss
            } else {
                &[]
            },
            &self.residual,
            self.solve_budget.unwrap_or_default(),
            NewtonSite::Prepared,
            iterations,
            stagnant,
            self.solve_budget.is_none(),
        )
    }

    #[allow(clippy::too_many_arguments)] // assess this candidate under its actual scope
    fn certify(
        &self,
        sys: &PortHamiltonian,
        x0: &[f64],
        dt: f64,
        residual: f64,
        scale: f64,
        iterations: usize,
        stagnant: usize,
        nonlinear_dissipation: bool,
        evaluated_path: crate::newton::EvaluatedDiscreteGradient,
    ) -> Result<SolveCertificate, PhsError> {
        // A large independent coordinate cannot certify a small storage row.
        // Keep the existing global diagnostic, but require BOTH admissions.
        if let Some(c) = self
            .constitutive_rows(sys, x0, dt, iterations, stagnant, nonlinear_dissipation)?
            .and_then(|rows| rows.certificate)
        {
            if self.solve_budget.is_some() {
                admit_newton_iterate(c)?;
            } else {
                admit_default_newton_iterate(c)?;
            }
        }
        let floor = crate::newton::residual_rounding_floor_for_path(
            sys.storage.as_ref(),
            x0,
            &self.x,
            &self.effort,
            &sys.j,
            &sys.r,
            &self.forcing,
            dt,
            self.n,
            if nonlinear_dissipation { &self.nonlinear_loss } else { &[] },
            self.flow.magnitude_support(),
            Some(evaluated_path),
        );
        let c = self.solve_budget.unwrap_or_default().certificate(
            NewtonSite::Prepared,
            residual,
            scale,
            floor,
            iterations,
            stagnant,
        );
        if self.solve_budget.is_some() {
            admit_newton_iterate(c)
        } else {
            admit_default_newton_iterate(c.with_rounding_allowance())
        }
    }

    /// Solve one held-input step, publishing `x_next` and `y` only on success.
    ///
    /// `y` is the discrete-gradient port output, NOT the endpoint gradient.
    /// Physical callers must still apply their independent energy and validity
    /// gates before making the candidate state authoritative. This routine has
    /// no simulation clock; `dt` is a physical duration, not a time accumulator.
    ///
    /// # Errors
    /// Rejects mismatched lengths, invalid duration, nonfinite data/intermediates,
    /// singular Newton systems and exhausted Newton convergence budgets.
    /// Both output slices remain unchanged on every error.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_into(&mut self, sys: &PortHamiltonian, x0: &[f64], u: &[f64],
        dt: f64, x_next: &mut [f64], y: &mut [f64]) -> Result<PreparedStepRecord, PhsError>
    {
        // This convenience path never requests cancellation.
        self.step_into_controlled(sys, x0, u, dt, x_next, y, || false)
            .map_err(|error| match error {
                PreparedStepError::Solver(error) => error,
                PreparedStepError::Cancelled => dimensions("unexpected cancellation"),
            })
    }

    /// Step with cooperative cancellation, including inside Newton/Jacobian work.
    ///
    /// `cancelled` must be read-only with respect to the physical model. It is
    /// polled before numerical work, once per Newton iteration and Jacobian
    /// column, around the dense solve, and immediately before publication.
    /// Individual storage callbacks and the LU kernel are not preemptible.
    /// This is bounded cooperative polling, not a hard wall-time guarantee.
    ///
    /// # Errors
    /// Returns [`PreparedStepError::Cancelled`] or the original numerical refusal.
    /// Both caller output buffers remain unchanged on every refusal.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step_into_controlled<F: FnMut() -> bool>(
        &mut self, sys: &PortHamiltonian, x0: &[f64], u: &[f64], dt: f64,
        x_next: &mut [f64], y: &mut [f64], cancelled: F,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.step_with_hessian(sys, x0, u, dt, x_next, y, None, None, None, cancelled)
    }

    /// Solve the same Gonzalez equation using the caller's exact storage Hessian
    /// action instead of finite-difference residual probes. No heap allocation is
    /// added. The action must fill `out` with `H''(x) * direction` for THIS system,
    /// including every contact, internal state and frozen material history.
    /// Return false for an unsupported action. Missing/nonfinite actions refuse;
    /// there is no silent fallback. Piecewise laws use their branch tangent.
    /// The original equation and shared budget admission remain. A configured pair
    /// plan changes only the linear solve, with full dense LU as safe fallback.
    ///
    /// # Errors
    /// The original step refusals plus an unsupported/nonfinite Hessian action.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn step_into_analytic(
        &mut self, sys: &PortHamiltonian, x0: &[f64], u: &[f64], dt: f64,
        x_next: &mut [f64], y: &mut [f64],
        hessian: &dyn Fn(&[f64], &[f64], &mut [f64]) -> bool,
    ) -> Result<PreparedStepRecord, PhsError> {
        self.step_into_analytic_controlled(sys, x0, u, dt, x_next, y, hessian, || false)
            .map_err(|error| match error {
                PreparedStepError::Solver(error) => error,
                PreparedStepError::Cancelled => dimensions("unexpected cancellation"),
            })
    }

    /// Analytic Newton with the same cooperative polling and transactional output
    /// contract as `step_into_controlled`. Callbacks must be read-only and must
    /// not allocate for allocation-free execution. Neither this action nor LU is
    /// preemptible; this is not a hard-real-time qualification.
    ///
    /// # Errors
    /// Same refusals as `step_into_analytic`, plus caller cancellation.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn step_into_analytic_controlled<F: FnMut() -> bool>(
        &mut self, sys: &PortHamiltonian, x0: &[f64], u: &[f64], dt: f64,
        x_next: &mut [f64], y: &mut [f64],
        hessian: &dyn Fn(&[f64], &[f64], &mut [f64]) -> bool, cancelled: F,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.step_with_hessian(sys, x0, u, dt, x_next, y, Some(hessian), None, None, cancelled)
    }

    /// Analytic Newton with a storage-owned block of fixed diagonal columns.
    /// Each supplied value is the column's nonnegative diagonal entry, in
    /// original coordinate order. All other entries in that column must be
    /// positive zero for every admitted trial. The storage owns that guarantee.
    /// The condensed Gonzalez assembly can use the block directly. Other
    /// analytic routes use the complete Hessian callback.
    ///
    /// # Errors
    /// Analytic step refusals or invalid fixed column addresses or values.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn step_into_analytic_with_fixed_diagonal_controlled<F: FnMut() -> bool>(
        &mut self, sys: &PortHamiltonian, x0: &[f64], u: &[f64], dt: f64,
        x_next: &mut [f64], y: &mut [f64],
        hessian: &dyn Fn(&[f64], &[f64], &mut [f64]) -> bool,
        fixed_diagonal: Option<(usize, &[f64])>,
        cancelled: F,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.step_with_hessian(sys, x0, u, dt, x_next, y,
            Some(hessian), None, fixed_diagonal, cancelled)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::type_complexity
    )]
    fn step_with_hessian<F: FnMut() -> bool>(
        &mut self,
        sys: &PortHamiltonian,
        x0: &[f64],
        u: &[f64],
        dt: f64,
        x_next: &mut [f64],
        y: &mut [f64],
        hessian: Option<&dyn Fn(&[f64], &[f64], &mut [f64]) -> bool>,
        dissipation: Option<Dissipation<'_>>,
        fixed_diagonal: Option<(usize, &[f64])>,
        mut cancelled: F,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.effort_valid = false;
        self.linear_solves=(0, 0);
        self.port_schur_solves = 0;
        self.backtracking_work=(0, 0);
        self.jacobian_flow_products=0;
        let mut poll = || {
            if cancelled() { Err(PreparedStepError::Cancelled) } else { Ok(()) }
        };
        poll()?;
        if hessian.is_some() && dissipation.is_some_and(|d| d.tangent.is_none()) {
            return Err(dimensions("analytic nonlinear dissipation requires its exact tangent").into());
        }
        let n = self.n;
        if let Some((start, columns)) = fixed_diagonal {
            if columns.is_empty() || start.checked_add(columns.len()).is_none_or(|end| end > n) {
                return Err(dimensions("fixed Hessian column extent").into());
            }
            norm(columns)?;
            if columns.iter().any(|value| value.is_sign_negative()) {
                return Err(dimensions("fixed Hessian column has a negative diagonal").into());
            }
        }
        if sys.n != n || sys.m != self.m || x0.len() != n || x_next.len() != n
            || u.len() != self.m || y.len() != self.m
            || sys.j.len() != self.jacobian.len() || sys.r.len() != self.jacobian.len()
            || sys.g.len() != n * self.m
        { return Err(dimensions("prepared state/input/output/structure dimensions").into()); }
        if !dt.is_finite() || dt < 0.0 { return Err(dimensions("dt must be finite and non-negative").into()); }
        let mut scale = norm(x0)?.max(1.0e-30);
        norm(u)?;
        norm(&sys.g)?;
        // Refresh the traversal on coefficient changes, including reuse with
        // another same-dimension system.
        let owned_rule = sys.storage.discrete_gradient_rule();
        let automatic_analytic =
            owned_rule.is_some() && dissipation.is_none_or(|port| port.tangent.is_some());
        self.flow.refresh_for(
            sys,
            (hessian.is_some() || automatic_analytic) && self.condensation.is_some(),
        )?;
        let h0 = sys.hamiltonian(x0);
        if !h0.is_finite() { return Err(dimensions("nonfinite initial Hamiltonian").into()); }
        sys.input_flow_into(u, &mut self.forcing)?;
        for row in 0..n {
            let increment = dt * self.forcing[row];
            if !increment.is_finite() { return Err(dimensions("nonfinite input increment").into()); }
            scale = scale.max(increment.abs());
        }
        self.x.copy_from_slice(x0);
        // A workspace may alternate dissipative and ordinary calls. The floor
        // must describe this equation, never a previous call's nonlinear loss.
        self.nonlinear_loss.fill(0.0);
        let mut best_norm = f64::INFINITY;
        let mut previous_norm = f64::INFINITY;
        let mut best_quality = f64::INFINITY;
        let mut previous_quality = f64::INFINITY;
        let mut stagnant = 0;
        let mut iterations = 0;
        let target = self.solve_budget.unwrap_or_default().threshold(scale);
        let mut accepted_trial = None;
        let (solver_residual, evaluated_path) = loop {
            poll()?;
            let evaluation = match accepted_trial.take() {
                Some(evaluation) => evaluation,
                None => residual_into(
                    sys, x0, &self.x, &self.forcing, dt, &self.flow,
                    &mut self.midpoint, &mut self.effort, &mut self.residual,
                    dissipation, &mut self.nonlinear_loss, &mut self.nonlinear_power,
                )?,
            };
            let rnorm = evaluation.norm;
            let rows =
                self.constitutive_rows(sys, x0, dt, iterations, stagnant, dissipation.is_some())?;
            let quality = rows.as_ref().map_or(rnorm, |rows| {
                // Zero requested tolerance permits only an exact residual.
                let global = if rnorm == 0.0 { 0.0 } else { rnorm / target };
                rows.strict_score.max(global)
            });
            let improved = quality < best_quality || (quality == best_quality && rnorm < best_norm);
            if improved {
                self.best.copy_from_slice(&self.x);
                best_norm = rnorm;
                best_quality = quality;
            }
            if rnorm <= target && rows.as_ref().is_none_or(|rows| rows.strict_score <= 1.0) {
                break (rnorm, evaluation.evaluated_path);
            }
            // Contact onset may first increase the residual. Falling residuals
            // after that are progress even before they beat the entry iterate.
            // Keep the global best for admission, not for the stagnation clock.
            if quality < previous_quality || (quality == previous_quality && rnorm < previous_norm)
            {
                stagnant = 0;
            } else {
                stagnant += 1;
            }
            previous_norm = rnorm;
            previous_quality = quality;
            if stagnant >= 3 || iterations >= self.max_iterations {
                self.x.copy_from_slice(&self.best);
                let evaluation = residual_into(sys, x0, &self.x, &self.forcing, dt, &self.flow,
                    &mut self.midpoint, &mut self.effort, &mut self.residual,
                    dissipation, &mut self.nonlinear_loss, &mut self.nonlinear_power)?;
                break (evaluation.norm, evaluation.evaluated_path);
            }
            // An ordinary prepared call can use the exact derivative of its
            // owned rule without requiring an unrelated Hamiltonian Hessian.
            // Probe availability with the zero direction in existing scratch;
            // explicit analytic calls retain their original refusal contract.
            let native_action = if hessian.is_none() && automatic_analytic {
                self.trial.fill(0.0);
                self.plus.fill(0.0);
                let available = owned_rule
                    .expect("owned analytic candidate")
                    .end_jacobian_action(x0, &self.x, &self.trial, &mut self.plus);
                if available {
                    norm(&self.plus)?;
                }
                available
            } else {
                false
            };
            let analytic = hessian.is_some() || native_action;
            let fixed_columns = if analytic {
                let unavailable_hessian = |_: &[f64], _: &[f64], _: &mut [f64]| false;
                let action = hessian.unwrap_or(&unavailable_hessian);
                self.analytic_jacobian_with_fixed_diagonal(sys, x0, dt, action, dissipation,
                    evaluation.evaluated_path.exact_remainder(), fixed_diagonal, &mut poll)?
            } else {
                self.clean_jacobian_columns = None;
                for col in 0..n {
                    poll()?;
                    // Only an owned rule opts into source-coordinate probes.
                    // Original storage keeps its exact historical FD scale.
                    let probe_scale = if owned_rule.is_some() {
                        sys.storage.coordinate_scale(col)
                            .unwrap_or(scale.max(rnorm) + self.x[col].abs())
                    } else { scale.max(rnorm) + self.x[col].abs() };
                    let h = 1.0e-6 * probe_scale;
                    if !h.is_finite() || h <= 0.0 { return Err(dimensions("invalid finite-difference increment").into()); }
                    self.trial.copy_from_slice(&self.x);
                    self.trial[col] += h;
                    residual_into(sys, x0, &self.trial, &self.forcing, dt, &self.flow,
                        &mut self.midpoint, &mut self.effort, &mut self.plus,
                        dissipation, &mut self.nonlinear_loss, &mut self.nonlinear_power)?;
                    self.trial[col] = self.x[col] - h;
                    residual_into(sys, x0, &self.trial, &self.forcing, dt, &self.flow,
                        &mut self.midpoint, &mut self.effort, &mut self.minus,
                        dissipation, &mut self.nonlinear_loss, &mut self.nonlinear_power)?;
                    for row in 0..n {
                        self.jacobian[row * n + col] = (self.plus[row] - self.minus[row]) / (2.0 * h);
                    }
                }
                None
            };
            poll()?;
            let condensed=if analytic {
                if let Some(plan)=&mut self.condensation {
                    let solved = plan.solve_with_fixed_columns(
                        &self.jacobian, &self.residual, &mut self.delta,
                        fixed_columns.as_ref().map(|columns| (columns, &self.flow)), &mut poll,
                    )?;
                    if solved {
                        self.linear_solves.0 += 1;
                        self.port_schur_solves += usize::from(plan.port_schur_used);
                    }
                    else {
                        // Restore the FULL analytic Jacobian before dense fallback.
                        for row in 0..n { for col in 0..n {
                            self.jacobian[row*n+col]+=plan.left[row]*plan.right[col];
                        }}
                    }
                    solved
                } else { false }
            } else { false };
            if condensed {
                if let Some(columns) = fixed_columns {
                    self.clear_fixed_jacobian_columns(columns);
                }
            } else {
                self.linear_solves.1+=1;
                self.lu.solve_into(&self.jacobian, &self.residual, &mut self.delta)
                    .map_err(|_| PhsError::NewtonStalled { residual: rnorm })?;
            }
            poll()?;
            if self.backtracking_halvings == 0 {
                for row in 0..n { self.x[row] -= self.delta[row]; }
            } else {
                accepted_trial = self.backtracked_update(sys, x0, dt, rnorm, target,
                    dissipation, &mut poll)?;
                if accepted_trial.is_none() {
                    // A rejected line search leaves the iterate intact. The next
                    // iteration evaluates it before the original stall admission.
                    stagnant = 3;
                }
            }
            iterations += 1;
        };
        // Each exit has the residual, effort, and power of the current candidate.
        // A restored best iterate was evaluated again after replacing the state.
        let solver_certificate = self.certify(
            sys,
            x0,
            dt,
            solver_residual,
            scale,
            iterations,
            stagnant,
            dissipation.is_some(),
            evaluated_path,
        )?;
        let other_loss = if dissipation.is_some() {
            self.nonlinear_power.dissipated_power_w
        } else { 0.0 };
        let dissipated = crate::resistance_work_from_effort(
            n, &sys.r, &self.effort, dt, other_loss, self.flow.magnitude_support())?;
        sys.output_from_effort_into(&self.effort, &mut self.output)?;
        let supplied = crate::port_work_from_effort(n, self.m, &sys.g, &self.effort, u, dt,
            self.nonlinear_power.supplied_power_w)?;
        // The storage-difference owner may overwrite its gradient scratch with
        // grad H(midpoint). Keep the accepted Gonzalez effort intact for actual
        // constitutive work attribution; FD probe scratch is no longer needed.
        let delta_h = crate::storage_energy_change(sys.storage.as_ref(), x0, &self.x,
            &mut self.midpoint, &mut self.plus);
        norm(&self.output)?;
        norm(&[delta_h, dissipated, supplied, solver_residual])?;
        let record = PreparedStepRecord {
            delta_h,
            dissipated,
            supplied,
            newton_iters: iterations,
            solver_residual,
            solver_certificate: Some(solver_certificate),
        };
        poll()?;
        x_next.copy_from_slice(&self.x);
        y.copy_from_slice(&self.output);
        self.effort_valid = true;
        Ok(record)
    }
}
