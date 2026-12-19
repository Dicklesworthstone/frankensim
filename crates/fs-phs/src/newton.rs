//! Explicit algebraic admission, shared by reference and prepared solves.
//!
//! The arithmetic floor describes the evaluated residual, conditional on the
//! storage callbacks. It is not an error bound for a user-supplied constitutive
//! law, a discretization, or the resulting physical trajectory.

use crate::{PhsError, Storage};

/// Caller-declared absolute/relative residual and Newton-update limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveBudget {
    /// Relative residual ceiling, multiplied by the recorded scale.
    pub relative: f64,
    /// Absolute ceiling in the residual's units; combined with relative by max.
    pub absolute: f64,
    /// Maximum number of Newton updates (initial residual is iteration zero).
    pub max_iterations: usize,
}

impl Default for SolveBudget {
    fn default() -> Self {
        Self {
            relative: crate::NEWTON_TOL,
            absolute: 0.0,
            max_iterations: crate::NEWTON_MAX,
        }
    }
}

impl SolveBudget {
    /// Validate the declaration, without changing an existing solver's policy.
    ///
    /// # Errors
    /// Negative/nonfinite tolerances or an update limit above the shared cap.
    pub fn validate(self) -> Result<Self, PhsError> {
        if !self.relative.is_finite()
            || self.relative < 0.0
            || !self.absolute.is_finite()
            || self.absolute < 0.0
            || self.max_iterations > crate::NEWTON_MAX
        {
            return Err(PhsError::Dimension {
                what: "invalid declared Newton solve budget",
            });
        }
        Ok(self)
    }

    /// Absolute algebraic ceiling at the given state/equation scale.
    #[must_use]
    pub fn threshold(self, scale: f64) -> f64 {
        self.absolute.max(self.relative * scale)
    }

    /// Record an explicit request; no rounding allowance is added here.
    #[must_use]
    pub fn certificate(
        self,
        site: NewtonSite,
        residual: f64,
        scale: f64,
        rounding_floor: f64,
        iterations: usize,
        stagnant_iterations: usize,
    ) -> SolveCertificate {
        let requested_budget = self.threshold(scale);
        SolveCertificate {
            site,
            residual,
            requested_budget,
            effective_budget: requested_budget,
            scale,
            rounding_floor,
            floor_raised: false,
            iterations,
            stagnant_iterations,
        }
    }
}

/// Physical equation whose algebraic residual was assessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NewtonSite {
    /// Descriptor differential/algebraic update.
    Descriptor,
    /// Allocating Gonzalez update.
    Step,
    /// Transactional prepared update (finite differences or analytic tangent).
    Prepared,
    /// Equal-effort Kirchhoff split.
    KirchhoffParallel,
    /// Modal aperture work closure [J].
    ModalWork,
    /// Modal aperture volume-flow closure [m^3/s].
    ModalFlow,
}

/// Actual equation, tolerance and arithmetic floor of one candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolveCertificate {
    /// Assessed equation.
    pub site: NewtonSite,
    /// Absolute observed infinity-norm residual, in the equation's units.
    pub residual: f64,
    /// Absolute requested ceiling before any default-API roundoff allowance.
    pub requested_budget: f64,
    /// Actual admission ceiling; explicit declarations never raise this.
    pub effective_budget: f64,
    /// Scale used to convert the relative declaration to an absolute ceiling.
    pub scale: f64,
    /// Computed arithmetic floor, in the same units.
    pub rounding_floor: f64,
    /// True exactly when a default API raised the request to its computed floor.
    pub floor_raised: bool,
    /// Newton updates; modal balance gates record scalar residual evaluations.
    pub iterations: usize,
    /// Consecutive non-improving iterations at assessment.
    pub stagnant_iterations: usize,
}

impl SolveCertificate {
    /// Declare the default API's evaluated roundoff allowance visibly.
    #[must_use]
    pub fn with_rounding_allowance(mut self) -> Self {
        self.floor_raised = self.rounding_floor > self.requested_budget;
        self.effective_budget = self.requested_budget.max(self.rounding_floor);
        self
    }
}

/// Admit exactly at the declared cap; a next-up residual refuses.
///
/// # Errors
/// [`PhsError::BudgetBelowRoundingFloor`] if the requested ceiling cannot resolve
/// the evaluated equation. Otherwise [`PhsError::NewtonRefused`] for nonfinite
/// or negative fields, a nonpositive scale, or a residual above the ceiling.
pub fn admit_newton_iterate(c: SolveCertificate) -> Result<SolveCertificate, PhsError> {
    admit(c, false)
}

/// Admit a default-API certificate whose roundoff allowance is fully recorded.
///
/// # Errors
/// Incoherent or nonfinite certificates, or a residual above the effective cap.
/// Dropping the floor while retaining a raised cap is an incoherent certificate.
pub fn admit_default_newton_iterate(c: SolveCertificate) -> Result<SolveCertificate, PhsError> {
    admit(c, true)
}

fn admit(c: SolveCertificate, automatic_floor: bool) -> Result<SolveCertificate, PhsError> {
    if ![
        c.residual,
        c.requested_budget,
        c.effective_budget,
        c.scale,
        c.rounding_floor,
    ]
    .iter()
    .all(|v| v.is_finite())
        || c.residual < 0.0
        || c.requested_budget < 0.0
        || c.scale <= 0.0
        || c.rounding_floor < 0.0
    {
        return Err(PhsError::NewtonRefused { certificate: c });
    }
    if !automatic_floor && c.rounding_floor > c.requested_budget {
        return Err(PhsError::BudgetBelowRoundingFloor { certificate: c });
    }
    let expected = if automatic_floor {
        c.requested_budget.max(c.rounding_floor)
    } else {
        c.requested_budget
    };
    if c.effective_budget != expected
        || c.floor_raised != (automatic_floor && c.rounding_floor > c.requested_budget)
        || c.residual > c.effective_budget
    {
        return Err(PhsError::NewtonRefused { certificate: c });
    }
    Ok(c)
}

/// Standard gamma_n envelope for the supplied *evaluated* absolute operands.
/// No hardcoded noise allowance or observed residual enters this computation.
#[must_use]
pub fn arithmetic_rounding_floor(operations: usize, magnitude: f64) -> f64 {
    let ne = operations as f64 * f64::EPSILON;
    if !magnitude.is_finite() || magnitude < 0.0 || ne >= 1.0 {
        return f64::INFINITY;
    }
    ne / (1.0 - ne) * magnitude
}

/// Local admission for a declared constitutive effort, in each original
/// coordinate's units. No unrelated stored bias enters another row's budget.
pub(crate) struct ConstitutiveRows {
    pub strict_score: f64,
    pub effective_score: f64,
    pub certificate: Option<SolveCertificate>,
}

fn budget_ratio(value: f64, budget: f64) -> f64 {
    if budget > 0.0 { value / budget }
    else if value == 0.0 { 0.0 } else { f64::INFINITY }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn constitutive_row_certificate(
    storage: &dyn Storage,
    x0: &[f64],
    x: &[f64],
    midpoint: &[f64],
    effort: &[f64],
    j: &[f64],
    r: &[f64],
    gu: &[f64],
    dt: f64,
    additional_flow: &[f64],
    residual: &[f64],
    budget: SolveBudget,
    site: NewtonSite,
    iterations: usize,
    stagnant_iterations: usize,
    automatic_floor: bool,
) -> Result<Option<ConstitutiveRows>, PhsError> {
    let local_rows = storage.discrete_gradient_rule().is_some()
        || (storage.exact_quadratic_matrix().is_some()
            && storage.midpoint_energy_remainder(x0, x, midpoint).is_some());
    if !local_rows {
        return Ok(None);
    }
    let n = x.len();
    let mut result = ConstitutiveRows {
        strict_score: 0.0, effective_score: 0.0, certificate: None,
    };
    for row in 0..n {
        let mut flow = gu[row].abs()
            + additional_flow.get(row).copied().unwrap_or(0.0).abs();
        for col in 0..n {
            flow += (j[row*n+col].abs() + r[row*n+col].abs()) * effort[col].abs();
        }
        let magnitude = x0[row].abs() + x[row].abs() + dt.abs() * flow;
        let observed = residual[row].abs();
        if !magnitude.is_finite() || !observed.is_finite() {
            return Err(PhsError::Dimension {
                what: "nonfinite constitutive coordinate residual operands",
            });
        }
        // A completely inactive zero row has neither residual nor rounding
        // arithmetic. It needs no invented unit-sized physical scale.
        if magnitude == 0.0 && observed == 0.0 { continue; }
        let floor = arithmetic_rounding_floor(
            n.saturating_mul(4).saturating_add(8), magnitude,
        );
        let mut certificate = budget.certificate(
            site, observed, magnitude, floor, iterations, stagnant_iterations,
        );
        result.strict_score = result.strict_score.max(
            budget_ratio(observed, certificate.requested_budget),
        );
        if automatic_floor { certificate = certificate.with_rounding_allowance(); }
        let mut score = budget_ratio(observed, certificate.effective_budget);
        if !automatic_floor {
            // An impossible explicit request must remain visible even if this
            // row currently has zero residual and another row has a larger one.
            score = score.max(budget_ratio(floor, certificate.requested_budget));
        }
        if result.certificate.is_none() || score > result.effective_score {
            result.effective_score = score;
            result.certificate = Some(certificate);
        }
    }
    Ok(Some(result))
}

/// Discrete-gradient branch actually evaluated for one `(x0, x)` pair, so
/// prepared callers can compute the rounding floor without re-invoking
/// `Storage::midpoint_energy_remainder`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum EvaluatedDiscreteGradient {
    /// Source-owned rule or exact-quadratic componentwise mean gradient.
    Pointwise,
    /// Non-quadratic analytic remainder `(remainder / ||dx||^2) * dx`.
    AnalyticRemainder(f64),
    /// Raw endpoint-subtraction Gonzalez (`H(x) - H(x0)`), or a zero step on a
    /// storage that did not opt into `Pointwise`.
    RawGonzalez,
}

impl EvaluatedDiscreteGradient {
    pub(crate) const fn exact_remainder(self) -> Option<f64> {
        match self {
            Self::AnalyticRemainder(remainder) => Some(remainder),
            Self::Pointwise | Self::RawGonzalez => None,
        }
    }
}

/// Arithmetic floor for x1-x0-dt*((J-R)dg+Gu), or unscaled algebraic rows.
/// Matches the discrete-gradient path actually evaluated in `lib.rs`:
/// - `discrete_gradient_rule().is_some()` or exact-quadratic storage with
///   `midpoint_energy_remainder().is_some()` (componentwise mean gradient):
///   no endpoint-energy subtraction or `1/||dx||^2` quotient is evaluated, so
///   only the pointwise residual arithmetic floor applies;
/// - non-quadratic storage with `midpoint_energy_remainder().is_some()`:
///   propagates `gamma_(4n+8) * |remainder|` through `|dx_i| / ||dx||^2`;
/// - raw endpoint-subtraction Gonzalez (`midpoint_energy_remainder().is_none()`):
///   propagates `gamma_(4n+8) * (|H0| + |H1| + sum|g dx|)` under the cancellation
///   guard, plus the local attainable-residual envelope on exact quadratics.
/// This does not estimate finite-difference truncation or callback model error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_rounding_floor(
    storage: &dyn Storage,
    x0: &[f64],
    x: &[f64],
    effort: &[f64],
    j: &[f64],
    r: &[f64],
    gu: &[f64],
    dt: f64,
    n_diff: usize,
    additional_flow: &[f64],
) -> f64 {
    residual_rounding_floor_for_path(
        storage, x0, x, effort, j, r, gu, dt, n_diff, additional_flow, None, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_rounding_floor_with_support(
    storage: &dyn Storage,
    x0: &[f64],
    x: &[f64],
    effort: &[f64],
    j: &[f64],
    r: &[f64],
    gu: &[f64],
    dt: f64,
    n_diff: usize,
    additional_flow: &[f64],
    support: Option<(&[usize], &[usize])>,
) -> f64 {
    residual_rounding_floor_for_path(
        storage,
        x0,
        x,
        effort,
        j,
        r,
        gu,
        dt,
        n_diff,
        additional_flow,
        support,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_rounding_floor_for_path(
    storage: &dyn Storage,
    x0: &[f64],
    x: &[f64],
    effort: &[f64],
    j: &[f64],
    r: &[f64],
    gu: &[f64],
    dt: f64,
    n_diff: usize,
    additional_flow: &[f64],
    support: Option<(&[usize], &[usize])>,
    evaluated_path: Option<EvaluatedDiscreteGradient>,
) -> f64 {
    let n = x.len();
    // Match the descriptor's differential-only Gonzalez correction. Algebraic
    // efforts enter the flow arithmetic below, never the energy quotient.
    let length2: f64 = x[..n_diff]
        .iter()
        .zip(&x0[..n_diff])
        .map(|(b, a)| (b - a) * (b - a))
        .sum();
    let path = evaluated_path.unwrap_or_else(|| {
        if storage.discrete_gradient_rule().is_some() {
            return EvaluatedDiscreteGradient::Pointwise;
        }
        let has_exact_quad = storage
            .exact_quadratic_matrix()
            .and_then(|q| crate::exact_quadratic_dim(q, n, n_diff))
            .is_some();
        if !has_exact_quad && !(length2 > 0.0 && length2.is_finite()) {
            return EvaluatedDiscreteGradient::RawGonzalez;
        }
        // Compute the exact represented midpoint used by discrete_gradient_into_prefix_unchecked
        // without heap allocation for ordinary state dimensions (<= 64).
        let mut stack_mid = [0.0_f64; 64];
        let mut heap_mid = Vec::new();
        let mid: &[f64] = if n <= stack_mid.len() {
            for i in 0..n {
                stack_mid[i] = f64::midpoint(x0[i], x[i]);
            }
            &stack_mid[..n]
        } else {
            heap_mid.resize(n, 0.0);
            for i in 0..n {
                heap_mid[i] = f64::midpoint(x0[i], x[i]);
            }
            &heap_mid
        };
        match storage.midpoint_energy_remainder(x0, x, mid) {
            Some(_) if has_exact_quad => EvaluatedDiscreteGradient::Pointwise,
            Some(remainder) => EvaluatedDiscreteGradient::AnalyticRemainder(remainder),
            None => EvaluatedDiscreteGradient::RawGonzalez,
        }
    });
    let raw_gonzalez = matches!(path, EvaluatedDiscreteGradient::RawGonzalez);
    let (energy_floor, propagate) = match path {
        EvaluatedDiscreteGradient::RawGonzalez => {
            let state_scale = x0[..n_diff]
                .iter()
                .chain(&x[..n_diff])
                .fold(f64::MIN_POSITIVE, |a, v| a.max(v.abs()));
            let guard = 1.0e-14 * state_scale;
            let energy_magnitude = storage.hamiltonian(x0).abs()
                + storage.hamiltonian(x).abs()
                + effort[..n_diff]
                    .iter()
                    .zip(x[..n_diff].iter().zip(&x0[..n_diff]))
                    .map(|(g, (b, a))| (g * (b - a)).abs())
                    .sum::<f64>();
            let ef = arithmetic_rounding_floor(
                n.saturating_mul(4).saturating_add(8),
                energy_magnitude,
            );
            (ef, length2 > guard * guard)
        }
        EvaluatedDiscreteGradient::AnalyticRemainder(remainder) => {
            // Non-quadratic analytic remainder path: discrete_gradient adds
            // (remainder / ||dx||^2) * dx without subtracting H(x) - H(x0).
            let ef = arithmetic_rounding_floor(
                n.saturating_mul(4).saturating_add(8),
                remainder.abs(),
            );
            (ef, length2 > 0.0 && length2.is_finite())
        }
        EvaluatedDiscreteGradient::Pointwise => (0.0, false),
    };
    // Sparse rows cover the union of nonzero J and R entries. Skip a zero
    // operator only when its products are finite zeros in the original sums.
    let support = support.filter(|_| {
        effort.iter().all(|value| value.is_finite())
            && (!propagate || energy_floor.is_finite() && x[..n_diff].iter().zip(&x0[..n_diff])
                .all(|(b, a)| ((b - a).abs() / length2).is_finite()))
    });
    // Only declared exact quadratics using raw endpoint-energy subtraction
    // establish the local attainable-residual envelope here. A quadratic *part*
    // of a nonlinear law or a componentwise midpoint-remainder quadratic cannot
    // trigger or need this bound.
    let quadratic_slope = storage
        .exact_quadratic_matrix()
        .filter(|matrix| raw_gonzalez && additional_flow.is_empty()
            && matrix.len() == n.saturating_mul(n) && n > 0)
        .map(|matrix| {
            let norm = matrix
                .chunks_exact(n)
                .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
                .fold(0.0_f64, f64::max);
            // Descriptor multipliers are midpoint efforts, not Q*x.
            0.5 * if n_diff < n { norm.max(1.0) } else { norm }
        });
    let mut floor = 0.0_f64;
    for row in 0..n {
        let mut flow_magnitude =
            gu[row].abs() + additional_flow.get(row).copied().unwrap_or(0.0).abs();
        let mut propagated = 0.0;
        let mut flow_norm = 0.0;
        let mut accumulate = |col: usize| {
            let operator = j[row * n + col].abs() + r[row * n + col].abs();
            flow_norm += operator;
            flow_magnitude += operator * effort[col].abs();
            if propagate && col < n_diff {
                propagated += operator * energy_floor * ((x[col] - x0[col]).abs() / length2);
            }
        };
        if let Some((starts, columns)) = support {
            for &col in &columns[starts[row]..starts[row + 1]] {
                accumulate(col);
            }
        } else {
            for col in 0..n {
                accumulate(col);
            }
        }
        let factor = if row < n_diff { dt.abs() } else { 1.0 };
        let magnitude = factor * flow_magnitude
            + if row < n_diff {
                x[row].abs() + x0[row].abs()
            } else {
                0.0
            };
        let candidate = arithmetic_rounding_floor(n.saturating_mul(4).saturating_add(8), magnitude)
            + factor * propagated;
        if !candidate.is_finite() {
            return f64::INFINITY;
        }
        floor = floor.max(candidate);
        if let Some(quadratic_slope) = quadratic_slope {
            // F_quad = x-x0-dt*((J-R)*Q*(x+x0)/2+Gu).
            // In a radius rho, its row changes by at most L*rho. Gonzalez's
            // rounded energy subtraction contributes at most E*B/rho. The
            // minimum sum is 2*sqrt(L*E*B), at rho^2=E*B/L. This is a local
            // attainable floor, not a claim that the quotient at dx=0 is noisy.
            let slope = if row < n_diff { 1.0 } else { 0.0 } + factor * flow_norm * quadratic_slope;
            let noise = factor * flow_norm * energy_floor;
            if slope > 0.0 && length2 <= noise / slope {
                let attainable = 2.0 * fs_math::det::sqrt(slope * noise);
                if !attainable.is_finite() {
                    return f64::INFINITY;
                }
                floor = floor.max(candidate + attainable);
            }
        }
    }
    floor
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PortHamiltonian, QuadraticStorage, StepWorkspace, discrete_gradient};

    /// Exact quadratic storage WITHOUT `midpoint_energy_remainder`, exercising
    /// raw endpoint-energy subtraction Gonzalez (`H(x1) - H(x0)`).
    struct RawQuadratic(QuadraticStorage);

    impl Storage for RawQuadratic {
        fn hamiltonian(&self, x: &[f64]) -> f64 {
            self.0.hamiltonian(x)
        }
        fn gradient(&self, x: &[f64], out: &mut [f64]) {
            self.0.gradient(x, out);
        }
        fn exact_quadratic_matrix(&self) -> Option<&[f64]> {
            self.0.exact_quadratic_matrix()
        }
    }

    #[test]
    fn g0_quadratic_stationary_floor_is_local_and_explicit_requests_stay_strict() {
        // Under raw endpoint-subtraction Gonzalez (no midpoint_energy_remainder),
        // an unchanged iterate at this near-stationary lamella state has the
        // independently known displacement residual dt*p/m, while every nonzero
        // DG trial reintroduces the ill-conditioned H1-H0 correction.
        let (mass, stiffness, damping, dt) = (3e-6, 120.0, 0.02, 2e-5);
        let storage =
            RawQuadratic(QuadraticStorage::new(vec![stiffness, 0.0, 0.0, 1.0 / mass], 2).unwrap());
        let initial = [0.03 / stiffness, 1e-14];
        let j = [0.0, 1.0, -1.0, 0.0];
        let r = [0.0, 0.0, 0.0, damping];
        let forcing = [0.0, 0.03];
        let floor_at = |x: &[f64], nonlinear_loss: &[f64]| {
            let effort = discrete_gradient(&storage, &initial, x);
            residual_rounding_floor(
                &storage,
                &initial,
                x,
                &effort,
                &j,
                &r,
                &forcing,
                dt,
                2,
                nonlinear_loss,
            )
        };
        let floor = floor_at(&initial, &[]);
        let residual = dt * initial[1] / mass;
        let c =
            SolveBudget::default().certificate(NewtonSite::Step, residual, initial[0], floor, 3, 3);
        assert!(residual > c.requested_budget);
        assert_eq!(
            admit_newton_iterate(c),
            Err(PhsError::BudgetBelowRoundingFloor { certificate: c })
        );
        assert!(admit_default_newton_iterate(c.with_rounding_allowance()).is_ok());
        // A callback can have a nonzero tangent even when its current loss is
        // zero. Do not infer a quadratic full equation from a zero loss value.
        assert!(floor_at(&initial, &[0.0, 0.0]) < residual);
        // Away from the derived roundoff neighborhood both paths must retain
        // the same pointwise arithmetic floor, with no quadratic allowance.
        let far = [initial[0] + 1e-6, initial[1] + 1e-8];
        assert_eq!(floor_at(&far, &[]), floor_at(&far, &[0.0, 0.0]));
    }

    #[test]
    fn g0_quadratic_with_midpoint_remainder_admits_explicit_budget_near_stationarity() {
        // Bead frankensim-rc-1109-root-3gc12.1.5.1: QuadraticStorage supplies
        // midpoint_energy_remainder and takes the componentwise quadratic mean-
        // gradient path (never subtracting H(x1) - H(x0) or dividing by ||dx||^2).
        // Stepping near stationarity with an explicit 1e-12 budget must succeed
        // instead of refusing with a phantom ~1e-9 endpoint-subtraction floor.
        let (mass, stiffness, damping, dt) = (3e-6, 120.0, 0.02, 2e-5);
        let storage = QuadraticStorage::new(vec![stiffness, 0.0, 0.0, 1.0 / mass], 2).unwrap();
        let sys = PortHamiltonian::new(
            2,
            1,
            vec![0.0, 1.0, -1.0, 0.0],
            vec![0.0, 0.0, 0.0, damping],
            vec![0.0, 1.0],
            Box::new(storage),
        )
        .unwrap();
        let initial = [0.03 / stiffness, 1e-14];
        let mut work = StepWorkspace::new(&sys).unwrap();
        work.set_solve_budget(SolveBudget {
            relative: 1e-12,
            absolute: 1e-12,
            max_iterations: 50,
        })
        .unwrap();
        let (mut next, mut y) = ([0.0; 2], [0.0; 1]);
        let record = work
            .step_into(&sys, &initial, &[0.03], dt, &mut next, &mut y)
            .expect("explicit 1e-12 budget on analytic-remainder QuadraticStorage must succeed");
        let cert = record.solver_certificate.unwrap();
        assert!(cert.rounding_floor < 1e-13, "unexpected phantom floor: {cert:?}");
        assert!(cert.residual <= cert.requested_budget, "{cert:?}");
        assert!(!cert.floor_raised, "{cert:?}");

        // An actually unresolvable explicit budget (0.0) still refuses cleanly.
        work.set_solve_budget(SolveBudget {
            relative: 0.0,
            absolute: 0.0,
            max_iterations: 50,
        })
        .unwrap();
        assert!(matches!(
            work.step_into(&sys, &initial, &[0.03], dt, &mut next, &mut y),
            Err(PhsError::BudgetBelowRoundingFloor { .. })
        ));
    }

    #[test]
    fn g0_nonquadratic_midpoint_remainder_avoids_endpoint_datum_blowup() {
        // H(x) = 1e12 + x^4 / 4 has analytic midpoint remainder
        // H(b) - H(a) - m^3 (b - a) = (b - a)^3 * m / 4 (for exact midpoint m = (a+b)/2),
        // completely independent of the 1e12 energy datum.
        struct QuarticWithDatum(f64);
        impl Storage for QuarticWithDatum {
            fn hamiltonian(&self, x: &[f64]) -> f64 {
                self.0 + 0.25 * x[0].powi(4)
            }
            fn gradient(&self, x: &[f64], out: &mut [f64]) {
                out[0] = x[0].powi(3);
            }
            fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
                let da = a[0] - mid[0];
                let db = b[0] - mid[0];
                // Exact quartic difference around represented midpoint:
                // ((m+db)^4 - (m+da)^4)/4 - m^3*(db - da)
                // = m^3*(da+db-2*da)? Use factored form without datum:
                let dx = b[0] - a[0];
                let sum2 = da * da + da * db + db * db;
                Some(
                    mid[0] * mid[0] * mid[0] * (da + db)
                        + 1.5 * mid[0] * mid[0] * (db * db - da * da)
                        + mid[0] * dx * sum2
                        + 0.25 * (db.powi(4) - da.powi(4)),
                )
            }
        }
        let x0 = [1.0];
        let x1 = [1.0 + 1e-9];
        let s0 = QuarticWithDatum(0.0);
        let s_huge = QuarticWithDatum(1.0e12);
        let effort0 = discrete_gradient(&s0, &x0, &x1);
        let effort_huge = discrete_gradient(&s_huge, &x0, &x1);
        assert_eq!(effort0, effort_huge);
        let floor0 = residual_rounding_floor(
            &s0, &x0, &x1, &effort0, &[0.0], &[1.0], &[0.0], 1e-3, 1, &[],
        );
        let floor_huge = residual_rounding_floor(
            &s_huge, &x0, &x1, &effort_huge, &[0.0], &[1.0], &[0.0], 1e-3, 1, &[],
        );
        assert_eq!(floor0.to_bits(), floor_huge.to_bits());
        assert!(floor_huge < 1e-13, "datum polluted remainder floor: {floor_huge:e}");
    }
}
