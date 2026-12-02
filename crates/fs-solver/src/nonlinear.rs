//! Resumable Newton--Krylov, flexible GMRES, and solver admission.
//!
//! The nonlinear driver owns globalization mechanics but no physics. Problem
//! crates provide residual, Jacobian and optional inverse-preconditioner actions.
//! Callers provide independent linear-system verification before selecting a
//! named Krylov method.

use crate::op::parallel::{dot, norm2};
use crate::{LinearOp, OperatorApplyError, SolveReport, StallDiagnosis};
use fs_exec::Cx;
use fs_sparse::precond::Precond;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

/// Numerical callback whose unwind interrupted a cancellable solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverCallback {
    /// A linear operator action in FGMRES.
    Operator,
    /// A flexible inverse-preconditioner action.
    Preconditioner,
    /// A nonlinear residual evaluation.
    Residual,
    /// A nonlinear Jacobian action.
    Jacobian,
}

/// Why a cancellable invocation returned. Inspect this before interpreting
/// convergence in the accompanying last-committed-state report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverRunProgress {
    /// The requested work finished, converged, or reached a numerical stall.
    Complete,
    /// Cancellation discarded the unfinished restart cycle or Newton attempt.
    Paused,
    /// A numerical callback unwound; the unfinished work was discarded.
    CallbackPanicked(SolverCallback),
    /// A controlled operator refused its shape or temporary allocation.
    /// This is distinct from cancellation and from a numerical breakdown.
    OperatorFailed(OperatorApplyError),
    /// The supplied operator/problem no longer matches the retained state.
    DimensionMismatch {
        /// Dimension retained in the checkpoint.
        expected: usize,
        /// Dimension supplied for this invocation.
        actual: usize,
    },
}

/// Callback invocations actually spent in one cancellable run, including
/// discarded work and the callback that panicked or requested cancellation.
/// These are operational counts, not a budget or committed-iteration count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SolverCallbackCounts {
    /// Linear operator applications.
    pub operator: usize,
    /// Preconditioner applications.
    pub preconditioner: usize,
    /// Nonlinear residual evaluations.
    pub residual: usize,
    /// Nonlinear Jacobian applications (including the inner Krylov solve).
    pub jacobian: usize,
}

/// Cancellable invocation result with a report for the last committed state.
/// No numerical state from an interrupted attempt is published in `report`.
#[derive(Debug, Clone)]
pub struct CancellableSolveReport<R> {
    /// Completion, cancellation, or callback-fault attribution.
    pub progress: SolverRunProgress,
    /// Ordinary numerical report for the retained checkpoint.
    pub report: R,
    /// Work spent in this invocation; resume starts a new accounting interval.
    pub callbacks: SolverCallbackCounts,
}

struct RunControl<'a> {
    cancelled: Option<RefCell<&'a mut dyn FnMut() -> bool>>,
    progress: Cell<SolverRunProgress>,
    callbacks: Cell<SolverCallbackCounts>,
    polling: Cell<bool>,
}

impl<'a> RunControl<'a> {
    fn new(cancelled: Option<&'a mut dyn FnMut() -> bool>) -> Self {
        Self {
            cancelled: cancelled.map(RefCell::new),
            progress: Cell::new(SolverRunProgress::Complete),
            callbacks: Cell::new(SolverCallbackCounts::default()),
            polling: Cell::new(false),
        }
    }

    fn poll(&self) -> bool {
        if self.progress.get() != SolverRunProgress::Complete {
            return false;
        }
        if self.cancelled.as_ref().is_some_and(|cancelled| {
            // A predicate panic must retain its caller-owned unwind even
            // when the poll occurs inside a controlled operator callback.
            self.polling.set(true);
            let requested = cancelled.borrow_mut()();
            self.polling.set(false);
            requested
        }) {
            self.progress.set(SolverRunProgress::Paused);
            return false;
        }
        true
    }

    fn invoke(&self, role: SolverCallback, callback: impl FnOnce()) -> bool {
        if !self.poll() {
            return false;
        }
        let mut counts = self.callbacks.get();
        match role {
            SolverCallback::Operator => counts.operator += 1,
            SolverCallback::Preconditioner => counts.preconditioner += 1,
            SolverCallback::Residual => counts.residual += 1,
            SolverCallback::Jacobian => counts.jacobian += 1,
        }
        self.callbacks.set(counts);
        // Ordinary `run` keeps its historical unwind behavior. The controlled
        // entry points contain numerical callback unwinds and never publish their
        // partially written vectors. They cannot undo external side effects.
        if self.cancelled.is_some() {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(callback)) {
                if self.polling.get() {
                    resume_unwind(payload);
                }
                self.progress.set(SolverRunProgress::CallbackPanicked(role));
                return false;
            }
        } else {
            callback();
        }
        self.poll()
    }

    fn invoke_operator<A: LinearOp>(
        &self,
        role: SolverCallback,
        operator: &A,
        x: &[f64],
        output: &mut [f64],
    ) -> bool {
        if self.cancelled.is_none() {
            return self.invoke(role, || operator.apply(x, output));
        }
        self.invoke(role, || {
            let result = operator.apply_controlled(x, output, &mut || !self.poll());
            if let Err(error) = result {
                self.progress.set(match error {
                    OperatorApplyError::Interrupted => SolverRunProgress::Paused,
                    other => SolverRunProgress::OperatorFailed(other),
                });
            }
        })
    }

    fn finish<R>(&self, report: R) -> CancellableSolveReport<R> {
        CancellableSolveReport {
            progress: self.progress.get(),
            report,
            callbacks: self.callbacks.get(),
        }
    }
}

/// Symmetry conclusion from an injected linear-system verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymmetryEvidence {
    /// Symmetry was established within the verifier's declared scope.
    Symmetric,
    /// The operator is nonsymmetric.
    Nonsymmetric,
    /// No symmetry conclusion is available.
    Unknown,
}

/// Definiteness conclusion from an injected verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefinitenessEvidence {
    /// Symmetric positive definite on the admitted working space.
    PositiveDefinite,
    /// Symmetric indefinite on the admitted working space.
    Indefinite,
    /// No definiteness conclusion is available.
    Unknown,
}

/// Nullspace handling recorded by the verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullspaceEvidence {
    /// The admitted working operator has trivial nullspace.
    Trivial,
    /// A known nullspace of this dimension was projected from operator and
    /// source.
    Projected {
        /// Projected nullity.
        dimension: usize,
    },
    /// A possible nullspace remains unresolved.
    Unresolved,
}

/// Compatibility of the right-hand side with constraints/nullspaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceCompatibility {
    /// Source compatibility was checked by the injected verifier.
    Compatible,
    /// The source violates a known compatibility condition.
    Incompatible,
    /// No source-compatibility conclusion is available.
    Unknown,
}

/// Preconditioner behavior relevant to Krylov admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreconditionerClass {
    /// No preconditioner.
    None,
    /// One fixed SPD preconditioner.
    FixedSpd,
    /// One fixed general preconditioner.
    FixedGeneral,
    /// The preconditioner may vary by logical iteration.
    Variable,
}

/// Verifier-produced structural finding. The wrapper minted by
/// [`verify_linear_system`] retains verifier identity and validates internally
/// contradictory combinations before admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearSystemFinding {
    /// Symmetry conclusion.
    pub symmetry: SymmetryEvidence,
    /// Definiteness conclusion.
    pub definiteness: DefinitenessEvidence,
    /// Nullspace treatment.
    pub nullspace: NullspaceEvidence,
    /// Source compatibility.
    pub source: SourceCompatibility,
    /// Preconditioner behavior.
    pub preconditioner: PreconditionerClass,
}

/// Injected verification capability for one exact operator/source pair.
///
/// This crate validates the returned grammar and applies admission rules. It
/// does not authenticate implementations of this trait; external authority is
/// a caller/ledger responsibility.
pub trait LinearSystemVerifier {
    /// Stable machine-readable verifier identity.
    fn verifier_id(&self) -> &str;
    /// Verify an exact operator/source pair.
    fn verify(
        &self,
        operator: &dyn LinearOp,
        rhs: &[f64],
    ) -> Result<LinearSystemFinding, LinearVerificationError>;
}

/// Refusal while producing the local verification receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinearVerificationError {
    /// Operator and source dimensions differ.
    Dimension {
        /// Operator dimension.
        operator: usize,
        /// Source length.
        rhs: usize,
    },
    /// A source entry is NaN or infinite.
    NonFiniteSource {
        /// Entry index.
        index: usize,
        /// Exact refused bits.
        bits: u64,
    },
    /// Verifier identity is empty.
    EmptyVerifierId,
    /// The verifier refused the pair.
    Rejected(&'static str),
    /// A positive-definite finding omitted required symmetry/trivial-nullspace
    /// evidence.
    ContradictoryPositiveDefiniteFinding,
    /// An indefinite finding omitted required symmetry evidence.
    ContradictoryIndefiniteFinding,
    /// A projected nullspace had zero dimension.
    EmptyProjectedNullspace,
    /// A projected nullspace exceeded the operator dimension.
    ProjectedNullspaceTooLarge {
        /// Reported nullity.
        dimension: usize,
        /// Operator dimension.
        operator: usize,
    },
}

impl fmt::Display for LinearVerificationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimension { operator, rhs } => {
                write!(
                    f,
                    "linear operator dimension {operator} differs from rhs {rhs}"
                )
            }
            Self::NonFiniteSource { index, bits } => write!(
                f,
                "linear source entry {index} is non-finite (bits 0x{bits:016x})"
            ),
            Self::EmptyVerifierId => f.write_str("linear-system verifier identity is empty"),
            Self::Rejected(reason) => write!(f, "linear-system verifier refused: {reason}"),
            Self::ContradictoryPositiveDefiniteFinding => f.write_str(
                "positive-definite finding requires symmetric evidence and a trivial nullspace",
            ),
            Self::ContradictoryIndefiniteFinding => {
                f.write_str("indefinite finding requires symmetric evidence")
            }
            Self::EmptyProjectedNullspace => {
                f.write_str("projected nullspace dimension must be positive")
            }
            Self::ProjectedNullspaceTooLarge {
                dimension,
                operator,
            } => write!(
                f,
                "projected nullspace dimension {dimension} exceeds operator dimension {operator}"
            ),
        }
    }
}

impl core::error::Error for LinearVerificationError {}

/// Local verification receipt consumed by solver admission.
///
/// This value retains the dimension, verifier identity, and finding, but not a
/// content identity for an opaque operator or source. It is therefore an
/// admission decision input rather than an unforgeable execution capability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedLinearSystem {
    dimension: usize,
    verifier_id: String,
    finding: LinearSystemFinding,
}

impl VerifiedLinearSystem {
    /// Verified operator/source dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Injected verifier identity.
    #[must_use]
    pub fn verifier_id(&self) -> &str {
        &self.verifier_id
    }

    /// Retained structural finding.
    #[must_use]
    pub const fn finding(&self) -> LinearSystemFinding {
        self.finding
    }
}

/// Verify shape/finiteness, invoke a verifier, and retain its coherent finding.
pub fn verify_linear_system<V: LinearSystemVerifier>(
    operator: &dyn LinearOp,
    rhs: &[f64],
    verifier: &V,
) -> Result<VerifiedLinearSystem, LinearVerificationError> {
    if operator.n() != rhs.len() {
        return Err(LinearVerificationError::Dimension {
            operator: operator.n(),
            rhs: rhs.len(),
        });
    }
    for (index, value) in rhs.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(LinearVerificationError::NonFiniteSource {
                index,
                bits: value.to_bits(),
            });
        }
    }
    let verifier_id = verifier.verifier_id().to_owned();
    if verifier_id.is_empty() {
        return Err(LinearVerificationError::EmptyVerifierId);
    }
    let finding = verifier.verify(operator, rhs)?;
    if finding.definiteness == DefinitenessEvidence::PositiveDefinite
        && (finding.symmetry != SymmetryEvidence::Symmetric
            || finding.nullspace != NullspaceEvidence::Trivial)
    {
        return Err(LinearVerificationError::ContradictoryPositiveDefiniteFinding);
    }
    if finding.definiteness == DefinitenessEvidence::Indefinite
        && finding.symmetry != SymmetryEvidence::Symmetric
    {
        return Err(LinearVerificationError::ContradictoryIndefiniteFinding);
    }
    if matches!(
        finding.nullspace,
        NullspaceEvidence::Projected { dimension: 0 }
    ) {
        return Err(LinearVerificationError::EmptyProjectedNullspace);
    }
    if let NullspaceEvidence::Projected { dimension } = finding.nullspace
        && dimension > operator.n()
    {
        return Err(LinearVerificationError::ProjectedNullspaceTooLarge {
            dimension,
            operator: operator.n(),
        });
    }
    Ok(VerifiedLinearSystem {
        dimension: operator.n(),
        verifier_id,
        finding,
    })
}

/// Named Krylov algorithm subject to structural admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearSolverKind {
    /// Conjugate gradients.
    Cg,
    /// MINRES.
    Minres,
    /// Restarted GMRES with a fixed preconditioner.
    Gmres,
    /// Flexible GMRES with a logical-iteration-keyed preconditioner.
    Fgmres,
}

/// Typed refusal from solver selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverAdmissionError {
    /// Source compatibility was absent or negative.
    SourceNotCompatible,
    /// A possible nullspace remains unresolved.
    NullspaceUnresolved,
    /// The requested method requires verified symmetry.
    SymmetryRequired,
    /// CG requires verified positive definiteness and trivial nullspace.
    PositiveDefiniteRequired,
    /// MINRES is reserved for verified symmetric-indefinite systems.
    IndefiniteRequired,
    /// The preconditioner class is incompatible with the method.
    PreconditionerIncompatible {
        /// Requested solver.
        solver: LinearSolverKind,
        /// Observed preconditioner class.
        preconditioner: PreconditionerClass,
    },
}

impl fmt::Display for SolverAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceNotCompatible => f.write_str("linear source compatibility is not verified"),
            Self::NullspaceUnresolved => {
                f.write_str("linear operator nullspace remains unresolved")
            }
            Self::SymmetryRequired => f.write_str("requested solver requires verified symmetry"),
            Self::PositiveDefiniteRequired => {
                f.write_str("CG requires verified positive definiteness and trivial nullspace")
            }
            Self::IndefiniteRequired => {
                f.write_str("MINRES requires a verified symmetric-indefinite operator")
            }
            Self::PreconditionerIncompatible {
                solver,
                preconditioner,
            } => write!(
                f,
                "{solver:?} does not admit {preconditioner:?} preconditioner behavior"
            ),
        }
    }
}

impl core::error::Error for SolverAdmissionError {}

/// Solver-choice decision receipt for one local verification finding.
///
/// Raw Krylov state constructors remain available for low-level numerical
/// kernels. Callers that require authorization must bind this receipt to the
/// exact operator/source identity in their ledger before execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedLinearSolver {
    kind: LinearSolverKind,
    verified: VerifiedLinearSystem,
}

impl AdmittedLinearSolver {
    /// Admitted algorithm.
    #[must_use]
    pub const fn kind(&self) -> LinearSolverKind {
        self.kind
    }

    /// Verification wrapper used for admission.
    #[must_use]
    pub const fn verified(&self) -> &VerifiedLinearSystem {
        &self.verified
    }
}

/// Apply algorithm-specific admission rules to a retained finding.
pub fn admit_linear_solver(
    kind: LinearSolverKind,
    verified: VerifiedLinearSystem,
) -> Result<AdmittedLinearSolver, SolverAdmissionError> {
    let finding = verified.finding;
    if finding.source != SourceCompatibility::Compatible {
        return Err(SolverAdmissionError::SourceNotCompatible);
    }
    if finding.nullspace == NullspaceEvidence::Unresolved {
        return Err(SolverAdmissionError::NullspaceUnresolved);
    }
    match kind {
        LinearSolverKind::Cg => {
            if finding.symmetry != SymmetryEvidence::Symmetric {
                return Err(SolverAdmissionError::SymmetryRequired);
            }
            if finding.definiteness != DefinitenessEvidence::PositiveDefinite
                || finding.nullspace != NullspaceEvidence::Trivial
            {
                return Err(SolverAdmissionError::PositiveDefiniteRequired);
            }
            if !matches!(
                finding.preconditioner,
                PreconditionerClass::None | PreconditionerClass::FixedSpd
            ) {
                return Err(SolverAdmissionError::PreconditionerIncompatible {
                    solver: kind,
                    preconditioner: finding.preconditioner,
                });
            }
        }
        LinearSolverKind::Minres => {
            if finding.symmetry != SymmetryEvidence::Symmetric {
                return Err(SolverAdmissionError::SymmetryRequired);
            }
            if finding.definiteness != DefinitenessEvidence::Indefinite {
                return Err(SolverAdmissionError::IndefiniteRequired);
            }
            if !matches!(
                finding.preconditioner,
                PreconditionerClass::None | PreconditionerClass::FixedSpd
            ) {
                return Err(SolverAdmissionError::PreconditionerIncompatible {
                    solver: kind,
                    preconditioner: finding.preconditioner,
                });
            }
        }
        LinearSolverKind::Gmres => {
            if finding.preconditioner == PreconditionerClass::Variable {
                return Err(SolverAdmissionError::PreconditionerIncompatible {
                    solver: kind,
                    preconditioner: finding.preconditioner,
                });
            }
        }
        LinearSolverKind::Fgmres => {}
    }
    Ok(AdmittedLinearSolver { kind, verified })
}

/// A deterministic flexible preconditioner keyed by logical inner iteration.
/// Implementations must be pure functions of `(logical_iteration, residual)`
/// for checkpoint/replay equality.
pub trait FlexiblePreconditioner {
    /// Apply the selected inverse approximation.
    fn apply(&self, logical_iteration: usize, residual: &[f64], output: &mut [f64]);
}

impl<T> FlexiblePreconditioner for T
where
    T: Precond + ?Sized,
{
    fn apply(&self, _logical_iteration: usize, residual: &[f64], output: &mut [f64]) {
        Precond::apply(self, residual, output);
    }
}

/// Resumable flexible GMRES. Checkpoints occur at restart-cycle boundaries;
/// `clone()` is the complete state.
///
/// Caller invariant: every resume must use the exact operator, right-hand
/// side, and logical-iteration preconditioner policy used to construct the
/// state. The opaque operator/RHS identity is not retained or authenticated.
#[derive(Debug, Clone)]
pub struct FgmresState {
    /// Current iterate.
    pub x: Vec<f64>,
    /// Restart length.
    pub restart: usize,
    bnorm: f64,
    rel: f64,
    /// Inner iterations completed across resumes.
    pub iters: usize,
    /// True relative residual after each completed cycle.
    pub history: Vec<f64>,
}

impl FgmresState {
    /// Start from the zero vector. An exactly zero source has zero residual
    /// even before the first cycle (including no-work and paused reports).
    #[must_use]
    pub fn new(rhs: &[f64], restart: usize) -> Self {
        assert!(restart >= 1, "FGMRES restart length must be positive");
        let bnorm = norm2(rhs);
        Self {
            x: vec![0.0; rhs.len()],
            restart,
            // Only an exactly zero source needs a placeholder denominator.
            // Flooring a nonzero subnormal norm weakens a relative target.
            bnorm: if bnorm == 0.0 { 1.0 } else { bnorm },
            rel: if rhs.iter().all(|&value| value == 0.0) {
                0.0
            } else {
                1.0
            },
            iters: 0,
            history: Vec::new(),
        }
    }

    /// Current true relative residual from the last completed cycle.
    #[must_use]
    pub fn rel_residual(&self) -> f64 {
        self.rel
    }

    /// The typed residual claim: FGMRES recomputes the TRUE Euclidean
    /// relative residual at every cycle end.
    #[must_use]
    pub fn residual_claim(&self) -> crate::krylov::ResidualClaim {
        crate::krylov::ResidualClaim::TrueEuclidean(self.rel)
    }

    /// Run up to `max_cycles` additional restart cycles.
    pub fn run<A: LinearOp, P: FlexiblePreconditioner>(
        &mut self,
        operator: &A,
        preconditioner: &P,
        rhs: &[f64],
        tolerance: f64,
        max_cycles: usize,
    ) -> SolveReport {
        self.run_cycles(
            operator,
            preconditioner,
            rhs,
            tolerance,
            max_cycles,
            &RunControl::new(None),
            SolverCallback::Operator,
        )
    }

    /// Run with cancellation checks before/after every operator and
    /// preconditioner callback and at Arnoldi-column boundaries. A cancelled
    /// or panicking cycle publishes no iterate, residual, iteration count or
    /// history. Earlier completed cycles remain committed. Resume with a fresh
    /// context and the same pure inputs restarts only the unfinished cycle.
    ///
    /// Operators receive the cooperative [`LinearOp::apply_controlled`] hook;
    /// [`crate::CsrOp`] checks within sparse rows. Other callbacks and vector
    /// reductions remain non-preemptible unless their implementation cooperates.
    /// Shape/allocation refusals are reported as [`SolverRunProgress::OperatorFailed`].
    /// Spent callbacks include discarded work. Panics require unwind support.
    pub fn run_cancellable<A: LinearOp, P: FlexiblePreconditioner>(
        &mut self,
        operator: &A,
        preconditioner: &P,
        rhs: &[f64],
        tolerance: f64,
        max_cycles: usize,
        cx: &Cx<'_>,
    ) -> CancellableSolveReport<SolveReport> {
        self.run_controlled(
            operator,
            preconditioner,
            rhs,
            tolerance,
            max_cycles,
            &mut || cx.checkpoint().is_err(),
        )
    }

    /// Predicate-driven form of [`Self::run_cancellable`]. `true` requests
    /// cancellation and is latched for this invocation, even if a later poll
    /// would return `false`. The predicate is checked at the same callback and
    /// numerical boundaries as a Cx; it must be bounded and must not panic.
    /// Retrying the discarded cycle uses a fresh invocation of the predicate.
    pub fn run_controlled<A, P, Cancel>(
        &mut self,
        operator: &A,
        preconditioner: &P,
        rhs: &[f64],
        tolerance: f64,
        max_cycles: usize,
        cancelled: &mut Cancel,
    ) -> CancellableSolveReport<SolveReport>
    where
        A: LinearOp,
        P: FlexiblePreconditioner,
        Cancel: FnMut() -> bool,
    {
        let control = RunControl::new(Some(cancelled));
        let mut report = self.report(tolerance, false);
        if !control.poll() {
            return control.finish(report);
        }
        let n = operator.n();
        if n != self.x.len() || rhs.len() != n {
            control.progress.set(SolverRunProgress::DimensionMismatch {
                expected: self.x.len(),
                actual: if n == self.x.len() { rhs.len() } else { n },
            });
            return control.finish(report);
        }
        for _ in 0..max_cycles {
            if !control.poll() {
                break;
            }
            let mut staged = self.clone();
            let candidate = staged.run_cycles(
                operator,
                preconditioner,
                rhs,
                tolerance,
                1,
                &control,
                SolverCallback::Operator,
            );
            if !control.poll() {
                break;
            }
            *self = staged;
            report = candidate;
            if report.converged || report.diagnosis == Some(StallDiagnosis::Breakdown) {
                break;
            }
        }
        control.finish(report)
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn run_cycles<A: LinearOp, P: FlexiblePreconditioner>(
        &mut self,
        operator: &A,
        preconditioner: &P,
        rhs: &[f64],
        tolerance: f64,
        max_cycles: usize,
        control: &RunControl<'_>,
        operator_role: SolverCallback,
    ) -> SolveReport {
        let n = operator.n();
        assert_eq!(rhs.len(), n, "FGMRES rhs length mismatch");
        assert_eq!(self.x.len(), n, "FGMRES checkpoint dimension mismatch");
        let mut broken = false;
        let mut applied = vec![0.0; n];
        for _ in 0..max_cycles {
            applied.fill(f64::NAN);
            if !control.invoke_operator(operator_role, operator, &self.x, &mut applied) {
                break;
            }
            let mut residual: Vec<f64> = rhs
                .iter()
                .zip(&applied)
                .map(|(right, left)| right - left)
                .collect();
            let beta = norm2(&residual);
            self.rel = beta / self.bnorm;
            if self.rel < tolerance {
                break;
            }
            if !beta.is_finite() || beta == 0.0 {
                broken = true;
                break;
            }
            for value in &mut residual {
                *value /= beta;
            }

            let m = self.restart;
            let mut basis = vec![residual];
            let mut preconditioned_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
            let mut h = vec![0.0; (m + 1) * m];
            let mut cs = vec![0.0f64; m];
            let mut sn = vec![0.0f64; m];
            let mut g = vec![0.0; m + 1];
            g[0] = beta;
            let mut columns = 0usize;
            for column in 0..m {
                let mut z = vec![f64::NAN; n];
                if !control.invoke(SolverCallback::Preconditioner, || {
                    preconditioner.apply(self.iters, &basis[column], &mut z);
                }) {
                    break;
                }
                if z.iter().any(|value| !value.is_finite()) {
                    broken = true;
                    break;
                }
                let mut w = vec![f64::NAN; n];
                if !control.invoke_operator(operator_role, operator, &z, &mut w) {
                    break;
                }
                for (row, vector) in basis.iter().enumerate() {
                    if !control.poll() {
                        break;
                    }
                    let coefficient = dot(vector, &w);
                    h[row * m + column] = coefficient;
                    for (value, basis_value) in w.iter_mut().zip(vector) {
                        *value = coefficient.mul_add(-basis_value, *value);
                    }
                }
                if !control.poll() {
                    break;
                }
                let next_norm = norm2(&w);
                h[(column + 1) * m + column] = next_norm;
                for row in 0..column {
                    let upper = h[row * m + column];
                    let lower = h[(row + 1) * m + column];
                    h[row * m + column] = cs[row].mul_add(upper, sn[row] * lower);
                    h[(row + 1) * m + column] = (-sn[row]).mul_add(upper, cs[row] * lower);
                }
                let diagonal = h[column * m + column];
                // det::hypot, not `f64::hypot`: this denominator sets `cs`/`sn`
                // and the `h` diagonal, so it feeds every later Arnoldi column
                // and the back-substitution. Platform libm hypot diverges
                // across ISAs, which would break the crate's bitwise split-run
                // contract; the det seam is bit-identical on every conforming
                // target.
                let denominator = fs_math::det::hypot(diagonal, next_norm);
                if !denominator.is_finite() || denominator == 0.0 {
                    broken = true;
                    break;
                }
                cs[column] = diagonal / denominator;
                sn[column] = next_norm / denominator;
                h[column * m + column] = denominator;
                h[(column + 1) * m + column] = 0.0;
                g[column + 1] = -sn[column] * g[column];
                g[column] *= cs[column];
                preconditioned_basis.push(z);
                columns = column + 1;
                self.iters += 1;
                if next_norm == 0.0 || g[column + 1].abs() / self.bnorm < tolerance {
                    break;
                }
                for value in &mut w {
                    *value /= next_norm;
                }
                basis.push(w);
            }
            if !control.poll() || broken || columns == 0 {
                break;
            }
            let mut coefficients = vec![0.0; columns];
            for row in (0..columns).rev() {
                if !control.poll() {
                    break;
                }
                let mut value = g[row];
                for column in (row + 1)..columns {
                    value = h[row * m + column].mul_add(-coefficients[column], value);
                }
                let diagonal = h[row * m + row];
                if !diagonal.is_finite() || diagonal == 0.0 {
                    broken = true;
                    break;
                }
                coefficients[row] = value / diagonal;
            }
            if !control.poll() || broken {
                break;
            }
            for (coefficient, vector) in coefficients.iter().zip(&preconditioned_basis) {
                for (value, direction) in self.x.iter_mut().zip(vector) {
                    *value = coefficient.mul_add(*direction, *value);
                }
            }
            applied.fill(f64::NAN);
            if !control.invoke_operator(operator_role, operator, &self.x, &mut applied) {
                break;
            }
            let true_residual: Vec<f64> = rhs
                .iter()
                .zip(&applied)
                .map(|(right, left)| right - left)
                .collect();
            self.rel = norm2(&true_residual) / self.bnorm;
            self.history.push(self.rel);
            if self.rel < tolerance {
                break;
            }
        }
        self.report(tolerance, broken)
    }

    fn report(&self, tolerance: f64, broken: bool) -> SolveReport {
        SolveReport::from_claim_with_diagnosis(
            self.iters,
            self.residual_claim(),
            tolerance,
            self.history.clone(),
            if broken || !self.rel.is_finite() {
                StallDiagnosis::Breakdown
            } else {
                StallDiagnosis::BudgetExhausted
            },
        )
    }
}

/// Nonlinear residual and Jacobian actions at an exact state.
pub trait NonlinearProblem {
    /// State/residual dimension.
    fn dimension(&self) -> usize;
    /// Overwrite `residual` with `F(x)`.
    fn residual(&self, x: &[f64], residual: &mut [f64]);
    /// Overwrite `output` with `J(x) direction`.
    fn jacobian_apply(&self, x: &[f64], direction: &[f64], output: &mut [f64]);
    /// Apply a right inverse-preconditioner approximation at the fixed Newton
    /// point `x`, overwriting every output component. The default is identity.
    ///
    /// `outer_iteration` counts completed Newton attempts; `inner_iteration`
    /// counts FGMRES columns across restart cycles within this attempt, starting
    /// at zero for each new Newton solve. Variable policies must depend only on
    /// these logical keys, `x`, `residual`, and the unchanged problem parameters
    /// so clone/resume keeps the same numerical meaning. An unwritten or
    /// non-finite component refuses the linear solve before publishing a step.
    fn preconditioner_apply(
        &self,
        _x: &[f64],
        _outer_iteration: usize,
        _inner_iteration: usize,
        residual: &[f64],
        output: &mut [f64],
    ) {
        output.copy_from_slice(residual);
    }
}

impl<P: NonlinearProblem + ?Sized> NonlinearProblem for &P {
    fn dimension(&self) -> usize {
        (**self).dimension()
    }

    fn residual(&self, x: &[f64], residual: &mut [f64]) {
        (**self).residual(x, residual);
    }

    fn jacobian_apply(&self, x: &[f64], direction: &[f64], output: &mut [f64]) {
        (**self).jacobian_apply(x, direction, output);
    }

    fn preconditioner_apply(
        &self,
        x: &[f64],
        outer_iteration: usize,
        inner_iteration: usize,
        residual: &[f64],
        output: &mut [f64],
    ) {
        (**self).preconditioner_apply(x, outer_iteration, inner_iteration, residual, output);
    }
}

/// Backtracking line-search controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineSearchConfig {
    /// Armijo sufficient-decrease coefficient in `(0, 1)`.
    pub armijo: f64,
    /// Backtracking multiplier in `(0, 1)`.
    pub contraction: f64,
    /// Smallest admitted step length in `(0, 1]`.
    pub minimum_step: f64,
}

impl Default for LineSearchConfig {
    fn default() -> Self {
        Self {
            armijo: 1.0e-4,
            contraction: 0.5,
            minimum_step: 1.0 / 1024.0,
        }
    }
}

/// Trust-region controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrustRegionConfig {
    /// Initial radius.
    pub initial_radius: f64,
    /// Minimum radius before terminal refusal.
    pub minimum_radius: f64,
    /// Maximum radius.
    pub maximum_radius: f64,
    /// Minimum actual/predicted reduction ratio for acceptance.
    pub acceptance_ratio: f64,
    /// Ratio above which a boundary step expands the radius.
    pub expansion_ratio: f64,
    /// Rejection shrink factor in `(0, 1)`.
    pub shrink: f64,
    /// Acceptance expansion factor greater than one.
    pub expansion: f64,
}

impl Default for TrustRegionConfig {
    fn default() -> Self {
        Self {
            initial_radius: 1.0,
            minimum_radius: 1.0e-12,
            maximum_radius: 1.0e6,
            acceptance_ratio: 0.1,
            expansion_ratio: 0.75,
            shrink: 0.25,
            expansion: 2.0,
        }
    }
}

/// Nonlinear globalization policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Globalization {
    /// Armijo backtracking.
    LineSearch(LineSearchConfig),
    /// Radius-limited Newton step with actual/predicted reduction checks.
    TrustRegion(TrustRegionConfig),
}

/// Newton--Krylov configuration retained in every checkpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonKrylovConfig {
    /// Absolute residual tolerance.
    pub absolute_tolerance: f64,
    /// Relative residual tolerance against the initial norm; 0 stops on the
    /// absolute tolerance alone.
    pub relative_tolerance: f64,
    /// FGMRES restart length.
    pub linear_restart: usize,
    /// Maximum FGMRES cycles per outer iteration.
    pub max_linear_cycles: usize,
    /// Minimum Eisenstat--Walker forcing term.
    pub forcing_minimum: f64,
    /// Maximum Eisenstat--Walker forcing term.
    pub forcing_maximum: f64,
    /// Eisenstat--Walker multiplier.
    pub forcing_gamma: f64,
    /// Eisenstat--Walker exponent.
    pub forcing_exponent: f64,
    /// Globalization policy.
    pub globalization: Globalization,
}

impl NewtonKrylovConfig {
    /// Validate the same controls used when constructing a Newton state.
    /// Residual-only physical endpoint evaluators can admit a policy without
    /// allocating a solver or requiring a differentiable constitutive state.
    ///
    /// # Errors
    /// Returns the constructor's configuration error for invalid controls.
    pub fn validate(self) -> Result<(), NewtonError> {
        validate_newton_config(self)
    }
}

impl Default for NewtonKrylovConfig {
    fn default() -> Self {
        Self {
            absolute_tolerance: 1.0e-12,
            relative_tolerance: 1.0e-10,
            linear_restart: 24,
            max_linear_cycles: 8,
            forcing_minimum: 1.0e-10,
            forcing_maximum: 0.5,
            forcing_gamma: 0.9,
            forcing_exponent: 1.5,
            globalization: Globalization::LineSearch(LineSearchConfig::default()),
        }
    }
}

/// One retained outer-iteration decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GlobalizationDecision {
    /// Line search accepted a step.
    LineSearchAccepted,
    /// Line search exhausted its minimum-step budget.
    LineSearchRejected,
    /// Trust region accepted a step.
    TrustRegionAccepted,
    /// Trust region rejected a step and shrank the radius.
    TrustRegionRejected,
    /// A trial/model quantity was non-finite, so no state update occurred.
    NonFiniteRejected,
}

/// Complete deterministic telemetry for one Newton attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct NewtonIteration {
    /// Zero-based outer iteration.
    pub iteration: usize,
    /// Residual norm before the attempt.
    pub residual_before: f64,
    /// Residual norm after the attempt (unchanged on rejection).
    pub residual_after: f64,
    /// Eisenstat--Walker forcing term.
    pub forcing: f64,
    /// Inner TRUE relative residual `‖b − Jd‖₂/‖b‖₂`, taken from the
    /// inner solve's [`SolveReport::euclidean_rel_residual`] — FGMRES
    /// recomputes it, so the claim is real. `NaN` if the inner solver is
    /// ever swapped for one that reports only an estimate: this field is
    /// a Euclidean claim and refuses to carry a number that is not one.
    pub linear_relative_residual: f64,
    /// Inner iterations.
    pub linear_iterations: usize,
    /// Norm of the unscaled Newton direction.
    pub newton_step_norm: f64,
    /// Accepted/scaled step length relative to the Newton direction.
    pub step_length: f64,
    /// Trust actual/predicted ratio, or `None` for line search/an invalid
    /// nonpositive trust-model prediction.
    pub reduction_ratio: Option<f64>,
    /// Globalization decision.
    pub decision: GlobalizationDecision,
}

/// Typed nonlinear stall/refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NewtonStallDiagnosis {
    /// Caller-provided iteration budget ended while progress remained possible.
    BudgetExhausted,
    /// Accepted residuals remained within five percent over eight accepted steps.
    Plateau,
    /// Inner FGMRES broke down or exhausted its forcing budget.
    LinearSolveFailed(StallDiagnosis),
    /// Backtracking crossed the minimum step without sufficient decrease.
    LineSearchRejected,
    /// Repeated trust rejection exhausted the radius budget.
    TrustRegionRadiusExhausted,
    /// A residual or Jacobian-derived quantity became non-finite.
    NonFinite,
}

/// Construction error for a Newton checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NewtonError {
    /// State and problem dimensions differ.
    Dimension {
        /// Problem dimension.
        problem: usize,
        /// State length.
        state: usize,
    },
    /// Configuration is inconsistent or non-finite.
    InvalidConfig(&'static str),
    /// A state entry is NaN or infinite.
    NonFiniteState {
        /// Outer iteration.
        iteration: usize,
        /// Entry index.
        index: usize,
        /// Exact refused bits.
        bits: u64,
    },
    /// A residual entry is NaN or infinite.
    NonFiniteResidual {
        /// Outer iteration.
        iteration: usize,
        /// Entry index.
        index: usize,
        /// Exact refused bits.
        bits: u64,
    },
    /// Finite residual entries had a norm that was not representable.
    NonFiniteResidualNorm {
        /// Outer iteration.
        iteration: usize,
    },
}

impl fmt::Display for NewtonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dimension { problem, state } => write!(
                f,
                "nonlinear problem dimension {problem} differs from state {state}"
            ),
            Self::InvalidConfig(reason) => write!(f, "invalid Newton--Krylov config: {reason}"),
            Self::NonFiniteState {
                iteration,
                index,
                bits,
            } => write!(
                f,
                "Newton state iteration {iteration} entry {index} is non-finite \
                 (bits 0x{bits:016x})"
            ),
            Self::NonFiniteResidual {
                iteration,
                index,
                bits,
            } => write!(
                f,
                "Newton residual iteration {iteration} entry {index} is non-finite \
                 (bits 0x{bits:016x})"
            ),
            Self::NonFiniteResidualNorm { iteration } => write!(
                f,
                "Newton residual norm at iteration {iteration} is not finite"
            ),
        }
    }
}

impl core::error::Error for NewtonError {}

/// Resumable Newton--Krylov state. Every field needed for the next outer
/// attempt is plain cloneable data.
///
/// Caller invariant: every resume must use the exact problem implementation
/// and parameterization used at construction. Same-dimension problem identity
/// is not retained or authenticated by this lower-layer numerical state.
#[derive(Debug, Clone)]
pub struct NewtonKrylovState {
    /// Current state vector.
    pub x: Vec<f64>,
    residual: Vec<f64>,
    residual_norm: f64,
    initial_residual_norm: f64,
    previous_residual_norm: f64,
    trust_radius: f64,
    config: NewtonKrylovConfig,
    terminal: Option<NewtonStallDiagnosis>,
    /// Outer attempts completed across resumes.
    pub iterations: usize,
    /// Complete outer telemetry.
    pub history: Vec<NewtonIteration>,
}

/// Snapshot report from a Newton state.
#[derive(Debug, Clone, PartialEq)]
pub struct NewtonReport {
    /// Outer attempts completed.
    pub iterations: usize,
    /// Current residual norm.
    pub residual_norm: f64,
    /// Absolute/relative target met.
    pub converged: bool,
    /// Full retained iteration telemetry.
    pub history: Vec<NewtonIteration>,
    /// Present iff not converged.
    pub diagnosis: Option<NewtonStallDiagnosis>,
}

struct JacobianAt<'a, P> {
    problem: &'a P,
    x: &'a [f64],
}

impl<P: NonlinearProblem> LinearOp for JacobianAt<'_, P> {
    fn n(&self) -> usize {
        self.problem.dimension()
    }

    fn apply(&self, direction: &[f64], output: &mut [f64]) {
        self.problem.jacobian_apply(self.x, direction, output);
    }

    // A Jacobian is nonsymmetric in general and `NonlinearProblem` states
    // no transpose action. The Newton step solves only with J (FGMRES), so
    // a transpose is refused: NaN, which no solve converges on.
    fn apply_transpose(&self, _direction: &[f64], output: &mut [f64]) {
        output.fill(f64::NAN);
    }
}

struct PreconditionerAt<'a, P> {
    problem: &'a P,
    x: &'a [f64],
    outer_iteration: usize,
}

impl<P: NonlinearProblem> FlexiblePreconditioner for PreconditionerAt<'_, P> {
    fn apply(&self, logical_iteration: usize, residual: &[f64], output: &mut [f64]) {
        output.fill(f64::NAN);
        self.problem.preconditioner_apply(
            self.x,
            self.outer_iteration,
            logical_iteration,
            residual,
            output,
        );
    }
}

impl NewtonKrylovState {
    /// Evaluate and retain the initial residual.
    pub fn new<P: NonlinearProblem>(
        problem: &P,
        x: Vec<f64>,
        config: NewtonKrylovConfig,
    ) -> Result<Self, NewtonError> {
        validate_newton_config(config)?;
        if problem.dimension() != x.len() {
            return Err(NewtonError::Dimension {
                problem: problem.dimension(),
                state: x.len(),
            });
        }
        let (residual, residual_norm) = evaluate_residual(problem, &x, 0, &RunControl::new(None))?
            .expect("ordinary Newton construction cannot pause");
        let trust_radius = match config.globalization {
            Globalization::LineSearch(_) => 0.0,
            Globalization::TrustRegion(trust) => trust.initial_radius,
        };
        Ok(Self {
            x,
            residual,
            residual_norm,
            initial_residual_norm: residual_norm.max(f64::MIN_POSITIVE),
            previous_residual_norm: residual_norm,
            trust_radius,
            config,
            terminal: None,
            iterations: 0,
            history: Vec::new(),
        })
    }

    /// Current residual norm.
    #[must_use]
    pub fn residual_norm(&self) -> f64 {
        self.residual_norm
    }

    /// Retained configuration.
    #[must_use]
    pub const fn config(&self) -> NewtonKrylovConfig {
        self.config
    }

    /// Run up to `max_iterations` additional outer attempts.
    pub fn run<P: NonlinearProblem>(&mut self, problem: &P, max_iterations: usize) -> NewtonReport {
        assert_eq!(
            problem.dimension(),
            self.x.len(),
            "Newton checkpoint/problem dimension mismatch"
        );
        let control = RunControl::new(None);
        for _ in 0..max_iterations {
            if self.is_converged() || self.terminal.is_some() {
                break;
            }
            self.step(problem, &control);
        }
        self.report()
    }

    /// Run with an explicit cancellation context. Polls before/after residual,
    /// Jacobian and preconditioner callbacks, within inner FGMRES, and between
    /// line-search trials. Each outer attempt is staged; cancellation or an
    /// unwinding callback discards its point, radius, forcing history and
    /// numerical counters. Earlier completed attempts remain committed.
    ///
    /// Resume with a fresh context and the identical pure problem to reproduce
    /// the uninterrupted numerical trajectory. The interrupted attempt is
    /// recomputed; `callbacks` includes its already-spent work. This method
    /// does not make the initial evaluation in [`Self::new`] cancellable, nor
    /// preempt individual callbacks or enforce evaluation/time/memory budgets.
    pub fn run_cancellable<P: NonlinearProblem>(
        &mut self,
        problem: &P,
        max_iterations: usize,
        cx: &Cx<'_>,
    ) -> CancellableSolveReport<NewtonReport> {
        self.run_controlled(problem, max_iterations, &mut || cx.checkpoint().is_err())
    }

    /// Predicate-driven form of [`Self::run_cancellable`], using identical
    /// callback boundaries and atomic outer-attempt publication. `true` is
    /// latched as cancellation for this invocation. The predicate must be
    /// bounded and must not panic; it may retain mutable caller-owned state.
    pub fn run_controlled<P, Cancel>(
        &mut self,
        problem: &P,
        max_iterations: usize,
        cancelled: &mut Cancel,
    ) -> CancellableSolveReport<NewtonReport>
    where
        P: NonlinearProblem,
        Cancel: FnMut() -> bool,
    {
        let control = RunControl::new(Some(cancelled));
        if !control.poll() {
            return control.finish(self.report());
        }
        let dimension = problem.dimension();
        if dimension != self.x.len() {
            control.progress.set(SolverRunProgress::DimensionMismatch {
                expected: self.x.len(),
                actual: dimension,
            });
            return control.finish(self.report());
        }
        for _ in 0..max_iterations {
            if !control.poll() || self.is_converged() || self.terminal.is_some() {
                break;
            }
            let mut staged = self.clone();
            staged.step(problem, &control);
            if !control.poll() {
                break;
            }
            *self = staged;
        }
        control.finish(self.report())
    }

    fn target(&self) -> f64 {
        self.config
            .absolute_tolerance
            .max(self.config.relative_tolerance * self.initial_residual_norm)
    }

    fn is_converged(&self) -> bool {
        self.residual_norm() <= self.target()
    }

    fn record_nonfinite_attempt(
        &mut self,
        iteration: usize,
        residual_before: f64,
        forcing: f64,
        linear_report: &SolveReport,
        direction_norm: f64,
        step_length: f64,
    ) {
        self.history.push(NewtonIteration {
            iteration,
            residual_before,
            residual_after: residual_before,
            forcing,
            linear_relative_residual: linear_report.euclidean_rel_residual().unwrap_or(f64::NAN),
            linear_iterations: linear_report.iters,
            newton_step_norm: direction_norm,
            step_length,
            reduction_ratio: None,
            decision: GlobalizationDecision::NonFiniteRejected,
        });
        self.iterations += 1;
        self.terminal = Some(NewtonStallDiagnosis::NonFinite);
    }

    #[allow(clippy::too_many_lines)] // One atomic outer attempt and its receipt.
    fn step<P: NonlinearProblem>(&mut self, problem: &P, control: &RunControl<'_>) {
        let residual_before = self.residual_norm();
        if !residual_before.is_finite() {
            self.terminal = Some(NewtonStallDiagnosis::NonFinite);
            return;
        }
        let forcing = if self.iterations == 0 {
            self.config.forcing_maximum
        } else {
            let ratio = residual_before / self.previous_residual_norm.max(f64::MIN_POSITIVE);
            let ew =
                self.config.forcing_gamma * fs_math::det::pow(ratio, self.config.forcing_exponent);
            // Eisenstat & Walker (1996) §2.1 / Kelley (1995) §6.2 oversolving guard:
            // once ||F(x_k)|| is near the nonlinear stopping target, driving the linear
            // residual far below 0.5 * target / ||F(x_k)|| cannot speed convergence and
            // causes finite-difference Jv operators to stall at their linearity floor.
            let oversolve_floor = 0.5 * self.target() / residual_before.max(f64::MIN_POSITIVE);
            ew.max(oversolve_floor)
                .clamp(self.config.forcing_minimum, self.config.forcing_maximum)
        };
        let rhs: Vec<f64> = self.residual.iter().map(|value| -*value).collect();
        let jacobian = JacobianAt {
            problem,
            x: &self.x,
        };
        let preconditioner = PreconditionerAt {
            problem,
            x: &self.x,
            outer_iteration: self.iterations,
        };
        let mut linear = FgmresState::new(&rhs, self.config.linear_restart);
        let linear_report = linear.run_cycles(
            &jacobian,
            &preconditioner,
            &rhs,
            forcing,
            self.config.max_linear_cycles,
            control,
            SolverCallback::Jacobian,
        );
        if !control.poll() {
            return;
        }
        if !linear_report.converged {
            self.terminal = Some(NewtonStallDiagnosis::LinearSolveFailed(
                linear_report
                    .diagnosis
                    .unwrap_or(StallDiagnosis::BudgetExhausted),
            ));
            return;
        }
        let direction = linear.x;
        let Some(direction_norm) = finite_norm(&direction) else {
            self.terminal = Some(NewtonStallDiagnosis::NonFinite);
            return;
        };

        let iteration = self.iterations;
        let outcome = match self.config.globalization {
            Globalization::LineSearch(line) => {
                let mut step_length = 1.0;
                let mut last_step_length = step_length;
                let mut accepted = None;
                let mut saw_finite_trial = false;
                while step_length >= line.minimum_step {
                    if !control.poll() {
                        return;
                    }
                    last_step_length = step_length;
                    let trial_x = stepped(&self.x, &direction, step_length);
                    match evaluate_residual(problem, &trial_x, iteration + 1, control) {
                        Ok(None) => return,
                        Ok(Some((trial_residual, trial_norm))) => {
                            saw_finite_trial = true;
                            if trial_norm <= (1.0 - line.armijo * step_length) * residual_before {
                                accepted = Some((trial_x, trial_residual, trial_norm));
                                break;
                            }
                        }
                        Err(_) => {}
                    }
                    step_length *= line.contraction;
                }
                if let Some((trial_x, trial_residual, trial_norm)) = accepted {
                    Some((
                        trial_x,
                        trial_residual,
                        trial_norm,
                        step_length,
                        None,
                        GlobalizationDecision::LineSearchAccepted,
                    ))
                } else {
                    self.history.push(NewtonIteration {
                        iteration,
                        residual_before,
                        residual_after: residual_before,
                        forcing,
                        linear_relative_residual: linear_report
                            .euclidean_rel_residual()
                            .unwrap_or(f64::NAN),
                        linear_iterations: linear_report.iters,
                        newton_step_norm: direction_norm,
                        step_length: last_step_length,
                        reduction_ratio: None,
                        decision: if saw_finite_trial {
                            GlobalizationDecision::LineSearchRejected
                        } else {
                            GlobalizationDecision::NonFiniteRejected
                        },
                    });
                    self.iterations += 1;
                    self.terminal = Some(if saw_finite_trial {
                        NewtonStallDiagnosis::LineSearchRejected
                    } else {
                        NewtonStallDiagnosis::NonFinite
                    });
                    None
                }
            }
            Globalization::TrustRegion(trust) => {
                let step_length = if direction_norm > self.trust_radius {
                    self.trust_radius / direction_norm
                } else {
                    1.0
                };
                let trial_x = stepped(&self.x, &direction, step_length);
                let (trial_residual, trial_norm) =
                    match evaluate_residual(problem, &trial_x, iteration + 1, control) {
                        Ok(None) => return,
                        Ok(Some(evaluated)) => evaluated,
                        Err(_) => {
                            self.record_nonfinite_attempt(
                                iteration,
                                residual_before,
                                forcing,
                                &linear_report,
                                direction_norm,
                                step_length,
                            );
                            return;
                        }
                    };
                let mut jacobian_step = vec![f64::NAN; direction.len()];
                let scaled_direction: Vec<f64> =
                    direction.iter().map(|value| step_length * value).collect();
                if !control.invoke(SolverCallback::Jacobian, || {
                    problem.jacobian_apply(&self.x, &scaled_direction, &mut jacobian_step);
                }) {
                    return;
                }
                if finite_norm(&jacobian_step).is_none() {
                    self.record_nonfinite_attempt(
                        iteration,
                        residual_before,
                        forcing,
                        &linear_report,
                        direction_norm,
                        step_length,
                    );
                    return;
                }
                let linearized: Vec<f64> = self
                    .residual
                    .iter()
                    .zip(jacobian_step)
                    .map(|(residual, change)| residual + change)
                    .collect();
                let Some(linearized_norm) = finite_norm(&linearized) else {
                    self.record_nonfinite_attempt(
                        iteration,
                        residual_before,
                        forcing,
                        &linear_report,
                        direction_norm,
                        step_length,
                    );
                    return;
                };
                let predicted = residual_before - linearized_norm;
                let actual = residual_before - trial_norm;
                if !predicted.is_finite() || !actual.is_finite() {
                    self.record_nonfinite_attempt(
                        iteration,
                        residual_before,
                        forcing,
                        &linear_report,
                        direction_norm,
                        step_length,
                    );
                    return;
                }
                let ratio = if predicted > 0.0 {
                    let ratio = actual / predicted;
                    if !ratio.is_finite() {
                        self.record_nonfinite_attempt(
                            iteration,
                            residual_before,
                            forcing,
                            &linear_report,
                            direction_norm,
                            step_length,
                        );
                        return;
                    }
                    Some(ratio)
                } else {
                    None
                };
                if actual > 0.0 && ratio.is_some_and(|value| value >= trust.acceptance_ratio) {
                    if ratio.is_some_and(|value| value >= trust.expansion_ratio)
                        && step_length < 1.0
                    {
                        self.trust_radius =
                            (self.trust_radius * trust.expansion).min(trust.maximum_radius);
                    }
                    Some((
                        trial_x,
                        trial_residual,
                        trial_norm,
                        step_length,
                        ratio,
                        GlobalizationDecision::TrustRegionAccepted,
                    ))
                } else {
                    self.trust_radius *= trust.shrink;
                    self.history.push(NewtonIteration {
                        iteration,
                        residual_before,
                        residual_after: residual_before,
                        forcing,
                        linear_relative_residual: linear_report
                            .euclidean_rel_residual()
                            .unwrap_or(f64::NAN),
                        linear_iterations: linear_report.iters,
                        newton_step_norm: direction_norm,
                        step_length,
                        reduction_ratio: ratio,
                        decision: GlobalizationDecision::TrustRegionRejected,
                    });
                    self.iterations += 1;
                    if self.trust_radius < trust.minimum_radius {
                        self.terminal = Some(NewtonStallDiagnosis::TrustRegionRadiusExhausted);
                    }
                    None
                }
            }
        };

        if let Some((trial_x, trial_residual, trial_norm, step_length, ratio, decision)) = outcome {
            self.previous_residual_norm = residual_before;
            self.x = trial_x;
            self.residual = trial_residual;
            self.residual_norm = trial_norm;
            self.history.push(NewtonIteration {
                iteration,
                residual_before,
                residual_after: trial_norm,
                forcing,
                linear_relative_residual: linear_report
                    .euclidean_rel_residual()
                    .unwrap_or(f64::NAN),
                linear_iterations: linear_report.iters,
                newton_step_norm: direction_norm,
                step_length,
                reduction_ratio: ratio,
                decision,
            });
            self.iterations += 1;
        }
    }

    fn report(&self) -> NewtonReport {
        let residual_norm = self.residual_norm();
        let converged = self.is_converged();
        let diagnosis = if converged {
            None
        } else if let Some(terminal) = self.terminal {
            Some(terminal)
        } else if nonlinear_plateau(&self.history) {
            Some(NewtonStallDiagnosis::Plateau)
        } else {
            Some(NewtonStallDiagnosis::BudgetExhausted)
        };
        NewtonReport {
            iterations: self.iterations,
            residual_norm,
            converged,
            history: self.history.clone(),
            diagnosis,
        }
    }
}

fn stepped(state: &[f64], direction: &[f64], length: f64) -> Vec<f64> {
    state
        .iter()
        .zip(direction)
        .map(|(value, step)| length.mul_add(*step, *value))
        .collect()
}

fn evaluate_residual<P: NonlinearProblem>(
    problem: &P,
    state: &[f64],
    iteration: usize,
    control: &RunControl<'_>,
) -> Result<Option<(Vec<f64>, f64)>, NewtonError> {
    for (index, value) in state.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(NewtonError::NonFiniteState {
                iteration,
                index,
                bits: value.to_bits(),
            });
        }
    }
    let mut residual = vec![f64::NAN; problem.dimension()];
    if !control.invoke(SolverCallback::Residual, || {
        problem.residual(state, &mut residual);
    }) {
        return Ok(None);
    }
    for (index, value) in residual.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(NewtonError::NonFiniteResidual {
                iteration,
                index,
                bits: value.to_bits(),
            });
        }
    }
    let Some(residual_norm) = finite_norm(&residual) else {
        return Err(NewtonError::NonFiniteResidualNorm { iteration });
    };
    Ok(Some((residual, residual_norm)))
}

fn finite_norm(values: &[f64]) -> Option<f64> {
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let norm = norm2(values);
    norm.is_finite().then_some(norm)
}

fn nonlinear_plateau(history: &[NewtonIteration]) -> bool {
    let accepted: Vec<&NewtonIteration> = history
        .iter()
        .filter(|entry| {
            matches!(
                entry.decision,
                GlobalizationDecision::LineSearchAccepted
                    | GlobalizationDecision::TrustRegionAccepted
            )
        })
        .rev()
        .take(8)
        .collect();
    if accepted.len() < 8 {
        return false;
    }
    let first = accepted[7].residual_before;
    let last = accepted[0].residual_after;
    first.is_finite() && last >= 0.95 * first && last <= 1.05 * first
}

fn validate_newton_config(config: NewtonKrylovConfig) -> Result<(), NewtonError> {
    if !config.absolute_tolerance.is_finite() || config.absolute_tolerance < 0.0 {
        return Err(NewtonError::InvalidConfig(
            "absolute_tolerance must be finite and nonnegative",
        ));
    }
    if !config.relative_tolerance.is_finite()
        || config.relative_tolerance < 0.0
        || config.relative_tolerance > 1.0
    {
        return Err(NewtonError::InvalidConfig(
            "relative_tolerance must be finite and in [0,1]",
        ));
    }
    // The stopping target is max(absolute, relative * initial norm): it must be positive.
    if config.absolute_tolerance == 0.0 && config.relative_tolerance == 0.0 {
        return Err(NewtonError::InvalidConfig(
            "absolute_tolerance and relative_tolerance cannot both be zero",
        ));
    }
    if config.linear_restart == 0 || config.max_linear_cycles == 0 {
        return Err(NewtonError::InvalidConfig(
            "linear restart and cycle budgets must be positive",
        ));
    }
    if !config.forcing_minimum.is_finite()
        || !config.forcing_maximum.is_finite()
        || config.forcing_minimum <= 0.0
        || config.forcing_minimum > config.forcing_maximum
        || config.forcing_maximum >= 1.0
    {
        return Err(NewtonError::InvalidConfig(
            "forcing terms require 0 < minimum <= maximum < 1",
        ));
    }
    if !config.forcing_gamma.is_finite()
        || config.forcing_gamma <= 0.0
        || !config.forcing_exponent.is_finite()
        || config.forcing_exponent <= 0.0
    {
        return Err(NewtonError::InvalidConfig(
            "forcing gamma and exponent must be finite and positive",
        ));
    }
    match config.globalization {
        Globalization::LineSearch(line) => {
            if !line.armijo.is_finite()
                || line.armijo <= 0.0
                || line.armijo >= 1.0
                || !line.contraction.is_finite()
                || line.contraction <= 0.0
                || line.contraction >= 1.0
                || !line.minimum_step.is_finite()
                || line.minimum_step <= 0.0
                || line.minimum_step > 1.0
            {
                return Err(NewtonError::InvalidConfig(
                    "line search requires Armijo/contraction in (0,1) and minimum step in (0,1]",
                ));
            }
        }
        Globalization::TrustRegion(trust) => {
            if !trust.initial_radius.is_finite()
                || !trust.minimum_radius.is_finite()
                || !trust.maximum_radius.is_finite()
                || trust.minimum_radius <= 0.0
                || trust.initial_radius < trust.minimum_radius
                || trust.initial_radius > trust.maximum_radius
                || !trust.acceptance_ratio.is_finite()
                || trust.acceptance_ratio <= 0.0
                || trust.acceptance_ratio >= 1.0
                || !trust.expansion_ratio.is_finite()
                || trust.expansion_ratio <= trust.acceptance_ratio
                || trust.expansion_ratio >= 1.0
                || !trust.shrink.is_finite()
                || trust.shrink <= 0.0
                || trust.shrink >= 1.0
                || !trust.expansion.is_finite()
                || trust.expansion <= 1.0
            {
                return Err(NewtonError::InvalidConfig(
                    "trust radii/ratios/shrink/expansion are inconsistent",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod oversolve_tests {
    use super::*;
    use crate::finite_difference::FallibleFiniteDifference;
    use std::convert::Infallible;

    #[test]
    fn finite_difference_newton_does_not_oversolve_below_fd_floor_near_target() {
        // Large-datum affine+mild-quadratic residual: one-sided FD with h=1e-5 on datum=1e8
        // has a ~2e-7 linearity floor in J_fd v. Without the Eisenstat-Walker oversolving
        // guard, a fast prior drop clamps forcing to 1e-10 right above absolute_tolerance and
        // inner FGMRES hits BudgetExhausted instead of taking one final loose step.
        let datum = 1.0e8_f64;
        let problem = FallibleFiniteDifference::new(2, 1.0e-5, move |x: &[f64]| {
            let h0 = datum + 100.0 * x[0];
            let h1 = datum + 100.0 * x[1];
            let r0 = ((h0 - datum) / 100.0 - 0.35) + 0.02 * (x[0] - 0.35) * (x[0] - 0.35)
                - 0.1 * (x[1] - 0.12);
            let r1 = ((h1 - datum) / 100.0 - 0.12) + 0.03 * (x[1] - 0.12) * (x[1] - 0.12)
                + 0.05 * (x[0] - 0.35);
            Ok::<_, Infallible>(vec![r0, r1])
        })
        .unwrap();
        let config = NewtonKrylovConfig {
            absolute_tolerance: 1.0e-10,
            relative_tolerance: 0.0,
            ..NewtonKrylovConfig::default()
        };
        let mut state = NewtonKrylovState::new(&problem, vec![0.0, 0.0], config).unwrap();
        let report = state.run(&problem, 20);
        assert!(
            report.converged,
            "FD Newton stalled instead of taking final inexact step: {report:?}"
        );
        assert!(report.residual_norm <= 1.0e-10);
        assert!((state.x[0] - 0.35).abs() < 1.0e-9);
        assert!((state.x[1] - 0.12).abs() < 1.0e-9);
    }
}
