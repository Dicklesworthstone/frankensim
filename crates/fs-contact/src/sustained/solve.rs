//! Newton--Krylov solve of sustained forces against an original body response.
//!
//! Only the mechanical force-to-path response is numerically differenced.
//! The nonsmooth contact law keeps one analytic generalized derivative fixed at
//! each Newton point, including disk and normal-mode boundaries. The existing
//! fs-solver owner supplies Newton globalization and FGMRES; this module supplies
//! the contact equations and preserves the first physical source refusal.
//!
//! This is a local candidate solve, not an existence, uniqueness, contact-mode,
//! trajectory, or conservation certificate. The receiving mechanical owner must
//! independently audit the returned candidate before adopting any body state.

use super::{ContactLawError, ContactLinearization, ContactPoint, NaturalMapScales, linearize};
use crate::frictional_multicontact::surfacevel::SurfaceEnergyReceipt;
use crate::frictional_multicontact::{compute_inertia_scale, scale_newton_config};
use fs_math::dd::Dd;
use fs_solver::{
    NewtonError, NewtonKrylovConfig, NewtonKrylovState, NewtonReport, NonlinearProblem,
    SolverRunProgress,
};
use std::cell::{Cell, RefCell};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[cfg(test)]
mod tests;

/// Hard per-island ceiling (`256` 3D contacts = `768` scalar force coordinates).
/// Callers bound individual solves via [`SolveControls::maximum_contacts`].
pub const MAX_CONTACTS: usize = 256;

/// Minimum generalized inertia trace floor matching MuJoCo 4.1.1 `mjMINVAL`.
pub const MIN_INERTIA_TRACE: f64 = crate::frictional_multicontact::MIN_INERTIA_TRACE;

/// Compute MuJoCo 4.1.1's dynamic per-island inverse inertia trace
/// `1.0 / max(MIN_INERTIA_TRACE, sum_{dof in island} M_{dof,dof})`.
#[must_use]
pub fn island_inertia_scale(dof_inertia_diagonal: &[f64]) -> Option<f64> {
    compute_inertia_scale(dof_inertia_diagonal)
}

/// Baseline force-space polishing allowance after numerical convergence.
/// Larger contact sets scale linearly (`max(MAX_FEASIBILITY_REFINEMENTS, 4 * contacts)`)
/// while always spending the caller's original mechanical-response allowance.
pub const MAX_FEASIBILITY_REFINEMENTS: usize = 64;

/// Bounded numerical controls; no field changes the physical contact law.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveControls {
    /// Original Newton--Krylov policy, with residuals measured in N.
    pub newton: NewtonKrylovConfig,
    /// Maximum outer Newton attempts, in 1..=256.
    pub maximum_iterations: usize,
    /// Maximum original mechanical response calls, including final replay.
    pub maximum_response_evaluations: usize,
    /// Positive finite maximum-component force perturbation in N.
    ///
    /// This determines the numerical derivative of the original mechanical
    /// response. It must resolve that owner's integration error and force scale.
    pub difference_step_n: f64,
    /// Positive finite maximum component residual allowed after fresh replay.
    pub force_residual_tolerance_n: f64,
    /// Caller contact budget, in 1..=MAX_CONTACTS.
    pub maximum_contacts: usize,
    /// Optional dynamic per-island inverse inertia trace
    /// `1.0 / max(MIN_INERTIA_TRACE, sum_{dof in island} M_{dof,dof})` matching
    /// MuJoCo 4.1.1 `inertiaScale` (`engine_solver.c:716-726`).
    ///
    /// When `Some(scale)`, `force_residual_tolerance_n`, `difference_step_n`,
    /// and `newton.absolute_tolerance` (plus trust-region radii if configured)
    /// are interpreted in normalized units (`scale * residual <= tolerance`,
    /// i.e. raw force threshold `tolerance / scale`). When `None`, controls are
    /// used directly in raw N (`scale = 1.0`).
    pub inertia_scale: Option<f64>,
    /// Conservative f64-equivalent entry budget for solver-owned storage.
    ///
    /// Includes Krylov bases, the configured restart's Hessenberg matrix,
    /// contact caches, Newton staging, and telemetry. The opaque original body
    /// response owns and must separately bound its own allocation and work.
    pub maximum_workspace_entries: usize,
}

impl SolveControls {
    /// Build default controls sized for up to `maximum_contacts` contacts.
    #[must_use]
    pub fn for_contact_budget(maximum_contacts: usize) -> Self {
        let mut controls = Self::default();
        controls.maximum_contacts = maximum_contacts;
        if let Some(required) = required_workspace_entries(
            maximum_contacts,
            controls.newton.linear_restart,
            controls.newton.max_linear_cycles,
            controls.maximum_iterations,
        ) {
            controls.maximum_workspace_entries = controls.maximum_workspace_entries.max(required);
        }
        controls
    }

    /// Attach a dynamic per-island `inertia_scale` computed from the island's
    /// generalized inertia diagonal `M_{dof,dof}`.
    pub fn with_island_inertia<E>(
        mut self,
        dof_inertia_diagonal: &[f64],
    ) -> Result<Self, SolveError<E>> {
        let scale = island_inertia_scale(dof_inertia_diagonal).ok_or(SolveError::Invalid(
            "finite nonnegative island inertia diagonal required",
        ))?;
        self.inertia_scale = Some(scale);
        Ok(self)
    }
}

impl Default for SolveControls {
    fn default() -> Self {
        Self {
            newton: NewtonKrylovConfig::default(),
            maximum_iterations: 64,
            maximum_response_evaluations: 16_384,
            difference_step_n: 1.0e-4,
            force_residual_tolerance_n: 1.0e-8,
            maximum_contacts: MAX_CONTACTS,
            inertia_scale: None,
            maximum_workspace_entries: 262_144,
        }
    }
}

/// Reusable heap-backed scratch storage for sustained-contact solves.
///
/// Pre-sizing one workspace to the caller's per-island contact budget prevents
/// large stack arrays and removes per-evaluation scratch allocations from the
/// Newton--Krylov loop.
#[derive(Clone, Debug, Default)]
pub struct SustainedSolveWorkspace {
    contact_capacity: usize,
    cached_valid: bool,
    cached_point: Vec<f64>,
    cached_paths_m: Vec<[f64; 3]>,
    cached_blocks: Vec<ContactLinearization>,
    eval_blocks: Vec<ContactLinearization>,
    forces_scratch: Vec<[f64; 3]>,
    shifted: Vec<f64>,
    candidate: Vec<f64>,
    normal_sensitivity: Vec<Option<f64>>,
    previous_negative_gap: Vec<Option<f64>>,
    growth: Vec<f64>,
}

impl SustainedSolveWorkspace {
    /// Allocate reusable scratch storage sized for up to `contact_capacity`
    /// contacts (in `0..=MAX_CONTACTS`).
    pub fn with_contact_capacity(contact_capacity: usize) -> Result<Self, SolveError<()>> {
        if contact_capacity > MAX_CONTACTS {
            return Err(SolveError::Invalid(
                "workspace contact capacity exceeds MAX_CONTACTS",
            ));
        }
        let mut ws = Self::default();
        ws.reserve_contacts(contact_capacity);
        ws.contact_capacity = contact_capacity;
        Ok(ws)
    }

    fn reserve_contacts(&mut self, contacts: usize) {
        let n = contacts.saturating_mul(3);
        self.cached_point
            .reserve(n.saturating_sub(self.cached_point.capacity()));
        self.cached_paths_m
            .reserve(contacts.saturating_sub(self.cached_paths_m.capacity()));
        self.cached_blocks
            .reserve(contacts.saturating_sub(self.cached_blocks.capacity()));
        self.eval_blocks
            .reserve(contacts.saturating_sub(self.eval_blocks.capacity()));
        self.forces_scratch
            .reserve(contacts.saturating_sub(self.forces_scratch.capacity()));
        self.shifted
            .reserve(n.saturating_sub(self.shifted.capacity()));
        self.candidate
            .reserve(n.saturating_sub(self.candidate.capacity()));
        self.normal_sensitivity
            .reserve(contacts.saturating_sub(self.normal_sensitivity.capacity()));
        self.previous_negative_gap
            .reserve(contacts.saturating_sub(self.previous_negative_gap.capacity()));
        self.growth
            .reserve(contacts.saturating_sub(self.growth.capacity()));
    }

    /// Declared or high-water contact capacity.
    #[must_use]
    pub fn contact_capacity(&self) -> usize {
        self.contact_capacity
    }

    /// Live heap capacity owned by this workspace, in bytes.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        use core::mem::size_of;
        (self.cached_point.capacity()
            + self.shifted.capacity()
            + self.candidate.capacity()
            + self.growth.capacity())
            * size_of::<f64>()
            + (self.cached_paths_m.capacity() + self.forces_scratch.capacity())
                * size_of::<[f64; 3]>()
            + (self.cached_blocks.capacity() + self.eval_blocks.capacity())
                * size_of::<ContactLinearization>()
            + (self.normal_sensitivity.capacity() + self.previous_negative_gap.capacity())
                * size_of::<Option<f64>>()
    }
}

/// A numerical candidate and the final independently recomputed path.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveReport {
    /// Applied held force per contact, in [normal, tangent 1, tangent 2] N.
    pub forces_n: Vec<[f64; 3]>,
    /// Final original response: [endpoint gap, tangent slip 1, tangent slip 2] m.
    pub paths_m: Vec<[f64; 3]>,
    /// Unmodified report of the original nonlinear solver.
    pub nonlinear: NewtonReport,
    /// Maximum absolute component of the freshly evaluated contact residual.
    pub maximum_residual_n: f64,
    /// Inverse inertia trace applied during tolerance gating (`1.0` when unscaled).
    pub inertia_scale: f64,
    /// Original mechanical response calls actually spent, including replay.
    pub response_evaluations: usize,
    /// Fresh original-response corrections needed to obtain nonnegative
    /// normal forces and actual endpoint gaps. The Newton receipt above
    /// remains the unmodified nonlinear solve before this feasibility polish.
    pub feasibility_refinements: usize,
    /// External surface-drive energy supplied over the held-force step in J,
    /// computed in double-double precision as `-sum f_t . (duration_s * v_surf_t)`.
    /// Zero for [`solve`] and [`solve_in_workspace`].
    pub surface_drive_work_j: f64,
}

impl SolveReport {
    /// Maximum residual multiplied by the applied per-island `inertia_scale`.
    #[must_use]
    pub fn normalized_residual(&self) -> f64 {
        self.maximum_residual_n * self.inertia_scale
    }
}

/// First source refusal or numerical failure; no Clone bound on source errors.
#[derive(Debug)]
pub enum SolveError<E> {
    /// An invalid control or input domain.
    Invalid(&'static str),
    /// Empty contact count (or legacy count refusal); exceeding `maximum_contacts`
    /// reports [`Self::ContactBudgetExceeded`].
    ContactCount {
        /// Supplied contacts.
        supplied: usize,
        /// Effective maximum.
        maximum: usize,
    },
    /// Supplied contact count exceeds the caller's `maximum_contacts` budget;
    /// contacts are never silently dropped.
    ContactBudgetExceeded {
        /// Contact count demanded by the input.
        demand: usize,
        /// Caller-declared `maximum_contacts` ceiling.
        budget: usize,
    },
    /// Contact-indexed inputs have different lengths.
    Dimensions {
        /// Friction entries.
        contacts: usize,
        /// Scale entries.
        scales: usize,
        /// Force triples.
        forces: usize,
    },
    /// Solver-owned storage would exceed its admitted budget.
    WorkspaceBudget {
        /// Conservative required f64-equivalent entries.
        required_entries: usize,
        /// Caller budget.
        maximum_entries: usize,
    },
    /// The next original response would exceed the caller budget.
    ResponseBudget {
        /// Calls already spent.
        evaluations: usize,
        /// Caller budget.
        maximum: usize,
    },
    /// Cancellation observed before publishing a candidate.
    Cancelled,
    /// Exact original mechanical source error.
    Response(E),
    /// Original response unwound; available only with panic=unwind.
    ResponsePanicked,
    /// Original response did not return one path triple per contact.
    ResponseShape {
        /// Contact count.
        expected: usize,
        /// Returned path triples.
        actual: usize,
    },
    /// A response, difference stencil or action is unrepresentable.
    NonFinite(&'static str),
    /// Original contact-law refusal at a specific contact.
    Law {
        /// Contact index.
        contact: usize,
        /// Exact law error.
        error: ContactLawError,
    },
    /// Exact original Newton constructor/configuration error.
    Newton(NewtonError),
    /// Original controlled solve did not finish its invocation.
    Interrupted {
        /// Native interruption receipt.
        progress: SolverRunProgress,
        /// Native last-committed-state report.
        nonlinear: NewtonReport,
    },
    /// Original solver stopped without numerical convergence.
    NotConverged(NewtonReport),
    /// Bounded actual-force polishing could not obtain nonnegative geometry.
    /// No force/position/gap is published by this refusal.
    Feasibility {
        contact: usize,
        gap_m: f64,
        normal_force_n: f64,
        refinements: usize,
    },
    /// Fresh final response failed the caller's force-residual gate.
    Residual {
        /// Recomputed maximum absolute residual in N.
        maximum_residual_n: f64,
        /// Caller tolerance in N.
        tolerance_n: f64,
        /// Native solver report, retained even if it claimed convergence.
        nonlinear: NewtonReport,
    },
}

impl<E: fmt::Display> fmt::Display for SolveError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "invalid sustained-force solve: {reason}"),
            Self::ContactCount { supplied, maximum } => {
                write!(
                    f,
                    "sustained-force contact count {supplied} outside 1..={maximum}"
                )
            }
            Self::ContactBudgetExceeded { demand, budget } => {
                write!(
                    f,
                    "sustained-force contact demand {demand} exceeds caller budget {budget}"
                )
            }
            Self::Dimensions {
                contacts,
                scales,
                forces,
            } => write!(
                f,
                "sustained-force dimensions differ: {contacts} contacts, {scales} scales, {forces} forces"
            ),
            Self::WorkspaceBudget {
                required_entries,
                maximum_entries,
            } => write!(
                f,
                "sustained-force workspace requires {required_entries} entries, budget {maximum_entries}"
            ),
            Self::ResponseBudget {
                evaluations,
                maximum,
            } => write!(
                f,
                "sustained-force response budget exhausted after {evaluations}/{maximum} calls"
            ),
            Self::Cancelled => write!(f, "sustained-force solve cancelled"),
            Self::Response(error) => write!(f, "original mechanical response: {error}"),
            Self::ResponsePanicked => write!(f, "original mechanical response panicked"),
            Self::ResponseShape { expected, actual } => write!(
                f,
                "original mechanical response returned {actual} paths for {expected} contacts"
            ),
            Self::NonFinite(operation) => {
                write!(f, "non-finite sustained-force operation: {operation}")
            }
            Self::Law { contact, error } => write!(f, "contact {contact}: {error}"),
            Self::Newton(error) => write!(f, "sustained-force Newton solver: {error}"),
            Self::Interrupted { progress, .. } => {
                write!(f, "sustained-force solver interrupted: {progress:?}")
            }
            Self::NotConverged(report) => write!(
                f,
                "sustained-force solver did not converge: {:?}",
                report.diagnosis
            ),
            Self::Feasibility {
                contact,
                gap_m,
                normal_force_n,
                refinements,
            } => write!(
                f,
                "contact {contact} remains infeasible after {refinements} original-response corrections: gap {gap_m} m, normal force {normal_force_n} N"
            ),
            Self::Residual {
                maximum_residual_n,
                tolerance_n,
                ..
            } => write!(
                f,
                "sustained-force replay residual {maximum_residual_n} N exceeds {tolerance_n} N"
            ),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SolveError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Response(error) => Some(error),
            Self::Law { error, .. } => Some(error),
            Self::Newton(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct EffectiveControls {
    inertia_scale: f64,
    newton: NewtonKrylovConfig,
    difference_step_n: f64,
    force_residual_tolerance_n: f64,
}

struct Problem<'a, E, F, C> {
    friction_coefficients: &'a [f64],
    scales: &'a [NaturalMapScales],
    surface_shift: Option<(&'a [[f64; 3]], f64)>,
    controls: SolveControls,
    effective: EffectiveControls,
    response: RefCell<&'a mut F>,
    cancelled: RefCell<&'a mut C>,
    evaluations: Cell<usize>,
    failed: Cell<bool>,
    failure: RefCell<Option<SolveError<E>>>,
    workspace: RefCell<&'a mut SustainedSolveWorkspace>,
}

impl<E, F, C> Problem<'_, E, F, C>
where
    F: FnMut(&[[f64; 3]], &mut dyn FnMut() -> bool) -> Result<Vec<[f64; 3]>, E>,
    C: FnMut() -> bool,
{
    fn fail(&self, error: SolveError<E>) {
        if !self.failed.replace(true) {
            *self.failure.borrow_mut() = Some(error);
        }
    }

    fn take_failure(&self) -> Option<SolveError<E>> {
        self.failure.borrow_mut().take()
    }

    fn poll(&self) -> bool {
        if self.failed.get() {
            return false;
        }
        let stopped = (self.cancelled.borrow_mut())();
        if stopped {
            self.fail(SolveError::Cancelled);
            false
        } else {
            true
        }
    }

    fn checked_point(&self, x: &[f64]) -> bool {
        if x.len() != self.dimension() || x.iter().any(|value| !value.is_finite()) {
            self.fail(SolveError::NonFinite(
                "incomplete or non-finite force coordinates",
            ));
            false
        } else {
            true
        }
    }

    /// Every actual invocation is charged, including refusal, unwind and replay.
    fn evaluate_paths(&self, x: &[f64]) -> Option<Vec<[f64; 3]>> {
        if !self.poll() || !self.checked_point(x) {
            return None;
        }
        let evaluations = self.evaluations.get();
        if evaluations >= self.controls.maximum_response_evaluations {
            self.fail(SolveError::ResponseBudget {
                evaluations,
                maximum: self.controls.maximum_response_evaluations,
            });
            return None;
        }
        self.evaluations.set(evaluations + 1);
        let returned = {
            let mut ws = self.workspace.borrow_mut();
            fill_force_triples(x, &mut ws.forces_scratch);
            let forces: &[[f64; 3]] = &ws.forces_scratch;
            catch_unwind(AssertUnwindSafe(|| {
                (self.response.borrow_mut())(forces, &mut || !self.poll())
            }))
        };
        if self.failed.get() {
            return None;
        }
        let paths = match returned {
            Ok(Ok(paths)) => paths,
            Ok(Err(error)) => {
                self.fail(SolveError::Response(error));
                return None;
            }
            Err(_) => {
                self.fail(SolveError::ResponsePanicked);
                return None;
            }
        };
        if paths.len() != self.friction_coefficients.len() {
            self.fail(SolveError::ResponseShape {
                expected: self.friction_coefficients.len(),
                actual: paths.len(),
            });
            return None;
        }
        if paths.iter().flatten().any(|value| !value.is_finite()) {
            self.fail(SolveError::NonFinite("original mechanical path"));
            return None;
        }
        self.poll().then_some(paths)
    }

    fn linearize_contact(
        &self,
        contact: usize,
        point: ContactPoint,
    ) -> Result<ContactLinearization, ContactLawError> {
        match self.surface_shift {
            None => linearize(point, self.scales[contact]),
            Some((surface_velocities, duration_s)) => linearize_surface(
                point,
                surface_velocities[contact],
                duration_s,
                self.scales[contact],
            ),
        }
    }

    fn max_residual_at(&self, x: &[f64], paths: &[[f64; 3]]) -> Option<f64> {
        let mut ws = self.workspace.borrow_mut();
        ws.eval_blocks.clear();
        for (contact, path) in paths.iter().enumerate() {
            if !self.poll() {
                return None;
            }
            let point = ContactPoint {
                force_n: [x[3 * contact], x[3 * contact + 1], x[3 * contact + 2]],
                gap_m: path[0],
                slip_increment_m: [path[1], path[2]],
                friction_coefficient: self.friction_coefficients[contact],
            };
            match self.linearize_contact(contact, point) {
                Ok(block) => ws.eval_blocks.push(block),
                Err(error) => {
                    self.fail(SolveError::Law { contact, error });
                    return None;
                }
            }
        }
        Some(
            ws.eval_blocks
                .iter()
                .flat_map(|block| &block.residual_n)
                .copied()
                .map(f64::abs)
                .fold(0.0, f64::max),
        )
    }

    fn ensure_linearization(&self, x: &[f64]) -> bool {
        if !self.poll() || !self.checked_point(x) {
            return false;
        }
        {
            let ws = self.workspace.borrow();
            if ws.cached_valid
                && ws.cached_point.len() == x.len()
                && ws
                    .cached_point
                    .iter()
                    .zip(x)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return true;
            }
        }
        let Some(paths_m) = self.evaluate_paths(x) else {
            return false;
        };
        let mut ws = self.workspace.borrow_mut();
        ws.cached_valid = false;
        ws.cached_blocks.clear();
        for (contact, path) in paths_m.iter().enumerate() {
            if !self.poll() {
                return false;
            }
            let point = ContactPoint {
                force_n: [x[3 * contact], x[3 * contact + 1], x[3 * contact + 2]],
                gap_m: path[0],
                slip_increment_m: [path[1], path[2]],
                friction_coefficient: self.friction_coefficients[contact],
            };
            match self.linearize_contact(contact, point) {
                Ok(block) => ws.cached_blocks.push(block),
                Err(error) => {
                    self.fail(SolveError::Law { contact, error });
                    return false;
                }
            }
        }
        ws.cached_point.clear();
        ws.cached_point.extend_from_slice(x);
        ws.cached_paths_m.clear();
        ws.cached_paths_m.extend_from_slice(&paths_m);
        ws.cached_valid = true;
        true
    }
}

impl<E, F, C> NonlinearProblem for Problem<'_, E, F, C>
where
    F: FnMut(&[[f64; 3]], &mut dyn FnMut() -> bool) -> Result<Vec<[f64; 3]>, E>,
    C: FnMut() -> bool,
{
    fn dimension(&self) -> usize {
        3 * self.friction_coefficients.len()
    }

    fn residual(&self, x: &[f64], output: &mut [f64]) {
        output.fill(f64::NAN);
        if output.len() != self.dimension() {
            self.fail(SolveError::Invalid("residual output dimension"));
            return;
        }
        if !self.ensure_linearization(x) {
            return;
        }
        let ws = self.workspace.borrow();
        debug_assert!(ws.cached_valid);
        for (triple, block) in output.chunks_exact_mut(3).zip(&ws.cached_blocks) {
            triple.copy_from_slice(&block.residual_n);
        }
    }

    fn jacobian_apply(&self, x: &[f64], direction: &[f64], output: &mut [f64]) {
        output.fill(f64::NAN);
        if !self.poll() {
            return;
        }
        if direction.len() != self.dimension()
            || output.len() != self.dimension()
            || direction.iter().any(|value| !value.is_finite())
        {
            self.fail(SolveError::Invalid(
                "finite complete Jacobian directions required",
            ));
            return;
        }
        if !self.ensure_linearization(x) {
            return;
        }
        let scale = direction.iter().copied().map(f64::abs).fold(0.0, f64::max);
        if scale == 0.0 {
            output.fill(0.0);
            return;
        }
        let delta = self.effective.difference_step_n / scale;
        if !delta.is_finite() || delta <= 0.0 {
            self.fail(SolveError::NonFinite(
                "mechanical response difference scale",
            ));
            return;
        }
        let mut shifted = {
            let mut ws = self.workspace.borrow_mut();
            let mut buf = core::mem::take(&mut ws.shifted);
            buf.clear();
            buf.extend(
                x.iter()
                    .zip(direction)
                    .map(|(&value, &change)| delta.mul_add(change, value)),
            );
            buf
        };
        if shifted.iter().any(|value| !value.is_finite()) || shifted.as_slice() == x {
            self.workspace.borrow_mut().shifted = shifted;
            self.fail(SolveError::NonFinite(
                "unchanged or non-finite force stencil",
            ));
            return;
        }
        // Difference ONLY the original mechanical path. The cache continues to
        // contain the exact base point and the same fixed contact-law blocks.
        let shifted_paths = self.evaluate_paths(&shifted);
        shifted.clear();
        self.workspace.borrow_mut().shifted = shifted;
        let Some(shifted_paths) = shifted_paths else {
            return;
        };
        let ws = self.workspace.borrow();
        debug_assert!(ws.cached_valid);
        for (contact, shifted_path) in shifted_paths.iter().enumerate() {
            if !self.poll() {
                output.fill(f64::NAN);
                return;
            }
            let force_direction = [
                direction[3 * contact],
                direction[3 * contact + 1],
                direction[3 * contact + 2],
            ];
            let mut path_direction = [0.0; 3];
            for component in 0..3 {
                path_direction[component] =
                    (shifted_path[component] - ws.cached_paths_m[contact][component]) / delta;
            }
            match ws.cached_blocks[contact].action(force_direction, path_direction) {
                Ok(value) => output[3 * contact..3 * contact + 3].copy_from_slice(&value),
                Err(error) => {
                    self.fail(SolveError::Law { contact, error });
                    output.fill(f64::NAN);
                    return;
                }
            }
        }
    }
}

fn fill_force_triples(flat: &[f64], out: &mut Vec<[f64; 3]>) {
    out.clear();
    out.extend(flat.chunks_exact(3).map(|v| [v[0], v[1], v[2]]));
}

fn force_triples(flat: &[f64]) -> Vec<[f64; 3]> {
    flat.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect()
}

fn required_workspace_entries(
    contacts: usize,
    linear_restart: usize,
    max_linear_cycles: usize,
    maximum_iterations: usize,
) -> Option<usize> {
    let n = contacts.checked_mul(3)?;
    let m = linear_restart;
    let m1 = m.checked_add(1)?;
    m1.checked_mul(m)?
        .checked_add(2usize.checked_mul(m1)?.checked_mul(n)?)?
        .checked_add(64usize.checked_mul(n)?)?
        .checked_add(16usize.checked_mul(m)?)?
        .checked_add(64usize.checked_mul(maximum_iterations)?)?
        .checked_add(4usize.checked_mul(m.checked_mul(max_linear_cycles)?.checked_add(1)?)?)?
        .checked_add(64usize.checked_mul(contacts)?)?
        .checked_add(256)
}

fn resolve_effective_controls<E>(
    controls: SolveControls,
) -> Result<EffectiveControls, SolveError<E>> {
    let Some(scale) = controls.inertia_scale else {
        return Ok(EffectiveControls {
            inertia_scale: 1.0,
            newton: controls.newton,
            difference_step_n: controls.difference_step_n,
            force_residual_tolerance_n: controls.force_residual_tolerance_n,
        });
    };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(SolveError::Invalid(
            "inertia_scale must be finite and strictly positive",
        ));
    }
    let difference_step_n = controls.difference_step_n / scale;
    let force_residual_tolerance_n = controls.force_residual_tolerance_n / scale;
    if !difference_step_n.is_finite()
        || difference_step_n <= 0.0
        || !force_residual_tolerance_n.is_finite()
        || force_residual_tolerance_n <= 0.0
    {
        return Err(SolveError::Invalid(
            "inertia-scaled step or force tolerance out of representable range",
        ));
    }
    let newton = scale_newton_config(controls.newton, Some(scale)).ok_or(SolveError::Invalid(
        "inertia-scaled Newton configuration out of representable range",
    ))?;
    newton.validate().map_err(SolveError::Newton)?;
    Ok(EffectiveControls {
        inertia_scale: scale,
        newton,
        difference_step_n,
        force_residual_tolerance_n,
    })
}

fn admit<E>(
    friction_coefficients: &[f64],
    scales: &[NaturalMapScales],
    initial_forces_n: &[[f64; 3]],
    controls: SolveControls,
) -> Result<EffectiveControls, SolveError<E>> {
    if controls.maximum_contacts == 0
        || controls.maximum_contacts > MAX_CONTACTS
        || controls.maximum_iterations == 0
        || controls.maximum_iterations > 256
        || controls.maximum_response_evaluations == 0
        || controls.newton.linear_restart > 64
        || controls.newton.max_linear_cycles > 128
        || !controls.difference_step_n.is_finite()
        || controls.difference_step_n <= 0.0
        || !controls.force_residual_tolerance_n.is_finite()
        || controls.force_residual_tolerance_n <= 0.0
    {
        return Err(SolveError::Invalid(
            "positive finite scales and bounded contact, iteration, restart and cycle budgets required",
        ));
    }
    controls.newton.validate().map_err(SolveError::Newton)?;
    let effective = resolve_effective_controls(controls)?;
    let contacts = friction_coefficients.len();
    if contacts == 0 {
        return Err(SolveError::ContactCount {
            supplied: 0,
            maximum: controls.maximum_contacts,
        });
    }
    if contacts > controls.maximum_contacts {
        return Err(SolveError::ContactBudgetExceeded {
            demand: contacts,
            budget: controls.maximum_contacts,
        });
    }
    if scales.len() != contacts || initial_forces_n.len() != contacts {
        return Err(SolveError::Dimensions {
            contacts,
            scales: scales.len(),
            forces: initial_forces_n.len(),
        });
    }
    if friction_coefficients
        .iter()
        .any(|mu| !mu.is_finite() || *mu < 0.0)
        || initial_forces_n
            .iter()
            .flatten()
            .any(|force| !force.is_finite())
    {
        return Err(SolveError::Invalid(
            "finite initial forces and nonnegative finite friction required",
        ));
    }
    for (contact, scale) in scales.iter().enumerate() {
        scale
            .validate()
            .map_err(|error| SolveError::Law { contact, error })?;
    }
    // Conservative f64-equivalent entries, including vector headers, growth
    // reserve and simultaneously live Newton checkpoints/reports. FGMRES uses
    // the configured restart m even when m exceeds the contact dimension.
    let required_entries = required_workspace_entries(
        contacts,
        controls.newton.linear_restart,
        controls.newton.max_linear_cycles,
        controls.maximum_iterations,
    )
    .ok_or(SolveError::Invalid("workspace size arithmetic overflow"))?;
    if required_entries > controls.maximum_workspace_entries {
        return Err(SolveError::WorkspaceBudget {
            required_entries,
            maximum_entries: controls.maximum_workspace_entries,
        });
    }
    Ok(effective)
}

/// Solve normal configuration complementarity and Coulomb forces jointly.
///
/// `response` must evaluate the supplied held forces against the same accepted
/// original mechanical state every time. It returns one [endpoint normal gap,
/// accumulated tangent slip 1, accumulated tangent slip 2] triple in m per
/// contact, expressed in the same fixed frame as that contact's force in N.
/// It must not mutate accepted physical history. Native material evolution,
/// inertia and all interactions belong inside this original response.
///
/// The callback receives a cancellation predicate so nested original solvers
/// can cooperate without borrowing the outer predicate twice. A source refusal
/// latches permanently and stops further original-response evaluations.
/// Allocation/work inside the callback remains its owner's responsibility.
///
/// A converged iterate is always replayed through a fresh original response,
/// then checked against `force_residual_tolerance_n`. This replay is the last
/// successful response call: a caller may retain its complete original body
/// candidates, verify exact force/path identity, and independently audit them.
/// Negative actual normal gaps or normal forces trigger bounded force-space
/// corrections, followed by another complete original response. Diagonal
/// normal sensitivities come from original mechanical force probes; all
/// contact interactions remain in every subsequent response. No returned path
/// is clamped. The final fresh response must pass the unchanged residual gate
/// and be nonpenetrating. All probes spend the same response budget.
/// Numerical convergence alone does not authorize physical state adoption.
///
/// # Errors
/// Refuses invalid controls/input, resource exhaustion, source errors/unwinds,
/// cancellation, non-finite derivatives, native solver interruption/stall, or a
/// final force residual outside tolerance. The first source error is preserved.
pub fn solve<E>(
    friction_coefficients: &[f64],
    scales: &[NaturalMapScales],
    initial_forces_n: &[[f64; 3]],
    controls: SolveControls,
    response: &mut impl FnMut(&[[f64; 3]], &mut dyn FnMut() -> bool) -> Result<Vec<[f64; 3]>, E>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SolveReport, SolveError<E>> {
    let mut workspace = SustainedSolveWorkspace::default();
    solve_in_workspace(
        friction_coefficients,
        scales,
        initial_forces_n,
        controls,
        &mut workspace,
        response,
        cancelled,
    )
}

/// Evaluate the sustained contact natural map with a contact-frame relative
/// surface velocity `surface_velocity_tangent = [v_t1, v_t2, omega_spin]`
/// (`[m/s, m/s, rad/s]`, `geom_b - geom_a`) held over `duration_s >= 0`.
///
/// Shifts `point.slip_increment_m` by `duration_s * surface_velocity_tangent[0..2]`
/// in double-double precision before calling [`linearize`]. All three components
/// of `surface_velocity_tangent` (including `omega_spin`) are validated finite.
/// When `surface_velocity_tangent[0..2]` is `[0.0, 0.0]` or `duration_s == 0.0`,
/// the evaluation is bit-identical to [`linearize`].
///
/// # Errors
/// Refuses non-finite `surface_velocity_tangent`, negative or non-finite
/// `duration_s`, overflow in the shifted slip increment, or any domain failure
/// reported by [`linearize`].
pub fn linearize_surface(
    mut point: ContactPoint,
    surface_velocity_tangent: [f64; 3],
    duration_s: f64,
    scales: NaturalMapScales,
) -> Result<ContactLinearization, ContactLawError> {
    if surface_velocity_tangent.iter().any(|v| !v.is_finite()) {
        return Err(ContactLawError::Invalid(
            "surface_velocity_tangent must be finite",
        ));
    }
    if !duration_s.is_finite() || duration_s < 0.0 {
        return Err(ContactLawError::Invalid(
            "duration_s must be finite and nonnegative",
        ));
    }
    if duration_s > 0.0 {
        let h = Dd::from_f64(duration_s);
        for axis in 0..2 {
            let sv = surface_velocity_tangent[axis];
            if sv != 0.0 {
                let shifted = Dd::from_f64(point.slip_increment_m[axis]) + h * Dd::from_f64(sv);
                if !shifted.hi.is_finite() || !shifted.lo.is_finite() {
                    return Err(ContactLawError::NonFinite(
                        "surface-shifted tangential slip increment",
                    ));
                }
                let shifted_f64 = shifted.to_f64();
                if !shifted_f64.is_finite() {
                    return Err(ContactLawError::NonFinite(
                        "surface-shifted tangential slip increment",
                    ));
                }
                point.slip_increment_m[axis] = shifted_f64;
            }
        }
    }
    linearize(point, scales)
}

/// Compute the exact double-double tangential first-law energy receipt for a
/// held-force sustained contact step with contact surface velocities:
/// - `source_j = -sum f_t . (duration_s * v_surf_t)` (external belt/roller work)
/// - `stored_j = sum f_t . s_body_t` (tangential work delivered to bodies)
/// - `dissipated_j = (-sum f_t . (s_body_t + duration_s * v_surf_t)).max(0.0)`
/// - `numerical_loss_j = -(sum f_t . (s_body_t + duration_s * v_surf_t)).max(0.0)`
/// - `energy_residual_j = source_j - stored_j - dissipated_j - numerical_loss_j`.
///
/// # Errors
/// Refuses mismatched slice lengths, negative or non-finite `duration_s`,
/// non-finite entries, or double-double overflow.
pub fn surface_step_energy(
    forces_n: &[[f64; 3]],
    body_paths_m: &[[f64; 3]],
    surface_velocities: &[[f64; 3]],
    duration_s: f64,
) -> Result<SurfaceEnergyReceipt, ContactLawError> {
    if forces_n.len() != body_paths_m.len() || forces_n.len() != surface_velocities.len() {
        return Err(ContactLawError::Invalid(
            "forces, body paths, and surface velocities must have equal length",
        ));
    }
    if !duration_s.is_finite() || duration_s < 0.0 {
        return Err(ContactLawError::Invalid(
            "duration_s must be finite and nonnegative",
        ));
    }
    if forces_n.iter().flatten().any(|v| !v.is_finite())
        || body_paths_m.iter().flatten().any(|v| !v.is_finite())
        || surface_velocities.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(ContactLawError::Invalid(
            "forces, body paths, and surface velocities must be finite",
        ));
    }
    let h = Dd::from_f64(duration_s);
    let mut source = Dd::ZERO;
    let mut stored = Dd::ZERO;
    let mut slip_work = Dd::ZERO;
    for ((force, path), sv) in forces_n
        .iter()
        .zip(body_paths_m)
        .zip(surface_velocities)
    {
        for axis in 0..2 {
            let f = Dd::from_f64(force[axis + 1]);
            let s_body = Dd::from_f64(path[axis + 1]);
            let s_surf = h * Dd::from_f64(sv[axis]);
            let s_slip = s_body + s_surf;
            source = source - f * s_surf;
            stored = stored + f * s_body;
            slip_work = slip_work + f * s_slip;
        }
    }
    if !source.hi.is_finite()
        || !source.lo.is_finite()
        || !stored.hi.is_finite()
        || !stored.lo.is_finite()
        || !slip_work.hi.is_finite()
        || !slip_work.lo.is_finite()
    {
        return Err(ContactLawError::NonFinite(
            "sustained surface-drive energy balance",
        ));
    }
    let source_j = source.to_f64();
    let stored_j = stored.to_f64();
    let slip_work_j = slip_work.to_f64();
    if !source_j.is_finite() || !stored_j.is_finite() || !slip_work_j.is_finite() {
        return Err(ContactLawError::NonFinite(
            "sustained surface-drive energy balance",
        ));
    }
    Ok(SurfaceEnergyReceipt::from_balance(
        source_j,
        stored_j,
        (-slip_work_j).max(0.0),
        -slip_work_j.max(0.0),
    ))
}

/// Same contract as [`solve`], reusing caller-owned heap scratch buffers inside
/// `workspace` so hot-path sustained solves avoid repeated allocations.
pub fn solve_in_workspace<E>(
    friction_coefficients: &[f64],
    scales: &[NaturalMapScales],
    initial_forces_n: &[[f64; 3]],
    controls: SolveControls,
    workspace: &mut SustainedSolveWorkspace,
    response: &mut impl FnMut(&[[f64; 3]], &mut dyn FnMut() -> bool) -> Result<Vec<[f64; 3]>, E>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SolveReport, SolveError<E>> {
    solve_core(
        friction_coefficients,
        scales,
        None,
        initial_forces_n,
        controls,
        workspace,
        response,
        cancelled,
    )
}

/// Solve sustained normal/Coulomb forces with per-contact tangential surface
/// velocities `surface_velocities` (`[v_t1, v_t2, omega_spin]`, `geom_b - geom_a`)
/// held across step duration `duration_s >= 0`.
///
/// The caller's `response` returns unmodified **body-relative** displacement
/// paths `[gap, s_body_t1, s_body_t2]` in m. Returned [`SolveReport::paths_m`]
/// preserves those true body paths, while the Coulomb natural map evaluates
/// `s_body_t + duration_s * v_surf_t` and [`SolveReport::surface_drive_work_j`]
/// records exact double-double `-sum f_t . (duration_s * v_surf_t)`.
///
/// When all surface velocities are `[0.0; 3]` or `duration_s == 0.0`, results
/// are bit-identical to [`solve`].
///
/// # Errors
/// Refuses non-finite `surface_velocities`, negative or non-finite `duration_s`,
/// mismatched contact counts, or any failure reported by [`solve`].
#[allow(clippy::too_many_arguments)]
pub fn solve_surface<E>(
    friction_coefficients: &[f64],
    scales: &[NaturalMapScales],
    surface_velocities: &[[f64; 3]],
    duration_s: f64,
    initial_forces_n: &[[f64; 3]],
    controls: SolveControls,
    response: &mut impl FnMut(&[[f64; 3]], &mut dyn FnMut() -> bool) -> Result<Vec<[f64; 3]>, E>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SolveReport, SolveError<E>> {
    let mut workspace = SustainedSolveWorkspace::default();
    solve_surface_in_workspace(
        friction_coefficients,
        scales,
        surface_velocities,
        duration_s,
        initial_forces_n,
        controls,
        &mut workspace,
        response,
        cancelled,
    )
}

/// Same contract as [`solve_surface`], reusing caller-owned heap scratch inside
/// `workspace`.
#[allow(clippy::too_many_arguments)]
pub fn solve_surface_in_workspace<E>(
    friction_coefficients: &[f64],
    scales: &[NaturalMapScales],
    surface_velocities: &[[f64; 3]],
    duration_s: f64,
    initial_forces_n: &[[f64; 3]],
    controls: SolveControls,
    workspace: &mut SustainedSolveWorkspace,
    response: &mut impl FnMut(&[[f64; 3]], &mut dyn FnMut() -> bool) -> Result<Vec<[f64; 3]>, E>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SolveReport, SolveError<E>> {
    if !duration_s.is_finite() || duration_s < 0.0 {
        return Err(SolveError::Invalid(
            "duration_s must be finite and nonnegative",
        ));
    }
    if surface_velocities.len() != friction_coefficients.len() {
        return Err(SolveError::Invalid(
            "surface_velocities length must match contact count",
        ));
    }
    if surface_velocities
        .iter()
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(SolveError::Invalid(
            "surface_velocity_tangent must be finite",
        ));
    }
    let any_shift = duration_s > 0.0
        && surface_velocities
            .iter()
            .any(|sv| sv[0] != 0.0 || sv[1] != 0.0);
    solve_core(
        friction_coefficients,
        scales,
        any_shift.then_some((surface_velocities, duration_s)),
        initial_forces_n,
        controls,
        workspace,
        response,
        cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_core<E>(
    friction_coefficients: &[f64],
    scales: &[NaturalMapScales],
    surface_shift: Option<(&[[f64; 3]], f64)>,
    initial_forces_n: &[[f64; 3]],
    controls: SolveControls,
    workspace: &mut SustainedSolveWorkspace,
    response: &mut impl FnMut(&[[f64; 3]], &mut dyn FnMut() -> bool) -> Result<Vec<[f64; 3]>, E>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<SolveReport, SolveError<E>> {
    let effective = admit(friction_coefficients, scales, initial_forces_n, controls)?;
    let contacts = friction_coefficients.len();
    workspace.reserve_contacts(contacts);
    workspace.cached_valid = false;
    let mut candidate = core::mem::take(&mut workspace.candidate);
    let mut normal_sensitivity = core::mem::take(&mut workspace.normal_sensitivity);
    let mut previous_negative_gap = core::mem::take(&mut workspace.previous_negative_gap);
    let mut growth = core::mem::take(&mut workspace.growth);
    let outcome: Result<SolveReport, SolveError<E>> = (|| {
        let problem = Problem {
            friction_coefficients,
            scales,
            surface_shift,
            controls,
            effective,
            response: RefCell::new(response),
            cancelled: RefCell::new(cancelled),
            evaluations: Cell::new(0),
            failed: Cell::new(false),
            failure: RefCell::new(None),
            workspace: RefCell::new(&mut *workspace),
        };
        if !problem.poll() {
            return Err(problem
                .take_failure()
                .expect("failed poll retains its cause"));
        }
        let initial: Vec<f64> = initial_forces_n.iter().flatten().copied().collect();
        let initialized = NewtonKrylovState::new(&problem, initial, effective.newton);
        if let Some(error) = problem.take_failure() {
            return Err(error);
        }
        let mut nonlinear = initialized.map_err(SolveError::Newton)?;
        let run = nonlinear.run_controlled(&problem, controls.maximum_iterations, &mut || {
            !problem.poll()
        });
        if let Some(error) = problem.take_failure() {
            return Err(error);
        }
        if run.progress != SolverRunProgress::Complete {
            return Err(SolveError::Interrupted {
                progress: run.progress,
                nonlinear: run.report,
            });
        }
        if !run.report.converged {
            return Err(SolveError::NotConverged(run.report));
        }
        candidate.clear();
        candidate.extend_from_slice(&nonlinear.x);
        let mut feasibility_refinements = 0;
        let max_refinements = MAX_FEASIBILITY_REFINEMENTS.max(4 * contacts);
        normal_sensitivity.clear();
        normal_sensitivity.resize(contacts, None);
        previous_negative_gap.clear();
        previous_negative_gap.resize(contacts, None);
        growth.clear();
        growth.resize(contacts, 1.0_f64);
        let (paths_m, maximum_residual_n) = loop {
            // Each candidate, including an adjusted contact force, is evaluated
            // from the caller's unchanged original mechanical predecessor.
            let paths_m = problem.evaluate_paths(&candidate);
            if let Some(error) = problem.take_failure() {
                return Err(error);
            }
            let paths_m = paths_m.expect("successful response retains its paths");
            let maximum_residual_n = problem.max_residual_at(&candidate, &paths_m);
            if let Some(error) = problem.take_failure() {
                return Err(error);
            }
            let maximum_residual_n =
                maximum_residual_n.expect("successful law evaluation retains its residual");
            let infeasible = paths_m
                .iter()
                .enumerate()
                .find(|(i, path)| path[0] < 0.0 || candidate[3 * i] < 0.0);
            // The converged Newton candidate must already satisfy the force gate.
            // Numerical correction probes can lie outside it, just like Newton's
            // own stencils. No final feasible candidate escapes the same gate.
            if (feasibility_refinements == 0 || infeasible.is_none())
                && maximum_residual_n > effective.force_residual_tolerance_n
            {
                return Err(SolveError::Residual {
                    maximum_residual_n,
                    tolerance_n: effective.force_residual_tolerance_n,
                    nonlinear: run.report,
                });
            }
            let Some((index, path)) = infeasible else {
                break (paths_m, maximum_residual_n);
            };
            let normal = candidate[3 * index];
            if feasibility_refinements >= max_refinements {
                return Err(SolveError::Feasibility {
                    contact: index,
                    gap_m: path[0],
                    normal_force_n: normal,
                    refinements: feasibility_refinements,
                });
            }
            if normal < 0.0 {
                // This is a new force trial, never a modification of an accepted
                // body or a returned path. The following complete response decides
                // whether zero normal force is physically admissible. At zero
                // normal force the Coulomb capacity mu*max(n, 0) is zero, so the
                // trial carries no tangential force either. Keeping Newton's
                // tangent would leave a friction force with no normal force,
                // which only the residual tolerance admits.
                candidate[3 * index..3 * index + 3].fill(0.0);
                feasibility_refinements += 1;
                continue;
            }
            let sensitivity = if let Some(value) = normal_sensitivity[index] {
                value
            } else {
                // Measure actual normal mobility. Natural-map conditioning scales
                // are not mechanical stiffnesses and cannot supply this correction.
                let mut shifted = core::mem::take(&mut problem.workspace.borrow_mut().shifted);
                shifted.clear();
                shifted.extend_from_slice(&candidate);
                shifted[3 * index] = (normal + effective.difference_step_n).max(normal.next_up());
                let force_delta = shifted[3 * index] - normal;
                if !force_delta.is_finite() || force_delta <= 0.0 {
                    problem.workspace.borrow_mut().shifted = shifted;
                    return Err(SolveError::NonFinite(
                        "unrepresentable normal-force stencil",
                    ));
                }
                let shifted_paths = problem.evaluate_paths(&shifted);
                shifted.clear();
                problem.workspace.borrow_mut().shifted = shifted;
                if let Some(error) = problem.take_failure() {
                    return Err(error);
                }
                let shifted_paths = shifted_paths.expect("successful normal-force stencil");
                let value = (shifted_paths[index][0] - path[0]) / force_delta;
                if !value.is_finite() || value <= 0.0 {
                    return Err(SolveError::Feasibility {
                        contact: index,
                        gap_m: path[0],
                        normal_force_n: normal,
                        refinements: feasibility_refinements,
                    });
                }
                normal_sensitivity[index] = Some(value);
                value
            };
            // Update one violating force coordinate, then reevaluate all contacts.
            // Coupling is retained by the complete original response. Growth is
            // local and used only when this contact's actual gap has not changed;
            // it never carries a large factor into a newly violated contact.
            if previous_negative_gap[index] == Some(path[0]) {
                growth[index] *= 2.0;
            } else {
                growth[index] = 1.0;
            }
            previous_negative_gap[index] = Some(path[0]);
            let correction = growth[index] * (-path[0] / sensitivity);
            let next = (normal + correction).next_up().max(normal.next_up());
            if !next.is_finite() || next <= normal {
                return Err(SolveError::NonFinite(
                    "unrepresentable unilateral force correction",
                ));
            }
            candidate[3 * index] = next;
            feasibility_refinements += 1;
        };
        if !problem.poll() {
            return Err(problem
                .take_failure()
                .expect("failed poll retains its cause"));
        }
        let forces_n = force_triples(&candidate);
        let surface_drive_work_j = match surface_shift {
            None => 0.0,
            Some((surface_velocities, duration_s)) => {
                let h = Dd::from_f64(duration_s);
                let mut source = Dd::ZERO;
                for (force, sv) in forces_n.iter().zip(surface_velocities) {
                    for axis in 0..2 {
                        source = source - Dd::from_f64(force[axis + 1]) * (h * Dd::from_f64(sv[axis]));
                    }
                }
                if !source.hi.is_finite() || !source.lo.is_finite() {
                    return Err(SolveError::NonFinite("surface-drive work accumulation"));
                }
                let work = source.to_f64();
                if !work.is_finite() {
                    return Err(SolveError::NonFinite("surface-drive work accumulation"));
                }
                work
            }
        };
        Ok(SolveReport {
            forces_n,
            paths_m,
            nonlinear: run.report,
            maximum_residual_n,
            inertia_scale: effective.inertia_scale,
            response_evaluations: problem.evaluations.get(),
            feasibility_refinements,
            surface_drive_work_j,
        })
    })();
    workspace.candidate = candidate;
    workspace.normal_sensitivity = normal_sensitivity;
    workspace.previous_negative_gap = previous_negative_gap;
    workspace.growth = growth;
    workspace.cached_valid = false;
    workspace.contact_capacity = workspace.contact_capacity.max(contacts);
    outcome
}
