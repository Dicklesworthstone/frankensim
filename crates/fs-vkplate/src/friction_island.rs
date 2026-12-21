//! Simultaneous compliant normal contact and unregularized Coulomb friction.
//!
//! Coordinates are `[normal forces, opposing Coulomb pairs, retained scalar
//! tangential forces]`. The caller
//! supplies the fixed Gram response `C = B^T A^-1 B`, with `B = [N, T]`, and
//! paths `[penetrations, T^T(w_next-w_previous)] = predicted - C q`. Thus the
//! tangent coordinates oppose slip; their physical traction is `-q_t`.
//!
//! Normal constitutive secants remain with the caller. Coulomb residuals and
//! fixed generalized derivatives come from `fs-contact::sustained`, while the
//! shared Newton--FGMRES owner supplies globalization and true linear residuals.
//! The pressure-dependent friction capacity makes this Jacobian nonsymmetric.
//! No positive-definite contact matrix, smoothing, or tangential spring is
//! introduced. A successful candidate establishes the stated discrete laws,
//! not existence or uniqueness of the non-associated friction problem. Retained
//! scalar laws supply their own signed force and analytic tangent from frozen
//! history. Their receiving adapter owns the final storage/work/heat check;
//! elastic energy return is not subjected to a dry-friction work-sign gate.

use std::cell::{Cell, RefCell};

use fs_contact::sustained::{
    ContactLawError, ContactLinearization, ContactPoint, NaturalMapScales, linearize,
};
use fs_math::eft::{fused_mul_add, hypot};
use fs_solver::{
    Globalization, LineSearchConfig, NewtonError, NewtonKrylovConfig, NewtonKrylovState,
    NewtonStallDiagnosis, NonlinearProblem,
};

use crate::contact_island::RefusalSite;

/// Accuracy and bounded work for one coupled response component.
#[derive(Clone, Copy, Debug)]
pub struct Controls {
    pub relative_tolerance: f64,
    /// Absolute centered-slip tolerance [m].
    pub displacement_tolerance: f64,
    pub force_tolerance: f64,
    /// Total attempts including force-scale refinements and projected updates.
    /// The body adapter's rounded-pose retries spend this same budget.
    pub max_newton_iterations: usize,
    /// Linear columns per Newton attempt, including any preconditioner probes.
    /// FGMRES uses only complete restarts within the remaining budget.
    pub max_linear_iterations: usize,
    pub linear_restart: usize,
    pub max_backtracks: usize,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-10,
            displacement_tolerance: 1e-14,
            force_tolerance: 1e-12,
            max_newton_iterations: 32,
            max_linear_iterations: 256,
            linear_restart: 24,
            max_backtracks: 24,
        }
    }
}

impl Controls {
    pub(crate) fn validate(self) -> Result<(), SolveError> {
        if !self.relative_tolerance.is_finite()
            || self.relative_tolerance <= 0.0
            || self.relative_tolerance >= 1.0
            || !self.displacement_tolerance.is_finite()
            || self.displacement_tolerance <= 0.0
            || !self.force_tolerance.is_finite()
            || self.force_tolerance <= 0.0
            || self.max_linear_iterations == 0
            || self.linear_restart == 0
            || self.max_backtracks > 1022
        {
            return Err(SolveError::InvalidInput(
                "invalid accuracy or work controls",
            ));
        }
        Ok(())
    }
}

/// One Coulomb pair, linked to its original compliant normal force.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tangential {
    pub normal: usize,
    pub mu: f64,
}

/// Work counts and independently recomputed physical residuals. Residuals are
/// normalized by the declared absolute-plus-relative tolerances; both must be
/// at most one. Friction also checks capacity, duality gap and work sign.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveReport {
    pub newton_iterations: usize,
    /// Jacobian probes plus FGMRES columns attempted, including refused work.
    pub linear_iterations: usize,
    pub compliance_applications: usize,
    pub normal_residual: f64,
    pub friction_residual: f64,
    /// Original retained-law force residual at the common final path.
    pub retained_residual: f64,
    /// Signed work on the bodies, recomputed by the adapter from the accepted
    /// rounded nodal centered slip: `-0.5 * q_t dot (w_next-w_previous)`.
    pub friction_work_j: f64,
    /// Nonnegative physical dissipation, filled by the body adapter after its
    /// final rounded-pose check. Retained-law heat comes from its original
    /// constitutive owner, separately from recoverable interface storage.
    pub dissipated_j: f64,
    /// Change in recoverable tangential interface storage [J]. A negative
    /// value can supply positive body work without violating passivity.
    pub stored_change_j: f64,
    /// Candidates the core accepted and the rounded-pose audit then refused
    /// before this one was published. Their Newton work is in the counts above.
    pub rounded_pose_retries: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SolveError {
    InvalidInput(&'static str),
    InvalidLaw {
        contact: usize,
    },
    InvalidResponse,
    Coulomb {
        friction: usize,
        error: ContactLawError,
    },
    Mindlin {
        contact: usize,
        error: fs_contact::interface_binding::mindlin::SourceMindlinError,
    },
    Newton(NewtonError),
    NoConvergence {
        site: RefusalSite,
        newton_iterations: usize,
        normal_residual: f64,
        friction_residual: f64,
        retained_residual: f64,
        diagnosis: Option<NewtonStallDiagnosis>,
    },
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(reason) => write!(f, "joint contact: {reason}"),
            Self::InvalidLaw { contact } => {
                write!(f, "joint contact {contact}: invalid normal force or slope")
            }
            Self::InvalidResponse => {
                write!(f, "joint contact: non-finite body response or residual")
            }
            Self::Coulomb { friction, error } => write!(f, "joint friction {friction}: {error}"),
            Self::Mindlin { contact, error } => {
                write!(f, "joint Mindlin contact {contact}: {error}")
            }
            Self::Newton(error) => write!(f, "joint contact: {error}"),
            Self::NoConvergence {
                site,
                newton_iterations,
                normal_residual,
                friction_residual,
                retained_residual,
                diagnosis,
            } => write!(
                f,
                "joint contact refused at {site:?} after {newton_iterations} Newton attempts: scaled normal {normal_residual:e}, friction {friction_residual:e}, retained {retained_residual:e}, {diagnosis:?}"
            ),
        }
    }
}

impl std::error::Error for SolveError {}

/// The same Coulomb acceptance and work convention used by the core and its
/// receiving body's final rounded-pose check.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrictionCheck {
    pub residual: f64,
    pub friction_work_j: f64,
    pub work_tolerance_j: f64,
    pub magnitude_n: f64,
    pub stuck: bool,
}

fn tangent_step(diagonal_bound: [f64; 2]) -> Result<f64, ContactLawError> {
    if diagonal_bound.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err(ContactLawError::Invalid(
            "nonnegative finite tangent response bounds required",
        ));
    }
    // Halving first avoids overflow in the sum of finite bounds.
    let average = 0.5 * diagonal_bound[0] + 0.5 * diagonal_bound[1];
    let step = if average > 0.0 { average.recip() } else { 1.0 };
    if step.is_finite() && step > 0.0 {
        Ok(step)
    } else {
        Err(ContactLawError::NonFinite("tangent natural-map scale"))
    }
}

/// What rounding the pose can add to the natural residual: the slip's rounding
/// times the tangent step, times the disk projection's slope, which is one
/// inside the disk and `capacity / |trial|` outside it. No iteration can remove
/// this, and on a lightly loaded contact far from rest it can exceed the force
/// tolerance.
fn pose_rounding_force(
    opposing_force: [f64; 2],
    centered_slip: [f64; 2],
    slip_rounding: [f64; 2],
    capacity: f64,
    step: f64,
) -> f64 {
    let error = step * hypot(slip_rounding[0], slip_rounding[1]);
    let trial = hypot(
        step * centered_slip[0] + opposing_force[0],
        step * centered_slip[1] + opposing_force[1],
    );
    if trial - error > capacity {
        error * capacity / (trial - error)
    } else {
        error
    }
}

/// A zero normal force collapses the disk to a point. Its natural residual
/// is then the opposing force itself. Only specialize when both components
/// of the trial and their norm are representable, even after rounding.
/// The caller has already checked the scale and friction coefficient.
#[inline]
fn collapsed_disk(normal: f64, q: [f64; 2], slip: [f64; 2], step: f64) -> bool {
    const LIMIT: f64 = f64::MAX / 4.0;
    normal == 0.0
        && q[0].abs() <= LIMIT
        && q[1].abs() <= LIMIT
        && (step * slip[0]).abs() <= LIMIT
        && (step * slip[1]).abs() <= LIMIT
}

/// On an unloaded, reaction-free pair the work, cone and natural residuals
/// vanish. Prove that the original scales are finite and the work budget
/// positive before skipping their evaluation. Outside the safe square use
/// the full audit, including its overflow and underflow checks.
#[inline]
fn zero_reaction(
    normal: f64,
    q: [f64; 2],
    slip: [f64; 2],
    predicted: [f64; 2],
    controls: Controls,
) -> bool {
    let limit = f64::MAX.sqrt() * 0.25;
    normal == 0.0
        && q == [0.0; 2]
        && slip[0].abs() <= limit
        && slip[1].abs() <= limit
        && predicted[0].abs() <= limit
        && predicted[1].abs() <= limit
        && controls.relative_tolerance > 0.0
        && controls.relative_tolerance < 1.0
        && controls.force_tolerance > 0.0
        && controls.force_tolerance <= limit
        && controls.displacement_tolerance <= limit
        && controls.force_tolerance * controls.displacement_tolerance > 0.0
}

#[allow(clippy::too_many_arguments)]
fn friction_audit(
    normal_force: f64,
    opposing_force: [f64; 2],
    centered_slip: [f64; 2],
    predicted_slip: [f64; 2],
    mu: f64,
    natural_residual: [f64; 2],
    pose_rounding_n: f64,
    controls: Controls,
) -> Result<FrictionCheck, ContactLawError> {
    let magnitude = hypot(opposing_force[0], opposing_force[1]);
    let slip = hypot(centered_slip[0], centered_slip[1]);
    let capacity = mu * normal_force.max(0.0);
    let force_scale =
        controls.force_tolerance + controls.relative_tolerance * magnitude.max(capacity);
    let predicted = if centered_slip == predicted_slip {
        slip
    } else {
        hypot(predicted_slip[0], predicted_slip[1])
    };
    let slip_scale =
        controls.displacement_tolerance + controls.relative_tolerance * slip.max(predicted);
    let work = fs_math::eft::fused_mul_add(
        opposing_force[0],
        centered_slip[0],
        opposing_force[1] * centered_slip[1],
    );
    let duality_gap = fs_math::eft::fused_mul_add(capacity, slip, -work);
    let work_scale = force_scale * slip
        + slip_scale * magnitude.max(capacity)
        + controls.force_tolerance * controls.displacement_tolerance;
    let residual_norm = if capacity == 0.0 {
        magnitude
    } else {
        hypot(natural_residual[0], natural_residual[1])
    };
    let residual = residual_norm / (force_scale + pose_rounding_n);
    let cone = (magnitude - capacity).max(0.0) / force_scale;
    let duality = duality_gap.abs() / work_scale;
    let wrong_work = (-work).max(0.0) / work_scale;
    if [
        force_scale,
        slip_scale,
        work_scale,
        residual,
        cone,
        duality,
        wrong_work,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || force_scale <= 0.0
        || work_scale <= 0.0
    {
        return Err(ContactLawError::NonFinite(
            "Coulomb physical residual or work budget",
        ));
    }
    Ok(FrictionCheck {
        residual: residual.max(cone).max(duality).max(wrong_work),
        friction_work_j: -0.5 * work,
        work_tolerance_j: 0.5 * work_scale,
        magnitude_n: magnitude,
        stuck: normal_force > 0.0 && slip <= slip_scale,
    })
}

/// Re-evaluate the original Coulomb law at an independently formed final
/// path. A result is admitted only when `residual <= 1` and the caller also
/// admits its original compliant normal law at that same path. `slip_rounding`
/// bounds what rounding the pose put into `centered_slip`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_friction(
    normal_force: f64,
    opposing_force: [f64; 2],
    centered_slip: [f64; 2],
    predicted_slip: [f64; 2],
    mu: f64,
    diagonal_bound: [f64; 2],
    slip_rounding: [f64; 2],
    controls: Controls,
) -> Result<FrictionCheck, ContactLawError> {
    if predicted_slip.iter().any(|v| !v.is_finite()) {
        return Err(ContactLawError::Invalid("finite predicted slip required"));
    }
    let step = tangent_step(diagonal_bound)?;
    if mu.is_finite()
        && mu >= 0.0
        && collapsed_disk(normal_force, opposing_force, centered_slip, step)
        && (step * slip_rounding[0]).abs() <= f64::MAX / 4.0
        && (step * slip_rounding[1]).abs() <= f64::MAX / 4.0
    {
        if zero_reaction(
            normal_force,
            opposing_force,
            centered_slip,
            predicted_slip,
            controls,
        ) {
            let [x, y] = centered_slip;
            let [qx, qy] = opposing_force;
            return Ok(FrictionCheck {
                residual: 0.0,
                friction_work_j: -0.5 * (qx * x + qy * y),
                work_tolerance_j: 0.5
                    * (controls.force_tolerance * hypot(x, y)
                        + controls.force_tolerance * controls.displacement_tolerance),
                magnitude_n: 0.0,
                stuck: false,
            });
        }
        // With zero capacity the cone residual is |q| / force_scale.
        // Pose rounding can only reduce the natural residual below it.
        return friction_audit(
            normal_force,
            opposing_force,
            centered_slip,
            predicted_slip,
            mu,
            opposing_force,
            0.0,
            controls,
        );
    }
    let block = linearize(
        ContactPoint {
            force_n: [normal_force, -opposing_force[0], -opposing_force[1]],
            gap_m: 0.0,
            slip_increment_m: centered_slip,
            friction_coefficient: mu,
        },
        NaturalMapScales {
            normal_n_per_m: 1.0,
            tangent_n_per_m: step,
        },
    )?;
    friction_audit(
        normal_force,
        opposing_force,
        centered_slip,
        predicted_slip,
        mu,
        [block.residual_n[1], block.residual_n[2]],
        pose_rounding_force(
            opposing_force,
            centered_slip,
            slip_rounding,
            mu * normal_force.max(0.0),
            step,
        ),
        controls,
    )
}

// Compile the two rows actually used by the plate once per linearization.
// Classify the derivative selected by fs-contact, never the trial force or
// slip. In particular a disk edge must retain the owner's kink selection.
#[derive(Clone)]
enum TangentRows {
    Identity,
    Slip(f64),
    Coupled(ContactLinearization),
}

impl TangentRows {
    fn from_block(block: ContactLinearization) -> Self {
        let force = &block.force_derivative[1..];
        let path = &block.path_derivative[1..];
        let step = path[0][1];
        if force == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] && path == [[0.0; 3]; 2] {
            Self::Identity
        } else if step >= 1.0
            && force == [[0.0; 3]; 2]
            && path == [[0.0, step, 0.0], [0.0, 0.0, step]]
        {
            Self::Slip(step)
        } else {
            Self::Coupled(block)
        }
    }

    fn diagonal(&self, axis: usize) -> (f64, f64) {
        match self {
            Self::Identity => (1.0, 0.0),
            Self::Slip(step) => (0.0, *step),
            Self::Coupled(block) => (
                block.force_derivative[axis][axis],
                block.path_derivative[axis][axis],
            ),
        }
    }

    // apply_response has checked both direction slices for finiteness.
    // The full action starts at +0. Keep that add for signed zero, and
    // leave steps below one to the full action because a nonzero product
    // could round to -0 before the last zero terms of the row.
    #[inline]
    fn action(&self, force: [f64; 3], slip: [f64; 2]) -> Result<[f64; 2], ContactLawError> {
        match self {
            Self::Identity => Ok([0.0 + force[1], 0.0 + force[2]]),
            Self::Slip(step) => {
                let y = slip.map(|v| 0.0 + step * v);
                if y[0].is_finite() && y[1].is_finite() {
                    Ok(y)
                } else {
                    Err(ContactLawError::NonFinite("fixed derivative action"))
                }
            }
            Self::Coupled(block) => {
                let [_, x, y] = block.action(force, [0.0, slip[0], slip[1]])?;
                Ok([x, y])
            }
        }
    }
}

#[derive(Clone, Default)]
struct Cache {
    valid: bool,
    point: Vec<f64>,
    paths: Vec<f64>,
    residual: Vec<f64>,
    normal_force: Vec<f64>,
    slope: Vec<f64>,
    retained_force: Vec<f64>,
    retained_slope: Vec<f64>,
    tangents: Vec<TangentRows>,
    // Valid only for these derivatives and one refinement's force scales.
    inverse_diagonal: Vec<f64>,
}

/// Linear contact storage retained across samples. The shared Newton--FGMRES
/// implementation owns its Krylov workspace. Numerical continuation uses the
/// supplied previous force; no branch search or uniqueness claim is made.
#[derive(Clone, Default)]
pub(crate) struct Workspace {
    accepted: bool,
    force: Vec<f64>,
    paths: Vec<f64>,
    scales: Vec<f64>,
    tangent_steps: Vec<f64>,
    action_response: Vec<f64>,
    cache: Cache,
}

fn apply_response(
    apply: &mut impl FnMut(&[f64], &mut [f64]),
    applications: &Cell<usize>,
    x: &[f64],
    y: &mut [f64],
) -> Result<(), SolveError> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::InvalidResponse);
    }
    if x.iter().all(|&v| v == 0.0) {
        y.fill(0.0);
        return Ok(());
    }
    applications.set(applications.get() + 1);
    y.fill(f64::NAN);
    apply(x, y);
    if y.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::InvalidResponse);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    cache: &mut Cache,
    x: &[f64],
    predicted: &[f64],
    normal_count: usize,
    tangents: &[Tangential],
    steps: &[f64],
    need_derivatives: bool,
    apply: &mut impl FnMut(&[f64], &mut [f64]),
    normal_law: &mut impl FnMut(usize, f64) -> (f64, f64),
    retained_law: &mut impl FnMut(usize, f64) -> Result<(f64, f64), SolveError>,
    applications: &Cell<usize>,
) -> Result<(), SolveError> {
    // A cache hit is also a finite-input check. Only a point that passed
    // apply_response is published, and we compare every bit, including -0.
    if cache.valid
        && cache.point.len() == x.len()
        && cache
            .point
            .iter()
            .zip(x)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    {
        if need_derivatives && cache.tangents.len() != tangents.len() {
            tangent_rows(cache, x, normal_count, tangents, steps, true)?;
        }
        return Ok(());
    }
    cache.valid = false;
    apply_response(apply, applications, x, &mut cache.paths)?;
    for (path, &free) in cache.paths.iter_mut().zip(predicted) {
        *path = free - *path;
        if !path.is_finite() {
            return Err(SolveError::InvalidResponse);
        }
    }
    for i in 0..normal_count {
        let (force, slope) = normal_law(i, cache.paths[i]);
        if !force.is_finite() || force < 0.0 || !slope.is_finite() || slope < 0.0 {
            return Err(SolveError::InvalidLaw { contact: i });
        }
        cache.normal_force[i] = force;
        cache.slope[i] = slope;
        cache.residual[i] = x[i] - force;
    }
    tangent_rows(cache, x, normal_count, tangents, steps, need_derivatives)?;
    let start = normal_count + 2 * tangents.len();
    for j in 0..cache.retained_force.len() {
        // The caller returns dF/d(centered path), including any midpoint
        // conversion. Unlike a unilateral reaction, stored shear can be signed.
        let (force, slope) = retained_law(j, cache.paths[start + j])?;
        if !force.is_finite() || !slope.is_finite() || slope < 0.0 {
            return Err(SolveError::InvalidResponse);
        }
        cache.retained_force[j] = force;
        cache.retained_slope[j] = slope;
        cache.residual[start + j] = x[start + j] - force;
    }
    if cache.residual.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::InvalidResponse);
    }
    cache.point.copy_from_slice(x);
    cache.valid = true;
    Ok(())
}

/// Most warm starts pass the physical audit without a Newton step. Defer
/// collapsed-disk Jacobians until the first solver request at that point.
/// An incomplete block vector is never consumed by a Krylov action.
fn tangent_rows(
    cache: &mut Cache,
    x: &[f64],
    normal_count: usize,
    tangents: &[Tangential],
    steps: &[f64],
    need_derivatives: bool,
) -> Result<(), SolveError> {
    cache.tangents.clear();
    cache.inverse_diagonal.clear();
    for (j, tangent) in tangents.iter().enumerate() {
        let a = normal_count + 2 * j;
        let slip = [cache.paths[a], cache.paths[a + 1]];
        if !need_derivatives && collapsed_disk(x[tangent.normal], [x[a], x[a + 1]], slip, steps[j])
        {
            cache.residual[a] = x[a];
            cache.residual[a + 1] = x[a + 1];
            continue;
        }
        let block = linearize(
            ContactPoint {
                force_n: [x[tangent.normal], -x[a], -x[a + 1]],
                // The rigid normal row is unused: the compliant law above owns it.
                // A zero placeholder avoids irrelevant normal-trial overflow.
                gap_m: 0.0,
                slip_increment_m: slip,
                friction_coefficient: tangent.mu,
            },
            NaturalMapScales {
                normal_n_per_m: 1.0,
                tangent_n_per_m: steps[j],
            },
        )
        .map_err(|error| SolveError::Coulomb { friction: j, error })?;
        cache.residual[a] = -block.residual_n[1];
        cache.residual[a + 1] = -block.residual_n[2];
        cache.tangents.push(TangentRows::from_block(block));
    }
    Ok(())
}

/// Check physical force laws independently of numerical row scaling and the
/// Newton norm. The duality gap prevents a projection scale from concealing
/// finite sticking slip or a sliding force in the wrong direction.
fn audit(
    cache: &Cache,
    predicted: &[f64],
    normal_count: usize,
    tangents: &[Tangential],
    controls: Controls,
) -> Result<(f64, f64, f64, bool), SolveError> {
    let mut normal = 0.0_f64;
    let mut friction = 0.0_f64;
    let mut retained = 0.0_f64;
    let mut feasible = true;
    for i in 0..normal_count {
        let q = cache.point[i];
        feasible &= q >= 0.0;
        let scale = controls.force_tolerance
            + controls.relative_tolerance * q.abs().max(cache.normal_force[i]);
        let residual = cache.residual[i].abs() / scale;
        if !scale.is_finite() || !residual.is_finite() {
            return Err(SolveError::InvalidResponse);
        }
        normal = normal.max(residual);
    }
    for (j, tangent) in tangents.iter().enumerate() {
        let a = normal_count + 2 * j;
        if zero_reaction(
            cache.point[tangent.normal],
            [cache.point[a], cache.point[a + 1]],
            [cache.paths[a], cache.paths[a + 1]],
            [predicted[a], predicted[a + 1]],
            controls,
        ) {
            continue;
        }
        let checked = friction_audit(
            cache.point[tangent.normal],
            [cache.point[a], cache.point[a + 1]],
            [cache.paths[a], cache.paths[a + 1]],
            [predicted[a], predicted[a + 1]],
            tangent.mu,
            [cache.residual[a], cache.residual[a + 1]],
            0.0,
            controls,
        )
        .map_err(|error| SolveError::Coulomb { friction: j, error })?;
        friction = friction.max(checked.residual);
    }
    let start = normal_count + 2 * tangents.len();
    for (j, &expected) in cache.retained_force.iter().enumerate() {
        let q = cache.point[start + j];
        let scale =
            controls.force_tolerance + controls.relative_tolerance * q.abs().max(expected.abs());
        let residual = cache.residual[start + j].abs() / scale;
        if !scale.is_finite() || !residual.is_finite() {
            return Err(SolveError::InvalidResponse);
        }
        retained = retained.max(residual);
    }
    Ok((normal, friction, retained, feasible))
}

const MAX_FACTOR: usize = 128;

impl Cache {
    // An unloaded contact can still close during a later Newton iterate.
    // Omit only a scaled identity row that already has zero residual,
    // and only for the right preconditioner of this one linearization.
    fn coupled_columns(&self) -> impl Iterator<Item = usize> + '_ {
        let normal = self.slope.len();
        let retained = normal + 2 * self.tangents.len();
        (0..self.residual.len()).filter(move |&i| {
            if self.residual[i] != 0.0 {
                return true;
            }
            if i < normal {
                self.slope[i] != 0.0
            } else if i < retained {
                !matches!(self.tangents[(i - normal) / 2], TangentRows::Identity)
            } else {
                self.retained_slope[i - retained] != 0.0
            }
        })
    }
}

struct Problem<'a, F, L, R> {
    factor: Option<(fs_la::factor::Lu, Vec<usize>)>,
    predicted: &'a [f64],
    normal_count: usize,
    tangents: &'a [Tangential],
    steps: &'a [f64],
    scales: &'a [f64],
    diagonal_bound: &'a [f64],
    apply: RefCell<&'a mut F>,
    normal_law: RefCell<&'a mut L>,
    retained_law: RefCell<&'a mut R>,
    applications: &'a Cell<usize>,
    linear_iterations: &'a Cell<usize>,
    cache: RefCell<&'a mut Cache>,
    action_response: RefCell<&'a mut [f64]>,
    failure: RefCell<Option<SolveError>>,
}

impl<F, L, R> Problem<'_, F, L, R>
where
    F: FnMut(&[f64], &mut [f64]),
    L: FnMut(usize, f64) -> (f64, f64),
    R: FnMut(usize, f64) -> Result<(f64, f64), SolveError>,
{
    fn fail(&self, error: SolveError) {
        let mut failure = self.failure.borrow_mut();
        if failure.is_none() {
            *failure = Some(error);
        }
    }

    // Neighbouring sticking contacts can share nearly dependent slope
    // footprints. A scalar diagonal then misses the soft combinations.
    // Probe the same generalized derivative used by FGMRES, once per axis.
    // Stabilize the tangent force gauge *only* in the right preconditioner.
    // The Jacobian action, true linear residual and force laws stay exact.
    fn factor_at(&mut self, x: &[f64]) {
        self.factor = None;
        if !self.ensure(x) {
            return;
        }
        let indices: Vec<_> = if x.len() <= MAX_FACTOR {
            (0..x.len()).collect()
        } else {
            self.cache
                .borrow()
                .coupled_columns()
                .take(MAX_FACTOR + 1)
                .collect()
        };
        let n = indices.len();
        if n == 0 || n > MAX_FACTOR {
            return;
        }
        let mut matrix = vec![0.0; n * n];
        let mut column = vec![0.0; x.len()];
        let mut unit = vec![0.0; x.len()];
        for (local, &j) in indices.iter().enumerate() {
            unit[j] = 1.0;
            self.linear_iterations.set(self.linear_iterations.get() + 1);
            self.jacobian_apply(x, &unit, &mut column);
            if self.failure.borrow().is_some() {
                return;
            }
            unit[j] = 0.0;
            for (row, &i) in matrix.chunks_exact_mut(n).zip(&indices) {
                row[local] = column[i];
            }
            if (self.normal_count..self.normal_count + 2 * self.tangents.len()).contains(&j) {
                matrix[local * n + local] += f64::EPSILON.sqrt() / self.scales[j];
            }
        }
        if matrix.iter().all(|entry| entry.is_finite()) {
            self.factor = fs_la::factor::lu(&matrix, n).ok().map(|lu| (lu, indices));
        }
    }

    fn ensure(&self, x: &[f64]) -> bool {
        if self.failure.borrow().is_some() {
            return false;
        }
        if x.len() != self.predicted.len() {
            self.fail(SolveError::InvalidResponse);
            return false;
        }
        let result = evaluate(
            &mut self.cache.borrow_mut(),
            x,
            self.predicted,
            self.normal_count,
            self.tangents,
            self.steps,
            true,
            &mut **self.apply.borrow_mut(),
            &mut **self.normal_law.borrow_mut(),
            &mut **self.retained_law.borrow_mut(),
            self.applications,
        );
        if let Err(error) = result {
            self.fail(error);
            false
        } else {
            true
        }
    }

    fn physical_residuals(&self, x: &[f64], controls: Controls) -> Option<(f64, f64, f64, bool)> {
        if !self.ensure(x) {
            return None;
        }
        match audit(
            &self.cache.borrow(),
            self.predicted,
            self.normal_count,
            self.tangents,
            controls,
        ) {
            Ok(result) => Some(result),
            Err(error) => {
                self.fail(error);
                None
            }
        }
    }
}

impl<F, L, R> NonlinearProblem for Problem<'_, F, L, R>
where
    F: FnMut(&[f64], &mut [f64]),
    L: FnMut(usize, f64) -> (f64, f64),
    R: FnMut(usize, f64) -> Result<(f64, f64), SolveError>,
{
    fn dimension(&self) -> usize {
        self.predicted.len()
    }

    fn residual(&self, x: &[f64], output: &mut [f64]) {
        output.fill(f64::NAN);
        if !self.ensure(x) {
            return;
        }
        let cache = self.cache.borrow();
        for i in 0..output.len() {
            output[i] = cache.residual[i] / self.scales[i];
        }
        if output.iter().any(|v| !v.is_finite()) {
            self.fail(SolveError::InvalidResponse);
        }
    }

    fn jacobian_apply(&self, x: &[f64], direction: &[f64], output: &mut [f64]) {
        output.fill(f64::NAN);
        if !self.ensure(x) {
            return;
        }
        let mut response = self.action_response.borrow_mut();
        if let Err(error) = apply_response(
            &mut **self.apply.borrow_mut(),
            self.applications,
            direction,
            &mut response,
        ) {
            self.fail(error);
            return;
        }
        let cache = self.cache.borrow();
        for i in 0..self.normal_count {
            output[i] = fused_mul_add(cache.slope[i], response[i], direction[i]) / self.scales[i];
        }
        for (j, tangent) in self.tangents.iter().enumerate() {
            let a = self.normal_count + 2 * j;
            let action = cache.tangents[j].action(
                [direction[tangent.normal], -direction[a], -direction[a + 1]],
                [-response[a], -response[a + 1]],
            );
            match action {
                Ok([tx, ty]) => {
                    output[a] = -tx / self.scales[a];
                    output[a + 1] = -ty / self.scales[a + 1];
                }
                Err(error) => {
                    self.fail(SolveError::Coulomb { friction: j, error });
                    return;
                }
            }
        }
        let start = self.normal_count + 2 * self.tangents.len();
        for (j, &slope) in cache.retained_slope.iter().enumerate() {
            let i = start + j;
            output[i] = fused_mul_add(slope, response[i], direction[i]) / self.scales[i];
        }
        if output.iter().any(|v| !v.is_finite()) {
            self.fail(SolveError::InvalidResponse);
        }
    }

    fn preconditioner_apply(
        &self,
        x: &[f64],
        _: usize,
        _: usize,
        residual: &[f64],
        output: &mut [f64],
    ) {
        self.linear_iterations.set(self.linear_iterations.get() + 1);
        output.fill(f64::NAN);
        if !self.ensure(x) {
            return;
        }
        if let Some((factor, indices)) = &self.factor {
            if indices.len() == residual.len() {
                output.copy_from_slice(residual);
                factor.solve(output);
            } else {
                let mut rhs = [0.0; MAX_FACTOR];
                for (slot, &i) in rhs.iter_mut().zip(indices) {
                    *slot = residual[i];
                }
                factor.solve(&mut rhs[..indices.len()]);
                for ((value, &r), scale) in output.iter_mut().zip(residual).zip(self.scales) {
                    *value = r * scale;
                }
                for (&i, &value) in indices.iter().zip(&rhs) {
                    output[i] = value;
                }
            }
            if output.iter().all(|value| value.is_finite()) {
                return;
            }
        }
        // All columns of this linearization share the same right scaling.
        // Build it lazily so a warm start or a dense solve pays nothing.
        let mut cache = self.cache.borrow_mut();
        let Cache {
            slope,
            tangents,
            retained_slope,
            inverse_diagonal,
            ..
        } = &mut **cache;
        if inverse_diagonal.is_empty() {
            for (i, &s) in slope.iter().enumerate() {
                let diagonal = fused_mul_add(s, self.diagonal_bound[i], 1.0);
                inverse_diagonal.push(self.scales[i] / diagonal);
            }
            for block in tangents.iter() {
                for axis in 1..=2 {
                    let a = inverse_diagonal.len();
                    let (force, path) = block.diagonal(axis);
                    let diagonal = fused_mul_add(path, self.diagonal_bound[a], force);
                    // A locked sticking direction can have a zero Jacobian row.
                    // Keep identity scaling in that force gauge.
                    inverse_diagonal.push(if diagonal > 0.0 {
                        self.scales[a] / diagonal
                    } else {
                        self.scales[a]
                    });
                }
            }
            for &s in retained_slope.iter() {
                let i = inverse_diagonal.len();
                let diagonal = fused_mul_add(s, self.diagonal_bound[i], 1.0);
                inverse_diagonal.push(self.scales[i] / diagonal);
            }
        }
        for ((out, &r), &inverse) in output.iter_mut().zip(residual).zip(inverse_diagonal.iter()) {
            *out = r * inverse;
        }
        if output.iter().any(|v| !v.is_finite()) {
            self.fail(SolveError::InvalidResponse);
        }
    }
}

impl Workspace {
    pub(crate) fn forces(&self) -> &[f64] {
        if self.accepted { &self.force } else { &[] }
    }
    pub(crate) fn paths(&self) -> &[f64] {
        if self.accepted { &self.paths } else { &[] }
    }

    /// Solve the declared joint laws without publishing any body or material
    /// state. The callback is one fixed symmetric positive-semidefinite Gram
    /// action for this call; normal laws and histories must stay frozen.
    /// `acceptance` is the largest scaled residual, at most one, this call may
    /// return. It tightens the iteration only; `Controls` still defines the
    /// laws' tolerance, which the rounded-pose audit applies at one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve(
        &mut self,
        predicted: &[f64],
        previous_force: &[f64],
        compliance_diagonal_bound: &[f64],
        normal_count: usize,
        tangents: &[Tangential],
        retained_count: usize,
        controls: Controls,
        acceptance: f64,
        mut apply_compliance: impl FnMut(&[f64], &mut [f64]),
        mut normal_law: impl FnMut(usize, f64) -> (f64, f64),
        mut retained_law: impl FnMut(usize, f64) -> Result<(f64, f64), SolveError>,
    ) -> Result<SolveReport, SolveError> {
        self.accepted = false;
        controls.validate()?;
        if !(acceptance > 0.0 && acceptance <= 1.0) {
            return Err(SolveError::InvalidInput("acceptance must lie in (0, 1]"));
        }
        let dimension = tangents
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(normal_count))
            .and_then(|n| n.checked_add(retained_count))
            .ok_or(SolveError::InvalidInput("contact dimensions overflow"))?;
        if predicted.len() != dimension
            || previous_force.len() != dimension
            || compliance_diagonal_bound.len() != dimension
            || predicted
                .iter()
                .chain(previous_force)
                .any(|v| !v.is_finite())
            || previous_force[..normal_count].iter().any(|q| *q < 0.0)
            || compliance_diagonal_bound
                .iter()
                .any(|c| !c.is_finite() || *c < 0.0)
            || tangents
                .iter()
                .any(|t| t.normal >= normal_count || !t.mu.is_finite() || t.mu < 0.0)
        {
            return Err(SolveError::InvalidInput(
                "invalid coordinates, friction, warm forces or diagonal bounds",
            ));
        }
        for v in [
            &mut self.force,
            &mut self.paths,
            &mut self.scales,
            &mut self.action_response,
            &mut self.cache.point,
            &mut self.cache.paths,
            &mut self.cache.residual,
        ] {
            v.resize(dimension, 0.0);
        }
        self.cache.normal_force.resize(normal_count, 0.0);
        self.cache.slope.resize(normal_count, 0.0);
        self.cache.retained_force.resize(retained_count, 0.0);
        self.cache.retained_slope.resize(retained_count, 0.0);
        self.tangent_steps.resize(tangents.len(), 0.0);
        for (j, step) in self.tangent_steps.iter_mut().enumerate() {
            let a = normal_count + 2 * j;
            *step = tangent_step([
                compliance_diagonal_bound[a],
                compliance_diagonal_bound[a + 1],
            ])
            .map_err(|error| SolveError::Coulomb { friction: j, error })?;
        }
        self.force.copy_from_slice(previous_force);
        self.cache.valid = false;
        let applications = Cell::new(0);
        let linear_iterations = Cell::new(0);
        let mut report = SolveReport::default();
        let mut diagnosis = None;
        let restart = controls
            .linear_restart
            .min(controls.max_linear_iterations)
            .min(dimension.max(1));
        let admitted = |normal: f64, friction: f64, retained: f64, feasible: bool| {
            feasible && normal <= acceptance && friction <= acceptance && retained <= acceptance
        };
        let config = NewtonKrylovConfig {
            absolute_tolerance: 0.125 * acceptance,
            relative_tolerance: 0.0,
            linear_restart: restart,
            max_linear_cycles: controls.max_linear_iterations / restart,
            forcing_minimum: 1e-8,
            globalization: Globalization::LineSearch(LineSearchConfig {
                minimum_step: 2.0_f64.powi(-(controls.max_backtracks as i32)),
                ..LineSearchConfig::default()
            }),
            ..NewtonKrylovConfig::default()
        };
        // Keep at least one whole restart after the slow path's probes.
        const REFINE_AFTER: usize = 12;
        const SLIP_GAIN: f64 = 64.0;
        // Reserve at most one bounded principal block. Even when the
        // active set grows again, probes plus Krylov columns stay in budget.
        let probes = dimension.min(MAX_FACTOR);
        let affordable = !tangents.is_empty() && probes <= controls.max_linear_iterations - restart;
        let mut coupled = affordable && dimension <= MAX_FACTOR;
        let mut tried_factor = false;
        for refinement in 0..=2 {
            evaluate(
                &mut self.cache,
                &self.force,
                predicted,
                normal_count,
                tangents,
                &self.tangent_steps,
                false,
                &mut apply_compliance,
                &mut normal_law,
                &mut retained_law,
                &applications,
            )?;
            let (normal, friction, retained, feasible) =
                audit(&self.cache, predicted, normal_count, tangents, controls)?;
            report.normal_residual = normal;
            report.friction_residual = friction;
            report.retained_residual = retained;
            report.compliance_applications = applications.get();
            if admitted(normal, friction, retained, feasible) {
                self.paths.copy_from_slice(&self.cache.paths);
                self.accepted = true;
                return Ok(report);
            }
            if report.newton_iterations == controls.max_newton_iterations {
                diagnosis = Some(NewtonStallDiagnosis::BudgetExhausted);
                break;
            }
            let largest_normal = self
                .cache
                .normal_force
                .iter()
                .copied()
                .chain(self.force[..normal_count].iter().copied().map(f64::abs))
                .fold(0.0, f64::max);
            for i in 0..normal_count {
                // The first solve gives initially open contacts the same
                // load scale as their neighbours. Refinement then uses each
                // candidate's own force for the stricter physical gate.
                let reference = if refinement == 0 {
                    largest_normal
                } else {
                    self.force[i].abs().max(self.cache.normal_force[i])
                };
                self.scales[i] = controls.force_tolerance + controls.relative_tolerance * reference;
            }
            for (j, t) in tangents.iter().enumerate() {
                let a = normal_count + 2 * j;
                let normal_reference = if refinement == 0 {
                    largest_normal
                } else {
                    self.force[t.normal].max(self.cache.normal_force[t.normal])
                };
                let reference =
                    hypot(self.force[a], self.force[a + 1]).max(t.mu * normal_reference);
                let scale = controls.force_tolerance + controls.relative_tolerance * reference;
                self.scales[a] = scale;
                self.scales[a + 1] = scale;
            }
            let start = normal_count + 2 * tangents.len();
            for j in 0..retained_count {
                let reference = self.force[start + j]
                    .abs()
                    .max(self.cache.retained_force[j].abs());
                self.scales[start + j] =
                    controls.force_tolerance + controls.relative_tolerance * reference;
            }
            if self.scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                return Err(SolveError::InvalidResponse);
            }
            // An early linear or line-search refusal also warrants a new
            // preconditioner. Repeating that solve can spend the remainder
            // of the budget without ever reaching the slow-path trigger.
            let use_factor = coupled
                && (report.newton_iterations >= REFINE_AFTER
                    || (refinement > 0 && diagnosis.is_some()));
            // A larger projection step gives tiny sticking slips more
            // weight near a disk edge. Use it on the first coupled
            // refinement. Always replay at the original scale.
            let boost = use_factor
                && !tried_factor
                && self
                    .tangent_steps
                    .iter()
                    .all(|&s| s <= f64::MAX / SLIP_GAIN);
            tried_factor |= use_factor;
            let scaled_steps;
            let steps = if boost {
                scaled_steps = self
                    .tangent_steps
                    .iter()
                    .map(|s| SLIP_GAIN * s)
                    .collect::<Vec<_>>();
                tangent_rows(
                    &mut self.cache,
                    &self.force,
                    normal_count,
                    tangents,
                    &scaled_steps,
                    true,
                )?;
                &scaled_steps
            } else {
                &self.tangent_steps
            };
            // A refinement can reuse the same point with new row scales.
            self.cache.inverse_diagonal.clear();
            let mut problem = Problem {
                factor: None,
                predicted,
                normal_count,
                tangents,
                steps,
                scales: &self.scales,
                diagonal_bound: compliance_diagonal_bound,
                apply: RefCell::new(&mut apply_compliance),
                normal_law: RefCell::new(&mut normal_law),
                retained_law: RefCell::new(&mut retained_law),
                applications: &applications,
                linear_iterations: &linear_iterations,
                cache: RefCell::new(&mut self.cache),
                action_response: RefCell::new(&mut self.action_response),
                failure: RefCell::new(None),
            };
            let mut config = config;
            if use_factor {
                config.max_linear_cycles = (controls.max_linear_iterations - probes) / restart;
            }
            let construction = NewtonKrylovState::new(&problem, self.force.clone(), config);
            if let Some(error) = problem.failure.borrow_mut().take() {
                return Err(error);
            }
            let mut state = construction.map_err(SolveError::Newton)?;
            let remaining = controls.max_newton_iterations - report.newton_iterations;
            for _ in 0..remaining {
                // Count attempted solves even when Krylov refuses before the
                // shared owner's accepted-step counter advances. Refinement
                // never resets the caller's total Newton work budget.
                report.newton_iterations += 1;
                if use_factor {
                    problem.factor_at(&state.x);
                }
                let native = state.run(&problem, 1);
                diagnosis = native.diagnosis;
                if let Some((normal, friction, retained, feasible)) =
                    problem.physical_residuals(&state.x, controls)
                {
                    report.normal_residual = normal;
                    report.friction_residual = friction;
                    report.retained_residual = retained;
                    if admitted(normal, friction, retained, feasible) {
                        break;
                    }
                }
                let stalled = native
                    .diagnosis
                    .is_some_and(|d| d != NewtonStallDiagnosis::BudgetExhausted);
                let backtracking = matches!(&native.history[..], [.., a, b]
                    if a.step_length < 1.0 && b.step_length < 1.0);
                // Stay matrix free on large islands until the search
                // stalls or has spent the cost of an entire block. Short
                // steps alone are common early in a change of active set.
                let spent_half = report.newton_iterations
                    >= controls.max_newton_iterations - report.newton_iterations;
                if affordable
                    && !coupled
                    && problem.failure.borrow().is_none()
                    && refinement < 2
                    && !native.converged
                    && (stalled
                        || (report.newton_iterations >= REFINE_AFTER
                            && (linear_iterations.get() >= probes || (spent_half && backtracking))))
                {
                    let cache = problem.cache.borrow();
                    coupled = cache.tangents.len() == tangents.len()
                        && cache.coupled_columns().take(MAX_FACTOR + 1).count() <= MAX_FACTOR;
                    if coupled {
                        break;
                    }
                }
                if (coupled && refinement == 0 && report.newton_iterations >= REFINE_AFTER)
                    // At a disk edge the amplified map can demand ever
                    // smaller steps. Return to the physical scale while
                    // there is still work left to resolve the corner.
                    || (dimension > MAX_FACTOR && boost && refinement < 2 && backtracking)
                    || problem.failure.borrow().is_some()
                    || native.converged
                    || stalled
                {
                    break;
                }
            }
            report.linear_iterations = linear_iterations.get();
            if let Some(error) = problem.failure.borrow_mut().take() {
                return Err(error);
            }
            drop(problem);
            self.force.copy_from_slice(&state.x);
            // Restore unilateral feasibility before refinement. This is only
            // a new candidate: its complete response and every original law
            // must pass again before any result can be published.
            let mut polished = false;
            for i in 0..normal_count {
                if self.force[i] < 0.0 {
                    self.force[i] = self.cache.normal_force[i];
                    polished = true;
                }
            }
            if polished || boost {
                self.cache.valid = false;
            }
        }
        // A merit-function line search can stall at the last few bits of
        // the force law. Recheck the complete original map even on the last
        // attempt. Spend only unused attempts on a projected Jacobi update.
        let mut previous = f64::INFINITY;
        let mut accelerating = 0_usize;
        let (normal, friction, retained, feasible) = loop {
            evaluate(
                &mut self.cache,
                &self.force,
                predicted,
                normal_count,
                tangents,
                &self.tangent_steps,
                false,
                &mut apply_compliance,
                &mut normal_law,
                &mut retained_law,
                &applications,
            )?;
            let result = audit(&self.cache, predicted, normal_count, tangents, controls)?;
            let (normal, friction, retained, feasible) = result;
            let worst = normal.max(friction);
            if tangents.is_empty()
                || !feasible
                || retained > acceptance
                || worst <= acceptance
                || report.newton_iterations == controls.max_newton_iterations
            {
                break result;
            }
            if worst >= previous || friction <= acceptance {
                accelerating = 0;
            }
            previous = worst;
            if normal > acceptance {
                for i in 0..normal_count {
                    let diagonal =
                        fused_mul_add(self.cache.slope[i], compliance_diagonal_bound[i], 1.);
                    self.force[i] = (self.force[i] - self.cache.residual[i] / diagonal).max(0.);
                }
            }
            if friction > acceptance {
                // The signed residual is q minus the disk projection.
                // Adjacent pads share soft directions. Extrapolate successive
                // projections with the k/(k+3) accelerated gradient schedule,
                // restarting on a rise in the physical residual. A trial may
                // leave the disk, so always replay the complete audit above.
                let k = accelerating as f64;
                let momentum = k / (k + 3.0);
                for i in normal_count..normal_count + 2 * tangents.len() {
                    let projected = self.force[i] - self.cache.residual[i];
                    self.force[i] = if accelerating == 0 {
                        projected
                    } else {
                        projected + momentum * (projected - self.action_response[i])
                    };
                    self.action_response[i] = projected;
                }
                accelerating += 1;
            }
            report.newton_iterations += 1;
            // When an unaccelerated correction rounds away, repeating the
            // same projection cannot move the force or improve the audit.
            if accelerating <= 1 && self.force == self.cache.point {
                break result;
            }
        };
        report.normal_residual = normal;
        report.friction_residual = friction;
        report.retained_residual = retained;
        report.compliance_applications = applications.get();
        if admitted(normal, friction, retained, feasible) {
            self.paths.copy_from_slice(&self.cache.paths);
            self.accepted = true;
            Ok(report)
        } else {
            if report.newton_iterations == controls.max_newton_iterations {
                diagnosis = Some(NewtonStallDiagnosis::BudgetExhausted);
            }
            Err(SolveError::NoConvergence {
                site: RefusalSite::CoreAudit,
                newton_iterations: report.newton_iterations,
                normal_residual: normal,
                friction_residual: friction,
                retained_residual: retained,
                diagnosis,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(c: &[[f64; 3]; 3], q: &[f64], y: &mut [f64]) {
        for i in 0..3 {
            y[i] = (0..3).map(|j| c[i][j] * q[j]).sum();
        }
    }

    #[test]
    fn cached_tangent_rows_match_full_actions_and_preconditioner_bits() {
        let tiny = f64::from_bits(1);
        let values = [0.0, -0.0, tiny, -tiny, 0.375, -2.0, f64::MAX];
        // Open, collapsed, sticking, exactly on the disk, sliding and a
        // sub-unit sticking scale where the last signed zeros can matter.
        for (normal, tangent, step, expected) in [
            (-1.0, [0.3, -0.2], 2.0, "identity"),
            (0.0, [0.0; 2], 2.0, "identity"),
            (2.0, [0.5, 0.0], 2.5, "slip"),
            (2.0, [1.0, 0.0], 1.0, "coupled"),
            (2.0, [1.0, -1.0], 2.0, "coupled"),
            (2.0, [0.5, 0.0], 0.25, "coupled"),
        ] {
            let block = linearize(
                ContactPoint {
                    force_n: [normal, tangent[0], tangent[1]],
                    gap_m: 0.0,
                    slip_increment_m: [0.0; 2],
                    friction_coefficient: 0.5,
                },
                NaturalMapScales {
                    normal_n_per_m: 1.0,
                    tangent_n_per_m: step,
                },
            )
            .unwrap();
            let rows = TangentRows::from_block(block);
            let kind = match rows {
                TangentRows::Identity => "identity",
                TangentRows::Slip(_) => "slip",
                TangentRows::Coupled(_) => "coupled",
            };
            assert_eq!(kind, expected);
            for i in 1..=2 {
                let (f, p) = rows.diagonal(i);
                assert_eq!(f.to_bits(), block.force_derivative[i][i].to_bits());
                assert_eq!(p.to_bits(), block.path_derivative[i][i].to_bits());
            }
            for u in values {
                for v in values {
                    let force = [u, v, -u];
                    let full = block.action(force, [0.0, u, v]);
                    assert_eq!(
                        rows.action(force, [u, v]).map(|r| r.map(f64::to_bits)),
                        full.map(|[_, x, y]| [x.to_bits(), y.to_bits()]),
                        "{kind} {u:e} {v:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn cached_point_requires_an_exact_match_and_refuses_nonfinite_trials() {
        let mut cache = Cache {
            point: vec![0.0],
            paths: vec![0.0],
            normal_force: vec![0.0],
            residual: vec![0.0],
            slope: vec![0.0],
            ..Cache::default()
        };
        let calls = Cell::new(0);
        let applications = Cell::new(0);
        let mut trial = |q| {
            evaluate(
                &mut cache,
                &[q],
                &[1.0],
                1,
                &[],
                &[],
                true,
                &mut |x, y| y.copy_from_slice(x),
                &mut |_, gap| {
                    calls.set(calls.get() + 1);
                    (gap, 1.0)
                },
                &mut |_, _| unreachable!(),
                &applications,
            )
        };
        trial(0.0).unwrap();
        trial(0.0).unwrap();
        assert_eq!(calls.get(), 1);
        trial(-0.0).unwrap();
        assert_eq!(calls.get(), 2);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(trial(invalid), Err(SolveError::InvalidResponse));
        }
        assert_eq!(calls.get(), 2);
        assert_eq!(applications.get(), 0);
        trial(0.5).unwrap();
        assert_eq!(calls.get(), 3);
        assert_eq!(applications.get(), 1);
    }

    #[test]
    fn oblique_warm_start_near_stick_uses_only_the_declared_columns() {
        // A 1 N normal load and mu=0.5. The tangent compliance is much
        // smaller than its bound. Sticking would require 0.55 N, so the
        // exact traction opposes sliding along x with magnitude 0.5 N.
        let mut workspace = Workspace::default();
        let controls = Controls {
            max_linear_iterations: 6,
            ..Controls::default()
        };
        let solve = |workspace: &mut Workspace, controls: Controls| {
            workspace.solve(
                &[2.0, 0.00055, 0.0],
                &[1.0, 0.4, 0.3],
                &[1.0; 3],
                1,
                &[Tangential { normal: 0, mu: 0.5 }],
                0,
                controls,
                1.0,
                |q, y| {
                    y[0] = q[0];
                    y[1] = 0.001 * q[1];
                    y[2] = 0.001 * q[2];
                },
                |_, d| (d.max(0.0), if d > 0.0 { 1.0 } else { 0.0 }),
                |_, _| unreachable!(),
            )
        };
        let report = solve(&mut workspace, controls).unwrap();
        assert!(report.newton_iterations <= controls.max_newton_iterations);
        assert!(
            report.linear_iterations <= controls.max_linear_iterations * report.newton_iterations
        );
        let q = workspace.forces();
        assert!((q[0] - 1.0).abs() <= 1.01e-10);
        assert!((q[1] - 0.5).abs() <= 5.1e-11 && q[2].abs() <= 5.1e-11);
        assert!(workspace.paths()[1] > 0.0);
        assert!(report.normal_residual <= 1.0 && report.friction_residual <= 1.0);

        let limited = Controls {
            max_newton_iterations: report.newton_iterations - 1,
            ..controls
        };
        assert!(matches!(solve(&mut workspace, limited),
            Err(SolveError::NoConvergence { newton_iterations, .. })
                if newton_iterations == limited.max_newton_iterations));
        assert!(workspace.forces().is_empty() && workspace.paths().is_empty());
    }

    #[test]
    fn unloaded_disk_keeps_work_sign_budget_and_nonzero_warm_reactions() {
        let controls = Controls::default();
        for q in [[0.0, -0.0], [-0.0, 0.0], [3e-12, -4e-12]] {
            let slip = [-0.75_f64, 1.0_f64];
            let check = check_friction(
                0.0,
                q,
                slip,
                [0.4, -0.2],
                0.7,
                [0.5; 2],
                [1e-13; 2],
                controls,
            )
            .unwrap();
            let work = q[0].mul_add(slip[0], q[1] * slip[1]);
            let norm = q[0].hypot(q[1]);
            let scale = controls.force_tolerance + controls.relative_tolerance * norm;
            let tolerance = scale * 1.25
                + (controls.displacement_tolerance + controls.relative_tolerance * 1.25) * norm
                + controls.force_tolerance * controls.displacement_tolerance;
            assert_eq!(check.friction_work_j.to_bits(), (-0.5 * work).to_bits());
            assert_eq!(check.work_tolerance_j, 0.5 * tolerance);
            assert_eq!(check.magnitude_n, norm);
            assert_eq!(check.residual, (norm / scale).max(work.abs() / tolerance));
            assert!(!check.stuck);
        }
    }

    #[test]
    fn unloaded_disk_still_refuses_bad_scales_and_unrepresentable_trials() {
        let audit = |slip, mu, controls| {
            check_friction(
                0.0, [0.0; 2], slip, [0.0; 2], mu, [0.5; 2], [0.0; 2], controls,
            )
        };
        let controls = Controls::default();
        assert!(audit([f64::MAX, 0.0], 0.5, controls).is_err());
        assert!(audit([0.4 * f64::MAX; 2], 0.5, controls).is_err());
        assert!(audit([0.0; 2], f64::NAN, controls).is_err());
        let tiny = Controls {
            force_tolerance: f64::MIN_POSITIVE,
            displacement_tolerance: f64::MIN_POSITIVE,
            ..controls
        };
        assert!(audit([0.0; 2], 0.5, tiny).is_err());
    }

    #[test]
    fn compliant_normal_and_sliding_or_sticking_share_one_final_pose() {
        let c = [[1e-6, 1e-6, 0.0], [1e-6, 2e-6, 0.0], [0.0, 0.0, 1e-6]];
        for (mu, normal, tangent) in [
            (0.12, 1000.0 / 1.56, 1000.0 / 1.56 * 0.12),
            (0.2, 640.0, 80.0),
        ] {
            let mut workspace = Workspace::default();
            let report = workspace
                .solve(
                    &[0.001, 0.0008, 0.0],
                    &[0.0; 3],
                    &[1e-6, 2e-6, 1e-6],
                    1,
                    &[Tangential { normal: 0, mu }],
                    0,
                    Controls::default(),
                    1.0,
                    |q, y| dense(&c, q, y),
                    |_, d| (0.5e6 * (d + 0.001), 0.5e6),
                    |_, _| unreachable!(),
                )
                .unwrap();
            assert!((workspace.forces()[0] - normal).abs() < 2e-7);
            assert!((workspace.forces()[1] - tangent).abs() < 2e-7);
            assert!(report.normal_residual <= 1.0 && report.friction_residual <= 1.0);
            if mu == 0.2 {
                assert!(workspace.paths()[1].abs() < 2e-13);
            } else {
                assert!(workspace.paths()[1] > 0.0);
            }
        }
    }

    #[test]
    fn g3_open_clearances_preserve_the_mixed_stick_slide_solution() {
        // Four pads share a compliant carriage. Independent guide
        // flexibilities split the nearly dependent tangential responses.
        // Prescribe a 1 N normal reaction on each, two sliding at the
        // friction limit and two sticking inside it. Pad the same problem
        // with physically separate guides that cannot reach the carriage.
        for n in [4, 76] {
            let mut target = vec![0.; 3 * n];
            let mut free = vec![0.; 3 * n];
            let mut diagonal = vec![0.001; 3 * n];
            let pads: Vec<_> = (0..n)
                .map(|normal| Tangential { normal, mu: 0.4 })
                .collect();
            let softness = |i: usize| 1e-4 * (1. + i as f64);
            let compliance = |q: &[f64], y: &mut [f64]| {
                for (value, load) in y.iter_mut().zip(q) {
                    *value = 0.001 * load;
                }
                for axis in 0..2 {
                    let common = (0..4).map(|i| q[n + 2 * i + axis]).sum::<f64>();
                    for i in 0..4 {
                        let a = n + 2 * i + axis;
                        y[a] = 0.001 * (common + softness(i) * q[a]);
                    }
                }
            };
            for i in 0..4 {
                target[i] = 1.;
                let (s, c) = (i as f64 * 0.8).sin_cos();
                let t = if i % 2 == 0 { 0.4 } else { 0.25 };
                let a = n + 2 * i;
                target[a..a + 2].copy_from_slice(&[t * c, t * s]);
                diagonal[a..a + 2].fill(0.001 * (1. + softness(i)));
            }
            compliance(&target, &mut free);
            free[..4].fill(0.002);
            free[4..n].fill(-0.001);
            for i in [0, 2] {
                for a in n + 2 * i..n + 2 * i + 2 {
                    free[a] += 1e-8 * target[a];
                }
            }
            let mut work = Workspace::default();
            let controls = Controls::default();
            let solve = |work: &mut Workspace, controls| {
                work.solve(
                    &free,
                    &vec![0.; 3 * n],
                    &diagonal,
                    n,
                    &pads,
                    0,
                    controls,
                    1.,
                    compliance,
                    |_, d| (1000. * d.max(0.), if d > 0. { 1000. } else { 0. }),
                    |_, _| unreachable!(),
                )
            };
            let report = solve(&mut work, controls).unwrap();
            assert!(report.newton_iterations <= controls.max_newton_iterations);
            assert!(
                report.linear_iterations
                    <= report.newton_iterations * controls.max_linear_iterations
            );
            for (actual, exact) in work.forces().iter().zip(target) {
                assert!((actual - exact).abs() < 1e-7);
            }
            let limited = Controls {
                max_newton_iterations: 1,
                ..controls
            };
            assert!(matches!(
                solve(&mut work, limited),
                Err(SolveError::NoConvergence {
                    newton_iterations: 1,
                    diagnosis: Some(NewtonStallDiagnosis::BudgetExhausted),
                    ..
                })
            ));
            assert!(work.forces().is_empty() && work.paths().is_empty());
        }
    }

    #[test]
    fn locked_tangent_direction_needs_no_invented_compliance() {
        let mut workspace = Workspace::default();
        workspace
            .solve(
                &[0.001, 0.0, 0.0],
                &[0.0; 3],
                &[1e-6, 0.0, 0.0],
                1,
                &[Tangential { normal: 0, mu: 0.4 }],
                0,
                Controls::default(),
                1.0,
                |q, y| {
                    y[0] = 1e-6 * q[0];
                    y[1] = 0.0;
                    y[2] = 0.0;
                },
                |_, d| (1e6 * d.max(0.0), if d > 0.0 { 1e6 } else { 0.0 }),
                |_, _| unreachable!(),
            )
            .unwrap();
        assert!((workspace.forces()[0] - 500.0).abs() < 1e-7);
        assert_eq!(&workspace.forces()[1..], &[0.0, 0.0]);
    }

    #[test]
    fn budget_refusal_hides_an_earlier_successful_candidate() {
        let mut workspace = Workspace::default();
        let c = [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]];
        let law = |_: usize, d: f64| (1e6 * d.max(0.0), if d > 0.0 { 1e6 } else { 0.0 });
        let t = [Tangential { normal: 0, mu: 0.2 }];
        workspace
            .solve(
                &[0.001, 0.001, 0.0],
                &[0.0; 3],
                &[1e-6; 3],
                1,
                &t,
                0,
                Controls::default(),
                1.0,
                |q, y| dense(&c, q, y),
                law,
                |_, _| unreachable!(),
            )
            .unwrap();
        let refused = workspace.solve(
            &[0.001, 0.001, 0.0],
            &[0.0; 3],
            &[1e-6; 3],
            1,
            &t,
            0,
            Controls {
                max_newton_iterations: 0,
                ..Controls::default()
            },
            1.0,
            |q, y| dense(&c, q, y),
            law,
            |_, _| unreachable!(),
        );
        assert!(matches!(
            refused,
            Err(SolveError::NoConvergence {
                site: RefusalSite::CoreAudit,
                ..
            })
        ));
        assert!(workspace.forces().is_empty() && workspace.paths().is_empty());
    }
}
