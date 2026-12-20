//! Simultaneous Signorini--Coulomb impulses with the complete Delassus matrix.
//!
//! The normal law is `0 <= p_n _|_ (v_n - target) >= 0`; tangential impulses
//! maximize dissipation in the disk `|p_t| <= mu*p_n` at the FINAL velocity.
//! This is the non-associated Coulomb law, not an associated cone quadratic
//! (which would introduce normal dilation), nor successive normal/friction clips.
//! All rows participate in one semismooth Newton--Krylov natural-map solve,
//! using exact branch Jacobian actions and cached local linearizations. Existing
//! numerical owners provide matrix admission and nonlinear globalization.
//! Larger connected groups use cancellable SPD admission and the same global
//! contraction certificate; dense PSD/range spectral work remains bounded to
//! 63 active scalar rows. Increasing the input limit never admits a singular
//! large system or upgrades an uncertified candidate to a unique response.
//!
//! Independent contact rows use a weighted contraction witness or a positive
//! candidate energy form for impulse determinacy. A separate PSD range witness
//! admits redundant rows only when
//! the coupled law determines velocity despite a possible contact-impulse gauge.
//! A separate range check makes total impulse work independent of that gauge.
//! It does not manufacture per-contact load authority from that gauge. Without
//! a determinacy witness, distinct checked roots report nonuniqueness and an
//! otherwise checked candidate remains explicitly unresolved. General singular
//! manifolds, Painleve existence decisions, poses, CCD, gap repair, persistent
//! time stepping, and classical adjoints are not supplied by this event solve.
//! Total midpoint loss is an impact dissipation receipt, NOT a friction-heat
//! allocation: prescribed motion and material energy partition belong downstream.

use crate::multicontact::add_product;
use fs_math::dd::Dd;
use fs_solver::orthant::active_set::{
    MAX_SPD_VARIABLES, PreparedSpdMatrix, SpdOrthantConfig, SpdOrthantError, prepare_spd_matrix,
    solve_spd_orthant,
};
use fs_solver::{
    Globalization, NewtonError, NewtonKrylovConfig, NewtonKrylovState, NewtonReport,
    NewtonStallDiagnosis, SolverRunProgress,
};
use std::cell::{Cell, RefCell};

mod locked_tangents;
mod natural;
mod normal_gauge;
pub(crate) mod range;

/// Directional impulse ellipses through the original simultaneous Coulomb owner.
pub mod elliptic;

/// Contact tangential/spin surface velocities (`surfacevel[3]`) and first-law
/// energy receipts for conveyors, powered rollers, turntables, and tracked treads.
pub mod surfacevel;

/// Explicit caller-owned, retry-pure cost-guarded warmstart and zero-iteration
/// optimality early exit.
pub mod warmstart;

/// Maximum supplied contact count for the bounded dense SPD/PSD lanes (`256`
/// 3D contacts = `768` scalar contact rows). The default remains `21`; callers
/// raise `maximum_contacts`, `matrix.max_variables`, and (for rank-deficient
/// PSD islands) `maximum_range_variables` via [`FrictionalContactConfig::for_contact_budget`].
pub const MAX_FRICTIONAL_CONTACTS: usize = MAX_SPD_VARIABLES / 3;

/// Default scalar row ceiling for dense PSD spectral/range admission (`21` 3D
/// contacts). Callers opt into larger rank-deficient islands up to
/// [`MAX_RANGE_VARIABLES`] via `FrictionalContactConfig::maximum_range_variables`.
pub const DEFAULT_RANGE_VARIABLES: usize = 63;

/// Hard scalar row ceiling for dense PSD spectral/range admission (`256` 3D
/// contacts = `768` scalar rows per island).
pub const MAX_RANGE_VARIABLES: usize = MAX_SPD_VARIABLES;

/// Minimum generalized inertia trace floor matching MuJoCo 4.1.1 `mjMINVAL`
/// (`include/mujoco/mjtype.h:27`, used by `inertiaScale` in
/// `src/engine/engine_solver.c:716-726`).
pub const MIN_INERTIA_TRACE: f64 = 1.0e-15;

/// Subnormal-safety floor for [`InertiaTraceFloor::ScaleFreePositive`]
/// (`f64::MIN_POSITIVE * 1e6`). Any strictly positive normal-range inertia
/// trace (including `1e-18 kg·m^2` MEMS / watch-gear islands) is scaled
/// exactly without dimensional clamping.
pub const SCALE_FREE_MIN_INERTIA_TRACE: f64 = f64::MIN_POSITIVE * 1.0e6;

/// Policy controlling how the generalized inertia trace `tr(M)` is floored
/// before taking `inertia_scale = 1 / tr(M)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InertiaTraceFloor {
    /// Default MuJoCo 4.1.1 `mjMINVAL` floor (`1e-15`), preserving exact
    /// MuJoCo parity for macroscopic mechanisms.
    #[default]
    MujocoMinVal,
    /// Scale-free positive floor (`f64::MIN_POSITIVE * 1e6`), accepting any
    /// positive normal-range trace (e.g. `1e-18 kg·m^2` MEMS/watch islands)
    /// and refusing only non-positive, subnormal, or non-finite traces.
    ScaleFreePositive,
}

impl InertiaTraceFloor {
    /// Convert a validated nonnegative generalized inertia trace into
    /// `inertia_scale = 1 / tr_eff` according to this floor policy.
    #[must_use]
    pub fn scale_from_trace(self, trace_f64: f64) -> Option<f64> {
        if !trace_f64.is_finite() || trace_f64 < 0.0 {
            return None;
        }
        let denom = match self {
            Self::MujocoMinVal => trace_f64.max(MIN_INERTIA_TRACE),
            Self::ScaleFreePositive => {
                if trace_f64 <= SCALE_FREE_MIN_INERTIA_TRACE {
                    return None;
                }
                trace_f64
            }
        };
        let scale = 1.0 / denom;
        (scale.is_finite() && scale > 0.0).then_some(scale)
    }
}

/// Compute per-island inverse inertia trace `1 / tr_eff` under an explicit
/// [`InertiaTraceFloor`] policy.
///
/// Returns `None` if any diagonal entry is non-finite or negative, if the
/// compensated sum overflows, or if [`InertiaTraceFloor::ScaleFreePositive`]
/// rejects a zero/subnormal trace.
#[must_use]
pub fn compute_inertia_scale_with_floor(
    dof_inertia_diagonal: &[f64],
    floor: InertiaTraceFloor,
) -> Option<f64> {
    let mut trace = Dd::ZERO;
    for &entry in dof_inertia_diagonal {
        if !entry.is_finite() || entry < 0.0 {
            return None;
        }
        trace = trace + Dd::from_f64(entry);
        if !trace.hi.is_finite() || !trace.lo.is_finite() {
            return None;
        }
    }
    floor.scale_from_trace(trace.to_f64())
}

/// Compute MuJoCo 4.1.1's dynamic per-island inverse inertia trace
/// `1.0 / max(MIN_INERTIA_TRACE, sum_{dof in island} M_{dof,dof})`.
///
/// Matches `/tmp/mujoco/src/engine/engine_solver.c:716-726`. Returns `None` if
/// any diagonal inertia entry is non-finite or negative, or if the accumulated
/// trace overflows to infinity.
#[must_use]
pub fn compute_inertia_scale(dof_inertia_diagonal: &[f64]) -> Option<f64> {
    compute_inertia_scale_with_floor(dof_inertia_diagonal, InertiaTraceFloor::MujocoMinVal)
}

/// Fallible wrapper around [`compute_inertia_scale_with_floor`] returning a
/// typed refusal on invalid, overflowing, or (under `ScaleFreePositive`)
/// non-positive/subnormal inertia traces.
pub fn island_inertia_scale_with_floor(
    dof_inertia_diagonal: &[f64],
    floor: InertiaTraceFloor,
) -> Result<f64, FrictionalContactError> {
    compute_inertia_scale_with_floor(dof_inertia_diagonal, floor).ok_or(match floor {
        InertiaTraceFloor::MujocoMinVal => {
            FrictionalContactError::Invalid("finite nonnegative island inertia diagonal required")
        }
        InertiaTraceFloor::ScaleFreePositive => FrictionalContactError::Invalid(
            "finite strictly positive normal-range island inertia trace required",
        ),
    })
}

/// Fallible wrapper around [`compute_inertia_scale`] returning a typed refusal
/// on negative, non-finite, or overflowing inertia diagonal entries.
pub fn island_inertia_scale(dof_inertia_diagonal: &[f64]) -> Result<f64, FrictionalContactError> {
    island_inertia_scale_with_floor(dof_inertia_diagonal, InertiaTraceFloor::MujocoMinVal)
}

/// Estimate an inverse inertia trace directly from positive normal diagonals of
/// a `3N x 3N` row-major Delassus mobility matrix under an explicit
/// [`InertiaTraceFloor`] policy.
#[must_use]
pub fn mobility_inertia_scale_with_floor(
    delassus: &[f64],
    contact_count: usize,
    floor: InertiaTraceFloor,
) -> Option<f64> {
    let d = contact_count.checked_mul(3)?;
    if d.checked_mul(d) != Some(delassus.len()) {
        return None;
    }
    let mut trace = Dd::ZERO;
    for i in 0..contact_count {
        let diag = delassus[(3 * i) * d + 3 * i];
        if !diag.is_finite() || diag < 0.0 {
            return None;
        }
        if diag > 0.0 {
            let inv = 1.0 / diag;
            if !inv.is_finite() {
                return None;
            }
            trace = trace + Dd::from_f64(inv);
            if !trace.hi.is_finite() || !trace.lo.is_finite() {
                return None;
            }
        }
    }
    floor.scale_from_trace(trace.to_f64())
}

/// Estimate an inverse inertia trace directly from positive normal diagonals of
/// a `3N x 3N` row-major Delassus mobility matrix:
/// `1.0 / max(MIN_INERTIA_TRACE, sum_{i: W_{3i,3i} > 0} 1 / W_{3i,3i})`.
///
/// Scales identically (`1 / alpha`) under uniform mass scaling `M -> alpha * M`
/// (`W -> W / alpha`).
#[must_use]
pub fn mobility_inertia_scale(delassus: &[f64], contact_count: usize) -> Option<f64> {
    mobility_inertia_scale_with_floor(delassus, contact_count, InertiaTraceFloor::MujocoMinVal)
}

pub(crate) fn scale_newton_config(
    mut newton: NewtonKrylovConfig,
    inertia_scale: Option<f64>,
) -> Option<NewtonKrylovConfig> {
    let Some(scale) = inertia_scale else {
        return Some(newton);
    };
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    if newton.absolute_tolerance > 0.0 {
        newton.absolute_tolerance /= scale;
        if !newton.absolute_tolerance.is_finite() || newton.absolute_tolerance <= 0.0 {
            return None;
        }
    }
    if let Globalization::TrustRegion(tr) = &mut newton.globalization {
        tr.initial_radius /= scale;
        tr.minimum_radius /= scale;
        tr.maximum_radius /= scale;
        if [tr.initial_radius, tr.minimum_radius, tr.maximum_radius]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
            || tr.minimum_radius > tr.initial_radius
            || tr.initial_radius > tr.maximum_radius
        {
            return None;
        }
    }
    Some(newton)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectiveTolerances {
    pub inertia_scale: f64,
    pub impulse_tolerance: f64,
    pub complementarity_tolerance: f64,
    pub energy_tolerance: f64,
    pub newton: NewtonKrylovConfig,
}

/// What the numerical witness establishes about this accepted response.
#[derive(Clone, Debug, PartialEq)]
pub enum FrictionalContactDeterminacy {
    /// All contact impulse coordinates are determined by the admitted law,
    /// through block contraction or the result's full-rank energy witness.
    UniqueImpulses,
    /// The active contact mobility image `W_active*p` is determined, while
    /// impulses can differ by a mobility-null vector. For an actual complete
    /// mechanical Gram matrix this determines the body's velocity increment
    /// and inactive kinematics; arbitrary inactive cross rows have no such
    /// guarantee. The returned
    /// impulses are one law-satisfying representative, not authoritative local
    /// loads or individual heat/support-work allocations. The result's separate
    /// `impulse_work_witness` establishes TOTAL relative work numerically.
    UniqueVelocity(PsdVelocityWitness),
}

/// Which global sufficient argument establishes the mobility image. Neither
/// criterion assigns physical authority to an individual redundant load.
#[derive(Clone, Debug, PartialEq)]
pub enum PsdVelocityCriterion {
    /// Friction-weighted normal impulses are observable from the mobility
    /// range; their worst-case feedback through tangential velocity is < 1.
    NormalRangeObservable,
    /// A checked solution supplies norm subgradients. Their bilinear normal /
    /// tangential feedback annihilates the mobility nullspace, and the total
    /// energy form is positive on its range. This compares the candidate to
    /// EVERY law-satisfying root, not just its local Newton linearization.
    CandidateFrictionDirection {
        /// `mu_i * s_i`, where `s_i` is a subgradient of tangential speed at the
        /// accepted candidate. In canonical active contact order.
        weighted_directions: Vec<[f64; 2]>,
        /// Maximum entry of `Q_null^T N^T C T Q_range`, normalized by the
        /// largest weighted-direction norm (zero when all directions vanish).
        nullspace_coupling_residual: f64,
        /// Positive lower numerical margin of `I + sym(A)`, with
        /// `A = Lambda^-1/2 Q^T N^T C T Q Lambda^1/2` on the positive range.
        energy_coercivity_lower_bound: f64,
        energy_spectral_residual: f64,
        energy_orthogonality_residual: f64,
        /// Original impulse mismatch `max |p_t + p_n*mu*s|` [N s].
        traction_residual: f64,
        /// `max |mu*|v_t| - (mu*s) dot v_t|` [m/s]. Near-zero velocity uses
        /// the same declared numerical sticking tolerance as the contact law;
        /// at each contact it is bounded by `2*mu*velocity_tolerance` plus
        /// roundoff. Sliding direction is checked relative to mu, even if tiny.
        subgradient_velocity_residual: f64,
    },
}

/// Sufficient numerical determinacy witness on a positive mobility range.
/// When rank equals dimension, a positive candidate energy form determines
/// impulses as well as velocities. A rank-deficient witness determines only
/// the mobility image. Admission is floating point, not an interval proof.
#[derive(Clone, Debug, PartialEq)]
pub struct PsdVelocityWitness {
    pub dimension: usize,
    pub rank: usize,
    pub criterion: PsdVelocityCriterion,
    /// Upper bound kappa in `E <= kappa*E` for two law-satisfying roots,
    /// strictly below one. NormalRangeObservable uses a product of operator
    /// norm bounds; CandidateFrictionDirection uses the negative part of the
    /// minimum symmetric feedback eigenvalue, including numerical margins.
    pub friction_feedback_bound: f64,
    /// Maximum row sum of `diag(mu) * N * Q_null` in the admitted basis. It
    /// must vanish only for NormalRangeObservable; the direction criterion
    /// can prove unique motion while individual normal loads remain free.
    pub weighted_normal_nullspace_residual: f64,
    /// Maximum entry of `W/scale * Q - Q*Lambda`.
    pub spectral_residual: f64,
    /// Maximum entry of `Q^T Q - I`.
    pub orthogonality_residual: f64,
    /// Smallest retained eigenvalue of `W/scale` (positive and separated from
    /// the numerical zero band). `scale` is the maximum absolute row sum of W.
    pub minimum_retained_eigenvalue: f64,
    pub maximum_null_eigenvalue_magnitude: f64,
}

/// Numerical total-work determinacy for a velocity-only contact response.
///
/// Two admissible impulses differ by `z` with `W*z=0`. Their midpoint-work
/// difference is `v_before dot z`; it vanishes when the preimpact velocity is
/// in the mobility range. Exactly frictionless tangent coordinates can be
/// omitted because every law-satisfying impulse is zero there. Structurally
/// locked sliding tangent pairs may instead use the explicit Coulomb-work
/// substitutions below before the same original-mobility range check. This
/// remains a floating admission, not an interval theorem or local heat partition.
#[derive(Clone, Debug, PartialEq)]
pub struct PsdImpulseWorkWitness {
    /// Coordinates of the checked original principal mobility, indexed into
    /// normal-first triples in `active_indices` order. Any omitted coordinate
    /// is a tangent at a contact whose friction coefficient is exactly zero.
    pub impulse_coordinates: Vec<usize>,
    /// Numerically separated rank of that principal mobility.
    pub rank: usize,
    /// Exact-law reductions applied to the incoming work covector before its
    /// range check. Empty means the original preimpact velocity is tested.
    /// These do not modify physical W or identify individual redundant loads.
    pub locked_tangent_substitutions: Vec<LockedTangentWorkSubstitution>,
    /// Work-specific admission for exact locked-slip substitutions. Its bound
    /// applies to EVERY same-motion cone representative, not just the returned
    /// impulse. Empty uses the original numerical velocity-range witness.
    pub locked_tangent_work_admission: Option<LockedTangentWorkAdmission>,
    /// Euclidean residual of the checked work-covector range admission [m/s].
    pub range_velocity_residual: f64,
    /// Allowance of the selected range proof [m/s]. Locked-slip work uses its
    /// energy allowance divided by the admitted impulse-difference bound;
    /// the original velocity-range lane uses its declared velocity tolerance.
    pub allowed_range_velocity_residual: f64,
    /// Original-matrix eigen-equation residual after mobility normalization.
    pub spectral_residual: f64,
    /// Orthogonality residual of the checked range/nullspace basis.
    pub orthogonality_residual: f64,
}

/// An inspectable total-work identity for one exactly locked sliding pair.
///
/// Both original active tangent rows AND columns are exactly zero, so every
/// law root has the same nonzero tangent velocity and p_t = -p_n*mu*v_t/|v_t|.
/// Its work covector [v_n,v_t] can therefore be replaced by
/// [v_n-mu*|v_t|,0,0] when comparing impulse representatives. A zero-slip disk
/// is never given a unique traction direction by this reduction.
#[derive(Clone, Debug, PartialEq)]
pub struct LockedTangentWorkSubstitution {
    /// Contact index in the result's canonical `active_indices` order.
    pub active_contact: usize,
    /// mu*v_t/|v_t| in the original pair of tangent coordinates.
    pub weighted_slip_direction: [f64; 2],
    /// -mu*|v_t|, added to its normal work-covector coordinate [m/s].
    pub normal_velocity_shift: f64,
    /// Retained DD low component of that shift, before adding it to v_n.
    pub normal_velocity_shift_low: f64,
}

/// Numerical work uncertainty for all admitted same-motion Coulomb roots.
///
/// The original-matrix row-space residual r and a positive cone-dual witness
/// give |delta work| <= 2*B*|r|, where B bounds EVERY feasible impulse norm.
/// This is a bounded floating sufficient admission, not exact or interval
/// uniqueness. No bounded cone witness means refusal unless r is exactly zero.
#[derive(Clone, Debug, PartialEq)]
pub struct LockedTangentWorkAdmission {
    /// Scalar active tangent coordinates with mu=0, whose work coefficients
    /// are exactly irrelevant because every admitted impulse is zero there.
    pub zero_friction_coordinates: Vec<usize>,
    /// Upper numerical bound on every admissible impulse's Euclidean norm
    /// [N s]; None means an exactly zero row-space residual needed no bound.
    pub impulse_norm_bound: Option<f64>,
    /// Upper numerical bound on work differences between representatives [J].
    pub maximum_work_difference: f64,
    /// The original selected event's energy allowance, including roundoff [J].
    pub allowed_work_difference: f64,
}

/// Explicit choice of normal endpoint law; these alternatives are not aliases.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormalVelocityLaw {
    /// Target `-coefficient*min(v_n_before, 0)`, with coefficient in [0, 1].
    NewtonRestitution { coefficient: f64 },
    /// Caller-owned nonnegative normal endpoint target [m/s]. This does not
    /// authorize penetration repair or an undeclared configuration step.
    Target { speed: f64 },
}

/// One candidate point contact in a caller-owned orthonormal, normal-first frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrictionalContact {
    pub id: u64,
    pub gap: f64,
    pub activation_tolerance: f64,
    /// Relative velocity [normal, tangent 1, tangent 2], m/s. Positive normal
    /// speed separates; positive impulse increases the corresponding speed.
    pub relative_velocity: [f64; 3],
    pub friction_coefficient: f64,
    pub normal_law: NormalVelocityLaw,
}

/// Bounded work and separate numerical/physical acceptance controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrictionalContactConfig {
    /// In `1..=MAX_FRICTIONAL_CONTACTS`, default 21. Exceeding this cap returns
    /// [`FrictionalContactError::ContactBudgetExceeded`] without truncation.
    /// `matrix.max_variables` must cover all active normal/tangent rows, and
    /// `maximum_range_variables` must cover any active rank-deficient PSD rows.
    pub maximum_contacts: usize,
    /// Caller scalar-row budget for dense PSD spectral/range admission and
    /// full-rank energy determinacy, in `0..=MAX_RANGE_VARIABLES` (default 63).
    /// Larger rank-deficient islands (`> 63` rows, up to `768` rows / `256` 3D
    /// contacts) use deterministic Householder eigendecomposition and complete
    /// orthogonal decomposition for the right preconditioner.
    pub maximum_range_variables: usize,
    /// Optional dynamic per-island inverse inertia trace
    /// `1.0 / max(MIN_INERTIA_TRACE, sum_{dof in island} M_{dof,dof})` matching
    /// MuJoCo 4.1.1 `inertiaScale` (`engine_solver.c:716-726`).
    ///
    /// When `Some(scale)`, mass-proportional residuals (impulse, complementarity,
    /// tangential duality gap, energy allowance, and Newton absolute tolerance)
    /// are gated in normalized units `scale * residual <= tolerance` (i.e. raw
    /// threshold `tolerance / scale`). Velocity tolerances remain unscaled.
    /// When `None`, tolerances are raw absolute SI units (`scale = 1.0`).
    pub inertia_scale: Option<f64>,
    /// Floor policy used when deriving `inertia_scale` automatically from
    /// per-island inertia diagonals or Delassus mobility diagonals. Defaults to
    /// [`InertiaTraceFloor::MujocoMinVal`] (`1e-15`) for exact MuJoCo parity;
    /// set [`InertiaTraceFloor::ScaleFreePositive`] for micro-scale watch/MEMS
    /// islands below `1e-15 kg·m^2`.
    pub inertia_trace_floor: InertiaTraceFloor,
    /// Maximum residual, analytic Jacobian and right-preconditioner calls,
    /// shared across all branch probes. Actions use quadratic work; the PSD
    /// lane caches one numerical right inverse per Newton point (dense SVD for
    /// `<= 63` rows, cancellable in-place complete orthogonal decomposition
    /// above `63` rows). Energy determinacy additionally uses at most two
    /// bounded range-energy eigendecompositions and one `d`-by-`n` representative
    /// factorization per solve; these admission calls are outside the Newton
    /// callback count. Total-work admission reuses the cached range; only a
    /// failed full-range check with exactly frictionless tangents may inspect
    /// one smaller principal mobility using the same eigendecomposition owner.
    pub maximum_evaluations: usize,
    pub maximum_newton_iterations: usize,
    pub velocity_tolerance: f64,
    pub impulse_tolerance: f64,
    /// Normal complementarity and tangential duality-gap tolerance [J]
    /// (or `[m^2/s^2]` when normalized by `inertia_scale`).
    pub complementarity_tolerance: f64,
    pub energy_tolerance: f64,
    /// Numerical admission limits. The default admits 64 scalar rows; opt in to
    /// a larger connected group by increasing this capacity as well as
    /// `maximum_contacts` (or via [`Self::for_contact_budget`]). The physical
    /// matrix is never shifted or softened.
    pub matrix: SpdOrthantConfig,
    pub newton: NewtonKrylovConfig,
}
impl FrictionalContactConfig {
    /// Build a default configuration sized uniformly for up to
    /// `maximum_contacts` active 3D contacts in both SPD and PSD range lanes.
    #[must_use]
    pub fn for_contact_budget(maximum_contacts: usize) -> Self {
        let rows = maximum_contacts.saturating_mul(3);
        let mut config = Self::default();
        config.maximum_contacts = maximum_contacts;
        config.matrix.max_variables = rows;
        config.maximum_range_variables = rows;
        config
    }

    /// Attach a dynamic per-island `inertia_scale` computed from the island's
    /// generalized inertia diagonal `M_{dof,dof}` using [`Self::inertia_trace_floor`].
    pub fn with_island_inertia(
        mut self,
        dof_inertia_diagonal: &[f64],
    ) -> Result<Self, FrictionalContactError> {
        self.inertia_scale = Some(island_inertia_scale_with_floor(
            dof_inertia_diagonal,
            self.inertia_trace_floor,
        )?);
        Ok(self)
    }

    pub(crate) fn effective_tolerances(
        self,
    ) -> Result<EffectiveTolerances, FrictionalContactError> {
        let Some(scale) = self.inertia_scale else {
            return Ok(EffectiveTolerances {
                inertia_scale: 1.0,
                impulse_tolerance: self.impulse_tolerance,
                complementarity_tolerance: self.complementarity_tolerance,
                energy_tolerance: self.energy_tolerance,
                newton: self.newton,
            });
        };
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FrictionalContactError::Invalid("inertia_scale"));
        }
        let impulse_tolerance = self.impulse_tolerance / scale;
        let complementarity_tolerance = self.complementarity_tolerance / scale;
        let energy_tolerance = if self.energy_tolerance == 0.0 {
            0.0
        } else {
            self.energy_tolerance / scale
        };
        if !impulse_tolerance.is_finite()
            || impulse_tolerance <= 0.0
            || !complementarity_tolerance.is_finite()
            || complementarity_tolerance <= 0.0
            || !energy_tolerance.is_finite()
            || energy_tolerance < 0.0
        {
            return Err(FrictionalContactError::Invalid(
                "inertia-scaled tolerances out of representable range",
            ));
        }
        let newton = scale_newton_config(self.newton, Some(scale)).ok_or(
            FrictionalContactError::Invalid("inertia-scaled Newton configuration"),
        )?;
        Ok(EffectiveTolerances {
            inertia_scale: scale,
            impulse_tolerance,
            complementarity_tolerance,
            energy_tolerance,
            newton,
        })
    }
}
impl Default for FrictionalContactConfig {
    fn default() -> Self {
        Self {
            maximum_contacts: 21,
            maximum_range_variables: DEFAULT_RANGE_VARIABLES,
            inertia_scale: None,
            inertia_trace_floor: InertiaTraceFloor::MujocoMinVal,
            maximum_evaluations: 32768,
            maximum_newton_iterations: 96,
            velocity_tolerance: 1e-9,
            impulse_tolerance: 1e-9,
            complementarity_tolerance: 1e-9,
            energy_tolerance: 1e-9,
            matrix: SpdOrthantConfig::default(),
            newton: NewtonKrylovConfig {
                relative_tolerance: 1e-12,
                // Avoid oversolving early/degenerate linearizations. The
                // analytic action has no difference-scale noise; physical
                // gates and the outer absolute target remain independent.
                forcing_minimum: 1e-6,
                ..Default::default()
            },
        }
    }
}

/// Reconstructed law residuals; no natural-map residual substitutes for these.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrictionalContactResiduals {
    pub normal_impulse_violation: f64,
    pub normal_velocity_violation: f64,
    pub normal_complementarity: f64,
    pub cone_violation: f64,
    pub sliding_impulse_residual: f64,
    pub tangential_duality_gap: f64,
}

impl FrictionalContactResiduals {
    /// Normalize mass-proportional residuals (impulse and complementarity /
    /// duality gap) by `inertia_scale = 1 / max(MIN_INERTIA_TRACE, trace(M))`.
    /// Normal velocity violation is already mass-invariant (`[m/s]`).
    #[must_use]
    pub fn normalized(self, inertia_scale: f64) -> Self {
        Self {
            normal_impulse_violation: self.normal_impulse_violation * inertia_scale,
            normal_velocity_violation: self.normal_velocity_violation,
            normal_complementarity: self.normal_complementarity * inertia_scale,
            cone_violation: self.cone_violation * inertia_scale,
            sliding_impulse_residual: self.sliding_impulse_residual * inertia_scale,
            tangential_duality_gap: self.tangential_duality_gap * inertia_scale,
        }
    }

    /// Maximum across all six Signorini--Coulomb KKT residual components.
    #[must_use]
    pub fn max_component(self) -> f64 {
        self.normal_impulse_violation
            .max(self.normal_velocity_violation)
            .max(self.normal_complementarity)
            .max(self.cone_violation)
            .max(self.sliding_impulse_residual)
            .max(self.tangential_duality_gap)
    }

    fn componentwise_max(self, other: Self) -> Self {
        Self {
            normal_impulse_violation: self
                .normal_impulse_violation
                .max(other.normal_impulse_violation),
            normal_velocity_violation: self
                .normal_velocity_violation
                .max(other.normal_velocity_violation),
            normal_complementarity: self
                .normal_complementarity
                .max(other.normal_complementarity),
            cone_violation: self.cone_violation.max(other.cone_violation),
            sliding_impulse_residual: self
                .sliding_impulse_residual
                .max(other.sliding_impulse_residual),
            tangential_duality_gap: self
                .tangential_duality_gap
                .max(other.tangential_duality_gap),
        }
    }
}

/// Complete accepted candidate, in the ORIGINAL caller contact order.
#[derive(Clone, Debug, PartialEq)]
pub struct FrictionalContactResult {
    pub determinacy: FrictionalContactDeterminacy,
    pub impulses: Vec<[f64; 3]>,
    pub relative_velocities_after: Vec<[f64; 3]>,
    pub normal_targets: Vec<f64>,
    /// Original indices, ordered by stable contact ID, including separating
    /// geometrically active contacts that another contact may drive closed.
    pub active_indices: Vec<usize>,
    /// TOTAL relative slip midpoint work (`sum p . v_slip_mid`), independent of
    /// any admitted impulse gauge. Equals `body_relative_work_j` when all
    /// `surface_velocity_tangent` entries are zero.
    pub relative_work: f64,
    /// TOTAL body-relative midpoint work (`sum p . v_body_mid`), in J.
    /// Equal to `relative_work + surface_drive_work_j` up to rounding.
    pub body_relative_work_j: f64,
    /// External surface-drive energy supplied by nonzero contact surface
    /// velocities (`sum -p_t . v_surf_t`), in J. Zero when all surface
    /// velocities are zero.
    pub surface_drive_work_j: f64,
    /// Normal component of midpoint work (`sum p_n * v_n_mid`), in J.
    pub normal_relative_work_j: f64,
    /// Tangential slip midpoint work (`sum p_t . v_slip_t_mid`), in J.
    pub tangential_slip_work_j: f64,
    /// Nonnegative TOTAL impact loss; no automatic heat or friction partition.
    pub dissipated_energy: f64,
    pub passivity_residual: f64,
    pub residuals: FrictionalContactResiduals,
    /// Weighted block maximum-norm impulse contraction bound, strictly below
    /// one when that witness applies. Otherwise one: full-rank energy admission
    /// uses `impulse_energy_witness`, and UniqueVelocity carries its own witness.
    /// This is numerical admission, not an interval proof.
    pub contraction_bound: f64,
    /// Positive weights [normal magnitude, tangential Euclidean norm] for each
    /// contact in active_indices order, allowing independent witness checking.
    pub contraction_weights: Vec<f64>,
    /// Optional global candidate energy proof for independent rows whose block
    /// contraction test failed. Its rank is the entire active dimension, so
    /// equal mobility images imply equal impulses. The original contact law,
    /// passivity checks and Newton solve are unchanged; this is not a branch-
    /// local Jacobian nonsingularity test or a compliance regularization.
    pub impulse_energy_witness: Option<PsdVelocityWitness>,
    /// Present for every `UniqueVelocity` result. Unique impulses already
    /// determine work and need no additional range witness.
    pub impulse_work_witness: Option<PsdImpulseWorkWitness>,
    /// Minimum SPD pivot, or zero for the admitted semidefinite range lane.
    pub minimum_normalized_pivot: f64,
    /// Inverse inertia trace applied during tolerance gating (`1.0` when unscaled).
    pub inertia_scale: f64,
    pub evaluations: usize,
    pub nonlinear: Option<NewtonReport>,
}

impl FrictionalContactResult {
    /// First-law energy accounting receipt linking external surface-drive work,
    /// body-relative midpoint work, irreversible slip dissipation, and signed
    /// passivity slack (`-passivity_residual`).
    #[must_use]
    pub fn surface_energy_receipt(&self) -> surfacevel::SurfaceEnergyReceipt {
        surfacevel::SurfaceEnergyReceipt::from_balance(
            self.surface_drive_work_j,
            self.body_relative_work_j,
            self.dissipated_energy,
            -self.passivity_residual,
        )
    }
}

/// No variant publishes a partially accepted contact event.
#[derive(Debug)]
pub enum FrictionalContactError {
    Invalid(&'static str),
    /// Supplied (or connected-island) contact count exceeds the caller's
    /// declared `maximum_contacts` budget; contacts are never silently dropped.
    ContactBudgetExceeded {
        /// Contact count demanded by the input or connected island.
        demand: usize,
        /// Caller-declared `maximum_contacts` ceiling.
        budget: usize,
    },
    PenetratingContact {
        index: usize,
        gap: f64,
    },
    /// Indefinite, rank-ambiguous, or unsupported semidefinite mobility retains
    /// the original SPD refusal. A numerical PSD range without a Coulomb
    /// determinacy witness instead reaches UnresolvedDeterminacy or Nonunique.
    /// None of these outcomes asserts physical nonexistence.
    MobilityNotAdmitted(SpdOrthantError),
    Newton(NewtonError),
    NotConverged(NewtonReport),
    SolverInterrupted(SolverRunProgress),
    Cancelled,
    EvaluationBudget,
    NonFinite,
    ResidualNotSatisfied(FrictionalContactResiduals),
    EnergyIncrease {
        work: f64,
        allowed: f64,
    },
    /// Determined velocity alone does not determine total work. The checked
    /// work covector, including any exact locked-slip reductions, retains an
    /// unresolved mobility-null component. No arbitrary loss is published.
    UnresolvedWork {
        /// Range projection or original-matrix work-covector residual [m/s].
        range_velocity_residual: f64,
        /// Numerical admission allowance [m/s]. Locked sliding covectors
        /// derive this from the all-root impulse bound and energy allowance.
        allowed: f64,
    },
    /// Both witnesses satisfy the physical law and passivity gates and have
    /// distinct mobility images, hence different contact velocities. A change
    /// only in redundant impulse allocation does not trigger this refusal.
    /// Values are in original input order; no arbitrary branch is selected.
    Nonunique {
        first: Vec<[f64; 3]>,
        second: Vec<[f64; 3]>,
    },
    /// A residual-checked passive root is evidence of a candidate, not a
    /// determination. The bounded search did not certify a unique response.
    UnresolvedDeterminacy {
        candidate_impulses: Vec<[f64; 3]>,
    },
}
impl core::fmt::Display for FrictionalContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "coupled frictional contact: {self:?}")
    }
}
impl std::error::Error for FrictionalContactError {}

#[derive(Clone, Debug, Default)]
struct FrictionalContactScratch {
    order: Vec<usize>,
    active: Vec<usize>,
    targets: Vec<f64>,
    active_targets: Vec<f64>,
    free: Vec<f64>,
    mu: Vec<f64>,
    steps: Vec<f64>,
    matrix: Vec<f64>,
    contraction_l: Vec<f64>,
    contraction_weights: Vec<f64>,
    contraction_image: Vec<f64>,
}

impl FrictionalContactScratch {
    fn reserve_contacts(&mut self, contacts: usize) {
        let rows = contacts.saturating_mul(3);
        let matrix_entries = rows.saturating_mul(rows);
        self.order.reserve(contacts.saturating_sub(self.order.len()));
        self.active
            .reserve(contacts.saturating_sub(self.active.len()));
        self.targets
            .reserve(contacts.saturating_sub(self.targets.len()));
        self.active_targets
            .reserve(contacts.saturating_sub(self.active_targets.len()));
        self.mu.reserve(contacts.saturating_sub(self.mu.len()));
        self.free.reserve(rows.saturating_sub(self.free.len()));
        self.steps.reserve(rows.saturating_sub(self.steps.len()));
        self.matrix
            .reserve(matrix_entries.saturating_sub(self.matrix.len()));
    }

    fn allocated_bytes(&self) -> usize {
        use core::mem::size_of;
        (self.order.capacity() + self.active.capacity()) * size_of::<usize>()
            + (self.targets.capacity()
                + self.active_targets.capacity()
                + self.free.capacity()
                + self.mu.capacity()
                + self.steps.capacity()
                + self.matrix.capacity()
                + self.contraction_l.capacity()
                + self.contraction_weights.capacity()
                + self.contraction_image.capacity())
                * size_of::<f64>()
    }
}

/// Reusable heap-backed scratch storage for frictional multicontact solves.
///
/// Pre-sizing one workspace to the caller's per-island contact budget avoids
/// giant stack arrays and eliminates repeated allocation of dense `3N x 3N`
/// active submatrices and contraction matrices across steps and islands.
#[derive(Clone, Debug, Default)]
pub struct FrictionalContactWorkspace {
    contact_capacity: usize,
    inner: FrictionalContactScratch,
    island_contacts: Vec<FrictionalContact>,
    island_delassus: Vec<f64>,
}

impl FrictionalContactWorkspace {
    /// Allocate reusable scratch storage sized for up to `contact_capacity`
    /// contacts per island (in `0..=MAX_FRICTIONAL_CONTACTS`).
    pub fn with_contact_capacity(contact_capacity: usize) -> Result<Self, FrictionalContactError> {
        if contact_capacity > MAX_FRICTIONAL_CONTACTS {
            return Err(FrictionalContactError::Invalid(
                "workspace contact capacity exceeds MAX_FRICTIONAL_CONTACTS",
            ));
        }
        let mut inner = FrictionalContactScratch::default();
        inner.reserve_contacts(contact_capacity);
        Ok(Self {
            contact_capacity,
            inner,
            island_contacts: Vec::new(),
            island_delassus: Vec::new(),
        })
    }

    /// Declared pre-sized contact capacity (may grow lazily up to an admitted
    /// call's contact count).
    #[must_use]
    pub fn contact_capacity(&self) -> usize {
        self.contact_capacity
    }

    /// Live heap capacity owned by this workspace, in bytes.
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        use core::mem::size_of;
        self.inner.allocated_bytes()
            + self.island_contacts.capacity() * size_of::<FrictionalContact>()
            + self.island_delassus.capacity() * size_of::<f64>()
    }
}

/// How [`solve_frictional_contact_islands`] derives each island's dynamic
/// `inertia_scale` (`1.0 / max(MIN_INERTIA_TRACE, sum_{dof in island} M_{dof,dof})`).
#[derive(Clone, Copy, Debug)]
pub enum IslandInertia<'a> {
    /// Keep `config.inertia_scale` unchanged for every island.
    Unscaled,
    /// Estimate each island's trace from its positive normal Delassus diagonals
    /// (`sum_{i} 1 / W_{3i,3i}`).
    FromMobility,
    /// Exact MuJoCo 4.1.1 per-island inverse trace over the deduplicated union
    /// of DOF indices participating in each island's contacts.
    FromDofDiagonal {
        /// Global generalized inertia diagonal `M_{dof,dof}`.
        dof_inertia_diagonal: &'a [f64],
        /// One slice of DOF indices per contact, in original caller order.
        contact_dofs: &'a [&'a [usize]],
    },
    /// Explicit inertia diagonal slice per connected island, ordered by each
    /// island's minimum stable contact ID.
    PerIslandDiagonal(&'a [&'a [f64]]),
}

/// One independently solved connected contact island and its caller mapping.
#[derive(Clone, Debug, PartialEq)]
pub struct FrictionalIslandReport {
    /// Original caller contact indices belonging to this island, ascending.
    pub contact_indices: Vec<usize>,
    /// Inverse inertia trace applied to this island (`1.0` when unscaled).
    pub inertia_scale: f64,
    /// Native single-island solve result, in `contact_indices` order.
    pub result: FrictionalContactResult,
}

/// Aggregated result from solving disjoint connected contact islands
/// independently while preserving original caller contact order.
#[derive(Clone, Debug, PartialEq)]
pub struct FrictionalIslandsResult {
    /// Per-island receipts, ordered by each island's minimum stable contact ID.
    pub islands: Vec<FrictionalIslandReport>,
    /// Impulses in original caller contact order.
    pub impulses: Vec<[f64; 3]>,
    /// Post-event velocities in original caller contact order.
    pub relative_velocities_after: Vec<[f64; 3]>,
    /// Normal endpoint velocity targets in original caller contact order.
    pub normal_targets: Vec<f64>,
    /// Active original caller contact indices ordered by stable contact ID.
    pub active_indices: Vec<usize>,
    /// Total relative slip midpoint work across all islands (double-double sum).
    pub relative_work: f64,
    /// Total body-relative midpoint work across all islands (double-double sum), in J.
    pub body_relative_work_j: f64,
    /// Total external surface-drive energy supplied across all islands (double-double sum), in J.
    pub surface_drive_work_j: f64,
    /// Total normal midpoint work across all islands (double-double sum), in J.
    pub normal_relative_work_j: f64,
    /// Total tangential slip midpoint work across all islands (double-double sum), in J.
    pub tangential_slip_work_j: f64,
    /// Nonnegative total impact loss across all islands.
    pub dissipated_energy: f64,
    /// Nonnegative positive part of total relative work.
    pub passivity_residual: f64,
    /// Componentwise maximum raw residuals across all islands.
    pub residuals: FrictionalContactResiduals,
    /// Componentwise maximum inertia-normalized residuals across all islands.
    pub normalized_residuals: FrictionalContactResiduals,
    /// Sum of nonlinear callback evaluations across all islands.
    pub total_evaluations: usize,
}

impl FrictionalIslandsResult {
    /// Aggregated first-law energy accounting receipt across all islands.
    #[must_use]
    pub fn surface_energy_receipt(&self) -> surfacevel::SurfaceEnergyReceipt {
        surfacevel::SurfaceEnergyReceipt::from_balance(
            self.surface_drive_work_j,
            self.body_relative_work_j,
            self.dissipated_energy,
            -self.passivity_residual,
        )
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], rank: &mut [u8], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return;
    }
    if rank[ra] < rank[rb] {
        parent[ra] = rb;
    } else if rank[ra] > rank[rb] {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra] += 1;
    }
}

/// Partition `0..contact_count` into connected islands based on nonzero `3 x 3`
/// coupling blocks in the row-major `3N x 3N` Delassus mobility matrix.
///
/// Any nonzero entry in `W_{ij}` OR `W_{ji}` merges contacts `i` and `j`, so an
/// asymmetric coupling block is never hidden by splitting. Each returned island
/// lists original contact indices in ascending order; islands are ordered by
/// their smallest contact index.
pub fn connected_contact_islands(
    contact_count: usize,
    delassus: &[f64],
) -> Result<Vec<Vec<usize>>, FrictionalContactError> {
    let d = contact_count
        .checked_mul(3)
        .ok_or(FrictionalContactError::Invalid("contact count overflow"))?;
    if d.checked_mul(d) != Some(delassus.len()) {
        return Err(FrictionalContactError::Invalid("mobility shape"));
    }
    if contact_count == 0 {
        return Ok(Vec::new());
    }
    let mut parent: Vec<usize> = (0..contact_count).collect();
    let mut rank = vec![0_u8; contact_count];
    for i in 0..contact_count {
        for j in (i + 1)..contact_count {
            let mut coupled = false;
            'block: for a in 0..3 {
                let row_ij = (3 * i + a) * d + 3 * j;
                let row_ji = (3 * j + a) * d + 3 * i;
                for b in 0..3 {
                    if delassus[row_ij + b] != 0.0 || delassus[row_ji + b] != 0.0 {
                        coupled = true;
                        break 'block;
                    }
                }
            }
            if coupled {
                uf_union(&mut parent, &mut rank, i, j);
            }
        }
    }
    let mut slot_of_root = vec![usize::MAX; contact_count];
    let mut islands: Vec<Vec<usize>> = Vec::new();
    for i in 0..contact_count {
        let root = uf_find(&mut parent, i);
        let slot = &mut slot_of_root[root];
        if *slot == usize::MAX {
            *slot = islands.len();
            islands.push(Vec::new());
        }
        islands[*slot].push(i);
    }
    Ok(islands)
}

/// Decompose a scene mobility matrix into disjoint connected contact islands
/// and solve each island independently while reusing `workspace`.
///
/// `config.maximum_contacts` applies **per connected island**, so two distant
/// 20-contact robots solve two 20-contact problems rather than one 40-contact
/// problem. Any connected island with `island.len() > config.maximum_contacts`
/// refuses immediately with [`FrictionalContactError::ContactBudgetExceeded`].
pub fn solve_frictional_contact_islands(
    contacts: &[FrictionalContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    inertia: IslandInertia<'_>,
    workspace: &mut FrictionalContactWorkspace,
    cancelled: impl FnMut() -> bool,
) -> Result<FrictionalIslandsResult, FrictionalContactError> {
    solve_islands_in_scratch(
        contacts, None, delassus, config, inertia, workspace, cancelled,
    )
}

#[allow(clippy::too_many_lines)]
fn solve_islands_in_scratch(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    delassus: &[f64],
    config: FrictionalContactConfig,
    inertia: IslandInertia<'_>,
    workspace: &mut FrictionalContactWorkspace,
    mut cancelled: impl FnMut() -> bool,
) -> Result<FrictionalIslandsResult, FrictionalContactError> {
    use FrictionalContactError as E;
    poll(&mut cancelled)?;
    validate_config(config)?;
    let n = contacts.len();
    if let Some(svs) = surface_velocities {
        if svs.len() != n {
            return Err(E::Invalid("surface velocity count mismatch"));
        }
        for &sv in svs {
            surfacevel::validate_surface_velocity(sv)?;
        }
    }
    let d = n
        .checked_mul(3)
        .ok_or(E::Invalid("contact count overflow"))?;
    if d.checked_mul(d) != Some(delassus.len()) || delassus.iter().any(|v| !v.is_finite()) {
        return Err(E::Invalid("mobility shape or finite entries"));
    }
    let mut ids: Vec<u64> = contacts.iter().map(|c| c.id).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return Err(E::Invalid("duplicate contact ID"));
    }
    let mut groups = connected_contact_islands(n, delassus)?;
    groups.sort_unstable_by_key(|group| {
        group
            .iter()
            .map(|&idx| contacts[idx].id)
            .min()
            .unwrap_or(u64::MAX)
    });
    match inertia {
        IslandInertia::Unscaled | IslandInertia::FromMobility => {}
        IslandInertia::FromDofDiagonal {
            dof_inertia_diagonal,
            contact_dofs,
        } => {
            if contact_dofs.len() != n
                || dof_inertia_diagonal
                    .iter()
                    .any(|m| !m.is_finite() || *m < 0.0)
            {
                return Err(E::Invalid(
                    "valid nonnegative DOF inertia diagonal and per-contact DOF map required",
                ));
            }
            for &dofs in contact_dofs {
                if dofs.iter().any(|&dof| dof >= dof_inertia_diagonal.len()) {
                    return Err(E::Invalid("contact DOF index out of bounds"));
                }
            }
        }
        IslandInertia::PerIslandDiagonal(diags) => {
            if diags.len() != groups.len() {
                return Err(E::Invalid("per-island inertia diagonal count mismatch"));
            }
        }
    }
    for group in &groups {
        poll(&mut cancelled)?;
        if group.len() > config.maximum_contacts {
            return Err(E::ContactBudgetExceeded {
                demand: group.len(),
                budget: config.maximum_contacts,
            });
        }
    }
    let mut islands = Vec::with_capacity(groups.len());
    let mut impulses = vec![[0.0; 3]; n];
    let mut relative_velocities_after = vec![[0.0; 3]; n];
    let mut normal_targets = vec![0.0; n];
    let mut active_indices = Vec::new();
    let mut total_work = Dd::ZERO;
    let mut total_body_work = Dd::ZERO;
    let mut total_source_work = Dd::ZERO;
    let mut total_normal_work = Dd::ZERO;
    let mut total_tangential_slip_work = Dd::ZERO;
    let mut residuals = FrictionalContactResiduals::default();
    let mut normalized_residuals = FrictionalContactResiduals::default();
    let mut total_evaluations = 0usize;
    let mut dof_scratch = Vec::new();
    let mut island_svels: Vec<[f64; 3]> = Vec::new();

    for (slot, group) in groups.into_iter().enumerate() {
        poll(&mut cancelled)?;
        let k = group.len();
        let dk = 3 * k;
        workspace.island_contacts.clear();
        workspace
            .island_contacts
            .reserve(k.saturating_sub(workspace.island_contacts.capacity()));
        for &orig in &group {
            workspace.island_contacts.push(contacts[orig]);
        }
        workspace.island_delassus.clear();
        workspace
            .island_delassus
            .reserve((dk * dk).saturating_sub(workspace.island_delassus.capacity()));
        for &oi in &group {
            poll(&mut cancelled)?;
            for a in 0..3 {
                let row_base = (3 * oi + a) * d;
                for &oj in &group {
                    let col_base = row_base + 3 * oj;
                    workspace
                        .island_delassus
                        .extend_from_slice(&delassus[col_base..col_base + 3]);
                }
            }
        }
        let mut island_config = config;
        match inertia {
            IslandInertia::Unscaled => {}
            IslandInertia::FromMobility => {
                let scale = mobility_inertia_scale_with_floor(
                    &workspace.island_delassus,
                    k,
                    config.inertia_trace_floor,
                )
                .ok_or(E::Invalid("finite positive normal mobility diagonal required"))?;
                island_config.inertia_scale = Some(scale);
            }
            IslandInertia::FromDofDiagonal {
                dof_inertia_diagonal,
                contact_dofs,
            } => {
                dof_scratch.clear();
                for &orig in &group {
                    dof_scratch.extend_from_slice(contact_dofs[orig]);
                }
                dof_scratch.sort_unstable();
                dof_scratch.dedup();
                let mut trace = Dd::ZERO;
                for &dof in &dof_scratch {
                    trace = trace + Dd::from_f64(dof_inertia_diagonal[dof]);
                    if !trace.hi.is_finite() || !trace.lo.is_finite() {
                        return Err(E::Invalid("island inertia trace overflow"));
                    }
                }
                let scale = config
                    .inertia_trace_floor
                    .scale_from_trace(trace.to_f64())
                    .ok_or(E::Invalid("island inertia scale out of range"))?;
                island_config.inertia_scale = Some(scale);
            }
            IslandInertia::PerIslandDiagonal(diags) => {
                island_config.inertia_scale = Some(island_inertia_scale_with_floor(
                    diags[slot],
                    config.inertia_trace_floor,
                )?);
            }
        }
        let island_surface = match surface_velocities {
            None => None,
            Some(svs) => {
                island_svels.clear();
                island_svels.reserve(k.saturating_sub(island_svels.capacity()));
                let mut any_nonzero = false;
                for &orig in &group {
                    let sv = svs[orig];
                    if sv != [0.0; 3] {
                        any_nonzero = true;
                    }
                    island_svels.push(sv);
                }
                any_nonzero.then_some(island_svels.as_slice())
            }
        };
        let report = solve_in_scratch(
            &workspace.island_contacts,
            island_surface,
            &workspace.island_delassus,
            island_config,
            &mut workspace.inner,
            &mut cancelled,
        )?;
        let scale = report.inertia_scale;
        for (local, &orig) in group.iter().enumerate() {
            impulses[orig] = report.impulses[local];
            relative_velocities_after[orig] = report.relative_velocities_after[local];
            normal_targets[orig] = report.normal_targets[local];
        }
        for &local_active in &report.active_indices {
            active_indices.push(group[local_active]);
        }
        total_work = total_work + Dd::from_f64(report.relative_work);
        total_body_work = total_body_work + Dd::from_f64(report.body_relative_work_j);
        total_source_work = total_source_work + Dd::from_f64(report.surface_drive_work_j);
        total_normal_work = total_normal_work + Dd::from_f64(report.normal_relative_work_j);
        total_tangential_slip_work =
            total_tangential_slip_work + Dd::from_f64(report.tangential_slip_work_j);
        if [
            total_work,
            total_body_work,
            total_source_work,
            total_normal_work,
            total_tangential_slip_work,
        ]
        .iter()
        .any(|acc| !acc.hi.is_finite() || !acc.lo.is_finite())
        {
            return Err(E::NonFinite);
        }
        residuals = residuals.componentwise_max(report.residuals);
        normalized_residuals =
            normalized_residuals.componentwise_max(report.residuals.normalized(scale));
        total_evaluations = total_evaluations.saturating_add(report.evaluations);
        workspace.contact_capacity = workspace.contact_capacity.max(k);
        islands.push(FrictionalIslandReport {
            contact_indices: group,
            inertia_scale: scale,
            result: report,
        });
    }
    active_indices.sort_unstable_by_key(|&i| contacts[i].id);
    let relative_work = total_work.to_f64();
    let body_relative_work_j = total_body_work.to_f64();
    let surface_drive_work_j = total_source_work.to_f64();
    let normal_relative_work_j = total_normal_work.to_f64();
    let tangential_slip_work_j = total_tangential_slip_work.to_f64();
    if [
        relative_work,
        body_relative_work_j,
        surface_drive_work_j,
        normal_relative_work_j,
        tangential_slip_work_j,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(E::NonFinite);
    }
    poll(&mut cancelled)?;
    Ok(FrictionalIslandsResult {
        islands,
        impulses,
        relative_velocities_after,
        normal_targets,
        active_indices,
        relative_work,
        body_relative_work_j,
        surface_drive_work_j,
        normal_relative_work_j,
        tangential_slip_work_j,
        dissipated_energy: (-relative_work).max(0.0),
        passivity_residual: relative_work.max(0.0),
        residuals,
        normalized_residuals,
        total_evaluations,
    })
}

/// Solve one frozen-geometry event using full row-major `3N x 3N` mobility.
/// Entries have units kg^-1; vectors are normal-first, contact-major. Every
/// mutation is private scratch. Cancellation, numerical failure, energy growth,
/// or unresolved determinacy returns no authority to update physical state.
pub fn solve_frictional_contacts(
    contacts: &[FrictionalContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<FrictionalContactResult, FrictionalContactError> {
    let mut workspace = FrictionalContactWorkspace::default();
    solve_frictional_contacts_in_workspace(contacts, delassus, config, &mut workspace, cancelled)
}

/// Same contract as [`solve_frictional_contacts`], reusing caller-owned heap
/// scratch buffers inside `workspace`.
pub fn solve_frictional_contacts_in_workspace(
    contacts: &[FrictionalContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    workspace: &mut FrictionalContactWorkspace,
    mut cancelled: impl FnMut() -> bool,
) -> Result<FrictionalContactResult, FrictionalContactError> {
    let result = solve_in_scratch(
        contacts,
        None,
        delassus,
        config,
        &mut workspace.inner,
        &mut cancelled,
    )?;
    workspace.contact_capacity = workspace.contact_capacity.max(contacts.len());
    Ok(result)
}

fn solve_in_scratch(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    delassus: &[f64],
    config: FrictionalContactConfig,
    scratch: &mut FrictionalContactScratch,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<FrictionalContactResult, FrictionalContactError> {
    solve_in_scratch_with_warmstart(
        contacts,
        surface_velocities,
        delassus,
        config,
        None,
        scratch,
        cancelled,
    )
    .map(|(result, _)| result)
}

#[allow(clippy::too_many_lines)]
fn solve_in_scratch_with_warmstart(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    delassus: &[f64],
    config: FrictionalContactConfig,
    warmstart_req: Option<(&warmstart::WarmstartState, warmstart::WarmstartOptions)>,
    scratch: &mut FrictionalContactScratch,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(FrictionalContactResult, warmstart::WarmstartReceipt), FrictionalContactError> {
    use FrictionalContactError as E;
    poll(cancelled)?;
    validate_config(config)?;
    let effective = config.effective_tolerances()?;
    let n = contacts.len();
    if let Some(svs) = surface_velocities {
        if svs.len() != n {
            return Err(E::Invalid("surface velocity count mismatch"));
        }
        for &sv in svs {
            surfacevel::validate_surface_velocity(sv)?;
        }
    }
    if n > config.maximum_contacts {
        return Err(E::ContactBudgetExceeded {
            demand: n,
            budget: config.maximum_contacts,
        });
    }
    if n.checked_mul(n)
        .and_then(|nn| nn.checked_mul(9))
        != Some(delassus.len())
        || delassus.iter().any(|v| !v.is_finite())
    {
        return Err(E::Invalid("mobility shape or finite entries"));
    }
    scratch.order.clear();
    scratch.order.extend(0..n);
    scratch.order.sort_unstable_by_key(|&i| contacts[i].id);
    if scratch
        .order
        .windows(2)
        .any(|w| contacts[w[0]].id == contacts[w[1]].id)
    {
        return Err(E::Invalid("duplicate contact ID"));
    }
    scratch.targets.clear();
    scratch.targets.resize(n, 0.0);
    for (i, c) in contacts.iter().enumerate() {
        poll(cancelled)?;
        if !c.gap.is_finite()
            || !c.activation_tolerance.is_finite()
            || c.activation_tolerance < 0.0
            || c.relative_velocity.iter().any(|v| !v.is_finite())
            || !c.friction_coefficient.is_finite()
            || c.friction_coefficient < 0.0
        {
            return Err(E::Invalid("contact geometry, velocity or friction"));
        }
        if c.gap < 0.0 {
            return Err(E::PenetratingContact {
                index: i,
                gap: c.gap,
            });
        }
        scratch.targets[i] = match c.normal_law {
            NormalVelocityLaw::NewtonRestitution { coefficient }
                if coefficient.is_finite() && (0.0..=1.0).contains(&coefficient) =>
            {
                -coefficient * c.relative_velocity[0].min(0.0)
            }
            NormalVelocityLaw::Target { speed } if speed.is_finite() && speed >= 0.0 => speed,
            _ => return Err(E::Invalid("normal endpoint law")),
        };
    }
    scratch.active.clear();
    for &i in &scratch.order {
        if contacts[i].gap <= contacts[i].activation_tolerance {
            scratch.active.push(i);
        }
    }
    let active_len = scratch.active.len();
    let d = 3 * active_len;
    scratch.matrix.clear();
    scratch
        .matrix
        .reserve((d * d).saturating_sub(scratch.matrix.capacity()));
    scratch.free.clear();
    scratch
        .free
        .reserve(d.saturating_sub(scratch.free.capacity()));
    scratch.mu.clear();
    scratch
        .mu
        .reserve(active_len.saturating_sub(scratch.mu.capacity()));
    for &i in &scratch.active {
        poll(cancelled)?;
        let mut free_v = contacts[i].relative_velocity;
        if let Some(svs) = surface_velocities {
            let sv = svs[i];
            if sv[0] != 0.0 {
                free_v[1] = (Dd::from_f64(free_v[1]) + Dd::from_f64(sv[0])).to_f64();
            }
            if sv[1] != 0.0 {
                free_v[2] = (Dd::from_f64(free_v[2]) + Dd::from_f64(sv[1])).to_f64();
            }
            if !free_v[1].is_finite() || !free_v[2].is_finite() {
                return Err(E::NonFinite);
            }
        }
        scratch.free.extend_from_slice(&free_v);
        scratch.mu.push(contacts[i].friction_coefficient);
        for a in 0..3 {
            let row_base = (3 * i + a) * (3 * n);
            for &j in &scratch.active {
                let col_base = row_base + 3 * j;
                scratch
                    .matrix
                    .extend_from_slice(&delassus[col_base..col_base + 3]);
            }
        }
    }
    let has_locked_tangent_pairs = locked_tangents::has_locked_pair(&scratch.matrix, d);
    let mut ws_receipt = warmstart::WarmstartReceipt::empty_problem();
    let mut warm_seed_plan: Option<(Vec<f64>, NewtonKrylovConfig, bool)> = None;
    if let Some((ws_state, ws_opts)) = warmstart_req
        && d > 0
    {
        let fast_ok = warmstart::mobility_passes_fast_check(
            &scratch.matrix,
            active_len,
            config.matrix.symmetry_tolerance,
        );
        scratch.steps.clear();
        scratch
            .steps
            .reserve(d.saturating_sub(scratch.steps.capacity()));
        let mut steps_valid = true;
        for k in 0..active_len {
            let a = 3 * k;
            let nn = scratch.matrix[a * d + a];
            if !nn.is_finite() || nn <= 0.0 {
                steps_valid = false;
                break;
            }
            let rn = 1.0 / nn;
            let tangent_diagonal =
                scratch.matrix[(a + 1) * d + a + 1] + scratch.matrix[(a + 2) * d + a + 2];
            let rt = if tangent_diagonal == 0.0 {
                rn
            } else if tangent_diagonal > 0.0 {
                2.0 / tangent_diagonal
            } else {
                steps_valid = false;
                break;
            };
            if !rn.is_finite() || !rt.is_finite() || rn <= 0.0 || rt <= 0.0 {
                steps_valid = false;
                break;
            }
            scratch.steps.extend_from_slice(&[rn, rt, rt]);
        }
        if steps_valid {
            scratch.active_targets.clear();
            for &i in &scratch.active {
                scratch.active_targets.push(scratch.targets[i]);
            }
            let mut capped_newton = effective.newton;
            if config.inertia_scale.is_some()
                && capped_newton.absolute_tolerance > 0.0
                && let Some(min_step) = scratch.steps.iter().copied().reduce(f64::min)
            {
                let velocity_impulse_cap = 0.25 * min_step * config.velocity_tolerance;
                if velocity_impulse_cap.is_finite() && velocity_impulse_cap > 0.0 {
                    capped_newton.absolute_tolerance =
                        capped_newton.absolute_tolerance.min(velocity_impulse_cap);
                }
            }
            if let Some(mut eval) = warmstart::evaluate_guard(
                contacts,
                &scratch.active,
                &scratch.matrix,
                &scratch.free,
                &scratch.active_targets,
                &scratch.steps,
                &scratch.mu,
                ws_state,
                capped_newton,
                effective.inertia_scale,
                ws_opts,
                fast_ok && !has_locked_tangent_pairs,
            ) {
                if eval.try_zero_iter_exit
                    && let Some(seed) = eval.projected_seed.as_ref()
                {
                    match audit(
                        contacts,
                        surface_velocities,
                        delassus,
                        &scratch.order,
                        &scratch.active,
                        &scratch.targets,
                        seed,
                        config,
                        effective,
                        cancelled,
                    ) {
                        Ok(mut audited) => {
                            audited.evaluations = 1;
                            audited.nonlinear = Some(warmstart::zero_iter_newton_report(
                                eval.receipt.warm_residual_norm,
                            ));
                            poll(cancelled)?;
                            return Ok((audited, eval.receipt));
                        }
                        Err(E::Cancelled) => return Err(E::Cancelled),
                        Err(_) => {
                            eval.receipt.skipped_factorization = false;
                            if eval.receipt.warm_residual_norm < eval.receipt.cold_residual_norm {
                                eval.receipt.disposition = warmstart::WarmstartDisposition::Accepted;
                            } else {
                                eval.receipt.disposition =
                                    warmstart::WarmstartDisposition::RejectedWorseThanCold;
                                eval.projected_seed = None;
                            }
                        }
                    }
                }
                ws_receipt = eval.receipt;
                if let Some(seed) = eval.projected_seed {
                    warm_seed_plan = Some((
                        seed,
                        eval.warm_newton_config,
                        ws_opts.fallback_to_cold_on_stall,
                    ));
                }
            }
        }
    }
    let (minimum_pivot, range_admission, spd_factor) =
        match admit_spd_mobility(&scratch.matrix, d, config.matrix, cancelled) {
            Ok((minimum_pivot, factor)) => (minimum_pivot, None, factor),
            Err(SpdOrthantError::Cancelled) => return Err(E::Cancelled),
            Err(
                error @ (SpdOrthantError::NotPositiveDefinite { .. }
                | SpdOrthantError::Degenerate { .. }),
            ) => {
                if d > config.maximum_range_variables
                    || (0..active_len).any(|k| scratch.matrix[(3 * k) * d + 3 * k] <= 0.0)
                {
                    return Err(E::MobilityNotAdmitted(error));
                }
                let admission = range::admit(
                    &scratch.matrix,
                    d,
                    config.matrix,
                    config.maximum_range_variables,
                    cancelled,
                )?;
                match admission {
                    Some(admission) => (0.0, Some(admission), None),
                    None => return Err(E::MobilityNotAdmitted(error)),
                }
            }
            Err(error) => return Err(E::MobilityNotAdmitted(error)),
        };
    scratch.steps.clear();
    scratch
        .steps
        .reserve(d.saturating_sub(scratch.steps.capacity()));
    for k in 0..active_len {
        let a = 3 * k;
        let rn = 1.0 / scratch.matrix[a * d + a];
        // One common step preserves the Euclidean Coulomb disk in both axes.
        let tangent_diagonal =
            scratch.matrix[(a + 1) * d + a + 1] + scratch.matrix[(a + 2) * d + a + 2];
        // Any finite positive projection step defines the SAME Coulomb law.
        // A truly locked pair can use the existing normal mobility scale;
        // this is numerical solver scaling, never an entry added to W.
        let rt = if tangent_diagonal == 0.0 {
            rn
        } else {
            2.0 / tangent_diagonal
        };
        if !rn.is_finite() || !rt.is_finite() || rn <= 0.0 || rt <= 0.0 {
            return Err(E::NonFinite);
        }
        scratch.steps.extend_from_slice(&[rn, rt, rt]);
    }
    let mut range_witness = match &range_admission {
        Some(admission) => admission.normal_observable_witness(&scratch.mu, cancelled)?,
        None => None,
    };
    let witness = if range_admission.is_some() {
        None
    } else {
        contraction_witness_in_scratch(
            &scratch.matrix,
            &scratch.steps,
            &scratch.mu,
            &mut scratch.contraction_l,
            &mut scratch.contraction_weights,
            &mut scratch.contraction_image,
            cancelled,
        )?
    };
    scratch.active_targets.clear();
    for &i in &scratch.active {
        scratch.active_targets.push(scratch.targets[i]);
    }
    let order = &scratch.order;
    let active = &scratch.active;
    let targets = &scratch.targets;
    let active_targets = &scratch.active_targets;
    let matrix = &scratch.matrix;
    let free = &scratch.free;
    let mu = &scratch.mu;
    let steps = &scratch.steps;
    let mut newton_config = effective.newton;
    if config.inertia_scale.is_some()
        && newton_config.absolute_tolerance > 0.0
        && let Some(min_step) = steps.iter().copied().reduce(f64::min)
    {
        // `inertia_scale = 1 / trace(M)` scales impulse tolerances by the total
        // island inertia `trace(M)`, which grows with DOF count and can exceed
        // the smallest per-contact diagonal mass `r_min = min(r_n, r_t)`.
        // Because `NaturalMap` rows for active normal and sticking tangent
        // contacts equal `r_k * v_k`, an impulse stopping target above
        // `r_min * velocity_tolerance` lets inexact Newton terminate with slip
        // `||v_t|| > velocity_tolerance` on a sticking contact, tripping the
        // sliding KKT check with a spurious `O(mu * p_n)` residual. Capping at
        // `0.25 * r_min * velocity_tolerance` stays strictly linear under
        // uniform mass scaling `M -> alpha * M` (`r_min -> alpha * r_min`)
        // while guaranteeing `||v_t|| <= 0.25 * velocity_tolerance` on every
        // sticking contact and `|v_n - target| <= 0.25 * velocity_tolerance` on
        // every active normal contact when `relative_tolerance == 0`.
        let velocity_impulse_cap = 0.25 * min_step * config.velocity_tolerance;
        if velocity_impulse_cap.is_finite() && velocity_impulse_cap > 0.0 {
            newton_config.absolute_tolerance =
                newton_config.absolute_tolerance.min(velocity_impulse_cap);
        }
    }
    let evaluations = Cell::new(0);
    let cancel = RefCell::new(cancelled);
    let preconditioner = if let Some(factor) = &spd_factor {
        natural::Preconditioner::Mobility(factor)
    } else if range_admission.is_some() {
        natural::Preconditioner::Range
    } else {
        natural::Preconditioner::Identity
    };
    let solve_with_config = |seed: Vec<f64>, cfg: NewtonKrylovConfig| -> Result<(Vec<f64>, NewtonReport), E> {
        let problem = natural::NaturalMap::new(
            matrix,
            free,
            active_targets,
            steps,
            mu,
            &evaluations,
            config.maximum_evaluations,
            preconditioner,
            || (**cancel.borrow_mut())(),
        );
        let construction = NewtonKrylovState::new(&problem, seed, cfg);
        if let Some(e) = problem.take_failure() {
            return Err(e);
        }
        let mut state = construction.map_err(E::Newton)?;
        let report = state.run_controlled(&problem, config.maximum_newton_iterations, &mut || {
            problem.has_failed() || (**cancel.borrow_mut())()
        });
        if let Some(e) = problem.take_failure() {
            return Err(e);
        }
        if report.progress == SolverRunProgress::Paused {
            return Err(E::Cancelled);
        }
        if report.progress != SolverRunProgress::Complete {
            return Err(E::SolverInterrupted(report.progress));
        }
        if !report.report.converged {
            return Err(E::NotConverged(report.report));
        }
        if has_locked_tangent_pairs {
            locked_tangents::complete_tractions(
                matrix,
                free,
                mu,
                &mut state.x,
                &mut **cancel.borrow_mut(),
            )?;
        }
        Ok((state.x, report.report))
    };
    let solve = |seed: Vec<f64>| solve_with_config(seed, newton_config);
    let warm_outcome = if d > 0
        && let Some((warm_seed, warm_cfg, allow_cold_fallback)) = warm_seed_plan
    {
        match solve_with_config(warm_seed, warm_cfg) {
            Ok((point, report)) => Some((point, Some(report))),
            Err(E::Cancelled) => return Err(E::Cancelled),
            Err(_) if allow_cold_fallback => {
                ws_receipt.disposition = warmstart::WarmstartDisposition::FallbackToColdAfterStall;
                None
            }
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    let (mut point, report) = if let Some(warm_done) = warm_outcome {
        warm_done
    } else if d == 0 {
        (vec![], None)
    } else {
        match solve(vec![0.0; d]) {
            Ok((point, report)) => (point, Some(report)),
            Err(E::NotConverged(first))
                if range_admission.is_some()
                    && (first.iterations < config.maximum_newton_iterations
                        || (config.maximum_newton_iterations > 1
                            && matches!(
                                first.diagnosis,
                                Some(
                                    NewtonStallDiagnosis::Plateau
                                        | NewtonStallDiagnosis::LineSearchRejected
                                )
                            ))) =>
            {
                // The zero seed sits on the collapsed Coulomb disk apex (radius = 0),
                // where ULP-level residual slip can push a PSD iterate onto the curved
                // cone boundary (tiny singular value) and stall the line search. Retry
                // once from a row-sum-scaled pure-normal seed strictly inside the open
                // disk, sharing the same evaluation budget and audit/determinacy gates.
                let mut normal_seed = vec![0.0; d];
                for k in 0..active.len() {
                    let a = 3 * k;
                    let gap_speed = (targets[active[k]] - free[a]).max(0.0);
                    if gap_speed > 0.0 {
                        let row_sum: f64 =
                            (0..active.len()).map(|j| matrix[a * d + 3 * j].abs()).sum();
                        if row_sum.is_finite() && row_sum > 0.0 {
                            let pn = gap_speed / row_sum;
                            if pn.is_finite() && pn > 0.0 {
                                normal_seed[a] = pn;
                            }
                        }
                    }
                }
                if normal_seed.iter().any(|&v| v > 0.0) {
                    match solve(normal_seed) {
                        Ok((point, report)) => (point, Some(report)),
                        Err(E::Cancelled) => return Err(E::Cancelled),
                        Err(_) => return Err(E::NotConverged(first)),
                    }
                } else {
                    return Err(E::NotConverged(first));
                }
            }
            Err(error) => return Err(error),
        }
    };
    let mut result = audit(
        contacts,
        surface_velocities,
        delassus,
        order,
        active,
        targets,
        &point,
        config,
        effective,
        &mut **cancel.borrow_mut(),
    )?;
    // Newton can converge on an inactive/separating contact with tiny negative
    // normal roundoff (inside impulse_tolerance). Zeroing all three components
    // of such a detached contact (since Coulomb capacity mu*max(p_n, 0) = 0)
    // and re-auditing eliminates unphysical negative normal roundoff before
    // global determinacy certification.
    if (0..active.len()).any(|k| point[3 * k] < 0.0) {
        let mut snapped = point.clone();
        for k in 0..active.len() {
            if snapped[3 * k] < 0.0 {
                snapped[3 * k] = 0.0;
                snapped[3 * k + 1] = 0.0;
                snapped[3 * k + 2] = 0.0;
            }
        }
        match audit(
            contacts,
            surface_velocities,
            delassus,
            order,
            active,
            targets,
            &snapped,
            config,
            effective,
            &mut **cancel.borrow_mut(),
        ) {
            Ok(snapped_result) => {
                point = snapped;
                result = snapped_result;
            }
            Err(E::Cancelled) => return Err(E::Cancelled),
            Err(_) => {}
        }
    }
    if range_witness.is_none() {
        if let Some(admission) = &range_admission {
            let velocity =
                active_slip_velocities(active, &result.relative_velocities_after, surface_velocities)?;
            range_witness = normal_gauge::direction_witness(
                admission,
                mu,
                &point,
                &velocity,
                None,
                config,
                &mut **cancel.borrow_mut(),
            )?;
            if range_witness.is_none() {
                let projected = normal_gauge::range_representative(
                    admission,
                    &point,
                    config,
                    &mut **cancel.borrow_mut(),
                )?;
                if let Some(mut candidate) = projected {
                    if has_locked_tangent_pairs {
                        locked_tangents::complete_tractions(
                            matrix,
                            free,
                            mu,
                            &mut candidate,
                            &mut **cancel.borrow_mut(),
                        )?;
                    }
                    let checked = audit(
                        contacts,
                        surface_velocities,
                        delassus,
                        order,
                        active,
                        targets,
                        &candidate,
                        config,
                        effective,
                        &mut **cancel.borrow_mut(),
                    );
                    match checked {
                        Ok(representative) => {
                            let velocity = active_slip_velocities(
                                active,
                                &representative.relative_velocities_after,
                                surface_velocities,
                            )?;
                            range_witness = normal_gauge::direction_witness(
                                admission,
                                mu,
                                &candidate,
                                &velocity,
                                None,
                                config,
                                &mut **cancel.borrow_mut(),
                            )?;
                            if range_witness.is_none() {
                                range_witness = try_zero_shear_witness(
                                    admission,
                                    mu,
                                    &candidate,
                                    &velocity,
                                    config,
                                    effective,
                                    &mut **cancel.borrow_mut(),
                                )?;
                            }
                            if range_witness.is_some() {
                                result = representative;
                            }
                        }
                        Err(E::Cancelled) => return Err(E::Cancelled),
                        _ => {}
                    }
                }
            }
            if range_witness.is_none() {
                let proposed = normal_gauge::coherent_representative(
                    admission,
                    matrix,
                    &point,
                    free,
                    config,
                    &mut **cancel.borrow_mut(),
                )?;
                if let Some((mut candidate, directions)) = proposed {
                    if has_locked_tangent_pairs {
                        locked_tangents::complete_tractions(
                            matrix,
                            free,
                            mu,
                            &mut candidate,
                            &mut **cancel.borrow_mut(),
                        )?;
                    }
                    // A numerical gauge proposal never bypasses the original
                    // full matrix, unilateral law, circular cone or work gate.
                    let checked = audit(
                        contacts,
                        surface_velocities,
                        delassus,
                        order,
                        active,
                        targets,
                        &candidate,
                        config,
                        effective,
                        &mut **cancel.borrow_mut(),
                    );
                    match checked {
                        Ok(representative) => {
                            let velocity = active_slip_velocities(
                                active,
                                &representative.relative_velocities_after,
                                surface_velocities,
                            )?;
                            range_witness = normal_gauge::direction_witness(
                                admission,
                                mu,
                                &candidate,
                                &velocity,
                                Some(&directions),
                                config,
                                &mut **cancel.borrow_mut(),
                            )?;
                            if range_witness.is_some() {
                                result = representative;
                            }
                        }
                        Err(E::Cancelled) => return Err(E::Cancelled),
                        _ => {}
                    }
                }
            }
        }
    }
    // A strong normal/tangent coupling can defeat the block norm bound even
    // when the law has exactly one impulse. Reuse the global candidate energy
    // argument on the FULL positive range before refusing that physical solve.
    // E + delta_p_n dot C delta_v_t <= 0 holds against every other Coulomb
    // root; positive energy coercivity forces delta_p=0 for an SPD mobility.
    // The spectral work is skipped on the existing contraction fast path.
    if range_admission.is_none()
        && witness.is_none()
        && (1..=config.maximum_range_variables).contains(&d)
    {
        let admission = range::admit_positive_definite(
            matrix,
            d,
            config.matrix,
            config.maximum_range_variables,
            &mut **cancel.borrow_mut(),
        )?;
        if let Some(admission) = admission {
            let velocity =
                active_slip_velocities(active, &result.relative_velocities_after, surface_velocities)?;
            result.impulse_energy_witness = normal_gauge::direction_witness(
                &admission,
                mu,
                &point,
                &velocity,
                None,
                config,
                &mut **cancel.borrow_mut(),
            )?;
        }
    }
    if let Some(witness) = range_witness {
        let admission = range_admission
            .as_ref()
            .ok_or(E::Invalid("missing mobility range"))?;
        let accepted_point: Vec<_> = active.iter().flat_map(|&i| result.impulses[i]).collect();
        result.impulse_work_witness = Some(range::impulse_work_witness(
            // Only a checked semidefinite range creates range_witness above.
            admission,
            matrix,
            free,
            mu,
            &accepted_point,
            config,
            &mut **cancel.borrow_mut(),
        )?);
        if let Some(svs) = surface_velocities {
            if active
                .iter()
                .any(|&i| svs[i][0] != 0.0 || svs[i][1] != 0.0)
            {
                // Verify body-relative midpoint work (and therefore surface-drive
                // work = body_work - slip_work) is also gauge-independent.
                let free_body: Vec<_> = active
                    .iter()
                    .flat_map(|&i| contacts[i].relative_velocity)
                    .collect();
                let _ = range::impulse_work_witness(
                    admission,
                    matrix,
                    &free_body,
                    mu,
                    &accepted_point,
                    config,
                    &mut **cancel.borrow_mut(),
                )?;
            }
        }
        result.determinacy = FrictionalContactDeterminacy::UniqueVelocity(witness);
    } else if let Some((bound, weights)) = witness {
        result.contraction_bound = bound;
        result.contraction_weights = weights;
    } else if result.impulse_energy_witness.is_none() {
        // A second, genuinely loaded branch probe can reveal the separating /
        // compressive ambiguity that a zero/frictionless pair of seeds misses.
        let mut seed = vec![0.0; d];
        for k in 0..active.len() {
            let a = 3 * k;
            let tangential_speed = free[a + 1].hypot(free[a + 2]);
            seed[a] = steps[a]
                * (free[a].abs()
                    + targets[active[k]]
                    + tangential_speed
                    + config.velocity_tolerance);
            if tangential_speed > 0.0 {
                seed[a + 1] = -mu[k] * seed[a] * (free[a + 1] / tangential_speed);
                seed[a + 2] = -mu[k] * seed[a] * (free[a + 2] / tangential_speed);
            }
        }
        match solve(seed) {
            Ok((other, _)) => {
                match audit(
                    contacts,
                    surface_velocities,
                    delassus,
                    order,
                    active,
                    targets,
                    &other,
                    config,
                    effective,
                    &mut **cancel.borrow_mut(),
                ) {
                    Ok(second)
                        if active.iter().any(|&i| {
                            (0..3).any(|a| {
                                (result.relative_velocities_after[i][a]
                                    - second.relative_velocities_after[i][a])
                                    .abs()
                                    > 16.0 * config.velocity_tolerance
                            })
                        }) =>
                    {
                        return Err(E::Nonunique {
                            first: result.impulses,
                            second: second.impulses,
                        });
                    }
                    Err(E::Cancelled) => return Err(E::Cancelled),
                    _ => {}
                }
            }
            Err(E::Cancelled) => return Err(E::Cancelled),
            Err(E::EvaluationBudget) => return Err(E::EvaluationBudget),
            Err(_) => {}
        }
        poll(&mut **cancel.borrow_mut())?;
        return Err(E::UnresolvedDeterminacy {
            candidate_impulses: result.impulses,
        });
    }
    result.minimum_normalized_pivot = minimum_pivot;
    result.evaluations = evaluations.get();
    ws_receipt.newton_iterations = report.as_ref().map_or(0, |r| r.iterations);
    result.nonlinear = report;
    poll(&mut **cancel.borrow_mut())?;
    Ok((result, ws_receipt))
}

// The original small-system owner retains its numerical behavior. Large
// systems retain their admitted factor for numerical right preconditioning;
// no second mobility factorization or change to the physical law is needed.
fn admit_spd_mobility(
    matrix: &[f64],
    dimension: usize,
    config: SpdOrthantConfig,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(f64, Option<PreparedSpdMatrix>), SpdOrthantError> {
    if dimension > DEFAULT_RANGE_VARIABLES {
        prepare_spd_matrix(matrix, dimension, config, cancelled)
            .map(|factor| (factor.admission().min_normalized_pivot, Some(factor)))
    } else {
        solve_spd_orthant(matrix, &vec![0.0; dimension], config, cancelled)
            .map(|admission| (admission.min_normalized_pivot, None))
    }
}

/// Bound the natural map in contact normal/tangential block norms. Disk
/// projection is nonexpansive in its argument and 1-Lipschitz in its radius.
/// Hence `delta T <= L delta p`; a positive w with Lw < w proves contraction
/// in max_i |delta p_i|/w_i. This is a sufficient condition, not a failed
/// uniqueness test when no witness is found. It performs no impulse iteration.
fn contraction_witness_in_scratch(
    w: &[f64],
    steps: &[f64],
    mu: &[f64],
    l: &mut Vec<f64>,
    weights: &mut Vec<f64>,
    image: &mut Vec<f64>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Option<(f64, Vec<f64>)>, FrictionalContactError> {
    let n = mu.len();
    let d = 3 * n;
    let blocks = 2 * n;
    if n == 0 {
        return Ok(Some((0.0, vec![])));
    }
    l.clear();
    l.resize(blocks * blocks, 0.0);
    for i in 0..n {
        poll(cancelled)?;
        let a = 3 * i;
        let rn = steps[a];
        let rt = steps[a + 1];
        for j in 0..n {
            let b = 3 * j;
            let diagonal = if i == j { 1.0 } else { 0.0 };
            l[(2 * i) * blocks + 2 * j] = (diagonal - rn * w[a * d + b]).abs();
            l[(2 * i) * blocks + 2 * j + 1] = rn * w[a * d + b + 1].hypot(w[a * d + b + 2]);
            l[(2 * i + 1) * blocks + 2 * j] = rt * w[(a + 1) * d + b].hypot(w[(a + 2) * d + b])
                + if i == j { mu[i] } else { 0.0 };
            // Exact 2x2 spectral norm, evaluated by two stable hypotenuses.
            // The Frobenius bound adds a spurious sqrt(2) for the +/-rho
            // diagonal residual of a directional mobility, and can refuse
            // even uncoupled, uniquely determined tangential responses.
            // The common roundoff inflation below keeps this a sufficient
            // Lipschitz certificate without another eigendecomposition.
            let x = diagonal - rt * w[(a + 1) * d + b + 1];
            let y = -rt * w[(a + 1) * d + b + 2];
            let z = -rt * w[(a + 2) * d + b + 1];
            let t = diagonal - rt * w[(a + 2) * d + b + 2];
            l[(2 * i + 1) * blocks + 2 * j + 1] = (0.5 * x + 0.5 * t).hypot(0.5 * z - 0.5 * y)
                + (0.5 * x - 0.5 * t).hypot(0.5 * z + 0.5 * y);
        }
    }
    weights.clear();
    weights.resize(blocks, 1.0);
    for _ in 0..128 {
        poll(cancelled)?;
        image.clear();
        image.reserve(blocks.saturating_sub(image.capacity()));
        for row in l.chunks_exact(blocks) {
            poll(cancelled)?;
            image.push(fs_solver::dot(row, weights));
        }
        if image.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        let bound = image
            .iter()
            .zip(weights.iter())
            .map(|(a, b)| a / b)
            .fold(0.0, f64::max)
            * (1.0 + 256.0 * f64::EPSILON * (blocks as f64));
        if bound < 1.0 - 1e-8 {
            return Ok(Some((bound, weights.clone())));
        }
        for (dst, &val) in weights.iter_mut().zip(image.iter()) {
            *dst = 1.0 + val;
        }
    }
    Ok(None)
}

fn try_zero_shear_witness(
    admission: &range::RangeAdmission,
    mu: &[f64],
    candidate: &[f64],
    velocity: &[f64],
    config: FrictionalContactConfig,
    effective: EffectiveTolerances,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Option<PsdVelocityWitness>, FrictionalContactError> {
    // At pure interior sticking (every active contact has slip <= velocity_tolerance
    // and projected shear <= impulse_tolerance strictly inside its Coulomb disk),
    // `c_i = [0, 0]` is an exact disk subgradient with zero nullspace coupling
    // (`E <= 0 => W delta_p = 0` even for heterogeneous friction). Checking it avoids
    // dividing ULP-level shear roundoff by its own tiny norm in `direction_witness`.
    // Cone-boundary or tiny-mu sliding contacts are excluded by both the speed bound
    // and `shear <= 0.5 * mu * p_n`.
    let n = mu.len();
    let interior_sticking = (0..n).all(|k| {
        let a = 3 * k;
        let pn = candidate[a];
        let shear = candidate[a + 1].hypot(candidate[a + 2]);
        let speed = velocity[a + 1].hypot(velocity[a + 2]);
        let radius = mu[k] * pn.max(0.0);
        let strictly_interior = radius == 0.0 || shear <= 0.5 * radius;
        pn >= 0.0
            && speed <= config.velocity_tolerance
            && shear <= effective.impulse_tolerance
            && strictly_interior
    });
    if !interior_sticking {
        return Ok(None);
    }
    let zero_directions = vec![[0.0; 2]; n];
    normal_gauge::direction_witness(
        admission,
        mu,
        candidate,
        velocity,
        Some(&zero_directions),
        config,
        cancelled,
    )
}

fn active_slip_velocities(
    active: &[usize],
    velocities_after: &[[f64; 3]],
    surface_velocities: Option<&[[f64; 3]]>,
) -> Result<Vec<f64>, FrictionalContactError> {
    let mut out = Vec::with_capacity(3 * active.len());
    for &i in active {
        let mut v = velocities_after[i];
        if let Some(svs) = surface_velocities {
            let sv = svs[i];
            if sv[0] != 0.0 {
                v[1] = (Dd::from_f64(v[1]) + Dd::from_f64(sv[0])).to_f64();
            }
            if sv[1] != 0.0 {
                v[2] = (Dd::from_f64(v[2]) + Dd::from_f64(sv[1])).to_f64();
            }
            if !v[1].is_finite() || !v[2].is_finite() {
                return Err(FrictionalContactError::NonFinite);
            }
        }
        out.extend_from_slice(&v);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn audit(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    w: &[f64],
    order: &[usize],
    active: &[usize],
    targets: &[f64],
    point: &[f64],
    config: FrictionalContactConfig,
    effective: EffectiveTolerances,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<FrictionalContactResult, FrictionalContactError> {
    use FrictionalContactError as E;
    let n = contacts.len();
    let d = 3 * n;
    let mut impulses = vec![[0.0; 3]; n];
    for (k, &i) in active.iter().enumerate() {
        impulses[i].copy_from_slice(&point[3 * k..3 * k + 3]);
    }
    let mut velocities: Vec<_> = contacts.iter().map(|c| c.relative_velocity).collect();
    let mut slip_velocities = velocities.clone();
    let mut work = Dd::ZERO;
    let mut work_scale = Dd::ZERO;
    let mut body_work = Dd::ZERO;
    let mut source_work = Dd::ZERO;
    let mut normal_work = Dd::ZERO;
    let mut tangential_slip_work = Dd::ZERO;
    for &i in order {
        poll(cancelled)?;
        for a in 0..3 {
            let before = Dd::from_f64(contacts[i].relative_velocity[a]);
            let mut velocity = before;
            for &j in active {
                for b in 0..3 {
                    velocity =
                        add_product(velocity, w[(3 * i + a) * d + 3 * j + b], impulses[j][b]);
                }
            }
            if !velocity.hi.is_finite() || !velocity.lo.is_finite() {
                return Err(E::NonFinite);
            }
            velocities[i][a] = velocity.to_f64();
            let sv_a = if a == 0 {
                0.0
            } else {
                surface_velocities.map_or(0.0, |svs| svs[i][a - 1])
            };
            // Keep the complete contact response through the work pairing;
            // neither an intermediate velocity nor cancelling row work is
            // rounded before the assembled transfer is formed.
            let p_ia = Dd::from_f64(impulses[i][a]);
            let body_midpoint = before * Dd::from_f64(0.5) + velocity * Dd::from_f64(0.5);
            let body_term = p_ia * body_midpoint;
            body_work = body_work + body_term;
            let slip_term = if sv_a == 0.0 {
                slip_velocities[i][a] = velocities[i][a];
                body_term
            } else {
                let sv_dd = Dd::from_f64(sv_a);
                let before_slip = before + sv_dd;
                let after_slip = velocity + sv_dd;
                if !before_slip.hi.is_finite()
                    || !before_slip.lo.is_finite()
                    || !after_slip.hi.is_finite()
                    || !after_slip.lo.is_finite()
                {
                    return Err(E::NonFinite);
                }
                slip_velocities[i][a] = after_slip.to_f64();
                source_work = source_work - p_ia * sv_dd;
                let slip_midpoint =
                    before_slip * Dd::from_f64(0.5) + after_slip * Dd::from_f64(0.5);
                p_ia * slip_midpoint
            };
            work = work + slip_term;
            work_scale = work_scale + slip_term.abs();
            if a == 0 {
                normal_work = normal_work + slip_term;
            } else {
                tangential_slip_work = tangential_slip_work + slip_term;
            }
        }
    }
    let mut r = FrictionalContactResiduals::default();
    if impulses
        .iter()
        .chain(&velocities)
        .chain(&slip_velocities)
        .flatten()
        .any(|v| !v.is_finite())
    {
        return Err(E::NonFinite);
    }
    for &i in active {
        let p = impulses[i];
        let v = slip_velocities[i];
        let g = v[0] - targets[i];
        let radius = contacts[i].friction_coefficient * p[0];
        let speed = v[1].hypot(v[2]);
        if !g.is_finite() || !radius.is_finite() || !speed.is_finite() {
            return Err(E::NonFinite);
        }
        r.normal_impulse_violation = r.normal_impulse_violation.max((-p[0]).max(0.0));
        r.normal_velocity_violation = r.normal_velocity_violation.max((-g).max(0.0));
        r.normal_complementarity = r.normal_complementarity.max((p[0] * g).abs());
        r.cone_violation = r.cone_violation.max((p[1].hypot(p[2]) - radius).max(0.0));
        let duality_gap = (radius * speed + p[1] * v[1] + p[2] * v[2]).abs();
        if !duality_gap.is_finite() {
            return Err(E::NonFinite);
        }
        r.tangential_duality_gap = r.tangential_duality_gap.max(duality_gap);
        if speed > config.velocity_tolerance {
            r.sliding_impulse_residual = r
                .sliding_impulse_residual
                .max((p[1] + radius * (v[1] / speed)).hypot(p[2] + radius * (v[2] / speed)));
        }
    }
    if [
        work,
        work_scale,
        body_work,
        source_work,
        normal_work,
        tangential_slip_work,
    ]
    .iter()
    .any(|acc| !acc.hi.is_finite() || !acc.lo.is_finite())
    {
        return Err(E::NonFinite);
    }
    let work = work.to_f64();
    let work_scale = work_scale.to_f64();
    let body_relative_work_j = body_work.to_f64();
    let surface_drive_work_j = source_work.to_f64();
    let normal_relative_work_j = normal_work.to_f64();
    let tangential_slip_work_j = tangential_slip_work.to_f64();
    if impulses
        .iter()
        .chain(&velocities)
        .flatten()
        .any(|v| !v.is_finite())
        || ![
            work,
            work_scale,
            body_relative_work_j,
            surface_drive_work_j,
            normal_relative_work_j,
            tangential_slip_work_j,
            r.normal_impulse_violation,
            r.normal_velocity_violation,
            r.normal_complementarity,
            r.cone_violation,
            r.sliding_impulse_residual,
            r.tangential_duality_gap,
        ]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(E::NonFinite);
    }
    if r.normal_impulse_violation > effective.impulse_tolerance
        || r.normal_velocity_violation > config.velocity_tolerance
        || r.normal_complementarity > effective.complementarity_tolerance
        || r.cone_violation > effective.impulse_tolerance
        || r.sliding_impulse_residual > effective.impulse_tolerance
        || r.tangential_duality_gap > effective.complementarity_tolerance
    {
        return Err(E::ResidualNotSatisfied(r));
    }
    let allowed = effective.energy_tolerance + 64.0 * f64::EPSILON * work_scale;
    if work > allowed {
        return Err(E::EnergyIncrease { work, allowed });
    }
    poll(cancelled)?;
    Ok(FrictionalContactResult {
        determinacy: FrictionalContactDeterminacy::UniqueImpulses,
        impulses,
        relative_velocities_after: velocities,
        normal_targets: targets.to_vec(),
        active_indices: active.to_vec(),
        relative_work: work,
        body_relative_work_j,
        surface_drive_work_j,
        normal_relative_work_j,
        tangential_slip_work_j,
        dissipated_energy: (-work).max(0.0),
        passivity_residual: work.max(0.0),
        residuals: r,
        contraction_bound: 1.0,
        contraction_weights: vec![],
        impulse_energy_witness: None,
        impulse_work_witness: None,
        minimum_normalized_pivot: 0.0,
        inertia_scale: effective.inertia_scale,
        evaluations: 0,
        nonlinear: None,
    })
}

fn validate_config(c: FrictionalContactConfig) -> Result<(), FrictionalContactError> {
    if !(1..=MAX_FRICTIONAL_CONTACTS).contains(&c.maximum_contacts)
        || c.maximum_range_variables > MAX_RANGE_VARIABLES
        || !(1..=1_000_000).contains(&c.maximum_evaluations)
        || !(1..=256).contains(&c.maximum_newton_iterations)
        || [
            c.velocity_tolerance,
            c.impulse_tolerance,
            c.complementarity_tolerance,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
        || !c.energy_tolerance.is_finite()
        || c.energy_tolerance < 0.0
        || c.newton.linear_restart > 64
        || c.newton.max_linear_cycles > 128
    {
        return Err(FrictionalContactError::Invalid("configuration"));
    }
    c.newton.validate().map_err(FrictionalContactError::Newton)?;
    let effective = c.effective_tolerances()?;
    effective
        .newton
        .validate()
        .map_err(FrictionalContactError::Newton)
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), FrictionalContactError> {
    if cancelled() {
        Err(FrictionalContactError::Cancelled)
    } else {
        Ok(())
    }
}

/// Converged per-contact-point reaction record extracted directly from a solved
/// impulse vector (`lambda_n * n + lambda_t * t`, never inferred from `m * dv`),
/// with TOI lever arms and normal-weighted patch friction attribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactReactionRecord {
    /// Canonical contact identifier (used for deterministic sorting).
    pub contact_id: u64,
    /// Receiving dynamic body index.
    pub body_a: usize,
    /// Counterpart dynamic body index (`None` for a static environment surface).
    pub body_b: Option<usize>,
    /// Sub-shape / compound-leaf identifier on `body_a`.
    pub sub_shape_a: u32,
    /// Sub-shape / compound-leaf identifier on `body_b` (or environment feature).
    pub sub_shape_b: u32,
    /// Lever arm on `body_a` in `body_a`'s local frame (evaluated at TOI for CCD).
    pub r_a_local: [f64; 3],
    /// Lever arm on `body_b` in `body_b`'s local frame (evaluated at TOI for CCD).
    pub r_b_local: [f64; 3],
    /// World-space contact witness position \[m\].
    pub point_world: [f64; 3],
    /// Outward unit contact normal from `body_b` toward `body_a`.
    pub normal_world: [f64; 3],
    /// Converged normal impulse magnitude `lambda_{n,i} >= 0` \[N·s\].
    pub normal_impulse_ns: f64,
    /// Converged tangential friction impulse vector in world coordinates \[N·s\].
    pub friction_impulse_ns: [f64; 3],
    /// Converged contact-normal torsional / spin impulse \[N·m·s\].
    pub spin_impulse_nms: f64,
    /// Effective Coulomb friction coefficient `mu >= 0`.
    pub mu: f64,
    /// Normal-weighted total support impulse at this patch point \[N·s\]:
    /// `n * lambda_{n,i} + (lambda_{n,i} / sum_k lambda_{n,k}) * total_patch_friction`
    /// (zero when `sum_k lambda_{n,k} == 0`).
    pub normal_weighted_support_impulse_ns: [f64; 3],
    /// Normal approach speed at time-of-impact (`<= 0` when closing) \[m/s\].
    pub toi_approach_speed_mps: f64,
}

/// Caller-supplied geometric & solved-impulse inputs for one contact point in a
/// flat contact patch passed to [`build_patch_reaction_records`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchReactionPointInput {
    /// Canonical contact identifier for deterministic ordering.
    pub contact_id: u64,
    /// Receiving dynamic body index.
    pub body_a: usize,
    /// Counterpart dynamic body index (`None` for static environment).
    pub body_b: Option<usize>,
    /// Sub-shape / leaf tag on `body_a`.
    pub sub_shape_a: u32,
    /// Sub-shape / leaf tag on `body_b`.
    pub sub_shape_b: u32,
    /// Local-frame lever arm on `body_a` \[m\].
    pub r_a_local: [f64; 3],
    /// Local-frame lever arm on `body_b` \[m\].
    pub r_b_local: [f64; 3],
    /// World-space contact point \[m\].
    pub point_world: [f64; 3],
    /// Converged normal impulse magnitude `lambda_{n,i} >= 0` \[N·s\].
    pub normal_impulse_ns: f64,
    /// Converged spin impulse \[N·m·s\].
    pub spin_impulse_nms: f64,
    /// Normal approach speed at TOI \[m/s\].
    pub toi_approach_speed_mps: f64,
}

/// Compute the world-space lever arm at the exact time-of-impact fraction
/// `toi_fraction in [0, 1]`:
/// `r_toi = hit_point_world - (com0_world + toi_fraction * linear_displacement_m)`.
///
/// Using the TOI COM instead of the post-step COM avoids injecting penetration
/// slop or position-correction drift into fracture/wear impact torques.
pub fn toi_lever_arm_world(
    hit_point_world: [f64; 3],
    com0_world: [f64; 3],
    linear_displacement_m: [f64; 3],
    toi_fraction: f64,
) -> Result<[f64; 3], FrictionalContactError> {
    if !toi_fraction.is_finite()
        || !(0.0..=1.0).contains(&toi_fraction)
        || hit_point_world.iter().any(|v| !v.is_finite())
        || com0_world.iter().any(|v| !v.is_finite())
        || linear_displacement_m.iter().any(|v| !v.is_finite())
    {
        return Err(FrictionalContactError::Invalid(
            "TOI lever arm requires finite vectors and toi_fraction in [0, 1]",
        ));
    }
    let com_toi = [
        com0_world[0] + toi_fraction * linear_displacement_m[0],
        com0_world[1] + toi_fraction * linear_displacement_m[1],
        com0_world[2] + toi_fraction * linear_displacement_m[2],
    ];
    let arm = [
        hit_point_world[0] - com_toi[0],
        hit_point_world[1] - com_toi[1],
        hit_point_world[2] - com_toi[2],
    ];
    if arm.iter().any(|v| !v.is_finite()) {
        return Err(FrictionalContactError::NonFinite);
    }
    Ok(arm)
}

/// Attribute a converged patch friction impulse across manifold points in exact
/// proportion to each point's normal impulse `w_i = lambda_{n,i} / sum_k lambda_{n,k}`:
///
/// - `out_friction_ns[i] = w_i * total_patch_friction_ns`
/// - `out_support_impulses_ns[i] = normal_world * lambda_{n,i} + out_friction_ns[i]`
///
/// Unloaded points (`lambda_{n,i} == 0`) always receive exact zero tangential
/// impulse, guaranteeing `||f_{t,i}|| <= mu * lambda_{n,i}` whenever the patch
/// resultant lies inside the Coulomb cone `||F_t|| <= mu * sum_k lambda_{n,k}`.
/// When `sum_k lambda_{n,k} == 0`, every point receives exact `[0.0; 3]`.
/// Writes directly into caller-owned slices with zero heap allocation.
pub fn distribute_patch_friction_normal_weighted(
    normal_impulses_ns: &[f64],
    normal_world: [f64; 3],
    total_patch_friction_ns: [f64; 3],
    friction_mu: f64,
    out_friction_ns: &mut [[f64; 3]],
    out_support_impulses_ns: &mut [[f64; 3]],
) -> Result<usize, FrictionalContactError> {
    let n = normal_impulses_ns.len();
    if out_friction_ns.len() < n || out_support_impulses_ns.len() < n {
        return Err(FrictionalContactError::Invalid(
            "patch friction output slice is shorter than normal_impulses_ns",
        ));
    }
    if !friction_mu.is_finite()
        || friction_mu < 0.0
        || normal_world.iter().any(|v| !v.is_finite())
        || total_patch_friction_ns.iter().any(|v| !v.is_finite())
    {
        return Err(FrictionalContactError::Invalid(
            "patch friction distribution requires finite normal, friction vector, and mu >= 0",
        ));
    }
    let n_norm_sq = normal_world[0] * normal_world[0]
        + normal_world[1] * normal_world[1]
        + normal_world[2] * normal_world[2];
    if !n_norm_sq.is_finite() || (n_norm_sq.sqrt() - 1.0).abs() > 1.0e-6 {
        return Err(FrictionalContactError::Invalid(
            "patch friction distribution requires a unit normal_world",
        ));
    }

    let mut total_normal = Dd::ZERO;
    for &ln in normal_impulses_ns {
        if !ln.is_finite() || ln < 0.0 {
            return Err(FrictionalContactError::Invalid(
                "normal impulses must be finite and nonnegative",
            ));
        }
        total_normal = total_normal + Dd::from_f64(ln);
        if !total_normal.hi.is_finite() || !total_normal.lo.is_finite() {
            return Err(FrictionalContactError::NonFinite);
        }
    }
    let sum_n = total_normal.to_f64();

    if sum_n == 0.0 {
        for i in 0..n {
            out_friction_ns[i] = [0.0; 3];
            out_support_impulses_ns[i] = [0.0; 3];
        }
        return Ok(n);
    }

    for i in 0..n {
        let ln = normal_impulses_ns[i];
        let ft = if ln == 0.0 {
            [0.0; 3]
        } else {
            let w = ln / sum_n;
            [
                w * total_patch_friction_ns[0],
                w * total_patch_friction_ns[1],
                w * total_patch_friction_ns[2],
            ]
        };
        let support = [
            normal_world[0] * ln + ft[0],
            normal_world[1] * ln + ft[1],
            normal_world[2] * ln + ft[2],
        ];
        if ft.iter().any(|v| !v.is_finite()) || support.iter().any(|v| !v.is_finite()) {
            return Err(FrictionalContactError::NonFinite);
        }
        out_friction_ns[i] = ft;
        out_support_impulses_ns[i] = support;
    }
    Ok(n)
}

/// Build canonically ordered [`ContactReactionRecord`] entries for a contact
/// patch directly from converged solver impulses, guaranteeing bitwise-identical
/// outputs regardless of input point permutation.
///
/// Writes into caller-owned `out` (`out.len() >= points.len()`) with zero heap
/// allocations on the hot path.
pub fn build_patch_reaction_records(
    points: &[PatchReactionPointInput],
    normal_world: [f64; 3],
    total_patch_friction_ns: [f64; 3],
    friction_mu: f64,
    out: &mut [ContactReactionRecord],
) -> Result<usize, FrictionalContactError> {
    let n = points.len();
    if out.len() < n {
        return Err(FrictionalContactError::Invalid(
            "reaction record output slice is shorter than points",
        ));
    }
    if !friction_mu.is_finite()
        || friction_mu < 0.0
        || normal_world.iter().any(|v| !v.is_finite())
        || total_patch_friction_ns.iter().any(|v| !v.is_finite())
    {
        return Err(FrictionalContactError::Invalid(
            "build_patch_reaction_records requires finite inputs and mu >= 0",
        ));
    }
    let n_norm_sq = normal_world[0] * normal_world[0]
        + normal_world[1] * normal_world[1]
        + normal_world[2] * normal_world[2];
    if !n_norm_sq.is_finite() || (n_norm_sq.sqrt() - 1.0).abs() > 1.0e-6 {
        return Err(FrictionalContactError::Invalid(
            "build_patch_reaction_records requires a unit normal_world",
        ));
    }

    // Populate in caller slice and sort canonically BEFORE compensated normal
    // summation so floating-point summation order is bitwise permutation-invariant.
    for (dst, p) in out[..n].iter_mut().zip(points.iter()) {
        if !p.normal_impulse_ns.is_finite()
            || p.normal_impulse_ns < 0.0
            || !p.spin_impulse_nms.is_finite()
            || !p.toi_approach_speed_mps.is_finite()
            || p.r_a_local.iter().any(|v| !v.is_finite())
            || p.r_b_local.iter().any(|v| !v.is_finite())
            || p.point_world.iter().any(|v| !v.is_finite())
        {
            return Err(FrictionalContactError::Invalid(
                "patch reaction point contains invalid or non-finite field",
            ));
        }
        *dst = ContactReactionRecord {
            contact_id: p.contact_id,
            body_a: p.body_a,
            body_b: p.body_b,
            sub_shape_a: p.sub_shape_a,
            sub_shape_b: p.sub_shape_b,
            r_a_local: p.r_a_local,
            r_b_local: p.r_b_local,
            point_world: p.point_world,
            normal_world,
            normal_impulse_ns: p.normal_impulse_ns,
            friction_impulse_ns: [0.0; 3],
            spin_impulse_nms: p.spin_impulse_nms,
            mu: friction_mu,
            normal_weighted_support_impulse_ns: [0.0; 3],
            toi_approach_speed_mps: p.toi_approach_speed_mps,
        };
    }

    out[..n].sort_unstable_by_key(|r| {
        (
            r.contact_id,
            r.body_a,
            r.body_b,
            r.sub_shape_a,
            r.sub_shape_b,
            r.point_world[0].to_bits(),
            r.point_world[1].to_bits(),
            r.point_world[2].to_bits(),
        )
    });

    let mut total_normal = Dd::ZERO;
    for r in &out[..n] {
        total_normal = total_normal + Dd::from_f64(r.normal_impulse_ns);
        if !total_normal.hi.is_finite() || !total_normal.lo.is_finite() {
            return Err(FrictionalContactError::NonFinite);
        }
    }
    let sum_n = total_normal.to_f64();
    if sum_n > 0.0 {
        for r in &mut out[..n] {
            let ln = r.normal_impulse_ns;
            let ft = if ln == 0.0 {
                [0.0; 3]
            } else {
                let w = ln / sum_n;
                [
                    w * total_patch_friction_ns[0],
                    w * total_patch_friction_ns[1],
                    w * total_patch_friction_ns[2],
                ]
            };
            let support = [
                normal_world[0] * ln + ft[0],
                normal_world[1] * ln + ft[1],
                normal_world[2] * ln + ft[2],
            ];
            if ft.iter().any(|v| !v.is_finite()) || support.iter().any(|v| !v.is_finite()) {
                return Err(FrictionalContactError::NonFinite);
            }
            r.friction_impulse_ns = ft;
            r.normal_weighted_support_impulse_ns = support;
        }
    }
    Ok(n)
}
