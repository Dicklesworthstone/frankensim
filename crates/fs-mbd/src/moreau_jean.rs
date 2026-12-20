//! Persistent Moreau--Jean non-associated Signorini--Coulomb contact time
//! stepper for rigid multi-body systems and prescribed-base articulated trees.
//!
//! Unlike fixed-witness sustained stepping (which refuses whenever contact
//! witnesses separate or roll tangentially), this stepper pairs:
//! - Moreau--Jean `theta`-midpoint event-capturing time integration
//!   (`theta = 0.5` default: free drift `theta * dt` -> dynamic witness query ->
//!   smooth force kick `dt` -> exact simultaneous non-associated
//!   Signorini--Coulomb solve -> free drift `(1 - theta) * dt`),
//! - [`ContactManifoldCache`] deterministic witness tracking, rolling proximity
//!   handoff, minimal-rotation parallel transport `R(n_old -> n_new)` preserving
//!   caller-provided tangent frame `t1` (for `±45°` mecanum / `90°` omni rollers
//!   with exact `mu = [mu_drive, 0.0]` elliptic friction), and clean separation
//!   eviction with zero sticky ghost impulse,
//! - explicit caller-owned, retry-pure [`WarmstartState`] with MuJoCo-style
//!   cost-guarded merit selection and zero-iteration optimality early exit,
//! - explicit [`PenetrationStabilization`] (default [`PenetrationStabilization::SplitImpulse`],
//!   strictly separated from velocity-level Newton restitution so energy is
//!   never silently injected into bouncing impacts),
//! - full per-step first-law energy, linear/angular momentum, and KKT
//!   complementarity receipts, explicitly flagging Newton restitution pairwise
//!   energy-injection anomalies, and
//! - cooperative cancellation via [`fs_exec::Cx`] or predicate callback.

#![forbid(unsafe_code)]

use crate::articulated::workspace::{
    ArticulatedWorkspace, forward_dynamics_into, forward_kinematics_into,
};
use crate::articulated::{ArticulatedError, ArticulatedModel, BaseState, integrate_pos_into};
use crate::{
    DynamicsError, Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, Vec3, Wrench,
};
use core::fmt;
use fs_contact::frictional_multicontact::elliptic::{
    EllipticFriction, EllipticFrictionalContact, EllipticFrictionalContactError,
};
use fs_contact::frictional_multicontact::warmstart::{
    WarmstartDisposition, WarmstartOptions, WarmstartReceipt, WarmstartState,
    solve_elliptic_frictional_contacts_warmstarted, solve_frictional_contact_islands_warmstarted,
    solve_frictional_contacts_warmstarted_in_workspace,
};
use fs_contact::frictional_multicontact::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactError, FrictionalContactResiduals,
    FrictionalContactWorkspace, IslandInertia, NormalVelocityLaw, connected_contact_islands,
    mobility_inertia_scale_with_floor,
};
use fs_contact::manifold_cache::{
    ContactFrame, ContactManifoldCache, FrictionBound, ManifoldCacheError, ManifoldKey,
    WitnessQuery,
};
use fs_contact::thin_sheet_recovery::{
    MovingThinPanel, StaticObstacle, StaticThinSheet, ThinSheetBodyLeaf, ThinSheetBodyMotion,
    ThinSheetRecoveryConfig, ThinSheetRecoveryError, ThinSheetRecoveryReceipt,
    ThinSheetRecoveryWorkspace, recover_thin_sheet_crossings,
};
use fs_exec::Cx;
use fs_ga::{GaError, Vec3 as GaVec3, Wrench as GaWrench};
use fs_math::dd::Dd;
use fs_math::det;

/// Maximum deterministic Gauss--Seidel sweeps for normal-only split-impulse
/// position stabilization (handles rank-deficient redundant manifolds cleanly).
const SPLIT_IMPULSE_PGS_SWEEPS: usize = 32;

/// Small-penetration stabilization policy, strictly separated from velocity
/// restitution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PenetrationStabilization {
    /// Admit only small negative gaps down to `-max_penetration_m` with zero
    /// artificial bias velocity or pose projection.
    None {
        /// Maximum admitted negative signed gap magnitude [m] (`>= 0`).
        max_penetration_m: f64,
    },
    /// Separate pseudo-velocity unilateral normal projection applied strictly
    /// to body poses after velocity stepping; physical momenta and restitution
    /// velocities remain 100% untouched (zero energy injected into bounces).
    SplitImpulse {
        /// Error-reduction fraction per step in `[0.0, 1.0]` (default `0.2`).
        erp: f64,
        /// Deadband penetration allowance [m] below which zero correction runs (default `1e-4`).
        slop_m: f64,
        /// Upper clamp on pseudo-velocity separation speed [m/s] (default `2.0`).
        max_correction_mps: f64,
        /// Maximum admitted negative signed gap magnitude [m] before refusal (default `0.05`).
        max_penetration_m: f64,
    },
    /// Explicit velocity-level Baumgarte bias clamped so the bias never exceeds
    /// the declared inelastic velocity margin `-(1 - e) * min(v_n, 0)` unless
    /// `allow_energy_injection` is `true` (transparently flagged in receipts).
    Baumgarte {
        /// Error-reduction fraction per step in `[0.0, 1.0]`.
        erp: f64,
        /// Deadband penetration allowance [m].
        slop_m: f64,
        /// Upper clamp on bias normal speed [m/s].
        max_bias_mps: f64,
        /// Maximum admitted negative signed gap magnitude [m] before refusal.
        max_penetration_m: f64,
    },
}

impl Default for PenetrationStabilization {
    fn default() -> Self {
        Self::SplitImpulse {
            erp: 0.2,
            slop_m: 1.0e-4,
            max_correction_mps: 2.0,
            max_penetration_m: 0.05,
        }
    }
}

impl PenetrationStabilization {
    /// Maximum admitted penetration magnitude [m].
    #[must_use]
    pub const fn max_penetration_m(self) -> f64 {
        match self {
            Self::None { max_penetration_m }
            | Self::SplitImpulse {
                max_penetration_m, ..
            }
            | Self::Baumgarte {
                max_penetration_m, ..
            } => max_penetration_m,
        }
    }

    fn validate(self) -> Result<(), &'static str> {
        match self {
            Self::None { max_penetration_m } => {
                if !max_penetration_m.is_finite() || max_penetration_m < 0.0 {
                    return Err("max_penetration_m must be finite and >= 0");
                }
            }
            Self::SplitImpulse {
                erp,
                slop_m,
                max_correction_mps,
                max_penetration_m,
            } => {
                if !erp.is_finite()
                    || !(0.0..=1.0).contains(&erp)
                    || !slop_m.is_finite()
                    || slop_m < 0.0
                    || !max_correction_mps.is_finite()
                    || max_correction_mps < 0.0
                    || !max_penetration_m.is_finite()
                    || max_penetration_m < 0.0
                {
                    return Err("invalid SplitImpulse stabilization parameters");
                }
            }
            Self::Baumgarte {
                erp,
                slop_m,
                max_bias_mps,
                max_penetration_m,
            } => {
                if !erp.is_finite()
                    || !(0.0..=1.0).contains(&erp)
                    || !slop_m.is_finite()
                    || slop_m < 0.0
                    || !max_bias_mps.is_finite()
                    || max_bias_mps < 0.0
                    || !max_penetration_m.is_finite()
                    || max_penetration_m < 0.0
                {
                    return Err("invalid Baumgarte stabilization parameters");
                }
            }
        }
        Ok(())
    }
}

/// Configuration for [`step_rigid_moreau_jean`] and [`step_articulated_moreau_jean`].
#[derive(Clone, Copy, Debug)]
pub struct MoreauJeanConfig {
    /// Moreau--Jean pose-query parameter `theta` in `[0.0, 1.0]` (`0.5` = midpoint).
    pub theta: f64,
    /// Underlying exact non-associated Signorini--Coulomb contact solver config.
    pub contact: FrictionalContactConfig,
    /// Cost-guarded warmstart and zero-iteration early-exit flags.
    pub warmstart: WarmstartOptions,
    /// Small-penetration stabilization policy (strictly separate from restitution).
    pub stabilization: PenetrationStabilization,
    /// Decompose disconnected contact graphs into independent islands with
    /// per-island dynamic `inertia_scale` (`FromDofDiagonal`) when solving
    /// isotropic circular Coulomb contacts.
    pub use_island_decomposition: bool,
    /// Attach total-system `inertia_scale` using `contact.inertia_trace_floor`
    /// when `contact.inertia_scale` is `None`.
    pub auto_inertia_scale: bool,
    /// When `true` (default), if a genuinely loaded redundant non-coplanar or
    /// slightly-tilted PSD manifold yields `UnresolvedDeterminacy { candidate_impulses }`
    /// after separation-pruning unloaded contacts, independently re-audit every
    /// Signorini--Coulomb KKT inequality and exact double-double midpoint energy
    /// passivity on `candidate_impulses`, accepting it with explicit provenance
    /// [`MoreauJeanDeterminacy::AuditedCandidateRepresentative`]. Set `false`
    /// to refuse whenever no global uniqueness certificate is available.
    pub admit_audited_candidate_on_redundant_psd: bool,
    /// Threshold [J] above which positive body-relative contact work on a step
    /// with `restitution > 0` flags `newton_restitution_energy_anomaly = true`.
    pub restitution_anomaly_tolerance_j: f64,
}

impl Default for MoreauJeanConfig {
    fn default() -> Self {
        Self {
            theta: 0.5,
            contact: FrictionalContactConfig::default(),
            warmstart: WarmstartOptions::default(),
            stabilization: PenetrationStabilization::default(),
            use_island_decomposition: true,
            auto_inertia_scale: true,
            admit_audited_candidate_on_redundant_psd: true,
            restitution_anomaly_tolerance_j: 1.0e-10,
        }
    }
}

impl MoreauJeanConfig {
    /// Construct a configuration sized for up to `maximum_contacts` per island.
    #[must_use]
    pub fn for_contact_budget(maximum_contacts: usize) -> Self {
        Self {
            contact: FrictionalContactConfig::for_contact_budget(maximum_contacts),
            ..Self::default()
        }
    }

    fn validate(self) -> Result<(), &'static str> {
        if !self.theta.is_finite() || !(0.0..=1.0).contains(&self.theta) {
            return Err("MoreauJeanConfig::theta must lie in [0.0, 1.0]");
        }
        if !self.restitution_anomaly_tolerance_j.is_finite()
            || self.restitution_anomaly_tolerance_j < 0.0
        {
            return Err("restitution_anomaly_tolerance_j must be finite and >= 0");
        }
        self.stabilization.validate()
    }
}

/// Opposite side of a rigid-body persistent contact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RigidCounterpart {
    /// Another dynamic rigid body in the same `bodies` slice.
    Body {
        /// Index into `bodies` / `properties` (must differ from `body_a`).
        body_b: usize,
        /// Contact witness point in body `body_b`'s local frame, in metres.
        arm_body_b: Vec3,
    },
    /// Prescribed static or translating environment surface (floor, curb, ramp,
    /// conveyor belt, roller, turntable).
    StaticEnvironment {
        /// Contact witness point in world coordinates, in metres.
        point_world: Vec3,
        /// Linear velocity of the surface at `point_world`, in m/s.
        velocity_world: Vec3,
        /// Contact-frame tangential/spin surface velocity `[v_t1, v_t2, omega_spin]`
        /// (`[m/s, m/s, rad/s]`, `geom_b - geom_a`) for conveyors and powered rollers.
        surface_velocity_tangent: [f64; 3],
    },
}

/// One candidate persistent contact witness for a rigid multi-body step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersistentRigidContact {
    /// Distinct contact identifier for canonical assembly and [`WarmstartState`].
    pub id: u64,
    /// Persistent `(geom_a, geom_b, feature_tag)` manifold identity.
    pub key: ManifoldKey,
    /// Receiving dynamic body index (`+p_n * normal_world` applied to `body_a`).
    pub body_a: usize,
    /// Witness point on `body_a` in `body_a`'s body-local frame, in metres.
    pub arm_body_a: Vec3,
    /// Opposite dynamic body or static/moving environment surface.
    pub counterpart: RigidCounterpart,
    /// Outward contact normal from `counterpart` toward `body_a` (normalized).
    pub normal_world: Vec3,
    /// Primary tangent hint in world coordinates; strictly preserved after
    /// Gram--Schmidt projection orthogonal to `normal_world` (e.g. `±45°`
    /// mecanum or `90°` omni roller axis).
    pub tangent1_world: Vec3,
    /// Signed normal separation gap in metres (small negative values down to
    /// `-max_penetration_m` are admitted per [`PenetrationStabilization`]).
    pub signed_gap_m: f64,
    /// Nonnegative activation tolerance [m]; contacts with `signed_gap_m <= tol` activate.
    pub activation_tolerance_m: f64,
    /// Circular or principal-axis elliptic Coulomb friction bound (supports `[mu_drive, 0.0]`).
    pub friction: FrictionBound,
    /// Newton kinematic restitution coefficient in `[0.0, 1.0]` (strictly separate
    /// from penetration stabilization).
    pub restitution: f64,
}

/// Honest determinacy provenance for the velocity-level contact solve of one
/// Moreau--Jean step. Never claims global uniqueness when only an audited
/// passive KKT representative was accepted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoreauJeanDeterminacy {
    /// Zero active contacts during this step.
    #[default]
    NoActiveContacts,
    /// Directly certified by `fs-contact` (`UniqueImpulses` or `UniqueVelocity`,
    /// or admitted `ZeroIterOptimal` from a prior certified step).
    Certified,
    /// Certified after pruning strictly unloaded separating contacts
    /// (`p_n == 0` and `v_n_after > velocity_tolerance`) and re-verifying all
    /// pruned contacts remain non-penetrating.
    CertifiedAfterSeparationPrune,
    /// Redundant non-coplanar / slightly-tilted PSD manifold lacked a global
    /// uniqueness certificate, so an independently re-audited KKT-feasible,
    /// double-double-passive candidate impulse representative was accepted
    /// under `MoreauJeanConfig::admit_audited_candidate_on_redundant_psd`.
    AuditedCandidateRepresentative,
}

impl MoreauJeanDeterminacy {
    #[must_use]
    const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::AuditedCandidateRepresentative, _)
            | (_, Self::AuditedCandidateRepresentative) => Self::AuditedCandidateRepresentative,
            (Self::CertifiedAfterSeparationPrune, _) | (_, Self::CertifiedAfterSeparationPrune) => {
                Self::CertifiedAfterSeparationPrune
            }
            (Self::Certified, _) | (_, Self::Certified) => Self::Certified,
            (Self::NoActiveContacts, Self::NoActiveContacts) => Self::NoActiveContacts,
        }
    }
}

/// Manifold witness persistence counters for one step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ManifoldStepSummary {
    /// Candidate contacts supplied by the geometry oracle.
    pub candidate_contacts: usize,
    /// Active contacts admitted into the simultaneous solve (`gap <= activation_tol`).
    pub active_contacts: usize,
    /// Active contacts matched by exact `(geom_a, geom_b, feature_tag)`.
    pub exact_match_count: usize,
    /// Active contacts whose witness shifted locally, rotated normal, or migrated across `feature_tag`.
    pub migrated_witness_count: usize,
    /// Transported tangential warmstart impulses clamped to circular/elliptic cone.
    pub clamped_tangent_count: usize,
    /// Fresh active contacts with no prior cached witness.
    pub new_witness_count: usize,
    /// Prior cached witnesses evicted on separation, loss, or solved `p_n <= 0`.
    pub evicted_count: usize,
    /// Active witnesses retained in `next_manifold_cache`.
    pub retained_count: usize,
}

/// Full per-step energy, momentum, complementarity, stabilization, and warmstart
/// receipt returned by [`step_rigid_moreau_jean`].
#[derive(Clone, Debug, PartialEq)]
pub struct MoreauJeanReceipt {
    /// Step duration `dt_s`, in seconds.
    pub dt_s: f64,
    /// Kinetic energy before the step, in joules.
    pub kinetic_energy_before_j: f64,
    /// Kinetic energy after the step (excluding pose-only split-impulse shift), in joules.
    pub kinetic_energy_after_j: f64,
    /// Gravitational potential energy before the step, in joules.
    pub potential_energy_before_j: f64,
    /// Gravitational potential energy after the step (including any split-impulse shift), in joules.
    pub potential_energy_after_j: f64,
    /// External applied wrench work + contact surface-drive work + moving-plane work, in joules.
    pub source_j: f64,
    /// Kick-phase gravity work `sum m g · (v_0 + v_free)/2 * dt_s`, in joules.
    pub gravity_kick_work_j: f64,
    /// Stored kinetic energy change `KE_after - KE_before`, in joules.
    pub stored_j: f64,
    /// Nonnegative irreversible contact dissipation, in joules.
    pub dissipated_j: f64,
    /// Residual signed numerical energy defect `source_j + gravity_kick_work_j - stored_j - dissipated_j`, in joules.
    pub numerical_loss_j: f64,
    /// Exact first-law closure check `source_j + gravity_kick_work_j - stored_j - dissipated_j - numerical_loss_j`, in joules.
    pub energy_residual_j: f64,
    /// Total world linear momentum before the step, in N s.
    pub linear_momentum_before_ns: Vec3,
    /// Total world linear momentum after the step, in N s.
    pub linear_momentum_after_ns: Vec3,
    /// Euclidean linear momentum impulse-balance residual, in N s.
    pub linear_momentum_residual_ns: f64,
    /// Total world angular momentum about the world origin before the step, in N m s.
    pub angular_momentum_before_nms: Vec3,
    /// Total world angular momentum about the world origin after the step, in N m s.
    pub angular_momentum_after_nms: Vec3,
    /// Euclidean angular momentum impulse-balance residual about the midpoint origin, in N m s.
    pub angular_momentum_residual_nms: f64,
    /// Raw Signorini--Coulomb KKT residuals in SI units.
    pub residuals: FrictionalContactResiduals,
    /// Inertia-scale-normalized KKT residuals (`scale * impulse/gap`, raw velocities).
    pub normalized_residuals: FrictionalContactResiduals,
    /// Applied contact impulses `[p_n, p_t1, p_t2]` in each candidate contact's frame (caller order).
    pub impulses_local: Vec<[f64; 3]>,
    /// Solved post-contact relative velocities `[v_n, v_t1, v_t2]` (caller order).
    pub relative_velocities_after: Vec<[f64; 3]>,
    /// Maximum penetration depth `max(0, -signed_gap_m)` observed at query pose, in metres.
    pub max_penetration_m: f64,
    /// Maximum rigid-body COM translation applied by pose-only `SplitImpulse` stabilization, in metres.
    pub split_impulse_position_shift_max_m: f64,
    /// Potential energy shift `-sum m g · Δx_split` caused by pose-only `SplitImpulse` correction, in joules.
    pub stabilization_potential_energy_shift_j: f64,
    /// `true` iff explicit velocity-level Baumgarte bias was nonzero on at least one active contact.
    pub baumgarte_bias_active: bool,
    /// `true` iff a step with `restitution > 0` produced positive net body-relative contact work
    /// (Stronge / Newton pairwise simultaneous-impact energy-injection anomaly).
    pub newton_restitution_energy_anomaly: bool,
    /// Excess body-relative contact work [J] attributed to Newton restitution anomaly (`0.0` when passive).
    pub newton_restitution_excess_j: f64,
    /// Number of connected contact islands solved (`0` when no active contacts, `1` when monolithic/elliptic).
    pub island_count: usize,
    /// Honest determinacy provenance of the contact impulse solve.
    pub determinacy: MoreauJeanDeterminacy,
    /// Manifold witness migration and eviction counters.
    pub manifold: ManifoldStepSummary,
    /// Aggregated warmstart cost-guard receipt (worst disposition / summed Newton iterations).
    pub warmstart: WarmstartReceipt,
}

/// Complete retry-pure output of [`step_rigid_moreau_jean`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigidMoreauJeanOutput {
    /// Updated rigid body states at `t + dt_s`.
    pub bodies_after: Vec<RigidBodyState>,
    /// Next persistent contact manifold cache (input cache untouched).
    pub next_manifold_cache: ContactManifoldCache,
    /// Next explicit warmstart state (input warmstart untouched).
    pub next_warmstart: WarmstartState,
    /// Full physics, energy, momentum, manifold, and warmstart audit receipt.
    pub receipt: MoreauJeanReceipt,
}

/// Typed refusal returned by Moreau--Jean persistent steppers (atomic: caller
/// inputs are never mutated).
#[derive(Debug)]
pub enum MoreauJeanError<E = core::convert::Infallible> {
    /// Invalid step parameter, dimension mismatch, or duplicate contact ID.
    Invalid(&'static str),
    /// Native rigid-body dynamics refusal.
    Dynamics(DynamicsError),
    /// Native articulated dynamics refusal.
    Articulated(ArticulatedError),
    /// Geometry algebra refusal (`fs-ga`).
    Geometry(GaError),
    /// Manifold frame or cache error.
    Manifold(ManifoldCacheError),
    /// Caller-supplied dynamic contact detector refused.
    Detector(E),
    /// Negative signed gap exceeded `PenetrationStabilization::max_penetration_m()`.
    ExcessivePenetration {
        /// Contact identifier.
        contact_id: u64,
        /// Observed signed gap [m] (negative).
        signed_gap_m: f64,
        /// Configured positive penetration depth ceiling [m].
        limit_m: f64,
    },
    /// Newton simultaneous restitution produced net kinetic-energy creation
    /// (`body_relative_work > allowed`) flagged explicitly by the contact law.
    NewtonRestitutionEnergyAnomaly {
        /// Observed positive contact work [J].
        excess_j: f64,
        /// Admitted tolerance [J].
        allowed_j: f64,
    },
    /// Simultaneous isotropic Signorini--Coulomb solver refused.
    Contact(FrictionalContactError),
    /// Simultaneous elliptic Signorini--Coulomb solver refused.
    EllipticContact(EllipticFrictionalContactError),
    /// Post-step thin-sheet anti-tunneling recovery refused.
    ThinSheetRecovery(ThinSheetRecoveryError),
    /// Cooperative cancellation requested via [`Cx`] or callback.
    Cancelled,
}

impl<E: fmt::Display> fmt::Display for MoreauJeanError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "invalid Moreau-Jean input: {msg}"),
            Self::Dynamics(err) => write!(f, "rigid-body dynamics error: {err:?}"),
            Self::Articulated(err) => write!(f, "articulated dynamics error: {err}"),
            Self::Geometry(err) => write!(f, "geometry error: {err:?}"),
            Self::Manifold(err) => write!(f, "contact manifold error: {err}"),
            Self::Detector(err) => write!(f, "contact detector error: {err}"),
            Self::ExcessivePenetration {
                contact_id,
                signed_gap_m,
                limit_m,
            } => write!(
                f,
                "contact {contact_id} penetration {signed_gap_m} m exceeds limit -{limit_m} m"
            ),
            Self::NewtonRestitutionEnergyAnomaly {
                excess_j,
                allowed_j,
            } => write!(
                f,
                "Newton restitution pairwise energy-injection anomaly: +{excess_j} J > {allowed_j} J"
            ),
            Self::Contact(err) => write!(f, "frictional contact solver error: {err:?}"),
            Self::EllipticContact(err) => write!(f, "elliptic contact solver error: {err:?}"),
            Self::ThinSheetRecovery(err) => write!(f, "thin-sheet recovery error: {err}"),
            Self::Cancelled => write!(f, "Moreau-Jean step cancelled"),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for MoreauJeanError<E> {}

#[inline]
fn to_arr(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[inline]
fn from_arr(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

#[inline]
fn ga_to_arr(v: GaVec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[inline]
fn ga_vec3_is_finite(v: GaVec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn normal_velocity_law(
    stabilization: PenetrationStabilization,
    dt_s: f64,
    signed_gap_m: f64,
    restitution: f64,
    vn_free: f64,
    bias_flag: &mut bool,
) -> NormalVelocityLaw {
    let rest_target = -restitution * vn_free.min(0.0);
    match stabilization {
        PenetrationStabilization::Baumgarte {
            erp,
            slop_m,
            max_bias_mps,
            ..
        } => {
            let pen = (-signed_gap_m - slop_m).max(0.0);
            let raw_bias = (erp * pen / dt_s).min(max_bias_mps);
            // Clamp to passive inelastic velocity margin so Baumgarte cannot
            // spuriously inject energy into resting/bouncing impacts.
            let passive_cap = (-(1.0 - restitution) * vn_free.min(0.0)).max(0.0);
            let applied = raw_bias.min(passive_cap);
            if applied > 0.0 {
                *bias_flag = true;
                NormalVelocityLaw::Target {
                    speed: rest_target + applied,
                }
            } else {
                NormalVelocityLaw::NewtonRestitution {
                    coefficient: restitution,
                }
            }
        }
        PenetrationStabilization::None { .. } | PenetrationStabilization::SplitImpulse { .. } => {
            NormalVelocityLaw::NewtonRestitution {
                coefficient: restitution,
            }
        }
    }
}

#[inline]
fn arr_to_ga(a: [f64; 3]) -> GaVec3 {
    GaVec3::new(a[0], a[1], a[2])
}

#[inline]
fn vec3_norm(v: Vec3) -> f64 {
    det::hypot(det::hypot(v.x, v.y), v.z)
}

#[inline]
fn max_residuals(
    a: FrictionalContactResiduals,
    b: FrictionalContactResiduals,
) -> FrictionalContactResiduals {
    FrictionalContactResiduals {
        normal_impulse_violation: a.normal_impulse_violation.max(b.normal_impulse_violation),
        normal_velocity_violation: a.normal_velocity_violation.max(b.normal_velocity_violation),
        normal_complementarity: a.normal_complementarity.max(b.normal_complementarity),
        cone_violation: a.cone_violation.max(b.cone_violation),
        sliding_impulse_residual: a.sliding_impulse_residual.max(b.sliding_impulse_residual),
        tangential_duality_gap: a.tangential_duality_gap.max(b.tangential_duality_gap),
    }
}

#[inline]
fn check_cancel<E>(cancelled: &mut impl FnMut() -> bool) -> Result<(), MoreauJeanError<E>> {
    if cancelled() {
        Err(MoreauJeanError::Cancelled)
    } else {
        Ok(())
    }
}

struct ResolvedIsland {
    impulses: Vec<[f64; 3]>,
    velocities: Vec<[f64; 3]>,
    residuals: FrictionalContactResiduals,
    inertia_scale: f64,
    body_relative_work_j: f64,
    surface_drive_work_j: f64,
    dissipated_energy: f64,
    warmstart: WarmstartReceipt,
    next_warmstart: WarmstartState,
    determinacy: MoreauJeanDeterminacy,
}

fn independently_audit_candidate(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    delassus: &[f64],
    candidate: &[[f64; 3]],
    config: FrictionalContactConfig,
) -> Option<ResolvedIsland> {
    let k = contacts.len();
    let d = 3 * k;
    if candidate.len() != k || delassus.len() != d * d {
        return None;
    }
    let scale = config.inertia_scale.unwrap_or(1.0);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let imp_tol = config.impulse_tolerance / scale;
    let comp_tol = config.complementarity_tolerance / scale;
    let energy_tol = if config.energy_tolerance == 0.0 {
        0.0
    } else {
        config.energy_tolerance / scale
    };
    let mut velocities = vec![[0.0; 3]; k];
    let mut work = Dd::ZERO;
    let mut work_scale = Dd::ZERO;
    let mut body_work = Dd::ZERO;
    let mut surf_work = Dd::ZERO;
    let mut r = FrictionalContactResiduals::default();

    for i in 0..k {
        let p = candidate[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return None;
        }
        let sv = surface_velocities.map_or([0.0; 3], |s| s[i]);
        let mut slip = [0.0; 3];
        for a in 0..3 {
            let row = &delassus[(3 * i + a) * d..(3 * i + a + 1) * d];
            let mut acc = Dd::from_f64(contacts[i].relative_velocity[a]);
            for j in 0..k {
                for b in 0..3 {
                    let pj = candidate[j][b];
                    if pj != 0.0 {
                        acc = acc + Dd::from_f64(row[3 * j + b]) * Dd::from_f64(pj);
                    }
                }
            }
            let va = acc.to_f64();
            if !va.is_finite() {
                return None;
            }
            velocities[i][a] = va;
            let p_dd = Dd::from_f64(p[a]);
            let vb_dd = Dd::from_f64(contacts[i].relative_velocity[a]);
            let mid_body = (vb_dd + acc) * Dd::from_f64(0.5);
            body_work = body_work + p_dd * mid_body;
            let sv_a = if a == 0 { 0.0 } else { sv[a - 1] };
            let sv_dd = Dd::from_f64(sv_a);
            let after_slip = acc + sv_dd;
            slip[a] = after_slip.to_f64();
            if a > 0 {
                surf_work = surf_work - p_dd * sv_dd;
            }
            let term = p_dd * ((vb_dd + sv_dd + after_slip) * Dd::from_f64(0.5));
            work = work + term;
            work_scale = work_scale + term.abs();
        }
        let target = match contacts[i].normal_law {
            NormalVelocityLaw::NewtonRestitution { coefficient } => {
                -coefficient * contacts[i].relative_velocity[0].min(0.0)
            }
            NormalVelocityLaw::Target { speed } => speed,
        };
        let g = slip[0] - target;
        let rad = contacts[i].friction_coefficient * p[0];
        let spd = det::hypot(slip[1], slip[2]);
        r.normal_impulse_violation = r.normal_impulse_violation.max((-p[0]).max(0.0));
        r.normal_velocity_violation = r.normal_velocity_violation.max((-g).max(0.0));
        r.normal_complementarity = r.normal_complementarity.max((p[0] * g).abs());
        r.cone_violation = r
            .cone_violation
            .max((det::hypot(p[1], p[2]) - rad).max(0.0));
        r.tangential_duality_gap = r
            .tangential_duality_gap
            .max((rad * spd + p[1] * slip[1] + p[2] * slip[2]).abs());
        if spd > config.velocity_tolerance {
            let sr = det::hypot(p[1] + rad * (slip[1] / spd), p[2] + rad * (slip[2] / spd));
            r.sliding_impulse_residual = r.sliding_impulse_residual.max(sr);
        }
    }
    let work_f = work.to_f64();
    let allowed = energy_tol + 64.0 * f64::EPSILON * work_scale.to_f64();
    if !work_f.is_finite()
        || work_f > allowed
        || r.normal_impulse_violation > imp_tol
        || r.normal_velocity_violation > config.velocity_tolerance
        || r.normal_complementarity > comp_tol
        || r.cone_violation > imp_tol
        || r.sliding_impulse_residual > imp_tol
        || r.tangential_duality_gap > comp_tol
    {
        return None;
    }
    let mut next_ws = WarmstartState::new();
    for (c, &imp) in contacts.iter().zip(candidate) {
        if imp[0] > 0.0 {
            next_ws.insert(c.id, imp);
        }
    }
    Some(ResolvedIsland {
        impulses: candidate.to_vec(),
        velocities,
        residuals: r,
        inertia_scale: scale,
        body_relative_work_j: body_work.to_f64(),
        surface_drive_work_j: surf_work.to_f64(),
        dissipated_energy: (-work_f).max(0.0),
        warmstart: WarmstartReceipt {
            disposition: WarmstartDisposition::NoWarmstart,
            warm_residual_norm: 0.0,
            cold_residual_norm: 0.0,
            normalized_warm_residual: 0.0,
            skipped_factorization: false,
            newton_iterations: 0,
        },
        next_warmstart: next_ws,
        determinacy: MoreauJeanDeterminacy::AuditedCandidateRepresentative,
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_single_island(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    delassus: &[f64],
    config: FrictionalContactConfig,
    warmstart: &WarmstartState,
    ws_opts: WarmstartOptions,
    admit_candidate: bool,
    workspace: &mut FrictionalContactWorkspace,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<ResolvedIsland, FrictionalContactError> {
    match solve_frictional_contacts_warmstarted_in_workspace(
        contacts,
        surface_velocities,
        delassus,
        config,
        warmstart,
        ws_opts,
        workspace,
        &mut *cancelled,
    ) {
        Ok(out) => Ok(ResolvedIsland {
            impulses: out.result.impulses,
            velocities: out.result.relative_velocities_after,
            residuals: out.result.residuals,
            inertia_scale: out.result.inertia_scale,
            body_relative_work_j: out.result.body_relative_work_j,
            surface_drive_work_j: out.result.surface_drive_work_j,
            dissipated_energy: out.result.dissipated_energy,
            warmstart: out.warmstart,
            next_warmstart: out.next_warmstart,
            determinacy: MoreauJeanDeterminacy::Certified,
        }),
        Err(FrictionalContactError::UnresolvedDeterminacy { candidate_impulses }) => {
            let k = contacts.len();
            let d = 3 * k;
            // First try pruning strictly separating zero-load contacts and obtaining a
            // full uniqueness certificate on the genuinely loaded subset.
            let mut loaded = Vec::with_capacity(k);
            for i in 0..k {
                let mut vn = Dd::from_f64(contacts[i].relative_velocity[0]);
                let row = &delassus[(3 * i) * d..(3 * i + 1) * d];
                for j in 0..k {
                    for b in 0..3 {
                        let pj = candidate_impulses[j][b];
                        if pj != 0.0 {
                            vn = vn + Dd::from_f64(row[3 * j + b]) * Dd::from_f64(pj);
                        }
                    }
                }
                let target = match contacts[i].normal_law {
                    NormalVelocityLaw::NewtonRestitution { coefficient } => {
                        -coefficient * contacts[i].relative_velocity[0].min(0.0)
                    }
                    NormalVelocityLaw::Target { speed } => speed,
                };
                if candidate_impulses[i][0] > 0.0
                    || vn.to_f64() <= target + config.velocity_tolerance
                {
                    loaded.push(i);
                }
            }
            if !loaded.is_empty() && loaded.len() < k {
                let m = loaded.len();
                let sub_contacts: Vec<FrictionalContact> =
                    loaded.iter().map(|&i| contacts[i]).collect();
                let sub_svels: Option<Vec<[f64; 3]>> =
                    surface_velocities.map(|s| loaded.iter().map(|&i| s[i]).collect());
                let mut sub_w = vec![0.0; 9 * m * m];
                for (si, &oi) in loaded.iter().enumerate() {
                    for a in 0..3 {
                        for (sj, &oj) in loaded.iter().enumerate() {
                            for b in 0..3 {
                                sub_w[(3 * si + a) * (3 * m) + (3 * sj + b)] =
                                    delassus[(3 * oi + a) * d + (3 * oj + b)];
                            }
                        }
                    }
                }
                if let Ok(sub_out) = solve_frictional_contacts_warmstarted_in_workspace(
                    &sub_contacts,
                    sub_svels.as_deref(),
                    &sub_w,
                    config,
                    warmstart,
                    ws_opts,
                    workspace,
                    &mut *cancelled,
                ) {
                    let mut full_imp = vec![[0.0; 3]; k];
                    for (si, &oi) in loaded.iter().enumerate() {
                        full_imp[oi] = sub_out.result.impulses[si];
                    }
                    if let Some(mut verified) = independently_audit_candidate(
                        contacts,
                        surface_velocities,
                        delassus,
                        &full_imp,
                        config,
                    ) {
                        verified.warmstart = sub_out.warmstart;
                        verified.next_warmstart = sub_out.next_warmstart;
                        verified.determinacy = MoreauJeanDeterminacy::CertifiedAfterSeparationPrune;
                        return Ok(verified);
                    }
                }
            }
            if admit_candidate
                && let Some(audited) = independently_audit_candidate(
                    contacts,
                    surface_velocities,
                    delassus,
                    &candidate_impulses,
                    config,
                )
            {
                return Ok(audited);
            }
            Err(FrictionalContactError::UnresolvedDeterminacy { candidate_impulses })
        }
        Err(other) => Err(other),
    }
}

/// Deterministic normal-only Projected Gauss--Seidel for split-impulse position
/// stabilization (`0 <= dp _|_ (W_nn * dp - bias) >= 0`).
///
/// Handles arbitrary rank-deficient PSD manifolds (e.g. 4-corner or 64-corner
/// coplanar soles) with zero singular factorization failures.
fn solve_split_impulse_pgs(w_nn: &[f64], bias: &[f64], m: usize) -> Vec<f64> {
    let mut dp = vec![0.0; m];
    if m == 0 || bias.iter().all(|&b| b <= 0.0) {
        return dp;
    }
    for _ in 0..SPLIT_IMPULSE_PGS_SWEEPS {
        let mut max_delta = 0.0_f64;
        for i in 0..m {
            let diag = w_nn[i * m + i];
            if !diag.is_finite() || diag <= 1.0e-18 {
                continue;
            }
            let mut sum = Dd::ZERO;
            let row = &w_nn[i * m..(i + 1) * m];
            for j in 0..m {
                if j != i && dp[j] != 0.0 {
                    sum = sum + Dd::from_f64(row[j]) * Dd::from_f64(dp[j]);
                }
            }
            let next = ((bias[i] - sum.to_f64()) / diag).max(0.0);
            if next.is_finite() {
                max_delta = max_delta.max((next - dp[i]).abs());
                dp[i] = next;
            }
        }
        if max_delta <= 1.0e-14 {
            break;
        }
    }
    dp
}

fn aggregate_island_warmstarts(receipts: &[WarmstartReceipt]) -> WarmstartReceipt {
    if receipts.is_empty() {
        return WarmstartReceipt {
            disposition: WarmstartDisposition::NoWarmstart,
            warm_residual_norm: 0.0,
            cold_residual_norm: 0.0,
            normalized_warm_residual: 0.0,
            skipped_factorization: true,
            newton_iterations: 0,
        };
    }
    let all_zero_iter = receipts
        .iter()
        .all(|r| r.disposition == WarmstartDisposition::ZeroIterOptimal);
    let any_nonfinite = receipts
        .iter()
        .any(|r| r.disposition == WarmstartDisposition::RejectedNonFinite);
    let any_fallback = receipts
        .iter()
        .any(|r| r.disposition == WarmstartDisposition::FallbackToColdAfterStall);
    let any_rejected = receipts
        .iter()
        .any(|r| r.disposition == WarmstartDisposition::RejectedWorseThanCold);
    let any_accepted = receipts
        .iter()
        .any(|r| r.disposition == WarmstartDisposition::Accepted);
    let disposition = if all_zero_iter {
        WarmstartDisposition::ZeroIterOptimal
    } else if any_nonfinite {
        WarmstartDisposition::RejectedNonFinite
    } else if any_fallback {
        WarmstartDisposition::FallbackToColdAfterStall
    } else if any_rejected {
        WarmstartDisposition::RejectedWorseThanCold
    } else if any_accepted {
        WarmstartDisposition::Accepted
    } else {
        WarmstartDisposition::NoWarmstart
    };
    let warm_sq: f64 = receipts
        .iter()
        .map(|r| r.warm_residual_norm * r.warm_residual_norm)
        .sum();
    let cold_sq: f64 = receipts
        .iter()
        .map(|r| r.cold_residual_norm * r.cold_residual_norm)
        .sum();
    let norm_max = receipts
        .iter()
        .map(|r| r.normalized_warm_residual)
        .fold(0.0_f64, |acc, v| if v.is_nan() { v } else { acc.max(v) });
    WarmstartReceipt {
        disposition,
        warm_residual_norm: if warm_sq.is_finite() {
            det::sqrt(warm_sq)
        } else {
            f64::NAN
        },
        cold_residual_norm: det::sqrt(cold_sq.max(0.0)),
        normalized_warm_residual: norm_max,
        skipped_factorization: receipts.iter().all(|r| r.skipped_factorization),
        newton_iterations: receipts.iter().map(|r| r.newton_iterations).sum(),
    }
}

fn point_velocity_world(state: RigidBodyState, props: MassProperties, arm_body: Vec3) -> Vec3 {
    let v_cm = state.linear_momentum_world().scale(1.0 / props.mass());
    let omega_body = props.angular_velocity_body(state.angular_momentum_body());
    let omega_world = state.pose().orientation().rotate_body_to_world(omega_body);
    let arm_world = state.pose().orientation().rotate_body_to_world(arm_body);
    v_cm.add(omega_world.cross(arm_world))
}

fn total_linear_momentum(states: &[RigidBodyState]) -> Vec3 {
    let mut px = Dd::ZERO;
    let mut py = Dd::ZERO;
    let mut pz = Dd::ZERO;
    for s in states {
        let p = s.linear_momentum_world();
        px = px + Dd::from_f64(p.x);
        py = py + Dd::from_f64(p.y);
        pz = pz + Dd::from_f64(p.z);
    }
    Vec3::new(px.to_f64(), py.to_f64(), pz.to_f64())
}

fn total_angular_momentum_origin(states: &[RigidBodyState]) -> Vec3 {
    let mut lx = Dd::ZERO;
    let mut ly = Dd::ZERO;
    let mut lz = Dd::ZERO;
    for s in states {
        let spin_w = s
            .pose()
            .orientation()
            .rotate_body_to_world(s.angular_momentum_body());
        let orb_w = s.pose().position_world().cross(s.linear_momentum_world());
        lx = lx + Dd::from_f64(spin_w.x) + Dd::from_f64(orb_w.x);
        ly = ly + Dd::from_f64(spin_w.y) + Dd::from_f64(orb_w.y);
        lz = lz + Dd::from_f64(spin_w.z) + Dd::from_f64(orb_w.z);
    }
    Vec3::new(lx.to_f64(), ly.to_f64(), lz.to_f64())
}

fn total_potential_energy(
    states: &[RigidBodyState],
    properties: &[MassProperties],
    gravity: Gravity,
) -> f64 {
    let g = gravity.acceleration_world();
    let mut pe = Dd::ZERO;
    for (s, p) in states.iter().zip(properties) {
        let pos = s.pose().position_world();
        let dot = Dd::from_f64(g.x) * Dd::from_f64(pos.x)
            + Dd::from_f64(g.y) * Dd::from_f64(pos.y)
            + Dd::from_f64(g.z) * Dd::from_f64(pos.z);
        pe = pe - Dd::from_f64(p.mass()) * dot;
    }
    pe.to_f64()
}

/// Advance a rigid multi-body system by `dt_s` under the persistent Moreau--Jean
/// non-associated Signorini--Coulomb scheme with cooperative [`Cx`] polling.
///
/// Strictly retry-pure: `bodies`, `manifold_cache`, and `warmstart` are never
/// mutated. Calling this function twice with identical inputs yields bit-exact
/// outputs.
#[allow(clippy::too_many_arguments)]
pub fn step_rigid_moreau_jean_cx<E>(
    bodies: &[RigidBodyState],
    properties: &[MassProperties],
    wrenches: &[Wrench],
    gravity: Gravity,
    dt_s: f64,
    config: MoreauJeanConfig,
    manifold_cache: &ContactManifoldCache,
    warmstart: &WarmstartState,
    workspace: &mut FrictionalContactWorkspace,
    detect_contacts: impl FnMut(&[Pose]) -> Result<Vec<PersistentRigidContact>, E>,
    cx: &Cx<'_>,
) -> Result<RigidMoreauJeanOutput, MoreauJeanError<E>> {
    let mut pred = cx.cancel_predicate();
    step_rigid_moreau_jean(
        bodies,
        properties,
        wrenches,
        gravity,
        dt_s,
        config,
        manifold_cache,
        warmstart,
        workspace,
        detect_contacts,
        &mut pred,
    )
}

/// Advance a rigid multi-body system by `dt_s` under the persistent Moreau--Jean
/// non-associated Signorini--Coulomb scheme.
///
/// Strictly retry-pure: `bodies`, `manifold_cache`, and `warmstart` are never
/// mutated; only reusable heap scratch inside `workspace` is overwritten.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn step_rigid_moreau_jean<E>(
    bodies: &[RigidBodyState],
    properties: &[MassProperties],
    wrenches: &[Wrench],
    gravity: Gravity,
    dt_s: f64,
    config: MoreauJeanConfig,
    manifold_cache: &ContactManifoldCache,
    warmstart: &WarmstartState,
    workspace: &mut FrictionalContactWorkspace,
    mut detect_contacts: impl FnMut(&[Pose]) -> Result<Vec<PersistentRigidContact>, E>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<RigidMoreauJeanOutput, MoreauJeanError<E>> {
    check_cancel(&mut cancelled)?;
    config.validate().map_err(MoreauJeanError::Invalid)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(MoreauJeanError::Invalid("dt_s must be finite and > 0"));
    }
    let nb = bodies.len();
    if properties.len() != nb || wrenches.len() != nb {
        return Err(MoreauJeanError::Invalid(
            "bodies, properties, and wrenches lengths must match",
        ));
    }
    let g_acc = gravity.acceleration_world();
    if !g_acc.is_finite() {
        return Err(MoreauJeanError::Invalid("non-finite gravity"));
    }
    for w in wrenches {
        if !w.force_world.is_finite() || !w.torque_body.is_finite() {
            return Err(MoreauJeanError::Invalid("non-finite external wrench"));
        }
    }

    let mut ke_before = Dd::ZERO;
    for (&s, &p) in bodies.iter().zip(properties) {
        let ke = s.kinetic_energy(p).map_err(MoreauJeanError::Dynamics)?;
        ke_before = ke_before + Dd::from_f64(ke);
    }
    let pe_before = total_potential_energy(bodies, properties, gravity);
    let p_lin_before = total_linear_momentum(bodies);
    let l_ang_before = total_angular_momentum_origin(bodies);

    // 1) Free first half-drift `theta * dt_s` to Moreau-Jean query configuration q_mid.
    let drift_integrator = RigidBodyIntegrator::new(Gravity::ZERO);
    let dt_first = config.theta * dt_s;
    let dt_second = (1.0 - config.theta) * dt_s;
    let mut mid_states = Vec::with_capacity(nb);
    let mut mid_poses = Vec::with_capacity(nb);
    for (&body, &props) in bodies.iter().zip(properties) {
        check_cancel(&mut cancelled)?;
        let s_mid = if dt_first > 0.0 {
            drift_integrator
                .step(body, props, Wrench::ZERO, dt_first)
                .map_err(MoreauJeanError::Dynamics)?
                .state_after
        } else {
            body
        };
        mid_poses.push(s_mid.pose());
        mid_states.push(s_mid);
    }

    // 2) Dynamic contact witness detection at q_mid (supports rolling/curbs/heel-to-toe).
    check_cancel(&mut cancelled)?;
    let candidates = detect_contacts(&mid_poses).map_err(MoreauJeanError::Detector)?;
    let nc = candidates.len();
    {
        let mut ids: Vec<u64> = candidates.iter().map(|c| c.id).collect();
        ids.sort_unstable();
        if ids.windows(2).any(|w| w[0] == w[1]) {
            return Err(MoreauJeanError::Invalid("duplicate contact id"));
        }
    }

    let max_pen_limit = config.stabilization.max_penetration_m();
    let mut frames = Vec::with_capacity(nc);
    let mut queries = Vec::with_capacity(nc);
    let mut max_penetration_m = 0.0_f64;
    let mut any_restitution = false;
    let mut any_anisotropic = false;

    for c in &candidates {
        check_cancel(&mut cancelled)?;
        if c.body_a >= nb {
            return Err(MoreauJeanError::Invalid("contact body_a out of range"));
        }
        if !c.arm_body_a.is_finite()
            || !c.signed_gap_m.is_finite()
            || !c.activation_tolerance_m.is_finite()
            || c.activation_tolerance_m < 0.0
            || !c.restitution.is_finite()
            || !(0.0..=1.0).contains(&c.restitution)
        {
            return Err(MoreauJeanError::Invalid(
                "invalid contact scalar or witness coordinate",
            ));
        }
        c.friction.validate().map_err(MoreauJeanError::Manifold)?;
        if c.signed_gap_m < -max_pen_limit {
            return Err(MoreauJeanError::ExcessivePenetration {
                contact_id: c.id,
                signed_gap_m: c.signed_gap_m,
                limit_m: max_pen_limit,
            });
        }
        if c.signed_gap_m < 0.0 {
            max_penetration_m = max_penetration_m.max(-c.signed_gap_m);
        }
        let local_b = match c.counterpart {
            RigidCounterpart::Body { body_b, arm_body_b } => {
                if body_b >= nb || body_b == c.body_a {
                    return Err(MoreauJeanError::Invalid("invalid contact body_b index"));
                }
                if !arm_body_b.is_finite() {
                    return Err(MoreauJeanError::Invalid("non-finite arm_body_b"));
                }
                to_arr(arm_body_b)
            }
            RigidCounterpart::StaticEnvironment {
                point_world,
                velocity_world,
                surface_velocity_tangent,
            } => {
                if !point_world.is_finite()
                    || !velocity_world.is_finite()
                    || surface_velocity_tangent.iter().any(|v| !v.is_finite())
                {
                    return Err(MoreauJeanError::Invalid(
                        "non-finite environment contact kinematics",
                    ));
                }
                to_arr(point_world)
            }
        };
        let frame = ContactFrame::from_normal_and_tangent_hint(
            to_arr(c.normal_world),
            to_arr(c.tangent1_world),
        )
        .map_err(MoreauJeanError::Manifold)?;
        let is_active = c.signed_gap_m <= c.activation_tolerance_m;
        if is_active && c.restitution > 0.0 {
            any_restitution = true;
        }
        if is_active && c.friction.isotropic_mu().is_none() {
            any_anisotropic = true;
        }
        frames.push(frame);
        queries.push(WitnessQuery {
            key: c.key,
            gap: c.signed_gap_m,
            activation_tolerance: c.activation_tolerance_m,
            local_point_a: to_arr(c.arm_body_a),
            local_point_b: local_b,
            frame_world: frame,
            friction: c.friction,
        });
    }

    // 3) Smooth force/torque kick over full `dt_s` at q_mid.
    let mut free_states = Vec::with_capacity(nb);
    let mut ext_work = Dd::ZERO;
    let mut grav_work = Dd::ZERO;
    let mut j_ext_lin = [Dd::ZERO; 3];
    let mut j_ext_ang = [Dd::ZERO; 3];
    for i in 0..nb {
        let s0 = mid_states[i];
        let props = properties[i];
        let w = wrenches[i];
        let m = props.mass();
        let f_grav = g_acc.scale(m);
        let dp_grav = f_grav.scale(dt_s);
        let dp_ext = w.force_world.scale(dt_s);
        let p0 = s0.linear_momentum_world();
        let p_free = Vec3::new(
            (Dd::from_f64(p0.x) + Dd::from_f64(dp_grav.x) + Dd::from_f64(dp_ext.x)).to_f64(),
            (Dd::from_f64(p0.y) + Dd::from_f64(dp_grav.y) + Dd::from_f64(dp_ext.y)).to_f64(),
            (Dd::from_f64(p0.z) + Dd::from_f64(dp_grav.z) + Dd::from_f64(dp_ext.z)).to_f64(),
        );
        let dl_body = w.torque_body.scale(dt_s);
        let l0_body = s0.angular_momentum_body();
        let l_free_body = Vec3::new(
            (Dd::from_f64(l0_body.x) + Dd::from_f64(dl_body.x)).to_f64(),
            (Dd::from_f64(l0_body.y) + Dd::from_f64(dl_body.y)).to_f64(),
            (Dd::from_f64(l0_body.z) + Dd::from_f64(dl_body.z)).to_f64(),
        );
        let v0 = p0.scale(1.0 / m);
        let v_free = p_free.scale(1.0 / m);
        let v_mid = v0.add(v_free).scale(0.5);
        grav_work = grav_work + Dd::from_f64(v_mid.dot(dp_grav));
        ext_work = ext_work + Dd::from_f64(v_mid.dot(dp_ext));

        let omega0 = props.angular_velocity_body(l0_body);
        let omega_free = props.angular_velocity_body(l_free_body);
        let omega_mid = omega0.add(omega_free).scale(0.5);
        ext_work = ext_work + Dd::from_f64(omega_mid.dot(dl_body));

        let dp_tot = dp_grav.add(dp_ext);
        j_ext_lin[0] = j_ext_lin[0] + Dd::from_f64(dp_tot.x);
        j_ext_lin[1] = j_ext_lin[1] + Dd::from_f64(dp_tot.y);
        j_ext_lin[2] = j_ext_lin[2] + Dd::from_f64(dp_tot.z);

        let dl_world = s0.pose().orientation().rotate_body_to_world(dl_body);
        let orb_imp = s0.pose().position_world().cross(dp_tot);
        let j_ang = dl_world.add(orb_imp);
        j_ext_ang[0] = j_ext_ang[0] + Dd::from_f64(j_ang.x);
        j_ext_ang[1] = j_ext_ang[1] + Dd::from_f64(j_ang.y);
        j_ext_ang[2] = j_ext_ang[2] + Dd::from_f64(j_ang.z);

        let s_free = RigidBodyState::new(s0.pose(), p_free, l_free_body)
            .map_err(MoreauJeanError::Dynamics)?;
        free_states.push(s_free);
    }

    // 4) Non-mutating manifold lookup & parallel transport of friction memory.
    let manifold_query = manifold_cache
        .query_seeds(&queries)
        .map_err(MoreauJeanError::Manifold)?;
    let mut merged_warmstart = WarmstartState::new();
    for (i, c) in candidates.iter().enumerate() {
        if !queries[i].is_active() {
            continue;
        }
        let seed = manifold_query.seeds[i];
        if seed != [0.0; 3] {
            merged_warmstart.insert(c.id, seed);
        } else if let Some(explicit) = warmstart.seed_for(c.id) {
            merged_warmstart.insert(c.id, explicit);
        }
    }

    // Collect active contact indices (preserving caller order for reporting).
    let active_idx: Vec<usize> = (0..nc).filter(|&i| queries[i].is_active()).collect();
    let na = active_idx.len();

    let mut impulses_local = vec![[0.0; 3]; nc];
    let mut rel_vel_after = vec![[0.0; 3]; nc];
    for (i, c) in candidates.iter().enumerate() {
        let va = point_velocity_world(free_states[c.body_a], properties[c.body_a], c.arm_body_a);
        let vb = match c.counterpart {
            RigidCounterpart::Body { body_b, arm_body_b } => {
                point_velocity_world(free_states[body_b], properties[body_b], arm_body_b)
            }
            RigidCounterpart::StaticEnvironment { velocity_world, .. } => velocity_world,
        };
        rel_vel_after[i] = frames[i].to_local(to_arr(va.sub(vb)));
    }

    // 5) Build complete 3*na x 3*na symmetric Delassus matrix `W = J M^{-1} J^T`.
    let d = 3 * na;
    let mut delassus = vec![0.0; d * d];
    // Precompute per-active-contact, per-axis body-frame torques (r x u) and directions.
    let mut u_world_cache = Vec::with_capacity(d);
    let mut tau_a_cache = Vec::with_capacity(d);
    let mut domega_a_cache = Vec::with_capacity(d);
    let mut tau_b_cache = Vec::with_capacity(d);
    let mut domega_b_cache = Vec::with_capacity(d);
    for &ci in &active_idx {
        let c = &candidates[ci];
        let f = frames[ci];
        let axes = [f.normal, f.tangent1, f.tangent2];
        let qa = mid_poses[c.body_a].orientation();
        let pa = properties[c.body_a];
        for axis in axes {
            let uw = from_arr(axis);
            let ub_a = qa.rotate_world_to_body(uw);
            let tau_a = c.arm_body_a.cross(ub_a);
            let dw_a = pa.angular_velocity_body(tau_a);
            u_world_cache.push(uw);
            tau_a_cache.push(tau_a);
            domega_a_cache.push(dw_a);
            if let RigidCounterpart::Body { body_b, arm_body_b } = c.counterpart {
                let qb = mid_poses[body_b].orientation();
                let pb = properties[body_b];
                let ub_b = qb.rotate_world_to_body(uw);
                let tau_b = arm_body_b.cross(ub_b);
                let dw_b = pb.angular_velocity_body(tau_b);
                tau_b_cache.push(tau_b);
                domega_b_cache.push(dw_b);
            } else {
                tau_b_cache.push(Vec3::ZERO);
                domega_b_cache.push(Vec3::ZERO);
            }
        }
    }
    for ai in 0..na {
        check_cancel(&mut cancelled)?;
        let ci = &candidates[active_idx[ai]];
        let ba_i = ci.body_a;
        let bb_i = match ci.counterpart {
            RigidCounterpart::Body { body_b, .. } => Some(body_b),
            RigidCounterpart::StaticEnvironment { .. } => None,
        };
        for aj in ai..na {
            let cj = &candidates[active_idx[aj]];
            let ba_j = cj.body_a;
            let bb_j = match cj.counterpart {
                RigidCounterpart::Body { body_b, .. } => Some(body_b),
                RigidCounterpart::StaticEnvironment { .. } => None,
            };
            let shares = ba_i == ba_j
                || bb_j == Some(ba_i)
                || bb_i == Some(ba_j)
                || (bb_i.is_some() && bb_i == bb_j);
            if !shares {
                continue;
            }
            for a in 0..3 {
                let ri = 3 * ai + a;
                let ui = u_world_cache[ri];
                for b in 0..3 {
                    let rj = 3 * aj + b;
                    let uj = u_world_cache[rj];
                    let u_dot = ui.dot(uj);
                    let mut val = Dd::ZERO;
                    if ba_i == ba_j {
                        val = val
                            + Dd::from_f64(u_dot / properties[ba_i].mass())
                            + Dd::from_f64(tau_a_cache[ri].dot(domega_a_cache[rj]));
                    }
                    if bb_j == Some(ba_i) {
                        val = val
                            - Dd::from_f64(u_dot / properties[ba_i].mass())
                            - Dd::from_f64(tau_a_cache[ri].dot(domega_b_cache[rj]));
                    }
                    if bb_i == Some(ba_j) {
                        val = val
                            - Dd::from_f64(u_dot / properties[ba_j].mass())
                            - Dd::from_f64(tau_b_cache[ri].dot(domega_a_cache[rj]));
                    }
                    if let (Some(bi), Some(bj)) = (bb_i, bb_j)
                        && bi == bj
                    {
                        val = val
                            + Dd::from_f64(u_dot / properties[bi].mass())
                            + Dd::from_f64(tau_b_cache[ri].dot(domega_b_cache[rj]));
                    }
                    let v = val.to_f64();
                    delassus[ri * d + rj] = v;
                    delassus[rj * d + ri] = v;
                }
            }
        }
    }

    // 6) Solve simultaneous exact non-associated Signorini-Coulomb event.
    let mut baumgarte_bias_active = false;
    let mut contact_dissipated_j = 0.0_f64;
    let mut surface_drive_work_j = 0.0_f64;
    let mut body_relative_work_j = 0.0_f64;
    let mut residuals = FrictionalContactResiduals::default();
    let mut normalized_residuals = FrictionalContactResiduals::default();
    let mut ws_receipt = WarmstartReceipt {
        disposition: WarmstartDisposition::NoWarmstart,
        warm_residual_norm: 0.0,
        cold_residual_norm: 0.0,
        normalized_warm_residual: 0.0,
        skipped_factorization: true,
        newton_iterations: 0,
    };
    let mut next_warmstart = WarmstartState::new();
    let mut island_count = 0usize;
    let mut determinacy = MoreauJeanDeterminacy::NoActiveContacts;

    let mut dof_diag = Vec::with_capacity(6 * nb);
    for p in properties {
        let m = p.mass();
        let ip = p.principal_inertia_body();
        dof_diag.extend_from_slice(&[m, m, m, ip.x, ip.y, ip.z]);
    }

    if na > 0 {
        let mut s_cfg = config.contact;
        if config.auto_inertia_scale && s_cfg.inertia_scale.is_none() && !dof_diag.is_empty() {
            s_cfg = s_cfg
                .with_island_inertia(&dof_diag)
                .map_err(MoreauJeanError::Contact)?;
        }

        let build_normal_law = |c: &PersistentRigidContact, vn_free: f64, bias_flag: &mut bool| {
            normal_velocity_law(
                config.stabilization,
                dt_s,
                c.signed_gap_m,
                c.restitution,
                vn_free,
                bias_flag,
            )
        };

        if any_anisotropic {
            let mut ell_contacts = Vec::with_capacity(na);
            for &ci in &active_idx {
                let c = &candidates[ci];
                let mut rv = rel_vel_after[ci];
                if let RigidCounterpart::StaticEnvironment {
                    surface_velocity_tangent,
                    ..
                } = c.counterpart
                {
                    rv[1] += surface_velocity_tangent[0];
                    rv[2] += surface_velocity_tangent[1];
                }
                let mu = match c.friction {
                    FrictionBound::Circular { mu } => [mu, mu],
                    FrictionBound::Elliptic { mu } => mu,
                };
                ell_contacts.push(EllipticFrictionalContact {
                    id: c.id,
                    gap: c.signed_gap_m.max(0.0),
                    activation_tolerance: c.activation_tolerance_m,
                    relative_velocity: rv,
                    normal_law: build_normal_law(c, rv[0], &mut baumgarte_bias_active),
                    friction: EllipticFriction {
                        coefficients_mu: mu,
                        // Caller's `tangent1_world` is strictly the first axis of `frames[ci]`.
                        principal_axis: [1.0, 0.0],
                    },
                });
            }
            let ell_out = solve_elliptic_frictional_contacts_warmstarted(
                &ell_contacts,
                &delassus,
                s_cfg,
                &merged_warmstart,
                &mut cancelled,
            )
            .map_err(|err| match err {
                EllipticFrictionalContactError::Cancelled => MoreauJeanError::Cancelled,
                EllipticFrictionalContactError::EnergyIncrease { work, allowed }
                | EllipticFrictionalContactError::Transformed {
                    error: FrictionalContactError::EnergyIncrease { work, allowed },
                    ..
                } if any_restitution => MoreauJeanError::NewtonRestitutionEnergyAnomaly {
                    excess_j: work,
                    allowed_j: allowed,
                },
                other => MoreauJeanError::EllipticContact(other),
            })?;
            island_count = 1;
            determinacy = MoreauJeanDeterminacy::Certified;
            ws_receipt = ell_out.warmstart;
            next_warmstart = ell_out.next_warmstart;
            contact_dissipated_j = ell_out.result.dissipated_energy;
            let scale = ell_out.result.transformed.inertia_scale;
            let er = ell_out.result.residuals;
            residuals = FrictionalContactResiduals {
                normal_impulse_violation: er.normal_impulse_violation,
                normal_velocity_violation: er.normal_velocity_violation,
                normal_complementarity: er.normal_complementarity,
                cone_violation: er.ellipse_impulse_violation,
                sliding_impulse_residual: er.sliding_impulse_residual,
                tangential_duality_gap: er.tangential_duality_gap,
            };
            normalized_residuals = residuals.normalized(scale);
            let mut body_w = Dd::ZERO;
            let mut surf_w = Dd::ZERO;
            for (local, &ci) in active_idx.iter().enumerate() {
                let imp = ell_out.result.impulses[local];
                impulses_local[ci] = imp;
                let sv = match candidates[ci].counterpart {
                    RigidCounterpart::StaticEnvironment {
                        surface_velocity_tangent,
                        ..
                    } => surface_velocity_tangent,
                    RigidCounterpart::Body { .. } => [0.0; 3],
                };
                let mut v_after_body = ell_out.result.relative_velocities_after[local];
                v_after_body[1] -= sv[0];
                v_after_body[2] -= sv[1];
                let v_before_body = rel_vel_after[ci];
                for a in 0..3 {
                    body_w = body_w
                        + Dd::from_f64(imp[a])
                            * Dd::from_f64(0.5 * (v_before_body[a] + v_after_body[a]));
                }
                surf_w = surf_w
                    - Dd::from_f64(imp[1]) * Dd::from_f64(sv[0])
                    - Dd::from_f64(imp[2]) * Dd::from_f64(sv[1]);
                rel_vel_after[ci] = v_after_body;
            }
            body_relative_work_j = body_w.to_f64();
            surface_drive_work_j = surf_w.to_f64();
        } else {
            let mut iso_contacts = Vec::with_capacity(na);
            let mut svels = Vec::with_capacity(na);
            let mut any_svel = false;
            let mut contact_dof_storage: Vec<Vec<usize>> = Vec::with_capacity(na);
            for &ci in &active_idx {
                let c = &candidates[ci];
                let rv = rel_vel_after[ci];
                let mu = c.friction.isotropic_mu().unwrap_or(0.0);
                iso_contacts.push(FrictionalContact {
                    id: c.id,
                    gap: c.signed_gap_m.max(0.0),
                    activation_tolerance: c.activation_tolerance_m,
                    relative_velocity: rv,
                    friction_coefficient: mu,
                    normal_law: build_normal_law(c, rv[0], &mut baumgarte_bias_active),
                });
                let sv = match c.counterpart {
                    RigidCounterpart::StaticEnvironment {
                        surface_velocity_tangent,
                        ..
                    } => surface_velocity_tangent,
                    RigidCounterpart::Body { .. } => [0.0; 3],
                };
                if sv != [0.0; 3] {
                    any_svel = true;
                }
                svels.push(sv);
                let mut dofs = Vec::with_capacity(12);
                let ba = 6 * c.body_a;
                dofs.extend_from_slice(&[ba, ba + 1, ba + 2, ba + 3, ba + 4, ba + 5]);
                if let RigidCounterpart::Body { body_b, .. } = c.counterpart {
                    let bb = 6 * body_b;
                    dofs.extend_from_slice(&[bb, bb + 1, bb + 2, bb + 3, bb + 4, bb + 5]);
                }
                contact_dof_storage.push(dofs);
            }
            let sv_opt = any_svel.then_some(svels.as_slice());
            let map_err = |err: FrictionalContactError| match err {
                FrictionalContactError::Cancelled => MoreauJeanError::Cancelled,
                FrictionalContactError::EnergyIncrease { work, allowed } if any_restitution => {
                    MoreauJeanError::NewtonRestitutionEnergyAnomaly {
                        excess_j: work,
                        allowed_j: allowed,
                    }
                }
                other => MoreauJeanError::Contact(other),
            };
            if config.use_island_decomposition {
                let dof_refs: Vec<&[usize]> =
                    contact_dof_storage.iter().map(Vec::as_slice).collect();
                let inertia_mode =
                    if config.auto_inertia_scale && config.contact.inertia_scale.is_none() {
                        IslandInertia::FromDofDiagonal {
                            dof_inertia_diagonal: &dof_diag,
                            contact_dofs: &dof_refs,
                        }
                    } else {
                        IslandInertia::Unscaled
                    };
                match solve_frictional_contact_islands_warmstarted(
                    &iso_contacts,
                    sv_opt,
                    &delassus,
                    config.contact,
                    inertia_mode,
                    &merged_warmstart,
                    config.warmstart,
                    workspace,
                    &mut cancelled,
                ) {
                    Ok(out) => {
                        island_count = out.islands_result.islands.len();
                        determinacy = MoreauJeanDeterminacy::Certified;
                        ws_receipt = aggregate_island_warmstarts(&out.island_warmstarts);
                        next_warmstart = out.next_warmstart;
                        contact_dissipated_j = out.islands_result.dissipated_energy;
                        surface_drive_work_j = out.islands_result.surface_drive_work_j;
                        body_relative_work_j = out.islands_result.body_relative_work_j;
                        residuals = out.islands_result.residuals;
                        normalized_residuals = out.islands_result.normalized_residuals;
                        for (local, &ci) in active_idx.iter().enumerate() {
                            impulses_local[ci] = out.islands_result.impulses[local];
                            rel_vel_after[ci] = out.islands_result.relative_velocities_after[local];
                        }
                    }
                    Err(FrictionalContactError::UnresolvedDeterminacy { .. }) => {
                        let mut groups =
                            connected_contact_islands(na, &delassus).map_err(map_err)?;
                        groups.sort_unstable_by_key(|g| {
                            g.iter()
                                .map(|&idx| iso_contacts[idx].id)
                                .min()
                                .unwrap_or(u64::MAX)
                        });
                        island_count = groups.len();
                        let mut tot_diss = Dd::ZERO;
                        let mut tot_surf = Dd::ZERO;
                        let mut tot_body = Dd::ZERO;
                        let mut ws_list = Vec::with_capacity(groups.len());
                        for group in groups {
                            let k = group.len();
                            let sub_c: Vec<FrictionalContact> =
                                group.iter().map(|&idx| iso_contacts[idx]).collect();
                            let sub_sv: Option<Vec<[f64; 3]>> =
                                sv_opt.map(|s| group.iter().map(|&idx| s[idx]).collect());
                            let mut sub_w = vec![0.0; 9 * k * k];
                            for (si, &oi) in group.iter().enumerate() {
                                for a in 0..3 {
                                    for (sj, &oj) in group.iter().enumerate() {
                                        for b in 0..3 {
                                            sub_w[(3 * si + a) * (3 * k) + (3 * sj + b)] =
                                                delassus[(3 * oi + a) * d + (3 * oj + b)];
                                        }
                                    }
                                }
                            }
                            let mut icfg = config.contact;
                            if config.auto_inertia_scale && icfg.inertia_scale.is_none() {
                                let mut dofs = Vec::new();
                                for &oi in &group {
                                    dofs.extend_from_slice(&contact_dof_storage[oi]);
                                }
                                dofs.sort_unstable();
                                dofs.dedup();
                                let mut tr = Dd::ZERO;
                                for dof in dofs {
                                    tr = tr + Dd::from_f64(dof_diag[dof]);
                                }
                                let scale = icfg
                                    .inertia_trace_floor
                                    .scale_from_trace(tr.to_f64())
                                    .ok_or(MoreauJeanError::Contact(
                                        FrictionalContactError::Invalid(
                                            "island inertia scale out of range",
                                        ),
                                    ))?;
                                icfg.inertia_scale = Some(scale);
                            }
                            let resolved = resolve_single_island(
                                &sub_c,
                                sub_sv.as_deref(),
                                &sub_w,
                                icfg,
                                &merged_warmstart,
                                config.warmstart,
                                config.admit_audited_candidate_on_redundant_psd,
                                workspace,
                                &mut cancelled,
                            )
                            .map_err(map_err)?;
                            determinacy = determinacy.merge(resolved.determinacy);
                            tot_diss = tot_diss + Dd::from_f64(resolved.dissipated_energy);
                            tot_surf = tot_surf + Dd::from_f64(resolved.surface_drive_work_j);
                            tot_body = tot_body + Dd::from_f64(resolved.body_relative_work_j);
                            residuals = max_residuals(residuals, resolved.residuals);
                            normalized_residuals = max_residuals(
                                normalized_residuals,
                                resolved.residuals.normalized(resolved.inertia_scale),
                            );
                            for (si, &oi) in group.iter().enumerate() {
                                let ci = active_idx[oi];
                                impulses_local[ci] = resolved.impulses[si];
                                rel_vel_after[ci] = resolved.velocities[si];
                            }
                            for (&id, &imp) in resolved.next_warmstart.entries() {
                                next_warmstart.insert(id, imp);
                            }
                            ws_list.push(resolved.warmstart);
                        }
                        ws_receipt = aggregate_island_warmstarts(&ws_list);
                        contact_dissipated_j = tot_diss.to_f64();
                        surface_drive_work_j = tot_surf.to_f64();
                        body_relative_work_j = tot_body.to_f64();
                    }
                    Err(other) => return Err(map_err(other)),
                }
            } else {
                let resolved = resolve_single_island(
                    &iso_contacts,
                    sv_opt,
                    &delassus,
                    s_cfg,
                    &merged_warmstart,
                    config.warmstart,
                    config.admit_audited_candidate_on_redundant_psd,
                    workspace,
                    &mut cancelled,
                )
                .map_err(map_err)?;
                island_count = 1;
                determinacy = resolved.determinacy;
                ws_receipt = resolved.warmstart;
                next_warmstart = resolved.next_warmstart;
                contact_dissipated_j = resolved.dissipated_energy;
                surface_drive_work_j = resolved.surface_drive_work_j;
                body_relative_work_j = resolved.body_relative_work_j;
                residuals = resolved.residuals;
                normalized_residuals = resolved.residuals.normalized(resolved.inertia_scale);
                for (local, &ci) in active_idx.iter().enumerate() {
                    impulses_local[ci] = resolved.impulses[local];
                    rel_vel_after[ci] = resolved.velocities[local];
                }
            }
        }
    }

    // 7) Apply solved contact impulses in canonical ascending contact-id order.
    let mut post_states = free_states;
    let mut canon_active = active_idx.clone();
    canon_active.sort_unstable_by_key(|&ci| candidates[ci].id);
    let mut plane_work = Dd::ZERO;
    let mut j_env_lin = [Dd::ZERO; 3];
    let mut j_env_ang = [Dd::ZERO; 3];
    for &ci in &canon_active {
        let c = &candidates[ci];
        let imp_l = impulses_local[ci];
        if imp_l == [0.0; 3] {
            continue;
        }
        let imp_w = from_arr(frames[ci].to_world(imp_l));
        post_states[c.body_a] = post_states[c.body_a]
            .apply_impulse_at_body_point(properties[c.body_a], c.arm_body_a, imp_w)
            .map_err(MoreauJeanError::Dynamics)?
            .state_after;
        match c.counterpart {
            RigidCounterpart::Body { body_b, arm_body_b } => {
                post_states[body_b] = post_states[body_b]
                    .apply_impulse_at_body_point(properties[body_b], arm_body_b, imp_w.scale(-1.0))
                    .map_err(MoreauJeanError::Dynamics)?
                    .state_after;
            }
            RigidCounterpart::StaticEnvironment { velocity_world, .. } => {
                plane_work = plane_work + Dd::from_f64(imp_w.dot(velocity_world));
                j_env_lin[0] = j_env_lin[0] + Dd::from_f64(imp_w.x);
                j_env_lin[1] = j_env_lin[1] + Dd::from_f64(imp_w.y);
                j_env_lin[2] = j_env_lin[2] + Dd::from_f64(imp_w.z);
                let pt_w = mid_poses[c.body_a]
                    .point_world_from_body(c.arm_body_a)
                    .map_err(MoreauJeanError::Dynamics)?;
                let ang = pt_w.cross(imp_w);
                j_env_ang[0] = j_env_ang[0] + Dd::from_f64(ang.x);
                j_env_ang[1] = j_env_ang[1] + Dd::from_f64(ang.y);
                j_env_ang[2] = j_env_ang[2] + Dd::from_f64(ang.z);
            }
        }
    }

    // 8) Second free half-drift `(1 - theta) * dt_s`.
    let mut bodies_after = Vec::with_capacity(nb);
    for (&s_post, &props) in post_states.iter().zip(properties) {
        check_cancel(&mut cancelled)?;
        let s_end = if dt_second > 0.0 {
            drift_integrator
                .step(s_post, props, Wrench::ZERO, dt_second)
                .map_err(MoreauJeanError::Dynamics)?
                .state_after
        } else {
            s_post
        };
        bodies_after.push(s_end);
    }

    // Momentum & kinetic-energy receipts evaluated BEFORE pose-only split-impulse shift.
    let mut ke_after = Dd::ZERO;
    for (&s, &p) in bodies_after.iter().zip(properties) {
        let ke = s.kinetic_energy(p).map_err(MoreauJeanError::Dynamics)?;
        ke_after = ke_after + Dd::from_f64(ke);
    }
    let p_lin_after = total_linear_momentum(&bodies_after);
    let l_ang_post_mid = total_angular_momentum_origin(&post_states);
    let l_ang_pre_mid = total_angular_momentum_origin(&mid_states);

    let expected_dp = Vec3::new(
        (j_ext_lin[0] + j_env_lin[0]).to_f64(),
        (j_ext_lin[1] + j_env_lin[1]).to_f64(),
        (j_ext_lin[2] + j_env_lin[2]).to_f64(),
    );
    let linear_momentum_residual_ns = vec3_norm(p_lin_after.sub(p_lin_before).sub(expected_dp));

    let expected_dl = Vec3::new(
        (j_ext_ang[0] + j_env_ang[0]).to_f64(),
        (j_ext_ang[1] + j_env_ang[1]).to_f64(),
        (j_ext_ang[2] + j_env_ang[2]).to_f64(),
    );
    let angular_momentum_residual_nms =
        vec3_norm(l_ang_post_mid.sub(l_ang_pre_mid).sub(expected_dl));

    // 9) Optional pose-only SplitImpulse position stabilization (momenta untouched!).
    let mut split_shift_max_m = 0.0_f64;
    let mut split_pe_shift = Dd::ZERO;
    if na > 0
        && let PenetrationStabilization::SplitImpulse {
            erp,
            slop_m,
            max_correction_mps,
            ..
        } = config.stabilization
        && erp > 0.0
        && max_correction_mps > 0.0
    {
        let mut bias = vec![0.0; na];
        let mut any_bias = false;
        for (local, &ci) in active_idx.iter().enumerate() {
            let pen = -candidates[ci].signed_gap_m - slop_m;
            if pen > 0.0 {
                bias[local] = (erp * pen / dt_s).min(max_correction_mps);
                any_bias = true;
            }
        }
        if any_bias {
            let mut w_nn = vec![0.0; na * na];
            for i in 0..na {
                for j in 0..na {
                    w_nn[i * na + j] = delassus[(3 * i) * d + (3 * j)];
                }
            }
            let dp_n = solve_split_impulse_pgs(&w_nn, &bias, na);
            let mut dx_world = vec![Vec3::ZERO; nb];
            let mut dtheta_body = vec![Vec3::ZERO; nb];
            for (local, &ci) in active_idx.iter().enumerate() {
                let imp_n = dp_n[local];
                if imp_n <= 0.0 {
                    continue;
                }
                let c = &candidates[ci];
                let j_w = from_arr(frames[ci].normal).scale(imp_n);
                let ba = c.body_a;
                let pa = properties[ba];
                dx_world[ba] = dx_world[ba].add(j_w.scale(dt_s / pa.mass()));
                let j_body_a = mid_poses[ba].orientation().rotate_world_to_body(j_w);
                let domega_a = pa.angular_velocity_body(c.arm_body_a.cross(j_body_a));
                dtheta_body[ba] = dtheta_body[ba].add(domega_a.scale(dt_s));
                if let RigidCounterpart::Body { body_b, arm_body_b } = c.counterpart {
                    let pb = properties[body_b];
                    dx_world[body_b] = dx_world[body_b].sub(j_w.scale(dt_s / pb.mass()));
                    let j_body_b = mid_poses[body_b]
                        .orientation()
                        .rotate_world_to_body(j_w.scale(-1.0));
                    let domega_b = pb.angular_velocity_body(arm_body_b.cross(j_body_b));
                    dtheta_body[body_b] = dtheta_body[body_b].add(domega_b.scale(dt_s));
                }
            }
            for b in 0..nb {
                let shift = dx_world[b];
                let rot = dtheta_body[b];
                if shift == Vec3::ZERO && rot == Vec3::ZERO {
                    continue;
                }
                split_shift_max_m = split_shift_max_m.max(vec3_norm(shift));
                split_pe_shift =
                    split_pe_shift - Dd::from_f64(properties[b].mass() * g_acc.dot(shift));
                let cur = bodies_after[b];
                let new_pos = cur.pose().position_world().add(shift);
                let new_ori = cur
                    .pose()
                    .orientation()
                    .right_exp(rot)
                    .map_err(MoreauJeanError::Dynamics)?;
                let new_pose = Pose::new(new_pos, new_ori).map_err(MoreauJeanError::Dynamics)?;
                bodies_after[b] = RigidBodyState::new(
                    new_pose,
                    cur.linear_momentum_world(),
                    cur.angular_momentum_body(),
                )
                .map_err(MoreauJeanError::Dynamics)?;
            }
        }
    }

    let pe_after = total_potential_energy(&bodies_after, properties, gravity);
    let l_ang_after = total_angular_momentum_origin(&bodies_after);

    // 10) Commit next persistent manifold cache (retry-pure: input untouched).
    let (next_manifold_cache, commit_receipt) = manifold_cache
        .commit_next(&queries, &impulses_local)
        .map_err(MoreauJeanError::Manifold)?;

    let source_dd = ext_work + plane_work + Dd::from_f64(surface_drive_work_j);
    let stored_dd = ke_after - ke_before;
    let diss_dd = Dd::from_f64(contact_dissipated_j);
    let num_loss_dd = source_dd + grav_work - stored_dd - diss_dd;
    let source_j = source_dd.to_f64();
    let gravity_kick_work_j = grav_work.to_f64();
    let stored_j = stored_dd.to_f64();
    let numerical_loss_j = num_loss_dd.to_f64();
    let energy_residual_j = (Dd::from_f64(source_j) + Dd::from_f64(gravity_kick_work_j)
        - Dd::from_f64(stored_j)
        - Dd::from_f64(contact_dissipated_j)
        - Dd::from_f64(numerical_loss_j))
    .to_f64();

    let net_contact_work_j = body_relative_work_j - surface_drive_work_j;
    let newton_restitution_excess_j = if any_restitution && net_contact_work_j > 0.0 {
        net_contact_work_j
    } else {
        0.0
    };
    let newton_restitution_energy_anomaly =
        any_restitution && newton_restitution_excess_j > config.restitution_anomaly_tolerance_j;

    Ok(RigidMoreauJeanOutput {
        bodies_after,
        next_manifold_cache,
        next_warmstart,
        receipt: MoreauJeanReceipt {
            dt_s,
            kinetic_energy_before_j: ke_before.to_f64(),
            kinetic_energy_after_j: ke_after.to_f64(),
            potential_energy_before_j: pe_before,
            potential_energy_after_j: pe_after,
            source_j,
            gravity_kick_work_j,
            stored_j,
            dissipated_j: contact_dissipated_j,
            numerical_loss_j,
            energy_residual_j,
            linear_momentum_before_ns: p_lin_before,
            linear_momentum_after_ns: p_lin_after,
            linear_momentum_residual_ns,
            angular_momentum_before_nms: l_ang_before,
            angular_momentum_after_nms: l_ang_after,
            angular_momentum_residual_nms,
            residuals,
            normalized_residuals,
            impulses_local,
            relative_velocities_after: rel_vel_after,
            max_penetration_m,
            split_impulse_position_shift_max_m: split_shift_max_m,
            stabilization_potential_energy_shift_j: split_pe_shift.to_f64(),
            baumgarte_bias_active,
            newton_restitution_energy_anomaly,
            newton_restitution_excess_j,
            island_count,
            determinacy,
            manifold: ManifoldStepSummary {
                candidate_contacts: nc,
                active_contacts: na,
                exact_match_count: manifold_query.exact_match_count,
                migrated_witness_count: manifold_query.migrated_witness_count,
                clamped_tangent_count: manifold_query.clamped_tangent_count,
                new_witness_count: manifold_query.new_witness_count,
                evicted_count: commit_receipt.evicted_count,
                retained_count: commit_receipt.retained_count,
            },
            warmstart: ws_receipt,
        },
    })
}

/// Candidate persistent contact witness on a prescribed-base articulated tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersistentArticulatedContact {
    /// Distinct contact identifier for canonical assembly and [`WarmstartState`].
    pub id: u64,
    /// Persistent `(geom_a, geom_b, feature_tag)` manifold identity.
    pub key: ManifoldKey,
    /// Link index receiving positive impulse `+p_n * normal_world`.
    pub link_a: usize,
    /// Witness point in `link_a`'s body frame, in metres.
    pub point_link_a: GaVec3,
    /// Optional opposite link index + local point (`None` = static/moving environment).
    pub link_b: Option<(usize, GaVec3)>,
    /// Environment point in world frame (used for local proximity tracking when `link_b` is `None`).
    pub env_point_world: GaVec3,
    /// Environment linear velocity at contact point in world frame, in m/s.
    pub env_velocity_world: GaVec3,
    /// Contact-frame tangential/spin surface velocity `[v_t1, v_t2, omega_spin]`.
    pub surface_velocity_tangent: [f64; 3],
    /// Outward contact normal toward `link_a` (normalized).
    pub normal_world: GaVec3,
    /// Caller primary tangent hint (strictly preserved orthogonal to `normal_world`).
    pub tangent1_world: GaVec3,
    /// Signed normal gap, in metres (small negative penetration admitted per policy).
    pub signed_gap_m: f64,
    /// Nonnegative activation tolerance, in metres.
    pub activation_tolerance_m: f64,
    /// Circular or elliptic Coulomb friction bound (supports `[mu_drive, 0.0]`).
    pub friction: FrictionBound,
    /// Newton restitution coefficient in `[0.0, 1.0]`.
    pub restitution: f64,
}

/// Receipt for [`step_articulated_moreau_jean`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArticulatedMoreauJeanReceipt {
    /// Step duration, in seconds.
    pub dt_s: f64,
    /// Body-relative contact midpoint work, in joules.
    pub body_relative_work_j: f64,
    /// Contact surface-drive work, in joules.
    pub surface_drive_work_j: f64,
    /// Irreversible contact dissipation, in joules.
    pub dissipated_j: f64,
    /// Raw KKT residuals.
    pub residuals: FrictionalContactResiduals,
    /// Inertia-scale-normalized KKT residuals.
    pub normalized_residuals: FrictionalContactResiduals,
    /// Solved contact impulses `[p_n, p_t1, p_t2]` in caller candidate order.
    pub impulses_local: Vec<[f64; 3]>,
    /// Maximum observed penetration depth `max(0, -signed_gap_m)`, in metres.
    pub max_penetration_m: f64,
    /// Maximum joint coordinate shift applied by pose-only `SplitImpulse` correction.
    pub split_impulse_max_dq: f64,
    /// `true` iff Newton restitution produced positive net contact work beyond tolerance.
    pub newton_restitution_energy_anomaly: bool,
    /// Excess positive contact work [J] (`0.0` when passive).
    pub newton_restitution_excess_j: f64,
    /// Manifold migration and eviction counters.
    pub manifold: ManifoldStepSummary,
    /// Warmstart guard receipt.
    pub warmstart: WarmstartReceipt,
}

/// Complete retry-pure output of [`step_articulated_moreau_jean`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArticulatedMoreauJeanOutput {
    /// Updated joint positions at `t + dt_s`.
    pub q_after: Vec<f64>,
    /// Updated joint velocities at `t + dt_s`.
    pub qd_after: Vec<f64>,
    /// Next persistent manifold cache (input untouched).
    pub next_manifold_cache: ContactManifoldCache,
    /// Next explicit warmstart state (input untouched).
    pub next_warmstart: WarmstartState,
    /// Step audit receipt.
    pub receipt: ArticulatedMoreauJeanReceipt,
}

/// Advance a prescribed-base articulated tree by `dt_s` under persistent
/// Moreau--Jean stepping on the full `R^n x SO(3)^k x SE(3)^m` manifold using
/// exact `O(N)` Featherstone ABA inverse-mass probing.
///
/// Reuses caller-owned `art_ws` ([`ArticulatedWorkspace`]) and `contact_ws`
/// ([`FrictionalContactWorkspace`]) across smooth ABA, midpoint FK, every
/// Delassus column probe, impulse application, and split-impulse passes.
/// Covers 3-DOF normal + circular/elliptic tangential friction (`condim` 1 via
/// `mu = 0.0`, and `condim` 3); callers needing coupled torsional or rolling
/// friction cones (`condim` 4 or 6) should route through the canonical
/// [`crate::articulated::discrete_metric::step_discrete_metric_primal_into`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn step_articulated_moreau_jean<E>(
    model: &ArticulatedModel,
    base: BaseState,
    q: &[f64],
    qd: &[f64],
    generalized_force: &[f64],
    external_body_wrenches: &[GaWrench],
    gravity_world: GaVec3,
    dt_s: f64,
    config: MoreauJeanConfig,
    manifold_cache: &ContactManifoldCache,
    warmstart: &WarmstartState,
    art_ws: &mut ArticulatedWorkspace,
    contact_ws: &mut FrictionalContactWorkspace,
    mut detect_contacts: impl FnMut(&[fs_ga::Se3]) -> Result<Vec<PersistentArticulatedContact>, E>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<ArticulatedMoreauJeanOutput, MoreauJeanError<E>> {
    check_cancel(&mut cancelled)?;
    config.validate().map_err(MoreauJeanError::Invalid)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(MoreauJeanError::Invalid("dt_s must be finite and > 0"));
    }
    let nq = model.qpos_count();
    let ndof = model.dof_count();
    let nlink = model.link_count();
    if q.len() != nq
        || qd.len() != ndof
        || generalized_force.len() != ndof
        || external_body_wrenches.len() != nlink
    {
        return Err(MoreauJeanError::Invalid(
            "articulated state/force slice length mismatch",
        ));
    }

    // 1) Half-drift to q_mid on the full R^n x SO(3)^k x SE(3)^m manifold.
    let dt_first = config.theta * dt_s;
    let dt_second = (1.0 - config.theta) * dt_s;
    let mut q_mid = vec![0.0; nq];
    integrate_pos_into(model, q, qd, dt_first, &mut q_mid).map_err(MoreauJeanError::Articulated)?;

    // 2) Smooth ABA acceleration & free velocity kick.
    let fd_smooth = forward_dynamics_into(
        model,
        base,
        &q_mid,
        qd,
        generalized_force,
        gravity_world,
        external_body_wrenches,
        art_ws,
    )
    .map_err(MoreauJeanError::Articulated)?;
    let qd_free: Vec<f64> = qd
        .iter()
        .zip(fd_smooth.generalized_acceleration)
        .map(|(&v, &a)| v + dt_s * a)
        .collect();

    // 3) Midpoint FK at (q_mid, qd_free) and dynamic contact query.
    let fk = forward_kinematics_into(model, base, &q_mid, &qd_free, art_ws)
        .map_err(MoreauJeanError::Articulated)?;
    let link_poses: Vec<fs_ga::Se3> = fk.world_from_link.to_vec();
    let link_twists: Vec<fs_ga::Twist> = fk.body_twist.to_vec();

    check_cancel(&mut cancelled)?;
    let candidates = detect_contacts(&link_poses).map_err(MoreauJeanError::Detector)?;
    let nc = candidates.len();
    {
        let mut ids: Vec<u64> = candidates.iter().map(|c| c.id).collect();
        ids.sort_unstable();
        if ids.windows(2).any(|w| w[0] == w[1]) {
            return Err(MoreauJeanError::Invalid("duplicate contact id"));
        }
    }
    let max_pen_limit = config.stabilization.max_penetration_m();

    let mut frames = Vec::with_capacity(nc);
    let mut queries = Vec::with_capacity(nc);
    let mut rel_vel_free = Vec::with_capacity(nc);
    let mut max_penetration_m = 0.0_f64;
    let mut any_restitution = false;
    let mut any_anisotropic = false;

    for c in &candidates {
        check_cancel(&mut cancelled)?;
        if c.link_a >= nlink {
            return Err(MoreauJeanError::Invalid("contact link_a out of range"));
        }
        if !c.signed_gap_m.is_finite()
            || !c.activation_tolerance_m.is_finite()
            || c.activation_tolerance_m < 0.0
            || !c.restitution.is_finite()
            || !(0.0..=1.0).contains(&c.restitution)
        {
            return Err(MoreauJeanError::Invalid(
                "invalid articulated contact scalar",
            ));
        }
        if !ga_vec3_is_finite(c.point_link_a)
            || c.surface_velocity_tangent.iter().any(|v| !v.is_finite())
        {
            return Err(MoreauJeanError::Invalid(
                "non-finite articulated contact kinematics",
            ));
        }
        c.friction.validate().map_err(MoreauJeanError::Manifold)?;
        if c.signed_gap_m < -max_pen_limit {
            return Err(MoreauJeanError::ExcessivePenetration {
                contact_id: c.id,
                signed_gap_m: c.signed_gap_m,
                limit_m: max_pen_limit,
            });
        }
        if c.signed_gap_m < 0.0 {
            max_penetration_m = max_penetration_m.max(-c.signed_gap_m);
        }
        let frame = ContactFrame::from_normal_and_tangent_hint(
            ga_to_arr(c.normal_world),
            ga_to_arr(c.tangent1_world),
        )
        .map_err(MoreauJeanError::Manifold)?;

        let tw_a = link_twists[c.link_a];
        let rot_a = link_poses[c.link_a].rotation();
        let va_body = GaVec3::new(
            tw_a.linear.x + tw_a.angular.cross(c.point_link_a).x,
            tw_a.linear.y + tw_a.angular.cross(c.point_link_a).y,
            tw_a.linear.z + tw_a.angular.cross(c.point_link_a).z,
        );
        let va_w = rot_a.rotate(va_body).map_err(MoreauJeanError::Geometry)?;

        let (vb_w, local_b) = if let Some((lb, pt_b)) = c.link_b {
            if lb >= nlink || lb == c.link_a {
                return Err(MoreauJeanError::Invalid("invalid contact link_b index"));
            }
            if !ga_vec3_is_finite(pt_b) {
                return Err(MoreauJeanError::Invalid("non-finite articulated link_b point"));
            }
            let tw_b = link_twists[lb];
            let rot_b = link_poses[lb].rotation();
            let vb_body = GaVec3::new(
                tw_b.linear.x + tw_b.angular.cross(pt_b).x,
                tw_b.linear.y + tw_b.angular.cross(pt_b).y,
                tw_b.linear.z + tw_b.angular.cross(pt_b).z,
            );
            (
                rot_b.rotate(vb_body).map_err(MoreauJeanError::Geometry)?,
                ga_to_arr(pt_b),
            )
        } else {
            if !ga_vec3_is_finite(c.env_point_world) || !ga_vec3_is_finite(c.env_velocity_world) {
                return Err(MoreauJeanError::Invalid(
                    "non-finite environment contact kinematics",
                ));
            }
            (c.env_velocity_world, ga_to_arr(c.env_point_world))
        };
        let v_rel_w = [va_w.x - vb_w.x, va_w.y - vb_w.y, va_w.z - vb_w.z];
        rel_vel_free.push(frame.to_local(v_rel_w));

        if c.signed_gap_m <= c.activation_tolerance_m {
            if c.restitution > 0.0 {
                any_restitution = true;
            }
            if c.friction.isotropic_mu().is_none() {
                any_anisotropic = true;
            }
        }
        frames.push(frame);
        queries.push(WitnessQuery {
            key: c.key,
            gap: c.signed_gap_m,
            activation_tolerance: c.activation_tolerance_m,
            local_point_a: ga_to_arr(c.point_link_a),
            local_point_b: local_b,
            frame_world: frame,
            friction: c.friction,
        });
    }

    let manifold_query = manifold_cache
        .query_seeds(&queries)
        .map_err(MoreauJeanError::Manifold)?;
    let mut merged_warmstart = WarmstartState::new();
    for (i, c) in candidates.iter().enumerate() {
        if !queries[i].is_active() {
            continue;
        }
        if manifold_query.seeds[i] != [0.0; 3] {
            merged_warmstart.insert(c.id, manifold_query.seeds[i]);
        } else if let Some(explicit) = warmstart.seed_for(c.id) {
            merged_warmstart.insert(c.id, explicit);
        }
    }

    let active_idx: Vec<usize> = (0..nc).filter(|&i| queries[i].is_active()).collect();
    let na = active_idx.len();
    let d = 3 * na;
    let mut delassus = vec![0.0; d * d];
    let zero_qd = vec![0.0; ndof];
    let zero_tau = vec![0.0; ndof];
    let zero_g = GaVec3::new(0.0, 0.0, 0.0);
    let stat_base = BaseState::stationary(base.world_from_base);
    let mut probe_wrenches = vec![GaWrench::default(); nlink];

    // Exact Delassus assembly via O(N) ABA unit-impulse column probes.
    for (aj, &cj_idx) in active_idx.iter().enumerate() {
        let cj = &candidates[cj_idx];
        let axes_j = [
            frames[cj_idx].normal,
            frames[cj_idx].tangent1,
            frames[cj_idx].tangent2,
        ];
        for (b, axis_j) in axes_j.into_iter().enumerate() {
            check_cancel(&mut cancelled)?;
            for slot in &mut probe_wrenches {
                *slot = GaWrench::default();
            }
            let u_w = arr_to_ga(axis_j);
            let u_a = link_poses[cj.link_a]
                .rotation()
                .inverse()
                .rotate(u_w)
                .map_err(MoreauJeanError::Geometry)?;
            probe_wrenches[cj.link_a] = GaWrench::new(cj.point_link_a.cross(u_a), u_a);
            if let Some((lb, pt_b)) = cj.link_b {
                let u_b = link_poses[lb]
                    .rotation()
                    .inverse()
                    .rotate(u_w.scale(-1.0))
                    .map_err(MoreauJeanError::Geometry)?;
                probe_wrenches[lb] = GaWrench::new(pt_b.cross(u_b), u_b);
            }
            let fd = forward_dynamics_into(
                model,
                stat_base,
                &q_mid,
                &zero_qd,
                &zero_tau,
                zero_g,
                &probe_wrenches,
                art_ws,
            )
            .map_err(MoreauJeanError::Articulated)?;
            let col = 3 * aj + b;
            for (ai, &ci_idx) in active_idx.iter().enumerate() {
                let ci = &candidates[ci_idx];
                let aa = fd.body_acceleration[ci.link_a];
                let d_a = aa.angular.cross(ci.point_link_a);
                let va_b = GaVec3::new(
                    aa.linear.x + d_a.x,
                    aa.linear.y + d_a.y,
                    aa.linear.z + d_a.z,
                );
                let va_w = link_poses[ci.link_a]
                    .rotation()
                    .rotate(va_b)
                    .map_err(MoreauJeanError::Geometry)?;
                let vb_w = if let Some((lb, pt_b)) = ci.link_b {
                    let ab = fd.body_acceleration[lb];
                    let d_b = ab.angular.cross(pt_b);
                    let vb_b = GaVec3::new(
                        ab.linear.x + d_b.x,
                        ab.linear.y + d_b.y,
                        ab.linear.z + d_b.z,
                    );
                    link_poses[lb]
                        .rotation()
                        .rotate(vb_b)
                        .map_err(MoreauJeanError::Geometry)?
                } else {
                    GaVec3::new(0.0, 0.0, 0.0)
                };
                let dv_loc =
                    frames[ci_idx].to_local([va_w.x - vb_w.x, va_w.y - vb_w.y, va_w.z - vb_w.z]);
                for a in 0..3 {
                    delassus[(3 * ai + a) * d + col] = dv_loc[a];
                }
            }
        }
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = 0.5 * (delassus[i * d + j] + delassus[j * d + i]);
            delassus[i * d + j] = avg;
            delassus[j * d + i] = avg;
        }
    }

    let mut impulses_local = vec![[0.0; 3]; nc];
    let mut body_relative_work_j = 0.0_f64;
    let mut surface_drive_work_j = 0.0_f64;
    let mut dissipated_j = 0.0_f64;
    let mut residuals = FrictionalContactResiduals::default();
    let mut normalized_residuals = FrictionalContactResiduals::default();
    let mut ws_receipt = WarmstartReceipt {
        disposition: WarmstartDisposition::NoWarmstart,
        warm_residual_norm: 0.0,
        cold_residual_norm: 0.0,
        normalized_warm_residual: 0.0,
        skipped_factorization: true,
        newton_iterations: 0,
    };
    let mut next_warmstart = WarmstartState::new();

    if na > 0 {
        let mut baumgarte_bias_active = false;
        let mut s_cfg = config.contact;
        if config.auto_inertia_scale
            && s_cfg.inertia_scale.is_none()
            && let Some(scale) =
                mobility_inertia_scale_with_floor(&delassus, na, s_cfg.inertia_trace_floor)
        {
            s_cfg.inertia_scale = Some(scale);
        }
        if any_anisotropic {
            let mut ell = Vec::with_capacity(na);
            for &ci in &active_idx {
                let c = &candidates[ci];
                let mut rv = rel_vel_free[ci];
                rv[1] += c.surface_velocity_tangent[0];
                rv[2] += c.surface_velocity_tangent[1];
                let mu = match c.friction {
                    FrictionBound::Circular { mu } => [mu, mu],
                    FrictionBound::Elliptic { mu } => mu,
                };
                ell.push(EllipticFrictionalContact {
                    id: c.id,
                    gap: c.signed_gap_m.max(0.0),
                    activation_tolerance: c.activation_tolerance_m,
                    relative_velocity: rv,
                    normal_law: normal_velocity_law(
                        config.stabilization,
                        dt_s,
                        c.signed_gap_m,
                        c.restitution,
                        rv[0],
                        &mut baumgarte_bias_active,
                    ),
                    friction: EllipticFriction {
                        coefficients_mu: mu,
                        principal_axis: [1.0, 0.0],
                    },
                });
            }
            let out = solve_elliptic_frictional_contacts_warmstarted(
                &ell,
                &delassus,
                s_cfg,
                &merged_warmstart,
                &mut cancelled,
            )
            .map_err(|err| match err {
                EllipticFrictionalContactError::Cancelled => MoreauJeanError::Cancelled,
                EllipticFrictionalContactError::EnergyIncrease { work, allowed }
                | EllipticFrictionalContactError::Transformed {
                    error: FrictionalContactError::EnergyIncrease { work, allowed },
                    ..
                } if any_restitution => MoreauJeanError::NewtonRestitutionEnergyAnomaly {
                    excess_j: work,
                    allowed_j: allowed,
                },
                other => MoreauJeanError::EllipticContact(other),
            })?;
            ws_receipt = out.warmstart;
            next_warmstart = out.next_warmstart;
            dissipated_j = out.result.dissipated_energy;
            let er = out.result.residuals;
            residuals = FrictionalContactResiduals {
                normal_impulse_violation: er.normal_impulse_violation,
                normal_velocity_violation: er.normal_velocity_violation,
                normal_complementarity: er.normal_complementarity,
                cone_violation: er.ellipse_impulse_violation,
                sliding_impulse_residual: er.sliding_impulse_residual,
                tangential_duality_gap: er.tangential_duality_gap,
            };
            normalized_residuals = residuals.normalized(out.result.transformed.inertia_scale);
            let mut body_w = Dd::ZERO;
            let mut surf_w = Dd::ZERO;
            for (local, &ci) in active_idx.iter().enumerate() {
                let imp = out.result.impulses[local];
                impulses_local[ci] = imp;
                let sv = candidates[ci].surface_velocity_tangent;
                let mut v_after_body = out.result.relative_velocities_after[local];
                v_after_body[1] -= sv[0];
                v_after_body[2] -= sv[1];
                let v_before_body = rel_vel_free[ci];
                for a in 0..3 {
                    body_w = body_w
                        + Dd::from_f64(imp[a])
                            * Dd::from_f64(0.5 * (v_before_body[a] + v_after_body[a]));
                }
                surf_w = surf_w
                    - Dd::from_f64(imp[1]) * Dd::from_f64(sv[0])
                    - Dd::from_f64(imp[2]) * Dd::from_f64(sv[1]);
            }
            body_relative_work_j = body_w.to_f64();
            surface_drive_work_j = surf_w.to_f64();
        } else {
            let mut iso = Vec::with_capacity(na);
            let mut svels = Vec::with_capacity(na);
            let mut any_sv = false;
            for &ci in &active_idx {
                let c = &candidates[ci];
                let rv = rel_vel_free[ci];
                iso.push(FrictionalContact {
                    id: c.id,
                    gap: c.signed_gap_m.max(0.0),
                    activation_tolerance: c.activation_tolerance_m,
                    relative_velocity: rv,
                    friction_coefficient: c.friction.isotropic_mu().unwrap_or(0.0),
                    normal_law: normal_velocity_law(
                        config.stabilization,
                        dt_s,
                        c.signed_gap_m,
                        c.restitution,
                        rv[0],
                        &mut baumgarte_bias_active,
                    ),
                });
                if c.surface_velocity_tangent != [0.0; 3] {
                    any_sv = true;
                }
                svels.push(c.surface_velocity_tangent);
            }
            let resolved = resolve_single_island(
                &iso,
                any_sv.then_some(svels.as_slice()),
                &delassus,
                s_cfg,
                &merged_warmstart,
                config.warmstart,
                config.admit_audited_candidate_on_redundant_psd,
                contact_ws,
                &mut cancelled,
            )
            .map_err(|err| match err {
                FrictionalContactError::Cancelled => MoreauJeanError::Cancelled,
                FrictionalContactError::EnergyIncrease { work, allowed } if any_restitution => {
                    MoreauJeanError::NewtonRestitutionEnergyAnomaly {
                        excess_j: work,
                        allowed_j: allowed,
                    }
                }
                other => MoreauJeanError::Contact(other),
            })?;
            ws_receipt = resolved.warmstart;
            next_warmstart = resolved.next_warmstart;
            dissipated_j = resolved.dissipated_energy;
            surface_drive_work_j = resolved.surface_drive_work_j;
            body_relative_work_j = resolved.body_relative_work_j;
            residuals = resolved.residuals;
            normalized_residuals = resolved.residuals.normalized(resolved.inertia_scale);
            for (local, &ci) in active_idx.iter().enumerate() {
                impulses_local[ci] = resolved.impulses[local];
            }
        }
    }

    // Apply accumulated contact impulses via one ABA pass.
    let mut qd_after = qd_free;
    if na > 0 {
        for slot in &mut probe_wrenches {
            *slot = GaWrench::default();
        }
        for &ci in &active_idx {
            let imp_l = impulses_local[ci];
            if imp_l == [0.0; 3] {
                continue;
            }
            let c = &candidates[ci];
            let j_w = arr_to_ga(frames[ci].to_world(imp_l));
            let j_a = link_poses[c.link_a]
                .rotation()
                .inverse()
                .rotate(j_w)
                .map_err(MoreauJeanError::Geometry)?;
            let t_a = c.point_link_a.cross(j_a);
            let cur = probe_wrenches[c.link_a];
            probe_wrenches[c.link_a] = GaWrench::new(
                GaVec3::new(
                    cur.torque.x + t_a.x,
                    cur.torque.y + t_a.y,
                    cur.torque.z + t_a.z,
                ),
                GaVec3::new(
                    cur.force.x + j_a.x,
                    cur.force.y + j_a.y,
                    cur.force.z + j_a.z,
                ),
            );
            if let Some((lb, pt_b)) = c.link_b {
                let j_b = link_poses[lb]
                    .rotation()
                    .inverse()
                    .rotate(j_w.scale(-1.0))
                    .map_err(MoreauJeanError::Geometry)?;
                let t_b = pt_b.cross(j_b);
                let cb = probe_wrenches[lb];
                probe_wrenches[lb] = GaWrench::new(
                    GaVec3::new(
                        cb.torque.x + t_b.x,
                        cb.torque.y + t_b.y,
                        cb.torque.z + t_b.z,
                    ),
                    GaVec3::new(cb.force.x + j_b.x, cb.force.y + j_b.y, cb.force.z + j_b.z),
                );
            }
        }
        let fd_imp = forward_dynamics_into(
            model,
            stat_base,
            &q_mid,
            &zero_qd,
            &zero_tau,
            zero_g,
            &probe_wrenches,
            art_ws,
        )
        .map_err(MoreauJeanError::Articulated)?;
        for k in 0..ndof {
            qd_after[k] += fd_imp.generalized_acceleration[k];
        }
    }

    // Second half-drift + optional pose-only Lie-manifold split-impulse shift.
    let mut q_after = vec![0.0; nq];
    integrate_pos_into(model, &q_mid, &qd_after, dt_second, &mut q_after)
        .map_err(MoreauJeanError::Articulated)?;
    let mut split_max_dq = 0.0_f64;
    if na > 0
        && let PenetrationStabilization::SplitImpulse {
            erp,
            slop_m,
            max_correction_mps,
            ..
        } = config.stabilization
        && erp > 0.0
        && max_correction_mps > 0.0
    {
        let mut bias = vec![0.0; na];
        let mut any_bias = false;
        for (local, &ci) in active_idx.iter().enumerate() {
            let pen = -candidates[ci].signed_gap_m - slop_m;
            if pen > 0.0 {
                bias[local] = (erp * pen / dt_s).min(max_correction_mps);
                any_bias = true;
            }
        }
        if any_bias {
            let mut w_nn = vec![0.0; na * na];
            for i in 0..na {
                for j in 0..na {
                    w_nn[i * na + j] = delassus[(3 * i) * d + (3 * j)];
                }
            }
            let dp_n = solve_split_impulse_pgs(&w_nn, &bias, na);
            for slot in &mut probe_wrenches {
                *slot = GaWrench::default();
            }
            for (local, &ci) in active_idx.iter().enumerate() {
                if dp_n[local] <= 0.0 {
                    continue;
                }
                let c = &candidates[ci];
                let j_w = arr_to_ga(frames[ci].normal).scale(dp_n[local]);
                let j_a = link_poses[c.link_a]
                    .rotation()
                    .inverse()
                    .rotate(j_w)
                    .map_err(MoreauJeanError::Geometry)?;
                let t_a = c.point_link_a.cross(j_a);
                let cur = probe_wrenches[c.link_a];
                probe_wrenches[c.link_a] = GaWrench::new(
                    GaVec3::new(
                        cur.torque.x + t_a.x,
                        cur.torque.y + t_a.y,
                        cur.torque.z + t_a.z,
                    ),
                    GaVec3::new(
                        cur.force.x + j_a.x,
                        cur.force.y + j_a.y,
                        cur.force.z + j_a.z,
                    ),
                );
                if let Some((lb, pt_b)) = c.link_b {
                    let j_b = link_poses[lb]
                        .rotation()
                        .inverse()
                        .rotate(j_w.scale(-1.0))
                        .map_err(MoreauJeanError::Geometry)?;
                    let t_b = pt_b.cross(j_b);
                    let cb = probe_wrenches[lb];
                    probe_wrenches[lb] = GaWrench::new(
                        GaVec3::new(
                            cb.torque.x + t_b.x,
                            cb.torque.y + t_b.y,
                            cb.torque.z + t_b.z,
                        ),
                        GaVec3::new(cb.force.x + j_b.x, cb.force.y + j_b.y, cb.force.z + j_b.z),
                    );
                }
            }
            let fd_ps = forward_dynamics_into(
                model,
                stat_base,
                &q_mid,
                &zero_qd,
                &zero_tau,
                zero_g,
                &probe_wrenches,
                art_ws,
            )
            .map_err(MoreauJeanError::Articulated)?;
            for k in 0..ndof {
                let dq = dt_s * fd_ps.generalized_acceleration[k];
                split_max_dq = split_max_dq.max(dq.abs());
            }
            let q_before_split = q_after.clone();
            integrate_pos_into(
                model,
                &q_before_split,
                fd_ps.generalized_acceleration,
                dt_s,
                &mut q_after,
            )
            .map_err(MoreauJeanError::Articulated)?;
        }
    }

    let (next_manifold_cache, commit_receipt) = manifold_cache
        .commit_next(&queries, &impulses_local)
        .map_err(MoreauJeanError::Manifold)?;

    let net_contact_work = body_relative_work_j - surface_drive_work_j;
    let excess_j = if any_restitution && net_contact_work > 0.0 {
        net_contact_work
    } else {
        0.0
    };
    let anomaly = any_restitution && excess_j > config.restitution_anomaly_tolerance_j;

    Ok(ArticulatedMoreauJeanOutput {
        q_after,
        qd_after,
        next_manifold_cache,
        next_warmstart,
        receipt: ArticulatedMoreauJeanReceipt {
            dt_s,
            body_relative_work_j,
            surface_drive_work_j,
            dissipated_j,
            residuals,
            normalized_residuals,
            impulses_local,
            max_penetration_m,
            split_impulse_max_dq: split_max_dq,
            newton_restitution_energy_anomaly: anomaly,
            newton_restitution_excess_j: excess_j,
            manifold: ManifoldStepSummary {
                candidate_contacts: nc,
                active_contacts: na,
                exact_match_count: manifold_query.exact_match_count,
                migrated_witness_count: manifold_query.migrated_witness_count,
                clamped_tangent_count: manifold_query.clamped_tangent_count,
                new_witness_count: manifold_query.new_witness_count,
                evicted_count: commit_receipt.evicted_count,
                retained_count: commit_receipt.retained_count,
            },
            warmstart: ws_receipt,
        },
    })
}

// ============================================================================
// Painleve Paradox Classification, Contact Dissipation Partition (PO-21) & No-Claim
// ============================================================================

/// Explicit NO-CLAIM boundary for the nonsmooth Moreau--Jean contact lane:
/// begins without a classical adjoint (use smooth IPC or generalized sensitivities).
pub const MOREAU_JEAN_ADJOINT_NO_CLAIM: &str =
    "MoreauJeanNonsmoothLane/NoClassicalAdjointClaim:UseSmoothIpcOrGeneralizedSensitivity";

/// Slender rigid rod sliding on a flat frictional plane (Painleve 1895 / Genot--Brogliato 1999).
///
/// The rod leans upward into `+x/+y` at inclination `inclination_rad in (0, pi/2)` above the
/// horizontal floor with its contact tip at the origin. Negative `tip_tangent_velocity_mps < 0`
/// corresponds to sliding into the acute angle where Coulomb friction generates a jamming torque.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PainleveRodSpec {
    /// Rod mass `m > 0` [kg].
    pub mass_kg: f64,
    /// Half-length from contact tip to center of mass `l > 0` [m].
    pub half_length_m: f64,
    /// Planar rotational inertia about the center of mass `I > 0` [kg m^2]
    /// (`m * l^2 / 3` for a uniform slender rod).
    pub inertia_kg_m2: f64,
    /// Inclination angle `theta in (0, pi/2)` [rad] above the horizontal plane.
    pub inclination_rad: f64,
    /// Coulomb sliding friction coefficient `mu >= 0`.
    pub friction_coeff: f64,
    /// Downward gravitational acceleration `g >= 0` [m/s^2].
    pub gravity_mps2: f64,
    /// Angular velocity `omega` [rad/s] (positive counter-clockwise).
    pub angular_velocity_rad_s: f64,
    /// Tangential tip slip velocity `v_t` [m/s] (`< 0` into acute angle, `> 0` away, `0` incipient).
    pub tip_tangent_velocity_mps: f64,
}

/// Exact rigid-body complementarity classification for the Painleve rod contact state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PainleveClassification {
    /// Unique finite-force lift-off solution (`lambda_n = 0, a_n >= 0`).
    UniqueLiftoff {
        /// Resulting upward tip normal acceleration `a_n >= 0` [m/s^2].
        normal_accel_mps2: f64,
    },
    /// Unique persistent sliding solution (`lambda_n > 0, a_n = 0`).
    UniquePersistentSliding {
        /// Unique required normal contact force `lambda_n > 0` [N].
        normal_force_n: f64,
    },
    /// Zero-slip (`v_t == 0`) incipient/stick configuration.
    UniqueStickOrIncipient {
        /// Unconstrained normal tip acceleration `a_free` [m/s^2].
        free_normal_accel_mps2: f64,
        /// True if `mu > mu_c(theta)`, meaning negative slip would enter the Painleve regime.
        exceeds_negative_slip_painleve_mu: bool,
    },
    /// Painleve inconsistency: no finite-force rigid-body solution exists (`B <= 0, a_free < 0`).
    /// Requires a tangential impulsive jump or an explicitly calibrated compliant contact model.
    InconsistentNoFiniteForceSolution {
        /// Effective normal mobility `B <= 0` [1/kg].
        mobility_b: f64,
        /// Unconstrained normal acceleration `a_free < 0` [m/s^2].
        free_normal_accel_mps2: f64,
    },
    /// Painleve indeterminacy: multiple distinct consistent rigid-body solutions exist
    /// (both lift-off and jammed sliding satisfy Signorini--Coulomb complementarity).
    IndeterminateMultipleSolutions {
        /// Lift-off branch normal acceleration `a_n >= 0` [m/s^2].
        liftoff_accel_mps2: f64,
        /// Persistent-sliding branch normal force `lambda_n >= 0` [N].
        sliding_normal_force_n: f64,
        /// Effective normal mobility `B <= 0` [1/kg].
        mobility_b: f64,
    },
}

/// Structured Painleve paradox classification receipt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PainleveClassificationReceipt {
    /// Exact critical friction threshold `mu_c(theta)` above which negative slip triggers Painleve
    /// (`min_theta mu_c = 4/3` at `theta = atan(2)` for a uniform rod `I = m l^2 / 3`).
    pub critical_friction_mu_c: f64,
    /// Effective friction-coupled normal mobility `B` in `a_n = a_free + B * lambda_n` [1/kg].
    pub effective_normal_mobility_b: f64,
    /// Free-flight contact-point normal acceleration `a_free = -g + l sin(theta) omega^2` [m/s^2].
    pub free_normal_accel_mps2: f64,
    /// Exact existence / nonexistence / nonuniqueness classification.
    pub classification: PainleveClassification,
    /// True when rigid-body finite-force dynamics is inconsistent or nonunique and must escalate
    /// to an impulsive jump or a separately calibrated compliant model.
    pub requires_impulsive_or_compliant_resolution: bool,
}

/// Classify existence, nonexistence (inconsistency), and nonuniqueness (indeterminacy)
/// for the classical Painleve rigid rod on a frictional flat plane.
pub fn classify_painleve_rod(
    spec: &PainleveRodSpec,
) -> Result<PainleveClassificationReceipt, MoreauJeanError> {
    if !spec.mass_kg.is_finite()
        || spec.mass_kg <= 0.0
        || !spec.half_length_m.is_finite()
        || spec.half_length_m <= 0.0
        || !spec.inertia_kg_m2.is_finite()
        || spec.inertia_kg_m2 <= 0.0
        || !spec.inclination_rad.is_finite()
        || spec.inclination_rad <= 0.0
        || spec.inclination_rad >= core::f64::consts::FRAC_PI_2
        || !spec.friction_coeff.is_finite()
        || spec.friction_coeff < 0.0
        || !spec.gravity_mps2.is_finite()
        || spec.gravity_mps2 < 0.0
        || !spec.angular_velocity_rad_s.is_finite()
        || !spec.tip_tangent_velocity_mps.is_finite()
    {
        return Err(MoreauJeanError::Invalid(
            "invalid PainleveRodSpec parameters (require positive m,l,I; theta in (0,pi/2); mu,g>=0)",
        ));
    }

    let (s, c) = det::sin_cos(spec.inclination_rad);
    let inv_m = 1.0 / spec.mass_kg;
    let rot_term = (spec.half_length_m * spec.half_length_m) / spec.inertia_kg_m2;
    let b_stick = inv_m + rot_term * c * c;
    let b_couple = rot_term * s * c;
    let critical_friction_mu_c = b_stick / b_couple;
    let a_free = -spec.gravity_mps2
        + spec.half_length_m * s * spec.angular_velocity_rad_s * spec.angular_velocity_rad_s;
    if !b_stick.is_finite()
        || !b_couple.is_finite()
        || b_couple <= 0.0
        || !critical_friction_mu_c.is_finite()
        || !a_free.is_finite()
    {
        return Err(MoreauJeanError::Invalid(
            "PainleveRodSpec mobility or acceleration overflowed/underflowed",
        ));
    }

    let (b_eff, classification, escalates) = if spec.tip_tangent_velocity_mps == 0.0 {
        (
            b_stick,
            PainleveClassification::UniqueStickOrIncipient {
                free_normal_accel_mps2: a_free,
                exceeds_negative_slip_painleve_mu: spec.friction_coeff > critical_friction_mu_c,
            },
            false,
        )
    } else if spec.tip_tangent_velocity_mps > 0.0 {
        let b_pos = b_stick + spec.friction_coeff * b_couple;
        let cls = if a_free >= 0.0 {
            PainleveClassification::UniqueLiftoff {
                normal_accel_mps2: a_free,
            }
        } else {
            PainleveClassification::UniquePersistentSliding {
                normal_force_n: -a_free / b_pos,
            }
        };
        (b_pos, cls, false)
    } else {
        // Negative tip velocity (sliding into acute angle): friction jams tip into plane!
        let b_neg = b_stick - spec.friction_coeff * b_couple;
        let tol_b = 1.0e-12 * b_stick;
        let tol_a = 1.0e-12;
        if b_neg > tol_b {
            let cls = if a_free >= 0.0 {
                PainleveClassification::UniqueLiftoff {
                    normal_accel_mps2: a_free,
                }
            } else {
                PainleveClassification::UniquePersistentSliding {
                    normal_force_n: -a_free / b_neg,
                }
            };
            (b_neg, cls, false)
        } else if b_neg < -tol_b {
            if a_free < -tol_a {
                (
                    b_neg,
                    PainleveClassification::InconsistentNoFiniteForceSolution {
                        mobility_b: b_neg,
                        free_normal_accel_mps2: a_free,
                    },
                    true,
                )
            } else if a_free > tol_a {
                (
                    b_neg,
                    PainleveClassification::IndeterminateMultipleSolutions {
                        liftoff_accel_mps2: a_free,
                        sliding_normal_force_n: -a_free / b_neg,
                        mobility_b: b_neg,
                    },
                    true,
                )
            } else {
                (
                    b_neg,
                    PainleveClassification::UniqueLiftoff {
                        normal_accel_mps2: 0.0,
                    },
                    false,
                )
            }
        } else if a_free < -tol_a {
            (
                b_neg,
                PainleveClassification::InconsistentNoFiniteForceSolution {
                    mobility_b: b_neg,
                    free_normal_accel_mps2: a_free,
                },
                true,
            )
        } else if a_free > tol_a {
            (
                b_neg,
                PainleveClassification::UniqueLiftoff {
                    normal_accel_mps2: a_free,
                },
                false,
            )
        } else {
            (
                b_neg,
                PainleveClassification::IndeterminateMultipleSolutions {
                    liftoff_accel_mps2: 0.0,
                    sliding_normal_force_n: 0.0,
                    mobility_b: b_neg,
                },
                true,
            )
        }
    };

    if !b_eff.is_finite() {
        return Err(MoreauJeanError::Invalid(
            "PainleveRodSpec effective mobility overflowed",
        ));
    }
    match classification {
        PainleveClassification::UniquePersistentSliding { normal_force_n }
            if !normal_force_n.is_finite() =>
        {
            return Err(MoreauJeanError::Invalid(
                "PainleveRodSpec sliding normal force overflowed",
            ));
        }
        PainleveClassification::IndeterminateMultipleSolutions {
            sliding_normal_force_n,
            ..
        } if !sliding_normal_force_n.is_finite() => {
            return Err(MoreauJeanError::Invalid(
                "PainleveRodSpec indeterminate normal force overflowed",
            ));
        }
        _ => {}
    }

    Ok(PainleveClassificationReceipt {
        critical_friction_mu_c,
        effective_normal_mobility_b: b_eff,
        free_normal_accel_mps2: a_free,
        classification,
        requires_impulsive_or_compliant_resolution: escalates,
    })
}

/// Declared physical energy partition fractions for contact dissipation (PO-21).
///
/// Fractions must be non-negative and sum to `1.0` within `1e-12`. Only `heat_fraction`
/// exports into thermal domains; plastic/damage/surface-energy, lubricant chemistry, and
/// exported debris remain explicitly accounted so total dissipation closes identically.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactEnergyPartition {
    /// Share routed to thermal heat export (`in [0, 1]`).
    pub heat_fraction: f64,
    /// Share routed to plastic deformation, damage, and new surface energy (`in [0, 1]`).
    pub plastic_damage_surface_fraction: f64,
    /// Share routed to tribo-chemical / lubricant film dissipation (`in [0, 1]`).
    pub lubricant_chemistry_fraction: f64,
    /// Share carried away by exported wear debris (`in [0, 1]`).
    pub exported_debris_fraction: f64,
}

/// Closed First-Law contact dissipation partition receipt (PO-21).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactEnergyPartitionReceipt {
    /// Total contact dissipation partitioned [J] (`>= 0`).
    pub total_dissipation_j: f64,
    /// Thermal heat share eligible for thermal-domain intake [J].
    pub thermal_heat_export_j: f64,
    /// Plastic/damage/surface-energy share [J].
    pub plastic_damage_surface_j: f64,
    /// Lubricant chemistry share [J].
    pub lubricant_chemistry_j: f64,
    /// Exported debris share [J].
    pub exported_debris_j: f64,
    /// Exact closure residual `|total - sum(shares)|` [J].
    pub closure_residual_j: f64,
}

/// Partition non-negative contact dissipation across declared physical sinks (PO-21),
/// refusing negative energy injection or non-unit partition sums fail-closed.
pub fn partition_contact_dissipation(
    total_dissipation_j: f64,
    partition: ContactEnergyPartition,
) -> Result<ContactEnergyPartitionReceipt, MoreauJeanError> {
    if !total_dissipation_j.is_finite() || total_dissipation_j < 0.0 {
        return Err(MoreauJeanError::Invalid(
            "contact dissipation must be finite and non-negative",
        ));
    }
    let fracs = [
        partition.heat_fraction,
        partition.plastic_damage_surface_fraction,
        partition.lubricant_chemistry_fraction,
        partition.exported_debris_fraction,
    ];
    if fracs.iter().any(|f| !f.is_finite() || !(0.0..=1.0).contains(f)) {
        return Err(MoreauJeanError::Invalid(
            "contact energy partition fractions must lie in [0, 1]",
        ));
    }
    let sum_frac = fracs[0] + fracs[1] + fracs[2] + fracs[3];
    if (sum_frac - 1.0).abs() > 1.0e-12 {
        return Err(MoreauJeanError::Invalid(
            "contact energy partition fractions must sum to 1.0 within 1e-12",
        ));
    }
    let thermal_heat_export_j = total_dissipation_j * fracs[0];
    let plastic_damage_surface_j = total_dissipation_j * fracs[1];
    let lubricant_chemistry_j = total_dissipation_j * fracs[2];
    let exported_debris_j = total_dissipation_j * fracs[3];
    let sum_j = thermal_heat_export_j
        + plastic_damage_surface_j
        + lubricant_chemistry_j
        + exported_debris_j;
    let closure_residual_j = (total_dissipation_j - sum_j).abs();
    if !sum_j.is_finite() || !closure_residual_j.is_finite() {
        return Err(MoreauJeanError::Invalid(
            "contact energy partition sum overflowed",
        ));
    }
    Ok(ContactEnergyPartitionReceipt {
        total_dissipation_j,
        thermal_heat_export_j,
        plastic_damage_surface_j,
        lubricant_chemistry_j,
        exported_debris_j,
        closure_residual_j,
    })
}

/// Opt-in thin-sheet anti-tunneling scene passed to
/// [`step_rigid_moreau_jean_with_thin_sheets_cx`] (`frankensim-physika-uplift-root-0vyf4.5`).
#[derive(Clone, Copy)]
pub struct ThinSheetRecoveryScene<'a> {
    /// Convex leaves attached to dynamic bodies (`body_idx in 0..bodies.len()`).
    pub leaves: &'a [ThinSheetBodyLeaf<'a>],
    /// Static two-sided zero-thickness triangle sheets.
    pub static_sheets: &'a [StaticThinSheet<'a>],
    /// Moving kinematic two-sided thin panels sweeping across `[t, t + dt_s]`.
    pub moving_panels: &'a [MovingThinPanel<'a>],
    /// Static obstacle colliders clamping moving-panel pushes.
    pub static_obstacles: &'a [StaticObstacle<'a>],
    /// Optional per-body sleep flags entering the substep (length `0` or `bodies.len()`).
    pub sleeping_flags: &'a [bool],
    /// Recovery configuration (`gravity_world_m_s2` is bound automatically from the
    /// Moreau--Jean step's `gravity` so energy ledgers stay strictly consistent).
    pub config: ThinSheetRecoveryConfig,
}

/// Retry-pure output of [`step_rigid_moreau_jean_with_thin_sheets_cx`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigidMoreauJeanThinSheetOutput {
    /// Base Moreau--Jean output updated with post-stabilization thin-sheet recovery
    /// states and recomputed kinetic/potential energy and momentum receipts.
    pub base: RigidMoreauJeanOutput,
    /// `Estimate`-authority post-step thin-sheet recovery receipt explicitly booking
    /// `total_kinetic_delta_j` and `total_potential_delta_j`.
    pub thin_sheet: ThinSheetRecoveryReceipt,
    /// Post-step per-body sleep flags (`false` for any sleeping body woken by a moving panel).
    pub sleeping_after: Vec<bool>,
    /// Combined First-Law energy residual
    /// `source_j + gravity_kick_work_j + thin_sheet.total_kinetic_delta_j - stored_j - dissipated_j - numerical_loss_j`,
    /// closing to `<= 1e-12 J` across both static recovery and moving-panel pushes.
    pub combined_energy_residual_j: f64,
}

#[inline]
fn quat_to_rot3(q: crate::UnitQuaternion) -> [[f64; 3]; 3] {
    let c0 = q.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
    let c1 = q.rotate_body_to_world(Vec3::new(0.0, 1.0, 0.0));
    let c2 = q.rotate_body_to_world(Vec3::new(0.0, 0.0, 1.0));
    [
        [c0.x, c1.x, c2.x],
        [c0.y, c1.y, c2.y],
        [c0.z, c1.z, c2.z],
    ]
}

/// Advance a rigid multi-body system by `dt_s` under Moreau--Jean contact stepping
/// followed by opt-in post-stabilization leaf-center thin-sheet anti-tunneling
/// recovery (`frankensim-physika-uplift-root-0vyf4.5`).
///
/// Scenes with no `static_sheets` and no `moving_panels` pay zero sweep overhead.
/// Whenever thin-sheet recovery moves a body or strips closing normal velocity,
/// both `thin_sheet.total_kinetic_delta_j` and `thin_sheet.total_potential_delta_j`
/// are explicitly booked into the returned receipt so First-Law energy closure
/// (`combined_energy_residual_j`) remains `<= 1e-12 J` without hiding energy.
///
/// Strictly retry-pure: `bodies`, `manifold_cache`, and `warmstart` are never mutated.
#[allow(clippy::too_many_arguments)]
pub fn step_rigid_moreau_jean_with_thin_sheets_cx<E>(
    bodies: &[RigidBodyState],
    properties: &[MassProperties],
    wrenches: &[Wrench],
    gravity: Gravity,
    dt_s: f64,
    config: MoreauJeanConfig,
    manifold_cache: &ContactManifoldCache,
    warmstart: &WarmstartState,
    workspace: &mut FrictionalContactWorkspace,
    scene: ThinSheetRecoveryScene<'_>,
    recovery_workspace: &mut ThinSheetRecoveryWorkspace,
    detect_contacts: impl FnMut(&[Pose]) -> Result<Vec<PersistentRigidContact>, E>,
    cx: &Cx<'_>,
) -> Result<RigidMoreauJeanThinSheetOutput, MoreauJeanError<E>> {
    let nb = bodies.len();
    if !scene.sleeping_flags.is_empty() && scene.sleeping_flags.len() != nb {
        return Err(MoreauJeanError::Invalid(
            "thin-sheet sleeping_flags length must be 0 or match bodies.len()",
        ));
    }

    let mut base = step_rigid_moreau_jean_cx(
        bodies,
        properties,
        wrenches,
        gravity,
        dt_s,
        config,
        manifold_cache,
        warmstart,
        workspace,
        detect_contacts,
        cx,
    )?;

    let mut sleeping_after = if scene.sleeping_flags.is_empty() {
        vec![false; nb]
    } else {
        scene.sleeping_flags.to_vec()
    };

    // Zero-overhead fast path: scenes with no static thin sheets and no moving
    // thin panels skip leaf sweeping completely.
    if scene.static_sheets.is_empty() && scene.moving_panels.is_empty() {
        let combined_energy_residual_j = base.receipt.energy_residual_j;
        return Ok(RigidMoreauJeanThinSheetOutput {
            base,
            thin_sheet: ThinSheetRecoveryReceipt::default(),
            sleeping_after,
            combined_energy_residual_j,
        });
    }

    let mut motions = Vec::with_capacity(nb);
    for i in 0..nb {
        let start = bodies[i];
        let end = base.bodies_after[i];
        let props = properties[i];
        let v_end = end
            .center_of_mass_velocity_world(props)
            .map_err(MoreauJeanError::Dynamics)?;
        let omega_end = props.angular_velocity_body(end.angular_momentum_body());
        motions.push(ThinSheetBodyMotion {
            body_idx: i,
            com_start_m: to_arr(start.pose().position_world()),
            rot_start: quat_to_rot3(start.pose().orientation()),
            com_end_m: to_arr(end.pose().position_world()),
            rot_end: quat_to_rot3(end.pose().orientation()),
            linear_velocity_m_s: to_arr(v_end),
            angular_velocity_rad_s: to_arr(omega_end),
            mass_kg: props.mass(),
            is_sleeping: sleeping_after[i],
        });
    }

    let mut rec_cfg = scene.config;
    rec_cfg.gravity_world_m_s2 = to_arr(gravity.acceleration_world());

    let thin_sheet = recover_thin_sheet_crossings(
        &mut motions,
        scene.leaves,
        scene.static_sheets,
        scene.moving_panels,
        scene.static_obstacles,
        &rec_cfg,
        recovery_workspace,
        cx,
    )
    .map_err(|err| match err {
        ThinSheetRecoveryError::Cancelled => MoreauJeanError::Cancelled,
        other => MoreauJeanError::ThinSheetRecovery(other),
    })?;

    if thin_sheet.recoveries > 0 {
        for (i, outcome) in recovery_workspace.outcomes().iter().enumerate() {
            sleeping_after[i] = motions[i].is_sleeping;
            if !outcome.recovered {
                continue;
            }
            let cur = base.bodies_after[i];
            let new_pose = Pose::new(from_arr(motions[i].com_end_m), cur.pose().orientation())
                .map_err(MoreauJeanError::Dynamics)?;
            let new_lin_mom = from_arr(motions[i].linear_velocity_m_s).scale(properties[i].mass());
            base.bodies_after[i] =
                RigidBodyState::new(new_pose, new_lin_mom, cur.angular_momentum_body())
                    .map_err(MoreauJeanError::Dynamics)?;
        }

        let mut ke_final = Dd::ZERO;
        for (&s, &p) in base.bodies_after.iter().zip(properties) {
            let ke = s.kinetic_energy(p).map_err(MoreauJeanError::Dynamics)?;
            ke_final = ke_final + Dd::from_f64(ke);
        }
        let pe_final = total_potential_energy(&base.bodies_after, properties, gravity);
        let stored_dd = ke_final - Dd::from_f64(base.receipt.kinetic_energy_before_j);

        base.receipt.kinetic_energy_after_j = ke_final.to_f64();
        base.receipt.potential_energy_after_j = pe_final;
        base.receipt.stored_j = stored_dd.to_f64();
        base.receipt.linear_momentum_after_ns = total_linear_momentum(&base.bodies_after);
        base.receipt.angular_momentum_after_nms =
            total_angular_momentum_origin(&base.bodies_after);
    }

    let combined_energy_residual_j = (Dd::from_f64(base.receipt.source_j)
        + Dd::from_f64(base.receipt.gravity_kick_work_j)
        + Dd::from_f64(thin_sheet.total_kinetic_delta_j)
        - Dd::from_f64(base.receipt.stored_j)
        - Dd::from_f64(base.receipt.dissipated_j)
        - Dd::from_f64(base.receipt.numerical_loss_j))
    .to_f64();
    base.receipt.energy_residual_j = combined_energy_residual_j;

    Ok(RigidMoreauJeanThinSheetOutput {
        base,
        thin_sheet,
        sleeping_after,
        combined_energy_residual_j,
    })
}
