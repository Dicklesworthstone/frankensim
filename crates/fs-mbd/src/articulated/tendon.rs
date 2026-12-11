//! Fixed and spatial articulated tendons with LCA-truncated sparse Jacobians,
//! homotopic sphere/cylinder wrapping, parallel-axis multi-idler chains,
//! multi-turn hinged spools, smooth pull-only damped cables, tendon armature
//! & exact Coriolis bias, unilateral length limits, dry `frictionloss`, and
//! elasto-plastic `spring_yield` (`StateMask::PLASTIC`)
//! (bead `frankensim-mujoco-robotics-k6d9k.35`).
//!
//! References:
//! - MuJoCo 4.0.0 `a65050166` (homotopic `sidesite` circle wrap, `engine_util_misc.c:85-442`)
//! - MuJoCo 4.1.0 `30c53c3d3` (LCA-truncated sparse `ten_J`, `engine_core_smooth.c:852-872`)
//! - MuJoCo 4.1.0 `fa79308f9` & `a40c5690f` (multi-idler chains & spools, `engine_core_smooth.c:807-1086`)
//! - MuJoCo 4.1.0 `69798e647` (smooth pull-only damped cables, `engine_core_util.c:2195-2262`)
//! - MuJoCo 4.1.1 head (`mj_tendonArmature`, `mj_tendonBias`, armature-on-wrap & cross-tree guards)
//!
//! ## Determinism & Safety
//! - Strictly safe Rust (`#![forbid(unsafe_code)]`), consuming only `pub` items
//!   from `crate::articulated` and `crate::state_mask`.
//! - Zero `.mul_add` / FMA; cross-ISA deterministic transcendentals via `fs_math::det`.
//! - Zero `HashMap` / `HashSet` / `RefCell`.
//! - Zero warm heap allocations when reusing [`TendonWorkspace`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;

use fs_ga::{Se3, So3, Vec3};
use fs_math::det;

use super::discrete_metric::CrossBranchCoupling;
use super::transmission::TendonSnapshot;
use super::wrap::{
    IdlerCylinderWorld, Mat3x3, PARALLEL_AXIS_TOL, SpoolCylinderWorld, WrapChainScratch, WrapError,
    WrapGeomKind, validate_so3, wrap_chain_3d, wrap_sphere_or_cylinder,
};
use super::{
    ArticulatedError, ArticulatedModel, ArticulatedWorkspace, BaseState, JointKind, KinematicsRef,
    forward_kinematics_into,
};
use crate::state_mask::StateMask;

/// Numerical floor matching MuJoCo `mjMINVAL`.
const MIN_VAL: f64 = 1.0e-15;

/// Saturation bound `zmax` for smooth pull-only damped cables (`f64`, MuJoCo `engine_core_util.c:2227`).
pub const CABLE_ZMAX: f64 = 1.0e8;

/// Word-level header magic identifying encoded `StateMask::PLASTIC` tendon state.
pub const TENDON_PLASTIC_CODEC_VERSION: u64 = 1;

/// Typed refusal returned during tendon compilation, evaluation, or plastic codec operations.
#[derive(Debug, Clone, PartialEq)]
pub enum TendonError {
    /// Required tendon name was blank.
    EmptyName,
    /// A numeric parameter or state coordinate was `NaN` or infinite.
    NonFinite {
        /// Descriptive parameter label.
        field: &'static str,
    },
    /// A domain invariant failed (e.g. negative stiffness/damping/armature/divisor).
    InvalidParameter {
        /// Concise failure explanation.
        what: &'static str,
    },
    /// A referenced articulated link index was outside `0..model.link_count()`.
    LinkOutOfBounds {
        /// Offending link index.
        link: usize,
        /// Model link count.
        link_count: usize,
    },
    /// A fixed tendon referenced a non-scalar joint (`Fixed`, `Ball`, or `Free`).
    NonScalarFixedJoint {
        /// Offending link index.
        link: usize,
    },
    /// A fixed tendon listed the same link more than once.
    DuplicateFixedJoint {
        /// Duplicate link index.
        link: usize,
    },
    /// Spatial path grammar violation (e.g. missing endpoint site, consecutive pulleys, orphan geom).
    InvalidPath(&'static str),
    /// Wrapping geometry refusal (incl. non-parallel idler axes).
    Wrap(WrapError),
    /// Smooth pull-only damped cable specified `damping > 0` with `stiffness == 0`.
    DampedCableZeroStiffness {
        /// Tendon name.
        tendon: String,
    },
    /// Nonzero tendon `armature` specified on a spatial tendon containing geom/spool wrapping
    /// (MuJoCo 4.1.1 compile-time guard: `mj_tendonDot` requires wrap-point derivatives).
    ArmatureOnWrappingTendon {
        /// Tendon name.
        tendon: String,
    },
    /// Nonzero tendon `armature` couples independent kinematic trees under
    /// [`CrossTreeArmaturePolicy::Refuse`].
    CrossTreeArmatureCoupling {
        /// Tendon name.
        tendon: String,
        /// First kinematic tree ID.
        tree_a: usize,
        /// Second kinematic tree ID.
        tree_b: usize,
    },
    /// Multi-idler cylinder chain contained a non-parallel cylinder axis at compile time.
    NonParallelIdlerChain {
        /// Tendon name.
        tendon: String,
        /// Zero-based idler index inside the chain.
        idler_index: usize,
        /// Observed `|axis_k . axis_0|`.
        alignment: f64,
    },
    /// A spool attachment's link did not have a revolute joint parallel to the drum `z` axis.
    InvalidSpoolJoint {
        /// Tendon name.
        tendon: String,
        /// Concise explanation.
        reason: &'static str,
    },
    /// Supplied slice dimension mismatched the model or tendon bank.
    DimensionMismatch {
        /// Slice name.
        what: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Plastic state buffer encoding/decoding header or length failure.
    InvalidPlasticCodec(&'static str),
    /// Underlying articulated kinematics error.
    Kinematics(ArticulatedError),
}

impl fmt::Display for TendonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => f.write_str("tendon name must be non-empty"),
            Self::NonFinite { field } => write!(f, "tendon: non-finite `{field}`"),
            Self::InvalidParameter { what } => write!(f, "tendon: {what}"),
            Self::LinkOutOfBounds { link, link_count } => {
                write!(
                    f,
                    "tendon: link {link} out of bounds (link_count={link_count})"
                )
            }
            Self::NonScalarFixedJoint { link } => {
                write!(f, "fixed tendon: link {link} does not own a scalar joint")
            }
            Self::DuplicateFixedJoint { link } => {
                write!(f, "fixed tendon: duplicate reference to link {link}")
            }
            Self::InvalidPath(msg) => write!(f, "spatial tendon path invalid: {msg}"),
            Self::Wrap(e) => write!(f, "tendon wrap error: {e}"),
            Self::DampedCableZeroStiffness { tendon } => write!(
                f,
                "tendon `{tendon}`: pull-only damped cable requires stiffness > 0 when damping > 0"
            ),
            Self::ArmatureOnWrappingTendon { tendon } => write!(
                f,
                "tendon `{tendon}`: nonzero armature is forbidden on geom-wrapping spatial tendons"
            ),
            Self::CrossTreeArmatureCoupling {
                tendon,
                tree_a,
                tree_b,
            } => write!(
                f,
                "tendon `{tendon}`: nonzero armature couples independent trees {tree_a} and {tree_b}"
            ),
            Self::NonParallelIdlerChain {
                tendon,
                idler_index,
                alignment,
            } => write!(
                f,
                "tendon `{tendon}`: idler {idler_index} axis not parallel to chain reference (|dot|={alignment:.6})"
            ),
            Self::InvalidSpoolJoint { tendon, reason } => {
                write!(f, "tendon `{tendon}`: invalid spool joint ({reason})")
            }
            Self::DimensionMismatch {
                what,
                expected,
                actual,
            } => write!(f, "tendon `{what}` length {actual} != expected {expected}"),
            Self::InvalidPlasticCodec(msg) => write!(f, "tendon plastic codec error: {msg}"),
            Self::Kinematics(e) => write!(f, "tendon kinematics error: {e}"),
        }
    }
}

impl std::error::Error for TendonError {}

impl From<WrapError> for TendonError {
    fn from(value: WrapError) -> Self {
        Self::Wrap(value)
    }
}

impl From<ArticulatedError> for TendonError {
    fn from(value: ArticulatedError) -> Self {
        Self::Kinematics(value)
    }
}

// ---------------------------------------------------------------------------
// Declarative tendon specifications
// ---------------------------------------------------------------------------

/// Policy governing nonzero tendon `armature` spanning distinct kinematic trees.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CrossTreeArmaturePolicy {
    /// Refuse cross-tree tendon armature at compile time (strict default).
    #[default]
    Refuse,
    /// Admit cross-tree tendon armature and record explicit warning flag in
    /// [`TendonCompileReceipt::cross_tree_armature_flagged`].
    AllowAndFlag,
}

/// Rigid site attached either to world/base (`link = None`) or to an articulated link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteAttachment {
    /// Owning link index (`None` = stationary/prescribed base frame).
    pub link: Option<usize>,
    /// Site position in the owning frame's local coordinates `[m]`.
    pub local_pos: [f64; 3],
}

impl SiteAttachment {
    /// Site attached to the base/world frame at `pos`.
    #[inline]
    #[must_use]
    pub const fn world(pos: [f64; 3]) -> Self {
        Self {
            link: None,
            local_pos: pos,
        }
    }

    /// Site attached to `link` at `local_pos`.
    #[inline]
    #[must_use]
    pub const fn on_link(link: usize, local_pos: [f64; 3]) -> Self {
        Self {
            link: Some(link),
            local_pos,
        }
    }
}

/// Sphere or cylinder wrapping surface rigidly attached to world or an articulated link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrapGeomAttachment {
    /// Owning link index (`None` = base/world frame).
    pub link: Option<usize>,
    /// Geom center in the owning frame `[m]`.
    pub local_pos: [f64; 3],
    /// Row-major `SO(3)` orientation in the owning frame (local `z` column = cylinder axis).
    pub local_rot: Mat3x3,
    /// Strictly positive surface radius `[m]`.
    pub radius: f64,
    /// Wrapping surface primitive (`Sphere` or `Cylinder`).
    pub kind: WrapGeomKind,
}

impl WrapGeomAttachment {
    /// Identity 3×3 orientation helper.
    pub const IDENTITY_ROT: Mat3x3 = [
        [1.0_f64, 0.0_f64, 0.0_f64],
        [0.0_f64, 1.0_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 1.0_f64],
    ];

    /// Construct a sphere wrap surface.
    #[must_use]
    pub const fn sphere(link: Option<usize>, local_pos: [f64; 3], radius: f64) -> Self {
        Self {
            link,
            local_pos,
            local_rot: Self::IDENTITY_ROT,
            radius,
            kind: WrapGeomKind::Sphere,
        }
    }

    /// Construct a cylinder wrap surface with local orientation `local_rot` (`z` = axis).
    #[must_use]
    pub const fn cylinder(
        link: Option<usize>,
        local_pos: [f64; 3],
        local_rot: Mat3x3,
        radius: f64,
    ) -> Self {
        Self {
            link,
            local_pos,
            local_rot,
            radius,
            kind: WrapGeomKind::Cylinder,
        }
    }
}

/// Hinged multi-turn cylinder spool attached to a `Revolute` link (`a40c5690f`).
///
/// Tracks arbitrary multi-turn winding via `initial_turns_rad + (q - q0)` with
/// **zero extra state variables**.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpoolAttachment {
    /// Link index owning the revolute hinge of the spool drum.
    pub link: usize,
    /// Drum center in `link` local coordinates `[m]`.
    pub local_pos: [f64; 3],
    /// Row-major `SO(3)` orientation in `link` frame (local `z` axis parallel to hinge axis).
    pub local_rot: Mat3x3,
    /// Strictly positive drum radius `[m]`.
    pub radius: f64,
    /// Initial winding angle at `q = q0` `[rad]` (e.g. `5.0 * TAU` for 5 turns).
    pub initial_turns_rad: f64,
    /// Reference revolute hinge coordinate `q0` `[rad]`.
    pub q0: f64,
}

/// One element in a spatial tendon routing sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpatialPathItem {
    /// Routing waypoint site.
    Site(SiteAttachment),
    /// Single sphere/cylinder wrap surface or member of a parallel-axis cylinder chain.
    Geom {
        /// Wrapping geometry attachment.
        geom: WrapGeomAttachment,
        /// Optional homotopic sidesite (`||side_local|| < r` activates inside-wrap;
        /// required for every cylinder inside a multi-idler or spool+idler chain).
        side_site: Option<SiteAttachment>,
    },
    /// Multi-turn hinged cylinder spool (must follow its anchor `Site` and precede
    /// zero or more parallel-axis `Cylinder` idlers and a terminating `Site`).
    Spool(SpoolAttachment),
    /// Pulley divisor scaling subsequent segment lengths & Jacobians by `1 / divisor`.
    Pulley {
        /// Strictly positive finite mechanical-advantage divisor (e.g. `2.0` for `2:1`).
        divisor: f64,
    },
}

/// Kinematic definition of a tendon (`Fixed` joint combination or `Spatial` routed path).
#[derive(Debug, Clone, PartialEq)]
pub enum TendonKind {
    /// Linear combination of scalar joint coordinates: `L = sum_k coef_k * q_{link_k}`.
    Fixed {
        /// `(link_index, coefficient)` entries referencing scalar joints (`Revolute`/`Prismatic`/`Helical`).
        terms: Vec<(usize, f64)>,
    },
    /// 3D routed spatial tendon over sites, spheres, cylinders, multi-idler chains, spools, and pulleys.
    Spatial {
        /// Ordered path items.
        path: Vec<SpatialPathItem>,
    },
}

/// Passive spring-damper law acting along the tendon length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TendonSpringLaw {
    /// No passive spring or damper (`stiffness = 0`, `damping = 0`).
    None,
    /// Standard two-sided deadband spring `[rest_low, rest_high]` with linear viscous damper.
    TwoSided {
        /// Zero-force deadband length interval `[l_low, l_high]` `[m]` (`l_low <= l_high`).
        rest_range: [f64; 2],
        /// Nonnegative spring stiffness `[N/m]`.
        stiffness: f64,
        /// Nonnegative viscous damping `[N*s/m]`.
        damping: f64,
    },
    /// MuJoCo 4.1.0 (`69798e647`) smooth pull-only damped cable (`springlength = [0, rest_length]`).
    ///
    /// - Exact `T == 0.0` whenever `L <= rest_length + plastic_offset` (even at huge `|Ldot|`).
    /// - Smooth `C^1` velocity transition at `Ldot = 0` (`g = 2` pulling -> `T in (S, 3*S]`,
    ///   `g = 1` slackening -> `T in [0, S]`).
    /// - Refuses `damping > 0` when `stiffness == 0`.
    PullOnlyDampedCable {
        /// Unstretched cable length `L_rest` `[m]` (`>= 0`).
        rest_length: f64,
        /// Nonnegative tensile stiffness `[N/m]` (must be `> 0` if `damping > 0`).
        stiffness: f64,
        /// Nonnegative viscous damping `[N*s/m]`.
        damping: f64,
    },
}

/// Optional unilateral tendon length bounds `[min_len, max_len]` `[m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TendonLimits {
    /// Admissible length range `[min_len, max_len]` (`min_len <= max_len`).
    pub range: [f64; 2],
}

/// Optional elasto-plastic tendon yielding law (`spring_yield`, persisted under `StateMask::PLASTIC`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TendonPlasticSpec {
    /// Strictly positive elastic yield tension threshold `[N]`.
    pub yield_tension: f64,
}

/// Complete declarative specification of one tendon.
#[derive(Debug, Clone, PartialEq)]
pub struct TendonSpec {
    /// Unique tendon name.
    pub name: String,
    /// Kinematic routing definition (`Fixed` or `Spatial`).
    pub kind: TendonKind,
    /// Passive spring-damper constitutive law.
    pub spring: TendonSpringLaw,
    /// Nonnegative reflected tendon armature (`M += armature * J^T J`) `[kg]` or `[kg*m^2/rad^2]`.
    /// Must be `0.0` on any spatial tendon containing geom or spool wrapping.
    pub armature: f64,
    /// Nonnegative dry Coulomb `frictionloss` force threshold `[N]`.
    pub frictionloss: f64,
    /// Optional unilateral length limits `[m]`.
    pub limits: Option<TendonLimits>,
    /// Optional elasto-plastic `spring_yield` threshold (`StateMask::PLASTIC`).
    pub plastic: Option<TendonPlasticSpec>,
    /// Optional proportional total-actuator force clamp `[min, max]` forwarded to [`TendonSnapshot`].
    pub act_force_range: Option<[f64; 2]>,
    /// Compile-time policy when `armature > 0` couples independent kinematic trees.
    pub cross_tree_armature_policy: CrossTreeArmaturePolicy,
}

impl TendonSpec {
    /// Create a minimal fixed tendon with zero spring/damper/armature.
    #[must_use]
    pub fn fixed(name: impl Into<String>, terms: Vec<(usize, f64)>) -> Self {
        Self {
            name: name.into(),
            kind: TendonKind::Fixed { terms },
            spring: TendonSpringLaw::None,
            armature: 0.0_f64,
            frictionloss: 0.0_f64,
            limits: None,
            plastic: None,
            act_force_range: None,
            cross_tree_armature_policy: CrossTreeArmaturePolicy::Refuse,
        }
    }

    /// Create a minimal spatial tendon with zero spring/damper/armature.
    #[must_use]
    pub fn spatial(name: impl Into<String>, path: Vec<SpatialPathItem>) -> Self {
        Self {
            name: name.into(),
            kind: TendonKind::Spatial { path },
            spring: TendonSpringLaw::None,
            armature: 0.0_f64,
            frictionloss: 0.0_f64,
            limits: None,
            plastic: None,
            act_force_range: None,
            cross_tree_armature_policy: CrossTreeArmaturePolicy::Refuse,
        }
    }

    /// Return a pure kinematic clone (zero spring/damper/armature/friction/limits)
    /// suitable for kinematic equality constraints such as `EqualityConstraint::TendonPoly`.
    #[must_use]
    pub fn kinematic_only(&self) -> Self {
        Self {
            name: self.name.clone(),
            kind: self.kind.clone(),
            spring: TendonSpringLaw::None,
            armature: 0.0_f64,
            frictionloss: 0.0_f64,
            limits: None,
            plastic: None,
            act_force_range: None,
            cross_tree_armature_policy: CrossTreeArmaturePolicy::Refuse,
        }
    }

    /// Collect sorted deduplicated link indices referenced by this tendon's kinematic path.
    #[must_use]
    pub fn touched_links(&self) -> Vec<usize> {
        let mut links = Vec::new();
        let mut push = |li: usize| {
            if !links.contains(&li) {
                links.push(li);
            }
        };
        match &self.kind {
            TendonKind::Fixed { terms } => {
                for &(li, _) in terms {
                    push(li);
                }
            }
            TendonKind::Spatial { path } => {
                for item in path {
                    match item {
                        SpatialPathItem::Site(s) => {
                            if let Some(li) = s.link {
                                push(li);
                            }
                        }
                        SpatialPathItem::Geom { geom, side_site } => {
                            if let Some(li) = geom.link {
                                push(li);
                            }
                            if let Some(ss) = side_site
                                && let Some(li) = ss.link
                            {
                                push(li);
                            }
                        }
                        SpatialPathItem::Spool(sp) => push(sp.link),
                        SpatialPathItem::Pulley { .. } => {}
                    }
                }
            }
        }
        links.sort_unstable();
        links
    }
}

// ---------------------------------------------------------------------------
// Pull-only smooth damped cable constitutive evaluation (`69798e647`)
// ---------------------------------------------------------------------------

/// Evaluated scalar constitutive force & derivatives of a tendon spring-damper law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CableForceEval {
    /// Signed spring displacement `x` `[m]` (`> 0` stretched beyond upper rest length).
    pub displacement: f64,
    /// Positive pulling tension `T` `[N]` (`0.0` when slack for pull-only cables).
    pub tension: f64,
    /// Generalized tendon scalar spring force `-S` `[N]`.
    pub frc_spring: f64,
    /// Generalized tendon scalar damper force `f_d` `[N]` (`f_d * velocity <= 0`).
    pub frc_damper: f64,
    /// Generalized tendon scalar dry friction force `f_fric` `[N]` (`f_fric * velocity <= 0`).
    pub frc_friction: f64,
    /// Total passive scalar force along tendon coordinate `f_total = -T + f_fric` `[N]`
    /// (maps to generalized joint force `tau = J_t^T * f_total`).
    pub frc_total: f64,
    /// Partial derivative `dT / dL` `[N/m]` (`>= 0`).
    pub dt_dl: f64,
    /// Partial derivative `dT / dLdot` `[N*s/m]` (`>= 0`).
    pub dt_dldot: f64,
    /// Elastic potential energy `0.5 * k * x^2` `[J]`.
    pub potential_j: f64,
    /// `true` when in the slack / zero-force deadband region.
    pub is_slack: bool,
}

/// Evaluate MuJoCo 4.1.0's smooth pull-only damped cable (`69798e647`,
/// `engine_core_util.c:2195-2261`) with cancellation-free slackening branch.
///
/// Guarantees:
/// - Exact `tension == 0.0` for `length <= rest_length` at any finite velocity.
/// - `0.0 <= tension <= 3.0 * S` for all `length > rest_length`.
/// - `C^1` smoothness across `velocity = 0.0` (`dT/dLdot = damping` on both sides).
/// - Strictly dissipative damper force (`frc_damper * velocity <= 0.0`).
#[must_use]
pub fn eval_pull_only_damped_cable(
    length: f64,
    velocity: f64,
    rest_length: f64,
    stiffness: f64,
    damping: f64,
) -> CableForceEval {
    let x = length - rest_length;
    if !(x > 0.0_f64) || !(stiffness > 0.0_f64) {
        return CableForceEval {
            displacement: 0.0_f64,
            tension: 0.0_f64,
            frc_spring: 0.0_f64,
            frc_damper: 0.0_f64,
            frc_friction: 0.0_f64,
            frc_total: 0.0_f64,
            dt_dl: 0.0_f64,
            dt_dldot: 0.0_f64,
            potential_j: 0.0_f64,
            is_slack: true,
        };
    }
    let s = stiffness * x;
    let d = if damping > 0.0_f64 {
        damping * velocity
    } else {
        0.0_f64
    };
    let g = if d > 0.0_f64 { 2.0_f64 } else { 1.0_f64 };
    let ds = d / s;
    let (tension, t_s, t_d, fd) = if ds.abs() < CABLE_ZMAX * g {
        let z = ds / g;
        let r2 = 1.0_f64 / (1.0_f64 + z * z);
        let r = det::sqrt(r2);
        let u = z * r;
        if d > 0.0_f64 {
            let ts = 1.0_f64 + 2.0_f64 * (u * u * u);
            let t = s * (1.0_f64 + 2.0_f64 * u);
            let fd_val = (-d * r).max(-2.0_f64 * s);
            (t, ts, r2 * r, fd_val)
        } else {
            // Cancellation-free 1 + u = r^2 / (1 - u) for u <= 0.
            let a = r2 / (1.0_f64 - u);
            let ts = a * ((1.0_f64 - u) + u * u);
            let t = s * a;
            let fd_val = if d < 0.0_f64 {
                (-d * r).min(s)
            } else {
                0.0_f64
            };
            (t, ts, r2 * r, fd_val)
        }
    } else if d > 0.0_f64 {
        (3.0_f64 * s, 3.0_f64, 0.0_f64, -2.0_f64 * s)
    } else {
        (0.0_f64, 0.0_f64, 0.0_f64, s)
    };

    CableForceEval {
        displacement: x,
        tension,
        frc_spring: -s,
        frc_damper: fd,
        frc_friction: 0.0_f64,
        frc_total: -tension,
        dt_dl: t_s * stiffness,
        dt_dldot: t_d * damping,
        potential_j: 0.5_f64 * stiffness * x * x,
        is_slack: false,
    }
}

/// Evaluate generalized spring-damper + dry `frictionloss` law with optional
/// plastic rest-length offset `plastic_offset`.
#[must_use]
pub fn eval_tendon_force_law(
    spring: TendonSpringLaw,
    frictionloss: f64,
    length: f64,
    velocity: f64,
    plastic_offset: f64,
) -> CableForceEval {
    let mut ev = match spring {
        TendonSpringLaw::None => CableForceEval {
            displacement: 0.0_f64,
            tension: 0.0_f64,
            frc_spring: 0.0_f64,
            frc_damper: 0.0_f64,
            frc_friction: 0.0_f64,
            frc_total: 0.0_f64,
            dt_dl: 0.0_f64,
            dt_dldot: 0.0_f64,
            potential_j: 0.0_f64,
            is_slack: true,
        },
        TendonSpringLaw::TwoSided {
            rest_range,
            stiffness,
            damping,
        } => {
            let lo = rest_range[0] + plastic_offset;
            let hi = rest_range[1] + plastic_offset;
            let (x, k_eff, slack) = if length > hi {
                (length - hi, stiffness, false)
            } else if length < lo {
                (length - lo, stiffness, false)
            } else {
                (0.0_f64, 0.0_f64, true)
            };
            let fs = -stiffness * x;
            let fd = -damping * velocity;
            let total = fs + fd;
            CableForceEval {
                displacement: x,
                tension: -total,
                frc_spring: fs,
                frc_damper: fd,
                frc_friction: 0.0_f64,
                frc_total: total,
                dt_dl: k_eff,
                dt_dldot: damping,
                potential_j: 0.5_f64 * stiffness * x * x,
                is_slack: slack,
            }
        }
        TendonSpringLaw::PullOnlyDampedCable {
            rest_length,
            stiffness,
            damping,
        } => eval_pull_only_damped_cable(
            length,
            velocity,
            rest_length + plastic_offset,
            stiffness,
            damping,
        ),
    };

    if frictionloss > 0.0_f64 && velocity.abs() > MIN_VAL {
        let sign = if velocity > 0.0_f64 {
            1.0_f64
        } else {
            -1.0_f64
        };
        ev.frc_friction = -frictionloss * sign;
        ev.frc_total += ev.frc_friction;
    }
    ev
}

/// Update elasto-plastic rest-length elongation `plastic_offset` under
/// `spring_yield` return-mapping, returning `(delta_plastic_m, dissipated_j >= 0)`.
#[must_use]
pub fn update_plastic_yield(
    spring: TendonSpringLaw,
    plastic: TendonPlasticSpec,
    length: f64,
    plastic_offset: &mut f64,
) -> (f64, f64) {
    let sy = plastic.yield_tension;
    match spring {
        TendonSpringLaw::None => (0.0_f64, 0.0_f64),
        TendonSpringLaw::PullOnlyDampedCable {
            rest_length,
            stiffness,
            ..
        } => {
            if stiffness <= 0.0_f64 {
                return (0.0_f64, 0.0_f64);
            }
            let x = length - (rest_length + *plastic_offset);
            let s_trial = stiffness * x;
            if s_trial > sy {
                let dl = (s_trial - sy) / stiffness;
                *plastic_offset += dl;
                (dl, sy * dl)
            } else {
                (0.0_f64, 0.0_f64)
            }
        }
        TendonSpringLaw::TwoSided {
            rest_range,
            stiffness,
            ..
        } => {
            if stiffness <= 0.0_f64 {
                return (0.0_f64, 0.0_f64);
            }
            let lo = rest_range[0] + *plastic_offset;
            let hi = rest_range[1] + *plastic_offset;
            let x = if length > hi {
                length - hi
            } else if length < lo {
                length - lo
            } else {
                0.0_f64
            };
            let s_trial = stiffness * x;
            if s_trial.abs() > sy {
                let excess = s_trial.abs() - sy;
                let sgn = if s_trial > 0.0_f64 { 1.0_f64 } else { -1.0_f64 };
                let dl = sgn * (excess / stiffness);
                *plastic_offset += dl;
                (dl, sy * dl.abs())
            } else {
                (0.0_f64, 0.0_f64)
            }
        }
    }
}

/// Encode tendon plastic offsets into `u64` words tagged with [`StateMask::PLASTIC`].
pub fn encode_plastic_state(offsets: &[f64], out_words: &mut Vec<u64>) {
    out_words.clear();
    out_words.reserve(3 + offsets.len());
    out_words.push(TENDON_PLASTIC_CODEC_VERSION);
    out_words.push(u64::from(StateMask::PLASTIC.bits()));
    out_words.push(offsets.len() as u64);
    for &v in offsets {
        out_words.push(v.to_bits());
    }
}

/// Decode tendon plastic offsets tagged with [`StateMask::PLASTIC`] into `out`.
pub fn decode_plastic_state(words: &[u64], out: &mut [f64]) -> Result<(), TendonError> {
    if words.len() < 3 {
        return Err(TendonError::InvalidPlasticCodec("truncated header"));
    }
    if words[0] != TENDON_PLASTIC_CODEC_VERSION {
        return Err(TendonError::InvalidPlasticCodec(
            "unsupported codec version",
        ));
    }
    if words[1] != u64::from(StateMask::PLASTIC.bits()) {
        return Err(TendonError::InvalidPlasticCodec(
            "missing StateMask::PLASTIC tag",
        ));
    }
    let count = usize::try_from(words[2])
        .map_err(|_| TendonError::InvalidPlasticCodec("payload length overflow"))?;
    if words.len() - 3 != count {
        return Err(TendonError::InvalidPlasticCodec("payload length mismatch"));
    }
    if out.len() != count {
        return Err(TendonError::DimensionMismatch {
            what: "plastic_offsets",
            expected: count,
            actual: out.len(),
        });
    }
    for (dst, &bits) in out.iter_mut().zip(words[3..].iter()) {
        let val = f64::from_bits(bits);
        if !val.is_finite() {
            return Err(TendonError::NonFinite {
                field: "plastic_offset",
            });
        }
        *dst = val;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// LCA helper (MuJoCo 4.1.0 `30c53c3d3`)
// ---------------------------------------------------------------------------

/// Compute the lowest common ancestor (LCA) link of `link_a` and `link_b` in
/// `model` (`None` represents the shared world/base root or disjoint trees).
///
/// Works for arbitrary multi-tree forests with zero heap allocations.
#[must_use]
pub fn lowest_common_ancestor(
    model: &ArticulatedModel,
    link_a: Option<usize>,
    link_b: Option<usize>,
) -> Option<usize> {
    let (mut a, mut b) = (link_a?, link_b?);
    if a == b {
        return Some(a);
    }
    if model.tree_id(a) != model.tree_id(b) {
        return None;
    }
    let links = model.links();
    // Compute depths via parent links (O(depth), zero allocation).
    let depth_of = |mut cur: usize| -> usize {
        let mut d = 0usize;
        while let Some(p) = links[cur].parent() {
            cur = p;
            d += 1;
        }
        d
    };
    let mut da = depth_of(a);
    let mut db = depth_of(b);
    while da > db {
        a = links[a].parent()?;
        da -= 1;
    }
    while db > da {
        b = links[b].parent()?;
        db -= 1;
    }
    while a != b {
        a = links[a].parent()?;
        b = links[b].parent()?;
    }
    Some(a)
}

// ---------------------------------------------------------------------------
// Compiled tendon & compile-time diagnostics
// ---------------------------------------------------------------------------

/// Diagnostic summary returned when compiling a [`TendonSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TendonCompileReceipt {
    /// Tendon name.
    pub name: String,
    /// `true` if the tendon is spatial and contains any sphere, cylinder, or spool wrap.
    pub has_wrapping: bool,
    /// `true` if the tendon touches links belonging to two or more independent kinematic trees.
    pub is_cross_tree: bool,
    /// `true` if `armature > 0` couples independent trees under [`CrossTreeArmaturePolicy::AllowAndFlag`].
    pub cross_tree_armature_flagged: bool,
    /// Sorted distinct kinematic tree IDs touched by this tendon.
    pub touched_trees: Vec<usize>,
    /// Maximum idler cylinder count inside any single chain segment.
    pub max_chain_idlers: usize,
    /// `1` if `plastic` (`StateMask::PLASTIC`) is enabled, otherwise `0`.
    pub plastic_slots: usize,
}

#[derive(Debug, Clone)]
enum CompiledSpatialChunk {
    Straight {
        site0: SiteAttachment,
        site1: SiteAttachment,
        divisor: f64,
    },
    SingleWrap {
        site0: SiteAttachment,
        geom: WrapGeomAttachment,
        side_site: Option<SiteAttachment>,
        site1: SiteAttachment,
        divisor: f64,
    },
    Chain {
        site0: SiteAttachment,
        spool: Option<SpoolAttachment>,
        idlers: Vec<(WrapGeomAttachment, SiteAttachment)>,
        site1: SiteAttachment,
        divisor: f64,
    },
}

#[derive(Debug, Clone)]
enum CompiledKind {
    Fixed {
        /// Sorted by ascending `dof_index`: `(qpos_adr, dof_index, coef)`.
        terms: Vec<(usize, usize, f64)>,
    },
    Spatial {
        chunks: Vec<CompiledSpatialChunk>,
    },
}

/// Validated, pre-parsed tendon ready for zero-allocation evaluation.
#[derive(Debug, Clone)]
pub struct CompiledTendon {
    spec: TendonSpec,
    kind: CompiledKind,
    receipt: TendonCompileReceipt,
}

impl CompiledTendon {
    /// Validate and compile `spec` against `model` (checking path grammar,
    /// pull-only cable stiffness, armature-on-wrap prohibition, cross-tree
    /// armature policy, spool revolute hinge alignment, and parallel-axis
    /// multi-idler chains at `model.neutral_qpos()`).
    #[allow(clippy::too_many_lines)]
    pub fn compile(model: &ArticulatedModel, spec: TendonSpec) -> Result<Self, TendonError> {
        if spec.name.trim().is_empty() {
            return Err(TendonError::EmptyName);
        }
        if !spec.armature.is_finite() {
            return Err(TendonError::NonFinite { field: "armature" });
        }
        if spec.armature < 0.0_f64 {
            return Err(TendonError::InvalidParameter {
                what: "tendon armature must be >= 0",
            });
        }
        if !spec.frictionloss.is_finite() {
            return Err(TendonError::NonFinite {
                field: "frictionloss",
            });
        }
        if spec.frictionloss < 0.0_f64 {
            return Err(TendonError::InvalidParameter {
                what: "tendon frictionloss must be >= 0",
            });
        }
        if let Some(lim) = spec.limits {
            if !(lim.range[0].is_finite() && lim.range[1].is_finite()) {
                return Err(TendonError::NonFinite {
                    field: "limits.range",
                });
            }
            if lim.range[0] > lim.range[1] {
                return Err(TendonError::InvalidParameter {
                    what: "tendon limits min must be <= max",
                });
            }
        }
        if let Some(pl) = spec.plastic {
            if !pl.yield_tension.is_finite() {
                return Err(TendonError::NonFinite {
                    field: "plastic.yield_tension",
                });
            }
            if pl.yield_tension <= 0.0_f64 {
                return Err(TendonError::InvalidParameter {
                    what: "plastic yield_tension must be > 0",
                });
            }
        }
        if let Some(r) = spec.act_force_range {
            if !(r[0].is_finite() && r[1].is_finite()) {
                return Err(TendonError::NonFinite {
                    field: "act_force_range",
                });
            }
            if r[0] > r[1] {
                return Err(TendonError::InvalidParameter {
                    what: "act_force_range min must be <= max",
                });
            }
        }

        // Validate spring-damper law (incl. MuJoCo 4.1.0 pull-only cable zero-stiffness refusal).
        match spec.spring {
            TendonSpringLaw::None => {}
            TendonSpringLaw::TwoSided {
                rest_range,
                stiffness,
                damping,
            } => {
                if !(rest_range[0].is_finite()
                    && rest_range[1].is_finite()
                    && stiffness.is_finite()
                    && damping.is_finite())
                {
                    return Err(TendonError::NonFinite { field: "spring" });
                }
                if rest_range[0] > rest_range[1] {
                    return Err(TendonError::InvalidParameter {
                        what: "spring rest_range[0] must be <= rest_range[1]",
                    });
                }
                if stiffness < 0.0_f64 || damping < 0.0_f64 {
                    return Err(TendonError::InvalidParameter {
                        what: "spring stiffness and damping must be >= 0",
                    });
                }
            }
            TendonSpringLaw::PullOnlyDampedCable {
                rest_length,
                stiffness,
                damping,
            } => {
                if !(rest_length.is_finite() && stiffness.is_finite() && damping.is_finite()) {
                    return Err(TendonError::NonFinite { field: "spring" });
                }
                if rest_length < 0.0_f64 || stiffness < 0.0_f64 || damping < 0.0_f64 {
                    return Err(TendonError::InvalidParameter {
                        what: "cable rest_length, stiffness, and damping must be >= 0",
                    });
                }
                if damping > 0.0_f64 && stiffness == 0.0_f64 {
                    return Err(TendonError::DampedCableZeroStiffness {
                        tendon: spec.name.clone(),
                    });
                }
            }
        }

        let nlinks = model.link_count();
        let mut touched_trees: Vec<usize> = Vec::new();
        let mut record_link = |link: Option<usize>| -> Result<(), TendonError> {
            if let Some(li) = link {
                if li >= nlinks {
                    return Err(TendonError::LinkOutOfBounds {
                        link: li,
                        link_count: nlinks,
                    });
                }
                if let Some(tid) = model.tree_id(li)
                    && !touched_trees.contains(&tid)
                {
                    touched_trees.push(tid);
                }
            }
            Ok(())
        };

        let (compiled_kind, has_wrapping, max_chain_idlers) = match &spec.kind {
            TendonKind::Fixed { terms } => {
                if terms.is_empty() {
                    return Err(TendonError::InvalidParameter {
                        what: "fixed tendon requires at least one joint term",
                    });
                }
                let mut seen_links: Vec<usize> = Vec::with_capacity(terms.len());
                let mut out_terms = Vec::with_capacity(terms.len());
                for &(li, coef) in terms {
                    if !coef.is_finite() {
                        return Err(TendonError::NonFinite {
                            field: "fixed.coef",
                        });
                    }
                    record_link(Some(li))?;
                    if seen_links.contains(&li) {
                        return Err(TendonError::DuplicateFixedJoint { link: li });
                    }
                    seen_links.push(li);
                    let jm = model.links()[li].joint();
                    if !jm.is_scalar() {
                        return Err(TendonError::NonScalarFixedJoint { link: li });
                    }
                    let qadr = model
                        .qpos_adr(li)
                        .ok_or(TendonError::NonScalarFixedJoint { link: li })?;
                    let dadr = model
                        .dof_index(li)
                        .ok_or(TendonError::NonScalarFixedJoint { link: li })?;
                    out_terms.push((qadr, dadr, coef));
                }
                out_terms.sort_unstable_by_key(|&(_, d, _)| d);
                (CompiledKind::Fixed { terms: out_terms }, false, 0usize)
            }
            TendonKind::Spatial { path } => {
                let (chunks, wraps, max_idl) =
                    compile_spatial_path(model, &spec.name, path, &mut record_link)?;
                (CompiledKind::Spatial { chunks }, wraps, max_idl)
            }
        };

        touched_trees.sort_unstable();
        let is_cross_tree = touched_trees.len() > 1;

        // Compile-time guard #1 (MuJoCo 4.1.1): refuse nonzero armature on geom-wrapping tendon.
        if spec.armature > 0.0_f64 && has_wrapping {
            return Err(TendonError::ArmatureOnWrappingTendon { tendon: spec.name });
        }

        // Compile-time guard #2: refuse or flag cross-tree tendon armature coupling.
        let mut cross_tree_flagged = false;
        if spec.armature > 0.0_f64 && is_cross_tree {
            match spec.cross_tree_armature_policy {
                CrossTreeArmaturePolicy::Refuse => {
                    return Err(TendonError::CrossTreeArmatureCoupling {
                        tendon: spec.name,
                        tree_a: touched_trees[0],
                        tree_b: touched_trees[1],
                    });
                }
                CrossTreeArmaturePolicy::AllowAndFlag => {
                    cross_tree_flagged = true;
                }
            }
        }

        let receipt = TendonCompileReceipt {
            name: spec.name.clone(),
            has_wrapping,
            is_cross_tree,
            cross_tree_armature_flagged: cross_tree_flagged,
            touched_trees,
            max_chain_idlers,
            plastic_slots: usize::from(spec.plastic.is_some()),
        };

        Ok(Self {
            spec,
            kind: compiled_kind,
            receipt,
        })
    }

    /// Borrow the original validated [`TendonSpec`].
    #[inline]
    #[must_use]
    pub const fn spec(&self) -> &TendonSpec {
        &self.spec
    }

    /// Borrow the compile-time diagnostic receipt.
    #[inline]
    #[must_use]
    pub const fn receipt(&self) -> &TendonCompileReceipt {
        &self.receipt
    }
}

#[allow(clippy::too_many_lines)]
fn compile_spatial_path(
    model: &ArticulatedModel,
    tendon_name: &str,
    path: &[SpatialPathItem],
    record_link: &mut impl FnMut(Option<usize>) -> Result<(), TendonError>,
) -> Result<(Vec<CompiledSpatialChunk>, bool, usize), TendonError> {
    if path.len() < 2 {
        return Err(TendonError::InvalidPath(
            "spatial tendon path requires at least 2 sites",
        ));
    }
    let mut chunks = Vec::new();
    let mut has_wrapping = false;
    let mut max_chain_idlers = 0usize;
    let mut divisor = 1.0_f64;
    let mut idx = 0usize;

    // Validate neutral-pose parallel cylinder axes when chains/spools exist.
    let mut neutral_kin_cache: Option<Vec<Se3>> = None;

    while idx < path.len() {
        if let SpatialPathItem::Pulley { divisor: div } = path[idx] {
            if !div.is_finite() {
                return Err(TendonError::NonFinite {
                    field: "pulley.divisor",
                });
            }
            if div <= 0.0_f64 {
                return Err(TendonError::InvalidParameter {
                    what: "pulley divisor must be > 0",
                });
            }
            divisor = div;
            idx += 1;
            continue;
        }
        let SpatialPathItem::Site(site0) = path[idx] else {
            return Err(TendonError::InvalidPath(
                "each spatial branch segment must begin with a Site",
            ));
        };
        validate_vec3(site0.local_pos, "site.local_pos")?;
        record_link(site0.link)?;

        if idx + 1 >= path.len() {
            break;
        }
        if matches!(path[idx + 1], SpatialPathItem::Pulley { .. }) {
            // End of current pulley branch; advance to pulley item.
            idx += 1;
            continue;
        }

        match path[idx + 1] {
            SpatialPathItem::Site(site1) => {
                validate_vec3(site1.local_pos, "site.local_pos")?;
                record_link(site1.link)?;
                chunks.push(CompiledSpatialChunk::Straight {
                    site0,
                    site1,
                    divisor,
                });
                idx += 1;
            }
            SpatialPathItem::Spool(spool) => {
                has_wrapping = true;
                validate_spool(model, tendon_name, &spool)?;
                record_link(Some(spool.link))?;
                let mut cursor = idx + 2;
                let mut idlers = Vec::new();
                while cursor < path.len()
                    && let SpatialPathItem::Geom { geom, side_site } = path[cursor]
                {
                    if geom.kind != WrapGeomKind::Cylinder {
                        return Err(TendonError::InvalidPath(
                            "spool chains may only contain Cylinder idlers",
                        ));
                    }
                    let side = side_site.ok_or(TendonError::InvalidPath(
                        "every cylinder in a spool chain requires a side_site",
                    ))?;
                    validate_wrap_geom(&geom)?;
                    validate_vec3(side.local_pos, "side_site.local_pos")?;
                    record_link(geom.link)?;
                    record_link(side.link)?;
                    idlers.push((geom, side));
                    cursor += 1;
                }
                let Some(SpatialPathItem::Site(site1)) = path.get(cursor).copied() else {
                    return Err(TendonError::InvalidPath(
                        "spool/idler chain must terminate with a Site",
                    ));
                };
                validate_vec3(site1.local_pos, "site.local_pos")?;
                record_link(site1.link)?;
                max_chain_idlers = max_chain_idlers.max(idlers.len());

                if !idlers.is_empty() {
                    let poses = get_neutral_poses(model, &mut neutral_kin_cache)?;
                    let ref_rot = world_rot_of(poses, Some(spool.link), &spool.local_rot)?;
                    let ref_z = [ref_rot[0][2], ref_rot[1][2], ref_rot[2][2]];
                    check_chain_parallel_neutral(tendon_name, poses, ref_z, &idlers)?;
                }

                chunks.push(CompiledSpatialChunk::Chain {
                    site0,
                    spool: Some(spool),
                    idlers,
                    site1,
                    divisor,
                });
                idx = cursor;
            }
            SpatialPathItem::Geom { geom, side_site } => {
                has_wrapping = true;
                validate_wrap_geom(&geom)?;
                record_link(geom.link)?;
                if let Some(ss) = side_site {
                    validate_vec3(ss.local_pos, "side_site.local_pos")?;
                    record_link(ss.link)?;
                }
                if matches!(path.get(idx + 2), Some(SpatialPathItem::Geom { .. })) {
                    // Consecutive multi-idler cylinder chain.
                    if geom.kind != WrapGeomKind::Cylinder {
                        return Err(TendonError::InvalidPath(
                            "multi-idler chain may only contain Cylinder geoms",
                        ));
                    }
                    let first_side = side_site.ok_or(TendonError::InvalidPath(
                        "every cylinder in a multi-idler chain requires a side_site",
                    ))?;
                    let mut idlers = vec![(geom, first_side)];
                    let mut cursor = idx + 2;
                    while cursor < path.len()
                        && let SpatialPathItem::Geom {
                            geom: g_next,
                            side_site: s_next,
                        } = path[cursor]
                    {
                        if g_next.kind != WrapGeomKind::Cylinder {
                            return Err(TendonError::InvalidPath(
                                "multi-idler chain may only contain Cylinder geoms",
                            ));
                        }
                        let ss = s_next.ok_or(TendonError::InvalidPath(
                            "every cylinder in a multi-idler chain requires a side_site",
                        ))?;
                        validate_wrap_geom(&g_next)?;
                        validate_vec3(ss.local_pos, "side_site.local_pos")?;
                        record_link(g_next.link)?;
                        record_link(ss.link)?;
                        idlers.push((g_next, ss));
                        cursor += 1;
                    }
                    let Some(SpatialPathItem::Site(site1)) = path.get(cursor).copied() else {
                        return Err(TendonError::InvalidPath(
                            "multi-idler chain must terminate with a Site",
                        ));
                    };
                    validate_vec3(site1.local_pos, "site.local_pos")?;
                    record_link(site1.link)?;
                    max_chain_idlers = max_chain_idlers.max(idlers.len());

                    let poses = get_neutral_poses(model, &mut neutral_kin_cache)?;
                    let ref_rot = world_rot_of(poses, idlers[0].0.link, &idlers[0].0.local_rot)?;
                    let ref_z = [ref_rot[0][2], ref_rot[1][2], ref_rot[2][2]];
                    check_chain_parallel_neutral(tendon_name, poses, ref_z, &idlers)?;

                    chunks.push(CompiledSpatialChunk::Chain {
                        site0,
                        spool: None,
                        idlers,
                        site1,
                        divisor,
                    });
                    idx = cursor;
                } else {
                    let Some(SpatialPathItem::Site(site1)) = path.get(idx + 2).copied() else {
                        return Err(TendonError::InvalidPath(
                            "wrapping Geom must be followed by a Site (or Cylinder chain)",
                        ));
                    };
                    validate_vec3(site1.local_pos, "site.local_pos")?;
                    record_link(site1.link)?;
                    chunks.push(CompiledSpatialChunk::SingleWrap {
                        site0,
                        geom,
                        side_site,
                        site1,
                        divisor,
                    });
                    idx += 2;
                }
            }
            SpatialPathItem::Pulley { .. } => unreachable!(),
        }
    }

    if chunks.is_empty() {
        return Err(TendonError::InvalidPath(
            "spatial tendon produced zero segments",
        ));
    }
    Ok((chunks, has_wrapping, max_chain_idlers))
}

fn validate_wrap_geom(g: &WrapGeomAttachment) -> Result<(), TendonError> {
    validate_vec3(g.local_pos, "geom.local_pos")?;
    validate_so3(&g.local_rot, "geom.local_rot")?;
    if !g.radius.is_finite() {
        return Err(TendonError::NonFinite {
            field: "geom.radius",
        });
    }
    if g.radius <= 0.0_f64 {
        return Err(TendonError::InvalidParameter {
            what: "wrap geom radius must be > 0",
        });
    }
    Ok(())
}

fn validate_spool(
    model: &ArticulatedModel,
    tendon_name: &str,
    sp: &SpoolAttachment,
) -> Result<(), TendonError> {
    if sp.link >= model.link_count() {
        return Err(TendonError::LinkOutOfBounds {
            link: sp.link,
            link_count: model.link_count(),
        });
    }
    validate_vec3(sp.local_pos, "spool.local_pos")?;
    validate_so3(&sp.local_rot, "spool.local_rot")?;
    if !(sp.radius.is_finite() && sp.initial_turns_rad.is_finite() && sp.q0.is_finite()) {
        return Err(TendonError::NonFinite { field: "spool" });
    }
    if sp.radius <= 0.0_f64 {
        return Err(TendonError::InvalidParameter {
            what: "spool radius must be > 0",
        });
    }
    let jm = model.links()[sp.link].joint();
    if jm.kind() != JointKind::Revolute {
        return Err(TendonError::InvalidSpoolJoint {
            tendon: tendon_name.to_owned(),
            reason: "spool link must have a Revolute joint",
        });
    }
    let axis = jm.motion_subspace().angular;
    let ax = normalize3([axis.x, axis.y, axis.z]);
    let drum_z = [sp.local_rot[0][2], sp.local_rot[1][2], sp.local_rot[2][2]];
    let align = dot3(ax, drum_z).abs();
    if 1.0_f64 - align > PARALLEL_AXIS_TOL {
        return Err(TendonError::InvalidSpoolJoint {
            tendon: tendon_name.to_owned(),
            reason: "revolute hinge axis must be parallel to spool cylinder z axis",
        });
    }
    Ok(())
}

fn get_neutral_poses<'a>(
    model: &ArticulatedModel,
    cache: &'a mut Option<Vec<Se3>>,
) -> Result<&'a [Se3], TendonError> {
    if cache.is_none() {
        let q0 = model.neutral_qpos();
        let v0 = vec![0.0_f64; model.dof_count()];
        let mut ws = ArticulatedWorkspace::new(model);
        let kin = forward_kinematics_into(
            model,
            BaseState::stationary(Se3::identity()),
            &q0,
            &v0,
            &mut ws,
        )?;
        *cache = Some(kin.world_from_link.to_vec());
    }
    Ok(cache.as_deref().unwrap())
}

fn check_chain_parallel_neutral(
    tendon_name: &str,
    poses: &[Se3],
    ref_z: [f64; 3],
    idlers: &[(WrapGeomAttachment, SiteAttachment)],
) -> Result<(), TendonError> {
    for (k, (g, _)) in idlers.iter().enumerate() {
        let rk = world_rot_of(poses, g.link, &g.local_rot)?;
        let zk = [rk[0][2], rk[1][2], rk[2][2]];
        let align = dot3(ref_z, zk).abs();
        if 1.0_f64 - align > PARALLEL_AXIS_TOL {
            return Err(TendonError::NonParallelIdlerChain {
                tendon: tendon_name.to_owned(),
                idler_index: k,
                alignment: align,
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-allocation evaluation workspace & receipts
// ---------------------------------------------------------------------------

/// Evaluated scalar quantities for a single tendon (sparse Jacobian row lives
/// in [`TendonWorkspace`] for zero-allocation reuse).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TendonEvalResult {
    /// Current tendon length `L(q)` `[m]`.
    pub length: f64,
    /// Current tendon length rate `Ldot = J_t * qvel` `[m/s]`.
    pub velocity: f64,
    /// Evaluated spring-damper + dry friction force breakdown.
    pub force: CableForceEval,
    /// Signed limit margin (`< 0` when violating lower or upper unilateral limit, `>= 0` inside).
    pub limit_margin: Option<f64>,
    /// `Jdot_t * qvel` Coriolis/centripetal length acceleration `[m/s^2]` (`0.0` when `armature == 0` or fixed).
    pub jdot_qvel: f64,
    /// Number of non-zero entries written into the sparse LCA-truncated Jacobian row.
    pub j_nnz: usize,
    /// Count of actively wrapping geometries in this evaluation.
    pub active_wraps: usize,
    /// `true` if a spool drum in this tendon is actively wound.
    pub spool_wound: bool,
    /// Signed spool drum arc angle `[rad]` (last spool encountered, if any).
    pub spool_arc_rad: f64,
}

/// Energy-ledger & virtual-work receipt for one tendon over duration `dt_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TendonEnergyReceipt {
    /// Step duration `[s]`.
    pub dt_s: f64,
    /// Elastic potential energy `0.5 * k * x^2` `[J]`.
    pub potential_j: f64,
    /// Tendon armature kinetic energy `0.5 * armature * Ldot^2` `[J]`.
    pub armature_ke_j: f64,
    /// Spring mechanical power `frc_spring * Ldot` `[W]`.
    pub spring_power_w: f64,
    /// Viscous damper mechanical power `frc_damper * Ldot` `[W]` (`<= 0.0`).
    pub damper_power_w: f64,
    /// Dry Coulomb friction mechanical power `frc_friction * Ldot` `[W]` (`<= 0.0`).
    pub friction_power_w: f64,
    /// Total irreversible energy dissipated by damper + friction over `dt_s` `[J]` (`>= 0.0`).
    pub dissipated_j: f64,
    /// Incremental plastic yield dissipation `yield_tension * |dl_plastic|` `[J]` (`>= 0.0`).
    pub plastic_dissipated_j: f64,
    /// Virtual-work balance residual `|tau . qvel - frc_total * Ldot|` `[W]`.
    pub virtual_work_residual_w: f64,
}

/// One evaluated world-space spatial tendon segment recorded during
/// [`evaluate_tendon_into`] for exact spatial wrench projection into
/// [`crate::sensors::SpatialTendonWrench`] (virtual-work dual of `J_t^T * f`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvaluatedSpatialSegment {
    /// Source body link (`None` = stationary world).
    pub link0: Option<usize>,
    /// Target body link (`None` = stationary world).
    pub link1: Option<usize>,
    /// World-frame start point on `link0` `[m]`.
    pub p0_world: [f64; 3],
    /// World-frame end point on `link1` `[m]`.
    pub p1_world: [f64; 3],
    /// Unit direction vector from `p0_world` to `p1_world`.
    pub dir_world: [f64; 3],
    /// Reciprocal pulley divisor `1 / divisor`.
    pub inv_divisor: f64,
}

/// Reusable caller-owned workspace eliminating heap allocations on warm tendon
/// evaluation, Jacobian assembly, and Coriolis bias calls.
#[derive(Debug, Clone, Default)]
pub struct TendonWorkspace {
    /// Sparse column indices (strictly ascending, LCA-truncated).
    j_colind: Vec<usize>,
    /// Sparse Jacobian weights aligned 1:1 with `j_colind`.
    j_values: Vec<f64>,
    /// Dense scratch vector of length `nv` used for `O(1)` sparse merge & `TendonSnapshot`.
    dense_j: Vec<f64>,
    /// Per-DOF generation stamp eliminating `O(nv)` zeroing between tendons.
    marks: Vec<u32>,
    stamp: u32,
    /// Reusable world-frame idler buffer for multi-idler chains.
    idlers: Vec<IdlerCylinderWorld>,
    /// Reusable chain wrapper scratch.
    chain_scratch: WrapChainScratch,
    /// Evaluated spatial segments from the most recent evaluation (zero-alloc reuse).
    spatial_segments: Vec<EvaluatedSpatialSegment>,
    /// Per-link cached world origin `[m]` & row-major rotation matrix.
    link_pos: Vec<[f64; 3]>,
    link_rot: Vec<Mat3x3>,
    /// Per-link cached spatial acceleration bias `[alpha_body, a_spatial_body]` at `qacc = 0`.
    bias_alpha_body: Vec<[f64; 3]>,
    bias_accel_body: Vec<[f64; 3]>,
}

impl TendonWorkspace {
    /// Construct and pre-size scratch storage for `model` and chains up to `max_chain_idlers`.
    #[must_use]
    pub fn for_model(model: &ArticulatedModel, max_chain_idlers: usize) -> Self {
        let nv = model.dof_count();
        let nl = model.link_count();
        Self {
            j_colind: Vec::with_capacity(nv),
            j_values: Vec::with_capacity(nv),
            dense_j: vec![0.0_f64; nv],
            marks: vec![0_u32; nv],
            stamp: 1,
            idlers: Vec::with_capacity(max_chain_idlers),
            chain_scratch: WrapChainScratch::with_capacity(max_chain_idlers),
            spatial_segments: Vec::with_capacity(max_chain_idlers.saturating_add(4)),
            link_pos: vec![[0.0_f64; 3]; nl],
            link_rot: vec![WrapGeomAttachment::IDENTITY_ROT; nl],
            bias_alpha_body: vec![[0.0_f64; 3]; nl],
            bias_accel_body: vec![[0.0_f64; 3]; nl],
        }
    }

    fn prepare_for_model(&mut self, model: &ArticulatedModel) {
        let nv = model.dof_count();
        let nl = model.link_count();
        if self.dense_j.len() != nv {
            self.dense_j.resize(nv, 0.0_f64);
        }
        if self.marks.len() != nv {
            self.marks.resize(nv, 0_u32);
            self.stamp = 1;
        }
        if self.j_colind.capacity() < nv {
            self.j_colind.reserve(nv - self.j_colind.len());
        }
        if self.j_values.capacity() < nv {
            self.j_values.reserve(nv - self.j_values.len());
        }
        if self.link_pos.len() != nl {
            self.link_pos.resize(nl, [0.0_f64; 3]);
            self.link_rot.resize(nl, WrapGeomAttachment::IDENTITY_ROT);
            self.bias_alpha_body.resize(nl, [0.0_f64; 3]);
            self.bias_accel_body.resize(nl, [0.0_f64; 3]);
        }
    }

    fn begin_sparse_row(&mut self) {
        self.j_colind.clear();
        self.j_values.clear();
        self.spatial_segments.clear();
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.marks.fill(0);
            self.stamp = 1;
        }
    }

    #[inline]
    fn add_sparse_entry(&mut self, dof: usize, val: f64) {
        if self.marks[dof] != self.stamp {
            self.marks[dof] = self.stamp;
            self.dense_j[dof] = val;
            self.j_colind.push(dof);
        } else {
            self.dense_j[dof] += val;
        }
    }

    fn finalize_sparse_row(&mut self) {
        self.j_colind.sort_unstable();
        self.j_values.clear();
        for &col in &self.j_colind {
            self.j_values.push(self.dense_j[col]);
        }
    }

    /// Borrow the evaluated world-space spatial tendon segments from the most recent evaluation.
    #[inline]
    #[must_use]
    pub fn spatial_segments(&self) -> &[EvaluatedSpatialSegment] {
        &self.spatial_segments
    }

    /// Project a scalar generalized tendon force `scalar_force` (`tau = J_t^T * scalar_force`,
    /// where negative tension pulls endpoints together) into world-frame point forces
    /// [`crate::sensors::SpatialTendonWrench`] on each dynamic body endpoint.
    pub fn append_spatial_wrenches(
        &self,
        scalar_force: f64,
        out: &mut Vec<crate::sensors::SpatialTendonWrench>,
    ) {
        if !(scalar_force.is_finite() && scalar_force != 0.0_f64) {
            return;
        }
        for seg in &self.spatial_segments {
            let f_mag = scalar_force * seg.inv_divisor;
            if let Some(b0) = seg.link0 {
                out.push(crate::sensors::SpatialTendonWrench {
                    body: b0,
                    point_world: seg.p0_world,
                    force_world: [
                        -f_mag * seg.dir_world[0],
                        -f_mag * seg.dir_world[1],
                        -f_mag * seg.dir_world[2],
                    ],
                    torque_world: [0.0; 3],
                });
            }
            if let Some(b1) = seg.link1 {
                out.push(crate::sensors::SpatialTendonWrench {
                    body: b1,
                    point_world: seg.p1_world,
                    force_world: [
                        f_mag * seg.dir_world[0],
                        f_mag * seg.dir_world[1],
                        f_mag * seg.dir_world[2],
                    ],
                    torque_world: [0.0; 3],
                });
            }
        }
    }

    /// Borrow the LCA-truncated ascending sparse DOF indices of the most recent evaluation.
    #[inline]
    #[must_use]
    pub fn sparse_colind(&self) -> &[usize] {
        &self.j_colind
    }

    /// Borrow the LCA-truncated sparse Jacobian entries aligned with [`Self::sparse_colind`].
    #[inline]
    #[must_use]
    pub fn sparse_values(&self) -> &[f64] {
        &self.j_values
    }

    /// Materialize the dense Jacobian row into `self.dense_j` (zero allocation) and
    /// return a borrowed [`TendonSnapshot`] compatible with `transmission::Transmission::Tendon`.
    pub fn materialize_tendon_snapshot(
        &mut self,
        tendon: &CompiledTendon,
        eval: &TendonEvalResult,
    ) -> TendonSnapshot<'_> {
        self.dense_j.fill(0.0_f64);
        for (&col, &val) in self.j_colind.iter().zip(self.j_values.iter()) {
            self.dense_j[col] = val;
        }
        TendonSnapshot {
            length: eval.length,
            jacobian: &self.dense_j,
            act_force_range: tendon.spec.act_force_range,
        }
    }

    /// Borrow a [`CrossBranchCoupling`] compatible with `discrete_metric::DiscreteMetric`
    /// (`M + h D + h^2 K`) directly from the sparse LCA-truncated Jacobian row.
    #[inline]
    #[must_use]
    pub fn as_cross_branch_coupling(
        &self,
        eval: &TendonEvalResult,
        is_actuation: bool,
    ) -> CrossBranchCoupling<'_> {
        CrossBranchCoupling {
            dof_indices: &self.j_colind,
            jacobian: &self.j_values,
            displacement: eval.force.displacement,
            armature: 0.0_f64,
            stiffness: eval.force.dt_dl.max(0.0_f64),
            damping: eval.force.dt_dldot.max(0.0_f64),
            is_actuation,
        }
    }

    /// Borrow a [`CrossBranchCoupling`] compatible with `discrete_metric::DiscreteMetric`
    /// (`M + a Jᵀ J + h D + h^2 K`) including `tendon`'s reflected scalar `armature`.
    #[inline]
    #[must_use]
    pub fn as_cross_branch_coupling_for_tendon(
        &self,
        tendon: &CompiledTendon,
        eval: &TendonEvalResult,
        is_actuation: bool,
    ) -> CrossBranchCoupling<'_> {
        CrossBranchCoupling {
            dof_indices: &self.j_colind,
            jacobian: &self.j_values,
            displacement: eval.force.displacement,
            armature: tendon.spec.armature,
            stiffness: eval.force.dt_dl.max(0.0_f64),
            damping: eval.force.dt_dldot.max(0.0_f64),
            is_actuation,
        }
    }

    /// Allocation fingerprint `[colind_cap, colind_ptr, values_cap, values_ptr, dense_cap, chain_cap, chain_ptr_mix, aux_cap]`
    /// covering every internal buffer for `#![forbid(unsafe_code)]` zero-warm-allocation tests.
    #[must_use]
    pub fn allocation_fingerprint(&self) -> [usize; 8] {
        let (chain_cap, chain_ptr) = self.chain_scratch.allocation_fingerprint();
        let aux_cap = self.marks.capacity()
            + self.idlers.capacity()
            + self.link_pos.capacity()
            + self.link_rot.capacity()
            + self.bias_alpha_body.capacity()
            + self.bias_accel_body.capacity();
        [
            self.j_colind.capacity(),
            self.j_colind.as_ptr() as usize,
            self.j_values.capacity(),
            self.j_values.as_ptr() as usize,
            self.dense_j.capacity(),
            chain_cap,
            chain_ptr,
            aux_cap,
        ]
    }
}

/// Evaluate one [`CompiledTendon`] using precomputed [`KinematicsRef`] with
/// **zero warm heap allocations** (provided `ws` was constructed via
/// [`TendonWorkspace::for_model`]).
///
/// Optionally accumulates passive generalized force `tau += J_t^T * frc_total`
/// into `qfrc_out` (`len == model.dof_count()`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn evaluate_tendon_into(
    model: &ArticulatedModel,
    base: BaseState,
    kin: &KinematicsRef<'_>,
    qpos: &[f64],
    qvel: &[f64],
    tendon: &CompiledTendon,
    plastic_offset: f64,
    ws: &mut TendonWorkspace,
    qfrc_out: Option<&mut [f64]>,
) -> Result<TendonEvalResult, TendonError> {
    evaluate_tendon_with_jdot_into(
        model,
        base,
        kin,
        qpos,
        qvel,
        tendon,
        plastic_offset,
        ws,
        qfrc_out,
        false,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn evaluate_tendon_with_jdot_into(
    model: &ArticulatedModel,
    base: BaseState,
    kin: &KinematicsRef<'_>,
    qpos: &[f64],
    qvel: &[f64],
    tendon: &CompiledTendon,
    plastic_offset: f64,
    ws: &mut TendonWorkspace,
    mut qfrc_out: Option<&mut [f64]>,
    force_jdot: bool,
) -> Result<TendonEvalResult, TendonError> {
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if qpos.len() != nq {
        return Err(TendonError::DimensionMismatch {
            what: "qpos",
            expected: nq,
            actual: qpos.len(),
        });
    }
    if qvel.len() != nv {
        return Err(TendonError::DimensionMismatch {
            what: "qvel",
            expected: nv,
            actual: qvel.len(),
        });
    }
    if !plastic_offset.is_finite() {
        return Err(TendonError::NonFinite {
            field: "plastic_offset",
        });
    }
    if let Some(ref qf) = qfrc_out
        && qf.len() != nv
    {
        return Err(TendonError::DimensionMismatch {
            what: "qfrc_out",
            expected: nv,
            actual: qf.len(),
        });
    }

    ws.prepare_for_model(model);
    ws.begin_sparse_row();

    let base_pos = vec3_to_arr(base.world_from_base.translation());
    let base_rot = so3_to_mat3(base.world_from_base.rotation())?;

    let mut length = 0.0_f64;
    let mut active_wraps = 0usize;
    let mut spool_wound = false;
    let mut spool_arc_rad = 0.0_f64;
    let mut jdot_qvel = 0.0_f64;

    match &tendon.kind {
        CompiledKind::Fixed { terms } => {
            for &(qadr, dadr, coef) in terms {
                length += coef * qpos[qadr];
                ws.add_sparse_entry(dadr, coef);
            }
        }
        CompiledKind::Spatial { chunks } => {
            // Cache link world origins & rotation matrices once (zero alloc).
            for (li, pose) in kin.world_from_link.iter().enumerate() {
                ws.link_pos[li] = vec3_to_arr(pose.translation());
                ws.link_rot[li] = so3_to_mat3(pose.rotation())?;
            }
            let need_jdot = force_jdot || tendon.spec.armature > 0.0_f64;
            if need_jdot {
                compute_link_bias_accels(model, base, kin, qvel, ws)?;
            }

            for chunk in chunks {
                match chunk {
                    CompiledSpatialChunk::Straight {
                        site0,
                        site1,
                        divisor,
                    } => {
                        let p0 = eval_site_world(base_pos, &base_rot, ws, *site0);
                        let p1 = eval_site_world(base_pos, &base_rot, ws, *site1);
                        let diff = sub3(p1, p0);
                        let seglen = norm3(diff);
                        let inv_div = 1.0_f64 / *divisor;
                        length += seglen * inv_div;
                        if site0.link != site1.link && seglen >= MIN_VAL {
                            let dir = scale3(diff, 1.0_f64 / seglen);
                            accumulate_segment_lca_jacobian(
                                model, &base_rot, site0.link, site1.link, p0, p1, dir, inv_div, ws,
                            )?;
                            if need_jdot {
                                jdot_qvel += inv_div
                                    * straight_segment_jdot_qvel(
                                        base, kin, ws, site0.link, site1.link, p0, p1, dir, seglen,
                                    );
                            }
                        }
                    }
                    CompiledSpatialChunk::SingleWrap {
                        site0,
                        geom,
                        side_site,
                        site1,
                        divisor,
                    } => {
                        let p0 = eval_site_world(base_pos, &base_rot, ws, *site0);
                        let p1 = eval_site_world(base_pos, &base_rot, ws, *site1);
                        let gpos =
                            eval_point_world(base_pos, &base_rot, ws, geom.link, geom.local_pos);
                        let grot = eval_rot_world(&base_rot, ws, geom.link, &geom.local_rot);
                        let side_w =
                            side_site.map(|ss| eval_site_world(base_pos, &base_rot, ws, ss));
                        let wr = wrap_sphere_or_cylinder(
                            geom.kind,
                            p0,
                            p1,
                            gpos,
                            &grot,
                            geom.radius,
                            side_w,
                        )?;
                        let inv_div = 1.0_f64 / *divisor;
                        if !wr.wrapped {
                            let diff = sub3(p1, p0);
                            let seglen = norm3(diff);
                            length += seglen * inv_div;
                            if site0.link != site1.link && seglen >= MIN_VAL {
                                let dir = scale3(diff, 1.0_f64 / seglen);
                                accumulate_segment_lca_jacobian(
                                    model, &base_rot, site0.link, site1.link, p0, p1, dir, inv_div,
                                    ws,
                                )?;
                                if need_jdot {
                                    jdot_qvel += inv_div
                                        * straight_segment_jdot_qvel(
                                            base, kin, ws, site0.link, site1.link, p0, p1, dir,
                                            seglen,
                                        );
                                }
                            }
                        } else {
                            active_wraps += 1;
                            let d0 = sub3(wr.point0_world, p0);
                            let d1 = sub3(p1, wr.point1_world);
                            let l0 = norm3(d0);
                            let l1 = norm3(d1);
                            length += ((l0 + wr.arc_length) + l1) * inv_div;
                            if site0.link != geom.link && l0 >= MIN_VAL {
                                accumulate_segment_lca_jacobian(
                                    model,
                                    &base_rot,
                                    site0.link,
                                    geom.link,
                                    p0,
                                    wr.point0_world,
                                    scale3(d0, 1.0_f64 / l0),
                                    inv_div,
                                    ws,
                                )?;
                            }
                            if geom.link != site1.link && l1 >= MIN_VAL {
                                accumulate_segment_lca_jacobian(
                                    model,
                                    &base_rot,
                                    geom.link,
                                    site1.link,
                                    wr.point1_world,
                                    p1,
                                    scale3(d1, 1.0_f64 / l1),
                                    inv_div,
                                    ws,
                                )?;
                            }
                        }
                    }
                    CompiledSpatialChunk::Chain {
                        site0,
                        spool,
                        idlers,
                        site1,
                        divisor,
                    } => {
                        let p0 = eval_site_world(base_pos, &base_rot, ws, *site0);
                        let p1 = eval_site_world(base_pos, &base_rot, ws, *site1);
                        let sp_world = spool.map(|sp| {
                            let spos = eval_point_world(
                                base_pos,
                                &base_rot,
                                ws,
                                Some(sp.link),
                                sp.local_pos,
                            );
                            let srot = eval_rot_world(&base_rot, ws, Some(sp.link), &sp.local_rot);
                            let qadr = model.qpos_adr(sp.link).unwrap();
                            let h_loc = model.links()[sp.link].joint().motion_subspace().angular;
                            let h_world = normalize3(mat3_mul_vec(
                                &ws.link_rot[sp.link],
                                [h_loc.x, h_loc.y, h_loc.z],
                            ));
                            SpoolCylinderWorld {
                                pos: spos,
                                rot: srot,
                                radius: sp.radius,
                                initial_turns_rad: sp.initial_turns_rad,
                                hinge_q: qpos[qadr],
                                hinge_q0: sp.q0,
                                hinge_axis_world: h_world,
                                link: sp.link,
                            }
                        });
                        ws.idlers.clear();
                        for (g, ss) in idlers {
                            let gp = eval_point_world(base_pos, &base_rot, ws, g.link, g.local_pos);
                            let gr = eval_rot_world(&base_rot, ws, g.link, &g.local_rot);
                            let sw = eval_site_world(base_pos, &base_rot, ws, *ss);
                            ws.idlers.push(IdlerCylinderWorld {
                                pos: gp,
                                rot: gr,
                                radius: g.radius,
                                side_world: sw,
                                link: g.link,
                            });
                        }
                        let summary = wrap_chain_3d(
                            p0,
                            site0.link,
                            p1,
                            site1.link,
                            sp_world.as_ref(),
                            &ws.idlers,
                            &mut ws.chain_scratch,
                        )?;
                        let inv_div = 1.0_f64 / *divisor;
                        length += summary.total_length * inv_div;
                        active_wraps +=
                            summary.active_idler_count + usize::from(summary.spool_wound);
                        if spool.is_some() {
                            spool_wound = summary.spool_wound;
                            spool_arc_rad = summary.spool_arc_rad;
                        }
                        let seg_count = ws.chain_scratch.segments().len();
                        for si in 0..seg_count {
                            let seg = ws.chain_scratch.segments()[si];
                            if seg.link0 != seg.link1 && norm3(seg.dir_world) >= MIN_VAL {
                                accumulate_segment_lca_jacobian(
                                    model,
                                    &base_rot,
                                    seg.link0,
                                    seg.link1,
                                    seg.p0_world,
                                    seg.p1_world,
                                    seg.dir_world,
                                    inv_div,
                                    ws,
                                )?;
                            }
                        }
                    }
                }
            }
        }
    }

    ws.finalize_sparse_row();

    let mut velocity = 0.0_f64;
    for (&col, &val) in ws.j_colind.iter().zip(ws.j_values.iter()) {
        velocity += val * qvel[col];
    }

    let force = eval_tendon_force_law(
        tendon.spec.spring,
        tendon.spec.frictionloss,
        length,
        velocity,
        plastic_offset,
    );

    if let Some(ref mut qf) = qfrc_out
        && force.frc_total != 0.0_f64
    {
        for (&col, &val) in ws.j_colind.iter().zip(ws.j_values.iter()) {
            qf[col] += val * force.frc_total;
        }
    }

    let limit_margin = tendon.spec.limits.map(|lim| {
        let lower_m = length - lim.range[0];
        let upper_m = lim.range[1] - length;
        lower_m.min(upper_m)
    });

    Ok(TendonEvalResult {
        length,
        velocity,
        force,
        limit_margin,
        jdot_qvel,
        j_nnz: ws.j_colind.len(),
        active_wraps,
        spool_wound,
        spool_arc_rad,
    })
}

/// Evaluate exact `Jdot_t * qvel` Coriolis/centripetal length acceleration for
/// any straight-segment spatial or fixed tendon (`0.0` for fixed; refuses
/// wrapping tendons).
pub fn eval_tendon_jdot_qvel(
    model: &ArticulatedModel,
    base: BaseState,
    kin: &KinematicsRef<'_>,
    qvel: &[f64],
    tendon: &CompiledTendon,
    ws: &mut TendonWorkspace,
) -> Result<f64, TendonError> {
    if tendon.receipt.has_wrapping {
        return Err(TendonError::ArmatureOnWrappingTendon {
            tendon: tendon.spec.name.clone(),
        });
    }
    if qvel.len() != model.dof_count() {
        return Err(TendonError::DimensionMismatch {
            what: "qvel",
            expected: model.dof_count(),
            actual: qvel.len(),
        });
    }
    let CompiledKind::Spatial { chunks } = &tendon.kind else {
        return Ok(0.0_f64);
    };
    ws.prepare_for_model(model);
    let base_pos = vec3_to_arr(base.world_from_base.translation());
    let base_rot = so3_to_mat3(base.world_from_base.rotation())?;
    for (li, pose) in kin.world_from_link.iter().enumerate() {
        ws.link_pos[li] = vec3_to_arr(pose.translation());
        ws.link_rot[li] = so3_to_mat3(pose.rotation())?;
    }
    compute_link_bias_accels(model, base, kin, qvel, ws)?;
    let mut sum = 0.0_f64;
    for chunk in chunks {
        if let CompiledSpatialChunk::Straight {
            site0,
            site1,
            divisor,
        } = chunk
        {
            let p0 = eval_site_world(base_pos, &base_rot, ws, *site0);
            let p1 = eval_site_world(base_pos, &base_rot, ws, *site1);
            let diff = sub3(p1, p0);
            let seglen = norm3(diff);
            if site0.link != site1.link && seglen >= MIN_VAL {
                let dir = scale3(diff, 1.0_f64 / seglen);
                sum += straight_segment_jdot_qvel(
                    base, kin, ws, site0.link, site1.link, p0, p1, dir, seglen,
                ) / *divisor;
            }
        }
    }
    Ok(sum)
}

/// Accumulate tendon armature mass `M += armature * J_t^T * J_t` into row-major
/// dense matrix `mass_row_major` (`nv * nv`, symmetric PSD).
pub fn accumulate_armature_mass_dense(
    nv: usize,
    armature: f64,
    colind: &[usize],
    values: &[f64],
    mass_row_major: &mut [f64],
) -> Result<(), TendonError> {
    if colind.len() != values.len() {
        return Err(TendonError::DimensionMismatch {
            what: "sparse_jacobian",
            expected: colind.len(),
            actual: values.len(),
        });
    }
    if mass_row_major.len() != nv * nv {
        return Err(TendonError::DimensionMismatch {
            what: "mass_row_major",
            expected: nv * nv,
            actual: mass_row_major.len(),
        });
    }
    if armature == 0.0_f64 {
        return Ok(());
    }
    for (&ci, &vi) in colind.iter().zip(values.iter()) {
        let avi = armature * vi;
        let row = ci * nv;
        for (&cj, &vj) in colind.iter().zip(values.iter()) {
            mass_row_major[row + cj] += avi * vj;
        }
    }
    Ok(())
}

/// Accumulate exact tendon armature Coriolis bias `qfrc_bias += J_t^T * armature * (Jdot_t * qvel)`
/// (matching MuJoCo `mj_tendonBias`).
pub fn accumulate_armature_coriolis_bias(
    armature: f64,
    jdot_qvel: f64,
    colind: &[usize],
    values: &[f64],
    qfrc_bias: &mut [f64],
) -> Result<(), TendonError> {
    if colind.len() != values.len() {
        return Err(TendonError::DimensionMismatch {
            what: "sparse_jacobian",
            expected: colind.len(),
            actual: values.len(),
        });
    }
    if armature == 0.0_f64 || jdot_qvel == 0.0_f64 {
        return Ok(());
    }
    let scale = armature * jdot_qvel;
    for (&ci, &vi) in colind.iter().zip(values.iter()) {
        qfrc_bias[ci] += vi * scale;
    }
    Ok(())
}

/// Build an energy-ledger & virtual-work receipt for `tendon` over step `dt_s`.
pub fn build_tendon_energy_receipt(
    tendon: &CompiledTendon,
    eval: &TendonEvalResult,
    colind: &[usize],
    values: &[f64],
    qvel: &[f64],
    plastic_dissipated_j: f64,
    dt_s: f64,
) -> Result<TendonEnergyReceipt, TendonError> {
    if !(dt_s.is_finite() && plastic_dissipated_j.is_finite()) {
        return Err(TendonError::NonFinite {
            field: "energy_receipt",
        });
    }
    if dt_s < 0.0_f64 || plastic_dissipated_j < 0.0_f64 {
        return Err(TendonError::InvalidParameter {
            what: "dt_s and plastic_dissipated_j must be >= 0",
        });
    }
    let v = eval.velocity;
    let spring_power_w = eval.force.frc_spring * v;
    let damper_power_w = (eval.force.frc_damper * v).min(0.0_f64);
    let friction_power_w = (eval.force.frc_friction * v).min(0.0_f64);
    let dissipated_j = (-(damper_power_w + friction_power_w)) * dt_s;
    let armature_ke_j = 0.5_f64 * tendon.spec.armature * (v * v);

    // Virtual work identity check: tau . qvel == frc_total * Ldot.
    let mut tau_dot_qvel = 0.0_f64;
    for (&col, &jv) in colind.iter().zip(values.iter()) {
        tau_dot_qvel += (jv * eval.force.frc_total) * qvel[col];
    }
    let virtual_work_residual_w = (tau_dot_qvel - eval.force.frc_total * v).abs();

    Ok(TendonEnergyReceipt {
        dt_s,
        potential_j: eval.force.potential_j,
        armature_ke_j,
        spring_power_w,
        damper_power_w,
        friction_power_w,
        dissipated_j,
        plastic_dissipated_j,
        virtual_work_residual_w,
    })
}

/// Convenience reference helper computing a **full-walk** (non-LCA-truncated)
/// straight-segment Jacobian row `d||p1 - p0||/dq` into `dense_out` (`len == nv`)
/// for testing exact equivalence with LCA truncation.
pub fn accumulate_segment_full_walk_jacobian(
    model: &ArticulatedModel,
    base_rot: &Mat3x3,
    kin: &KinematicsRef<'_>,
    link0: Option<usize>,
    link1: Option<usize>,
    p0_world: [f64; 3],
    p1_world: [f64; 3],
    dir_world: [f64; 3],
    inv_divisor: f64,
    dense_out: &mut [f64],
) -> Result<(), TendonError> {
    if dense_out.len() != model.dof_count() {
        return Err(TendonError::DimensionMismatch {
            what: "dense_out",
            expected: model.dof_count(),
            actual: dense_out.len(),
        });
    }
    let mut link_pos = vec![[0.0_f64; 3]; model.link_count()];
    let mut link_rot = vec![WrapGeomAttachment::IDENTITY_ROT; model.link_count()];
    for (li, pose) in kin.world_from_link.iter().enumerate() {
        link_pos[li] = vec3_to_arr(pose.translation());
        link_rot[li] = so3_to_mat3(pose.rotation())?;
    }
    walk_point_branch(
        model,
        base_rot,
        &link_pos,
        &link_rot,
        link1,
        None,
        p1_world,
        dir_world,
        inv_divisor,
        |dof, val| dense_out[dof] += val,
    )?;
    walk_point_branch(
        model,
        base_rot,
        &link_pos,
        &link_rot,
        link0,
        None,
        p0_world,
        dir_world,
        -inv_divisor,
        |dof, val| dense_out[dof] += val,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal LCA-truncated Jacobian & spatial bias acceleration helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn accumulate_segment_lca_jacobian(
    model: &ArticulatedModel,
    base_rot: &Mat3x3,
    link0: Option<usize>,
    link1: Option<usize>,
    p0_world: [f64; 3],
    p1_world: [f64; 3],
    dir_world: [f64; 3],
    inv_divisor: f64,
    ws: &mut TendonWorkspace,
) -> Result<(), TendonError> {
    if link0 == link1 {
        return Ok(());
    }
    ws.spatial_segments.push(EvaluatedSpatialSegment {
        link0,
        link1,
        p0_world,
        p1_world,
        dir_world,
        inv_divisor,
    });
    let lca = lowest_common_ancestor(model, link0, link1);
    let links = model.links();

    // Positive branch: link1 -> lca (exclusive).
    let mut cur = link1;
    while cur != lca {
        let Some(li) = cur else {
            break;
        };
        accumulate_link_dof_dot(model, base_rot, li, p1_world, dir_world, inv_divisor, ws)?;
        cur = links[li].parent();
    }

    // Negative branch: link0 -> lca (exclusive).
    let mut cur = link0;
    while cur != lca {
        let Some(li) = cur else {
            break;
        };
        accumulate_link_dof_dot(model, base_rot, li, p0_world, dir_world, -inv_divisor, ws)?;
        cur = links[li].parent();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accumulate_link_dof_dot(
    model: &ArticulatedModel,
    base_rot: &Mat3x3,
    li: usize,
    point_world: [f64; 3],
    dir_world: [f64; 3],
    weight: f64,
    ws: &mut TendonWorkspace,
) -> Result<(), TendonError> {
    let link = &model.links()[li];
    let jm = link.joint();
    let Some(d0) = model.dof_adr(li) else {
        return Ok(());
    };
    let r_b = ws.link_rot[li];
    let arm = sub3(point_world, ws.link_pos[li]);
    match jm.kind() {
        JointKind::Fixed => {}
        JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
            let sub = jm.motion_subspace();
            let sw = mat3_mul_vec(&r_b, vec3_to_arr(sub.angular));
            let sv = mat3_mul_vec(&r_b, vec3_to_arr(sub.linear));
            let col_v = add3(sv, cross3(sw, arm));
            ws.add_sparse_entry(d0, weight * dot3(dir_world, col_v));
        }
        JointKind::Ball => {
            // Child body-frame angular velocity basis [ex, ey, ez].
            for k in 0..3 {
                let sw = [r_b[0][k], r_b[1][k], r_b[2][k]];
                let col_v = cross3(sw, arm);
                ws.add_sparse_entry(d0 + k, weight * dot3(dir_world, col_v));
            }
        }
        JointKind::Free => {
            // `JointKind::Free`: [v_linear (in parent-zero frame), w_angular (in child body frame)].
            let pz_rot = parent_zero_world_rot(model, base_rot, &ws.link_rot, li)?;
            for k in 0..3 {
                let sv = [pz_rot[0][k], pz_rot[1][k], pz_rot[2][k]];
                ws.add_sparse_entry(d0 + k, weight * dot3(dir_world, sv));
            }
            for k in 0..3 {
                let sw = [r_b[0][k], r_b[1][k], r_b[2][k]];
                let col_v = cross3(sw, arm);
                ws.add_sparse_entry(d0 + 3 + k, weight * dot3(dir_world, col_v));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn walk_point_branch(
    model: &ArticulatedModel,
    base_rot: &Mat3x3,
    link_pos: &[[f64; 3]],
    link_rot: &[Mat3x3],
    start: Option<usize>,
    stop: Option<usize>,
    point_world: [f64; 3],
    dir_world: [f64; 3],
    weight: f64,
    mut emit: impl FnMut(usize, f64),
) -> Result<(), TendonError> {
    let links = model.links();
    let mut cur = start;
    while cur != stop {
        let Some(li) = cur else {
            break;
        };
        let jm = links[li].joint();
        if let Some(d0) = model.dof_adr(li) {
            let r_b = link_rot[li];
            let arm = sub3(point_world, link_pos[li]);
            match jm.kind() {
                JointKind::Fixed => {}
                JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                    let sub = jm.motion_subspace();
                    let sw = mat3_mul_vec(&r_b, vec3_to_arr(sub.angular));
                    let sv = mat3_mul_vec(&r_b, vec3_to_arr(sub.linear));
                    emit(d0, weight * dot3(dir_world, add3(sv, cross3(sw, arm))));
                }
                JointKind::Ball => {
                    for k in 0..3 {
                        let sw = [r_b[0][k], r_b[1][k], r_b[2][k]];
                        emit(d0 + k, weight * dot3(dir_world, cross3(sw, arm)));
                    }
                }
                JointKind::Free => {
                    let pz_rot = parent_zero_world_rot(model, base_rot, link_rot, li)?;
                    for k in 0..3 {
                        let sv = [pz_rot[0][k], pz_rot[1][k], pz_rot[2][k]];
                        emit(d0 + k, weight * dot3(dir_world, sv));
                    }
                    for k in 0..3 {
                        let sw = [r_b[0][k], r_b[1][k], r_b[2][k]];
                        emit(d0 + 3 + k, weight * dot3(dir_world, cross3(sw, arm)));
                    }
                }
            }
        }
        cur = links[li].parent();
    }
    Ok(())
}

/// Forward pass computing zero-`qacc` body-frame spatial acceleration bias
/// `[alpha_body, a_spatial_body]` for every link (`O(n_links)`, zero alloc).
fn compute_link_bias_accels(
    model: &ArticulatedModel,
    base: BaseState,
    kin: &KinematicsRef<'_>,
    qvel: &[f64],
    ws: &mut TendonWorkspace,
) -> Result<(), TendonError> {
    let base_pos = vec3_to_arr(base.world_from_base.translation());
    let base_rot = so3_to_mat3(base.world_from_base.rotation())?;
    let base_alpha_b = [0.0_f64; 3];
    let base_accel_b = [0.0_f64; 3];

    for (li, link) in model.links().iter().enumerate() {
        let (p_pos, p_rot, p_alpha_b, p_accel_b) = match link.parent() {
            None => (base_pos, base_rot, base_alpha_b, base_accel_b),
            Some(pi) => (
                ws.link_pos[pi],
                ws.link_rot[pi],
                ws.bias_alpha_body[pi],
                ws.bias_accel_body[pi],
            ),
        };
        let r_b = ws.link_rot[li];
        let o_b = ws.link_pos[li];
        // Ad_{parent_from_child}^{-1} acting on parent spatial acceleration [p_alpha_b, p_accel_b]:
        let p_alpha_w = mat3_mul_vec(&p_rot, p_alpha_b);
        let p_accel_w = mat3_mul_vec(&p_rot, p_accel_b);
        let r_pc_w = sub3(o_b, p_pos);
        let mut alpha_b = mat3_t_mul_vec(&r_b, p_alpha_w);
        let mut accel_b = mat3_t_mul_vec(&r_b, add3(p_accel_w, cross3(p_alpha_w, r_pc_w)));

        let vb = kin.body_twist[li];
        let wb = vec3_to_arr(vb.angular);
        let v_lin_b = vec3_to_arr(vb.linear);

        let jm = link.joint();
        if let Some(d0) = model.dof_adr(li) {
            match jm.kind() {
                JointKind::Fixed => {}
                JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                    let qd = qvel[d0];
                    let sub = jm.motion_subspace();
                    let vj_w = scale3(vec3_to_arr(sub.angular), qd);
                    let vj_v = scale3(vec3_to_arr(sub.linear), qd);
                    alpha_b = add3(alpha_b, cross3(wb, vj_w));
                    accel_b = add3(accel_b, add3(cross3(wb, vj_v), cross3(v_lin_b, vj_w)));
                }
                JointKind::Ball => {
                    let vj_w = [qvel[d0], qvel[d0 + 1], qvel[d0 + 2]];
                    alpha_b = add3(alpha_b, cross3(wb, vj_w));
                    accel_b = add3(accel_b, cross3(v_lin_b, vj_w));
                }
                JointKind::Free => {
                    // S_free linear cols rotate with parent-zero frame -> dS/dt * qvel cancels -w_joint x v_j!
                    let pz_rot = parent_zero_world_rot(model, &base_rot, &ws.link_rot, li)?;
                    let vj_v_w = mat3_mul_vec(&pz_rot, [qvel[d0], qvel[d0 + 1], qvel[d0 + 2]]);
                    let vj_v = mat3_t_mul_vec(&r_b, vj_v_w);
                    let vj_w = [qvel[d0 + 3], qvel[d0 + 4], qvel[d0 + 5]];
                    let w_parent_b = sub3(wb, vj_w);
                    alpha_b = add3(alpha_b, cross3(wb, vj_w));
                    accel_b = add3(
                        accel_b,
                        add3(cross3(w_parent_b, vj_v), cross3(v_lin_b, vj_w)),
                    );
                }
            }
        }
        ws.bias_alpha_body[li] = alpha_b;
        ws.bias_accel_body[li] = accel_b;
    }
    Ok(())
}

fn point_vel_and_bias_accel_world(
    base: BaseState,
    kin: &KinematicsRef<'_>,
    ws: &TendonWorkspace,
    link: Option<usize>,
    p_world: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let Some(li) = link else {
        // Stationary / prescribed base frame.
        let r_base = so3_to_mat3(base.world_from_base.rotation())
            .unwrap_or(WrapGeomAttachment::IDENTITY_ROT);
        let o_base = vec3_to_arr(base.world_from_base.translation());
        let wb = vec3_to_arr(base.twist_body.angular);
        let vb = vec3_to_arr(base.twist_body.linear);
        let ww = mat3_mul_vec(&r_base, wb);
        let vw = mat3_mul_vec(&r_base, vb);
        let arm = sub3(p_world, o_base);
        let v_p = add3(vw, cross3(ww, arm));
        let a_p = add3(
            mat3_mul_vec(&r_base, cross3(wb, vb)),
            cross3(ww, cross3(ww, arm)),
        );
        return (v_p, a_p);
    };
    let r_b = ws.link_rot[li];
    let o_b = ws.link_pos[li];
    let wb = vec3_to_arr(kin.body_twist[li].angular);
    let vb = vec3_to_arr(kin.body_twist[li].linear);
    let ww = mat3_mul_vec(&r_b, wb);
    let vw = mat3_mul_vec(&r_b, vb);
    let arm = sub3(p_world, o_b);
    let v_p = add3(vw, cross3(ww, arm));

    // Classical origin acceleration = R_b * (a_spatial_body + w_body x v_body).
    let a_orig_w = mat3_mul_vec(&r_b, add3(ws.bias_accel_body[li], cross3(wb, vb)));
    let alpha_w = mat3_mul_vec(&r_b, ws.bias_alpha_body[li]);
    let a_p = add3(
        add3(a_orig_w, cross3(alpha_w, arm)),
        cross3(ww, cross3(ww, arm)),
    );
    (v_p, a_p)
}

#[allow(clippy::too_many_arguments)]
fn straight_segment_jdot_qvel(
    base: BaseState,
    kin: &KinematicsRef<'_>,
    ws: &TendonWorkspace,
    link0: Option<usize>,
    link1: Option<usize>,
    p0: [f64; 3],
    p1: [f64; 3],
    dir: [f64; 3],
    seglen: f64,
) -> f64 {
    let (v0, a0) = point_vel_and_bias_accel_world(base, kin, ws, link0, p0);
    let (v1, a1) = point_vel_and_bias_accel_world(base, kin, ws, link1, p1);
    let dv = sub3(v1, v0);
    let da = sub3(a1, a0);
    let v_par = dot3(dir, dv);
    let v_perp = sub3(dv, scale3(dir, v_par));
    dot3(dir, da) + dot3(v_perp, v_perp) / seglen
}

fn parent_zero_world_rot(
    model: &ArticulatedModel,
    base_rot: &Mat3x3,
    link_rot: &[Mat3x3],
    li: usize,
) -> Result<Mat3x3, TendonError> {
    let link = &model.links()[li];
    let p_rot = match link.parent() {
        None => *base_rot,
        Some(pi) => link_rot[pi],
    };
    let z_rot = so3_to_mat3(link.parent_from_child_zero().rotation())?;
    Ok(mat3_mul(&p_rot, &z_rot))
}

#[inline]
fn eval_site_world(
    base_pos: [f64; 3],
    base_rot: &Mat3x3,
    ws: &TendonWorkspace,
    site: SiteAttachment,
) -> [f64; 3] {
    eval_point_world(base_pos, base_rot, ws, site.link, site.local_pos)
}

#[inline]
fn eval_point_world(
    base_pos: [f64; 3],
    base_rot: &Mat3x3,
    ws: &TendonWorkspace,
    link: Option<usize>,
    local_pos: [f64; 3],
) -> [f64; 3] {
    match link {
        None => add3(base_pos, mat3_mul_vec(base_rot, local_pos)),
        Some(li) => add3(ws.link_pos[li], mat3_mul_vec(&ws.link_rot[li], local_pos)),
    }
}

#[inline]
fn eval_rot_world(
    base_rot: &Mat3x3,
    ws: &TendonWorkspace,
    link: Option<usize>,
    local_rot: &Mat3x3,
) -> Mat3x3 {
    match link {
        None => mat3_mul(base_rot, local_rot),
        Some(li) => mat3_mul(&ws.link_rot[li], local_rot),
    }
}

fn world_rot_of(
    poses: &[Se3],
    link: Option<usize>,
    local_rot: &Mat3x3,
) -> Result<Mat3x3, TendonError> {
    match link {
        None => Ok(*local_rot),
        Some(li) => {
            let lr = so3_to_mat3(poses[li].rotation())?;
            Ok(mat3_mul(&lr, local_rot))
        }
    }
}

fn so3_to_mat3(rot: So3) -> Result<Mat3x3, TendonError> {
    let c0 = rot
        .rotate(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64))
        .map_err(|_| TendonError::InvalidParameter {
            what: "invalid SO(3) rotation",
        })?;
    let c1 = rot
        .rotate(Vec3::new(0.0_f64, 1.0_f64, 0.0_f64))
        .map_err(|_| TendonError::InvalidParameter {
            what: "invalid SO(3) rotation",
        })?;
    let c2 = rot
        .rotate(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64))
        .map_err(|_| TendonError::InvalidParameter {
            what: "invalid SO(3) rotation",
        })?;
    Ok([[c0.x, c1.x, c2.x], [c0.y, c1.y, c2.y], [c0.z, c1.z, c2.z]])
}

#[inline]
fn vec3_to_arr(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

#[inline]
fn validate_vec3(v: [f64; 3], field: &'static str) -> Result<(), TendonError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(TendonError::NonFinite { field })
    }
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    let ax = v[0].abs();
    let ay = v[1].abs();
    let az = v[2].abs();
    let m = ax.max(ay).max(az);
    if m == 0.0_f64 {
        return 0.0_f64;
    }
    m * det::sqrt(((ax / m) * (ax / m) + (ay / m) * (ay / m)) + (az / m) * (az / m))
}

#[inline]
fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n > MIN_VAL {
        scale3(v, 1.0_f64 / n)
    } else {
        [0.0_f64; 3]
    }
}

#[inline]
fn mat3_mul_vec(r: &Mat3x3, v: [f64; 3]) -> [f64; 3] {
    [
        (r[0][0] * v[0] + r[0][1] * v[1]) + r[0][2] * v[2],
        (r[1][0] * v[0] + r[1][1] * v[1]) + r[1][2] * v[2],
        (r[2][0] * v[0] + r[2][1] * v[1]) + r[2][2] * v[2],
    ]
}

#[inline]
fn mat3_t_mul_vec(r: &Mat3x3, v: [f64; 3]) -> [f64; 3] {
    [
        (r[0][0] * v[0] + r[1][0] * v[1]) + r[2][0] * v[2],
        (r[0][1] * v[0] + r[1][1] * v[1]) + r[2][1] * v[2],
        (r[0][2] * v[0] + r[1][2] * v[1]) + r[2][2] * v[2],
    ]
}

#[inline]
fn mat3_mul(a: &Mat3x3, b: &Mat3x3) -> Mat3x3 {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (a[i][0] * b[0][j] + a[i][1] * b[1][j]) + a[i][2] * b[2][j];
        }
    }
    out
}
