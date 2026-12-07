#![forbid(unsafe_code)]
//! Composable, MIMO-capable articulated actuator transmissions, reflected
//! inertia, and canonical MuJoCo 4.1.1 actuation clamping.
//!
//! Each [`Transmission`] maps generalized tree configurations `(qpos, qvel)`
//! into actuator-space lengths (`out_dim`), velocities (`J * qvel`), and
//! Jacobian rows `J` (`out_dim × nv`, row-major):
//!
//! - [`Transmission::Joint`] and [`Transmission::JointInParent`]: scalar
//!   (`Revolute`, `Prismatic`, `Helical`), spherical (`Ball`, rotating `gear`
//!   into the parent frame for `JointInParent`), and floating (`Free`,
//!   `[linear, angular]` matching `JointKind::Free` velocity ordering).
//! - [`Transmission::Tendon`]: caller-supplied tendon hook ready for
//!   `w4-tendons-spools-cables`.
//! - [`Transmission::Site`]: spatial wrench transmission on a rigid site frame,
//!   with optional `ref_site` zeroing common-ancestor DOFs.
//! - [`Transmission::SliderCrank`]: connecting-rod length
//!   `l = a · v - sqrt((a · v)^2 + r^2 - v · v)` with exact analytical
//!   `dl/da`, `dl/dv`, and explicit [`BrokenRodPolicy`] guard when `det <= 0`.
//! - [`Transmission::BodyAdhesion`]: suction / magnetic contact transmission
//!   averaging `-1 / k * sum(J_n)` across active and in-gap rigid contacts on
//!   the target link (`engine_core_smooth.c:1898-2000`).
//! - [`Transmission::So3Geodesic`]: 3-output geodesic orientation transmission
//!   on a `Ball` joint or a `site` + `ref_site` pair (`engine_core_smooth.c:1670-1757`).
//!
//! Also provides `qpos0` reflected inertia
//! `m_reflected = 1 / mean_k(J_k M^{-1} J_k^T)` and `actuator_acc0`
//! (`||M^{-1} J_k^T||_2`) via [`TreeSparseFactor`], plus the canonical clamping
//! pipeline (`ctrl -> delay -> act -> force -> tendon proportional scale ->
//! actuator_force_range (norm-preserving for SO(3)) -> J^T * force ->
//! jnt_actgravcomp -> jnt_actfrcrange`).

use core::f64::consts::TAU;
use core::fmt;

use fs_ga::{GaError, Mat6, Quat, Se3, So3, So3Tangent, Twist, Vec3};
use fs_math::det;

use crate::articulated::contact_geometry::NormalContactGeometry;
use crate::articulated::joint_dynamics::evaluate_gravcomp;
use crate::articulated::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into,
};
use crate::articulated::workspace::ArticulatedWorkspace;
use crate::articulated::{
    ArticulatedError, ArticulatedModel, BaseState, JointKind, Kinematics, forward_kinematics,
};

/// Maximum number of scalar outputs produced by any built-in [`Transmission`]
/// (`3` for [`Transmission::So3Geodesic`], `1` for all scalar transmissions).
pub const MAX_TRANSMISSION_OUT_DIM: usize = 3;

/// Minimum admissible mean inverse inertia `mean(J M^{-1} J^T)` before
/// [`reflected_mass_from_factor`] refuses with zero mobility.
pub const MIN_REFLECTED_INV_INERTIA: f64 = 1.0e-15;

const ZERO_VEC3: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

const UNIT_X: Vec3 = Vec3 {
    x: 1.0,
    y: 0.0,
    z: 0.0,
};

const UNIT_Y: Vec3 = Vec3 {
    x: 0.0,
    y: 1.0,
    z: 0.0,
};

const UNIT_Z: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 1.0,
};

/// Typed refusal channel for articulated transmission validation, evaluation,
/// reflected-inertia queries, and canonical actuation clamping.
#[derive(Debug, Clone, PartialEq)]
pub enum TransmissionError {
    /// Underlying articulated model or dynamics error.
    Articulated(ArticulatedError),
    /// Underlying geometric-algebra refusal.
    Geometry(GaError),
    /// A numeric parameter or derived intermediate was non-finite or out of domain.
    InvalidParameter {
        /// Machine-stable parameter identifier.
        field: &'static str,
        /// Offending value.
        value: f64,
    },
    /// A transmission referenced a link index outside the model.
    InvalidLinkIndex {
        /// Supplied link index.
        link: usize,
        /// Number of links in the model.
        link_count: usize,
    },
    /// A joint transmission targeted a `Fixed` joint with zero DOFs.
    FixedJointTarget {
        /// Link carrying the fixed joint.
        link: usize,
    },
    /// A transmission variant requires a specific joint kind (e.g. `Ball`).
    IncompatibleJointKind {
        /// Link carrying the incompatible joint.
        link: usize,
        /// Required joint kind description.
        expected: &'static str,
        /// Actual joint kind.
        got: JointKind,
    },
    /// A tendon transmission referenced an index absent from [`TransmissionContext::tendons`].
    InvalidTendonIndex {
        /// Supplied tendon index.
        tendon: usize,
        /// Number of supplied tendon snapshots.
        tendon_count: usize,
    },
    /// A slice or output buffer did not match the expected length.
    LengthMismatch {
        /// Buffer identifier.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Supplied length.
        got: usize,
    },
    /// A slider-crank connecting rod could not reach the slider line (`det <= 0`)
    /// under [`BrokenRodPolicy::Refuse`].
    BrokenSliderCrankRod {
        /// Observed discriminant `(a · v)^2 + r^2 - v · v`.
        determinant: f64,
        /// Authored connecting-rod length `[m]`.
        crank_length_m: f64,
    },
    /// A contact candidate carried a degenerate zero normal vector.
    DegenerateContactNormal {
        /// Contact index inside [`TransmissionContext::contacts`].
        contact: usize,
    },
    /// A transmission had zero (or sub-floor) mean inverse inertia `mean(J M^{-1} J^T)`.
    ZeroReflectedMobility {
        /// Mean diagonal of `J M^{-1} J^T`.
        inv_inertia: f64,
    },
    /// An inverted or invalid `[min, max]` clamping interval was supplied.
    InvalidRange {
        /// Range identifier.
        field: &'static str,
        /// Lower bound.
        lower: f64,
        /// Upper bound.
        upper: f64,
    },
}

impl fmt::Display for TransmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Articulated(err) => write!(f, "articulated error: {err}"),
            Self::Geometry(err) => write!(f, "geometry error: {err}"),
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid transmission parameter {field}: {value}")
            }
            Self::InvalidLinkIndex { link, link_count } => {
                write!(f, "link {link} is outside model with {link_count} link(s)")
            }
            Self::FixedJointTarget { link } => {
                write!(f, "joint transmission cannot target fixed link {link}")
            }
            Self::IncompatibleJointKind {
                link,
                expected,
                got,
            } => {
                write!(f, "link {link} has joint kind {got:?}, expected {expected}")
            }
            Self::InvalidTendonIndex {
                tendon,
                tendon_count,
            } => {
                write!(
                    f,
                    "tendon index {tendon} is outside {tendon_count} supplied tendon snapshot(s)"
                )
            }
            Self::LengthMismatch {
                field,
                expected,
                got,
            } => {
                write!(f, "{field} has length {got}, expected {expected}")
            }
            Self::BrokenSliderCrankRod {
                determinant,
                crank_length_m,
            } => {
                write!(
                    f,
                    "slider-crank rod of length {crank_length_m} m cannot reach slider axis (det = {determinant})"
                )
            }
            Self::DegenerateContactNormal { contact } => {
                write!(f, "adhesion contact {contact} has degenerate zero normal")
            }
            Self::ZeroReflectedMobility { inv_inertia } => {
                write!(
                    f,
                    "transmission has zero reflected mobility (mean(J M^-1 J^T) = {inv_inertia})"
                )
            }
            Self::InvalidRange {
                field,
                lower,
                upper,
            } => {
                write!(f, "invalid clamping range {field}: [{lower}, {upper}]")
            }
        }
    }
}

impl std::error::Error for TransmissionError {}

impl From<ArticulatedError> for TransmissionError {
    fn from(err: ArticulatedError) -> Self {
        Self::Articulated(err)
    }
}

impl From<GaError> for TransmissionError {
    fn from(err: GaError) -> Self {
        Self::Geometry(err)
    }
}

/// Rigid site frame attached to an articulated link (or world when `link == None`).
///
/// `link_from_site` maps site-local coordinates into the owning link frame
/// (or world coordinates for a world-fixed site).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteSpec {
    /// Owning link index, or `None` for the inertial world frame.
    pub link: Option<usize>,
    /// Rigid transform mapping site-local points/vectors into the owning frame.
    pub link_from_site: Se3,
}

impl SiteSpec {
    /// Attach a site frame to `link`.
    #[must_use]
    pub const fn on_link(link: usize, link_from_site: Se3) -> Self {
        Self {
            link: Some(link),
            link_from_site,
        }
    }

    /// Attach a translation-only site (identity orientation) to `link`.
    pub fn on_link_point(link: usize, point_local: Vec3) -> Result<Self, TransmissionError> {
        validate_vec3("site.point_local", point_local)?;
        Ok(Self {
            link: Some(link),
            link_from_site: Se3::from_parts(So3::identity(), point_local)?,
        })
    }

    /// Declare a world-fixed site frame.
    #[must_use]
    pub const fn world(world_from_site: Se3) -> Self {
        Self {
            link: None,
            link_from_site: world_from_site,
        }
    }

    /// Declare a translation-only world-fixed site (identity orientation).
    pub fn world_point(point_world: Vec3) -> Result<Self, TransmissionError> {
        validate_vec3("site.point_world", point_world)?;
        Ok(Self {
            link: None,
            link_from_site: Se3::from_parts(So3::identity(), point_world)?,
        })
    }
}

/// Explicit linear + angular gear pair for spatial [`Transmission::Site`] and
/// multi-DoF joint transmissions, eliminating `[angular, linear]` vs
/// `[linear, angular]` ordering ambiguity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialGear {
    /// Translational gear `[fx, fy, fz]` (MuJoCo `gear[0..3]`).
    pub linear: Vec3,
    /// Rotational gear `[tx, ty, tz]` (MuJoCo `gear[3..6]`).
    pub angular: Vec3,
}

impl SpatialGear {
    /// Zero spatial gear.
    pub const ZERO: Self = Self {
        linear: ZERO_VEC3,
        angular: ZERO_VEC3,
    };

    /// Purely translational spatial gear.
    #[must_use]
    pub const fn linear_only(linear: Vec3) -> Self {
        Self {
            linear,
            angular: ZERO_VEC3,
        }
    }

    /// Purely rotational spatial gear.
    #[must_use]
    pub const fn angular_only(angular: Vec3) -> Self {
        Self {
            linear: ZERO_VEC3,
            angular,
        }
    }

    /// Construct a combined translational and rotational spatial gear.
    #[must_use]
    pub const fn new(linear: Vec3, angular: Vec3) -> Self {
        Self { linear, angular }
    }
}

/// How [`Transmission::SliderCrank`] responds when the connecting-rod
/// discriminant `det = (a · v)^2 + r^2 - v · v <= 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BrokenRodPolicy {
    /// MuJoCo-compatible clamp: set `sqrt(det) = 0`, `l = a · v`, `dl/da = v`,
    /// `dl/dv = a`, and mark [`TransmissionEval::broken_rod`] as `true`.
    #[default]
    Clamp,
    /// Refuse with [`TransmissionError::BrokenSliderCrankRod`].
    Refuse,
}

/// Target of a 3-output [`Transmission::So3Geodesic`] orientation transmission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum So3Target {
    /// Direct 3-DOF spherical [`JointKind::Ball`] joint on `link`.
    ///
    /// Lengths are `log(q_joint)` (child-to-parent expmap `[rad]`) and Jacobian
    /// rows are the `3 × 3` identity block on the joint's velocity DOFs.
    BallJoint {
        /// Link carrying the `Ball` joint.
        link: usize,
    },
    /// Relative orientation between `site` and `ref_site`.
    ///
    /// Lengths are `log(R_ref^{-1} * R_site)` (`[rad]`, identical in `ref_site`
    /// and `site` frames); rows project `(J_ang_site - J_ang_ref)` onto the
    /// world-expressed `site` frame axes with common-ancestor DOFs zeroed.
    SitePair {
        /// Controlled site frame.
        site: SiteSpec,
        /// Reference site frame.
        ref_site: SiteSpec,
    },
}

/// Gear specification for [`Transmission::Joint`] and [`Transmission::JointInParent`].
///
/// Matches MuJoCo's `actuator_gear[0..6]` layout (`[linear(3), angular(3)]` for
/// `Free` joints, matching `JointKind::Free` velocity ordering).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointGear {
    /// Scalar gear ratio for `Revolute`, `Prismatic`, or `Helical` joints.
    Scalar(f64),
    /// 3D torque axis for `Ball` joints (child body frame for `Joint`, parent
    /// frame rotated into child body frame for `JointInParent`).
    Ball(Vec3),
    /// 6D wrench gear for `Free` joints (`linear` in joint-parent/world frame,
    /// `angular` in child body frame for `Joint` or parent frame for `JointInParent`).
    Free(SpatialGear),
}

/// Borrowed evaluated state of one tendon supplied to [`Transmission::Tendon`].
///
/// Designed as a clean zero-allocation hook for `w4-tendons-spools-cables`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TendonSnapshot<'a> {
    /// Current tendon length `[m]`.
    pub length: f64,
    /// Dense Jacobian row `d(length)/dq` of length `model.dof_count()`.
    pub jacobian: &'a [f64],
    /// Optional total-actuator-force clamping range `[min, max]` applied
    /// proportionally across all actuators targeting this tendon before
    /// per-actuator `actuator_force_range`.
    pub act_force_range: Option<[f64; 2]>,
}

/// One rigid-body contact candidate consumed by [`Transmission::BodyAdhesion`].
///
/// Sign convention matches [`crate::articulated::contact_geometry::ArticulatedNormalContact`]
/// and MuJoCo `mjTRN_BODY`: `normal_world` points from `link_b` (or world when
/// `None`) toward `link_a`, so positive `J_n * qvel` is separating speed.
/// Averaging `-1 / k * sum(J_n)` ensures positive actuator force pulls `link_a`
/// and `link_b` together with Newton's third law respected.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdhesionContact {
    /// First contacting link (pushed along `+normal_world` by repulsion).
    pub link_a: usize,
    /// Second contacting link (pushed along `-normal_world` by repulsion), or
    /// `None` for a static world surface.
    pub link_b: Option<usize>,
    /// Contact witness point in world coordinates `[m]`.
    pub point_world: Vec3,
    /// Nonzero separating normal pointing from `link_b` toward `link_a` (world frame).
    pub normal_world: Vec3,
    /// Signed normal separation `[m]` (`<= 0` touching/penetrating, `> 0` gap).
    pub gap_m: f64,
    /// Nonnegative adhesion activation margin `[m]` (`gap_m <= margin_m` engages).
    pub margin_m: f64,
    /// Whether both contacting geometries are rigid (`false` excludes flex contacts).
    pub is_rigid: bool,
}

impl AdhesionContact {
    /// Build an active/in-gap rigid adhesion contact from a prepared
    /// [`NormalContactGeometry`] record.
    #[must_use]
    pub fn from_normal_geometry(geometry: &NormalContactGeometry, margin_m: f64) -> Self {
        Self {
            link_a: geometry.first.point.link_index,
            link_b: geometry.second.map(|side| side.point.link_index),
            point_world: geometry.world_point,
            normal_world: geometry.axis_world,
            gap_m: geometry.gap,
            margin_m,
            is_rigid: true,
        }
    }

    /// Whether this contact involves `target_link`, is rigid, and lies within
    /// the touching or in-gap adhesion window (`gap_m <= margin_m`).
    #[must_use]
    pub fn engages(&self, target_link: usize) -> bool {
        self.is_rigid
            && (self.link_a == target_link || self.link_b == Some(target_link))
            && self.gap_m <= self.margin_m
    }
}

/// Borrowed external context passed when evaluating transmissions that touch
/// tendons or rigid contacts.
#[derive(Debug, Clone, Copy, Default)]
pub struct TransmissionContext<'a> {
    /// Evaluated tendon snapshots indexed by [`Transmission::Tendon::tendon_index`].
    pub tendons: &'a [TendonSnapshot<'a>],
    /// Rigid-body contact candidates filtered by [`Transmission::BodyAdhesion`].
    pub contacts: &'a [AdhesionContact],
}

/// Orthogonal actuator transmission mapping generalized kinematics `(qpos, qvel)`
/// to actuator lengths, velocities, and Jacobian rows `J` (`out_dim × nv`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Transmission {
    /// Direct joint transmission (`mjTRN_JOINT`).
    Joint {
        /// Link owning the target joint.
        link: usize,
        /// Gear ratio/axis matching the joint's [`JointKind`].
        gear: JointGear,
    },
    /// Joint transmission with multi-DoF rotational gear expressed in the parent
    /// frame (`mjTRN_JOINTINPARENT`). Identical to [`Self::Joint`] for scalar joints.
    JointInParent {
        /// Link owning the target joint.
        link: usize,
        /// Gear ratio/axis matching the joint's [`JointKind`].
        gear: JointGear,
    },
    /// Scalar tendon transmission hook (`mjTRN_TENDON`).
    Tendon {
        /// Index into [`TransmissionContext::tendons`].
        tendon_index: usize,
        /// Scalar gear multiplier applied to tendon length and Jacobian.
        gear: f64,
    },
    /// Spatial site transmission (`mjTRN_SITE`), with optional `ref_site`.
    ///
    /// When `ref_site` is `None`, length is `0` and `gear` is expressed in
    /// `site`'s frame. When `ref_site` is `Some`, relative translation and
    /// relative `SO(3)` rotation are measured in `ref_site`'s frame, `gear` is
    /// expressed in `ref_site`'s frame, and common-ancestor DOFs are zeroed
    /// (`engine_core_smooth.c:1759-1895`).
    Site {
        /// Controlled site frame.
        site: SiteSpec,
        /// Optional reference site frame.
        ref_site: Option<SiteSpec>,
        /// Linear and angular spatial gear.
        gear: SpatialGear,
    },
    /// Slider-crank connecting-rod transmission (`mjTRN_SLIDERCRANK`).
    ///
    /// With unit slider axis `a` (the local `+Z` axis of `slider_site`, matching
    /// MuJoCo's `site_xmat` column 2) and offset `v = p_crank - p_slider`:
    /// `l = a · v - sqrt((a · v)^2 + r^2 - v · v)`, scaled by `gear`.
    SliderCrank {
        /// Crank pin site (`id` in MuJoCo).
        crank_site: SiteSpec,
        /// Slider axis site (`idslider` in MuJoCo; its local `+Z` axis is `a`).
        slider_site: SiteSpec,
        /// Connecting-rod length `r > 0` `[m]`.
        crank_length_m: f64,
        /// Scalar gear ratio applied to length and Jacobian.
        gear: f64,
        /// Guard policy when `det = (a · v)^2 + r^2 - v · v <= 0`.
        broken_rod: BrokenRodPolicy,
    },
    /// Body-level adhesive contact transmission (`mjTRN_BODY`).
    ///
    /// Averages `-1 / k * sum(J_n)` across all `k` rigid contacts touching or
    /// within gap (`gap_m <= margin_m`) on `link`. Yields zero Jacobian when
    /// `k == 0`.
    BodyAdhesion {
        /// Target adhesive link (e.g. suction cup or magnetic gripper pad).
        link: usize,
    },
    /// 3-output geodesic `SO(3)` orientation transmission (`mjTRN_SO3`).
    So3Geodesic {
        /// `Ball` joint or `site` + `ref_site` pair.
        target: So3Target,
    },
}

impl Transmission {
    /// Construct a scalar [`Transmission::Joint`] with ratio `gear`.
    #[must_use]
    pub const fn scalar_joint(link: usize, gear: f64) -> Self {
        Self::Joint {
            link,
            gear: JointGear::Scalar(gear),
        }
    }

    /// Number of scalar force/length outputs (`out_dim`) of this transmission.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        match self {
            Self::So3Geodesic { .. } => 3,
            Self::Joint { .. }
            | Self::JointInParent { .. }
            | Self::Tendon { .. }
            | Self::Site { .. }
            | Self::SliderCrank { .. }
            | Self::BodyAdhesion { .. } => 1,
        }
    }

    /// Default control input dimension when paired with a matching position/effort law.
    ///
    /// Note that MIMO laws (such as PID with `[pos, vel, ff]` or `SO(3)` with a
    /// 4-element quaternion setpoint) may choose a `ctrl_dim` independent of
    /// [`Self::out_dim`].
    #[must_use]
    pub const fn default_ctrl_dim(&self) -> usize {
        self.out_dim()
    }

    /// Whether this transmission is [`Transmission::So3Geodesic`] (requiring
    /// norm-preserving force clamping).
    #[must_use]
    pub const fn is_so3(&self) -> bool {
        matches!(self, Self::So3Geodesic { .. })
    }

    /// Target tendon index if this is a [`Transmission::Tendon`].
    #[must_use]
    pub const fn tendon_index(&self) -> Option<usize> {
        match self {
            Self::Tendon { tendon_index, .. } => Some(*tendon_index),
            _ => None,
        }
    }

    /// Rotational setpoint wrap period `2 * pi * ||gear||` for continuous
    /// rotational transmissions, or `None` when wrapping does not apply.
    ///
    /// Returns `Some(2 * pi * ||gear||)` for:
    /// - unlimited `Revolute` joints (`limits().is_none()`) with nonzero `gear`,
    /// - `Ball` joints with nonzero `||gear||`,
    /// - `Site` + `ref_site` with zero linear gear and nonzero angular gear.
    #[must_use]
    pub fn rotational_wrap_period(&self, model: &ArticulatedModel) -> Option<f64> {
        match *self {
            Self::Joint { link, gear } | Self::JointInParent { link, gear } => {
                let joint = model.links().get(link)?.joint();
                match (joint.kind(), gear) {
                    (JointKind::Revolute, JointGear::Scalar(g)) if joint.limits().is_none() => {
                        let period = TAU * g.abs();
                        (period.is_finite() && period > 0.0).then_some(period)
                    }
                    (JointKind::Ball, JointGear::Ball(v)) => {
                        let period = TAU * v.norm();
                        (period.is_finite() && period > 0.0).then_some(period)
                    }
                    _ => None,
                }
            }
            Self::Site {
                ref_site: Some(_),
                gear,
                ..
            } => {
                if gear.linear.x == 0.0 && gear.linear.y == 0.0 && gear.linear.z == 0.0 {
                    let period = TAU * gear.angular.norm();
                    (period.is_finite() && period > 0.0).then_some(period)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Validate that all indices and numeric parameters are valid for `model`.
    pub fn validate(&self, model: &ArticulatedModel) -> Result<(), TransmissionError> {
        let link_count = model.link_count();
        match *self {
            Self::Joint { link, gear } | Self::JointInParent { link, gear } => {
                check_link(link, link_count)?;
                let kind = model.links()[link].joint().kind();
                match (kind, gear) {
                    (JointKind::Fixed, _) => {
                        return Err(TransmissionError::FixedJointTarget { link });
                    }
                    (
                        JointKind::Revolute | JointKind::Prismatic | JointKind::Helical,
                        JointGear::Scalar(g),
                    ) => {
                        check_finite("transmission.gear", g)?;
                    }
                    (JointKind::Ball, JointGear::Ball(v)) => {
                        validate_vec3("transmission.gear", v)?;
                    }
                    (JointKind::Free, JointGear::Free(sg)) => {
                        validate_vec3("transmission.gear.linear", sg.linear)?;
                        validate_vec3("transmission.gear.angular", sg.angular)?;
                    }
                    (_, JointGear::Scalar(_)) => {
                        return Err(TransmissionError::IncompatibleJointKind {
                            link,
                            expected: "scalar joint (Revolute/Prismatic/Helical)",
                            got: kind,
                        });
                    }
                    (_, JointGear::Ball(_)) => {
                        return Err(TransmissionError::IncompatibleJointKind {
                            link,
                            expected: "Ball",
                            got: kind,
                        });
                    }
                    (_, JointGear::Free(_)) => {
                        return Err(TransmissionError::IncompatibleJointKind {
                            link,
                            expected: "Free",
                            got: kind,
                        });
                    }
                }
            }
            Self::Tendon { gear, .. } => {
                check_finite("transmission.tendon.gear", gear)?;
            }
            Self::Site {
                site,
                ref_site,
                gear,
            } => {
                check_site(site, link_count)?;
                if let Some(rs) = ref_site {
                    check_site(rs, link_count)?;
                }
                validate_vec3("transmission.site.gear.linear", gear.linear)?;
                validate_vec3("transmission.site.gear.angular", gear.angular)?;
            }
            Self::SliderCrank {
                crank_site,
                slider_site,
                crank_length_m,
                gear,
                ..
            } => {
                check_site(crank_site, link_count)?;
                check_site(slider_site, link_count)?;
                if !crank_length_m.is_finite() || crank_length_m <= 0.0 {
                    return Err(TransmissionError::InvalidParameter {
                        field: "transmission.slider_crank.crank_length_m",
                        value: crank_length_m,
                    });
                }
                check_finite("transmission.slider_crank.gear", gear)?;
            }
            Self::BodyAdhesion { link } => {
                check_link(link, link_count)?;
            }
            Self::So3Geodesic { target } => match target {
                So3Target::BallJoint { link } => {
                    check_link(link, link_count)?;
                    let kind = model.links()[link].joint().kind();
                    if kind != JointKind::Ball {
                        return Err(TransmissionError::IncompatibleJointKind {
                            link,
                            expected: "Ball",
                            got: kind,
                        });
                    }
                }
                So3Target::SitePair { site, ref_site } => {
                    check_site(site, link_count)?;
                    check_site(ref_site, link_count)?;
                }
            },
        }
        Ok(())
    }
}

/// Evaluated length, velocity (`J * qvel`), and dense row-major Jacobian `J`
/// (`out_dim × nv`) of a single [`Transmission`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransmissionEval {
    /// Active output count (`1` for scalar transmissions, `3` for `So3Geodesic`).
    pub out_dim: usize,
    /// Generalized velocity dimension `nv`.
    pub nv: usize,
    /// Actuator lengths in `length[0..out_dim]`. Unused slots are `0.0`.
    pub length: [f64; MAX_TRANSMISSION_OUT_DIM],
    /// Actuator velocities `J * qvel` in `velocity[0..out_dim]`. Unused slots are `0.0`.
    pub velocity: [f64; MAX_TRANSMISSION_OUT_DIM],
    /// Dense row-major Jacobian `J` (`out_dim * nv` entries).
    pub jacobian: Vec<f64>,
    /// Number of engaged rigid contacts for [`Transmission::BodyAdhesion`] (`0` otherwise).
    pub active_contact_count: usize,
    /// `true` when [`Transmission::SliderCrank`] hit `det <= 0` under [`BrokenRodPolicy::Clamp`].
    pub broken_rod: bool,
}

impl TransmissionEval {
    /// Preallocate evaluation storage for a transmission of `out_dim` outputs on `nv` DOFs.
    #[must_use]
    pub fn new(out_dim: usize, nv: usize) -> Self {
        Self {
            out_dim,
            nv,
            length: [0.0; MAX_TRANSMISSION_OUT_DIM],
            velocity: [0.0; MAX_TRANSMISSION_OUT_DIM],
            jacobian: vec![0.0; out_dim * nv],
            active_contact_count: 0,
            broken_rod: false,
        }
    }

    /// Borrow the active length slice (`&length[0..out_dim]`).
    #[must_use]
    pub fn lengths(&self) -> &[f64] {
        &self.length[..self.out_dim]
    }

    /// Borrow the active velocity slice (`&velocity[0..out_dim]`).
    #[must_use]
    pub fn velocities(&self) -> &[f64] {
        &self.velocity[..self.out_dim]
    }

    /// Borrow Jacobian row `row` (`0..out_dim`, length `nv`).
    #[must_use]
    pub fn row(&self, row: usize) -> &[f64] {
        let start = row * self.nv;
        &self.jacobian[start..start + self.nv]
    }

    /// Accumulate `qfrc += J^T * force` into `qfrc` (length `nv`).
    pub fn accumulate_transpose_into(
        &self,
        force: &[f64],
        qfrc: &mut [f64],
    ) -> Result<(), TransmissionError> {
        if force.len() != self.out_dim {
            return Err(TransmissionError::LengthMismatch {
                field: "transmission.force",
                expected: self.out_dim,
                got: force.len(),
            });
        }
        if qfrc.len() != self.nv {
            return Err(TransmissionError::LengthMismatch {
                field: "transmission.qfrc",
                expected: self.nv,
                got: qfrc.len(),
            });
        }
        for (r, &f_r) in force.iter().enumerate() {
            check_finite("transmission.force", f_r)?;
            let row = self.row(r);
            for (dst, &j_rc) in qfrc.iter_mut().zip(row) {
                *dst += j_rc * f_r;
            }
        }
        Ok(())
    }
}

/// Precomputed link world poses and body-frame spatial Jacobians reusable across
/// many transmissions at the same `(qpos, qvel)`.
#[derive(Debug, Clone)]
pub struct TransmissionKinematics {
    kinematics: Kinematics,
    body_jacobians: Vec<Twist>,
    link_count: usize,
    nv: usize,
}

impl TransmissionKinematics {
    /// Compute world link poses and exact body-frame spatial Jacobians at
    /// `(qpos, qvel)` using strictly public `crate::articulated` items.
    pub fn prepare(
        model: &ArticulatedModel,
        base: BaseState,
        qpos: &[f64],
        qvel: &[f64],
    ) -> Result<Self, TransmissionError> {
        let kinematics = forward_kinematics(model, base, qpos, qvel)?;
        let link_count = model.link_count();
        let nv = model.dof_count();
        let mut body_jacobians = vec![Twist::zero(); link_count * nv];
        fill_body_jacobians(model, qpos, &mut body_jacobians)?;
        Ok(Self {
            kinematics,
            body_jacobians,
            link_count,
            nv,
        })
    }

    /// Borrow the underlying forward kinematics receipt.
    #[must_use]
    pub const fn kinematics(&self) -> &Kinematics {
        &self.kinematics
    }

    /// Number of links in the prepared snapshot.
    #[must_use]
    pub const fn link_count(&self) -> usize {
        self.link_count
    }

    /// Number of generalized velocity DOFs in the prepared snapshot.
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.nv
    }

    /// World pose of a [`SiteSpec`].
    pub fn site_pose(&self, site: SiteSpec) -> Result<Se3, TransmissionError> {
        match site.link {
            Some(link) => {
                check_link(link, self.link_count)?;
                Ok(self.kinematics.world_from_link[link].compose(site.link_from_site)?)
            }
            None => Ok(site.link_from_site),
        }
    }

    fn body_jac_row(&self, link: usize) -> &[Twist] {
        let start = link * self.nv;
        &self.body_jacobians[start..start + self.nv]
    }
}

/// Evaluate one [`Transmission`] from scratch at `(qpos, qvel)`.
pub fn evaluate_transmission(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    transmission: &Transmission,
    context: &TransmissionContext<'_>,
) -> Result<TransmissionEval, TransmissionError> {
    let prepared = TransmissionKinematics::prepare(model, base, qpos, qvel)?;
    let mut out = TransmissionEval::new(transmission.out_dim(), model.dof_count());
    evaluate_transmission_into(
        model,
        &prepared,
        qpos,
        qvel,
        transmission,
        context,
        &mut out,
    )?;
    Ok(out)
}

/// Evaluate one [`Transmission`] into caller-owned `out` without reallocating
/// when `out.jacobian` already has length `transmission.out_dim() * nv`.
#[allow(clippy::too_many_lines)]
pub fn evaluate_transmission_into(
    model: &ArticulatedModel,
    prepared: &TransmissionKinematics,
    qpos: &[f64],
    qvel: &[f64],
    transmission: &Transmission,
    context: &TransmissionContext<'_>,
    out: &mut TransmissionEval,
) -> Result<(), TransmissionError> {
    transmission.validate(model)?;
    let link_count = model.link_count();
    let nv = model.dof_count();
    let nq = model.qpos_count();
    if prepared.link_count != link_count || prepared.nv != nv {
        return Err(TransmissionError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }
    if qpos.len() != nq {
        return Err(TransmissionError::LengthMismatch {
            field: "qpos",
            expected: nq,
            got: qpos.len(),
        });
    }
    if qvel.len() != nv {
        return Err(TransmissionError::LengthMismatch {
            field: "qvel",
            expected: nv,
            got: qvel.len(),
        });
    }
    check_finite_slice("qpos", qpos)?;
    check_finite_slice("qvel", qvel)?;

    let out_dim = transmission.out_dim();
    out.out_dim = out_dim;
    out.nv = nv;
    out.length = [0.0; MAX_TRANSMISSION_OUT_DIM];
    out.velocity = [0.0; MAX_TRANSMISSION_OUT_DIM];
    out.active_contact_count = 0;
    out.broken_rod = false;
    let needed = out_dim * nv;
    if out.jacobian.len() != needed {
        out.jacobian.resize(needed, 0.0);
    }
    out.jacobian.fill(0.0);

    match *transmission {
        Transmission::Joint { link, gear } => {
            eval_joint_transmission(model, qpos, link, gear, false, out)?;
        }
        Transmission::JointInParent { link, gear } => {
            eval_joint_transmission(model, qpos, link, gear, true, out)?;
        }
        Transmission::Tendon { tendon_index, gear } => {
            let Some(snapshot) = context.tendons.get(tendon_index) else {
                return Err(TransmissionError::InvalidTendonIndex {
                    tendon: tendon_index,
                    tendon_count: context.tendons.len(),
                });
            };
            check_finite("tendon.length", snapshot.length)?;
            if snapshot.jacobian.len() != nv {
                return Err(TransmissionError::LengthMismatch {
                    field: "tendon.jacobian",
                    expected: nv,
                    got: snapshot.jacobian.len(),
                });
            }
            check_finite_slice("tendon.jacobian", snapshot.jacobian)?;
            if let Some(range) = snapshot.act_force_range {
                validate_range("tendon.act_force_range", range)?;
            }
            out.length[0] = snapshot.length * gear;
            for (dst, &src) in out.jacobian[..nv].iter_mut().zip(snapshot.jacobian) {
                *dst = src * gear;
            }
        }
        Transmission::Site {
            site,
            ref_site,
            gear,
        } => {
            eval_site_transmission(model, prepared, site, ref_site, gear, out)?;
        }
        Transmission::SliderCrank {
            crank_site,
            slider_site,
            crank_length_m,
            gear,
            broken_rod,
        } => {
            eval_slider_crank_transmission(
                prepared,
                crank_site,
                slider_site,
                crank_length_m,
                gear,
                broken_rod,
                out,
            )?;
        }
        Transmission::BodyAdhesion { link } => {
            eval_body_adhesion_transmission(model, prepared, link, context.contacts, out)?;
        }
        Transmission::So3Geodesic { target } => {
            eval_so3_transmission(model, prepared, qpos, target, out)?;
        }
    }

    // Compute exact actuator velocity ldot = J * qvel and verify finiteness.
    for r in 0..out_dim {
        check_finite("transmission.length", out.length[r])?;
        let row = &out.jacobian[r * nv..(r + 1) * nv];
        check_finite_slice("transmission.jacobian", row)?;
        let mut vel = 0.0;
        for (&j_rc, &v_c) in row.iter().zip(qvel) {
            vel += j_rc * v_c;
        }
        check_finite("transmission.velocity", vel)?;
        out.velocity[r] = vel;
    }

    Ok(())
}

/// Geodesic orientation error `log(current^{-1} * target)` in `current`'s body
/// frame (`[rad]`), matching MuJoCo's `mji_subQuat(q_tgt, q_cur)`.
pub fn so3_geodesic_error(target: So3, current: So3) -> Result<Vec3, TransmissionError> {
    Ok(target.body_minus(current)?.angular)
}

/// Convert an exponential-map rotation vector `[rad]` to a validated [`So3`].
pub fn expmap_to_so3(expmap: Vec3) -> Result<So3, TransmissionError> {
    validate_vec3("expmap", expmap)?;
    Ok(So3::exp(So3Tangent::new(expmap))?)
}

/// Compute `reflected_mass = 1 / mean_k(J_k M^{-1} J_k^T)` using a prefactored
/// [`TreeSparseFactor`] at `qpos0` (`engine_setconst.c:1876-1893`).
///
/// Refuses when `nv == 0` or `mean_k(J_k M^{-1} J_k^T) <= MIN_REFLECTED_INV_INERTIA`.
pub fn reflected_mass_from_factor(
    factor: &TreeSparseFactor,
    eval: &TransmissionEval,
) -> Result<f64, TransmissionError> {
    if eval.out_dim == 0 || eval.nv == 0 {
        return Err(TransmissionError::ZeroReflectedMobility { inv_inertia: 0.0 });
    }
    let mut solved = vec![0.0; eval.nv];
    reflected_mass_from_factor_scratch(factor, eval, &mut solved)
}

/// Allocation-free variant of [`reflected_mass_from_factor`] using caller
/// scratch `solved` (length `eval.nv`).
pub fn reflected_mass_from_factor_scratch(
    factor: &TreeSparseFactor,
    eval: &TransmissionEval,
    solved: &mut [f64],
) -> Result<f64, TransmissionError> {
    if eval.out_dim == 0 || eval.nv == 0 {
        return Err(TransmissionError::ZeroReflectedMobility { inv_inertia: 0.0 });
    }
    if solved.len() != eval.nv {
        return Err(TransmissionError::LengthMismatch {
            field: "reflected_mass.scratch",
            expected: eval.nv,
            got: solved.len(),
        });
    }
    let mut inv_sum = 0.0;
    for r in 0..eval.out_dim {
        let row = eval.row(r);
        factor.solve_into(row, solved)?;
        let mut w_r = 0.0;
        for (&j_c, &y_c) in row.iter().zip(solved.iter()) {
            w_r += j_c * y_c;
        }
        check_finite("reflected_mass.row_inv_inertia", w_r)?;
        inv_sum += w_r;
    }
    let inv_mean = inv_sum / (eval.out_dim as f64);
    if !inv_mean.is_finite() || inv_mean <= MIN_REFLECTED_INV_INERTIA {
        return Err(TransmissionError::ZeroReflectedMobility {
            inv_inertia: inv_mean,
        });
    }
    let mass = 1.0 / inv_mean;
    check_finite("reflected_mass", mass)?;
    Ok(mass)
}

/// Compute MuJoCo's `actuator_acc0[k] = ||M^{-1} J_k^T||_2` for each output row
/// `k in 0..eval.out_dim` (`engine_setconst.c:1474-1480`).
pub fn actuator_acc0_from_factor(
    factor: &TreeSparseFactor,
    eval: &TransmissionEval,
    solved_scratch: &mut [f64],
    acc0_out: &mut [f64],
) -> Result<(), TransmissionError> {
    if solved_scratch.len() != eval.nv {
        return Err(TransmissionError::LengthMismatch {
            field: "actuator_acc0.scratch",
            expected: eval.nv,
            got: solved_scratch.len(),
        });
    }
    if acc0_out.len() != eval.out_dim {
        return Err(TransmissionError::LengthMismatch {
            field: "actuator_acc0.out",
            expected: eval.out_dim,
            got: acc0_out.len(),
        });
    }
    for (r, dst) in acc0_out.iter_mut().enumerate() {
        let row = eval.row(r);
        factor.solve_into(row, solved_scratch)?;
        let mut norm_sq = 0.0;
        for &y_c in solved_scratch.iter() {
            norm_sq += y_c * y_c;
        }
        let acc = det::sqrt(norm_sq);
        check_finite("actuator_acc0", acc)?;
        *dst = acc;
    }
    Ok(())
}

/// Convenience helper: assemble and factor `M(qpos0)` via CRBA + tree-sparse
/// LDLᵀ, evaluate `transmission` at `qpos0`, and return `reflected_mass`.
pub fn reflected_mass_at(
    model: &ArticulatedModel,
    base: BaseState,
    qpos0: &[f64],
    transmission: &Transmission,
    context: &TransmissionContext<'_>,
) -> Result<f64, TransmissionError> {
    let nv = model.dof_count();
    if nv == 0 {
        return Err(TransmissionError::ZeroReflectedMobility { inv_inertia: 0.0 });
    }
    let zero_vel = vec![0.0; nv];
    let eval = evaluate_transmission(model, base, qpos0, &zero_vel, transmission, context)?;
    let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
    let mut workspace = ArticulatedWorkspace::new(model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    crba_into(model, qpos0, &mut workspace, &mut mass)?;
    let mut factor = TreeSparseFactor::new(&pattern);
    factor.factor_into(&mass)?;
    reflected_mass_from_factor(&factor, &eval)
}

/// Convert dimensionless damping ratio `zeta` (`dampratio`) to actuator-space
/// derivative gain `kv = 2 * zeta * sqrt(kp * reflected_mass)`.
pub fn dampratio_kv(
    kp: f64,
    dampratio: f64,
    reflected_mass: f64,
) -> Result<f64, TransmissionError> {
    if !kp.is_finite() || kp < 0.0 {
        return Err(TransmissionError::InvalidParameter {
            field: "dampratio_kv.kp",
            value: kp,
        });
    }
    if !dampratio.is_finite() || dampratio < 0.0 {
        return Err(TransmissionError::InvalidParameter {
            field: "dampratio_kv.dampratio",
            value: dampratio,
        });
    }
    if !reflected_mass.is_finite() || reflected_mass < 0.0 {
        return Err(TransmissionError::InvalidParameter {
            field: "dampratio_kv.reflected_mass",
            value: reflected_mass,
        });
    }
    let prod = kp * reflected_mass;
    let kv = 2.0 * dampratio * det::sqrt(prod);
    check_finite("dampratio_kv.kv", kv)?;
    Ok(kv)
}

/// Per-actuator metadata for the canonical actuation clamping pipeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActuatorClampDescriptor<'a> {
    /// Control input width (`ctrl_dim`) sliced from the caller's control vector.
    pub ctrl_dim: usize,
    /// Optional per-channel control clamp `[min, max]` applied first.
    pub ctrl_range: Option<[f64; 2]>,
    /// Optional per-actuator force clamp `[min, max]` applied after tendon
    /// proportional scaling. For [`Transmission::So3Geodesic`], clamps the
    /// Euclidean norm `||f|| <= max` (preserving torque direction; requires `max >= 0`).
    pub force_range: Option<[f64; 2]>,
    /// Target transmission metadata (used for `out_dim`, `is_so3`, and `tendon_index`).
    pub transmission: &'a Transmission,
    /// Evaluated transmission lengths, velocities, and Jacobian rows at `(qpos, qvel)`.
    pub eval: &'a TransmissionEval,
}

/// Full stage-by-stage receipt of [`apply_canonical_clamping_pipeline`].
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalActuationResult {
    /// Clamped raw controls (flat, sum of `ctrl_dim`).
    pub ctrl_clamped: Vec<f64>,
    /// Controls after the optional delay stage (flat, sum of `ctrl_dim`).
    pub ctrl_delayed: Vec<f64>,
    /// Raw forces returned by `act -> force` (flat, sum of `out_dim`).
    pub force_raw: Vec<f64>,
    /// Forces after proportional tendon total-force scaling (flat, sum of `out_dim`).
    pub force_post_tendon: Vec<f64>,
    /// Forces after per-actuator `actuator_force_range` clamp (norm-preserving for SO(3)).
    pub force_clamped: Vec<f64>,
    /// Per-actuator flag set when `actuator_force_range` modified its output.
    pub actuator_saturated: Vec<bool>,
    /// Projected generalized force `J^T * force_clamped` before `jnt_actgravcomp`.
    pub qfrc_projected: Vec<f64>,
    /// Unclamped actuator generalized force `J^T * force_clamped + qfrc_actgravcomp`.
    pub qfrc_actuator_unclamped: Vec<f64>,
    /// Final clamped generalized actuator force after `jnt_actfrcrange`.
    pub qfrc_actuator: Vec<f64>,
    /// Per-DOF flag set when `jnt_actfrcrange` (or `joint.limits().effort()`) clamped the DOF.
    pub joint_saturated: Vec<bool>,
}

/// Execute the exact canonical MuJoCo 4.1.1 actuation clamping order across a
/// bank of actuators without coupling `fs-mbd` to `fs-control`:
///
/// 1. `ctrl` clamp (`ctrl_range`),
/// 2. `delay` stage (`delay_fn(actuator_idx, ctrl_clamped, ctrl_delayed_out)`),
/// 3. `act -> force` stage (`act_force_fn(actuator_idx, ctrl_delayed, eval, force_out)`),
/// 4. tendon total-force proportional scaling (`tendon_force_ranges`),
/// 5. `actuator_force_range` clamp (component-wise for scalar/general;
///    norm-preserving `||f|| <= range[1]` for [`Transmission::So3Geodesic`]),
/// 6. generalized projection `qfrc = sum_i J_i^T * force_i`,
/// 7. `jnt_actgravcomp` addition on every joint with `joint.act_gravcomp() == true`
///    **before** joint-level clamping,
/// 8. `jnt_actfrcrange` clamp (using `jnt_actfrcrange_override[link]` when
///    provided and `Some`, else symmetric `[-effort, +effort]` from
///    `joint.limits()`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn apply_canonical_clamping_pipeline<E, FDelay, FActForce>(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    gravity_world: Vec3,
    actuators: &[ActuatorClampDescriptor<'_>],
    raw_ctrl: &[f64],
    tendon_force_ranges: &[Option<[f64; 2]>],
    jnt_actfrcrange_override: Option<&[Option<[f64; 2]>]>,
    mut delay_fn: FDelay,
    mut act_force_fn: FActForce,
) -> Result<CanonicalActuationResult, E>
where
    E: From<TransmissionError>,
    FDelay: FnMut(usize, &[f64], &mut [f64]) -> Result<(), E>,
    FActForce: FnMut(usize, &[f64], &TransmissionEval, &mut [f64]) -> Result<(), E>,
{
    let nv = model.dof_count();
    let link_count = model.link_count();
    if let Some(overrides) = jnt_actfrcrange_override {
        if overrides.len() != link_count {
            return Err(TransmissionError::LengthMismatch {
                field: "jnt_actfrcrange_override",
                expected: link_count,
                got: overrides.len(),
            }
            .into());
        }
        for r in overrides.iter().flatten() {
            validate_range("jnt_actfrcrange_override", *r)?;
        }
    }
    for r in tendon_force_ranges.iter().flatten() {
        validate_range("tendon_force_range", *r)?;
    }

    let mut total_ctrl = 0usize;
    let mut total_out = 0usize;
    for desc in actuators {
        if let Some(cr) = desc.ctrl_range {
            validate_range("actuator.ctrl_range", cr)?;
        }
        if let Some(fr) = desc.force_range {
            validate_range("actuator.force_range", fr)?;
            if desc.transmission.is_so3() && fr[1] < 0.0 {
                return Err(TransmissionError::InvalidRange {
                    field: "actuator.so3_force_range",
                    lower: fr[0],
                    upper: fr[1],
                }
                .into());
            }
        }
        let od = desc.transmission.out_dim();
        if desc.eval.out_dim != od || desc.eval.nv != nv {
            return Err(TransmissionError::LengthMismatch {
                field: "actuator.eval",
                expected: od * nv,
                got: desc.eval.out_dim * desc.eval.nv,
            }
            .into());
        }
        if let Some(tid) = desc.transmission.tendon_index() {
            if tid >= tendon_force_ranges.len() {
                return Err(TransmissionError::InvalidTendonIndex {
                    tendon: tid,
                    tendon_count: tendon_force_ranges.len(),
                }
                .into());
            }
        }
        total_ctrl += desc.ctrl_dim;
        total_out += od;
    }

    if raw_ctrl.len() != total_ctrl {
        return Err(TransmissionError::LengthMismatch {
            field: "raw_ctrl",
            expected: total_ctrl,
            got: raw_ctrl.len(),
        }
        .into());
    }
    check_finite_slice("raw_ctrl", raw_ctrl)?;

    // Stages 1 -> 2 -> 3: ctrl clamp -> delay -> act -> force
    let mut ctrl_clamped = vec![0.0; total_ctrl];
    let mut ctrl_delayed = vec![0.0; total_ctrl];
    let mut force_raw = vec![0.0; total_out];
    let mut c_off = 0usize;
    let mut o_off = 0usize;
    for (idx, desc) in actuators.iter().enumerate() {
        let cd = desc.ctrl_dim;
        let od = desc.transmission.out_dim();
        let src_c = &raw_ctrl[c_off..c_off + cd];
        let dst_c = &mut ctrl_clamped[c_off..c_off + cd];
        if let Some([lo, hi]) = desc.ctrl_range {
            for (d, &s) in dst_c.iter_mut().zip(src_c) {
                *d = s.clamp(lo, hi);
            }
        } else {
            dst_c.copy_from_slice(src_c);
        }
        let dst_del = &mut ctrl_delayed[c_off..c_off + cd];
        delay_fn(idx, dst_c, dst_del)?;
        check_finite_slice("ctrl_delayed", dst_del)?;

        let dst_f = &mut force_raw[o_off..o_off + od];
        act_force_fn(idx, dst_del, desc.eval, dst_f)?;
        check_finite_slice("force_raw", dst_f)?;

        c_off += cd;
        o_off += od;
    }

    // Stage 4: proportional scaling of total actuator force per limited tendon
    let mut force_post_tendon = force_raw.clone();
    if !tendon_force_ranges.is_empty() {
        let mut tendon_totals = vec![0.0; tendon_force_ranges.len()];
        let mut off = 0usize;
        for desc in actuators {
            let od = desc.transmission.out_dim();
            if let Some(tid) = desc.transmission.tendon_index() {
                if tendon_force_ranges[tid].is_some() {
                    tendon_totals[tid] += force_post_tendon[off];
                }
            }
            off += od;
        }
        let mut off = 0usize;
        for desc in actuators {
            let od = desc.transmission.out_dim();
            if let Some(tid) = desc.transmission.tendon_index() {
                if let Some([lo, hi]) = tendon_force_ranges[tid] {
                    let total = tendon_totals[tid];
                    if total != 0.0 {
                        if total < lo {
                            force_post_tendon[off] *= lo / total;
                        } else if total > hi {
                            force_post_tendon[off] *= hi / total;
                        }
                    }
                }
            }
            off += od;
        }
        check_finite_slice("force_post_tendon", &force_post_tendon)?;
    }

    // Stage 5: per-actuator force_range (norm-preserving for SO(3))
    let mut force_clamped = force_post_tendon.clone();
    let mut actuator_saturated = vec![false; actuators.len()];
    let mut off = 0usize;
    for (idx, desc) in actuators.iter().enumerate() {
        let od = desc.transmission.out_dim();
        if let Some([lo, hi]) = desc.force_range {
            let f = &mut force_clamped[off..off + od];
            if desc.transmission.is_so3() {
                let norm = det::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
                check_finite("so3.force_norm", norm)?;
                if norm > hi {
                    let scale = hi / norm;
                    f[0] *= scale;
                    f[1] *= scale;
                    f[2] *= scale;
                    actuator_saturated[idx] = true;
                }
            } else {
                for entry in f.iter_mut() {
                    let clamped = entry.clamp(lo, hi);
                    if clamped != *entry {
                        actuator_saturated[idx] = true;
                    }
                    *entry = clamped;
                }
            }
        }
        off += od;
    }

    // Stage 6: qfrc_projected = sum_i J_i^T * force_clamped_i
    let mut qfrc_projected = vec![0.0; nv];
    let mut off = 0usize;
    for desc in actuators {
        let od = desc.transmission.out_dim();
        desc.eval
            .accumulate_transpose_into(&force_clamped[off..off + od], &mut qfrc_projected)?;
        off += od;
    }
    check_finite_slice("qfrc_projected", &qfrc_projected)?;

    // Stage 7: add jnt_actgravcomp BEFORE joint-level actuator force clamping
    let qfrc_gravcomp =
        evaluate_gravcomp(model, base, qpos, gravity_world).map_err(TransmissionError::from)?;
    let mut qfrc_actuator_unclamped = qfrc_projected.clone();
    for (link_idx, link) in model.links().iter().enumerate() {
        if !link.joint().act_gravcomp() {
            continue;
        }
        if let Some(va) = model.dof_index(link_idx) {
            for col in 0..link.joint().dof_count() {
                qfrc_actuator_unclamped[va + col] += qfrc_gravcomp[va + col];
            }
        }
    }
    check_finite_slice("qfrc_actuator_unclamped", &qfrc_actuator_unclamped)?;

    // Stage 8: jnt_actfrcrange clamp
    let mut qfrc_actuator = qfrc_actuator_unclamped.clone();
    let mut joint_saturated = vec![false; nv];
    for (link_idx, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(link_idx) else {
            continue;
        };
        let explicit = jnt_actfrcrange_override.and_then(|ov| ov[link_idx]);
        let range = explicit.or_else(|| {
            link.joint().limits().map(|lim| {
                let eff = lim.effort();
                [-eff, eff]
            })
        });
        if let Some([lo, hi]) = range {
            for col in 0..link.joint().dof_count() {
                let d = va + col;
                let unclamped = qfrc_actuator[d];
                let clamped = unclamped.clamp(lo, hi);
                if clamped != unclamped {
                    joint_saturated[d] = true;
                }
                qfrc_actuator[d] = clamped;
            }
        }
    }

    Ok(CanonicalActuationResult {
        ctrl_clamped,
        ctrl_delayed,
        force_raw,
        force_post_tendon,
        force_clamped,
        actuator_saturated,
        qfrc_projected,
        qfrc_actuator_unclamped,
        qfrc_actuator,
        joint_saturated,
    })
}

/// Zero-allocation tail helper executing stages 4–8 (tendon scaling, actuator
/// `forcerange`, `J^T * force`, pre-clamp `jnt_actgravcomp`, `jnt_actfrcrange`)
/// when the caller already computed `forces` and `qfrc_gravcomp`.
#[allow(clippy::too_many_arguments)]
pub fn clamp_and_project_forces_into(
    model: &ArticulatedModel,
    actuators: &[ActuatorClampDescriptor<'_>],
    tendon_force_ranges: &[Option<[f64; 2]>],
    tendon_totals_scratch: &mut [f64],
    qfrc_gravcomp: &[f64],
    jnt_actfrcrange_override: Option<&[Option<[f64; 2]>]>,
    forces_in_out: &mut [f64],
    qfrc_out: &mut [f64],
) -> Result<(), TransmissionError> {
    let nv = model.dof_count();
    let link_count = model.link_count();
    if tendon_totals_scratch.len() != tendon_force_ranges.len() {
        return Err(TransmissionError::LengthMismatch {
            field: "tendon_totals_scratch",
            expected: tendon_force_ranges.len(),
            got: tendon_totals_scratch.len(),
        });
    }
    if qfrc_gravcomp.len() != nv {
        return Err(TransmissionError::LengthMismatch {
            field: "qfrc_gravcomp",
            expected: nv,
            got: qfrc_gravcomp.len(),
        });
    }
    if qfrc_out.len() != nv {
        return Err(TransmissionError::LengthMismatch {
            field: "qfrc_out",
            expected: nv,
            got: qfrc_out.len(),
        });
    }
    if let Some(overrides) = jnt_actfrcrange_override {
        if overrides.len() != link_count {
            return Err(TransmissionError::LengthMismatch {
                field: "jnt_actfrcrange_override",
                expected: link_count,
                got: overrides.len(),
            });
        }
        for r in overrides.iter().flatten() {
            validate_range("jnt_actfrcrange_override", *r)?;
        }
    }
    for r in tendon_force_ranges.iter().flatten() {
        validate_range("tendon_force_range", *r)?;
    }

    let expected_out: usize = actuators.iter().map(|d| d.transmission.out_dim()).sum();
    if forces_in_out.len() != expected_out {
        return Err(TransmissionError::LengthMismatch {
            field: "forces_in_out",
            expected: expected_out,
            got: forces_in_out.len(),
        });
    }
    check_finite_slice("forces_in_out", forces_in_out)?;
    check_finite_slice("qfrc_gravcomp", qfrc_gravcomp)?;

    // Tendon proportional scale
    tendon_totals_scratch.fill(0.0);
    let mut off = 0usize;
    for desc in actuators {
        let od = desc.transmission.out_dim();
        if let Some(fr) = desc.force_range {
            validate_range("actuator.force_range", fr)?;
            if desc.transmission.is_so3() && fr[1] < 0.0 {
                return Err(TransmissionError::InvalidRange {
                    field: "actuator.so3_force_range",
                    lower: fr[0],
                    upper: fr[1],
                });
            }
        }
        if let Some(tid) = desc.transmission.tendon_index() {
            if tid >= tendon_force_ranges.len() {
                return Err(TransmissionError::InvalidTendonIndex {
                    tendon: tid,
                    tendon_count: tendon_force_ranges.len(),
                });
            }
            if tendon_force_ranges[tid].is_some() {
                tendon_totals_scratch[tid] += forces_in_out[off];
            }
        }
        off += od;
    }

    let mut off = 0usize;
    for desc in actuators {
        let od = desc.transmission.out_dim();
        if let Some(tid) = desc.transmission.tendon_index() {
            if let Some([lo, hi]) = tendon_force_ranges[tid] {
                let total = tendon_totals_scratch[tid];
                if total != 0.0 {
                    if total < lo {
                        forces_in_out[off] *= lo / total;
                    } else if total > hi {
                        forces_in_out[off] *= hi / total;
                    }
                }
            }
        }
        if let Some([lo, hi]) = desc.force_range {
            let f = &mut forces_in_out[off..off + od];
            if desc.transmission.is_so3() {
                let norm = det::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
                check_finite("so3.force_norm", norm)?;
                if norm > hi {
                    let scale = hi / norm;
                    f[0] *= scale;
                    f[1] *= scale;
                    f[2] *= scale;
                }
            } else {
                for entry in f.iter_mut() {
                    *entry = entry.clamp(lo, hi);
                }
            }
        }
        off += od;
    }

    qfrc_out.fill(0.0);
    let mut off = 0usize;
    for desc in actuators {
        let od = desc.transmission.out_dim();
        desc.eval
            .accumulate_transpose_into(&forces_in_out[off..off + od], qfrc_out)?;
        off += od;
    }

    for (link_idx, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(link_idx) else {
            continue;
        };
        if link.joint().act_gravcomp() {
            for col in 0..link.joint().dof_count() {
                qfrc_out[va + col] += qfrc_gravcomp[va + col];
            }
        }
        let explicit = jnt_actfrcrange_override.and_then(|ov| ov[link_idx]);
        let range = explicit.or_else(|| {
            link.joint().limits().map(|lim| {
                let eff = lim.effort();
                [-eff, eff]
            })
        });
        if let Some([lo, hi]) = range {
            for col in 0..link.joint().dof_count() {
                qfrc_out[va + col] = qfrc_out[va + col].clamp(lo, hi);
            }
        }
    }

    check_finite_slice("qfrc_out", qfrc_out)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal helpers (using strictly `pub` APIs from `crate::articulated`)
// ---------------------------------------------------------------------------

fn eval_joint_transmission(
    model: &ArticulatedModel,
    qpos: &[f64],
    link: usize,
    gear: JointGear,
    in_parent: bool,
    out: &mut TransmissionEval,
) -> Result<(), TransmissionError> {
    let qa = model
        .qpos_adr(link)
        .ok_or(TransmissionError::FixedJointTarget { link })?;
    let va = model
        .dof_index(link)
        .ok_or(TransmissionError::FixedJointTarget { link })?;
    let kind = model.links()[link].joint().kind();
    match (kind, gear) {
        (JointKind::Revolute | JointKind::Prismatic | JointKind::Helical, JointGear::Scalar(g)) => {
            out.length[0] = qpos[qa] * g;
            out.jacobian[va] = g;
        }
        (JointKind::Ball, JointGear::Ball(gear_vec)) => {
            let q = unit_so3_from_slice(link, &qpos[qa..qa + 4])?;
            let axis = q.log().angular;
            let gear_axis = if in_parent {
                q.inverse().rotate(gear_vec)?
            } else {
                gear_vec
            };
            out.length[0] = axis.dot(gear_axis);
            out.jacobian[va] = gear_axis.x;
            out.jacobian[va + 1] = gear_axis.y;
            out.jacobian[va + 2] = gear_axis.z;
        }
        (JointKind::Free, JointGear::Free(sg)) => {
            out.length[0] = 0.0;
            let gear_rot = if in_parent {
                let q = unit_so3_from_slice(link, &qpos[qa + 3..qa + 7])?;
                q.inverse().rotate(sg.angular)?
            } else {
                sg.angular
            };
            out.jacobian[va] = sg.linear.x;
            out.jacobian[va + 1] = sg.linear.y;
            out.jacobian[va + 2] = sg.linear.z;
            out.jacobian[va + 3] = gear_rot.x;
            out.jacobian[va + 4] = gear_rot.y;
            out.jacobian[va + 5] = gear_rot.z;
        }
        _ => {
            return Err(TransmissionError::IncompatibleJointKind {
                link,
                expected: "matching JointGear variant",
                got: kind,
            });
        }
    }
    Ok(())
}

fn eval_site_transmission(
    model: &ArticulatedModel,
    prepared: &TransmissionKinematics,
    site: SiteSpec,
    ref_site: Option<SiteSpec>,
    gear: SpatialGear,
    out: &mut TransmissionEval,
) -> Result<(), TransmissionError> {
    let nv = prepared.nv;
    let pose_s = prepared.site_pose(site)?;
    let rot_s = pose_s.rotation();
    let row = &mut out.jacobian[..nv];

    let Some(ref_s) = ref_site else {
        out.length[0] = 0.0;
        let Some(link_s) = site.link else {
            return Ok(());
        };
        let force_w = rot_s.rotate(gear.linear)?;
        let torque_w = rot_s.rotate(gear.angular)?;
        let rot_link_s = prepared.kinematics.world_from_link[link_s].rotation();
        let anchor_s = site.link_from_site.translation();
        let j_s = prepared.body_jac_row(link_s);
        for (dst, &col) in row.iter_mut().zip(j_s) {
            let jp = rot_link_s.rotate(col.linear + col.angular.cross(anchor_s))?;
            let jr = rot_link_s.rotate(col.angular)?;
            *dst = force_w.dot(jp) + torque_w.dot(jr);
        }
        return Ok(());
    };

    let pose_r = prepared.site_pose(ref_s)?;
    let rot_r = pose_r.rotation();
    let mut length = 0.0;

    let has_linear = gear.linear.x != 0.0 || gear.linear.y != 0.0 || gear.linear.z != 0.0;
    let has_angular = gear.angular.x != 0.0 || gear.angular.y != 0.0 || gear.angular.z != 0.0;

    if has_linear {
        let diff_w = pose_s.translation() - pose_r.translation();
        let diff_ref = rot_r.inverse().rotate(diff_w)?;
        length += diff_ref.dot(gear.linear);
        let force_w = rot_r.rotate(gear.linear)?;
        accumulate_site_linear_dot(prepared, site, force_w, 1.0, row)?;
        accumulate_site_linear_dot(prepared, ref_s, force_w, -1.0, row)?;
    }

    if has_angular {
        let rel_expmap = rot_s.body_minus(rot_r)?.angular;
        length += rel_expmap.dot(gear.angular);
        let torque_w = rot_r.rotate(gear.angular)?;
        accumulate_site_angular_dot(prepared, site, torque_w, 1.0, row)?;
        accumulate_site_angular_dot(prepared, ref_s, torque_w, -1.0, row)?;
    }

    let common = common_ancestor_link(model, site.link, ref_s.link);
    zero_ancestor_dofs(model, common, row);
    out.length[0] = length;
    Ok(())
}

fn eval_slider_crank_transmission(
    prepared: &TransmissionKinematics,
    crank_site: SiteSpec,
    slider_site: SiteSpec,
    crank_length_m: f64,
    gear: f64,
    broken_rod: BrokenRodPolicy,
    out: &mut TransmissionEval,
) -> Result<(), TransmissionError> {
    let nv = prepared.nv;
    let pose_crank = prepared.site_pose(crank_site)?;
    let pose_slider = prepared.site_pose(slider_site)?;
    let axis_raw = pose_slider.rotation().rotate(UNIT_Z)?;
    let axis_norm = axis_raw.norm();
    let axis = axis_raw.scale(1.0 / axis_norm);
    let vec = pose_crank.translation() - pose_slider.translation();

    let av = axis.dot(vec);
    // Use v_perp = v - (a·v) a so det = r^2 - ||v_perp||^2 avoids cancellation
    // when |a·v| >> r, while agreeing with (a·v)^2 + r^2 - v·v for unit `axis`.
    let v_perp = vec - axis.scale(av);
    let det_val = crank_length_m * crank_length_m - v_perp.dot(v_perp);
    check_finite("slider_crank.det", det_val)?;

    let (raw_length, dlda, dldv) = if det_val <= 0.0 {
        match broken_rod {
            BrokenRodPolicy::Refuse => {
                return Err(TransmissionError::BrokenSliderCrankRod {
                    determinant: det_val,
                    crank_length_m,
                });
            }
            BrokenRodPolicy::Clamp => {
                out.broken_rod = true;
                (av, vec, axis)
            }
        }
    } else {
        let sdet = det::sqrt(det_val);
        let inv_sdet = 1.0 / sdet;
        let coeff = 1.0 - av * inv_sdet;
        let dldv = axis.scale(coeff) + vec.scale(inv_sdet);
        let dlda = vec.scale(coeff);
        validate_vec3("slider_crank.dldv", dldv)?;
        validate_vec3("slider_crank.dlda", dlda)?;
        (av - sdet, dlda, dldv)
    };

    out.length[0] = raw_length * gear;
    let row = &mut out.jacobian[..nv];
    // d(vec)/dq = J_pos_crank - J_pos_slider
    accumulate_site_linear_dot(prepared, crank_site, dldv, gear, row)?;
    accumulate_site_linear_dot(prepared, slider_site, dldv, -gear, row)?;
    // d(axis)/dq = J_ang_slider × axis  =>  dlda · (omega × axis) = (axis × dlda) · omega
    let axis_torque = axis.cross(dlda);
    accumulate_site_angular_dot(prepared, slider_site, axis_torque, gear, row)?;
    Ok(())
}

fn eval_body_adhesion_transmission(
    model: &ArticulatedModel,
    prepared: &TransmissionKinematics,
    target_link: usize,
    contacts: &[AdhesionContact],
    out: &mut TransmissionEval,
) -> Result<(), TransmissionError> {
    let link_count = model.link_count();
    let nv = prepared.nv;
    let row = &mut out.jacobian[..nv];
    let mut count = 0usize;

    for (c_idx, contact) in contacts.iter().enumerate() {
        check_link(contact.link_a, link_count)?;
        if let Some(lb) = contact.link_b {
            check_link(lb, link_count)?;
        }
        validate_vec3("adhesion_contact.point_world", contact.point_world)?;
        validate_vec3("adhesion_contact.normal_world", contact.normal_world)?;
        check_finite("adhesion_contact.gap_m", contact.gap_m)?;
        if !contact.margin_m.is_finite() || contact.margin_m < 0.0 {
            return Err(TransmissionError::InvalidParameter {
                field: "adhesion_contact.margin_m",
                value: contact.margin_m,
            });
        }
        if !contact.engages(target_link) {
            continue;
        }
        let n_norm = contact.normal_world.norm();
        if !n_norm.is_finite() || n_norm == 0.0 {
            return Err(TransmissionError::DegenerateContactNormal { contact: c_idx });
        }
        let normal = contact.normal_world.scale(1.0 / n_norm);
        count += 1;

        accumulate_world_point_dot(
            prepared,
            contact.link_a,
            contact.point_world,
            normal,
            1.0,
            row,
        )?;
        if let Some(lb) = contact.link_b {
            accumulate_world_point_dot(prepared, lb, contact.point_world, normal, -1.0, row)?;
        }
    }

    out.length[0] = 0.0;
    out.active_contact_count = count;
    if count > 0 {
        let scale = -1.0 / (count as f64);
        for entry in row.iter_mut() {
            *entry *= scale;
        }
    }
    Ok(())
}

fn eval_so3_transmission(
    model: &ArticulatedModel,
    prepared: &TransmissionKinematics,
    qpos: &[f64],
    target: So3Target,
    out: &mut TransmissionEval,
) -> Result<(), TransmissionError> {
    let nv = prepared.nv;
    match target {
        So3Target::BallJoint { link } => {
            let qa = model
                .qpos_adr(link)
                .ok_or(TransmissionError::FixedJointTarget { link })?;
            let va = model
                .dof_index(link)
                .ok_or(TransmissionError::FixedJointTarget { link })?;
            let q = unit_so3_from_slice(link, &qpos[qa..qa + 4])?;
            let expmap = q.log().angular;
            out.length = [expmap.x, expmap.y, expmap.z];
            out.jacobian[va] = 1.0;
            out.jacobian[nv + va + 1] = 1.0;
            out.jacobian[2 * nv + va + 2] = 1.0;
        }
        So3Target::SitePair { site, ref_site } => {
            let pose_s = prepared.site_pose(site)?;
            let pose_r = prepared.site_pose(ref_site)?;
            let rot_s = pose_s.rotation();
            let rot_r = pose_r.rotation();
            let rel = rot_s.body_minus(rot_r)?.angular;
            out.length = [rel.x, rel.y, rel.z];

            let common = common_ancestor_link(model, site.link, ref_site.link);
            let local_axes = [UNIT_X, UNIT_Y, UNIT_Z];
            for (k, &axis_local) in local_axes.iter().enumerate() {
                let axis_w = rot_s.rotate(axis_local)?;
                let row = &mut out.jacobian[k * nv..(k + 1) * nv];
                accumulate_site_angular_dot(prepared, site, axis_w, 1.0, row)?;
                accumulate_site_angular_dot(prepared, ref_site, axis_w, -1.0, row)?;
                zero_ancestor_dofs(model, common, row);
            }
        }
    }
    Ok(())
}

fn fill_body_jacobians(
    model: &ArticulatedModel,
    qpos: &[f64],
    body_jacobians: &mut [Twist],
) -> Result<(), TransmissionError> {
    let nv = model.dof_count();
    for (link_idx, link) in model.links().iter().enumerate() {
        let joint = link.joint();
        let (joint_motion, sub_cols, sub_nv) = match joint.kind() {
            JointKind::Fixed => (Se3::identity(), [Twist::zero(); 6], 0usize),
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                let qa = model
                    .qpos_adr(link_idx)
                    .ok_or(TransmissionError::FixedJointTarget { link: link_idx })?;
                let s = joint.motion_subspace();
                let jm = Se3::exp(s.scale(qpos[qa]))?;
                let mut cols = [Twist::zero(); 6];
                cols[0] = s;
                (jm, cols, 1usize)
            }
            JointKind::Ball => {
                let qa = model
                    .qpos_adr(link_idx)
                    .ok_or(TransmissionError::FixedJointTarget { link: link_idx })?;
                let rot = unit_so3_from_slice(link_idx, &qpos[qa..qa + 4])?;
                let jm = Se3::from_parts(rot, ZERO_VEC3)?;
                let cols = [
                    Twist::new(UNIT_X, ZERO_VEC3),
                    Twist::new(UNIT_Y, ZERO_VEC3),
                    Twist::new(UNIT_Z, ZERO_VEC3),
                    Twist::zero(),
                    Twist::zero(),
                    Twist::zero(),
                ];
                (jm, cols, 3usize)
            }
            JointKind::Free => {
                let qa = model
                    .qpos_adr(link_idx)
                    .ok_or(TransmissionError::FixedJointTarget { link: link_idx })?;
                let trans = Vec3::new(qpos[qa], qpos[qa + 1], qpos[qa + 2]);
                let rot = unit_so3_from_slice(link_idx, &qpos[qa + 3..qa + 7])?;
                let inv = rot.inverse();
                let ex = inv.rotate(UNIT_X)?;
                let ey = inv.rotate(UNIT_Y)?;
                let ez = inv.rotate(UNIT_Z)?;
                let jm = Se3::from_parts(rot, trans)?;
                let cols = [
                    Twist::new(ZERO_VEC3, ex),
                    Twist::new(ZERO_VEC3, ey),
                    Twist::new(ZERO_VEC3, ez),
                    Twist::new(UNIT_X, ZERO_VEC3),
                    Twist::new(UNIT_Y, ZERO_VEC3),
                    Twist::new(UNIT_Z, ZERO_VEC3),
                ];
                (jm, cols, 6usize)
            }
        };

        let x_up: Mat6 = link
            .parent_from_child_zero()
            .compose(joint_motion)?
            .inverse()?
            .adjoint();

        let dst_start = link_idx * nv;
        if let Some(parent) = link.parent() {
            let src_start = parent * nv;
            for c in 0..nv {
                let parent_col = body_jacobians[src_start + c];
                body_jacobians[dst_start + c] = x_up.apply_twist(parent_col);
            }
        }
        if let Some(va) = model.dof_index(link_idx) {
            for k in 0..sub_nv {
                body_jacobians[dst_start + va + k] = sub_cols[k];
            }
        }
    }
    Ok(())
}

fn accumulate_site_linear_dot(
    prepared: &TransmissionKinematics,
    site: SiteSpec,
    dir_world: Vec3,
    scale: f64,
    row: &mut [f64],
) -> Result<(), TransmissionError> {
    let Some(link) = site.link else {
        return Ok(());
    };
    let rot = prepared.kinematics.world_from_link[link].rotation();
    let dir_body = rot.inverse().rotate(dir_world)?;
    let anchor = site.link_from_site.translation();
    let moment_body = anchor.cross(dir_body);
    let j_link = prepared.body_jac_row(link);
    for (dst, &col) in row.iter_mut().zip(j_link) {
        *dst += scale * (dir_body.dot(col.linear) + moment_body.dot(col.angular));
    }
    Ok(())
}

fn accumulate_site_angular_dot(
    prepared: &TransmissionKinematics,
    site: SiteSpec,
    dir_world: Vec3,
    scale: f64,
    row: &mut [f64],
) -> Result<(), TransmissionError> {
    let Some(link) = site.link else {
        return Ok(());
    };
    let rot = prepared.kinematics.world_from_link[link].rotation();
    let dir_body = rot.inverse().rotate(dir_world)?;
    let j_link = prepared.body_jac_row(link);
    for (dst, &col) in row.iter_mut().zip(j_link) {
        *dst += scale * dir_body.dot(col.angular);
    }
    Ok(())
}

fn accumulate_world_point_dot(
    prepared: &TransmissionKinematics,
    link: usize,
    point_world: Vec3,
    dir_world: Vec3,
    scale: f64,
    row: &mut [f64],
) -> Result<(), TransmissionError> {
    let pose = prepared.kinematics.world_from_link[link];
    let rot = pose.rotation();
    let rot_inv = rot.inverse();
    let arm_body = rot_inv.rotate(point_world - pose.translation())?;
    let dir_body = rot_inv.rotate(dir_world)?;
    let moment_body = arm_body.cross(dir_body);
    let j_link = prepared.body_jac_row(link);
    for (dst, &col) in row.iter_mut().zip(j_link) {
        *dst += scale * (dir_body.dot(col.linear) + moment_body.dot(col.angular));
    }
    Ok(())
}

fn common_ancestor_link(
    model: &ArticulatedModel,
    link_a: Option<usize>,
    link_b: Option<usize>,
) -> Option<usize> {
    let (mut a, mut b) = (link_a?, link_b?);
    while a != b {
        if a < b {
            b = model.links()[b].parent()?;
        } else {
            a = model.links()[a].parent()?;
        }
    }
    Some(a)
}

fn zero_ancestor_dofs(model: &ArticulatedModel, common: Option<usize>, row: &mut [f64]) {
    let mut cur = common;
    while let Some(link) = cur {
        if let Some(va) = model.dof_index(link) {
            let count = model.links()[link].joint().dof_count();
            for k in 0..count {
                row[va + k] = 0.0;
            }
        }
        cur = model.links()[link].parent();
    }
}

fn unit_so3_from_slice(link: usize, q: &[f64]) -> Result<So3, TransmissionError> {
    let quat = Quat {
        w: q[0],
        x: q[1],
        y: q[2],
        z: q[3],
    };
    let norm_squared = quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z;
    So3::try_from_quat(quat).map_err(|err| match err {
        GaError::NonFinite { index, .. } => {
            TransmissionError::Articulated(ArticulatedError::NonFinite {
                field: "qpos",
                index,
            })
        }
        _ => TransmissionError::Articulated(ArticulatedError::InvalidQuaternion {
            link,
            norm_squared,
        }),
    })
}

fn check_link(link: usize, link_count: usize) -> Result<(), TransmissionError> {
    if link < link_count {
        Ok(())
    } else {
        Err(TransmissionError::InvalidLinkIndex { link, link_count })
    }
}

fn check_site(site: SiteSpec, link_count: usize) -> Result<(), TransmissionError> {
    if let Some(link) = site.link {
        check_link(link, link_count)?;
    }
    Ok(())
}

fn check_finite(field: &'static str, value: f64) -> Result<(), TransmissionError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(TransmissionError::InvalidParameter { field, value })
    }
}

fn check_finite_slice(field: &'static str, slice: &[f64]) -> Result<(), TransmissionError> {
    for &value in slice {
        check_finite(field, value)?;
    }
    Ok(())
}

fn validate_vec3(field: &'static str, v: Vec3) -> Result<(), TransmissionError> {
    check_finite(field, v.x)?;
    check_finite(field, v.y)?;
    check_finite(field, v.z)
}

fn validate_range(field: &'static str, [lower, upper]: [f64; 2]) -> Result<(), TransmissionError> {
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(TransmissionError::InvalidRange {
            field,
            lower,
            upper,
        });
    }
    Ok(())
}
