//! `subtree_com`-rooted world-oriented shared spatial algebra (`cdof` / `cinert`)
//! and `body_simple` / `dof_simplenum` `O(1)` leaf fast paths modeled on MuJoCo 4.1.1
//! (`engine_core_smooth.c:279-383, 2113-2147, 2745-3115`,
//! `engine_util_spatial.c:674-761`, `user_model.cc:4427-4496`;
//! bead `frankensim-mujoco-robotics-k6d9k.29`).
//!
//! # Architecture
//!
//! Every link in a kinematic tree shares a single **world-oriented** spatial frame
//! centered at its tree root's composite center of mass `subtree_com[tree_root]`.
//! Because all bodies in a tree share this common origin and orientation:
//! - Composite rigid-body accumulation collapses to 10 scalar additions
//!   (`crb[parent] += crb[child]`), with zero per-link Plücker transforms.
//! - Recursive Newton–Euler wrench propagation collapses to 6 scalar additions
//!   (`cfrc[parent] += cfrc[child]`).
//! - Mass matrix assembly reduces to `M(i, j) = dot6(cdof[j], crb[body_i] * cdof[i])`.
//! - Link offsets `rel_pos` / `rel_ipos` / `rel_subtree_com` are accumulated relative
//!   to each tree's own root joint origin `tree_origin[tree_id]` without ever adding
//!   large world translations (`base` or `Free` root `qpos[0..3]`), giving **0-ULP**
//!   translation invariance even kilometers from `(0, 0, 0) m`.
//! - Leaf bodies classified as [`SimpleBodyLevel::Simple`] or
//!   [`SimpleBodyLevel::SimpleSliderOnly`] get constant precomputed diagonal inertia
//!   `dof_m0[i]` and consecutive run lengths `dof_simplenum[i]`, enabling `O(1)`
//!   diagonal copies in CRBA and run-skipping in [`SimpleAwareLdltFactor`].
//!
//! # Spatial Ordering
//!
//! Matches `fs-mbd`'s crate-wide convention:
//! - Motion vectors (`cdof`, `cdof_dot`, `cvel`, `cacc`): `[angular(3), linear(3)]`.
//! - Dual force / momentum vectors (`cfrc`, `cfrc_ext`, `cfrc_int`, `cmom`): `[torque(3), force(3)]`.
//! - Compact symmetric inertia (`ComInertia`): `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz, m*dx, m*dy, m*dz, m]`.
//!
//! # Safety & Determinism
//!
//! - `#![forbid(unsafe_code)]`.
//! - Zero `.mul_add` / fused multiply-add instructions.
//! - Zero `HashMap` / `HashSet` / `RefCell`; zero warm heap allocations inside
//!   [`ComFrameWorkspace`] and [`SimpleAwareLdltFactor`].

#![forbid(unsafe_code)]

use core::fmt;
use core::mem::size_of;
use std::sync::Arc;

use fs_ga::{Mat3, Quat, So3, So3Tangent, Vec3, Wrench};
use fs_math::det;
use fs_sparse::Csr;
use fs_sparse::supernodal_ata::{
    SupernodalAtaError, SupernodalAtaPattern, SupernodalAtaWorkspace, SupernodeSpan,
};

use super::tree_sparse::{TreeBoundary, TreeSparseFactor, TreeSparseMatrix, TreeSparsityPattern};
use super::{ArticulatedError, ArticulatedModel, BaseState, JointKind};

/// Minimum subtree mass before falling back to the link's own CoM.
pub const MIN_SUBTREE_MASS: f64 = 1.0e-15;

/// Absolute pivot floor for [`SimpleAwareLdltFactor`].
pub const MIN_LDLT_PIVOT: f64 = 1.0e-15;

/// Cardinal-axis threshold used by [`classify_simple_bodies`] (matching MuJoCo `mjEPS`).
pub const SIMPLE_AXIS_EPS: f64 = 1.0e-15;

/// Compact 10-scalar symmetric spatial inertia in the world-oriented
/// `subtree_com[tree_root]` frame:
/// `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz, m*dx, m*dy, m*dz, m]`.
pub type ComInertia = [f64; 10];

/// Six-scalar spatial vector in `fs-mbd`'s `[angular, linear]` (or dual `[torque, force]`)
/// ordering.
pub type SpatialVec6 = [f64; 6];

/// Classification of a body for the `O(1)` diagonal CRBA / `Lᵀ D L` fast path,
/// mirroring MuJoCo `mjCModel::SimpleBodyLevel`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum SimpleBodyLevel {
    /// General coupled or off-center body; runs standard `cdof`/`cinert` sweep.
    #[default]
    NotSimple = 0,
    /// Decoupled leaf body with diagonal constant mass (`Free`, `Ball`, or cardinal `Revolute`).
    Simple = 1,
    /// Decoupled leaf body with cardinal pure-translation slider (`Prismatic`).
    SimpleSliderOnly = 2,
}

impl SimpleBodyLevel {
    /// Returns `true` when this body participates in the `O(1)` simple-DOF fast path.
    #[must_use]
    pub const fn is_simple(self) -> bool {
        !matches!(self, Self::NotSimple)
    }
}

/// Optional demotion masks and tolerances for [`classify_simple_bodies`].
#[derive(Clone, Copy, Debug)]
pub struct SimpleBodyConfig<'a> {
    /// Optional per-link exclusion flags (e.g. links touched by inertia-bearing tendons).
    pub excluded_links: Option<&'a [bool]>,
    /// Optional per-DoF exclusion flags (e.g. DoFs coupled to external armature/tendons).
    pub excluded_dofs: Option<&'a [bool]>,
    /// Optional explicit joint-origin offset inside each link's body frame (`jnt_pos`).
    /// Any link whose offset exceeds `zero_tolerance` is demoted to `NotSimple`.
    pub joint_offsets: Option<&'a [Vec3]>,
    /// When `true`, also requires `link.parent_from_child_zero()` to have zero
    /// translation and identity rotation. Defaults to `false` (matching MuJoCo,
    /// where `body->pos/quat` may be arbitrary on simple root free bodies while
    /// `jnt->pos` and `body->ipos` must be zero).
    pub require_identity_zero_pose: bool,
    /// Absolute tolerance for checking zero CoM offset and zero off-diagonal inertia.
    /// Defaults to `0.0` for bit-exact constant diagonal mass.
    pub zero_tolerance: f64,
}

impl Default for SimpleBodyConfig<'_> {
    fn default() -> Self {
        Self {
            excluded_links: None,
            excluded_dofs: None,
            joint_offsets: None,
            require_identity_zero_pose: false,
            zero_tolerance: 0.0,
        }
    }
}

/// Precomputed `body_simple`, `dof_simplenum`, and `dof_M0` tables for an
/// [`ArticulatedModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct SimpleBodyClassification {
    /// Per-link simple-body classification (`0 = NotSimple`, `1 = Simple`, `2 = SimpleSliderOnly`).
    pub body_simple: Vec<SimpleBodyLevel>,
    /// Per-DoF forward consecutive simple-DOF run count (MuJoCo `dof_simplenum`).
    /// If `dof_simplenum[i] == k > 0`, DoFs `i..i + k` are all simple and diagonal.
    pub dof_simplenum: Vec<usize>,
    /// Precomputed constant diagonal mass `M(i, i)` (including joint armature)
    /// for simple DoFs, and `0.0` for non-simple DoFs.
    pub dof_m0: Vec<f64>,
    /// Number of links classified as `Simple` or `SimpleSliderOnly`.
    pub simple_body_count: usize,
    /// Number of DoFs with `dof_simplenum[i] > 0`.
    pub simple_dof_count: usize,
}

impl SimpleBodyClassification {
    /// Build an all-`NotSimple` classification (disables the `O(1)` fast path for
    /// exact parity verification or benchmarking).
    #[must_use]
    pub fn disabled(model: &ArticulatedModel) -> Self {
        Self {
            body_simple: vec![SimpleBodyLevel::NotSimple; model.link_count()],
            dof_simplenum: vec![0; model.dof_count()],
            dof_m0: vec![0.0; model.dof_count()],
            simple_body_count: 0,
            simple_dof_count: 0,
        }
    }

    /// Returns `true` if generalized velocity coordinate `dof` is on the `O(1)` fast path.
    #[must_use]
    pub fn is_dof_simple(&self, dof: usize) -> bool {
        self.dof_simplenum.get(dof).copied().unwrap_or(0) > 0
    }
}

/// Errors refused by shared-frame `subtree_com` spatial algebra operations.
#[derive(Clone, Debug, PartialEq)]
pub enum ComFrameError {
    /// Propagated error from `crate::articulated`.
    Articulated(ArticulatedError),
    /// A coordinate, parameter, or derived scalar was NaN or infinite.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Offending element index.
        index: usize,
    },
    /// Supplied slice length did not match the model or destination buffer.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Index exceeded model link/DoF/tree bounds.
    IndexOutOfRange {
        /// Diagnostic field name.
        field: &'static str,
        /// Supplied index.
        index: usize,
        /// Exclusive upper bound.
        limit: usize,
    },
    /// Invalid scalar configuration parameter.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// Matrix factorization encountered a non-finite or too-small pivot.
    SingularPivot {
        /// Zero-based DoF index.
        dof: usize,
        /// Rejected pivot value.
        pivot: f64,
    },
    /// Dependent sweep was invoked before its prerequisite stage ran.
    PrerequisiteNotComputed {
        /// Required prerequisite stage name.
        required: &'static str,
    },
    /// Output buffer did not have capacity for all ancestor DoFs of the requested link.
    BufferTooSmall {
        /// Buffer name.
        field: &'static str,
        /// Required length.
        required: usize,
        /// Provided length.
        actual: usize,
    },
    /// Propagated error from supernodal sparse `efc_AR = Y Yᵀ + diag(R)` assembly.
    Supernodal(SupernodalAtaError),
}

impl fmt::Display for ComFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Articulated(err) => write!(f, "articulated error: {err}"),
            Self::NonFinite { field, index } => {
                write!(f, "non-finite value in {field} at index {index}")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "length mismatch for {field}: expected {expected}, got {actual}"
            ),
            Self::IndexOutOfRange {
                field,
                index,
                limit,
            } => write!(f, "index {index} out of range for {field} (limit {limit})"),
            Self::InvalidParameter { field, value } => {
                write!(f, "invalid parameter {field}={value}")
            }
            Self::SingularPivot { dof, pivot } => {
                write!(f, "singular LDL^T pivot at dof {dof}: {pivot}")
            }
            Self::PrerequisiteNotComputed { required } => {
                write!(
                    f,
                    "prerequisite CoM-frame stage `{required}` was not computed"
                )
            }
            Self::BufferTooSmall {
                field,
                required,
                actual,
            } => write!(
                f,
                "output buffer {field} too small: required {required}, got {actual}"
            ),
            Self::Supernodal(err) => {
                write!(f, "supernodal sparse constraint product error: {err}")
            }
        }
    }
}

impl From<SupernodalAtaError> for ComFrameError {
    fn from(err: SupernodalAtaError) -> Self {
        Self::Supernodal(err)
    }
}

impl std::error::Error for ComFrameError {}

impl From<ArticulatedError> for ComFrameError {
    fn from(value: ArticulatedError) -> Self {
        Self::Articulated(value)
    }
}

/// Safe pointer-and-capacity fingerprint proving zero warm heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComFrameSnapshot {
    /// Total allocated byte capacity across every owned `Vec`.
    pub total_capacity_bytes: usize,
    /// Deterministic FNV-1a digest of `(ptr, capacity)` pairs.
    pub fingerprint: u64,
}

/// Roofline operation and memory-traffic telemetry emitted by shared-frame sweeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComOpCounts {
    /// Number of 10-scalar `crb[parent] += crb[child]` composite inertia additions.
    pub inertia_adds: usize,
    /// Number of 6-scalar `cfrc[parent] += cfrc[child]` wrench additions.
    pub wrench_adds: usize,
    /// Number of compact 10-scalar `mul_inert_vec` calls.
    pub inert_vec_muls: usize,
    /// Number of 6-scalar `dot6` inner products.
    pub dot6_ops: usize,
    /// Number of simple DoFs filled in `O(1)` via `M[diag] = dof_m0[i]`.
    pub simple_dof_copies: usize,
    /// Number of simple DoFs skipped without row elimination in `SimpleAwareLdltFactor`.
    pub ldlt_simple_skips: usize,
    /// Number of off-diagonal rank-1 entry updates executed in `SimpleAwareLdltFactor`.
    pub ldlt_offdiag_updates: usize,
    /// Number of full 6×6 Plücker transforms avoided by sharing `subtree_com[root]`.
    pub plucker_transforms_eliminated: usize,
    /// Estimated IEEE-754 floating-point operations executed.
    pub estimated_flops: u64,
    /// Estimated logical bytes read/written across active spatial arrays.
    pub estimated_bytes: u64,
}

impl ComOpCounts {
    /// Accumulate counts from another stage into `self`.
    pub fn accumulate(&mut self, other: Self) {
        self.inertia_adds += other.inertia_adds;
        self.wrench_adds += other.wrench_adds;
        self.inert_vec_muls += other.inert_vec_muls;
        self.dot6_ops += other.dot6_ops;
        self.simple_dof_copies += other.simple_dof_copies;
        self.ldlt_simple_skips += other.ldlt_simple_skips;
        self.ldlt_offdiag_updates += other.ldlt_offdiag_updates;
        self.plucker_transforms_eliminated += other.plucker_transforms_eliminated;
        self.estimated_flops += other.estimated_flops;
        self.estimated_bytes += other.estimated_bytes;
    }

    /// Roofline operational intensity (`FLOPs / byte`). Returns `0.0` when empty.
    #[must_use]
    pub fn arithmetic_intensity(&self) -> f64 {
        if self.estimated_bytes == 0 {
            0.0
        } else {
            (self.estimated_flops as f64) / (self.estimated_bytes as f64)
        }
    }
}

/// World-oriented external/contact wrench applied at a world-space point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactWrenchWorld {
    /// Link index receiving the wrench.
    pub link_index: usize,
    /// Application point in world coordinates [m].
    pub point_world: Vec3,
    /// World-oriented pure torque component [N·m].
    pub torque_world: Vec3,
    /// World-oriented linear force component [N].
    pub force_world: Vec3,
}

/// World-oriented external/contact wrench applied at a link-local point (retains
/// exact 0-ULP translation invariance arbitrarily far from the world origin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactWrenchLocal {
    /// Link index receiving the wrench.
    pub link_index: usize,
    /// Application point expressed in `link_index` body coordinates [m].
    pub point_in_link: Vec3,
    /// World-oriented pure torque component [N·m].
    pub torque_world: Vec3,
    /// World-oriented linear force component [N].
    pub force_world: Vec3,
}

// ---------------------------------------------------------------------------
// Low-level compact spatial kernels (matching MuJoCo engine_util_spatial.c)
// ---------------------------------------------------------------------------

/// Express a body's symmetric CoM inertia `inertia_com_body` and `mass` as a
/// compact 10-scalar [`ComInertia`] in a world-oriented frame whose origin is
/// separated from the body CoM by `dif = pos_com - pos_frame_origin`.
#[inline]
#[must_use]
pub fn inert_com(
    inertia_com_body: Mat3,
    rot_world_from_body: Mat3,
    dif: Vec3,
    mass: f64,
) -> ComInertia {
    let iw = rot_world_from_body
        .compose(inertia_com_body)
        .compose(rot_world_from_body.transpose());
    let dx = dif.x;
    let dy = dif.y;
    let dz = dif.z;
    [
        iw.m[0] + mass * (dy * dy + dz * dz),
        iw.m[4] + mass * (dx * dx + dz * dz),
        iw.m[8] + mass * (dx * dx + dy * dy),
        0.5 * (iw.m[1] + iw.m[3]) - mass * dx * dy,
        0.5 * (iw.m[2] + iw.m[6]) - mass * dx * dz,
        0.5 * (iw.m[5] + iw.m[7]) - mass * dy * dz,
        mass * dx,
        mass * dy,
        mass * dz,
        mass,
    ]
}

/// Multiply a compact 10-scalar [`ComInertia`] by a 6D spatial motion vector
/// `[angular, linear]`, returning a 6D force/momentum vector `[torque, force]`
/// (MuJoCo `mju_mulInertVec`: 24 multiplies + 18 adds = 42 FLOPs).
#[inline]
#[must_use]
pub fn mul_inert_vec(i: &ComInertia, v: &SpatialVec6) -> SpatialVec6 {
    [
        i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5],
        i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5],
        i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4],
        i[8] * v[1] - i[7] * v[2] + i[9] * v[3],
        i[6] * v[2] - i[8] * v[0] + i[9] * v[4],
        i[7] * v[0] - i[6] * v[1] + i[9] * v[5],
    ]
}

/// Accumulate `dst += src` for two compact 10-scalar inertias (10 additions).
#[inline]
pub fn add_inert_in_place(dst: &mut ComInertia, src: &ComInertia) {
    for k in 0..10 {
        dst[k] += src[k];
    }
}

/// Accumulate `dst += src` for two 6-scalar spatial vectors (6 additions).
#[inline]
pub fn add_vec6_in_place(dst: &mut SpatialVec6, src: &SpatialVec6) {
    for k in 0..6 {
        dst[k] += src[k];
    }
}

/// Six-scalar inner product (6 multiplies + 5 adds = 11 FLOPs).
#[inline]
#[must_use]
pub fn dot6(a: &SpatialVec6, b: &SpatialVec6) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

/// Spatial motion cross product `vel × v` in `[angular, linear]` ordering
/// (MuJoCo `mju_crossMotion`).
#[inline]
#[must_use]
pub fn cross_motion(vel: &SpatialVec6, v: &SpatialVec6) -> SpatialVec6 {
    [
        -vel[2] * v[1] + vel[1] * v[2],
        vel[2] * v[0] - vel[0] * v[2],
        -vel[1] * v[0] + vel[0] * v[1],
        (-vel[2] * v[4] + vel[1] * v[5]) + (-vel[5] * v[1] + vel[4] * v[2]),
        (vel[2] * v[3] - vel[0] * v[5]) + (vel[5] * v[0] - vel[3] * v[2]),
        (-vel[1] * v[3] + vel[0] * v[4]) + (-vel[4] * v[0] + vel[3] * v[1]),
    ]
}

/// Spatial force (coadjoint) cross product `vel ×* f` in `[torque, force]`
/// ordering (MuJoCo `mju_crossForce`).
#[inline]
#[must_use]
pub fn cross_force(vel: &SpatialVec6, f: &SpatialVec6) -> SpatialVec6 {
    [
        (-vel[2] * f[1] + vel[1] * f[2]) + (-vel[5] * f[4] + vel[4] * f[5]),
        (vel[2] * f[0] - vel[0] * f[2]) + (vel[5] * f[3] - vel[3] * f[5]),
        (-vel[1] * f[0] + vel[0] * f[1]) + (-vel[4] * f[3] + vel[3] * f[4]),
        -vel[2] * f[4] + vel[1] * f[5],
        vel[2] * f[3] - vel[0] * f[5],
        -vel[1] * f[3] + vel[0] * f[4],
    ]
}

/// Express a pure rotational joint axis in the `subtree_com` frame given
/// `offset = subtree_com - anchor`.
#[inline]
#[must_use]
pub fn dof_com_rot(axis_world: Vec3, offset_com_minus_anchor: Vec3) -> SpatialVec6 {
    let lin = axis_world.cross(offset_com_minus_anchor);
    [
        axis_world.x,
        axis_world.y,
        axis_world.z,
        lin.x,
        lin.y,
        lin.z,
    ]
}

/// Express a pure translational joint axis in the `subtree_com` frame.
#[inline]
#[must_use]
pub fn dof_com_slide(axis_world: Vec3) -> SpatialVec6 {
    [0.0, 0.0, 0.0, axis_world.x, axis_world.y, axis_world.z]
}

/// Express a helical screw joint axis in the `subtree_com` frame given `pitch`
/// (`linear_subspace = pitch * axis`) and `offset = subtree_com - anchor`.
#[inline]
#[must_use]
pub fn dof_com_helical(axis_world: Vec3, pitch: f64, offset_com_minus_anchor: Vec3) -> SpatialVec6 {
    let lin = axis_world.scale(pitch) + axis_world.cross(offset_com_minus_anchor);
    [
        axis_world.x,
        axis_world.y,
        axis_world.z,
        lin.x,
        lin.y,
        lin.z,
    ]
}

/// Shift a world-oriented wrench `(torque_world, force_world)` applied at `point`
/// to a frame centered at `origin`, where `lever = point - origin`.
#[inline]
#[must_use]
pub fn shift_wrench_world(
    torque_world: Vec3,
    force_world: Vec3,
    lever_point_minus_origin: Vec3,
) -> SpatialVec6 {
    let moment = torque_world + lever_point_minus_origin.cross(force_world);
    [
        moment.x,
        moment.y,
        moment.z,
        force_world.x,
        force_world.y,
        force_world.z,
    ]
}

// ---------------------------------------------------------------------------
// body_simple / dof_simplenum classifier
// ---------------------------------------------------------------------------

/// Classify links into [`SimpleBodyLevel`] (`0 = NotSimple`, `1 = Simple`,
/// `2 = SimpleSliderOnly`), precompute constant diagonal inertias `dof_m0`, and
/// build consecutive run counts `dof_simplenum` (MuJoCo `user_model.cc:4427-4496`).
///
/// A link qualifies iff:
/// 1. It is a **leaf** body (`child_count == 0`) with **no ancestor DoFs**
///    (root link, or all ancestors are `Fixed`).
/// 2. It owns at least one DoF (`Free`, `Ball`, or cardinal-axis `Revolute` / `Prismatic`).
/// 3. Its center-of-mass offset and off-diagonal inertia components are within
///    `config.zero_tolerance`.
/// 4. Optional `joint_offsets` (if supplied) are within `config.zero_tolerance`.
/// 5. Neither the link nor any of its DoFs is flagged in `excluded_links` /
///    `excluded_dofs` (e.g. inertia-bearing tendons or external couplings).
///
/// # Errors
/// Refuses negative/non-finite `zero_tolerance` or mismatched optional mask lengths.
#[allow(clippy::too_many_lines)]
pub fn classify_simple_bodies(
    model: &ArticulatedModel,
    config: &SimpleBodyConfig<'_>,
) -> Result<SimpleBodyClassification, ComFrameError> {
    let nlink = model.link_count();
    let nv = model.dof_count();
    let tol = config.zero_tolerance;
    if !tol.is_finite() || tol < 0.0 {
        return Err(ComFrameError::InvalidParameter {
            field: "simple_config.zero_tolerance",
            value: tol,
        });
    }
    if let Some(mask) = config.excluded_links {
        if mask.len() != nlink {
            return Err(ComFrameError::LengthMismatch {
                field: "simple_config.excluded_links",
                expected: nlink,
                actual: mask.len(),
            });
        }
    }
    if let Some(mask) = config.excluded_dofs {
        if mask.len() != nv {
            return Err(ComFrameError::LengthMismatch {
                field: "simple_config.excluded_dofs",
                expected: nv,
                actual: mask.len(),
            });
        }
    }
    if let Some(offsets) = config.joint_offsets {
        if offsets.len() != nlink {
            return Err(ComFrameError::LengthMismatch {
                field: "simple_config.joint_offsets",
                expected: nlink,
                actual: offsets.len(),
            });
        }
    }

    let mut child_count = vec![0usize; nlink];
    let mut ancestor_has_dof = vec![false; nlink];
    for (i, link) in model.links().iter().enumerate() {
        if let Some(p) = link.parent() {
            child_count[p] += 1;
            ancestor_has_dof[i] = ancestor_has_dof[p] || model.links()[p].joint().dof_count() > 0;
        }
    }

    let mut body_simple = vec![SimpleBodyLevel::NotSimple; nlink];
    let mut dof_m0 = vec![0.0; nv];
    let mut dof_body = vec![0usize; nv];
    let mut simple_body_count = 0usize;

    for (i, link) in model.links().iter().enumerate() {
        let joint = link.joint();
        let dnum = joint.dof_count();
        let Some(va) = model.dof_index(i) else {
            continue;
        };
        for k in 0..dnum {
            dof_body[va + k] = i;
        }
        if child_count[i] != 0 || ancestor_has_dof[i] {
            continue;
        }
        if config.excluded_links.is_some_and(|m| m[i]) {
            continue;
        }
        if let Some(dmask) = config.excluded_dofs {
            if (va..va + dnum).any(|d| dmask[d]) {
                continue;
            }
        }
        if let Some(offsets) = config.joint_offsets {
            let jo = offsets[i];
            if jo.x.abs() > tol || jo.y.abs() > tol || jo.z.abs() > tol {
                continue;
            }
        }
        if config.require_identity_zero_pose {
            let tf = link.parent_from_child_zero();
            let tr = tf.translation();
            let q = *tf.rotation().as_quat();
            if tr.x.abs() > tol
                || tr.y.abs() > tol
                || tr.z.abs() > tol
                || q.x.abs() > tol
                || q.y.abs() > tol
                || q.z.abs() > tol
            {
                continue;
            }
        }

        let inertia = link.inertia();
        let com = inertia.center_of_mass();
        if com.x.abs() > tol || com.y.abs() > tol || com.z.abs() > tol {
            continue;
        }
        let im = inertia.inertia_com().m;
        if im[1].abs() > tol
            || im[2].abs() > tol
            || im[3].abs() > tol
            || im[5].abs() > tol
            || im[6].abs() > tol
            || im[7].abs() > tol
        {
            continue;
        }

        let mass = inertia.mass();
        let arm = joint.effective_armature();
        let diag_i = [im[0], im[4], im[8]];

        let level = match joint.kind() {
            JointKind::Fixed | JointKind::Helical => SimpleBodyLevel::NotSimple,
            JointKind::Free => {
                dof_m0[va] = mass + arm;
                dof_m0[va + 1] = mass + arm;
                dof_m0[va + 2] = mass + arm;
                dof_m0[va + 3] = diag_i[0] + arm;
                dof_m0[va + 4] = diag_i[1] + arm;
                dof_m0[va + 5] = diag_i[2] + arm;
                SimpleBodyLevel::Simple
            }
            JointKind::Ball => {
                dof_m0[va] = diag_i[0] + arm;
                dof_m0[va + 1] = diag_i[1] + arm;
                dof_m0[va + 2] = diag_i[2] + arm;
                SimpleBodyLevel::Simple
            }
            JointKind::Prismatic => {
                let axis = joint.motion_subspace().linear;
                if cardinal_axis_index(axis).is_some() {
                    dof_m0[va] = mass + arm;
                    SimpleBodyLevel::SimpleSliderOnly
                } else {
                    SimpleBodyLevel::NotSimple
                }
            }
            JointKind::Revolute => {
                let axis = joint.motion_subspace().angular;
                if let Some(ax_idx) = cardinal_axis_index(axis) {
                    dof_m0[va] = diag_i[ax_idx] + arm;
                    SimpleBodyLevel::Simple
                } else {
                    SimpleBodyLevel::NotSimple
                }
            }
        };

        if level.is_simple() {
            body_simple[i] = level;
            simple_body_count += 1;
        }
    }

    // Backward scan for consecutive simple-DOF run lengths (MuJoCo FinalizeSimple).
    let mut dof_simplenum = vec![0usize; nv];
    let mut run = 0usize;
    let mut simple_dof_count = 0usize;
    for d in (0..nv).rev() {
        if body_simple[dof_body[d]].is_simple() {
            run += 1;
            simple_dof_count += 1;
        } else {
            run = 0;
        }
        dof_simplenum[d] = run;
    }

    Ok(SimpleBodyClassification {
        body_simple,
        dof_simplenum,
        dof_m0,
        simple_body_count,
        simple_dof_count,
    })
}

fn cardinal_axis_index(axis: Vec3) -> Option<usize> {
    let bx = usize::from(axis.x.abs() > SIMPLE_AXIS_EPS);
    let by = usize::from(axis.y.abs() > SIMPLE_AXIS_EPS);
    let bz = usize::from(axis.z.abs() > SIMPLE_AXIS_EPS);
    match (bx, by, bz) {
        (1, 0, 0) => Some(0),
        (0, 1, 0) => Some(1),
        (0, 0, 1) => Some(2),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Caller-owned zero-warm-allocation workspace
// ---------------------------------------------------------------------------

/// Caller-owned scratch for all `subtree_com` shared-frame kinematics, inertia,
/// CRBA, RNE, `rne_post_constraint`, momentum, and contact Jacobian sweeps.
pub struct ComFrameWorkspace {
    nlink: usize,
    nv: usize,
    nq: usize,
    ntree: usize,
    pos_valid: bool,
    vel_valid: bool,
    crb_valid: bool,
    acc_valid: bool,
    cacc_gravity_world: Vec3,
    // Static compiled topology maps (zero per-step branching/allocation).
    link_parent: Vec<Option<usize>>,
    link_root: Vec<usize>,
    link_tree: Vec<usize>,
    link_tin: Vec<usize>,
    link_tout: Vec<usize>,
    link_subtree_mass: Vec<f64>,
    link_last_dof: Vec<Option<usize>>,
    dof_link: Vec<usize>,
    dof_parent: Vec<Option<usize>>,
    dof_armature: Vec<f64>,
    dof_is_quat: Vec<bool>,
    classification: SimpleBodyClassification,
    // Per-tree world origins (kept strictly outside relative lever-arm arithmetic).
    tree_origin: Vec<Vec3>,
    root_offset_in_base_world: Vec<Vec3>,
    // Per-link world-oriented rotations and root-relative positions.
    world_rot: Vec<Mat3>,
    jparent_rot: Vec<Mat3>,
    rel_pos: Vec<Vec3>,
    rel_ipos: Vec<Vec3>,
    rel_subtree_com: Vec<Vec3>,
    // World-space positions (`tree_origin[tree] + rel_*`) for callers/collision.
    xpos: Vec<Vec3>,
    xipos: Vec<Vec3>,
    subtree_com: Vec<Vec3>,
    // Shared-frame spatial inertias and joint axes.
    cinert: Vec<ComInertia>,
    crb: Vec<ComInertia>,
    cdof: Vec<SpatialVec6>,
    cdof_dot: Vec<SpatialVec6>,
    // Shared-frame velocities, accelerations, wrenches, and momenta.
    cvel: Vec<SpatialVec6>,
    cacc: Vec<SpatialVec6>,
    cfrc: Vec<SpatialVec6>,
    cfrc_ext: Vec<SpatialVec6>,
    cfrc_int: Vec<SpatialVec6>,
    subtree_momentum: Vec<SpatialVec6>,
    // Scratch vector for forward dynamics RHS (`tau - bias`).
    dyn_rhs: Vec<f64>,
    last_ops: ComOpCounts,
}

impl ComFrameWorkspace {
    /// Allocate a reusable workspace with default strict (`zero_tolerance = 0.0`)
    /// `body_simple` / `dof_simplenum` classification.
    #[must_use]
    pub fn new(model: &ArticulatedModel) -> Self {
        let classification = classify_simple_bodies(model, &SimpleBodyConfig::default())
            .unwrap_or_else(|_| SimpleBodyClassification::disabled(model));
        Self::from_classification(model, classification)
    }

    /// Allocate a reusable workspace using custom [`SimpleBodyConfig`] demotion masks.
    ///
    /// # Errors
    /// Propagates validation errors from [`classify_simple_bodies`].
    pub fn with_simple_config(
        model: &ArticulatedModel,
        config: &SimpleBodyConfig<'_>,
    ) -> Result<Self, ComFrameError> {
        let classification = classify_simple_bodies(model, config)?;
        Ok(Self::from_classification(model, classification))
    }

    /// Allocate a reusable workspace with the `body_simple` fast path disabled
    /// (for exact ON-vs-OFF parity and before/after speedup benchmarking).
    #[must_use]
    pub fn without_simple_fast_path(model: &ArticulatedModel) -> Self {
        Self::from_classification(model, SimpleBodyClassification::disabled(model))
    }

    fn from_classification(
        model: &ArticulatedModel,
        classification: SimpleBodyClassification,
    ) -> Self {
        let nlink = model.link_count();
        let nv = model.dof_count();
        let nq = model.qpos_count();
        let ntree = model.tree_count();

        let mut link_parent = Vec::with_capacity(nlink);
        let mut link_root = Vec::with_capacity(nlink);
        let mut link_tree = Vec::with_capacity(nlink);
        let mut link_subtree_mass = Vec::with_capacity(nlink);
        let mut link_last_dof = vec![None; nlink];
        let mut dof_link = vec![0usize; nv];
        let mut dof_parent = vec![None; nv];
        let mut dof_armature = vec![0.0; nv];
        let mut dof_is_quat = vec![false; nv];

        for (i, link) in model.links().iter().enumerate() {
            let parent = link.parent();
            link_parent.push(parent);
            link_root.push(model.root_id(i).unwrap_or(i));
            link_tree.push(model.tree_id(i).unwrap_or(0));
            link_subtree_mass.push(link.inertia().mass());

            let mut dp = parent.and_then(|p| link_last_dof[p]);
            let dnum = link.joint().dof_count();
            let kind = link.joint().kind();
            if let Some(va) = model.dof_index(i) {
                let arm = link.joint().effective_armature();
                for k in 0..dnum {
                    dof_link[va + k] = i;
                    dof_parent[va + k] = dp;
                    dof_armature[va + k] = arm;
                    dof_is_quat[va + k] =
                        kind == JointKind::Ball || (kind == JointKind::Free && k >= 3);
                    dp = Some(va + k);
                }
            }
            link_last_dof[i] = dp;
        }
        for i in (0..nlink).rev() {
            if let Some(p) = link_parent[i] {
                link_subtree_mass[p] += link_subtree_mass[i];
            }
        }
        // Precompute iterative DFS Euler-tour intervals [link_tin[u], link_tout[u])
        // so subtree membership tests run in O(1) without recursion or index-order assumptions.
        let mut first_child = vec![None; nlink];
        let mut next_sibling = vec![None; nlink];
        for i in (0..nlink).rev() {
            if let Some(p) = link_parent[i] {
                next_sibling[i] = first_child[p];
                first_child[p] = Some(i);
            }
        }
        let mut link_tin = vec![0usize; nlink];
        let mut link_tout = vec![0usize; nlink];
        let mut timer = 0usize;
        let mut dfs_stack = Vec::with_capacity(nlink);
        for root in 0..nlink {
            if link_parent[root].is_some() {
                continue;
            }
            link_tin[root] = timer;
            timer += 1;
            dfs_stack.push((root, first_child[root]));
            while let Some(top) = dfs_stack.last_mut() {
                if let Some(child) = top.1 {
                    top.1 = next_sibling[child];
                    link_tin[child] = timer;
                    timer += 1;
                    dfs_stack.push((child, first_child[child]));
                } else {
                    let node = top.0;
                    link_tout[node] = timer;
                    dfs_stack.pop();
                }
            }
        }

        let z3 = Vec3::new(0.0, 0.0, 0.0);
        Self {
            nlink,
            nv,
            nq,
            ntree,
            pos_valid: false,
            vel_valid: false,
            crb_valid: false,
            acc_valid: false,
            cacc_gravity_world: z3,
            link_parent,
            link_root,
            link_tree,
            link_tin,
            link_tout,
            link_subtree_mass,
            link_last_dof,
            dof_link,
            dof_parent,
            dof_armature,
            dof_is_quat,
            classification,
            tree_origin: vec![z3; ntree],
            root_offset_in_base_world: vec![z3; ntree],
            world_rot: vec![Mat3::identity(); nlink],
            jparent_rot: vec![Mat3::identity(); nlink],
            rel_pos: vec![z3; nlink],
            rel_ipos: vec![z3; nlink],
            rel_subtree_com: vec![z3; nlink],
            xpos: vec![z3; nlink],
            xipos: vec![z3; nlink],
            subtree_com: vec![z3; nlink],
            cinert: vec![[0.0; 10]; nlink],
            crb: vec![[0.0; 10]; nlink],
            cdof: vec![[0.0; 6]; nv],
            cdof_dot: vec![[0.0; 6]; nv],
            cvel: vec![[0.0; 6]; nlink],
            cacc: vec![[0.0; 6]; nlink],
            cfrc: vec![[0.0; 6]; nlink],
            cfrc_ext: vec![[0.0; 6]; nlink],
            cfrc_int: vec![[0.0; 6]; nlink],
            subtree_momentum: vec![[0.0; 6]; nlink],
            dyn_rhs: vec![0.0; nv],
            last_ops: ComOpCounts::default(),
        }
    }

    /// Number of links in the bound model.
    #[must_use]
    pub const fn link_count(&self) -> usize {
        self.nlink
    }

    /// Number of velocity DoFs (`nv`) in the bound model.
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.nv
    }

    /// Number of position coordinates (`nq`) in the bound model.
    #[must_use]
    pub const fn qpos_count(&self) -> usize {
        self.nq
    }

    /// Number of disjoint kinematic trees in the bound model.
    #[must_use]
    pub const fn tree_count(&self) -> usize {
        self.ntree
    }

    /// Borrow the active [`SimpleBodyClassification`] tables (`body_simple`, `dof_simplenum`, `dof_m0`).
    #[must_use]
    pub fn classification(&self) -> &SimpleBodyClassification {
        &self.classification
    }

    /// Per-link precomputed subtree total mass [kg].
    #[must_use]
    pub fn subtree_mass(&self) -> &[f64] {
        &self.link_subtree_mass
    }

    /// Per-tree world origin (exact world translation subtracted before averaging).
    #[must_use]
    pub fn tree_origin(&self) -> &[Vec3] {
        &self.tree_origin
    }

    /// Per-link world-oriented rotation matrices `R_world_from_link`.
    #[must_use]
    pub fn world_rot(&self) -> &[Mat3] {
        &self.world_rot
    }

    /// Per-link world positions (`tree_origin[tree] + rel_pos[link]`).
    #[must_use]
    pub fn xpos(&self) -> &[Vec3] {
        &self.xpos
    }

    /// Per-link world CoM positions (`tree_origin[tree] + rel_ipos[link]`).
    #[must_use]
    pub fn xipos(&self) -> &[Vec3] {
        &self.xipos
    }

    /// Per-link world subtree CoM positions (`tree_origin[tree] + rel_subtree_com[link]`).
    #[must_use]
    pub fn subtree_com(&self) -> &[Vec3] {
        &self.subtree_com
    }

    /// Per-link subtree CoM relative to `tree_origin[tree]` (invariant under world shifts).
    #[must_use]
    pub fn rel_subtree_com(&self) -> &[Vec3] {
        &self.rel_subtree_com
    }

    /// Per-link root-relative origin position (invariant under world shifts).
    #[must_use]
    pub fn rel_pos(&self) -> &[Vec3] {
        &self.rel_pos
    }

    /// Per-link root-relative inertial center-of-mass position (invariant under world shifts).
    #[must_use]
    pub fn rel_ipos(&self) -> &[Vec3] {
        &self.rel_ipos
    }

    /// Compact 10-scalar link inertias in the `subtree_com[root]` frame.
    #[must_use]
    pub fn cinert(&self) -> &[ComInertia] {
        &self.cinert
    }

    /// Compact 10-scalar composite rigid-body inertias after [`com_crba_into`].
    #[must_use]
    pub fn crb(&self) -> &[ComInertia] {
        &self.crb
    }

    /// Per-DoF motion axes in the `subtree_com[root]` frame (`[angular, linear]`).
    #[must_use]
    pub fn cdof(&self) -> &[SpatialVec6] {
        &self.cdof
    }

    /// Per-DoF motion axis time derivatives `cvel × cdof` after [`com_vel_into`].
    #[must_use]
    pub fn cdof_dot(&self) -> &[SpatialVec6] {
        &self.cdof_dot
    }

    /// Per-link spatial velocities in the `subtree_com[root]` frame after [`com_vel_into`].
    #[must_use]
    pub fn cvel(&self) -> &[SpatialVec6] {
        &self.cvel
    }

    /// Per-link spatial accelerations in the `subtree_com[root]` frame.
    #[must_use]
    pub fn cacc(&self) -> &[SpatialVec6] {
        &self.cacc
    }

    /// Per-link accumulated wrenches from [`com_rne_into`].
    #[must_use]
    pub fn cfrc(&self) -> &[SpatialVec6] {
        &self.cfrc
    }

    /// Per-link external + contact wrenches mapped to `subtree_com[root]` after
    /// [`com_rne_post_constraint_into`].
    #[must_use]
    pub fn cfrc_ext(&self) -> &[SpatialVec6] {
        &self.cfrc_ext
    }

    /// Per-link internal constraint/joint reaction wrenches after [`com_rne_post_constraint_into`].
    #[must_use]
    pub fn cfrc_int(&self) -> &[SpatialVec6] {
        &self.cfrc_int
    }

    /// Per-link accumulated subtree spatial momentum `[L_com, p_world]` about
    /// `subtree_com[tree_root]` after [`com_subtree_momentum_into`].
    #[must_use]
    pub fn subtree_momentum(&self) -> &[SpatialVec6] {
        &self.subtree_momentum
    }

    /// Operation telemetry from the most recent sweep.
    #[must_use]
    pub const fn last_ops(&self) -> ComOpCounts {
        self.last_ops
    }

    /// Safe pointer-and-capacity snapshot proving zero warm heap allocations.
    #[must_use]
    pub fn allocation_snapshot(&self) -> ComFrameSnapshot {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut bytes: usize = 0;

        mix_vec(&mut h, &mut bytes, &self.link_parent);
        mix_vec(&mut h, &mut bytes, &self.link_root);
        mix_vec(&mut h, &mut bytes, &self.link_tree);
        mix_vec(&mut h, &mut bytes, &self.link_tin);
        mix_vec(&mut h, &mut bytes, &self.link_tout);
        mix_vec(&mut h, &mut bytes, &self.link_subtree_mass);
        mix_vec(&mut h, &mut bytes, &self.link_last_dof);
        mix_vec(&mut h, &mut bytes, &self.dof_link);
        mix_vec(&mut h, &mut bytes, &self.dof_parent);
        mix_vec(&mut h, &mut bytes, &self.dof_armature);
        mix_vec(&mut h, &mut bytes, &self.dof_is_quat);
        mix_vec(&mut h, &mut bytes, &self.classification.body_simple);
        mix_vec(&mut h, &mut bytes, &self.classification.dof_simplenum);
        mix_vec(&mut h, &mut bytes, &self.classification.dof_m0);
        mix_vec(&mut h, &mut bytes, &self.tree_origin);
        mix_vec(&mut h, &mut bytes, &self.root_offset_in_base_world);
        mix_vec(&mut h, &mut bytes, &self.world_rot);
        mix_vec(&mut h, &mut bytes, &self.jparent_rot);
        mix_vec(&mut h, &mut bytes, &self.rel_pos);
        mix_vec(&mut h, &mut bytes, &self.rel_ipos);
        mix_vec(&mut h, &mut bytes, &self.rel_subtree_com);
        mix_vec(&mut h, &mut bytes, &self.xpos);
        mix_vec(&mut h, &mut bytes, &self.xipos);
        mix_vec(&mut h, &mut bytes, &self.subtree_com);
        mix_vec(&mut h, &mut bytes, &self.cinert);
        mix_vec(&mut h, &mut bytes, &self.crb);
        mix_vec(&mut h, &mut bytes, &self.cdof);
        mix_vec(&mut h, &mut bytes, &self.cdof_dot);
        mix_vec(&mut h, &mut bytes, &self.cvel);
        mix_vec(&mut h, &mut bytes, &self.cacc);
        mix_vec(&mut h, &mut bytes, &self.cfrc);
        mix_vec(&mut h, &mut bytes, &self.cfrc_ext);
        mix_vec(&mut h, &mut bytes, &self.cfrc_int);
        mix_vec(&mut h, &mut bytes, &self.subtree_momentum);
        mix_vec(&mut h, &mut bytes, &self.dyn_rhs);

        ComFrameSnapshot {
            total_capacity_bytes: bytes,
            fingerprint: h,
        }
    }

    fn check_model(&self, model: &ArticulatedModel) -> Result<(), ComFrameError> {
        if self.nlink != model.link_count()
            || self.nv != model.dof_count()
            || self.nq != model.qpos_count()
            || self.ntree != model.tree_count()
        {
            return Err(ComFrameError::Articulated(
                ArticulatedError::WorkspaceModelMismatch,
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Shared-frame position, velocity, CRBA, RNE, post-constraint & Jacobian sweeps
// ---------------------------------------------------------------------------

/// Compute root-relative world-oriented poses, `subtree_com`, compact 10-scalar
/// `cinert`, and 6-scalar `cdof` axes (MuJoCo `mj_comPos`).
///
/// Accumulates `rel_pos`, `rel_ipos`, and `rel_subtree_com` strictly relative to
/// each tree's root joint origin `tree_origin[tree_id]` so world/root shifts of
/// arbitrary magnitude (e.g. `(10_000, -5_000, 200) m`) introduce **zero** `m ||r||²`
/// floating-point cancellation. Zero warm heap allocations.
///
/// # Errors
/// Refuses mismatched model/workspace, non-finite coordinates, or non-unit quaternions.
#[allow(clippy::too_many_lines)]
pub fn com_pos_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    ws: &mut ComFrameWorkspace,
) -> Result<(), ComFrameError> {
    ws.check_model(model)?;
    ws.pos_valid = false;
    ws.vel_valid = false;
    ws.crb_valid = false;
    ws.acc_valid = false;
    check_len_finite("com_pos.qpos", qpos, ws.nq)?;

    let r_base = base.world_from_base.rotation().matrix();
    let p_base = base.world_from_base.translation();
    check_vec3_finite("com_pos.base_translation", p_base)?;

    // Forward pass: rotations and root-relative positions (never adding `p_base` or root `p_free`!).
    for (i, link) in model.links().iter().enumerate() {
        let joint = link.joint();
        let (r_joint, p_joint) = match joint.kind() {
            JointKind::Fixed => (Mat3::identity(), Vec3::new(0.0, 0.0, 0.0)),
            JointKind::Revolute => {
                let qa = model.qpos_adr(i).ok_or(ComFrameError::IndexOutOfRange {
                    field: "com_pos.qpos_adr",
                    index: i,
                    limit: ws.nq,
                })?;
                let axis = joint.motion_subspace().angular;
                let rot = So3::exp(So3Tangent::new(axis.scale(qpos[qa])))
                    .map_err(|err| ComFrameError::Articulated(err.into()))?;
                (rot.matrix(), Vec3::new(0.0, 0.0, 0.0))
            }
            JointKind::Prismatic => {
                let qa = model.qpos_adr(i).ok_or(ComFrameError::IndexOutOfRange {
                    field: "com_pos.qpos_adr",
                    index: i,
                    limit: ws.nq,
                })?;
                let axis = joint.motion_subspace().linear;
                (Mat3::identity(), axis.scale(qpos[qa]))
            }
            JointKind::Helical => {
                let qa = model.qpos_adr(i).ok_or(ComFrameError::IndexOutOfRange {
                    field: "com_pos.qpos_adr",
                    index: i,
                    limit: ws.nq,
                })?;
                let sub = joint.motion_subspace();
                let rot = So3::exp(So3Tangent::new(sub.angular.scale(qpos[qa])))
                    .map_err(|err| ComFrameError::Articulated(err.into()))?;
                (rot.matrix(), sub.linear.scale(qpos[qa]))
            }
            JointKind::Ball => {
                let qa = model.qpos_adr(i).ok_or(ComFrameError::IndexOutOfRange {
                    field: "com_pos.qpos_adr",
                    index: i,
                    limit: ws.nq,
                })?;
                let rot = parse_quat(i, &qpos[qa..qa + 4])?;
                (rot.matrix(), Vec3::new(0.0, 0.0, 0.0))
            }
            JointKind::Free => {
                let qa = model.qpos_adr(i).ok_or(ComFrameError::IndexOutOfRange {
                    field: "com_pos.qpos_adr",
                    index: i,
                    limit: ws.nq,
                })?;
                let rot = parse_quat(i, &qpos[qa + 3..qa + 7])?;
                (
                    rot.matrix(),
                    Vec3::new(qpos[qa], qpos[qa + 1], qpos[qa + 2]),
                )
            }
        };

        let tf0 = link.parent_from_child_zero();
        let r0 = tf0.rotation().matrix();
        let p0 = tf0.translation();
        let r_parent = match ws.link_parent[i] {
            Some(p) => ws.world_rot[p],
            None => r_base,
        };
        let r_jp = r_parent.compose(r0);
        let r_w = r_jp.compose(r_joint);
        ws.jparent_rot[i] = r_jp;
        ws.world_rot[i] = r_w;

        let delta = r_parent.apply(p0) + r_jp.apply(p_joint);
        let tree = ws.link_tree[i];
        match ws.link_parent[i] {
            None => {
                ws.root_offset_in_base_world[tree] = delta;
                ws.tree_origin[tree] = p_base + delta;
                ws.rel_pos[i] = Vec3::new(0.0, 0.0, 0.0);
            }
            Some(p) => {
                ws.rel_pos[i] = ws.rel_pos[p] + delta;
            }
        }
        let rel_ip = ws.rel_pos[i] + r_w.apply(link.inertia().center_of_mass());
        ws.rel_ipos[i] = rel_ip;
        let orig = ws.tree_origin[tree];
        ws.xpos[i] = orig + ws.rel_pos[i];
        ws.xipos[i] = orig + rel_ip;
        // Initialize weighted first moment for backward subtree_com pass.
        ws.rel_subtree_com[i] = rel_ip.scale(link.inertia().mass());
    }

    // Backward pass: accumulate root-relative subtree first mass moments.
    for i in (0..ws.nlink).rev() {
        if let Some(p) = ws.link_parent[i] {
            ws.rel_subtree_com[p] = ws.rel_subtree_com[p] + ws.rel_subtree_com[i];
        }
    }

    // Normalize relative subtree CoMs and publish world `subtree_com`.
    for i in 0..ws.nlink {
        let smass = ws.link_subtree_mass[i];
        let rel_c = if smass < MIN_SUBTREE_MASS {
            ws.rel_ipos[i]
        } else {
            ws.rel_subtree_com[i].scale(1.0 / smass)
        };
        ws.rel_subtree_com[i] = rel_c;
        ws.subtree_com[i] = ws.tree_origin[ws.link_tree[i]] + rel_c;
    }

    // Map link inertias (`cinert`) and joint motion axes (`cdof`) into `subtree_com[root]`.
    for (i, link) in model.links().iter().enumerate() {
        let root = ws.link_root[i];
        let root_com = ws.rel_subtree_com[root];
        let inertia = link.inertia();
        let dif = sub_vec3(ws.rel_ipos[i], root_com);
        ws.cinert[i] = inert_com(inertia.inertia_com(), ws.world_rot[i], dif, inertia.mass());

        let Some(va) = model.dof_index(i) else {
            continue;
        };
        let joint = link.joint();
        let offset = sub_vec3(root_com, ws.rel_pos[i]);
        let rw = ws.world_rot[i];
        match joint.kind() {
            JointKind::Fixed => {}
            JointKind::Revolute => {
                let aw = rw.apply(joint.motion_subspace().angular);
                ws.cdof[va] = dof_com_rot(aw, offset);
            }
            JointKind::Prismatic => {
                let aw = rw.apply(joint.motion_subspace().linear);
                ws.cdof[va] = dof_com_slide(aw);
            }
            JointKind::Helical => {
                let sub = joint.motion_subspace();
                let aw = rw.apply(sub.angular);
                let uw = rw.apply(sub.linear);
                let lin = uw + aw.cross(offset);
                ws.cdof[va] = [aw.x, aw.y, aw.z, lin.x, lin.y, lin.z];
            }
            JointKind::Ball => {
                for k in 0..3 {
                    let aw = mat3_col(rw, k);
                    ws.cdof[va + k] = dof_com_rot(aw, offset);
                }
            }
            JointKind::Free => {
                let rjp = ws.jparent_rot[i];
                for k in 0..3 {
                    ws.cdof[va + k] = dof_com_slide(mat3_col(rjp, k));
                }
                for k in 0..3 {
                    let aw = mat3_col(rw, k);
                    ws.cdof[va + 3 + k] = dof_com_rot(aw, offset);
                }
            }
        }
    }

    ws.pos_valid = true;
    Ok(())
}

/// Forward velocity sweep in the shared `subtree_com[root]` frame (MuJoCo `mj_comVel`),
/// populating `cvel` and `cdof_dot`. Zero per-link Plücker transforms and zero warm
/// heap allocations.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], mismatched lengths, or non-finite inputs.
pub fn com_vel_into(
    model: &ArticulatedModel,
    base: BaseState,
    qvel: &[f64],
    ws: &mut ComFrameWorkspace,
) -> Result<(), ComFrameError> {
    ws.check_model(model)?;
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    ws.vel_valid = false;
    ws.acc_valid = false;
    check_len_finite("com_vel.qvel", qvel, ws.nv)?;
    check_vec3_finite("com_vel.base_twist.angular", base.twist_body.angular)?;
    check_vec3_finite("com_vel.base_twist.linear", base.twist_body.linear)?;

    let r_base = base.world_from_base.rotation().matrix();
    let has_base_twist =
        !is_zero_vec3(base.twist_body.angular) || !is_zero_vec3(base.twist_body.linear);
    let wb = r_base.apply(base.twist_body.angular);
    let vb = r_base.apply(base.twist_body.linear);

    for (i, link) in model.links().iter().enumerate() {
        let mut cv = match ws.link_parent[i] {
            Some(p) => ws.cvel[p],
            None => {
                if has_base_twist {
                    let tree = ws.link_tree[i];
                    let db = ws.root_offset_in_base_world[tree] + ws.rel_subtree_com[i];
                    let lin = vb + wb.cross(db);
                    [wb.x, wb.y, wb.z, lin.x, lin.y, lin.z]
                } else {
                    [0.0; 6]
                }
            }
        };

        if let Some(va) = model.dof_index(i) {
            match link.joint().kind() {
                JointKind::Fixed => {}
                JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                    let axis = ws.cdof[va];
                    ws.cdof_dot[va] = cross_motion(&cv, &axis);
                    let qv = qvel[va];
                    for k in 0..6 {
                        cv[k] += axis[k] * qv;
                    }
                }
                JointKind::Ball => {
                    for c in 0..3 {
                        ws.cdof_dot[va + c] = cross_motion(&cv, &ws.cdof[va + c]);
                    }
                    for c in 0..3 {
                        let axis = ws.cdof[va + c];
                        let qv = qvel[va + c];
                        for k in 0..6 {
                            cv[k] += axis[k] * qv;
                        }
                    }
                }
                JointKind::Free => {
                    if has_base_twist {
                        for c in 0..3 {
                            ws.cdof_dot[va + c] = cross_motion(&cv, &ws.cdof[va + c]);
                        }
                    } else {
                        for c in 0..3 {
                            ws.cdof_dot[va + c] = [0.0; 6];
                        }
                    }
                    for c in 0..3 {
                        let axis = ws.cdof[va + c];
                        let qv = qvel[va + c];
                        for k in 0..6 {
                            cv[k] += axis[k] * qv;
                        }
                    }
                    for c in 3..6 {
                        ws.cdof_dot[va + c] = cross_motion(&cv, &ws.cdof[va + c]);
                    }
                    for c in 3..6 {
                        let axis = ws.cdof[va + c];
                        let qv = qvel[va + c];
                        for k in 0..6 {
                            cv[k] += axis[k] * qv;
                        }
                    }
                }
            }
        }
        ws.cvel[i] = cv;
    }

    ws.vel_valid = true;
    Ok(())
}

/// Accumulate composite rigid-body inertias `ws.crb[i]` in the shared
/// `subtree_com[root]` frame via pure 10-scalar backward additions without
/// assembling the mass matrix. Zero warm allocations.
///
/// Required prior to [`com_subtree_com_jacobian_into`] and
/// [`com_subtree_angmom_matrix_into`] unless [`com_crba_into`] has already run
/// for the current configuration.
///
/// # Errors
/// Refuses calls before [`com_pos_into`].
pub fn com_crb_into(ws: &mut ComFrameWorkspace) -> Result<(), ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    for i in 0..ws.nlink {
        ws.crb[i] = ws.cinert[i];
    }
    for i in (0..ws.nlink).rev() {
        if let Some(p) = ws.link_parent[i] {
            let child = ws.crb[i];
            add_inert_in_place(&mut ws.crb[p], &child);
        }
    }
    ws.crb_valid = true;
    Ok(())
}

/// Composite rigid-body inertia assembly in the shared `subtree_com[root]` frame
/// with the `O(1)` `body_simple` / `dof_simplenum` diagonal copy fast path
/// (MuJoCo `mj_crb`). Writes directly into a standard [`TreeSparseMatrix`] compatible
/// with both `TreeSparseFactor` and [`SimpleAwareLdltFactor`]. Zero warm allocations.
///
/// # Errors
/// Refuses calls before [`com_pos_into`] or mismatched matrix pattern size.
pub fn com_crba_into(
    model: &ArticulatedModel,
    pattern: &TreeSparsityPattern,
    ws: &mut ComFrameWorkspace,
    output: &mut TreeSparseMatrix,
) -> Result<ComOpCounts, ComFrameError> {
    ws.check_model(model)?;
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if pattern.dof_count() != ws.nv || output.values().len() != pattern.col_ind().len() {
        return Err(ComFrameError::Articulated(
            ArticulatedError::WorkspaceModelMismatch,
        ));
    }

    let mut ops = ComOpCounts::default();

    // Copy link inertias (skip simple leaf bodies whose M rows copy dof_m0 directly).
    for i in 0..ws.nlink {
        ws.crb[i] = ws.cinert[i];
    }

    // Backward pass: pure 10-scalar additions (no Plücker X^T I X transforms!).
    for i in (0..ws.nlink).rev() {
        if let Some(p) = ws.link_parent[i] {
            let child = ws.crb[i];
            add_inert_in_place(&mut ws.crb[p], &child);
            ops.inertia_adds += 1;
            ops.plucker_transforms_eliminated += 1;
        }
    }
    ws.crb_valid = true;

    let row_adr = pattern.row_adr();
    let row_nnz = pattern.row_nnz();
    let values = output.values_mut();
    let simplenum = &ws.classification.dof_simplenum;
    let dof_m0 = &ws.classification.dof_m0;

    let mut i = 0;
    while i < ws.nv {
        let run = simplenum[i];
        if run > 0 {
            // O(1) simple-DOF run fast path: zero strict-lower triangle slots and copy dof_m0.
            let end_run = i + run;
            for d in i..end_run {
                let start = row_adr[d];
                let diag = start + row_nnz[d] - 1;
                for slot in start..diag {
                    values[slot] = 0.0;
                }
                values[diag] = dof_m0[d];
            }
            ops.simple_dof_copies += run;
            i = end_run;
            continue;
        }

        let body_i = ws.dof_link[i];
        let buf = mul_inert_vec(&ws.crb[body_i], &ws.cdof[i]);
        ops.inert_vec_muls += 1;

        let mut slot = row_adr[i] + row_nnz[i] - 1;
        let arm = ws.dof_armature[i];
        values[slot] = dot6(&ws.cdof[i], &buf) + if arm > 0.0 { arm } else { 0.0 };
        ops.dot6_ops += 1;

        let mut cur = ws.dof_parent[i];
        while let Some(j) = cur {
            slot -= 1;
            values[slot] = dot6(&ws.cdof[j], &buf);
            ops.dot6_ops += 1;
            ops.plucker_transforms_eliminated += 1;
            cur = ws.dof_parent[j];
        }
        i += 1;
    }

    ops.estimated_flops = (ops.inertia_adds as u64) * 10
        + (ops.inert_vec_muls as u64) * 42
        + (ops.dot6_ops as u64) * 11;
    ops.estimated_bytes =
        ((ws.nlink * 2 * 10 + ops.dot6_ops * 7 + values.len()) * size_of::<f64>()) as u64;
    ws.last_ops = ops;
    Ok(ops)
}

/// Recursive Newton–Euler inverse dynamics in the shared `subtree_com[root]` frame
/// (MuJoCo `mj_rne`).
///
/// - When `qacc` is `None`, computes pure bias forces `C(q, v) v + g(q)` (minus
///   any `external_body_wrench`).
/// - When `qacc` is `Some(acc)`, computes `M(q) acc + C(q, v) v + g(q)` (including
///   joint armature `armature * acc[d]` and subtracting any `external_body_wrench`
///   expressed in each link's body frame, matching `inverse_dynamics_into`).
///
/// Eliminates all per-link Plücker wrench transforms (`cfrc[parent] += cfrc[child]`).
/// Zero warm heap allocations.
///
/// # Errors
/// Refuses calls before [`com_vel_into`], mismatched slice lengths, or non-finite inputs.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn com_rne_into(
    model: &ArticulatedModel,
    base: BaseState,
    qvel: &[f64],
    qacc: Option<&[f64]>,
    gravity_world: Vec3,
    external_body_wrench: Option<&[Wrench]>,
    ws: &mut ComFrameWorkspace,
    result: &mut [f64],
) -> Result<ComOpCounts, ComFrameError> {
    ws.check_model(model)?;
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    check_len_finite("com_rne.qvel", qvel, ws.nv)?;
    if let Some(acc) = qacc {
        check_len_finite("com_rne.qacc", acc, ws.nv)?;
    }
    check_vec3_finite("com_rne.gravity_world", gravity_world)?;
    check_vec3_finite("com_rne.base_acc.angular", base.acceleration_body.angular)?;
    check_vec3_finite("com_rne.base_acc.linear", base.acceleration_body.linear)?;
    if let Some(ext) = external_body_wrench {
        if ext.len() != ws.nlink {
            return Err(ComFrameError::LengthMismatch {
                field: "com_rne.external_body_wrench",
                expected: ws.nlink,
                actual: ext.len(),
            });
        }
    }
    if result.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "com_rne.result",
            expected: ws.nv,
            actual: result.len(),
        });
    }

    let r_base = base.world_from_base.rotation().matrix();
    let has_base_acc = !is_zero_vec3(base.acceleration_body.angular)
        || !is_zero_vec3(base.acceleration_body.linear);
    let ab_ang = r_base.apply(base.acceleration_body.angular);
    let ab_lin = sub_vec3(r_base.apply(base.acceleration_body.linear), gravity_world);
    let neg_grav = gravity_world.scale(-1.0);

    let mut ops = ComOpCounts::default();

    // Forward pass: accumulate spatial acceleration and evaluate body net inertial wrench.
    for (i, link) in model.links().iter().enumerate() {
        let mut ca = match ws.link_parent[i] {
            Some(p) => ws.cacc[p],
            None => {
                if has_base_acc {
                    let tree = ws.link_tree[i];
                    let db = ws.root_offset_in_base_world[tree] + ws.rel_subtree_com[i];
                    let lin = ab_lin + ab_ang.cross(db);
                    [ab_ang.x, ab_ang.y, ab_ang.z, lin.x, lin.y, lin.z]
                } else {
                    [0.0, 0.0, 0.0, neg_grav.x, neg_grav.y, neg_grav.z]
                }
            }
        };

        if let Some(va) = model.dof_index(i) {
            let dnum = link.joint().dof_count();
            for c in 0..dnum {
                let d = va + c;
                let cdot = ws.cdof_dot[d];
                let qv = qvel[d];
                for k in 0..6 {
                    ca[k] += cdot[k] * qv;
                }
            }
            if let Some(acc) = qacc {
                for c in 0..dnum {
                    let d = va + c;
                    let axis = ws.cdof[d];
                    let qa = acc[d];
                    for k in 0..6 {
                        ca[k] += axis[k] * qa;
                    }
                }
            }
        }
        ws.cacc[i] = ca;

        let ia = mul_inert_vec(&ws.cinert[i], &ca);
        let iv = mul_inert_vec(&ws.cinert[i], &ws.cvel[i]);
        let bias = cross_force(&ws.cvel[i], &iv);
        ops.inert_vec_muls += 2;
        let mut fi = [
            ia[0] + bias[0],
            ia[1] + bias[1],
            ia[2] + bias[2],
            ia[3] + bias[3],
            ia[4] + bias[4],
            ia[5] + bias[5],
        ];

        if let Some(ext) = external_body_wrench {
            let w_b = ext[i];
            if !is_zero_vec3(w_b.torque) || !is_zero_vec3(w_b.force) {
                check_vec3_finite("com_rne.ext_torque", w_b.torque)?;
                check_vec3_finite("com_rne.ext_force", w_b.force)?;
                let rw = ws.world_rot[i];
                let tw = rw.apply(w_b.torque);
                let fw = rw.apply(w_b.force);
                let lever = sub_vec3(ws.rel_pos[i], ws.rel_subtree_com[ws.link_root[i]]);
                let ext_com = shift_wrench_world(tw, fw, lever);
                for k in 0..6 {
                    fi[k] -= ext_com[k];
                }
            }
        }
        ws.cfrc[i] = fi;
    }

    // Backward pass: pure 6-scalar additions (`cfrc[parent] += cfrc[child]`).
    for i in (0..ws.nlink).rev() {
        if let Some(p) = ws.link_parent[i] {
            let child = ws.cfrc[i];
            add_vec6_in_place(&mut ws.cfrc[p], &child);
            ops.wrench_adds += 1;
            ops.plucker_transforms_eliminated += 1;
        }
    }

    // Project onto joint motion axes + add armature * qacc.
    for d in 0..ws.nv {
        let body = ws.dof_link[d];
        let mut tau = dot6(&ws.cdof[d], &ws.cfrc[body]);
        if let Some(acc) = qacc {
            let arm = ws.dof_armature[d];
            if arm > 0.0 {
                tau += arm * acc[d];
            }
        }
        result[d] = tau;
        ops.dot6_ops += 1;
    }

    ops.estimated_flops = (ops.inert_vec_muls as u64) * 42
        + (ws.nlink as u64) * 30
        + (ops.wrench_adds as u64) * 6
        + (ops.dot6_ops as u64) * 11;
    ops.estimated_bytes = ((ws.nlink * (10 + 18) + ws.nv * 13) * size_of::<f64>()) as u64;
    ws.acc_valid = true;
    ws.cacc_gravity_world = gravity_world;
    ws.last_ops = ops;
    Ok(ops)
}

/// Forward spatial acceleration sweep in the shared `subtree_com[root]` frame,
/// populating `ws.cacc()` without performing wrench back-propagation.
///
/// Mirrors the forward pass of [`com_rne_into`], enabling zero-allocation
/// [`com_object_acceleration_into`] queries immediately after a forward-dynamics
/// solve yields `qacc`. Zero warm heap allocations.
///
/// # Errors
/// Refuses calls before [`com_vel_into`], mismatched slice lengths, or non-finite inputs.
pub fn com_acc_into(
    model: &ArticulatedModel,
    base: BaseState,
    qvel: &[f64],
    qacc: &[f64],
    gravity_world: Vec3,
    ws: &mut ComFrameWorkspace,
) -> Result<(), ComFrameError> {
    ws.check_model(model)?;
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    ws.acc_valid = false;
    check_len_finite("com_acc.qvel", qvel, ws.nv)?;
    check_len_finite("com_acc.qacc", qacc, ws.nv)?;
    check_vec3_finite("com_acc.gravity_world", gravity_world)?;
    check_vec3_finite("com_acc.base_acc.angular", base.acceleration_body.angular)?;
    check_vec3_finite("com_acc.base_acc.linear", base.acceleration_body.linear)?;

    let r_base = base.world_from_base.rotation().matrix();
    let has_base_acc = !is_zero_vec3(base.acceleration_body.angular)
        || !is_zero_vec3(base.acceleration_body.linear);
    let ab_ang = r_base.apply(base.acceleration_body.angular);
    let ab_lin = sub_vec3(r_base.apply(base.acceleration_body.linear), gravity_world);
    let neg_grav = gravity_world.scale(-1.0);

    for (i, link) in model.links().iter().enumerate() {
        let mut ca = match ws.link_parent[i] {
            Some(p) => ws.cacc[p],
            None => {
                if has_base_acc {
                    let tree = ws.link_tree[i];
                    let db = ws.root_offset_in_base_world[tree] + ws.rel_subtree_com[i];
                    let lin = ab_lin + ab_ang.cross(db);
                    [ab_ang.x, ab_ang.y, ab_ang.z, lin.x, lin.y, lin.z]
                } else {
                    [0.0, 0.0, 0.0, neg_grav.x, neg_grav.y, neg_grav.z]
                }
            }
        };
        if let Some(va) = model.dof_index(i) {
            let dnum = link.joint().dof_count();
            for c in 0..dnum {
                let d = va + c;
                let cdot = ws.cdof_dot[d];
                let axis = ws.cdof[d];
                let qv = qvel[d];
                let qa = qacc[d];
                for k in 0..6 {
                    ca[k] += cdot[k] * qv + axis[k] * qa;
                }
            }
        }
        ws.cacc[i] = ca;
    }

    ws.acc_valid = true;
    ws.cacc_gravity_world = gravity_world;
    Ok(())
}

/// Post-constraint recursive Newton–Euler pass (MuJoCo `mj_rnePostConstraint`):
/// maps body-frame external wrenches plus world-point and link-local contact
/// wrenches into `ws.cfrc_ext()` (centered at `subtree_com[root]`), evaluates
/// spatial accelerations `ws.cacc()`, and accumulates internal joint/reaction
/// wrenches into `ws.cfrc_int()` using pure 6-scalar backward additions.
///
/// Zero warm heap allocations.
///
/// # Errors
/// Refuses calls before [`com_vel_into`], out-of-range contact link indices,
/// mismatched slice lengths, or non-finite inputs.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn com_rne_post_constraint_into(
    model: &ArticulatedModel,
    base: BaseState,
    qvel: &[f64],
    qacc: &[f64],
    gravity_world: Vec3,
    external_body_wrench: Option<&[Wrench]>,
    contact_wrenches_world: &[ContactWrenchWorld],
    contact_wrenches_local: &[ContactWrenchLocal],
    ws: &mut ComFrameWorkspace,
) -> Result<ComOpCounts, ComFrameError> {
    ws.check_model(model)?;
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    check_len_finite("rne_post.qvel", qvel, ws.nv)?;
    check_len_finite("rne_post.qacc", qacc, ws.nv)?;
    check_vec3_finite("rne_post.gravity_world", gravity_world)?;
    if let Some(ext) = external_body_wrench {
        if ext.len() != ws.nlink {
            return Err(ComFrameError::LengthMismatch {
                field: "rne_post.external_body_wrench",
                expected: ws.nlink,
                actual: ext.len(),
            });
        }
    }

    for slot in &mut ws.cfrc_ext {
        *slot = [0.0; 6];
    }

    // 1. Body-frame external wrenches shifted to subtree_com[root].
    if let Some(ext) = external_body_wrench {
        for (i, w_b) in ext.iter().enumerate() {
            if is_zero_vec3(w_b.torque) && is_zero_vec3(w_b.force) {
                continue;
            }
            check_vec3_finite("rne_post.ext_torque", w_b.torque)?;
            check_vec3_finite("rne_post.ext_force", w_b.force)?;
            let rw = ws.world_rot[i];
            let lever = sub_vec3(ws.rel_pos[i], ws.rel_subtree_com[ws.link_root[i]]);
            let shifted = shift_wrench_world(rw.apply(w_b.torque), rw.apply(w_b.force), lever);
            add_vec6_in_place(&mut ws.cfrc_ext[i], &shifted);
        }
    }

    // 2. World-point contact wrenches (subtract tree_origin first to reduce cancellation).
    for cw in contact_wrenches_world {
        if cw.link_index >= ws.nlink {
            return Err(ComFrameError::IndexOutOfRange {
                field: "rne_post.contact_world.link_index",
                index: cw.link_index,
                limit: ws.nlink,
            });
        }
        check_vec3_finite("rne_post.contact_world.point", cw.point_world)?;
        check_vec3_finite("rne_post.contact_world.torque", cw.torque_world)?;
        check_vec3_finite("rne_post.contact_world.force", cw.force_world)?;
        let tree = ws.link_tree[cw.link_index];
        let root = ws.link_root[cw.link_index];
        let rel_pt = sub_vec3(cw.point_world, ws.tree_origin[tree]);
        let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
        let shifted = shift_wrench_world(cw.torque_world, cw.force_world, lever);
        add_vec6_in_place(&mut ws.cfrc_ext[cw.link_index], &shifted);
    }

    // 3. Link-local contact wrenches (exact 0-ULP invariance arbitrarily far from origin).
    for cl in contact_wrenches_local {
        if cl.link_index >= ws.nlink {
            return Err(ComFrameError::IndexOutOfRange {
                field: "rne_post.contact_local.link_index",
                index: cl.link_index,
                limit: ws.nlink,
            });
        }
        check_vec3_finite("rne_post.contact_local.point", cl.point_in_link)?;
        check_vec3_finite("rne_post.contact_local.torque", cl.torque_world)?;
        check_vec3_finite("rne_post.contact_local.force", cl.force_world)?;
        let root = ws.link_root[cl.link_index];
        let rel_pt =
            ws.rel_pos[cl.link_index] + ws.world_rot[cl.link_index].apply(cl.point_in_link);
        let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
        let shifted = shift_wrench_world(cl.torque_world, cl.force_world, lever);
        add_vec6_in_place(&mut ws.cfrc_ext[cl.link_index], &shifted);
    }

    let r_base = base.world_from_base.rotation().matrix();
    let has_base_acc = !is_zero_vec3(base.acceleration_body.angular)
        || !is_zero_vec3(base.acceleration_body.linear);
    let ab_ang = r_base.apply(base.acceleration_body.angular);
    let ab_lin = sub_vec3(r_base.apply(base.acceleration_body.linear), gravity_world);
    let neg_grav = gravity_world.scale(-1.0);

    let mut ops = ComOpCounts::default();
    for (i, link) in model.links().iter().enumerate() {
        let mut ca = match ws.link_parent[i] {
            Some(p) => ws.cacc[p],
            None => {
                if has_base_acc {
                    let tree = ws.link_tree[i];
                    let db = ws.root_offset_in_base_world[tree] + ws.rel_subtree_com[i];
                    let lin = ab_lin + ab_ang.cross(db);
                    [ab_ang.x, ab_ang.y, ab_ang.z, lin.x, lin.y, lin.z]
                } else {
                    [0.0, 0.0, 0.0, neg_grav.x, neg_grav.y, neg_grav.z]
                }
            }
        };
        if let Some(va) = model.dof_index(i) {
            let dnum = link.joint().dof_count();
            for c in 0..dnum {
                let d = va + c;
                let cdot = ws.cdof_dot[d];
                let axis = ws.cdof[d];
                let qv = qvel[d];
                let qa = qacc[d];
                for k in 0..6 {
                    ca[k] += cdot[k] * qv + axis[k] * qa;
                }
            }
        }
        ws.cacc[i] = ca;

        let ia = mul_inert_vec(&ws.cinert[i], &ca);
        let iv = mul_inert_vec(&ws.cinert[i], &ws.cvel[i]);
        let bias = cross_force(&ws.cvel[i], &iv);
        let ext = ws.cfrc_ext[i];
        ops.inert_vec_muls += 2;
        ws.cfrc_int[i] = [
            ia[0] + bias[0] - ext[0],
            ia[1] + bias[1] - ext[1],
            ia[2] + bias[2] - ext[2],
            ia[3] + bias[3] - ext[3],
            ia[4] + bias[4] - ext[4],
            ia[5] + bias[5] - ext[5],
        ];
    }

    for i in (0..ws.nlink).rev() {
        if let Some(p) = ws.link_parent[i] {
            let child = ws.cfrc_int[i];
            add_vec6_in_place(&mut ws.cfrc_int[p], &child);
            ops.wrench_adds += 1;
            ops.plucker_transforms_eliminated += 1;
        }
    }

    ops.estimated_flops =
        (ops.inert_vec_muls as u64) * 42 + (ws.nlink as u64) * 36 + (ops.wrench_adds as u64) * 6;
    ops.estimated_bytes = ((ws.nlink * (10 + 24) + ws.nv * 14) * size_of::<f64>()) as u64;
    ws.acc_valid = true;
    ws.cacc_gravity_world = gravity_world;
    ws.last_ops = ops;
    Ok(ops)
}

/// Total kinetic energy `sum_i 0.5 cvel[i]ᵀ cinert[i] cvel[i] + sum_d 0.5 armature[d] qvel[d]²`
/// computed directly in the shared `subtree_com[root]` frame.
///
/// # Errors
/// Refuses calls before [`com_vel_into`], mismatched `qvel` length, or non-finite values.
pub fn com_kinetic_energy(qvel: &[f64], ws: &ComFrameWorkspace) -> Result<f64, ComFrameError> {
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    check_len_finite("com_ke.qvel", qvel, ws.nv)?;
    let mut ke = 0.0;
    for i in 0..ws.nlink {
        let mom = mul_inert_vec(&ws.cinert[i], &ws.cvel[i]);
        ke += 0.5 * dot6(&ws.cvel[i], &mom);
    }
    for (d, &qv) in qvel.iter().enumerate() {
        let arm = ws.dof_armature[d];
        if arm > 0.0 {
            ke += 0.5 * arm * qv * qv;
        }
    }
    if !ke.is_finite() {
        return Err(ComFrameError::NonFinite {
            field: "com_ke.energy",
            index: 0,
        });
    }
    Ok(ke)
}

/// Accumulate per-link and per-tree subtree spatial momentum `[L_com, p_world]`
/// about `subtree_com[tree_root]` via pure 6-scalar backward additions.
///
/// # Errors
/// Refuses calls before [`com_vel_into`].
pub fn com_subtree_momentum_into(ws: &mut ComFrameWorkspace) -> Result<(), ComFrameError> {
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    for i in 0..ws.nlink {
        ws.subtree_momentum[i] = mul_inert_vec(&ws.cinert[i], &ws.cvel[i]);
    }
    for i in (0..ws.nlink).rev() {
        if let Some(p) = ws.link_parent[i] {
            let child = ws.subtree_momentum[i];
            add_vec6_in_place(&mut ws.subtree_momentum[p], &child);
        }
    }
    Ok(())
}

/// Assemble dense angular and linear point Jacobians (`[angular(3), linear(3)]`
/// per DoF column, length `nv`) for a point `point_in_link` rigidly attached to
/// `link_index`, directly from `cdof` without per-link rotations (0-ULP invariant
/// arbitrarily far from the world origin). Returns the number of ancestor DoFs filled.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid link index, or mismatched slice lengths.
pub fn com_point_jacobian_local_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_in_link: Vec3,
    jac_ang_out: &mut [[f64; 3]],
    jac_lin_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "point_jac.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("point_jac.point_in_link", point_in_link)?;
    let root = ws.link_root[link_index];
    let rel_pt = ws.rel_pos[link_index] + ws.world_rot[link_index].apply(point_in_link);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    fill_point_jacobian_lever(ws, link_index, lever, jac_ang_out, jac_lin_out)
}

/// Assemble dense angular and linear point Jacobians for a world-space point
/// `point_world` attached to `link_index`, subtracting `tree_origin[tree]` before
/// forming the lever arm relative to `rel_subtree_com[root]`.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid link index, or mismatched slice lengths.
pub fn com_point_jacobian_world_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_world: Vec3,
    jac_ang_out: &mut [[f64; 3]],
    jac_lin_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "point_jac.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("point_jac.point_world", point_world)?;
    let tree = ws.link_tree[link_index];
    let root = ws.link_root[link_index];
    let rel_pt = sub_vec3(point_world, ws.tree_origin[tree]);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    fill_point_jacobian_lever(ws, link_index, lever, jac_ang_out, jac_lin_out)
}

/// Emit a sparse scalar contact/constraint Jacobian row `J_row · v = dir_world · v_point`
/// in **ascending** DoF order by precomputing the 6D unit wrench `[r × dir_w, dir_w]`
/// once and performing one `dot6` per ancestor DoF (zero Plücker transforms; 0-ULP
/// invariant at arbitrary world translation). Returns `nnz` written.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid link index, or undersized output buffers.
pub fn com_contact_direction_row_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_in_link: Vec3,
    dir_world: Vec3,
    dof_indices_out: &mut [usize],
    values_out: &mut [f64],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "contact_row.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("contact_row.point_in_link", point_in_link)?;
    check_vec3_finite("contact_row.dir_world", dir_world)?;

    let root = ws.link_root[link_index];
    let rel_pt = ws.rel_pos[link_index] + ws.world_rot[link_index].apply(point_in_link);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    let unit_wrench = shift_wrench_world(Vec3::new(0.0, 0.0, 0.0), dir_world, lever);

    let mut count = 0usize;
    let mut cur = ws.link_last_dof[link_index];
    while let Some(d) = cur {
        count += 1;
        cur = ws.dof_parent[d];
    }
    if dof_indices_out.len() < count {
        return Err(ComFrameError::BufferTooSmall {
            field: "contact_row.dof_indices_out",
            required: count,
            actual: dof_indices_out.len(),
        });
    }
    if values_out.len() < count {
        return Err(ComFrameError::BufferTooSmall {
            field: "contact_row.values_out",
            required: count,
            actual: values_out.len(),
        });
    }

    let mut pos = count;
    let mut cur2 = ws.link_last_dof[link_index];
    while let Some(d) = cur2 {
        pos -= 1;
        dof_indices_out[pos] = d;
        values_out[pos] = dot6(&unit_wrench, &ws.cdof[d]);
        cur2 = ws.dof_parent[d];
    }
    Ok(count)
}

fn fill_point_jacobian_lever(
    ws: &ComFrameWorkspace,
    link_index: usize,
    lever: Vec3,
    jac_ang_out: &mut [[f64; 3]],
    jac_lin_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if jac_ang_out.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "point_jac.jac_ang_out",
            expected: ws.nv,
            actual: jac_ang_out.len(),
        });
    }
    if jac_lin_out.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "point_jac.jac_lin_out",
            expected: ws.nv,
            actual: jac_lin_out.len(),
        });
    }
    jac_ang_out.fill([0.0; 3]);
    jac_lin_out.fill([0.0; 3]);

    let mut touched = 0usize;
    let mut cur = ws.link_last_dof[link_index];
    while let Some(d) = cur {
        let axis = ws.cdof[d];
        let w = Vec3::new(axis[0], axis[1], axis[2]);
        let u = Vec3::new(axis[3], axis[4], axis[5]);
        let v_pt = u + w.cross(lever);
        jac_ang_out[d] = [w.x, w.y, w.z];
        jac_lin_out[d] = [v_pt.x, v_pt.y, v_pt.z];
        touched += 1;
        cur = ws.dof_parent[d];
    }
    Ok(touched)
}

/// Assemble the exact time derivative `dJ/dt` (`jac_ang_dot_out`, `jac_lin_dot_out`,
/// length `nv`) of the point Jacobian for a point `point_in_link` rigidly attached to
/// `link_index` (MuJoCo `mj_jacDot`, 0-ULP invariant at arbitrary world translation).
///
/// Recomputes `cdof_dot = cross_motion(cvel[dof_link], cdof)` on `Ball` and `Free`
/// rotational DoFs so every individual column matches `dJ[:, d]/dt` for operational-space
/// WBC (`x_ddot = J * qacc + J_dot * qvel`). Zero heap allocations.
///
/// # Errors
/// Refuses calls before [`com_vel_into`], invalid link index, non-finite inputs, or
/// mismatched output slice lengths.
pub fn com_point_jacobian_dot_local_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_in_link: Vec3,
    jac_ang_dot_out: &mut [[f64; 3]],
    jac_lin_dot_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "point_jac_dot.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("point_jac_dot.point_in_link", point_in_link)?;
    let root = ws.link_root[link_index];
    let rel_pt = ws.rel_pos[link_index] + ws.world_rot[link_index].apply(point_in_link);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    fill_point_jacobian_dot_lever(ws, link_index, lever, jac_ang_dot_out, jac_lin_dot_out)
}

/// Assemble the exact time derivative `dJ/dt` (`jac_ang_dot_out`, `jac_lin_dot_out`,
/// length `nv`) of the point Jacobian for a world-space point `point_world` rigidly
/// attached to `link_index` (MuJoCo `mj_jacDot`). Zero heap allocations.
///
/// # Errors
/// Refuses calls before [`com_vel_into`], invalid link index, non-finite inputs, or
/// mismatched output slice lengths.
pub fn com_point_jacobian_dot_world_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_world: Vec3,
    jac_ang_dot_out: &mut [[f64; 3]],
    jac_lin_dot_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "point_jac_dot.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("point_jac_dot.point_world", point_world)?;
    let tree = ws.link_tree[link_index];
    let root = ws.link_root[link_index];
    let rel_pt = sub_vec3(point_world, ws.tree_origin[tree]);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    fill_point_jacobian_dot_lever(ws, link_index, lever, jac_ang_dot_out, jac_lin_dot_out)
}

fn fill_point_jacobian_dot_lever(
    ws: &ComFrameWorkspace,
    link_index: usize,
    lever: Vec3,
    jac_ang_dot_out: &mut [[f64; 3]],
    jac_lin_dot_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if jac_ang_dot_out.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "point_jac_dot.jac_ang_dot_out",
            expected: ws.nv,
            actual: jac_ang_dot_out.len(),
        });
    }
    if jac_lin_dot_out.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "point_jac_dot.jac_lin_dot_out",
            expected: ws.nv,
            actual: jac_lin_dot_out.len(),
        });
    }
    jac_ang_dot_out.fill([0.0; 3]);
    jac_lin_dot_out.fill([0.0; 3]);

    let cv_body = ws.cvel[link_index];
    let w_body = Vec3::new(cv_body[0], cv_body[1], cv_body[2]);
    let v_com_body = Vec3::new(cv_body[3], cv_body[4], cv_body[5]);
    let pvel_lin = v_com_body + w_body.cross(lever);

    let mut touched = 0usize;
    let mut cur = ws.link_last_dof[link_index];
    while let Some(d) = cur {
        let axis = ws.cdof[d];
        let axis_dot = if ws.dof_is_quat[d] {
            cross_motion(&ws.cvel[ws.dof_link[d]], &axis)
        } else {
            ws.cdof_dot[d]
        };
        let w = Vec3::new(axis[0], axis[1], axis[2]);
        let w_dot = Vec3::new(axis_dot[0], axis_dot[1], axis_dot[2]);
        let u_dot = Vec3::new(axis_dot[3], axis_dot[4], axis_dot[5]);
        let v_dot = u_dot + w_dot.cross(lever) + w.cross(pvel_lin);
        jac_ang_dot_out[d] = [w_dot.x, w_dot.y, w_dot.z];
        jac_lin_dot_out[d] = [v_dot.x, v_dot.y, v_dot.z];
        touched += 1;
        cur = ws.dof_parent[d];
    }
    Ok(touched)
}

#[inline]
fn link_is_in_subtree(ws: &ComFrameWorkspace, link: usize, subtree_root: usize) -> bool {
    let tin = ws.link_tin[link];
    tin >= ws.link_tin[subtree_root] && tin < ws.link_tout[subtree_root]
}

/// Assemble the `3 × nv` world-frame subtree center-of-mass Jacobian `J_com`
/// (`v_com[link_index] = J_com * qvel`, MuJoCo `mj_jacSubtreeCom`) in `O(nv)` using
/// precomputed composite rigid-body inertias `ws.crb` and `ws.cdof`.
///
/// Works for any valid topological link ordering (DFS or BFS) and multi-tree models,
/// with 0-ULP translation invariance and zero heap allocations. Returns the number of
/// influencing DoF columns filled.
///
/// # Errors
/// Refuses calls before [`com_pos_into`] and [`com_crb_into`]/[`com_crba_into`],
/// invalid `link_index`, or mismatched output length.
pub fn com_subtree_com_jacobian_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    jac_com_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if !ws.crb_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_crb_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "subtree_com_jac.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    if jac_com_out.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "subtree_com_jac.jac_com_out",
            expected: ws.nv,
            actual: jac_com_out.len(),
        });
    }
    jac_com_out.fill([0.0; 3]);
    let mass = ws.link_subtree_mass[link_index];
    if mass <= MIN_SUBTREE_MASS {
        return Ok(0);
    }
    let inv_mass = 1.0 / mass;
    let mut touched = 0usize;

    let crb_sub = ws.crb[link_index];
    let mut cur = ws.link_parent[link_index].and_then(|p| ws.link_last_dof[p]);
    while let Some(d) = cur {
        let mom = mul_inert_vec(&crb_sub, &ws.cdof[d]);
        jac_com_out[d] = [mom[3] * inv_mass, mom[4] * inv_mass, mom[5] * inv_mass];
        touched += 1;
        cur = ws.dof_parent[d];
    }
    for d in 0..ws.nv {
        let b = ws.dof_link[d];
        if link_is_in_subtree(ws, b, link_index) {
            let mom = mul_inert_vec(&ws.crb[b], &ws.cdof[d]);
            jac_com_out[d] = [mom[3] * inv_mass, mom[4] * inv_mass, mom[5] * inv_mass];
            touched += 1;
        }
    }
    Ok(touched)
}

/// Assemble the `3 × nv` centroidal angular momentum matrix `H_G` about
/// `subtree_com[link_index]` (`L_subtree = H_G * qvel`, upgrading MuJoCo's `O(n²)`
/// `mj_angmomMat` to `O(nv)`) using composite rigid-body inertias `ws.crb` and
/// root-relative CoM shift `rel_subtree_com[link_index] - rel_subtree_com[root]`.
///
/// Works for any valid topological link ordering (DFS or BFS) and multi-tree models,
/// with 0-ULP translation invariance and zero heap allocations. Returns the number of
/// influencing DoF columns filled.
///
/// # Errors
/// Refuses calls before [`com_pos_into`] and [`com_crb_into`]/[`com_crba_into`],
/// invalid `link_index`, or mismatched output length.
pub fn com_subtree_angmom_matrix_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    angmom_out: &mut [[f64; 3]],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if !ws.crb_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_crb_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "subtree_angmom.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    if angmom_out.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "subtree_angmom.angmom_out",
            expected: ws.nv,
            actual: angmom_out.len(),
        });
    }
    angmom_out.fill([0.0; 3]);
    let root = ws.link_root[link_index];
    let shift = sub_vec3(ws.rel_subtree_com[link_index], ws.rel_subtree_com[root]);
    let mut touched = 0usize;

    let crb_sub = ws.crb[link_index];
    let mut cur = ws.link_parent[link_index].and_then(|p| ws.link_last_dof[p]);
    while let Some(d) = cur {
        let mom = mul_inert_vec(&crb_sub, &ws.cdof[d]);
        let l_root = Vec3::new(mom[0], mom[1], mom[2]);
        let p_lin = Vec3::new(mom[3], mom[4], mom[5]);
        let l_sub = sub_vec3(l_root, shift.cross(p_lin));
        angmom_out[d] = [l_sub.x, l_sub.y, l_sub.z];
        touched += 1;
        cur = ws.dof_parent[d];
    }
    for d in 0..ws.nv {
        let b = ws.dof_link[d];
        if link_is_in_subtree(ws, b, link_index) {
            let mom = mul_inert_vec(&ws.crb[b], &ws.cdof[d]);
            let l_root = Vec3::new(mom[0], mom[1], mom[2]);
            let p_lin = Vec3::new(mom[3], mom[4], mom[5]);
            let l_sub = sub_vec3(l_root, shift.cross(p_lin));
            angmom_out[d] = [l_sub.x, l_sub.y, l_sub.z];
            touched += 1;
        }
    }
    Ok(touched)
}

/// Accumulate generalized forces `qfrc_target += J_pᵀ [torque_world; force_world]`
/// for a world-frame force and torque applied at `point_world` on `link_index` in
/// `O(depth)` without materializing a Jacobian (MuJoCo `mj_applyFT`).
///
/// Strictly adds into `qfrc_target` (does not clear prior entries) so callers can
/// superimpose multiple contact or interaction wrenches. Zero heap allocations.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid `link_index`, non-finite inputs,
/// or mismatched `qfrc_target` length.
pub fn com_apply_ft_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    force_world: Vec3,
    torque_world: Vec3,
    point_world: Vec3,
    qfrc_target: &mut [f64],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "apply_ft.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("apply_ft.force_world", force_world)?;
    check_vec3_finite("apply_ft.torque_world", torque_world)?;
    check_vec3_finite("apply_ft.point_world", point_world)?;
    let tree = ws.link_tree[link_index];
    let root = ws.link_root[link_index];
    let rel_pt = sub_vec3(point_world, ws.tree_origin[tree]);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    accumulate_ft_lever(ws, link_index, force_world, torque_world, lever, qfrc_target)
}

/// Accumulate generalized forces `qfrc_target += J_pᵀ [torque_world; force_world]`
/// for a world-frame force and torque applied at link-local `point_in_link` on
/// `link_index` (0-ULP translation invariant at arbitrary world offsets).
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid `link_index`, non-finite inputs,
/// or mismatched `qfrc_target` length.
pub fn com_apply_ft_local_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    force_world: Vec3,
    torque_world: Vec3,
    point_in_link: Vec3,
    qfrc_target: &mut [f64],
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "apply_ft.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("apply_ft.force_world", force_world)?;
    check_vec3_finite("apply_ft.torque_world", torque_world)?;
    check_vec3_finite("apply_ft.point_in_link", point_in_link)?;
    let root = ws.link_root[link_index];
    let rel_pt = ws.rel_pos[link_index] + ws.world_rot[link_index].apply(point_in_link);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    accumulate_ft_lever(ws, link_index, force_world, torque_world, lever, qfrc_target)
}

fn accumulate_ft_lever(
    ws: &ComFrameWorkspace,
    link_index: usize,
    force_world: Vec3,
    torque_world: Vec3,
    lever: Vec3,
    qfrc_target: &mut [f64],
) -> Result<usize, ComFrameError> {
    if qfrc_target.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "apply_ft.qfrc_target",
            expected: ws.nv,
            actual: qfrc_target.len(),
        });
    }
    let wrench = shift_wrench_world(torque_world, force_world, lever);
    let mut touched = 0usize;
    let mut cur = ws.link_last_dof[link_index];
    while let Some(d) = cur {
        qfrc_target[d] += dot6(&wrench, &ws.cdof[d]);
        touched += 1;
        cur = ws.dof_parent[d];
    }
    Ok(touched)
}

/// Assemble the `3 × nv` point Jacobian `J_point` and/or `3 × nv` directional axis
/// Jacobian `J_axis` (`J_axis[:, d] = J_ang[:, d] × axis_world`, MuJoCo `mj_jacPointAxis`)
/// for a point `point_in_link` and direction `axis_in_link` rigidly attached to
/// `link_index` (0-ULP translation invariant, zero heap allocations).
///
/// Ideal for 5-DoF gaze, pointing, and peg-in-hole insertion tasks where roll about
/// `axis_in_link` is unconstrained. Either output slice may be `None`.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid `link_index`, non-finite inputs, or
/// mismatched output slice lengths.
pub fn com_jac_point_axis_local_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_in_link: Vec3,
    axis_in_link: Vec3,
    jac_point_out: Option<&mut [[f64; 3]]>,
    jac_axis_out: Option<&mut [[f64; 3]]>,
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "jac_point_axis.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("jac_point_axis.point_in_link", point_in_link)?;
    check_vec3_finite("jac_point_axis.axis_in_link", axis_in_link)?;
    let root = ws.link_root[link_index];
    let rw = ws.world_rot[link_index];
    let rel_pt = ws.rel_pos[link_index] + rw.apply(point_in_link);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    let axis_world = rw.apply(axis_in_link);
    fill_point_axis_jacobian(ws, link_index, lever, axis_world, jac_point_out, jac_axis_out)
}

/// Assemble the `3 × nv` point Jacobian `J_point` and/or `3 × nv` directional axis
/// Jacobian `J_axis` (`J_axis[:, d] = J_ang[:, d] × axis_world`, MuJoCo `mj_jacPointAxis`)
/// for a world-space point `point_world` and world-space direction `axis_world` rigidly
/// attached to `link_index`. Zero heap allocations.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid `link_index`, non-finite inputs, or
/// mismatched output slice lengths.
pub fn com_jac_point_axis_world_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_world: Vec3,
    axis_world: Vec3,
    jac_point_out: Option<&mut [[f64; 3]]>,
    jac_axis_out: Option<&mut [[f64; 3]]>,
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "jac_point_axis.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("jac_point_axis.point_world", point_world)?;
    check_vec3_finite("jac_point_axis.axis_world", axis_world)?;
    let tree = ws.link_tree[link_index];
    let root = ws.link_root[link_index];
    let rel_pt = sub_vec3(point_world, ws.tree_origin[tree]);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);
    fill_point_axis_jacobian(ws, link_index, lever, axis_world, jac_point_out, jac_axis_out)
}

fn fill_point_axis_jacobian(
    ws: &ComFrameWorkspace,
    link_index: usize,
    lever: Vec3,
    axis_world: Vec3,
    mut jac_point_out: Option<&mut [[f64; 3]]>,
    mut jac_axis_out: Option<&mut [[f64; 3]]>,
) -> Result<usize, ComFrameError> {
    if let Some(ref jp) = jac_point_out {
        if jp.len() != ws.nv {
            return Err(ComFrameError::LengthMismatch {
                field: "jac_point_axis.jac_point_out",
                expected: ws.nv,
                actual: jp.len(),
            });
        }
    }
    if let Some(ref ja) = jac_axis_out {
        if ja.len() != ws.nv {
            return Err(ComFrameError::LengthMismatch {
                field: "jac_point_axis.jac_axis_out",
                expected: ws.nv,
                actual: ja.len(),
            });
        }
    }
    if let Some(jp) = jac_point_out.as_deref_mut() {
        jp.fill([0.0; 3]);
    }
    if let Some(ja) = jac_axis_out.as_deref_mut() {
        ja.fill([0.0; 3]);
    }

    let mut touched = 0usize;
    let mut cur = ws.link_last_dof[link_index];
    while let Some(d) = cur {
        let axis = ws.cdof[d];
        let w = Vec3::new(axis[0], axis[1], axis[2]);
        if let Some(jp) = jac_point_out.as_deref_mut() {
            let u = Vec3::new(axis[3], axis[4], axis[5]);
            let v_pt = u + w.cross(lever);
            jp[d] = [v_pt.x, v_pt.y, v_pt.z];
        }
        if let Some(ja) = jac_axis_out.as_deref_mut() {
            let da = w.cross(axis_world);
            ja[d] = [da.x, da.y, da.z];
        }
        touched += 1;
        cur = ws.dof_parent[d];
    }
    Ok(touched)
}

/// Assemble the relative Jacobian `J_dif = J_b(point_b) - J_a(point_a)` between
/// optional links `link_a` and `link_b` (`None` = stationary world) using link-local
/// points (MuJoCo `mj_jacDifPair`, 0-ULP translation invariant, zero heap allocations).
///
/// Uses `O(1)` Euler-tour LCA detection to cancel common ancestor DoFs analytically:
/// - Common-ancestor angular columns are identically `0.0` (zero floating-point cancellation).
/// - Common-ancestor linear columns equal `w_d × (point_b - point_a)`, and when
///   `point_b == point_a` (shared contact/constraint point) the entire common ancestor
///   chain above the LCA is skipped in `O(1)`.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid link indices, non-finite inputs, or
/// mismatched output slice lengths.
#[allow(clippy::too_many_arguments)]
pub fn com_jac_dif_pair_local_into(
    ws: &ComFrameWorkspace,
    link_a: Option<usize>,
    point_a_local: Vec3,
    link_b: Option<usize>,
    point_b_local: Vec3,
    jac_ang_out: Option<&mut [[f64; 3]]>,
    jac_lin_out: Option<&mut [[f64; 3]]>,
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if let Some(la) = link_a {
        if la >= ws.nlink {
            return Err(ComFrameError::IndexOutOfRange {
                field: "jac_dif_pair.link_a",
                index: la,
                limit: ws.nlink,
            });
        }
    }
    if let Some(lb) = link_b {
        if lb >= ws.nlink {
            return Err(ComFrameError::IndexOutOfRange {
                field: "jac_dif_pair.link_b",
                index: lb,
                limit: ws.nlink,
            });
        }
    }
    check_vec3_finite("jac_dif_pair.point_a_local", point_a_local)?;
    check_vec3_finite("jac_dif_pair.point_b_local", point_b_local)?;

    let (lever_a, rel_a) = match link_a {
        Some(la) => {
            let root = ws.link_root[la];
            let rel = ws.rel_pos[la] + ws.world_rot[la].apply(point_a_local);
            (sub_vec3(rel, ws.rel_subtree_com[root]), rel)
        }
        None => (Vec3::new(0.0, 0.0, 0.0), point_a_local),
    };
    let (lever_b, rel_b) = match link_b {
        Some(lb) => {
            let root = ws.link_root[lb];
            let rel = ws.rel_pos[lb] + ws.world_rot[lb].apply(point_b_local);
            (sub_vec3(rel, ws.rel_subtree_com[root]), rel)
        }
        None => (Vec3::new(0.0, 0.0, 0.0), point_b_local),
    };
    // `diff_ab` is only ever evaluated on common ancestors (same tree => same tree_origin).
    let diff_ab = sub_vec3(rel_b, rel_a);
    fill_dif_pair_jacobian(
        ws,
        link_a,
        lever_a,
        link_b,
        lever_b,
        diff_ab,
        jac_ang_out,
        jac_lin_out,
    )
}

/// Assemble the relative Jacobian `J_dif = J_b(point_b_world) - J_a(point_a_world)`
/// between optional links `link_a` and `link_b` (`None` = stationary world) using
/// world-space points (MuJoCo `mj_jacDifPair`, with `O(1)` Euler-tour LCA skip).
/// Zero heap allocations.
///
/// # Errors
/// Refuses calls before [`com_pos_into`], invalid link indices, non-finite inputs, or
/// mismatched output slice lengths.
#[allow(clippy::too_many_arguments)]
pub fn com_jac_dif_pair_world_into(
    ws: &ComFrameWorkspace,
    link_a: Option<usize>,
    point_a_world: Vec3,
    link_b: Option<usize>,
    point_b_world: Vec3,
    jac_ang_out: Option<&mut [[f64; 3]]>,
    jac_lin_out: Option<&mut [[f64; 3]]>,
) -> Result<usize, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if let Some(la) = link_a {
        if la >= ws.nlink {
            return Err(ComFrameError::IndexOutOfRange {
                field: "jac_dif_pair.link_a",
                index: la,
                limit: ws.nlink,
            });
        }
    }
    if let Some(lb) = link_b {
        if lb >= ws.nlink {
            return Err(ComFrameError::IndexOutOfRange {
                field: "jac_dif_pair.link_b",
                index: lb,
                limit: ws.nlink,
            });
        }
    }
    check_vec3_finite("jac_dif_pair.point_a_world", point_a_world)?;
    check_vec3_finite("jac_dif_pair.point_b_world", point_b_world)?;

    let lever_a = match link_a {
        Some(la) => {
            let tree = ws.link_tree[la];
            let root = ws.link_root[la];
            let rel = sub_vec3(point_a_world, ws.tree_origin[tree]);
            sub_vec3(rel, ws.rel_subtree_com[root])
        }
        None => Vec3::new(0.0, 0.0, 0.0),
    };
    let lever_b = match link_b {
        Some(lb) => {
            let tree = ws.link_tree[lb];
            let root = ws.link_root[lb];
            let rel = sub_vec3(point_b_world, ws.tree_origin[tree]);
            sub_vec3(rel, ws.rel_subtree_com[root])
        }
        None => Vec3::new(0.0, 0.0, 0.0),
    };
    let diff_ab = sub_vec3(point_b_world, point_a_world);
    fill_dif_pair_jacobian(
        ws,
        link_a,
        lever_a,
        link_b,
        lever_b,
        diff_ab,
        jac_ang_out,
        jac_lin_out,
    )
}

#[allow(clippy::too_many_arguments)]
fn fill_dif_pair_jacobian(
    ws: &ComFrameWorkspace,
    link_a: Option<usize>,
    lever_a: Vec3,
    link_b: Option<usize>,
    lever_b: Vec3,
    diff_ab: Vec3,
    mut jac_ang_out: Option<&mut [[f64; 3]]>,
    mut jac_lin_out: Option<&mut [[f64; 3]]>,
) -> Result<usize, ComFrameError> {
    if let Some(ref ja) = jac_ang_out {
        if ja.len() != ws.nv {
            return Err(ComFrameError::LengthMismatch {
                field: "jac_dif_pair.jac_ang_out",
                expected: ws.nv,
                actual: ja.len(),
            });
        }
    }
    if let Some(ref jl) = jac_lin_out {
        if jl.len() != ws.nv {
            return Err(ComFrameError::LengthMismatch {
                field: "jac_dif_pair.jac_lin_out",
                expected: ws.nv,
                actual: jl.len(),
            });
        }
    }
    if let Some(ja) = jac_ang_out.as_deref_mut() {
        ja.fill([0.0; 3]);
    }
    if let Some(jl) = jac_lin_out.as_deref_mut() {
        jl.fill([0.0; 3]);
    }

    let same_point = is_zero_vec3(diff_ab);
    let mut touched = 0usize;

    // Walk ancestors of `link_b` (+J_b below LCA, analytical cancellation above LCA).
    if let Some(lb) = link_b {
        let mut cur = ws.link_last_dof[lb];
        while let Some(d) = cur {
            let is_common = link_a.is_some_and(|la| link_is_in_subtree(ws, la, ws.dof_link[d]));
            if is_common {
                if same_point || jac_lin_out.is_none() {
                    break;
                }
                if let Some(jl) = jac_lin_out.as_deref_mut() {
                    let axis = ws.cdof[d];
                    let w = Vec3::new(axis[0], axis[1], axis[2]);
                    let v = w.cross(diff_ab);
                    jl[d] = [v.x, v.y, v.z];
                    touched += 1;
                }
            } else {
                let axis = ws.cdof[d];
                let w = Vec3::new(axis[0], axis[1], axis[2]);
                if let Some(ja) = jac_ang_out.as_deref_mut() {
                    ja[d] = [w.x, w.y, w.z];
                }
                if let Some(jl) = jac_lin_out.as_deref_mut() {
                    let u = Vec3::new(axis[3], axis[4], axis[5]);
                    let v = u + w.cross(lever_b);
                    jl[d] = [v.x, v.y, v.z];
                }
                touched += 1;
            }
            cur = ws.dof_parent[d];
        }
    }

    // Walk strict-non-common ancestors of `link_a` (-J_a below LCA; break at first common ancestor).
    if let Some(la) = link_a {
        let mut cur = ws.link_last_dof[la];
        while let Some(d) = cur {
            if link_b.is_some_and(|lb| link_is_in_subtree(ws, lb, ws.dof_link[d])) {
                break;
            }
            let axis = ws.cdof[d];
            let w = Vec3::new(axis[0], axis[1], axis[2]);
            if let Some(ja) = jac_ang_out.as_deref_mut() {
                ja[d] = [-w.x, -w.y, -w.z];
            }
            if let Some(jl) = jac_lin_out.as_deref_mut() {
                let u = Vec3::new(axis[3], axis[4], axis[5]);
                let v = u + w.cross(lever_a);
                jl[d] = [-v.x, -v.y, -v.z];
            }
            touched += 1;
            cur = ws.dof_parent[d];
        }
    }

    Ok(touched)
}

/// Compute the 6D velocity `[angular(3), linear(3)]` of a frame attached to `link_index`
/// at link-local offset `point_in_link` with optional local orientation `rot_in_link`
/// (MuJoCo `mj_objectVelocity`, 0-ULP translation invariant, zero heap allocations).
///
/// - When `local_frame == false`, components are expressed in world axes.
/// - When `local_frame == true`, components are rotated into the object's local axes
///   (`R_obj = world_rot[link_index] * rot_in_link.unwrap_or(I)`).
///
/// # Errors
/// Refuses calls before [`com_vel_into`], invalid `link_index`, or non-finite inputs.
pub fn com_object_velocity_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_in_link: Vec3,
    rot_in_link: Option<Mat3>,
    local_frame: bool,
) -> Result<SpatialVec6, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "object_velocity.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("object_velocity.point_in_link", point_in_link)?;
    if let Some(r) = rot_in_link {
        check_len_finite("object_velocity.rot_in_link", &r.m, 9)?;
    }

    let root = ws.link_root[link_index];
    let rw = ws.world_rot[link_index];
    let rel_pt = ws.rel_pos[link_index] + rw.apply(point_in_link);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);

    let cv = ws.cvel[link_index];
    let w_world = Vec3::new(cv[0], cv[1], cv[2]);
    let v_world = Vec3::new(cv[3], cv[4], cv[5]) + w_world.cross(lever);

    let (w_out, v_out) = if local_frame {
        let r_obj_t = match rot_in_link {
            Some(r_loc) => rw.compose(r_loc).transpose(),
            None => rw.transpose(),
        };
        (r_obj_t.apply(w_world), r_obj_t.apply(v_world))
    } else {
        (w_world, v_world)
    };
    Ok([w_out.x, w_out.y, w_out.z, v_out.x, v_out.y, v_out.z])
}

/// Compute the 6D classical acceleration `[angular(3), linear(3)]` of a frame attached
/// to `link_index` at link-local offset `point_in_link` with optional local orientation
/// `rot_in_link` (MuJoCo `mj_objectAcceleration`, 0-ULP translation invariant, zero heap
/// allocations).
///
/// Includes the exact rotating-frame centripetal/Coriolis term `omega × v_point`:
/// - When `proper_acceleration == true` (IMU accelerometer mode, matching MuJoCo
///   `mj_objectAcceleration`), returns `a_point - gravity_world` (rotated into local axes
///   if `local_frame == true`), so a stationary body on Earth reads `[0, 0, +g]`.
/// - When `proper_acceleration == false` (pure kinematic acceleration mode), adds back
///   `gravity_world` so the linear component equals exact `d²p/dt² = J_lin * qacc + J_lin_dot * qvel`.
///
/// # Errors
/// Refuses calls before [`com_vel_into`] and [`com_acc_into`]/[`com_rne_into`]/[`com_rne_post_constraint_into`],
/// invalid `link_index`, or non-finite inputs.
pub fn com_object_acceleration_into(
    ws: &ComFrameWorkspace,
    link_index: usize,
    point_in_link: Vec3,
    rot_in_link: Option<Mat3>,
    local_frame: bool,
    proper_acceleration: bool,
) -> Result<SpatialVec6, ComFrameError> {
    if !ws.pos_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_pos_into",
        });
    }
    if !ws.vel_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_vel_into",
        });
    }
    if !ws.acc_valid {
        return Err(ComFrameError::PrerequisiteNotComputed {
            required: "com_acc_into",
        });
    }
    if link_index >= ws.nlink {
        return Err(ComFrameError::IndexOutOfRange {
            field: "object_acceleration.link_index",
            index: link_index,
            limit: ws.nlink,
        });
    }
    check_vec3_finite("object_acceleration.point_in_link", point_in_link)?;
    if let Some(r) = rot_in_link {
        check_len_finite("object_acceleration.rot_in_link", &r.m, 9)?;
    }

    let root = ws.link_root[link_index];
    let rw = ws.world_rot[link_index];
    let rel_pt = ws.rel_pos[link_index] + rw.apply(point_in_link);
    let lever = sub_vec3(rel_pt, ws.rel_subtree_com[root]);

    let cv = ws.cvel[link_index];
    let w_world = Vec3::new(cv[0], cv[1], cv[2]);
    let v_world = Vec3::new(cv[3], cv[4], cv[5]) + w_world.cross(lever);

    let ca = ws.cacc[link_index];
    let alpha_world = Vec3::new(ca[0], ca[1], ca[2]);
    let a_spatial = Vec3::new(ca[3], ca[4], ca[5]) + alpha_world.cross(lever);
    // Classical acceleration = spatial acceleration + omega × v_point.
    let mut a_world = a_spatial + w_world.cross(v_world);
    if !proper_acceleration {
        a_world = a_world + ws.cacc_gravity_world;
    }

    let (alpha_out, a_out) = if local_frame {
        let r_obj_t = match rot_in_link {
            Some(r_loc) => rw.compose(r_loc).transpose(),
            None => rw.transpose(),
        };
        (r_obj_t.apply(alpha_world), r_obj_t.apply(a_world))
    } else {
        (alpha_world, a_world)
    };
    Ok([
        alpha_out.x,
        alpha_out.y,
        alpha_out.z,
        a_out.x,
        a_out.y,
        a_out.z,
    ])
}

// ---------------------------------------------------------------------------
// Simple-DOF run-skipping backward L^T D L factorization & solve
// ---------------------------------------------------------------------------

/// Backward tree-sparse `M = Lᵀ D L` factor sharing the immutable
/// [`TreeSparsityPattern`] with `TreeSparseMatrix`, adding `O(1)` run-skipping
/// for simple leaf bodies (`dof_simplenum[i] > 0`).
pub struct SimpleAwareLdltFactor {
    pattern: Arc<TreeSparsityPattern>,
    values: Vec<f64>,
    diag_inv: Vec<f64>,
    sqrt_diag_inv: Vec<f64>,
    factored: bool,
}

impl SimpleAwareLdltFactor {
    /// Allocate numeric storage over `pattern`.
    #[must_use]
    pub fn new(pattern: &Arc<TreeSparsityPattern>) -> Self {
        Self {
            pattern: Arc::clone(pattern),
            values: vec![0.0; pattern.col_ind().len()],
            diag_inv: vec![0.0; pattern.dof_count()],
            sqrt_diag_inv: vec![0.0; pattern.dof_count()],
            factored: false,
        }
    }

    /// Borrow the underlying immutable sparsity pattern.
    #[must_use]
    pub fn pattern(&self) -> &Arc<TreeSparsityPattern> {
        &self.pattern
    }

    /// Borrow diagonal reciprocals `D⁻¹` after successful factorization.
    ///
    /// # Errors
    /// Returns [`ComFrameError::PrerequisiteNotComputed`] if unfactored.
    pub fn diag_inv(&self) -> Result<&[f64], ComFrameError> {
        if self.factored {
            Ok(&self.diag_inv)
        } else {
            Err(ComFrameError::PrerequisiteNotComputed {
                required: "SimpleAwareLdltFactor::factor_into",
            })
        }
    }

    /// Safe pointer-and-capacity snapshot proving zero warm heap allocations.
    #[must_use]
    pub fn allocation_snapshot(&self) -> ComFrameSnapshot {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut bytes: usize = 0;
        mix_vec(&mut h, &mut bytes, &self.values);
        mix_vec(&mut h, &mut bytes, &self.diag_inv);
        mix_vec(&mut h, &mut bytes, &self.sqrt_diag_inv);
        ComFrameSnapshot {
            total_capacity_bytes: bytes,
            fingerprint: h,
        }
    }

    /// Factor `mass` in-place via reverse elimination `M = Lᵀ D L`, skipping
    /// every simple leaf DoF (`classification.dof_simplenum[k] > 0`) in `O(1)`
    /// without touching its off-diagonal slots. Zero warm heap allocations.
    ///
    /// # Errors
    /// Refuses mismatched dimensions or non-finite / sub-floor pivots.
    pub fn factor_into(
        &mut self,
        mass: &TreeSparseMatrix,
        classification: &SimpleBodyClassification,
    ) -> Result<ComOpCounts, ComFrameError> {
        self.factored = false;
        let nv = self.pattern.dof_count();
        if mass.values().len() != self.values.len() || classification.dof_simplenum.len() != nv {
            return Err(ComFrameError::Articulated(
                ArticulatedError::WorkspaceModelMismatch,
            ));
        }

        let row_adr = self.pattern.row_adr();
        let row_nnz = self.pattern.row_nnz();
        let col_ind = self.pattern.col_ind();
        let simplenum = &classification.dof_simplenum;
        let src_vals = mass.values();
        let mut ops = ComOpCounts::default();

        // Copy only non-simple rows (simple rows read their single diagonal scalar directly!).
        let mut i = 0;
        while i < nv {
            let run = simplenum[i];
            if run > 0 {
                let end_run = i + run;
                for d in i..end_run {
                    let diag = row_adr[d] + row_nnz[d] - 1;
                    let pivot = src_vals[diag];
                    if !pivot.is_finite() || pivot < MIN_LDLT_PIVOT {
                        return Err(ComFrameError::SingularPivot { dof: d, pivot });
                    }
                    let inv = 1.0 / pivot;
                    self.diag_inv[d] = inv;
                    self.sqrt_diag_inv[d] = det::sqrt(inv);
                }
                ops.ldlt_simple_skips += run;
                i = end_run;
            } else {
                let start = row_adr[i];
                let end = start + row_nnz[i];
                self.values[start..end].copy_from_slice(&src_vals[start..end]);
                i += 1;
            }
        }

        // Reverse elimination over non-simple rows only.
        for k in (0..nv).rev() {
            if simplenum[k] > 0 {
                continue;
            }
            let start = row_adr[k];
            let diag = start + row_nnz[k] - 1;
            let pivot = self.values[diag];
            if !pivot.is_finite() || pivot < MIN_LDLT_PIVOT {
                return Err(ComFrameError::SingularPivot { dof: k, pivot });
            }
            let inv = 1.0 / pivot;
            self.diag_inv[k] = inv;
            self.sqrt_diag_inv[k] = det::sqrt(inv);

            // Reverse order over `addr_i` keeps `values[start + offset]` raw for all `offset < addr_i - start`.
            for addr_i in (start..diag).rev() {
                let a_ki = self.values[addr_i];
                if a_ki == 0.0 {
                    continue;
                }
                let l_ki = a_ki * inv;
                let row_i = col_ind[addr_i];
                let dst_start = row_adr[row_i];
                let off_len = addr_i - start;
                for offset in 0..off_len {
                    self.values[dst_start + offset] -= l_ki * self.values[start + offset];
                }
                self.values[dst_start + off_len] -= l_ki * a_ki;
                self.values[addr_i] = l_ki;
                ops.ldlt_offdiag_updates += off_len + 1;
            }
        }

        ops.estimated_flops = (nv as u64) + (ops.ldlt_offdiag_updates as u64) * 2;
        ops.estimated_bytes = ((nv * 2 + ops.ldlt_offdiag_updates * 3) * size_of::<f64>()) as u64;
        self.factored = true;
        Ok(ops)
    }

    /// Solve `M x = rhs` into `output`, skipping consecutive `dof_simplenum`
    /// runs during both triangular sweeps. Zero warm heap allocations.
    ///
    /// # Errors
    /// Refuses unfactored calls, mismatched lengths, or non-finite inputs/outputs.
    pub fn solve_into(
        &self,
        rhs: &[f64],
        classification: &SimpleBodyClassification,
        output: &mut [f64],
    ) -> Result<(), ComFrameError> {
        let nv = self.pattern.dof_count();
        check_len_finite("ldlt.rhs", rhs, nv)?;
        if output.len() != nv {
            return Err(ComFrameError::LengthMismatch {
                field: "ldlt.output",
                expected: nv,
                actual: output.len(),
            });
        }
        output.copy_from_slice(rhs);
        self.solve_in_place(output, classification)
    }

    /// Overwrite `x` with `M⁻¹ x`, skipping consecutive `dof_simplenum` runs.
    /// Zero warm heap allocations.
    ///
    /// # Errors
    /// Refuses unfactored calls, mismatched lengths, or non-finite values.
    pub fn solve_in_place(
        &self,
        x: &mut [f64],
        classification: &SimpleBodyClassification,
    ) -> Result<(), ComFrameError> {
        if !self.factored {
            return Err(ComFrameError::PrerequisiteNotComputed {
                required: "SimpleAwareLdltFactor::factor_into",
            });
        }
        let nv = self.pattern.dof_count();
        check_len_finite("ldlt.x", x, nv)?;
        if classification.dof_simplenum.len() != nv {
            return Err(ComFrameError::Articulated(
                ArticulatedError::WorkspaceModelMismatch,
            ));
        }

        let row_adr = self.pattern.row_adr();
        let row_nnz = self.pattern.row_nnz();
        let col_ind = self.pattern.col_ind();
        let simplenum = &classification.dof_simplenum;

        // Backward sweep: L^T y = b (simple DoFs have no strict-lower entries).
        for i in (0..nv).rev() {
            if simplenum[i] > 0 {
                continue;
            }
            let start = row_adr[i];
            let diag = start + row_nnz[i] - 1;
            let xi = x[i];
            for addr in start..diag {
                x[col_ind[addr]] -= self.values[addr] * xi;
            }
        }

        // Diagonal scaling: D z = y.
        for i in 0..nv {
            x[i] *= self.diag_inv[i];
        }

        // Forward sweep: L u = z (jump whole consecutive simple-DOF runs in one branch).
        let mut i = 0;
        while i < nv {
            let run = simplenum[i];
            if run > 0 {
                i += run;
                continue;
            }
            let start = row_adr[i];
            let diag = start + row_nnz[i] - 1;
            let mut xi = x[i];
            for addr in start..diag {
                xi -= self.values[addr] * x[col_ind[addr]];
            }
            x[i] = xi;
            i += 1;
        }

        check_len_finite("ldlt.solution", x, nv)
    }

    /// Solve the half-factor system `x = D^{-1/2} L^{-T} rhs` into `output`
    /// (MuJoCo `mj_solveM2`), so that `outputᵀ output = rhsᵀ M⁻¹ rhs`.
    ///
    /// Used for exact Delassus diagonals `diag(J M⁻¹ Jᵀ)_k = ||solve_half(J_k)||₂²`
    /// (`diagexact`) and operational-space effective mass (`mjv_perturb` `localmass`).
    /// Zero warm heap allocations.
    ///
    /// # Errors
    /// Refuses unfactored calls, mismatched lengths, or non-finite inputs/outputs.
    pub fn solve_half_into(
        &self,
        rhs: &[f64],
        classification: &SimpleBodyClassification,
        output: &mut [f64],
    ) -> Result<(), ComFrameError> {
        let nv = self.pattern.dof_count();
        check_len_finite("ldlt.half_rhs", rhs, nv)?;
        if output.len() != nv {
            return Err(ComFrameError::LengthMismatch {
                field: "ldlt.half_output",
                expected: nv,
                actual: output.len(),
            });
        }
        output.copy_from_slice(rhs);
        self.solve_half_in_place(output, classification)
    }

    /// Overwrite `x` with `D^{-1/2} L^{-T} x` (MuJoCo `mj_solveM2`), skipping
    /// simple leaf DoFs. Zero warm heap allocations.
    ///
    /// # Errors
    /// Refuses unfactored calls, mismatched lengths, or non-finite values.
    pub fn solve_half_in_place(
        &self,
        x: &mut [f64],
        classification: &SimpleBodyClassification,
    ) -> Result<(), ComFrameError> {
        if !self.factored {
            return Err(ComFrameError::PrerequisiteNotComputed {
                required: "SimpleAwareLdltFactor::factor_into",
            });
        }
        let nv = self.pattern.dof_count();
        check_len_finite("ldlt.half_x", x, nv)?;
        if classification.dof_simplenum.len() != nv {
            return Err(ComFrameError::Articulated(
                ArticulatedError::WorkspaceModelMismatch,
            ));
        }

        let row_adr = self.pattern.row_adr();
        let row_nnz = self.pattern.row_nnz();
        let col_ind = self.pattern.col_ind();
        let simplenum = &classification.dof_simplenum;

        // Backward sweep: L^T y = b (simple DoFs have no strict-lower entries).
        for i in (0..nv).rev() {
            if simplenum[i] > 0 {
                continue;
            }
            let xi = x[i];
            if xi == 0.0 {
                continue;
            }
            let start = row_adr[i];
            let diag = start + row_nnz[i] - 1;
            for addr in start..diag {
                x[col_ind[addr]] -= self.values[addr] * xi;
            }
        }

        // Diagonal half-scaling: x <- D^{-1/2} y.
        for i in 0..nv {
            x[i] *= self.sqrt_diag_inv[i];
        }

        check_len_finite("ldlt.half_solution", x, nv)
    }
}

/// Complete allocation-free forward dynamics pipeline using the shared
/// `subtree_com[root]` frame and `body_simple` / `dof_simplenum` fast path:
/// `com_pos -> com_vel -> com_crba -> com_rne(bias) -> SimpleAwareLdltFactor::factor -> solve`.
///
/// # Errors
/// Propagates validation, factorization, or solve errors from the component stages.
#[allow(clippy::too_many_arguments)]
pub fn com_forward_dynamics_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    qfrc_applied: &[f64],
    gravity_world: Vec3,
    external_body_wrench: Option<&[Wrench]>,
    ws: &mut ComFrameWorkspace,
    mass: &mut TreeSparseMatrix,
    factor: &mut SimpleAwareLdltFactor,
    qacc_out: &mut [f64],
) -> Result<ComOpCounts, ComFrameError> {
    ws.check_model(model)?;
    check_len_finite("com_fd.qfrc_applied", qfrc_applied, ws.nv)?;
    if qacc_out.len() != ws.nv {
        return Err(ComFrameError::LengthMismatch {
            field: "com_fd.qacc_out",
            expected: ws.nv,
            actual: qacc_out.len(),
        });
    }

    com_pos_into(model, base, qpos, ws)?;
    com_vel_into(model, base, qvel, ws)?;

    let mut total_ops = com_crba_into(model, factor.pattern(), ws, mass)?;

    // Compute bias forces directly into `qacc_out` temporarily to avoid aliasing `ws.dyn_rhs`.
    let rne_ops = com_rne_into(
        model,
        base,
        qvel,
        None,
        gravity_world,
        external_body_wrench,
        ws,
        qacc_out,
    )?;
    total_ops.accumulate(rne_ops);

    for d in 0..ws.nv {
        ws.dyn_rhs[d] = qfrc_applied[d] - qacc_out[d];
    }

    let fac_ops = factor.factor_into(mass, &ws.classification)?;
    total_ops.accumulate(fac_ops);
    factor.solve_into(&ws.dyn_rhs, &ws.classification, qacc_out)?;

    ws.last_ops = total_ops;
    Ok(total_ops)
}

/// Compile the standard prescribed-base [`TreeSparsityPattern`] for `model` with
/// sufficient capacity for [`com_crba_into`] and [`SimpleAwareLdltFactor`].
///
/// # Errors
/// Propagates [`ArticulatedError::SparseEntryBudget`] if `nv * nv` overflows the cap.
pub fn default_tree_sparsity(
    model: &ArticulatedModel,
) -> Result<Arc<TreeSparsityPattern>, ComFrameError> {
    let nv = model.dof_count();
    let max_entries = nv.saturating_mul(nv).max(1);
    Ok(model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?)
}

/// Precomputed reference inverse spatial inertia (`body_invweight0`, `dof_invweight0`)
/// evaluated at a reference configuration `qpos0` (MuJoCo `engine_setconst.c:1341-1482`, J7).
///
/// - `body_invweight0[link] = [mean_trans_inv_mass, mean_rot_inv_inertia]`, where
///   `mean_trans_inv_mass = trace(J_lin M^{-1} J_lin^T) / 3` `[1/kg]` and
///   `mean_rot_inv_inertia = trace(J_ang M^{-1} J_ang^T) / 3` `[1/(kg*m^2)]`
///   at the link's center of mass (`xipos[link]`).
/// - `dof_invweight0[dof] = (M^{-1})_{dof, dof}` for each generalized DoF.
#[derive(Debug, Clone, PartialEq)]
pub struct InvWeight0 {
    /// Per-link `[translational, rotational]` mean inverse inertia at `qpos0`.
    pub body_invweight0: Vec<[f64; 2]>,
    /// Per-DoF diagonal inverse mass `(M^{-1})_{ii}` at `qpos0`.
    pub dof_invweight0: Vec<f64>,
}

impl InvWeight0 {
    /// Combined `[translational, rotational]` approximate Delassus diagonal
    /// `diagApprox` for a contact or constraint pairing two optional dynamic links
    /// (`None` denotes the static world body with zero inverse inertia).
    #[must_use]
    pub fn contact_diag_approx(&self, link_a: Option<usize>, link_b: Option<usize>) -> [f64; 2] {
        let a = link_a
            .and_then(|idx| self.body_invweight0.get(idx).copied())
            .unwrap_or([0.0, 0.0]);
        let b = link_b
            .and_then(|idx| self.body_invweight0.get(idx).copied())
            .unwrap_or([0.0, 0.0]);
        [a[0] + b[0], a[1] + b[1]]
    }

    /// Reference effective translational mass `1 / body_invweight0[link][0]` `[kg]`,
    /// or `None` if `link` is out of bounds or kinetically immovable.
    #[must_use]
    pub fn body_effective_mass(&self, link: usize) -> Option<f64> {
        let inv = self.body_invweight0.get(link)?[0];
        if inv > MIN_LDLT_PIVOT {
            Some(1.0 / inv)
        } else {
            None
        }
    }

    /// Reference effective rotational inertia `1 / body_invweight0[link][1]` `[kg*m^2]`,
    /// or `None` if `link` is out of bounds or rotationally immovable.
    #[must_use]
    pub fn body_effective_rotational_inertia(&self, link: usize) -> Option<f64> {
        let inv = self.body_invweight0.get(link)?[1];
        if inv > MIN_LDLT_PIVOT {
            Some(1.0 / inv)
        } else {
            None
        }
    }
}

/// Precompute [`InvWeight0`] (`body_invweight0` and `dof_invweight0`) for `model`
/// at reference pose `qpos0` via `SimpleAwareLdltFactor::solve_half_into`.
///
/// # Errors
/// Refuses invalid poses, singular inertia matrices, or mismatched dimensions.
pub fn compute_invweight0(
    model: &ArticulatedModel,
    base: BaseState,
    qpos0: &[f64],
) -> Result<InvWeight0, ComFrameError> {
    let nlink = model.link_count();
    let nv = model.dof_count();
    let mut body_invweight0 = vec![[0.0; 2]; nlink];
    let mut dof_invweight0 = vec![0.0; nv];
    if nv == 0 {
        return Ok(InvWeight0 {
            body_invweight0,
            dof_invweight0,
        });
    }

    let pattern = default_tree_sparsity(model)?;
    let mut ws = ComFrameWorkspace::new(model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut factor = SimpleAwareLdltFactor::new(&pattern);

    com_pos_into(model, base, qpos0, &mut ws)?;
    com_crba_into(model, &pattern, &mut ws, &mut mass)?;
    factor.factor_into(&mass, &ws.classification)?;

    let mut rhs = vec![0.0; nv];
    let mut half = vec![0.0; nv];

    // 1. Per-DoF diagonal inverse mass: (M^{-1})_{i,i} = ||D^{-1/2} L^{-T} e_i||_2^2.
    for i in 0..nv {
        rhs.fill(0.0);
        rhs[i] = 1.0;
        factor.solve_half_into(&rhs, &ws.classification, &mut half)?;
        let mut sq = 0.0;
        for &v in &half {
            sq += v * v;
        }
        dof_invweight0[i] = sq;
    }

    // 2. Per-link mean translational & rotational inverse inertia at each link's CoM.
    let mut jac_ang = vec![[0.0; 3]; nv];
    let mut jac_lin = vec![[0.0; 3]; nv];
    for link in 0..nlink {
        let com_world = ws.xipos()[link];
        com_point_jacobian_world_into(&ws, link, com_world, &mut jac_ang, &mut jac_lin)?;

        let mut trans_trace = 0.0;
        let mut rot_trace = 0.0;
        for axis in 0..3 {
            for d in 0..nv {
                rhs[d] = jac_lin[d][axis];
            }
            factor.solve_half_into(&rhs, &ws.classification, &mut half)?;
            for &v in &half {
                trans_trace += v * v;
            }

            for d in 0..nv {
                rhs[d] = jac_ang[d][axis];
            }
            factor.solve_half_into(&rhs, &ws.classification, &mut half)?;
            for &v in &half {
                rot_trace += v * v;
            }
        }
        body_invweight0[link] = [trans_trace / 3.0, rot_trace / 3.0];
    }

    Ok(InvWeight0 {
        body_invweight0,
        dof_invweight0,
    })
}

/// Compute exact Delassus diagonals `diag(J M^{-1} J^T)_r = ||D^{-1/2} L^{-T} J_r^T||_2^2`
/// (`diagexact`, MuJoCo 3.9+ `71d1014e`) for `nrows` row-major constraint Jacobian rows
/// `jac_rows[r * nv .. (r + 1) * nv]` into `diag_out`.
///
/// Warm calls perform zero heap allocations using caller-supplied `half_scratch` (`len == nv`).
///
/// # Errors
/// Refuses unfactored factors, mismatched slice lengths, or non-finite values.
pub fn exact_delassus_diag_into(
    factor: &SimpleAwareLdltFactor,
    classification: &SimpleBodyClassification,
    jac_rows: &[f64],
    nrows: usize,
    half_scratch: &mut [f64],
    diag_out: &mut [f64],
) -> Result<(), ComFrameError> {
    let nv = factor.pattern().dof_count();
    let expected_jac = nrows.checked_mul(nv).ok_or(ComFrameError::LengthMismatch {
        field: "diagexact.jac_rows",
        expected: usize::MAX,
        actual: jac_rows.len(),
    })?;
    if jac_rows.len() != expected_jac {
        return Err(ComFrameError::LengthMismatch {
            field: "diagexact.jac_rows",
            expected: expected_jac,
            actual: jac_rows.len(),
        });
    }
    if half_scratch.len() != nv {
        return Err(ComFrameError::LengthMismatch {
            field: "diagexact.half_scratch",
            expected: nv,
            actual: half_scratch.len(),
        });
    }
    if diag_out.len() != nrows {
        return Err(ComFrameError::LengthMismatch {
            field: "diagexact.diag_out",
            expected: nrows,
            actual: diag_out.len(),
        });
    }

    for r in 0..nrows {
        let row = &jac_rows[(r * nv)..((r + 1) * nv)];
        factor.solve_half_into(row, classification, half_scratch)?;
        let mut sq = 0.0;
        for &v in half_scratch.iter() {
            sq += v * v;
        }
        diag_out[r] = sq;
    }
    Ok(())
}

/// Normalize every `Ball` and `Free` joint quaternion in `qpos` to unit length
/// in place (MuJoCo `mj_normalizeQuat`, I9). Zero heap allocations.
///
/// # Errors
/// Refuses mismatched `qpos` length or any zero/non-finite quaternion.
pub fn normalize_qpos_quats_into(
    model: &ArticulatedModel,
    qpos: &mut [f64],
) -> Result<(), ArticulatedError> {
    let expected = model.qpos_count();
    if qpos.len() != expected {
        return Err(ArticulatedError::LengthMismatch {
            field: "normalize_qpos.qpos",
            expected,
            got: qpos.len(),
        });
    }
    for (link_idx, link) in model.links().iter().enumerate() {
        let quat_offset = match link.joint().kind() {
            JointKind::Ball => model.qpos_adr(link_idx),
            JointKind::Free => model.qpos_adr(link_idx).map(|a| a + 3),
            JointKind::Fixed | JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                None
            }
        };
        if let Some(adr) = quat_offset {
            let (w, x, y, z) = (qpos[adr], qpos[adr + 1], qpos[adr + 2], qpos[adr + 3]);
            let norm_sq = w * w + x * x + y * y + z * z;
            if !(norm_sq.is_finite() && norm_sq > MIN_LDLT_PIVOT) {
                return Err(ArticulatedError::InvalidQuaternion {
                    link: link_idx,
                    norm_squared: norm_sq,
                });
            }
            let inv = 1.0 / norm_sq.sqrt();
            qpos[adr] = w * inv;
            qpos[adr + 1] = x * inv;
            qpos[adr + 2] = y * inv;
            qpos[adr + 3] = z * inv;
        }
    }
    Ok(())
}

/// Split Symbolic / Numeric supernodal sparse constraint Delassus matrix
/// `efc_AR = Y Yᵀ + diag(R) = J M⁻¹ Jᵀ + diag(R)` (`nrows × nrows`), backed by
/// [`fs_sparse::supernodal_ata::SupernodalAtaPattern`] (MuJoCo J4).
///
/// # Two-Phase Lifecycle (Safe Under `forward_skip` & Finite Differences)
/// 1. **Position stage ([`Self::analyze`]):** derives the exact tree-ancestor
///    structural sparsity of `Y = J M^{-1/2}` directly from [`TreeSparsityPattern`]
///    (optionally uniting rows inside each multi-row contact/equality block via
///    `group_sizes` so 3/4/6-row contacts and welds fuse into supernodes even when
///    an entry passes through numerical zero), analyzes `Y Yᵀ` once with forced
///    diagonal slots, and sizes the reusable [`SupernodalAtaWorkspace`].
/// 2. **Actuation / Solver stage ([`Self::numeric_into`] or
///    [`Self::numeric_with_tree_factor_into`]):** solves `Lᵀ D^{1/2} y_r = J_rᵀ`
///    and evaluates bitwise-symmetric `efc_AR = Y Yᵀ + diag(R)` with **zero heap
///    allocations**.
#[derive(Clone, Debug)]
pub struct SparseConstraintAr {
    nrows: usize,
    nv: usize,
    y_row_ptr: Vec<usize>,
    y_col_idx: Vec<usize>,
    y_vals: Vec<f64>,
    ata_pattern: SupernodalAtaPattern,
    ata_ws: SupernodalAtaWorkspace,
    ar_vals: Vec<f64>,
    half_scratch: Vec<f64>,
}

impl SparseConstraintAr {
    /// Analyze the structural sparsity of `Y = J M^{-1/2}` and `efc_AR = Y Yᵀ + diag(R)`
    /// for `nrows` row-major constraint Jacobian rows `jac_rows[r * nv .. (r + 1) * nv]`.
    ///
    /// When `group_sizes` is `Some(groups)` (e.g. `&[3, 3, 6]` for two 3-row contacts
    /// followed by a 6-row weld), every row within a group shares the union of that
    /// group's tree-ancestor DoF support so [`SupernodalAtaPattern`] fuses the entire
    /// constraint block into one cache-local supernode (up to `MAX_SUPER = 8`).
    ///
    /// # Errors
    /// Refuses mismatched slice lengths, non-finite Jacobian entries, or invalid `group_sizes`.
    pub fn analyze(
        factor_pattern: &TreeSparsityPattern,
        jac_rows: &[f64],
        nrows: usize,
        group_sizes: Option<&[usize]>,
    ) -> Result<Self, ComFrameError> {
        let nv = factor_pattern.dof_count();
        let expected_jac = nrows.checked_mul(nv).ok_or(ComFrameError::LengthMismatch {
            field: "sparse_ar.jac_rows",
            expected: usize::MAX,
            actual: jac_rows.len(),
        })?;
        check_len_finite("sparse_ar.jac_rows", jac_rows, expected_jac)?;

        let mut groups: Vec<(usize, usize)> = Vec::new();
        if let Some(sizes) = group_sizes {
            let mut cursor = 0usize;
            for &sz in sizes {
                if sz == 0 {
                    continue;
                }
                let next = cursor.checked_add(sz).ok_or(ComFrameError::LengthMismatch {
                    field: "sparse_ar.group_sizes",
                    expected: nrows,
                    actual: usize::MAX,
                })?;
                groups.push((cursor, next));
                cursor = next;
            }
            if cursor != nrows {
                return Err(ComFrameError::LengthMismatch {
                    field: "sparse_ar.group_sizes",
                    expected: nrows,
                    actual: cursor,
                });
            }
        } else {
            groups.reserve(nrows);
            for r in 0..nrows {
                groups.push((r, r + 1));
            }
        }

        let row_adr = factor_pattern.row_adr();
        let row_nnz = factor_pattern.row_nnz();
        let col_ind = factor_pattern.col_ind();

        // Mark ancestor closure per group with O(1)-reset stamp array (zero HashSets).
        let mut mark = vec![0usize; nv];
        let mut stamp = 0usize;
        let mut group_cols: Vec<usize> = Vec::with_capacity(nv.min(64));

        let mut y_row_ptr = Vec::with_capacity(nrows + 1);
        let mut y_col_idx = Vec::new();
        y_row_ptr.push(0);

        for &(g_start, g_end) in &groups {
            stamp += 1;
            group_cols.clear();
            for r in g_start..g_end {
                let row = &jac_rows[r * nv..(r + 1) * nv];
                for (d, &val) in row.iter().enumerate() {
                    if val != 0.0 {
                        let a_start = row_adr[d];
                        let a_end = a_start + row_nnz[d];
                        for &anc in &col_ind[a_start..a_end] {
                            if mark[anc] != stamp {
                                mark[anc] = stamp;
                                group_cols.push(anc);
                            }
                        }
                    }
                }
            }
            group_cols.sort_unstable();
            for _r in g_start..g_end {
                y_col_idx.extend_from_slice(&group_cols);
                y_row_ptr.push(y_col_idx.len());
            }
        }

        let y_nnz = y_col_idx.len();
        let y_vals = vec![0.0; y_nnz];
        let y_csr = Csr::from_parts(nrows, nv, y_row_ptr.clone(), y_col_idx.clone(), y_vals.clone());
        let ata_pattern = SupernodalAtaPattern::analyze_aat(&y_csr, true);
        let ata_ws = SupernodalAtaWorkspace::for_pattern(&ata_pattern);
        let ar_vals = vec![0.0; ata_pattern.out_col_idx().len()];
        let half_scratch = vec![0.0; nv];

        Ok(Self {
            nrows,
            nv,
            y_row_ptr,
            y_col_idx,
            y_vals,
            ata_pattern,
            ata_ws,
            ar_vals,
            half_scratch,
        })
    }

    /// Analyze and immediately assemble `efc_AR = Y Yᵀ + diag(R)` using a factored
    /// [`SimpleAwareLdltFactor`].
    pub fn analyze_and_numeric(
        factor: &SimpleAwareLdltFactor,
        classification: &SimpleBodyClassification,
        jac_rows: &[f64],
        nrows: usize,
        group_sizes: Option<&[usize]>,
        diag_r: Option<&[f64]>,
    ) -> Result<Self, ComFrameError> {
        let mut ar = Self::analyze(factor.pattern(), jac_rows, nrows, group_sizes)?;
        ar.numeric_into(factor, classification, jac_rows, diag_r)?;
        Ok(ar)
    }

    /// Refill `Y = J M^{-1/2}` and assemble bitwise-symmetric `efc_AR = Y Yᵀ + diag(R)`
    /// using [`SimpleAwareLdltFactor::solve_half_into`] with **zero heap allocations**.
    ///
    /// # Errors
    /// Refuses mismatched dimensions, unfactored factors, or non-finite inputs.
    pub fn numeric_into(
        &mut self,
        factor: &SimpleAwareLdltFactor,
        classification: &SimpleBodyClassification,
        jac_rows: &[f64],
        diag_r: Option<&[f64]>,
    ) -> Result<(), ComFrameError> {
        if factor.pattern().dof_count() != self.nv {
            return Err(ComFrameError::LengthMismatch {
                field: "sparse_ar.factor_nv",
                expected: self.nv,
                actual: factor.pattern().dof_count(),
            });
        }
        let expected_jac = self.nrows.saturating_mul(self.nv);
        check_len_finite("sparse_ar.jac_rows", jac_rows, expected_jac)?;
        for r in 0..self.nrows {
            let row = &jac_rows[r * self.nv..(r + 1) * self.nv];
            factor.solve_half_into(row, classification, &mut self.half_scratch)?;
            let start = self.y_row_ptr[r];
            let end = self.y_row_ptr[r + 1];
            for p in start..end {
                let col = self.y_col_idx[p];
                self.y_vals[p] = self.half_scratch[col];
            }
        }
        self.ata_pattern
            .numeric_into(&self.y_vals, None, diag_r, &mut self.ata_ws, &mut self.ar_vals)?;
        Ok(())
    }

    /// Refill `Y = J M^{-1/2}` and assemble bitwise-symmetric `efc_AR = Y Yᵀ + diag(R)`
    /// using [`TreeSparseFactor::solve_half_into`] with **zero heap allocations**.
    ///
    /// # Errors
    /// Refuses mismatched dimensions, unfactored factors, or non-finite inputs.
    pub fn numeric_with_tree_factor_into(
        &mut self,
        factor: &TreeSparseFactor,
        jac_rows: &[f64],
        diag_r: Option<&[f64]>,
    ) -> Result<(), ComFrameError> {
        if factor.pattern().dof_count() != self.nv {
            return Err(ComFrameError::LengthMismatch {
                field: "sparse_ar.factor_nv",
                expected: self.nv,
                actual: factor.pattern().dof_count(),
            });
        }
        let expected_jac = self.nrows.saturating_mul(self.nv);
        check_len_finite("sparse_ar.jac_rows", jac_rows, expected_jac)?;
        for r in 0..self.nrows {
            let row = &jac_rows[r * self.nv..(r + 1) * self.nv];
            factor
                .solve_half_into(row, &mut self.half_scratch)
                .map_err(ComFrameError::Articulated)?;
            let start = self.y_row_ptr[r];
            let end = self.y_row_ptr[r + 1];
            for p in start..end {
                let col = self.y_col_idx[p];
                self.y_vals[p] = self.half_scratch[col];
            }
        }
        self.ata_pattern
            .numeric_into(&self.y_vals, None, diag_r, &mut self.ata_ws, &mut self.ar_vals)?;
        Ok(())
    }

    /// Number of constraint rows (`nrows`).
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of articulated velocity DoFs (`nv`).
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.nv
    }

    /// Number of stored structural nonzeros in sparse `Y = J M^{-1/2}`.
    #[must_use]
    pub fn y_nnz(&self) -> usize {
        self.y_col_idx.len()
    }

    /// Number of stored structural nonzeros in sparse `efc_AR`.
    #[must_use]
    pub fn ar_nnz(&self) -> usize {
        self.ar_vals.len()
    }

    /// Canonical CSR row pointer of `efc_AR` (`nrows + 1`).
    #[must_use]
    pub fn row_ptr(&self) -> &[usize] {
        self.ata_pattern.out_row_ptr()
    }

    /// Canonical strictly-ascending CSR column indices of `efc_AR` (`ar_nnz`).
    #[must_use]
    pub fn col_idx(&self) -> &[usize] {
        self.ata_pattern.out_col_idx()
    }

    /// Bitwise-symmetric CSR numeric values of `efc_AR` (`ar_nnz`).
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.ar_vals
    }

    /// Detected supernode partition covering `0..nrows`.
    #[must_use]
    pub fn supernodes(&self) -> &[SupernodeSpan] {
        self.ata_pattern.supernodes()
    }

    /// Read diagonal entry `efc_AR[row, row]` in `O(1)`.
    pub fn diag_value(&self, row: usize) -> Result<f64, ComFrameError> {
        if row >= self.nrows {
            return Err(ComFrameError::IndexOutOfRange {
                field: "sparse_ar.row",
                index: row,
                limit: self.nrows,
            });
        }
        let slot = self.ata_pattern.diag_slot(row).ok_or(ComFrameError::IndexOutOfRange {
            field: "sparse_ar.diag_slot",
            index: row,
            limit: self.ar_vals.len(),
        })?;
        Ok(self.ar_vals[slot])
    }

    /// Copy the diagonal `diag(efc_AR)` into `out` (`len == nrows`) with zero allocations.
    pub fn diag_into(&self, out: &mut [f64]) -> Result<(), ComFrameError> {
        if out.len() != self.nrows {
            return Err(ComFrameError::LengthMismatch {
                field: "sparse_ar.diag_out",
                expected: self.nrows,
                actual: out.len(),
            });
        }
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = self.diag_value(r)?;
        }
        Ok(())
    }

    /// Zero-allocation sparse matrix-vector product `out = efc_AR * x`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<(), ComFrameError> {
        check_len_finite("sparse_ar.x", x, self.nrows)?;
        if out.len() != self.nrows {
            return Err(ComFrameError::LengthMismatch {
                field: "sparse_ar.out",
                expected: self.nrows,
                actual: out.len(),
            });
        }
        let row_ptr = self.ata_pattern.out_row_ptr();
        let col_idx = self.ata_pattern.out_col_idx();
        for r in 0..self.nrows {
            let mut sum = 0.0;
            for p in row_ptr[r]..row_ptr[r + 1] {
                sum += self.ar_vals[p] * x[col_idx[p]];
            }
            out[r] = sum;
        }
        Ok(())
    }

    /// Expand sparse `efc_AR` into a row-major `nrows × nrows` dense vector.
    #[must_use]
    pub fn to_dense(&self) -> Vec<f64> {
        let mut dense = vec![0.0; self.nrows * self.nrows];
        let row_ptr = self.ata_pattern.out_row_ptr();
        let col_idx = self.ata_pattern.out_col_idx();
        for r in 0..self.nrows {
            for p in row_ptr[r]..row_ptr[r + 1] {
                dense[r * self.nrows + col_idx[p]] = self.ar_vals[p];
            }
        }
        dense
    }

    /// Snapshot of inner supernodal workspace capacities for zero-allocation hygiene tests.
    #[must_use]
    pub fn workspace_capacities(&self) -> (usize, usize, usize, usize) {
        self.ata_ws.capacities()
    }
}

// ---------------------------------------------------------------------------
// Internal deterministic helpers
// ---------------------------------------------------------------------------

#[inline]
fn sub_vec3(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

#[inline]
fn is_zero_vec3(v: Vec3) -> bool {
    v.x == 0.0 && v.y == 0.0 && v.z == 0.0
}

#[inline]
fn mat3_col(m: Mat3, col: usize) -> Vec3 {
    Vec3::new(m.m[col], m.m[3 + col], m.m[6 + col])
}

fn parse_quat(link: usize, slice: &[f64]) -> Result<So3, ComFrameError> {
    let (w, x, y, z) = (slice[0], slice[1], slice[2], slice[3]);
    So3::try_from_quat(Quat { w, x, y, z }).map_err(|_| {
        ComFrameError::Articulated(ArticulatedError::InvalidQuaternion {
            link,
            norm_squared: w * w + x * x + y * y + z * z,
        })
    })
}

fn check_vec3_finite(field: &'static str, v: Vec3) -> Result<(), ComFrameError> {
    for (index, val) in [v.x, v.y, v.z].into_iter().enumerate() {
        if !val.is_finite() {
            return Err(ComFrameError::NonFinite { field, index });
        }
    }
    Ok(())
}

fn check_len_finite(
    field: &'static str,
    slice: &[f64],
    expected: usize,
) -> Result<(), ComFrameError> {
    if slice.len() != expected {
        return Err(ComFrameError::LengthMismatch {
            field,
            expected,
            actual: slice.len(),
        });
    }
    for (index, &val) in slice.iter().enumerate() {
        if !val.is_finite() {
            return Err(ComFrameError::NonFinite { field, index });
        }
    }
    Ok(())
}

fn mix_vec<T>(acc: &mut u64, total_bytes: &mut usize, vec: &Vec<T>) {
    let cap = vec.capacity();
    let ptr = vec.as_ptr() as usize;
    *total_bytes = total_bytes.saturating_add(cap.saturating_mul(size_of::<T>()));
    for word in [ptr as u64, cap as u64] {
        for byte in word.to_le_bytes() {
            *acc ^= u64::from(byte);
            *acc = acc.wrapping_mul(0x0100_0000_01b3);
        }
    }
}
