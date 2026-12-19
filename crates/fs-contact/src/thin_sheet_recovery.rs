//! Post-step leaf-center thin-sheet anti-tunneling sweep, multi-pass
//! concave-corner recovery, and moving-panel static-obstruction shape cast
//! (`frankensim-physika-uplift-root-0vyf4.5`, Layer L3).
//!
//! # Why Post-Step Leaf Recovery Exists
//! Even with pre-step speculative CCD (`crate::speculative`), dynamic rigid
//! bodies can still tunnel through zero-thickness static or moving triangle
//! sheets for two structural reasons:
//! 1. **Post-solve position stabilization (`SplitImpulse` / Baumgarte / PGS)**
//!    displaces centers of mass *after* the velocity solve without CCD—often
//!    pushing a stacked body across a thin chute, floor, or baffle.
//! 2. **Moving kinematic thin panels** can sweep completely across a sleeping
//!    dynamic body's center within a single substep without waking it or
//!    creating a discrete endpoint overlap.
//!
//! # Algorithm & Authority Boundary
//! - Operates strictly at **convex leaf level** ([`ThinSheetBodyLeaf`]) because
//!   a concave/compound body's center of mass can lie in empty space while
//!   every convex leaf's inscribed ball survives arbitrary rotation.
//! - Uses `fs-rep-mesh`'s [`DualWindingMeshBvh`] (separate front/back
//!   SAH+vEB+oriented-slab BVHs with `ray_triangle_exact_volume` watertight
//!   strict-positive `t > 0` segment crossings).
//! - Applies support-point face projection using each leaf's outer Minkowski
//!   margin (`s = support_local(R^T(-n)) · R^T(-n) + margin`), strips **only**
//!   closing normal velocity relative to the sheet/panel while preserving
//!   tangential sliding and angular spin, resolves concave dihedral troughs in
//!   up to `max_corner_passes` (default `6`, with exact 2-plane active-set
//!   projection and final-pass prefix clamping), and shape-casts moving-panel
//!   pushes against [`StaticObstacle`]s so a moving gate cannot crush a body
//!   through a static wall.
//! - **Zero warm-step heap allocations:** all scratch buffers and per-body
//!   outcomes live in caller-owned [`ThinSheetRecoveryWorkspace`].
//! - **Honest authority (`NumericalKind::Estimate`):** this is a post-step
//!   geometric containment guard, not a verified spacetime non-intersection
//!   theorem (`crate::certified_ccd`). All kinetic energy stripped and
//!   gravitational potential shifted are booked explicitly in
//!   [`ThinSheetRecoveryReceipt`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::PI;
use core::fmt;

use fs_blake3::{ContentHash, DomainHasher};
use fs_evidence::NumericalKind;
use fs_exec::Cx;
use fs_geom::{Aabb, Point3, Vec3 as GeomVec3};
use fs_math::det::{acos as det_acos, sin_cos as det_sin_cos, sqrt as det_sqrt};
use fs_query::gjk_epa::{CcdConfig, ConvexGeom, GjkEpaScratch, PosedConvex, ccd_query};
use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_rep_mesh::dual_winding::{DualWindingHit, Side};
pub use fs_rep_mesh::{DegeneratePolicy, DualWindingMeshBvh, SahBuildBudget, Soup};

use crate::multiccd::{ConvexCollider, PosedConvexCollider};

/// Default maximum concave-corner recovery passes per swept leaf.
pub const DEFAULT_MAX_CORNER_PASSES: usize = 6;

/// Default maximum angular chord subdivision step for rotating thin panels (`15 deg`).
pub const DEFAULT_MAX_PANEL_CHORD_ANGLE_RAD: f64 = PI / 12.0;

/// Maximum chord subdivisions for a single rotating panel sweep per substep.
const MAX_PANEL_SUBSTEPS: usize = 32;

/// Maximum conservative-advancement iterations for moving-panel static-obstacle casting.
const MAX_OBSTACLE_CA_ITERS: usize = 24;

/// Maximum GJK/EPA iterations inside [`ThinSheetRecoveryWorkspace`].
const OBSTACLE_GJK_ITERS: usize = 64;

/// Predicate deciding whether a collider qualifies as a thin sheet requiring
/// post-step anti-tunneling protection.
///
/// Thick static blocks (`!is_mesh` and `inscribed_radius_m - margin_m > max_penetration_m * erp`)
/// return `false` so scenes without thin shells pay zero sweep overhead.
#[inline]
#[must_use]
pub fn is_thin_collider(
    is_mesh: bool,
    inscribed_radius_m: f64,
    margin_m: f64,
    max_penetration_m: f64,
    erp: f64,
) -> bool {
    if is_mesh {
        return true;
    }
    if !(inscribed_radius_m.is_finite()
        && margin_m.is_finite()
        && max_penetration_m.is_finite()
        && erp.is_finite())
    {
        return false;
    }
    (inscribed_radius_m - margin_m) <= max_penetration_m * erp
}

/// A static two-sided zero-thickness triangle sheet registered for post-step
/// anti-tunneling sweeps.
#[derive(Clone, Copy)]
pub struct StaticThinSheet<'a> {
    /// Stable caller-assigned sheet identifier (for canonical ordering).
    pub sheet_id: u64,
    /// Separate front/back SAH+vEB+oriented-slab BVH over the sheet mesh.
    pub mesh: &'a DualWindingMeshBvh,
    /// Conservative world-space AABB enclosing all vertices of `mesh`.
    pub bounds: Aabb,
}

impl<'a> StaticThinSheet<'a> {
    /// Construct a static thin sheet and compute its tight world AABB from `mesh`.
    ///
    /// # Errors
    /// Returns [`ThinSheetRecoveryError::InvalidInput`] if `mesh` has no triangles
    /// or non-finite coordinates.
    pub fn new(sheet_id: u64, mesh: &'a DualWindingMeshBvh) -> Result<Self, ThinSheetRecoveryError> {
        let bounds = dual_winding_bounds(mesh)?;
        Ok(Self {
            sheet_id,
            mesh,
            bounds,
        })
    }
}

/// A moving kinematic two-sided thin panel (gate, paddle, valve blade, baffle)
/// sweeping smoothly from `pose_start` to `pose_end` over `dt_s`.
#[derive(Clone, Copy)]
pub struct MovingThinPanel<'a> {
    /// Stable caller-assigned panel identifier.
    pub panel_id: u64,
    /// Local-frame two-sided thin sheet BVH.
    pub local_mesh: &'a DualWindingMeshBvh,
    /// Conservative local-frame AABB enclosing all vertices of `local_mesh`.
    pub local_bounds: Aabb,
    /// Panel world pose at the start of the substep (`t = 0`).
    pub pose_start: ColliderPose,
    /// Panel world pose at the end of the substep (`t = 1`).
    pub pose_end: ColliderPose,
    /// World linear velocity of the panel origin during the substep `[m/s]`.
    pub linear_velocity_m_s: [f64; 3],
    /// World angular velocity of the panel during the substep `[rad/s]`.
    pub angular_velocity_rad_s: [f64; 3],
    /// Substep duration `[s]` (`> 0`).
    pub dt_s: f64,
}

impl<'a> MovingThinPanel<'a> {
    /// Construct and validate a moving kinematic thin panel.
    ///
    /// # Errors
    /// Returns [`ThinSheetRecoveryError::InvalidInput`] on empty/non-finite mesh,
    /// invalid poses, non-finite velocities, or non-positive `dt_s`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        panel_id: u64,
        local_mesh: &'a DualWindingMeshBvh,
        pose_start: ColliderPose,
        pose_end: ColliderPose,
        linear_velocity_m_s: [f64; 3],
        angular_velocity_rad_s: [f64; 3],
        dt_s: f64,
    ) -> Result<Self, ThinSheetRecoveryError> {
        let local_bounds = dual_winding_bounds(local_mesh)?;
        pose_start
            .validate()
            .map_err(|_| ThinSheetRecoveryError::InvalidInput("invalid panel pose_start"))?;
        pose_end
            .validate()
            .map_err(|_| ThinSheetRecoveryError::InvalidInput("invalid panel pose_end"))?;
        if !vec3_finite(linear_velocity_m_s)
            || !vec3_finite(angular_velocity_rad_s)
            || !dt_s.is_finite()
            || dt_s <= 0.0
        {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "panel velocities must be finite and dt_s > 0",
            ));
        }
        Ok(Self {
            panel_id,
            local_mesh,
            local_bounds,
            pose_start,
            pose_end,
            linear_velocity_m_s,
            angular_velocity_rad_s,
            dt_s,
        })
    }

    /// World-space surface velocity at `point_world` at substep fraction `frac in [0, 1]`.
    #[must_use]
    pub fn point_velocity_world(&self, point_world: [f64; 3], frac: f64) -> [f64; 3] {
        let f = frac.clamp(0.0, 1.0);
        let origin = lerp3(self.pose_start.position, self.pose_end.position, f);
        let arm = sub3(point_world, origin);
        add3(
            self.linear_velocity_m_s,
            cross3(self.angular_velocity_rad_s, arm),
        )
    }

    /// Conservative world-space AABB swept by this panel across `[0, 1]`.
    #[must_use]
    pub fn swept_world_bounds(&self) -> Aabb {
        let b0 = transform_aabb(&self.local_bounds, &self.pose_start);
        let b1 = transform_aabb(&self.local_bounds, &self.pose_end);
        let mut union = b0.union(&b1);
        // Account for rotational arc chord bulge between `pose_start` and `pose_end`.
        let r_rel = mat3_mul(mat3_transpose(self.pose_start.rotation), self.pose_end.rotation);
        let (_, angle) = rot3_to_axis_angle(r_rel);
        if angle > 1.0e-12 {
            let max_r = aabb_max_origin_radius(&self.local_bounds);
            let (s_half, _) = det_sin_cos(0.5 * angle);
            let pad = 2.0 * max_r * s_half.abs();
            union = union.inflate(pad);
        }
        union
    }
}

/// A static obstacle collider checked during moving-panel obstruction casting
/// so a moving kinematic thin gate cannot push or crush a dynamic body through
/// a static wall, floor, or chute boundary.
#[derive(Clone, Copy, Debug)]
pub struct StaticObstacle<'a> {
    /// Stable obstacle identifier.
    pub obstacle_id: u64,
    /// Posed convex obstacle collider (including unbounded `Plane`).
    pub collider: PosedConvexCollider<'a>,
    /// Conservative world AABB (`None` for unbounded `Plane`).
    pub bounds: Option<Aabb>,
}

impl<'a> StaticObstacle<'a> {
    /// Construct and validate a static obstacle from a [`PosedConvexCollider`].
    ///
    /// # Errors
    /// Returns [`ThinSheetRecoveryError::InvalidInput`] on invalid pose, shape, or margin.
    pub fn new(
        obstacle_id: u64,
        collider: PosedConvexCollider<'a>,
    ) -> Result<Self, ThinSheetRecoveryError> {
        collider
            .pose
            .validate()
            .map_err(|_| ThinSheetRecoveryError::InvalidInput("invalid static obstacle pose"))?;
        if !collider.margin.is_finite() || collider.margin < 0.0 {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "static obstacle margin must be finite and nonnegative",
            ));
        }
        let geom = convex_collider_to_geom(collider.collider);
        geom.validate()
            .map_err(|_| ThinSheetRecoveryError::InvalidInput("invalid static obstacle shape"))?;
        let bounds = posed_convex_world_aabb(geom, &collider.pose, collider.margin);
        Ok(Self {
            obstacle_id,
            collider,
            bounds,
        })
    }
}

/// One convex leaf attached to dynamic rigid body `body_idx`.
///
/// Single-shape bodies have one leaf at `local_offset_m = [0, 0, 0]`; compound
/// assemblies and concave-decomposed solids register one leaf per convex piece
/// so thin-sheet crossings are caught even when the body's COM lies in empty
/// space between leaves.
#[derive(Clone, Copy, Debug)]
pub struct ThinSheetBodyLeaf<'a> {
    /// Index into the caller's dynamic `motions` slice (`0..motions.len()`).
    pub body_idx: usize,
    /// Leaf local origin offset in body COM coordinates `[m]`.
    pub local_offset_m: [f64; 3],
    /// Leaf local orientation matrix (row-major `SO(3)`) in body COM frame.
    pub local_rot: [[f64; 3]; 3],
    /// Leaf convex geometry in leaf-local coordinates (must be bounded; `Plane` refused).
    pub geom: ConvexGeom<'a>,
    /// Nonnegative outer Minkowski margin `[m]` (`K ⊕ B_margin`).
    pub margin_m: f64,
    /// Strictly positive inscribed ball radius `[m]` of the leaf (surviving rotation).
    pub inscribed_radius_m: f64,
    /// Conservative circumradius `[m]` about the leaf center (`>= inscribed_radius_m`).
    pub bounding_radius_m: f64,
}

impl<'a> ThinSheetBodyLeaf<'a> {
    /// Convenience constructor for a centered single-shape body leaf with
    /// automatically computed inscribed and bounding radii.
    ///
    /// # Errors
    /// Returns [`ThinSheetRecoveryError::InvalidInput`] for unbounded planes or
    /// invalid shape parameters.
    pub fn from_centered_geom(
        body_idx: usize,
        geom: ConvexGeom<'a>,
        margin_m: f64,
    ) -> Result<Self, ThinSheetRecoveryError> {
        Self::new(
            body_idx,
            [0.0; 3],
            IDENTITY_ROT,
            geom,
            margin_m,
        )
    }

    /// Construct a leaf at an arbitrary offset and orientation in body COM space,
    /// deriving exact inscribed and bounding radii from `geom` and `margin_m`.
    ///
    /// # Errors
    /// Returns [`ThinSheetRecoveryError::InvalidInput`] on invalid inputs or unbounded `Plane`.
    pub fn new(
        body_idx: usize,
        local_offset_m: [f64; 3],
        local_rot: [[f64; 3]; 3],
        geom: ConvexGeom<'a>,
        margin_m: f64,
    ) -> Result<Self, ThinSheetRecoveryError> {
        if matches!(geom, ConvexGeom::Plane) {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "dynamic thin-sheet leaf cannot be an unbounded plane",
            ));
        }
        geom.validate()
            .map_err(|_| ThinSheetRecoveryError::InvalidInput("invalid leaf ConvexGeom"))?;
        if !vec3_finite(local_offset_m)
            || !mat3_is_orthonormal(local_rot)
            || !margin_m.is_finite()
            || margin_m < 0.0
        {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "invalid leaf offset, orientation, or margin",
            ));
        }
        let (r_in, r_bound) = geom_inscribed_and_bounding_radii(geom);
        let inscribed_radius_m = (r_in + margin_m).max(1.0e-9);
        let bounding_radius_m = (r_bound + margin_m).max(inscribed_radius_m);
        Ok(Self {
            body_idx,
            local_offset_m,
            local_rot,
            geom,
            margin_m,
            inscribed_radius_m,
            bounding_radius_m,
        })
    }
}

/// Pre-step and post-stabilization motion snapshot of one dynamic rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinSheetBodyMotion {
    /// Stable body index (`== position in motions slice`).
    pub body_idx: usize,
    /// World COM position before the substep `[m]`.
    pub com_start_m: [f64; 3],
    /// Body-to-world rotation matrix (row-major `SO(3)`) before the substep.
    pub rot_start: [[f64; 3]; 3],
    /// World COM position after velocity step + position stabilization `[m]`.
    pub com_end_m: [f64; 3],
    /// Body-to-world rotation matrix (row-major `SO(3)`) after the substep.
    pub rot_end: [[f64; 3]; 3],
    /// Post-step world linear velocity `[m/s]` (updated by recovery if closing).
    pub linear_velocity_m_s: [f64; 3],
    /// Post-step body/world angular velocity `[rad/s]` (preserved untouched).
    pub angular_velocity_rad_s: [f64; 3],
    /// Strictly positive body mass `[kg]`.
    pub mass_kg: f64,
    /// Whether the body entered this substep sleeping.
    pub is_sleeping: bool,
}

impl ThinSheetBodyMotion {
    fn validate(&self, expected_idx: usize) -> Result<(), ThinSheetRecoveryError> {
        if self.body_idx != expected_idx {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "motions slice must be indexed canonically with body_idx == slice index",
            ));
        }
        if !vec3_finite(self.com_start_m)
            || !vec3_finite(self.com_end_m)
            || !vec3_finite(self.linear_velocity_m_s)
            || !vec3_finite(self.angular_velocity_rad_s)
            || !mat3_is_orthonormal(self.rot_start)
            || !mat3_is_orthonormal(self.rot_end)
            || !self.mass_kg.is_finite()
            || self.mass_kg <= 0.0
        {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "non-finite or invalid ThinSheetBodyMotion state",
            ));
        }
        Ok(())
    }
}

/// Configuration for [`recover_thin_sheet_crossings`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinSheetRecoveryConfig {
    /// Maximum concave-corner recovery passes per leaf (`1..=16`, default `6`).
    pub max_corner_passes: usize,
    /// Use `ray_triangle_exact_volume` (exact shared-edge watertightness, default `true`)
    /// vs Woop watertight intersection.
    pub exact_ray: bool,
    /// Small geometric clearance slop `[m]` used for convergence checks (`>= 0`, default `1e-7`).
    pub support_slop_m: f64,
    /// Maximum rotation chord angle `[rad]` per rotating-panel sub-sweep (default `15 deg`).
    pub max_panel_chord_angle_rad: f64,
    /// World gravity acceleration `[m/s^2]` used to book exact gravitational potential shifts
    /// `total_potential_delta_j = -sum m g · dx_recovery`.
    pub gravity_world_m_s2: [f64; 3],
}

impl Default for ThinSheetRecoveryConfig {
    fn default() -> Self {
        Self {
            max_corner_passes: DEFAULT_MAX_CORNER_PASSES,
            exact_ray: true,
            support_slop_m: 1.0e-7,
            max_panel_chord_angle_rad: DEFAULT_MAX_PANEL_CHORD_ANGLE_RAD,
            gravity_world_m_s2: [0.0, 0.0, 0.0],
        }
    }
}

impl ThinSheetRecoveryConfig {
    fn validate(&self) -> Result<(), ThinSheetRecoveryError> {
        if self.max_corner_passes == 0 || self.max_corner_passes > 16 {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "max_corner_passes must lie in 1..=16",
            ));
        }
        if !self.support_slop_m.is_finite() || self.support_slop_m < 0.0 {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "support_slop_m must be finite and nonnegative",
            ));
        }
        if !self.max_panel_chord_angle_rad.is_finite()
            || self.max_panel_chord_angle_rad <= 0.0
            || self.max_panel_chord_angle_rad > PI
        {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "max_panel_chord_angle_rad must lie in (0, pi]",
            ));
        }
        if !vec3_finite(self.gravity_world_m_s2) {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "gravity_world_m_s2 must be finite",
            ));
        }
        Ok(())
    }
}

/// Per-body deterministic thin-sheet recovery outcome computed in canonical
/// `body_idx` order.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyRecoveryOutcome {
    /// Body index in `motions`.
    pub body_idx: usize,
    /// Total world COM displacement applied by thin-sheet recovery `[m]`.
    pub position_correction_m: [f64; 3],
    /// Total world linear velocity change applied by normal-velocity stripping `[m/s]`.
    pub velocity_correction_m_s: [f64; 3],
    /// `true` iff at least one leaf of this body triggered recovery.
    pub recovered: bool,
    /// `true` iff a sleeping body was woken by a moving thin panel.
    pub woke_from_sleep: bool,
    /// `true` iff final-pass acute-corner prefix clamping activated.
    pub corner_clamped: bool,
    /// `true` iff a moving kinematic thin panel drove this body's recovery.
    pub pushed_by_panel: bool,
    /// `true` iff a moving-panel push was clamped by a static obstacle cast.
    pub clamped_by_static_obstacle: bool,
    /// Signed kinetic energy change `0.5 * m * (||v_after||^2 - ||v_before||^2)` `[J]`.
    pub kinetic_delta_j: f64,
    /// Signed gravitational potential energy shift `-m * g · dx_recovery` `[J]`.
    pub potential_delta_j: f64,
}

/// Honest evidence-bearing receipt emitted by [`recover_thin_sheet_crossings`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinSheetRecoveryReceipt {
    /// Dynamic bodies evaluated in this pass.
    pub bodies_evaluated: usize,
    /// Convex leaves swept against static/moving thin sheets.
    pub leaves_swept: usize,
    /// Bodies that received a non-trivial thin-sheet recovery correction.
    pub recoveries: usize,
    /// Leaves that triggered final-pass acute-corner prefix clamping.
    pub corner_clamps: usize,
    /// Leaves driven by a moving kinematic thin panel crossing.
    pub panel_pushes: usize,
    /// Moving-panel pushes clamped against a static obstacle collider.
    pub obstacle_clamps: usize,
    /// Sleeping bodies woken by moving thin panels.
    pub bodies_woken: usize,
    /// Sum of `kinetic_delta_j` across all recovered bodies `[J]`.
    pub total_kinetic_delta_j: f64,
    /// Sum of `potential_delta_j` (`-sum m g · dx_recovery`) across all recovered bodies `[J]`.
    pub total_potential_delta_j: f64,
    /// Honest numerical authority (`NumericalKind::Estimate`).
    pub authority: NumericalKind,
    /// Deterministic BLAKE3 content digest covering all counts, energies, and per-body corrections.
    pub receipt_digest: ContentHash,
}

impl Default for ThinSheetRecoveryReceipt {
    fn default() -> Self {
        Self {
            bodies_evaluated: 0,
            leaves_swept: 0,
            recoveries: 0,
            corner_clamps: 0,
            panel_pushes: 0,
            obstacle_clamps: 0,
            bodies_woken: 0,
            total_kinetic_delta_j: 0.0,
            total_potential_delta_j: 0.0,
            authority: NumericalKind::Estimate,
            receipt_digest: ContentHash([0u8; 32]),
        }
    }
}

/// Typed fail-closed error for [`recover_thin_sheet_crossings`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ThinSheetRecoveryError {
    /// Invalid or non-finite input geometry, pose, motion, or configuration.
    InvalidInput(&'static str),
    /// A leaf referenced `body_idx >= motions.len()`.
    BodyIndexOutOfRange {
        /// Offending leaf index.
        leaf_index: usize,
        /// Invalid `body_idx`.
        body_idx: usize,
        /// Number of dynamic bodies supplied.
        body_count: usize,
    },
    /// Cooperative [`Cx`] cancellation triggered; caller state untouched.
    Cancelled,
}

impl fmt::Display for ThinSheetRecoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "thin-sheet recovery invalid input: {msg}"),
            Self::BodyIndexOutOfRange {
                leaf_index,
                body_idx,
                body_count,
            } => write!(
                f,
                "thin-sheet leaf {leaf_index} references body_idx {body_idx} >= {body_count}"
            ),
            Self::Cancelled => f.write_str("thin-sheet recovery cancelled via Cx"),
        }
    }
}

impl std::error::Error for ThinSheetRecoveryError {}

/// Flat preorder escape-index AABB BVH node for static thin-sheet pre-filtering.
#[derive(Clone, Copy, Debug)]
struct SheetBvhNode {
    bounds: Aabb,
    /// Next preorder node index if this subtree is skipped (`nodes.len()` = end).
    escape_index: usize,
    /// `Some(sheet_idx)` for a leaf node, `None` for an internal node.
    leaf_sheet: Option<usize>,
}

/// Reusable caller-owned workspace guaranteeing **zero heap allocations** on
/// warm substeps of [`recover_thin_sheet_crossings`].
pub struct ThinSheetRecoveryWorkspace {
    static_bvh: Vec<SheetBvhNode>,
    sheet_order: Vec<usize>,
    panel_bounds: Vec<Aabb>,
    candidate_sheets: Vec<usize>,
    candidate_panels: Vec<usize>,
    gjk_scratch: GjkEpaScratch,
    outcomes: Vec<BodyRecoveryOutcome>,
}

impl Default for ThinSheetRecoveryWorkspace {
    fn default() -> Self {
        Self::with_capacity(64, 16, 8)
    }
}

impl ThinSheetRecoveryWorkspace {
    /// Pre-allocate reusable scratch buffers for up to `max_bodies`,
    /// `max_static_sheets`, and `max_moving_panels` with zero warm-step allocations.
    #[must_use]
    pub fn with_capacity(
        max_bodies: usize,
        max_static_sheets: usize,
        max_moving_panels: usize,
    ) -> Self {
        let max_bvh_nodes = max_static_sheets.saturating_mul(2).max(1);
        Self {
            static_bvh: Vec::with_capacity(max_bvh_nodes),
            sheet_order: Vec::with_capacity(max_static_sheets),
            panel_bounds: Vec::with_capacity(max_moving_panels),
            candidate_sheets: Vec::with_capacity(max_static_sheets),
            candidate_panels: Vec::with_capacity(max_moving_panels),
            gjk_scratch: GjkEpaScratch::new(OBSTACLE_GJK_ITERS),
            outcomes: Vec::with_capacity(max_bodies),
        }
    }

    /// Borrow per-body recovery outcomes from the most recent successful pass
    /// in canonical `0..motions.len()` order.
    #[must_use]
    pub fn outcomes(&self) -> &[BodyRecoveryOutcome] {
        &self.outcomes
    }

    fn build_static_sheet_bvh(&mut self, sheets: &[StaticThinSheet<'_>]) {
        self.static_bvh.clear();
        self.sheet_order.clear();
        if sheets.is_empty() {
            return;
        }
        for i in 0..sheets.len() {
            self.sheet_order.push(i);
        }
        // Build flat preorder escape-index binary AABB tree iteratively with zero allocations.
        self.build_static_bvh_rec(sheets, 0, sheets.len());
    }

    fn build_static_bvh_rec(&mut self, sheets: &[StaticThinSheet<'_>], start: usize, end: usize) {
        let count = end - start;
        let node_idx = self.static_bvh.len();
        let mut bounds = sheets[self.sheet_order[start]].bounds;
        for &si in &self.sheet_order[start + 1..end] {
            bounds = bounds.union(&sheets[si].bounds);
        }
        if count == 1 {
            self.static_bvh.push(SheetBvhNode {
                bounds,
                escape_index: node_idx + 1,
                leaf_sheet: Some(self.sheet_order[start]),
            });
            return;
        }

        // Partition along widest AABB centroid axis deterministically.
        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        for &si in &self.sheet_order[start..end] {
            let b = &sheets[si].bounds;
            let c = [
                0.5 * (b.min.x + b.max.x),
                0.5 * (b.min.y + b.max.y),
                0.5 * (b.min.z + b.max.z),
            ];
            for k in 0..3 {
                cmin[k] = cmin[k].min(c[k]);
                cmax[k] = cmax[k].max(c[k]);
            }
        }
        let ex = cmax[0] - cmin[0];
        let ey = cmax[1] - cmin[1];
        let ez = cmax[2] - cmin[2];
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };
        let slice = &mut self.sheet_order[start..end];
        slice.sort_unstable_by(|&a, &b| {
            let ca = aabb_center_axis(&sheets[a].bounds, axis);
            let cb = aabb_center_axis(&sheets[b].bounds, axis);
            ca.total_cmp(&cb)
                .then_with(|| sheets[a].sheet_id.cmp(&sheets[b].sheet_id))
                .then_with(|| a.cmp(&b))
        });
        let mid = start + count / 2;

        self.static_bvh.push(SheetBvhNode {
            bounds,
            escape_index: 0,
            leaf_sheet: None,
        });
        self.build_static_bvh_rec(sheets, start, mid);
        self.build_static_bvh_rec(sheets, mid, end);
        let escape = self.static_bvh.len();
        self.static_bvh[node_idx].escape_index = escape;
    }

    fn query_static_sheets(&mut self, query: &Aabb) {
        self.candidate_sheets.clear();
        let n = self.static_bvh.len();
        let mut idx = 0usize;
        while idx < n {
            let node = self.static_bvh[idx];
            if !aabb_overlaps(&node.bounds, query) {
                idx = node.escape_index;
                continue;
            }
            if let Some(sheet_idx) = node.leaf_sheet {
                self.candidate_sheets.push(sheet_idx);
            }
            idx += 1;
        }
        // Keep canonical sheet index order for bit-deterministic tie-breaking.
        self.candidate_sheets.sort_unstable();
    }
}

/// Active plane constraint retained during multi-pass concave-corner recovery.
#[derive(Clone, Copy)]
struct ActiveCornerPlane {
    contact: [f64; 3],
    normal: [f64; 3],
    support: f64,
}

/// Earliest crossing hit against either a static sheet or a moving kinematic panel.
#[derive(Clone, Copy)]
struct CrossingHit {
    t: f64,
    /// Contact point in world coordinates at `t = 1` (identical to hit point for static sheets;
    /// carried to `pose_end` for moving kinematic panels).
    contact_at_end: [f64; 3],
    /// Incident outward unit normal at `t = 1`.
    normal_at_end: [f64; 3],
    /// World surface velocity at the crossing point (`[0; 3]` for static sheets).
    surface_velocity: [f64; 3],
    from_panel: bool,
    /// Tie-break identity `(is_panel, surface_id, source_tri_index, side_rank)`.
    tie_key: (u8, u64, u32, u8),
}

/// Run the post-step leaf-center thin-sheet anti-tunneling sweep, multi-pass
/// concave-corner recovery, and moving-panel static-obstruction shape cast.
///
/// Updates `motions` in place in strict canonical `body_idx` order ONLY after
/// all inputs validate and complete without [`Cx`] cancellation (strict atomic
/// no-mutation on cancellation or refusal).
///
/// Per-body outcomes are stored in `workspace.outcomes()` with **zero warm-step
/// heap allocations** once `workspace` has sufficient capacity.
///
/// # Errors
/// Returns [`ThinSheetRecoveryError`] on invalid inputs, out-of-range leaf body
/// index, or cooperative [`Cx`] cancellation (leaving `motions` untouched).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn recover_thin_sheet_crossings(
    motions: &mut [ThinSheetBodyMotion],
    leaves: &[ThinSheetBodyLeaf<'_>],
    static_sheets: &[StaticThinSheet<'_>],
    moving_panels: &[MovingThinPanel<'_>],
    static_obstacles: &[StaticObstacle<'_>],
    config: &ThinSheetRecoveryConfig,
    workspace: &mut ThinSheetRecoveryWorkspace,
    cx: &Cx<'_>,
) -> Result<ThinSheetRecoveryReceipt, ThinSheetRecoveryError> {
    if cx.checkpoint().is_err() {
        return Err(ThinSheetRecoveryError::Cancelled);
    }
    config.validate()?;

    // Validate all dynamic motions and leaves up front before staging any work.
    for (idx, m) in motions.iter().enumerate() {
        if (idx & 63) == 0 && cx.checkpoint().is_err() {
            return Err(ThinSheetRecoveryError::Cancelled);
        }
        m.validate(idx)?;
    }
    for (li, leaf) in leaves.iter().enumerate() {
        if (li & 63) == 0 && cx.checkpoint().is_err() {
            return Err(ThinSheetRecoveryError::Cancelled);
        }
        if leaf.body_idx >= motions.len() {
            return Err(ThinSheetRecoveryError::BodyIndexOutOfRange {
                leaf_index: li,
                body_idx: leaf.body_idx,
                body_count: motions.len(),
            });
        }
        if matches!(leaf.geom, ConvexGeom::Plane)
            || !vec3_finite(leaf.local_offset_m)
            || !mat3_is_orthonormal(leaf.local_rot)
            || !leaf.margin_m.is_finite()
            || leaf.margin_m < 0.0
            || !leaf.inscribed_radius_m.is_finite()
            || leaf.inscribed_radius_m <= 0.0
            || !leaf.bounding_radius_m.is_finite()
            || leaf.bounding_radius_m < leaf.inscribed_radius_m
        {
            return Err(ThinSheetRecoveryError::InvalidInput(
                "invalid ThinSheetBodyLeaf parameters",
            ));
        }
    }

    // Prepare canonical outcome slots (zero-alloc reuse when capacity suffices).
    workspace.outcomes.clear();
    for idx in 0..motions.len() {
        workspace.outcomes.push(BodyRecoveryOutcome {
            body_idx: idx,
            ..BodyRecoveryOutcome::default()
        });
    }

    // Fast zero-overhead early exit when no thin sheets or moving panels exist!
    if (static_sheets.is_empty() && moving_panels.is_empty())
        || motions.is_empty()
        || leaves.is_empty()
    {
        let receipt = finalize_receipt(0, 0, &workspace.outcomes, 0, 0, 0);
        return Ok(receipt);
    }

    // Build flat preorder escape-index AABB BVH over static thin sheets & cache panel bounds.
    workspace.build_static_sheet_bvh(static_sheets);
    workspace.panel_bounds.clear();
    for panel in moving_panels {
        workspace.panel_bounds.push(panel.swept_world_bounds());
    }

    let has_moving_panels = !moving_panels.is_empty();
    let mut leaves_swept = 0usize;
    let mut corner_clamps = 0usize;
    let mut panel_pushes = 0usize;
    let mut obstacle_clamps = 0usize;

    // Evaluate leaves in caller order, staging cumulative corrections into
    // `workspace.outcomes[body_idx]` without mutating `motions` until cancellation
    // checks pass completely.
    for (li, leaf) in leaves.iter().enumerate() {
        if (li & 31) == 0 && cx.checkpoint().is_err() {
            return Err(ThinSheetRecoveryError::Cancelled);
        }
        let b = leaf.body_idx;
        let m = &motions[b];
        if m.is_sleeping && !has_moving_panels {
            continue;
        }

        let staged_pos = workspace.outcomes[b].position_correction_m;
        let staged_vel = workspace.outcomes[b].velocity_correction_m_s;
        let cur_com_end = add3(m.com_end_m, staged_pos);
        let cur_vel = add3(m.linear_velocity_m_s, staged_vel);

        let leaf_start = add3(m.com_start_m, mat3_vec(m.rot_start, leaf.local_offset_m));
        let leaf_end = add3(cur_com_end, mat3_vec(m.rot_end, leaf.local_offset_m));
        let delta = sub3(leaf_end, leaf_start);
        let rot_leaf_end = mat3_mul(m.rot_end, leaf.local_rot);

        // Skip stationary leaves if no moving panels exist.
        if !has_moving_panels && dot3(delta, delta) <= 1.0e-30 {
            continue;
        }

        // Compute rotational-chord-padded swept AABB for broad-phase pruning.
        let r_rel = mat3_mul(mat3_transpose(m.rot_start), m.rot_end);
        let (_, turn_angle) = rot3_to_axis_angle(r_rel);
        let (sin_half, _) = det_sin_cos(0.5 * turn_angle);
        let pad = 2.0 * leaf.bounding_radius_m * sin_half.abs() + leaf.bounding_radius_m;
        let swept_aabb = Aabb::new(
            Point3::new(leaf_start[0], leaf_start[1], leaf_start[2]),
            Point3::new(leaf_end[0], leaf_end[1], leaf_end[2]),
        )
        .inflate(pad);

        workspace.query_static_sheets(&swept_aabb);
        workspace.candidate_panels.clear();
        for (pi, pb) in workspace.panel_bounds.iter().enumerate() {
            if aabb_overlaps(pb, &swept_aabb) {
                workspace.candidate_panels.push(pi);
            }
        }
        if workspace.candidate_sheets.is_empty() && workspace.candidate_panels.is_empty() {
            continue;
        }
        leaves_swept += 1;

        // 1. Cast initial sweep against both static thin sheets and moving panels;
        //    choose the earliest strict-positive crossing (`t > 0`).
        let mut earliest: Option<CrossingHit> = None;

        if dot3(delta, delta) > 1.0e-30 {
            for &si in &workspace.candidate_sheets {
                if let Some(hit) = cast_static_sheet(
                    &static_sheets[si],
                    leaf_start,
                    delta,
                    config.exact_ray,
                ) {
                    earliest = pick_earlier_hit(earliest, hit);
                }
            }
        }

        for &pi in &workspace.candidate_panels {
            if let Some(hit) = cast_moving_panel(
                &moving_panels[pi],
                leaf_start,
                leaf_end,
                config.exact_ray,
                config.max_panel_chord_angle_rad,
            ) {
                earliest = pick_earlier_hit(earliest, hit);
            }
        }

        let Some(first_hit) = earliest else {
            continue;
        };

        let mut leaf_corr = [0.0; 3];
        let mut leaf_vel = cur_vel;
        let mut did_recover = false;
        let mut did_corner_clamp = false;
        let mut did_panel_push = false;
        let mut did_obstacle_clamp = false;

        if first_hit.from_panel {
            // Moving kinematic panel crossing: project leaf flush onto panel face at `pose_end`.
            let n = first_hit.normal_at_end;
            let s = leaf_support_distance(leaf, rot_leaf_end, scale3(n, -1.0));
            let signed_h = dot3(n, sub3(leaf_end, first_hit.contact_at_end));
            let depth = s - signed_h;
            if depth > config.support_slop_m {
                leaf_corr = scale3(n, depth);
                did_recover = true;
                did_panel_push = true;

                // Strip closing normal velocity relative to panel surface velocity.
                let mut eff_normal = n;
                let mut eff_v_surf = first_hit.surface_velocity;

                // Moving-panel static-obstruction shape cast: prevent crushing body through
                // any static wall/floor obstacle along `leaf_corr`!
                if !static_obstacles.is_empty() && dot3(leaf_corr, leaf_corr) > 1.0e-24 {
                    let leaf_pose_end = ColliderPose {
                        position: leaf_end,
                        rotation: rot_leaf_end,
                    };
                    if let Some((hit_frac, obs_normal)) = cast_leaf_against_static_obstacles(
                        leaf,
                        leaf_pose_end,
                        leaf_corr,
                        static_obstacles,
                        &mut workspace.gjk_scratch,
                    ) {
                        leaf_corr = scale3(leaf_corr, hit_frac);
                        eff_normal = obs_normal;
                        eff_v_surf = [0.0; 3];
                        did_obstacle_clamp = true;
                    }
                }

                // Also guard against shoving the body across a static thin sheet!
                if !workspace.candidate_sheets.is_empty() && dot3(leaf_corr, leaf_corr) > 1.0e-24 {
                    let mut static_block: Option<CrossingHit> = None;
                    for &si in &workspace.candidate_sheets {
                        if let Some(hit) = cast_static_sheet(
                            &static_sheets[si],
                            leaf_end,
                            leaf_corr,
                            config.exact_ray,
                        ) {
                            static_block = pick_earlier_hit(static_block, hit);
                        }
                    }
                    if let Some(sb) = static_block {
                        let s_wall = leaf_support_distance(
                            leaf,
                            rot_leaf_end,
                            scale3(sb.normal_at_end, -1.0),
                        );
                        let approach = -dot3(sb.normal_at_end, leaf_corr);
                        let dist_to_wall = dot3(sb.normal_at_end, sub3(leaf_end, sb.contact_at_end));
                        let clear_frac = if approach > 1.0e-15 {
                            ((dist_to_wall - s_wall) / approach).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        leaf_corr = scale3(leaf_corr, clear_frac);
                        eff_normal = sb.normal_at_end;
                        eff_v_surf = [0.0; 3];
                        did_obstacle_clamp = true;
                    }
                }

                leaf_vel = strip_closing_velocity(leaf_vel, eff_v_surf, eff_normal);
                // If static obstacle clamped, also ensure non-closing against the panel normal
                // only when it doesn't push into the obstacle.
                if did_obstacle_clamp {
                    leaf_vel = strip_closing_velocity(leaf_vel, [0.0; 3], eff_normal);
                }
            }
        } else {
            // Static thin sheet crossing: support-point projection + multi-pass concave-corner loop.
            let mut active_planes: [Option<ActiveCornerPlane>; 4] = [None; 4];
            let mut active_plane_count = 0usize;

            let n0 = first_hit.normal_at_end;
            let s0 = leaf_support_distance(leaf, rot_leaf_end, scale3(n0, -1.0));
            let h0 = dot3(n0, sub3(leaf_end, first_hit.contact_at_end));
            let d0 = s0 - h0;
            if d0 > config.support_slop_m {
                leaf_corr = scale3(n0, d0);
                active_planes[0] = Some(ActiveCornerPlane {
                    contact: first_hit.contact_at_end,
                    normal: n0,
                    support: s0,
                });
                active_plane_count = 1;
                did_recover = true;

                // Multi-pass concave-corner recovery loop (`1..config.max_corner_passes`).
                for pass in 1..config.max_corner_passes {
                    let trial_end = add3(leaf_end, leaf_corr);
                    let travel = sub3(trial_end, leaf_start);
                    if dot3(travel, travel) <= 1.0e-30 {
                        break;
                    }

                    // Re-cast from `leaf_start` to `trial_end` against candidate static sheets
                    // (re-querying static sheet BVH if recovery pushed into neighboring sheets).
                    let trial_aabb = Aabb::new(
                        Point3::new(leaf_start[0], leaf_start[1], leaf_start[2]),
                        Point3::new(trial_end[0], trial_end[1], trial_end[2]),
                    )
                    .inflate(leaf.bounding_radius_m);
                    workspace.query_static_sheets(&trial_aabb);

                    let mut next_hit: Option<CrossingHit> = None;
                    for &si in &workspace.candidate_sheets {
                        if let Some(hit) = cast_static_sheet(
                            &static_sheets[si],
                            leaf_start,
                            travel,
                            config.exact_ray,
                        ) {
                            next_hit = pick_earlier_hit(next_hit, hit);
                        }
                    }

                    // If raycast is clear, verify every previously encountered plane in this
                    // corner loop still satisfies `(trial_end - contact) · normal >= support - slop`.
                    let violated_plane: Option<ActiveCornerPlane> = if let Some(nh) = next_hit {
                        let nn = nh.normal_at_end;
                        let ns = leaf_support_distance(leaf, rot_leaf_end, scale3(nn, -1.0));
                        Some(ActiveCornerPlane {
                            contact: nh.contact_at_end,
                            normal: nn,
                            support: ns,
                        })
                    } else {
                        let mut worst_p: Option<ActiveCornerPlane> = None;
                        let mut worst_d = config.support_slop_m;
                        for plane_opt in active_planes.iter().take(active_plane_count) {
                            if let Some(p) = *plane_opt {
                                let d = p.support - dot3(p.normal, sub3(trial_end, p.contact));
                                if d > worst_d {
                                    worst_d = d;
                                    worst_p = Some(p);
                                }
                            }
                        }
                        worst_p
                    };

                    let Some(vp) = violated_plane else {
                        break;
                    };

                    let depth = vp.support - dot3(vp.normal, sub3(trial_end, vp.contact));
                    if depth <= config.support_slop_m {
                        break;
                    }

                    // Record new distinct plane direction if room remains.
                    let already_recorded = active_planes
                        .iter()
                        .take(active_plane_count)
                        .flatten()
                        .any(|p| dot3(p.normal, vp.normal) > 1.0 - 1.0e-6);
                    if !already_recorded && active_plane_count < active_planes.len() {
                        active_planes[active_plane_count] = Some(vp);
                        active_plane_count += 1;
                    }

                    let is_final_pass = pass + 1 == config.max_corner_passes;
                    if !is_final_pass {
                        // Try exact simultaneous 2-plane active-set projection when encountering
                        // a concave dihedral corner so both faces clear in one step!
                        let mut used_two_plane = false;
                        if active_plane_count >= 2
                            && let Some(prev_p) = active_planes[active_plane_count - 2]
                        {
                            let d_prev =
                                prev_p.support - dot3(prev_p.normal, sub3(trial_end, prev_p.contact));
                            let g12 = dot3(prev_p.normal, vp.normal);
                            let det = 1.0 - g12 * g12;
                            if det > 1.0e-4 {
                                let lam1 = (d_prev - g12 * depth) / det;
                                let lam2 = (depth - g12 * d_prev) / det;
                                if lam1 >= 0.0 && lam2 >= 0.0 {
                                    let step = add3(
                                        scale3(prev_p.normal, lam1),
                                        scale3(vp.normal, lam2),
                                    );
                                    leaf_corr = add3(leaf_corr, step);
                                    used_two_plane = true;
                                }
                            }
                        }
                        if !used_two_plane {
                            leaf_corr = add3(leaf_corr, scale3(vp.normal, depth));
                        }
                    } else {
                        // Final pass (tight/infeasible acute corner): clamp cleanly along
                        // swept travel before contact so the leaf stays strictly on the
                        // incident side without exploding.
                        let approach = -dot3(vp.normal, travel);
                        let frac = if approach > 1.0e-15 {
                            (1.0 - depth / approach).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        leaf_corr = sub3(scale3(travel, frac), delta);
                        did_corner_clamp = true;
                        break;
                    }
                }

                // Simultaneously project velocity onto the convex non-closing cone
                // `{v' : v' · n_k >= 0 for all active planes k}` so removing closing
                // velocity against one trough wall never re-injects closing velocity
                // into another steep wall (e.g. a 60-degree concave dihedral).
                leaf_vel = project_velocity_to_active_cone(
                    cur_vel,
                    &active_planes[..active_plane_count],
                );
            }
        }

        if did_recover {
            let outcome = &mut workspace.outcomes[b];
            outcome.position_correction_m = add3(outcome.position_correction_m, leaf_corr);
            outcome.velocity_correction_m_s = sub3(leaf_vel, m.linear_velocity_m_s);
            outcome.recovered = true;
            if m.is_sleeping && did_panel_push {
                outcome.woke_from_sleep = true;
            }
            if did_corner_clamp {
                outcome.corner_clamped = true;
                corner_clamps += 1;
            }
            if did_panel_push {
                outcome.pushed_by_panel = true;
                panel_pushes += 1;
            }
            if did_obstacle_clamp {
                outcome.clamped_by_static_obstacle = true;
                obstacle_clamps += 1;
            }
        }
    }

    // Final cancellation check BEFORE committing any mutations to `motions`.
    if cx.checkpoint().is_err() {
        return Err(ThinSheetRecoveryError::Cancelled);
    }

    // Commit corrections in strict canonical `body_idx` order and book exact
    // kinetic & gravitational potential energy shifts.
    for (idx, m) in motions.iter_mut().enumerate() {
        let outcome = &mut workspace.outcomes[idx];
        if !outcome.recovered {
            continue;
        }
        let v_before = m.linear_velocity_m_s;
        let dv = outcome.velocity_correction_m_s;
        let v_after = add3(v_before, dv);
        let dx = outcome.position_correction_m;

        // Cancellation-free kinetic energy difference: 0.5 * m * (v_after + v_before) · (v_after - v_before).
        outcome.kinetic_delta_j = 0.5 * m.mass_kg * dot3(add3(v_after, v_before), dv);
        // Gravitational potential shift: -m * (g · dx).
        outcome.potential_delta_j = -m.mass_kg * dot3(config.gravity_world_m_s2, dx);

        m.com_end_m = add3(m.com_end_m, dx);
        m.linear_velocity_m_s = v_after;
        if outcome.woke_from_sleep {
            m.is_sleeping = false;
        }
    }

    Ok(finalize_receipt(
        motions.len(),
        leaves_swept,
        &workspace.outcomes,
        corner_clamps,
        panel_pushes,
        obstacle_clamps,
    ))
}

// ---------------------------------------------------------------------------
// Internal geometry, casting, support, and digest helpers
// ---------------------------------------------------------------------------

const IDENTITY_ROT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn dual_winding_bounds(mesh: &DualWindingMeshBvh) -> Result<Aabb, ThinSheetRecoveryError> {
    if mesh.triangle_count() == 0 {
        return Err(ThinSheetRecoveryError::InvalidInput(
            "thin sheet DualWindingMeshBvh must contain at least one triangle",
        ));
    }
    let soup = mesh.front_soup();
    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    for &[ia, ib, ic] in &soup.triangles {
        for idx in [ia, ib, ic] {
            let p = soup.positions[idx as usize];
            if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
                return Err(ThinSheetRecoveryError::InvalidInput(
                    "thin sheet mesh contains non-finite vertex",
                ));
            }
            min_p[0] = min_p[0].min(p.x);
            min_p[1] = min_p[1].min(p.y);
            min_p[2] = min_p[2].min(p.z);
            max_p[0] = max_p[0].max(p.x);
            max_p[1] = max_p[1].max(p.y);
            max_p[2] = max_p[2].max(p.z);
        }
    }
    Ok(Aabb::new(
        Point3::new(min_p[0], min_p[1], min_p[2]),
        Point3::new(max_p[0], max_p[1], max_p[2]),
    ))
}

fn cast_static_sheet(
    sheet: &StaticThinSheet<'_>,
    start: [f64; 3],
    delta: [f64; 3],
    exact_ray: bool,
) -> Option<CrossingHit> {
    let hit: DualWindingHit = sheet.mesh.raycast_segment_both_sides_strict(
        Point3::new(start[0], start[1], start[2]),
        GeomVec3::new(delta[0], delta[1], delta[2]),
        exact_ray,
        true,
    )?;
    let n_raw = [hit.normal.x, hit.normal.y, hit.normal.z];
    let n = normalize3(n_raw)?;
    let side_rank = match hit.side {
        Side::Front => 0u8,
        Side::Back => 1u8,
    };
    Some(CrossingHit {
        t: hit.t,
        contact_at_end: [hit.point.x, hit.point.y, hit.point.z],
        normal_at_end: n,
        surface_velocity: [0.0; 3],
        from_panel: false,
        tie_key: (0, sheet.sheet_id, hit.source_tri_index, side_rank),
    })
}

fn cast_moving_panel(
    panel: &MovingThinPanel<'_>,
    leaf_start: [f64; 3],
    leaf_end: [f64; 3],
    exact_ray: bool,
    max_chord_angle: f64,
) -> Option<CrossingHit> {
    let r_rel = mat3_mul(
        mat3_transpose(panel.pose_start.rotation),
        panel.pose_end.rotation,
    );
    let (rot_axis, rot_angle) = rot3_to_axis_angle(r_rel);
    let n_sub = if rot_angle <= 1.0e-12 {
        1usize
    } else {
        ((rot_angle / max_chord_angle).ceil() as usize).clamp(1, MAX_PANEL_SUBSTEPS)
    };

    for k in 0..n_sub {
        let t0 = (k as f64) / (n_sub as f64);
        let t1 = ((k + 1) as f64) / (n_sub as f64);
        let pose0 = interpolate_panel_pose(&panel.pose_start, &panel.pose_end, rot_axis, rot_angle, t0);
        let pose1 = interpolate_panel_pose(&panel.pose_start, &panel.pose_end, rot_axis, rot_angle, t1);
        let w0 = lerp3(leaf_start, leaf_end, t0);
        let w1 = lerp3(leaf_start, leaf_end, t1);
        let l0 = pose0.inverse_transform_point(w0);
        let l1 = pose1.inverse_transform_point(w1);
        let l_delta = sub3(l1, l0);
        if dot3(l_delta, l_delta) <= 1.0e-30 {
            continue;
        }
        // Strict `t > 0` on the opening sub-interval (ignoring resting t == 0 overlap),
        // inclusive `t >= 0` on interior chord joints for watertight continuity.
        let strict_pos = k == 0;
        if let Some(hit) = panel.local_mesh.raycast_segment_both_sides_strict(
            Point3::new(l0[0], l0[1], l0[2]),
            GeomVec3::new(l_delta[0], l_delta[1], l_delta[2]),
            exact_ray,
            strict_pos,
        ) {
            let t_global = t0 + hit.t * (t1 - t0);
            let local_pt = [hit.point.x, hit.point.y, hit.point.z];
            let local_n = normalize3([hit.normal.x, hit.normal.y, hit.normal.z])?;
            let pose_hit = interpolate_panel_pose(
                &panel.pose_start,
                &panel.pose_end,
                rot_axis,
                rot_angle,
                t_global,
            );
            let contact_hit_world = pose_hit.transform_point(local_pt);
            let contact_at_end = panel.pose_end.transform_point(local_pt);
            let normal_at_end = normalize3(panel.pose_end.transform_vector(local_n))?;
            let surface_velocity = panel.point_velocity_world(contact_hit_world, t_global);
            let side_rank = match hit.side {
                Side::Front => 0u8,
                Side::Back => 1u8,
            };
            return Some(CrossingHit {
                t: t_global,
                contact_at_end,
                normal_at_end,
                surface_velocity,
                from_panel: true,
                tie_key: (1, panel.panel_id, hit.source_tri_index, side_rank),
            });
        }
    }
    None
}

fn pick_earlier_hit(best: Option<CrossingHit>, cand: CrossingHit) -> Option<CrossingHit> {
    match best {
        None => Some(cand),
        Some(prev) => {
            if cand.t < prev.t || (cand.t == prev.t && cand.tie_key < prev.tie_key) {
                Some(cand)
            } else {
                Some(prev)
            }
        }
    }
}

/// Exact outer-Minkowski support distance `max_{x in K ⊕ B_margin} x · dir_world`
/// relative to the leaf center, for unit `dir_world`.
fn leaf_support_distance(
    leaf: &ThinSheetBodyLeaf<'_>,
    rot_leaf_world: [[f64; 3]; 3],
    dir_world: [f64; 3],
) -> f64 {
    let dir_local = mat3_transpose_vec(rot_leaf_world, dir_world);
    let pt_local = geom_support_local(leaf.geom, dir_local);
    let core_support = dot3(pt_local, dir_local).max(0.0);
    core_support + leaf.margin_m
}

fn geom_support_local(geom: ConvexGeom<'_>, dir_local: [f64; 3]) -> [f64; 3] {
    match geom {
        ConvexGeom::Plane => [0.0; 3],
        ConvexGeom::Sphere { radius } => ColliderShape::Sphere { radius }
            .support_local(dir_local)
            .unwrap_or([radius, 0.0, 0.0]),
        ConvexGeom::Capsule {
            radius,
            half_length,
        } => ColliderShape::Capsule {
            radius,
            half_length,
        }
        .support_local(dir_local)
        .unwrap_or([radius, 0.0, half_length]),
        ConvexGeom::Ellipsoid { radii } => ColliderShape::Ellipsoid { radii }
            .support_local(dir_local)
            .unwrap_or([radii[0], 0.0, 0.0]),
        ConvexGeom::Cylinder {
            radius,
            half_length,
        } => ColliderShape::Cylinder {
            radius,
            half_length,
        }
        .support_local(dir_local)
        .unwrap_or([radius, 0.0, half_length]),
        ConvexGeom::Box { half_extents } => ColliderShape::Box { half_extents }
            .support_local(dir_local)
            .unwrap_or(half_extents),
        ConvexGeom::Hull(hull) => hull.support_local(dir_local, None).1,
        ConvexGeom::HFieldPrism { vertices } => {
            let mut best = vertices[0];
            let mut best_d = dot3(best, dir_local);
            for &v in &vertices[1..] {
                let d = dot3(v, dir_local);
                if d > best_d {
                    best_d = d;
                    best = v;
                }
            }
            best
        }
    }
}

fn geom_inscribed_and_bounding_radii(geom: ConvexGeom<'_>) -> (f64, f64) {
    match geom {
        ConvexGeom::Plane => (0.0, f64::INFINITY),
        ConvexGeom::Sphere { radius } => (radius, radius),
        ConvexGeom::Capsule {
            radius,
            half_length,
        } => (radius, radius + half_length),
        ConvexGeom::Ellipsoid { radii } => {
            let r_min = radii[0].min(radii[1]).min(radii[2]);
            let r_max = radii[0].max(radii[1]).max(radii[2]);
            (r_min, r_max)
        }
        ConvexGeom::Cylinder {
            radius,
            half_length,
        } => (
            radius.min(half_length),
            det_sqrt(radius * radius + half_length * half_length),
        ),
        ConvexGeom::Box { half_extents: h } => (
            h[0].min(h[1]).min(h[2]),
            det_sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]),
        ),
        ConvexGeom::Hull(hull) => {
            let mut r_bound = 0.0_f64;
            for &v in hull.vertices() {
                r_bound = r_bound.max(det_sqrt(dot3(v, v)));
            }
            // Conservative positive inscribed lower bound along principal ±axes.
            let axes = [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ];
            let mut r_in = f64::INFINITY;
            for ax in axes {
                let (_, pt) = hull.support_local(ax, None);
                r_in = r_in.min(dot3(pt, ax).max(0.0));
            }
            if !r_in.is_finite() || r_in <= 0.0 {
                r_in = (0.1 * r_bound).max(1.0e-6);
            }
            (r_in, r_bound.max(r_in))
        }
        ConvexGeom::HFieldPrism { vertices } => {
            let mut r_bound = 0.0_f64;
            for &v in &vertices {
                r_bound = r_bound.max(det_sqrt(dot3(v, v)));
            }
            let r_in = (0.1 * r_bound).max(1.0e-6);
            (r_in, r_bound.max(r_in))
        }
    }
}

/// Cast a dynamic convex leaf along translation `correction` against static obstacles.
///
/// Ignores initial tangential slides (`frac == 0` with `pen_axis · correction <= 0`)
/// so a body resting on a static floor slides cleanly when pushed horizontally by a
/// moving gate, while clamping immediately against a static wall ahead.
fn cast_leaf_against_static_obstacles(
    leaf: &ThinSheetBodyLeaf<'_>,
    leaf_pose_start: ColliderPose,
    correction: [f64; 3],
    obstacles: &[StaticObstacle<'_>],
    gjk_scratch: &mut GjkEpaScratch,
) -> Option<(f64, [f64; 3])> {
    let corr_len = det_sqrt(dot3(correction, correction));
    if corr_len <= 1.0e-15 {
        return None;
    }
    let swept_leaf_aabb = Aabb::new(
        Point3::new(
            leaf_pose_start.position[0],
            leaf_pose_start.position[1],
            leaf_pose_start.position[2],
        ),
        Point3::new(
            leaf_pose_start.position[0] + correction[0],
            leaf_pose_start.position[1] + correction[1],
            leaf_pose_start.position[2] + correction[2],
        ),
    )
    .inflate(leaf.bounding_radius_m);

    let mut best: Option<(f64, [f64; 3], u64)> = None;
    let ccd_cfg = CcdConfig {
        max_iterations: OBSTACLE_GJK_ITERS,
        tolerance: 1.0e-9,
        dist_cutoff: corr_len + leaf.bounding_radius_m + 1.0,
        run_epa: true,
    };

    for obs in obstacles {
        if let Some(ob) = obs.bounds
            && !aabb_overlaps(&ob, &swept_leaf_aabb)
        {
            continue;
        }
        let obs_geom = convex_collider_to_geom(obs.collider.collider);
        let hit = match obs_geom {
            ConvexGeom::Plane => {
                // Outward plane normal is local +Z transformed to world.
                let Some(n_obs) = normalize3(obs.collider.pose.transform_vector([0.0, 0.0, 1.0]))
                else {
                    continue;
                };
                let dh = dot3(n_obs, correction);
                if dh >= -1.0e-12 {
                    // Moving parallel to or away from the static plane: ignore tangential slide!
                    None
                } else {
                    let s_leaf = leaf_support_distance(leaf, leaf_pose_start.rotation, scale3(n_obs, -1.0));
                    let h0 = dot3(n_obs, sub3(leaf_pose_start.position, obs.collider.pose.position))
                        - s_leaf
                        - obs.collider.margin;
                    if h0 <= 0.0 {
                        Some((0.0, n_obs))
                    } else if h0 + dh < 0.0 {
                        Some(((h0 / (-dh)).clamp(0.0, 1.0), n_obs))
                    } else {
                        None
                    }
                }
            }
            _ => {
                let obs_posed =
                    PosedConvex::with_margin(obs_geom, obs.collider.pose, obs.collider.margin);
                conservative_advancement_cast(
                    leaf,
                    leaf_pose_start,
                    correction,
                    &obs_posed,
                    &ccd_cfg,
                    gjk_scratch,
                )
            }
        };

        if let Some((frac, obs_normal)) = hit {
            let replace = match best {
                None => true,
                Some((bf, _, bid)) => frac < bf || (frac == bf && obs.obstacle_id < bid),
            };
            if replace {
                best = Some((frac, obs_normal, obs.obstacle_id));
            }
        }
    }

    best.map(|(f, n, _)| (f, n))
}

fn conservative_advancement_cast(
    leaf: &ThinSheetBodyLeaf<'_>,
    leaf_pose_start: ColliderPose,
    correction: [f64; 3],
    obstacle: &PosedConvex<'_>,
    cfg: &CcdConfig,
    scratch: &mut GjkEpaScratch,
) -> Option<(f64, [f64; 3])> {
    let mut t = 0.0_f64;
    for iter in 0..MAX_OBSTACLE_CA_ITERS {
        let cur_pose = ColliderPose {
            position: add3(leaf_pose_start.position, scale3(correction, t)),
            rotation: leaf_pose_start.rotation,
        };
        let leaf_posed = PosedConvex::with_margin(leaf.geom, cur_pose, leaf.margin_m);
        let Ok(res) = ccd_query(&leaf_posed, obstacle, cfg, scratch, None) else {
            return None;
        };
        // `res.normal` points from shape 1 (leaf) toward shape 2 (obstacle).
        let Some(sep_to_obs) = normalize3(res.normal) else {
            return None;
        };
        let closing = dot3(sep_to_obs, correction);
        let obs_outward = scale3(sep_to_obs, -1.0);

        if iter == 0 && res.distance <= 1.0e-8 {
            // Initial overlap/touch: ignore tangential slides (`closing <= 0`),
            // clamp immediately if panel pushes INTO the static obstacle (`closing > 0`).
            if closing <= 1.0e-12 {
                return None;
            }
            return Some((0.0, obs_outward));
        }
        if res.distance <= 1.0e-8 {
            return Some((t.clamp(0.0, 1.0), obs_outward));
        }
        if closing <= 1.0e-12 {
            return None;
        }
        let dt = res.distance / closing;
        let next_t = t + dt;
        if next_t > 1.0 {
            return None;
        }
        t = next_t;
    }
    None
}

fn convex_collider_to_geom(c: ConvexCollider<'_>) -> ConvexGeom<'_> {
    match c {
        ConvexCollider::Primitive(shape) => ConvexGeom::from_shape(shape),
        ConvexCollider::Hull(h) => ConvexGeom::Hull(h),
        ConvexCollider::HFieldPrism { vertices } => ConvexGeom::HFieldPrism { vertices },
    }
}

fn posed_convex_world_aabb(
    geom: ConvexGeom<'_>,
    pose: &ColliderPose,
    margin: f64,
) -> Option<Aabb> {
    if matches!(geom, ConvexGeom::Plane) {
        return None;
    }
    let axes = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mut min_p = [0.0; 3];
    let mut max_p = [0.0; 3];
    for (k, ax) in axes.iter().enumerate() {
        let dir_pos = pose.inverse_transform_vector(*ax);
        let pt_pos = pose.transform_point(geom_support_local(geom, dir_pos));
        let dir_neg = pose.inverse_transform_vector(scale3(*ax, -1.0));
        let pt_neg = pose.transform_point(geom_support_local(geom, dir_neg));
        max_p[k] = pt_pos[k] + margin;
        min_p[k] = pt_neg[k] - margin;
    }
    Some(Aabb::new(
        Point3::new(min_p[0], min_p[1], min_p[2]),
        Point3::new(max_p[0], max_p[1], max_p[2]),
    ))
}

#[inline]
fn strip_closing_velocity(v: [f64; 3], v_surface: [f64; 3], normal: [f64; 3]) -> [f64; 3] {
    let vn = dot3(sub3(v, v_surface), normal);
    if vn < 0.0 {
        sub3(v, scale3(normal, vn))
    } else {
        v
    }
}

/// Exact Euclidean projection of `v` onto the 2-plane non-closing cone
/// `C = {u in R^3 : u · n0 >= 0 && u · n1 >= 0}`.
///
/// Strictly passive (`||u|| <= ||v||`) and zero-alloc: preserves tangential
/// motion along the dihedral ridge `n0 × n1` when both faces are active.
#[inline]
fn project_velocity_to_two_plane_cone(v: [f64; 3], n0: [f64; 3], n1: [f64; 3]) -> [f64; 3] {
    let v_scale = det_sqrt(dot3(v, v));
    let tol = 1.0e-12 * v_scale;
    if dot3(v, n0) >= -tol && dot3(v, n1) >= -tol {
        return v;
    }
    let p0 = strip_closing_velocity(v, [0.0; 3], n0);
    let p1 = strip_closing_velocity(v, [0.0; 3], n1);
    let p0_ok = dot3(p0, n1) >= -tol;
    let p1_ok = dot3(p1, n0) >= -tol;
    match (p0_ok, p1_ok) {
        (true, false) => return p0,
        (false, true) => return p1,
        (true, true) => {
            let d0 = sub3(p0, v);
            let d1 = sub3(p1, v);
            return if dot3(d0, d0) <= dot3(d1, d1) { p0 } else { p1 };
        }
        (false, false) => {}
    }
    let ridge = cross3(n0, n1);
    let ridge_len = det_sqrt(dot3(ridge, ridge));
    if ridge_len > 1.0e-12 {
        let e = scale3(ridge, 1.0 / ridge_len);
        scale3(e, dot3(v, e))
    } else {
        // Anti-parallel walls (`n0 ≈ -n1`): only zero normal velocity satisfies both.
        [0.0; 3]
    }
}

/// Simultaneously project `v0` onto the convex non-closing cone
/// `{u in R^3 : u · n_k >= 0 for all active recovery planes k}`.
///
/// Zero heap allocations, deterministic order, exact for 1- and 2-plane wedges,
/// and guaranteed passive (`||u|| <= ||v0||`, never injects kinetic energy).
fn project_velocity_to_active_cone(v0: [f64; 3], planes: &[Option<ActiveCornerPlane>]) -> [f64; 3] {
    let mut normals = [[0.0_f64; 3]; 4];
    let mut k = 0usize;
    for p in planes.iter().flatten() {
        if k < normals.len() {
            normals[k] = p.normal;
            k += 1;
        }
    }
    match k {
        0 => v0,
        1 => strip_closing_velocity(v0, [0.0; 3], normals[0]),
        2 => project_velocity_to_two_plane_cone(v0, normals[0], normals[1]),
        _ => {
            let mut v = v0;
            let tol = 1.0e-12 * det_sqrt(dot3(v0, v0));
            for _ in 0..64 {
                for i in 0..k {
                    if dot3(v, normals[i]) < 0.0 {
                        v = strip_closing_velocity(v, [0.0; 3], normals[i]);
                    }
                }
                for i in 0..k {
                    for j in (i + 1)..k {
                        if dot3(v, normals[i]) < -tol || dot3(v, normals[j]) < -tol {
                            v = project_velocity_to_two_plane_cone(v, normals[i], normals[j]);
                        }
                    }
                }
                let min_after = (0..k)
                    .map(|i| dot3(v, normals[i]))
                    .fold(f64::INFINITY, f64::min);
                if min_after >= -tol {
                    return v;
                }
            }
            // Infeasible enclosing corner (cone collapses to `{0}`): stop passively.
            [0.0; 3]
        }
    }
}

fn finalize_receipt(
    bodies_evaluated: usize,
    leaves_swept: usize,
    outcomes: &[BodyRecoveryOutcome],
    corner_clamps: usize,
    panel_pushes: usize,
    obstacle_clamps: usize,
) -> ThinSheetRecoveryReceipt {
    let mut recoveries = 0usize;
    let mut bodies_woken = 0usize;
    let mut total_kinetic_delta_j = 0.0_f64;
    let mut total_potential_delta_j = 0.0_f64;

    let mut h = DomainHasher::new("frankensim.thin_sheet_recovery.receipt.v1");
    h.update(&(bodies_evaluated as u64).to_le_bytes());
    h.update(&(leaves_swept as u64).to_le_bytes());
    h.update(&(corner_clamps as u64).to_le_bytes());
    h.update(&(panel_pushes as u64).to_le_bytes());
    h.update(&(obstacle_clamps as u64).to_le_bytes());
    h.update(&(outcomes.len() as u64).to_le_bytes());

    for o in outcomes {
        if o.recovered {
            recoveries += 1;
            total_kinetic_delta_j += o.kinetic_delta_j;
            total_potential_delta_j += o.potential_delta_j;
        }
        if o.woke_from_sleep {
            bodies_woken += 1;
        }
        h.update(&(o.body_idx as u64).to_le_bytes());
        let flags: u8 = u8::from(o.recovered)
            | (u8::from(o.woke_from_sleep) << 1)
            | (u8::from(o.corner_clamped) << 2)
            | (u8::from(o.pushed_by_panel) << 3)
            | (u8::from(o.clamped_by_static_obstacle) << 4);
        h.update(&[flags]);
        for c in o.position_correction_m {
            h.update(&canonical_f64_bits(c).to_le_bytes());
        }
        for c in o.velocity_correction_m_s {
            h.update(&canonical_f64_bits(c).to_le_bytes());
        }
        h.update(&canonical_f64_bits(o.kinetic_delta_j).to_le_bytes());
        h.update(&canonical_f64_bits(o.potential_delta_j).to_le_bytes());
    }
    h.update(&canonical_f64_bits(total_kinetic_delta_j).to_le_bytes());
    h.update(&canonical_f64_bits(total_potential_delta_j).to_le_bytes());

    ThinSheetRecoveryReceipt {
        bodies_evaluated,
        leaves_swept,
        recoveries,
        corner_clamps,
        panel_pushes,
        obstacle_clamps,
        bodies_woken,
        total_kinetic_delta_j,
        total_potential_delta_j,
        authority: NumericalKind::Estimate,
        receipt_digest: h.finalize(),
    }
}

fn interpolate_panel_pose(
    start: &ColliderPose,
    end: &ColliderPose,
    rel_axis: [f64; 3],
    rel_angle: f64,
    t: f64,
) -> ColliderPose {
    let pos = lerp3(start.position, end.position, t);
    let rot = if rel_angle <= 1.0e-12 {
        start.rotation
    } else {
        mat3_mul(start.rotation, axis_angle_to_rot3(rel_axis, rel_angle * t))
    };
    ColliderPose {
        position: pos,
        rotation: rot,
    }
}

fn transform_aabb(local: &Aabb, pose: &ColliderPose) -> Aabb {
    let c = [
        0.5 * (local.min.x + local.max.x),
        0.5 * (local.min.y + local.max.y),
        0.5 * (local.min.z + local.max.z),
    ];
    let h = [
        0.5 * (local.max.x - local.min.x).max(0.0),
        0.5 * (local.max.y - local.min.y).max(0.0),
        0.5 * (local.max.z - local.min.z).max(0.0),
    ];
    let wc = pose.transform_point(c);
    let mut wh = [0.0; 3];
    for r in 0..3 {
        wh[r] = pose.rotation[r][0].abs() * h[0]
            + pose.rotation[r][1].abs() * h[1]
            + pose.rotation[r][2].abs() * h[2];
    }
    Aabb::new(
        Point3::new(wc[0] - wh[0], wc[1] - wh[1], wc[2] - wh[2]),
        Point3::new(wc[0] + wh[0], wc[1] + wh[1], wc[2] + wh[2]),
    )
}

fn aabb_max_origin_radius(b: &Aabb) -> f64 {
    let mx = b.min.x.abs().max(b.max.x.abs());
    let my = b.min.y.abs().max(b.max.y.abs());
    let mz = b.min.z.abs().max(b.max.z.abs());
    det_sqrt(mx * mx + my * my + mz * mz)
}

#[inline]
fn aabb_overlaps(a: &Aabb, b: &Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

#[inline]
fn aabb_center_axis(b: &Aabb, axis: usize) -> f64 {
    match axis {
        0 => 0.5 * (b.min.x + b.max.x),
        1 => 0.5 * (b.min.y + b.max.y),
        _ => 0.5 * (b.min.z + b.max.z),
    }
}

#[inline]
fn canonical_f64_bits(x: f64) -> u64 {
    if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() }
}

#[inline]
fn vec3_finite(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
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
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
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
fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    if !vec3_finite(a) {
        return None;
    }
    let s = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if s == 0.0 {
        return None;
    }
    let u = [a[0] / s, a[1] / s, a[2] / s];
    let inv = 1.0 / det_sqrt(dot3(u, u));
    let out = [u[0] * inv, u[1] * inv, u[2] * inv];
    if vec3_finite(out) { Some(out) } else { None }
}

#[inline]
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

#[inline]
fn mat3_transpose_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn mat3_transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

#[inline]
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat3_is_orthonormal(m: [[f64; 3]; 3]) -> bool {
    for r in 0..3 {
        if !vec3_finite(m[r]) {
            return false;
        }
        if (dot3(m[r], m[r]) - 1.0).abs() > 1.0e-5 {
            return false;
        }
        for c in (r + 1)..3 {
            if dot3(m[r], m[c]).abs() > 1.0e-5 {
                return false;
            }
        }
    }
    let det = dot3(m[0], cross3(m[1], m[2]));
    (det - 1.0).abs() <= 1.0e-5
}

fn rot3_to_axis_angle(r: [[f64; 3]; 3]) -> ([f64; 3], f64) {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let cos_a = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    let angle = det_acos(cos_a);
    if angle <= 1.0e-12 {
        return ([0.0, 0.0, 1.0], 0.0);
    }
    let raw = [
        r[2][1] - r[1][2],
        r[0][2] - r[2][0],
        r[1][0] - r[0][1],
    ];
    if let Some(axis) = normalize3(raw) {
        return (axis, angle);
    }
    // Near 180-degree rotation fallback: extract dominant column of `(R + I) / 2`.
    let d0 = (r[0][0] + 1.0).max(0.0);
    let d1 = (r[1][1] + 1.0).max(0.0);
    let d2 = (r[2][2] + 1.0).max(0.0);
    let col = if d0 >= d1 && d0 >= d2 {
        [r[0][0] + 1.0, r[1][0], r[2][0]]
    } else if d1 >= d2 {
        [r[0][1], r[1][1] + 1.0, r[2][1]]
    } else {
        [r[0][2], r[1][2], r[2][2] + 1.0]
    };
    let axis = normalize3(col).unwrap_or([0.0, 0.0, 1.0]);
    (axis, angle)
}

fn axis_angle_to_rot3(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = det_sin_cos(angle);
    let t = 1.0 - c;
    let [x, y, z] = axis;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}
