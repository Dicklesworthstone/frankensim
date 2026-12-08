//! fs-scene — the static environment a robot experiment moves through.
//!
//! # Why this crate exists
//!
//! Every robot experiment in this workspace had its own private notion of
//! "the world": the walking owner carried a `Vec<ObstacleBox>` and a bespoke
//! sphere/box test, the manipulation owner carried exactly one axis-aligned
//! keep-out box, and the surfaces the robots actually stand and work on — the
//! floor, the table — were not represented in any physics at all. They existed
//! only as meshes in the renderer.
//!
//! That gap is not academic. A renderer is free to draw a foundation slab, or
//! a work surface, wherever it likes; nothing checks it against the robot. The
//! failure mode is a robot standing *inside* the floor, which no collision
//! guard can catch because the floor was never a body.
//!
//! This crate is the shared answer. It owns:
//!
//! - [`SceneBody`], the geometry an environment is made of (yawed boxes,
//!   half-spaces, and any of the six analytic primitives — plane, sphere,
//!   capsule, ellipsoid, cylinder, box — at a full `SO(3)` pose);
//! - [`BodyRole`], the distinction between a body nothing may enter
//!   ([`BodyRole::KeepOut`]) and a surface things may rest on but not sink
//!   through ([`BodyRole::Support`]);
//! - [`StaticScene`], a validated collection of them;
//! - exact interpenetration queries for the primitive shapes, plus a
//!   [`ConvexSupportMap`](fs_query::ConvexSupportMap) bridge so an
//!   arbitrary convex collider can be handed to `fs-query`'s certified
//!   separation machinery.
//!
//! It knows nothing about any particular robot. A walking humanoid, a fixed
//! arm, and a mobile base all describe their colliders the same way and get
//! the same guarantee.
//!
//! # What "support" means
//!
//! A keep-out body is simple: any overlap is a violation. A support body is
//! not, because standing on the floor *requires* touching it, and compliant
//! contact models legitimately indent a few millimetres. So a support body
//! reports a violation only past a declared skin depth. That is what makes
//! "the robot is 27 cm inside the floor" a detectable, refusable state while
//! "the foot is 3 mm into the floor" is normal contact.
//!
//! # Determinism
//!
//! Every query here is a closed-form arithmetic evaluation over the body list
//! in declaration order. No iteration counts, no tolerances beyond the caller's
//! declared skin, no allocation in the hot path.

#![forbid(unsafe_code)]

/// Spatial BVH acceleration with covariance-aligned framing for [`StaticScene`].
pub mod bvh;

pub use bvh::{
    IndexedScene, SCENE_AAMM_EPS, SceneBvh, SceneBvhNode, SceneFrame, body_bounds_in_frame,
};
pub use fs_query::ray_batch::{
    CameraProjection, CameraSpec, MAX_GEOM_GROUPS, MultiRayOptions, MultiRayOutput,
    MultiRayWorkspace, OpticalDropoutMode, OpticalSurfaceClass, OpticalSurfaceProperties,
    OutputAllocFingerprint, RAY_MISS_DISTANCE, RayBatchError, RayDataFieldMask, RayGeom,
    RayGeomHit, RayGeomShape, RayOpticalFlag, RayOpticalPolicy, SensorOpticalConfig,
    WorkspaceAllocFingerprint,
};

use fs_geom::{Point3, Vec3 as GeomVec3};
use fs_query::ConvexOrientedBox;
use fs_query::primitives::{
    ColliderPose, ColliderShape, PosedPrimitive, PrimitiveError, PrimitiveSupportMap,
    make_contact_frame,
};
use fs_query::ray_batch as query_ray;

/// Failure to admit a scene body or a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneError {
    /// A supplied coordinate, extent, or radius was not finite.
    NonFinite {
        /// Which field failed admission.
        field: &'static str,
    },
    /// A box half-extent was not strictly positive, or a skin was negative.
    NonPositive {
        /// Which field failed admission.
        field: &'static str,
    },
    /// A half-space normal was not usable as a direction.
    DegenerateNormal,
    /// A primitive body's shape or `SO(3)` pose was refused.
    Primitive(PrimitiveError),
    /// A body index exceeded the current scene length.
    BodyIndexOutOfBounds {
        /// Supplied zero-based body index.
        index: usize,
        /// Current number of admitted bodies in the scene.
        len: usize,
    },
    /// A geom group index was `>= MAX_GEOM_GROUPS` (32).
    InvalidGeomGroup {
        /// Rejected geom group index.
        group: u8,
    },
    /// Card-backed optical surface properties failed bounds or energy-conservation checks.
    InvalidOpticalProperties {
        /// Human-readable cause.
        reason: &'static str,
    },
}

impl core::fmt::Display for SceneError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFinite { field } => write!(f, "scene field `{field}` is not finite"),
            Self::NonPositive { field } => {
                write!(f, "scene field `{field}` must be strictly positive")
            }
            Self::DegenerateNormal => write!(f, "half-space normal has no direction"),
            Self::Primitive(e) => write!(f, "scene primitive refused: {e}"),
            Self::BodyIndexOutOfBounds { index, len } => {
                write!(f, "scene body index {index} out of bounds for length {len}")
            }
            Self::InvalidGeomGroup { group } => write!(
                f,
                "scene geom group {group} exceeds maximum {}",
                MAX_GEOM_GROUPS - 1
            ),
            Self::InvalidOpticalProperties { reason } => {
                write!(f, "scene optical properties refused: {reason}")
            }
        }
    }
}

impl core::error::Error for SceneError {}

/// What a body means for the things that touch it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyRole {
    /// Solid: no collider may overlap it at all. Walls, furniture, a cabinet.
    KeepOut,
    /// A surface things rest on. Contact is expected; sinking past the
    /// caller's skin depth is a violation. Floors, table tops, the ground.
    Support,
}

/// One piece of static environment geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SceneBody {
    /// A box, yawed about the world +Z axis.
    Box {
        /// Box centre in world coordinates \[m\].
        center_m: [f64; 3],
        /// Half extents along the box's own axes before yaw \[m\].
        half_extents_m: [f64; 3],
        /// Rotation about world +Z \[rad\].
        yaw_rad: f64,
    },
    /// The solid half-space on the negative side of a plane.
    ///
    /// `normal_m` points OUT of the solid, into free space. A ground plane at
    /// `z = 0` is `normal_m = [0, 0, 1]`, `offset_m = 0`: everything below
    /// `z = 0` is solid.
    HalfSpace {
        /// Outward unit normal (normalised on admission).
        normal_m: [f64; 3],
        /// Signed plane offset along the normal \[m\].
        offset_m: f64,
    },
    /// Any analytic primitive at a full `SO(3)` pose. A
    /// [`ColliderShape::Plane`] is the solid half-space below the local
    /// `z = 0` plane (normal = local `+z`).
    Primitive {
        /// The shape in its local frame (sizes in metres).
        shape: ColliderShape,
        /// Local-to-world rigid pose (orthonormal, `det = +1`).
        pose: ColliderPose,
    },
}

impl SceneBody {
    /// A ground plane at height `height_m`, solid below it.
    #[must_use]
    pub const fn ground_plane(height_m: f64) -> Self {
        Self::HalfSpace {
            normal_m: [0.0, 0.0, 1.0],
            offset_m: height_m,
        }
    }

    /// A primitive body (admitted when pushed into a scene).
    #[must_use]
    pub const fn primitive(shape: ColliderShape, pose: ColliderPose) -> Self {
        Self::Primitive { shape, pose }
    }

    /// A primitive body at `center_m` rotated by an `fs-ga` quaternion
    /// (normalized here; any nonzero finite norm is accepted).
    ///
    /// # Errors
    /// [`SceneError::Primitive`] for a refused shape or pose.
    pub fn primitive_from_quat(
        shape: ColliderShape,
        center_m: [f64; 3],
        rotation: fs_ga::Quat,
    ) -> Result<Self, SceneError> {
        let pose = ColliderPose::from_quaternion(
            center_m,
            [rotation.w, rotation.x, rotation.y, rotation.z],
        )
        .map_err(SceneError::Primitive)?;
        let body = Self::Primitive { shape, pose };
        body.validate()
    }

    /// A primitive body at an `fs-ga` rigid motion (`SE(3)`).
    ///
    /// # Errors
    /// [`SceneError::Primitive`] for a refused shape or pose.
    pub fn primitive_from_se3(
        shape: ColliderShape,
        motion: fs_ga::Se3,
    ) -> Result<Self, SceneError> {
        let t = motion.translation();
        Self::primitive_from_quat(shape, [t.x, t.y, t.z], *motion.rotation().as_quat())
    }

    /// This body as a shape at a pose, for the shared primitive narrowphase
    /// (`fs-contact::primitives`): a yawed box becomes a box rotated about
    /// `+z`, a half-space a plane whose local `+z` is the outward normal.
    /// A half-space whose normal was never normalized by admission is
    /// normalized here; a zero normal yields a plane with normal `+z`.
    #[must_use]
    pub fn collider(&self) -> (ColliderShape, ColliderPose) {
        match *self {
            Self::Box {
                center_m,
                half_extents_m,
                yaw_rad,
            } => {
                let (s, c) = yaw_rad.sin_cos();
                (
                    ColliderShape::Box {
                        half_extents: half_extents_m,
                    },
                    ColliderPose {
                        position: center_m,
                        rotation: [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
                    },
                )
            }
            Self::HalfSpace { normal_m, offset_m } => {
                let frame = make_contact_frame(normal_m, None).unwrap_or([
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ]);
                let [n, t1, t2] = frame;
                (
                    ColliderShape::Plane,
                    ColliderPose {
                        position: [n[0] * offset_m, n[1] * offset_m, n[2] * offset_m],
                        rotation: [
                            [t1[0], t2[0], n[0]],
                            [t1[1], t2[1], n[1]],
                            [t1[2], t2[2], n[2]],
                        ],
                    },
                )
            }
            Self::Primitive { shape, pose } => (shape, pose),
        }
    }

    /// This body as a validated [`PosedPrimitive`].
    ///
    /// # Errors
    /// [`SceneError::Primitive`] when the shape or pose is refused.
    pub fn posed_primitive(&self) -> Result<PosedPrimitive, SceneError> {
        let (shape, pose) = self.collider();
        PosedPrimitive::new(shape, pose).map_err(SceneError::Primitive)
    }

    /// Signed distance from a world point to this body's boundary
    /// (positive outside the solid) \[m\].
    #[must_use]
    pub fn signed_distance_m(&self, point_m: &[f64; 3]) -> f64 {
        let (shape, pose) = self.collider();
        shape.signed_distance_local(pose.inverse_transform_point(*point_m))
    }

    fn validate(&self) -> Result<Self, SceneError> {
        match *self {
            Self::Primitive { shape, pose } => {
                shape.validate().map_err(SceneError::Primitive)?;
                pose.validate().map_err(SceneError::Primitive)?;
                Ok(*self)
            }
            Self::Box {
                center_m,
                half_extents_m,
                yaw_rad,
            } => {
                for value in center_m {
                    if !value.is_finite() {
                        return Err(SceneError::NonFinite { field: "center_m" });
                    }
                }
                for value in half_extents_m {
                    if !value.is_finite() {
                        return Err(SceneError::NonFinite {
                            field: "half_extents_m",
                        });
                    }
                    if value <= 0.0 {
                        return Err(SceneError::NonPositive {
                            field: "half_extents_m",
                        });
                    }
                }
                if !yaw_rad.is_finite() {
                    return Err(SceneError::NonFinite { field: "yaw_rad" });
                }
                Ok(*self)
            }
            Self::HalfSpace { normal_m, offset_m } => {
                for value in normal_m {
                    if !value.is_finite() {
                        return Err(SceneError::NonFinite { field: "normal_m" });
                    }
                }
                if !offset_m.is_finite() {
                    return Err(SceneError::NonFinite { field: "offset_m" });
                }
                let length = (normal_m[0] * normal_m[0]
                    + normal_m[1] * normal_m[1]
                    + normal_m[2] * normal_m[2])
                    .sqrt();
                if !(length > 1.0e-12) {
                    return Err(SceneError::DegenerateNormal);
                }
                Ok(Self::HalfSpace {
                    normal_m: [
                        normal_m[0] / length,
                        normal_m[1] / length,
                        normal_m[2] / length,
                    ],
                    offset_m,
                })
            }
        }
    }

    /// Depth by which a sphere of `radius_m` at `center_m` overlaps this body.
    ///
    /// Zero when the sphere is clear. Positive is real overlap, measured along
    /// the shortest exit. Exact closed form for both shapes: no iteration.
    #[must_use]
    pub fn sphere_overlap_depth(&self, center_m: &[f64; 3], radius_m: f64) -> f64 {
        match *self {
            Self::Box {
                center_m: box_center,
                half_extents_m: half,
                yaw_rad,
            } => {
                let (sin_yaw, cos_yaw) = yaw_rad.sin_cos();
                sphere_box_overlap_depth(center_m, radius_m, &box_center, &half, cos_yaw, sin_yaw)
            }
            Self::HalfSpace { normal_m, offset_m } => {
                let signed = normal_m[0] * center_m[0]
                    + normal_m[1] * center_m[1]
                    + normal_m[2] * center_m[2]
                    - offset_m;
                (radius_m - signed).max(0.0)
            }
            Self::Primitive { shape, pose } => {
                // Sphere-convex overlap is radius minus the centre's signed
                // distance: exact for every analytic primitive.
                (radius_m - shape.signed_distance_local(pose.inverse_transform_point(*center_m)))
                    .max(0.0)
            }
        }
    }

    /// Radius of a sphere centred on this body's own centre that contains it,
    /// or `None` for an unbounded body.
    #[must_use]
    pub fn bounding_radius_m(&self) -> Option<f64> {
        match *self {
            Self::Box { half_extents_m, .. } => Some(
                (half_extents_m[0] * half_extents_m[0]
                    + half_extents_m[1] * half_extents_m[1]
                    + half_extents_m[2] * half_extents_m[2])
                    .sqrt(),
            ),
            Self::HalfSpace { .. } => None,
            Self::Primitive { shape, .. } => shape.bounding_radius(),
        }
    }

    /// Centre of a bounded body, or `None` for an unbounded one.
    #[must_use]
    pub const fn center_m(&self) -> Option<[f64; 3]> {
        match *self {
            Self::Box { center_m, .. } => Some(center_m),
            Self::HalfSpace { .. }
            | Self::Primitive {
                shape: ColliderShape::Plane,
                ..
            } => None,
            Self::Primitive { pose, .. } => Some(pose.position),
        }
    }

    /// Convex support map for a bounded body, so an arbitrary convex collider
    /// can be tested against it with `fs-query`'s certified separation.
    ///
    /// Half-spaces are unbounded and have no support map; use
    /// [`Self::sphere_overlap_depth`] or a caller-side plane test for those.
    pub fn convex_support_map(&self) -> Option<ConvexOrientedBox> {
        match *self {
            Self::Box {
                center_m,
                half_extents_m,
                yaw_rad,
            } => {
                let (sin_yaw, cos_yaw) = yaw_rad.sin_cos();
                ConvexOrientedBox::new(
                    Point3::new(center_m[0], center_m[1], center_m[2]),
                    [
                        GeomVec3::new(cos_yaw, sin_yaw, 0.0),
                        GeomVec3::new(-sin_yaw, cos_yaw, 0.0),
                        GeomVec3::new(0.0, 0.0, 1.0),
                    ],
                    GeomVec3::new(half_extents_m[0], half_extents_m[1], half_extents_m[2]),
                )
                .ok()
            }
            Self::Primitive {
                shape: ColliderShape::Box { half_extents },
                pose,
            } => {
                let axis = |k: usize| {
                    GeomVec3::new(
                        pose.rotation[0][k],
                        pose.rotation[1][k],
                        pose.rotation[2][k],
                    )
                };
                ConvexOrientedBox::new(
                    Point3::new(pose.position[0], pose.position[1], pose.position[2]),
                    [axis(0), axis(1), axis(2)],
                    GeomVec3::new(half_extents[0], half_extents[1], half_extents[2]),
                )
                .ok()
            }
            Self::HalfSpace { .. } | Self::Primitive { .. } => None,
        }
    }

    /// Certified support map for ANY bounded body (yawed boxes included),
    /// so the general convex route can consume every analytic primitive.
    /// `None` for half-spaces, planes and refused geometry.
    #[must_use]
    pub fn primitive_support_map(&self) -> Option<PrimitiveSupportMap> {
        self.posed_primitive().ok()?.support_map()
    }

    /// Default physical optical surface class assigned when admitted via
    /// [`StaticScene::push`] ([`OpticalSurfaceClass::Diffuse`]).
    #[inline]
    #[must_use]
    pub const fn default_optical_class(&self) -> OpticalSurfaceClass {
        OpticalSurfaceClass::Diffuse
    }
}

/// Sphere-versus-yawed-box overlap depth with the box's yaw trig supplied by
/// the caller, so a loop over many spheres against one box computes it once.
#[inline]
#[must_use]
pub fn sphere_box_overlap_depth(
    center_m: &[f64; 3],
    radius_m: f64,
    box_center_m: &[f64; 3],
    half_extents_m: &[f64; 3],
    cos_yaw: f64,
    sin_yaw: f64,
) -> f64 {
    let dx = center_m[0] - box_center_m[0];
    let dy = center_m[1] - box_center_m[1];
    let dz = center_m[2] - box_center_m[2];
    // World -> box frame: rotate by -yaw about Z.
    let lx = cos_yaw * dx + sin_yaw * dy;
    let ly = -sin_yaw * dx + cos_yaw * dy;
    let lz = dz;
    let qx = lx.clamp(-half_extents_m[0], half_extents_m[0]);
    let qy = ly.clamp(-half_extents_m[1], half_extents_m[1]);
    let qz = lz.clamp(-half_extents_m[2], half_extents_m[2]);
    let ddx = lx - qx;
    let ddy = ly - qy;
    let ddz = lz - qz;
    let outside_sq = ddx * ddx + ddy * ddy + ddz * ddz;
    if outside_sq > 0.0 {
        // Centre outside the solid: overlap iff the radius reaches the surface.
        (radius_m - outside_sq.sqrt()).max(0.0)
    } else {
        // Centre inside the solid: depth is the radius plus the distance to
        // the nearest face.
        let face = (half_extents_m[0] - lx.abs())
            .min((half_extents_m[1] - ly.abs()).min(half_extents_m[2] - lz.abs()));
        radius_m + face
    }
}

/// One admitted body plus what it means, how far things may sink into it, and
/// its physical optical hazard classification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneEntry {
    /// The geometry.
    pub body: SceneBody,
    /// Keep-out or support.
    pub role: BodyRole,
    /// Overlap tolerated before it counts as a violation \[m\]. Keep-out
    /// bodies normally use a small positive skin so grazing contact does not
    /// fire; support bodies use the contact model's expected indentation.
    pub skin_m: f64,
    /// Optical surface class for `SensorPhysical` rangefinder/LiDAR queries
    /// (defaults to [`OpticalSurfaceClass::Diffuse`]).
    pub optical_class: OpticalSurfaceClass,
    /// Card-backed optical reflectance / transmittance / scattering properties.
    pub optical_properties: OpticalSurfaceProperties,
    /// Geom group index in `0..MAX_GEOM_GROUPS` (defaults to `0`).
    pub geom_group: u8,
}

impl SceneEntry {
    /// Convert this static scene entry into an `fs-query` [`RayGeom`] with
    /// `body_id = body_index` and `is_static = true`.
    #[inline]
    #[must_use]
    pub fn to_ray_geom(&self, body_index: usize) -> RayGeom<'static> {
        let (shape, pose) = self.body.collider();
        let body_id = u32::try_from(body_index).unwrap_or(u32::MAX);
        RayGeom::primitive(shape, pose)
            .with_body(body_id, true)
            .with_group(self.geom_group)
            .with_optical_class(self.optical_class)
            .with_optical_properties(self.optical_properties)
    }
}

/// A violation of the environment: what was hit, and by how much.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScenePenetration {
    /// Index of the offending body in the scene's declaration order.
    pub body_index: usize,
    /// Overlap depth \[m\], always greater than that body's skin.
    pub depth_m: f64,
    /// Depth in excess of the body's skin \[m\].
    pub excess_m: f64,
    /// What kind of body it was.
    pub role: BodyRole,
    /// Index of the offending collider in the caller's slice.
    pub collider_index: usize,
}

/// A scene body with its per-body constants hoisted out of the query loop.
///
/// A scan over many colliders against many bodies otherwise recomputes each
/// box's yaw trigonometry and bounding radius once per PAIR. Preparing the
/// scene once per rollout turns that into once per body, and adds a
/// bounding-sphere reject that skips the exact test for distant pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedBody {
    /// The admitted geometry.
    pub body: SceneBody,
    /// Keep-out or support.
    pub role: BodyRole,
    /// Overlap tolerated before it counts as a violation \[m\].
    pub skin_m: f64,
    /// Optical surface class for physical LiDAR/depth-camera ray queries.
    pub optical_class: OpticalSurfaceClass,
    /// Card-backed optical surface properties.
    pub optical_properties: OpticalSurfaceProperties,
    /// Geom group index in `0..MAX_GEOM_GROUPS`.
    pub geom_group: u8,
    cos_yaw: f64,
    sin_yaw: f64,
    center_m: [f64; 3],
    bounding_radius_m: f64,
    bounded: bool,
}

impl PreparedBody {
    pub(crate) fn new(entry: &SceneEntry) -> Self {
        let (cos_yaw, sin_yaw) = match entry.body {
            SceneBody::Box { yaw_rad, .. } => {
                let (s, c) = yaw_rad.sin_cos();
                (c, s)
            }
            SceneBody::HalfSpace { .. } | SceneBody::Primitive { .. } => (1.0, 0.0),
        };
        Self {
            body: entry.body,
            role: entry.role,
            skin_m: entry.skin_m,
            optical_class: entry.optical_class,
            optical_properties: entry.optical_properties,
            geom_group: entry.geom_group,
            cos_yaw,
            sin_yaw,
            center_m: entry.body.center_m().unwrap_or([0.0; 3]),
            bounding_radius_m: entry.body.bounding_radius_m().unwrap_or(0.0),
            bounded: entry.body.center_m().is_some(),
        }
    }

    /// Cheap conservative reject: `false` guarantees the sphere cannot breach
    /// this body's skin, so the exact test can be skipped. Never rejects a
    /// pair that could violate.
    #[inline]
    #[must_use]
    pub fn may_breach(&self, center_m: &[f64; 3], radius_m: f64) -> bool {
        if !self.bounded {
            return true;
        }
        let dx = center_m[0] - self.center_m[0];
        let dy = center_m[1] - self.center_m[1];
        let dz = center_m[2] - self.center_m[2];
        let reach = self.bounding_radius_m + radius_m;
        dx * dx + dy * dy + dz * dz <= reach * reach
    }

    /// Overlap depth, with the body's trigonometry already resolved.
    #[inline]
    #[must_use]
    pub fn sphere_overlap_depth(&self, center_m: &[f64; 3], radius_m: f64) -> f64 {
        match self.body {
            SceneBody::Box {
                center_m: box_center,
                half_extents_m: half,
                ..
            } => sphere_box_overlap_depth(
                center_m,
                radius_m,
                &box_center,
                &half,
                self.cos_yaw,
                self.sin_yaw,
            ),
            SceneBody::HalfSpace { .. } | SceneBody::Primitive { .. } => {
                self.body.sphere_overlap_depth(center_m, radius_m)
            }
        }
    }
}

/// A validated static environment, indexed by a [`SceneBvh`] for sublinear queries.
#[derive(Clone, Debug, Default)]
pub struct StaticScene {
    entries: Vec<SceneEntry>,
    bvh: SceneBvh,
}

impl PartialEq for StaticScene {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl StaticScene {
    /// An empty environment.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            bvh: SceneBvh::empty(),
        }
    }

    /// Admit one body with default [`OpticalSurfaceClass::Diffuse`] and geom
    /// group `0`, indexing it into the scene BVH. Returns its index.
    pub fn push(
        &mut self,
        body: SceneBody,
        role: BodyRole,
        skin_m: f64,
    ) -> Result<usize, SceneError> {
        self.push_optical_card(
            body,
            role,
            skin_m,
            OpticalSurfaceClass::Diffuse,
            OpticalSurfaceProperties::for_class(OpticalSurfaceClass::Diffuse),
            0,
        )
    }

    /// Admit one body tagged with an [`OpticalSurfaceClass`] (using nominal
    /// reference properties for that class) and geom group `0`.
    pub fn push_optical(
        &mut self,
        body: SceneBody,
        role: BodyRole,
        skin_m: f64,
        optical_class: OpticalSurfaceClass,
    ) -> Result<usize, SceneError> {
        self.push_optical_card(
            body,
            role,
            skin_m,
            optical_class,
            OpticalSurfaceProperties::for_class(optical_class),
            0,
        )
    }

    /// Admit one body with explicit [`OpticalSurfaceClass`], card-backed
    /// [`OpticalSurfaceProperties`], and `geom_group` in `0..MAX_GEOM_GROUPS`.
    pub fn push_optical_card(
        &mut self,
        body: SceneBody,
        role: BodyRole,
        skin_m: f64,
        optical_class: OpticalSurfaceClass,
        optical_properties: OpticalSurfaceProperties,
        geom_group: u8,
    ) -> Result<usize, SceneError> {
        if !skin_m.is_finite() {
            return Err(SceneError::NonFinite { field: "skin_m" });
        }
        if skin_m < 0.0 {
            return Err(SceneError::NonPositive { field: "skin_m" });
        }
        if geom_group >= MAX_GEOM_GROUPS {
            return Err(SceneError::InvalidGeomGroup { group: geom_group });
        }
        if let Err(RayBatchError::InvalidOpticalProperties { reason }) =
            optical_properties.validate()
        {
            return Err(SceneError::InvalidOpticalProperties { reason });
        }
        let body = body.validate()?;
        let index = self.entries.len();
        let entry = SceneEntry {
            body,
            role,
            skin_m,
            optical_class,
            optical_properties,
            geom_group,
        };
        self.entries.push(entry);
        self.bvh.insert(index, &entry);
        Ok(index)
    }

    /// Update the [`OpticalSurfaceClass`] (and reset its properties to that
    /// class's nominal defaults) on an existing scene body.
    pub fn set_optical_class(
        &mut self,
        body_index: usize,
        optical_class: OpticalSurfaceClass,
    ) -> Result<(), SceneError> {
        let len = self.entries.len();
        let entry = self
            .entries
            .get_mut(body_index)
            .ok_or(SceneError::BodyIndexOutOfBounds {
                index: body_index,
                len,
            })?;
        entry.optical_class = optical_class;
        entry.optical_properties = OpticalSurfaceProperties::for_class(optical_class);
        Ok(())
    }

    /// Override card-backed [`OpticalSurfaceProperties`] on an existing scene body.
    pub fn set_optical_properties(
        &mut self,
        body_index: usize,
        optical_properties: OpticalSurfaceProperties,
    ) -> Result<(), SceneError> {
        if let Err(RayBatchError::InvalidOpticalProperties { reason }) =
            optical_properties.validate()
        {
            return Err(SceneError::InvalidOpticalProperties { reason });
        }
        let len = self.entries.len();
        let entry = self
            .entries
            .get_mut(body_index)
            .ok_or(SceneError::BodyIndexOutOfBounds {
                index: body_index,
                len,
            })?;
        entry.optical_properties = optical_properties;
        Ok(())
    }

    /// Update the `geom_group` (`0..MAX_GEOM_GROUPS`) of an existing scene body.
    pub fn set_geom_group(&mut self, body_index: usize, geom_group: u8) -> Result<(), SceneError> {
        if geom_group >= MAX_GEOM_GROUPS {
            return Err(SceneError::InvalidGeomGroup { group: geom_group });
        }
        let len = self.entries.len();
        let entry = self
            .entries
            .get_mut(body_index)
            .ok_or(SceneError::BodyIndexOutOfBounds {
                index: body_index,
                len,
            })?;
        entry.geom_group = geom_group;
        Ok(())
    }

    /// Read the [`OpticalSurfaceClass`] of body `body_index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn optical_class(&self, body_index: usize) -> Option<OpticalSurfaceClass> {
        self.entries.get(body_index).map(|e| e.optical_class)
    }

    /// Read the card-backed [`OpticalSurfaceProperties`] of body `body_index`.
    #[inline]
    #[must_use]
    pub fn optical_properties(&self, body_index: usize) -> Option<OpticalSurfaceProperties> {
        self.entries.get(body_index).map(|e| e.optical_properties)
    }

    /// Read the `geom_group` of body `body_index`.
    #[inline]
    #[must_use]
    pub fn geom_group(&self, body_index: usize) -> Option<u8> {
        self.entries.get(body_index).map(|e| e.geom_group)
    }

    /// Rebuild the internal [`SceneBvh`] using a covariance-aligned shifted frame
    /// and top-down SAH binary splits (ideal for diagonal corridors and static
    /// interior archetypes after bulk `push()`).
    pub fn rebuild_index(&mut self) {
        self.bvh = SceneBvh::build_covariance_aligned(&self.entries);
    }

    /// Borrow the scene's acceleration structure.
    #[inline]
    #[must_use]
    pub const fn bvh(&self) -> &SceneBvh {
        &self.bvh
    }

    /// Admitted bodies, in declaration order.
    #[must_use]
    pub fn entries(&self) -> &[SceneEntry] {
        &self.entries
    }

    /// How many bodies the environment holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the environment is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Deepest violation over every (collider, body) pair, or `None` when
    /// every collider is within every body's declared skin.
    ///
    /// Uses the internal [`SceneBvh`] with zero heap allocations while
    /// preserving identical depth values and declaration-order / collider-order
    /// tie breaking relative to an exhaustive `O(N)` scan.
    ///
    /// `colliders` are (centre, radius) spheres. This is the query a robot
    /// rollout runs per step: pass the body's collider set and refuse the step
    /// if it returns `Some`.
    #[must_use]
    pub fn deepest_sphere_penetration(
        &self,
        colliders: &[([f64; 3], f64)],
    ) -> Option<ScenePenetration> {
        if self.entries.is_empty() || colliders.is_empty() {
            return None;
        }
        let mut worst: Option<ScenePenetration> = None;
        for (collider_index, (center, radius)) in colliders.iter().enumerate() {
            self.bvh.visit_sphere(*center, *radius, true, |body_index| {
                let entry = &self.entries[body_index];
                let depth = entry.body.sphere_overlap_depth(center, *radius);
                if depth <= entry.skin_m {
                    return;
                }
                let excess = depth - entry.skin_m;
                if bvh::is_better_penetration(worst, excess, body_index, collider_index) {
                    worst = Some(ScenePenetration {
                        body_index,
                        depth_m: depth,
                        excess_m: excess,
                        role: entry.role,
                        collider_index,
                    });
                }
            });
        }
        worst
    }

    /// Populate `out` with every violation (`depth > skin_m`) across
    /// `(body, collider)` pairs, sorted canonically by `(body_index, collider_index)`.
    /// Zero heap allocations once `out` has capacity.
    pub fn all_sphere_penetrations_into(
        &self,
        colliders: &[([f64; 3], f64)],
        out: &mut Vec<ScenePenetration>,
    ) {
        out.clear();
        if self.entries.is_empty() || colliders.is_empty() {
            return;
        }
        for (collider_index, (center, radius)) in colliders.iter().enumerate() {
            self.bvh.visit_sphere(*center, *radius, true, |body_index| {
                let entry = &self.entries[body_index];
                let depth = entry.body.sphere_overlap_depth(center, *radius);
                if depth <= entry.skin_m {
                    return;
                }
                out.push(ScenePenetration {
                    body_index,
                    depth_m: depth,
                    excess_m: depth - entry.skin_m,
                    role: entry.role,
                    collider_index,
                });
            });
        }
        out.sort_unstable_by_key(|p| (p.body_index, p.collider_index));
    }

    /// Populate `out` with declaration-order candidate body indices whose tightened
    /// bounds overlap `(center_m, radius_m)` (including flush contacts and all
    /// unbounded half-spaces/planes). Zero heap allocations once `out` has capacity.
    pub fn query_sphere_candidates(
        &self,
        center_m: [f64; 3],
        radius_m: f64,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        self.bvh
            .visit_sphere(center_m, radius_m, false, |idx| out.push(idx));
        out.sort_unstable();
    }

    /// Populate `out` with declaration-order candidate body indices whose tightened
    /// bounds overlap the closed world AABB `[min_m, max_m]` (including all
    /// unbounded half-spaces/planes). Zero heap allocations once `out` has capacity.
    pub fn query_aabb_candidates(
        &self,
        min_m: [f64; 3],
        max_m: [f64; 3],
        out: &mut Vec<usize>,
    ) {
        out.clear();
        self.bvh.visit_aabb(min_m, max_m, |idx| out.push(idx));
        out.sort_unstable();
    }

    /// The scene with per-body constants hoisted, for a hot scan loop.
    #[must_use]
    pub fn prepare(&self) -> Vec<PreparedBody> {
        self.entries.iter().map(PreparedBody::new).collect()
    }

    /// The scene with both hoisted per-body constants and a covariance-aligned
    /// top-down SAH [`SceneBvh`], for the lowest-latency rollout queries.
    #[must_use]
    pub fn prepare_indexed(&self) -> IndexedScene {
        IndexedScene::from_entries(&self.entries)
    }

    /// Populate `out` with [`RayGeom`] descriptors matching `self.entries()` in
    /// declaration order. Zero heap allocations once `out` has capacity `>= self.len()`.
    pub fn prepare_ray_geoms_into(&self, out: &mut Vec<RayGeom<'static>>) {
        out.clear();
        if out.capacity() < self.entries.len() {
            out.reserve(self.entries.len());
        }
        for (idx, entry) in self.entries.iter().enumerate() {
            out.push(entry.to_ray_geom(idx));
        }
    }

    /// Cast a shared-origin ray batch against this scene with spherical `[az, el]`
    /// bounding-angle culling and configured [`RayOpticalPolicy`], reusing caller
    /// scratch buffers for **zero warm heap allocations**.
    pub fn multi_ray_into(
        &self,
        origin: [f64; 3],
        directions: &[[f64; 3]],
        options: &MultiRayOptions,
        workspace: &mut SceneRayWorkspace,
        out: &mut MultiRayOutput,
    ) -> Result<(), RayBatchError> {
        self.prepare_ray_geoms_into(&mut workspace.geoms);
        query_ray::multi_ray(
            &workspace.geoms,
            origin,
            directions,
            options,
            &mut workspace.ray,
            out,
        )
    }

    /// Convenience allocating wrapper around [`Self::multi_ray_into`].
    pub fn multi_ray(
        &self,
        origin: [f64; 3],
        directions: &[[f64; 3]],
        options: &MultiRayOptions,
    ) -> Result<MultiRayOutput, RayBatchError> {
        let mut workspace = SceneRayWorkspace::with_capacity(self.entries.len());
        let mut out = MultiRayOutput::with_capacity(directions.len(), options.field_mask);
        self.multi_ray_into(origin, directions, options, &mut workspace, &mut out)?;
        Ok(out)
    }

    /// Cast per-origin rays (e.g. orthographic camera bundles) against this scene,
    /// reusing caller scratch buffers for **zero warm heap allocations**.
    pub fn multi_ray_per_origin_into(
        &self,
        origins: &[[f64; 3]],
        directions: &[[f64; 3]],
        options: &MultiRayOptions,
        workspace: &mut SceneRayWorkspace,
        out: &mut MultiRayOutput,
    ) -> Result<(), RayBatchError> {
        self.prepare_ray_geoms_into(&mut workspace.geoms);
        query_ray::multi_ray_per_origin(
            &workspace.geoms,
            origins,
            directions,
            options,
            &mut workspace.ray,
            out,
        )
    }

    /// Unculled declaration-order reference ray batch against this scene (for
    /// exact bit-equality checks against [`Self::multi_ray_into`]).
    pub fn multi_ray_brute_force_into(
        &self,
        origin: [f64; 3],
        directions: &[[f64; 3]],
        options: &MultiRayOptions,
        workspace: &mut SceneRayWorkspace,
        out: &mut MultiRayOutput,
    ) -> Result<(), RayBatchError> {
        self.prepare_ray_geoms_into(&mut workspace.geoms);
        query_ray::multi_ray_brute_force(&workspace.geoms, origin, directions, options, out)
    }
}

/// Diagnostic allocation fingerprint for [`SceneRayWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneRayWorkspaceFingerprint {
    /// `(ptr, capacity)` of the flattened `RayGeom` scratch vector.
    pub geoms: (usize, usize),
    /// Allocation fingerprint of the inner [`MultiRayWorkspace`].
    pub ray: WorkspaceAllocFingerprint,
}

/// Caller-owned reusable scratch workspace for [`StaticScene::multi_ray_into`]
/// and [`StaticScene::multi_ray_per_origin_into`].
#[derive(Clone, Debug, Default)]
pub struct SceneRayWorkspace {
    geoms: Vec<RayGeom<'static>>,
    ray: MultiRayWorkspace,
}

impl SceneRayWorkspace {
    /// Pre-allocate scratch capacity for `max_bodies` static scene bodies.
    #[must_use]
    pub fn with_capacity(max_bodies: usize) -> Self {
        Self {
            geoms: Vec::with_capacity(max_bodies),
            ray: MultiRayWorkspace::with_capacity(max_bodies),
        }
    }

    /// Borrow the inner [`MultiRayWorkspace`] (e.g. to inspect `geom_bounds()`
    /// and `active_geom_count()` after a query).
    #[inline]
    #[must_use]
    pub const fn ray_workspace(&self) -> &MultiRayWorkspace {
        &self.ray
    }

    /// Allocation pointer/capacity snapshot for zero-allocation regression checks.
    #[inline]
    #[must_use]
    pub fn allocation_fingerprint(&self) -> SceneRayWorkspaceFingerprint {
        SceneRayWorkspaceFingerprint {
            geoms: (self.geoms.as_ptr() as usize, self.geoms.capacity()),
            ray: self.ray.allocation_fingerprint(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxed(center: [f64; 3], half: [f64; 3], yaw: f64) -> SceneBody {
        SceneBody::Box {
            center_m: center,
            half_extents_m: half,
            yaw_rad: yaw,
        }
    }

    #[test]
    fn a_sphere_clear_of_a_box_reports_no_overlap() {
        let body = boxed([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], 0.0);
        assert_eq!(body.sphere_overlap_depth(&[2.0, 0.0, 0.0], 0.25), 0.0);
        // Touching exactly: still zero, not a violation.
        assert!(body.sphere_overlap_depth(&[0.75, 0.0, 0.0], 0.25).abs() < 1e-12);
    }

    #[test]
    fn overlap_depth_is_the_shortest_exit_outside_and_inside() {
        let body = boxed([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], 0.0);
        // 0.1 m of the sphere is past the +x face.
        assert!((body.sphere_overlap_depth(&[0.65, 0.0, 0.0], 0.25) - 0.1).abs() < 1e-12);
        // Centre dead inside: radius plus the distance to the nearest face.
        assert!((body.sphere_overlap_depth(&[0.0, 0.0, 0.0], 0.25) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn yaw_rotates_the_box_and_the_query_follows_it() {
        let long = boxed([0.0, 0.0, 0.0], [1.0, 0.1, 0.5], 0.0);
        let turned = boxed(
            [0.0, 0.0, 0.0],
            [1.0, 0.1, 0.5],
            core::f64::consts::FRAC_PI_2,
        );
        // A point 0.5 m along +y clears the unrotated slab and hits the turned one.
        assert_eq!(long.sphere_overlap_depth(&[0.0, 0.5, 0.0], 0.05), 0.0);
        assert!(turned.sphere_overlap_depth(&[0.0, 0.5, 0.0], 0.05) > 0.0);
    }

    #[test]
    fn a_ground_plane_is_solid_below_its_height() {
        let ground = SceneBody::ground_plane(0.0).validate().expect("admits");
        // A sphere resting exactly on the surface just touches.
        assert!(ground.sphere_overlap_depth(&[0.0, 0.0, 0.25], 0.25).abs() < 1e-12);
        // Sunk 0.1 m.
        assert!((ground.sphere_overlap_depth(&[0.0, 0.0, 0.15], 0.25) - 0.1).abs() < 1e-12);
        // Well above it.
        assert_eq!(ground.sphere_overlap_depth(&[0.0, 0.0, 1.0], 0.25), 0.0);
    }

    #[test]
    fn a_support_skin_tolerates_contact_but_not_sinking() {
        let mut scene = StaticScene::new();
        scene
            .push(SceneBody::ground_plane(0.0), BodyRole::Support, 0.01)
            .expect("ground admits");
        // 3 mm of compliant indentation: normal contact.
        assert!(
            scene
                .deepest_sphere_penetration(&[([0.0, 0.0, 0.247], 0.25)])
                .is_none()
        );
        // 27 cm below the floor: the failure this crate exists to catch.
        let sunk = scene
            .deepest_sphere_penetration(&[([0.0, 0.0, -0.02], 0.25)])
            .expect("a body a quarter metre inside the floor is a violation");
        assert_eq!(sunk.role, BodyRole::Support);
        assert!((sunk.depth_m - 0.27).abs() < 1e-12);
        assert!((sunk.excess_m - 0.26).abs() < 1e-12);
        assert_eq!(sunk.collider_index, 0);
    }

    #[test]
    fn the_deepest_violation_wins_and_names_its_collider() {
        let mut scene = StaticScene::new();
        scene
            .push(
                boxed([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], 0.0),
                BodyRole::KeepOut,
                0.0,
            )
            .expect("box admits");
        scene
            .push(
                boxed([3.0, 0.0, 0.0], [0.5, 0.5, 0.5], 0.0),
                BodyRole::KeepOut,
                0.0,
            )
            .expect("box admits");
        let hit = scene
            .deepest_sphere_penetration(&[
                ([0.62, 0.0, 0.0], 0.1),  // 0.02 into body 0
                ([3.40, 0.0, 0.0], 0.25), // 0.35 into body 1
            ])
            .expect("both overlap");
        assert_eq!(hit.body_index, 1);
        assert_eq!(hit.collider_index, 1);
        assert!((hit.depth_m - 0.35).abs() < 1e-12);
    }

    #[test]
    fn the_broad_phase_reject_never_changes_an_answer() {
        let mut scene = StaticScene::new();
        for index in 0..40 {
            scene
                .push(
                    boxed(
                        [index as f64 * 0.5, 0.0, 0.0],
                        [0.2, 0.2, 0.2],
                        0.1 * index as f64,
                    ),
                    BodyRole::KeepOut,
                    0.0,
                )
                .expect("admits");
        }
        for step in 0..60 {
            let center = [step as f64 * 0.31, 0.05, 0.02];
            let collider = [(center, 0.15)];
            let fast = scene.deepest_sphere_penetration(&collider);
            // Exhaustive reference: same test with no reject.
            let mut reference: Option<ScenePenetration> = None;
            for (body_index, entry) in scene.entries().iter().enumerate() {
                let depth = entry.body.sphere_overlap_depth(&center, 0.15);
                if depth <= entry.skin_m {
                    continue;
                }
                let excess = depth - entry.skin_m;
                if reference.is_none_or(|c| excess > c.excess_m) {
                    reference = Some(ScenePenetration {
                        body_index,
                        depth_m: depth,
                        excess_m: excess,
                        role: entry.role,
                        collider_index: 0,
                    });
                }
            }
            assert_eq!(fast, reference, "step {step}");
        }
    }

    #[test]
    fn malformed_bodies_are_refused_by_name() {
        let mut scene = StaticScene::new();
        assert_eq!(
            scene.push(
                boxed([0.0; 3], [0.0, 0.1, 0.1], 0.0),
                BodyRole::KeepOut,
                0.0
            ),
            Err(SceneError::NonPositive {
                field: "half_extents_m"
            })
        );
        assert_eq!(
            scene.push(
                boxed([f64::NAN, 0.0, 0.0], [0.1; 3], 0.0),
                BodyRole::KeepOut,
                0.0
            ),
            Err(SceneError::NonFinite { field: "center_m" })
        );
        assert_eq!(
            scene.push(
                SceneBody::HalfSpace {
                    normal_m: [0.0; 3],
                    offset_m: 0.0
                },
                BodyRole::Support,
                0.0
            ),
            Err(SceneError::DegenerateNormal)
        );
        assert_eq!(
            scene.push(SceneBody::ground_plane(0.0), BodyRole::Support, -0.1),
            Err(SceneError::NonPositive { field: "skin_m" })
        );
        assert_eq!(
            scene.push(SceneBody::ground_plane(0.0), BodyRole::Support, f64::NAN),
            Err(SceneError::NonFinite { field: "skin_m" })
        );
        assert!(scene.is_empty(), "nothing malformed was admitted");
    }

    #[test]
    fn a_declared_normal_is_normalised_on_admission() {
        let mut scene = StaticScene::new();
        scene
            .push(
                SceneBody::HalfSpace {
                    normal_m: [0.0, 0.0, 5.0],
                    offset_m: 2.0,
                },
                BodyRole::Support,
                0.0,
            )
            .expect("admits");
        // Sunk 0.1 m below a surface at z = 2.
        let hit = scene
            .deepest_sphere_penetration(&[([0.0, 0.0, 2.15], 0.25)])
            .expect("violates");
        assert!((hit.depth_m - 0.1).abs() < 1e-12);
    }

    #[test]
    fn bounded_bodies_expose_a_convex_support_map_and_planes_do_not() {
        let scene_box = boxed([1.0, 2.0, 3.0], [0.4, 0.5, 0.6], 0.3);
        assert!(scene_box.convex_support_map().is_some());
        assert!(SceneBody::ground_plane(0.0).convex_support_map().is_none());
        assert!(SceneBody::ground_plane(0.0).bounding_radius_m().is_none());
        assert!(
            (scene_box.bounding_radius_m().expect("bounded")
                - (0.4_f64 * 0.4 + 0.5 * 0.5 + 0.6 * 0.6).sqrt())
            .abs()
                < 1e-12
        );
    }
}

#[cfg(test)]
mod prepared_tests {
    use super::*;

    fn scene() -> StaticScene {
        let mut scene = StaticScene::new();
        for index in 0..30 {
            scene
                .push(
                    SceneBody::Box {
                        center_m: [index as f64 * 0.37 - 3.0, (index % 5) as f64 * 0.4, 0.5],
                        half_extents_m: [0.22, 0.18, 0.3],
                        yaw_rad: 0.11 * index as f64,
                    },
                    BodyRole::KeepOut,
                    0.01,
                )
                .expect("admits");
        }
        scene
            .push(SceneBody::ground_plane(0.0), BodyRole::Support, 0.05)
            .expect("admits");
        scene
    }

    /// The prepared form is a pure optimisation: identical depths, and the
    /// reject never hides a breach.
    #[test]
    fn prepared_bodies_agree_with_the_direct_query_everywhere() {
        let scene = scene();
        let prepared = scene.prepare();
        assert_eq!(prepared.len(), scene.len());
        for step in 0..120 {
            let center = [
                (step as f64) * 0.09 - 4.0,
                ((step % 11) as f64) * 0.21 - 1.0,
                ((step % 7) as f64) * 0.15 - 0.2,
            ];
            for radius in [0.05, 0.17, 0.4] {
                for (index, body) in prepared.iter().enumerate() {
                    let direct = scene.entries()[index]
                        .body
                        .sphere_overlap_depth(&center, radius);
                    let fast = body.sphere_overlap_depth(&center, radius);
                    assert!(
                        (direct - fast).abs() < 1e-12,
                        "body {index} disagreed: {direct} vs {fast}"
                    );
                    if !body.may_breach(&center, radius) {
                        // The reject is bounding-sphere based, so a rejected
                        // pair cannot touch the body at all, not merely stay
                        // inside its skin.
                        assert!(
                            direct == 0.0,
                            "the reject discarded a pair with overlap {direct}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn an_unbounded_body_is_never_rejected() {
        let scene = scene();
        let prepared = scene.prepare();
        let ground = prepared.last().expect("ground is last");
        assert!(matches!(ground.body, SceneBody::HalfSpace { .. }));
        assert!(ground.may_breach(&[500.0, -500.0, 900.0], 0.01));
    }
}
