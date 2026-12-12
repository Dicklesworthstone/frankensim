#![forbid(unsafe_code)]
//! Three-stage robotics sensors, lazy post-constraint RNE (`rne_post_constraint`),
//! rich `ContactSensor` reductions, and `SE(3)` coadjoint wrench exposure integration.
//!
//! Inspired by MuJoCo 4.1.1's `engine_sensor.c` and `engine_core_smooth.c:3035-3303`,
//! built purely on safe Rust (`#![forbid(unsafe_code)]`), deterministic IEEE-754
//! arithmetic (zero `.mul_add` / FMA), zero `HashMap`/`HashSet`/`RefCell`, and
//! existing public APIs of [`crate::articulated`], [`crate::articulated::equality`],
//! [`crate::articulated::workspace`], and [`crate::moreau_jean`].
//!
//! ## Conventions & Purity
//! - Spatial coordinate order matches `fs-ga`: twists are `[angular, linear]`
//!   and dual wrenches are `[torque, force]`.
//! - Sensor readings evaluated here are **always noiseless raw physics values**
//!   (optionally clamped by declared `cutoff`). Stochastic sensor noise metadata
//!   lives strictly outside physics stepping in `fs-scenario::sensor::robotics`.
//! - [`rne_post_constraint`] is guarded by [`SensorEvalCache::flg_rnepost`] so
//!   it executes at most once per step and zero times if no acceleration/wrench
//!   sensor requests it. Subtree center-of-mass and centroidal velocity/momentum
//!   passes carry matching lazy guards (`flg_subtree_com`, `flg_subtree_vel`).
//! - All world-frame centroidal sums (`SubtreeCom`, `SubtreeLinVel`, `SubtreeAngMom`,
//!   `PotentialEnergy`, `KineticEnergy`) and [`WrenchExposureIntegrator`] impulses
//!   accumulate in double-double (`fs_math::dd::Dd`) precision to avoid orbital
//!   cancellation under large base translations.

use crate::articulated::equality::{EqualityConstraint, EqualitySet};
use crate::articulated::joint_dynamics::{
    armature_kinetic_energy_dd, compliant_limit_potential_dd, joint_spring_potential_dd,
};
use crate::articulated::workspace::{ArticulatedWorkspace, inverse_dynamics_into};
use crate::articulated::{ArticulatedError, ArticulatedModel, BaseState, JointKind, Kinematics};
use crate::moreau_jean::PersistentArticulatedContact;
use core::fmt;
use fs_ga::{Mat3, Quat, Se3, So3, Twist, Vec3, Wrench};
use fs_math::{dd::Dd, det};

/// Small positive denominator floor matching MuJoCo `mjMINVAL` (`1e-15`).
pub const SENSOR_MIN_VAL: f64 = 1.0e-15;

/// Squared degenerate-direction floor.
const DIR_NORM_SQ_FLOOR: f64 = 1.0e-24;

/// Refusal channel for robotics sensor validation and evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum SensorError {
    /// Underlying articulated-dynamics validation or Lie-group refusal.
    Articulated(ArticulatedError),
    /// A required scalar or vector input contained NaN or infinity.
    NonFinite {
        /// Human-readable field path.
        field: &'static str,
    },
    /// A supplied slice did not match the model or layout length.
    LengthMismatch {
        /// Human-readable field path.
        field: &'static str,
        /// Expected element count.
        expected: usize,
        /// Observed element count.
        got: usize,
    },
    /// A referenced object index exceeded the scene or model bounds.
    InvalidIndex {
        /// Object table label (`link`, `site`, `geom`, `camera`, `actuator`, `tendon`).
        kind: &'static str,
        /// Supplied index.
        index: usize,
        /// Available count.
        count: usize,
    },
    /// An authored sensor, shape, camera, or exposure parameter was invalid.
    InvalidParameter {
        /// Concise explanation of the violated invariant.
        what: &'static str,
    },
    /// A joint-specific sensor targeted a link with an incompatible joint kind.
    UnsupportedJointKind {
        /// Targeted link index.
        link: usize,
        /// Expected joint class.
        expected: &'static str,
    },
    /// Output slice passed to a sensor evaluator was smaller than required.
    BufferTooSmall {
        /// Minimum required scalar slots.
        required: usize,
        /// Provided slice length.
        actual: usize,
    },
}

impl From<ArticulatedError> for SensorError {
    fn from(value: ArticulatedError) -> Self {
        Self::Articulated(value)
    }
}

impl fmt::Display for SensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Articulated(err) => write!(f, "articulated error: {err}"),
            Self::NonFinite { field } => write!(f, "{field} must be finite"),
            Self::LengthMismatch {
                field,
                expected,
                got,
            } => write!(f, "{field} length mismatch: expected {expected}, got {got}"),
            Self::InvalidIndex { kind, index, count } => {
                write!(f, "{kind} index {index} out of range (count {count})")
            }
            Self::InvalidParameter { what } => f.write_str(what),
            Self::UnsupportedJointKind { link, expected } => {
                write!(f, "link {link} joint does not support {expected}")
            }
            Self::BufferTooSmall { required, actual } => {
                write!(f, "output buffer too small: need {required}, got {actual}")
            }
        }
    }
}

impl std::error::Error for SensorError {}

/// Earliest simulation evaluation stage at which a sensor's dependencies are available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SensorStage {
    /// Depends only on `qpos`, forward-kinematics poses, geometry, and clock.
    Pos = 0,
    /// Depends on `qvel`, link twists, subtree momentum, or relative contact velocity.
    Vel = 1,
    /// Depends on `qacc`, actuator/constraint/contact forces, or post-constraint RNE.
    Acc = 2,
}

/// Output numeric domain controlling cutoff clamping semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SensorDataType {
    /// Signed real value: positive `cutoff` clamps to `[-cutoff, +cutoff]`.
    Real,
    /// Nonnegative real value: positive `cutoff` clamps to `[0.0, +cutoff]`.
    Positive,
    /// Unit direction vector: componentwise cutoff clamping is skipped.
    Axis,
    /// Unit quaternion `[w, x, y, z]`: componentwise cutoff clamping is skipped.
    Quaternion,
}

/// Principal axis selector for [`RoboticsSensorKind::FrameAxis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameAxis {
    /// Local `+X` column of the world rotation matrix.
    X = 0,
    /// Local `+Y` column of the world rotation matrix.
    Y = 1,
    /// Local `+Z` column of the world rotation matrix.
    Z = 2,
}

/// Spatial object reference for frame sensors (`FramePos`, `FrameQuat`, `FrameAxis`,
/// `FrameLinVel`, `FrameAngVel`, `FrameLinAcc`, `FrameAngAcc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameRef {
    /// Stationary world origin frame (`Se3::identity()`).
    World,
    /// Link inertial COM frame (`xipos`, body orientation; MuJoCo `mjOBJ_BODY`).
    BodyCom(usize),
    /// Link origin frame (`xpos`, body orientation; MuJoCo `mjOBJ_XBODY`).
    XBody(usize),
    /// Authored site index in [`SensorScene::sites`].
    Site(usize),
    /// Authored geometry index in [`SensorScene::geoms`].
    Geom(usize),
    /// Authored camera index in [`SensorScene::cameras`].
    Camera(usize),
}

/// Target selector for collision proximity sensors (`GeomDist`, `GeomNormal`, `GeomFromTo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollisionTarget {
    /// Single geometry in [`SensorScene::geoms`].
    Geom(usize),
    /// Single site zone in [`SensorScene::sites`].
    Site(usize),
    /// All geometries attached to `Some(link)` in [`SensorScene::geoms`].
    Body(usize),
    /// All geometries attached to `link` or any descendant in its kinematic subtree.
    XBody(usize),
    /// All world-fixed geometries (`body == None`) in [`SensorScene::geoms`].
    WorldGeoms,
}

/// Geometric volume of a sensor site (for `Touch`, `ContactSensor` site zones,
/// and site-based proximity queries).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SiteShape {
    /// Infinitesimal point (radius `0`).
    Point,
    /// Solid sphere of radius `r >= 0`.
    Sphere {
        /// Sphere radius [m].
        radius: f64,
    },
    /// Oriented box with nonnegative half-extents `[hx, hy, hz]`.
    Box {
        /// Half-extents along local X, Y, Z [m].
        half_extents: [f64; 3],
    },
    /// Capsule aligned with local Z (`[-half_length, +half_length]`).
    Capsule {
        /// Hemispherical cap radius [m].
        radius: f64,
        /// Half-length of central line segment [m].
        half_length: f64,
    },
    /// Finite right circular cylinder aligned with local Z.
    Cylinder {
        /// Circular cross-section radius [m].
        radius: f64,
        /// Half-height along local Z [m].
        half_length: f64,
    },
    /// Axis-aligned local ellipsoid with positive semi-axes `[rx, ry, rz]`.
    Ellipsoid {
        /// Semi-axes along local X, Y, Z [m].
        radii: [f64; 3],
    },
    /// Closed triangle mesh zone indexed into `SensorInputs::site_meshes` (`R3`).
    Mesh {
        /// Zero-based index into [`SensorInputs::site_meshes`].
        mesh_index: usize,
    },
}

/// Borrowed triangle mesh payload backing [`SiteShape::Mesh`] containment queries (`R3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteMeshRef<'a> {
    /// Local-frame vertex positions `[x, y, z]` `[m]`.
    pub vertices: &'a [[f64; 3]],
    /// Zero-based triangle indices `[i0, i1, i2]`.
    pub faces: &'a [[u32; 3]],
}

/// A sensor/mounting site fixed either to a link (`Some(link)`) or the world (`None`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteSpec {
    /// Owning link index in the [`ArticulatedModel`], or `None` for a world-fixed site.
    pub body: Option<usize>,
    /// Rigid transform mapping site coordinates into the owning body (or world) frame.
    pub local_pose: Se3,
    /// Optional spatial zone geometry for `Touch` and `ContactSensor` filtering.
    pub shape: SiteShape,
}

/// Collision primitive shape for [`GeomSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeomShape {
    /// Solid sphere of radius `r >= 0`.
    Sphere {
        /// Radius [m].
        radius: f64,
    },
    /// Oriented box with nonnegative half-extents `[hx, hy, hz]`.
    Box {
        /// Half-extents along local X, Y, Z [m].
        half_extents: [f64; 3],
    },
    /// Capsule aligned with local Z (`[-half_length, +half_length]`).
    Capsule {
        /// Radius [m].
        radius: f64,
        /// Half-length of segment [m].
        half_length: f64,
    },
    /// Finite right circular cylinder aligned with local Z.
    Cylinder {
        /// Radius [m].
        radius: f64,
        /// Half-height [m].
        half_length: f64,
    },
    /// Local ellipsoid with strictly positive semi-axes `[rx, ry, rz]`.
    Ellipsoid {
        /// Semi-axes along local X, Y, Z [m].
        radii: [f64; 3],
    },
    /// Infinite half-space `z <= 0` with outward unit normal `+Z` in local frame.
    Plane,
    /// Frame-only non-primitive geom (e.g. mesh, convex hull, heightfield, or SDF) whose rigid
    /// pose is tracked in [`SensorScene`] for frame/origin-in-site queries and override-backed
    /// proximity queries without an analytic primitive shape in `fs-mbd`.
    FrameOnly,
}

/// A collision geometry attached to a link (`Some(link)`) or world (`None`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeomSpec {
    /// Owning link index, or `None` for a static world geom (e.g. floor plane).
    pub body: Option<usize>,
    /// Rigid transform mapping geom coordinates into owning body (or world) frame.
    pub local_pose: Se3,
    /// Primitive shape.
    pub shape: GeomShape,
}

/// Camera optical projection model for [`CameraSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SensorCameraProjection {
    /// Perspective pinhole projection with optional 8-coefficient Brown–Conrady distortion.
    #[default]
    Pinhole,
    /// Parallel orthographic projection (`fovy_deg` carries vertical extent `[m]`).
    Orthographic,
    /// Kannala–Brandt equidistant fisheye projection with 8-coefficient radial polynomial.
    Fisheye,
}

/// Calibrated camera declaration for [`RoboticsSensorKind::CamProjection`] and
/// [`RoboticsSensorKind::CameraRangefinder`].
///
/// Mirrors MuJoCo `cam_project` (`engine_sensor.c:285-320`): OpenGL camera axes
/// (`+X` right, `+Y` up, `-Z` forward viewing into the scene), unified with
/// [`fs_query::ray_batch::CameraSpec`] for Brown–Conrady pinhole, orthographic,
/// and Kannala–Brandt fisheye optics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraSpec {
    /// Owning link index, or `None` for a world-fixed camera.
    pub body: Option<usize>,
    /// Transform mapping camera coordinates into owning body (or world) frame.
    pub local_pose: Se3,
    /// Image resolution `[width_px, height_px]`, both `> 0`.
    pub resolution: [u32; 2],
    /// Vertical field of view in degrees `(0, 180)` (or `(0, 360)` for `Fisheye`),
    /// used when `intrinsic`/`sensor_size` are absent; or vertical viewport extent `[m]`
    /// for orthographic cameras.
    pub fovy_deg: f64,
    /// Optional physical focal lengths `[fx_m, fy_m]` (paired with `sensor_size`).
    pub intrinsic: Option<[f64; 2]>,
    /// Optional physical sensor dimensions `[sx_m, sy_m]` (both `> 0` when `Some`).
    pub sensor_size: Option<[f64; 2]>,
    /// Optional physical principal point offset `[cx_m, cy_m]` relative to sensor center
    /// (MuJoCo `cam_intrinsic[2..4]`, paired with `sensor_size`; `None` means centered).
    pub principal: Option<[f64; 2]>,
    /// Legacy orthographic camera projection flag (`true` forces orthographic even when
    /// `projection == SensorCameraProjection::Pinhole`).
    pub orthographic: bool,
    /// Optical projection family (`Pinhole`, `Orthographic`, or `Fisheye`).
    pub projection: SensorCameraProjection,
    /// Optional 8-coefficient lens distortion (`[k1, k2, p1, p2, k3, k4, k5, k6]` for
    /// Brown–Conrady pinhole or `[k1..k8]` for Kannala–Brandt fisheye).
    pub distortion: [f64; 8],
}

impl CameraSpec {
    /// Effective projection family (honoring the legacy `orthographic` toggle).
    #[must_use]
    pub const fn effective_projection(&self) -> SensorCameraProjection {
        if self.orthographic {
            SensorCameraProjection::Orthographic
        } else {
            self.projection
        }
    }

    /// Resolve pixel intrinsics `(fx, fy, cx, cy)` matching MuJoCo sensor coordinates.
    #[must_use]
    pub fn pixel_intrinsics(&self) -> (f64, f64, f64, f64) {
        let res_x = f64::from(self.resolution[0]);
        let res_y = f64::from(self.resolution[1]);
        let (cx_px, cy_px) = match (self.principal, self.sensor_size) {
            (Some([pcx, pcy]), Some([sx, sy])) if sx > 0.0 && sy > 0.0 => (
                0.5 * res_x - (pcx / sx) * res_x,
                0.5 * res_y + (pcy / sy) * res_y,
            ),
            (Some([pcx, pcy]), None) => (0.5 * res_x + pcx, 0.5 * res_y + pcy),
            _ => (0.5 * res_x, 0.5 * res_y),
        };
        let (fx, fy) = match (self.intrinsic, self.sensor_size) {
            (Some([ifx, ify]), Some([sx, sy])) if sx > 0.0 && sy > 0.0 => {
                (ifx / sx * res_x, ify / sy * res_y)
            }
            _ => {
                let f = 0.5 / det::tan(self.fovy_deg * core::f64::consts::PI / 360.0) * res_y;
                (f, f)
            }
        };
        (fx, fy, cx_px, cy_px)
    }

    /// Convert into the unified [`fs_query::ray_batch::CameraSpec`] optics model.
    pub fn to_ray_camera_spec(&self) -> Result<fs_query::ray_batch::CameraSpec, SensorError> {
        validate_camera(self)?;
        let [w, h] = self.resolution;
        let (fx, fy, cx, cy) = self.pixel_intrinsics();
        let spec = match self.effective_projection() {
            SensorCameraProjection::Orthographic => {
                let extent_y = self.fovy_deg.max(SENSOR_MIN_VAL);
                let mut s = fs_query::ray_batch::CameraSpec::orthographic(w, h, extent_y)
                    .map_err(|_| SensorError::InvalidParameter {
                        what: "invalid orthographic camera specification",
                    })?;
                s.cx = cx;
                s.cy = cy;
                s.validate().map_err(|_| SensorError::InvalidParameter {
                    what: "invalid orthographic camera principal point",
                })?;
                s
            }
            SensorCameraProjection::Pinhole => {
                fs_query::ray_batch::CameraSpec::pinhole_from_intrinsics(
                    w,
                    h,
                    fx,
                    fy,
                    cx,
                    cy,
                    self.distortion,
                )
                .map_err(|_| SensorError::InvalidParameter {
                    what: "invalid pinhole camera intrinsics or distortion",
                })?
            }
            SensorCameraProjection::Fisheye => {
                if let (Some([ifx, ify]), Some([sx, sy])) = (self.intrinsic, self.sensor_size)
                    && sx > 0.0
                    && sy > 0.0
                {
                    let ffx = ifx / sx * f64::from(w);
                    let ffy = ify / sy * f64::from(h);
                    fs_query::ray_batch::CameraSpec::fisheye_from_intrinsics(
                        w,
                        h,
                        ffx,
                        ffy,
                        cx,
                        cy,
                        self.distortion,
                    )
                    .map_err(|_| SensorError::InvalidParameter {
                        what: "invalid fisheye camera intrinsics or distortion",
                    })?
                } else {
                    let fovy_rad = self.fovy_deg.to_radians();
                    let mut s = fs_query::ray_batch::CameraSpec::fisheye_from_fov(
                        w,
                        h,
                        fovy_rad,
                        self.distortion,
                    )
                    .map_err(|_| SensorError::InvalidParameter {
                        what: "invalid fisheye camera fovy or distortion",
                    })?;
                    s.cx = cx;
                    s.cy = cy;
                    s.validate().map_err(|_| SensorError::InvalidParameter {
                        what: "invalid fisheye camera principal point",
                    })?;
                    s
                }
            }
        };
        Ok(spec)
    }
}

/// Static attachment tables (sites, geoms, cameras) paired with an [`ArticulatedModel`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SensorScene {
    /// Declared sensor/mounting sites.
    pub sites: Vec<SiteSpec>,
    /// Declared collision geometries.
    pub geoms: Vec<GeomSpec>,
    /// Declared pinhole cameras.
    pub cameras: Vec<CameraSpec>,
}

impl SensorScene {
    /// Validate every site, geom, and camera against `model.link_count()`.
    pub fn validate(&self, model: &ArticulatedModel) -> Result<(), SensorError> {
        let link_count = model.link_count();
        for site in &self.sites {
            if let Some(b) = site.body
                && b >= link_count
            {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: b,
                    count: link_count,
                });
            }
            validate_site_shape(site.shape)?;
        }
        for geom in &self.geoms {
            if let Some(b) = geom.body
                && b >= link_count
            {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: b,
                    count: link_count,
                });
            }
            validate_geom_shape(geom.shape)?;
        }
        for cam in &self.cameras {
            if let Some(b) = cam.body
                && b >= link_count
            {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: b,
                    count: link_count,
                });
            }
            validate_camera(cam)?;
        }
        Ok(())
    }
}

/// Optional caller-supplied signed distance override for a `(target_a, target_b)` leaf pair
/// (e.g. from `fs-query` mesh/SDF narrowphase).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairDistanceSample {
    /// First primitive (`Geom(id)` or `Site(id)`).
    pub first: CollisionTarget,
    /// Second primitive (`Geom(id)` or `Site(id)`).
    pub second: CollisionTarget,
    /// Signed separation distance [m] (negative when penetrating).
    pub dist: f64,
    /// Witness point on `first` in world coordinates [m].
    pub point_first_world: [f64; 3],
    /// Witness point on `second` in world coordinates [m].
    pub point_second_world: [f64; 3],
}

/// Optional caller-supplied raycast hit distance override for a
/// [`RoboticsSensorKind::Rangefinder`] sensor site (e.g. from `RoboticsWorld::raycast`
/// across meshes, convex hulls, heightfields, and SDFs).
///
/// Follows MuJoCo's `mj_ray` convention: `-1.0` indicates no hit, and nonnegative finite
/// values are hit distances along the site's local `+Z` axis `[m]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangefinderSample {
    /// Index into [`SensorScene::sites`].
    pub site: usize,
    /// Ray hit distance `[m]`, or `-1.0` on miss.
    pub distance: f64,
}

/// Bitmask selecting per-ray output fields for [`RoboticsSensorKind::RangefinderFields`]
/// and [`RoboticsSensorKind::CameraRangefinder`] (MuJoCo `mjtRayDataField`, `R3`).
///
/// Fields are emitted in exact MuJoCo `fillRaydata` order (`engine_sensor.c:697-748`):
/// `DIST(1) | DIR(3) | ORIGIN(3) | POINT(3) | NORMAL(3) | DEPTH(1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RayDataFieldMask(pub u8);

impl RayDataFieldMask {
    /// Ray hit distance along ray direction `[m]` (`-1.0` on miss; 1 scalar).
    pub const DIST: Self = Self(1 << 0);
    /// Unit ray direction in world frame (zeroed on miss; 3 scalars).
    pub const DIR: Self = Self(1 << 1);
    /// Ray origin in world frame (always written; 3 scalars).
    pub const ORIGIN: Self = Self(1 << 2);
    /// World hit point `origin + dist * dir` (zeroed on miss; 3 scalars).
    pub const POINT: Self = Self(1 << 3);
    /// Outward surface normal in world frame (zeroed on miss; 3 scalars).
    pub const NORMAL: Self = Self(1 << 4);
    /// Camera-axis depth `-(point - cam_pos) · cam_z` (or `dist` for site; `-1.0` on miss; 1 scalar).
    pub const DEPTH: Self = Self(1 << 5);

    /// Combine two field masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Test whether all bits in `flag` are set.
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Number of `f64` scalars emitted per ray.
    #[must_use]
    pub const fn scalar_dim(self) -> usize {
        let mut n = 0usize;
        if self.contains(Self::DIST) {
            n += 1;
        }
        if self.contains(Self::DIR) {
            n += 3;
        }
        if self.contains(Self::ORIGIN) {
            n += 3;
        }
        if self.contains(Self::POINT) {
            n += 3;
        }
        if self.contains(Self::NORMAL) {
            n += 3;
        }
        if self.contains(Self::DEPTH) {
            n += 1;
        }
        n
    }

    /// Parse MuJoCo `<rangefinder data="dist dir origin point normal depth"/>` attribute.
    /// Empty or whitespace-only input defaults to [`Self::DIST`].
    pub fn from_mjcf_data_str(raw: &str) -> Result<Self, SensorError> {
        let mut bits = 0u8;
        let mut any = false;
        for tok in raw.split_whitespace() {
            any = true;
            match tok.to_ascii_lowercase().as_str() {
                "dist" => bits |= Self::DIST.0,
                "dir" => bits |= Self::DIR.0,
                "origin" => bits |= Self::ORIGIN.0,
                "point" => bits |= Self::POINT.0,
                "normal" => bits |= Self::NORMAL.0,
                "depth" => bits |= Self::DEPTH.0,
                _ => {
                    return Err(SensorError::InvalidParameter {
                        what: "unknown rangefinder data field (expected dist|dir|origin|point|normal|depth)",
                    });
                }
            }
        }
        if !any {
            Ok(Self::DIST)
        } else {
            Ok(Self(bits))
        }
    }

    /// Pack one ray's fields into `out[..self.scalar_dim()]` following MuJoCo's exact
    /// `fillRaydata` convention (`engine_sensor.c:697-748`).
    pub fn fill_raydata(
        self,
        out: &mut [f64],
        dist: f64,
        origin: [f64; 3],
        direction: [f64; 3],
        normal: [f64; 3],
        cam_xpos: Option<[f64; 3]>,
        cam_z: Option<[f64; 3]>,
    ) {
        let hit = dist.is_finite() && dist >= 0.0;
        let mut cur = 0usize;
        if self.contains(Self::DIST) {
            out[cur] = if hit { dist } else { -1.0 };
            cur += 1;
        }
        if self.contains(Self::DIR) {
            if hit {
                out[cur..cur + 3].copy_from_slice(&direction);
            } else {
                out[cur..cur + 3].fill(0.0);
            }
            cur += 3;
        }
        if self.contains(Self::ORIGIN) {
            out[cur..cur + 3].copy_from_slice(&origin);
            cur += 3;
        }
        let point = if hit && (self.contains(Self::POINT) || self.contains(Self::DEPTH)) {
            [
                origin[0] + direction[0] * dist,
                origin[1] + direction[1] * dist,
                origin[2] + direction[2] * dist,
            ]
        } else {
            [0.0; 3]
        };
        if self.contains(Self::POINT) {
            out[cur..cur + 3].copy_from_slice(&point);
            cur += 3;
        }
        if self.contains(Self::NORMAL) {
            if hit {
                out[cur..cur + 3].copy_from_slice(&normal);
            } else {
                out[cur..cur + 3].fill(0.0);
            }
            cur += 3;
        }
        if self.contains(Self::DEPTH) {
            out[cur] = if hit {
                match (cam_xpos, cam_z) {
                    (Some(cpos), Some(cz)) => {
                        let dx = point[0] - cpos[0];
                        let dy = point[1] - cpos[1];
                        let dz = point[2] - cpos[2];
                        -(dx * cz[0] + dy * cz[1] + dz * cz[2])
                    }
                    _ => dist,
                }
            } else {
                -1.0
            };
        }
    }
}

/// Optional caller-supplied full-scene site ray hit `(distance, normal_world)` override
/// for [`RoboticsSensorKind::RangefinderFields`] (`R3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteRaySample {
    /// Index into [`SensorScene::sites`].
    pub site: usize,
    /// Ray hit distance `[m]`, or `-1.0` on miss.
    pub distance: f64,
    /// Outward surface unit normal in world frame (`[0, 0, 0]` on miss).
    pub normal_world: [f64; 3],
}

/// Optional caller-supplied pre-packed camera rangefinder output buffer matching
/// `width * height * data_mask.scalar_dim()` (`R3`, e.g. from `RoboticsWorld::multi_raycast`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraRangefinderSample<'a> {
    /// Index into [`SensorScene::cameras`].
    pub camera: usize,
    /// Requested ray data field bitmask.
    pub data_mask: RayDataFieldMask,
    /// Packed `fill_raydata` output slice across `height * width` pixels in row-major order.
    pub packed: &'a [f64],
}

/// Scoped, zero-global sensor plugin evaluator (MuJoCo `mjSENS_PLUGIN`, `R3`).
pub trait SensorPlugin {
    /// Populate `out` for registered sensor plugin slot `plugin_id`.
    fn evaluate(
        &self,
        plugin_id: usize,
        model: &ArticulatedModel,
        scene: &SensorScene,
        inputs: &SensorInputs<'_>,
        out: &mut [f64],
    ) -> Result<(), SensorError>;
}

/// Scoped, zero-global user sensor callback (MuJoCo `mjSENS_USER`, `R3`).
pub trait UserSensorCallback {
    /// Populate `out` for registered user sensor slot `user_id`.
    fn evaluate(
        &self,
        user_id: usize,
        model: &ArticulatedModel,
        scene: &SensorScene,
        inputs: &SensorInputs<'_>,
        out: &mut [f64],
    ) -> Result<(), SensorError>;
}

/// External spatial-tendon point force applied to a link in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialTendonWrench {
    /// Receiving link index.
    pub body: usize,
    /// Attachment/pulley point in world coordinates [m].
    pub point_world: [f64; 3],
    /// World-frame force exerted by the tendon on `body` [N].
    pub force_world: [f64; 3],
    /// Optional pure world-frame torque exerted on `body` [N·m].
    pub torque_world: [f64; 3],
}

/// One rigid contact witness consumed by [`rne_post_constraint`], `Touch`, and `ContactSensor`.
///
/// Follows the MuJoCo right-handed contact-frame convention (`engine_core_smooth.c:3086-3092`):
/// - `normal_world` is the unit vector pointing **from side `a` toward side `b`**.
/// - `tangent1_world` is orthogonal to `normal_world`; `tangent2 = normal × tangent1`.
/// - `(force_local, torque_local)` are expressed in `[normal, tangent1, tangent2]` and
///   represent the wrench exerted **by side `a` on side `b`**:
///   `+R_con * wrench` is applied to `body_b` and `-R_con * wrench` to `body_a`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorContact {
    /// Stable contact identifier used for deterministic `MinDist`/`MaxForce` tie-breaking.
    pub contact_id: u64,
    /// Optional geometry index on side `a`.
    pub geom_a: Option<usize>,
    /// Optional geometry index on side `b`.
    pub geom_b: Option<usize>,
    /// Owning link on side `a`, or `None` for the stationary world/environment.
    pub body_a: Option<usize>,
    /// Owning link on side `b`, or `None` for the stationary world/environment.
    pub body_b: Option<usize>,
    /// Contact point in world coordinates [m].
    pub pos_world: [f64; 3],
    /// Outward unit normal pointing from side `a` toward side `b`.
    pub normal_world: [f64; 3],
    /// Primary unit tangent orthogonal to `normal_world`.
    pub tangent1_world: [f64; 3],
    /// Signed normal separation gap [m] (negative when penetrating).
    pub dist: f64,
    /// Contact-local force `[f_n, f_t1, f_t2]` exerted by `a` on `b` [N].
    pub force_local: [f64; 3],
    /// Contact-local torque `[tau_n, tau_t1, tau_t2]` exerted by `a` on `b` [N·m].
    pub torque_local: [f64; 3],
    /// Optional precomputed relative world linear velocity `v_b - v_a` at `pos_world` [m/s].
    /// When `None`, derived directly from link `body_twist`.
    pub linvel_world: Option<[f64; 3]>,
    /// Optional precomputed relative world angular velocity `omega_b - omega_a` [rad/s].
    /// When `None`, derived directly from link `body_twist`.
    pub angvel_world: Option<[f64; 3]>,
    /// Whether this contact entered the constraint solve (inactive contacts are skipped
    /// by [`rne_post_constraint`] and `Touch`, matching `efc_address >= 0`).
    pub active: bool,
}

impl SensorContact {
    /// Convert a solved [`PersistentArticulatedContact`] and impulse `[p_n, p_t1, p_t2]`
    /// from [`crate::moreau_jean::step_articulated_moreau_jean`] into the MuJoCo-convention
    /// [`SensorContact`] using average step force `impulse_local / dt_s`.
    ///
    /// Note that `PersistentArticulatedContact::link_a` *receives* `+p_n * normal_world`,
    /// so it maps to `body_b` (receiving side) while `link_b` maps to `body_a` (sending side),
    /// keeping `normal_world` oriented from `body_a` toward `body_b`.
    pub fn from_moreau_jean_articulated(
        contact: &PersistentArticulatedContact,
        impulse_local: [f64; 3],
        dt_s: f64,
        kinematics: &Kinematics,
    ) -> Result<Self, SensorError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SensorError::InvalidParameter {
                what: "dt_s must be finite and strictly positive",
            });
        }
        validate_arr3(impulse_local, "impulse_local")?;
        let link_count = kinematics.world_from_link.len();
        if contact.link_a >= link_count {
            return Err(SensorError::InvalidIndex {
                kind: "link",
                index: contact.link_a,
                count: link_count,
            });
        }
        let pose_recv = kinematics.world_from_link[contact.link_a];
        let pos_w = pose_recv
            .transform_point(contact.point_link_a)
            .map_err(ArticulatedError::from)?;
        let n = v_normalize(to_arr(contact.normal_world)).ok_or(SensorError::InvalidParameter {
            what: "contact.normal_world must be finite and nonzero",
        })?;
        let t1_hint = to_arr(contact.tangent1_world);
        let t1_proj = v_sub(t1_hint, v_scale(n, v_dot(t1_hint, n)));
        let t1 = v_normalize(t1_proj).unwrap_or_else(|| default_ortho_tangent(n));
        let inv_dt = 1.0 / dt_s;
        let force_local = [
            impulse_local[0] * inv_dt,
            impulse_local[1] * inv_dt,
            impulse_local[2] * inv_dt,
        ];
        let active = contact.signed_gap_m <= contact.activation_tolerance_m
            || v_norm_sq(impulse_local) > 0.0;
        let env_vel = if contact.link_b.is_none() {
            let v_recv = link_point_velocity_world(kinematics, contact.link_a, to_arr(pos_w));
            Some(v_sub(v_recv, to_arr(contact.env_velocity_world)))
        } else {
            None
        };
        Ok(Self {
            contact_id: contact.id,
            geom_a: usize::try_from(contact.key.geom_b).ok(),
            geom_b: usize::try_from(contact.key.geom_a).ok(),
            body_a: contact.link_b.map(|(lb, _)| lb),
            body_b: Some(contact.link_a),
            pos_world: to_arr(pos_w),
            normal_world: n,
            tangent1_world: t1,
            dist: contact.signed_gap_m,
            force_local,
            torque_local: [0.0; 3],
            linvel_world: env_vel,
            angvel_world: None,
            active,
        })
    }

    /// Reconstruct the right-handed orthonormal contact basis `[normal, tangent1, tangent2]`.
    fn basis(&self) -> Result<[[f64; 3]; 3], SensorError> {
        let n = v_normalize(self.normal_world).ok_or(SensorError::InvalidParameter {
            what: "contact.normal_world must be finite and nonzero",
        })?;
        let t1_proj = v_sub(
            self.tangent1_world,
            v_scale(n, v_dot(self.tangent1_world, n)),
        );
        let t1 = v_normalize(t1_proj).unwrap_or_else(|| default_ortho_tangent(n));
        let t2 = v_cross(n, t1);
        Ok([n, t1, t2])
    }
}

/// Matching criterion for one side of a [`ContactSensorConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContactMatchTarget {
    /// Matches any geom or body (MuJoCo `mjOBJ_UNKNOWN`).
    Wildcard,
    /// Matches only the static world/environment body (`body == None`).
    World,
    /// Matches contacts whose `pos_world` lies inside `SensorScene::sites[id]`.
    Site(usize),
    /// Matches contacts involving geometry `id`.
    Geom(usize),
    /// Matches contacts involving exactly link `id` (not descendants).
    Body(usize),
    /// Matches contacts involving link `id` or any descendant in its kinematic subtree.
    XBody(usize),
}

/// Bitmask selecting the 9 per-slot fields emitted by `ContactSensor`
/// (exact MuJoCo `mjCONDATA_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContactFieldMask(u16);

impl ContactFieldMask {
    /// Total matched contact count (`dim = 1`).
    pub const FOUND: Self = Self(1 << 0);
    /// Contact force vector (`dim = 3`, contact-local except world in `NetForce`).
    pub const FORCE: Self = Self(1 << 1);
    /// Contact torque vector (`dim = 3`, contact-local except world in `NetForce`).
    pub const TORQUE: Self = Self(1 << 2);
    /// Signed normal separation gap (`dim = 1`, `0` in `NetForce`).
    pub const DIST: Self = Self(1 << 3);
    /// World contact position (`dim = 3`, force-weighted centroid in `NetForce`).
    pub const POS: Self = Self(1 << 4);
    /// World contact normal (`dim = 3`, `[1, 0, 0]` in `NetForce`).
    pub const NORMAL: Self = Self(1 << 5);
    /// World first contact tangent (`dim = 3`, `[0, 1, 0]` in `NetForce`).
    pub const TANGENT: Self = Self(1 << 6);
    /// Contact-local relative linear velocity (`dim = 3`, `[0, 0, 0]` in `NetForce`).
    pub const LINVEL: Self = Self(1 << 7);
    /// Contact-local relative angular velocity (`dim = 3`, `[0, 0, 0]` in `NetForce`).
    pub const ANGVEL: Self = Self(1 << 8);

    /// Mask of all 9 valid field bits.
    pub const ALL: Self = Self((1 << 9) - 1);

    /// Raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Construct from raw bits, refusing unknown high bits or empty masks.
    pub const fn from_bits_checked(bits: u16) -> Option<Self> {
        if bits == 0 || (bits & !Self::ALL.0) != 0 {
            None
        } else {
            Some(Self(bits))
        }
    }

    /// Bitwise union of two field masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether all bits of `flag` are present in `self`.
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Whether no fields are selected.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Number of `f64` scalars per contact slot.
    #[must_use]
    pub const fn slot_dim(self) -> usize {
        const SIZES: [usize; 9] = [1, 3, 3, 1, 3, 3, 3, 3, 3];
        let mut total = 0usize;
        let mut i = 0usize;
        while i < 9 {
            if (self.0 & (1 << i)) != 0 {
                total += SIZES[i];
            }
            i += 1;
        }
        total
    }

    /// Earliest simulation stage required to populate all selected fields under `reduction`.
    #[must_use]
    pub const fn required_stage(self, reduction: ContactReduction) -> SensorStage {
        if matches!(
            reduction,
            ContactReduction::MaxForce | ContactReduction::NetForce
        ) || self.contains(Self::FORCE)
            || self.contains(Self::TORQUE)
        {
            SensorStage::Acc
        } else if self.contains(Self::LINVEL) || self.contains(Self::ANGVEL) {
            SensorStage::Vel
        } else {
            SensorStage::Pos
        }
    }
}

/// Deterministic reduction mode for [`ContactSensorConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContactReduction {
    /// Emit matched contacts in input scan order up to `max_slots`.
    None,
    /// Emit up to `max_slots` smallest-`dist` contacts (tie-break: `contact_id` ascending).
    MinDist,
    /// Emit up to `max_slots` largest-`||force||^2` contacts (criterion `-||f||^2`, tie-break: `contact_id` ascending).
    MaxForce,
    /// Reduce all matched contacts into 1 world-frame net wrench about the force-weighted centroid.
    NetForce,
}

/// Configuration of a rich `ContactSensor` (`mjSENS_CONTACT`, `engine_sensor.c:324-658`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContactSensorConfig {
    /// Primary match criterion (`obj1`). When matched on `body_a`, direction is `+1`.
    pub obj1: ContactMatchTarget,
    /// Secondary match criterion (`obj2`). When `(obj1, obj2)` matches `(b, a)`, direction flips (`-1`).
    pub obj2: ContactMatchTarget,
    /// Nonempty bitmask of fields packed in ascending bit order per slot.
    pub fields: ContactFieldMask,
    /// Reduction / ordering strategy across matched contacts.
    pub reduction: ContactReduction,
    /// Number of emitted slots (`>= 1`; `NetForce` populates slot `0` and leaves extras zeroed).
    pub max_slots: usize,
}

impl ContactSensorConfig {
    /// Total scalar output width (`fields.slot_dim() * max_slots`).
    #[must_use]
    pub const fn output_dim(self) -> usize {
        self.fields.slot_dim().saturating_mul(self.max_slots)
    }

    /// Earliest stage required to evaluate this contact sensor.
    #[must_use]
    pub const fn stage(self) -> SensorStage {
        self.fields.required_stage(self.reduction)
    }
}

/// Core 3-stage robotics sensor taxonomy in `fs-mbd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoboticsSensorKind {
    // --- IMU & wrench (Site frame) ---
    /// Proper 3D linear acceleration `R_site^T * (a_site - gravity)` [m/s²] (`Acc`, dim 3).
    Accelerometer {
        /// Mounting site index.
        site: usize,
    },
    /// Local 3D angular velocity `R_site^T * omega` [rad/s] (`Vel`, dim 3).
    Gyro {
        /// Mounting site index.
        site: usize,
    },
    /// Local 3D linear velocity `R_site^T * v_site` [m/s] (`Vel`, dim 3).
    Velocimeter {
        /// Mounting site index.
        site: usize,
    },
    /// Parent-on-child joint interaction force expressed at & in `site` frame [N] (`Acc`, dim 3).
    Force {
        /// Mounting site index.
        site: usize,
    },
    /// Parent-on-child joint interaction torque expressed at & in `site` frame [N·m] (`Acc`, dim 3).
    Torque {
        /// Mounting site index.
        site: usize,
    },
    /// Local magnetic field vector `R_site^T * B_world` [T] (`Pos`, dim 3).
    Magnetometer {
        /// Mounting site index.
        site: usize,
    },
    /// Summed positive normal forces of active contacts whose ray hits `site` [N] (`Acc`, dim 1).
    Touch {
        /// Mounting site index.
        site: usize,
    },

    // --- Joint / actuator / tendon ---
    /// Scalar joint position (`Revolute`, `Prismatic`, or `Helical`) (`Pos`, dim 1).
    JointPos {
        /// Link carrying the scalar joint.
        link: usize,
    },
    /// Scalar joint velocity (`Revolute`, `Prismatic`, or `Helical`) (`Vel`, dim 1).
    JointVel {
        /// Link carrying the scalar joint.
        link: usize,
    },
    /// Normalized spherical ball-joint quaternion `[w, x, y, z]` (`Pos`, dim 4).
    BallQuat {
        /// Link carrying the [`JointKind::Ball`] joint.
        link: usize,
    },
    /// Spherical ball-joint child-body angular velocity `[wx, wy, wz]` [rad/s] (`Vel`, dim 3).
    BallAngVel {
        /// Link carrying the [`JointKind::Ball`] joint.
        link: usize,
    },
    /// Actuator transmission position/length (`Pos`, dim 1).
    ActuatorPos {
        /// Actuator index.
        actuator: usize,
    },
    /// Actuator transmission velocity (`Vel`, dim 1).
    ActuatorVel {
        /// Actuator index.
        actuator: usize,
    },
    /// Actuator output force/torque (`Acc`, dim 1).
    ActuatorFrc {
        /// Actuator index.
        actuator: usize,
    },
    /// Net actuator generalized force on a scalar joint (`Acc`, dim 1).
    JointActFrc {
        /// Link carrying the scalar joint.
        link: usize,
    },
    /// Joint limit signed margin violation (`Pos`, dim 1).
    JointLimitPos {
        /// Link carrying the scalar joint.
        link: usize,
    },
    /// Joint limit constraint velocity (`Vel`, dim 1).
    JointLimitVel {
        /// Link carrying the scalar joint.
        link: usize,
    },
    /// Joint limit constraint force (`Acc`, dim 1).
    JointLimitFrc {
        /// Link carrying the scalar joint.
        link: usize,
    },
    /// Tendon length [m] (`Pos`, dim 1).
    TendonPos {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon rate [m/s] (`Vel`, dim 1).
    TendonVel {
        /// Tendon index.
        tendon: usize,
    },
    /// Net actuator force on tendon [N] (`Acc`, dim 1).
    TendonActFrc {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon limit signed margin violation [m] (`Pos`, dim 1).
    TendonLimitPos {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon limit constraint velocity [m/s] (`Vel`, dim 1).
    TendonLimitVel {
        /// Tendon index.
        tendon: usize,
    },
    /// Tendon limit constraint force [N] (`Acc`, dim 1).
    TendonLimitFrc {
        /// Tendon index.
        tendon: usize,
    },

    // --- Spatial frame (relative to optional ref_frame) ---
    /// 3D frame origin position [m] (`Pos`, dim 3).
    FramePos {
        /// Observed frame.
        target: FrameRef,
        /// Optional reference frame (`None` = world).
        ref_frame: Option<FrameRef>,
    },
    /// Unit orientation quaternion `[w, x, y, z]` (`Pos`, dim 4).
    FrameQuat {
        /// Observed frame.
        target: FrameRef,
        /// Optional reference frame (`None` = world).
        ref_frame: Option<FrameRef>,
    },
    /// Unit frame axis column (`X`, `Y`, or `Z`) (`Pos`, dim 3).
    FrameAxis {
        /// Observed frame.
        target: FrameRef,
        /// Axis column selector.
        axis: FrameAxis,
        /// Optional reference frame (`None` = world).
        ref_frame: Option<FrameRef>,
    },
    /// 3D linear velocity [m/s] including rotating-reference Coriolis `+(r × omega_ref)` (`Vel`, dim 3).
    FrameLinVel {
        /// Observed frame.
        target: FrameRef,
        /// Optional reference frame (`None` = world).
        ref_frame: Option<FrameRef>,
    },
    /// 3D angular velocity [rad/s] (`Vel`, dim 3).
    FrameAngVel {
        /// Observed frame.
        target: FrameRef,
        /// Optional reference frame (`None` = world).
        ref_frame: Option<FrameRef>,
    },
    /// 3D linear acceleration [m/s²] (`Acc`, dim 3).
    ///
    /// With `ref_frame = None`, matches MuJoCo `mjSENS_FRAMELINACC` (global proper
    /// acceleration `a_world - gravity_world`). With `ref_frame = Some(r)`, returns
    /// the exact second time derivative `d²/dt² [R_ref^T (p - p_ref)]` in `r`'s frame
    /// (gravity cancels identically in `a - a_ref`).
    FrameLinAcc {
        /// Observed frame.
        target: FrameRef,
        /// Optional reference frame (`None` = world).
        ref_frame: Option<FrameRef>,
    },
    /// 3D angular acceleration [rad/s²] (`Acc`, dim 3).
    FrameAngAcc {
        /// Observed frame.
        target: FrameRef,
        /// Optional reference frame (`None` = world).
        ref_frame: Option<FrameRef>,
    },

    // --- Centroidal / subtree ---
    /// Center of mass of the kinematic subtree rooted at `root_link` in world frame [m] (`Pos`, dim 3).
    SubtreeCom {
        /// Root link index of the subtree.
        root_link: usize,
    },
    /// Linear velocity of the subtree COM in world frame [m/s] (`Vel`, dim 3).
    SubtreeLinVel {
        /// Root link index of the subtree.
        root_link: usize,
    },
    /// Angular momentum of the subtree about its own COM in world axes [kg·m²/s] (`Vel`, dim 3).
    SubtreeAngMom {
        /// Root link index of the subtree.
        root_link: usize,
    },

    // --- Collision proximity ---
    /// Minimum signed separation distance across `target1 × target2`, capped at `cutoff` [m] (`Pos`, dim 1).
    GeomDist {
        /// First target (`Geom`, `Site`, `Body`, or `WorldGeoms`).
        target1: CollisionTarget,
        /// Second target.
        target2: CollisionTarget,
    },
    /// Unit vector `normalize(fromto[3..6] - fromto[0..3])` for the closest pair (`Pos`, dim 3).
    GeomNormal {
        /// First target.
        target1: CollisionTarget,
        /// Second target.
        target2: CollisionTarget,
    },
    /// Witness segment `[p1_x, p1_y, p1_z, p2_x, p2_y, p2_z]` in world frame [m] (`Pos`, dim 6).
    GeomFromTo {
        /// First target.
        target1: CollisionTarget,
        /// Second target.
        target2: CollisionTarget,
    },

    // --- Rich ContactSensor ---
    /// Multi-field, reducible contact sensor (`Pos`, `Vel`, or `Acc`).
    Contact(ContactSensorConfig),

    // --- Global ---
    /// Gravitational potential energy `-sum_i m_i * (g · x_com_i)` [J] (`Pos`, dim 1).
    PotentialEnergy,
    /// Total rigid-body kinetic energy [J] (`Vel`, dim 1).
    KineticEnergy,
    /// Simulation clock [s] (`Pos`, dim 1).
    Clock,
    /// 2D pinhole pixel projection `[u, v]` [px] of `site` into `camera` (`Pos`, dim 2).
    CamProjection {
        /// Target site index.
        site: usize,
        /// Observing camera index.
        camera: usize,
    },
    /// Containment indicator (`1.0` if `target`'s origin lies inside `site`'s shape,
    /// `0.0` otherwise; MuJoCo `mjSENS_INSIDESITE`, `enclosed="false"`) (`Pos`, dim 1).
    InsideSite {
        /// Observed frame whose origin is tested for containment.
        target: FrameRef,
        /// Containing site index in [`SensorScene::sites`].
        site: usize,
    },
    /// Signed directed Hausdorff convex-enclosure distance `d_H(target -> site)` `[m]`
    /// via 6-seed Riemannian `S^2` ascent (`mjc_hausdorff`; MuJoCo `mjSENS_INSIDESITE`
    /// with `enclosed="true"`): `<= 0.0` when `target` is fully enclosed inside `site`,
    /// `> 0.0` by exact protrusion distance `[m]` when any point of `target` lies outside
    /// (`Pos`, dim 1, `Real`).
    ///
    /// Supports `FrameRef::Geom`, `FrameRef::Site`, `FrameRef::BodyCom` (max over owning
    /// link's geoms), and `FrameRef::XBody` (max over subtree geoms).
    InsideSiteEnclosed {
        /// Observed convex geom, site, body, or subtree whose full convex enclosure is measured.
        target: FrameRef,
        /// Containing convex site index in [`SensorScene::sites`].
        site: usize,
    },
    /// Single-ray distance along `site`'s local `+Z` axis to the nearest geom not on
    /// `site`'s own body (`>= 0.0` on hit, `-1.0` on miss; MuJoCo `mjSENS_RANGEFINDER`)
    /// (`Pos`, dim 1).
    Rangefinder {
        /// Mounting site index (`+Z` is the ray cast direction).
        site: usize,
    },
    /// Multi-field site rangefinder emitting selected `RayDataFieldMask` fields (`Pos`, `R3`).
    RangefinderFields {
        /// Mounting site index (`+Z` is the ray cast direction).
        site: usize,
        /// Selected ray fields in canonical `fillRaydata` order.
        data_mask: RayDataFieldMask,
    },
    /// Multi-ray camera rangefinder / depth / LiDAR sensor (`<rangefinder camera="..." data="..."/>`,
    /// `Pos`, `dim = width * height * data_mask.scalar_dim()`, `R3`).
    CameraRangefinder {
        /// Observing camera index in [`SensorScene::cameras`].
        camera: usize,
        /// Image width in pixels (`> 0`).
        width: usize,
        /// Image height in pixels (`> 0`).
        height: usize,
        /// Selected per-pixel ray fields in canonical `fillRaydata` order.
        data_mask: RayDataFieldMask,
    },
    /// Multi-dimensional actuator length/position (e.g. 3D `SO(3)` actuators; `Pos`, `R3`).
    ActuatorPosMulti {
        /// Actuator index.
        actuator: usize,
        /// Flat start offset in `inputs.actuator_pos`.
        offset: usize,
        /// Output dimension (`>= 1`, e.g. `3` for `SO(3)`).
        dim: usize,
    },
    /// Multi-dimensional actuator velocity (e.g. 3D `SO(3)` actuators; `Vel`, `R3`).
    ActuatorVelMulti {
        /// Actuator index.
        actuator: usize,
        /// Flat start offset in `inputs.actuator_vel`.
        offset: usize,
        /// Output dimension (`>= 1`).
        dim: usize,
    },
    /// Multi-dimensional actuator output force/torque (e.g. 3D `SO(3)` actuators; `Acc`, `R3`).
    ActuatorFrcMulti {
        /// Actuator index.
        actuator: usize,
        /// Flat start offset in `inputs.actuator_frc`.
        offset: usize,
        /// Output dimension (`>= 1`).
        dim: usize,
    },
    /// Mesh-vertex tactile taxel array (`mjSENS_TACTILE`: `channels * taxel_count`
    /// scalars laid out as `[depth[0..N], slip_t1[0..N], slip_t2[0..N]]`; `Vel`).
    /// Evaluated against live colliding primitives, `ParametricSdf`, and `OctreeSdf`
    /// geoms by `fs-runtime` (zero-filled in pure `fs-mbd` evaluation).
    Tactile {
        /// Sensorized geom index (excluded from self-contact).
        geom: usize,
        /// Number of taxel vertices on the sensor mesh (`> 0`).
        taxel_count: usize,
        /// Channels per taxel (`1` depth-only or `3` `[depth, slip_t1, slip_t2]`).
        channels: usize,
    },
    /// Scoped plugin sensor (`mjSENS_PLUGIN`, e.g. `mujoco.sensor.touch_grid`; 48/49 `R3`).
    Plugin {
        /// Caller-assigned plugin sensor slot index.
        plugin_id: usize,
        /// Stage at which this plugin sensor evaluates (`Pos`, `Vel`, or `Acc`).
        stage: SensorStage,
        /// Output scalar dimension.
        dim: usize,
    },
    /// Scoped user-callback sensor (`mjSENS_USER`; 49/49 `R3`).
    User {
        /// Caller-assigned user sensor slot index.
        user_id: usize,
        /// Stage at which this user sensor evaluates (`Pos`, `Vel`, or `Acc`).
        stage: SensorStage,
        /// Output scalar dimension.
        dim: usize,
    },
}

impl RoboticsSensorKind {
    /// Earliest simulation stage required for this sensor.
    #[must_use]
    pub const fn stage(self) -> SensorStage {
        match self {
            Self::Magnetometer { .. }
            | Self::JointPos { .. }
            | Self::BallQuat { .. }
            | Self::ActuatorPos { .. }
            | Self::JointLimitPos { .. }
            | Self::TendonPos { .. }
            | Self::TendonLimitPos { .. }
            | Self::FramePos { .. }
            | Self::FrameQuat { .. }
            | Self::FrameAxis { .. }
            | Self::SubtreeCom { .. }
            | Self::GeomDist { .. }
            | Self::GeomNormal { .. }
            | Self::GeomFromTo { .. }
            | Self::PotentialEnergy
            | Self::Clock
            | Self::CamProjection { .. }
            | Self::InsideSite { .. }
            | Self::InsideSiteEnclosed { .. }
            | Self::Rangefinder { .. }
            | Self::RangefinderFields { .. }
            | Self::CameraRangefinder { .. }
            | Self::ActuatorPosMulti { .. } => SensorStage::Pos,

            Self::Gyro { .. }
            | Self::Velocimeter { .. }
            | Self::JointVel { .. }
            | Self::BallAngVel { .. }
            | Self::ActuatorVel { .. }
            | Self::ActuatorVelMulti { .. }
            | Self::JointLimitVel { .. }
            | Self::TendonVel { .. }
            | Self::TendonLimitVel { .. }
            | Self::FrameLinVel { .. }
            | Self::FrameAngVel { .. }
            | Self::SubtreeLinVel { .. }
            | Self::SubtreeAngMom { .. }
            | Self::KineticEnergy
            | Self::Tactile { .. } => SensorStage::Vel,

            Self::Accelerometer { .. }
            | Self::Force { .. }
            | Self::Torque { .. }
            | Self::Touch { .. }
            | Self::ActuatorFrc { .. }
            | Self::ActuatorFrcMulti { .. }
            | Self::JointActFrc { .. }
            | Self::JointLimitFrc { .. }
            | Self::TendonActFrc { .. }
            | Self::TendonLimitFrc { .. }
            | Self::FrameLinAcc { .. }
            | Self::FrameAngAcc { .. } => SensorStage::Acc,

            Self::Contact(cfg) => cfg.stage(),
            Self::Plugin { stage, .. } | Self::User { stage, .. } => stage,
        }
    }

    /// Number of contiguous `f64` scalars produced by this sensor.
    #[must_use]
    pub const fn dim(self) -> usize {
        match self {
            Self::Touch { .. }
            | Self::JointPos { .. }
            | Self::JointVel { .. }
            | Self::ActuatorPos { .. }
            | Self::ActuatorVel { .. }
            | Self::ActuatorFrc { .. }
            | Self::JointActFrc { .. }
            | Self::JointLimitPos { .. }
            | Self::JointLimitVel { .. }
            | Self::JointLimitFrc { .. }
            | Self::TendonPos { .. }
            | Self::TendonVel { .. }
            | Self::TendonActFrc { .. }
            | Self::TendonLimitPos { .. }
            | Self::TendonLimitVel { .. }
            | Self::TendonLimitFrc { .. }
            | Self::GeomDist { .. }
            | Self::PotentialEnergy
            | Self::KineticEnergy
            | Self::Clock
            | Self::InsideSite { .. }
            | Self::InsideSiteEnclosed { .. }
            | Self::Rangefinder { .. } => 1,

            Self::CamProjection { .. } => 2,

            Self::Accelerometer { .. }
            | Self::Gyro { .. }
            | Self::Velocimeter { .. }
            | Self::Force { .. }
            | Self::Torque { .. }
            | Self::Magnetometer { .. }
            | Self::BallAngVel { .. }
            | Self::FramePos { .. }
            | Self::FrameAxis { .. }
            | Self::FrameLinVel { .. }
            | Self::FrameAngVel { .. }
            | Self::FrameLinAcc { .. }
            | Self::FrameAngAcc { .. }
            | Self::SubtreeCom { .. }
            | Self::SubtreeLinVel { .. }
            | Self::SubtreeAngMom { .. }
            | Self::GeomNormal { .. } => 3,

            Self::BallQuat { .. } | Self::FrameQuat { .. } => 4,

            Self::GeomFromTo { .. } => 6,

            Self::Contact(cfg) => cfg.output_dim(),
            Self::RangefinderFields { data_mask, .. } => data_mask.scalar_dim(),
            Self::CameraRangefinder {
                width,
                height,
                data_mask,
                ..
            } => width
                .saturating_mul(height)
                .saturating_mul(data_mask.scalar_dim()),
            Self::ActuatorPosMulti { dim, .. }
            | Self::ActuatorVelMulti { dim, .. }
            | Self::ActuatorFrcMulti { dim, .. }
            | Self::Plugin { dim, .. }
            | Self::User { dim, .. } => dim,
            Self::Tactile {
                taxel_count,
                channels,
                ..
            } => taxel_count.saturating_mul(channels),
        }
    }

    /// Numeric domain governing cutoff clamping.
    #[must_use]
    pub const fn data_type(self) -> SensorDataType {
        match self {
            Self::Touch { .. }
            | Self::KineticEnergy
            | Self::Clock
            | Self::InsideSite { .. }
            | Self::Rangefinder { .. } => SensorDataType::Positive,
            Self::FrameAxis { .. } | Self::GeomNormal { .. } => SensorDataType::Axis,
            Self::BallQuat { .. } | Self::FrameQuat { .. } => SensorDataType::Quaternion,
            _ => SensorDataType::Real,
        }
    }

    /// Whether evaluating this sensor requires [`rne_post_constraint`].
    #[must_use]
    pub const fn needs_rne_post_constraint(self) -> bool {
        matches!(
            self,
            Self::Accelerometer { .. }
                | Self::Force { .. }
                | Self::Torque { .. }
                | Self::FrameLinAcc { .. }
                | Self::FrameAngAcc { .. }
        )
    }

    /// Base SI dimension exponents `[m, kg, s, K, A, mol]` matching FrankenSim conventions.
    ///
    /// For joint/actuator quantities whose unit depends on revolute vs prismatic type,
    /// returns dimensionless `[0; 6]` here; callers with access to `ArticulatedModel`
    /// may query the owning [`JointKind`].
    #[must_use]
    pub const fn si_dims(self) -> [i8; 6] {
        match self {
            Self::Accelerometer { .. } | Self::FrameLinAcc { .. } => [1, 0, -2, 0, 0, 0],
            Self::Gyro { .. } | Self::BallAngVel { .. } | Self::FrameAngVel { .. } => {
                [0, 0, -1, 0, 0, 0]
            }
            Self::FrameAngAcc { .. } => [0, 0, -2, 0, 0, 0],
            Self::Velocimeter { .. }
            | Self::FrameLinVel { .. }
            | Self::SubtreeLinVel { .. }
            | Self::TendonVel { .. }
            | Self::TendonLimitVel { .. } => [1, 0, -1, 0, 0, 0],
            Self::Force { .. }
            | Self::Touch { .. }
            | Self::TendonActFrc { .. }
            | Self::TendonLimitFrc { .. } => [1, 1, -2, 0, 0, 0],
            Self::Torque { .. } | Self::PotentialEnergy | Self::KineticEnergy => {
                [2, 1, -2, 0, 0, 0]
            }
            Self::Magnetometer { .. } => [0, 1, -2, 0, -1, 0],
            Self::FramePos { .. }
            | Self::SubtreeCom { .. }
            | Self::GeomDist { .. }
            | Self::GeomFromTo { .. }
            | Self::InsideSiteEnclosed { .. }
            | Self::Rangefinder { .. }
            | Self::TendonPos { .. }
            | Self::TendonLimitPos { .. } => [1, 0, 0, 0, 0, 0],
            Self::SubtreeAngMom { .. } => [2, 1, -1, 0, 0, 0],
            Self::Clock => [0, 0, 1, 0, 0, 0],
            _ => [0, 0, 0, 0, 0, 0],
        }
    }
}

/// One authored sensor binding inside a [`SensorBankSpec`] (pure physics spec, no noise sampling).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorBinding {
    /// Sensor kind and target indices.
    pub kind: RoboticsSensorKind,
    /// Optional positive cutoff limit (`None` or `<= 0` disables clamping; for `GeomDist`,
    /// `GeomNormal`, and `GeomFromTo`, sets the positive search radius [m]).
    pub cutoff: Option<f64>,
    /// Starting scalar offset in the flat `sensordata` slice.
    pub offset: usize,
}

impl SensorBinding {
    /// Construct a binding at `offset` with optional positive `cutoff`.
    #[must_use]
    pub const fn new(kind: RoboticsSensorKind, cutoff: Option<f64>, offset: usize) -> Self {
        Self {
            kind,
            cutoff,
            offset,
        }
    }
}

/// Read-only snapshot of step state consumed by [`rne_post_constraint`] and sensor evaluators.
pub struct SensorInputs<'a> {
    /// Simulation clock [s].
    pub time_s: f64,
    /// Prescribed base boundary state.
    pub base: BaseState,
    /// Generalized coordinates `qpos` (length `model.qpos_count()`).
    pub qpos: &'a [f64],
    /// Generalized velocities `qvel` (length `model.dof_count()`).
    pub qvel: &'a [f64],
    /// Generalized accelerations `qacc` (length `model.dof_count()`).
    pub qacc: &'a [f64],
    /// World gravity acceleration vector [m/s²] (e.g. `[0, 0, -9.81]`).
    pub gravity_world: Vec3,
    /// World uniform magnetic flux density `B_world` [T] for `Magnetometer`.
    pub magnetic_world: [f64; 3],
    /// Forward kinematics receipt consistent with `(base, qpos, qvel)`.
    pub kinematics: &'a Kinematics,
    /// Applied per-link external wrenches in **body frame about link origin** (length `0` or `nbody`).
    pub xfrc_applied_body: &'a [Wrench],
    /// Optional applied per-link external wrenches in **world frame about link COM** (length `0` or `nbody`).
    pub xfrc_applied_world_com: &'a [Wrench],
    /// Rigid contacts for the current step.
    pub contacts: &'a [SensorContact],
    /// Optional active equality constraints paired with solved multipliers `lambda`
    /// in `M qacc + bias = tau + J^T lambda` convention matching [`crate::articulated::equality`].
    pub equalities: Option<(&'a EqualitySet, &'a [f64])>,
    /// Optional spatial tendon external point wrenches.
    pub tendon_wrenches: &'a [SpatialTendonWrench],
    /// Optional actuator transmission positions.
    pub actuator_pos: &'a [f64],
    /// Optional actuator transmission velocities.
    pub actuator_vel: &'a [f64],
    /// Optional actuator output forces/torques.
    pub actuator_frc: &'a [f64],
    /// Optional net actuator generalized forces in `qvel` order (`nv`).
    pub qfrc_actuator: &'a [f64],
    /// Optional per-link joint-limit signed position margins (`nbody`).
    pub joint_limit_pos: &'a [f64],
    /// Optional per-link joint-limit constraint velocities (`nbody`).
    pub joint_limit_vel: &'a [f64],
    /// Optional per-link joint-limit constraint forces (`nbody`).
    pub joint_limit_frc: &'a [f64],
    /// Optional tendon positions [m].
    pub tendon_pos: &'a [f64],
    /// Optional tendon velocities [m/s].
    pub tendon_vel: &'a [f64],
    /// Optional net tendon actuator forces [N].
    pub tendon_act_frc: &'a [f64],
    /// Optional tendon limit position margins [m].
    pub tendon_limit_pos: &'a [f64],
    /// Optional tendon limit velocities [m/s].
    pub tendon_limit_vel: &'a [f64],
    /// Optional tendon limit forces [N].
    pub tendon_limit_frc: &'a [f64],
    /// Optional precomputed signed-distance overrides for complex leaf pairs.
    pub pair_distance_overrides: &'a [PairDistanceSample],
    /// Optional precomputed rangefinder raycast overrides for scenes with non-primitive geoms.
    pub rangefinder_overrides: &'a [RangefinderSample],
    /// Optional caller-supplied full-scene `(distance, normal)` site ray overrides (`R3`).
    pub site_ray_overrides: &'a [SiteRaySample],
    /// Optional caller-supplied pre-packed camera rangefinder buffers (`R3`).
    pub camera_rangefinder_overrides: &'a [CameraRangefinderSample<'a>],
    /// Optional triangle mesh zones indexed by [`SiteShape::Mesh::mesh_index`] (`R3`).
    pub site_meshes: &'a [SiteMeshRef<'a>],
    /// Extra elastic potential energy `[J]` (tendon springs, plastic-shifted springs, flex
    /// elastic strain energy) summed into [`RoboticsSensorKind::PotentialEnergy`] (`R3`).
    pub extra_potential_energy_j: f64,
    /// Optional per-tree awake mask (`len == 0` disables sleep filtering; when non-empty,
    /// `evaluate_stage` skips sensors bound strictly to sleeping trees, preserving cached
    /// `sensordata` slots — `R3`).
    pub tree_awake: &'a [bool],
    /// Optional scoped [`SensorPlugin`] evaluator (`R3`).
    pub plugin_evaluator: Option<&'a dyn SensorPlugin>,
    /// Optional scoped [`UserSensorCallback`] evaluator (`R3`).
    pub user_evaluator: Option<&'a dyn UserSensorCallback>,
}

impl<'a> SensorInputs<'a> {
    /// Construct minimal inputs with zeroed optional actuator/tendon/equality/contact slices.
    #[must_use]
    pub fn minimal(
        time_s: f64,
        base: BaseState,
        qpos: &'a [f64],
        qvel: &'a [f64],
        qacc: &'a [f64],
        gravity_world: Vec3,
        kinematics: &'a Kinematics,
    ) -> Self {
        Self {
            time_s,
            base,
            qpos,
            qvel,
            qacc,
            gravity_world,
            magnetic_world: [0.0, 0.0, 0.0],
            kinematics,
            xfrc_applied_body: &[],
            xfrc_applied_world_com: &[],
            contacts: &[],
            equalities: None,
            tendon_wrenches: &[],
            actuator_pos: &[],
            actuator_vel: &[],
            actuator_frc: &[],
            qfrc_actuator: &[],
            joint_limit_pos: &[],
            joint_limit_vel: &[],
            joint_limit_frc: &[],
            tendon_pos: &[],
            tendon_vel: &[],
            tendon_act_frc: &[],
            tendon_limit_pos: &[],
            tendon_limit_vel: &[],
            tendon_limit_frc: &[],
            pair_distance_overrides: &[],
            rangefinder_overrides: &[],
            site_ray_overrides: &[],
            camera_rangefinder_overrides: &[],
            site_meshes: &[],
            extra_potential_energy_j: 0.0,
            tree_awake: &[],
            plugin_evaluator: None,
            user_evaluator: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ContactMatchEntry {
    criterion: f64,
    contact_id: u64,
    index: usize,
    flip: bool,
}

/// Caller-owned, zero-`RefCell` lazy scratch cache for 3-stage robotics sensor evaluation.
///
/// Call [`Self::begin_step`] whenever the underlying simulation state changes to reset
/// the lazy guards `flg_rnepost`, `flg_subtree_com`, and `flg_subtree_vel` without
/// freeing allocated capacity.
pub struct SensorEvalCache {
    workspace: ArticulatedWorkspace,
    /// Lazy guard: `true` once [`rne_post_constraint`] has executed for the current step.
    pub flg_rnepost: bool,
    /// Lazy guard: `true` once subtree mass & COM have been computed for the current step.
    pub flg_subtree_com: bool,
    /// Lazy guard: `true` once subtree linear velocity & angular momentum have been computed.
    pub flg_subtree_vel: bool,
    /// Cumulative count of [`rne_post_constraint`] evaluations (for lazy-guard verification).
    pub rnepost_eval_count: u64,
    /// Cumulative count of lazy `subtree_vel` evaluations.
    pub subtree_vel_eval_count: u64,
    /// Accumulated external wrenches per link in body coordinates about link origin.
    pub cfrc_ext_body: Vec<Wrench>,
    /// Gravity-shifted spatial acceleration (`cacc_lin` initialized with `-gravity`) in body frame.
    pub cacc_body: Vec<Twist>,
    /// Contact- and constraint-inclusive backward-propagated joint interaction wrenches in child body frame.
    pub cfrc_int_body: Vec<Wrench>,
    /// Generalized joint force projection `S^T cfrc_int` from the latest post-constraint RNE pass.
    pub cfrc_generalized: Vec<f64>,
    /// Subtree total mass per link [kg].
    pub subtree_mass: Vec<f64>,
    /// Subtree center of mass per link in world frame [m].
    pub subtree_com: Vec<[f64; 3]>,
    /// Subtree center-of-mass linear velocity per link in world frame [m/s].
    pub subtree_linvel: Vec<[f64; 3]>,
    /// Subtree angular momentum about `subtree_com[i]` in world axes [kg·m²/s].
    pub subtree_angmom: Vec<[f64; 3]>,
    // Internal reusable double-double accumulators (no per-step heap allocations).
    dd_mass: Vec<Dd>,
    dd_vec3: Vec<[Dd; 3]>,
    dd_ang: Vec<[Dd; 3]>,
    body_com_world: Vec<[f64; 3]>,
    body_vel_world: Vec<[f64; 3]>,
    contact_matches: Vec<ContactMatchEntry>,
}

impl SensorEvalCache {
    /// Allocate reusable scratch sized for `model`.
    #[must_use]
    pub fn new(model: &ArticulatedModel) -> Self {
        let n = model.link_count();
        let nv = model.dof_count();
        Self {
            workspace: ArticulatedWorkspace::new(model),
            flg_rnepost: false,
            flg_subtree_com: false,
            flg_subtree_vel: false,
            rnepost_eval_count: 0,
            subtree_vel_eval_count: 0,
            cfrc_ext_body: vec![Wrench::default(); n],
            cacc_body: vec![Twist::zero(); n],
            cfrc_int_body: vec![Wrench::default(); n],
            cfrc_generalized: vec![0.0; nv],
            subtree_mass: vec![0.0; n],
            subtree_com: vec![[0.0; 3]; n],
            subtree_linvel: vec![[0.0; 3]; n],
            subtree_angmom: vec![[0.0; 3]; n],
            dd_mass: vec![Dd::ZERO; n],
            dd_vec3: vec![[Dd::ZERO; 3]; n],
            dd_ang: vec![[Dd::ZERO; 3]; n],
            body_com_world: vec![[0.0; 3]; n],
            body_vel_world: vec![[0.0; 3]; n],
            contact_matches: Vec::new(),
        }
    }

    /// Pre-reserve contact match scratch capacity so [`evaluate_stage`] performs zero
    /// heap allocations when `contacts.len() <= max_contacts`.
    pub fn reserve_contacts(&mut self, max_contacts: usize) {
        if self.contact_matches.capacity() < max_contacts {
            self.contact_matches
                .reserve(max_contacts - self.contact_matches.len());
        }
    }

    /// Clear per-step lazy computation flags before starting a new simulation state.
    pub fn begin_step(&mut self) {
        self.flg_rnepost = false;
        self.flg_subtree_com = false;
        self.flg_subtree_vel = false;
    }

    /// Return `cfrc_int_body[link]` rotated to world axes about link `link`'s origin.
    pub fn cfrc_int_world_at_link_origin(
        &self,
        link: usize,
        kinematics: &Kinematics,
    ) -> Result<Wrench, SensorError> {
        let n = self.cfrc_int_body.len();
        if link >= n || link >= kinematics.world_from_link.len() {
            return Err(SensorError::InvalidIndex {
                kind: "link",
                index: link,
                count: n,
            });
        }
        let rot = kinematics.world_from_link[link].rotation().matrix();
        let w = self.cfrc_int_body[link];
        Ok(Wrench::new(
            from_arr(mat3_mul_vec(rot, to_arr(w.torque))),
            from_arr(mat3_mul_vec(rot, to_arr(w.force))),
        ))
    }
}

/// Compute the exact quaternion-adjoint world torque for a MuJoCo `mjEQ_WELD` rotational
/// constraint block:
///
/// `tau_world = 0.5 * s * torquescale * vec(q_b * pure(multiplier) * conj(q_a * relpose))`
///
/// where `s ∈ {-1, +1}` is the canonical positive-first-component sign of
/// `q_b^{-1} * q_a * relpose`, matching [`crate::articulated::equality::EqualityConstraint::Weld`]
/// for exact antipodal double-cover invariance and exact duality
/// `multiplier · (J_rot * qvel) == tau_world · (omega_a - omega_b)`.
#[must_use]
pub fn weld_adjoint_torque_world(
    qa: So3,
    qb: So3,
    relpose: So3,
    torquescale: f64,
    multiplier: [f64; 3],
) -> [f64; 3] {
    let qa_q = *qa.as_quat();
    let qb_q = *qb.as_quat();
    let rel_q = *relpose.as_quat();
    let q_rhs = quat_mul(qa_q, rel_q);
    let q_err = quat_mul(quat_conj(qb_q), q_rhs);
    let s = quat_canonical_sign(q_err);
    let q_f = Quat {
        w: 0.0,
        x: multiplier[0],
        y: multiplier[1],
        z: multiplier[2],
    };
    let q_tau = quat_mul(quat_mul(qb_q, q_f), quat_conj(q_rhs));
    let factor = 0.5 * s * torquescale;
    [factor * q_tau.x, factor * q_tau.y, factor * q_tau.z]
}

/// Run lazy post-constraint recursive Newton-Euler (`mj_rnePostConstraint`,
/// `/tmp/mujoco/src/engine/engine_core_smooth.c:3035-3303`).
///
/// Returns `Ok(false)` immediately without recomputing if `cache.flg_rnepost` is already `true`.
/// Returns `Ok(true)` when it computes and populates `cfrc_ext_body`, `cacc_body`
/// (initialized with `cacc_lin = -gravity` so accelerometers yield exact proper acceleration),
/// `cfrc_int_body` (exact contact- and equality-inclusive joint interaction wrenches), and
/// `cfrc_generalized`.
pub fn rne_post_constraint(
    model: &ArticulatedModel,
    inputs: &SensorInputs<'_>,
    cache: &mut SensorEvalCache,
) -> Result<bool, SensorError> {
    if cache.flg_rnepost {
        return Ok(false);
    }
    let n = model.link_count();
    let nv = model.dof_count();
    if cache.cfrc_ext_body.len() != n || cache.cfrc_generalized.len() != nv {
        return Err(SensorError::LengthMismatch {
            field: "cache",
            expected: n,
            got: cache.cfrc_ext_body.len(),
        });
    }
    validate_kinematics(model, inputs.kinematics)?;
    validate_arr3(to_arr(inputs.gravity_world), "gravity_world")?;

    // 1. Clear and accumulate xfrc_applied (body-origin and optional world-COM).
    for slot in &mut cache.cfrc_ext_body {
        *slot = Wrench::default();
    }
    if !inputs.xfrc_applied_body.is_empty() {
        if inputs.xfrc_applied_body.len() != n {
            return Err(SensorError::LengthMismatch {
                field: "xfrc_applied_body",
                expected: n,
                got: inputs.xfrc_applied_body.len(),
            });
        }
        for (i, w) in inputs.xfrc_applied_body.iter().enumerate() {
            validate_arr3(to_arr(w.torque), "xfrc_applied_body.torque")?;
            validate_arr3(to_arr(w.force), "xfrc_applied_body.force")?;
            cache.cfrc_ext_body[i] = wrench_add(cache.cfrc_ext_body[i], *w);
        }
    }
    if !inputs.xfrc_applied_world_com.is_empty() {
        if inputs.xfrc_applied_world_com.len() != n {
            return Err(SensorError::LengthMismatch {
                field: "xfrc_applied_world_com",
                expected: n,
                got: inputs.xfrc_applied_world_com.len(),
            });
        }
        for (i, w) in inputs.xfrc_applied_world_com.iter().enumerate() {
            let fw = to_arr(w.force);
            let tw = to_arr(w.torque);
            validate_arr3(fw, "xfrc_applied_world_com.force")?;
            validate_arr3(tw, "xfrc_applied_world_com.torque")?;
            if v_norm_sq(fw) == 0.0 && v_norm_sq(tw) == 0.0 {
                continue;
            }
            let pose = inputs.kinematics.world_from_link[i];
            let com_w =
                body_point_to_world(pose, to_arr(model.links()[i].inertia().center_of_mass()));
            add_world_wrench_at_point(&mut cache.cfrc_ext_body[i], pose, com_w, fw, tw, 1.0);
        }
    }

    // 2. Accumulate active rigid contacts (opposite sign on side a, positive on side b).
    for c in inputs.contacts {
        if !c.active {
            continue;
        }
        validate_arr3(c.pos_world, "contact.pos_world")?;
        validate_arr3(c.force_local, "contact.force_local")?;
        validate_arr3(c.torque_local, "contact.torque_local")?;
        let basis = c.basis()?;
        let fw = contact_local_to_world(basis, c.force_local);
        let tw = contact_local_to_world(basis, c.torque_local);
        if let Some(ba) = c.body_a {
            if ba >= n {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: ba,
                    count: n,
                });
            }
            let pose_a = inputs.kinematics.world_from_link[ba];
            add_world_wrench_at_point(
                &mut cache.cfrc_ext_body[ba],
                pose_a,
                c.pos_world,
                fw,
                tw,
                -1.0,
            );
        }
        if let Some(bb) = c.body_b {
            if bb >= n {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: bb,
                    count: n,
                });
            }
            let pose_b = inputs.kinematics.world_from_link[bb];
            add_world_wrench_at_point(
                &mut cache.cfrc_ext_body[bb],
                pose_b,
                c.pos_world,
                fw,
                tw,
                1.0,
            );
        }
    }

    // 3. Accumulate active equality constraints (Connect, Weld, Distance, BodyPointNoSlip).
    if let Some((eq_set, multipliers)) = inputs.equalities {
        let active_rows = eq_set.validate(model)?;
        if multipliers.len() != active_rows {
            return Err(SensorError::LengthMismatch {
                field: "equality_multipliers",
                expected: active_rows,
                got: multipliers.len(),
            });
        }
        for &m in multipliers {
            if !m.is_finite() {
                return Err(SensorError::NonFinite {
                    field: "equality_multipliers",
                });
            }
        }
        let mut row = 0usize;
        for (constraint, &active) in eq_set.constraints().iter().zip(eq_set.eq_active()) {
            if !active {
                continue;
            }
            match constraint {
                EqualityConstraint::Connect {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                } => {
                    let fw = [multipliers[row], multipliers[row + 1], multipliers[row + 2]];
                    let pose_a = inputs.kinematics.world_from_link[*link_a];
                    let pa_w = body_point_to_world(pose_a, to_arr(*anchor_a));
                    add_world_wrench_at_point(
                        &mut cache.cfrc_ext_body[*link_a],
                        pose_a,
                        pa_w,
                        fw,
                        [0.0; 3],
                        1.0,
                    );
                    if let Some(lb) = link_b {
                        let pose_b = inputs.kinematics.world_from_link[*lb];
                        let pb_w = body_point_to_world(pose_b, to_arr(*anchor_b));
                        add_world_wrench_at_point(
                            &mut cache.cfrc_ext_body[*lb],
                            pose_b,
                            pb_w,
                            fw,
                            [0.0; 3],
                            -1.0,
                        );
                    }
                    row += 3;
                }
                EqualityConstraint::Weld {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                    relpose,
                    torquescale,
                } => {
                    let fw = [multipliers[row], multipliers[row + 1], multipliers[row + 2]];
                    let m_rot = [
                        multipliers[row + 3],
                        multipliers[row + 4],
                        multipliers[row + 5],
                    ];
                    let pose_a = inputs.kinematics.world_from_link[*link_a];
                    let qb = link_b.map_or_else(So3::identity, |lb| {
                        inputs.kinematics.world_from_link[lb].rotation()
                    });
                    let tw = weld_adjoint_torque_world(
                        pose_a.rotation(),
                        qb,
                        *relpose,
                        *torquescale,
                        m_rot,
                    );
                    let pa_w = body_point_to_world(pose_a, to_arr(*anchor_a));
                    add_world_wrench_at_point(
                        &mut cache.cfrc_ext_body[*link_a],
                        pose_a,
                        pa_w,
                        fw,
                        tw,
                        1.0,
                    );
                    if let Some(lb) = link_b {
                        let pose_b = inputs.kinematics.world_from_link[*lb];
                        let pb_w = body_point_to_world(pose_b, to_arr(*anchor_b));
                        add_world_wrench_at_point(
                            &mut cache.cfrc_ext_body[*lb],
                            pose_b,
                            pb_w,
                            fw,
                            tw,
                            -1.0,
                        );
                    }
                    row += 6;
                }
                EqualityConstraint::Distance {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                    ..
                } => {
                    let lam = multipliers[row];
                    let pose_a = inputs.kinematics.world_from_link[*link_a];
                    let pa_w = body_point_to_world(pose_a, to_arr(*anchor_a));
                    let pb_w = match link_b {
                        Some(lb) => body_point_to_world(
                            inputs.kinematics.world_from_link[*lb],
                            to_arr(*anchor_b),
                        ),
                        None => to_arr(*anchor_b),
                    };
                    let dir =
                        v_normalize(v_sub(pa_w, pb_w)).ok_or(SensorError::InvalidParameter {
                            what: "degenerate zero-length Distance equality in rne_post_constraint",
                        })?;
                    let fw = v_scale(dir, lam);
                    add_world_wrench_at_point(
                        &mut cache.cfrc_ext_body[*link_a],
                        pose_a,
                        pa_w,
                        fw,
                        [0.0; 3],
                        1.0,
                    );
                    if let Some(lb) = link_b {
                        let pose_b = inputs.kinematics.world_from_link[*lb];
                        add_world_wrench_at_point(
                            &mut cache.cfrc_ext_body[*lb],
                            pose_b,
                            pb_w,
                            fw,
                            [0.0; 3],
                            -1.0,
                        );
                    }
                    row += 1;
                }
                EqualityConstraint::BodyPointNoSlip {
                    link,
                    point_local,
                    direction_local,
                    ..
                } => {
                    let lam = multipliers[row];
                    let pose = inputs.kinematics.world_from_link[*link];
                    let d_local = v_normalize(to_arr(*direction_local)).ok_or(
                        SensorError::InvalidParameter {
                            what: "BodyPointNoSlip direction_local must be nonzero",
                        },
                    )?;
                    let d_world = mat3_mul_vec(pose.rotation().matrix(), d_local);
                    let p_world = body_point_to_world(pose, to_arr(*point_local));
                    add_world_wrench_at_point(
                        &mut cache.cfrc_ext_body[*link],
                        pose,
                        p_world,
                        v_scale(d_world, lam),
                        [0.0; 3],
                        1.0,
                    );
                    row += 1;
                }
                EqualityConstraint::JointPoly { .. }
                | EqualityConstraint::TendonPoly { .. }
                | EqualityConstraint::PfaffianRow { .. } => {
                    row += 1;
                }
            }
        }
    }

    // 4. Accumulate optional spatial tendon wrenches.
    for tw in inputs.tendon_wrenches {
        if tw.body >= n {
            return Err(SensorError::InvalidIndex {
                kind: "link",
                index: tw.body,
                count: n,
            });
        }
        validate_arr3(tw.point_world, "tendon_wrench.point_world")?;
        validate_arr3(tw.force_world, "tendon_wrench.force_world")?;
        validate_arr3(tw.torque_world, "tendon_wrench.torque_world")?;
        let pose = inputs.kinematics.world_from_link[tw.body];
        add_world_wrench_at_point(
            &mut cache.cfrc_ext_body[tw.body],
            pose,
            tw.point_world,
            tw.force_world,
            tw.torque_world,
            1.0,
        );
    }

    // 5. Forward + backward RNE pass via zero-alloc `inverse_dynamics_into`.
    //    `inverse_dynamics_into` initializes root spatial acceleration with `-gravity_base`,
    //    computes `I*cacc + cvel x* (I*cvel) - cfrc_ext`, and accumulates child wrenches
    //    backward onto parents for all JointKinds (Fixed, Revolute, Prismatic, Helical, Ball, Free).
    let id = inverse_dynamics_into(
        model,
        inputs.base,
        inputs.qpos,
        inputs.qvel,
        inputs.qacc,
        inputs.gravity_world,
        &cache.cfrc_ext_body,
        &mut cache.workspace,
    )?;
    cache.cacc_body.copy_from_slice(id.body_acceleration);
    cache.cfrc_int_body.copy_from_slice(id.body_wrench);
    cache.cfrc_generalized.copy_from_slice(id.generalized_force);
    cache.flg_rnepost = true;
    cache.rnepost_eval_count = cache.rnepost_eval_count.saturating_add(1);
    Ok(true)
}

/// Lazily compute subtree total masses and world centers of mass (`subtree_com`)
/// in double-double precision.
pub fn ensure_subtree_com(
    model: &ArticulatedModel,
    kinematics: &Kinematics,
    cache: &mut SensorEvalCache,
) -> Result<bool, SensorError> {
    if cache.flg_subtree_com {
        return Ok(false);
    }
    let n = model.link_count();
    validate_kinematics(model, kinematics)?;
    if cache.subtree_mass.len() != n {
        return Err(SensorError::LengthMismatch {
            field: "cache.subtree_mass",
            expected: n,
            got: cache.subtree_mass.len(),
        });
    }
    for i in 0..n {
        let inertia = model.links()[i].inertia();
        let m = inertia.mass();
        let com_w = body_point_to_world(
            kinematics.world_from_link[i],
            to_arr(inertia.center_of_mass()),
        );
        cache.body_com_world[i] = com_w;
        cache.dd_mass[i] = Dd::from_f64(m);
        cache.dd_vec3[i] = [
            Dd::from_f64(m) * Dd::from_f64(com_w[0]),
            Dd::from_f64(m) * Dd::from_f64(com_w[1]),
            Dd::from_f64(m) * Dd::from_f64(com_w[2]),
        ];
    }
    for i in (0..n).rev() {
        let m_tot = cache.dd_mass[i];
        let mx = cache.dd_vec3[i];
        if let Some(p) = model.links()[i].parent() {
            cache.dd_mass[p] = cache.dd_mass[p] + m_tot;
            for k in 0..3 {
                cache.dd_vec3[p][k] = cache.dd_vec3[p][k] + mx[k];
            }
        }
        let denom = if m_tot.to_f64() > SENSOR_MIN_VAL {
            m_tot
        } else {
            Dd::from_f64(SENSOR_MIN_VAL)
        };
        cache.subtree_mass[i] = m_tot.to_f64();
        cache.subtree_com[i] = [
            (mx[0] / denom).to_f64(),
            (mx[1] / denom).to_f64(),
            (mx[2] / denom).to_f64(),
        ];
    }
    cache.flg_subtree_com = true;
    Ok(true)
}

/// Lazily compute subtree COM linear velocity (`subtree_linvel`) and angular momentum
/// about each subtree's own COM (`subtree_angmom`, exact MuJoCo `mj_subtreeVel`,
/// `engine_core_smooth.c:2815-2895`) in double-double precision.
pub fn ensure_subtree_vel(
    model: &ArticulatedModel,
    kinematics: &Kinematics,
    cache: &mut SensorEvalCache,
) -> Result<bool, SensorError> {
    if cache.flg_subtree_vel {
        return Ok(false);
    }
    ensure_subtree_com(model, kinematics, cache)?;
    let n = model.link_count();
    for i in 0..n {
        let inertia = model.links()[i].inertia();
        let m = inertia.mass();
        let c = to_arr(inertia.center_of_mass());
        let twist = kinematics.body_twist[i];
        let omega_b = to_arr(twist.angular);
        let v_com_b = v_add(to_arr(twist.linear), v_cross(omega_b, c));
        let rot = kinematics.world_from_link[i].rotation().matrix();
        let v_com_w = mat3_mul_vec(rot, v_com_b);
        cache.body_vel_world[i] = v_com_w;
        cache.dd_vec3[i] = [
            Dd::from_f64(m) * Dd::from_f64(v_com_w[0]),
            Dd::from_f64(m) * Dd::from_f64(v_com_w[1]),
            Dd::from_f64(m) * Dd::from_f64(v_com_w[2]),
        ];
        let spin_b = mat3_mul_vec(inertia.inertia_com(), omega_b);
        let spin_w = mat3_mul_vec(rot, spin_b);
        cache.dd_ang[i] = [
            Dd::from_f64(spin_w[0]),
            Dd::from_f64(spin_w[1]),
            Dd::from_f64(spin_w[2]),
        ];
    }

    // Backward linear momentum -> subtree_linvel.
    for i in (0..n).rev() {
        let p_sub = cache.dd_vec3[i];
        if let Some(p) = model.links()[i].parent() {
            for k in 0..3 {
                cache.dd_vec3[p][k] = cache.dd_vec3[p][k] + p_sub[k];
            }
        }
        let inv_m = Dd::from_f64(1.0) / Dd::from_f64(cache.subtree_mass[i].max(SENSOR_MIN_VAL));
        cache.subtree_linvel[i] = [
            (p_sub[0] * inv_m).to_f64(),
            (p_sub[1] * inv_m).to_f64(),
            (p_sub[2] * inv_m).to_f64(),
        ];
    }

    // Backward Koenig parallel-axis angular momentum about each subtree's own COM.
    for i in (0..n).rev() {
        let m_i = model.links()[i].inertia().mass();
        let dx_i = dd_sub3(cache.body_com_world[i], cache.subtree_com[i]);
        let dv_i = dd_sub3(cache.body_vel_world[i], cache.subtree_linvel[i]);
        let dp_i = dd_scale3(dv_i, m_i);
        let dl_i = dd_cross3(dx_i, dp_i);
        for k in 0..3 {
            cache.dd_ang[i][k] = cache.dd_ang[i][k] + dl_i[k];
        }
        cache.subtree_angmom[i] = [
            cache.dd_ang[i][0].to_f64(),
            cache.dd_ang[i][1].to_f64(),
            cache.dd_ang[i][2].to_f64(),
        ];
        if let Some(p) = model.links()[i].parent() {
            let l_sub = cache.dd_ang[i];
            let dx_p = dd_sub3(cache.subtree_com[i], cache.subtree_com[p]);
            let dv_p = dd_sub3(cache.subtree_linvel[i], cache.subtree_linvel[p]);
            let dp_p = dd_scale3(dv_p, cache.subtree_mass[i]);
            let dl_p = dd_cross3(dx_p, dp_p);
            for k in 0..3 {
                cache.dd_ang[p][k] = cache.dd_ang[p][k] + l_sub[k] + dl_p[k];
            }
        }
    }

    cache.flg_subtree_vel = true;
    cache.subtree_vel_eval_count = cache.subtree_vel_eval_count.saturating_add(1);
    Ok(true)
}

/// Evaluate one sensor into `out[..kind.dim()]` and apply its optional `cutoff`.
///
/// Triggers [`rne_post_constraint`], [`ensure_subtree_com`], or [`ensure_subtree_vel`]
/// lazily if and only if required by `kind`.
pub fn evaluate_sensor(
    model: &ArticulatedModel,
    scene: &SensorScene,
    inputs: &SensorInputs<'_>,
    kind: RoboticsSensorKind,
    cutoff: Option<f64>,
    cache: &mut SensorEvalCache,
    out: &mut [f64],
) -> Result<(), SensorError> {
    let dim = kind.dim();
    if out.len() < dim {
        return Err(SensorError::BufferTooSmall {
            required: dim,
            actual: out.len(),
        });
    }
    if let Some(c) = cutoff
        && !c.is_finite()
    {
        return Err(SensorError::NonFinite { field: "cutoff" });
    }
    let dst = &mut out[..dim];
    validate_kinematics(model, inputs.kinematics)?;

    match kind {
        RoboticsSensorKind::Accelerometer { site } => {
            rne_post_constraint(model, inputs, cache)?;
            let s = get_site(scene, site)?;
            let acc_local = site_proper_acc_local(s, inputs, cache)?;
            dst.copy_from_slice(&acc_local);
        }
        RoboticsSensorKind::Gyro { site } => {
            let s = get_site(scene, site)?;
            let (omega_local, _) = site_velocity_local(s, inputs.kinematics)?;
            dst.copy_from_slice(&omega_local);
        }
        RoboticsSensorKind::Velocimeter { site } => {
            let s = get_site(scene, site)?;
            let (_, lin_local) = site_velocity_local(s, inputs.kinematics)?;
            dst.copy_from_slice(&lin_local);
        }
        RoboticsSensorKind::Force { site } => {
            rne_post_constraint(model, inputs, cache)?;
            let s = get_site(scene, site)?;
            let (_, f_site) = site_interaction_wrench_local(s, cache)?;
            dst.copy_from_slice(&f_site);
        }
        RoboticsSensorKind::Torque { site } => {
            rne_post_constraint(model, inputs, cache)?;
            let s = get_site(scene, site)?;
            let (tau_site, _) = site_interaction_wrench_local(s, cache)?;
            dst.copy_from_slice(&tau_site);
        }
        RoboticsSensorKind::Magnetometer { site } => {
            validate_arr3(inputs.magnetic_world, "magnetic_world")?;
            let (_, rot_w) =
                resolve_frame_pose(model, scene, inputs.kinematics, FrameRef::Site(site))?;
            dst.copy_from_slice(&mat3_mul_t_vec(rot_w.matrix(), inputs.magnetic_world));
        }
        RoboticsSensorKind::Touch { site } => {
            let s = get_site(scene, site)?;
            dst[0] = evaluate_touch(s, inputs)?;
        }
        RoboticsSensorKind::JointPos { link } => {
            let adr = scalar_qpos_adr(model, link)?;
            dst[0] = get_scalar(inputs.qpos, adr, "qpos")?;
        }
        RoboticsSensorKind::JointVel { link } => {
            let adr = scalar_dof_adr(model, link)?;
            dst[0] = get_scalar(inputs.qvel, adr, "qvel")?;
        }
        RoboticsSensorKind::BallQuat { link } => {
            let adr = ball_qpos_adr(model, link)?;
            if adr + 4 > inputs.qpos.len() {
                return Err(SensorError::LengthMismatch {
                    field: "qpos",
                    expected: model.qpos_count(),
                    got: inputs.qpos.len(),
                });
            }
            let q = normalize_quat4([
                inputs.qpos[adr],
                inputs.qpos[adr + 1],
                inputs.qpos[adr + 2],
                inputs.qpos[adr + 3],
            ])?;
            dst.copy_from_slice(&q);
        }
        RoboticsSensorKind::BallAngVel { link } => {
            let adr = ball_dof_adr(model, link)?;
            if adr + 3 > inputs.qvel.len() {
                return Err(SensorError::LengthMismatch {
                    field: "qvel",
                    expected: model.dof_count(),
                    got: inputs.qvel.len(),
                });
            }
            dst.copy_from_slice(&inputs.qvel[adr..adr + 3]);
        }
        RoboticsSensorKind::ActuatorPos { actuator } => {
            dst[0] = get_indexed(inputs.actuator_pos, actuator, "actuator")?;
        }
        RoboticsSensorKind::ActuatorVel { actuator } => {
            dst[0] = get_indexed(inputs.actuator_vel, actuator, "actuator")?;
        }
        RoboticsSensorKind::ActuatorFrc { actuator } => {
            dst[0] = get_indexed(inputs.actuator_frc, actuator, "actuator")?;
        }
        RoboticsSensorKind::ActuatorPosMulti { offset, dim, .. } => {
            let end = offset.checked_add(dim).ok_or(SensorError::InvalidParameter {
                what: "actuator_pos offset + dim overflow",
            })?;
            if end > inputs.actuator_pos.len() {
                return Err(SensorError::LengthMismatch {
                    field: "actuator_pos",
                    expected: end,
                    got: inputs.actuator_pos.len(),
                });
            }
            dst.copy_from_slice(&inputs.actuator_pos[offset..end]);
        }
        RoboticsSensorKind::ActuatorVelMulti { offset, dim, .. } => {
            let end = offset.checked_add(dim).ok_or(SensorError::InvalidParameter {
                what: "actuator_vel offset + dim overflow",
            })?;
            if end > inputs.actuator_vel.len() {
                return Err(SensorError::LengthMismatch {
                    field: "actuator_vel",
                    expected: end,
                    got: inputs.actuator_vel.len(),
                });
            }
            dst.copy_from_slice(&inputs.actuator_vel[offset..end]);
        }
        RoboticsSensorKind::ActuatorFrcMulti { offset, dim, .. } => {
            let end = offset.checked_add(dim).ok_or(SensorError::InvalidParameter {
                what: "actuator_frc offset + dim overflow",
            })?;
            if end > inputs.actuator_frc.len() {
                return Err(SensorError::LengthMismatch {
                    field: "actuator_frc",
                    expected: end,
                    got: inputs.actuator_frc.len(),
                });
            }
            dst.copy_from_slice(&inputs.actuator_frc[offset..end]);
        }
        RoboticsSensorKind::JointActFrc { link } => {
            let adr = scalar_dof_adr(model, link)?;
            dst[0] = get_scalar(inputs.qfrc_actuator, adr, "qfrc_actuator")?;
        }
        RoboticsSensorKind::JointLimitPos { link } => {
            check_link(model, link)?;
            dst[0] = optional_link_scalar(
                inputs.joint_limit_pos,
                link,
                model.link_count(),
                "joint_limit_pos",
            )?;
        }
        RoboticsSensorKind::JointLimitVel { link } => {
            check_link(model, link)?;
            dst[0] = optional_link_scalar(
                inputs.joint_limit_vel,
                link,
                model.link_count(),
                "joint_limit_vel",
            )?;
        }
        RoboticsSensorKind::JointLimitFrc { link } => {
            check_link(model, link)?;
            dst[0] = optional_link_scalar(
                inputs.joint_limit_frc,
                link,
                model.link_count(),
                "joint_limit_frc",
            )?;
        }
        RoboticsSensorKind::TendonPos { tendon } => {
            dst[0] = get_indexed(inputs.tendon_pos, tendon, "tendon")?;
        }
        RoboticsSensorKind::TendonVel { tendon } => {
            dst[0] = get_indexed(inputs.tendon_vel, tendon, "tendon")?;
        }
        RoboticsSensorKind::TendonActFrc { tendon } => {
            dst[0] = get_indexed(inputs.tendon_act_frc, tendon, "tendon")?;
        }
        RoboticsSensorKind::TendonLimitPos { tendon } => {
            dst[0] = get_indexed(inputs.tendon_limit_pos, tendon, "tendon")?;
        }
        RoboticsSensorKind::TendonLimitVel { tendon } => {
            dst[0] = get_indexed(inputs.tendon_limit_vel, tendon, "tendon")?;
        }
        RoboticsSensorKind::TendonLimitFrc { tendon } => {
            dst[0] = get_indexed(inputs.tendon_limit_frc, tendon, "tendon")?;
        }
        RoboticsSensorKind::FramePos { target, ref_frame } => {
            let (p_t, _) = resolve_frame_pose(model, scene, inputs.kinematics, target)?;
            let out_p = match ref_frame {
                None => p_t,
                Some(rf) => {
                    let (p_r, r_r) = resolve_frame_pose(model, scene, inputs.kinematics, rf)?;
                    mat3_mul_t_vec(r_r.matrix(), v_sub(p_t, p_r))
                }
            };
            dst.copy_from_slice(&out_p);
        }
        RoboticsSensorKind::FrameQuat { target, ref_frame } => {
            let (_, r_t) = resolve_frame_pose(model, scene, inputs.kinematics, target)?;
            let qt = *r_t.as_quat();
            let q = match ref_frame {
                None => [qt.w, qt.x, qt.y, qt.z],
                Some(rf) => {
                    let (_, r_r) = resolve_frame_pose(model, scene, inputs.kinematics, rf)?;
                    let qr = *r_r.as_quat();
                    let rel = quat_mul(quat_conj(qr), qt);
                    normalize_quat4([rel.w, rel.x, rel.y, rel.z])?
                }
            };
            dst.copy_from_slice(&q);
        }
        RoboticsSensorKind::FrameAxis {
            target,
            axis,
            ref_frame,
        } => {
            let (_, r_t) = resolve_frame_pose(model, scene, inputs.kinematics, target)?;
            let m = r_t.matrix().m;
            let col = axis as usize;
            let ax_w = [m[col], m[3 + col], m[6 + col]];
            let out_ax = match ref_frame {
                None => ax_w,
                Some(rf) => {
                    let (_, r_r) = resolve_frame_pose(model, scene, inputs.kinematics, rf)?;
                    mat3_mul_t_vec(r_r.matrix(), ax_w)
                }
            };
            dst.copy_from_slice(&out_ax);
        }
        RoboticsSensorKind::FrameLinVel { target, ref_frame } => {
            let (p_t, _, _, v_t) =
                resolve_frame_velocity_world(model, scene, inputs.kinematics, target)?;
            let out_v = match ref_frame {
                None => v_t,
                Some(rf) => {
                    let (p_r, r_r, w_r, v_r) =
                        resolve_frame_velocity_world(model, scene, inputs.kinematics, rf)?;
                    // d/dt [R_ref^T (p - p_ref)] = R_ref^T (v - v_ref + r x omega_ref)
                    // (MuJoCo engine_sensor.c:1160-1162; r x omega_ref = -(omega_ref x r)).
                    let r_vec = v_sub(p_t, p_r);
                    let coriolis = v_cross(r_vec, w_r);
                    let rel_v = v_add(v_sub(v_t, v_r), coriolis);
                    mat3_mul_t_vec(r_r.matrix(), rel_v)
                }
            };
            dst.copy_from_slice(&out_v);
        }
        RoboticsSensorKind::FrameAngVel { target, ref_frame } => {
            let (_, _, w_t, _) =
                resolve_frame_velocity_world(model, scene, inputs.kinematics, target)?;
            let out_w = match ref_frame {
                None => w_t,
                Some(rf) => {
                    let (_, r_r, w_r, _) =
                        resolve_frame_velocity_world(model, scene, inputs.kinematics, rf)?;
                    mat3_mul_t_vec(r_r.matrix(), v_sub(w_t, w_r))
                }
            };
            dst.copy_from_slice(&out_w);
        }
        RoboticsSensorKind::FrameLinAcc { target, ref_frame } => {
            rne_post_constraint(model, inputs, cache)?;
            let (p_t, _, _, v_t, _, a_t) =
                resolve_frame_acc_world(model, scene, inputs, cache, target)?;
            let out_a = match ref_frame {
                None => a_t,
                Some(rf) => {
                    let (p_r, r_r, w_r, v_r, alpha_r, a_r) =
                        resolve_frame_acc_world(model, scene, inputs, cache, rf)?;
                    // d^2/dt^2 [R_ref^T (p - p_ref)] =
                    //   R_ref^T (a - a_ref - alpha_ref x r - 2 omega_ref x (v - v_ref) + omega_ref x (omega_ref x r))
                    // Gravity cancels identically in (a_t - a_r).
                    let r_vec = v_sub(p_t, p_r);
                    let dv = v_sub(v_t, v_r);
                    let da = v_sub(a_t, a_r);
                    let euler = v_cross(alpha_r, r_vec);
                    let coriolis = v_scale(v_cross(w_r, dv), 2.0);
                    let centripetal = v_cross(w_r, v_cross(w_r, r_vec));
                    let rel_a = v_add(v_sub(v_sub(da, euler), coriolis), centripetal);
                    mat3_mul_t_vec(r_r.matrix(), rel_a)
                }
            };
            dst.copy_from_slice(&out_a);
        }
        RoboticsSensorKind::FrameAngAcc { target, ref_frame } => {
            rne_post_constraint(model, inputs, cache)?;
            let (_, _, w_t, _, alpha_t, _) =
                resolve_frame_acc_world(model, scene, inputs, cache, target)?;
            let out_alpha = match ref_frame {
                None => alpha_t,
                Some(rf) => {
                    let (_, r_r, w_r, _, alpha_r, _) =
                        resolve_frame_acc_world(model, scene, inputs, cache, rf)?;
                    let dw = v_sub(w_t, w_r);
                    let d_alpha = v_sub(alpha_t, alpha_r);
                    let rel_alpha = v_sub(d_alpha, v_cross(w_r, dw));
                    mat3_mul_t_vec(r_r.matrix(), rel_alpha)
                }
            };
            dst.copy_from_slice(&out_alpha);
        }
        RoboticsSensorKind::SubtreeCom { root_link } => {
            check_link(model, root_link)?;
            ensure_subtree_com(model, inputs.kinematics, cache)?;
            dst.copy_from_slice(&cache.subtree_com[root_link]);
        }
        RoboticsSensorKind::SubtreeLinVel { root_link } => {
            check_link(model, root_link)?;
            ensure_subtree_vel(model, inputs.kinematics, cache)?;
            dst.copy_from_slice(&cache.subtree_linvel[root_link]);
        }
        RoboticsSensorKind::SubtreeAngMom { root_link } => {
            check_link(model, root_link)?;
            ensure_subtree_vel(model, inputs.kinematics, cache)?;
            dst.copy_from_slice(&cache.subtree_angmom[root_link]);
        }
        RoboticsSensorKind::GeomDist { target1, target2 } => {
            let (dist, _) =
                evaluate_collision_targets(model, scene, inputs, target1, target2, cutoff)?;
            dst[0] = dist;
            return Ok(());
        }
        RoboticsSensorKind::GeomNormal { target1, target2 } => {
            let (_, fromto) =
                evaluate_collision_targets(model, scene, inputs, target1, target2, cutoff)?;
            let diff = [
                fromto[3] - fromto[0],
                fromto[4] - fromto[1],
                fromto[5] - fromto[2],
            ];
            let n = v_normalize(diff).unwrap_or([0.0; 3]);
            dst.copy_from_slice(&n);
            return Ok(());
        }
        RoboticsSensorKind::GeomFromTo { target1, target2 } => {
            let (_, fromto) =
                evaluate_collision_targets(model, scene, inputs, target1, target2, cutoff)?;
            dst.copy_from_slice(&fromto);
            return Ok(());
        }
        RoboticsSensorKind::Contact(cfg) => {
            evaluate_contact_sensor(model, scene, inputs, cfg, cache, dst)?;
            return Ok(());
        }
        RoboticsSensorKind::PotentialEnergy => {
            validate_arr3(to_arr(inputs.gravity_world), "gravity_world")?;
            if inputs.qpos.len() != model.qpos_count() {
                return Err(SensorError::LengthMismatch {
                    field: "qpos",
                    expected: model.qpos_count(),
                    got: inputs.qpos.len(),
                });
            }
            if inputs.qpos.iter().any(|v| !v.is_finite()) {
                return Err(SensorError::NonFinite { field: "qpos" });
            }
            let g = to_arr(inputs.gravity_world);
            let mut pe = Dd::ZERO;
            for (i, link) in model.links().iter().enumerate() {
                let inertia = link.inertia();
                let m = inertia.mass();
                let com_w = body_point_to_world(
                    inputs.kinematics.world_from_link[i],
                    to_arr(inertia.center_of_mass()),
                );
                let g_dot_x = Dd::from_f64(g[0]) * Dd::from_f64(com_w[0])
                    + Dd::from_f64(g[1]) * Dd::from_f64(com_w[1])
                    + Dd::from_f64(g[2]) * Dd::from_f64(com_w[2]);
                pe = pe - Dd::from_f64(m) * g_dot_x;
            }
            pe = pe + joint_spring_potential_dd(model, inputs.qpos).map_err(SensorError::Articulated)?;
            pe = pe
                + compliant_limit_potential_dd(model, inputs.qpos)
                    .map_err(SensorError::Articulated)?;
            if !inputs.extra_potential_energy_j.is_finite() {
                return Err(SensorError::NonFinite {
                    field: "extra_potential_energy_j",
                });
            }
            pe = pe + Dd::from_f64(inputs.extra_potential_energy_j);
            dst[0] = pe.to_f64();
        }
        RoboticsSensorKind::KineticEnergy => {
            if inputs.qvel.len() != model.dof_count() {
                return Err(SensorError::LengthMismatch {
                    field: "qvel",
                    expected: model.dof_count(),
                    got: inputs.qvel.len(),
                });
            }
            if inputs.qvel.iter().any(|v| !v.is_finite()) {
                return Err(SensorError::NonFinite { field: "qvel" });
            }
            let mut ke = Dd::ZERO;
            for (i, link) in model.links().iter().enumerate() {
                let inertia = link.inertia();
                let twist = inputs.kinematics.body_twist[i];
                let omega = to_arr(twist.angular);
                let v_com = v_add(
                    to_arr(twist.linear),
                    v_cross(omega, to_arr(inertia.center_of_mass())),
                );
                let lin = Dd::from_f64(0.5 * inertia.mass()) * Dd::from_f64(v_norm_sq(v_com));
                let i_omega = mat3_mul_vec(inertia.inertia_com(), omega);
                let rot = Dd::from_f64(0.5) * Dd::from_f64(v_dot(omega, i_omega));
                ke = ke + lin + rot;
            }
            ke = ke + armature_kinetic_energy_dd(model, inputs.qvel);
            dst[0] = ke.to_f64();
        }
        RoboticsSensorKind::Clock => {
            if !inputs.time_s.is_finite() {
                return Err(SensorError::NonFinite { field: "time_s" });
            }
            dst[0] = inputs.time_s;
        }
        RoboticsSensorKind::CamProjection { site, camera } => {
            let cam = get_camera(scene, camera)?;
            validate_camera(cam)?;
            let (target_pos, _) =
                resolve_frame_pose(model, scene, inputs.kinematics, FrameRef::Site(site))?;
            let (cam_pos, cam_rot) =
                resolve_frame_pose(model, scene, inputs.kinematics, FrameRef::Camera(camera))?;
            let uv = project_camera_pixel(target_pos, cam_pos, cam_rot.matrix(), cam);
            dst.copy_from_slice(&uv);
        }
        RoboticsSensorKind::InsideSite { target, site } => {
            let s = get_site(scene, site)?;
            validate_site_shape(s.shape)?;
            let target_pos = match target {
                FrameRef::BodyCom(link) if link < model.link_count() => {
                    // Massless body fallback: fall back to subtree_com when own mass <= 0 (`R3`).
                    if model.links()[link].inertia().mass() <= 0.0 {
                        ensure_subtree_com(model, inputs.kinematics, cache)?;
                        if cache.subtree_mass[link] > 0.0 {
                            cache.subtree_com[link]
                        } else {
                            resolve_frame_pose(model, scene, inputs.kinematics, target)?.0
                        }
                    } else {
                        resolve_frame_pose(model, scene, inputs.kinematics, target)?.0
                    }
                }
                _ => resolve_frame_pose(model, scene, inputs.kinematics, target)?.0,
            };
            let inside = point_inside_site_with_meshes(s, inputs.kinematics, inputs.site_meshes, target_pos)?;
            dst[0] = if inside { 1.0 } else { 0.0 };
        }
        RoboticsSensorKind::InsideSiteEnclosed { target, site } => {
            dst[0] = evaluate_inside_site_enclosed(model, scene, inputs.kinematics, target, site)?;
        }
        RoboticsSensorKind::Rangefinder { site } => {
            let _ = get_site(scene, site)?;
            dst[0] = match find_rangefinder_override(inputs.rangefinder_overrides, site) {
                Some(d) => {
                    if !d.is_finite() {
                        return Err(SensorError::NonFinite {
                            field: "rangefinder_override.distance",
                        });
                    }
                    if d < 0.0 && d != -1.0 {
                        return Err(SensorError::InvalidParameter {
                            what: "rangefinder_override.distance must be >= 0.0 or -1.0",
                        });
                    }
                    d
                }
                None => evaluate_rangefinder(scene, inputs.kinematics, site)?,
            };
        }
        RoboticsSensorKind::RangefinderFields { site, data_mask } => {
            let s = get_site(scene, site)?;
            let (origin, r_s) = site_world_pose(s, inputs.kinematics)?;
            let dir_w = [r_s.m[2], r_s.m[5], r_s.m[8]];
            let (dist, normal_w) = if let Some(ov) = inputs
                .site_ray_overrides
                .iter()
                .find(|sample| sample.site == site)
            {
                (ov.distance, ov.normal_world)
            } else if let Some(d) = find_rangefinder_override(inputs.rangefinder_overrides, site) {
                (d, [0.0; 3])
            } else {
                evaluate_rangefinder_with_normal(scene, inputs.kinematics, origin, dir_w, s.body)?
            };
            data_mask.fill_raydata(dst, dist, origin, dir_w, normal_w, None, None);
            return Ok(());
        }
        RoboticsSensorKind::CameraRangefinder {
            camera,
            width,
            height,
            data_mask,
        } => {
            let cam = get_camera(scene, camera)?;
            validate_camera(cam)?;
            if width != cam.resolution[0] as usize || height != cam.resolution[1] as usize {
                return Err(SensorError::InvalidParameter {
                    what: "CameraRangefinder width/height must match camera resolution",
                });
            }
            if let Some(ov) = inputs
                .camera_rangefinder_overrides
                .iter()
                .find(|s| s.camera == camera && s.data_mask == data_mask)
            {
                if ov.packed.len() != dst.len() {
                    return Err(SensorError::LengthMismatch {
                        field: "camera_rangefinder_override",
                        expected: dst.len(),
                        got: ov.packed.len(),
                    });
                }
                dst.copy_from_slice(ov.packed);
            } else {
                evaluate_camera_rangefinder_primitives(
                    model,
                    scene,
                    inputs.kinematics,
                    camera,
                    cam,
                    data_mask,
                    dst,
                )?;
            }
            return Ok(());
        }
        RoboticsSensorKind::Tactile { .. } => {
            // Runtime-evaluated by `fs-runtime::LoadedRoboticsScene::evaluate_sensors`
            // via `TactileTaxelSensor` over primitives, `ParametricSdf`, and `OctreeSdf`.
            dst.fill(0.0);
        }
        RoboticsSensorKind::Plugin { plugin_id, .. } => {
            if let Some(eval) = inputs.plugin_evaluator {
                eval.evaluate(plugin_id, model, scene, inputs, dst)?;
            } else {
                dst.fill(0.0);
            }
        }
        RoboticsSensorKind::User { user_id, .. } => {
            if let Some(eval) = inputs.user_evaluator {
                eval.evaluate(user_id, model, scene, inputs, dst)?;
            } else {
                dst.fill(0.0);
            }
        }
    }

    apply_cutoff(dst, kind, cutoff);
    Ok(())
}

/// Evaluate all sensors belonging to `stage` into a flat `sensordata` slice.
///
/// Only touches slots owned by sensors whose [`RoboticsSensorKind::stage`] equals `stage`.
pub fn evaluate_stage(
    model: &ArticulatedModel,
    scene: &SensorScene,
    inputs: &SensorInputs<'_>,
    bindings: &[SensorBinding],
    stage: SensorStage,
    cache: &mut SensorEvalCache,
    sensordata: &mut [f64],
) -> Result<usize, SensorError> {
    let mut evaluated = 0usize;
    for binding in bindings {
        if binding.kind.stage() != stage {
            continue;
        }
        let dim = binding.kind.dim();
        let end = binding
            .offset
            .checked_add(dim)
            .ok_or(SensorError::InvalidParameter {
                what: "sensor offset + dim overflow",
            })?;
        if end > sensordata.len() {
            return Err(SensorError::BufferTooSmall {
                required: end,
                actual: sensordata.len(),
            });
        }
        if !inputs.tree_awake.is_empty()
            && sensor_target_is_sleeping(model, scene, inputs.tree_awake, binding.kind)
        {
            continue;
        }
        evaluate_sensor(
            model,
            scene,
            inputs,
            binding.kind,
            binding.cutoff,
            cache,
            &mut sensordata[binding.offset..end],
        )?;
        evaluated += 1;
    }
    Ok(evaluated)
}

/// Evaluate all 3 stages (`Pos`, `Vel`, `Acc`) in canonical order for a new step.
///
/// Resets lazy guards via [`SensorEvalCache::begin_step`] before starting.
pub fn evaluate_all_stages(
    model: &ArticulatedModel,
    scene: &SensorScene,
    inputs: &SensorInputs<'_>,
    bindings: &[SensorBinding],
    cache: &mut SensorEvalCache,
    sensordata: &mut [f64],
) -> Result<(), SensorError> {
    cache.begin_step();
    evaluate_stage(
        model,
        scene,
        inputs,
        bindings,
        SensorStage::Pos,
        cache,
        sensordata,
    )?;
    evaluate_stage(
        model,
        scene,
        inputs,
        bindings,
        SensorStage::Vel,
        cache,
        sensordata,
    )?;
    evaluate_stage(
        model,
        scene,
        inputs,
        bindings,
        SensorStage::Acc,
        cache,
        sensordata,
    )?;
    Ok(())
}

/// Apply MuJoCo-compatible output cutoff clamping in place.
///
/// - `None` or `cutoff <= 0.0`: no clamping.
/// - `Contact`, `GeomFromTo`, `GeomNormal`, `Axis`, `Quaternion`: skipped.
/// - `GeomDist`: upper-capped at `cutoff` (preserves negative penetration distance).
/// - `Real`: clamped to `[-cutoff, +cutoff]`.
/// - `Positive`: clamped to `[0.0, +cutoff]`.
pub fn apply_cutoff(values: &mut [f64], kind: RoboticsSensorKind, cutoff: Option<f64>) {
    let Some(c) = cutoff else {
        return;
    };
    if !(c.is_finite() && c > 0.0) {
        return;
    }
    match kind {
        RoboticsSensorKind::Contact(_)
        | RoboticsSensorKind::GeomFromTo { .. }
        | RoboticsSensorKind::GeomNormal { .. } => return,
        RoboticsSensorKind::GeomDist { .. } | RoboticsSensorKind::Rangefinder { .. } => {
            for v in values {
                if *v > c {
                    *v = c;
                }
            }
            return;
        }
        _ => {}
    }
    match kind.data_type() {
        SensorDataType::Real => {
            for v in values {
                *v = v.clamp(-c, c);
            }
        }
        SensorDataType::Positive => {
            for v in values {
                *v = v.clamp(0.0, c);
            }
        }
        SensorDataType::Axis | SensorDataType::Quaternion => {}
    }
}

/// Compute total flat `sensordata` length required by a slice of [`SensorBinding`]s.
#[must_use]
pub fn total_sensor_dim(bindings: &[SensorBinding]) -> usize {
    bindings.iter().fold(0usize, |acc, b| {
        acc.max(b.offset.saturating_add(b.kind.dim()))
    })
}

/// Exact `SE(3)` coadjoint F/T wrench exposure integrator over a substep decimation window
/// (e.g. averaging 1 kHz physics substeps into a 200 Hz wrist/ankle F/T sensor readout).
///
/// Each sample wrench `w_k = (tau_k, f_k)` recorded in moving sensor frame `T_k = world_from_site(t_k)`
/// is transported into the inertial world frame by the exact coadjoint `Ad_{T_k}^{-T}`:
/// `f_world = R_k * f_k`, `tau_world = R_k * tau_k + p_k × f_world`,
/// and accumulated in double-double (`Dd`) precision.
///
/// At readout time in any target frame `T_out = world_from_target`, the group homomorphism
/// `Ad_{T_out^{-1} * T_k}^{-T} = Ad_{T_out^{-1}}^{-T} * Ad_{T_k}^{-T}` returns the exact
/// transported impulse and mean wrench in `T_out` with `O(1)` memory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrenchExposureIntegrator {
    impulse_torque_world: [Dd; 3],
    impulse_force_world: [Dd; 3],
    duration_s: Dd,
    sample_count: u64,
}

impl Default for WrenchExposureIntegrator {
    fn default() -> Self {
        Self::new()
    }
}

impl WrenchExposureIntegrator {
    /// Construct an empty exposure window.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            impulse_torque_world: [Dd::ZERO; 3],
            impulse_force_world: [Dd::ZERO; 3],
            duration_s: Dd::ZERO,
            sample_count: 0,
        }
    }

    /// Clear accumulated impulse and elapsed window duration.
    pub fn reset(&mut self) {
        self.impulse_torque_world = [Dd::ZERO; 3];
        self.impulse_force_world = [Dd::ZERO; 3];
        self.duration_s = Dd::ZERO;
        self.sample_count = 0;
    }

    /// Record a piecewise-constant (zero-order hold) sensor-frame wrench over `dt_s > 0`.
    pub fn record_substep(
        &mut self,
        world_from_site: Se3,
        wrench_site: Wrench,
        dt_s: f64,
    ) -> Result<(), SensorError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SensorError::InvalidParameter {
                what: "exposure substep dt_s must be finite and strictly positive",
            });
        }
        let (tw, fw) = coadjoint_to_world(world_from_site, wrench_site)?;
        let dt_dd = Dd::from_f64(dt_s);
        for k in 0..3 {
            self.impulse_torque_world[k] =
                self.impulse_torque_world[k] + Dd::from_f64(tw[k]) * dt_dd;
            self.impulse_force_world[k] = self.impulse_force_world[k] + Dd::from_f64(fw[k]) * dt_dd;
        }
        self.duration_s = self.duration_s + dt_dd;
        self.sample_count = self.sample_count.saturating_add(1);
        Ok(())
    }

    /// Record a trapezoidal-rule substep combining start `(pose0, w0)` and end `(pose1, w1)`
    /// sensor-frame wrenches over `dt_s > 0`.
    pub fn record_trapezoid(
        &mut self,
        pose0: Se3,
        w0: Wrench,
        pose1: Se3,
        w1: Wrench,
        dt_s: f64,
    ) -> Result<(), SensorError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(SensorError::InvalidParameter {
                what: "exposure substep dt_s must be finite and strictly positive",
            });
        }
        let (t0, f0) = coadjoint_to_world(pose0, w0)?;
        let (t1, f1) = coadjoint_to_world(pose1, w1)?;
        let half_dt = Dd::from_f64(0.5) * Dd::from_f64(dt_s);
        for k in 0..3 {
            let avg_t = Dd::from_f64(t0[k]) + Dd::from_f64(t1[k]);
            let avg_f = Dd::from_f64(f0[k]) + Dd::from_f64(f1[k]);
            self.impulse_torque_world[k] = self.impulse_torque_world[k] + avg_t * half_dt;
            self.impulse_force_world[k] = self.impulse_force_world[k] + avg_f * half_dt;
        }
        self.duration_s = self.duration_s + Dd::from_f64(dt_s);
        self.sample_count = self.sample_count.saturating_add(1);
        Ok(())
    }

    /// Record a discrete impulsive wrench (units `[N·m·s, N·s]`) directly at `world_from_site`
    /// without advancing `duration_s` (e.g. an instantaneous impact impulse inside the window).
    pub fn record_impulse(
        &mut self,
        world_from_site: Se3,
        impulse_site: Wrench,
    ) -> Result<(), SensorError> {
        let (tw, fw) = coadjoint_to_world(world_from_site, impulse_site)?;
        for k in 0..3 {
            self.impulse_torque_world[k] = self.impulse_torque_world[k] + Dd::from_f64(tw[k]);
            self.impulse_force_world[k] = self.impulse_force_world[k] + Dd::from_f64(fw[k]);
        }
        self.sample_count = self.sample_count.saturating_add(1);
        Ok(())
    }

    /// Total elapsed window duration [s].
    #[must_use]
    pub fn duration_s(&self) -> f64 {
        self.duration_s.to_f64()
    }

    /// Number of recorded substep / impulse entries in this window.
    #[must_use]
    pub const fn sample_count(&self) -> u64 {
        self.sample_count
    }

    /// Total spatial impulse in world frame about the world origin `[N·m·s, N·s]`.
    #[must_use]
    pub fn impulse_world(&self) -> Wrench {
        Wrench::new(
            Vec3::new(
                self.impulse_torque_world[0].to_f64(),
                self.impulse_torque_world[1].to_f64(),
                self.impulse_torque_world[2].to_f64(),
            ),
            Vec3::new(
                self.impulse_force_world[0].to_f64(),
                self.impulse_force_world[1].to_f64(),
                self.impulse_force_world[2].to_f64(),
            ),
        )
    }

    /// Transport the accumulated world spatial impulse into `world_from_target`
    /// via `Ad_{world_from_target^{-1}}^{-T}`.
    pub fn impulse_in_frame(&self, world_from_target: Se3) -> Result<Wrench, SensorError> {
        let p = to_arr(world_from_target.translation());
        let r = world_from_target.rotation().matrix();
        validate_arr3(p, "world_from_target.translation")?;
        let iw_t = [
            self.impulse_torque_world[0],
            self.impulse_torque_world[1],
            self.impulse_torque_world[2],
        ];
        let iw_f = [
            self.impulse_force_world[0],
            self.impulse_force_world[1],
            self.impulse_force_world[2],
        ];
        let p_dd = [Dd::from_f64(p[0]), Dd::from_f64(p[1]), Dd::from_f64(p[2])];
        let p_cross_f = dd_cross3(p_dd, iw_f);
        let tau_about_p = [
            (iw_t[0] - p_cross_f[0]).to_f64(),
            (iw_t[1] - p_cross_f[1]).to_f64(),
            (iw_t[2] - p_cross_f[2]).to_f64(),
        ];
        let f_w = [iw_f[0].to_f64(), iw_f[1].to_f64(), iw_f[2].to_f64()];
        Ok(Wrench::new(
            from_arr(mat3_mul_t_vec(r, tau_about_p)),
            from_arr(mat3_mul_t_vec(r, f_w)),
        ))
    }

    /// Mean exposed wrench `impulse_in_frame(world_from_target) / duration_s` `[N·m, N]`.
    pub fn mean_wrench_in_frame(&self, world_from_target: Se3) -> Result<Wrench, SensorError> {
        let dur = self.duration_s.to_f64();
        if !(dur.is_finite() && dur > 0.0) {
            return Err(SensorError::InvalidParameter {
                what: "exposure window has zero elapsed duration",
            });
        }
        let imp = self.impulse_in_frame(world_from_target)?;
        let inv_dur = 1.0 / dur;
        Ok(Wrench::new(
            imp.torque.scale(inv_dur),
            imp.force.scale(inv_dur),
        ))
    }
}

// ---------------------------------------------------------------------------
// Internal site / frame / contact / collision helpers
// ---------------------------------------------------------------------------

fn coadjoint_to_world(
    pose: Se3,
    wrench_local: Wrench,
) -> Result<([f64; 3], [f64; 3]), SensorError> {
    let tl = to_arr(wrench_local.torque);
    let fl = to_arr(wrench_local.force);
    let p = to_arr(pose.translation());
    validate_arr3(tl, "wrench.torque")?;
    validate_arr3(fl, "wrench.force")?;
    validate_arr3(p, "pose.translation")?;
    let r = pose.rotation().matrix();
    let fw = mat3_mul_vec(r, fl);
    let tw = v_add(mat3_mul_vec(r, tl), v_cross(p, fw));
    Ok((tw, fw))
}

fn validate_kinematics(model: &ArticulatedModel, kin: &Kinematics) -> Result<(), SensorError> {
    let n = model.link_count();
    if kin.world_from_link.len() != n {
        return Err(SensorError::LengthMismatch {
            field: "kinematics.world_from_link",
            expected: n,
            got: kin.world_from_link.len(),
        });
    }
    if kin.body_twist.len() != n {
        return Err(SensorError::LengthMismatch {
            field: "kinematics.body_twist",
            expected: n,
            got: kin.body_twist.len(),
        });
    }
    Ok(())
}

fn check_link(model: &ArticulatedModel, link: usize) -> Result<(), SensorError> {
    if link >= model.link_count() {
        Err(SensorError::InvalidIndex {
            kind: "link",
            index: link,
            count: model.link_count(),
        })
    } else {
        Ok(())
    }
}

fn get_site(scene: &SensorScene, site: usize) -> Result<&SiteSpec, SensorError> {
    scene.sites.get(site).ok_or(SensorError::InvalidIndex {
        kind: "site",
        index: site,
        count: scene.sites.len(),
    })
}

fn get_geom(scene: &SensorScene, geom: usize) -> Result<&GeomSpec, SensorError> {
    scene.geoms.get(geom).ok_or(SensorError::InvalidIndex {
        kind: "geom",
        index: geom,
        count: scene.geoms.len(),
    })
}

fn get_camera(scene: &SensorScene, camera: usize) -> Result<&CameraSpec, SensorError> {
    scene.cameras.get(camera).ok_or(SensorError::InvalidIndex {
        kind: "camera",
        index: camera,
        count: scene.cameras.len(),
    })
}

fn get_indexed(slice: &[f64], index: usize, kind: &'static str) -> Result<f64, SensorError> {
    let val = *slice.get(index).ok_or(SensorError::InvalidIndex {
        kind,
        index,
        count: slice.len(),
    })?;
    if !val.is_finite() {
        return Err(SensorError::NonFinite { field: kind });
    }
    Ok(val)
}

fn get_scalar(slice: &[f64], index: usize, field: &'static str) -> Result<f64, SensorError> {
    let val = *slice.get(index).ok_or(SensorError::LengthMismatch {
        field,
        expected: index + 1,
        got: slice.len(),
    })?;
    if !val.is_finite() {
        return Err(SensorError::NonFinite { field });
    }
    Ok(val)
}

fn optional_link_scalar(
    slice: &[f64],
    link: usize,
    link_count: usize,
    field: &'static str,
) -> Result<f64, SensorError> {
    if slice.is_empty() {
        return Ok(0.0);
    }
    if slice.len() != link_count {
        return Err(SensorError::LengthMismatch {
            field,
            expected: link_count,
            got: slice.len(),
        });
    }
    let val = slice[link];
    if !val.is_finite() {
        return Err(SensorError::NonFinite { field });
    }
    Ok(val)
}

fn scalar_qpos_adr(model: &ArticulatedModel, link: usize) -> Result<usize, SensorError> {
    check_link(model, link)?;
    if !model.links()[link].joint().is_scalar() {
        return Err(SensorError::UnsupportedJointKind {
            link,
            expected: "scalar joint (Revolute/Prismatic/Helical)",
        });
    }
    model
        .qpos_adr(link)
        .ok_or(SensorError::UnsupportedJointKind {
            link,
            expected: "scalar joint",
        })
}

fn scalar_dof_adr(model: &ArticulatedModel, link: usize) -> Result<usize, SensorError> {
    check_link(model, link)?;
    if !model.links()[link].joint().is_scalar() {
        return Err(SensorError::UnsupportedJointKind {
            link,
            expected: "scalar joint (Revolute/Prismatic/Helical)",
        });
    }
    model
        .dof_adr(link)
        .ok_or(SensorError::UnsupportedJointKind {
            link,
            expected: "scalar joint",
        })
}

fn ball_qpos_adr(model: &ArticulatedModel, link: usize) -> Result<usize, SensorError> {
    check_link(model, link)?;
    if model.links()[link].joint().kind() != JointKind::Ball {
        return Err(SensorError::UnsupportedJointKind {
            link,
            expected: "JointKind::Ball",
        });
    }
    model
        .qpos_adr(link)
        .ok_or(SensorError::UnsupportedJointKind {
            link,
            expected: "JointKind::Ball",
        })
}

fn ball_dof_adr(model: &ArticulatedModel, link: usize) -> Result<usize, SensorError> {
    check_link(model, link)?;
    if model.links()[link].joint().kind() != JointKind::Ball {
        return Err(SensorError::UnsupportedJointKind {
            link,
            expected: "JointKind::Ball",
        });
    }
    model
        .dof_adr(link)
        .ok_or(SensorError::UnsupportedJointKind {
            link,
            expected: "JointKind::Ball",
        })
}

fn site_velocity_local(
    site: &SiteSpec,
    kin: &Kinematics,
) -> Result<([f64; 3], [f64; 3]), SensorError> {
    let Some(body) = site.body else {
        return Ok(([0.0; 3], [0.0; 3]));
    };
    if body >= kin.body_twist.len() {
        return Err(SensorError::InvalidIndex {
            kind: "link",
            index: body,
            count: kin.body_twist.len(),
        });
    }
    let twist = kin.body_twist[body];
    let omega_b = to_arr(twist.angular);
    let p_bs = to_arr(site.local_pose.translation());
    let v_site_b = v_add(to_arr(twist.linear), v_cross(omega_b, p_bs));
    let r_bs = site.local_pose.rotation().matrix();
    Ok((
        mat3_mul_t_vec(r_bs, omega_b),
        mat3_mul_t_vec(r_bs, v_site_b),
    ))
}

fn site_proper_acc_local(
    site: &SiteSpec,
    inputs: &SensorInputs<'_>,
    cache: &SensorEvalCache,
) -> Result<[f64; 3], SensorError> {
    let r_bs = site.local_pose.rotation().matrix();
    let Some(body) = site.body else {
        // World-fixed static accelerometer reads -gravity rotated into site frame.
        return Ok(mat3_mul_t_vec(r_bs, v_neg(to_arr(inputs.gravity_world))));
    };
    if body >= cache.cacc_body.len() {
        return Err(SensorError::InvalidIndex {
            kind: "link",
            index: body,
            count: cache.cacc_body.len(),
        });
    }
    let twist = inputs.kinematics.body_twist[body];
    let cacc = cache.cacc_body[body];
    let omega_b = to_arr(twist.angular);
    let alpha_b = to_arr(cacc.angular);
    let p_bs = to_arr(site.local_pose.translation());
    let v_site_b = v_add(to_arr(twist.linear), v_cross(omega_b, p_bs));
    // Matches MuJoCo mj_objectAcceleration (engine_core_util.c:1883-1897):
    // proper_acc = cacc_lin + alpha x r + omega x (v_origin + omega x r).
    let a_site_b = v_add(
        v_add(to_arr(cacc.linear), v_cross(alpha_b, p_bs)),
        v_cross(omega_b, v_site_b),
    );
    Ok(mat3_mul_t_vec(r_bs, a_site_b))
}

fn site_interaction_wrench_local(
    site: &SiteSpec,
    cache: &SensorEvalCache,
) -> Result<([f64; 3], [f64; 3]), SensorError> {
    let Some(body) = site.body else {
        return Ok(([0.0; 3], [0.0; 3]));
    };
    if body >= cache.cfrc_int_body.len() {
        return Err(SensorError::InvalidIndex {
            kind: "link",
            index: body,
            count: cache.cfrc_int_body.len(),
        });
    }
    let w = cache.cfrc_int_body[body];
    let tau_b = to_arr(w.torque);
    let f_b = to_arr(w.force);
    let p_bs = to_arr(site.local_pose.translation());
    // Shift moment from body origin to site origin: tau_site = tau_body - p_bs x f_body.
    let tau_at_site_b = v_sub(tau_b, v_cross(p_bs, f_b));
    let r_bs = site.local_pose.rotation().matrix();
    Ok((
        mat3_mul_t_vec(r_bs, tau_at_site_b),
        mat3_mul_t_vec(r_bs, f_b),
    ))
}

fn frame_attachment(
    model: &ArticulatedModel,
    scene: &SensorScene,
    frame: FrameRef,
) -> Result<(Option<usize>, Se3), SensorError> {
    match frame {
        FrameRef::World => Ok((None, Se3::identity())),
        FrameRef::XBody(link) => {
            check_link(model, link)?;
            Ok((Some(link), Se3::identity()))
        }
        FrameRef::BodyCom(link) => {
            check_link(model, link)?;
            let c = model.links()[link].inertia().center_of_mass();
            let pose = Se3::from_parts(So3::identity(), c).map_err(ArticulatedError::from)?;
            Ok((Some(link), pose))
        }
        FrameRef::Site(site) => {
            let s = get_site(scene, site)?;
            if let Some(b) = s.body {
                check_link(model, b)?;
            }
            Ok((s.body, s.local_pose))
        }
        FrameRef::Geom(geom) => {
            let g = get_geom(scene, geom)?;
            if let Some(b) = g.body {
                check_link(model, b)?;
            }
            Ok((g.body, g.local_pose))
        }
        FrameRef::Camera(cam) => {
            let c = get_camera(scene, cam)?;
            if let Some(b) = c.body {
                check_link(model, b)?;
            }
            Ok((c.body, c.local_pose))
        }
    }
}

fn resolve_frame_pose(
    model: &ArticulatedModel,
    scene: &SensorScene,
    kin: &Kinematics,
    frame: FrameRef,
) -> Result<([f64; 3], So3), SensorError> {
    let (body, local) = frame_attachment(model, scene, frame)?;
    match body {
        None => Ok((to_arr(local.translation()), local.rotation())),
        Some(b) => {
            let bp = kin.world_from_link[b];
            let pos = body_point_to_world(bp, to_arr(local.translation()));
            let rot = bp
                .rotation()
                .compose(local.rotation())
                .map_err(ArticulatedError::from)?;
            Ok((pos, rot))
        }
    }
}

fn resolve_frame_velocity_world(
    model: &ArticulatedModel,
    scene: &SensorScene,
    kin: &Kinematics,
    frame: FrameRef,
) -> Result<([f64; 3], So3, [f64; 3], [f64; 3]), SensorError> {
    let (body, local) = frame_attachment(model, scene, frame)?;
    match body {
        None => Ok((
            to_arr(local.translation()),
            local.rotation(),
            [0.0; 3],
            [0.0; 3],
        )),
        Some(b) => {
            let bp = kin.world_from_link[b];
            let p_bl = to_arr(local.translation());
            let pos_w = body_point_to_world(bp, p_bl);
            let rot_w = bp
                .rotation()
                .compose(local.rotation())
                .map_err(ArticulatedError::from)?;
            let r_b = bp.rotation().matrix();
            let twist = kin.body_twist[b];
            let omega_b = to_arr(twist.angular);
            let v_pt_b = v_add(to_arr(twist.linear), v_cross(omega_b, p_bl));
            Ok((
                pos_w,
                rot_w,
                mat3_mul_vec(r_b, omega_b),
                mat3_mul_vec(r_b, v_pt_b),
            ))
        }
    }
}

#[allow(clippy::type_complexity)]
fn resolve_frame_acc_world(
    model: &ArticulatedModel,
    scene: &SensorScene,
    inputs: &SensorInputs<'_>,
    cache: &SensorEvalCache,
    frame: FrameRef,
) -> Result<([f64; 3], So3, [f64; 3], [f64; 3], [f64; 3], [f64; 3]), SensorError> {
    let (body, local) = frame_attachment(model, scene, frame)?;
    match body {
        None => Ok((
            to_arr(local.translation()),
            local.rotation(),
            [0.0; 3],
            [0.0; 3],
            [0.0; 3],
            v_neg(to_arr(inputs.gravity_world)),
        )),
        Some(b) => {
            let bp = inputs.kinematics.world_from_link[b];
            let p_bl = to_arr(local.translation());
            let pos_w = body_point_to_world(bp, p_bl);
            let rot_w = bp
                .rotation()
                .compose(local.rotation())
                .map_err(ArticulatedError::from)?;
            let r_b = bp.rotation().matrix();
            let twist = inputs.kinematics.body_twist[b];
            let cacc = cache.cacc_body[b];
            let omega_b = to_arr(twist.angular);
            let alpha_b = to_arr(cacc.angular);
            let v_pt_b = v_add(to_arr(twist.linear), v_cross(omega_b, p_bl));
            let a_pt_b = v_add(
                v_add(to_arr(cacc.linear), v_cross(alpha_b, p_bl)),
                v_cross(omega_b, v_pt_b),
            );
            Ok((
                pos_w,
                rot_w,
                mat3_mul_vec(r_b, omega_b),
                mat3_mul_vec(r_b, v_pt_b),
                mat3_mul_vec(r_b, alpha_b),
                mat3_mul_vec(r_b, a_pt_b),
            ))
        }
    }
}

fn link_point_velocity_world(kin: &Kinematics, link: usize, point_world: [f64; 3]) -> [f64; 3] {
    let bp = kin.world_from_link[link];
    let r_b = bp.rotation().matrix();
    let twist = kin.body_twist[link];
    let omega_w = mat3_mul_vec(r_b, to_arr(twist.angular));
    let v_orig_w = mat3_mul_vec(r_b, to_arr(twist.linear));
    let arm_w = v_sub(point_world, to_arr(bp.translation()));
    v_add(v_orig_w, v_cross(omega_w, arm_w))
}

fn link_angvel_world(kin: &Kinematics, link: usize) -> [f64; 3] {
    let r_b = kin.world_from_link[link].rotation().matrix();
    mat3_mul_vec(r_b, to_arr(kin.body_twist[link].angular))
}

fn site_world_pose(site: &SiteSpec, kin: &Kinematics) -> Result<([f64; 3], Mat3), SensorError> {
    match site.body {
        None => Ok((
            to_arr(site.local_pose.translation()),
            site.local_pose.rotation().matrix(),
        )),
        Some(b) => {
            if b >= kin.world_from_link.len() {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: b,
                    count: kin.world_from_link.len(),
                });
            }
            let bp = kin.world_from_link[b];
            let p_w = body_point_to_world(bp, to_arr(site.local_pose.translation()));
            let r_w = bp
                .rotation()
                .matrix()
                .compose(site.local_pose.rotation().matrix());
            Ok((p_w, r_w))
        }
    }
}

fn mat3_to_rows(r: Mat3) -> [[f64; 3]; 3] {
    [
        [r.m[0], r.m[1], r.m[2]],
        [r.m[3], r.m[4], r.m[5]],
        [r.m[6], r.m[7], r.m[8]],
    ]
}

fn site_to_posed_convex(
    site: &SiteSpec,
    kin: &Kinematics,
) -> Result<fs_contact::multiccd::PosedConvex<'static>, SensorError> {
    use fs_contact::multiccd::{ColliderPose, ConvexGeom, PosedConvex};
    validate_site_shape(site.shape)?;
    let geom = match site.shape {
        SiteShape::Point | SiteShape::Mesh { .. } => {
            return Err(SensorError::InvalidParameter {
                what: "InsideSiteEnclosed requires a non-Point convex primitive SiteShape",
            });
        }
        SiteShape::Sphere { radius } => ConvexGeom::Sphere { radius },
        SiteShape::Box { half_extents } => ConvexGeom::Box { half_extents },
        SiteShape::Capsule {
            radius,
            half_length,
        } => ConvexGeom::Capsule {
            radius,
            half_length,
        },
        SiteShape::Cylinder {
            radius,
            half_length,
        } => ConvexGeom::Cylinder {
            radius,
            half_length,
        },
        SiteShape::Ellipsoid { radii } => ConvexGeom::Ellipsoid { radii },
    };
    let (p, r) = site_world_pose(site, kin)?;
    let pose = ColliderPose::from_rotation_matrix(p, mat3_to_rows(r)).map_err(|_| {
        SensorError::InvalidParameter {
            what: "non-finite or non-orthonormal site pose for InsideSiteEnclosed",
        }
    })?;
    Ok(PosedConvex::new(geom, pose))
}

fn geom_to_posed_convex(
    geom_spec: &GeomSpec,
    kin: &Kinematics,
) -> Result<fs_contact::multiccd::PosedConvex<'static>, SensorError> {
    use fs_contact::multiccd::{ColliderPose, ConvexGeom, PosedConvex};
    let geom = match geom_spec.shape {
        GeomShape::Plane => {
            return Err(SensorError::InvalidParameter {
                what: "InsideSiteEnclosed cannot enclose an unbounded Plane geom",
            });
        }
        GeomShape::FrameOnly => {
            return Err(SensorError::InvalidParameter {
                what: "InsideSiteEnclosed requires a bounded primitive geom",
            });
        }
        GeomShape::Sphere { radius } => ConvexGeom::Sphere { radius },
        GeomShape::Box { half_extents } => ConvexGeom::Box { half_extents },
        GeomShape::Capsule {
            radius,
            half_length,
        } => ConvexGeom::Capsule {
            radius,
            half_length,
        },
        GeomShape::Cylinder {
            radius,
            half_length,
        } => ConvexGeom::Cylinder {
            radius,
            half_length,
        },
        GeomShape::Ellipsoid { radii } => ConvexGeom::Ellipsoid { radii },
    };
    let (p, r) = match geom_spec.body {
        None => (
            to_arr(geom_spec.local_pose.translation()),
            geom_spec.local_pose.rotation().matrix(),
        ),
        Some(b) => {
            if b >= kin.world_from_link.len() {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: b,
                    count: kin.world_from_link.len(),
                });
            }
            let bp = kin.world_from_link[b];
            let p_w = body_point_to_world(bp, to_arr(geom_spec.local_pose.translation()));
            let r_w = bp
                .rotation()
                .matrix()
                .compose(geom_spec.local_pose.rotation().matrix());
            (p_w, r_w)
        }
    };
    let pose = ColliderPose::from_rotation_matrix(p, mat3_to_rows(r)).map_err(|_| {
        SensorError::InvalidParameter {
            what: "non-finite or non-orthonormal geom pose for InsideSiteEnclosed",
        }
    })?;
    Ok(PosedConvex::new(geom, pose))
}

fn is_link_in_subtree(model: &ArticulatedModel, candidate: usize, root: usize) -> bool {
    let mut cur = Some(candidate);
    while let Some(b) = cur {
        if b == root {
            return true;
        }
        if b < root {
            return false;
        }
        cur = model.links()[b].parent();
    }
    false
}

fn evaluate_inside_site_enclosed(
    model: &ArticulatedModel,
    scene: &SensorScene,
    kin: &Kinematics,
    target: FrameRef,
    site_idx: usize,
) -> Result<f64, SensorError> {
    use fs_contact::multiccd::{HausdorffConfig, directed_hausdorff_convex};

    let outer_site = get_site(scene, site_idx)?;
    let outer = site_to_posed_convex(outer_site, kin)?;
    let cfg = HausdorffConfig::default();

    let eval_pair = |inner: &fs_contact::multiccd::PosedConvex<'_>| -> Result<f64, SensorError> {
        let res = directed_hausdorff_convex(inner, &outer, cfg).map_err(|_| {
            SensorError::InvalidParameter {
                what: "directed_hausdorff_convex refused shape or pose in InsideSiteEnclosed",
            }
        })?;
        Ok(res.lower_bound_m)
    };

    match target {
        FrameRef::Geom(gid) => {
            let g = scene.geoms.get(gid).ok_or(SensorError::InvalidIndex {
                kind: "geom",
                index: gid,
                count: scene.geoms.len(),
            })?;
            let inner = geom_to_posed_convex(g, kin)?;
            eval_pair(&inner)
        }
        FrameRef::Site(sid) => {
            let s = get_site(scene, sid)?;
            let inner = site_to_posed_convex(s, kin)?;
            eval_pair(&inner)
        }
        FrameRef::BodyCom(link) => {
            if link >= model.link_count() {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: link,
                    count: model.link_count(),
                });
            }
            let mut max_d = f64::NEG_INFINITY;
            let mut found = false;
            for g in &scene.geoms {
                if g.body == Some(link) {
                    if matches!(g.shape, GeomShape::FrameOnly) {
                        continue;
                    }
                    let inner = geom_to_posed_convex(g, kin)?;
                    let d = eval_pair(&inner)?;
                    if !found || d > max_d {
                        max_d = d;
                    }
                    found = true;
                }
            }
            if !found {
                return Err(SensorError::InvalidParameter {
                    what: "InsideSiteEnclosed body target owns zero convex geoms",
                });
            }
            Ok(max_d)
        }
        FrameRef::XBody(root) => {
            if root >= model.link_count() {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: root,
                    count: model.link_count(),
                });
            }
            let mut max_d = f64::NEG_INFINITY;
            let mut found = false;
            for g in &scene.geoms {
                if let Some(gb) = g.body
                    && is_link_in_subtree(model, gb, root)
                {
                    if matches!(g.shape, GeomShape::FrameOnly) {
                        continue;
                    }
                    let inner = geom_to_posed_convex(g, kin)?;
                    let d = eval_pair(&inner)?;
                    if !found || d > max_d {
                        max_d = d;
                    }
                    found = true;
                }
            }
            if !found {
                return Err(SensorError::InvalidParameter {
                    what: "InsideSiteEnclosed xbody subtree target owns zero convex geoms",
                });
            }
            Ok(max_d)
        }
        FrameRef::World | FrameRef::Camera(_) => Err(SensorError::InvalidParameter {
            what: "InsideSiteEnclosed requires Geom, Site, BodyCom, or XBody target",
        }),
    }
}

fn point_inside_site(
    site: &SiteSpec,
    kin: &Kinematics,
    point_world: [f64; 3],
) -> Result<bool, SensorError> {
    let (p_s, r_s) = site_world_pose(site, kin)?;
    let local = mat3_mul_t_vec(r_s, v_sub(point_world, p_s));
    Ok(point_inside_site_local(site.shape, local))
}

fn point_inside_site_local(shape: SiteShape, p: [f64; 3]) -> bool {
    match shape {
        SiteShape::Point => v_norm_sq(p) <= DIR_NORM_SQ_FLOOR,
        SiteShape::Sphere { radius } => v_norm_sq(p) <= radius * radius,
        SiteShape::Box { half_extents: h } => {
            p[0].abs() <= h[0] && p[1].abs() <= h[1] && p[2].abs() <= h[2]
        }
        SiteShape::Capsule {
            radius,
            half_length,
        } => {
            let cz = p[2].clamp(-half_length, half_length);
            let dz = p[2] - cz;
            p[0] * p[0] + p[1] * p[1] + dz * dz <= radius * radius
        }
        SiteShape::Cylinder {
            radius,
            half_length,
        } => p[2].abs() <= half_length && (p[0] * p[0] + p[1] * p[1] <= radius * radius),
        SiteShape::Ellipsoid { radii: r } => {
            let nx = p[0] / r[0];
            let ny = p[1] / r[1];
            let nz = p[2] / r[2];
            nx * nx + ny * ny + nz * nz <= 1.0
        }
        SiteShape::Mesh { .. } => false,
    }
}

fn point_inside_site_with_meshes(
    site: &SiteSpec,
    kin: &Kinematics,
    site_meshes: &[SiteMeshRef<'_>],
    point_world: [f64; 3],
) -> Result<bool, SensorError> {
    let (p_s, r_s) = site_world_pose(site, kin)?;
    let local = mat3_mul_t_vec(r_s, v_sub(point_world, p_s));
    match site.shape {
        SiteShape::Mesh { mesh_index } => {
            let mesh = site_meshes
                .get(mesh_index)
                .ok_or(SensorError::InvalidIndex {
                    kind: "site_mesh",
                    index: mesh_index,
                    count: site_meshes.len(),
                })?;
            Ok(point_inside_mesh_local(mesh.vertices, mesh.faces, local))
        }
        other => Ok(point_inside_site_local(other, local)),
    }
}

/// Exact Möller–Trumbore ray-parity containment test for closed [`SiteShape::Mesh`] zones.
fn point_inside_mesh_local(vertices: &[[f64; 3]], faces: &[[u32; 3]], p: [f64; 3]) -> bool {
    if vertices.is_empty() || faces.is_empty() {
        return false;
    }
    // Irrational-slope unit ray avoids exact edge/vertex grazing on axis-aligned CAD meshes.
    let dir = [0.916_515_138_991_168, 0.340_400_595_669_553, 0.210_042_012_604_201];
    let mut hits = 0usize;
    for &[i0, i1, i2] in faces {
        let (Some(&a), Some(&b), Some(&c)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let e1 = v_sub(b, a);
        let e2 = v_sub(c, a);
        let h = v_cross(dir, e2);
        let det_v = v_dot(e1, h);
        if det_v.abs() <= 1.0e-15 {
            continue;
        }
        let inv_det = 1.0 / det_v;
        let s = v_sub(p, a);
        let u = inv_det * v_dot(s, h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = v_cross(s, e1);
        let v = inv_det * v_dot(dir, q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = inv_det * v_dot(e2, q);
        if t > 1.0e-12 {
            hits += 1;
        }
    }
    hits % 2 == 1
}

fn ray_hits_site_local(shape: SiteShape, origin: [f64; 3], dir: [f64; 3]) -> bool {
    if point_inside_site_local(shape, origin) {
        return true;
    }
    match shape {
        SiteShape::Point => {
            let t = -v_dot(origin, dir);
            t >= 0.0 && v_norm_sq(v_add(origin, v_scale(dir, t))) <= DIR_NORM_SQ_FLOOR
        }
        SiteShape::Sphere { radius } => ray_hits_sphere(origin, dir, radius),
        SiteShape::Box { half_extents: h } => {
            let mut t_min = 0.0_f64;
            let mut t_max = f64::INFINITY;
            for k in 0..3 {
                if dir[k].abs() <= SENSOR_MIN_VAL {
                    if origin[k].abs() > h[k] {
                        return false;
                    }
                } else {
                    let inv = 1.0 / dir[k];
                    let mut t1 = (-h[k] - origin[k]) * inv;
                    let mut t2 = (h[k] - origin[k]) * inv;
                    if t1 > t2 {
                        core::mem::swap(&mut t1, &mut t2);
                    }
                    t_min = t_min.max(t1);
                    t_max = t_max.min(t2);
                    if t_min > t_max {
                        return false;
                    }
                }
            }
            t_max >= 0.0
        }
        SiteShape::Cylinder {
            radius,
            half_length,
        } => ray_hits_cylinder(origin, dir, radius, half_length),
        SiteShape::Capsule {
            radius,
            half_length,
        } => {
            ray_hits_cylinder(origin, dir, radius, half_length)
                || ray_hits_sphere([origin[0], origin[1], origin[2] - half_length], dir, radius)
                || ray_hits_sphere([origin[0], origin[1], origin[2] + half_length], dir, radius)
        }
        SiteShape::Ellipsoid { radii: r } => {
            let so = [origin[0] / r[0], origin[1] / r[1], origin[2] / r[2]];
            let sd = [dir[0] / r[0], dir[1] / r[1], dir[2] / r[2]];
            let a = v_dot(sd, sd);
            if a <= DIR_NORM_SQ_FLOOR {
                return false;
            }
            let b = v_dot(so, sd);
            let c = v_dot(so, so) - 1.0;
            let disc = b * b - a * c;
            disc >= 0.0 && (-b + det::sqrt(disc)) >= 0.0
        }
        SiteShape::Mesh { .. } => false,
    }
}

fn ray_hits_sphere(origin: [f64; 3], dir: [f64; 3], radius: f64) -> bool {
    let b = v_dot(origin, dir);
    let c = v_dot(origin, origin) - radius * radius;
    if c <= 0.0 {
        return true;
    }
    if b > 0.0 {
        return false;
    }
    b * b - c >= 0.0
}

fn ray_hits_cylinder(origin: [f64; 3], dir: [f64; 3], radius: f64, half_length: f64) -> bool {
    let a = dir[0] * dir[0] + dir[1] * dir[1];
    let b = origin[0] * dir[0] + origin[1] * dir[1];
    let c = origin[0] * origin[0] + origin[1] * origin[1] - radius * radius;
    let r2 = radius * radius;
    // Check finite barrel intersection.
    if a > DIR_NORM_SQ_FLOOR {
        let disc = b * b - a * c;
        if disc >= 0.0 {
            let sd = det::sqrt(disc);
            for t in [(-b - sd) / a, (-b + sd) / a] {
                if t >= 0.0 && (origin[2] + t * dir[2]).abs() <= half_length {
                    return true;
                }
            }
        }
    }
    // Check top and bottom caps.
    if dir[2].abs() > SENSOR_MIN_VAL {
        for cap_z in [-half_length, half_length] {
            let t = (cap_z - origin[2]) / dir[2];
            if t >= 0.0 {
                let x = origin[0] + t * dir[0];
                let y = origin[1] + t * dir[1];
                if x * x + y * y <= r2 {
                    return true;
                }
            }
        }
    }
    false
}

fn evaluate_touch(site: &SiteSpec, inputs: &SensorInputs<'_>) -> Result<f64, SensorError> {
    let (p_s, r_s) = site_world_pose(site, inputs.kinematics)?;
    let mut sum = Dd::ZERO;
    for c in inputs.contacts {
        if !c.active || !(c.force_local[0] > 0.0) {
            continue;
        }
        let involves = c.body_a == site.body || c.body_b == site.body;
        if !involves {
            continue;
        }
        let n = v_normalize(c.normal_world).ok_or(SensorError::InvalidParameter {
            what: "contact.normal_world must be finite and nonzero",
        })?;
        // Matches MuJoCo engine_sensor.c:1340-1346 (flip ray if sensor is on body_b).
        let ray_w = if site.body == c.body_b { v_neg(n) } else { n };
        let origin_l = mat3_mul_t_vec(r_s, v_sub(c.pos_world, p_s));
        let dir_l = mat3_mul_t_vec(r_s, ray_w);
        if ray_hits_site_local(site.shape, origin_l, dir_l) {
            sum = sum + Dd::from_f64(c.force_local[0]);
        }
    }
    Ok(sum.to_f64())
}

// ---------------------------------------------------------------------------
// Rangefinder (MuJoCo `mjSENS_RANGEFINDER` / `mj_ray` over primitive SensorScene)
// ---------------------------------------------------------------------------

#[inline]
fn ray_quad_min_nonneg(a: f64, b: f64, c: f64) -> Option<f64> {
    if a <= DIR_NORM_SQ_FLOOR {
        return None;
    }
    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    let sd = det::sqrt(disc);
    let t0 = (-b - sd) / a;
    if t0 >= 0.0 {
        return Some(t0);
    }
    let t1 = (-b + sd) / a;
    if t1 >= 0.0 {
        return Some(t1);
    }
    None
}

#[inline]
fn update_min_hit(best: &mut Option<f64>, cand: f64) {
    if cand >= 0.0 && cand.is_finite() {
        *best = Some(match *best {
            Some(prev) => prev.min(cand),
            None => cand,
        });
    }
}

fn ray_intersect_geom_local(shape: GeomShape, origin: [f64; 3], dir: [f64; 3]) -> Option<f64> {
    match shape {
        GeomShape::Plane => {
            if dir[2] >= -SENSOR_MIN_VAL {
                return None;
            }
            let t = -origin[2] / dir[2];
            (t >= 0.0 && t.is_finite()).then_some(t)
        }
        GeomShape::Sphere { radius } => {
            let a = v_dot(dir, dir);
            let b = v_dot(origin, dir);
            let c = v_dot(origin, origin) - radius * radius;
            ray_quad_min_nonneg(a, b, c)
        }
        GeomShape::Box { half_extents: h } => {
            let mut t_min = f64::NEG_INFINITY;
            let mut t_max = f64::INFINITY;
            for k in 0..3 {
                if dir[k].abs() <= SENSOR_MIN_VAL {
                    if origin[k].abs() > h[k] {
                        return None;
                    }
                } else {
                    let inv = 1.0 / dir[k];
                    let mut t1 = (-h[k] - origin[k]) * inv;
                    let mut t2 = (h[k] - origin[k]) * inv;
                    if t1 > t2 {
                        core::mem::swap(&mut t1, &mut t2);
                    }
                    t_min = t_min.max(t1);
                    t_max = t_max.min(t2);
                    if t_min > t_max {
                        return None;
                    }
                }
            }
            if t_min >= 0.0 {
                Some(t_min)
            } else if t_max >= 0.0 {
                Some(t_max)
            } else {
                None
            }
        }
        GeomShape::Cylinder {
            radius,
            half_length,
        } => {
            let mut best = None;
            let r2 = radius * radius;
            let a = dir[0] * dir[0] + dir[1] * dir[1];
            let b = origin[0] * dir[0] + origin[1] * dir[1];
            let c = origin[0] * origin[0] + origin[1] * origin[1] - r2;
            if a > DIR_NORM_SQ_FLOOR {
                let disc = b * b - a * c;
                if disc >= 0.0 {
                    let sd = det::sqrt(disc);
                    for t in [(-b - sd) / a, (-b + sd) / a] {
                        if t >= 0.0 && (origin[2] + t * dir[2]).abs() <= half_length {
                            update_min_hit(&mut best, t);
                        }
                    }
                }
            }
            if dir[2].abs() > SENSOR_MIN_VAL {
                for cap_z in [-half_length, half_length] {
                    let t = (cap_z - origin[2]) / dir[2];
                    if t >= 0.0 {
                        let x = origin[0] + t * dir[0];
                        let y = origin[1] + t * dir[1];
                        if x * x + y * y <= r2 {
                            update_min_hit(&mut best, t);
                        }
                    }
                }
            }
            best
        }
        GeomShape::Capsule {
            radius,
            half_length,
        } => {
            let mut best = None;
            let r2 = radius * radius;
            // Finite cylindrical barrel `|z| <= half_length`.
            let a_xy = dir[0] * dir[0] + dir[1] * dir[1];
            let b_xy = origin[0] * dir[0] + origin[1] * dir[1];
            let c_xy = origin[0] * origin[0] + origin[1] * origin[1] - r2;
            if a_xy > DIR_NORM_SQ_FLOOR {
                let disc = b_xy * b_xy - a_xy * c_xy;
                if disc >= 0.0 {
                    let sd = det::sqrt(disc);
                    for t in [(-b_xy - sd) / a_xy, (-b_xy + sd) / a_xy] {
                        if t >= 0.0 && (origin[2] + t * dir[2]).abs() <= half_length {
                            update_min_hit(&mut best, t);
                        }
                    }
                }
            }
            // Outer hemispherical endcaps (`z >= +half_length` and `z <= -half_length`) so
            // rays originating inside the capsule never hit the interior half-sphere.
            let a_sph = v_dot(dir, dir);
            if a_sph > DIR_NORM_SQ_FLOOR {
                for &(cap_z, sign) in &[(half_length, 1.0_f64), (-half_length, -1.0_f64)] {
                    let oc = [origin[0], origin[1], origin[2] - cap_z];
                    let b_sph = v_dot(oc, dir);
                    let c_sph = v_dot(oc, oc) - r2;
                    let disc = b_sph * b_sph - a_sph * c_sph;
                    if disc >= 0.0 {
                        let sd = det::sqrt(disc);
                        for t in [(-b_sph - sd) / a_sph, (-b_sph + sd) / a_sph] {
                            if t >= 0.0 && sign * (origin[2] + t * dir[2]) >= half_length {
                                update_min_hit(&mut best, t);
                            }
                        }
                    }
                }
            }
            best
        }
        GeomShape::Ellipsoid { radii: r } => {
            let so = [origin[0] / r[0], origin[1] / r[1], origin[2] / r[2]];
            let sd = [dir[0] / r[0], dir[1] / r[1], dir[2] / r[2]];
            ray_quad_min_nonneg(v_dot(sd, sd), v_dot(so, sd), v_dot(so, so) - 1.0)
        }
        GeomShape::FrameOnly => None,
    }
}

fn find_rangefinder_override(overrides: &[RangefinderSample], site: usize) -> Option<f64> {
    overrides
        .iter()
        .find(|sample| sample.site == site)
        .map(|sample| sample.distance)
}

fn evaluate_rangefinder(
    scene: &SensorScene,
    kin: &Kinematics,
    site_id: usize,
) -> Result<f64, SensorError> {
    let site = get_site(scene, site_id)?;
    let (p_s, r_s) = site_world_pose(site, kin)?;
    // Ray direction is the site's local `+Z` column in world coordinates.
    let dir_w = [r_s.m[2], r_s.m[5], r_s.m[8]];
    let mut best: Option<f64> = None;

    for g_idx in 0..scene.geoms.len() {
        let g = &scene.geoms[g_idx];
        // Exclude geoms on the sensor's own body (matches MuJoCo `bodyexclude = site_bodyid`).
        if g.body == site.body {
            continue;
        }
        let leaf = leaf_from_geom(scene, kin, g_idx)?;
        let origin_l = mat3_mul_t_vec(leaf.rot, v_sub(p_s, leaf.pos));
        let dir_l = mat3_mul_t_vec(leaf.rot, dir_w);
        if let Some(t) = ray_intersect_geom_local(leaf.shape, origin_l, dir_l) {
            update_min_hit(&mut best, t);
        }
    }

    Ok(best.unwrap_or(-1.0))
}

// ---------------------------------------------------------------------------
// Rich ContactSensor (engine_sensor.c:324-658)
// ---------------------------------------------------------------------------

fn is_subtree_descendant(model: &ArticulatedModel, body: usize, ancestor: usize) -> bool {
    let mut cur = body;
    while cur > ancestor {
        match model.links()[cur].parent() {
            Some(p) => cur = p,
            None => return false,
        }
    }
    cur == ancestor
}

fn check_contact_side(
    model: &ArticulatedModel,
    body: Option<usize>,
    geom: Option<usize>,
    target: ContactMatchTarget,
) -> bool {
    match target {
        ContactMatchTarget::Wildcard | ContactMatchTarget::Site(_) => true,
        ContactMatchTarget::World => body.is_none(),
        ContactMatchTarget::Geom(id) => geom == Some(id),
        ContactMatchTarget::Body(id) => body == Some(id),
        ContactMatchTarget::XBody(id) => body.is_some_and(|b| is_subtree_descendant(model, b, id)),
    }
}

fn validate_contact_target(
    model: &ArticulatedModel,
    scene: &SensorScene,
    target: ContactMatchTarget,
) -> Result<(), SensorError> {
    match target {
        ContactMatchTarget::Wildcard | ContactMatchTarget::World => Ok(()),
        ContactMatchTarget::Site(id) => get_site(scene, id).map(|_| ()),
        ContactMatchTarget::Geom(_) => Ok(()),
        ContactMatchTarget::Body(id) | ContactMatchTarget::XBody(id) => check_link(model, id),
    }
}

/// Returns `0` (no match), `+1` (regular direction), or `-1` (reverse direction -> flip frame).
fn match_contact(
    model: &ArticulatedModel,
    scene: &SensorScene,
    kin: &Kinematics,
    contact: &SensorContact,
    obj1: ContactMatchTarget,
    obj2: ContactMatchTarget,
) -> Result<i8, SensorError> {
    if obj1 == ContactMatchTarget::Wildcard && obj2 == ContactMatchTarget::Wildcard {
        return Ok(1);
    }
    if let ContactMatchTarget::Site(sid) = obj1 {
        let s = get_site(scene, sid)?;
        if !point_inside_site(s, kin, contact.pos_world)? {
            return Ok(0);
        }
    }
    if let ContactMatchTarget::Site(sid) = obj2 {
        let s = get_site(scene, sid)?;
        if !point_inside_site(s, kin, contact.pos_world)? {
            return Ok(0);
        }
    }
    let m11 = check_contact_side(model, contact.body_a, contact.geom_a, obj1);
    let m12 = check_contact_side(model, contact.body_b, contact.geom_b, obj1);
    let m21 = check_contact_side(model, contact.body_a, contact.geom_a, obj2);
    let m22 = check_contact_side(model, contact.body_b, contact.geom_b, obj2);
    if (!m11 && !m12) || (!m21 && !m22) {
        return Ok(0);
    }
    let spec1 = obj1 != ContactMatchTarget::Wildcard;
    let spec2 = obj2 != ContactMatchTarget::Wildcard;
    if spec1 && spec2 {
        let regular = m11 && m22;
        let reverse = m12 && m21;
        if regular {
            Ok(1)
        } else if reverse {
            Ok(-1)
        } else {
            Ok(0)
        }
    } else if spec1 {
        Ok(if m11 { 1 } else { -1 })
    } else {
        Ok(if m22 { 1 } else { -1 })
    }
}

fn evaluate_contact_sensor(
    model: &ArticulatedModel,
    scene: &SensorScene,
    inputs: &SensorInputs<'_>,
    cfg: ContactSensorConfig,
    cache: &mut SensorEvalCache,
    out: &mut [f64],
) -> Result<(), SensorError> {
    if cfg.fields.is_empty() || (cfg.fields.bits() & !ContactFieldMask::ALL.bits()) != 0 {
        return Err(SensorError::InvalidParameter {
            what: "ContactSensorConfig::fields must select at least one valid field",
        });
    }
    if cfg.max_slots == 0 {
        return Err(SensorError::InvalidParameter {
            what: "ContactSensorConfig::max_slots must be at least 1",
        });
    }
    validate_contact_target(model, scene, cfg.obj1)?;
    validate_contact_target(model, scene, cfg.obj2)?;

    let slot_size = cfg.fields.slot_dim();
    out.fill(0.0);
    cache.contact_matches.clear();

    for (idx, c) in inputs.contacts.iter().enumerate() {
        validate_arr3(c.pos_world, "contact.pos_world")?;
        if !c.dist.is_finite() {
            return Err(SensorError::NonFinite {
                field: "contact.dist",
            });
        }
        let dir = match_contact(model, scene, inputs.kinematics, c, cfg.obj1, cfg.obj2)?;
        if dir == 0 {
            continue;
        }
        let criterion = match cfg.reduction {
            ContactReduction::None | ContactReduction::NetForce => 0.0,
            ContactReduction::MinDist => {
                if c.dist == 0.0 {
                    0.0
                } else {
                    c.dist
                }
            }
            ContactReduction::MaxForce => {
                let f = if c.active { c.force_local } else { [0.0; 3] };
                validate_arr3(f, "contact.force_local")?;
                let ns = v_norm_sq(f);
                if ns == 0.0 { 0.0 } else { -ns }
            }
        };
        cache.contact_matches.push(ContactMatchEntry {
            criterion,
            contact_id: c.contact_id,
            index: idx,
            flip: dir < 0,
        });
    }

    let nmatch = cache.contact_matches.len();
    if nmatch == 0 {
        return Ok(());
    }

    match cfg.reduction {
        ContactReduction::None => {}
        ContactReduction::MinDist | ContactReduction::MaxForce => {
            let nslot = cfg.max_slots.min(nmatch);
            let cmp = |a: &ContactMatchEntry, b: &ContactMatchEntry| {
                a.criterion
                    .total_cmp(&b.criterion)
                    .then_with(|| a.contact_id.cmp(&b.contact_id))
                    .then_with(|| a.index.cmp(&b.index))
            };
            if nslot < nmatch {
                cache.contact_matches.select_nth_unstable_by(nslot - 1, cmp);
            }
            cache.contact_matches[..nslot].sort_unstable_by(cmp);
        }
        ContactReduction::NetForce => {
            // 1. Force-weighted centroid in double-double precision.
            let mut sum_w = Dd::ZERO;
            let mut sum_wp = [Dd::ZERO; 3];
            for m in &cache.contact_matches {
                let c = &inputs.contacts[m.index];
                let f_l = if c.active { c.force_local } else { [0.0; 3] };
                validate_arr3(f_l, "contact.force_local")?;
                let w = v_norm(f_l);
                let w_dd = Dd::from_f64(w);
                sum_w = sum_w + w_dd;
                for k in 0..3 {
                    sum_wp[k] = sum_wp[k] + w_dd * Dd::from_f64(c.pos_world[k]);
                }
            }
            let denom = if sum_w.to_f64() > SENSOR_MIN_VAL {
                sum_w
            } else {
                Dd::from_f64(SENSOR_MIN_VAL)
            };
            let point = [
                (sum_wp[0] / denom).to_f64(),
                (sum_wp[1] / denom).to_f64(),
                (sum_wp[2] / denom).to_f64(),
            ];

            // 2. Total world-frame wrench transferred to `point` (MuJoCo total_wrench).
            let mut net_f = [Dd::ZERO; 3];
            let mut net_t = [Dd::ZERO; 3];
            for m in &cache.contact_matches {
                let c = &inputs.contacts[m.index];
                let basis = c.basis()?;
                let sign = if m.flip { -1.0 } else { 1.0 };
                let f_l = if c.active {
                    v_scale(c.force_local, sign)
                } else {
                    [0.0; 3]
                };
                let t_l = if c.active {
                    v_scale(c.torque_local, sign)
                } else {
                    [0.0; 3]
                };
                validate_arr3(t_l, "contact.torque_local")?;
                let f_w = contact_local_to_world(basis, f_l);
                let t_w = contact_local_to_world(basis, t_l);
                let diff = dd_sub3(c.pos_world, point);
                let f_dd = [
                    Dd::from_f64(f_w[0]),
                    Dd::from_f64(f_w[1]),
                    Dd::from_f64(f_w[2]),
                ];
                let induced = dd_cross3(diff, f_dd);
                for k in 0..3 {
                    net_f[k] = net_f[k] + f_dd[k];
                    net_t[k] = net_t[k] + Dd::from_f64(t_w[k]) + induced[k];
                }
            }

            let slot = &mut out[..slot_size];
            write_contact_slot(
                slot,
                cfg.fields,
                nmatch as f64,
                [net_f[0].to_f64(), net_f[1].to_f64(), net_f[2].to_f64()],
                [net_t[0].to_f64(), net_t[1].to_f64(), net_t[2].to_f64()],
                0.0,
                point,
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0; 3],
                [0.0; 3],
            );
            return Ok(());
        }
    }

    let nslot = cfg.max_slots.min(nmatch);
    for s in 0..nslot {
        let m = cache.contact_matches[s];
        let c = &inputs.contacts[m.index];
        let basis = c.basis()?;
        let mut f_l = if c.active { c.force_local } else { [0.0; 3] };
        let mut t_l = if c.active { c.torque_local } else { [0.0; 3] };
        let mut normal = basis[0];
        let mut tangent = basis[1];
        let mut linvel_l = [0.0; 3];
        let mut angvel_l = [0.0; 3];

        if cfg.fields.contains(ContactFieldMask::FORCE) {
            validate_arr3(f_l, "contact.force_local")?;
        }
        if cfg.fields.contains(ContactFieldMask::TORQUE) {
            validate_arr3(t_l, "contact.torque_local")?;
        }
        if cfg.fields.contains(ContactFieldMask::LINVEL)
            || cfg.fields.contains(ContactFieldMask::ANGVEL)
        {
            let v_rel_w = match c.linvel_world {
                Some(v) => {
                    validate_arr3(v, "contact.linvel_world")?;
                    v
                }
                None => {
                    let va = match c.body_a {
                        Some(ba) => {
                            check_link(model, ba)?;
                            link_point_velocity_world(inputs.kinematics, ba, c.pos_world)
                        }
                        None => [0.0; 3],
                    };
                    let vb = match c.body_b {
                        Some(bb) => {
                            check_link(model, bb)?;
                            link_point_velocity_world(inputs.kinematics, bb, c.pos_world)
                        }
                        None => [0.0; 3],
                    };
                    v_sub(vb, va)
                }
            };
            let w_rel_w = match c.angvel_world {
                Some(w) => {
                    validate_arr3(w, "contact.angvel_world")?;
                    w
                }
                None => {
                    let wa = match c.body_a {
                        Some(ba) => {
                            check_link(model, ba)?;
                            link_angvel_world(inputs.kinematics, ba)
                        }
                        None => [0.0; 3],
                    };
                    let wb = match c.body_b {
                        Some(bb) => {
                            check_link(model, bb)?;
                            link_angvel_world(inputs.kinematics, bb)
                        }
                        None => [0.0; 3],
                    };
                    v_sub(wb, wa)
                }
            };
            linvel_l = world_to_contact_local(basis, v_rel_w);
            angvel_l = world_to_contact_local(basis, w_rel_w);
        }

        // Exact MuJoCo 180-deg flip about tangent2 (engine_sensor.c:399-440, 493, 497):
        // R' = [-n, -t1, +t2] (det = +1) and z-component sign flip on local vectors,
        // so R' * vec_local' == -R * vec_local in world coordinates.
        if m.flip {
            normal = v_neg(normal);
            tangent = v_neg(tangent);
            f_l[2] = -f_l[2];
            t_l[2] = -t_l[2];
            linvel_l[2] = -linvel_l[2];
            angvel_l[2] = -angvel_l[2];
        }

        let slot = &mut out[s * slot_size..(s + 1) * slot_size];
        write_contact_slot(
            slot,
            cfg.fields,
            nmatch as f64,
            f_l,
            t_l,
            c.dist,
            c.pos_world,
            normal,
            tangent,
            linvel_l,
            angvel_l,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_contact_slot(
    slot: &mut [f64],
    fields: ContactFieldMask,
    found: f64,
    force: [f64; 3],
    torque: [f64; 3],
    dist: f64,
    pos: [f64; 3],
    normal: [f64; 3],
    tangent: [f64; 3],
    linvel: [f64; 3],
    angvel: [f64; 3],
) {
    let mut off = 0usize;
    if fields.contains(ContactFieldMask::FOUND) {
        slot[off] = found;
        off += 1;
    }
    if fields.contains(ContactFieldMask::FORCE) {
        slot[off..off + 3].copy_from_slice(&force);
        off += 3;
    }
    if fields.contains(ContactFieldMask::TORQUE) {
        slot[off..off + 3].copy_from_slice(&torque);
        off += 3;
    }
    if fields.contains(ContactFieldMask::DIST) {
        slot[off] = dist;
        off += 1;
    }
    if fields.contains(ContactFieldMask::POS) {
        slot[off..off + 3].copy_from_slice(&pos);
        off += 3;
    }
    if fields.contains(ContactFieldMask::NORMAL) {
        slot[off..off + 3].copy_from_slice(&normal);
        off += 3;
    }
    if fields.contains(ContactFieldMask::TANGENT) {
        slot[off..off + 3].copy_from_slice(&tangent);
        off += 3;
    }
    if fields.contains(ContactFieldMask::LINVEL) {
        slot[off..off + 3].copy_from_slice(&linvel);
        off += 3;
    }
    if fields.contains(ContactFieldMask::ANGVEL) {
        slot[off..off + 3].copy_from_slice(&angvel);
    }
}

// ---------------------------------------------------------------------------
// Collision distance sensors (GeomDist / GeomNormal / GeomFromTo)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct LeafGeom {
    tag: CollisionTarget,
    pos: [f64; 3],
    rot: Mat3,
    shape: GeomShape,
}

fn site_to_geom_shape(shape: SiteShape) -> GeomShape {
    match shape {
        SiteShape::Point => GeomShape::Sphere { radius: 0.0 },
        SiteShape::Sphere { radius } => GeomShape::Sphere { radius },
        SiteShape::Box { half_extents } => GeomShape::Box { half_extents },
        SiteShape::Capsule {
            radius,
            half_length,
        } => GeomShape::Capsule {
            radius,
            half_length,
        },
        SiteShape::Cylinder {
            radius,
            half_length,
        } => GeomShape::Cylinder {
            radius,
            half_length,
        },
        SiteShape::Ellipsoid { radii } => GeomShape::Ellipsoid { radii },
        SiteShape::Mesh { .. } => GeomShape::FrameOnly,
    }
}

fn leaf_from_geom(
    scene: &SensorScene,
    kin: &Kinematics,
    id: usize,
) -> Result<LeafGeom, SensorError> {
    let g = get_geom(scene, id)?;
    let (pos, rot) = match g.body {
        None => (
            to_arr(g.local_pose.translation()),
            g.local_pose.rotation().matrix(),
        ),
        Some(b) => {
            if b >= kin.world_from_link.len() {
                return Err(SensorError::InvalidIndex {
                    kind: "link",
                    index: b,
                    count: kin.world_from_link.len(),
                });
            }
            let bp = kin.world_from_link[b];
            (
                body_point_to_world(bp, to_arr(g.local_pose.translation())),
                bp.rotation()
                    .matrix()
                    .compose(g.local_pose.rotation().matrix()),
            )
        }
    };
    Ok(LeafGeom {
        tag: CollisionTarget::Geom(id),
        pos,
        rot,
        shape: g.shape,
    })
}

fn leaf_from_site(
    scene: &SensorScene,
    kin: &Kinematics,
    id: usize,
) -> Result<LeafGeom, SensorError> {
    let s = get_site(scene, id)?;
    let (pos, rot) = site_world_pose(s, kin)?;
    Ok(LeafGeom {
        tag: CollisionTarget::Site(id),
        pos,
        rot,
        shape: site_to_geom_shape(s.shape),
    })
}

fn find_override(
    overrides: &[PairDistanceSample],
    a: CollisionTarget,
    b: CollisionTarget,
) -> Option<(f64, [f64; 3], [f64; 3])> {
    for sample in overrides {
        if sample.first == a && sample.second == b {
            return Some((
                sample.dist,
                sample.point_first_world,
                sample.point_second_world,
            ));
        }
        if sample.first == b && sample.second == a {
            return Some((
                sample.dist,
                sample.point_second_world,
                sample.point_first_world,
            ));
        }
    }
    None
}

fn evaluate_collision_targets(
    model: &ArticulatedModel,
    scene: &SensorScene,
    inputs: &SensorInputs<'_>,
    target1: CollisionTarget,
    target2: CollisionTarget,
    cutoff: Option<f64>,
) -> Result<(f64, [f64; 6]), SensorError> {
    let limit = match cutoff {
        Some(c) if c > 0.0 => c,
        _ => f64::INFINITY,
    };
    let mut best_dist = limit;
    let mut best_fromto = [0.0; 6];
    let mut found_any = false;

    let is_group_sweep = matches!(
        target1,
        CollisionTarget::Body(_) | CollisionTarget::XBody(_) | CollisionTarget::WorldGeoms
    ) || matches!(
        target2,
        CollisionTarget::Body(_) | CollisionTarget::XBody(_) | CollisionTarget::WorldGeoms
    );

    let mut visit_pair = |a: LeafGeom, b: LeafGeom| -> Result<(), SensorError> {
        let (d, p1, p2) = match find_override(inputs.pair_distance_overrides, a.tag, b.tag) {
            Some(ov) => {
                if !ov.0.is_finite() {
                    return Err(SensorError::NonFinite {
                        field: "pair_distance_override.dist",
                    });
                }
                validate_arr3(ov.1, "pair_distance_override.point_first_world")?;
                validate_arr3(ov.2, "pair_distance_override.point_second_world")?;
                ov
            }
            None => {
                // Visual-only / unmapped FrameOnly geoms in a multi-geom Body/XBody/WorldGeoms
                // sweep carry no collision geometry override and must not break sibling geoms;
                // explicit Geom/Site targets still fail closed below.
                if is_group_sweep
                    && (matches!(a.shape, GeomShape::FrameOnly)
                        || matches!(b.shape, GeomShape::FrameOnly))
                {
                    return Ok(());
                }
                primitive_pair_distance(a, b)?
            }
        };
        if d < best_dist {
            best_dist = d;
            best_fromto = [p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]];
            found_any = true;
        }
        Ok(())
    };

    match target1 {
        CollisionTarget::Geom(id1) => {
            let l1 = leaf_from_geom(scene, inputs.kinematics, id1)?;
            for_each_leaf(model, scene, inputs.kinematics, target2, |l2| {
                visit_pair(l1, l2)
            })?;
        }
        CollisionTarget::Site(id1) => {
            let l1 = leaf_from_site(scene, inputs.kinematics, id1)?;
            for_each_leaf(model, scene, inputs.kinematics, target2, |l2| {
                visit_pair(l1, l2)
            })?;
        }
        CollisionTarget::Body(b1) => {
            check_link(model, b1)?;
            for id1 in 0..scene.geoms.len() {
                if scene.geoms[id1].body == Some(b1) {
                    let l1 = leaf_from_geom(scene, inputs.kinematics, id1)?;
                    for_each_leaf(model, scene, inputs.kinematics, target2, |l2| {
                        visit_pair(l1, l2)
                    })?;
                }
            }
        }
        CollisionTarget::XBody(b1) => {
            check_link(model, b1)?;
            for id1 in 0..scene.geoms.len() {
                if scene.geoms[id1]
                    .body
                    .is_some_and(|b| is_subtree_descendant(model, b, b1))
                {
                    let l1 = leaf_from_geom(scene, inputs.kinematics, id1)?;
                    for_each_leaf(model, scene, inputs.kinematics, target2, |l2| {
                        visit_pair(l1, l2)
                    })?;
                }
            }
        }
        CollisionTarget::WorldGeoms => {
            for id1 in 0..scene.geoms.len() {
                if scene.geoms[id1].body.is_none() {
                    let l1 = leaf_from_geom(scene, inputs.kinematics, id1)?;
                    for_each_leaf(model, scene, inputs.kinematics, target2, |l2| {
                        visit_pair(l1, l2)
                    })?;
                }
            }
        }
    }

    if !found_any && !best_dist.is_finite() {
        best_dist = 0.0;
    }
    Ok((best_dist, best_fromto))
}

fn for_each_leaf(
    model: &ArticulatedModel,
    scene: &SensorScene,
    kin: &Kinematics,
    target: CollisionTarget,
    mut f: impl FnMut(LeafGeom) -> Result<(), SensorError>,
) -> Result<(), SensorError> {
    match target {
        CollisionTarget::Geom(id) => f(leaf_from_geom(scene, kin, id)?),
        CollisionTarget::Site(id) => f(leaf_from_site(scene, kin, id)?),
        CollisionTarget::Body(b) => {
            check_link(model, b)?;
            for id in 0..scene.geoms.len() {
                if scene.geoms[id].body == Some(b) {
                    f(leaf_from_geom(scene, kin, id)?)?;
                }
            }
            Ok(())
        }
        CollisionTarget::XBody(root) => {
            check_link(model, root)?;
            for id in 0..scene.geoms.len() {
                if scene.geoms[id]
                    .body
                    .is_some_and(|b| is_subtree_descendant(model, b, root))
                {
                    f(leaf_from_geom(scene, kin, id)?)?;
                }
            }
            Ok(())
        }
        CollisionTarget::WorldGeoms => {
            for id in 0..scene.geoms.len() {
                if scene.geoms[id].body.is_none() {
                    f(leaf_from_geom(scene, kin, id)?)?;
                }
            }
            Ok(())
        }
    }
}

fn primitive_pair_distance(
    a: LeafGeom,
    b: LeafGeom,
) -> Result<(f64, [f64; 3], [f64; 3]), SensorError> {
    use GeomShape::{Box, Capsule, Cylinder, Ellipsoid, Plane, Sphere};
    match (a.shape, b.shape) {
        (Sphere { radius: r1 }, Sphere { radius: r2 }) => {
            Ok(sphere_sphere_dist(a.pos, r1, b.pos, r2))
        }
        (Sphere { radius: r }, Plane) => Ok(sphere_plane_dist(a.pos, r, b.pos, b.rot)),
        (Plane, Sphere { radius: r }) => {
            let (d, p2, p1) = sphere_plane_dist(b.pos, r, a.pos, a.rot);
            Ok((d, p1, p2))
        }
        (Sphere { radius: r }, Box { half_extents: h }) => {
            Ok(sphere_box_dist(a.pos, r, b.pos, b.rot, h))
        }
        (Box { half_extents: h }, Sphere { radius: r }) => {
            let (d, p2, p1) = sphere_box_dist(b.pos, r, a.pos, a.rot, h);
            Ok((d, p1, p2))
        }
        (
            Sphere { radius: r1 },
            Capsule {
                radius: r2,
                half_length: hl,
            },
        ) => Ok(sphere_capsule_dist(a.pos, r1, b.pos, b.rot, r2, hl)),
        (
            Capsule {
                radius: r2,
                half_length: hl,
            },
            Sphere { radius: r1 },
        ) => {
            let (d, p2, p1) = sphere_capsule_dist(b.pos, r1, a.pos, a.rot, r2, hl);
            Ok((d, p1, p2))
        }
        (
            Sphere { radius: r1 },
            Cylinder {
                radius: r2,
                half_length: hl,
            },
        ) => Ok(sphere_cylinder_dist(a.pos, r1, b.pos, b.rot, r2, hl)),
        (
            Cylinder {
                radius: r2,
                half_length: hl,
            },
            Sphere { radius: r1 },
        ) => {
            let (d, p2, p1) = sphere_cylinder_dist(b.pos, r1, a.pos, a.rot, r2, hl);
            Ok((d, p1, p2))
        }
        (
            Capsule {
                radius: r,
                half_length: hl,
            },
            Plane,
        ) => Ok(capsule_plane_dist(a.pos, a.rot, r, hl, b.pos, b.rot)),
        (
            Plane,
            Capsule {
                radius: r,
                half_length: hl,
            },
        ) => {
            let (d, p2, p1) = capsule_plane_dist(b.pos, b.rot, r, hl, a.pos, a.rot);
            Ok((d, p1, p2))
        }
        (
            Capsule {
                radius: r1,
                half_length: hl1,
            },
            Capsule {
                radius: r2,
                half_length: hl2,
            },
        ) => Ok(capsule_capsule_dist(
            a.pos, a.rot, r1, hl1, b.pos, b.rot, r2, hl2,
        )),
        (Box { half_extents: h }, Plane) => Ok(box_plane_dist(a.pos, a.rot, h, b.pos, b.rot)),
        (Plane, Box { half_extents: h }) => {
            let (d, p2, p1) = box_plane_dist(b.pos, b.rot, h, a.pos, a.rot);
            Ok((d, p1, p2))
        }
        (
            Cylinder {
                radius: r,
                half_length: hl,
            },
            Plane,
        ) => Ok(cylinder_plane_dist(a.pos, a.rot, r, hl, b.pos, b.rot)),
        (
            Plane,
            Cylinder {
                radius: r,
                half_length: hl,
            },
        ) => {
            let (d, p2, p1) = cylinder_plane_dist(b.pos, b.rot, r, hl, a.pos, a.rot);
            Ok((d, p1, p2))
        }
        (Ellipsoid { radii: r }, Plane) => Ok(ellipsoid_plane_dist(a.pos, a.rot, r, b.pos, b.rot)),
        (Plane, Ellipsoid { radii: r }) => {
            let (d, p2, p1) = ellipsoid_plane_dist(b.pos, b.rot, r, a.pos, a.rot);
            Ok((d, p1, p2))
        }
        _ => Err(SensorError::InvalidParameter {
            what: "unsupported primitive collision pair without pair_distance_override",
        }),
    }
}

fn plane_normal_world(rot: Mat3) -> [f64; 3] {
    [rot.m[2], rot.m[5], rot.m[8]]
}

fn z_axis_world(rot: Mat3) -> [f64; 3] {
    [rot.m[2], rot.m[5], rot.m[8]]
}

fn sphere_sphere_dist(c1: [f64; 3], r1: f64, c2: [f64; 3], r2: f64) -> (f64, [f64; 3], [f64; 3]) {
    let diff = v_sub(c2, c1);
    let len = v_norm(diff);
    let n = if len > SENSOR_MIN_VAL {
        v_scale(diff, 1.0 / len)
    } else {
        [1.0, 0.0, 0.0]
    };
    let dist = len - (r1 + r2);
    let p1 = v_add(c1, v_scale(n, r1));
    let p2 = v_sub(c2, v_scale(n, r2));
    (dist, p1, p2)
}

fn sphere_plane_dist(
    c: [f64; 3],
    r: f64,
    plane_pos: [f64; 3],
    plane_rot: Mat3,
) -> (f64, [f64; 3], [f64; 3]) {
    let n_plane = plane_normal_world(plane_rot);
    let h = v_dot(v_sub(c, plane_pos), n_plane);
    let dist = h - r;
    let p_sphere = v_sub(c, v_scale(n_plane, r));
    let p_plane = v_sub(c, v_scale(n_plane, h));
    (dist, p_sphere, p_plane)
}

fn sphere_box_dist(
    c: [f64; 3],
    r: f64,
    box_pos: [f64; 3],
    box_rot: Mat3,
    h: [f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let cl = mat3_mul_t_vec(box_rot, v_sub(c, box_pos));
    let q = [
        cl[0].clamp(-h[0], h[0]),
        cl[1].clamp(-h[1], h[1]),
        cl[2].clamp(-h[2], h[2]),
    ];
    let diff = v_sub(q, cl);
    let len = v_norm(diff);
    if len > SENSOR_MIN_VAL {
        // Sphere center outside box.
        let n_l = v_scale(diff, 1.0 / len); // sphere -> box
        let p_box_w = v_add(box_pos, mat3_mul_vec(box_rot, q));
        let p_sph_w = v_add(c, v_scale(mat3_mul_vec(box_rot, n_l), r));
        (len - r, p_sph_w, p_box_w)
    } else {
        // Sphere center inside box: push to nearest face.
        let mut best_axis = 0usize;
        let mut best_gap = h[0] - cl[0].abs();
        for axis in 1..3 {
            let gap = h[axis] - cl[axis].abs();
            if gap < best_gap {
                best_gap = gap;
                best_axis = axis;
            }
        }
        let sgn = if cl[best_axis] >= 0.0 { 1.0 } else { -1.0 };
        let mut face_l = cl;
        face_l[best_axis] = sgn * h[best_axis];
        let mut out_n_l = [0.0; 3];
        out_n_l[best_axis] = sgn; // box -> outside
        let out_n_w = mat3_mul_vec(box_rot, out_n_l);
        let p_box_w = v_add(box_pos, mat3_mul_vec(box_rot, face_l));
        let p_sph_w = v_sub(c, v_scale(out_n_w, r));
        (-(best_gap + r), p_sph_w, p_box_w)
    }
}

fn sphere_capsule_dist(
    c1: [f64; 3],
    r1: f64,
    cap_pos: [f64; 3],
    cap_rot: Mat3,
    r2: f64,
    hl: f64,
) -> (f64, [f64; 3], [f64; 3]) {
    let ax = z_axis_world(cap_rot);
    let t = v_dot(v_sub(c1, cap_pos), ax).clamp(-hl, hl);
    let closest = v_add(cap_pos, v_scale(ax, t));
    sphere_sphere_dist(c1, r1, closest, r2)
}

fn sphere_cylinder_dist(
    c: [f64; 3],
    r_sph: f64,
    cyl_pos: [f64; 3],
    cyl_rot: Mat3,
    r_cyl: f64,
    hl: f64,
) -> (f64, [f64; 3], [f64; 3]) {
    let cl = mat3_mul_t_vec(cyl_rot, v_sub(c, cyl_pos));
    let rho = det::sqrt(cl[0] * cl[0] + cl[1] * cl[1]);
    let dr = rho - r_cyl;
    let dz = cl[2].abs() - hl;
    if dr > 0.0 || dz > 0.0 {
        let scale_xy = if rho > r_cyl && rho > SENSOR_MIN_VAL {
            r_cyl / rho
        } else {
            1.0
        };
        let q_l = [cl[0] * scale_xy, cl[1] * scale_xy, cl[2].clamp(-hl, hl)];
        let diff = v_sub(q_l, cl);
        let len = v_norm(diff);
        let n_l = if len > SENSOR_MIN_VAL {
            v_scale(diff, 1.0 / len)
        } else {
            [0.0, 0.0, 1.0]
        };
        let p_cyl_w = v_add(cyl_pos, mat3_mul_vec(cyl_rot, q_l));
        let p_sph_w = v_add(c, v_scale(mat3_mul_vec(cyl_rot, n_l), r_sph));
        (len - r_sph, p_sph_w, p_cyl_w)
    } else if dr >= dz {
        // Closer to radial barrel.
        let (ux, uy) = if rho > SENSOR_MIN_VAL {
            (cl[0] / rho, cl[1] / rho)
        } else {
            (1.0, 0.0)
        };
        let q_l = [ux * r_cyl, uy * r_cyl, cl[2]];
        let out_w = mat3_mul_vec(cyl_rot, [ux, uy, 0.0]);
        let p_cyl_w = v_add(cyl_pos, mat3_mul_vec(cyl_rot, q_l));
        let p_sph_w = v_sub(c, v_scale(out_w, r_sph));
        (dr - r_sph, p_sph_w, p_cyl_w)
    } else {
        // Closer to flat cap.
        let sgn = if cl[2] >= 0.0 { 1.0 } else { -1.0 };
        let q_l = [cl[0], cl[1], sgn * hl];
        let out_w = mat3_mul_vec(cyl_rot, [0.0, 0.0, sgn]);
        let p_cyl_w = v_add(cyl_pos, mat3_mul_vec(cyl_rot, q_l));
        let p_sph_w = v_sub(c, v_scale(out_w, r_sph));
        (dz - r_sph, p_sph_w, p_cyl_w)
    }
}

fn capsule_plane_dist(
    cap_pos: [f64; 3],
    cap_rot: Mat3,
    r: f64,
    hl: f64,
    plane_pos: [f64; 3],
    plane_rot: Mat3,
) -> (f64, [f64; 3], [f64; 3]) {
    let n_plane = plane_normal_world(plane_rot);
    let ax = z_axis_world(cap_rot);
    let sign = if v_dot(ax, n_plane) <= 0.0 { 1.0 } else { -1.0 };
    let end = v_add(cap_pos, v_scale(ax, sign * hl));
    sphere_plane_dist(end, r, plane_pos, plane_rot)
}

#[allow(clippy::too_many_arguments)]
fn capsule_capsule_dist(
    p1: [f64; 3],
    r1_mat: Mat3,
    rad1: f64,
    hl1: f64,
    p2: [f64; 3],
    r2_mat: Mat3,
    rad2: f64,
    hl2: f64,
) -> (f64, [f64; 3], [f64; 3]) {
    let ax1 = z_axis_world(r1_mat);
    let ax2 = z_axis_world(r2_mat);
    let a0 = v_sub(p1, v_scale(ax1, hl1));
    let d1 = v_scale(ax1, 2.0 * hl1);
    let b0 = v_sub(p2, v_scale(ax2, hl2));
    let d2 = v_scale(ax2, 2.0 * hl2);
    let r = v_sub(a0, b0);
    let a = v_dot(d1, d1);
    let e = v_dot(d2, d2);
    let f = v_dot(d2, r);
    let (s, t) = if a <= DIR_NORM_SQ_FLOOR && e <= DIR_NORM_SQ_FLOOR {
        (0.0, 0.0)
    } else if a <= DIR_NORM_SQ_FLOOR {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = v_dot(d1, r);
        if e <= DIR_NORM_SQ_FLOOR {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = v_dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom > DIR_NORM_SQ_FLOOR {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t_nom = b * s + f;
            let t = if t_nom < 0.0 {
                s = (-c / a).clamp(0.0, 1.0);
                0.0
            } else if t_nom > e {
                s = ((b - c) / a).clamp(0.0, 1.0);
                1.0
            } else {
                t_nom / e
            };
            (s, t)
        }
    };
    let c1 = v_add(a0, v_scale(d1, s));
    let c2 = v_add(b0, v_scale(d2, t));
    sphere_sphere_dist(c1, rad1, c2, rad2)
}

fn box_plane_dist(
    box_pos: [f64; 3],
    box_rot: Mat3,
    h: [f64; 3],
    plane_pos: [f64; 3],
    plane_rot: Mat3,
) -> (f64, [f64; 3], [f64; 3]) {
    let n_plane = plane_normal_world(plane_rot);
    let n_local = mat3_mul_t_vec(box_rot, n_plane);
    let support_l = [
        if n_local[0] <= 0.0 { h[0] } else { -h[0] },
        if n_local[1] <= 0.0 { h[1] } else { -h[1] },
        if n_local[2] <= 0.0 { h[2] } else { -h[2] },
    ];
    let p_box = v_add(box_pos, mat3_mul_vec(box_rot, support_l));
    let dist = v_dot(v_sub(p_box, plane_pos), n_plane);
    let p_plane = v_sub(p_box, v_scale(n_plane, dist));
    (dist, p_box, p_plane)
}

fn cylinder_plane_dist(
    cyl_pos: [f64; 3],
    cyl_rot: Mat3,
    r: f64,
    hl: f64,
    plane_pos: [f64; 3],
    plane_rot: Mat3,
) -> (f64, [f64; 3], [f64; 3]) {
    let n_plane = plane_normal_world(plane_rot);
    let nl = mat3_mul_t_vec(cyl_rot, n_plane);
    let rho = det::sqrt(nl[0] * nl[0] + nl[1] * nl[1]);
    let (rx, ry) = if rho > SENSOR_MIN_VAL {
        (-r * nl[0] / rho, -r * nl[1] / rho)
    } else {
        (0.0, 0.0)
    };
    let rz = if nl[2] <= 0.0 { hl } else { -hl };
    let p_cyl = v_add(cyl_pos, mat3_mul_vec(cyl_rot, [rx, ry, rz]));
    let dist = v_dot(v_sub(p_cyl, plane_pos), n_plane);
    let p_plane = v_sub(p_cyl, v_scale(n_plane, dist));
    (dist, p_cyl, p_plane)
}

fn ellipsoid_plane_dist(
    ell_pos: [f64; 3],
    ell_rot: Mat3,
    radii: [f64; 3],
    plane_pos: [f64; 3],
    plane_rot: Mat3,
) -> (f64, [f64; 3], [f64; 3]) {
    let n_plane = plane_normal_world(plane_rot);
    let nl = mat3_mul_t_vec(ell_rot, n_plane);
    let rx2 = radii[0] * radii[0];
    let ry2 = radii[1] * radii[1];
    let rz2 = radii[2] * radii[2];
    let denom = det::sqrt(rx2 * nl[0] * nl[0] + ry2 * nl[1] * nl[1] + rz2 * nl[2] * nl[2])
        .max(SENSOR_MIN_VAL);
    let sup_l = [
        -rx2 * nl[0] / denom,
        -ry2 * nl[1] / denom,
        -rz2 * nl[2] / denom,
    ];
    let p_ell = v_add(ell_pos, mat3_mul_vec(ell_rot, sup_l));
    let dist = v_dot(v_sub(p_ell, plane_pos), n_plane);
    let p_plane = v_sub(p_ell, v_scale(n_plane, dist));
    (dist, p_ell, p_plane)
}

fn project_camera_pixel(
    target_world: [f64; 3],
    cam_pos: [f64; 3],
    cam_rot: Mat3,
    cam: &CameraSpec,
) -> [f64; 2] {
    if let Ok(ray_cam) = cam.to_ray_camera_spec() {
        let rm = [
            [cam_rot.m[0], cam_rot.m[1], cam_rot.m[2]],
            [cam_rot.m[3], cam_rot.m[4], cam_rot.m[5]],
            [cam_rot.m[6], cam_rot.m[7], cam_rot.m[8]],
        ];
        if let Ok(pose) = fs_query::primitives::ColliderPose::from_rotation_matrix(cam_pos, rm)
            && let Ok(Some(uv)) =
                fs_query::ray_batch::project_camera_point(&ray_cam, &pose, target_world)
        {
            return uv;
        }
    }
    // MuJoCo `cam_project` signed fallback when behind the optical plane (`cam_p[2] >= 0`).
    let rel = v_sub(target_world, cam_pos);
    let cam_p = mat3_mul_t_vec(cam_rot, rel);
    let (fx, fy, cx_px, cy_px) = cam.pixel_intrinsics();
    if cam.effective_projection() == SensorCameraProjection::Orthographic {
        let res_y = f64::from(cam.resolution[1]);
        let extent_y = cam.fovy_deg.max(SENSOR_MIN_VAL);
        let scale = res_y / extent_y;
        return [cx_px + scale * cam_p[0], cy_px - scale * cam_p[1]];
    }
    let denom = if cam_p[2].abs() < SENSOR_MIN_VAL {
        if cam_p[2] < 0.0 {
            -SENSOR_MIN_VAL
        } else {
            SENSOR_MIN_VAL
        }
    } else {
        cam_p[2]
    };
    [
        -fx * (cam_p[0] / denom) + cx_px,
        fy * (cam_p[1] / denom) + cy_px,
    ]
}

fn sensor_target_is_sleeping(
    model: &ArticulatedModel,
    scene: &SensorScene,
    tree_awake: &[bool],
    kind: RoboticsSensorKind,
) -> bool {
    let link_is_asleep = |link: usize| -> bool {
        model
            .tree_id(link)
            .and_then(|t| tree_awake.get(t).copied())
            .is_some_and(|awake| !awake)
    };
    let site_is_asleep = |site_id: usize| -> bool {
        scene
            .sites
            .get(site_id)
            .and_then(|s| s.body)
            .is_some_and(link_is_asleep)
    };
    match kind {
        RoboticsSensorKind::Accelerometer { site }
        | RoboticsSensorKind::Velocimeter { site }
        | RoboticsSensorKind::Gyro { site }
        | RoboticsSensorKind::Force { site }
        | RoboticsSensorKind::Torque { site }
        | RoboticsSensorKind::Magnetometer { site }
        | RoboticsSensorKind::Touch { site } => site_is_asleep(site),
        RoboticsSensorKind::JointPos { link }
        | RoboticsSensorKind::JointVel { link }
        | RoboticsSensorKind::BallQuat { link }
        | RoboticsSensorKind::BallAngVel { link }
        | RoboticsSensorKind::JointActFrc { link }
        | RoboticsSensorKind::JointLimitPos { link }
        | RoboticsSensorKind::JointLimitVel { link }
        | RoboticsSensorKind::JointLimitFrc { link }
        | RoboticsSensorKind::SubtreeCom { root_link: link }
        | RoboticsSensorKind::SubtreeLinVel { root_link: link }
        | RoboticsSensorKind::SubtreeAngMom { root_link: link } => link_is_asleep(link),
        _ => false,
    }
}

fn geom_hit_normal_local(shape: GeomShape, p: [f64; 3]) -> [f64; 3] {
    match shape {
        GeomShape::Plane => [0.0, 0.0, 1.0],
        GeomShape::Sphere { .. } => v_normalize(p).unwrap_or([0.0, 0.0, 1.0]),
        GeomShape::Box { half_extents: h } => {
            let dx = (p[0].abs() - h[0]).abs();
            let dy = (p[1].abs() - h[1]).abs();
            let dz = (p[2].abs() - h[2]).abs();
            if dx <= dy && dx <= dz {
                [if p[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0]
            } else if dy <= dz {
                [0.0, if p[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0]
            } else {
                [0.0, 0.0, if p[2] >= 0.0 { 1.0 } else { -1.0 }]
            }
        }
        GeomShape::Cylinder { half_length, .. } => {
            if (p[2].abs() - half_length).abs() <= 1.0e-7 {
                [0.0, 0.0, if p[2] >= 0.0 { 1.0 } else { -1.0 }]
            } else {
                v_normalize([p[0], p[1], 0.0]).unwrap_or([1.0, 0.0, 0.0])
            }
        }
        GeomShape::Capsule { half_length, .. } => {
            let cz = p[2].clamp(-half_length, half_length);
            v_normalize([p[0], p[1], p[2] - cz]).unwrap_or([0.0, 0.0, 1.0])
        }
        GeomShape::Ellipsoid { radii: r } => {
            v_normalize([
                p[0] / (r[0] * r[0]).max(SENSOR_MIN_VAL),
                p[1] / (r[1] * r[1]).max(SENSOR_MIN_VAL),
                p[2] / (r[2] * r[2]).max(SENSOR_MIN_VAL),
            ])
            .unwrap_or([0.0, 0.0, 1.0])
        }
        GeomShape::FrameOnly => [0.0, 0.0, 1.0],
    }
}

fn evaluate_rangefinder_with_normal(
    scene: &SensorScene,
    kin: &Kinematics,
    origin_w: [f64; 3],
    dir_w: [f64; 3],
    body_exclude: Option<usize>,
) -> Result<(f64, [f64; 3]), SensorError> {
    let mut best: Option<(f64, [f64; 3])> = None;
    for g_idx in 0..scene.geoms.len() {
        let g = &scene.geoms[g_idx];
        if g.body == body_exclude && body_exclude.is_some() {
            continue;
        }
        let leaf = leaf_from_geom(scene, kin, g_idx)?;
        let origin_l = mat3_mul_t_vec(leaf.rot, v_sub(origin_w, leaf.pos));
        let dir_l = mat3_mul_t_vec(leaf.rot, dir_w);
        if let Some(t) = ray_intersect_geom_local(leaf.shape, origin_l, dir_l)
            && t >= 0.0
            && t.is_finite()
            && best.is_none_or(|(prev, _)| t < prev)
        {
            let hit_l = v_add(origin_l, v_scale(dir_l, t));
            let n_l = geom_hit_normal_local(leaf.shape, hit_l);
            let n_w = v_normalize(mat3_mul_vec(leaf.rot, n_l)).unwrap_or([0.0, 0.0, 1.0]);
            best = Some((t, n_w));
        }
    }
    Ok(best.unwrap_or((-1.0, [0.0; 3])))
}

fn evaluate_camera_rangefinder_primitives(
    model: &ArticulatedModel,
    scene: &SensorScene,
    kin: &Kinematics,
    camera: usize,
    cam: &CameraSpec,
    data_mask: RayDataFieldMask,
    dst: &mut [f64],
) -> Result<(), SensorError> {
    let width = cam.resolution[0] as usize;
    let height = cam.resolution[1] as usize;
    let stride = data_mask.scalar_dim();
    let (cam_pos, cam_rot_so3) = resolve_frame_pose(model, scene, kin, FrameRef::Camera(camera))?;
    let cam_rot = cam_rot_so3.matrix();
    let cam_z = [cam_rot.m[2], cam_rot.m[5], cam_rot.m[8]];
    let ray_cam = cam.to_ray_camera_spec()?;
    let rm = [
        [cam_rot.m[0], cam_rot.m[1], cam_rot.m[2]],
        [cam_rot.m[3], cam_rot.m[4], cam_rot.m[5]],
        [cam_rot.m[6], cam_rot.m[7], cam_rot.m[8]],
    ];
    let ray_pose = fs_query::primitives::ColliderPose::from_rotation_matrix(cam_pos, rm)
        .map_err(|_| SensorError::InvalidParameter {
            what: "camera rotation matrix is not orthonormal",
        })?;
    let mut origins = Vec::with_capacity(width * height);
    let mut dirs = Vec::with_capacity(width * height);
    fs_query::ray_batch::generate_camera_rays_into(&ray_cam, &ray_pose, &mut origins, &mut dirs)
        .map_err(|_| SensorError::InvalidParameter {
            what: "camera ray unprojection failed (distortion out of domain)",
        })?;
    let mut cur = 0usize;
    for (origin_w, dir_w) in origins.into_iter().zip(dirs.into_iter()) {
        let (dist, normal_w) =
            evaluate_rangefinder_with_normal(scene, kin, origin_w, dir_w, cam.body)?;
        data_mask.fill_raydata(
            &mut dst[cur..cur + stride],
            dist,
            origin_w,
            dir_w,
            normal_w,
            Some(cam_pos),
            Some(cam_z),
        );
        cur += stride;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shape / camera validators & pure IEEE-754 (zero-FMA) arithmetic helpers
// ---------------------------------------------------------------------------

fn validate_site_shape(shape: SiteShape) -> Result<(), SensorError> {
    match shape {
        SiteShape::Point => Ok(()),
        SiteShape::Sphere { radius } => require_nonneg(radius, "site.radius"),
        SiteShape::Box { half_extents } => {
            for h in half_extents {
                require_nonneg(h, "site.half_extents")?;
            }
            Ok(())
        }
        SiteShape::Capsule {
            radius,
            half_length,
        }
        | SiteShape::Cylinder {
            radius,
            half_length,
        } => {
            require_nonneg(radius, "site.radius")?;
            require_nonneg(half_length, "site.half_length")
        }
        SiteShape::Ellipsoid { radii } => {
            for r in radii {
                if !r.is_finite() || r <= 0.0 {
                    return Err(SensorError::InvalidParameter {
                        what: "site ellipsoid radii must be finite and strictly positive",
                    });
                }
            }
            Ok(())
        }
        SiteShape::Mesh { .. } => Ok(()),
    }
}

fn validate_geom_shape(shape: GeomShape) -> Result<(), SensorError> {
    match shape {
        GeomShape::Plane | GeomShape::FrameOnly => Ok(()),
        GeomShape::Sphere { radius } => require_nonneg(radius, "geom.radius"),
        GeomShape::Box { half_extents } => {
            for h in half_extents {
                require_nonneg(h, "geom.half_extents")?;
            }
            Ok(())
        }
        GeomShape::Capsule {
            radius,
            half_length,
        }
        | GeomShape::Cylinder {
            radius,
            half_length,
        } => {
            require_nonneg(radius, "geom.radius")?;
            require_nonneg(half_length, "geom.half_length")
        }
        GeomShape::Ellipsoid { radii } => {
            for r in radii {
                if !r.is_finite() || r <= 0.0 {
                    return Err(SensorError::InvalidParameter {
                        what: "geom ellipsoid radii must be finite and strictly positive",
                    });
                }
            }
            Ok(())
        }
    }
}

fn validate_camera(cam: &CameraSpec) -> Result<(), SensorError> {
    if cam.resolution[0] == 0 || cam.resolution[1] == 0 {
        return Err(SensorError::InvalidParameter {
            what: "camera resolution dimensions must be strictly positive",
        });
    }
    if !cam.distortion.iter().all(|c| c.is_finite()) {
        return Err(SensorError::NonFinite {
            field: "camera.distortion",
        });
    }
    match cam.effective_projection() {
        SensorCameraProjection::Orthographic => {
            if !cam.fovy_deg.is_finite() || cam.fovy_deg <= 0.0 {
                return Err(SensorError::InvalidParameter {
                    what: "orthographic camera vertical extent (fovy_deg) must be finite and > 0",
                });
            }
        }
        SensorCameraProjection::Fisheye => {
            if let (Some([ifx, ify]), Some([sx, sy])) = (cam.intrinsic, cam.sensor_size) {
                if !ifx.is_finite() || !ify.is_finite() || ifx <= 0.0 || ify <= 0.0 {
                    return Err(SensorError::InvalidParameter {
                        what: "camera intrinsic focal lengths must be finite and positive",
                    });
                }
                if !sx.is_finite() || !sy.is_finite() || sx <= 0.0 || sy <= 0.0 {
                    return Err(SensorError::InvalidParameter {
                        what: "camera sensor_size must be finite and positive",
                    });
                }
            } else if !cam.fovy_deg.is_finite() || cam.fovy_deg <= 0.0 || cam.fovy_deg >= 360.0 {
                return Err(SensorError::InvalidParameter {
                    what: "fisheye camera fovy_deg must lie strictly in (0, 360)",
                });
            }
        }
        SensorCameraProjection::Pinhole => {
            if let (Some([ifx, ify]), Some([sx, sy])) = (cam.intrinsic, cam.sensor_size) {
                if !ifx.is_finite() || !ify.is_finite() || ifx <= 0.0 || ify <= 0.0 {
                    return Err(SensorError::InvalidParameter {
                        what: "camera intrinsic focal lengths must be finite and positive",
                    });
                }
                if !sx.is_finite() || !sy.is_finite() || sx <= 0.0 || sy <= 0.0 {
                    return Err(SensorError::InvalidParameter {
                        what: "camera sensor_size must be finite and positive",
                    });
                }
            } else if !cam.fovy_deg.is_finite() || cam.fovy_deg <= 0.0 || cam.fovy_deg >= 180.0 {
                return Err(SensorError::InvalidParameter {
                    what: "camera fovy_deg must lie strictly in (0, 180)",
                });
            }
        }
    }
    if let Some([pcx, pcy]) = cam.principal
        && !(pcx.is_finite() && pcy.is_finite())
    {
        return Err(SensorError::InvalidParameter {
            what: "camera principal point offset must be finite",
        });
    }
    Ok(())
}

fn require_nonneg(value: f64, field: &'static str) -> Result<(), SensorError> {
    if !value.is_finite() {
        return Err(SensorError::NonFinite { field });
    }
    if value < 0.0 {
        return Err(SensorError::InvalidParameter {
            what: "geometric size must be nonnegative",
        });
    }
    Ok(())
}

fn validate_arr3(v: [f64; 3], field: &'static str) -> Result<(), SensorError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(SensorError::NonFinite { field })
    }
}

fn to_arr(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn from_arr(v: [f64; 3]) -> Vec3 {
    Vec3::new(v[0], v[1], v[2])
}

fn v_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v_neg(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

fn v_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v_norm_sq(a: [f64; 3]) -> f64 {
    v_dot(a, a)
}

fn v_norm(a: [f64; 3]) -> f64 {
    det::sqrt(v_norm_sq(a))
}

fn v_normalize(a: [f64; 3]) -> Option<[f64; 3]> {
    if !(a[0].is_finite() && a[1].is_finite() && a[2].is_finite()) {
        return None;
    }
    let ns = v_norm_sq(a);
    if !ns.is_finite() || ns <= DIR_NORM_SQ_FLOOR {
        return None;
    }
    Some(v_scale(a, 1.0 / det::sqrt(ns)))
}

fn default_ortho_tangent(n: [f64; 3]) -> [f64; 3] {
    let ref_ax = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let proj = v_sub(ref_ax, v_scale(n, v_dot(ref_ax, n)));
    v_normalize(proj).unwrap_or([0.0, 1.0, 0.0])
}

fn mat3_mul_vec(r: Mat3, v: [f64; 3]) -> [f64; 3] {
    let m = r.m;
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn mat3_mul_t_vec(r: Mat3, v: [f64; 3]) -> [f64; 3] {
    let m = r.m;
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

fn body_point_to_world(pose: Se3, local: [f64; 3]) -> [f64; 3] {
    v_add(
        to_arr(pose.translation()),
        mat3_mul_vec(pose.rotation().matrix(), local),
    )
}

fn contact_local_to_world(basis: [[f64; 3]; 3], local: [f64; 3]) -> [f64; 3] {
    [
        basis[0][0] * local[0] + basis[1][0] * local[1] + basis[2][0] * local[2],
        basis[0][1] * local[0] + basis[1][1] * local[1] + basis[2][1] * local[2],
        basis[0][2] * local[0] + basis[1][2] * local[1] + basis[2][2] * local[2],
    ]
}

fn world_to_contact_local(basis: [[f64; 3]; 3], world: [f64; 3]) -> [f64; 3] {
    [
        v_dot(basis[0], world),
        v_dot(basis[1], world),
        v_dot(basis[2], world),
    ]
}

fn wrench_add(a: Wrench, b: Wrench) -> Wrench {
    Wrench::new(a.torque + b.torque, a.force + b.force)
}

fn add_world_wrench_at_point(
    dst_body: &mut Wrench,
    body_pose: Se3,
    point_world: [f64; 3],
    force_world: [f64; 3],
    torque_world: [f64; 3],
    sign: f64,
) {
    let f_w = v_scale(force_world, sign);
    let t_w = v_scale(torque_world, sign);
    let arm_w = v_sub(point_world, to_arr(body_pose.translation()));
    let t_origin_w = v_add(t_w, v_cross(arm_w, f_w));
    let r = body_pose.rotation().matrix();
    let f_b = mat3_mul_t_vec(r, f_w);
    let t_b = mat3_mul_t_vec(r, t_origin_w);
    *dst_body = wrench_add(*dst_body, Wrench::new(from_arr(t_b), from_arr(f_b)));
}

fn quat_conj(q: Quat) -> Quat {
    Quat {
        w: q.w,
        x: -q.x,
        y: -q.y,
        z: -q.z,
    }
}

fn quat_mul(a: Quat, b: Quat) -> Quat {
    Quat {
        w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    }
}

fn quat_canonical_sign(q: Quat) -> f64 {
    for c in [q.w, q.x, q.y, q.z] {
        if c > 0.0 {
            return 1.0;
        }
        if c < 0.0 {
            return -1.0;
        }
    }
    1.0
}

fn normalize_quat4(q: [f64; 4]) -> Result<[f64; 4], SensorError> {
    if q.iter().any(|c| !c.is_finite()) {
        return Err(SensorError::NonFinite {
            field: "quaternion",
        });
    }
    let ns = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !ns.is_finite() || ns <= DIR_NORM_SQ_FLOOR {
        return Err(SensorError::InvalidParameter {
            what: "quaternion norm must be finite and nonzero",
        });
    }
    let inv = 1.0 / det::sqrt(ns);
    Ok([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
}

fn dd_sub3(a: [f64; 3], b: [f64; 3]) -> [Dd; 3] {
    [
        Dd::from_f64(a[0]) - Dd::from_f64(b[0]),
        Dd::from_f64(a[1]) - Dd::from_f64(b[1]),
        Dd::from_f64(a[2]) - Dd::from_f64(b[2]),
    ]
}

fn dd_scale3(a: [Dd; 3], s: f64) -> [Dd; 3] {
    let sd = Dd::from_f64(s);
    [a[0] * sd, a[1] * sd, a[2] * sd]
}

fn dd_cross3(a: [Dd; 3], b: [Dd; 3]) -> [Dd; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
