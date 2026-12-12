//! Batched shared-origin raycasting (`multi_ray_prepare` + `multi_ray`), analytic
//! primitive intersections, pyramid-accelerated heightfield delegation, exact
//! triangle-BVH Möller–Trumbore raycasting, conservative SDF sphere tracing,
//! 7 optical surface hazard classes, and wide-FOV camera ray-bundle generation
//! (bead `frankensim-mujoco-robotics-k6d9k.25`).
//!
//! # Mechanisms (MuJoCo 4.1.1 `engine_ray.c` + 4.1.0 `d0def6e64`)
//!
//! - **Analytic primitives ([`ray_geom`])**: closed-form intersections returning
//!   `(distance, outward_unit_normal)` for `Plane` (one-sided `+z` front face),
//!   `Sphere` (cancellation-safe centered quadratic), `Capsule` (watertight convex
//!   union of finite barrel and full end-cap sphere intervals), `Cylinder`
//!   (watertight radial/axial slab intersection), `Ellipsoid` (unit-sphere
//!   rescaling), and `Box` (watertight Kay–Kajiya slab intersection).
//! - **Heightfield ([`ray_hfield`])**: maps rays to local coordinates and delegates
//!   directly to [`HeightFieldChart::raycast`].
//! - **Triangle mesh BVH ([`ray_mesh`])**: zero-allocation iterative stack traversal
//!   over [`TriangleBvh`] with double-sided Möller–Trumbore intersection and
//!   deterministic `(distance, triangle_index)` tie-breaking.
//! - **SDF sphere tracing ([`ray_sdf`])**: conservative zero-allocation ray marching
//!   with sign-change bisection refinement over [`PosedSdf`] (analytic smooth SDFs
//!   and `C^0` `OctreeSdf`).
//! - **Shared-origin spherical bounding-angle culling ([`multi_ray_prepare`] +
//!   [`multi_ray`])**: computes exact padded bounding-sphere `[az_min, el_min,
//!   az_max, el_max]` rectangles (`az = atan2(y, x) in [-pi, pi]`, `el = atan2(rho, z)
//!   in [0, pi]`), handles zenith/nadir pole coverage (`rho <= r_eff` or
//!   `el_min <= 0` or `el_max >= pi` -> full `[-pi, +pi]`), handles origin inside or
//!   on the expanded bounding sphere (`dist <= r_eff` -> full `[-pi, +pi] x [0, pi]`),
//!   wraps `az_diff` into `(-pi, pi]`, and traverses active geoms front-to-back by
//!   `min_dist_lower = (dist - r_eff).max(0.0)` with strict `>` early exit so results
//!   match unculled brute-force ([`multi_ray_brute_force`]) bit-for-bit.
//! - **Optical hazard semantics ([`OpticalSurfaceClass`], [`RayOpticalPolicy`])**:
//!   `Geometric` hits every visible solid geom; `SensorPhysical` applies card-backed
//!   [`OpticalSurfaceProperties`] (glass pass-through, configurable specular mirror
//!   reflection returning true total virtual-image distance `t_1 + t_2`, and
//!   `BlackMatte` / `SteamScattering` dropout/flagging).
//! - **Wide-FOV camera ray bundles ([`CameraSpec`], [`generate_camera_rays_into`])**:
//!   `Pinhole` (8-coeff OpenCV/MuJoCo rational Brown–Conrady `[k1, k2, p1, p2, k3,
//!   k4, k5, k6]`), `Orthographic` (parallel rays with per-pixel origins, distortion
//!   refused), and Kannala–Brandt `Fisheye` (`>= 180°` up to `< 360°` FOV with
//!   `[k1, k2, k3, k4]` and optional odd-order radial `[k5, k6, k7, k8]`).
//!
//! All arithmetic is ordinary IEEE-754 `f64` with zero `.mul_add` / FMA, zero
//! `HashMap`/`HashSet`/`RefCell`, zero warm heap allocations when reusing caller
//! workspaces, and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use core::fmt;
use core::ops::BitOr;

use fs_geom::heightfield::{
    HeightFieldChart, HeightFieldError, HeightFieldRayHit, PrismSurface, TriangleId,
};
use fs_geom::{Point3, Vec3};

use crate::primitives::{ColliderPose, ColliderShape, PrimitiveError};
use crate::sdf::octree_sdf::TriangleBvh;
use crate::sdf::{PosedSdf, SdfGeometry};

/// Minimum admissible denominator / ray direction length (MuJoCo `mjMINVAL`).
pub const RAY_MIN_VAL: f64 = 1.0e-15;

/// Outward angular padding \[rad\] added to spherical bounding rectangles so
/// IEEE-754 rounding in `atan2`/`asin` never produces a false cull.
pub const BOUND_ANGLE_PAD_RAD: f64 = 1.0e-11;

/// Relative bounding-radius padding absorbing `f64` rounding and `ColliderPose`'s
/// `1e-9` orthonormality tolerance.
const BOUND_RADIUS_PAD_REL: f64 = 1.0e-8;

/// Absolute bounding-radius floor padding \[m\].
const BOUND_RADIUS_PAD_ABS: f64 = 1.0e-11;

/// Number of supported geom groups (`0..MAX_GEOM_GROUPS`, bitmask in `u32`).
pub const MAX_GEOM_GROUPS: u8 = 32;

/// Maximum iterative DFS stack depth for `TriangleBvh` traversal (max BVH depth is 60).
const MESH_BVH_STACK_CAP: usize = 128;

/// Barycentric seam tolerance matching `HeightFieldChart::raycast` so shared
/// interior edges on watertight meshes never leak rays.
const MESH_BARY_EPS: f64 = 1.0e-12;

/// Number of lens distortion coefficients per camera (MuJoCo `mjNDISTCOEF`).
pub const CAMERA_DISTORTION_COEFFS: usize = 8;

/// Sentinel distance returned on a miss or `NoHit` optical dropout.
pub const RAY_MISS_DISTANCE: f64 = -1.0;

/// Two pi (`2 * PI`).
const TWO_PI: f64 = 2.0 * PI;

// ---------------------------------------------------------------------------
// Pure IEEE-754 deterministic vector helpers (zero `.mul_add`, zero `unsafe`).
// ---------------------------------------------------------------------------

#[inline]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn canon_vec3(v: [f64; 3]) -> [f64; 3] {
    [canon_zero(v[0]), canon_zero(v[1]), canon_zero(v[2])]
}

#[inline]
fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add_scaled3(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Scale-safe 2D Euclidean norm built strictly from basic IEEE-754 operations.
#[inline]
fn robust_norm2(x: f64, y: f64) -> f64 {
    let m = x.abs().max(y.abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let sx = x / m;
    let sy = y / m;
    m * (sx * sx + sy * sy).sqrt()
}

/// Scale-safe 3D Euclidean norm built strictly from basic IEEE-754 operations.
#[inline]
fn robust_norm3(a: [f64; 3]) -> f64 {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let b = [a[0] / m, a[1] / m, a[2] / m];
    m * dot3(b, b).sqrt()
}

/// Scale-safe normalization returning `None` if non-finite or shorter than `RAY_MIN_VAL`.
#[inline]
fn robust_unit3(a: [f64; 3]) -> Option<[f64; 3]> {
    if !is_finite3(a) {
        return None;
    }
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 {
        return None;
    }
    let b = [a[0] / m, a[1] / m, a[2] / m];
    let len_b = dot3(b, b).sqrt();
    let len = m * len_b;
    if !(len.is_finite() && len >= RAY_MIN_VAL) {
        return None;
    }
    Some(canon_vec3([b[0] / len_b, b[1] / len_b, b[2] / len_b]))
}

/// Scale-safe normalization accepting any strictly positive finite norm (for unit normals).
#[inline]
fn robust_unit_normal(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    if !is_finite3(a) {
        return fallback;
    }
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if !(m > 0.0) {
        return fallback;
    }
    let b = [a[0] / m, a[1] / m, a[2] / m];
    let len_b = dot3(b, b).sqrt();
    if !(len_b.is_finite() && len_b > 0.0) {
        return fallback;
    }
    canon_vec3([b[0] / len_b, b[1] / len_b, b[2] / len_b])
}

/// Spherical azimuth `atan2(v_y, v_x) in [-pi, pi]`.
#[inline]
#[must_use]
pub fn ray_azimuth(dir: [f64; 3]) -> f64 {
    fs_math::det::atan2(dir[1], dir[0])
}

/// Spherical polar elevation angle `atan2(sqrt(v_x^2 + v_y^2), v_z) in [0, pi]`
/// (`0` = zenith `+Z`, `pi/2` = equator, `pi` = nadir `-Z`).
#[inline]
#[must_use]
pub fn ray_elevation(dir: [f64; 3]) -> f64 {
    fs_math::det::atan2(robust_norm2(dir[0], dir[1]), dir[2])
}

/// Wrap an azimuth difference `az - az_center` (both in `[-pi, pi]`) into `(-pi, pi]`.
#[inline]
#[must_use]
pub fn wrap_azimuth_diff(az: f64, az_center: f64) -> f64 {
    let mut diff = az - az_center;
    if diff > PI {
        diff -= TWO_PI;
    } else if diff <= -PI {
        diff += TWO_PI;
    }
    diff
}

// ---------------------------------------------------------------------------
// Typed refusals
// ---------------------------------------------------------------------------

/// Typed refusal returned by batched raycast, optical policy, and camera
/// ray-generation APIs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RayBatchError {
    /// A primitive shape failed admission.
    InvalidShape(PrimitiveError),
    /// A rigid pose failed admission.
    InvalidPose(PrimitiveError),
    /// A ray origin contained a non-finite coordinate.
    InvalidOrigin,
    /// A single ray direction was non-finite or shorter than [`RAY_MIN_VAL`].
    DegenerateDirection,
    /// A ray cutoff distance was `NaN` or negative (`f64::INFINITY` is permitted).
    InvalidCutoff {
        /// Exact IEEE-754 bits of the rejected cutoff.
        cutoff_bits: u64,
    },
    /// A batched ray at `ray_index` had a non-finite origin or degenerate direction.
    InvalidRay {
        /// Zero-based index of the offending ray.
        ray_index: usize,
        /// Human-readable cause.
        reason: &'static str,
    },
    /// A geom at `geom_index` had an invalid `geom_group >= MAX_GEOM_GROUPS`.
    InvalidGeomGroup {
        /// Zero-based index of the offending geom.
        geom_index: usize,
        /// Rejected group id.
        group: u8,
    },
    /// Optical surface properties violated `[0, 1]` bounds or energy conservation
    /// (`reflectivity + transmittance <= 1`).
    InvalidOpticalProperties {
        /// Human-readable cause.
        reason: &'static str,
    },
    /// Sensor optical policy thresholds were invalid.
    InvalidOpticalPolicy {
        /// Human-readable cause.
        reason: &'static str,
    },
    /// SDF sphere-tracing configuration parameters were invalid.
    InvalidSdfConfig {
        /// Human-readable cause.
        reason: &'static str,
    },
    /// Output [`RayDataFieldMask`] had unknown bits or failed buffer sizing.
    InvalidFieldMask {
        /// Raw rejected bitmask.
        bits: u32,
    },
    /// Camera depth-axis reference `(cam_origin, cam_z)` was non-finite or zero-length.
    InvalidCameraDepthAxis,
    /// Caller-supplied `origins.len()` and `directions.len()` differed.
    RaySliceLengthMismatch {
        /// Number of supplied origins.
        origins: usize,
        /// Number of supplied directions.
        directions: usize,
    },
    /// Prepared workspace geom count did not match the supplied `geoms` slice.
    PreparedGeomCountMismatch {
        /// Geom count prepared in the workspace.
        prepared: usize,
        /// Geom count supplied to `multi_ray_prepared`.
        actual: usize,
    },
    /// A heightfield raycast refused its input.
    HeightField(HeightFieldError),
    /// Camera intrinsics, resolution, FOV, or distortion parameters were invalid.
    InvalidCamera {
        /// Human-readable cause.
        reason: &'static str,
    },
    /// Shared-origin ray-direction generation was requested on an `Orthographic`
    /// camera whose pixels require distinct origins.
    OrthographicRequiresPerRayOrigins,
    /// A camera pixel fell outside the monotone/valid distortion domain.
    DistortionOutOfDomain {
        /// Pixel column index.
        col: u32,
        /// Pixel row index.
        row: u32,
    },
    /// Inverse radial/tangential distortion failed to converge to tolerance.
    DistortionDidNotConverge {
        /// Pixel column index.
        col: u32,
        /// Pixel row index.
        row: u32,
    },
}

impl fmt::Display for RayBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidShape(err) => write!(f, "ray geom shape refused: {err}"),
            Self::InvalidPose(err) => write!(f, "ray geom pose refused: {err}"),
            Self::InvalidOrigin => write!(f, "ray origin must contain finite coordinates"),
            Self::DegenerateDirection => {
                write!(
                    f,
                    "ray direction must be finite with norm >= {RAY_MIN_VAL:e}"
                )
            }
            Self::InvalidCutoff { cutoff_bits } => write!(
                f,
                "ray cutoff must be non-negative and not NaN (bits {cutoff_bits:#018x})"
            ),
            Self::InvalidRay { ray_index, reason } => {
                write!(f, "ray {ray_index} refused: {reason}")
            }
            Self::InvalidGeomGroup { geom_index, group } => write!(
                f,
                "geom {geom_index} group {group} exceeds maximum {}",
                MAX_GEOM_GROUPS - 1
            ),
            Self::InvalidOpticalProperties { reason } => {
                write!(f, "optical surface properties refused: {reason}")
            }
            Self::InvalidOpticalPolicy { reason } => {
                write!(f, "optical ray policy refused: {reason}")
            }
            Self::InvalidSdfConfig { reason } => write!(f, "SDF ray config refused: {reason}"),
            Self::InvalidFieldMask { bits } => {
                write!(
                    f,
                    "ray output field mask {bits:#010x} contains unknown bits"
                )
            }
            Self::InvalidCameraDepthAxis => {
                write!(
                    f,
                    "camera depth axis requires finite origin and non-zero finite z axis"
                )
            }
            Self::RaySliceLengthMismatch {
                origins,
                directions,
            } => write!(
                f,
                "per-origin ray slice length mismatch: {origins} origins vs {directions} directions"
            ),
            Self::PreparedGeomCountMismatch { prepared, actual } => write!(
                f,
                "prepared workspace holds {prepared} geoms but {actual} were supplied"
            ),
            Self::HeightField(err) => write!(f, "heightfield raycast refused: {err}"),
            Self::InvalidCamera { reason } => write!(f, "camera spec refused: {reason}"),
            Self::OrthographicRequiresPerRayOrigins => write!(
                f,
                "orthographic camera rays have distinct per-pixel origins; call generate_camera_rays_into"
            ),
            Self::DistortionOutOfDomain { col, row } => write!(
                f,
                "camera pixel ({col}, {row}) lies outside valid lens distortion domain"
            ),
            Self::DistortionDidNotConverge { col, row } => write!(
                f,
                "inverse lens distortion did not converge at camera pixel ({col}, {row})"
            ),
        }
    }
}

impl core::error::Error for RayBatchError {}

// ---------------------------------------------------------------------------
// Optical hazard surface classes & card-backed properties
// ---------------------------------------------------------------------------

/// Seven physical optical surface classes for interior LiDAR/depth-camera hazard
/// simulation without faking invisible collision geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum OpticalSurfaceClass {
    /// Standard Lambertian matte diffuse solid surface (default).
    #[default]
    Diffuse = 0,
    /// Bare or brushed metallic surface.
    Metallic = 1,
    /// Glossy dielectric or wet floor surface.
    Glossy = 2,
    /// Ultra-low-albedo matte black absorber (LiDAR dropout hazard).
    BlackMatte = 3,
    /// Clear glass or acrylic pane (passes beams through under `SensorPhysical`).
    GlassTransparent = 4,
    /// Front-surface specular mirror (reflects 1 bounce to virtual image).
    MirrorSpecular = 5,
    /// Dense steam, fog, or aerosol plume (scattering / dropout hazard).
    SteamScattering = 6,
}

impl OpticalSurfaceClass {
    /// All seven optical surface classes in canonical discriminant order.
    pub const ALL: [Self; 7] = [
        Self::Diffuse,
        Self::Metallic,
        Self::Glossy,
        Self::BlackMatte,
        Self::GlassTransparent,
        Self::MirrorSpecular,
        Self::SteamScattering,
    ];

    /// Stable numeric code (`0..=6`) matching packed `OPTICAL_CLASS` output fields.
    #[inline]
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Decode a numeric class code (`0..=6`), returning `None` if out of range.
    #[inline]
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Diffuse),
            1 => Some(Self::Metallic),
            2 => Some(Self::Glossy),
            3 => Some(Self::BlackMatte),
            4 => Some(Self::GlassTransparent),
            5 => Some(Self::MirrorSpecular),
            6 => Some(Self::SteamScattering),
            _ => None,
        }
    }

    /// Stable lowercase class name.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Diffuse => "diffuse",
            Self::Metallic => "metallic",
            Self::Glossy => "glossy",
            Self::BlackMatte => "black_matte",
            Self::GlassTransparent => "glass_transparent",
            Self::MirrorSpecular => "mirror_specular",
            Self::SteamScattering => "steam_scattering",
        }
    }
}

/// Configurable card-backed optical properties for a single surface/geom.
///
/// Conservation invariant: every component lies in `[0.0, 1.0]` and
/// `reflectivity + transmittance <= 1.0 + 1e-12` (reflected + transmitted
/// fraction cannot exceed incident energy).
///
/// The nominal defaults returned by [`Self::for_class`] represent generic NIR
/// (~905 nm) architectural reference values (clearly marked as nominal reference
/// presets; production robot underwriting should populate these directly from
/// `fs-matdb` material cards).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpticalSurfaceProperties {
    /// Total hemispherical reflectance fraction in `[0.0, 1.0]`.
    pub reflectivity: f64,
    /// Direct optical transmittance fraction in `[0.0, 1.0]`.
    pub transmittance: f64,
    /// Fraction of reflected energy that is mirror-specular in `[0.0, 1.0]`.
    pub specular_fraction: f64,
    /// Volumetric / aerosol scattering hazard factor in `[0.0, 1.0]`.
    pub scattering_coeff: f64,
}

impl OpticalSurfaceProperties {
    /// Construct and validate explicit card-backed optical properties.
    pub fn new(
        reflectivity: f64,
        transmittance: f64,
        specular_fraction: f64,
        scattering_coeff: f64,
    ) -> Result<Self, RayBatchError> {
        let props = Self {
            reflectivity,
            transmittance,
            specular_fraction,
            scattering_coeff,
        };
        props.validate()?;
        Ok(props)
    }

    /// Nominal reference properties for each [`OpticalSurfaceClass`] (generic
    /// ~905 nm rangefinder defaults; override from `fs-matdb` cards when available).
    #[must_use]
    pub const fn for_class(class: OpticalSurfaceClass) -> Self {
        match class {
            OpticalSurfaceClass::Diffuse => Self {
                reflectivity: 0.60,
                transmittance: 0.0,
                specular_fraction: 0.0,
                scattering_coeff: 0.0,
            },
            OpticalSurfaceClass::Metallic => Self {
                reflectivity: 0.80,
                transmittance: 0.0,
                specular_fraction: 0.45,
                scattering_coeff: 0.0,
            },
            OpticalSurfaceClass::Glossy => Self {
                reflectivity: 0.40,
                transmittance: 0.0,
                specular_fraction: 0.35,
                scattering_coeff: 0.0,
            },
            OpticalSurfaceClass::BlackMatte => Self {
                reflectivity: 0.02,
                transmittance: 0.0,
                specular_fraction: 0.0,
                scattering_coeff: 0.0,
            },
            OpticalSurfaceClass::GlassTransparent => Self {
                reflectivity: 0.08,
                transmittance: 0.90,
                specular_fraction: 1.0,
                scattering_coeff: 0.0,
            },
            OpticalSurfaceClass::MirrorSpecular => Self {
                reflectivity: 0.95,
                transmittance: 0.0,
                specular_fraction: 0.98,
                scattering_coeff: 0.0,
            },
            OpticalSurfaceClass::SteamScattering => Self {
                reflectivity: 0.10,
                transmittance: 0.15,
                specular_fraction: 0.0,
                scattering_coeff: 0.85,
            },
        }
    }

    /// Validate `[0, 1]` bounds and reflectance + transmittance energy conservation.
    pub fn validate(&self) -> Result<(), RayBatchError> {
        let in_unit = |v: f64| v.is_finite() && (0.0..=1.0).contains(&v);
        if !in_unit(self.reflectivity) {
            return Err(RayBatchError::InvalidOpticalProperties {
                reason: "reflectivity must be finite and in [0, 1]",
            });
        }
        if !in_unit(self.transmittance) {
            return Err(RayBatchError::InvalidOpticalProperties {
                reason: "transmittance must be finite and in [0, 1]",
            });
        }
        if !in_unit(self.specular_fraction) {
            return Err(RayBatchError::InvalidOpticalProperties {
                reason: "specular_fraction must be finite and in [0, 1]",
            });
        }
        if !in_unit(self.scattering_coeff) {
            return Err(RayBatchError::InvalidOpticalProperties {
                reason: "scattering_coeff must be finite and in [0, 1]",
            });
        }
        if self.reflectivity + self.transmittance > 1.0 + 1.0e-12 {
            return Err(RayBatchError::InvalidOpticalProperties {
                reason: "reflectivity + transmittance must not exceed 1.0 (energy conservation)",
            });
        }
        Ok(())
    }
}

impl Default for OpticalSurfaceProperties {
    fn default() -> Self {
        Self::for_class(OpticalSurfaceClass::Diffuse)
    }
}

/// How `SensorPhysical` encodes dropout hazards (`BlackMatte`, `SteamScattering`,
/// or sub-threshold reflectivity).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OpticalDropoutMode {
    /// Emit a range dropout miss (`distance = -1.0`, `geom_id = -1`) while still
    /// recording the explicit dropout [`RayOpticalFlag`].
    #[default]
    NoHit,
    /// Preserve the geometric hit (`distance`, `geom_id`, `normal`, `optical_class`)
    /// alongside the explicit dropout [`RayOpticalFlag`].
    FlaggedHit,
}

/// Threshold parameters driving [`RayOpticalPolicy::SensorPhysical`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorOpticalConfig {
    /// Minimum surface reflectivity in `[0, 1]` required for a valid return.
    pub min_return_reflectivity: f64,
    /// Minimum transmittance in `[0, 1]` for transparent pass-through (`GlassTransparent`
    /// or low-scattering `SteamScattering`).
    pub pass_through_transmittance: f64,
    /// Minimum reflectivity in `[0, 1]` for `MirrorSpecular` reflection.
    pub min_mirror_reflectivity: f64,
    /// Minimum `specular_fraction` in `[0, 1]` for `MirrorSpecular` reflection.
    pub min_mirror_specular_fraction: f64,
    /// Scattering hazard threshold in `[0, 1]` above/at which `SteamScattering`
    /// triggers a scattering dropout flag.
    pub max_steam_scattering: f64,
    /// Maximum specular mirror bounces (`0..=4`; default `1`).
    pub max_mirror_bounces: u8,
    /// Self-intersection origin bias \[m\] applied on non-convex (`Mesh`/`HeightField`/`Sdf`)
    /// mirror bounce rays (`>= 0.0`, default `1e-9`). Convex analytic primitives exclude
    /// the struck mirror geom directly with zero bias error.
    pub bounce_origin_bias_m: f64,
    /// Output encoding when a dropout hazard triggers.
    pub dropout_mode: OpticalDropoutMode,
}

impl SensorOpticalConfig {
    /// Maximum permitted specular mirror bounce depth.
    pub const MAX_ALLOWED_MIRROR_BOUNCES: u8 = 4;

    /// Nominal sensor optical thresholds (1 mirror bounce, `NoHit` dropouts).
    pub const DEFAULT: Self = Self {
        min_return_reflectivity: 0.05,
        pass_through_transmittance: 0.50,
        min_mirror_reflectivity: 0.50,
        min_mirror_specular_fraction: 0.50,
        max_steam_scattering: 0.50,
        max_mirror_bounces: 1,
        bounce_origin_bias_m: 1.0e-9,
        dropout_mode: OpticalDropoutMode::NoHit,
    };

    /// Validate sensor optical thresholds.
    pub fn validate(&self) -> Result<(), RayBatchError> {
        let in_unit = |v: f64| v.is_finite() && (0.0..=1.0).contains(&v);
        if !in_unit(self.min_return_reflectivity) {
            return Err(RayBatchError::InvalidOpticalPolicy {
                reason: "min_return_reflectivity must be finite and in [0, 1]",
            });
        }
        if !in_unit(self.pass_through_transmittance) {
            return Err(RayBatchError::InvalidOpticalPolicy {
                reason: "pass_through_transmittance must be finite and in [0, 1]",
            });
        }
        if !in_unit(self.min_mirror_reflectivity) {
            return Err(RayBatchError::InvalidOpticalPolicy {
                reason: "min_mirror_reflectivity must be finite and in [0, 1]",
            });
        }
        if !in_unit(self.min_mirror_specular_fraction) {
            return Err(RayBatchError::InvalidOpticalPolicy {
                reason: "min_mirror_specular_fraction must be finite and in [0, 1]",
            });
        }
        if !in_unit(self.max_steam_scattering) {
            return Err(RayBatchError::InvalidOpticalPolicy {
                reason: "max_steam_scattering must be finite and in [0, 1]",
            });
        }
        if self.max_mirror_bounces > Self::MAX_ALLOWED_MIRROR_BOUNCES {
            return Err(RayBatchError::InvalidOpticalPolicy {
                reason: "max_mirror_bounces exceeds MAX_ALLOWED_MIRROR_BOUNCES (4)",
            });
        }
        if !self.bounce_origin_bias_m.is_finite() || self.bounce_origin_bias_m < 0.0 {
            return Err(RayBatchError::InvalidOpticalPolicy {
                reason: "bounce_origin_bias_m must be finite and non-negative",
            });
        }
        Ok(())
    }
}

impl Default for SensorOpticalConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Optical interaction mode for batched raycasts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum RayOpticalPolicy {
    /// Ground-truth geometric scan: hits every visible solid geom regardless of
    /// [`OpticalSurfaceClass`].
    #[default]
    Geometric,
    /// Physical LiDAR/rangefinder scan honoring [`OpticalSurfaceClass`] and
    /// card-backed [`OpticalSurfaceProperties`].
    SensorPhysical(SensorOpticalConfig),
}

impl RayOpticalPolicy {
    /// Convenience constructor for `SensorPhysical(SensorOpticalConfig::DEFAULT)`.
    #[must_use]
    pub const fn sensor_physical() -> Self {
        Self::SensorPhysical(SensorOpticalConfig::DEFAULT)
    }

    /// Validate policy configuration.
    pub fn validate(&self) -> Result<(), RayBatchError> {
        match self {
            Self::Geometric => Ok(()),
            Self::SensorPhysical(cfg) => cfg.validate(),
        }
    }
}

/// Diagnostic classification describing the optical path outcome of one ray.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum RayOpticalFlag {
    /// Ray missed all candidate geometry within `cutoff`.
    #[default]
    Miss = 0,
    /// Direct return from an opaque surface with no glass crossing or bounce.
    DirectHit = 1,
    /// Passed through one or more `GlassTransparent` (or low-scattering transmissive)
    /// surfaces before hitting a solid target behind.
    GlassTransmitted = 2,
    /// Passed through transmissive glass but hit nothing behind within `cutoff`.
    GlassTransmittedMiss = 3,
    /// Reflected off `MirrorSpecular` and struck a secondary target at true total
    /// virtual-image path length `t_1 + t_2`.
    MirrorReflected = 4,
    /// Reflected off `MirrorSpecular` and hit another mirror at the bounce cap.
    MirrorBounceLimit = 5,
    /// Reflected off `MirrorSpecular` and missed all geometry within remaining cutoff.
    MirrorReflectedMiss = 6,
    /// Absorbed by a low-reflectivity `BlackMatte` surface (see [`OpticalDropoutMode`]).
    DropoutBlackMatte = 7,
    /// Scattered/attenuated by dense `SteamScattering` (see [`OpticalDropoutMode`]).
    DropoutSteamScattering = 8,
    /// Opaque surface reflectivity fell below `min_return_reflectivity`.
    DropoutLowReflectivity = 9,
}

// ---------------------------------------------------------------------------
// Selectable ray output field mask (MuJoCo mjtRayDataField + GEOM_ID + OPTICAL_CLASS)
// ---------------------------------------------------------------------------

/// Bitmask selecting which fields are packed per ray in [`MultiRayOutput`].
///
/// Field widths and packing order match MuJoCo `mjtRayDataField` followed by
/// `GEOM_ID` and `OPTICAL_CLASS`:
/// - [`Self::DIST`]: 1 scalar (`-1.0` on miss)
/// - [`Self::DIR`]: 3 scalars (unit ray direction on hit, `[0, 0, 0]` on miss)
/// - [`Self::ORIGIN`]: 3 scalars (ray origin)
/// - [`Self::POINT`]: 3 scalars (`origin + dist * dir` on hit, `[0, 0, 0]` on miss)
/// - [`Self::NORMAL`]: 3 scalars (world outward unit normal on hit, `[0, 0, 0]` on miss)
/// - [`Self::DEPTH`]: 1 scalar (`-dot(point - cam_pos, cam_z)` or `dist`, `-1.0` on miss)
/// - [`Self::GEOM_ID`]: 1 scalar (zero-based geom index as `f64`, `-1.0` on miss)
/// - [`Self::OPTICAL_CLASS`]: 1 scalar ([`OpticalSurfaceClass::code`] as `f64`, `-1.0` on miss)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RayDataFieldMask(u32);

impl RayDataFieldMask {
    /// Empty mask (0 scalars packed per ray; `geom_ids`, `optical_classes`, `flags` still populated).
    pub const EMPTY: Self = Self(0);
    /// Distance from ray origin to struck surface \[m\] (1 scalar).
    pub const DIST: Self = Self(1 << 0);
    /// Normalized world ray direction (3 scalars; `[0, 0, 0]` on miss).
    pub const DIR: Self = Self(1 << 1);
    /// World ray origin \[m\] (3 scalars).
    pub const ORIGIN: Self = Self(1 << 2);
    /// World hit point (or virtual-image point on mirror reflection) \[m\] (3 scalars).
    pub const POINT: Self = Self(1 << 3);
    /// World outward unit surface normal at struck surface (3 scalars).
    pub const NORMAL: Self = Self(1 << 4);
    /// Camera-plane depth `-dot(point - cam_origin, cam_z)` or `dist` \[m\] (1 scalar).
    pub const DEPTH: Self = Self(1 << 5);
    /// Hit geom index as `f64` (`-1.0` on miss, 1 scalar).
    pub const GEOM_ID: Self = Self(1 << 6);
    /// Hit [`OpticalSurfaceClass::code`] as `f64` (`-1.0` on miss, 1 scalar).
    pub const OPTICAL_CLASS: Self = Self(1 << 7);
    /// All 8 fields enabled (16 scalars per ray).
    pub const ALL: Self = Self((1 << 8) - 1);

    /// Construct from raw bits, refusing unknown high bits.
    pub const fn from_bits(bits: u32) -> Result<Self, RayBatchError> {
        if bits & !Self::ALL.0 != 0 {
            Err(RayBatchError::InvalidFieldMask { bits })
        } else {
            Ok(Self(bits))
        }
    }

    /// Raw bit representation.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when every bit in `other` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Bitwise union of two masks.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Number of `f64` scalars packed per ray for this mask.
    #[inline]
    #[must_use]
    pub const fn stride(self) -> usize {
        let mut s = 0_usize;
        if self.contains(Self::DIST) {
            s += 1;
        }
        if self.contains(Self::DIR) {
            s += 3;
        }
        if self.contains(Self::ORIGIN) {
            s += 3;
        }
        if self.contains(Self::POINT) {
            s += 3;
        }
        if self.contains(Self::NORMAL) {
            s += 3;
        }
        if self.contains(Self::DEPTH) {
            s += 1;
        }
        if self.contains(Self::GEOM_ID) {
            s += 1;
        }
        if self.contains(Self::OPTICAL_CLASS) {
            s += 1;
        }
        s
    }

    /// Scalar offset of a single canonical field within one ray's packed slice,
    /// or `None` if `single_field` is not a single enabled field bit.
    #[inline]
    #[must_use]
    pub const fn field_offset(self, single_field: Self) -> Option<usize> {
        if single_field.0.count_ones() != 1 || !self.contains(single_field) {
            return None;
        }
        let preceding = Self(self.0 & (single_field.0 - 1));
        Some(preceding.stride())
    }
}

impl Default for RayDataFieldMask {
    fn default() -> Self {
        Self::DIST
    }
}

impl BitOr for RayDataFieldMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

// ---------------------------------------------------------------------------
// Geometry descriptors & hit records
// ---------------------------------------------------------------------------

/// Borrowed shape variants supported by [`RayGeom`] and [`multi_ray`].
#[derive(Clone, Copy, Debug)]
pub enum RayGeomShape<'a> {
    /// One of the six closed-form analytic primitives (`Plane`, `Sphere`,
    /// `Capsule`, `Ellipsoid`, `Cylinder`, `Box`).
    Primitive(ColliderShape),
    /// Pyramid-accelerated triangulated terrain heightfield.
    HeightField(&'a HeightFieldChart),
    /// Binary bounding-volume hierarchy over a triangle mesh.
    Mesh(&'a TriangleBvh),
    /// Analytic smooth primitive SDF or `C^0` `OctreeSdf`.
    Sdf(SdfGeometry<'a>),
}

impl RayGeomShape<'_> {
    /// Returns `true` for strictly convex analytic primitives (for which a
    /// specular mirror bounce cannot self-intersect the struck geom).
    #[inline]
    #[must_use]
    pub const fn is_convex_primitive(&self) -> bool {
        matches!(self, Self::Primitive(_))
    }

    /// Validate underlying primitive parameters.
    pub fn validate(&self) -> Result<(), RayBatchError> {
        match self {
            Self::Primitive(shape) => shape.validate().map_err(RayBatchError::InvalidShape),
            Self::Sdf(sdf) => sdf.validate().map_err(RayBatchError::InvalidShape),
            Self::HeightField(_) | Self::Mesh(_) => Ok(()),
        }
    }

    /// Tight local-frame bounding sphere `(local_center, radius)`, or `None`
    /// for unbounded planes.
    #[must_use]
    pub fn local_bounding_sphere(&self) -> Option<([f64; 3], f64)> {
        match self {
            Self::Primitive(shape) => shape.bounding_radius().map(|r| ([0.0; 3], r)),
            Self::HeightField(hf) => {
                let aabb = hf.local_aabb();
                let lo = [aabb.min.x, aabb.min.y, aabb.min.z];
                let hi = [aabb.max.x, aabb.max.y, aabb.max.z];
                Some(aabb_bounding_sphere(lo, hi))
            }
            Self::Mesh(bvh) => {
                let (lo, hi) = bvh.root_aabb();
                Some(aabb_bounding_sphere(lo, hi))
            }
            Self::Sdf(sdf) => match sdf {
                SdfGeometry::Primitive(shape) => shape.bounding_radius().map(|r| ([0.0; 3], r)),
                SdfGeometry::Parametric(shape) => Some(shape.local_bounding_sphere()),
                SdfGeometry::Octree(oct) => {
                    let (lo, hi) = oct.root_aabb();
                    Some(aabb_bounding_sphere(lo, hi))
                }
            },
        }
    }
}

#[inline]
fn aabb_bounding_sphere(lo: [f64; 3], hi: [f64; 3]) -> ([f64; 3], f64) {
    let center = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let half = [
        0.5 * (hi[0] - lo[0]),
        0.5 * (hi[1] - lo[1]),
        0.5 * (hi[2] - lo[2]),
    ];
    (center, robust_norm3(half))
}

/// One posed scene geometry entry for [`multi_ray_prepare`] and [`multi_ray`].
#[derive(Clone, Copy, Debug)]
pub struct RayGeom<'a> {
    /// Underlying geometry chart.
    pub shape: RayGeomShape<'a>,
    /// Rigid local-to-world pose (`world = R * local + position`).
    pub pose: ColliderPose,
    /// Owning body identifier (used with [`MultiRayOptions::exclude_body`]).
    pub body_id: u32,
    /// Whether this geom belongs to a static (world-welded) body.
    pub is_static: bool,
    /// Geom group index in `0..MAX_GEOM_GROUPS`.
    pub geom_group: u8,
    /// Visibility flag (`false` mirrors MuJoCo `rgba[3] == 0` elimination).
    pub visible: bool,
    /// Physical optical surface class tag.
    pub optical_class: OpticalSurfaceClass,
    /// Card-backed reflectance / transmittance / scattering properties.
    pub optical_properties: OpticalSurfaceProperties,
}

impl<'a> RayGeom<'a> {
    /// Construct a visible static `Diffuse` primitive geom in group `0`, body `0`.
    #[must_use]
    pub const fn primitive(shape: ColliderShape, pose: ColliderPose) -> Self {
        Self::from_shape(RayGeomShape::Primitive(shape), pose)
    }

    /// Construct a visible static `Diffuse` heightfield geom in group `0`, body `0`.
    #[must_use]
    pub const fn heightfield(heightfield: &'a HeightFieldChart, pose: ColliderPose) -> Self {
        Self::from_shape(RayGeomShape::HeightField(heightfield), pose)
    }

    /// Construct a visible static `Diffuse` triangle-BVH mesh geom in group `0`, body `0`.
    #[must_use]
    pub const fn mesh(bvh: &'a TriangleBvh, pose: ColliderPose) -> Self {
        Self::from_shape(RayGeomShape::Mesh(bvh), pose)
    }

    /// Construct a visible static `Diffuse` SDF geom in group `0`, body `0`.
    #[must_use]
    pub const fn sdf(sdf: SdfGeometry<'a>, pose: ColliderPose) -> Self {
        Self::from_shape(RayGeomShape::Sdf(sdf), pose)
    }

    /// Construct from any [`RayGeomShape`] with default metadata (`Diffuse`, static, group 0).
    #[must_use]
    pub const fn from_shape(shape: RayGeomShape<'a>, pose: ColliderPose) -> Self {
        Self {
            shape,
            pose,
            body_id: 0,
            is_static: true,
            geom_group: 0,
            visible: true,
            optical_class: OpticalSurfaceClass::Diffuse,
            optical_properties: OpticalSurfaceProperties::for_class(OpticalSurfaceClass::Diffuse),
        }
    }

    /// Assign owning `body_id` and `is_static` status.
    #[must_use]
    pub const fn with_body(mut self, body_id: u32, is_static: bool) -> Self {
        self.body_id = body_id;
        self.is_static = is_static;
        self
    }

    /// Assign `geom_group` (`0..MAX_GEOM_GROUPS`).
    #[must_use]
    pub const fn with_group(mut self, geom_group: u8) -> Self {
        self.geom_group = geom_group;
        self
    }

    /// Set visibility flag (`false` excludes geom during `multi_ray_prepare`).
    #[must_use]
    pub const fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    /// Set [`OpticalSurfaceClass`] and update [`Self::optical_properties`] to its
    /// nominal reference defaults.
    #[must_use]
    pub const fn with_optical_class(mut self, optical_class: OpticalSurfaceClass) -> Self {
        self.optical_class = optical_class;
        self.optical_properties = OpticalSurfaceProperties::for_class(optical_class);
        self
    }

    /// Override [`Self::optical_properties`] with explicit card-backed parameters.
    #[must_use]
    pub const fn with_optical_properties(
        mut self,
        optical_properties: OpticalSurfaceProperties,
    ) -> Self {
        self.optical_properties = optical_properties;
        self
    }
}

/// Basic single-geom ray intersection result in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayGeomHit {
    /// Euclidean distance along the unit ray direction \[m\] (`>= 0.0`).
    pub distance: f64,
    /// Outward unit surface normal in world coordinates.
    pub normal: [f64; 3],
}

/// Detailed heightfield ray intersection result in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHfieldHit {
    /// Euclidean distance along the unit ray direction \[m\] (`>= 0.0`).
    pub distance: f64,
    /// Outward unit surface normal in world coordinates.
    pub normal: [f64; 3],
    /// Struck heightfield triangle prism identifier.
    pub triangle: TriangleId,
    /// Which exterior prism face was struck.
    pub surface: PrismSurface,
}

/// Detailed triangle-BVH ray intersection result in world coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayMeshHit {
    /// Euclidean distance along the unit ray direction \[m\] (`>= 0.0`).
    pub distance: f64,
    /// CCW outward unit face normal in world coordinates.
    pub normal: [f64; 3],
    /// Zero-based index into `TriangleBvh::triangles()`.
    pub triangle_index: usize,
    /// Barycentric `(u, v)` coordinates (`w = 1 - u - v`).
    pub barycentric: [f64; 2],
}

/// Sphere-tracing parameters for [`ray_sdf`] and SDF geoms inside [`multi_ray`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfRayConfig {
    /// Maximum number of sphere-trace marching iterations (`>= 1`).
    pub max_steps: u32,
    /// Surface hit tolerance on `|signed_distance|` \[m\] (`> 0.0`).
    pub hit_tol: f64,
    /// Conservative step multiplier in `(0.0, 1.0]` used on approximate/interior
    /// SDFs (`OctreeSdf`, IQ `Ellipsoid`, or interior ray exits).
    pub step_safety: f64,
    /// Number of deterministic bisection iterations on a signed-distance sign flip.
    pub bisect_iters: u32,
    /// Upper marching limit \[m\] used when `cutoff` is infinite on an unbounded SDF.
    pub unbounded_max_t: f64,
}

impl SdfRayConfig {
    /// Default conservative SDF sphere-tracing configuration.
    pub const DEFAULT: Self = Self {
        max_steps: 160,
        hit_tol: 1.0e-9,
        step_safety: 0.85,
        bisect_iters: 24,
        unbounded_max_t: 1.0e6,
    };

    /// Validate all fields of the SDF sphere-tracing configuration.
    pub fn validate(&self) -> Result<(), RayBatchError> {
        if self.max_steps == 0 {
            return Err(RayBatchError::InvalidSdfConfig {
                reason: "max_steps must be >= 1",
            });
        }
        if !self.hit_tol.is_finite() || self.hit_tol <= 0.0 {
            return Err(RayBatchError::InvalidSdfConfig {
                reason: "hit_tol must be finite and strictly positive",
            });
        }
        if !self.step_safety.is_finite() || !(self.step_safety > 0.0 && self.step_safety <= 1.0) {
            return Err(RayBatchError::InvalidSdfConfig {
                reason: "step_safety must be finite and in (0, 1]",
            });
        }
        if !self.unbounded_max_t.is_finite() || self.unbounded_max_t <= 0.0 {
            return Err(RayBatchError::InvalidSdfConfig {
                reason: "unbounded_max_t must be finite and strictly positive",
            });
        }
        Ok(())
    }
}

impl Default for SdfRayConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

// ---------------------------------------------------------------------------
// Closed-form analytic primitive ray intersections (local + world)
// ---------------------------------------------------------------------------

/// Cancellation-safe roots `(t0, t1)` (`t0 <= t1`) of `||o + t * d||^2 = r^2`.
#[inline]
fn sphere_interval_local(o: [f64; 3], d: [f64; 3], r: f64) -> Option<(f64, f64)> {
    let a = dot3(d, d);
    if !(a.is_finite() && a > 0.0) {
        return None;
    }
    let tc = -dot3(d, o) / a;
    if !tc.is_finite() {
        return None;
    }
    let m = add_scaled3(o, d, tc);
    let disc = r * r - dot3(m, m);
    if !(disc >= 0.0) {
        return None;
    }
    let hc = (disc / a).sqrt();
    let t0 = tc - hc;
    let t1 = tc + hc;
    (t0.is_finite() && t1.is_finite()).then_some((t0, t1))
}

/// Cancellation-safe roots `(t0, t1)` (`t0 <= t1`) of `(ox + t*dx)^2 + (oy + t*dy)^2 = r^2`.
#[inline]
fn inf_cylinder_interval_2d(ox: f64, oy: f64, dx: f64, dy: f64, r: f64) -> Option<(f64, f64)> {
    let a = dx * dx + dy * dy;
    if a == 0.0 {
        return (ox * ox + oy * oy <= r * r).then_some((f64::NEG_INFINITY, f64::INFINITY));
    }
    if !a.is_finite() {
        return None;
    }
    let tc = -(dx * ox + dy * oy) / a;
    if !tc.is_finite() {
        return None;
    }
    let mx = ox + tc * dx;
    let my = oy + tc * dy;
    let disc = r * r - (mx * mx + my * my);
    if !(disc >= 0.0) {
        return None;
    }
    let hc = (disc / a).sqrt();
    Some((tc - hc, tc + hc))
}

struct CylinderSlab {
    t_enter: f64,
    t_exit: f64,
    side_lo: f64,
    side_hi: f64,
    tz_lo: f64,
    tz_hi: f64,
    tr_lo: f64,
    tr_hi: f64,
}

/// Finite Z-aligned cylinder slab interval.
#[inline]
fn finite_cylinder_slab_local(
    o: [f64; 3],
    d: [f64; 3],
    radius: f64,
    half_length: f64,
) -> Option<CylinderSlab> {
    let (tr_lo, tr_hi) = inf_cylinder_interval_2d(o[0], o[1], d[0], d[1], radius)?;
    let (tz_lo, tz_hi, side_lo, side_hi) = if d[2] == 0.0 {
        if o[2].abs() > half_length {
            return None;
        }
        (f64::NEG_INFINITY, f64::INFINITY, -1.0, 1.0)
    } else {
        let t_neg = (-half_length - o[2]) / d[2];
        let t_pos = (half_length - o[2]) / d[2];
        if t_neg <= t_pos {
            (t_neg, t_pos, -1.0, 1.0)
        } else {
            (t_pos, t_neg, 1.0, -1.0)
        }
    };
    let t_enter = tr_lo.max(tz_lo);
    let t_exit = tr_hi.min(tz_hi);
    if t_enter > t_exit {
        return None;
    }
    Some(CylinderSlab {
        t_enter,
        t_exit,
        side_lo,
        side_hi,
        tz_lo,
        tz_hi,
        tr_lo,
        tr_hi,
    })
}

#[inline]
fn ray_plane_local(o: [f64; 3], d: [f64; 3]) -> Option<(f64, [f64; 3])> {
    if d[2] > -RAY_MIN_VAL {
        return None;
    }
    let t = -o[2] / d[2];
    if !t.is_finite() || t < 0.0 {
        return None;
    }
    Some((canon_zero(t), [0.0, 0.0, 1.0]))
}

#[inline]
fn ray_sphere_local(o: [f64; 3], d: [f64; 3], radius: f64) -> Option<(f64, [f64; 3])> {
    let (t0, t1) = sphere_interval_local(o, d, radius)?;
    let t = if t0 >= 0.0 {
        t0
    } else if t1 >= 0.0 {
        t1
    } else {
        return None;
    };
    let p = add_scaled3(o, d, t);
    let n = robust_unit_normal(p, [1.0, 0.0, 0.0]);
    Some((canon_zero(t), n))
}

/// Exact watertight ray-capsule intersection via the convex union of intervals
/// `Cylinder(r, hl) U Sphere((0, 0, +hl), r) U Sphere((0, 0, -hl), r)`.
#[inline]
fn ray_capsule_local(
    o: [f64; 3],
    d: [f64; 3],
    radius: f64,
    half_length: f64,
) -> Option<(f64, [f64; 3])> {
    let mut t_enter = f64::INFINITY;
    let mut t_exit = f64::NEG_INFINITY;
    let mut any_hit = false;

    if let Some(slab) = finite_cylinder_slab_local(o, d, radius, half_length) {
        any_hit = true;
        t_enter = t_enter.min(slab.t_enter);
        t_exit = t_exit.max(slab.t_exit);
    }
    if let Some((lo, hi)) = sphere_interval_local([o[0], o[1], o[2] - half_length], d, radius) {
        any_hit = true;
        t_enter = t_enter.min(lo);
        t_exit = t_exit.max(hi);
    }
    if let Some((lo, hi)) = sphere_interval_local([o[0], o[1], o[2] + half_length], d, radius) {
        any_hit = true;
        t_enter = t_enter.min(lo);
        t_exit = t_exit.max(hi);
    }

    if !any_hit || t_exit < 0.0 {
        return None;
    }
    let t = if t_enter >= 0.0 { t_enter } else { t_exit };
    if !t.is_finite() {
        return None;
    }
    let p = add_scaled3(o, d, t);
    let cz = p[2].clamp(-half_length, half_length);
    let n = robust_unit_normal([p[0], p[1], p[2] - cz], [1.0, 0.0, 0.0]);
    Some((canon_zero(t), n))
}

#[inline]
fn ray_cylinder_local(
    o: [f64; 3],
    d: [f64; 3],
    radius: f64,
    half_length: f64,
) -> Option<(f64, [f64; 3])> {
    let slab = finite_cylinder_slab_local(o, d, radius, half_length)?;
    if slab.t_exit < 0.0 {
        return None;
    }
    let (t, n) = if slab.t_enter >= 0.0 {
        if slab.tz_lo >= slab.tr_lo {
            (slab.t_enter, [0.0, 0.0, slab.side_lo])
        } else {
            let px = o[0] + slab.t_enter * d[0];
            let py = o[1] + slab.t_enter * d[1];
            (
                slab.t_enter,
                robust_unit_normal([px, py, 0.0], [1.0, 0.0, 0.0]),
            )
        }
    } else if slab.tz_hi <= slab.tr_hi {
        (slab.t_exit, [0.0, 0.0, slab.side_hi])
    } else {
        let px = o[0] + slab.t_exit * d[0];
        let py = o[1] + slab.t_exit * d[1];
        (
            slab.t_exit,
            robust_unit_normal([px, py, 0.0], [1.0, 0.0, 0.0]),
        )
    };
    if !t.is_finite() {
        return None;
    }
    Some((canon_zero(t), n))
}

#[inline]
fn ray_ellipsoid_local(o: [f64; 3], d: [f64; 3], radii: [f64; 3]) -> Option<(f64, [f64; 3])> {
    let q = [o[0] / radii[0], o[1] / radii[1], o[2] / radii[2]];
    let v = [d[0] / radii[0], d[1] / radii[1], d[2] / radii[2]];
    let (t0, t1) = sphere_interval_local(q, v, 1.0)?;
    let t = if t0 >= 0.0 {
        t0
    } else if t1 >= 0.0 {
        t1
    } else {
        return None;
    };
    let p = add_scaled3(o, d, t);
    let g = [
        (p[0] / radii[0]) / radii[0],
        (p[1] / radii[1]) / radii[1],
        (p[2] / radii[2]) / radii[2],
    ];
    let n = robust_unit_normal(g, [1.0, 0.0, 0.0]);
    Some((canon_zero(t), n))
}

#[inline]
fn ray_box_local(o: [f64; 3], d: [f64; 3], half_extents: [f64; 3]) -> Option<(f64, [f64; 3])> {
    let mut t_enter = f64::NEG_INFINITY;
    let mut t_exit = f64::INFINITY;
    let mut enter_axis = 0_usize;
    let mut enter_side = -1.0_f64;
    let mut exit_axis = 0_usize;
    let mut exit_side = 1.0_f64;

    for i in 0..3 {
        if d[i] == 0.0 {
            if o[i].abs() > half_extents[i] {
                return None;
            }
        } else {
            let t_neg = (-half_extents[i] - o[i]) / d[i];
            let t_pos = (half_extents[i] - o[i]) / d[i];
            let (t_lo, s_lo, t_hi, s_hi) = if t_neg <= t_pos {
                (t_neg, -1.0, t_pos, 1.0)
            } else {
                (t_pos, 1.0, t_neg, -1.0)
            };
            if t_lo > t_enter {
                t_enter = t_lo;
                enter_axis = i;
                enter_side = s_lo;
            }
            if t_hi < t_exit {
                t_exit = t_hi;
                exit_axis = i;
                exit_side = s_hi;
            }
            if t_enter > t_exit {
                return None;
            }
        }
    }
    if t_exit < 0.0 {
        return None;
    }
    let mut n = [0.0; 3];
    let t = if t_enter >= 0.0 {
        n[enter_axis] = enter_side;
        t_enter
    } else {
        n[exit_axis] = exit_side;
        t_exit
    };
    if !t.is_finite() {
        return None;
    }
    Some((canon_zero(t), n))
}

#[inline]
fn ray_primitive_unit_unchecked(
    shape: &ColliderShape,
    pose: &ColliderPose,
    origin: [f64; 3],
    unit_dir: [f64; 3],
) -> Option<RayGeomHit> {
    let lo = pose.inverse_transform_point(origin);
    let ld = pose.inverse_transform_vector(unit_dir);
    let (distance, local_n) = match *shape {
        ColliderShape::Plane => ray_plane_local(lo, ld)?,
        ColliderShape::Sphere { radius } => ray_sphere_local(lo, ld, radius)?,
        ColliderShape::Capsule {
            radius,
            half_length,
        } => ray_capsule_local(lo, ld, radius, half_length)?,
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => ray_cylinder_local(lo, ld, radius, half_length)?,
        ColliderShape::Ellipsoid { radii } => ray_ellipsoid_local(lo, ld, radii)?,
        ColliderShape::Box { half_extents } => ray_box_local(lo, ld, half_extents)?,
    };
    let normal = robust_unit_normal(pose.transform_vector(local_n), [0.0, 0.0, 1.0]);
    Some(RayGeomHit { distance, normal })
}

/// Closed-form ray intersection against a posed analytic [`ColliderShape`].
///
/// `dir` is normalized internally so [`RayGeomHit::distance`] is always true
/// Euclidean distance \[m\] along the unit ray direction (`point = origin + distance * u`).
/// For rays starting strictly inside a closed primitive (`Sphere`, `Capsule`,
/// `Cylinder`, `Ellipsoid`, `Box`), returns the exit hit with its outward unit normal
/// (matching MuJoCo `mju_rayGeom`). `Plane` is one-sided (`+z` outward front face).
pub fn ray_geom(
    shape: &ColliderShape,
    pose: &ColliderPose,
    origin: [f64; 3],
    dir: [f64; 3],
) -> Result<Option<RayGeomHit>, RayBatchError> {
    shape.validate().map_err(RayBatchError::InvalidShape)?;
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    if !is_finite3(origin) {
        return Err(RayBatchError::InvalidOrigin);
    }
    let unit_dir = robust_unit3(dir).ok_or(RayBatchError::DegenerateDirection)?;
    Ok(ray_primitive_unit_unchecked(shape, pose, origin, unit_dir))
}

// ---------------------------------------------------------------------------
// Heightfield raycast (delegates directly to HeightFieldChart::raycast)
// ---------------------------------------------------------------------------

#[inline]
fn ray_hfield_unit_unchecked(
    hfield: &HeightFieldChart,
    pose: &ColliderPose,
    origin: [f64; 3],
    unit_dir: [f64; 3],
    cutoff: f64,
) -> Result<Option<RayHfieldHit>, RayBatchError> {
    let lo = pose.inverse_transform_point(origin);
    let ld = pose.inverse_transform_vector(unit_dir);
    let t_max = if cutoff.is_finite() { cutoff } else { f64::MAX };
    let hit: Option<HeightFieldRayHit> = hfield
        .raycast(
            Point3::new(lo[0], lo[1], lo[2]),
            Vec3::new(ld[0], ld[1], ld[2]),
            t_max,
        )
        .map_err(RayBatchError::HeightField)?;
    Ok(hit.and_then(|h| {
        if h.t > cutoff || !h.t.is_finite() {
            return None;
        }
        let world_n = robust_unit_normal(
            pose.transform_vector([h.normal.x, h.normal.y, h.normal.z]),
            [0.0, 0.0, 1.0],
        );
        Some(RayHfieldHit {
            distance: canon_zero(h.t),
            normal: world_n,
            triangle: h.triangle,
            surface: h.surface,
        })
    }))
}

/// Ray intersection against a posed [`HeightFieldChart`], delegating directly
/// to its closed pyramid-accelerated exact [`HeightFieldChart::raycast`].
pub fn ray_hfield(
    hfield: &HeightFieldChart,
    pose: &ColliderPose,
    origin: [f64; 3],
    dir: [f64; 3],
    cutoff: f64,
) -> Result<Option<RayHfieldHit>, RayBatchError> {
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    if !is_finite3(origin) {
        return Err(RayBatchError::InvalidOrigin);
    }
    let unit_dir = robust_unit3(dir).ok_or(RayBatchError::DegenerateDirection)?;
    validate_cutoff(cutoff)?;
    ray_hfield_unit_unchecked(hfield, pose, origin, unit_dir, cutoff)
}

// ---------------------------------------------------------------------------
// Triangle-BVH raycast (exact double-sided Möller-Trumbore, zero allocs)
// ---------------------------------------------------------------------------

/// Conservative NaN-safe ray-AABB slab entry parameter in `[0, t_max]`.
#[inline]
fn ray_aabb_interval_padded(
    o: [f64; 3],
    d: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
    t_max: f64,
) -> Option<(f64, f64)> {
    let mut t_lo = 0.0_f64;
    let mut t_hi = t_max;
    for axis in 0..3 {
        let pad = 1.0e-12 * (1.0 + bmin[axis].abs().max(bmax[axis].abs()));
        let lo = bmin[axis] - pad;
        let hi = bmax[axis] + pad;
        if d[axis] == 0.0 {
            if o[axis] < lo || o[axis] > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d[axis];
            let mut t0 = (lo - o[axis]) * inv;
            let mut t1 = (hi - o[axis]) * inv;
            if t0.is_nan() || t1.is_nan() {
                continue;
            }
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            t_lo = t_lo.max(t0.next_down().next_down());
            t_hi = t_hi.min(t1.next_up().next_up());
            if t_lo > t_hi {
                return None;
            }
        }
    }
    Some((t_lo.max(0.0), t_hi))
}

/// Exact double-sided Möller–Trumbore ray-triangle intersection returning
/// `(t, u, v)` for `t in [0, t_max]`.
#[inline]
fn moller_trumbore(
    o: [f64; 3],
    d: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    t_max: f64,
) -> Option<(f64, f64, f64)> {
    let e1 = sub3(v1, v0);
    let e2 = sub3(v2, v0);
    let pvec = cross3(d, e2);
    let det = dot3(e1, pvec);
    let area_scale = robust_norm3(e1) * robust_norm3(e2) * robust_norm3(d);
    if !det.is_finite() || det.abs() <= RAY_MIN_VAL * area_scale.max(1.0) {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(o, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(-MESH_BARY_EPS..=1.0 + MESH_BARY_EPS).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(d, qvec) * inv_det;
    if v < -MESH_BARY_EPS || u + v > 1.0 + MESH_BARY_EPS {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if !t.is_finite() || t < 0.0 || t > t_max {
        return None;
    }
    Some((canon_zero(t), u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
}

#[inline]
fn push_bvh_children(
    nodes: &[crate::sdf::octree_sdf::TriangleBvhNode],
    node: &crate::sdf::octree_sdf::TriangleBvhNode,
    lo: [f64; 3],
    ld: [f64; 3],
    best_t: f64,
    stack: &mut [(usize, f64); MESH_BVH_STACK_CAP],
    sp: &mut usize,
) {
    let left_hit = (node.left < nodes.len())
        .then(|| {
            let c = &nodes[node.left];
            ray_aabb_interval_padded(lo, ld, c.aabb_min, c.aabb_max, best_t)
                .map(|(te, _)| (node.left, te))
        })
        .flatten();
    let right_hit = (node.right < nodes.len())
        .then(|| {
            let c = &nodes[node.right];
            ray_aabb_interval_padded(lo, ld, c.aabb_min, c.aabb_max, best_t)
                .map(|(te, _)| (node.right, te))
        })
        .flatten();
    match (left_hit, right_hit) {
        (Some(l), Some(r)) if *sp + 2 <= MESH_BVH_STACK_CAP => {
            if l.1 <= r.1 {
                stack[*sp] = r;
                stack[*sp + 1] = l;
            } else {
                stack[*sp] = l;
                stack[*sp + 1] = r;
            }
            *sp += 2;
        }
        (Some(c), None) | (None, Some(c)) if *sp < MESH_BVH_STACK_CAP => {
            stack[*sp] = c;
            *sp += 1;
        }
        _ => {}
    }
}

fn ray_mesh_unit_unchecked(
    bvh: &TriangleBvh,
    pose: &ColliderPose,
    origin: [f64; 3],
    unit_dir: [f64; 3],
    cutoff: f64,
) -> Option<RayMeshHit> {
    let nodes = bvh.nodes();
    if nodes.is_empty() {
        return None;
    }
    let lo = pose.inverse_transform_point(origin);
    let ld = pose.inverse_transform_vector(unit_dir);
    let root = &nodes[0];
    let (root_enter, _) = ray_aabb_interval_padded(lo, ld, root.aabb_min, root.aabb_max, cutoff)?;

    let verts = bvh.vertices();
    let tris = bvh.triangles();
    let ordered = bvh.ordered_triangles();

    let mut stack = [(0_usize, 0.0_f64); MESH_BVH_STACK_CAP];
    let mut sp = 1_usize;
    stack[0] = (0, root_enter);

    let mut best_t = cutoff;
    let mut best: Option<(f64, usize, [f64; 2])> = None;

    while sp > 0 {
        sp -= 1;
        let (node_idx, t_enter) = stack[sp];
        // Strict `>` preserves equal-t tie-breaks on smaller `tri_id`.
        if t_enter > best_t {
            continue;
        }
        let node = &nodes[node_idx];
        if node.is_leaf() {
            let end = node.start + node.count;
            for &tri_id in &ordered[node.start..end] {
                let [i0, i1, i2] = tris[tri_id];
                if let Some((t, u, v)) =
                    moller_trumbore(lo, ld, verts[i0], verts[i1], verts[i2], best_t)
                {
                    let is_better = match best {
                        None => true,
                        Some((pt, pid, _)) => {
                            t < pt || (t.to_bits() == pt.to_bits() && tri_id < pid)
                        }
                    };
                    if is_better {
                        best_t = t;
                        best = Some((t, tri_id, [u, v]));
                    }
                }
            }
            continue;
        }
        push_bvh_children(nodes, node, lo, ld, best_t, &mut stack, &mut sp);
    }

    let (distance, triangle_index, barycentric) = best?;
    let local_n = bvh.face_normal(triangle_index);
    let normal = robust_unit_normal(pose.transform_vector(local_n), [0.0, 0.0, 1.0]);
    Some(RayMeshHit {
        distance,
        normal,
        triangle_index,
        barycentric,
    })
}

/// Exact double-sided Möller–Trumbore ray intersection over a posed [`TriangleBvh`]
/// with deterministic tie-breaking on smallest `(distance, triangle_index)` and
/// zero heap allocations.
pub fn ray_mesh(
    bvh: &TriangleBvh,
    pose: &ColliderPose,
    origin: [f64; 3],
    dir: [f64; 3],
    cutoff: f64,
) -> Result<Option<RayMeshHit>, RayBatchError> {
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    if !is_finite3(origin) {
        return Err(RayBatchError::InvalidOrigin);
    }
    let unit_dir = robust_unit3(dir).ok_or(RayBatchError::DegenerateDirection)?;
    validate_cutoff(cutoff)?;
    Ok(ray_mesh_unit_unchecked(bvh, pose, origin, unit_dir, cutoff))
}

// ---------------------------------------------------------------------------
// Conservative SDF sphere trace (zero allocs, sign-flip bisection)
// ---------------------------------------------------------------------------

fn sdf_normal_world(
    sdf: &SdfGeometry<'_>,
    pose: &ColliderPose,
    local_p: [f64; 3],
    fallback_local: [f64; 3],
) -> [f64; 3] {
    let g_local = sdf.gradient_local_exact_box(local_p);
    let n_local = robust_unit_normal(g_local, fallback_local);
    robust_unit_normal(pose.transform_vector(n_local), [0.0, 0.0, 1.0])
}

fn bisect_sdf_zero(
    sdf: &SdfGeometry<'_>,
    lo: [f64; 3],
    ld: [f64; 3],
    mut t_a: f64,
    sd_a: f64,
    mut t_b: f64,
    iters: u32,
) -> f64 {
    let a_pos = sd_a > 0.0;
    for _ in 0..iters {
        let mid = 0.5 * (t_a + t_b);
        if mid == t_a || mid == t_b {
            break;
        }
        let sd_m = sdf.distance_local_exact_box(add_scaled3(lo, ld, mid));
        if !sd_m.is_finite() {
            break;
        }
        if sd_m == 0.0 {
            return mid;
        }
        if (sd_m > 0.0) == a_pos {
            t_a = mid;
        } else {
            t_b = mid;
        }
    }
    0.5 * (t_a + t_b)
}

fn ray_sdf_unit_unchecked(
    sdf: &SdfGeometry<'_>,
    pose: &ColliderPose,
    origin: [f64; 3],
    unit_dir: [f64; 3],
    cutoff: f64,
    config: &SdfRayConfig,
) -> Option<RayGeomHit> {
    let lo = pose.inverse_transform_point(origin);
    let ld = pose.inverse_transform_vector(unit_dir);
    let neg_ld = [-ld[0], -ld[1], -ld[2]];

    let bounds = match sdf {
        SdfGeometry::Primitive(shape) => crate::sdf::primitive_local_aabb(shape),
        SdfGeometry::Parametric(shape) => Some(shape.local_aabb()),
        SdfGeometry::Octree(oct) => Some(oct.root_aabb()),
    };

    let (mut t, t_end) = if let Some((bmin, bmax)) = bounds {
        let pad = 1.0e-7;
        let pmin = [bmin[0] - pad, bmin[1] - pad, bmin[2] - pad];
        let pmax = [bmax[0] + pad, bmax[1] + pad, bmax[2] + pad];
        let (te, tx) = ray_aabb_interval_padded(lo, ld, pmin, pmax, cutoff)?;
        (te, tx.min(cutoff))
    } else {
        (0.0, cutoff.min(config.unbounded_max_t))
    };

    let exact_ext = sdf.is_exact_exterior_distance();
    let min_step = config.hit_tol * 0.25;
    let mut prev: Option<(f64, f64)> = None;
    let mut hit_t: Option<f64> = None;

    for _ in 0..config.max_steps {
        let p = add_scaled3(lo, ld, t);
        let sd = sdf.distance_local_exact_box(p);
        if !sd.is_finite() {
            return None;
        }
        if let Some((pt, psd)) = prev
            && ((psd > 0.0 && sd < 0.0) || (psd < 0.0 && sd > 0.0))
        {
            hit_t = Some(bisect_sdf_zero(
                sdf,
                lo,
                ld,
                pt,
                psd,
                t,
                config.bisect_iters,
            ));
            break;
        }
        if sd.abs() <= config.hit_tol {
            hit_t = Some(t);
            break;
        }
        if t >= t_end {
            break;
        }
        prev = Some((t, sd));
        let safety = if exact_ext && sd > 0.0 {
            1.0
        } else {
            config.step_safety
        };
        let dt = (sd.abs() * safety).max(min_step);
        let next_t = t + dt;
        if next_t <= t {
            break;
        }
        t = next_t.min(t_end);
    }

    let final_t = hit_t?;
    if !final_t.is_finite() || final_t < 0.0 || final_t > cutoff {
        return None;
    }
    let local_p = add_scaled3(lo, ld, final_t);
    let normal = sdf_normal_world(sdf, pose, local_p, neg_ld);
    Some(RayGeomHit {
        distance: canon_zero(final_t),
        normal,
    })
}

/// Conservative zero-allocation sphere-tracing ray intersection against a
/// [`PosedSdf`] (analytic smooth primitive SDF or `C^0` `OctreeSdf`).
pub fn ray_sdf(
    sdf: &PosedSdf<'_>,
    origin: [f64; 3],
    dir: [f64; 3],
    cutoff: f64,
    config: &SdfRayConfig,
) -> Result<Option<RayGeomHit>, RayBatchError> {
    config.validate()?;
    if !is_finite3(origin) {
        return Err(RayBatchError::InvalidOrigin);
    }
    let unit_dir = robust_unit3(dir).ok_or(RayBatchError::DegenerateDirection)?;
    validate_cutoff(cutoff)?;
    Ok(ray_sdf_unit_unchecked(
        sdf.geometry(),
        sdf.pose(),
        origin,
        unit_dir,
        cutoff,
        config,
    ))
}

#[inline]
fn validate_cutoff(cutoff: f64) -> Result<(), RayBatchError> {
    if cutoff.is_nan() || cutoff < 0.0 {
        return Err(RayBatchError::InvalidCutoff {
            cutoff_bits: cutoff.to_bits(),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared-origin spherical bounding-angle culling + batched multi_ray
// ---------------------------------------------------------------------------

/// Options controlling filtering, culling cutoff, optical policy, and output
/// packing for [`multi_ray_prepare`] and [`multi_ray`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiRayOptions {
    /// Optional 32-bit group inclusion mask (`Some(mask)` keeps geom iff
    /// `(mask & (1 << geom_group)) != 0`). `None` includes all groups.
    pub geom_group_mask: Option<u32>,
    /// Whether to include static (world-welded) geoms (`flg_static`).
    pub include_static: bool,
    /// Optional owning `body_id` to exclude (`bodyexclude`, e.g. robot torso).
    pub exclude_body: Option<u32>,
    /// Maximum ray distance \[m\] (`>= 0.0`; `f64::INFINITY` for unbounded).
    pub cutoff: f64,
    /// Selectable packed output field bitmask.
    pub field_mask: RayDataFieldMask,
    /// Ground-truth `Geometric` or `SensorPhysical` optical hazard policy.
    pub optical_policy: RayOpticalPolicy,
    /// Optional `(cam_origin, cam_z_axis)` for computing `DEPTH = -dot(point - cam_origin, cam_z)`.
    /// When `None`, `DEPTH` equals `DIST` (matching MuJoCo site rangefinders).
    pub camera_depth_axis: Option<([f64; 3], [f64; 3])>,
    /// Sphere-tracing parameters applied to `RayGeomShape::Sdf` entries.
    pub sdf_config: SdfRayConfig,
}

impl MultiRayOptions {
    /// Default options: all groups, static included, infinite cutoff, `DIST`
    /// field, `Geometric` policy.
    pub const DEFAULT: Self = Self {
        geom_group_mask: None,
        include_static: true,
        exclude_body: None,
        cutoff: f64::INFINITY,
        field_mask: RayDataFieldMask::DIST,
        optical_policy: RayOpticalPolicy::Geometric,
        camera_depth_axis: None,
        sdf_config: SdfRayConfig::DEFAULT,
    };

    /// Validate all option fields and return normalized optional camera depth axis.
    fn validate_and_cam_axis(&self) -> Result<Option<([f64; 3], [f64; 3])>, RayBatchError> {
        validate_cutoff(self.cutoff)?;
        let _ = RayDataFieldMask::from_bits(self.field_mask.bits())?;
        self.optical_policy.validate()?;
        self.sdf_config.validate()?;
        if let Some((cam_pos, cam_z)) = self.camera_depth_axis {
            if !is_finite3(cam_pos) {
                return Err(RayBatchError::InvalidCameraDepthAxis);
            }
            let unit_z = robust_unit3(cam_z).ok_or(RayBatchError::InvalidCameraDepthAxis)?;
            Ok(Some((cam_pos, unit_z)))
        } else {
            Ok(None)
        }
    }
}

impl Default for MultiRayOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// One active non-eliminated geom prepared for shared-origin angular culling.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PreparedRayGeom {
    geom_id: usize,
    el_min: f64,
    el_max: f64,
    az_center: f64,
    az_half_width: f64,
    min_dist_lower: f64,
    is_pass_through: bool,
}

/// Cached world bounding sphere for fast conservative bounce-ray rejection.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BounceCandidate {
    geom_id: usize,
    bounded: bool,
    world_center: [f64; 3],
    radius: f64,
    is_pass_through: bool,
}

/// Diagnostic allocation fingerprint for verifying zero warm heap reallocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceAllocFingerprint {
    /// `(ptr, capacity)` of per-geom `[az_min, el_min, az_max, el_max]` buffer.
    pub geom_bounds: (usize, usize),
    /// `(ptr, capacity)` of per-geom elimination flag buffer.
    pub geom_eliminated: (usize, usize),
    /// `(ptr, capacity)` of sorted active geom scratch list.
    pub active_geoms: (usize, usize),
    /// `(ptr, capacity)` of mirror-bounce candidate scratch list.
    pub bounce_candidates: (usize, usize),
}

/// Caller-owned reusable scratch workspace for [`multi_ray_prepare`] and
/// [`multi_ray`]. Pre-size with [`Self::with_capacity`] for strictly zero warm
/// heap allocations.
#[derive(Clone, Debug, Default)]
pub struct MultiRayWorkspace {
    origin: [f64; 3],
    geom_count: usize,
    geom_bounds: Vec<[f64; 4]>,
    geom_eliminated: Vec<bool>,
    active_geoms: Vec<PreparedRayGeom>,
    bounce_candidates: Vec<BounceCandidate>,
}

impl MultiRayWorkspace {
    /// Construct an empty workspace pre-allocated for `max_geoms` geoms.
    #[must_use]
    pub fn with_capacity(max_geoms: usize) -> Self {
        Self {
            origin: [0.0; 3],
            geom_count: 0,
            geom_bounds: Vec::with_capacity(max_geoms),
            geom_eliminated: Vec::with_capacity(max_geoms),
            active_geoms: Vec::with_capacity(max_geoms),
            bounce_candidates: Vec::with_capacity(max_geoms),
        }
    }

    /// Ensure internal scratch buffers can hold at least `max_geoms` without reallocating.
    pub fn reserve(&mut self, max_geoms: usize) {
        if self.geom_bounds.capacity() < max_geoms {
            self.geom_bounds.reserve(max_geoms - self.geom_bounds.len());
        }
        if self.geom_eliminated.capacity() < max_geoms {
            self.geom_eliminated
                .reserve(max_geoms - self.geom_eliminated.len());
        }
        if self.active_geoms.capacity() < max_geoms {
            self.active_geoms
                .reserve(max_geoms - self.active_geoms.len());
        }
        if self.bounce_candidates.capacity() < max_geoms {
            self.bounce_candidates
                .reserve(max_geoms - self.bounce_candidates.len());
        }
    }

    /// Shared scan origin used during the last [`multi_ray_prepare`].
    #[inline]
    #[must_use]
    pub const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Per-geom spherical bounding rectangles `[az_min, el_min, az_max, el_max]`
    /// computed by [`multi_ray_prepare`] (valid where `!geom_eliminated()[g]`).
    #[inline]
    #[must_use]
    pub fn geom_bounds(&self) -> &[[f64; 4]] {
        &self.geom_bounds
    }

    /// Per-geom elimination flags (`true` = filtered out by visibility, group,
    /// static flag, body exclusion, or cutoff sphere distance).
    #[inline]
    #[must_use]
    pub fn geom_eliminated(&self) -> &[bool] {
        &self.geom_eliminated
    }

    /// Number of non-eliminated primary candidate geoms kept for angular culling.
    #[inline]
    #[must_use]
    pub fn active_geom_count(&self) -> usize {
        self.active_geoms.len()
    }

    /// Allocation pointer/capacity snapshot for zero-allocation regression checks.
    #[inline]
    #[must_use]
    pub fn allocation_fingerprint(&self) -> WorkspaceAllocFingerprint {
        WorkspaceAllocFingerprint {
            geom_bounds: (
                self.geom_bounds.as_ptr() as usize,
                self.geom_bounds.capacity(),
            ),
            geom_eliminated: (
                self.geom_eliminated.as_ptr() as usize,
                self.geom_eliminated.capacity(),
            ),
            active_geoms: (
                self.active_geoms.as_ptr() as usize,
                self.active_geoms.capacity(),
            ),
            bounce_candidates: (
                self.bounce_candidates.as_ptr() as usize,
                self.bounce_candidates.capacity(),
            ),
        }
    }
}

/// Diagnostic allocation fingerprint for [`MultiRayOutput`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputAllocFingerprint {
    /// `(ptr, capacity)` of the packed `f64` field buffer.
    pub packed: (usize, usize),
    /// `(ptr, capacity)` of the exact integer `geom_ids` buffer.
    pub geom_ids: (usize, usize),
    /// `(ptr, capacity)` of the `optical_classes` buffer.
    pub optical_classes: (usize, usize),
    /// `(ptr, capacity)` of the per-ray `flags` buffer.
    pub flags: (usize, usize),
}

/// Reusable batched raycast output buffer with selectable packed `f64` fields
/// plus lossless `geom_ids`, `optical_classes`, and [`RayOpticalFlag`] sidecars.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MultiRayOutput {
    field_mask: RayDataFieldMask,
    ray_count: usize,
    packed: Vec<f64>,
    geom_ids: Vec<i32>,
    optical_classes: Vec<Option<OpticalSurfaceClass>>,
    flags: Vec<RayOpticalFlag>,
}

impl MultiRayOutput {
    /// Pre-allocate an output buffer for `max_rays` rays using `field_mask`.
    #[must_use]
    pub fn with_capacity(max_rays: usize, field_mask: RayDataFieldMask) -> Self {
        Self {
            field_mask,
            ray_count: 0,
            packed: Vec::with_capacity(max_rays.saturating_mul(field_mask.stride())),
            geom_ids: Vec::with_capacity(max_rays),
            optical_classes: Vec::with_capacity(max_rays),
            flags: Vec::with_capacity(max_rays),
        }
    }

    fn reset(&mut self, ray_count: usize, field_mask: RayDataFieldMask) {
        self.field_mask = field_mask;
        self.ray_count = ray_count;
        self.packed.clear();
        self.geom_ids.clear();
        self.optical_classes.clear();
        self.flags.clear();
        let needed = ray_count.saturating_mul(field_mask.stride());
        if self.packed.capacity() < needed {
            self.packed.reserve(needed);
        }
        if self.geom_ids.capacity() < ray_count {
            self.geom_ids.reserve(ray_count);
        }
        if self.optical_classes.capacity() < ray_count {
            self.optical_classes.reserve(ray_count);
        }
        if self.flags.capacity() < ray_count {
            self.flags.reserve(ray_count);
        }
    }

    /// Active packed field bitmask.
    #[inline]
    #[must_use]
    pub const fn field_mask(&self) -> RayDataFieldMask {
        self.field_mask
    }

    /// Number of rays stored in this output.
    #[inline]
    #[must_use]
    pub const fn ray_count(&self) -> usize {
        self.ray_count
    }

    /// Number of `f64` scalars per ray in [`Self::packed`].
    #[inline]
    #[must_use]
    pub const fn ray_stride(&self) -> usize {
        self.field_mask.stride()
    }

    /// Contiguous packed output buffer of length `ray_count() * ray_stride()`.
    #[inline]
    #[must_use]
    pub fn packed(&self) -> &[f64] {
        &self.packed
    }

    /// Per-ray hit geom index (`-1` on miss or `NoHit` dropout).
    #[inline]
    #[must_use]
    pub fn geom_ids(&self) -> &[i32] {
        &self.geom_ids
    }

    /// Mutable per-ray hit geom indices (for caller-side ID remapping when filtering
    /// disabled geoms without shifting registered scene IDs).
    #[inline]
    pub fn geom_ids_mut(&mut self) -> &mut [i32] {
        &mut self.geom_ids
    }

    /// Per-ray hit optical surface class (`None` on miss or `NoHit` dropout).
    #[inline]
    #[must_use]
    pub fn optical_classes(&self) -> &[Option<OpticalSurfaceClass>] {
        &self.optical_classes
    }

    /// Per-ray optical interaction diagnostic flag.
    #[inline]
    #[must_use]
    pub fn flags(&self) -> &[RayOpticalFlag] {
        &self.flags
    }

    /// Packed slice for `ray_index`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn ray_slice(&self, ray_index: usize) -> Option<&[f64]> {
        if ray_index >= self.ray_count {
            return None;
        }
        let stride = self.ray_stride();
        let start = ray_index * stride;
        self.packed.get(start..start + stride)
    }

    /// Read packed `DIST` for `ray_index` when [`RayDataFieldMask::DIST`] is enabled.
    #[inline]
    #[must_use]
    pub fn distance(&self, ray_index: usize) -> Option<f64> {
        let off = self.field_mask.field_offset(RayDataFieldMask::DIST)?;
        self.ray_slice(ray_index).map(|s| s[off])
    }

    /// Read packed `DEPTH` for `ray_index` when [`RayDataFieldMask::DEPTH`] is enabled.
    #[inline]
    #[must_use]
    pub fn depth(&self, ray_index: usize) -> Option<f64> {
        let off = self.field_mask.field_offset(RayDataFieldMask::DEPTH)?;
        self.ray_slice(ray_index).map(|s| s[off])
    }

    /// Read packed `DIR` for `ray_index` when [`RayDataFieldMask::DIR`] is enabled.
    #[inline]
    #[must_use]
    pub fn direction(&self, ray_index: usize) -> Option<[f64; 3]> {
        let off = self.field_mask.field_offset(RayDataFieldMask::DIR)?;
        self.ray_slice(ray_index)
            .map(|s| [s[off], s[off + 1], s[off + 2]])
    }

    /// Read packed `ORIGIN` for `ray_index` when [`RayDataFieldMask::ORIGIN`] is enabled.
    #[inline]
    #[must_use]
    pub fn origin(&self, ray_index: usize) -> Option<[f64; 3]> {
        let off = self.field_mask.field_offset(RayDataFieldMask::ORIGIN)?;
        self.ray_slice(ray_index)
            .map(|s| [s[off], s[off + 1], s[off + 2]])
    }

    /// Read packed `POINT` for `ray_index` when [`RayDataFieldMask::POINT`] is enabled.
    #[inline]
    #[must_use]
    pub fn point(&self, ray_index: usize) -> Option<[f64; 3]> {
        let off = self.field_mask.field_offset(RayDataFieldMask::POINT)?;
        self.ray_slice(ray_index)
            .map(|s| [s[off], s[off + 1], s[off + 2]])
    }

    /// Read packed `NORMAL` for `ray_index` when [`RayDataFieldMask::NORMAL`] is enabled.
    #[inline]
    #[must_use]
    pub fn normal(&self, ray_index: usize) -> Option<[f64; 3]> {
        let off = self.field_mask.field_offset(RayDataFieldMask::NORMAL)?;
        self.ray_slice(ray_index)
            .map(|s| [s[off], s[off + 1], s[off + 2]])
    }

    /// Compare two outputs for exact IEEE-754 bit-for-bit equality across all fields.
    #[must_use]
    pub fn bitwise_eq(&self, other: &Self) -> bool {
        self.field_mask == other.field_mask
            && self.ray_count == other.ray_count
            && self.geom_ids == other.geom_ids
            && self.optical_classes == other.optical_classes
            && self.flags == other.flags
            && self.packed.len() == other.packed.len()
            && self
                .packed
                .iter()
                .zip(other.packed.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Allocation pointer/capacity snapshot for zero-allocation regression checks.
    #[inline]
    #[must_use]
    pub fn allocation_fingerprint(&self) -> OutputAllocFingerprint {
        OutputAllocFingerprint {
            packed: (self.packed.as_ptr() as usize, self.packed.capacity()),
            geom_ids: (self.geom_ids.as_ptr() as usize, self.geom_ids.capacity()),
            optical_classes: (
                self.optical_classes.as_ptr() as usize,
                self.optical_classes.capacity(),
            ),
            flags: (self.flags.as_ptr() as usize, self.flags.capacity()),
        }
    }
}

#[inline]
fn is_geom_filtered_out(geom: &RayGeom<'_>, options: &MultiRayOptions) -> bool {
    if !geom.visible {
        return true;
    }
    if !options.include_static && geom.is_static {
        return true;
    }
    if options.exclude_body == Some(geom.body_id) {
        return true;
    }
    if let Some(mask) = options.geom_group_mask
        && (mask & (1_u32 << geom.geom_group)) == 0
    {
        return true;
    }
    false
}

#[inline]
fn is_geom_pass_through(geom: &RayGeom<'_>, policy: &RayOpticalPolicy) -> bool {
    let RayOpticalPolicy::SensorPhysical(cfg) = policy else {
        return false;
    };
    match geom.optical_class {
        OpticalSurfaceClass::GlassTransparent => {
            geom.optical_properties.transmittance >= cfg.pass_through_transmittance
        }
        OpticalSurfaceClass::SteamScattering => {
            geom.optical_properties.scattering_coeff < cfg.max_steam_scattering
                && geom.optical_properties.transmittance >= cfg.pass_through_transmittance
        }
        OpticalSurfaceClass::Diffuse
        | OpticalSurfaceClass::Metallic
        | OpticalSurfaceClass::Glossy
        | OpticalSurfaceClass::BlackMatte
        | OpticalSurfaceClass::MirrorSpecular => false,
    }
}

#[inline]
fn padded_radius(radius: f64, dist: f64) -> f64 {
    radius + BOUND_RADIUS_PAD_REL * (radius + dist) + BOUND_RADIUS_PAD_ABS
}

struct SphereAngleBounds {
    el_min: f64,
    el_max: f64,
    az_center: f64,
    az_half_width: f64,
    min_dist_lower: f64,
    rect: [f64; 4],
}

impl SphereAngleBounds {
    const FULL: Self = Self {
        el_min: 0.0,
        el_max: PI,
        az_center: 0.0,
        az_half_width: PI + BOUND_ANGLE_PAD_RAD,
        min_dist_lower: 0.0,
        rect: [-PI, 0.0, PI, PI],
    };

    #[inline]
    const fn full_azimuth(el_min: f64, el_max: f64, min_dist_lower: f64) -> Self {
        Self {
            el_min,
            el_max,
            az_center: 0.0,
            az_half_width: PI + BOUND_ANGLE_PAD_RAD,
            min_dist_lower,
            rect: [-PI, el_min, PI, el_max],
        }
    }
}

/// Compute exact conservative spherical bounding angles for a ball
/// `(world_center, radius)` seen from `origin`, returning `None` if strictly beyond `cutoff`.
fn compute_sphere_bounding_angles(
    origin: [f64; 3],
    world_center: [f64; 3],
    radius: f64,
    cutoff: f64,
) -> Option<SphereAngleBounds> {
    let d = sub3(world_center, origin);
    let dist = robust_norm3(d);
    if !dist.is_finite() {
        return Some(SphereAngleBounds::FULL);
    }
    let r_eff = padded_radius(radius, dist);
    if cutoff.is_finite() && dist > cutoff + r_eff {
        return None;
    }
    if dist <= r_eff {
        return Some(SphereAngleBounds::FULL);
    }
    let alpha = fs_math::det::asin((r_eff / dist).min(1.0));
    let rho = robust_norm2(d[0], d[1]);
    let el_c = fs_math::det::atan2(rho, d[2]);
    let el_min = (el_c - alpha - BOUND_ANGLE_PAD_RAD).max(0.0);
    let el_max = (el_c + alpha + BOUND_ANGLE_PAD_RAD).min(PI);
    let min_dist_lower = (dist - r_eff).max(0.0);

    // Pole coverage: Z axis pierces or comes within angular pad of the ball.
    if rho <= r_eff || el_min <= 0.0 || el_max >= PI {
        return Some(SphereAngleBounds::full_azimuth(
            el_min,
            el_max,
            min_dist_lower,
        ));
    }
    let d_az = fs_math::det::asin((r_eff / rho).min(1.0)) + BOUND_ANGLE_PAD_RAD;
    if d_az >= PI {
        return Some(SphereAngleBounds::full_azimuth(
            el_min,
            el_max,
            min_dist_lower,
        ));
    }
    let az_c = fs_math::det::atan2(d[1], d[0]);
    Some(SphereAngleBounds {
        el_min,
        el_max,
        az_center: az_c,
        az_half_width: d_az,
        min_dist_lower,
        rect: [az_c - d_az, el_min, az_c + d_az, el_max],
    })
}

/// Conservative per-ray bounding-sphere reject for bounce and per-origin rays.
#[inline]
fn ray_sphere_cull(
    origin: [f64; 3],
    unit_dir: [f64; 3],
    world_center: [f64; 3],
    radius: f64,
    max_t: f64,
) -> bool {
    let dif = sub3(world_center, origin);
    let proj = dot3(dif, unit_dir);
    let r_eff = padded_radius(radius, proj.abs().max(robust_norm3(dif)));
    if proj + r_eff < 0.0 {
        return true;
    }
    if max_t.is_finite() && proj - r_eff > max_t {
        return true;
    }
    let perp = add_scaled3(dif, unit_dir, -proj);
    dot3(perp, perp) > r_eff * r_eff
}

#[inline]
fn validate_ray_geom(geom_id: usize, geom: &RayGeom<'_>) -> Result<(), RayBatchError> {
    geom.shape.validate()?;
    geom.pose.validate().map_err(RayBatchError::InvalidPose)?;
    if geom.geom_group >= MAX_GEOM_GROUPS {
        return Err(RayBatchError::InvalidGeomGroup {
            geom_index: geom_id,
            group: geom.geom_group,
        });
    }
    geom.optical_properties.validate()
}

/// Prepare shared-origin filtering flags and conservative spherical bounding
/// rectangles `[az_min, el_min, az_max, el_max]` for `geoms` viewed from `origin`
/// (MuJoCo `mju_multiRayPrepare`).
///
/// Performs **zero heap allocations** when `workspace` already has capacity for
/// `geoms.len()`.
pub fn multi_ray_prepare(
    geoms: &[RayGeom<'_>],
    origin: [f64; 3],
    options: &MultiRayOptions,
    workspace: &mut MultiRayWorkspace,
) -> Result<(), RayBatchError> {
    if !is_finite3(origin) {
        return Err(RayBatchError::InvalidOrigin);
    }
    let _ = options.validate_and_cam_axis()?;

    workspace.reserve(geoms.len());
    workspace.origin = origin;
    workspace.geom_count = geoms.len();
    workspace.geom_bounds.clear();
    workspace.geom_eliminated.clear();
    workspace.active_geoms.clear();
    workspace.bounce_candidates.clear();

    let need_bounce_list = matches!(
        options.optical_policy,
        RayOpticalPolicy::SensorPhysical(cfg) if cfg.max_mirror_bounces > 0
    );

    for (geom_id, geom) in geoms.iter().enumerate() {
        validate_ray_geom(geom_id, geom)?;
        if is_geom_filtered_out(geom, options) {
            workspace.geom_eliminated.push(true);
            workspace.geom_bounds.push([0.0; 4]);
            continue;
        }
        let is_pass_through = is_geom_pass_through(geom, &options.optical_policy);
        let bounds_opt = if let Some((local_c, radius)) = geom.shape.local_bounding_sphere() {
            let world_center = geom.pose.transform_point(local_c);
            if need_bounce_list {
                workspace.bounce_candidates.push(BounceCandidate {
                    geom_id,
                    bounded: true,
                    world_center,
                    radius,
                    is_pass_through,
                });
            }
            compute_sphere_bounding_angles(origin, world_center, radius, options.cutoff)
        } else {
            if need_bounce_list {
                workspace.bounce_candidates.push(BounceCandidate {
                    geom_id,
                    bounded: false,
                    world_center: [0.0; 3],
                    radius: 0.0,
                    is_pass_through,
                });
            }
            Some(SphereAngleBounds::FULL)
        };

        if let Some(b) = bounds_opt {
            workspace.geom_eliminated.push(false);
            workspace.geom_bounds.push(b.rect);
            workspace.active_geoms.push(PreparedRayGeom {
                geom_id,
                el_min: b.el_min,
                el_max: b.el_max,
                az_center: b.az_center,
                az_half_width: b.az_half_width,
                min_dist_lower: b.min_dist_lower,
                is_pass_through,
            });
        } else {
            workspace.geom_eliminated.push(true);
            workspace.geom_bounds.push([0.0; 4]);
        }
    }

    // Sort front-to-back by lower distance bound (tie-break by geom_id).
    // `sort_unstable_by` is in-place with O(1) stack space and zero heap allocations.
    workspace.active_geoms.sort_unstable_by(|a, b| {
        a.min_dist_lower
            .total_cmp(&b.min_dist_lower)
            .then_with(|| a.geom_id.cmp(&b.geom_id))
    });
    Ok(())
}

#[inline]
fn intersect_geom_unit(
    geom: &RayGeom<'_>,
    origin: [f64; 3],
    unit_dir: [f64; 3],
    search_limit: f64,
    fixed_cutoff: f64,
    sdf_config: &SdfRayConfig,
) -> Result<Option<RayGeomHit>, RayBatchError> {
    let hit = match geom.shape {
        RayGeomShape::Primitive(ref shape) => {
            ray_primitive_unit_unchecked(shape, &geom.pose, origin, unit_dir)
        }
        RayGeomShape::HeightField(hf) => {
            ray_hfield_unit_unchecked(hf, &geom.pose, origin, unit_dir, search_limit)?.map(|h| {
                RayGeomHit {
                    distance: h.distance,
                    normal: h.normal,
                }
            })
        }
        RayGeomShape::Mesh(bvh) => {
            ray_mesh_unit_unchecked(bvh, &geom.pose, origin, unit_dir, search_limit).map(|h| {
                RayGeomHit {
                    distance: h.distance,
                    normal: h.normal,
                }
            })
        }
        // Pass fixed_cutoff (not dynamic best_t) so sphere-trace steps never
        // depend on geom visitation order.
        RayGeomShape::Sdf(ref sdf) => {
            ray_sdf_unit_unchecked(sdf, &geom.pose, origin, unit_dir, fixed_cutoff, sdf_config)
        }
    };
    Ok(hit.filter(|h| h.distance <= search_limit))
}

#[derive(Clone, Copy)]
struct RawHit {
    distance: f64,
    normal: [f64; 3],
    geom_id: usize,
}

#[inline]
fn is_better_hit(current: Option<RawHit>, dist: f64, geom_id: usize) -> bool {
    match current {
        None => true,
        Some(prev) => {
            dist < prev.distance
                || (dist.to_bits() == prev.distance.to_bits() && geom_id < prev.geom_id)
        }
    }
}

fn trace_primary_culled(
    geoms: &[RayGeom<'_>],
    workspace: &MultiRayWorkspace,
    origin: [f64; 3],
    unit_dir: [f64; 3],
    options: &MultiRayOptions,
) -> Result<(Option<RawHit>, bool), RayBatchError> {
    let az = ray_azimuth(unit_dir);
    let el = ray_elevation(unit_dir);
    let mut best: Option<RawHit> = None;
    let mut best_t = options.cutoff;
    let mut earliest_glass_t = f64::INFINITY;

    for prep in &workspace.active_geoms {
        if best.is_some() && prep.min_dist_lower > best_t {
            break;
        }
        if el < prep.el_min || el > prep.el_max {
            continue;
        }
        if prep.az_half_width < PI
            && wrap_azimuth_diff(az, prep.az_center).abs() > prep.az_half_width
        {
            continue;
        }
        let geom = &geoms[prep.geom_id];
        if let Some(hit) = intersect_geom_unit(
            geom,
            origin,
            unit_dir,
            best_t,
            options.cutoff,
            &options.sdf_config,
        )? {
            if prep.is_pass_through {
                if hit.distance < earliest_glass_t {
                    earliest_glass_t = hit.distance;
                }
            } else if is_better_hit(best, hit.distance, prep.geom_id) {
                best_t = hit.distance;
                best = Some(RawHit {
                    distance: hit.distance,
                    normal: hit.normal,
                    geom_id: prep.geom_id,
                });
            }
        }
    }

    let passed_glass = match best {
        Some(b) => earliest_glass_t < b.distance,
        None => earliest_glass_t <= options.cutoff,
    };
    Ok((best, passed_glass))
}

#[allow(clippy::too_many_arguments)]
fn trace_ray_candidates(
    geoms: &[RayGeom<'_>],
    candidates: &[BounceCandidate],
    origin: [f64; 3],
    unit_dir: [f64; 3],
    cutoff: f64,
    exclude_geom: Option<usize>,
    use_sphere_cull: bool,
    sdf_config: &SdfRayConfig,
) -> Result<(Option<RawHit>, bool), RayBatchError> {
    let mut best: Option<RawHit> = None;
    let mut best_t = cutoff;
    let mut earliest_glass_t = f64::INFINITY;

    for cand in candidates {
        if exclude_geom == Some(cand.geom_id) {
            continue;
        }
        if use_sphere_cull
            && cand.bounded
            && ray_sphere_cull(origin, unit_dir, cand.world_center, cand.radius, best_t)
        {
            continue;
        }
        let geom = &geoms[cand.geom_id];
        if let Some(hit) = intersect_geom_unit(geom, origin, unit_dir, best_t, cutoff, sdf_config)?
        {
            if cand.is_pass_through {
                if hit.distance < earliest_glass_t {
                    earliest_glass_t = hit.distance;
                }
            } else if is_better_hit(best, hit.distance, cand.geom_id) {
                best_t = hit.distance;
                best = Some(RawHit {
                    distance: hit.distance,
                    normal: hit.normal,
                    geom_id: cand.geom_id,
                });
            }
        }
    }

    let passed_glass = match best {
        Some(b) => earliest_glass_t < b.distance,
        None => earliest_glass_t <= cutoff,
    };
    Ok((best, passed_glass))
}

fn trace_ray_unfiltered_brute(
    geoms: &[RayGeom<'_>],
    origin: [f64; 3],
    unit_dir: [f64; 3],
    cutoff: f64,
    exclude_geom: Option<usize>,
    options: &MultiRayOptions,
) -> Result<(Option<RawHit>, bool), RayBatchError> {
    let mut best: Option<RawHit> = None;
    let mut best_t = cutoff;
    let mut earliest_glass_t = f64::INFINITY;

    for (geom_id, geom) in geoms.iter().enumerate() {
        if exclude_geom == Some(geom_id) || is_geom_filtered_out(geom, options) {
            continue;
        }
        let is_pass_through = is_geom_pass_through(geom, &options.optical_policy);
        if let Some(hit) =
            intersect_geom_unit(geom, origin, unit_dir, best_t, cutoff, &options.sdf_config)?
        {
            if is_pass_through {
                if hit.distance < earliest_glass_t {
                    earliest_glass_t = hit.distance;
                }
            } else if is_better_hit(best, hit.distance, geom_id) {
                best_t = hit.distance;
                best = Some(RawHit {
                    distance: hit.distance,
                    normal: hit.normal,
                    geom_id,
                });
            }
        }
    }

    let passed_glass = match best {
        Some(b) => earliest_glass_t < b.distance,
        None => earliest_glass_t <= cutoff,
    };
    Ok((best, passed_glass))
}

#[derive(Clone, Copy)]
struct ResolvedRay {
    hit: Option<(f64, [f64; 3], usize, OpticalSurfaceClass)>,
    flag: RayOpticalFlag,
}

fn classify_terminal_hit(
    geom: &RayGeom<'_>,
    cur_hit: RawHit,
    total_dist: f64,
    is_reflective_mirror: bool,
    bounces_taken: u8,
    any_glass: bool,
    cfg: &SensorOpticalConfig,
) -> ResolvedRay {
    let props = geom.optical_properties;
    let dropout_flag = if geom.optical_class == OpticalSurfaceClass::BlackMatte
        && props.reflectivity < cfg.min_return_reflectivity
    {
        Some(RayOpticalFlag::DropoutBlackMatte)
    } else if geom.optical_class == OpticalSurfaceClass::SteamScattering
        && props.scattering_coeff >= cfg.max_steam_scattering
    {
        Some(RayOpticalFlag::DropoutSteamScattering)
    } else if !is_reflective_mirror && props.reflectivity < cfg.min_return_reflectivity {
        Some(RayOpticalFlag::DropoutLowReflectivity)
    } else {
        None
    };
    if let Some(flag) = dropout_flag {
        return match cfg.dropout_mode {
            OpticalDropoutMode::NoHit => ResolvedRay { hit: None, flag },
            OpticalDropoutMode::FlaggedHit => ResolvedRay {
                hit: Some((
                    canon_zero(total_dist),
                    cur_hit.normal,
                    cur_hit.geom_id,
                    geom.optical_class,
                )),
                flag,
            },
        };
    }
    let flag = if bounces_taken > 0 {
        if is_reflective_mirror {
            RayOpticalFlag::MirrorBounceLimit
        } else {
            RayOpticalFlag::MirrorReflected
        }
    } else if any_glass {
        RayOpticalFlag::GlassTransmitted
    } else {
        RayOpticalFlag::DirectHit
    };
    ResolvedRay {
        hit: Some((
            canon_zero(total_dist),
            cur_hit.normal,
            cur_hit.geom_id,
            geom.optical_class,
        )),
        flag,
    }
}

struct BounceRaySetup {
    origin: [f64; 3],
    dir: [f64; 3],
    exclude_geom: Option<usize>,
    bias_used: f64,
    rem_search: f64,
}

#[inline]
fn prepare_mirror_bounce(
    geom: &RayGeom<'_>,
    cur_origin: [f64; 3],
    cur_dir: [f64; 3],
    cur_hit: RawHit,
    total_dist: f64,
    cutoff: f64,
    cfg: &SensorOpticalConfig,
) -> Option<BounceRaySetup> {
    let hit_pt = add_scaled3(cur_origin, cur_dir, cur_hit.distance);
    let n_face = if dot3(cur_dir, cur_hit.normal) <= 0.0 {
        cur_hit.normal
    } else {
        [-cur_hit.normal[0], -cur_hit.normal[1], -cur_hit.normal[2]]
    };
    let refl_raw = add_scaled3(cur_dir, n_face, -2.0 * dot3(cur_dir, n_face));
    let dir = robust_unit_normal(refl_raw, n_face);
    let rem_total = if cutoff.is_finite() {
        cutoff - total_dist
    } else {
        f64::INFINITY
    };
    let (origin, exclude_geom, bias_used) = if geom.shape.is_convex_primitive() {
        (hit_pt, Some(cur_hit.geom_id), 0.0)
    } else {
        (
            add_scaled3(hit_pt, dir, cfg.bounce_origin_bias_m),
            None,
            cfg.bounce_origin_bias_m,
        )
    };
    if rem_total < bias_used {
        return None;
    }
    let rem_search = if rem_total.is_finite() {
        rem_total - bias_used
    } else {
        f64::INFINITY
    };
    Some(BounceRaySetup {
        origin,
        dir,
        exclude_geom,
        bias_used,
        rem_search,
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn resolve_optical_outcome(
    geoms: &[RayGeom<'_>],
    bounce_candidates: Option<&[BounceCandidate]>,
    primary_origin: [f64; 3],
    primary_dir: [f64; 3],
    first_hit: Option<RawHit>,
    first_passed_glass: bool,
    options: &MultiRayOptions,
    use_sphere_cull: bool,
) -> Result<ResolvedRay, RayBatchError> {
    let RayOpticalPolicy::SensorPhysical(cfg) = options.optical_policy else {
        return Ok(match first_hit {
            Some(h) => ResolvedRay {
                hit: Some((
                    h.distance,
                    h.normal,
                    h.geom_id,
                    geoms[h.geom_id].optical_class,
                )),
                flag: RayOpticalFlag::DirectHit,
            },
            None => ResolvedRay {
                hit: None,
                flag: RayOpticalFlag::Miss,
            },
        });
    };
    let Some(mut cur_hit) = first_hit else {
        return Ok(ResolvedRay {
            hit: None,
            flag: if first_passed_glass {
                RayOpticalFlag::GlassTransmittedMiss
            } else {
                RayOpticalFlag::Miss
            },
        });
    };

    let mut cur_origin = primary_origin;
    let mut cur_dir = primary_dir;
    let mut total_dist = cur_hit.distance;
    let mut bounces_taken = 0_u8;
    let mut any_glass = first_passed_glass;

    loop {
        let geom = &geoms[cur_hit.geom_id];
        let props = geom.optical_properties;
        let is_reflective_mirror = geom.optical_class == OpticalSurfaceClass::MirrorSpecular
            && props.reflectivity >= cfg.min_mirror_reflectivity
            && props.specular_fraction >= cfg.min_mirror_specular_fraction;

        if !is_reflective_mirror || bounces_taken >= cfg.max_mirror_bounces {
            return Ok(classify_terminal_hit(
                geom,
                cur_hit,
                total_dist,
                is_reflective_mirror,
                bounces_taken,
                any_glass,
                &cfg,
            ));
        }

        let Some(setup) = prepare_mirror_bounce(
            geom,
            cur_origin,
            cur_dir,
            cur_hit,
            total_dist,
            options.cutoff,
            &cfg,
        ) else {
            return Ok(ResolvedRay {
                hit: None,
                flag: RayOpticalFlag::MirrorReflectedMiss,
            });
        };
        let (next_hit, next_glass) = if let Some(cands) = bounce_candidates {
            trace_ray_candidates(
                geoms,
                cands,
                setup.origin,
                setup.dir,
                setup.rem_search,
                setup.exclude_geom,
                use_sphere_cull,
                &options.sdf_config,
            )?
        } else {
            trace_ray_unfiltered_brute(
                geoms,
                setup.origin,
                setup.dir,
                setup.rem_search,
                setup.exclude_geom,
                options,
            )?
        };

        any_glass = any_glass || next_glass;
        let Some(nh) = next_hit else {
            return Ok(ResolvedRay {
                hit: None,
                flag: RayOpticalFlag::MirrorReflectedMiss,
            });
        };
        total_dist += setup.bias_used + nh.distance;
        if total_dist > options.cutoff {
            return Ok(ResolvedRay {
                hit: None,
                flag: RayOpticalFlag::MirrorReflectedMiss,
            });
        }
        cur_origin = setup.origin;
        cur_dir = setup.dir;
        cur_hit = nh;
        bounces_taken += 1;
    }
}

fn push_packed_ray(
    out: &mut MultiRayOutput,
    mask: RayDataFieldMask,
    origin: [f64; 3],
    unit_dir: [f64; 3],
    resolved: ResolvedRay,
    cam_axis: Option<([f64; 3], [f64; 3])>,
) {
    let (dist, normal, geom_id_i32, opt_class) = match resolved.hit {
        Some((d, n, gid, cls)) => (d, n, i32::try_from(gid).unwrap_or(i32::MAX), Some(cls)),
        None => (RAY_MISS_DISTANCE, [0.0; 3], -1_i32, None),
    };
    let is_hit = resolved.hit.is_some();

    if mask.contains(RayDataFieldMask::DIST) {
        out.packed.push(dist);
    }
    if mask.contains(RayDataFieldMask::DIR) {
        if is_hit {
            out.packed.extend_from_slice(&unit_dir);
        } else {
            out.packed.extend_from_slice(&[0.0; 3]);
        }
    }
    if mask.contains(RayDataFieldMask::ORIGIN) {
        out.packed.extend_from_slice(&origin);
    }
    let need_point =
        mask.contains(RayDataFieldMask::POINT) || mask.contains(RayDataFieldMask::DEPTH);
    let point = if need_point && is_hit {
        add_scaled3(origin, unit_dir, dist)
    } else {
        [0.0; 3]
    };
    if mask.contains(RayDataFieldMask::POINT) {
        out.packed.extend_from_slice(&point);
    }
    if mask.contains(RayDataFieldMask::NORMAL) {
        out.packed.extend_from_slice(&normal);
    }
    if mask.contains(RayDataFieldMask::DEPTH) {
        if is_hit {
            let depth = if let Some((cam_pos, cam_z)) = cam_axis {
                canon_zero(-dot3(sub3(point, cam_pos), cam_z))
            } else {
                dist
            };
            out.packed.push(depth);
        } else {
            out.packed.push(RAY_MISS_DISTANCE);
        }
    }
    if mask.contains(RayDataFieldMask::GEOM_ID) {
        out.packed.push(f64::from(geom_id_i32));
    }
    if mask.contains(RayDataFieldMask::OPTICAL_CLASS) {
        out.packed
            .push(opt_class.map_or(RAY_MISS_DISTANCE, |c| f64::from(c.code())));
    }

    out.geom_ids.push(geom_id_i32);
    out.optical_classes.push(opt_class);
    out.flags.push(resolved.flag);
}

/// Cast a batch of rays sharing `workspace.origin()` using precomputed bounding
/// angles from [`multi_ray_prepare`].
///
/// Performs **zero heap allocations** once `out` has sufficient capacity.
pub fn multi_ray_prepared(
    geoms: &[RayGeom<'_>],
    directions: &[[f64; 3]],
    options: &MultiRayOptions,
    workspace: &MultiRayWorkspace,
    out: &mut MultiRayOutput,
) -> Result<(), RayBatchError> {
    if workspace.geom_count != geoms.len() {
        return Err(RayBatchError::PreparedGeomCountMismatch {
            prepared: workspace.geom_count,
            actual: geoms.len(),
        });
    }
    let cam_axis = options.validate_and_cam_axis()?;
    let origin = workspace.origin;
    if !is_finite3(origin) {
        return Err(RayBatchError::InvalidOrigin);
    }

    out.reset(directions.len(), options.field_mask);
    let bounce_cands =
        (!workspace.bounce_candidates.is_empty()).then_some(workspace.bounce_candidates.as_slice());

    for (ray_index, &raw_dir) in directions.iter().enumerate() {
        let Some(unit_dir) = robust_unit3(raw_dir) else {
            return Err(RayBatchError::InvalidRay {
                ray_index,
                reason: "direction must be finite with norm >= RAY_MIN_VAL",
            });
        };
        let (first_hit, passed_glass) =
            trace_primary_culled(geoms, workspace, origin, unit_dir, options)?;
        let resolved = resolve_optical_outcome(
            geoms,
            bounce_cands,
            origin,
            unit_dir,
            first_hit,
            passed_glass,
            options,
            true,
        )?;
        push_packed_ray(
            out,
            options.field_mask,
            origin,
            unit_dir,
            resolved,
            cam_axis,
        );
    }
    Ok(())
}

/// Prepare spherical bounding angles for `origin` and cast all `directions` in
/// one call (MuJoCo `mj_multiRay`).
///
/// Performs **zero warm heap allocations** once `workspace` and `out` are sized
/// for `geoms.len()` and `directions.len()`.
pub fn multi_ray(
    geoms: &[RayGeom<'_>],
    origin: [f64; 3],
    directions: &[[f64; 3]],
    options: &MultiRayOptions,
    workspace: &mut MultiRayWorkspace,
    out: &mut MultiRayOutput,
) -> Result<(), RayBatchError> {
    multi_ray_prepare(geoms, origin, options, workspace)?;
    multi_ray_prepared(geoms, directions, options, workspace, out)
}

/// Unculled reference implementation of [`multi_ray`] scanning every non-filtered
/// geom in declaration order with no angular culling and no front-to-back early exit.
///
/// Exists as the ground-truth oracle for Gauntlet G0 bit-equality checks.
pub fn multi_ray_brute_force(
    geoms: &[RayGeom<'_>],
    origin: [f64; 3],
    directions: &[[f64; 3]],
    options: &MultiRayOptions,
    out: &mut MultiRayOutput,
) -> Result<(), RayBatchError> {
    if !is_finite3(origin) {
        return Err(RayBatchError::InvalidOrigin);
    }
    let cam_axis = options.validate_and_cam_axis()?;
    for (geom_index, geom) in geoms.iter().enumerate() {
        validate_ray_geom(geom_index, geom)?;
    }

    out.reset(directions.len(), options.field_mask);
    for (ray_index, &raw_dir) in directions.iter().enumerate() {
        let Some(unit_dir) = robust_unit3(raw_dir) else {
            return Err(RayBatchError::InvalidRay {
                ray_index,
                reason: "direction must be finite with norm >= RAY_MIN_VAL",
            });
        };
        let (first_hit, passed_glass) =
            trace_ray_unfiltered_brute(geoms, origin, unit_dir, options.cutoff, None, options)?;
        let resolved = resolve_optical_outcome(
            geoms,
            None,
            origin,
            unit_dir,
            first_hit,
            passed_glass,
            options,
            false,
        )?;
        push_packed_ray(
            out,
            options.field_mask,
            origin,
            unit_dir,
            resolved,
            cam_axis,
        );
    }
    Ok(())
}

/// Cast a batch of general rays with distinct per-ray origins (e.g., from an
/// [`CameraProjection::Orthographic`] camera or multi-sensor rig) using per-ray
/// conservative bounding-sphere culling and zero warm heap allocations.
pub fn multi_ray_per_origin(
    geoms: &[RayGeom<'_>],
    origins: &[[f64; 3]],
    directions: &[[f64; 3]],
    options: &MultiRayOptions,
    workspace: &mut MultiRayWorkspace,
    out: &mut MultiRayOutput,
) -> Result<(), RayBatchError> {
    if origins.len() != directions.len() {
        return Err(RayBatchError::RaySliceLengthMismatch {
            origins: origins.len(),
            directions: directions.len(),
        });
    }
    let cam_axis = options.validate_and_cam_axis()?;
    workspace.reserve(geoms.len());
    workspace.geom_count = geoms.len();
    workspace.bounce_candidates.clear();

    for (geom_id, geom) in geoms.iter().enumerate() {
        validate_ray_geom(geom_id, geom)?;
        if is_geom_filtered_out(geom, options) {
            continue;
        }
        let is_pass_through = is_geom_pass_through(geom, &options.optical_policy);
        let (bounded, world_center, radius) = match geom.shape.local_bounding_sphere() {
            Some((lc, r)) => (true, geom.pose.transform_point(lc), r),
            None => (false, [0.0; 3], 0.0),
        };
        workspace.bounce_candidates.push(BounceCandidate {
            geom_id,
            bounded,
            world_center,
            radius,
            is_pass_through,
        });
    }

    out.reset(origins.len(), options.field_mask);
    let cands = workspace.bounce_candidates.as_slice();
    for (ray_index, (&origin, &raw_dir)) in origins.iter().zip(directions.iter()).enumerate() {
        if !is_finite3(origin) {
            return Err(RayBatchError::InvalidRay {
                ray_index,
                reason: "origin must be finite",
            });
        }
        let Some(unit_dir) = robust_unit3(raw_dir) else {
            return Err(RayBatchError::InvalidRay {
                ray_index,
                reason: "direction must be finite with norm >= RAY_MIN_VAL",
            });
        };
        let (first_hit, passed_glass) = trace_ray_candidates(
            geoms,
            cands,
            origin,
            unit_dir,
            options.cutoff,
            None,
            true,
            &options.sdf_config,
        )?;
        let resolved = resolve_optical_outcome(
            geoms,
            Some(cands),
            origin,
            unit_dir,
            first_hit,
            passed_glass,
            options,
            true,
        )?;
        push_packed_ray(
            out,
            options.field_mask,
            origin,
            unit_dir,
            resolved,
            cam_axis,
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Wide-FOV camera ray-bundle generator (MuJoCo 4.1.0 d0def6e64)
// ---------------------------------------------------------------------------

/// Camera projection model matching MuJoCo 4.1.x `mjtProjection`.
///
/// Camera frame follows MuJoCo / OpenGL convention: local `+X` is right,
/// local `+Y` is up (row `0` is top of image), optical axis points along **`-Z`**.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CameraProjection {
    /// Perspective pinhole with optional 8-coefficient OpenCV/MuJoCo rational
    /// Brown–Conrady distortion `[k1, k2, p1, p2, k3, k4, k5, k6]`.
    Pinhole,
    /// Parallel orthographic rays along local `-Z` with per-pixel origin offsets
    /// spanning `[-half_width_m, +half_width_m] x [-half_height_m, +half_height_m]`.
    /// Nonzero lens distortion is refused (MuJoCo 4.1.1 contract).
    Orthographic {
        /// Horizontal half-extent in metres (`> 0.0`).
        half_width_m: f64,
        /// Vertical half-extent in metres (`> 0.0`).
        half_height_m: f64,
    },
    /// Kannala–Brandt equidistant fisheye supporting wide and hyper-hemispherical
    /// FOVs (`>= 180°` up to `< 360°`). Uses standard OpenCV/MuJoCo `[k1, k2, k3, k4]`
    /// in `distortion[0..4]` and optional odd-order radial `[k5, k6, k7, k8]` in
    /// `distortion[4..8]` (leave `0.0` for standard 4-term Kannala–Brandt).
    Fisheye,
}

/// Validated camera intrinsics and lens distortion specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraSpec {
    /// Image width in pixels (`>= 1`).
    pub width: u32,
    /// Image height in pixels (`>= 1`).
    pub height: u32,
    /// Projection model.
    pub projection: CameraProjection,
    /// Horizontal focal length in pixels (`> 0.0`, ignored for `Orthographic` extent).
    pub fx: f64,
    /// Vertical focal length in pixels (`> 0.0`, ignored for `Orthographic` extent).
    pub fy: f64,
    /// Principal point column offset in pixels (`width / 2.0` centered).
    pub cx: f64,
    /// Principal point row offset in pixels (`height / 2.0` centered).
    pub cy: f64,
    /// Up to 8 lens distortion coefficients (`[f64; 8]`).
    pub distortion: [f64; CAMERA_DISTORTION_COEFFS],
    /// Maximum admissible polar angle `theta` \[rad\] from optical axis `-Z` for
    /// `Fisheye` (`(0, pi)`, defaults to `pi - 1e-6`, supporting up to ~360° FOV).
    pub max_fisheye_theta_rad: f64,
}

impl CameraSpec {
    /// Default maximum Kannala–Brandt half-angle (`pi - 1e-6` rad, ~360° full FOV).
    pub const DEFAULT_MAX_FISHEYE_THETA_RAD: f64 = PI - 1.0e-6;

    /// Construct an undistorted perspective pinhole camera from vertical FOV `fovy_rad in (0, pi)`.
    pub fn pinhole_from_fovy(
        width: u32,
        height: u32,
        fovy_rad: f64,
    ) -> Result<Self, RayBatchError> {
        if width == 0 || height == 0 {
            return Err(RayBatchError::InvalidCamera {
                reason: "camera width and height must be >= 1",
            });
        }
        if !fovy_rad.is_finite() || !(fovy_rad > 0.0 && fovy_rad < PI) {
            return Err(RayBatchError::InvalidCamera {
                reason: "pinhole fovy_rad must be finite and strictly inside (0, pi)",
            });
        }
        let f = 0.5 * f64::from(height) / fs_math::det::tan(0.5 * fovy_rad);
        let spec = Self {
            width,
            height,
            projection: CameraProjection::Pinhole,
            fx: f,
            fy: f,
            cx: 0.5 * f64::from(width),
            cy: 0.5 * f64::from(height),
            distortion: [0.0; CAMERA_DISTORTION_COEFFS],
            max_fisheye_theta_rad: Self::DEFAULT_MAX_FISHEYE_THETA_RAD,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct a perspective pinhole camera with explicit pixel intrinsics and
    /// 8-coefficient Brown–Conrady distortion `[k1, k2, p1, p2, k3, k4, k5, k6]`.
    pub fn pinhole_from_intrinsics(
        width: u32,
        height: u32,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        distortion: [f64; CAMERA_DISTORTION_COEFFS],
    ) -> Result<Self, RayBatchError> {
        let spec = Self {
            width,
            height,
            projection: CameraProjection::Pinhole,
            fx,
            fy,
            cx,
            cy,
            distortion,
            max_fisheye_theta_rad: Self::DEFAULT_MAX_FISHEYE_THETA_RAD,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct a square-pixel orthographic camera from full vertical `extent_y_m`.
    pub fn orthographic(width: u32, height: u32, extent_y_m: f64) -> Result<Self, RayBatchError> {
        if width == 0 || height == 0 {
            return Err(RayBatchError::InvalidCamera {
                reason: "camera width and height must be >= 1",
            });
        }
        let aspect = f64::from(width) / f64::from(height);
        Self::orthographic_rect(width, height, extent_y_m * aspect, extent_y_m)
    }

    /// Construct an orthographic camera with explicit full horizontal and vertical extents \[m\].
    pub fn orthographic_rect(
        width: u32,
        height: u32,
        extent_x_m: f64,
        extent_y_m: f64,
    ) -> Result<Self, RayBatchError> {
        let spec = Self {
            width,
            height,
            projection: CameraProjection::Orthographic {
                half_width_m: 0.5 * extent_x_m,
                half_height_m: 0.5 * extent_y_m,
            },
            fx: 0.5 * f64::from(width),
            fy: 0.5 * f64::from(height),
            cx: 0.5 * f64::from(width),
            cy: 0.5 * f64::from(height),
            distortion: [0.0; CAMERA_DISTORTION_COEFFS],
            max_fisheye_theta_rad: Self::DEFAULT_MAX_FISHEYE_THETA_RAD,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct a Kannala–Brandt fisheye camera whose top/bottom edges subtend
    /// `fovy_rad in (0, 2 * pi)` (supports `>= pi`, i.e. `>= 180°` FOV).
    pub fn fisheye_from_fov(
        width: u32,
        height: u32,
        fovy_rad: f64,
        distortion: [f64; CAMERA_DISTORTION_COEFFS],
    ) -> Result<Self, RayBatchError> {
        if width == 0 || height == 0 {
            return Err(RayBatchError::InvalidCamera {
                reason: "camera width and height must be >= 1",
            });
        }
        if !fovy_rad.is_finite() || !(fovy_rad > 0.0 && fovy_rad < TWO_PI) {
            return Err(RayBatchError::InvalidCamera {
                reason: "fisheye fovy_rad must be finite and strictly inside (0, 2*pi)",
            });
        }
        if !distortion.iter().all(|c| c.is_finite()) {
            return Err(RayBatchError::InvalidCamera {
                reason: "distortion coefficients must be finite",
            });
        }
        let half_fov = 0.5 * fovy_rad;
        let max_mono = kb_monotone_limit(&distortion, Self::DEFAULT_MAX_FISHEYE_THETA_RAD);
        if half_fov > max_mono {
            return Err(RayBatchError::InvalidCamera {
                reason: "fisheye distortion is non-monotone inside requested vertical FOV",
            });
        }
        let (rd_edge, _) = kb_eval_and_deriv(half_fov, &distortion);
        if !(rd_edge.is_finite() && rd_edge > 0.0) {
            return Err(RayBatchError::InvalidCamera {
                reason: "fisheye edge distorted radius must be positive and finite",
            });
        }
        let f = 0.5 * f64::from(height) / rd_edge;
        let spec = Self {
            width,
            height,
            projection: CameraProjection::Fisheye,
            fx: f,
            fy: f,
            cx: 0.5 * f64::from(width),
            cy: 0.5 * f64::from(height),
            distortion,
            max_fisheye_theta_rad: Self::DEFAULT_MAX_FISHEYE_THETA_RAD,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct a Kannala–Brandt fisheye camera with explicit pixel intrinsics.
    pub fn fisheye_from_intrinsics(
        width: u32,
        height: u32,
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        distortion: [f64; CAMERA_DISTORTION_COEFFS],
    ) -> Result<Self, RayBatchError> {
        let spec = Self {
            width,
            height,
            projection: CameraProjection::Fisheye,
            fx,
            fy,
            cx,
            cy,
            distortion,
            max_fisheye_theta_rad: Self::DEFAULT_MAX_FISHEYE_THETA_RAD,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct from physical MuJoCo `sensorsize = [sw, sh]` \[m\] and
    /// `intrinsic = [fx_m, fy_m, cx_m, cy_m]` \[m\] (matching `mju_camIntrinsics`).
    pub fn from_sensor_size(
        width: u32,
        height: u32,
        sensorsize_m: [f64; 2],
        intrinsic_m: [f64; 4],
        projection: CameraProjection,
        distortion: [f64; CAMERA_DISTORTION_COEFFS],
    ) -> Result<Self, RayBatchError> {
        if !(sensorsize_m[0].is_finite()
            && sensorsize_m[0] > 0.0
            && sensorsize_m[1].is_finite()
            && sensorsize_m[1] > 0.0)
        {
            return Err(RayBatchError::InvalidCamera {
                reason: "sensorsize_m components must be finite and strictly positive",
            });
        }
        let w = f64::from(width);
        let h = f64::from(height);
        let spec = Self {
            width,
            height,
            projection,
            fx: intrinsic_m[0] / sensorsize_m[0] * w,
            fy: intrinsic_m[1] / sensorsize_m[1] * h,
            cx: intrinsic_m[2] / sensorsize_m[0] * w,
            cy: intrinsic_m[3] / sensorsize_m[1] * h,
            distortion,
            max_fisheye_theta_rad: Self::DEFAULT_MAX_FISHEYE_THETA_RAD,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Override the maximum fisheye half-angle \[rad\] in `(0, pi)`.
    pub fn with_max_fisheye_theta(mut self, max_theta_rad: f64) -> Result<Self, RayBatchError> {
        self.max_fisheye_theta_rad = max_theta_rad;
        self.validate()?;
        Ok(self)
    }

    /// Total pixel count `width * height`, checked for overflow.
    #[inline]
    #[must_use]
    pub fn pixel_count(&self) -> Option<usize> {
        (self.width as usize).checked_mul(self.height as usize)
    }

    /// Validate resolution, intrinsics, projection parameters, and distortion.
    pub fn validate(&self) -> Result<(), RayBatchError> {
        if self.width == 0 || self.height == 0 {
            return Err(RayBatchError::InvalidCamera {
                reason: "camera width and height must be >= 1",
            });
        }
        if self.pixel_count().is_none() {
            return Err(RayBatchError::InvalidCamera {
                reason: "camera width * height overflows usize",
            });
        }
        if !(self.fx.is_finite() && self.fx > 0.0 && self.fy.is_finite() && self.fy > 0.0) {
            return Err(RayBatchError::InvalidCamera {
                reason: "focal lengths fx and fy must be finite and strictly positive",
            });
        }
        if !(self.cx.is_finite() && self.cy.is_finite()) {
            return Err(RayBatchError::InvalidCamera {
                reason: "principal point (cx, cy) must be finite",
            });
        }
        let mut has_dist = false;
        for &c in &self.distortion {
            if !c.is_finite() {
                return Err(RayBatchError::InvalidCamera {
                    reason: "distortion coefficients must be finite",
                });
            }
            if c != 0.0 {
                has_dist = true;
            }
        }
        match self.projection {
            CameraProjection::Pinhole => {}
            CameraProjection::Orthographic {
                half_width_m,
                half_height_m,
            } => {
                if !(half_width_m.is_finite()
                    && half_width_m > 0.0
                    && half_height_m.is_finite()
                    && half_height_m > 0.0)
                {
                    return Err(RayBatchError::InvalidCamera {
                        reason: "orthographic half extents must be finite and strictly positive",
                    });
                }
                if has_dist {
                    return Err(RayBatchError::InvalidCamera {
                        reason: "lens distortion is not supported for orthographic projection",
                    });
                }
            }
            CameraProjection::Fisheye => {
                if !(self.max_fisheye_theta_rad.is_finite()
                    && self.max_fisheye_theta_rad > 0.0
                    && self.max_fisheye_theta_rad < PI)
                {
                    return Err(RayBatchError::InvalidCamera {
                        reason: "max_fisheye_theta_rad must be finite and strictly in (0, pi)",
                    });
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn kb_eval_and_deriv(theta: f64, k: &[f64; CAMERA_DISTORTION_COEFFS]) -> (f64, f64) {
    let t2 = theta * theta;
    if k[4] == 0.0 && k[5] == 0.0 && k[6] == 0.0 && k[7] == 0.0 {
        let p = 1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])));
        let dp = 1.0 + t2 * (3.0 * k[0] + t2 * (5.0 * k[1] + t2 * (7.0 * k[2] + t2 * 9.0 * k[3])));
        (theta * p, dp)
    } else {
        let p = 1.0
            + t2 * (k[0]
                + t2 * (k[1]
                    + t2 * (k[2]
                        + t2 * (k[3] + t2 * (k[4] + t2 * (k[5] + t2 * (k[6] + t2 * k[7])))))));
        let dp = 1.0
            + t2 * (3.0 * k[0]
                + t2 * (5.0 * k[1]
                    + t2 * (7.0 * k[2]
                        + t2 * (9.0 * k[3]
                            + t2 * (11.0 * k[4]
                                + t2 * (13.0 * k[5] + t2 * (15.0 * k[6] + t2 * 17.0 * k[7])))))));
        (theta * p, dp)
    }
}

/// Largest `theta <= max_theta` on which the Kannala–Brandt polynomial stays
/// strictly increasing (`df/dtheta > 0`), found once per camera batch.
fn kb_monotone_limit(k: &[f64; CAMERA_DISTORTION_COEFFS], max_theta: f64) -> f64 {
    if k.iter().all(|&c| c >= 0.0) {
        return max_theta;
    }
    let samples = 128_usize;
    let mut prev_t = 0.0;
    let mut prev_f = 0.0;
    for s in 1..=samples {
        let t = max_theta * ((s as f64) / (samples as f64));
        let (fv, dfv) = kb_eval_and_deriv(t, k);
        if !fv.is_finite() || !dfv.is_finite() || dfv <= 0.0 || fv <= prev_f {
            // Refine the first turning point in [prev_t, t] by bisection.
            let mut lo = prev_t;
            let mut hi = t;
            for _ in 0..28 {
                let mid = 0.5 * (lo + hi);
                let (fm, dfm) = kb_eval_and_deriv(mid, k);
                if fm.is_finite() && dfm.is_finite() && dfm > 0.0 && fm > prev_f {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }
        prev_t = t;
        prev_f = fv;
    }
    max_theta
}

fn kb_invert_monotone(
    rd: f64,
    k: &[f64; CAMERA_DISTORTION_COEFFS],
    theta_limit: f64,
    rd_limit: f64,
) -> Option<f64> {
    if rd == 0.0 {
        return Some(0.0);
    }
    if !(rd.is_finite() && rd >= 0.0 && rd <= rd_limit) {
        return None;
    }
    if k.iter().all(|&c| c == 0.0) {
        return Some(rd);
    }
    let mut lo = 0.0;
    let mut hi = theta_limit;
    let mut theta = rd.min(hi);
    let tol = 1.0e-14 * rd.max(1.0);
    for _ in 0..48 {
        let (fv, dfv) = kb_eval_and_deriv(theta, k);
        let err = fv - rd;
        if err.abs() <= tol {
            return Some(theta);
        }
        if err < 0.0 {
            lo = theta;
        } else {
            hi = theta;
        }
        if dfv > 1.0e-12 {
            let cand = theta - err / dfv;
            theta = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
        } else {
            theta = 0.5 * (lo + hi);
        }
        if hi - lo <= 1.0e-15 * theta.max(1.0) {
            return Some(theta);
        }
    }
    let (fv, _) = kb_eval_and_deriv(theta, k);
    ((fv - rd).abs() <= 1.0e-11 * rd.max(1.0)).then_some(theta)
}

struct DistortJac {
    xd: f64,
    yd: f64,
    j00: f64,
    j01: f64,
    j11: f64,
}

#[inline]
fn brown_conrady_forward_jac(
    x: f64,
    y: f64,
    d: &[f64; CAMERA_DISTORTION_COEFFS],
) -> Option<DistortJac> {
    let [k1, k2, p1, p2, k3, k4, k5, k6] = *d;
    let r2 = x * x + y * y;
    let num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    let den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6));
    if !den.is_finite() || den.abs() <= RAY_MIN_VAL {
        return None;
    }
    let inv_den = 1.0 / den;
    let rad = num * inv_den;
    let dnum = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2);
    let dden = k4 + r2 * (2.0 * k5 + 3.0 * k6 * r2);
    let drad_dr2 = (dnum * den - num * dden) * inv_den * inv_den;
    let xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    let yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    let j00 = rad + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x;
    let j01 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
    let j11 = rad + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x;
    if !(xd.is_finite() && yd.is_finite() && j00.is_finite() && j01.is_finite() && j11.is_finite())
    {
        return None;
    }
    Some(DistortJac {
        xd,
        yd,
        j00,
        j01,
        j11,
    })
}

fn brown_conrady_invert(
    xd: f64,
    yd: f64,
    d: &[f64; CAMERA_DISTORTION_COEFFS],
    col: u32,
    row: u32,
) -> Result<(f64, f64), RayBatchError> {
    if d.iter().all(|&c| c == 0.0) {
        return Ok((xd, yd));
    }
    let scale = 1.0_f64.max(xd.abs()).max(yd.abs());
    let tol = 1.0e-14 * scale;
    let mut x = xd;
    let mut y = yd;
    for _ in 0..32 {
        let Some(j) = brown_conrady_forward_jac(x, y, d) else {
            return Err(RayBatchError::DistortionOutOfDomain { col, row });
        };
        let ex = j.xd - xd;
        let ey = j.yd - yd;
        if ex.abs().max(ey.abs()) <= tol {
            return Ok((x, y));
        }
        let det = j.j00 * j.j11 - j.j01 * j.j01;
        if !det.is_finite() || det.abs() <= RAY_MIN_VAL {
            return Err(RayBatchError::DistortionOutOfDomain { col, row });
        }
        let dx = (j.j11 * ex - j.j01 * ey) / det;
        let dy = (-j.j01 * ex + j.j00 * ey) / det;
        let err0 = ex * ex + ey * ey;
        let mut step = 1.0;
        let mut accepted = false;
        while step >= 0.0625 {
            let nx = x - step * dx;
            let ny = y - step * dy;
            if let Some(nj) = brown_conrady_forward_jac(nx, ny, d) {
                let nex = nj.xd - xd;
                let ney = nj.yd - yd;
                if nex * nex + ney * ney <= err0 {
                    x = nx;
                    y = ny;
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !accepted {
            x -= 0.0625 * dx;
            y -= 0.0625 * dy;
        }
    }
    let Some(j) = brown_conrady_forward_jac(x, y, d) else {
        return Err(RayBatchError::DistortionOutOfDomain { col, row });
    };
    if (j.xd - xd).abs().max((j.yd - yd).abs()) <= 1.0e-11 * scale {
        Ok((x, y))
    } else {
        Err(RayBatchError::DistortionDidNotConverge { col, row })
    }
}

fn unproject_pixel_prepped(
    camera: &CameraSpec,
    pose: &ColliderPose,
    col: u32,
    row: u32,
    fisheye_limit: (f64, f64),
) -> Result<([f64; 3], [f64; 3]), RayBatchError> {
    let px = f64::from(col) + 0.5 - camera.cx;
    let py = f64::from(row) + 0.5 - camera.cy;
    match camera.projection {
        CameraProjection::Pinhole => {
            let xd = px / camera.fx;
            let yd = -py / camera.fy;
            let (x, y) = brown_conrady_invert(xd, yd, &camera.distortion, col, row)?;
            let dir_cam = robust_unit_normal([x, y, -1.0], [0.0, 0.0, -1.0]);
            let dir_world = robust_unit_normal(pose.transform_vector(dir_cam), [0.0, 0.0, -1.0]);
            Ok((pose.position, dir_world))
        }
        CameraProjection::Orthographic {
            half_width_m,
            half_height_m,
        } => {
            let nx = px / (0.5 * f64::from(camera.width));
            let ny = -py / (0.5 * f64::from(camera.height));
            let offset_cam = [nx * half_width_m, ny * half_height_m, 0.0];
            let origin = pose.transform_point(offset_cam);
            let neg_z = pose.axis(2);
            let dir_world = robust_unit_normal([-neg_z[0], -neg_z[1], -neg_z[2]], [0.0, 0.0, -1.0]);
            Ok((origin, dir_world))
        }
        CameraProjection::Fisheye => {
            let xd = px / camera.fx;
            let yd = -py / camera.fy;
            let rd = robust_norm2(xd, yd);
            let (theta_lim, rd_lim) = fisheye_limit;
            let Some(theta) = kb_invert_monotone(rd, &camera.distortion, theta_lim, rd_lim) else {
                return Err(RayBatchError::DistortionOutOfDomain { col, row });
            };
            let dir_cam = if rd == 0.0 {
                [0.0, 0.0, -1.0]
            } else {
                let (sin_t, cos_t) = theta.sin_cos();
                let s = sin_t / rd;
                canon_vec3([xd * s, yd * s, -cos_t])
            };
            let dir_world = robust_unit_normal(pose.transform_vector(dir_cam), [0.0, 0.0, -1.0]);
            Ok((pose.position, dir_world))
        }
    }
}

/// Unproject a single pixel center `(col + 0.5, row + 0.5)` into a world-frame
/// `(origin, unit_direction)` ray.
pub fn unproject_camera_pixel(
    camera: &CameraSpec,
    pose: &ColliderPose,
    col: u32,
    row: u32,
) -> Result<([f64; 3], [f64; 3]), RayBatchError> {
    camera.validate()?;
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    if col >= camera.width || row >= camera.height {
        return Err(RayBatchError::InvalidCamera {
            reason: "pixel (col, row) is out of camera image bounds",
        });
    }
    let fisheye_limit = if matches!(camera.projection, CameraProjection::Fisheye) {
        let t_lim = kb_monotone_limit(&camera.distortion, camera.max_fisheye_theta_rad);
        (t_lim, kb_eval_and_deriv(t_lim, &camera.distortion).0)
    } else {
        (0.0, 0.0)
    };
    unproject_pixel_prepped(camera, pose, col, row, fisheye_limit)
}

/// Forward-project a 3D world point into distorted pixel coordinates `[u, v]`
/// (row `0` = top; pixel center `(col, row)` maps to `[col + 0.5, row + 0.5]`).
///
/// Returns `Ok(None)` if the point is behind a `Pinhole` camera (`z_cam >= 0`),
/// coincides with the `Fisheye` camera origin, or exceeds `max_fisheye_theta_rad`.
pub fn project_camera_point(
    camera: &CameraSpec,
    pose: &ColliderPose,
    world_point: [f64; 3],
) -> Result<Option<[f64; 2]>, RayBatchError> {
    camera.validate()?;
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    if !is_finite3(world_point) {
        return Err(RayBatchError::InvalidOrigin);
    }
    let pc = pose.inverse_transform_point(world_point);
    match camera.projection {
        CameraProjection::Pinhole => {
            if !(pc[2] < -RAY_MIN_VAL) {
                return Ok(None);
            }
            let x = pc[0] / (-pc[2]);
            let y = pc[1] / (-pc[2]);
            let Some(j) = brown_conrady_forward_jac(x, y, &camera.distortion) else {
                return Ok(None);
            };
            Ok(Some([
                j.xd * camera.fx + camera.cx,
                -j.yd * camera.fy + camera.cy,
            ]))
        }
        CameraProjection::Orthographic {
            half_width_m,
            half_height_m,
        } => {
            let u = (pc[0] / half_width_m) * (0.5 * f64::from(camera.width)) + camera.cx;
            let v = -(pc[1] / half_height_m) * (0.5 * f64::from(camera.height)) + camera.cy;
            Ok(Some([u, v]))
        }
        CameraProjection::Fisheye => {
            let norm = robust_norm3(pc);
            if norm < RAY_MIN_VAL {
                return Ok(None);
            }
            let r_xy = robust_norm2(pc[0], pc[1]);
            let theta = fs_math::det::atan2(r_xy, -pc[2]);
            if theta > camera.max_fisheye_theta_rad {
                return Ok(None);
            }
            let (xd, yd) = if r_xy == 0.0 {
                (0.0, 0.0)
            } else {
                let (theta_d, _) = kb_eval_and_deriv(theta, &camera.distortion);
                let s = theta_d / r_xy;
                (pc[0] * s, pc[1] * s)
            };
            Ok(Some([
                xd * camera.fx + camera.cx,
                -yd * camera.fy + camera.cy,
            ]))
        }
    }
}

/// Exact analytical optical flow `[du, dv]` `[px/s]` of a 3D world point moving
/// with world linear velocity `point_vel_world`, observed by a camera whose
/// optical frame has pose `pose`, world linear velocity `cam_lin_vel_world`,
/// and world angular velocity `cam_ang_vel_world` (`R_dot = [omega_c]_x R_c`).
///
/// Exact analytic differentiation of [`project_camera_point`] across:
/// - [`CameraProjection::Pinhole`] with full 8-coefficient Brown–Conrady distortion Jacobian,
/// - [`CameraProjection::Orthographic`], and
/// - [`CameraProjection::Fisheye`] with Kannala–Brandt polynomial derivative `d(theta_d)/d(theta)`.
///
/// Returns `Ok(None)` under the exact same visibility/domain conditions as [`project_camera_point`].
pub fn project_point_velocity_camera(
    camera: &CameraSpec,
    pose: &ColliderPose,
    world_point: [f64; 3],
    point_vel_world: [f64; 3],
    cam_lin_vel_world: [f64; 3],
    cam_ang_vel_world: [f64; 3],
) -> Result<Option<[f64; 2]>, RayBatchError> {
    camera.validate()?;
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    if !(is_finite3(world_point)
        && is_finite3(point_vel_world)
        && is_finite3(cam_lin_vel_world)
        && is_finite3(cam_ang_vel_world))
    {
        return Err(RayBatchError::InvalidOrigin);
    }
    let rel_w = sub3(world_point, pose.position);
    let pc = pose.inverse_transform_vector(rel_w);
    // p_c(t) = R_c(t)^T (p_w(t) - c_w(t))
    // => p_c_dot = R_c^T ((v_w - v_c) - omega_c x (p_w - c_w))
    let rel_vel_w = sub3(
        sub3(point_vel_world, cam_lin_vel_world),
        cross3(cam_ang_vel_world, rel_w),
    );
    let pc_dot = pose.inverse_transform_vector(rel_vel_w);

    match camera.projection {
        CameraProjection::Pinhole => {
            if !(pc[2] < -RAY_MIN_VAL) {
                return Ok(None);
            }
            let d = -pc[2];
            let inv_d = 1.0 / d;
            let x = pc[0] * inv_d;
            let y = pc[1] * inv_d;
            let x_dot = (pc_dot[0] + x * pc_dot[2]) * inv_d;
            let y_dot = (pc_dot[1] + y * pc_dot[2]) * inv_d;
            let Some(j) = brown_conrady_forward_jac(x, y, &camera.distortion) else {
                return Ok(None);
            };
            // Brown–Conrady Jacobian is symmetric: d(xd)/dy == d(yd)/dx == j.j01.
            let xd_dot = j.j00 * x_dot + j.j01 * y_dot;
            let yd_dot = j.j01 * x_dot + j.j11 * y_dot;
            let du = xd_dot * camera.fx;
            let dv = -yd_dot * camera.fy;
            if du.is_finite() && dv.is_finite() {
                Ok(Some([du, dv]))
            } else {
                Ok(None)
            }
        }
        CameraProjection::Orthographic {
            half_width_m,
            half_height_m,
        } => {
            let du = (pc_dot[0] / half_width_m) * (0.5 * f64::from(camera.width));
            let dv = -(pc_dot[1] / half_height_m) * (0.5 * f64::from(camera.height));
            Ok(Some([du, dv]))
        }
        CameraProjection::Fisheye => {
            let norm = robust_norm3(pc);
            if norm < RAY_MIN_VAL {
                return Ok(None);
            }
            let d = -pc[2];
            let d_dot = -pc_dot[2];
            let r_xy = robust_norm2(pc[0], pc[1]);
            let theta = fs_math::det::atan2(r_xy, d);
            if theta > camera.max_fisheye_theta_rad {
                return Ok(None);
            }
            let (xd_dot, yd_dot) = if r_xy <= 1.0e-12 * norm {
                if d <= RAY_MIN_VAL {
                    return Ok(None);
                }
                // Near optical axis: theta_d(theta) = theta + O(theta^3) => d(theta_d)/d(theta)|_0 = 1.
                (pc_dot[0] / d, pc_dot[1] / d)
            } else {
                let (theta_d, dtheta_d_dtheta) = kb_eval_and_deriv(theta, &camera.distortion);
                let r_xy_dot = (pc[0] * pc_dot[0] + pc[1] * pc_dot[1]) / r_xy;
                let r2 = r_xy * r_xy + d * d;
                let theta_dot = (d * r_xy_dot - r_xy * d_dot) / r2;
                let theta_d_dot = dtheta_d_dtheta * theta_dot;
                let s = theta_d / r_xy;
                let s_dot = (theta_d_dot * r_xy - theta_d * r_xy_dot) / (r_xy * r_xy);
                (s_dot * pc[0] + s * pc_dot[0], s_dot * pc[1] + s * pc_dot[1])
            };
            let du = xd_dot * camera.fx;
            let dv = -yd_dot * camera.fy;
            if du.is_finite() && dv.is_finite() {
                Ok(Some([du, dv]))
            } else {
                Ok(None)
            }
        }
    }
}

/// Generate row-major per-pixel world ray `(origins, directions)` for `Pinhole`,
/// `Orthographic`, or Kannala–Brandt `Fisheye` (`>= 180°` FOV).
///
/// Performs **zero warm heap allocations** when `origins` and `directions` already
/// have capacity `>= width * height`.
pub fn generate_camera_rays_into(
    camera: &CameraSpec,
    pose: &ColliderPose,
    origins: &mut Vec<[f64; 3]>,
    directions: &mut Vec<[f64; 3]>,
) -> Result<(), RayBatchError> {
    camera.validate()?;
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    let npix = camera.pixel_count().ok_or(RayBatchError::InvalidCamera {
        reason: "camera width * height overflows usize",
    })?;
    let fisheye_limit = if matches!(camera.projection, CameraProjection::Fisheye) {
        let t_lim = kb_monotone_limit(&camera.distortion, camera.max_fisheye_theta_rad);
        (t_lim, kb_eval_and_deriv(t_lim, &camera.distortion).0)
    } else {
        (0.0, 0.0)
    };

    origins.clear();
    directions.clear();
    if origins.capacity() < npix {
        origins.reserve(npix);
    }
    if directions.capacity() < npix {
        directions.reserve(npix);
    }
    for row in 0..camera.height {
        for col in 0..camera.width {
            let (o, d) = unproject_pixel_prepped(camera, pose, col, row, fisheye_limit)?;
            origins.push(o);
            directions.push(d);
        }
    }
    Ok(())
}

/// Generate row-major shared-origin unit world ray directions for `Pinhole` or
/// `Fisheye` cameras (feed directly into [`multi_ray`] with `origin = pose.position`).
///
/// Refuses [`CameraProjection::Orthographic`] with
/// [`RayBatchError::OrthographicRequiresPerRayOrigins`] so per-pixel origin
/// offsets are never silently dropped. Performs **zero warm heap allocations**
/// when `directions` already has capacity `>= width * height`.
pub fn generate_camera_directions_into(
    camera: &CameraSpec,
    pose: &ColliderPose,
    directions: &mut Vec<[f64; 3]>,
) -> Result<(), RayBatchError> {
    camera.validate()?;
    pose.validate().map_err(RayBatchError::InvalidPose)?;
    if matches!(camera.projection, CameraProjection::Orthographic { .. }) {
        return Err(RayBatchError::OrthographicRequiresPerRayOrigins);
    }
    let npix = camera.pixel_count().ok_or(RayBatchError::InvalidCamera {
        reason: "camera width * height overflows usize",
    })?;
    let fisheye_limit = if matches!(camera.projection, CameraProjection::Fisheye) {
        let t_lim = kb_monotone_limit(&camera.distortion, camera.max_fisheye_theta_rad);
        (t_lim, kb_eval_and_deriv(t_lim, &camera.distortion).0)
    } else {
        (0.0, 0.0)
    };

    directions.clear();
    if directions.capacity() < npix {
        directions.reserve(npix);
    }
    for row in 0..camera.height {
        for col in 0..camera.width {
            let (_, d) = unproject_pixel_prepped(camera, pose, col, row, fisheye_limit)?;
            directions.push(d);
        }
    }
    Ok(())
}
