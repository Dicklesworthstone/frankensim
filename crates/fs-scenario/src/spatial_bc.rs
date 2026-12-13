//! Geometry-bound spatial boundary-condition fields, support measures,
//! normal/tangent conventions, profile normalization certificates,
//! chart-seam consistency, moving-boundary semantics, conservative transfer,
//! and solver-facing admitted payload tokens (bead `frankensim-sj31i.40`).
//!
//! ## Distinction From Uniform Payloads & Total Mass Flow
//!
//! - Uniform time histories live in [`crate::scalar`], [`crate::vector`], and
//!   [`crate::tensor`].
//! - This module binds spatially varying scalar, vector, and second-rank tensor
//!   fields explicitly to a [`BoundarySupport`] with positive surface measure,
//!   oriented orthonormal surface triads `(normal, tangent_1, tangent_2)`, and
//!   optional rigid/moving [`FrameId`] kinematics.
//! - Pointwise flux density (e.g. velocity `[m/s]`, mass flux `[kg/(m^2 s)]`,
//!   heat flux `[W/m^2]`, traction `[Pa]`) is strictly separated from integrated
//!   totals (e.g. total mass flow `[kg/s]`): evaluating or integrating a profile
//!   without a validated [`BoundarySupport`] is refused.

#![forbid(unsafe_code)]

use std::fmt;
use std::ops::ControlFlow;

use fs_blake3::ContentHash;
use fs_ga::{Point, Quat, Vec3};
use fs_math::det;
use fs_qty::Dims;

use crate::bc::{BcKind, Physics};
use crate::frame::{FrameId, FrameTree, WORLD};
use crate::payload::{OrientationParity, PayloadId};

/// Hard ceiling on quadrature samples per boundary support.
pub const MAX_SPATIAL_SUPPORT_SAMPLES: usize = 65_536;
/// Hard ceiling on polynomial / knot terms per component profile.
pub const MAX_PROFILE_TERMS: usize = 256;
/// Hard ceiling on temporal modulation knots.
pub const MAX_TIME_MODULATION_KNOTS: usize = 4_096;
/// Canonical wire version for spatial BC serialization.
pub const SPATIAL_BC_WIRE_VERSION: u16 = 1;
const SPATIAL_BC_MAGIC: &[u8; 8] = b"FSSPBC1\0";

/// Tensor rank of a spatial boundary-condition payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpatialValueRank {
    /// Rank-0 scalar field (1 component).
    Scalar,
    /// Rank-1 3D vector field (3 components).
    Vector,
    /// Rank-2 3x3 tensor field (9 row-major components).
    Tensor,
}

impl SpatialValueRank {
    /// Expected number of numeric components.
    #[must_use]
    pub const fn component_count(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector => 3,
            Self::Tensor => 9,
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Scalar => 0,
            Self::Vector => 1,
            Self::Tensor => 2,
        }
    }

    fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Scalar),
            1 => Some(Self::Vector),
            2 => Some(Self::Tensor),
            _ => None,
        }
    }
}

/// Normal-vector orientation convention for flux projection and stress contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NormalConvention {
    /// Unit normal points outward from the domain interior.
    OutwardUnit,
    /// Unit normal points inward into the domain interior (reverses flux and
    /// stress-contraction signs relative to `OutwardUnit`).
    InwardUnit,
}

impl NormalConvention {
    /// Sign multiplier relative to the support's stored outward unit normal.
    #[must_use]
    pub const fn sign_vs_outward(self) -> f64 {
        match self {
            Self::OutwardUnit => 1.0,
            Self::InwardUnit => -1.0,
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::OutwardUnit => 0,
            Self::InwardUnit => 1,
        }
    }

    fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::OutwardUnit),
            1 => Some(Self::InwardUnit),
            _ => None,
        }
    }
}

/// Basis / frame in which a spatial field's components are expressed before
/// lowering to WORLD Cartesian coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentFrame {
    /// Components are directly expressed in WORLD Cartesian axes.
    WorldCartesian,
    /// Components are expressed in the named scenario frame (`FrameTree::world_pose`).
    NamedFrame(FrameId),
    /// Components are expressed in the local orthonormal surface triad
    /// `(oriented_normal, tangent_1, tangent_2)` at each boundary quadrature point.
    SurfaceNormalTangent,
}

/// Structured, actionable diagnostic emitted whenever spatial BC admission,
/// evaluation, normalization, seam check, or conservative transfer refuses.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialBcDiagnostic {
    /// Stable diagnostic error code.
    pub code: &'static str,
    /// Expected rank if applicable.
    pub expected_rank: Option<SpatialValueRank>,
    /// Expected SI exponents `(m, kg, s, K, A, mol)` if applicable.
    pub expected_dims: Option<[i8; 6]>,
    /// Declared component frame if applicable.
    pub frame: Option<ComponentFrame>,
    /// Declared support region identity if applicable.
    pub support_region: Option<String>,
    /// Support total measure `[m^2]` if known.
    pub measure_m2: Option<f64>,
    /// Declared normal sign convention if applicable.
    pub normal_convention: Option<NormalConvention>,
    /// Concrete explanation of what failed.
    pub detail: String,
    /// Concrete repair action.
    pub suggested_repair: String,
}

impl fmt::Display for SpatialBcDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {} (repair: {})",
            self.code, self.detail, self.suggested_repair
        )
    }
}

impl std::error::Error for SpatialBcDiagnostic {}

/// One quadrature sample point on a curved or moving boundary support patch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryPatchSample {
    /// Position in the support's local frame (WORLD if `support.frame == WORLD`) `[m]`.
    pub position_m: [f64; 3],
    /// Outward unit surface normal in the support's local frame.
    pub outward_normal: [f64; 3],
    /// First unit tangent vector orthogonal to `outward_normal`.
    pub tangent_1: [f64; 3],
    /// Second unit tangent vector completing a right-handed basis `(n, t1, t2)`.
    pub tangent_2: [f64; 3],
    /// Positive surface measure weight `dA > 0` `[m^2]`.
    pub weight_measure_m2: f64,
    /// Chart parameter `u in [-1, 1]` (used by 1D/2D spatial profiles).
    pub chart_u: f64,
    /// Chart parameter `v in [-1, 1]` (used by 2D tensor-product profiles).
    pub chart_v: f64,
}

/// Validated geometry-bound boundary support carrying explicit region identity,
/// surface measure, oriented local frames, and optional moving-frame binding.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundarySupport {
    region: PayloadId,
    chart_id: PayloadId,
    frame: FrameId,
    samples: Vec<BoundaryPatchSample>,
    total_measure_m2: f64,
}

impl BoundarySupport {
    /// Construct and validate a [`BoundarySupport`].
    pub fn new(
        region: PayloadId,
        chart_id: PayloadId,
        frame: FrameId,
        samples: Vec<BoundaryPatchSample>,
    ) -> Result<Self, SpatialBcDiagnostic> {
        if samples.is_empty() {
            return Err(SpatialBcDiagnostic {
                code: "spatial-support-empty",
                expected_rank: None,
                expected_dims: None,
                frame: Some(ComponentFrame::NamedFrame(frame)),
                support_region: Some(region.as_str().to_owned()),
                measure_m2: Some(0.0),
                normal_convention: None,
                detail: "boundary support contains zero quadrature samples".to_owned(),
                suggested_repair: "supply at least one validated surface quadrature sample with positive area weight".to_owned(),
            });
        }
        if samples.len() > MAX_SPATIAL_SUPPORT_SAMPLES {
            return Err(SpatialBcDiagnostic {
                code: "spatial-support-budget",
                expected_rank: None,
                expected_dims: None,
                frame: Some(ComponentFrame::NamedFrame(frame)),
                support_region: Some(region.as_str().to_owned()),
                measure_m2: None,
                normal_convention: None,
                detail: format!(
                    "boundary support sample count {} exceeds cap {MAX_SPATIAL_SUPPORT_SAMPLES}",
                    samples.len()
                ),
                suggested_repair: "coarsen or partition the support patch within MAX_SPATIAL_SUPPORT_SAMPLES".to_owned(),
            });
        }
        let mut total_measure = 0.0;
        for (idx, s) in samples.iter().enumerate() {
            if !vec3_is_finite(s.position_m)
                || !vec3_is_finite(s.outward_normal)
                || !vec3_is_finite(s.tangent_1)
                || !vec3_is_finite(s.tangent_2)
                || !(s.weight_measure_m2.is_finite() && s.weight_measure_m2 > 0.0)
                || !(s.chart_u.is_finite() && (-1.0..=1.0).contains(&s.chart_u))
                || !(s.chart_v.is_finite() && (-1.0..=1.0).contains(&s.chart_v))
            {
                return Err(SpatialBcDiagnostic {
                    code: "spatial-support-malformed-sample",
                    expected_rank: None,
                    expected_dims: None,
                    frame: Some(ComponentFrame::NamedFrame(frame)),
                    support_region: Some(region.as_str().to_owned()),
                    measure_m2: None,
                    normal_convention: None,
                    detail: format!(
                        "support sample {idx} has non-finite geometry, non-positive measure weight, or chart coordinates outside [-1, 1]"
                    ),
                    suggested_repair: "ensure finite coordinates, positive weights, and chart_u/chart_v in [-1, 1]".to_owned(),
                });
            }
            let nn = vec3_norm(s.outward_normal);
            let t1n = vec3_norm(s.tangent_1);
            let t2n = vec3_norm(s.tangent_2);
            let dot_nt1 = vec3_dot(s.outward_normal, s.tangent_1).abs();
            let dot_nt2 = vec3_dot(s.outward_normal, s.tangent_2).abs();
            let dot_t1t2 = vec3_dot(s.tangent_1, s.tangent_2).abs();
            let det_hand = vec3_dot(vec3_cross(s.outward_normal, s.tangent_1), s.tangent_2);
            if (nn - 1.0).abs() > 1.0e-6
                || (t1n - 1.0).abs() > 1.0e-6
                || (t2n - 1.0).abs() > 1.0e-6
                || dot_nt1 > 1.0e-6
                || dot_nt2 > 1.0e-6
                || dot_t1t2 > 1.0e-6
                || (det_hand - 1.0).abs() > 1.0e-5
            {
                return Err(SpatialBcDiagnostic {
                    code: "spatial-support-nonorthonormal-triad",
                    expected_rank: None,
                    expected_dims: None,
                    frame: Some(ComponentFrame::SurfaceNormalTangent),
                    support_region: Some(region.as_str().to_owned()),
                    measure_m2: None,
                    normal_convention: Some(NormalConvention::OutwardUnit),
                    detail: format!(
                        "support sample {idx} surface triad (n, t1, t2) is not right-handed orthonormal (norms=({nn:.3e},{t1n:.3e},{t2n:.3e}), hand={det_hand:.3e})"
                    ),
                    suggested_repair: "normalize and Gram-Schmidt orthogonalize (outward_normal, tangent_1, tangent_2) with n x t1 = t2".to_owned(),
                });
            }
            total_measure += s.weight_measure_m2;
        }
        if !(total_measure.is_finite() && total_measure > 0.0) {
            return Err(SpatialBcDiagnostic {
                code: "spatial-support-measure-invalid",
                expected_rank: None,
                expected_dims: None,
                frame: Some(ComponentFrame::NamedFrame(frame)),
                support_region: Some(region.as_str().to_owned()),
                measure_m2: Some(total_measure),
                normal_convention: None,
                detail: "total boundary surface measure must be finite and strictly positive".to_owned(),
                suggested_repair: "ensure quadrature weights sum to a finite positive area".to_owned(),
            });
        }
        Ok(Self {
            region,
            chart_id,
            frame,
            samples,
            total_measure_m2: total_measure,
        })
    }

    /// Region identity.
    #[must_use]
    pub fn region(&self) -> &PayloadId {
        &self.region
    }

    /// Chart identity (for multi-chart atlas seam verification).
    #[must_use]
    pub fn chart_id(&self) -> &PayloadId {
        &self.chart_id
    }

    /// Moving or static scenario frame carrying this support patch.
    #[must_use]
    pub const fn frame(&self) -> FrameId {
        self.frame
    }

    /// Validated quadrature samples in local support coordinates.
    #[must_use]
    pub fn samples(&self) -> &[BoundaryPatchSample] {
        &self.samples
    }

    /// Total surface measure `[m^2]`.
    #[must_use]
    pub const fn total_measure_m2(&self) -> f64 {
        self.total_measure_m2
    }

    /// Evaluate the support sample geometry at physical time `time_s` in WORLD
    /// coordinates (rigidly transforming moving boundaries via `FrameTree::world_pose`).
    pub fn sample_world_at(
        &self,
        sample_idx: usize,
        frames: &FrameTree,
        time_s: f64,
    ) -> Result<BoundaryPatchSample, SpatialBcDiagnostic> {
        let s = self.samples.get(sample_idx).ok_or_else(|| SpatialBcDiagnostic {
            code: "spatial-support-index",
            expected_rank: None,
            expected_dims: None,
            frame: Some(ComponentFrame::NamedFrame(self.frame)),
            support_region: Some(self.region.as_str().to_owned()),
            measure_m2: Some(self.total_measure_m2),
            normal_convention: None,
            detail: format!(
                "sample index {sample_idx} out of range (len={})",
                self.samples.len()
            ),
            suggested_repair: "index within 0..support.samples().len()".to_owned(),
        })?;
        if !time_s.is_finite() {
            return Err(SpatialBcDiagnostic {
                code: "spatial-support-time",
                expected_rank: None,
                expected_dims: None,
                frame: Some(ComponentFrame::NamedFrame(self.frame)),
                support_region: Some(self.region.as_str().to_owned()),
                measure_m2: Some(self.total_measure_m2),
                normal_convention: None,
                detail: format!("support evaluation time_s must be finite, got {time_s}"),
                suggested_repair: "provide a finite physical evaluation time in seconds".to_owned(),
            });
        }
        if self.frame == WORLD {
            return Ok(*s);
        }
        let pose = frames.world_pose(self.frame, time_s).map_err(|e| SpatialBcDiagnostic {
            code: "spatial-support-frame",
            expected_rank: None,
            expected_dims: None,
            frame: Some(ComponentFrame::NamedFrame(self.frame)),
            support_region: Some(self.region.as_str().to_owned()),
            measure_m2: Some(self.total_measure_m2),
            normal_convention: None,
            detail: format!("failed to resolve moving support frame {:?} at t={time_s}: {e}", self.frame),
            suggested_repair: "register the support FrameId in FrameTree with a valid pose at time_s".to_owned(),
        })?;
        let p_w = pose
            .transform_point(Point::new(
                s.position_m[0],
                s.position_m[1],
                s.position_m[2],
            ))
            .map_err(|e| SpatialBcDiagnostic {
                code: "spatial-support-transform",
                expected_rank: None,
                expected_dims: None,
                frame: Some(ComponentFrame::NamedFrame(self.frame)),
                support_region: Some(self.region.as_str().to_owned()),
                measure_m2: Some(self.total_measure_m2),
                normal_convention: None,
                detail: format!("failed to transform support point: {e:?}"),
                suggested_repair: "ensure FrameTree motor is finite and normalized".to_owned(),
            })?;
        let q = Quat::from_rotor(&pose);
        let rot = |v: [f64; 3]| -> [f64; 3] {
            let r = q.rotate(Vec3::new(v[0], v[1], v[2]));
            [r.x, r.y, r.z]
        };
        Ok(BoundaryPatchSample {
            position_m: [p_w.x, p_w.y, p_w.z],
            outward_normal: rot(s.outward_normal),
            tangent_1: rot(s.tangent_1),
            tangent_2: rot(s.tangent_2),
            weight_measure_m2: s.weight_measure_m2,
            chart_u: s.chart_u,
            chart_v: s.chart_v,
        })
    }
}

/// Spatial profile representation for one scalar component on chart coordinates
/// `(u, v) in [-1, 1]^2`.
#[derive(Clone, Debug, PartialEq)]
pub enum ComponentProfile {
    /// Spatially uniform component value.
    Constant(f64),
    /// 1D Chebyshev polynomial expansion `sum_k c_k T_k(u)` on `u in [-1, 1]`.
    Chebyshev1D(Vec<f64>),
    /// 2D separable tensor-product Chebyshev expansion
    /// `sum_{i,j} c_{i*nv + j} T_i(u) T_j(v)` on `[-1, 1]^2`.
    Chebyshev2D {
        /// Number of `u` modes (`>= 1`).
        nu: usize,
        /// Number of `v` modes (`>= 1`).
        nv: usize,
        /// Row-major Chebyshev coefficients (`len == nu * nv`).
        coeffs: Vec<f64>,
    },
    /// Piecewise-linear profile defined on strictly ascending knots `u in [-1, 1]`.
    PiecewiseLinear1D {
        /// Strictly ascending `u` coordinates in `[-1, 1]` (`len >= 2`).
        knots_u: Vec<f64>,
        /// Component values at `knots_u` (`len == knots_u.len()`).
        values: Vec<f64>,
    },
}

impl ComponentProfile {
    /// Validate finiteness and bounds of the profile representation.
    pub fn validate(&self) -> Result<(), SpatialBcDiagnostic> {
        match self {
            Self::Constant(v) => {
                if !v.is_finite() {
                    return Err(malformed_profile("constant profile value must be finite"));
                }
            }
            Self::Chebyshev1D(c) => {
                if c.is_empty() || c.len() > MAX_PROFILE_TERMS || !c.iter().all(|v| v.is_finite()) {
                    return Err(malformed_profile(
                        "Chebyshev1D requires 1..=256 finite coefficients",
                    ));
                }
            }
            Self::Chebyshev2D { nu, nv, coeffs } => {
                if *nu == 0
                    || *nv == 0
                    || nu.saturating_mul(*nv) != coeffs.len()
                    || coeffs.len() > MAX_PROFILE_TERMS
                    || !coeffs.iter().all(|v| v.is_finite())
                {
                    return Err(malformed_profile(
                        "Chebyshev2D requires non-empty finite nu*nv <= 256 coefficients",
                    ));
                }
            }
            Self::PiecewiseLinear1D { knots_u, values } => {
                if knots_u.len() < 2
                    || knots_u.len() != values.len()
                    || knots_u.len() > MAX_PROFILE_TERMS
                {
                    return Err(malformed_profile(
                        "PiecewiseLinear1D requires matching 2..=256 knots and values",
                    ));
                }
                for (i, (&u, &v)) in knots_u.iter().zip(values.iter()).enumerate() {
                    if !(u.is_finite() && (-1.0..=1.0).contains(&u) && v.is_finite()) {
                        return Err(malformed_profile(
                            "PiecewiseLinear1D knots must lie in [-1, 1] and values must be finite",
                        ));
                    }
                    if i > 0 && u <= knots_u[i - 1] {
                        return Err(malformed_profile(
                            "PiecewiseLinear1D knots must be strictly increasing",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluate the profile at chart coordinates `(u, v) in [-1, 1]^2`.
    #[must_use]
    pub fn eval(&self, u: f64, v: f64) -> f64 {
        match self {
            Self::Constant(c) => *c,
            Self::Chebyshev1D(coeffs) => eval_chebyshev_1d(coeffs, u),
            Self::Chebyshev2D { nu, nv, coeffs } => {
                let mut sum = 0.0;
                for i in 0..*nu {
                    let ti = chebyshev_basis(i, u);
                    let row = &coeffs[i * *nv..(i + 1) * *nv];
                    sum += ti * eval_chebyshev_1d(row, v);
                }
                sum
            }
            Self::PiecewiseLinear1D { knots_u, values } => {
                if u <= knots_u[0] {
                    return values[0];
                }
                let last = knots_u.len() - 1;
                if u >= knots_u[last] {
                    return values[last];
                }
                let idx = knots_u
                    .partition_point(|&k| k <= u)
                    .saturating_sub(1)
                    .min(last - 1);
                let t = (u - knots_u[idx]) / (knots_u[idx + 1] - knots_u[idx]);
                values[idx] + t * (values[idx + 1] - values[idx])
            }
        }
    }

    /// Return a scaled copy of this profile (used by exact profile normalization).
    #[must_use]
    pub fn scaled(&self, factor: f64) -> Self {
        match self {
            Self::Constant(c) => Self::Constant(c * factor),
            Self::Chebyshev1D(c) => Self::Chebyshev1D(c.iter().map(|v| v * factor).collect()),
            Self::Chebyshev2D { nu, nv, coeffs } => Self::Chebyshev2D {
                nu: *nu,
                nv: *nv,
                coeffs: coeffs.iter().map(|v| v * factor).collect(),
            },
            Self::PiecewiseLinear1D { knots_u, values } => Self::PiecewiseLinear1D {
                knots_u: knots_u.clone(),
                values: values.iter().map(|v| v * factor).collect(),
            },
        }
    }
}

/// Dimensionless temporal modulation factor multiplying a spatial field.
#[derive(Clone, Debug, PartialEq)]
pub enum TimeModulation {
    /// Constant unit multiplier (`1.0` for all finite times).
    Static,
    /// Piecewise-linear dimensionless scale factor over strictly ascending times `[s]`.
    LinearTable {
        /// Strictly ascending times `[s]` (`len >= 2`).
        times_s: Vec<f64>,
        /// Dimensionless multipliers (`len == times_s.len()`).
        scales: Vec<f64>,
    },
}

impl TimeModulation {
    /// Validate modulation knots.
    pub fn validate(&self) -> Result<(), SpatialBcDiagnostic> {
        match self {
            Self::Static => Ok(()),
            Self::LinearTable { times_s, scales } => {
                if times_s.len() < 2
                    || times_s.len() != scales.len()
                    || times_s.len() > MAX_TIME_MODULATION_KNOTS
                {
                    return Err(malformed_profile(
                        "TimeModulation::LinearTable requires 2..=4096 matching times and scales",
                    ));
                }
                for (i, (&t, &s)) in times_s.iter().zip(scales.iter()).enumerate() {
                    if !(t.is_finite() && s.is_finite()) {
                        return Err(malformed_profile(
                            "TimeModulation::LinearTable times and scales must be finite",
                        ));
                    }
                    if i > 0 && t <= times_s[i - 1] {
                        return Err(malformed_profile(
                            "TimeModulation::LinearTable times must be strictly increasing",
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// Evaluate the modulation factor at `time_s`, refusing out-of-domain queries.
    pub fn eval(&self, time_s: f64) -> Result<f64, SpatialBcDiagnostic> {
        if !time_s.is_finite() {
            return Err(SpatialBcDiagnostic {
                code: "spatial-time-nonfinite",
                expected_rank: None,
                expected_dims: None,
                frame: None,
                support_region: None,
                measure_m2: None,
                normal_convention: None,
                detail: format!("evaluation time {time_s} is not finite"),
                suggested_repair: "supply a finite physical evaluation time in seconds".to_owned(),
            });
        }
        match self {
            Self::Static => Ok(1.0),
            Self::LinearTable { times_s, scales } => {
                let first = times_s[0];
                let last = times_s[times_s.len() - 1];
                if time_s < first || time_s > last {
                    return Err(SpatialBcDiagnostic {
                        code: "spatial-time-out-of-domain",
                        expected_rank: None,
                        expected_dims: None,
                        frame: None,
                        support_region: None,
                        measure_m2: None,
                        normal_convention: None,
                        detail: format!(
                            "time {time_s} s lies outside modulation table domain [{first}, {last}]"
                        ),
                        suggested_repair: "query inside the declared table window or extend the modulation table".to_owned(),
                    });
                }
                if time_s == last {
                    return Ok(scales[scales.len() - 1]);
                }
                let idx = times_s
                    .partition_point(|&k| k <= time_s)
                    .saturating_sub(1)
                    .min(times_s.len() - 2);
                let frac = (time_s - times_s[idx]) / (times_s[idx + 1] - times_s[idx]);
                Ok(scales[idx] + frac * (scales[idx + 1] - scales[idx]))
            }
        }
    }
}

/// Geometry-bound spatially varying boundary-condition field with explicit rank,
/// SI dimensions, component frame, parity, normal convention, and temporal modulation.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialBoundaryField {
    rank: SpatialValueRank,
    dims: Dims,
    component_frame: ComponentFrame,
    normal_convention: NormalConvention,
    orientation: OrientationParity,
    components: Vec<ComponentProfile>,
    modulation: TimeModulation,
}

impl SpatialBoundaryField {
    /// Construct and validate a [`SpatialBoundaryField`].
    pub fn new(
        rank: SpatialValueRank,
        dims: Dims,
        component_frame: ComponentFrame,
        normal_convention: NormalConvention,
        orientation: OrientationParity,
        components: Vec<ComponentProfile>,
        modulation: TimeModulation,
    ) -> Result<Self, SpatialBcDiagnostic> {
        if components.len() != rank.component_count() {
            return Err(SpatialBcDiagnostic {
                code: "spatial-rank-component-mismatch",
                expected_rank: Some(rank),
                expected_dims: Some(dims.0),
                frame: Some(component_frame),
                support_region: None,
                measure_m2: None,
                normal_convention: Some(normal_convention),
                detail: format!(
                    "rank {rank:?} requires {} components, got {}",
                    rank.component_count(),
                    components.len()
                ),
                suggested_repair: format!(
                    "supply exactly {} ComponentProfile entries matching rank {rank:?}",
                    rank.component_count()
                ),
            });
        }
        for c in &components {
            c.validate()?;
        }
        modulation.validate()?;
        Ok(Self {
            rank,
            dims,
            component_frame,
            normal_convention,
            orientation,
            components,
            modulation,
        })
    }

    /// Rank of this spatial field.
    #[must_use]
    pub const fn rank(&self) -> SpatialValueRank {
        self.rank
    }

    /// SI dimensional exponents.
    #[must_use]
    pub const fn dims(&self) -> Dims {
        self.dims
    }

    /// Frame in which components are expressed.
    #[must_use]
    pub const fn component_frame(&self) -> ComponentFrame {
        self.component_frame
    }

    /// Normal orientation convention.
    #[must_use]
    pub const fn normal_convention(&self) -> NormalConvention {
        self.normal_convention
    }

    /// Orientation parity under improper reflections.
    #[must_use]
    pub const fn orientation(&self) -> OrientationParity {
        self.orientation
    }

    /// Component profile slices.
    #[must_use]
    pub fn components(&self) -> &[ComponentProfile] {
        &self.components
    }

    /// Temporal modulation.
    #[must_use]
    pub fn modulation(&self) -> &TimeModulation {
        &self.modulation
    }

    /// Scale all component profiles by `factor` (must be finite and keep all coefficients finite).
    pub fn scaled(&self, factor: f64) -> Result<Self, SpatialBcDiagnostic> {
        if !factor.is_finite() {
            return Err(malformed_profile("scale factor must be finite"));
        }
        Self::new(
            self.rank,
            self.dims,
            self.component_frame,
            self.normal_convention,
            self.orientation,
            self.components.iter().map(|c| c.scaled(factor)).collect(),
            self.modulation.clone(),
        )
    }

    /// Encode this field into canonical deterministic binary wire bytes (`V1`).
    #[must_use]
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128);
        out.extend_from_slice(SPATIAL_BC_MAGIC);
        out.extend_from_slice(&SPATIAL_BC_WIRE_VERSION.to_le_bytes());
        out.push(self.rank.tag());
        for &e in &self.dims.0 {
            out.push(e as u8);
        }
        match self.component_frame {
            ComponentFrame::WorldCartesian => out.push(0),
            ComponentFrame::NamedFrame(id) => {
                out.push(1);
                out.extend_from_slice(&id.0.to_le_bytes());
            }
            ComponentFrame::SurfaceNormalTangent => out.push(2),
        }
        out.push(self.normal_convention.tag());
        out.push(match self.orientation {
            OrientationParity::Even => 0,
            OrientationParity::Odd => 1,
        });
        out.extend_from_slice(&(self.components.len() as u32).to_le_bytes());
        for c in &self.components {
            encode_profile(&mut out, c);
        }
        match &self.modulation {
            TimeModulation::Static => out.push(0),
            TimeModulation::LinearTable { times_s, scales } => {
                out.push(1);
                out.extend_from_slice(&(times_s.len() as u32).to_le_bytes());
                for &t in times_s {
                    out.extend_from_slice(&canonical_f64_bits(t).to_le_bytes());
                }
                for &s in scales {
                    out.extend_from_slice(&canonical_f64_bits(s).to_le_bytes());
                }
            }
        }
        out
    }

    /// Decode and validate a canonical wire payload created by [`Self::to_canonical_bytes`].
    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, SpatialBcDiagnostic> {
        let mut cur = ByteCursor::new(bytes);
        let magic = cur.read_bytes(8)?;
        if magic != SPATIAL_BC_MAGIC {
            return Err(malformed_wire("invalid spatial BC wire magic"));
        }
        let ver = cur.read_u16()?;
        if ver != SPATIAL_BC_WIRE_VERSION {
            return Err(malformed_wire("unsupported spatial BC wire version"));
        }
        let rank = SpatialValueRank::from_tag(cur.read_u8()?)
            .ok_or_else(|| malformed_wire("invalid spatial rank tag"))?;
        let mut exps = [0i8; 6];
        for slot in &mut exps {
            *slot = cur.read_u8()? as i8;
        }
        let dims = Dims(exps);
        let component_frame = match cur.read_u8()? {
            0 => ComponentFrame::WorldCartesian,
            1 => ComponentFrame::NamedFrame(FrameId(cur.read_u32()?)),
            2 => ComponentFrame::SurfaceNormalTangent,
            _ => return Err(malformed_wire("invalid component frame tag")),
        };
        let normal_convention = NormalConvention::from_tag(cur.read_u8()?)
            .ok_or_else(|| malformed_wire("invalid normal convention tag"))?;
        let orientation = match cur.read_u8()? {
            0 => OrientationParity::Even,
            1 => OrientationParity::Odd,
            _ => return Err(malformed_wire("invalid orientation parity tag")),
        };
        let comp_count = cur.read_u32()? as usize;
        if comp_count != rank.component_count() {
            return Err(malformed_wire("component count does not match rank"));
        }
        let mut components = Vec::with_capacity(comp_count);
        for _ in 0..comp_count {
            components.push(decode_profile(&mut cur)?);
        }
        let modulation = match cur.read_u8()? {
            0 => TimeModulation::Static,
            1 => {
                let n = cur.read_u32()? as usize;
                if !(2..=MAX_TIME_MODULATION_KNOTS).contains(&n) {
                    return Err(malformed_wire("modulation knot count out of bounds"));
                }
                let mut times_s = Vec::with_capacity(n);
                let mut scales = Vec::with_capacity(n);
                for _ in 0..n {
                    times_s.push(cur.read_f64()?);
                }
                for _ in 0..n {
                    scales.push(cur.read_f64()?);
                }
                TimeModulation::LinearTable { times_s, scales }
            }
            _ => return Err(malformed_wire("invalid time modulation tag")),
        };
        if !cur.is_eof() {
            return Err(malformed_wire("trailing bytes after spatial BC payload"));
        }
        Self::new(
            rank,
            dims,
            component_frame,
            normal_convention,
            orientation,
            components,
            modulation,
        )
    }

    /// Deterministic content hash of the canonical wire representation.
    #[must_use]
    pub fn content_hash(&self) -> ContentHash {
        fs_blake3::hash_bytes(&self.to_canonical_bytes())
    }
}

/// World-frame evaluated value at one boundary quadrature point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WorldSpatialValue {
    /// Scalar value at the sample point.
    Scalar(f64),
    /// 3D vector in WORLD Cartesian axes.
    Vector([f64; 3]),
    /// 3x3 tensor in WORLD Cartesian axes (row-major).
    Tensor([[f64; 3]; 3]),
}

/// Evaluated boundary field sample in WORLD coordinates alongside its oriented
/// world-frame normal and quadrature weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluatedBoundarySample {
    /// Sample point in WORLD coordinates `[m]`.
    pub world_position_m: [f64; 3],
    /// Oriented unit surface normal in WORLD coordinates (respecting `NormalConvention`).
    pub oriented_normal_world: [f64; 3],
    /// Positive surface measure weight `[m^2]`.
    pub weight_measure_m2: f64,
    /// Evaluated field value in WORLD coordinates.
    pub value: WorldSpatialValue,
}

impl EvaluatedBoundarySample {
    /// Project a vector field onto `oriented_normal_world`, or return the scalar
    /// value directly. Returns `None` for rank-2 tensors (use [`Self::contract_traction`]).
    #[must_use]
    pub fn normal_flux_density(&self) -> Option<f64> {
        match self.value {
            WorldSpatialValue::Scalar(s) => Some(s),
            WorldSpatialValue::Vector(v) => Some(vec3_dot(v, self.oriented_normal_world)),
            WorldSpatialValue::Tensor(_) => None,
        }
    }

    /// Contract a Cauchy stress tensor with `oriented_normal_world` (`t = sigma . n`),
    /// or return a traction vector directly. Returns `None` for scalar fields.
    #[must_use]
    pub fn contract_traction(&self) -> Option<[f64; 3]> {
        match self.value {
            WorldSpatialValue::Scalar(_) => None,
            WorldSpatialValue::Vector(v) => Some(v),
            WorldSpatialValue::Tensor(t) => {
                let n = self.oriented_normal_world;
                Some([
                    t[0][0] * n[0] + t[0][1] * n[1] + t[0][2] * n[2],
                    t[1][0] * n[0] + t[1][1] * n[1] + t[1][2] * n[2],
                    t[2][0] * n[0] + t[2][1] * n[1] + t[2][2] * n[2],
                ])
            }
        }
    }
}

/// Solver-facing admitted spatial boundary-condition token.
///
/// Can ONLY be constructed through [`admit_spatial_bc`], which checks the
/// `(Physics, BcKind)` rank/dimension/parity contract, validates the explicit
/// [`BoundarySupport`] geometry, and seals a deterministic provenance digest.
#[derive(Clone, Debug, PartialEq)]
pub struct AdmittedSpatialBcToken {
    physics: Physics,
    kind: BcKind,
    field: SpatialBoundaryField,
    support: BoundarySupport,
    digest: ContentHash,
}

impl AdmittedSpatialBcToken {
    /// Admitted physics domain.
    #[must_use]
    pub const fn physics(&self) -> Physics {
        self.physics
    }

    /// Admitted boundary-condition kind.
    #[must_use]
    pub const fn kind(&self) -> BcKind {
        self.kind
    }

    /// Validated spatial field.
    #[must_use]
    pub fn field(&self) -> &SpatialBoundaryField {
        &self.field
    }

    /// Validated geometry-bound boundary support.
    #[must_use]
    pub fn support(&self) -> &BoundarySupport {
        &self.support
    }

    /// Deterministic admission digest binding physics, kind, field, and support.
    #[must_use]
    pub const fn digest(&self) -> ContentHash {
        self.digest
    }

    /// Evaluate the admitted spatial BC across all support quadrature samples
    /// in WORLD coordinates at `time_s`, honoring cooperative cancellation checkpoints.
    pub fn evaluate_world_at(
        &self,
        frames: &FrameTree,
        time_s: f64,
        checkpoint: &mut impl FnMut() -> ControlFlow<()>,
    ) -> Result<Vec<EvaluatedBoundarySample>, SpatialBcDiagnostic> {
        evaluate_spatial_field_on_support(&self.field, &self.support, frames, time_s, checkpoint)
    }
}

/// Checked admission gate producing a solver-facing [`AdmittedSpatialBcToken`].
///
/// Refuses missing geometry (`support == None`), wrong rank, wrong SI dimensions,
/// wrong parity, or unsupported `(Physics, BcKind)` with a structured
/// [`SpatialBcDiagnostic`].
pub fn admit_spatial_bc(
    physics: Physics,
    kind: BcKind,
    field: SpatialBoundaryField,
    support: Option<BoundarySupport>,
) -> Result<AdmittedSpatialBcToken, SpatialBcDiagnostic> {
    let (allowed_ranks, expected_dims, require_even_parity) =
        spatial_contract_for(physics, kind).ok_or_else(|| SpatialBcDiagnostic {
            code: "spatial-bc-unsupported-pair",
            expected_rank: None,
            expected_dims: None,
            frame: Some(field.component_frame),
            support_region: support.as_ref().map(|s| s.region.as_str().to_owned()),
            measure_m2: support.as_ref().map(BoundarySupport::total_measure_m2),
            normal_convention: Some(field.normal_convention),
            detail: format!(
                "({physics:?}, {kind:?}) does not admit a geometry-bound pointwise spatial field (total-flow or no-value kinds are kept strictly distinct from pointwise spatial densities)"
            ),
            suggested_repair: "use a pointwise field kind (Dirichlet/Neumann/Traction/Robin/Flux) or bind total mass flow via MassFlowInlet + certify_profile_integral".to_owned(),
        })?;

    let support = support.ok_or_else(|| SpatialBcDiagnostic {
        code: "spatial-bc-geometry-required",
        expected_rank: Some(allowed_ranks[0]),
        expected_dims: Some(expected_dims.0),
        frame: Some(field.component_frame),
        support_region: None,
        measure_m2: None,
        normal_convention: Some(field.normal_convention),
        detail: "cannot admit or evaluate a spatial profile without an explicit BoundarySupport geometry".to_owned(),
        suggested_repair: "attach a validated BoundarySupport with surface measure and oriented normals".to_owned(),
    })?;

    if !allowed_ranks.contains(&field.rank) {
        return Err(SpatialBcDiagnostic {
            code: "spatial-bc-rank-mismatch",
            expected_rank: Some(allowed_ranks[0]),
            expected_dims: Some(expected_dims.0),
            frame: Some(field.component_frame),
            support_region: Some(support.region.as_str().to_owned()),
            measure_m2: Some(support.total_measure_m2),
            normal_convention: Some(field.normal_convention),
            detail: format!(
                "({physics:?}, {kind:?}) rejects rank {:?}; admitted ranks: {allowed_ranks:?}",
                field.rank
            ),
            suggested_repair: format!(
                "provide a spatial field with rank in {allowed_ranks:?} (no scalar laundering)"
            ),
        });
    }

    if field.dims != expected_dims {
        return Err(SpatialBcDiagnostic {
            code: "spatial-bc-dims-mismatch",
            expected_rank: Some(field.rank),
            expected_dims: Some(expected_dims.0),
            frame: Some(field.component_frame),
            support_region: Some(support.region.as_str().to_owned()),
            measure_m2: Some(support.total_measure_m2),
            normal_convention: Some(field.normal_convention),
            detail: format!(
                "({physics:?}, {kind:?}) requires SI dims {:?}, got {:?}",
                expected_dims.0, field.dims.0
            ),
            suggested_repair: format!(
                "convert the spatial profile to SI exponents {:?}",
                expected_dims.0
            ),
        });
    }

    if require_even_parity && field.orientation != OrientationParity::Even {
        return Err(SpatialBcDiagnostic {
            code: "spatial-bc-parity-mismatch",
            expected_rank: Some(field.rank),
            expected_dims: Some(expected_dims.0),
            frame: Some(field.component_frame),
            support_region: Some(support.region.as_str().to_owned()),
            measure_m2: Some(support.total_measure_m2),
            normal_convention: Some(field.normal_convention),
            detail: format!("({physics:?}, {kind:?}) requires OrientationParity::Even"),
            suggested_repair: "declare OrientationParity::Even on the spatial field".to_owned(),
        });
    }

    let mut digest_bytes = Vec::with_capacity(96);
    digest_bytes.extend_from_slice(b"fs-scenario:admitted-spatial-bc:v1:");
    digest_bytes.extend_from_slice(format!("{physics:?}:{kind:?}:").as_bytes());
    digest_bytes.extend_from_slice(field.content_hash().as_bytes());
    digest_bytes.extend_from_slice(support.region.as_str().as_bytes());
    digest_bytes.extend_from_slice(&canonical_f64_bits(support.total_measure_m2).to_le_bytes());
    let digest = fs_blake3::hash_bytes(&digest_bytes);

    Ok(AdmittedSpatialBcToken {
        physics,
        kind,
        field,
        support,
        digest,
    })
}

fn spatial_contract_for(
    physics: Physics,
    kind: BcKind,
) -> Option<(&'static [SpatialValueRank], Dims, bool)> {
    const VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);
    const PRESSURE: Dims = Dims([-1, 1, -2, 0, 0, 0]);
    const TEMPERATURE: Dims = Dims([0, 0, 0, 1, 0, 0]);
    const HEAT_FLUX: Dims = Dims([0, 1, -3, 0, 0, 0]);
    const HTC: Dims = Dims([0, 1, -3, -1, 0, 0]);
    const DISPLACEMENT: Dims = Dims([1, 0, 0, 0, 0, 0]);
    const FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);
    const MAG_FLUX: Dims = Dims([0, 1, -2, 0, -1, 0]);
    const ELEC_POT: Dims = Dims([2, 1, -3, 0, -1, 0]);
    const CURR_DENS: Dims = Dims([-2, 0, 0, 0, 1, 0]);

    const SCALAR_ONLY: &[SpatialValueRank] = &[SpatialValueRank::Scalar];
    const VECTOR_ONLY: &[SpatialValueRank] = &[SpatialValueRank::Vector];
    const SCALAR_OR_VECTOR: &[SpatialValueRank] =
        &[SpatialValueRank::Scalar, SpatialValueRank::Vector];
    const VECTOR_OR_TENSOR: &[SpatialValueRank] =
        &[SpatialValueRank::Vector, SpatialValueRank::Tensor];

    match (physics, kind) {
        (Physics::IncompressibleFlow, BcKind::Dirichlet | BcKind::Neumann) => {
            Some((VECTOR_ONLY, VELOCITY, true))
        }
        (Physics::IncompressibleFlow, BcKind::PressureOutlet) => {
            Some((SCALAR_ONLY, PRESSURE, true))
        }
        (Physics::IncompressibleFlow, BcKind::Traction) => {
            Some((VECTOR_OR_TENSOR, PRESSURE, true))
        }
        (Physics::Thermal, BcKind::Dirichlet) => Some((SCALAR_ONLY, TEMPERATURE, true)),
        (Physics::Thermal, BcKind::Neumann) => Some((SCALAR_OR_VECTOR, HEAT_FLUX, true)),
        (Physics::Thermal, BcKind::Robin) => Some((SCALAR_ONLY, HTC, true)),
        (Physics::Elasticity | Physics::Contact, BcKind::Dirichlet) => {
            Some((VECTOR_ONLY, DISPLACEMENT, true))
        }
        (Physics::Elasticity | Physics::Contact, BcKind::Traction | BcKind::Neumann) => {
            Some((VECTOR_OR_TENSOR, PRESSURE, true))
        }
        (Physics::RigidBody, BcKind::Dirichlet) => Some((VECTOR_ONLY, DISPLACEMENT, true)),
        (Physics::RigidBody, BcKind::Neumann) => Some((VECTOR_ONLY, FORCE, true)),
        (Physics::RigidBody, BcKind::Traction) => Some((VECTOR_OR_TENSOR, PRESSURE, true)),
        (Physics::Magnetics, BcKind::NormalMagneticFluxDensity) => {
            Some((SCALAR_ONLY, MAG_FLUX, false))
        }
        (Physics::Electrics, BcKind::ElectricPotential) => Some((SCALAR_ONLY, ELEC_POT, true)),
        (Physics::Electrics, BcKind::NormalCurrentDensity) => {
            Some((SCALAR_OR_VECTOR, CURR_DENS, true))
        }
        _ => None,
    }
}

/// Evaluate a [`SpatialBoundaryField`] on a [`BoundarySupport`] at physical time
/// `time_s`, transforming components from [`ComponentFrame`] into WORLD Cartesian
/// coordinates and applying moving-boundary frame transforms.
pub fn evaluate_spatial_field_on_support(
    field: &SpatialBoundaryField,
    support: &BoundarySupport,
    frames: &FrameTree,
    time_s: f64,
    checkpoint: &mut impl FnMut() -> ControlFlow<()>,
) -> Result<Vec<EvaluatedBoundarySample>, SpatialBcDiagnostic> {
    if checkpoint().is_break() {
        return Err(cancelled_diag(support));
    }
    let scale_t = field.modulation.eval(time_s)?;

    // Resolve optional component-frame rotation matrix once per evaluation.
    let frame_rot = match field.component_frame {
        ComponentFrame::WorldCartesian | ComponentFrame::SurfaceNormalTangent => None,
        ComponentFrame::NamedFrame(fid) => {
            let pose = frames.world_pose(fid, time_s).map_err(|e| SpatialBcDiagnostic {
                code: "spatial-component-frame",
                expected_rank: Some(field.rank),
                expected_dims: Some(field.dims.0),
                frame: Some(field.component_frame),
                support_region: Some(support.region.as_str().to_owned()),
                measure_m2: Some(support.total_measure_m2),
                normal_convention: Some(field.normal_convention),
                detail: format!("failed to resolve component frame {fid:?} at t={time_s}: {e}"),
                suggested_repair: "register the component FrameId in FrameTree".to_owned(),
            })?;
            Some(rotation_matrix_from_quat(Quat::from_rotor(&pose)))
        }
    };

    let sign_n = field.normal_convention.sign_vs_outward();
    let mut out = Vec::with_capacity(support.samples.len());
    for i in 0..support.samples.len() {
        if checkpoint().is_break() {
            return Err(cancelled_diag(support));
        }
        let ws = support.sample_world_at(i, frames, time_s)?;
        let oriented_n = vec3_scale(ws.outward_normal, sign_n);
        // Flip tangent_2 alongside oriented_n when InwardUnit is chosen so the local
        // triad `(oriented_n, tangent_1, oriented_t2)` remains a proper right-handed SO(3) basis.
        let oriented_t2 = vec3_scale(ws.tangent_2, sign_n);
        let raw: Vec<f64> = field
            .components
            .iter()
            .map(|c| c.eval(ws.chart_u, ws.chart_v) * scale_t)
            .collect();
        if !raw.iter().all(|v| v.is_finite()) {
            return Err(malformed_profile(
                "evaluated spatial profile produced a non-finite value",
            ));
        }
        let value = match field.rank {
            SpatialValueRank::Scalar => WorldSpatialValue::Scalar(raw[0]),
            SpatialValueRank::Vector => {
                let v = [raw[0], raw[1], raw[2]];
                let v_w = match field.component_frame {
                    ComponentFrame::WorldCartesian => v,
                    ComponentFrame::NamedFrame(_) => {
                        let r = frame_rot.expect("resolved frame rotation");
                        mat3_mul_vec3(r, v)
                    }
                    ComponentFrame::SurfaceNormalTangent => {
                        let basis = [oriented_n, ws.tangent_1, oriented_t2];
                        [
                            basis[0][0] * v[0] + basis[1][0] * v[1] + basis[2][0] * v[2],
                            basis[0][1] * v[0] + basis[1][1] * v[1] + basis[2][1] * v[2],
                            basis[0][2] * v[0] + basis[1][2] * v[1] + basis[2][2] * v[2],
                        ]
                    }
                };
                WorldSpatialValue::Vector(v_w)
            }
            SpatialValueRank::Tensor => {
                let local = [
                    [raw[0], raw[1], raw[2]],
                    [raw[3], raw[4], raw[5]],
                    [raw[6], raw[7], raw[8]],
                ];
                let t_w = match field.component_frame {
                    ComponentFrame::WorldCartesian => local,
                    ComponentFrame::NamedFrame(_) => {
                        let r = frame_rot.expect("resolved frame rotation");
                        mat3_conjugate(r, local)
                    }
                    ComponentFrame::SurfaceNormalTangent => {
                        // Columns of R are right-handed orthonormal [oriented_n, tangent_1, oriented_t2].
                        let r = [
                            [oriented_n[0], ws.tangent_1[0], oriented_t2[0]],
                            [oriented_n[1], ws.tangent_1[1], oriented_t2[1]],
                            [oriented_n[2], ws.tangent_1[2], oriented_t2[2]],
                        ];
                        mat3_conjugate(r, local)
                    }
                };
                WorldSpatialValue::Tensor(t_w)
            }
        };
        out.push(EvaluatedBoundarySample {
            world_position_m: ws.position_m,
            oriented_normal_world: oriented_n,
            weight_measure_m2: ws.weight_measure_m2,
            value,
        });
    }
    Ok(out)
}

/// Certificate proving that a geometry-bound spatial flux profile integrates to
/// a declared surface total over its explicit [`BoundarySupport`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProfileIntegralCertificate {
    /// Support region name.
    pub region: String,
    /// Total surface measure `[m^2]`.
    pub support_measure_m2: f64,
    /// Normal orientation convention applied during integration.
    pub normal_convention: NormalConvention,
    /// Observed integrated normal flux `int (f . n) dA` (or `int f dA` for scalar).
    pub observed_integral: f64,
    /// Declared target total against which the integral was checked.
    pub declared_total: f64,
    /// Relative discrepancy `|obs - decl| / max(|decl|, 1e-15)`.
    pub relative_residual: f64,
    /// Deterministic certificate digest.
    pub digest: ContentHash,
}

/// Certify that the normal-flux integral of `token` over its [`BoundarySupport`]
/// at `time_s` matches `declared_total` (with optional constant density multiplier
/// `density_scale`, e.g., `rho` `[kg/m^3]` when relating velocity `[m/s]` to total
/// mass flow `[kg/s]`) within `rel_tol`.
pub fn certify_profile_integral(
    token: &AdmittedSpatialBcToken,
    frames: &FrameTree,
    time_s: f64,
    density_scale: f64,
    declared_total: f64,
    rel_tol: f64,
    checkpoint: &mut impl FnMut() -> ControlFlow<()>,
) -> Result<ProfileIntegralCertificate, SpatialBcDiagnostic> {
    if !(density_scale.is_finite()
        && density_scale > 0.0
        && declared_total.is_finite()
        && rel_tol.is_finite()
        && rel_tol >= 0.0)
    {
        return Err(malformed_profile(
            "density_scale (>0), declared_total, and rel_tol (>=0) must be finite",
        ));
    }
    let samples = token.evaluate_world_at(frames, time_s, checkpoint)?;
    let mut integral = 0.0;
    for s in &samples {
        let Some(flux) = s.normal_flux_density() else {
            return Err(SpatialBcDiagnostic {
                code: "spatial-integral-tensor-unsupported",
                expected_rank: Some(SpatialValueRank::Vector),
                expected_dims: Some(token.field.dims.0),
                frame: Some(token.field.component_frame),
                support_region: Some(token.support.region.as_str().to_owned()),
                measure_m2: Some(token.support.total_measure_m2),
                normal_convention: Some(token.field.normal_convention),
                detail: "scalar flux-integral certification applies to Scalar or Vector fields, not rank-2 Tensor fields".to_owned(),
                suggested_repair: "contract the tensor into a traction vector before integrating".to_owned(),
            });
        };
        integral += density_scale * flux * s.weight_measure_m2;
    }
    if !integral.is_finite() {
        return Err(malformed_profile("surface integral overflowed to non-finite"));
    }
    let denom = declared_total.abs().max(1.0e-15);
    let rel_res = (integral - declared_total).abs() / denom;
    if rel_res > rel_tol {
        let suggested_scale = if integral.abs() > 1.0e-15 {
            format!(
                "rescale profile by {:.6e} via normalize_profile_to_total",
                declared_total / integral
            )
        } else {
            "supply a profile with non-zero normal flux integral".to_owned()
        };
        return Err(SpatialBcDiagnostic {
            code: "spatial-profile-integral-mismatch",
            expected_rank: Some(token.field.rank),
            expected_dims: Some(token.field.dims.0),
            frame: Some(token.field.component_frame),
            support_region: Some(token.support.region.as_str().to_owned()),
            measure_m2: Some(token.support.total_measure_m2),
            normal_convention: Some(token.field.normal_convention),
            detail: format!(
                "integrated surface flux {integral:.6e} disagrees with declared total {declared_total:.6e} (rel_res={rel_res:.3e} > tol={rel_tol:.3e})"
            ),
            suggested_repair: suggested_scale,
        });
    }
    let mut bytes = Vec::with_capacity(64);
    bytes.extend_from_slice(b"fs-scenario:profile-integral-cert:v1:");
    bytes.extend_from_slice(token.digest.as_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(integral).to_le_bytes());
    bytes.extend_from_slice(&canonical_f64_bits(declared_total).to_le_bytes());
    Ok(ProfileIntegralCertificate {
        region: token.support.region.as_str().to_owned(),
        support_measure_m2: token.support.total_measure_m2,
        normal_convention: token.field.normal_convention,
        observed_integral: integral,
        declared_total,
        relative_residual: rel_res,
        digest: fs_blake3::hash_bytes(&bytes),
    })
}

/// Rescale a geometry-bound spatial profile so its normal-flux integral matches
/// `declared_total` exactly, returning the newly admitted token, scale factor,
/// and certified [`ProfileIntegralCertificate`].
pub fn normalize_profile_to_total(
    token: &AdmittedSpatialBcToken,
    frames: &FrameTree,
    time_s: f64,
    density_scale: f64,
    declared_total: f64,
    checkpoint: &mut impl FnMut() -> ControlFlow<()>,
) -> Result<(AdmittedSpatialBcToken, f64, ProfileIntegralCertificate), SpatialBcDiagnostic> {
    if !(density_scale.is_finite() && density_scale > 0.0 && declared_total.is_finite()) {
        return Err(malformed_profile(
            "density_scale (>0) and declared_total must be finite",
        ));
    }
    let samples = token.evaluate_world_at(frames, time_s, checkpoint)?;
    let mut raw_integral = 0.0;
    for s in &samples {
        let flux = s.normal_flux_density().ok_or_else(|| {
            malformed_profile("cannot normalize a rank-2 tensor to a scalar flux total")
        })?;
        raw_integral += density_scale * flux * s.weight_measure_m2;
    }
    if raw_integral.abs() <= 1.0e-15 {
        return Err(SpatialBcDiagnostic {
            code: "spatial-profile-zero-integral",
            expected_rank: Some(token.field.rank),
            expected_dims: Some(token.field.dims.0),
            frame: Some(token.field.component_frame),
            support_region: Some(token.support.region.as_str().to_owned()),
            measure_m2: Some(token.support.total_measure_m2),
            normal_convention: Some(token.field.normal_convention),
            detail: "cannot normalize a spatial profile whose normal-flux integral is zero".to_owned(),
            suggested_repair: "provide a profile with a non-zero normal component over the support".to_owned(),
        });
    }
    let factor = declared_total / raw_integral;
    let scaled_field = token.field.scaled(factor)?;
    let normalized = admit_spatial_bc(
        token.physics,
        token.kind,
        scaled_field,
        Some(token.support.clone()),
    )?;
    let cert = certify_profile_integral(
        &normalized,
        frames,
        time_s,
        density_scale,
        declared_total,
        1.0e-11,
        checkpoint,
    )?;
    Ok((normalized, factor, cert))
}

/// Pair of matching sample indices on two adjacent boundary charts that share
/// a physical seam point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChartSeamPair {
    /// Sample index in chart A's [`BoundarySupport`].
    pub sample_a: usize,
    /// Sample index in chart B's [`BoundarySupport`].
    pub sample_b: usize,
}

/// Receipt emitted by [`verify_chart_seam_consistency`].
#[derive(Clone, Debug, PartialEq)]
pub struct ChartSeamReceipt {
    /// Maximum physical position mismatch across seam pairs `[m]`.
    pub max_position_gap_m: f64,
    /// Maximum WORLD-frame field component discrepancy across seam pairs.
    pub max_field_discrepancy: f64,
    /// Number of seam pairs verified.
    pub verified_pairs: usize,
}

/// Verify that two adjacent chart representations (`token_a`, `token_b`) agree
/// in WORLD coordinates across every declared [`ChartSeamPair`] within
/// `position_tol_m` and `field_tol`.
pub fn verify_chart_seam_consistency(
    token_a: &AdmittedSpatialBcToken,
    token_b: &AdmittedSpatialBcToken,
    seam_pairs: &[ChartSeamPair],
    frames: &FrameTree,
    time_s: f64,
    position_tol_m: f64,
    field_tol: f64,
    checkpoint: &mut impl FnMut() -> ControlFlow<()>,
) -> Result<ChartSeamReceipt, SpatialBcDiagnostic> {
    if !(position_tol_m.is_finite()
        && position_tol_m >= 0.0
        && field_tol.is_finite()
        && field_tol >= 0.0)
    {
        return Err(malformed_profile(
            "seam position_tol_m and field_tol must be finite and >= 0",
        ));
    }
    if token_a.field.rank != token_b.field.rank || token_a.field.dims != token_b.field.dims {
        return Err(SpatialBcDiagnostic {
            code: "spatial-seam-incompatible-fields",
            expected_rank: Some(token_a.field.rank),
            expected_dims: Some(token_a.field.dims.0),
            frame: Some(token_a.field.component_frame),
            support_region: Some(token_a.support.region.as_str().to_owned()),
            measure_m2: Some(token_a.support.total_measure_m2),
            normal_convention: Some(token_a.field.normal_convention),
            detail: "adjacent chart patches carry mismatched spatial rank or SI dimensions".to_owned(),
            suggested_repair: "align rank and dimensions across all charts in the boundary atlas".to_owned(),
        });
    }
    let eval_a = token_a.evaluate_world_at(frames, time_s, checkpoint)?;
    let eval_b = token_b.evaluate_world_at(frames, time_s, checkpoint)?;
    let mut max_pos = 0.0_f64;
    let mut max_val = 0.0_f64;
    for (idx, pair) in seam_pairs.iter().enumerate() {
        if checkpoint().is_break() {
            return Err(cancelled_diag(&token_a.support));
        }
        let sa = eval_a.get(pair.sample_a).ok_or_else(|| {
            malformed_profile("seam sample_a index out of bounds")
        })?;
        let sb = eval_b.get(pair.sample_b).ok_or_else(|| {
            malformed_profile("seam sample_b index out of bounds")
        })?;
        let dp = vec3_norm(vec3_sub(sa.world_position_m, sb.world_position_m));
        if dp > max_pos {
            max_pos = dp;
        }
        if dp > position_tol_m {
            return Err(SpatialBcDiagnostic {
                code: "spatial-seam-geometry-gap",
                expected_rank: Some(token_a.field.rank),
                expected_dims: Some(token_a.field.dims.0),
                frame: Some(token_a.field.component_frame),
                support_region: Some(token_a.support.region.as_str().to_owned()),
                measure_m2: Some(token_a.support.total_measure_m2),
                normal_convention: Some(token_a.field.normal_convention),
                detail: format!(
                    "seam pair {idx} physical gap {dp:.3e} m exceeds tolerance {position_tol_m:.3e} m"
                ),
                suggested_repair: "align adjacent chart boundary nodes and moving frames".to_owned(),
            });
        }
        let dv = world_value_l_inf_diff(sa.value, sb.value);
        if dv > max_val {
            max_val = dv;
        }
        if dv > field_tol {
            return Err(SpatialBcDiagnostic {
                code: "spatial-seam-field-discontinuity",
                expected_rank: Some(token_a.field.rank),
                expected_dims: Some(token_a.field.dims.0),
                frame: Some(token_a.field.component_frame),
                support_region: Some(token_a.support.region.as_str().to_owned()),
                measure_m2: Some(token_a.support.total_measure_m2),
                normal_convention: Some(token_a.field.normal_convention),
                detail: format!(
                    "seam pair {idx} WORLD field discrepancy {dv:.3e} exceeds tolerance {field_tol:.3e}"
                ),
                suggested_repair: "reconcile chart basis orientation or seam profile values across patches".to_owned(),
            });
        }
    }
    Ok(ChartSeamReceipt {
        max_position_gap_m: max_pos,
        max_field_discrepancy: max_val,
        verified_pairs: seam_pairs.len(),
    })
}

/// Receipt emitted by [`conservative_transfer_to_support`] documenting exact
/// integral conservation across restriction, prolongation, or remeshing.
#[derive(Clone, Debug, PartialEq)]
pub struct ConservativeTransferReceipt {
    /// Total measure of source discretization `[m^2]`.
    pub source_measure_m2: f64,
    /// Total measure of target discretization `[m^2]`.
    pub target_measure_m2: f64,
    /// Componentwise integrated source field `int_{src} f dA`.
    pub source_integral: Vec<f64>,
    /// Componentwise integrated target field `int_{dst} f_dst dA`.
    pub target_integral: Vec<f64>,
    /// Maximum absolute componentwise conservation residual `|I_dst - I_src|`.
    pub max_conservation_residual: f64,
    /// Deterministic transfer digest.
    pub digest: ContentHash,
}

/// Conservatively transfer (restrict, prolong, or remesh) a WORLD-evaluated
/// spatial boundary field from `source_token` onto `target_support` at `time_s`.
///
/// Refuses when `source_measure_m2` and `target_measure_m2` disagree beyond
/// `measure_rel_tol`. Applies exact area-weighted global conservation projection
/// so the componentwise surface integral `int f dA` is preserved to floating-point
/// precision across coarse/fine or remeshed discretizations.
pub fn conservative_transfer_to_support(
    source_token: &AdmittedSpatialBcToken,
    target_support: &BoundarySupport,
    frames: &FrameTree,
    time_s: f64,
    measure_rel_tol: f64,
    checkpoint: &mut impl FnMut() -> ControlFlow<()>,
) -> Result<(Vec<EvaluatedBoundarySample>, ConservativeTransferReceipt), SpatialBcDiagnostic> {
    let src_m = source_token.support.total_measure_m2;
    let dst_m = target_support.total_measure_m2;
    let rel_m = (dst_m - src_m).abs() / src_m.max(1.0e-15);
    if !measure_rel_tol.is_finite() || measure_rel_tol < 0.0 || rel_m > measure_rel_tol {
        return Err(SpatialBcDiagnostic {
            code: "spatial-transfer-measure-mismatch",
            expected_rank: Some(source_token.field.rank),
            expected_dims: Some(source_token.field.dims.0),
            frame: Some(source_token.field.component_frame),
            support_region: Some(target_support.region.as_str().to_owned()),
            measure_m2: Some(dst_m),
            normal_convention: Some(source_token.field.normal_convention),
            detail: format!(
                "source measure {src_m:.6e} m^2 and target measure {dst_m:.6e} m^2 differ by rel={rel_m:.3e} > tol={measure_rel_tol:.3e}"
            ),
            suggested_repair: "ensure remeshed/refined target support preserves the boundary surface measure".to_owned(),
        });
    }

    let src_eval = source_token.evaluate_world_at(frames, time_s, checkpoint)?;
    let ncomp = source_token.field.rank.component_count();
    let mut src_integral = vec![0.0; ncomp];
    for s in &src_eval {
        let vals = world_value_as_vec(s.value);
        for k in 0..ncomp {
            src_integral[k] += vals[k] * s.weight_measure_m2;
        }
    }

    // Step 1: Inverse-distance / nearest-sample geometric transfer onto target samples.
    let sign_n = source_token.field.normal_convention.sign_vs_outward();
    let mut raw_dst: Vec<(BoundaryPatchSample, Vec<f64>)> =
        Vec::with_capacity(target_support.samples.len());
    let mut raw_dst_integral = vec![0.0; ncomp];

    for j in 0..target_support.samples.len() {
        if checkpoint().is_break() {
            return Err(cancelled_diag(target_support));
        }
        let wt = target_support.sample_world_at(j, frames, time_s)?;
        // Evaluate via exact nearest source sample (or average of exact ties).
        let mut best_d2 = f64::INFINITY;
        for s in &src_eval {
            let d = vec3_sub(wt.position_m, s.world_position_m);
            let d2 = vec3_dot(d, d);
            if !d2.is_finite() {
                return Err(malformed_profile(
                    "non-finite squared distance between source and target support samples",
                ));
            }
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        if !best_d2.is_finite() {
            return Err(malformed_profile(
                "unable to find a finite nearest source sample during conservative transfer",
            ));
        }
        let mut accum = vec![0.0; ncomp];
        let mut wsum = 0.0;
        let tie_tol = best_d2 + 1.0e-18;
        for s in &src_eval {
            let d = vec3_sub(wt.position_m, s.world_position_m);
            let d2 = vec3_dot(d, d);
            if d2 <= tie_tol {
                let vals = world_value_as_vec(s.value);
                for k in 0..ncomp {
                    accum[k] += vals[k] * s.weight_measure_m2;
                }
                wsum += s.weight_measure_m2;
            }
        }
        if !(wsum.is_finite() && wsum > 0.0) {
            return Err(malformed_profile(
                "conservative transfer encountered non-positive or non-finite tie weight sum",
            ));
        }
        for val in &mut accum {
            *val /= wsum;
            if !val.is_finite() {
                return Err(malformed_profile(
                    "conservative transfer produced non-finite interpolated sample value",
                ));
            }
        }
        for k in 0..ncomp {
            raw_dst_integral[k] += accum[k] * wt.weight_measure_m2;
        }
        raw_dst.push((wt, accum));
    }

    // Step 2: Area-weighted conservative defect redistribution so
    // `sum_j w_j * f_dst[j] == sum_i w_i * f_src[i]` componentwise.
    let mut correction = vec![0.0; ncomp];
    for k in 0..ncomp {
        correction[k] = (src_integral[k] - raw_dst_integral[k]) / dst_m;
    }

    let mut dst_eval = Vec::with_capacity(raw_dst.len());
    let mut dst_integral = vec![0.0; ncomp];
    for (wt, mut vals) in raw_dst {
        for k in 0..ncomp {
            vals[k] += correction[k];
            dst_integral[k] += vals[k] * wt.weight_measure_m2;
        }
        dst_eval.push(EvaluatedBoundarySample {
            world_position_m: wt.position_m,
            oriented_normal_world: vec3_scale(wt.outward_normal, sign_n),
            weight_measure_m2: wt.weight_measure_m2,
            value: world_value_from_slice(source_token.field.rank, &vals),
        });
    }

    let mut max_res = 0.0_f64;
    for k in 0..ncomp {
        let r = (dst_integral[k] - src_integral[k]).abs();
        if r > max_res {
            max_res = r;
        }
    }

    let mut dbytes = Vec::with_capacity(64);
    dbytes.extend_from_slice(b"fs-scenario:conservative-transfer:v1:");
    dbytes.extend_from_slice(source_token.digest.as_bytes());
    dbytes.extend_from_slice(&canonical_f64_bits(dst_m).to_le_bytes());
    dbytes.extend_from_slice(&canonical_f64_bits(max_res).to_le_bytes());

    Ok((
        dst_eval,
        ConservativeTransferReceipt {
            source_measure_m2: src_m,
            target_measure_m2: dst_m,
            source_integral: src_integral,
            target_integral: dst_integral,
            max_conservation_residual: max_res,
            digest: fs_blake3::hash_bytes(&dbytes),
        },
    ))
}

// ---------------------------------------------------------------------------
// Internal deterministic math & wire helpers
// ---------------------------------------------------------------------------

fn malformed_profile(detail: &str) -> SpatialBcDiagnostic {
    SpatialBcDiagnostic {
        code: "spatial-profile-malformed",
        expected_rank: None,
        expected_dims: None,
        frame: None,
        support_region: None,
        measure_m2: None,
        normal_convention: None,
        detail: detail.to_owned(),
        suggested_repair: "provide finite, bounded spatial profile parameters".to_owned(),
    }
}

fn malformed_wire(detail: &str) -> SpatialBcDiagnostic {
    SpatialBcDiagnostic {
        code: "spatial-wire-malformed",
        expected_rank: None,
        expected_dims: None,
        frame: None,
        support_region: None,
        measure_m2: None,
        normal_convention: None,
        detail: detail.to_owned(),
        suggested_repair: "encode with SpatialBoundaryField::to_canonical_bytes".to_owned(),
    }
}

fn cancelled_diag(support: &BoundarySupport) -> SpatialBcDiagnostic {
    SpatialBcDiagnostic {
        code: "spatial-cancelled",
        expected_rank: None,
        expected_dims: None,
        frame: Some(ComponentFrame::NamedFrame(support.frame)),
        support_region: Some(support.region.as_str().to_owned()),
        measure_m2: Some(support.total_measure_m2),
        normal_convention: None,
        detail: "spatial boundary operation cancelled at checkpoint".to_owned(),
        suggested_repair: "re-run with an active budget/cancellation scope".to_owned(),
    }
}

fn eval_chebyshev_1d(coeffs: &[f64], x: f64) -> f64 {
    // Clenshaw recurrence (exact, deterministic, zero `.mul_add`).
    let mut b_k1 = 0.0;
    let mut b_k2 = 0.0;
    for &c in coeffs.iter().skip(1).rev() {
        let b_k = c + 2.0 * x * b_k1 - b_k2;
        b_k2 = b_k1;
        b_k1 = b_k;
    }
    coeffs[0] + x * b_k1 - b_k2
}

fn chebyshev_basis(n: usize, x: f64) -> f64 {
    match n {
        0 => 1.0,
        1 => x,
        _ => {
            let mut t0 = 1.0;
            let mut t1 = x;
            for _ in 2..=n {
                let t2 = 2.0 * x * t1 - t0;
                t0 = t1;
                t1 = t2;
            }
            t1
        }
    }
}

fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 { 0.0_f64.to_bits() } else { v.to_bits() }
}

fn encode_profile(out: &mut Vec<u8>, p: &ComponentProfile) {
    match p {
        ComponentProfile::Constant(v) => {
            out.push(0);
            out.extend_from_slice(&canonical_f64_bits(*v).to_le_bytes());
        }
        ComponentProfile::Chebyshev1D(c) => {
            out.push(1);
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
            for &v in c {
                out.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
            }
        }
        ComponentProfile::Chebyshev2D { nu, nv, coeffs } => {
            out.push(2);
            out.extend_from_slice(&(*nu as u32).to_le_bytes());
            out.extend_from_slice(&(*nv as u32).to_le_bytes());
            for &v in coeffs {
                out.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
            }
        }
        ComponentProfile::PiecewiseLinear1D { knots_u, values } => {
            out.push(3);
            out.extend_from_slice(&(knots_u.len() as u32).to_le_bytes());
            for &u in knots_u {
                out.extend_from_slice(&canonical_f64_bits(u).to_le_bytes());
            }
            for &v in values {
                out.extend_from_slice(&canonical_f64_bits(v).to_le_bytes());
            }
        }
    }
}

fn decode_profile(cur: &mut ByteCursor<'_>) -> Result<ComponentProfile, SpatialBcDiagnostic> {
    match cur.read_u8()? {
        0 => Ok(ComponentProfile::Constant(cur.read_f64()?)),
        1 => {
            let n = cur.read_u32()? as usize;
            if !(1..=MAX_PROFILE_TERMS).contains(&n) {
                return Err(malformed_wire("Chebyshev1D length out of bounds"));
            }
            let mut c = Vec::with_capacity(n);
            for _ in 0..n {
                c.push(cur.read_f64()?);
            }
            Ok(ComponentProfile::Chebyshev1D(c))
        }
        2 => {
            let nu = cur.read_u32()? as usize;
            let nv = cur.read_u32()? as usize;
            let n = nu.saturating_mul(nv);
            if nu == 0 || nv == 0 || n > MAX_PROFILE_TERMS {
                return Err(malformed_wire("Chebyshev2D dimensions out of bounds"));
            }
            let mut coeffs = Vec::with_capacity(n);
            for _ in 0..n {
                coeffs.push(cur.read_f64()?);
            }
            Ok(ComponentProfile::Chebyshev2D { nu, nv, coeffs })
        }
        3 => {
            let n = cur.read_u32()? as usize;
            if !(2..=MAX_PROFILE_TERMS).contains(&n) {
                return Err(malformed_wire("PiecewiseLinear1D length out of bounds"));
            }
            let mut knots_u = Vec::with_capacity(n);
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                knots_u.push(cur.read_f64()?);
            }
            for _ in 0..n {
                values.push(cur.read_f64()?);
            }
            Ok(ComponentProfile::PiecewiseLinear1D { knots_u, values })
        }
        _ => Err(malformed_wire("unknown ComponentProfile tag")),
    }
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn is_eof(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], SpatialBcDiagnostic> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| malformed_wire("byte cursor overflow"))?;
        if end > self.bytes.len() {
            return Err(malformed_wire("unexpected EOF in spatial BC wire bytes"));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, SpatialBcDiagnostic> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, SpatialBcDiagnostic> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, SpatialBcDiagnostic> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, SpatialBcDiagnostic> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn world_value_as_vec(v: WorldSpatialValue) -> Vec<f64> {
    match v {
        WorldSpatialValue::Scalar(s) => vec![s],
        WorldSpatialValue::Vector(a) => vec![a[0], a[1], a[2]],
        WorldSpatialValue::Tensor(t) => vec![
            t[0][0], t[0][1], t[0][2], t[1][0], t[1][1], t[1][2], t[2][0], t[2][1], t[2][2],
        ],
    }
}

fn world_value_from_slice(rank: SpatialValueRank, s: &[f64]) -> WorldSpatialValue {
    match rank {
        SpatialValueRank::Scalar => WorldSpatialValue::Scalar(s[0]),
        SpatialValueRank::Vector => WorldSpatialValue::Vector([s[0], s[1], s[2]]),
        SpatialValueRank::Tensor => WorldSpatialValue::Tensor([
            [s[0], s[1], s[2]],
            [s[3], s[4], s[5]],
            [s[6], s[7], s[8]],
        ]),
    }
}

fn world_value_l_inf_diff(a: WorldSpatialValue, b: WorldSpatialValue) -> f64 {
    let va = world_value_as_vec(a);
    let vb = world_value_as_vec(b);
    let mut m = 0.0_f64;
    for (x, y) in va.iter().zip(vb.iter()) {
        let d = (x - y).abs();
        if d > m {
            m = d;
        }
    }
    m
}

fn vec3_is_finite(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vec3_norm(a: [f64; 3]) -> f64 {
    det::sqrt(vec3_dot(a, a))
}

fn rotation_matrix_from_quat(q: Quat) -> [[f64; 3]; 3] {
    let e0 = q.rotate(Vec3::new(1.0, 0.0, 0.0));
    let e1 = q.rotate(Vec3::new(0.0, 1.0, 0.0));
    let e2 = q.rotate(Vec3::new(0.0, 0.0, 1.0));
    [
        [e0.x, e1.x, e2.x],
        [e0.y, e1.y, e2.y],
        [e0.z, e1.z, e2.z],
    ]
}

fn mat3_mul_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_conjugate(r: [[f64; 3]; 3], t: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut rt = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rt[i][j] = r[i][0] * t[0][j] + r[i][1] * t[1][j] + r[i][2] * t[2][j];
        }
    }
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = rt[i][0] * r[j][0] + rt[i][1] * r[j][1] + rt[i][2] * r[j][2];
        }
    }
    out
}
