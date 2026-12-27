//! Spatially varying random material fields via coarse-grid Karhunen–Loève
//! expansion, trilinear mesh interpolation, strictly positive log-normal
//! mapping, truncation-variance error accounting, and matched uniform-vs-spatial
//! uncertainty propagation (`frankensim-rc-1109-root-3gc12.29.68`).
//!
//! # Why Coarse Grid + Interpolation?
//!
//! Building a dense `KlExpansion` directly on a 43,840-cell 3D conduction mesh
//! requires a `43,840 x 43,840` covariance matrix (~15 GB). Instead, this module
//! builds the KL expansion on a coarse axis-aligned grid of at most
//! [`MAX_COARSE_KL_POINTS`] (`3,000`) points resolved to the declared pattern
//! (correlation) length, refuses any pattern length too fine for that budget,
//! and trilinearly interpolates each realization onto the target mesh cells.
//!
//! For separable [`CovarianceKind::SquaredExponential`] fields on a 3D grid,
//! the eigendecomposition factors exactly as `C_x ⊗ C_y ⊗ C_z` (Kronecker
//! product of three tiny 1D Jacobi solves), matching the dense 3D eigenpairs
//! to machine precision in under a millisecond even at 3,000 coarse points.
//!
//! # Determinism & Safety
//!
//! - `#![forbid(unsafe_code)]`.
//! - All transcendentals route through [`fs_math::det`].
//! - Zero `HashMap` / `HashSet`; identical seeds yield bit-identical fields.

#![forbid(unsafe_code)]

use core::fmt;

use fs_la::eigen::jacobi_eigh;
use fs_math::det;

use crate::kl::{CovarianceKind, KlExpansion};

/// Hard cap on coarse KL grid points so eigendecomposition stays bounded in
/// memory and wall time (matches bead `frankensim-rc-1109-root-3gc12.29.68`).
pub const MAX_COARSE_KL_POINTS: usize = 3_000;

/// Maximum coarse grid size allowed for non-separable 2D/3D dense isotropic
/// [`CovarianceKind::Exponential`] Jacobi eigendecomposition.
pub const MAX_DENSE_ISOTROPIC_KL_POINTS: usize = 512;

/// Default minimum coarse grid points per correlation length along each active axis.
pub const DEFAULT_POINTS_PER_CORRELATION_LENGTH: f64 = 2.5;

/// Provenance declaration for a spatially varying material property (`:varies`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VariationProvenance {
    /// Variation spread and correlation length backed by a cited data source.
    CitedSource {
        /// Human-readable source citation (paper, handbook, QA test report).
        source: String,
        /// Optional artifact identifier or hash.
        artifact: Option<String>,
    },
    /// Explicit user engineering assumption when no measured spatial dataset exists.
    UserAssumption {
        /// Explanation of why these spread and length values were assumed.
        rationale: String,
    },
}

impl VariationProvenance {
    /// Validate that the provenance carries a non-empty citation or rationale.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        match self {
            Self::CitedSource { source, .. } => !source.trim().is_empty(),
            Self::UserAssumption { rationale } => !rationale.trim().is_empty(),
        }
    }

    /// Short machine-readable classification label.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::CitedSource { .. } => "cited-source",
            Self::UserAssumption { .. } => "user-assumption",
        }
    }
}

/// Typed refusal errors for spatial random-field admission and evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum SpatialFieldError {
    /// Invalid scalar parameter (non-finite, negative spread, non-positive length, etc.).
    InvalidParameter(&'static str),
    /// Target mesh centroid list is empty.
    EmptyMesh,
    /// Missing citation or user-assumption rationale on `:varies` specification.
    MissingProvenance,
    /// Declared correlation length requires more coarse grid points than the budget allows.
    CorrelationLengthTooFine {
        /// Coarse grid point count needed to resolve `correlation_length_m`.
        required_points: usize,
        /// Configured maximum coarse points (`<= MAX_COARSE_KL_POINTS`).
        max_points: usize,
        /// Requested correlation length [m].
        correlation_length_m: f64,
        /// Target mesh bounding-box extents [m].
        domain_extents_m: [f64; 3],
    },
    /// Non-separable 2D/3D isotropic exponential kernel exceeded dense Jacobi budget.
    DenseIsotropicBudgetExceeded {
        /// Coarse grid points required.
        coarse_points: usize,
        /// Maximum dense Jacobi budget for isotropic exponential covariance.
        max_dense_points: usize,
    },
    /// Germ or vector length did not match the KL expansion order.
    DimensionMismatch {
        /// Expected vector length.
        expected: usize,
        /// Supplied vector length.
        found: usize,
    },
    /// Caller QoI solver callback returned an error during propagation.
    EvaluationFailed(String),
}

impl fmt::Display for SpatialFieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "invalid spatial field parameter: {msg}"),
            Self::EmptyMesh => write!(f, "spatial field requires at least one mesh point"),
            Self::MissingProvenance => write!(
                f,
                "spatial variation (:varies) requires a cited source or explicit user assumption"
            ),
            Self::CorrelationLengthTooFine {
                required_points,
                max_points,
                correlation_length_m,
                domain_extents_m,
            } => write!(
                f,
                "correlation length {correlation_length_m:.6e} m requires {required_points} coarse \
                 grid points on domain extents {domain_extents_m:?} m, exceeding budget {max_points}"
            ),
            Self::DenseIsotropicBudgetExceeded {
                coarse_points,
                max_dense_points,
            } => write!(
                f,
                "dense isotropic exponential KL requires {coarse_points} points (cap {max_dense_points}); \
                 use SquaredExponential (exact separable Kronecker up to {MAX_COARSE_KL_POINTS} points) \
                 or a longer correlation length"
            ),
            Self::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            Self::EvaluationFailed(msg) => write!(f, "QoI evaluation failed: {msg}"),
        }
    }
}

impl std::error::Error for SpatialFieldError {}

/// Specification of a spatially varying positive material property (`:varies`).
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialVariationSpec {
    /// Dimensionless relative standard deviation `sigma / mu >= 0.0` (CV).
    /// `0.0` yields the deterministic nominal constant bit for bit.
    pub relative_spread: f64,
    /// Spatial correlation (pattern) length `ell > 0.0` [m].
    pub correlation_length_m: f64,
    /// Stationary covariance family.
    pub covariance: CovarianceKind,
    /// Fraction of total KL trace variance to retain in `(0.0, 1.0]` (e.g. `0.95`).
    pub variance_target: f64,
    /// Minimum coarse grid points per correlation length along each active axis (`>= 2.0`).
    pub min_points_per_correlation_length: f64,
    /// Maximum coarse grid points permitted (`1..=MAX_COARSE_KL_POINTS`).
    pub max_coarse_points: usize,
    /// Required provenance (cited source or explicit user assumption).
    pub provenance: VariationProvenance,
}

impl SpatialVariationSpec {
    /// Convenience constructor with default resolution (`2.5` pts/ell), `0.95`
    /// variance target, and `MAX_COARSE_KL_POINTS` (`3,000`) budget.
    ///
    /// # Errors
    /// Propagates [`Self::validate`] errors.
    pub fn new(
        relative_spread: f64,
        correlation_length_m: f64,
        covariance: CovarianceKind,
        provenance: VariationProvenance,
    ) -> Result<Self, SpatialFieldError> {
        let spec = Self {
            relative_spread,
            correlation_length_m,
            covariance,
            variance_target: 0.95,
            min_points_per_correlation_length: DEFAULT_POINTS_PER_CORRELATION_LENGTH,
            max_coarse_points: MAX_COARSE_KL_POINTS,
            provenance,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Parse a declarative `:varies(...)` clause such as
    /// `":varies(spread=0.15, length=0.02)"` or
    /// `":varies(spread=0.10, length=0.05, kernel=exponential, variance_target=0.98)"`.
    ///
    /// # Errors
    /// Returns [`SpatialFieldError::InvalidParameter`] on syntax/numeric errors or
    /// [`SpatialFieldError::MissingProvenance`] if provenance is empty.
    pub fn parse_varies_clause(
        clause: &str,
        provenance: VariationProvenance,
    ) -> Result<Self, SpatialFieldError> {
        let trimmed = clause.trim();
        let inner = trimmed
            .strip_prefix(":varies")
            .unwrap_or(trimmed)
            .trim()
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(trimmed.strip_prefix(":varies").unwrap_or(trimmed).trim());

        let mut spread: Option<f64> = None;
        let mut length: Option<f64> = None;
        let mut covariance = CovarianceKind::SquaredExponential;
        let mut variance_target = 0.95;

        for token in inner.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
            let Some((k, v)) = token.split_once(['=', ':']) else {
                return Err(SpatialFieldError::InvalidParameter(
                    "expected key=value pairs in :varies clause",
                ));
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "spread" | "relative_spread" | "cv" => {
                    spread = Some(val.parse::<f64>().map_err(|_| {
                        SpatialFieldError::InvalidParameter("invalid numeric spread in :varies")
                    })?);
                }
                "length" | "pattern_length" | "correlation_length" | "ell" => {
                    length = Some(val.parse::<f64>().map_err(|_| {
                        SpatialFieldError::InvalidParameter("invalid numeric length in :varies")
                    })?);
                }
                "kernel" | "covariance" => {
                    covariance = match val {
                        "squared_exponential" | "gaussian" | "se" => {
                            CovarianceKind::SquaredExponential
                        }
                        "exponential" | "exp" => CovarianceKind::Exponential,
                        _ => {
                            return Err(SpatialFieldError::InvalidParameter(
                                "unknown covariance kernel in :varies",
                            ));
                        }
                    };
                }
                "variance_target" | "variance" => {
                    variance_target = val.parse::<f64>().map_err(|_| {
                        SpatialFieldError::InvalidParameter(
                            "invalid numeric variance_target in :varies",
                        )
                    })?;
                }
                _ => {
                    return Err(SpatialFieldError::InvalidParameter(
                        "unrecognized key in :varies clause",
                    ));
                }
            }
        }

        let relative_spread = spread.ok_or(SpatialFieldError::InvalidParameter(
            ":varies clause missing spread",
        ))?;
        let correlation_length_m = length.ok_or(SpatialFieldError::InvalidParameter(
            ":varies clause missing length",
        ))?;

        let spec = Self {
            relative_spread,
            correlation_length_m,
            covariance,
            variance_target,
            min_points_per_correlation_length: DEFAULT_POINTS_PER_CORRELATION_LENGTH,
            max_coarse_points: MAX_COARSE_KL_POINTS,
            provenance,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validate all numerical bounds and provenance admission requirements.
    ///
    /// # Errors
    /// Returns [`SpatialFieldError`] on any invalid field or blank provenance.
    pub fn validate(&self) -> Result<(), SpatialFieldError> {
        if !self.provenance.is_valid() {
            return Err(SpatialFieldError::MissingProvenance);
        }
        if !self.relative_spread.is_finite() || self.relative_spread < 0.0 {
            return Err(SpatialFieldError::InvalidParameter(
                "relative_spread must be finite and >= 0",
            ));
        }
        if !self.correlation_length_m.is_finite() || self.correlation_length_m <= 0.0 {
            return Err(SpatialFieldError::InvalidParameter(
                "correlation_length_m must be finite and > 0",
            ));
        }
        if !self.variance_target.is_finite()
            || self.variance_target <= 0.0
            || self.variance_target > 1.0
        {
            return Err(SpatialFieldError::InvalidParameter(
                "variance_target must be in (0, 1]",
            ));
        }
        if !self.min_points_per_correlation_length.is_finite()
            || self.min_points_per_correlation_length < 2.0
        {
            return Err(SpatialFieldError::InvalidParameter(
                "min_points_per_correlation_length must be finite and >= 2.0",
            ));
        }
        if self.max_coarse_points == 0 || self.max_coarse_points > MAX_COARSE_KL_POINTS {
            return Err(SpatialFieldError::InvalidParameter(
                "max_coarse_points must be in 1..=MAX_COARSE_KL_POINTS (3000)",
            ));
        }
        Ok(())
    }
}

/// Axis-aligned regular coarse grid supporting the truncated KL expansion.
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseGrid {
    /// Minimum corner `[x_min, y_min, z_min]` [m].
    pub origin: [f64; 3],
    /// Domain extents `[L_x, L_y, L_z]` [m].
    pub extents: [f64; 3],
    /// Grid point counts `[n_x, n_y, n_z]` (each `>= 1`).
    pub dims: [usize; 3],
    /// Uniform grid spacing `[h_x, h_y, h_z]` (`0.0` on degenerate `n == 1` axes).
    pub spacing: [f64; 3],
}

impl CoarseGrid {
    /// Total coarse grid point count `n_x * n_y * n_z`.
    #[must_use]
    pub const fn point_count(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Flat grid index `(ix * ny + iy) * nz + iz`.
    #[inline]
    #[must_use]
    const fn flat_index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.dims[1] + iy) * self.dims[2] + iz
    }

    /// Coordinate along axis `d` (`0..3`) for index `i`.
    #[inline]
    #[must_use]
    fn axis_coord(&self, axis: usize, idx: usize) -> f64 {
        self.origin[axis] + (idx as f64) * self.spacing[axis]
    }

    /// Materialize all coarse grid coordinates in canonical `(ix, iy, iz)` order.
    #[must_use]
    pub fn points(&self) -> Vec<[f64; 3]> {
        let mut pts = Vec::with_capacity(self.point_count());
        for ix in 0..self.dims[0] {
            let x = self.axis_coord(0, ix);
            for iy in 0..self.dims[1] {
                let y = self.axis_coord(1, iy);
                for iz in 0..self.dims[2] {
                    let z = self.axis_coord(2, iz);
                    pts.push([x, y, z]);
                }
            }
        }
        pts
    }
}

/// Precomputed trilinear interpolation weights from the coarse KL grid to one mesh point.
#[derive(Clone, Copy, Debug)]
struct TrilinearStencil {
    indices: [usize; 8],
    weights: [f64; 8],
}

impl TrilinearStencil {
    fn for_point(grid: &CoarseGrid, p: [f64; 3]) -> Self {
        let axis_bracket = |axis: usize, val: f64| -> (usize, usize, f64) {
            let n = grid.dims[axis];
            if n <= 1 || grid.spacing[axis] <= 0.0 {
                return (0, 0, 0.0);
            }
            let u = ((val - grid.origin[axis]) / grid.spacing[axis]).clamp(0.0, (n - 1) as f64);
            let i0 = (u.floor() as usize).min(n - 2);
            let i1 = i0 + 1;
            let t = (u - (i0 as f64)).clamp(0.0, 1.0);
            (i0, i1, t)
        };
        let (ix0, ix1, tx) = axis_bracket(0, p[0]);
        let (iy0, iy1, ty) = axis_bracket(1, p[1]);
        let (iz0, iz1, tz) = axis_bracket(2, p[2]);

        let wx = [1.0 - tx, tx];
        let wy = [1.0 - ty, ty];
        let wz = [1.0 - tz, tz];
        let ixs = [ix0, ix1];
        let iys = [iy0, iy1];
        let izs = [iz0, iz1];

        let mut indices = [0usize; 8];
        let mut weights = [0.0_f64; 8];
        let mut slot = 0usize;
        for ax in 0..2 {
            for ay in 0..2 {
                for az in 0..2 {
                    indices[slot] = grid.flat_index(ixs[ax], iys[ay], izs[az]);
                    weights[slot] = wx[ax] * wy[ay] * wz[az];
                    slot += 1;
                }
            }
        }
        Self { indices, weights }
    }

    #[inline]
    fn eval(&self, coarse_values: &[f64]) -> f64 {
        let mut acc = 0.0;
        for c in 0..8 {
            acc += self.weights[c] * coarse_values[self.indices[c]];
        }
        acc
    }
}

/// Exact 1D symmetric covariance eigendecomposition for one axis.
fn eigen_1d(coords: &[f64], kind: CovarianceKind, ell: f64) -> (Vec<f64>, Vec<f64>) {
    let n = coords.len();
    if n <= 1 {
        return (vec![1.0], vec![1.0]);
    }
    let mut c = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let d = (coords[i] - coords[j]).abs();
            let val = match kind {
                CovarianceKind::Exponential => det::exp(-d / ell),
                CovarianceKind::SquaredExponential => det::exp(-(d * d) / (2.0 * ell * ell)),
            };
            c[i * n + j] = val;
            c[j * n + i] = val;
        }
    }
    jacobi_eigh(&c, n)
}

/// Exact separable Kronecker-product KL expansion for `SquaredExponential`
/// (`C_3D = sigma2 * (C_x ⊗ C_y ⊗ C_z)`), mathematically identical to building
/// and eigendecomposing the full `N x N` covariance matrix while running in `O(n_x^3 + n_y^3 + n_z^3)`.
fn build_separable_kl(
    grid: &CoarseGrid,
    sigma2: f64,
    ell: f64,
    variance_target: f64,
) -> KlExpansion {
    let [nx, ny, nz] = grid.dims;
    let n_total = grid.point_count();
    let xs: Vec<f64> = (0..nx).map(|i| grid.axis_coord(0, i)).collect();
    let ys: Vec<f64> = (0..ny).map(|i| grid.axis_coord(1, i)).collect();
    let zs: Vec<f64> = (0..nz).map(|i| grid.axis_coord(2, i)).collect();

    let (vx, ux) = eigen_1d(&xs, CovarianceKind::SquaredExponential, ell);
    let (vy, uy) = eigen_1d(&ys, CovarianceKind::SquaredExponential, ell);
    let (vz, uz) = eigen_1d(&zs, CovarianceKind::SquaredExponential, ell);

    // Collect all Kronecker product eigenvalues `(lam, kx, ky, kz)` sorted descending.
    let mut triples: Vec<(f64, usize, usize, usize)> = Vec::with_capacity(n_total);
    for kx in 0..nx {
        let lx = vx[kx].max(0.0);
        for ky in 0..ny {
            let lxy = lx * vy[ky].max(0.0);
            for kz in 0..nz {
                let lam = sigma2 * lxy * vz[kz].max(0.0);
                triples.push((lam, kx, ky, kz));
            }
        }
    }
    triples.sort_by(|a, b| b.0.total_cmp(&a.0));

    let trace = sigma2 * (n_total as f64);
    let mut eigenvalues = Vec::new();
    let mut modes = Vec::new();
    let mut captured = 0.0_f64;

    for (lam, kx, ky, kz) in triples {
        if !eigenvalues.is_empty() && (captured / trace) >= variance_target {
            break;
        }
        if lam <= 0.0 {
            break;
        }
        captured += lam;
        eigenvalues.push(lam);
        modes.reserve(n_total);
        for ix in 0..nx {
            let phix = ux[ix * nx + kx];
            for iy in 0..ny {
                let phixy = phix * uy[iy * ny + ky];
                for iz in 0..nz {
                    modes.push(phixy * uz[iz * nz + kz]);
                }
            }
        }
    }

    KlExpansion {
        eigenvalues,
        modes,
        captured_variance: (captured / trace).clamp(0.0, 1.0),
        n: n_total,
    }
}

/// Precomputed spatial log-normal random material field bound to a target mesh.
pub struct SpatialRandomField {
    nominal_value: f64,
    spec: SpatialVariationSpec,
    grid: CoarseGrid,
    kl: Option<KlExpansion>,
    sigma_g2: f64,
    mu_g: f64,
    captured_variance: f64,
    omitted_variance: f64,
    target_len: usize,
    interp: Vec<TrilinearStencil>,
}

impl SpatialRandomField {
    /// Build a coarse-grid KL expansion and precompute trilinear interpolation
    /// weights to every target mesh centroid in `centroids`.
    ///
    /// # Errors
    /// Refuses empty meshes, non-positive `nominal_value`, invalid spec/provenance,
    /// or a correlation length requiring more than `spec.max_coarse_points` points.
    pub fn build(
        centroids: &[[f64; 3]],
        nominal_value: f64,
        spec: SpatialVariationSpec,
    ) -> Result<Self, SpatialFieldError> {
        spec.validate()?;
        if centroids.is_empty() {
            return Err(SpatialFieldError::EmptyMesh);
        }
        if !nominal_value.is_finite() || nominal_value <= 0.0 {
            return Err(SpatialFieldError::InvalidParameter(
                "nominal_value must be finite and > 0 for log-normal material field",
            ));
        }
        if !centroids
            .iter()
            .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
        {
            return Err(SpatialFieldError::InvalidParameter(
                "mesh centroids must all be finite",
            ));
        }

        // Compute tight axis-aligned bounding box of target centroids.
        let mut lo = centroids[0];
        let mut hi = centroids[0];
        for p in centroids.iter().skip(1) {
            for d in 0..3 {
                if p[d] < lo[d] {
                    lo[d] = p[d];
                }
                if p[d] > hi[d] {
                    hi[d] = p[d];
                }
            }
        }
        let extents = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let max_extent = extents[0].max(extents[1]).max(extents[2]);
        let deg_tol = (1e-12 * max_extent.max(1.0)).max(1e-15);

        let mut dims = [1usize; 3];
        let mut spacing = [0.0_f64; 3];
        let h_target = spec.correlation_length_m / spec.min_points_per_correlation_length;

        let mut required_total: usize = 1;
        for d in 0..3 {
            if extents[d] > deg_tol {
                let intervals = (extents[d] / h_target).ceil().max(1.0);
                let n_d = if intervals > (MAX_COARSE_KL_POINTS as f64) * 10.0 {
                    MAX_COARSE_KL_POINTS.saturating_mul(10)
                } else {
                    (intervals as usize).saturating_add(1).max(2)
                };
                dims[d] = n_d;
                spacing[d] = extents[d] / ((n_d - 1) as f64);
                required_total = required_total.saturating_mul(n_d);
            }
        }

        // Zero spread: exact deterministic constant bit for bit (no KL required).
        if spec.relative_spread == 0.0 {
            let grid = CoarseGrid {
                origin: lo,
                extents,
                dims: [1, 1, 1],
                spacing: [0.0, 0.0, 0.0],
            };
            return Ok(Self {
                nominal_value,
                spec,
                grid,
                kl: None,
                sigma_g2: 0.0,
                mu_g: 0.0,
                captured_variance: 1.0,
                omitted_variance: 0.0,
                target_len: centroids.len(),
                interp: Vec::new(),
            });
        }

        if required_total > spec.max_coarse_points {
            return Err(SpatialFieldError::CorrelationLengthTooFine {
                required_points: required_total,
                max_points: spec.max_coarse_points,
                correlation_length_m: spec.correlation_length_m,
                domain_extents_m: extents,
            });
        }

        let grid = CoarseGrid {
            origin: lo,
            extents,
            dims,
            spacing,
        };

        // Log-normal parameters matching E[K] = nominal_value and Std[K]/E[K] = relative_spread.
        let cv2 = spec.relative_spread * spec.relative_spread;
        let sigma_g2 = det::ln(1.0 + cv2);
        let mu_g = -0.5 * sigma_g2;

        let active_axes = dims.iter().filter(|&&n| n > 1).count();
        let kl = match spec.covariance {
            CovarianceKind::SquaredExponential => build_separable_kl(
                &grid,
                sigma_g2,
                spec.correlation_length_m,
                spec.variance_target,
            ),
            CovarianceKind::Exponential => {
                if active_axes <= 1 || required_total <= MAX_DENSE_ISOTROPIC_KL_POINTS {
                    let pts = grid.points();
                    KlExpansion::build(
                        &pts,
                        CovarianceKind::Exponential,
                        sigma_g2,
                        spec.correlation_length_m,
                        spec.variance_target,
                    )
                } else {
                    return Err(SpatialFieldError::DenseIsotropicBudgetExceeded {
                        coarse_points: required_total,
                        max_dense_points: MAX_DENSE_ISOTROPIC_KL_POINTS,
                    });
                }
            }
        };

        let captured_variance = kl.captured_variance.clamp(0.0, 1.0);
        let omitted_variance = (1.0 - captured_variance).max(0.0);
        let interp: Vec<TrilinearStencil> = centroids
            .iter()
            .map(|&p| TrilinearStencil::for_point(&grid, p))
            .collect();

        Ok(Self {
            nominal_value,
            spec,
            grid,
            kl: Some(kl),
            sigma_g2,
            mu_g,
            captured_variance,
            omitted_variance,
            target_len: centroids.len(),
            interp,
        })
    }

    /// Nominal positive mean value of the material property.
    #[must_use]
    pub const fn nominal_value(&self) -> f64 {
        self.nominal_value
    }

    /// Underlying validated spatial variation specification.
    #[must_use]
    pub const fn spec(&self) -> &SpatialVariationSpec {
        &self.spec
    }

    /// Coarse KL support grid metadata.
    #[must_use]
    pub const fn coarse_grid(&self) -> &CoarseGrid {
        &self.grid
    }

    /// Number of retained KL modes (`0` when `relative_spread == 0.0`).
    #[must_use]
    pub fn order(&self) -> usize {
        self.kl.as_ref().map_or(0, KlExpansion::order)
    }

    /// Fraction of log-field variance captured by retained KL modes (`in [0, 1]`).
    #[must_use]
    pub const fn captured_variance(&self) -> f64 {
        self.captured_variance
    }

    /// Fraction of log-field variance omitted by KL truncation (`1 - captured`).
    #[must_use]
    pub const fn omitted_variance(&self) -> f64 {
        self.omitted_variance
    }

    /// Number of target mesh cells/elements.
    #[must_use]
    pub const fn target_count(&self) -> usize {
        self.target_len
    }

    /// Generate `count` deterministic QMC Gaussian germ vectors for this KL field.
    #[must_use]
    pub fn qmc_germs(&self, count: usize, seed: u64) -> Vec<Vec<f64>> {
        match &self.kl {
            Some(kl) => kl.qmc_germs(count, seed),
            None => vec![Vec::new(); count],
        }
    }

    /// Realize a strictly positive per-cell material property vector on the target mesh.
    ///
    /// When `relative_spread == 0.0`, returns exact `nominal_value` bit for bit.
    ///
    /// # Errors
    /// [`SpatialFieldError::DimensionMismatch`] if `germ.len() != self.order()`.
    pub fn realize_property(
        &self,
        germ: &[f64],
        target_len: usize,
    ) -> Result<Vec<f64>, SpatialFieldError> {
        let Some(kl) = &self.kl else {
            if !germ.is_empty() {
                return Err(SpatialFieldError::DimensionMismatch {
                    expected: 0,
                    found: germ.len(),
                });
            }
            return Ok(vec![self.nominal_value; target_len]);
        };
        if germ.len() != kl.order() {
            return Err(SpatialFieldError::DimensionMismatch {
                expected: kl.order(),
                found: germ.len(),
            });
        }
        if target_len != self.interp.len() {
            return Err(SpatialFieldError::DimensionMismatch {
                expected: self.interp.len(),
                found: target_len,
            });
        }
        let coarse_g = kl.realize(germ);
        let mut out = Vec::with_capacity(self.interp.len());
        for stencil in &self.interp {
            let g_val = stencil.eval(&coarse_g);
            out.push(self.nominal_value * det::exp(self.mu_g + g_val));
        }
        Ok(out)
    }

    /// Realize `count` deterministic 1D scrambled-Sobol uniform-property samples
    /// with the exact same `nominal_value` and `relative_spread` (for side-by-side
    /// comparison against spatial variation).
    #[must_use]
    pub fn realize_uniform_samples(&self, count: usize, seed: u64) -> Vec<f64> {
        if self.spec.relative_spread == 0.0 || count == 0 {
            return vec![self.nominal_value; count];
        }
        let sigma_g = det::sqrt(self.sigma_g2);
        let sobol = fs_rand::qmc::Sobol::scrambled(1, seed);
        let mut pt = [0.0_f64; 1];
        (0..count)
            .map(|s| {
                sobol.point(u32::try_from(s + 1).unwrap_or(u32::MAX), &mut pt);
                let z = fs_bo::phi_inv(pt[0].clamp(1e-12, 1.0 - 1e-12));
                self.nominal_value * det::exp(self.mu_g + sigma_g * z)
            })
            .collect()
    }
}

/// Summary statistics for a QoI sample ensemble.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialSpreadSummary {
    /// Sample mean.
    pub mean: f64,
    /// Bessel-corrected sample standard deviation.
    pub std_dev: f64,
    /// Observed sample minimum.
    pub min: f64,
    /// Observed sample maximum.
    pub max: f64,
    /// Empirical 5th percentile.
    pub p05: f64,
    /// Empirical median (50th percentile).
    pub p50: f64,
    /// Empirical 95th percentile.
    pub p95: f64,
    /// Sample count.
    pub sample_count: usize,
}

fn summarize_samples(samples: &[f64]) -> SpatialSpreadSummary {
    let n = samples.len();
    if n == 0 {
        return SpatialSpreadSummary {
            mean: f64::NAN,
            std_dev: f64::NAN,
            min: f64::NAN,
            max: f64::NAN,
            p05: f64::NAN,
            p50: f64::NAN,
            p95: f64::NAN,
            sample_count: 0,
        };
    }
    let origin = samples[0];
    let mean_off = samples.iter().map(|&x| x - origin).sum::<f64>() / (n as f64);
    let mean = origin + mean_off;
    let var = if n >= 2 {
        let ss = samples
            .iter()
            .map(|&x| {
                let d = (x - origin) - mean_off;
                d * d
            })
            .sum::<f64>();
        ss / ((n - 1) as f64)
    } else {
        0.0
    };
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let quant = |q: f64| -> f64 {
        if n == 1 {
            return sorted[0];
        }
        let pos = q * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    };
    SpatialSpreadSummary {
        mean,
        std_dev: det::sqrt(var.max(0.0)),
        min: sorted[0],
        max: sorted[n - 1],
        p05: quant(0.05),
        p50: quant(0.50),
        p95: quant(0.95),
        sample_count: n,
    }
}

/// Complete side-by-side spatial-vs-uniform uncertainty report with explicit
/// KL variance-truncation error accounting.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialFieldStudyReport {
    /// Deterministic nominal QoI (evaluated at constant `nominal_value`).
    pub nominal_qoi: f64,
    /// QoI statistics under spatially varying log-normal property field.
    pub spatial: SpatialSpreadSummary,
    /// QoI statistics under matched uniform log-normal property scalar.
    pub uniform: SpatialSpreadSummary,
    /// Ratio `spatial.std_dev / uniform.std_dev` (`1.0` when `uniform.std_dev == 0.0`).
    pub spatial_to_uniform_std_ratio: f64,
    /// Declared relative spread `sigma / mu`.
    pub relative_spread: f64,
    /// Declared pattern / correlation length [m].
    pub correlation_length_m: f64,
    /// Coarse KL support grid dimensions `[nx, ny, nz]`.
    pub coarse_grid_dims: [usize; 3],
    /// Total coarse KL support points.
    pub coarse_point_count: usize,
    /// Number of retained KL modes.
    pub retained_modes: usize,
    /// Fraction of variance covered by retained KL terms (`in [0, 1]`).
    pub captured_variance_fraction: f64,
    /// Fraction of variance omitted by KL truncation (`1 - captured`).
    pub omitted_variance_fraction: f64,
    /// Conservative standard-deviation error term attributed to omitted KL modes:
    /// `spatial.std_dev * sqrt(omitted / captured)`.
    pub truncation_error_std: f64,
    /// Total uncertainty combining observed spatial spread and truncation error in quadrature:
    /// `hypot(spatial.std_dev, truncation_error_std)`.
    pub total_std_with_truncation: f64,
    /// Number of realizations evaluated for each ensemble.
    pub samples_evaluated: usize,
    /// Deterministic seed used for QMC germs.
    pub seed: u64,
    /// Provenance carried forward from the `:varies` declaration.
    pub provenance: VariationProvenance,
}

/// Propagate both a spatially varying [`SpatialRandomField`] and a matched
/// uniform-property ensemble through an arbitrary physics evaluator `eval_qoi`,
/// returning both spreads side by side plus the KL truncation error term.
///
/// When `field.spec().relative_spread == 0.0`, evaluates `eval_qoi` once at the
/// exact constant nominal property and returns zero spread bit-for-bit identical
/// to the deterministic run.
///
/// # Errors
/// Returns [`SpatialFieldError::InvalidParameter`] if `sample_count == 0` or
/// `target_len == 0`, or [`SpatialFieldError::EvaluationFailed`] if `eval_qoi` errors.
pub fn propagate_spatial_vs_uniform<E, F>(
    field: &SpatialRandomField,
    target_len: usize,
    sample_count: usize,
    seed: u64,
    mut eval_qoi: F,
) -> Result<SpatialFieldStudyReport, SpatialFieldError>
where
    E: fmt::Display,
    F: FnMut(&[f64]) -> Result<f64, E>,
{
    if sample_count == 0 || target_len == 0 {
        return Err(SpatialFieldError::InvalidParameter(
            "sample_count and target_len must be > 0",
        ));
    }
    let nominal_vec = vec![field.nominal_value(); target_len];
    let nominal_qoi = eval_qoi(&nominal_vec)
        .map_err(|e| SpatialFieldError::EvaluationFailed(e.to_string()))?;
    if !nominal_qoi.is_finite() {
        return Err(SpatialFieldError::EvaluationFailed(
            "nominal evaluation produced non-finite QoI".to_string(),
        ));
    }

    if field.spec().relative_spread == 0.0 {
        let exact = SpatialSpreadSummary {
            mean: nominal_qoi,
            std_dev: 0.0,
            min: nominal_qoi,
            max: nominal_qoi,
            p05: nominal_qoi,
            p50: nominal_qoi,
            p95: nominal_qoi,
            sample_count,
        };
        return Ok(SpatialFieldStudyReport {
            nominal_qoi,
            spatial: exact,
            uniform: exact,
            spatial_to_uniform_std_ratio: 1.0,
            relative_spread: 0.0,
            correlation_length_m: field.spec().correlation_length_m,
            coarse_grid_dims: field.coarse_grid().dims,
            coarse_point_count: field.coarse_grid().point_count(),
            retained_modes: 0,
            captured_variance_fraction: 1.0,
            omitted_variance_fraction: 0.0,
            truncation_error_std: 0.0,
            total_std_with_truncation: 0.0,
            samples_evaluated: sample_count,
            seed,
            provenance: field.spec().provenance.clone(),
        });
    }

    let germs = field.qmc_germs(sample_count, seed);
    let mut spatial_qois = Vec::with_capacity(sample_count);
    for g in &germs {
        let prop = field.realize_property(g, target_len)?;
        let q = eval_qoi(&prop).map_err(|e| SpatialFieldError::EvaluationFailed(e.to_string()))?;
        if !q.is_finite() {
            return Err(SpatialFieldError::EvaluationFailed(
                "spatial sample evaluation produced non-finite QoI".to_string(),
            ));
        }
        spatial_qois.push(q);
    }

    let uniform_scalars = field.realize_uniform_samples(sample_count, seed);
    let mut uniform_qois = Vec::with_capacity(sample_count);
    let mut uniform_buf = vec![0.0_f64; target_len];
    for &u_val in &uniform_scalars {
        uniform_buf.fill(u_val);
        let q = eval_qoi(&uniform_buf)
            .map_err(|e| SpatialFieldError::EvaluationFailed(e.to_string()))?;
        if !q.is_finite() {
            return Err(SpatialFieldError::EvaluationFailed(
                "uniform sample evaluation produced non-finite QoI".to_string(),
            ));
        }
        uniform_qois.push(q);
    }

    let spatial = summarize_samples(&spatial_qois);
    let uniform = summarize_samples(&uniform_qois);
    let ratio = if uniform.std_dev > 1e-15 {
        spatial.std_dev / uniform.std_dev
    } else {
        1.0
    };
    let captured = field.captured_variance();
    let omitted = field.omitted_variance();
    let truncation_error_std = if captured > 1e-12 && omitted > 0.0 {
        spatial.std_dev * det::sqrt(omitted / captured)
    } else {
        0.0
    };
    let total_std_with_truncation = det::hypot(spatial.std_dev, truncation_error_std);

    Ok(SpatialFieldStudyReport {
        nominal_qoi,
        spatial,
        uniform,
        spatial_to_uniform_std_ratio: ratio,
        relative_spread: field.spec().relative_spread,
        correlation_length_m: field.spec().correlation_length_m,
        coarse_grid_dims: field.coarse_grid().dims,
        coarse_point_count: field.coarse_grid().point_count(),
        retained_modes: field.order(),
        captured_variance_fraction: captured,
        omitted_variance_fraction: omitted,
        truncation_error_std,
        total_std_with_truncation,
        samples_evaluated: sample_count,
        seed,
        provenance: field.spec().provenance.clone(),
    })
}

/// Exact analytical mean and variance of the effective thermal resistance
/// `R_bar = (1 / A) * integral_0^L (1 / k(x)) dx` (for unit area `A = 1`) of a
/// 1D bar of length `length_m` whose thermal conductivity `k(x)` is a stationary
/// log-normal random field with nominal mean `nominal_k`, relative spread
/// `relative_spread`, and correlation length `correlation_length_m`.
///
/// Closed-form moments:
/// - `E[R_bar] = (length_m / nominal_k) * (1 + relative_spread^2)`
///   (whose reciprocal `length_m / E[R_bar] = nominal_k / (1 + cv^2)` is the exact harmonic mean).
/// - `Var(R_bar) = ((1 + cv^2) / nominal_k)^2 * integral_0^L integral_0^L (exp(C_G(|x-y|)) - 1) dx dy`.
///
/// # Errors
/// [`SpatialFieldError::InvalidParameter`] on non-positive inputs.
pub fn exact_1d_bar_lognormal_resistance_moments(
    length_m: f64,
    nominal_k: f64,
    relative_spread: f64,
    correlation_length_m: f64,
    covariance: CovarianceKind,
    quad_points: usize,
) -> Result<(f64, f64), SpatialFieldError> {
    if !(length_m.is_finite()
        && length_m > 0.0
        && nominal_k.is_finite()
        && nominal_k > 0.0
        && relative_spread.is_finite()
        && relative_spread >= 0.0
        && correlation_length_m.is_finite()
        && correlation_length_m > 0.0
        && quad_points >= 8)
    {
        return Err(SpatialFieldError::InvalidParameter(
            "invalid inputs to exact_1d_bar_lognormal_resistance_moments",
        ));
    }
    let cv2 = relative_spread * relative_spread;
    let mean_r = (length_m / nominal_k) * (1.0 + cv2);
    if relative_spread == 0.0 {
        return Ok((mean_r, 0.0));
    }
    let sigma_g2 = det::ln(1.0 + cv2);
    // Reduce 2D integral over [0, L]^2 of f(|x - y|) to exact 1D integral:
    //   int_0^L int_0^L f(|x - y|) dx dy = 2 * int_0^L (L - u) * f(u) du.
    let n = quad_points;
    let du = length_m / (n as f64);
    let mut integral = 0.0_f64;
    for i in 0..n {
        let u = ((i as f64) + 0.5) * du;
        let rho = match covariance {
            CovarianceKind::Exponential => det::exp(-u / correlation_length_m),
            CovarianceKind::SquaredExponential => {
                let r = u / correlation_length_m;
                det::exp(-0.5 * r * r)
            }
        };
        let cov_factor = det::expm1(sigma_g2 * rho);
        integral += 2.0 * (length_m - u) * cov_factor * du;
    }
    let mean_inv_k = (1.0 + cv2) / nominal_k;
    let var_r = mean_inv_k * mean_inv_k * integral;
    Ok((mean_r, var_r.max(0.0)))
}
