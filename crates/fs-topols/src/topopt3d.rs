//! 3-D adaptive octree CutFEM topology optimization with DWR refinement,
//! exact discrete self-adjoint compliance sensitivities, symmetric
//! volume-conserving Helmholtz filtering, equal-material feasible baseline
//! comparison, Goodhart finer-rung checks, independent body-fitted CSR Q1
//! cross-solves, and certified `SampledSdf3` geometry export.
//!
//! This module composes `fs-cutfem`'s 3-D adaptive CutFEM kernel
//! (`AdaptiveElasticity3`, `Octree3`, `AdaptiveTransfer3`, `SampledSdf3`,
//! `quad3`) without duplicating solver physics or introducing remeshing in
//! the optimization loop.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::ops::ControlFlow;

use fs_cutfem::elastic3::adaptive::AdaptiveElasticity3;
use fs_cutfem::elastic3::adaptive::enrichment::AdaptiveTransfer3;
use fs_cutfem::elastic3::{
    ElasticityError3, ElasticityFormulation3, ElasticityOptions3,
};
use fs_cutfem::octree3::{Octant3, Octree3};
use fs_cutfem::quad3::{QuadratureControl3, QuadratureOptions3};
use fs_cutfem::sampled3::SampledSdf3;
use fs_cutfem::{CutSdf3, HeightAxis, HexCell};
use fs_ivl::Interval;
use fs_material::IsotropicElastic;
use fs_sparse::Csr;

/// Hard cap on optimization iterations per 3-D study run.
pub const MAX_TOPOPT3D_ITERATIONS: usize = 200;
/// Hard cap on octree depth (`6` corresponds to `64^3` background resolution).
pub const MAX_TOPOPT3D_LEVEL: u8 = 6;
/// Hard cap on background octree leaves to enforce Rule 1.1 memory/time bounds.
pub const MAX_TOPOPT3D_LEAVES: usize = 32_768;

/// Typed errors for 3-D topology optimization and cross-verification.
#[derive(Debug, Clone, PartialEq)]
pub enum TopOpt3dError {
    /// Invalid configuration, non-finite parameter, or violated budget bound.
    InvalidInput(&'static str),
    /// Material construction failed.
    Material(String),
    /// Underlying 3-D CutFEM / octree / quadrature error.
    CutFem(String),
    /// Cooperative cancellation requested by the caller.
    Cancelled,
    /// Independent body-fitted cross-solve failed to converge or was singular.
    CrossSolveFailed(&'static str),
}

impl std::fmt::Display for TopOpt3dError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "3-D topopt invalid input: {msg}"),
            Self::Material(msg) => write!(f, "3-D topopt material error: {msg}"),
            Self::CutFem(msg) => write!(f, "3-D topopt CutFEM error: {msg}"),
            Self::Cancelled => f.write_str("3-D topopt cancelled"),
            Self::CrossSolveFailed(msg) => write!(f, "3-D topopt cross-solve failed: {msg}"),
        }
    }
}

impl std::error::Error for TopOpt3dError {}

impl From<ElasticityError3> for TopOpt3dError {
    fn from(value: ElasticityError3) -> Self {
        match value {
            ElasticityError3::Cancelled => Self::Cancelled,
            other => Self::CutFem(other.to_string()),
        }
    }
}

/// Optional implicit geometric cutout inside the 3-D box design domain,
/// exercising non-trivial `quad3` Saye cut-cell quadrature and conservative
/// interval volume enclosures with zero remeshing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DomainGeometry3d {
    /// Full axis-aligned box domain (every interior cell has exact full volume).
    Box,
    /// Box domain minus a smooth through-hole cylinder parallel to the Z axis
    /// centered at `(cx, cy)` with radius `radius > 0`.
    BoxWithThroughHole {
        /// Hole center X coordinate [m].
        cx: f64,
        /// Hole center Y coordinate [m].
        cy: f64,
        /// Hole radius [m].
        radius: f64,
    },
}

/// Implicit 3-D SDF implementing `CutSdf3` with exact interval and derivative
/// enclosures for `DomainGeometry3d`.
#[derive(Debug, Clone, Copy)]
pub struct BracketDomainSdf3 {
    geometry: DomainGeometry3d,
}

impl BracketDomainSdf3 {
    /// Construct a validated domain SDF.
    pub fn new(geometry: DomainGeometry3d) -> Result<Self, TopOpt3dError> {
        if let DomainGeometry3d::BoxWithThroughHole { cx, cy, radius } = geometry {
            if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 0.0 {
                return Err(TopOpt3dError::InvalidInput(
                    "through-hole center must be finite and radius positive",
                ));
            }
        }
        Ok(Self { geometry })
    }
}

impl CutSdf3 for BracketDomainSdf3 {
    fn value(&self, point: [f64; 3]) -> f64 {
        match self.geometry {
            DomainGeometry3d::Box => -1.0,
            DomainGeometry3d::BoxWithThroughHole { cx, cy, radius } => {
                // Negative outside the hole (inside solid material), positive inside hole.
                let dx = point[0] - cx;
                let dy = point[1] - cy;
                radius * radius - (dx * dx + dy * dy)
            }
        }
    }

    fn enclose(&self, lo: [f64; 3], hi: [f64; 3]) -> Interval {
        match self.geometry {
            DomainGeometry3d::Box => Interval::new(-1.0, -1.0),
            DomainGeometry3d::BoxWithThroughHole { cx, cy, radius } => {
                let ix = Interval::new(lo[0], hi[0]) - Interval::new(cx, cx);
                let iy = Interval::new(lo[1], hi[1]) - Interval::new(cy, cy);
                let ir = Interval::new(radius, radius);
                ir * ir - (ix * ix + iy * iy)
            }
        }
    }

    fn derivative_enclose(&self, lo: [f64; 3], hi: [f64; 3], axis: HeightAxis) -> Interval {
        match self.geometry {
            DomainGeometry3d::Box => Interval::new(0.0, 0.0),
            DomainGeometry3d::BoxWithThroughHole { cx, cy, .. } => match axis {
                HeightAxis::X => {
                    let ix = Interval::new(lo[0], hi[0]) - Interval::new(cx, cx);
                    Interval::new(-2.0, -2.0) * ix
                }
                HeightAxis::Y => {
                    let iy = Interval::new(lo[1], hi[1]) - Interval::new(cy, cy);
                    Interval::new(-2.0, -2.0) * iy
                }
                HeightAxis::Z => Interval::new(0.0, 0.0),
            },
        }
    }
}

/// Complete configuration for a 3-D adaptive octree CutFEM topology
/// optimization study.
#[derive(Debug, Clone, PartialEq)]
pub struct TopOpt3dConfig {
    /// Physical bounding box of the design domain [m].
    pub domain: HexCell,
    /// Optional implicit cut geometry inside the bounding box.
    pub geometry: DomainGeometry3d,
    /// Isotropic Young's modulus `E` [Pa].
    pub youngs_pa: f64,
    /// Isotropic Poisson's ratio `nu in (-1, 0.5)`.
    pub poisson: f64,
    /// Strain-domain admissibility bound.
    pub strain_limit: f64,
    /// Initial uniform octree level (`1..=max_level`).
    pub base_level: u8,
    /// Maximum octree refinement level (`base_level..=6`).
    pub max_level: u8,
    /// Maximum active leaves admitted during octree refinement.
    pub max_leaves: usize,
    /// Target material volume fraction in `(0.10, 0.95)`.
    pub target_volume_fraction: f64,
    /// Integer SIMP penalization exponent `p in 1..=5`.
    pub simp_penalty: u32,
    /// Minimum void stiffness scale `s_min in [1e-6, 0.1]`.
    pub min_stiffness_scale: f64,
    /// Helmholtz sensitivity filter length scale `r_filter >= 0.0` [m].
    pub filter_radius_m: f64,
    /// Number of optimization iterations (`1..=MAX_TOPOPT3D_ITERATIONS`).
    pub iterations: usize,
    /// Optimality-criteria per-iteration density move limit in `(0.02, 0.5]`.
    pub move_limit: f64,
    /// Optional iteration index at which DWR octree refinement is triggered.
    pub dwr_refine_at_iter: Option<usize>,
    /// Dörfler bulk-marking fraction in `(0.0, 1.0]` for DWR refinement.
    pub dorfler_fraction: f64,
    /// Lower corner of the loaded region [m].
    pub load_box_lo: [f64; 3],
    /// Upper corner of the loaded region [m].
    pub load_box_hi: [f64; 3],
    /// Constant body-force density inside the loaded region [N/m^3].
    pub body_force_density: [f64; 3],
    /// X-coordinate tolerance from `domain.lo()[0]` selecting clamped nodes [m].
    pub clamp_x_tol: f64,
    /// Ghost-penalty stabilization coefficient (`>= 0.0`).
    pub ghost_gamma: f64,
    /// Linear-solver relative Euclidean residual tolerance.
    pub solver_tol: f64,
    /// Maximum Jacobi-CG iterations per state solve.
    pub solver_max_iters: usize,
    /// Quadrature subdivision depth (`0..=6`) for `quad3`.
    pub quadrature_depth: u32,
    /// Whether geometric interval certification is enabled (setting `false`
    /// exercises the `q61wp.19` falsifier: geometric color drops to `Estimated`
    /// and L3 promotion must be refused).
    pub certify_geometry: bool,
    /// Run a finer-rung Goodhart cross-evaluation on the final design.
    pub run_goodhart_rung: bool,
    /// Run an independent matched-PDE body-fitted CSR Q1 cross-solve on the
    /// final design.
    pub run_body_fitted_cross_solve: bool,
    /// Number of active cells checked by centered finite differences against
    /// the exact self-adjoint compliance gradient.
    pub adjoint_fd_probes: usize,
}

impl TopOpt3dConfig {
    /// Canonical fast 3-D cantilever bracket fixture (level 2 -> level 3 DWR
    /// octree refinement, tip shear load, 45% target volume fraction).
    #[must_use]
    pub fn canonical_cantilever() -> Self {
        let domain = HexCell::try_new([0.0, 0.0, 0.0], [2.0, 1.0, 1.0])
            .expect("canonical 2x1x1 box is valid");
        Self {
            domain,
            geometry: DomainGeometry3d::Box,
            youngs_pa: 1.0e9,
            poisson: 0.30,
            strain_limit: 0.25,
            base_level: 2,
            max_level: 3,
            max_leaves: 4_096,
            target_volume_fraction: 0.45,
            simp_penalty: 3,
            min_stiffness_scale: 1.0e-3,
            filter_radius_m: 0.18,
            iterations: 16,
            move_limit: 0.20,
            dwr_refine_at_iter: Some(8),
            dorfler_fraction: 0.35,
            load_box_lo: [1.50, 0.25, 0.25],
            load_box_hi: [2.00, 0.75, 0.75],
            body_force_density: [0.0, -1.0e5, 0.0],
            clamp_x_tol: 1.0e-9,
            ghost_gamma: 0.05,
            solver_tol: 1.0e-9,
            solver_max_iters: 4_000,
            quadrature_depth: 1,
            certify_geometry: true,
            run_goodhart_rung: true,
            run_body_fitted_cross_solve: true,
            adjoint_fd_probes: 3,
        }
    }

    /// Validate all configuration parameters fail-closed before allocation.
    pub fn validate(&self) -> Result<(), TopOpt3dError> {
        if !self.youngs_pa.is_finite() || self.youngs_pa <= 0.0 {
            return Err(TopOpt3dError::InvalidInput("youngs_pa must be positive finite"));
        }
        if !self.poisson.is_finite() || self.poisson <= -1.0 || self.poisson >= 0.5 {
            return Err(TopOpt3dError::InvalidInput("poisson must be in (-1, 0.5)"));
        }
        if !self.strain_limit.is_finite() || self.strain_limit <= 0.0 {
            return Err(TopOpt3dError::InvalidInput("strain_limit must be positive finite"));
        }
        if self.base_level == 0
            || self.base_level > self.max_level
            || self.max_level > MAX_TOPOPT3D_LEVEL
        {
            return Err(TopOpt3dError::InvalidInput(
                "octree levels must satisfy 1 <= base_level <= max_level <= 6",
            ));
        }
        if self.max_leaves == 0 || self.max_leaves > MAX_TOPOPT3D_LEAVES {
            return Err(TopOpt3dError::InvalidInput(
                "max_leaves must be in 1..=MAX_TOPOPT3D_LEAVES",
            ));
        }
        if !self.target_volume_fraction.is_finite()
            || self.target_volume_fraction <= 0.10
            || self.target_volume_fraction >= 0.95
        {
            return Err(TopOpt3dError::InvalidInput(
                "target_volume_fraction must be in (0.10, 0.95)",
            ));
        }
        if !(1..=5).contains(&self.simp_penalty) {
            return Err(TopOpt3dError::InvalidInput("simp_penalty must be in 1..=5"));
        }
        if !self.min_stiffness_scale.is_finite()
            || self.min_stiffness_scale < 1.0e-6
            || self.min_stiffness_scale > 0.1
        {
            return Err(TopOpt3dError::InvalidInput(
                "min_stiffness_scale must be in [1e-6, 0.1]",
            ));
        }
        if !self.filter_radius_m.is_finite() || self.filter_radius_m < 0.0 {
            return Err(TopOpt3dError::InvalidInput(
                "filter_radius_m must be finite and nonnegative",
            ));
        }
        if self.iterations == 0 || self.iterations > MAX_TOPOPT3D_ITERATIONS {
            return Err(TopOpt3dError::InvalidInput(
                "iterations must be in 1..=MAX_TOPOPT3D_ITERATIONS",
            ));
        }
        if !self.move_limit.is_finite() || self.move_limit <= 0.02 || self.move_limit > 0.5 {
            return Err(TopOpt3dError::InvalidInput("move_limit must be in (0.02, 0.5]"));
        }
        if !self.dorfler_fraction.is_finite()
            || self.dorfler_fraction <= 0.0
            || self.dorfler_fraction > 1.0
        {
            return Err(TopOpt3dError::InvalidInput(
                "dorfler_fraction must be in (0, 1]",
            ));
        }
        if !self.clamp_x_tol.is_finite() || self.clamp_x_tol < 0.0 {
            return Err(TopOpt3dError::InvalidInput("clamp_x_tol must be finite >= 0"));
        }
        if !self.ghost_gamma.is_finite() || self.ghost_gamma < 0.0 {
            return Err(TopOpt3dError::InvalidInput("ghost_gamma must be finite >= 0"));
        }
        if !self.solver_tol.is_finite() || self.solver_tol <= 0.0 || self.solver_tol >= 1.0 {
            return Err(TopOpt3dError::InvalidInput("solver_tol must be in (0, 1)"));
        }
        if self.solver_max_iters == 0 {
            return Err(TopOpt3dError::InvalidInput("solver_max_iters must be positive"));
        }
        if self.quadrature_depth > 6 {
            return Err(TopOpt3dError::InvalidInput("quadrature_depth must be <= 6"));
        }
        for axis in 0..3 {
            if !self.load_box_lo[axis].is_finite()
                || !self.load_box_hi[axis].is_finite()
                || self.load_box_lo[axis] >= self.load_box_hi[axis]
                || !self.body_force_density[axis].is_finite()
            {
                return Err(TopOpt3dError::InvalidInput(
                    "load box and body force density must be finite with lo < hi",
                ));
            }
        }
        let f_norm_sq = self.body_force_density[0] * self.body_force_density[0]
            + self.body_force_density[1] * self.body_force_density[1]
            + self.body_force_density[2] * self.body_force_density[2];
        if f_norm_sq <= 0.0 {
            return Err(TopOpt3dError::InvalidInput(
                "body_force_density must be nonzero",
            ));
        }
        let _ = BracketDomainSdf3::new(self.geometry)?;
        Ok(())
    }
}

/// Per-iteration telemetry row emitted by the 3-D topology optimization loop.
#[derive(Debug, Clone, PartialEq)]
pub struct TopOpt3dIterRecord {
    /// Zero-based iteration ordinal (`0` is the initial feasible baseline).
    pub iteration: usize,
    /// Discrete compliance `J = b^T u` [J].
    pub compliance: f64,
    /// Achieved material volume fraction `sum(V_i * rho_tilde_i) / sum(V_i)`.
    pub volume_fraction: f64,
    /// Absolute binding volume-constraint residual `|vf - target_vf|`.
    pub volume_residual: f64,
    /// True Euclidean linear-solver relative residual.
    pub algebraic_residual: f64,
    /// Number of Jacobi-CG iterations used by this state solve.
    pub solver_iterations: usize,
    /// Number of active cells on the current octree.
    pub active_cells: usize,
    /// Number of cells newly marked and refined before this iteration.
    pub cells_refined: usize,
    /// Maximum density change `max_i |rho_new_i - rho_old_i|` in this step.
    pub max_density_change: f64,
    /// Whether this candidate step was accepted (monotone compliance decrease).
    pub accepted: bool,
}

impl TopOpt3dIterRecord {
    /// Serialize this iteration row as a deterministic single-line JSONL record.
    #[must_use]
    pub fn jsonl_row(&self) -> String {
        format!(
            "{{\"iter\":{},\"compliance\":{:.12e},\"vf\":{:.9},\"vol_res\":{:.6e},\"alg_res\":{:.6e},\"cg_iters\":{},\"cells\":{},\"refined\":{},\"dmax\":{:.6e},\"accepted\":{}}}",
            self.iteration,
            self.compliance,
            self.volume_fraction,
            self.volume_residual,
            self.algebraic_residual,
            self.solver_iterations,
            self.active_cells,
            self.cells_refined,
            self.max_density_change,
            self.accepted
        )
    }
}

/// Equal-material / equal-load feasible baseline evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Baseline3dResult {
    /// Compliance `J_base` of the uniform feasible design at `target_volume_fraction`.
    pub compliance: f64,
    /// Material volume fraction achieved by the feasible baseline.
    pub volume_fraction: f64,
    /// Absolute volume constraint residual of the baseline.
    pub volume_residual: f64,
    /// Linear-solver Euclidean residual of the baseline solve.
    pub algebraic_residual: f64,
    /// CG iterations for the baseline solve.
    pub solver_iterations: usize,
}

/// Centered finite-difference audit of the exact discrete self-adjoint
/// compliance gradient (including the symmetric Helmholtz filter adjoint).
#[derive(Debug, Clone, PartialEq)]
pub struct AdjointFdAudit3d {
    /// Number of active cells probed by centered finite differences.
    pub probes_checked: usize,
    /// Maximum relative error `|g_adj - g_fd| / max(|g_fd|, 1e-12)` across probes.
    pub max_rel_error: f64,
    /// Whether every probed gradient had matching sign (`g_adj * g_fd > 0`).
    pub all_signs_match: bool,
}

/// DWR octree refinement summary produced by `AdaptiveTransfer3::cell_residuals`.
#[derive(Debug, Clone, PartialEq)]
pub struct DwrRefinementReport3d {
    /// Whether a DWR octree refinement step executed.
    pub executed: bool,
    /// Coarse active cell count before refinement.
    pub coarse_cells: usize,
    /// Fine active cell count after 2:1-balanced octree refinement.
    pub fine_cells: usize,
    /// Number of coarse cells selected by Dörfler marking.
    pub marked_cells: usize,
    /// Total localized DWR error indicator `sum_c |r_c|` [J].
    pub total_dwr_indicator: f64,
}

/// Goodhart finer-rung verification of the final optimized design.
#[derive(Debug, Clone, PartialEq)]
pub struct GoodhartRungReport3d {
    /// Compliance on the optimization octree.
    pub coarse_compliance: f64,
    /// Compliance of the exact inherited scales on a finer octree rung.
    pub fine_compliance: f64,
    /// Relative compliance delta `|J_fine - J_coarse| / max(|J_fine|, 1e-30)`.
    pub relative_delta: f64,
    /// Fine-rung active cell count.
    pub fine_cells: usize,
    /// Fine-rung linear-solver residual.
    pub fine_residual: f64,
}

/// Independent matched-PDE body-fitted Q1 finite-element cross-solve report.
#[derive(Debug, Clone, PartialEq)]
pub struct BodyFittedCrossSolve3d {
    /// CutFEM compliance on the base/uniform comparison representation.
    pub cutfem_compliance: f64,
    /// Independent CSR Q1 body-fitted hex compliance on the same physical
    /// stiffness field, clamp, and body load (zero calls to `CutElasticity3`).
    pub body_fitted_compliance: f64,
    /// Relative compliance discrepancy `|J_bf - J_cut| / max(|J_bf|, 1e-30)`.
    pub relative_delta: f64,
    /// Independent CSR solver Euclidean relative residual.
    pub solver_residual: f64,
    /// Number of active DOFs in the independent body-fitted CSR system.
    pub active_dofs: usize,
}

/// Materialized 3-D level-set grid representing the final optimized solid
/// (`phi <= 0` inside material, `phi > 0` outside), convertible directly to a
/// certified `fs_cutfem::sampled3::SampledSdf3` and sphere-traced renderer.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizedSdfGrid3d {
    /// Grid origin `[x0, y0, z0]` [m].
    pub origin: [f64; 3],
    /// Uniform knot spacing `[dx, dy, dz]` [m].
    pub spacing: [f64; 3],
    /// Knot counts `[nx, ny, nz]` (each `>= 2`).
    pub shape: [usize; 3],
    /// Nodal signed-level-set values in x-fastest order `x + nx * (y + ny * z)`.
    pub samples: Vec<f64>,
}

impl OptimizedSdfGrid3d {
    /// Construct a certified `fs_cutfem::sampled3::SampledSdf3` directly from
    /// these exact sample bytes.
    pub fn to_sampled_sdf3(
        &self,
        callback: &mut dyn FnMut() -> ControlFlow<()>,
    ) -> Result<SampledSdf3, TopOpt3dError> {
        SampledSdf3::with_control(
            self.origin,
            self.spacing,
            self.shape,
            self.samples.clone(),
            callback,
        )
        .map_err(|e| TopOpt3dError::CutFem(e.to_string()))
    }

    /// Serialize the exact grid metadata and IEEE-754 sample bytes in
    /// canonical little-endian order for content hashing ("marketing shot and
    /// physics are the same bytes").
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.samples.len() * 8);
        out.extend_from_slice(b"FS_TOPOPT3D_SDF_V1");
        for &v in &self.origin {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.spacing {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &n in &self.shape {
            out.extend_from_slice(&(n as u64).to_le_bytes());
        }
        for &s in &self.samples {
            out.extend_from_slice(&s.to_bits().to_le_bytes());
        }
        out
    }
}

/// Complete output of a 3-D adaptive octree CutFEM topology optimization run.
#[derive(Debug, Clone)]
pub struct TopOpt3dReport {
    /// Validated configuration used for this run.
    pub config: TopOpt3dConfig,
    /// Equal-material / equal-load feasible baseline evaluation.
    pub baseline: Baseline3dResult,
    /// Per-iteration optimization history.
    pub iterations: Vec<TopOpt3dIterRecord>,
    /// Final compliance `J_opt` [J].
    pub final_compliance: f64,
    /// Relative compliance reduction `(J_base - J_opt) / J_base` against the
    /// equal-material feasible baseline (`> 0` means strictly stiffer).
    pub compliance_improvement_frac: f64,
    /// Final achieved material volume fraction.
    pub final_volume_fraction: f64,
    /// Final volume constraint residual `|vf - target_vf|`.
    pub final_volume_residual: f64,
    /// Final linear-solver Euclidean residual.
    pub final_algebraic_residual: f64,
    /// Conservative interval enclosure of the CutFEM geometric domain volume
    /// (`None` when `config.certify_geometry == false`, triggering the L3
    /// falsifier).
    pub geometric_volume_enclosure: Option<(f64, f64)>,
    /// Quadrature discrepancy between `quadrature_depth` and `quadrature_depth + 1`
    /// on the domain volume.
    pub quadrature_volume_delta_rel: f64,
    /// Adjoint vs centered finite-difference audit.
    pub adjoint_fd_audit: AdjointFdAudit3d,
    /// DWR octree refinement summary.
    pub dwr_refinement: DwrRefinementReport3d,
    /// Optional Goodhart finer-rung re-evaluation.
    pub goodhart_rung: Option<GoodhartRungReport3d>,
    /// Optional independent matched-PDE body-fitted CSR Q1 cross-solve.
    pub body_fitted_cross_solve: Option<BodyFittedCrossSolve3d>,
    /// Final filtered cell densities on the terminal octree.
    pub final_filtered_densities: Vec<f64>,
    /// Final active octree leaves matching `final_filtered_densities`.
    pub final_leaves: Vec<Octant3>,
    /// Materialized 3-D signed-level-set grid of the final optimized design.
    pub final_sdf_grid: OptimizedSdfGrid3d,
}

/// Exact integer power without calling `f64::powi` (satisfies `check-powi`).
#[inline]
fn pow_u32(base: f64, exp: u32) -> f64 {
    let mut acc = 1.0_f64;
    for _ in 0..exp {
        acc *= base;
    }
    acc
}

/// SIMP stiffness scale `s(rho) = s_min + (1 - s_min) * rho^p` and derivative.
#[inline]
fn simp_scale_and_deriv(rho: f64, s_min: f64, p: u32) -> (f64, f64) {
    let r = rho.clamp(0.0, 1.0);
    let r_pm1 = if p <= 1 { 1.0 } else { pow_u32(r, p - 1) };
    let r_p = r_pm1 * r;
    let span = 1.0 - s_min;
    (s_min + span * r_p, (p as f64) * span * r_pm1)
}

/// Symmetric positive-definite volume-conserving Helmholtz filter on an
/// arbitrary 2:1-balanced adaptive 3-D octree:
/// `(diag(V) + r^2 * L_w) y = b`
/// where `w_lr = min(V_l, V_r) / d_lr^2`.
struct HelmholtzFilter3d {
    volumes: Vec<f64>,
    /// Adjacency list `(neighbor, conductance)` with `conductance = r^2 * min(V_l, V_r) / d^2`.
    adj: Vec<Vec<(usize, f64)>>,
    diag: Vec<f64>,
}

impl HelmholtzFilter3d {
    fn new(volumes: &[f64], edges: &[(usize, usize, f64)], radius_m: f64) -> Self {
        let n = volumes.len();
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut diag = volumes.to_vec();
        let r2 = radius_m * radius_m;
        if r2 > 0.0 {
            for &(l, r, dist) in edges {
                if l < n && r < n && l != r && dist > 0.0 && dist.is_finite() {
                    let w = r2 * volumes[l].min(volumes[r]) / (dist * dist);
                    adj[l].push((r, w));
                    adj[r].push((l, w));
                    diag[l] += w;
                    diag[r] += w;
                }
            }
        }
        Self {
            volumes: volumes.to_vec(),
            adj,
            diag,
        }
    }

    fn apply_matrix(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..self.volumes.len() {
            let mut sum = self.diag[i] * x[i];
            for &(j, w) in &self.adj[i] {
                sum -= w * x[j];
            }
            out[i] = sum;
        }
    }

    /// Solve `A y = rhs` by deterministic Jacobi-preconditioned CG to `1e-13`.
    fn solve_spd(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.volumes.len();
        if self.adj.iter().all(Vec::is_empty) {
            return (0..n).map(|i| rhs[i] / self.volumes[i]).collect();
        }
        let mut x: Vec<f64> = (0..n).map(|i| rhs[i] / self.diag[i]).collect();
        let mut ax = vec![0.0; n];
        self.apply_matrix(&x, &mut ax);
        let mut r: Vec<f64> = (0..n).map(|i| rhs[i] - ax[i]).collect();
        let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-30);
        let mut z: Vec<f64> = (0..n).map(|i| r[i] / self.diag[i]).collect();
        let mut p = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let mut ap = vec![0.0; n];

        for _ in 0..400 {
            let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            if r_norm <= 1.0e-13 * rhs_norm || rz <= 1.0e-300 {
                break;
            }
            self.apply_matrix(&p, &mut ap);
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if pap <= 1.0e-300 {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let mut rz_next = 0.0;
            for i in 0..n {
                z[i] = r[i] / self.diag[i];
                rz_next += r[i] * z[i];
            }
            let beta = rz_next / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_next;
        }
        x
    }

    /// Forward volume-conserving filter: `rho_tilde = A^{-1} (V * rho)`.
    fn forward(&self, rho: &[f64]) -> Vec<f64> {
        let rhs: Vec<f64> = self
            .volumes
            .iter()
            .zip(rho)
            .map(|(&v, &r)| v * r)
            .collect();
        self.solve_spd(&rhs)
            .into_iter()
            .map(|v| v.clamp(0.0, 1.0))
            .collect()
    }

    /// Exact discrete adjoint of [`Self::forward`]:
    /// `dJ/drho = V * A^{-1} (dJ/drho_tilde)`.
    fn adjoint(&self, grad_tilde: &[f64]) -> Vec<f64> {
        let w = self.solve_spd(grad_tilde);
        self.volumes
            .iter()
            .zip(&w)
            .map(|(&v, &wi)| v * wi)
            .collect()
    }
}

/// Build the passive-solid mask (cells overlapping the loaded tip pad remain
/// full solid `rho = 1.0` so the applied load is always borne by solid
/// material and cannot disconnect).
fn build_passive_mask(
    tree: &Octree3,
    leaves: &[Octant3],
    config: &TopOpt3dConfig,
) -> Result<Vec<bool>, TopOpt3dError> {
    let mut passive = vec![false; leaves.len()];
    for (idx, &leaf) in leaves.iter().enumerate() {
        let cell = tree
            .bounds(leaf, config.domain)
            .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
        let lo = cell.lo();
        let hi = cell.hi();
        let overlaps_load = (0..3).all(|a| hi[a] > config.load_box_lo[a] && lo[a] < config.load_box_hi[a]);
        if overlaps_load {
            passive[idx] = true;
        }
    }
    Ok(passive)
}

/// Compute exact material volume fraction `sum(V_i * rho_i) / sum(V_i)`.
fn volume_fraction(volumes: &[f64], rho: &[f64]) -> f64 {
    let v_tot: f64 = volumes.iter().sum();
    if v_tot <= 0.0 {
        return 0.0;
    }
    let v_mat: f64 = volumes.iter().zip(rho).map(|(v, r)| v * r).sum();
    v_mat / v_tot
}

/// Initialize raw densities with exact target volume fraction while pinning
/// passive cells to `1.0`.
fn initialize_feasible_densities(
    volumes: &[f64],
    passive: &[bool],
    target_vf: f64,
) -> Result<Vec<f64>, TopOpt3dError> {
    let v_tot: f64 = volumes.iter().sum();
    let v_target = target_vf * v_tot;
    let mut v_passive = 0.0;
    let mut v_free = 0.0;
    for (&v, &p) in volumes.iter().zip(passive) {
        if p {
            v_passive += v;
        } else {
            v_free += v;
        }
    }
    if v_free <= 0.0 {
        return Err(TopOpt3dError::InvalidInput(
            "passive load region occupies the entire design domain",
        ));
    }
    if v_passive >= v_target {
        return Err(TopOpt3dError::InvalidInput(
            "passive load region exceeds target_volume_fraction",
        ));
    }
    let free_rho = ((v_target - v_passive) / v_free).clamp(1.0e-4, 1.0);
    Ok(passive
        .iter()
        .map(|&p| if p { 1.0 } else { free_rho })
        .collect())
}

/// Optimality Criteria (Bendsøe–Sigmund) step with exact bisection enforcing
/// `sum(V_i * rho_new_i) / sum(V_i) == target_vf`.
fn oc_update(
    rho: &[f64],
    grad: &[f64],
    volumes: &[f64],
    passive: &[bool],
    target_vf: f64,
    move_limit: f64,
) -> Vec<f64> {
    let n = rho.len();
    let v_tot: f64 = volumes.iter().sum();
    let v_target = target_vf * v_tot;
    let rho_min = 1.0e-4_f64;

    // Positive sensitivity magnitudes `s_i = max(-g_i, 0) / V_i`.
    let mut sens_density = vec![0.0; n];
    let mut max_sd = 0.0_f64;
    for i in 0..n {
        if !passive[i] && volumes[i] > 0.0 {
            let sd = (-grad[i]).max(0.0) / volumes[i];
            sens_density[i] = sd;
            if sd > max_sd {
                max_sd = sd;
            }
        }
    }
    if max_sd <= 0.0 {
        return rho.to_vec();
    }

    let eval_vol = |lambda: f64, out: &mut [f64]| -> f64 {
        let mut vol = 0.0;
        for i in 0..n {
            if passive[i] {
                out[i] = 1.0;
            } else {
                let lo = (rho[i] - move_limit).max(rho_min);
                let hi = (rho[i] + move_limit).min(1.0);
                let ratio = (sens_density[i] / lambda).max(0.0);
                let cand = (rho[i] * ratio.sqrt()).clamp(lo, hi);
                out[i] = cand;
            }
            vol += volumes[i] * out[i];
        }
        vol
    };

    let mut out = vec![0.0; n];
    let mut l_lo = 1.0e-18 * max_sd;
    let mut l_hi = 1.0e6 * max_sd;

    // Bracket volume monotonically (higher lambda -> smaller volume).
    while eval_vol(l_lo, &mut out) < v_target && l_lo > 1.0e-300 {
        l_lo *= 0.1;
    }
    while eval_vol(l_hi, &mut out) > v_target && l_hi < 1.0e300 {
        l_hi *= 10.0;
    }

    for _ in 0..72 {
        let l_mid = 0.5 * (l_lo + l_hi);
        if !(l_mid > l_lo && l_mid < l_hi) {
            break;
        }
        let v_mid = eval_vol(l_mid, &mut out);
        if v_mid > v_target {
            l_lo = l_mid;
        } else {
            l_hi = l_mid;
        }
    }
    let _ = eval_vol(0.5 * (l_lo + l_hi), &mut out);
    out
}

/// Build an `AdaptiveElasticity3` operator on `tree` for `config`.
fn build_adaptive_op(
    tree: &Octree3,
    sdf: &BracketDomainSdf3,
    material: &IsotropicElastic,
    config: &TopOpt3dConfig,
    quad_depth: u32,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<AdaptiveElasticity3, TopOpt3dError> {
    let clamp_x = config.domain.lo()[0] + config.clamp_x_tol;
    let clamp = |p: [f64; 3]| p[0] <= clamp_x;
    let q_opts = QuadratureOptions3 {
        depth: quad_depth,
        ..QuadratureOptions3::default()
    };
    let mut q_cb = |_work| checkpoint();
    let mut control = QuadratureControl3::new(q_opts, &mut q_cb)
        .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
    let _ = control.set_unresolved_refinement_limit(2);
    let e_opts = ElasticityOptions3 {
        formulation: ElasticityFormulation3::Displacement,
        max_cells: config.max_leaves.max(1024),
        max_dofs: 250_000,
        ghost_gamma: config.ghost_gamma,
    };
    let op = AdaptiveElasticity3::build(
        config.domain,
        tree,
        sdf,
        material,
        &clamp,
        e_opts,
        &mut control,
    )?;
    Ok(op)
}

/// Body-force closure for `config`.
fn make_body_force(config: &TopOpt3dConfig) -> impl Fn([f64; 3]) -> [f64; 3] {
    let lo = config.load_box_lo;
    let hi = config.load_box_hi;
    let f = config.body_force_density;
    move |p: [f64; 3]| {
        if p[0] >= lo[0]
            && p[0] <= hi[0]
            && p[1] >= lo[1]
            && p[1] <= hi[1]
            && p[2] >= lo[2]
            && p[2] <= hi[2]
        {
            f
        } else {
            [0.0, 0.0, 0.0]
        }
    }
}

/// Evaluate compliance, displacement, and exact discrete self-adjoint gradient
/// `dJ/drho` on `op` for raw design variables `rho`.
fn evaluate_state_and_gradient(
    op: &mut AdaptiveElasticity3,
    filter: &HelmholtzFilter3d,
    force: &[f64],
    rho: &[f64],
    config: &TopOpt3dConfig,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<(f64, Vec<f64>, Vec<f64>, Vec<f64>, f64, usize), TopOpt3dError> {
    let rho_tilde = filter.forward(rho);
    let mut scales = Vec::with_capacity(rho_tilde.len());
    let mut dscale = Vec::with_capacity(rho_tilde.len());
    for &rt in &rho_tilde {
        let (s, ds) = simp_scale_and_deriv(rt, config.min_stiffness_scale, config.simp_penalty);
        scales.push(s);
        dscale.push(ds);
    }
    op.set_scales(&scales)?;
    let sol = op.solve_controlled(
        force,
        config.solver_tol,
        config.solver_max_iters,
        32,
        |_it| checkpoint(),
    )?;
    let q_forms = op.scale_quadratic_forms(sol.coefficients())?;
    let grad_tilde: Vec<f64> = q_forms
        .iter()
        .zip(&dscale)
        .map(|(&q, &ds)| -q * ds)
        .collect();
    let grad_raw = filter.adjoint(&grad_tilde);
    let alg_res = sol
        .residual_claim()
        .euclidean()
        .unwrap_or(f64::INFINITY);
    Ok((
        sol.compliance(),
        sol.coefficients().to_vec(),
        rho_tilde,
        grad_raw,
        alg_res,
        sol.iterations(),
    ))
}

/// Verify the analytical self-adjoint compliance gradient (including the
/// Helmholtz filter adjoint) against centered finite differences on selected
/// interior non-passive cells.
fn verify_adjoint_fd(
    op: &mut AdaptiveElasticity3,
    filter: &HelmholtzFilter3d,
    force: &[f64],
    rho: &[f64],
    grad_adj: &[f64],
    passive: &[bool],
    config: &TopOpt3dConfig,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<AdjointFdAudit3d, TopOpt3dError> {
    if config.adjoint_fd_probes == 0 {
        return Ok(AdjointFdAudit3d {
            probes_checked: 0,
            max_rel_error: 0.0,
            all_signs_match: true,
        });
    }
    // Select evenly spaced non-passive interior cells with significant gradient.
    let mut candidates: Vec<(usize, f64)> = (0..rho.len())
        .filter(|&i| !passive[i] && rho[i] > 0.05 && rho[i] < 0.95 && grad_adj[i].abs() > 1.0e-18)
        .map(|i| (i, grad_adj[i].abs()))
        .collect();
    if candidates.is_empty() {
        candidates = (0..rho.len())
            .filter(|&i| !passive[i] && grad_adj[i].abs() > 1.0e-18)
            .map(|i| (i, grad_adj[i].abs()))
            .collect();
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let n_probes = config.adjoint_fd_probes.min(candidates.len());
    let eps = 1.0e-5_f64;
    let mut max_rel_error = 0.0_f64;
    let mut all_signs_match = true;
    let mut rho_pert = rho.to_vec();

    for &(cell_idx, _) in candidates.iter().take(n_probes) {
        if checkpoint().is_break() {
            return Err(TopOpt3dError::Cancelled);
        }
        let r0 = rho[cell_idx];
        let step = eps.min(0.5 * (1.0 - r0).min(r0).max(1.0e-6));
        rho_pert[cell_idx] = (r0 + step).min(1.0);
        let rt_plus = filter.forward(&rho_pert);
        let s_plus: Vec<f64> = rt_plus
            .iter()
            .map(|&rt| simp_scale_and_deriv(rt, config.min_stiffness_scale, config.simp_penalty).0)
            .collect();
        op.set_scales(&s_plus)?;
        let j_plus = op
            .solve_controlled(
                force,
                config.solver_tol.min(1.0e-10),
                config.solver_max_iters,
                32,
                |_| checkpoint(),
            )?
            .compliance();

        rho_pert[cell_idx] = (r0 - step).max(0.0);
        let actual_span = ((r0 + step).min(1.0)) - ((r0 - step).max(0.0));
        let rt_minus = filter.forward(&rho_pert);
        let s_minus: Vec<f64> = rt_minus
            .iter()
            .map(|&rt| simp_scale_and_deriv(rt, config.min_stiffness_scale, config.simp_penalty).0)
            .collect();
        op.set_scales(&s_minus)?;
        let j_minus = op
            .solve_controlled(
                force,
                config.solver_tol.min(1.0e-10),
                config.solver_max_iters,
                32,
                |_| checkpoint(),
            )?
            .compliance();
        rho_pert[cell_idx] = r0;

        let g_fd = (j_plus - j_minus) / actual_span;
        let g_an = grad_adj[cell_idx];
        if g_fd * g_an <= 0.0 {
            all_signs_match = false;
        }
        let rel = (g_an - g_fd).abs() / g_fd.abs().max(1.0e-15);
        if rel > max_rel_error {
            max_rel_error = rel;
        }
    }

    Ok(AdjointFdAudit3d {
        probes_checked: n_probes,
        max_rel_error,
        all_signs_match,
    })
}

/// Compute per-coarse-cell DWR indicators via `AdaptiveTransfer3::cell_residuals`
/// on a uniformly enriched child octree (or interface-enriched octree), then
/// perform Dörfler marking and 2:1-balanced octree refinement.
#[allow(clippy::too_many_arguments)]
fn perform_dwr_refinement(
    tree: &Octree3,
    coarse_op: &AdaptiveElasticity3,
    u_coarse: &[f64],
    rho_coarse: &[f64],
    sdf: &BracketDomainSdf3,
    material: &IsotropicElastic,
    config: &TopOpt3dConfig,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<(Octree3, AdaptiveElasticity3, Vec<f64>, DwrRefinementReport3d), TopOpt3dError> {
    let coarse_leaves = coarse_op.leaves();
    let coarse_cells = coarse_leaves.len();

    // Candidate cells eligible for refinement (level < max_level).
    let refinable: Vec<Octant3> = coarse_leaves
        .iter()
        .copied()
        .filter(|c| c.level() < config.max_level)
        .collect();
    if refinable.is_empty() {
        return Err(TopOpt3dError::InvalidInput(
            "no cells below max_level available for DWR refinement",
        ));
    }

    // Build a DWR-enrichment probe octree refining the refinable cells
    // (bounded by max_leaves; if full uniform enrichment exceeds max_leaves,
    // probe the top-energy / interface subset first).
    let needed_full = coarse_cells.saturating_add(7 * refinable.len());
    let probe_marks: Vec<Octant3> = if needed_full <= config.max_leaves {
        refinable.clone()
    } else {
        // Prioritize highest strain-energy cells + interface band within budget.
        let q_forms = coarse_op.scale_quadratic_forms(u_coarse)?;
        let mut ranked: Vec<(usize, f64)> = coarse_leaves
            .iter()
            .enumerate()
            .filter(|(_, c)| c.level() < config.max_level)
            .map(|(i, _)| (i, (q_forms[i] * coarse_op.scales()[i]).abs()))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let cap = (config.max_leaves.saturating_sub(coarse_cells)) / 10;
        ranked
            .into_iter()
            .take(cap.max(1))
            .map(|(i, _)| coarse_leaves[i])
            .collect()
    };

    let probe_tree = tree
        .refined(&probe_marks, || checkpoint())
        .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
    let mut probe_op = build_adaptive_op(
        &probe_tree,
        sdf,
        material,
        config,
        config.quadrature_depth,
        checkpoint,
    )?;
    let (inherited_scales, u_prol, probe_parents) = {
        let probe_transfer = AdaptiveTransfer3::new(coarse_op, &probe_op, 1_000_000, || checkpoint())?;
        let inherited_scales = probe_transfer.inherited_scales();
        let u_prol = probe_transfer.prolongate(u_coarse, || checkpoint())?;
        let probe_parents = probe_transfer.parents().to_vec();
        (inherited_scales, u_prol, probe_parents)
    };
    probe_op.set_scales(&inherited_scales)?;

    let body = make_body_force(config);
    let probe_force = probe_op.body_load(&body, || checkpoint())?;
    let sol_probe = probe_op.solve_controlled(
        &probe_force,
        config.solver_tol,
        config.solver_max_iters,
        32,
        |_| checkpoint(),
    )?;
    let cell_res = probe_op.cell_residuals(&u_prol, sol_probe.coefficients(), &body, || checkpoint())?;

    // Aggregate localized DWR weak residuals onto coarse parents.
    let mut parent_eta = vec![0.0_f64; coarse_cells];
    for (&parent, res) in probe_parents.iter().zip(&cell_res) {
        parent_eta[parent] += res.residual();
    }
    let abs_eta: Vec<f64> = parent_eta.iter().map(|v| v.abs()).collect();
    let total_dwr_indicator: f64 = abs_eta.iter().sum();

    // Dörfler marking on refinable coarse cells (preferring high DWR error).
    let mut ranked: Vec<(usize, f64)> = coarse_leaves
        .iter()
        .enumerate()
        .filter(|(_, c)| c.level() < config.max_level)
        .map(|(i, _)| (i, abs_eta[i]))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let target_eta = config.dorfler_fraction * total_dwr_indicator;
    let mut acc_eta = 0.0_f64;
    let mut marked: Vec<Octant3> = Vec::new();
    let max_marks = ((config.max_leaves.saturating_sub(coarse_cells)) / 8).max(1);
    for (idx, eta) in ranked {
        marked.push(coarse_leaves[idx]);
        acc_eta += eta;
        if (acc_eta >= target_eta && !marked.is_empty()) || marked.len() >= max_marks {
            break;
        }
    }

    let fine_tree = tree
        .refined(&marked, || checkpoint())
        .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
    let fine_op = build_adaptive_op(
        &fine_tree,
        sdf,
        material,
        config,
        config.quadrature_depth,
        checkpoint,
    )?;
    let fine_transfer = AdaptiveTransfer3::new(coarse_op, &fine_op, 1_000_000, || checkpoint())?;
    let fine_rho: Vec<f64> = fine_transfer
        .parents()
        .iter()
        .map(|&p| rho_coarse[p])
        .collect();
    let fine_cells = fine_op.cells();

    let report = DwrRefinementReport3d {
        executed: true,
        coarse_cells,
        fine_cells,
        marked_cells: marked.len(),
        total_dwr_indicator,
    };
    Ok((fine_tree, fine_op, fine_rho, report))
}

/// Goodhart finer-rung verification: refine the terminal octree by one level
/// (or refine the top-energy / interface band within `max_leaves`), inherit
/// the EXACT physical scales via `AdaptiveTransfer3::inherited_scales()`,
/// re-solve equilibrium, and measure the compliance delta.
fn run_goodhart_check(
    tree: &Octree3,
    op: &AdaptiveElasticity3,
    coarse_compliance: f64,
    sdf: &BracketDomainSdf3,
    material: &IsotropicElastic,
    config: &TopOpt3dConfig,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<GoodhartRungReport3d, TopOpt3dError> {
    let leaves = op.leaves();

    // Directly mark cells in `tree` below `config.max_level` if available,
    // otherwise refine `base_level + 1` uniform rung for the Goodhart check.
    let refinable: Vec<Octant3> = leaves
        .iter()
        .copied()
        .filter(|c| c.level() < config.max_level)
        .collect();
    let (fine_tree, fine_op, fine_scales) = if !refinable.is_empty() {
        let cap = ((config.max_leaves.saturating_sub(leaves.len())) / 8).max(1);
        let marks: Vec<Octant3> = refinable.into_iter().take(cap).collect();
        let ft = tree
            .refined(&marks, || checkpoint())
            .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
        let fop = build_adaptive_op(&ft, sdf, material, config, config.quadrature_depth, checkpoint)?;
        let xfer = AdaptiveTransfer3::new(op, &fop, 1_000_000, || checkpoint())?;
        let fs = xfer.inherited_scales();
        (ft, fop, fs)
    } else {
        // Every leaf is already at `max_level`: build a fresh uniform octree at
        // `max_level + 1` (capped at MAX_TOPOPT3D_LEVEL) and inherit scales by
        // ancestor lookup.
        let next_lvl = (config.max_level + 1).min(MAX_TOPOPT3D_LEVEL);
        let max_l = (1usize << (3 * u32::from(next_lvl))).max(config.max_leaves);
        let ft = Octree3::uniform(next_lvl, next_lvl, max_l)
            .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
        let mut fine_cfg = config.clone();
        fine_cfg.max_leaves = max_l;
        let fop = build_adaptive_op(&ft, sdf, material, &fine_cfg, config.quadrature_depth, checkpoint)?;
        let xfer = AdaptiveTransfer3::new(op, &fop, 2_000_000, || checkpoint())?;
        let fs = xfer.inherited_scales();
        (ft, fop, fs)
    };
    let _ = fine_tree;

    let mut fine_op = fine_op;
    fine_op.set_scales(&fine_scales)?;
    let body = make_body_force(config);
    let fine_force = fine_op.body_load(&body, || checkpoint())?;
    let sol = fine_op.solve_controlled(
        &fine_force,
        config.solver_tol,
        config.solver_max_iters,
        32,
        |_| checkpoint(),
    )?;
    let fine_compliance = sol.compliance();
    let relative_delta =
        (fine_compliance - coarse_compliance).abs() / fine_compliance.abs().max(1.0e-30);
    let fine_residual = sol.residual_claim().euclidean().unwrap_or(f64::INFINITY);

    Ok(GoodhartRungReport3d {
        coarse_compliance,
        fine_compliance,
        relative_delta,
        fine_cells: fine_op.cells(),
        fine_residual,
    })
}

/// Independent matched-PDE 3-D Q1 hexahedral finite-element cross-solve in
/// canonical `fs_sparse::Csr` format (zero shared assembly code with
/// `CutElasticity3`!). Evaluates the exact same physical stiffness distribution,
/// box clamp, and body force on a uniform body-fitted hexahedral mesh at
/// `config.base_level` (matching the uniform projection of the final design).
fn run_independent_body_fitted_cross_solve(
    tree: &Octree3,
    op: &AdaptiveElasticity3,
    material: &IsotropicElastic,
    config: &TopOpt3dConfig,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<BodyFittedCrossSolve3d, TopOpt3dError> {
    // Evaluate CutFEM on a uniform grid at `base_level` with volume-averaged
    // scales projected from the terminal octree, then compare against a 100%
    // independent body-fitted CSR Q1 hex assembly on that exact same grid.
    let side = 1usize << u32::from(config.base_level);
    let n_cells = side * side * side;
    let mut cell_scale_num = vec![0.0_f64; n_cells];
    let mut cell_scale_den = vec![0.0_f64; n_cells];

    let leaves = op.leaves();
    let vols = op.volumes();
    let scales = op.scales();
    let lo = config.domain.lo();
    let hi = config.domain.hi();
    let span = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];

    for ((&leaf, &vol), &sc) in leaves.iter().zip(&vols).zip(scales) {
        let cell = tree
            .bounds(leaf, config.domain)
            .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
        let mid = [
            0.5 * (cell.lo()[0] + cell.hi()[0]),
            0.5 * (cell.lo()[1] + cell.hi()[1]),
            0.5 * (cell.lo()[2] + cell.hi()[2]),
        ];
        let ix = (((mid[0] - lo[0]) / span[0]) * (side as f64)).floor().clamp(0.0, (side - 1) as f64) as usize;
        let iy = (((mid[1] - lo[1]) / span[1]) * (side as f64)).floor().clamp(0.0, (side - 1) as f64) as usize;
        let iz = (((mid[2] - lo[2]) / span[2]) * (side as f64)).floor().clamp(0.0, (side - 1) as f64) as usize;
        let flat = ix + side * (iy + side * iz);
        cell_scale_num[flat] += vol * sc;
        cell_scale_den[flat] += vol;
    }

    let box_sdf = BracketDomainSdf3::new(DomainGeometry3d::Box)?;
    let uni_tree = Octree3::uniform(config.base_level, config.base_level, n_cells)
        .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
    let mut uni_cfg = config.clone();
    uni_cfg.geometry = DomainGeometry3d::Box;
    uni_cfg.ghost_gamma = 0.0;
    let mut uni_op = build_adaptive_op(&uni_tree, &box_sdf, material, &uni_cfg, 0, checkpoint)?;
    let uni_leaves = uni_op.leaves().to_vec();
    let mut uni_scales = vec![config.min_stiffness_scale; uni_leaves.len()];
    for (idx, &leaf) in uni_leaves.iter().enumerate() {
        let idx3 = leaf.index();
        let flat = (idx3[0] as usize)
            + side * ((idx3[1] as usize) + side * (idx3[2] as usize));
        if cell_scale_den[flat] > 0.0 {
            uni_scales[idx] = (cell_scale_num[flat] / cell_scale_den[flat])
                .clamp(config.min_stiffness_scale, 1.0);
        }
    }
    uni_op.set_scales(&uni_scales)?;
    let body = make_body_force(&uni_cfg);
    let uni_force = uni_op.body_load(&body, || checkpoint())?;
    let cutfem_compliance = uni_op
        .solve_controlled(
            &uni_force,
            config.solver_tol,
            config.solver_max_iters,
            32,
            |_| checkpoint(),
        )?
        .compliance();

    // Now build a 100% independent 3-D Q1 hex CSR stiffness matrix `K_bf`
    // and load vector `f_bf` using standard 2x2x2 Gauss-Legendre integration.
    let hx = span[0] / (side as f64);
    let hy = span[1] / (side as f64);
    let hz = span[2] / (side as f64);
    let (lambda, mu) = material.lame();
    let dmat = [
        [lambda + 2.0 * mu, lambda, lambda, 0.0, 0.0, 0.0],
        [lambda, lambda + 2.0 * mu, lambda, 0.0, 0.0, 0.0],
        [lambda, lambda, lambda + 2.0 * mu, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, mu, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, mu, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, mu],
    ];

    // Reference 24x24 Q1 hex stiffness matrix for cell `(hx, hy, hz)`.
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let mut ke_ref = [[0.0_f64; 24]; 24];
    let det_j = 0.125 * hx * hy * hz;
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let mut b = [[0.0_f64; 24]; 6];
                for corner in 0..8 {
                    let sx = if (corner & 1) == 0 { -1.0 } else { 1.0 };
                    let sy = if (corner & 2) == 0 { -1.0 } else { 1.0 };
                    let sz = if (corner & 4) == 0 { -1.0 } else { 1.0 };
                    let dndx = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * (2.0 / hx);
                    let dndy = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta) * (2.0 / hy);
                    let dndz = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz * (2.0 / hz);
                    let c0 = 3 * corner;
                    b[0][c0] = dndx;
                    b[1][c0 + 1] = dndy;
                    b[2][c0 + 2] = dndz;
                    b[3][c0] = dndy;
                    b[3][c0 + 1] = dndx;
                    b[4][c0 + 1] = dndz;
                    b[4][c0 + 2] = dndy;
                    b[5][c0] = dndz;
                    b[5][c0 + 2] = dndx;
                }
                for i in 0..24 {
                    let mut db = [0.0_f64; 6];
                    for r in 0..6 {
                        for c in 0..6 {
                            db[r] += dmat[r][c] * b[c][i];
                        }
                    }
                    for j in 0..24 {
                        let mut s = 0.0;
                        for r in 0..6 {
                            s += b[r][j] * db[r];
                        }
                        ke_ref[i][j] += det_j * s;
                    }
                }
            }
        }
    }

    let n_grid = side + 1;
    let n_nodes = n_grid * n_grid * n_grid;
    let n_dofs = 3 * n_nodes;
    let node_id = |ix: usize, iy: usize, iz: usize| ix + n_grid * (iy + n_grid * iz);
    let mut fixed = vec![false; n_nodes];
    for iz in 0..n_grid {
        for iy in 0..n_grid {
            for ix in 0..n_grid {
                let x = lo[0] + (ix as f64) * hx;
                if x <= lo[0] + config.clamp_x_tol {
                    fixed[node_id(ix, iy, iz)] = true;
                }
            }
        }
    }

    let mut entries: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut rhs = vec![0.0_f64; n_dofs];
    for iz in 0..side {
        for iy in 0..side {
            for ix in 0..side {
                if checkpoint().is_break() {
                    return Err(TopOpt3dError::Cancelled);
                }
                let flat = ix + side * (iy + side * iz);
                let sc = if cell_scale_den[flat] > 0.0 {
                    (cell_scale_num[flat] / cell_scale_den[flat])
                        .clamp(config.min_stiffness_scale, 1.0)
                } else {
                    config.min_stiffness_scale
                };
                let corners = [
                    node_id(ix, iy, iz),
                    node_id(ix + 1, iy, iz),
                    node_id(ix, iy + 1, iz),
                    node_id(ix + 1, iy + 1, iz),
                    node_id(ix, iy, iz + 1),
                    node_id(ix + 1, iy, iz + 1),
                    node_id(ix, iy + 1, iz + 1),
                    node_id(ix + 1, iy + 1, iz + 1),
                ];
                for a in 0..8 {
                    let na = corners[a];
                    if fixed[na] {
                        continue;
                    }
                    for b_idx in 0..8 {
                        let nb = corners[b_idx];
                        if fixed[nb] {
                            continue;
                        }
                        for ca in 0..3 {
                            let row = 3 * na + ca;
                            let li = 3 * a + ca;
                            for cb in 0..3 {
                                let col = 3 * nb + cb;
                                let lj = 3 * b_idx + cb;
                                *entries.entry((row, col)).or_insert(0.0) += sc * ke_ref[li][lj];
                            }
                        }
                    }
                }
                // Integrate body force via 2x2x2 Gauss quadrature.
                let x0 = lo[0] + (ix as f64) * hx;
                let y0 = lo[1] + (iy as f64) * hy;
                let z0 = lo[2] + (iz as f64) * hz;
                for &xi in &gp {
                    for &eta in &gp {
                        for &zeta in &gp {
                            let px = x0 + 0.5 * (1.0 + xi) * hx;
                            let py = y0 + 0.5 * (1.0 + eta) * hy;
                            let pz = z0 + 0.5 * (1.0 + zeta) * hz;
                            let bf = body([px, py, pz]);
                            if bf == [0.0, 0.0, 0.0] {
                                continue;
                            }
                            for a in 0..8 {
                                let na = corners[a];
                                if fixed[na] {
                                    continue;
                                }
                                let sx = if (a & 1) == 0 { -1.0 } else { 1.0 };
                                let sy = if (a & 2) == 0 { -1.0 } else { 1.0 };
                                let sz = if (a & 4) == 0 { -1.0 } else { 1.0 };
                                let n_val =
                                    0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta);
                                for c in 0..3 {
                                    rhs[3 * na + c] += det_j * n_val * bf[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Put identity rows on fixed DOFs.
    for (n_idx, &is_fixed) in fixed.iter().enumerate() {
        if is_fixed {
            for c in 0..3 {
                let d = 3 * n_idx + c;
                entries.insert((d, d), 1.0);
                rhs[d] = 0.0;
            }
        }
    }

    let mut row_ptr = vec![0usize; n_dofs + 1];
    let mut col_idx = Vec::with_capacity(entries.len());
    let mut vals = Vec::with_capacity(entries.len());
    let mut inv_diag = vec![1.0_f64; n_dofs];
    for (&(r, c), &v) in &entries {
        row_ptr[r + 1] += 1;
        col_idx.push(c);
        vals.push(v);
        if r == c && v > 0.0 {
            inv_diag[r] = 1.0 / v;
        }
    }
    for r in 0..n_dofs {
        row_ptr[r + 1] += row_ptr[r];
    }
    let csr = Csr::from_parts(n_dofs, n_dofs, row_ptr, col_idx, vals);

    // Deterministic Jacobi-preconditioned CG on `csr`.
    let mut u = vec![0.0_f64; n_dofs];
    let mut r = rhs.clone();
    let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if rhs_norm <= 0.0 {
        return Err(TopOpt3dError::CrossSolveFailed("zero load vector"));
    }
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(ri, di)| ri * di).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let mut ap = vec![0.0_f64; n_dofs];

    for iter in 0..config.solver_max_iters {
        if iter % 32 == 0 && checkpoint().is_break() {
            return Err(TopOpt3dError::Cancelled);
        }
        let rel_res = r.iter().map(|v| v * v).sum::<f64>().sqrt() / rhs_norm;
        if rel_res <= config.solver_tol {
            break;
        }
        csr.spmv(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap <= 0.0 || !pap.is_finite() {
            return Err(TopOpt3dError::CrossSolveFailed("non-SPD stiffness matrix"));
        }
        let alpha = rz / pap;
        for i in 0..n_dofs {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let mut rz_next = 0.0;
        for i in 0..n_dofs {
            z[i] = r[i] * inv_diag[i];
            rz_next += r[i] * z[i];
        }
        let beta = rz_next / rz.max(1.0e-300);
        for i in 0..n_dofs {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_next;
    }

    // Recompute exact Euclidean residual `||b - A u|| / ||b||`.
    csr.spmv(&u, &mut ap);
    let true_res = rhs
        .iter()
        .zip(&ap)
        .map(|(bi, aui)| {
            let d = bi - aui;
            d * d
        })
        .sum::<f64>()
        .sqrt()
        / rhs_norm;
    if !true_res.is_finite() || true_res > config.solver_tol * 100.0 {
        return Err(TopOpt3dError::CrossSolveFailed(
            "independent CSR Q1 solver did not converge",
        ));
    }

    let bf_compliance: f64 = rhs.iter().zip(&u).map(|(bi, ui)| bi * ui).sum();
    let relative_delta =
        (bf_compliance - cutfem_compliance).abs() / bf_compliance.abs().max(1.0e-30);

    Ok(BodyFittedCrossSolve3d {
        cutfem_compliance,
        body_fitted_compliance: bf_compliance,
        relative_delta,
        solver_residual: true_res,
        active_dofs: n_dofs,
    })
}

/// Convert the terminal octree filtered density field into a smooth rectilinear
/// 3-D level-set grid (`phi <= 0` inside solid material, `phi > 0` in void).
fn build_final_sdf_grid(
    tree: &Octree3,
    leaves: &[Octant3],
    rho_tilde: &[f64],
    domain: HexCell,
    max_level: u8,
) -> Result<OptimizedSdfGrid3d, TopOpt3dError> {
    let grid_level = max_level.min(4);
    let side = 1usize << u32::from(grid_level);
    let shape = [side + 1, side + 1, side + 1];
    let lo = domain.lo();
    let hi = domain.hi();
    let spacing = [
        (hi[0] - lo[0]) / (side as f64),
        (hi[1] - lo[1]) / (side as f64),
        (hi[2] - lo[2]) / (side as f64),
    ];
    let char_len = spacing[0].min(spacing[1]).min(spacing[2]);

    // Deposit each octree leaf's density onto covered rectilinear grid knots by
    // volume-weighted averaging so the nodal field is smooth and deterministic.
    let n_knots = shape[0] * shape[1] * shape[2];
    let mut num = vec![0.0_f64; n_knots];
    let mut den = vec![0.0_f64; n_knots];
    let idx_flat = |ix: usize, iy: usize, iz: usize| ix + shape[0] * (iy + shape[1] * iz);

    for (&leaf, &rt) in leaves.iter().zip(rho_tilde) {
        let cell = tree
            .bounds(leaf, domain)
            .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
        let clo = cell.lo();
        let chi = cell.hi();
        let cvol = (chi[0] - clo[0]) * (chi[1] - clo[1]) * (chi[2] - clo[2]);
        let ix0 = ((clo[0] - lo[0]) / spacing[0]).floor().clamp(0.0, side as f64) as usize;
        let ix1 = ((chi[0] - lo[0]) / spacing[0]).ceil().clamp(0.0, side as f64) as usize;
        let iy0 = ((clo[1] - lo[1]) / spacing[1]).floor().clamp(0.0, side as f64) as usize;
        let iy1 = ((chi[1] - lo[1]) / spacing[1]).ceil().clamp(0.0, side as f64) as usize;
        let iz0 = ((clo[2] - lo[2]) / spacing[2]).floor().clamp(0.0, side as f64) as usize;
        let iz1 = ((chi[2] - lo[2]) / spacing[2]).ceil().clamp(0.0, side as f64) as usize;
        for iz in iz0..=iz1 {
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    let f = idx_flat(ix, iy, iz);
                    num[f] += cvol * rt;
                    den[f] += cvol;
                }
            }
        }
    }

    // Level-set threshold `rho = 0.5`: negative inside solid (`rho > 0.5`),
    // positive in void (`rho < 0.5`), scaled to physical distance units.
    let mut samples = vec![char_len; n_knots];
    for i in 0..n_knots {
        if den[i] > 0.0 {
            let rho_node = (num[i] / den[i]).clamp(0.0, 1.0);
            samples[i] = (0.5 - rho_node) * (2.0 * char_len);
        }
    }

    Ok(OptimizedSdfGrid3d {
        origin: lo,
        spacing,
        shape,
        samples,
    })
}

/// Run the full 3-D adaptive octree CutFEM topology optimization pipeline.
pub fn optimize_3d_cantilever(
    config: &TopOpt3dConfig,
    checkpoint: &mut dyn FnMut() -> ControlFlow<()>,
) -> Result<TopOpt3dReport, TopOpt3dError> {
    config.validate()?;
    if checkpoint().is_break() {
        return Err(TopOpt3dError::Cancelled);
    }

    let material = IsotropicElastic::new(config.youngs_pa, config.poisson, config.strain_limit)
        .map_err(|e| TopOpt3dError::Material(e.to_string()))?;
    let sdf = BracketDomainSdf3::new(config.geometry)?;

    let mut tree = Octree3::uniform(config.base_level, config.max_level, config.max_leaves)
        .map_err(|e| TopOpt3dError::CutFem(e.to_string()))?;
    let mut op = build_adaptive_op(
        &tree,
        &sdf,
        &material,
        config,
        config.quadrature_depth,
        checkpoint,
    )?;

    // Measure quadrature convergence delta on the domain volume (depth vs depth+1).
    let vol_base: f64 = op.volumes().iter().sum();
    let vol_enriched: f64 = if config.quadrature_depth < 6 {
        let op_q = build_adaptive_op(
            &tree,
            &sdf,
            &material,
            config,
            config.quadrature_depth + 1,
            checkpoint,
        )?;
        op_q.volumes().iter().sum()
    } else {
        vol_base
    };
    let quadrature_volume_delta_rel =
        (vol_enriched - vol_base).abs() / vol_enriched.abs().max(1.0e-30);

    let body = make_body_force(config);
    let mut force = op.body_load(&body, || checkpoint())?;
    let mut volumes = op.volumes();
    let mut passive = build_passive_mask(&tree, op.leaves(), config)?;
    let mut filter = HelmholtzFilter3d::new(&volumes, op.filter_edges(), config.filter_radius_m);

    // 1. Equal-material / equal-load FEASIBLE BASELINE (`rho_i = target_vf`
    //    on free cells, `1.0` on passive load pad, exact total volume = target).
    let mut rho = initialize_feasible_densities(&volumes, &passive, config.target_volume_fraction)?;
    let (mut curr_j, mut curr_u, mut curr_rho_tilde, mut curr_grad, mut curr_res, curr_cg) =
        evaluate_state_and_gradient(&mut op, &filter, &force, &rho, config, checkpoint)?;
    let base_vf = volume_fraction(&volumes, &curr_rho_tilde);
    let base_vres = (base_vf - config.target_volume_fraction).abs();

    let baseline = Baseline3dResult {
        compliance: curr_j,
        volume_fraction: base_vf,
        volume_residual: base_vres,
        algebraic_residual: curr_res,
        solver_iterations: curr_cg,
    };

    // 2. Centered finite-difference check of the self-adjoint + filter gradient
    //    at the initial interior feasible point (where sensitivities are smooth
    //    and strictly interior to `(0, 1)`).
    let adjoint_fd_audit = verify_adjoint_fd(
        &mut op,
        &filter,
        &force,
        &rho,
        &curr_grad,
        &passive,
        config,
        checkpoint,
    )?;

    let mut iterations = Vec::with_capacity(config.iterations + 1);
    iterations.push(TopOpt3dIterRecord {
        iteration: 0,
        compliance: curr_j,
        volume_fraction: base_vf,
        volume_residual: base_vres,
        algebraic_residual: curr_res,
        solver_iterations: curr_cg,
        active_cells: op.cells(),
        cells_refined: 0,
        max_density_change: 0.0,
        accepted: true,
    });

    let mut dwr_refinement = DwrRefinementReport3d {
        executed: false,
        coarse_cells: op.cells(),
        fine_cells: op.cells(),
        marked_cells: 0,
        total_dwr_indicator: 0.0,
    };

    // 3. Topology optimization loop with optional DWR octree refinement.
    for iter in 1..=config.iterations {
        if checkpoint().is_break() {
            return Err(TopOpt3dError::Cancelled);
        }

        let mut cells_refined = 0usize;
        if config.dwr_refine_at_iter == Some(iter) && config.base_level < config.max_level {
            let (new_tree, new_op, new_rho, dwr_rep) = perform_dwr_refinement(
                &tree,
                &op,
                &curr_u,
                &rho,
                &sdf,
                &material,
                config,
                checkpoint,
            )?;
            cells_refined = dwr_rep.marked_cells;
            dwr_refinement = dwr_rep;
            tree = new_tree;
            op = new_op;
            rho = new_rho;
            force = op.body_load(&body, || checkpoint())?;
            volumes = op.volumes();
            passive = build_passive_mask(&tree, op.leaves(), config)?;
            filter = HelmholtzFilter3d::new(&volumes, op.filter_edges(), config.filter_radius_m);
            // Re-evaluate current design on the refined octree so step
            // acceptance compares apples to apples on the new mesh.
            let (j_r, u_r, rt_r, g_r, res_r, _) =
                evaluate_state_and_gradient(&mut op, &filter, &force, &rho, config, checkpoint)?;
            curr_j = j_r;
            curr_u = u_r;
            curr_rho_tilde = rt_r;
            curr_grad = g_r;
            curr_res = res_r;
        }

        // Optimality-criteria update with bounded move-limit halving safeguard.
        let mut step_move = config.move_limit;
        let mut accepted = false;
        let mut trial_j = curr_j;
        let mut trial_u = curr_u.clone();
        let mut trial_rt = curr_rho_tilde.clone();
        let mut trial_grad = curr_grad.clone();
        let mut trial_res = curr_res;
        let mut trial_cg = 0usize;
        let mut trial_rho = rho.clone();

        for _attempt in 0..4 {
            let cand = oc_update(
                &rho,
                &curr_grad,
                &volumes,
                &passive,
                config.target_volume_fraction,
                step_move,
            );
            let (j_c, u_c, rt_c, g_c, res_c, cg_c) =
                evaluate_state_and_gradient(&mut op, &filter, &force, &cand, config, checkpoint)?;
            trial_cg += cg_c;
            if j_c <= curr_j * (1.0 + 1.0e-10) {
                trial_j = j_c;
                trial_u = u_c;
                trial_rt = rt_c;
                trial_grad = g_c;
                trial_res = res_c;
                trial_rho = cand;
                accepted = true;
                break;
            }
            step_move *= 0.5;
        }

        let dmax = if accepted {
            rho.iter()
                .zip(&trial_rho)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
        } else {
            0.0
        };

        if accepted {
            rho = trial_rho;
            curr_j = trial_j;
            curr_u = trial_u;
            curr_rho_tilde = trial_rt;
            curr_grad = trial_grad;
            curr_res = trial_res;
        }

        let vf = volume_fraction(&volumes, &curr_rho_tilde);
        let vres = (vf - config.target_volume_fraction).abs();
        iterations.push(TopOpt3dIterRecord {
            iteration: iter,
            compliance: curr_j,
            volume_fraction: vf,
            volume_residual: vres,
            algebraic_residual: curr_res,
            solver_iterations: trial_cg,
            active_cells: op.cells(),
            cells_refined,
            max_density_change: dmax,
            accepted,
        });

        if accepted && dmax < 1.0e-4 && iter > config.dwr_refine_at_iter.unwrap_or(0) {
            break;
        }
    }

    // Ensure `op` carries the final accepted scales before downstream audits.
    let final_scales: Vec<f64> = curr_rho_tilde
        .iter()
        .map(|&rt| simp_scale_and_deriv(rt, config.min_stiffness_scale, config.simp_penalty).0)
        .collect();
    op.set_scales(&final_scales)?;

    let geometric_volume_enclosure = if config.certify_geometry {
        let vb = op.volume_bounds();
        Some((vb.lo(), vb.hi()))
    } else {
        None
    };

    let goodhart_rung = if config.run_goodhart_rung {
        Some(run_goodhart_check(
            &tree,
            &op,
            curr_j,
            &sdf,
            &material,
            config,
            checkpoint,
        )?)
    } else {
        None
    };

    let body_fitted_cross_solve = if config.run_body_fitted_cross_solve {
        Some(run_independent_body_fitted_cross_solve(
            &tree,
            &op,
            &material,
            config,
            checkpoint,
        )?)
    } else {
        None
    };

    let final_leaves = op.leaves().to_vec();
    let final_sdf_grid = build_final_sdf_grid(
        &tree,
        &final_leaves,
        &curr_rho_tilde,
        config.domain,
        config.max_level,
    )?;

    let final_vf = volume_fraction(&volumes, &curr_rho_tilde);
    let final_vres = (final_vf - config.target_volume_fraction).abs();
    let compliance_improvement_frac =
        (baseline.compliance - curr_j) / baseline.compliance.abs().max(1.0e-30);

    Ok(TopOpt3dReport {
        config: config.clone(),
        baseline,
        iterations,
        final_compliance: curr_j,
        compliance_improvement_frac,
        final_volume_fraction: final_vf,
        final_volume_residual: final_vres,
        final_algebraic_residual: curr_res,
        geometric_volume_enclosure,
        quadrature_volume_delta_rel,
        adjoint_fd_audit,
        dwr_refinement,
        goodhart_rung,
        body_fitted_cross_solve,
        final_filtered_densities: curr_rho_tilde,
        final_leaves,
        final_sdf_grid,
    })
}
