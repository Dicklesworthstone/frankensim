//! Two-lane nonlinear 2-D planar magnetostatics honesty:
//!
//! 1. **Potential-based lane** ([`verify_potential_lane_receipt`]): certifies
//!    an accepted [`PlanarNonlinearField`] by checking cellwise Hessian
//!    symmetry, strict convexity eigenvalue bounds (`lambda_min > 0`), and
//!    exact Legendre duality `w(B) + w*(H) = B · H`. Only this lane carries
//!    stored-energy, coenergy, and virtual-work force authority.
//! 2. **Strongly monotone nonintegrable `H(B)` lane**
//!    ([`PlanarMonotoneMagnetostatics`]): solves `-div(rot^T H(rot A_z)) = J_z`
//!    for general nonsymmetric, nonintegrable constitutive laws (`curl_B H != 0`)
//!    whose symmetric Jacobian part `sym(dH/dB)` is strictly positive definite
//!    (`lambda_min >= alpha > 0`). Uses `fs_feec::block::weighted_aniso_skew_matrix_2d`
//!    for the exact nonsymmetric Fréchet tangent and `fs_solver::FgmresState`
//!    with residual-norm backtracking and per-iteration globalization logs.
//!    Explicitly **refuses** stored-energy, coenergy, and virtual-work force
//!    claims unless a potential is separately proved.
//! 3. **FEEC formulation certification bridge** ([`certify_planar_az_formulation`]):
//!    wires `fs_feec::formulation::FormulationProofLane` and
//!    `fs_feec::orientation::verify_stokes_trace_2d` onto `TriComplex2` `A_z`
//!    solves.

#![forbid(unsafe_code)]

use std::cell::{Cell, RefCell};

use fs_feec::{
    assembly::{incidence_to_csr, stiffness},
    block::{AnisoSkewWeight2, weighted_aniso_skew_matrix_2d},
    formulation::{
        BoundaryGaugeKind, BoundaryGaugeWitness, CommutingProjectionWitness, CompactnessWitness,
        ExactSequenceWitness, FormulationCertificate, FormulationError, FormulationProofLane,
        MaterialLawWitness, QoiConvergenceWitness, QuadratureWitness, StabilityWitness,
        estimate_spd_coercivity,
    },
    orientation::{OrientationContract, verify_stokes_trace_2d},
    weighted::{WeightedAssemblyLimits, WeightedError},
};
use fs_qty::Dims;
use fs_rep_mesh::{Metric2, TriComplex2};
use fs_solver::{CsrOp, FgmresState, FlexiblePreconditioner, LinearOp, SolverRunProgress};
use fs_sparse::Csr;

use super::{
    MagneticError, PlanarMagnetostatics, finite, gradients,
    nonlinear::{IsotropicMagneticMaterial, PlanarNonlinearField},
    poll,
};

const RELUCTIVITY_DIMS: Dims = Dims([-1, -1, 2, 0, 2, 0]);
const VECTOR_POTENTIAL_DIMS: Dims = Dims([1, 1, -2, 0, -1, 0]);

/// Typed refusal surface for potential receipts and the strongly monotone `H(B)` lane.
#[derive(Debug)]
pub enum MonotoneMagneticError {
    /// Underlying magnetic assembly, boundary, arithmetic, or cancellation refusal.
    Magnetic(MagneticError),
    /// Flux density left the constitutive law's admitted operating domain.
    FieldRange {
        /// Mesh triangle index.
        triangle: usize,
        /// Observed `|B|` [T].
        observed_t: f64,
        /// Maximum admitted `|B|` [T].
        maximum_t: f64,
    },
    /// Constitutive Jacobian failed strong monotonicity (`lambda_min(sym(dH/dB)) < alpha`).
    CoercivityViolation {
        /// Mesh triangle index.
        triangle: usize,
        /// Observed minimum eigenvalue of `sym(dH/dB)` [m/H].
        observed_lambda_min_m_h: f64,
        /// Required positive lower bound [m/H].
        required_lower_bound_m_h: f64,
    },
    /// Potential-lane receipt failed Hessian symmetry, convexity, or Legendre duality.
    PotentialReceiptViolation {
        /// Mesh triangle index.
        triangle: usize,
        /// Reason the potential certificate could not be minted.
        reason: &'static str,
    },
    /// Stored energy or coenergy requested from a nonintegrable monotone `H(B)` field.
    NoPotentialEnergyRefused {
        /// Maximum observed `|curl_B H| = |dH_y/dB_x - dH_x/dB_y|` [m/H].
        max_curl_h_m_h: f64,
        /// Explicit no-claim explanation.
        detail: &'static str,
    },
    /// Virtual-work force claim requested from a nonintegrable monotone `H(B)` field.
    MonotoneForceClaimRefused {
        /// Maximum observed `|curl_B H|` [m/H].
        max_curl_h_m_h: f64,
        /// Explicit no-claim explanation.
        detail: &'static str,
    },
    /// Newton globalization exhausted its work budget without meeting residual target.
    Nonconvergence {
        /// Complete per-iteration globalization log up to failure.
        history: Vec<NewtonIterationLog>,
        /// Last observed Euclidean free-DOF residual [A m].
        residual_norm_a_m: f64,
        /// Required target [A m].
        residual_target_a_m: f64,
    },
    /// FEEC formulation proof lane refused certification.
    Formulation(FormulationError),
}

impl core::fmt::Display for MonotoneMagneticError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "monotone planar magnetostatics: {self:?}")
    }
}

impl std::error::Error for MonotoneMagneticError {}

impl From<MagneticError> for MonotoneMagneticError {
    fn from(value: MagneticError) -> Self {
        Self::Magnetic(value)
    }
}

impl From<WeightedError> for MonotoneMagneticError {
    fn from(value: WeightedError) -> Self {
        match value {
            WeightedError::Cancelled => Self::Magnetic(MagneticError::Cancelled),
            other => Self::Magnetic(MagneticError::Assembly(other)),
        }
    }
}

impl From<FormulationError> for MonotoneMagneticError {
    fn from(value: FormulationError) -> Self {
        Self::Formulation(value)
    }
}

/// Verified potential-based energy/coenergy certificate for a [`PlanarNonlinearField`].
///
/// Certifies symmetric cellwise Hessian `dH/dB`, strict convexity eigenvalue
/// bounds (`min_hessian_eigenvalue_m_h > 0`), and Legendre duality
/// `w(B) + w*(H) = B · H`.
#[derive(Clone, Debug, PartialEq)]
pub struct MagneticEnergyPotentialReceipt {
    /// Number of verified mesh triangles.
    pub cell_count: usize,
    /// Minimum symmetric Hessian eigenvalue across all cells [m/H] (strictly positive).
    pub min_hessian_eigenvalue_m_h: f64,
    /// Maximum symmetric Hessian eigenvalue across all cells [m/H].
    pub max_hessian_eigenvalue_m_h: f64,
    /// Maximum observed Hessian asymmetry `|J_01 - J_10|` [m/H].
    pub max_hessian_asymmetry_m_h: f64,
    /// Maximum per-cell Legendre duality defect `|w_cell + w*_cell - V*(B·H)|` [J].
    pub max_legendre_duality_residual_j: f64,
    /// Whether this field supports the potential-based virtual-work functional.
    pub supports_virtual_work: bool,
}

/// Exact eigenvalues `(lambda_min, lambda_max)` of a symmetric 2x2 matrix `[[a, b], [b, c]]`.
#[inline]
fn sym2_eigenvalues(a: f64, b: f64, c: f64) -> (f64, f64) {
    let half_trace = 0.5 * (a + c);
    let half_diff = 0.5 * (a - c);
    let radius = half_diff.hypot(b);
    (half_trace - radius, half_trace + radius)
}

/// Verifies Hessian symmetry, strict convexity (`lambda_min > 0`), and exact
/// Legendre duality `w(B) + w*(H) = B · H` on every triangle of a solved
/// [`PlanarNonlinearField`].
pub fn verify_potential_lane_receipt(
    field: &PlanarNonlinearField<'_>,
    duality_rel_tol: f64,
    symmetry_rel_tol: f64,
) -> Result<MagneticEnergyPotentialReceipt, MonotoneMagneticError> {
    if !duality_rel_tol.is_finite()
        || duality_rel_tol <= 0.0
        || !symmetry_rel_tol.is_finite()
        || symmetry_rel_tol <= 0.0
    {
        return Err(MagneticError::Invalid(
            "potential receipt tolerances must be finite and strictly positive",
        )
        .into());
    }
    let mesh = field.problem().mesh();
    let materials = field.problem().materials();
    let n_cells = mesh.faces().len();
    if n_cells == 0 {
        return Err(MagneticError::Invalid("potential receipt requires at least one cell").into());
    }
    let mut min_eig = f64::INFINITY;
    let mut max_eig = 0.0_f64;
    let mut max_asym = 0.0_f64;
    let mut max_duality = 0.0_f64;

    for t in 0..n_cells {
        let b = field.magnetic_flux_density_t()[t];
        let h = field.magnetic_field_a_m()[t];
        let w_cell = field.cell_energy_j()[t];
        let ws_cell = field.cell_coenergy_j()[t];
        let vol = mesh
            .face_measure(t)
            .ok_or(MagneticError::Invalid("missing triangle measure"))?;
        let remanence = match &materials[t] {
            IsotropicMagneticMaterial::Recoil(law) => law.remanence_t(),
            _ => [0.0; 2],
        };
        let induced_b = [b[0] - remanence[0], b[1] - remanence[1]];
        let b_mag = induced_b[0].hypot(induced_b[1]);
        let resp = materials[t].response(b_mag)?;
        let nu = resp.secant_reluctivity_m_h;
        let diff = resp.differential_reluctivity_m_h;
        if !nu.is_finite() || !diff.is_finite() || nu <= 0.0 || diff <= 0.0 {
            return Err(MonotoneMagneticError::PotentialReceiptViolation {
                triangle: t,
                reason: "constitutive Hessian eigenvalues are not strictly positive finite",
            });
        }
        // Verify constitutive H = d w / d B = nu * (B - B_r) directly.
        let h_expected = [nu * induced_b[0], nu * induced_b[1]];
        let h_err = (h[0] - h_expected[0]).hypot(h[1] - h_expected[1]);
        let h_scale = h[0]
            .hypot(h[1])
            .max(h_expected[0].hypot(h_expected[1]))
            .max(1.0e-18);
        if !h_err.is_finite() || h_err > duality_rel_tol * h_scale {
            return Err(MonotoneMagneticError::PotentialReceiptViolation {
                triangle: t,
                reason: "constitutive H(B) disagrees with potential gradient d w / d B",
            });
        }

        // Reconstruct explicit 2x2 Hessian J = dH/dB = nu*I + (diff - nu) * (b_hat b_hat^T).
        let j = if b_mag == 0.0 || diff == nu {
            [[nu, 0.0], [0.0, nu]]
        } else {
            let ux = induced_b[0] / b_mag;
            let uy = induced_b[1] / b_mag;
            let d = diff - nu;
            [
                [nu + d * ux * ux, d * ux * uy],
                [d * uy * ux, nu + d * uy * uy],
            ]
        };
        let asym = (j[0][1] - j[1][0]).abs();
        let j_scale = j[0][0].abs().max(j[1][1].abs()).max(1.0);
        if asym > symmetry_rel_tol * j_scale {
            return Err(MonotoneMagneticError::PotentialReceiptViolation {
                triangle: t,
                reason: "constitutive Hessian dH/dB failed symmetry check",
            });
        }
        let (lam_min, lam_max) = sym2_eigenvalues(j[0][0], 0.5 * (j[0][1] + j[1][0]), j[1][1]);
        if !lam_min.is_finite() || !lam_max.is_finite() || lam_min <= 0.0 {
            return Err(MonotoneMagneticError::PotentialReceiptViolation {
                triangle: t,
                reason: "constitutive Hessian dH/dB failed strict convexity check",
            });
        }
        min_eig = min_eig.min(lam_min);
        max_eig = max_eig.max(lam_max);
        max_asym = max_asym.max(asym);

        // Legendre duality: w(B) + w*(H) = B · H (holds for both induced and fixed-remanence cells).
        let bh_cell = vol * (b[0].mul_add(h[0], b[1] * h[1]));
        let duality_err = (w_cell + ws_cell - bh_cell).abs();
        let duality_scale = bh_cell.abs().max(w_cell.abs() + ws_cell.abs()).max(1.0e-18);
        if duality_err > duality_rel_tol * duality_scale {
            return Err(MonotoneMagneticError::PotentialReceiptViolation {
                triangle: t,
                reason: "Legendre duality w(B) + w*(H) = B·H violated",
            });
        }
        max_duality = max_duality.max(duality_err);
    }

    Ok(MagneticEnergyPotentialReceipt {
        cell_count: n_cells,
        min_hessian_eigenvalue_m_h: min_eig,
        max_hessian_eigenvalue_m_h: max_eig,
        max_hessian_asymmetry_m_h: max_asym,
        max_legendre_duality_residual_j: max_duality,
        supports_virtual_work: true,
    })
}

/// Evaluation of a general strongly monotone `H(B)` law at one flux density `B` [T].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonotoneMagneticEval {
    /// Magnetic field strength `H(B)` [A/m].
    pub field_strength_a_m: [f64; 2],
    /// Exact 2x2 Fréchet Jacobian `J[i][j] = dH_i / dB_j` [m/H].
    pub jacobian_m_h: [[f64; 2]; 2],
}

/// Constitutive contract for the strongly monotone nonintegrable 2-D `H(B)` lane.
pub trait MonotoneReluctivityLaw {
    /// Evaluate `H(B)` and its exact 2x2 Fréchet Jacobian `dH/dB` at `b_t` [T].
    fn evaluate(&self, b_t: [f64; 2]) -> Result<MonotoneMagneticEval, MonotoneMagneticError>;
    /// Inclusive upper bound on admitted flux-density magnitude `|B|` [T].
    fn max_flux_density_t(&self) -> f64;
    /// Declared positive lower bound `alpha > 0` on `lambda_min(sym(dH/dB))` [m/H].
    fn coercivity_lower_bound_m_h(&self) -> f64;
    /// Stable identifier of this constitutive law.
    fn model_id(&self) -> &str;
}

/// Strongly monotone nonintegrable gyrotropic-anisotropic reluctivity law:
///
/// `H(B) = (nu_0 + nu_sat * |B|^2) * D * B + (gamma_0 + gamma_1 * |B|^2) * J_skew * B`
///
/// where `D = diag(d_x, d_y)` (`d_x, d_y > 0`), `J_skew = [[0, -1], [1, 0]]`,
/// and `curl_B H = 2 * gamma_0 + 4 * gamma_1 * |B|^2`. Whenever `gamma_0 != 0`
/// or `gamma_1 != 0`, no scalar magnetic potential `w(B)` exists, yet the law
/// remains uniformly strongly monotone whenever `sym(dH/dB) >= alpha I`.
#[derive(Clone, Debug, PartialEq)]
pub struct GyroAnisotropicReluctivity {
    /// Base reluctivity scale `nu_0 > 0` [m/H].
    pub nu_0_m_h: f64,
    /// Cubic saturation coefficient `nu_sat >= 0` [m/(H T^2)].
    pub nu_sat_m_h_per_t2: f64,
    /// Positive principal anisotropy factors `[d_x, d_y]` (dimensionless).
    pub principal_anisotropy: [f64; 2],
    /// Constant gyrotropic skew reluctivity `gamma_0` [m/H].
    pub gamma_0_m_h: f64,
    /// Quadratic gyrotropic skew reluctivity `gamma_1` [m/(H T^2)].
    pub gamma_1_m_h_per_t2: f64,
    /// Maximum admitted flux-density magnitude `|B|` [T].
    pub max_flux_density_t: f64,
    /// Declared positive lower bound `alpha > 0` on `lambda_min(sym(dH/dB))` [m/H].
    pub coercivity_lower_bound_m_h: f64,
    /// Model name retained in receipts.
    pub label: String,
}

impl GyroAnisotropicReluctivity {
    /// Validates parameters before solving.
    pub fn validate(&self) -> Result<(), MonotoneMagneticError> {
        if !self.nu_0_m_h.is_finite()
            || self.nu_0_m_h <= 0.0
            || !self.nu_sat_m_h_per_t2.is_finite()
            || self.nu_sat_m_h_per_t2 < 0.0
            || !self.principal_anisotropy[0].is_finite()
            || self.principal_anisotropy[0] <= 0.0
            || !self.principal_anisotropy[1].is_finite()
            || self.principal_anisotropy[1] <= 0.0
            || !self.gamma_0_m_h.is_finite()
            || !self.gamma_1_m_h_per_t2.is_finite()
            || !self.max_flux_density_t.is_finite()
            || self.max_flux_density_t <= 0.0
            || !self.coercivity_lower_bound_m_h.is_finite()
            || self.coercivity_lower_bound_m_h <= 0.0
            || self.label.trim().is_empty()
        {
            return Err(
                MagneticError::Invalid("invalid GyroAnisotropicReluctivity parameters").into(),
            );
        }
        Ok(())
    }
}

impl MonotoneReluctivityLaw for GyroAnisotropicReluctivity {
    fn evaluate(&self, b_t: [f64; 2]) -> Result<MonotoneMagneticEval, MonotoneMagneticError> {
        let bx = finite(b_t[0])?;
        let by = finite(b_t[1])?;
        let s = finite(bx.mul_add(bx, by * by))?;
        let dx = self.principal_anisotropy[0];
        let dy = self.principal_anisotropy[1];
        let nu = finite(self.nu_sat_m_h_per_t2.mul_add(s, self.nu_0_m_h))?;
        let gamma = finite(self.gamma_1_m_h_per_t2.mul_add(s, self.gamma_0_m_h))?;

        let db = [finite(dx * bx)?, finite(dy * by)?];
        let jb = [-by, bx];
        let hx = finite(nu.mul_add(db[0], gamma * jb[0]))?;
        let hy = finite(nu.mul_add(db[1], gamma * jb[1]))?;

        // Exact Jacobian:
        // dH_i / dB_j = nu * D_ij + 2 * nu_sat * (D B)_i * B_j
        //             + gamma * J_skew_ij + 2 * gamma_1 * (J_skew B)_i * B_j
        let two_ns = 2.0 * self.nu_sat_m_h_per_t2;
        let two_g1 = 2.0 * self.gamma_1_m_h_per_t2;
        let j00 = finite(nu * dx + two_ns * db[0] * bx + two_g1 * jb[0] * bx)?;
        let j01 = finite(two_ns * db[0] * by - gamma + two_g1 * jb[0] * by)?;
        let j10 = finite(two_ns * db[1] * bx + gamma + two_g1 * jb[1] * bx)?;
        let j11 = finite(nu * dy + two_ns * db[1] * by + two_g1 * jb[1] * by)?;

        Ok(MonotoneMagneticEval {
            field_strength_a_m: [hx, hy],
            jacobian_m_h: [[j00, j01], [j10, j11]],
        })
    }

    fn max_flux_density_t(&self) -> f64 {
        self.max_flux_density_t
    }

    fn coercivity_lower_bound_m_h(&self) -> f64 {
        self.coercivity_lower_bound_m_h
    }

    fn model_id(&self) -> &str {
        &self.label
    }
}

/// Controls for the strongly monotone nonsymmetric Newton-FGMRES solver.
#[derive(Clone, Copy, Debug)]
pub struct MonotoneNewtonControls {
    /// Absolute free-DOF residual norm tolerance [A m].
    pub absolute_residual_tolerance_a_m: f64,
    /// Relative free-DOF residual norm tolerance against max(||r_0||, ||rhs||).
    pub relative_residual_tolerance: f64,
    /// Maximum accepted Newton iterations.
    pub max_newton_iterations: usize,
    /// Maximum Armijo step halvings per Newton iteration.
    pub max_backtracks: usize,
    /// FGMRES relative linear solve tolerance.
    pub linear_relative_tolerance: f64,
    /// FGMRES restart dimension.
    pub krylov_restart: usize,
    /// Maximum FGMRES restart cycles per Newton step.
    pub max_krylov_cycles: usize,
}

/// Per-iteration Newton globalization record for audit logging.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewtonIterationLog {
    /// 1-based Newton iteration index (0 for the initial evaluation).
    pub iteration: usize,
    /// Free-DOF Euclidean residual norm [A m].
    pub residual_norm_a_m: f64,
    /// Accepted step Euclidean norm `||alpha * delta||_2` [Wb/m].
    pub step_norm_wb_m: f64,
    /// Accepted damping factor `alpha` in `(0, 1]`.
    pub step_scale_alpha: f64,
    /// Linear FGMRES iterations spent computing this Newton step.
    pub linear_iterations: usize,
    /// Minimum cellwise `lambda_min(sym(dH/dB))` [m/H] at this iterate.
    pub min_cell_coercivity_m_h: f64,
    /// Maximum cellwise `|curl_B H| = |dH_y/dB_x - dH_x/dB_y|` [m/H].
    pub max_cell_curl_h_m_h: f64,
}

/// Coercivity & nonintegrability receipt emitted by the strongly monotone `H(B)` lane.
#[derive(Clone, Debug, PartialEq)]
pub struct MonotoneCoercivityReceipt {
    /// Number of verified mesh triangles.
    pub cell_count: usize,
    /// Minimum verified `lambda_min(sym(dH/dB))` across all triangles [m/H].
    pub min_sym_eigenvalue_m_h: f64,
    /// Maximum verified `lambda_max(sym(dH/dB))` across all triangles [m/H].
    pub max_sym_eigenvalue_m_h: f64,
    /// Maximum observed `|curl_B H| = |dH_y/dB_x - dH_x/dB_y|` [m/H].
    pub max_curl_h_m_h: f64,
    /// Always `false` on the monotone nonintegrable lane (no scalar energy potential proved).
    pub is_integrable_potential: bool,
    /// Always `false` on the monotone nonintegrable lane (virtual-work force refused).
    pub supports_virtual_work: bool,
}

struct DiagonalJacobi {
    inv_diag: Vec<f64>,
}

impl DiagonalJacobi {
    fn from_csr(matrix: &Csr) -> Self {
        let n = matrix.nrows();
        let mut inv_diag = vec![1.0; n];
        for (row, slot) in inv_diag.iter_mut().enumerate() {
            let d = matrix.get(row, row);
            if d.is_finite() && d.abs() > 1.0e-30 {
                *slot = 1.0 / d;
            }
        }
        Self { inv_diag }
    }
}

impl FlexiblePreconditioner for DiagonalJacobi {
    fn apply(&self, _logical_iteration: usize, residual: &[f64], output: &mut [f64]) {
        for ((out, &r), &inv) in output.iter_mut().zip(residual).zip(&self.inv_diag) {
            *out = r * inv;
        }
    }
}

struct MonotoneEvalState {
    b: Vec<[f64; 2]>,
    h: Vec<[f64; 2]>,
    aniso_skew_weights: Vec<AnisoSkewWeight2>,
    residual: Vec<f64>,
    min_sym_eig: f64,
    max_sym_eig: f64,
    max_curl_h: f64,
}

/// Planar `A_z` solver for strongly monotone nonintegrable `H(B)` laws on `TriComplex2`.
pub struct PlanarMonotoneMagnetostatics<L: MonotoneReluctivityLaw> {
    mesh: TriComplex2,
    laws: Vec<L>,
    incidence: Csr,
    limits: WeightedAssemblyLimits,
}

impl<L: MonotoneReluctivityLaw> PlanarMonotoneMagnetostatics<L> {
    /// Binds one strongly monotone constitutive law per mesh triangle.
    pub fn new(
        mesh: TriComplex2,
        laws: Vec<L>,
        limits: WeightedAssemblyLimits,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, MonotoneMagneticError> {
        poll(cancelled)?;
        if !matches!(mesh.metric(), Metric2::Planar { .. }) {
            return Err(MagneticError::Invalid("planar monotone A_z requires planar metric").into());
        }
        if laws.len() != mesh.faces().len()
            || mesh.faces().is_empty()
            || mesh.vertices().len() > limits.max_dofs
            || mesh.edges().len() > limits.max_dofs
            || mesh.faces().len() > limits.max_cells
            || mesh
                .faces()
                .len()
                .checked_mul(9)
                .is_none_or(|n| n > limits.max_triplets)
        {
            return Err(MagneticError::Invalid(
                "one monotone law per triangle and sufficient assembly limits required",
            )
            .into());
        }
        for (cell, law) in laws.iter().enumerate() {
            poll(cancelled)?;
            if !law.max_flux_density_t().is_finite()
                || law.max_flux_density_t() <= 0.0
                || !law.coercivity_lower_bound_m_h().is_finite()
                || law.coercivity_lower_bound_m_h() <= 0.0
            {
                return Err(MonotoneMagneticError::CoercivityViolation {
                    triangle: cell,
                    observed_lambda_min_m_h: 0.0,
                    required_lower_bound_m_h: law.coercivity_lower_bound_m_h(),
                });
            }
        }
        let incidence = incidence_to_csr(&mesh.d0());
        Ok(Self {
            mesh,
            laws,
            incidence,
            limits,
        })
    }

    /// Underlying `TriComplex2` mesh.
    #[must_use]
    pub fn mesh(&self) -> &TriComplex2 {
        &self.mesh
    }

    /// Evaluates `H(B)`, residual `r(A)`, and exact `AnisoSkewWeight2` cell tangent weights.
    fn evaluate(
        &self,
        potential: &[f64],
        rhs: &[f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<MonotoneEvalState, MonotoneMagneticError> {
        let n_cells = self.mesh.faces().len();
        let mut b_vec = Vec::with_capacity(n_cells);
        let mut h_vec = Vec::with_capacity(n_cells);
        let mut weights = Vec::with_capacity(n_cells);
        let mut residual: Vec<f64> = rhs.iter().map(|v| -v).collect();
        let mut min_sym_eig = f64::INFINITY;
        let mut max_sym_eig = 0.0_f64;
        let mut max_curl_h = 0.0_f64;

        for (t, (face, law)) in self.mesh.faces().iter().zip(&self.laws).enumerate() {
            poll(cancelled)?;
            let shape = gradients(face.map(|v| self.mesh.vertices()[v as usize]))?;
            let a0 = potential[face[0] as usize];
            let grad_a = [0, 1].map(|axis| {
                (potential[face[1] as usize] - a0).mul_add(
                    shape[1][axis],
                    (potential[face[2] as usize] - a0) * shape[2][axis],
                )
            });
            let b = [finite(grad_a[1])?, finite(-grad_a[0])?];
            let b_mag = finite(b[0].hypot(b[1]))?;
            if b_mag > law.max_flux_density_t() {
                return Err(MonotoneMagneticError::FieldRange {
                    triangle: t,
                    observed_t: b_mag,
                    maximum_t: law.max_flux_density_t(),
                });
            }
            let eval = law.evaluate(b)?;
            let h = [
                finite(eval.field_strength_a_m[0])?,
                finite(eval.field_strength_a_m[1])?,
            ];
            let j = eval.jacobian_m_h;
            for row in j {
                for val in row {
                    finite(val)?;
                }
            }

            // Check strong monotonicity of sym(J_B) against declared lower bound alpha > 0.
            let sym_b01 = 0.5 * (j[0][1] + j[1][0]);
            let (lam_min, lam_max) = sym2_eigenvalues(j[0][0], sym_b01, j[1][1]);
            let alpha_req = law.coercivity_lower_bound_m_h();
            if !lam_min.is_finite() || lam_min < alpha_req * (1.0 - 1.0e-12) {
                return Err(MonotoneMagneticError::CoercivityViolation {
                    triangle: t,
                    observed_lambda_min_m_h: lam_min,
                    required_lower_bound_m_h: alpha_req,
                });
            }
            let curl_h = (j[1][0] - j[0][1]).abs();
            min_sym_eig = min_sym_eig.min(lam_min);
            max_sym_eig = max_sym_eig.max(lam_max);
            max_curl_h = max_curl_h.max(curl_h);

            let volume = self
                .mesh
                .face_measure(t)
                .ok_or(MagneticError::Invalid("missing triangle measure"))?;
            for (local, &v) in face.iter().enumerate() {
                let pairing = h[0].mul_add(shape[local][1], -h[1] * shape[local][0]);
                residual[v as usize] = finite(volume.mul_add(pairing, residual[v as usize]))?;
            }

            // Pull J_B back to the grad(A) frame via W_grad = R^T J_B R:
            // W_grad = [[J_11, -J_10], [-J_01, J_00]] = S + [[0, -g], [g, 0]]
            // with S = [[J_11, -0.5*(J_01+J_10)], [-0.5*(J_01+J_10), J_00]] and g = 0.5*(J_10 - J_01).
            let s_off = -sym_b01;
            let g_skew = 0.5 * (j[1][0] - j[0][1]);
            weights.push(AnisoSkewWeight2 {
                symmetric: [[j[1][1], s_off], [s_off, j[0][0]]],
                skew: g_skew,
            });
            b_vec.push(b);
            h_vec.push(h);
        }

        Ok(MonotoneEvalState {
            b: b_vec,
            h: h_vec,
            aniso_skew_weights: weights,
            residual,
            min_sym_eig,
            max_sym_eig,
            max_curl_h,
        })
    }

    /// Assembles the exact nonsymmetric global Fréchet Jacobian `K = d0^T (M_sym + M_skew) d0`
    /// via `fs_feec::block::weighted_aniso_skew_matrix_2d`.
    pub fn assemble_jacobian(
        &self,
        potential: &[f64],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f64>, Csr), MonotoneMagneticError> {
        poll(cancelled)?;
        if potential.len() != self.mesh.vertices().len()
            || potential.iter().any(|v| !v.is_finite())
        {
            return Err(
                MagneticError::Invalid("potential vector length or finiteness invalid").into(),
            );
        }
        let zero_rhs = vec![0.0; self.mesh.vertices().len()];
        let eval = self.evaluate(potential, &zero_rhs, cancelled)?;
        let mass = weighted_aniso_skew_matrix_2d(
            &self.mesh,
            &eval.aniso_skew_weights,
            RELUCTIVITY_DIMS,
            self.limits,
            cancelled,
        )?;
        let jac = stiffness(&self.incidence, mass.matrix());
        Ok((eval.residual, jac))
    }

    /// Solves the strongly monotone nonintegrable planar `A_z` problem with
    /// Newton-FGMRES and residual-norm Armijo backtracking.
    pub fn solve(
        &self,
        current_density_a_m2: &[f64],
        boundary_potential_wb_m: &[(usize, f64)],
        initial_potential_wb_m: &[f64],
        controls: MonotoneNewtonControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<PlanarMonotoneField<'_, L>, MonotoneMagneticError> {
        poll(cancelled)?;
        let n = self.mesh.vertices().len();
        if current_density_a_m2.len() != self.mesh.faces().len()
            || current_density_a_m2.iter().any(|v| !v.is_finite())
            || initial_potential_wb_m.len() != n
            || initial_potential_wb_m.iter().any(|v| !v.is_finite())
            || !controls.absolute_residual_tolerance_a_m.is_finite()
            || controls.absolute_residual_tolerance_a_m <= 0.0
            || !controls.relative_residual_tolerance.is_finite()
            || !(0.0..1.0).contains(&controls.relative_residual_tolerance)
            || !controls.linear_relative_tolerance.is_finite()
            || !(0.0..1.0).contains(&controls.linear_relative_tolerance)
            || controls.linear_relative_tolerance == 0.0
            || controls.krylov_restart == 0
            || controls.max_krylov_cycles == 0
        {
            return Err(
                MagneticError::Invalid("invalid monotone Newton inputs or controls").into(),
            );
        }

        let prescribed = PlanarMagnetostatics::admit_mesh_boundary(
            &self.mesh,
            boundary_potential_wb_m,
            cancelled,
        )?;
        if prescribed
            .iter()
            .zip(initial_potential_wb_m)
            .any(|(p, val)| p.is_some_and(|pv| pv != *val))
        {
            return Err(MagneticError::Invalid(
                "initial potential must match every prescribed boundary value",
            )
            .into());
        }

        let mut rhs = vec![0.0; n];
        for (t, face) in self.mesh.faces().iter().enumerate() {
            poll(cancelled)?;
            let volume = self
                .mesh
                .face_measure(t)
                .ok_or(MagneticError::Invalid("missing triangle measure"))?;
            let load = finite(current_density_a_m2[t] * (volume / 3.0))?;
            for &v in face {
                rhs[v as usize] = finite(rhs[v as usize] + load)?;
            }
        }

        let free: Vec<usize> = (0..n).filter(|&v| prescribed[v].is_none()).collect();
        let mut free_idx = vec![usize::MAX; n];
        for (i, &v) in free.iter().enumerate() {
            free_idx[v] = i;
        }

        let norm_free = |vec: &[f64]| -> f64 {
            free.iter().fold(0.0_f64, |acc, &v| acc.hypot(vec[v]))
        };

        let mut potential = initial_potential_wb_m.to_vec();
        let mut eval = self.evaluate(&potential, &rhs, cancelled)?;
        let initial_res = finite(norm_free(&eval.residual))?;
        let rhs_norm = finite(norm_free(&rhs))?;
        let target = controls
            .absolute_residual_tolerance_a_m
            .max(finite(controls.relative_residual_tolerance * initial_res.max(rhs_norm))?);

        let mut history = vec![NewtonIterationLog {
            iteration: 0,
            residual_norm_a_m: initial_res,
            step_norm_wb_m: 0.0,
            step_scale_alpha: 0.0,
            linear_iterations: 0,
            min_cell_coercivity_m_h: eval.min_sym_eig,
            max_cell_curl_h_m_h: eval.max_curl_h,
        }];

        let mut total_linear_iters = 0usize;
        let mut total_backtracks = 0usize;
        let mut cur_res = initial_res;

        for iter in 1..=controls.max_newton_iterations {
            poll(cancelled)?;
            if cur_res <= target {
                break;
            }
            let mass_block = weighted_aniso_skew_matrix_2d(
                &self.mesh,
                &eval.aniso_skew_weights,
                RELUCTIVITY_DIMS,
                self.limits,
                cancelled,
            )?;
            let jac_full = stiffness(&self.incidence, mass_block.matrix());

            // Restrict nonsymmetric Jacobian to free DOFs.
            let mut row_ptr = Vec::with_capacity(free.len() + 1);
            row_ptr.push(0);
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for &v in &free {
                poll(cancelled)?;
                let (c_slice, v_slice) = jac_full.row(v);
                for (&w, &val) in c_slice.iter().zip(v_slice) {
                    let j_col = free_idx[w];
                    if j_col != usize::MAX {
                        cols.push(j_col);
                        vals.push(finite(val)?);
                    }
                }
                row_ptr.push(cols.len());
            }
            let jac_free = Csr::from_parts(free.len(), free.len(), row_ptr, cols, vals);
            let precond = DiagonalJacobi::from_csr(&jac_free);
            let op = CsrOp::general(jac_free);
            let neg_res: Vec<f64> = free.iter().map(|&v| -eval.residual[v]).collect();
            let restart = controls.krylov_restart.min(free.len().max(1));

            let (delta, lin_iters) = {
                let cancel_cell = RefCell::new(&mut *cancelled);
                let interrupted = Cell::new(false);
                let mut check = || {
                    if interrupted.get() || (*cancel_cell.borrow_mut())() {
                        interrupted.set(true);
                        true
                    } else {
                        false
                    }
                };
                let mut fgmres = FgmresState::new(&neg_res, restart);
                let run = fgmres.run_controlled(
                    &op,
                    &precond,
                    &neg_res,
                    controls.linear_relative_tolerance,
                    controls.max_krylov_cycles,
                    &mut check,
                );
                if interrupted.get() || run.progress == SolverRunProgress::Paused {
                    return Err(MagneticError::Cancelled.into());
                }
                if run.progress != SolverRunProgress::Complete || !run.report.converged_euclidean() {
                    return Err(MagneticError::Nonconvergence(run.report).into());
                }
                // Verify true linear residual independently.
                let mut check_vec = vec![0.0; free.len()];
                op.apply(&fgmres.x, &mut check_vec);
                let mut lin_res = 0.0_f64;
                for (&ax, &b) in check_vec.iter().zip(&neg_res) {
                    lin_res = lin_res.hypot(ax - b);
                }
                if !lin_res.is_finite()
                    || lin_res > 10.0 * controls.linear_relative_tolerance * cur_res.max(1.0e-30)
                {
                    return Err(MagneticError::Nonconvergence(run.report).into());
                }
                (fgmres.x, run.report.iters)
            };
            total_linear_iters += lin_iters;

            // Residual-norm Armijo backtracking (NO energy minimization claimed).
            let mut alpha = 1.0_f64;
            let mut accepted = None;
            for bt in 0..=controls.max_backtracks {
                poll(cancelled)?;
                if bt > 0 {
                    total_backtracks += 1;
                }
                let mut trial = potential.clone();
                for (&v, &d) in free.iter().zip(&delta) {
                    trial[v] = finite(alpha.mul_add(d, potential[v]))?;
                }
                match self.evaluate(&trial, &rhs, cancelled) {
                    Ok(next_eval) => {
                        let next_res = finite(norm_free(&next_eval.residual))?;
                        if next_res <= target || next_res <= (1.0 - 1.0e-4 * alpha) * cur_res {
                            let step_norm =
                                delta.iter().fold(0.0_f64, |acc, &d| acc.hypot(alpha * d));
                            accepted = Some((trial, next_eval, next_res, alpha, step_norm));
                            break;
                        }
                    }
                    Err(MonotoneMagneticError::FieldRange { .. }) => {}
                    Err(err) => return Err(err),
                }
                alpha *= 0.5;
            }

            let Some((next_pot, next_eval, next_res, accepted_alpha, step_norm)) = accepted else {
                return Err(MonotoneMagneticError::Nonconvergence {
                    history,
                    residual_norm_a_m: cur_res,
                    residual_target_a_m: target,
                });
            };
            potential = next_pot;
            eval = next_eval;
            cur_res = next_res;
            history.push(NewtonIterationLog {
                iteration: iter,
                residual_norm_a_m: cur_res,
                step_norm_wb_m: step_norm,
                step_scale_alpha: accepted_alpha,
                linear_iterations: lin_iters,
                min_cell_coercivity_m_h: eval.min_sym_eig,
                max_cell_curl_h_m_h: eval.max_curl_h,
            });
            if cur_res <= target {
                break;
            }
        }

        if cur_res > target {
            return Err(MonotoneMagneticError::Nonconvergence {
                history,
                residual_norm_a_m: cur_res,
                residual_target_a_m: target,
            });
        }

        let coercivity_receipt = MonotoneCoercivityReceipt {
            cell_count: self.mesh.faces().len(),
            min_sym_eigenvalue_m_h: eval.min_sym_eig,
            max_sym_eigenvalue_m_h: eval.max_sym_eig,
            max_curl_h_m_h: eval.max_curl_h,
            is_integrable_potential: false,
            supports_virtual_work: false,
        };

        Ok(PlanarMonotoneField {
            problem: self,
            potential_wb_m: potential,
            magnetic_flux_density_t: eval.b,
            magnetic_field_a_m: eval.h,
            coercivity_receipt,
            history,
            total_linear_iterations: total_linear_iters,
            total_backtracks,
            final_residual_norm_a_m: cur_res,
            residual_target_a_m: target,
        })
    }
}

/// Accepted field on the strongly monotone nonintegrable `H(B)` lane.
///
/// Explicitly refuses stored-energy, coenergy, and virtual-work force claims
/// because a nonintegrable `H(B)` law has no scalar magnetic energy potential.
pub struct PlanarMonotoneField<'a, L: MonotoneReluctivityLaw> {
    problem: &'a PlanarMonotoneMagnetostatics<L>,
    potential_wb_m: Vec<f64>,
    magnetic_flux_density_t: Vec<[f64; 2]>,
    magnetic_field_a_m: Vec<[f64; 2]>,
    coercivity_receipt: MonotoneCoercivityReceipt,
    history: Vec<NewtonIterationLog>,
    total_linear_iterations: usize,
    total_backtracks: usize,
    final_residual_norm_a_m: f64,
    residual_target_a_m: f64,
}

impl<'a, L: MonotoneReluctivityLaw> PlanarMonotoneField<'a, L> {
    /// Owning strongly monotone magnetostatics problem.
    #[must_use]
    pub fn problem(&self) -> &'a PlanarMonotoneMagnetostatics<L> {
        self.problem
    }

    /// Nodal `A_z` [Wb/m] in original vertex order.
    #[must_use]
    pub fn potential_wb_m(&self) -> &[f64] {
        &self.potential_wb_m
    }

    /// Per-triangle `B = (d_y A_z, -d_x A_z)` [T].
    #[must_use]
    pub fn magnetic_flux_density_t(&self) -> &[[f64; 2]] {
        &self.magnetic_flux_density_t
    }

    /// Per-triangle constitutive `H(B)` [A/m].
    #[must_use]
    pub fn magnetic_field_a_m(&self) -> &[[f64; 2]] {
        &self.magnetic_field_a_m
    }

    /// Verified coercivity and nonintegrability receipt.
    #[must_use]
    pub fn coercivity_receipt(&self) -> &MonotoneCoercivityReceipt {
        &self.coercivity_receipt
    }

    /// Complete per-iteration Newton globalization log.
    #[must_use]
    pub fn newton_history(&self) -> &[NewtonIterationLog] {
        &self.history
    }

    /// Total FGMRES iterations across all Newton updates.
    #[must_use]
    pub const fn total_linear_iterations(&self) -> usize {
        self.total_linear_iterations
    }

    /// Total backtracking halvings across all Newton updates.
    #[must_use]
    pub const fn total_backtracks(&self) -> usize {
        self.total_backtracks
    }

    /// Recomputed Euclidean free-DOF residual norm [A m].
    #[must_use]
    pub const fn final_residual_norm_a_m(&self) -> f64 {
        self.final_residual_norm_a_m
    }

    /// Accepted residual norm target [A m].
    #[must_use]
    pub const fn residual_target_a_m(&self) -> f64 {
        self.residual_target_a_m
    }

    /// Refuses stored magnetic energy on the nonintegrable monotone lane.
    pub fn stored_energy_j(&self) -> Result<f64, MonotoneMagneticError> {
        Err(MonotoneMagneticError::NoPotentialEnergyRefused {
            max_curl_h_m_h: self.coercivity_receipt.max_curl_h_m_h,
            detail: "strongly monotone nonintegrable H(B) has no proved scalar energy potential w(B)",
        })
    }

    /// Refuses magnetic coenergy on the nonintegrable monotone lane.
    pub fn coenergy_j(&self) -> Result<f64, MonotoneMagneticError> {
        Err(MonotoneMagneticError::NoPotentialEnergyRefused {
            max_curl_h_m_h: self.coercivity_receipt.max_curl_h_m_h,
            detail: "strongly monotone nonintegrable H(B) has no proved Legendre-dual coenergy w*(H)",
        })
    }

    /// Refuses virtual-work force extraction on the nonintegrable monotone lane.
    pub fn virtual_work(&self, _displacement_m: &[[f64; 2]]) -> Result<f64, MonotoneMagneticError> {
        Err(MonotoneMagneticError::MonotoneForceClaimRefused {
            max_curl_h_m_h: self.coercivity_receipt.max_curl_h_m_h,
            detail: "virtual-work force requires a certified potential-based w(B)/w*(H) lane; monotone H(B) refuses force claims unless a potential is separately proved",
        })
    }
}

/// Certifies a 2-D planar `A_z` FEEC formulation using `fs_feec::formulation::FormulationProofLane`
/// and `fs_feec::orientation::verify_stokes_trace_2d`.
#[allow(clippy::too_many_arguments)]
pub fn certify_planar_az_formulation(
    mesh: &TriComplex2,
    free_stiffness: &Csr,
    prescribed_dofs: usize,
    reluctivity_bounds_m_h: (f64, f64),
    nonlinear_min_differential_slope: Option<f64>,
    convergence: QoiConvergenceWitness,
    formulation_id: impl Into<String>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<FormulationCertificate, MonotoneMagneticError> {
    let orientation = OrientationContract::primal_straight(2, 0)?;
    // Non-trivial 1-cochain alpha_e = 0.5*(x_u + x_v)*(y_v - y_u) has d1(alpha) = Area(face)
    // so verify_stokes_trace_2d checks Green's theorem sum_{dOmega} alpha == Area(Omega).
    let stokes_alpha: Vec<f64> = mesh
        .edges()
        .iter()
        .map(|&[u, v]| {
            let pu = mesh.vertices()[u as usize];
            let pv = mesh.vertices()[v as usize];
            0.5 * (pu[0] + pv[0]) * (pv[1] - pu[1])
        })
        .collect();
    let trace_report = verify_stokes_trace_2d(mesh, &stokes_alpha)?;
    let stokes_scale = trace_report.interior_d_integral.abs().max(1.0);
    if !trace_report.stokes_residual.is_finite()
        || trace_report.stokes_residual > 1.0e-10 * stokes_scale
    {
        return Err(FormulationError::BoundaryGauge(
            "2-D Stokes boundary trace check failed",
        )
        .into());
    }
    if prescribed_dofs.saturating_add(free_stiffness.nrows()) != mesh.vertices().len() {
        return Err(FormulationError::BoundaryGauge(
            "prescribed_dofs + free_dofs disagrees with mesh vertex count",
        )
        .into());
    }
    let exact_sequence = ExactSequenceWitness::verify_2d(mesh)?;

    // Measure actual commuting-projection defect ||d0 pi_0 f - pi_1(df)||_inf on linear fields f=x and f=y.
    let d0 = mesh.d0();
    let mut max_comm_defect = 0.0_f64;
    for axis in 0..2 {
        let f_vert: Vec<f64> = mesh.vertices().iter().map(|p| p[axis]).collect();
        for (edge_idx, &[u, v]) in mesh.edges().iter().enumerate() {
            let mut d0_f = 0.0_f64;
            for &(col, sign) in &d0.rows[edge_idx] {
                d0_f += f64::from(sign) * f_vert[col];
            }
            let exact_edge_int = mesh.vertices()[v as usize][axis] - mesh.vertices()[u as usize][axis];
            max_comm_defect = max_comm_defect.max((d0_f - exact_edge_int).abs());
        }
    }
    let commuting_projection =
        CommutingProjectionWitness::verify(max_comm_defect, 1.0e-12, 1.0, 2)?;

    let boundary_gauge = BoundaryGaugeWitness {
        kind: BoundaryGaugeKind::EssentialDirichlet,
        constrained_dofs: prescribed_dofs,
        free_dofs: free_stiffness.nrows(),
        verified_kernel_dim: 0,
    };
    let stability = estimate_spd_coercivity(free_stiffness, 24, 500, cancelled)?;
    let (nu_min, nu_max) = reluctivity_bounds_m_h;
    let material_law = MaterialLawWitness {
        w_min: nu_min,
        w_max: nu_max,
        contrast_ratio: nu_max / nu_min,
        nonlinear_min_differential_slope,
    };
    let quadrature = QuadratureWitness {
        exact_degree: 2,
        required_degree: 2,
        empirical_refinement_diff: None,
        refinement_tolerance: None,
    };
    let lane = FormulationProofLane {
        formulation_id: formulation_id.into(),
        orientation,
        field_dims: VECTOR_POTENTIAL_DIMS,
        material_dims: RELUCTIVITY_DIMS,
        exact_sequence,
        commuting_projection,
        boundary_gauge,
        stability,
        compactness: CompactnessWitness::NotApplicableScalarH1,
        material_law,
        quadrature,
        qoi_convergence: convergence,
    };
    Ok(lane.certify()?)
}
