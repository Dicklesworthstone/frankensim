//! Executable FEEC formulation proof-lane scaffolding.
//!
//! Weighting a Hodge star never breaks `d ∘ d = 0` (the star never touches the
//! integer incidence operator `d`), yet `d ∘ d = 0` alone proves NEITHER PDE
//! stability NOR absence of spurious modes. Every FEEC consumer (`fs-thermal`,
//! `fs-em`, `fs-solver`, electrostatics, Darcy, Maxwell) must populate and
//! certify all eight formulation proof lanes:
//!
//! 1. **Exact subcomplex** ([`ExactSequenceWitness`]): machine-checked bitwise `dd = 0`.
//! 2. **Bounded commuting projection** ([`CommutingProjectionWitness`]): verified
//!    `‖d π − π d‖` residual and finite projection constant `C_π >= 1`.
//! 3. **Boundary / gauge treatment** ([`BoundaryGaugeWitness`]): explicit essential
//!    BC, harmonic deflation, or Lagrange gauge removing the continuous kernel.
//! 4. **Coercivity or discrete inf-sup** ([`StabilityWitness`]): computed lower
//!    coercivity constant `α_h > 0` (or LBB constant `β_h > 0`) and condition number.
//! 5. **Discrete compactness / eigenmode check** ([`CompactnessWitness`]): verified
//!    kernel count equals Betti number with zero spurious modes where applicable.
//! 6. **Material positivity / monotonicity** ([`MaterialLawWitness`]): positive
//!    weight bounds, anisotropy ratio, and strict differential monotonicity for
//!    nonlinear laws.
//! 7. **Quadrature consistency** ([`QuadratureWitness`]): exact polynomial degree
//!    coverage or explicit empirical quadrature-refinement bound.
//! 8. **QoI convergence** ([`QoiConvergenceWitness`]): independently checked
//!    refinement-ladder convergence order within tolerance (default house G1 `±0.2`)
//!    with per-fixture condition numbers logged.
//!
//! No lane may be left unverified or certified by reference-by-name alone.

use crate::orientation::OrientationContract;
use crate::weighted::{WeightedError, poll};
use fs_qty::Dims;
use fs_rep_mesh::{Incidence, TetComplex, TriComplex2};
use fs_sparse::Csr;
use fs_sparse::precond::{Precond, pcg, spectral_radius_upper_bound};

/// Structured refusal naming the exact formulation proof lane that failed certification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormulationError {
    /// Formulation identifier or metadata is empty or invalid.
    InvalidIdentity(&'static str),
    /// Lane 1 (exact subcomplex `dd = 0`) failed.
    ExactSequence(&'static str),
    /// Lane 2 (bounded commuting projection) failed.
    CommutingProjection(&'static str),
    /// Lane 3 (boundary or gauge kernel removal) failed.
    BoundaryGauge(&'static str),
    /// Lane 4 (coercivity or discrete inf-sup stability) failed.
    Stability(&'static str),
    /// Lane 5 (discrete compactness / eigenmode count) failed.
    Compactness(&'static str),
    /// Lane 6 (material positivity or nonlinear strong monotonicity) failed.
    MaterialLaw(&'static str),
    /// Lane 7 (quadrature consistency) failed.
    Quadrature(&'static str),
    /// Lane 8 (manufactured / QoI convergence order) failed.
    QoiConvergence(&'static str),
    /// Underlying weighted operator error (e.g. cancellation or nonfinite entry).
    Weighted(WeightedError),
}

impl From<WeightedError> for FormulationError {
    fn from(value: WeightedError) -> Self {
        Self::Weighted(value)
    }
}

impl core::fmt::Display for FormulationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidIdentity(msg) => write!(f, "formulation identity invalid: {msg}"),
            Self::ExactSequence(msg) => write!(f, "exact-sequence proof lane failed: {msg}"),
            Self::CommutingProjection(msg) => {
                write!(f, "commuting-projection proof lane failed: {msg}")
            }
            Self::BoundaryGauge(msg) => write!(f, "boundary/gauge proof lane failed: {msg}"),
            Self::Stability(msg) => write!(f, "stability (coercivity/inf-sup) lane failed: {msg}"),
            Self::Compactness(msg) => write!(f, "discrete compactness lane failed: {msg}"),
            Self::MaterialLaw(msg) => write!(f, "material positivity/monotonicity failed: {msg}"),
            Self::Quadrature(msg) => write!(f, "quadrature consistency lane failed: {msg}"),
            Self::QoiConvergence(msg) => write!(f, "QoI convergence proof lane failed: {msg}"),
            Self::Weighted(err) => write!(f, "weighted operator failure in proof lane: {err}"),
        }
    }
}

impl std::error::Error for FormulationError {}

/// Lane 1: machine-checked bitwise exactness `d_{k+1} ∘ d_k == 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactSequenceWitness {
    /// Topological complex dimension (`2` or `3`).
    pub domain_dim: u8,
    /// Maximum absolute integer entry in `d_1 ∘ d_0` (must be `0`).
    pub d1_d0_max_abs: i64,
    /// Maximum absolute integer entry in `d_2 ∘ d_1` for 3-D complexes (must be `0`).
    pub d2_d1_max_abs: Option<i64>,
    /// Number of checked basis columns across all checked incidence compositions.
    pub checked_columns: usize,
}

fn composition_max_abs(upper: &Incidence, lower: &Incidence) -> Result<i64, FormulationError> {
    if upper.cols != lower.rows.len() {
        return Err(FormulationError::ExactSequence(
            "incidence composition dimensions disagree",
        ));
    }
    let mut max_abs = 0i64;
    // Compute exact integer columns of `upper * lower` row-by-row.
    let mut accum = vec![0i64; lower.cols];
    let mut touched = Vec::new();
    for u_row in &upper.rows {
        touched.clear();
        for &(mid, s_u) in u_row {
            let l_row = lower.rows.get(mid).ok_or(FormulationError::ExactSequence(
                "incidence row index out of range during composition",
            ))?;
            for &(col, s_l) in l_row {
                let slot = accum.get_mut(col).ok_or(FormulationError::ExactSequence(
                    "incidence column index out of range during composition",
                ))?;
                if *slot == 0 {
                    touched.push(col);
                }
                let prod = i64::from(s_u) * i64::from(s_l);
                *slot = slot
                    .checked_add(prod)
                    .ok_or(FormulationError::ExactSequence(
                        "integer overflow in incidence composition",
                    ))?;
            }
        }
        for &col in &touched {
            max_abs = max_abs.max(accum[col].saturating_abs());
            accum[col] = 0;
        }
    }
    Ok(max_abs)
}

impl ExactSequenceWitness {
    /// Machine-check exact integer `d_1 ∘ d_0 == 0` on a 2-D `TriComplex2`.
    pub fn verify_2d(complex: &TriComplex2) -> Result<Self, FormulationError> {
        let d0 = complex.d0();
        let d1 = complex.d1();
        let d1_d0_max_abs = composition_max_abs(&d1, &d0)?;
        if d1_d0_max_abs != 0 {
            return Err(FormulationError::ExactSequence(
                "2-D complex violated d1 * d0 == 0",
            ));
        }
        Ok(Self {
            domain_dim: 2,
            d1_d0_max_abs,
            d2_d1_max_abs: None,
            checked_columns: d0.cols,
        })
    }

    /// Machine-check exact integer `d_1 ∘ d_0 == 0` and `d_2 ∘ d_1 == 0` on a 3-D `TetComplex`.
    pub fn verify_3d(complex: &TetComplex) -> Result<Self, FormulationError> {
        let d0 = complex.d0();
        let d1 = complex.d1();
        let d2 = complex.d2();
        let d1_d0_max_abs = composition_max_abs(&d1, &d0)?;
        let d2_d1_max_abs = composition_max_abs(&d2, &d1)?;
        if d1_d0_max_abs != 0 || d2_d1_max_abs != 0 {
            return Err(FormulationError::ExactSequence(
                "3-D complex violated dd == 0",
            ));
        }
        Ok(Self {
            domain_dim: 3,
            d1_d0_max_abs,
            d2_d1_max_abs: Some(d2_d1_max_abs),
            checked_columns: d0.cols + d1.cols,
        })
    }

    fn validate(&self) -> Result<(), FormulationError> {
        if !matches!(self.domain_dim, 2 | 3) {
            return Err(FormulationError::ExactSequence(
                "exact sequence requires domain_dim 2 or 3",
            ));
        }
        if self.d1_d0_max_abs != 0 {
            return Err(FormulationError::ExactSequence("d1 * d0 is nonzero"));
        }
        if self.domain_dim == 2 && self.d2_d1_max_abs.is_some() {
            return Err(FormulationError::ExactSequence(
                "2-D exact sequence must not carry a 3-D d2 * d1 witness",
            ));
        }
        if self.domain_dim == 3 && self.d2_d1_max_abs != Some(0) {
            return Err(FormulationError::ExactSequence("3-D d2 * d1 is not zero"));
        }
        if self.checked_columns == 0 {
            return Err(FormulationError::ExactSequence(
                "zero columns were checked for exactness",
            ));
        }
        Ok(())
    }
}

/// Lane 2: bounded commuting projection witness (`d_k π_k = π_{k+1} d_k`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommutingProjectionWitness {
    /// Measured maximum commutator discrepancy `‖d π f − π d f‖_∞`.
    pub max_commutator_residual: f64,
    /// Admitted commutator tolerance (`max_commutator_residual <= tolerance`).
    pub tolerance: f64,
    /// Empirical or analytical operator bound `C_π >= 1.0`.
    pub projection_bound: f64,
    /// Number of test fields checked for commutation.
    pub checked_fields: usize,
}

impl CommutingProjectionWitness {
    /// Construct and validate a commuting-projection witness.
    pub fn verify(
        max_commutator_residual: f64,
        tolerance: f64,
        projection_bound: f64,
        checked_fields: usize,
    ) -> Result<Self, FormulationError> {
        let w = Self {
            max_commutator_residual,
            tolerance,
            projection_bound,
            checked_fields,
        };
        w.validate()?;
        Ok(w)
    }

    fn validate(&self) -> Result<(), FormulationError> {
        if self.checked_fields == 0 {
            return Err(FormulationError::CommutingProjection(
                "at least one commuting-projection field check is required",
            ));
        }
        if !self.max_commutator_residual.is_finite()
            || self.max_commutator_residual < 0.0
            || !self.tolerance.is_finite()
            || self.tolerance <= 0.0
        {
            return Err(FormulationError::CommutingProjection(
                "nonfinite or invalid commutator tolerance/residual",
            ));
        }
        if self.max_commutator_residual > self.tolerance {
            return Err(FormulationError::CommutingProjection(
                "commutator residual exceeds declared tolerance",
            ));
        }
        if !self.projection_bound.is_finite() || self.projection_bound < 1.0 {
            return Err(FormulationError::CommutingProjection(
                "projection stability constant must be finite and >= 1.0",
            ));
        }
        Ok(())
    }
}

/// Explicit boundary / gauge mechanism removing continuous kernel modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryGaugeKind {
    /// Essential Dirichlet boundary condition eliminating boundary DOFs.
    EssentialDirichlet,
    /// Natural Neumann boundary condition paired with mean-zero constraint.
    NaturalNeumannMeanZero,
    /// Explicit harmonic cohomology deflation (`fs_feec::deflate_harmonics`).
    HarmonicDeflation,
    /// Saddle-point Lagrange multiplier gauge (e.g. Coulomb gauge / mixed Darcy).
    MixedLagrangeGauge,
}

/// Lane 3: boundary and gauge treatment witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryGaugeWitness {
    /// Active boundary/gauge strategy.
    pub kind: BoundaryGaugeKind,
    /// Number of boundary or gauge-constrained DOFs.
    pub constrained_dofs: usize,
    /// Remaining free DOFs in the restricted system.
    pub free_dofs: usize,
    /// Verified dimension of the restricted system's nullspace (must be `0`).
    pub verified_kernel_dim: usize,
}

impl BoundaryGaugeWitness {
    fn validate(&self) -> Result<(), FormulationError> {
        if self.free_dofs == 0 {
            return Err(FormulationError::BoundaryGauge(
                "restricted system has zero free DOFs",
            ));
        }
        if self.constrained_dofs == 0 {
            return Err(FormulationError::BoundaryGauge(
                "boundary/gauge treatment must constrain at least one DOF or mode",
            ));
        }
        if self.verified_kernel_dim != 0 {
            return Err(FormulationError::BoundaryGauge(
                "unremoved nullspace modes remain after boundary/gauge restriction",
            ));
        }
        Ok(())
    }
}

/// Lane 4: discrete coercivity or LBB inf-sup stability witness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StabilityWitness {
    /// Coercive SPD restricted operator with verified extreme eigenvalues.
    Coercive {
        /// Computed smallest eigenvalue / coercivity constant `λ_min > 0`.
        alpha_lower: f64,
        /// Computed largest eigenvalue `λ_max >= α_lower`.
        lambda_max: f64,
        /// Spectral condition number `κ = λ_max / λ_min`.
        condition_number: f64,
    },
    /// Saddle / mixed formulation with verified discrete LBB inf-sup constant.
    InfSup {
        /// Discrete inf-sup constant `β_h > 0`.
        beta_h: f64,
        /// Coercivity constant on the divergence/curl-free kernel `α_K > 0`.
        kernel_coercivity: f64,
        /// Overall saddle-system condition number estimate.
        condition_number: f64,
    },
}

struct JacobiPrecond {
    inv_diag: Vec<f64>,
}

impl Precond for JacobiPrecond {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for ((dst, &ri), &d) in z.iter_mut().zip(r).zip(&self.inv_diag) {
            *dst = ri * d;
        }
    }
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize_slice(v: &mut [f64]) -> f64 {
    let norm = fs_math::det::sqrt(dot_slice(v, v));
    if norm > 0.0 && norm.is_finite() {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
    norm
}

/// Compute executable coercivity bounds `(λ_min, λ_max, κ)` on a restricted SPD CSR matrix.
///
/// Uses deterministic power iteration for `λ_max` and Jacobi-preconditioned PCG inverse
/// iteration for `λ_min`, verifying Rayleigh quotients and refusing non-SPD, singular,
/// or non-convergent matrices.
pub fn estimate_spd_coercivity(
    matrix: &Csr,
    power_iters: usize,
    pcg_max_iters: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<StabilityWitness, FormulationError> {
    poll(cancelled)?;
    let n = matrix.nrows();
    if n == 0 || n != matrix.ncols() {
        return Err(FormulationError::Stability(
            "coercivity check requires a nonempty square matrix",
        ));
    }
    let mut inv_diag = Vec::with_capacity(n);
    for r in 0..n {
        poll(cancelled)?;
        let d = matrix.get(r, r);
        if !d.is_finite() || d <= 0.0 {
            return Err(FormulationError::Stability(
                "matrix lacks strictly positive finite diagonal entries",
            ));
        }
        let (cols, vals) = matrix.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            if !v.is_finite() {
                return Err(FormulationError::Stability(
                    "matrix contains nonfinite entries",
                ));
            }
            if r != c {
                let t = matrix.get(c, r);
                if (v - t).abs() > 1e-12 * v.abs().max(t.abs()).max(1.0) {
                    return Err(FormulationError::Stability(
                        "coercivity check requires a symmetric operator",
                    ));
                }
            }
        }
        inv_diag.push(1.0 / d);
    }
    let upper = spectral_radius_upper_bound(matrix);
    if !upper.is_finite() || upper <= 0.0 {
        return Err(FormulationError::Stability(
            "nonfinite or nonpositive spectral bound",
        ));
    }

    // Deterministic non-uniform seed vector avoiding trivial symmetry cancellations.
    let seed = |len: usize| -> Vec<f64> {
        let mut v: Vec<f64> = (0..len)
            .map(|i| 1.0 + ((i.wrapping_mul(37).wrapping_add(13)) % 17) as f64 / 17.0)
            .collect();
        normalize_slice(&mut v);
        v
    };

    // 1. Power iteration for lambda_max.
    let mut v_max = seed(n);
    let mut w = vec![0.0_f64; n];
    let mut lambda_max = 0.0_f64;
    let iters = power_iters.max(10);
    for _ in 0..iters {
        poll(cancelled)?;
        matrix.spmv(&v_max, &mut w);
        let rq = dot_slice(&v_max, &w);
        if !rq.is_finite() || rq <= 0.0 {
            return Err(FormulationError::Stability(
                "nonpositive Rayleigh quotient during lambda_max estimation",
            ));
        }
        lambda_max = rq;
        if normalize_slice(&mut w) <= 0.0 {
            return Err(FormulationError::Stability(
                "zero image encountered during lambda_max estimation",
            ));
        }
        v_max.copy_from_slice(&w);
    }

    // 2. Inverse power iteration using Jacobi-PCG for lambda_min.
    let precond = JacobiPrecond { inv_diag };
    let mut v_min = seed(n);
    let mut y = vec![0.0_f64; n];
    let mut lambda_min = lambda_max;
    let inv_iters = power_iters.clamp(8, 30);
    for _ in 0..inv_iters {
        poll(cancelled)?;
        y.fill(0.0);
        let report = pcg(matrix, &v_min, &mut y, &precond, 1e-11, pcg_max_iters.max(200));
        if !report.converged || y.iter().any(|x| !x.is_finite()) {
            return Err(FormulationError::Stability(
                "inverse iteration PCG failed to converge (operator may be singular or indefinite)",
            ));
        }
        if normalize_slice(&mut y) <= 0.0 {
            return Err(FormulationError::Stability(
                "degenerate inverse-iteration vector",
            ));
        }
        v_min.copy_from_slice(&y);
        matrix.spmv(&v_min, &mut w);
        let rq = dot_slice(&v_min, &w);
        if !rq.is_finite() || rq <= 0.0 {
            return Err(FormulationError::Stability(
                "nonpositive Rayleigh quotient during lambda_min estimation",
            ));
        }
        lambda_max = lambda_max.max(rq);
        lambda_min = lambda_min.min(rq);
    }

    let condition_number = lambda_max / lambda_min;
    if !condition_number.is_finite() || lambda_min <= 1e-14 * lambda_max {
        return Err(FormulationError::Stability(
            "operator is numerically singular (lambda_min / lambda_max <= 1e-14)",
        ));
    }

    let witness = StabilityWitness::Coercive {
        alpha_lower: lambda_min,
        lambda_max,
        condition_number,
    };
    witness.validate()?;
    Ok(witness)
}

impl StabilityWitness {
    /// Condition number reported by this stability witness.
    #[must_use]
    pub const fn condition_number(&self) -> f64 {
        match *self {
            Self::Coercive {
                condition_number, ..
            }
            | Self::InfSup {
                condition_number, ..
            } => condition_number,
        }
    }

    fn validate(&self) -> Result<(), FormulationError> {
        match *self {
            Self::Coercive {
                alpha_lower,
                lambda_max,
                condition_number,
            } => {
                if !alpha_lower.is_finite()
                    || alpha_lower <= 0.0
                    || !lambda_max.is_finite()
                    || lambda_max < alpha_lower
                    || !condition_number.is_finite()
                    || condition_number < 1.0 - 1e-12
                {
                    return Err(FormulationError::Stability(
                        "invalid coercive stability constants",
                    ));
                }
                let expected_cond = lambda_max / alpha_lower;
                if !expected_cond.is_finite()
                    || (expected_cond - condition_number).abs() > 1e-9 * expected_cond.max(1.0)
                {
                    return Err(FormulationError::Stability(
                        "reported condition_number disagrees with lambda_max / alpha_lower",
                    ));
                }
            }
            Self::InfSup {
                beta_h,
                kernel_coercivity,
                condition_number,
            } => {
                if !beta_h.is_finite()
                    || beta_h <= 0.0
                    || !kernel_coercivity.is_finite()
                    || kernel_coercivity <= 0.0
                    || !condition_number.is_finite()
                    || condition_number < 1.0
                {
                    return Err(FormulationError::Stability(
                        "invalid inf-sup stability constants",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Lane 5: discrete compactness / eigenmode check (mandatory for vector/curl-curl lanes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompactnessWitness {
    /// Scalar H1 elliptic lane where compact Rellich embedding holds directly.
    NotApplicableScalarH1,
    /// Verified discrete eigenmode spectrum matching topological Betti number.
    VerifiedEigenmodes {
        /// Count of discrete zero-frequency modes observed.
        zero_mode_count: usize,
        /// Exact topological Betti number `b_k` of the complex.
        betti_number: usize,
        /// First strictly positive physical eigenvalue.
        first_nonzero_eigenvalue: f64,
        /// Must be `false` for certification.
        spurious_modes_detected: bool,
    },
}

impl CompactnessWitness {
    fn validate(&self) -> Result<(), FormulationError> {
        match *self {
            Self::NotApplicableScalarH1 => Ok(()),
            Self::VerifiedEigenmodes {
                zero_mode_count,
                betti_number,
                first_nonzero_eigenvalue,
                spurious_modes_detected,
            } => {
                if zero_mode_count != betti_number {
                    return Err(FormulationError::Compactness(
                        "discrete zero-mode count disagrees with topological Betti number",
                    ));
                }
                if !first_nonzero_eigenvalue.is_finite() || first_nonzero_eigenvalue <= 0.0 {
                    return Err(FormulationError::Compactness(
                        "first nonzero eigenvalue must be finite and positive",
                    ));
                }
                if spurious_modes_detected {
                    return Err(FormulationError::Compactness(
                        "spurious eigenmodes detected",
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Lane 6: bulk material positivity, anisotropy, and nonlinear monotonicity witness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialLawWitness {
    /// Minimum pointwise material eigenvalue / scalar weight `w_min > 0`.
    pub w_min: f64,
    /// Maximum pointwise material eigenvalue / scalar weight `w_max >= w_min`.
    pub w_max: f64,
    /// Ratio `w_max / w_min` capturing anisotropy and interface jump contrast.
    pub contrast_ratio: f64,
    /// For nonlinear bulk laws `w(|v|^2)`, minimum sampled differential slope
    /// `w(s) + 2 s w'(s) > 0`; `None` for linear bulk laws.
    pub nonlinear_min_differential_slope: Option<f64>,
}

impl MaterialLawWitness {
    fn validate(&self) -> Result<(), FormulationError> {
        if !self.w_min.is_finite()
            || self.w_min <= 0.0
            || !self.w_max.is_finite()
            || self.w_max < self.w_min
            || !self.contrast_ratio.is_finite()
            || self.contrast_ratio < 1.0 - 1e-12
        {
            return Err(FormulationError::MaterialLaw(
                "invalid material positivity or contrast bounds",
            ));
        }
        let expected_ratio = self.w_max / self.w_min;
        if !expected_ratio.is_finite()
            || (expected_ratio - self.contrast_ratio).abs() > 1e-9 * expected_ratio.max(1.0)
        {
            return Err(FormulationError::MaterialLaw(
                "reported contrast_ratio disagrees with w_max / w_min",
            ));
        }
        if let Some(slope) = self.nonlinear_min_differential_slope
            && (!slope.is_finite() || slope <= 0.0)
        {
            return Err(FormulationError::MaterialLaw(
                "nonlinear bulk law lacks positive differential monotonicity slope",
            ));
        }
        Ok(())
    }
}

/// Lane 7: quadrature consistency witness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadratureWitness {
    /// Polynomial degree integrated exactly by the active rule.
    pub exact_degree: u8,
    /// Minimum polynomial degree required for consistency of the discrete form.
    pub required_degree: u8,
    /// Optional empirical difference between `q` and refined `2q` quadrature rules.
    pub empirical_refinement_diff: Option<f64>,
    /// Optional tolerance paired with `empirical_refinement_diff`.
    pub refinement_tolerance: Option<f64>,
}

impl QuadratureWitness {
    fn validate(&self) -> Result<(), FormulationError> {
        if self.empirical_refinement_diff.is_some() != self.refinement_tolerance.is_some() {
            return Err(FormulationError::Quadrature(
                "empirical_refinement_diff and refinement_tolerance must both be set or both omitted",
            ));
        }
        if self.exact_degree < self.required_degree {
            match (self.empirical_refinement_diff, self.refinement_tolerance) {
                (Some(diff), Some(tol))
                    if diff.is_finite()
                        && tol.is_finite()
                        && diff >= 0.0
                        && tol > 0.0
                        && diff <= tol => {}
                _ => {
                    return Err(FormulationError::Quadrature(
                        "quadrature exact degree is below required degree without passing empirical refinement bound",
                    ));
                }
            }
        }
        if let (Some(diff), Some(tol)) = (self.empirical_refinement_diff, self.refinement_tolerance)
            && (!diff.is_finite() || !tol.is_finite() || diff < 0.0 || tol <= 0.0 || diff > tol)
        {
            return Err(FormulationError::Quadrature(
                "empirical quadrature refinement error exceeds tolerance",
            ));
        }
        Ok(())
    }
}

/// One mesh-refinement level in a QoI / MMS convergence ladder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinementLevel {
    /// Characteristic mesh spacing `h > 0` (strictly decreasing across levels).
    pub h: f64,
    /// Number of free DOFs on this level.
    pub ndof: usize,
    /// Computed condition number of the restricted operator on this level.
    pub condition_number: f64,
    /// Independently measured L2 or QoI error norm `> 0`.
    pub error: f64,
}

/// Lane 8: independently checked convergence-order witness across a refinement ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct QoiConvergenceWitness {
    /// Theoretical convergence order (e.g. `2.0` for P1 L2 error).
    pub expected_order: f64,
    /// Admitted slope tolerance (default house G1 gate: `0.2`).
    pub order_tolerance: f64,
    /// Refinement ladder in strictly decreasing `h` order (at least 2 levels).
    pub levels: Vec<RefinementLevel>,
    /// Pairwise observed orders `log(e_i / e_{i+1}) / log(h_i / h_{i+1})`.
    pub observed_orders: Vec<f64>,
    /// Final (asymptotic) observed convergence order.
    pub asymptotic_order: f64,
}

impl QoiConvergenceWitness {
    /// Build and validate a convergence-order witness from measured refinement levels.
    pub fn from_ladder(
        expected_order: f64,
        order_tolerance: f64,
        levels: Vec<RefinementLevel>,
    ) -> Result<Self, FormulationError> {
        if !expected_order.is_finite()
            || expected_order <= 0.0
            || !order_tolerance.is_finite()
            || order_tolerance <= 0.0
        {
            return Err(FormulationError::QoiConvergence(
                "expected_order and order_tolerance must be finite and positive",
            ));
        }
        if levels.len() < 2 {
            return Err(FormulationError::QoiConvergence(
                "at least two refinement levels are required to measure convergence order",
            ));
        }
        for level in &levels {
            if !level.h.is_finite()
                || level.h <= 0.0
                || level.ndof == 0
                || !level.condition_number.is_finite()
                || level.condition_number < 1.0 - 1e-12
                || !level.error.is_finite()
                || level.error <= 0.0
            {
                return Err(FormulationError::QoiConvergence(
                    "invalid mesh spacing, condition number, or error in refinement ladder",
                ));
            }
        }
        let mut observed_orders = Vec::with_capacity(levels.len() - 1);
        for pair in levels.windows(2) {
            let (coarse, fine) = (pair[0], pair[1]);
            if fine.h >= coarse.h {
                return Err(FormulationError::QoiConvergence(
                    "refinement ladder mesh sizes h must strictly decrease",
                ));
            }
            let ratio_h = coarse.h / fine.h;
            let ratio_e = coarse.error / fine.error;
            let order = fs_math::det::ln(ratio_e) / fs_math::det::ln(ratio_h);
            if !order.is_finite() {
                return Err(FormulationError::QoiConvergence(
                    "nonfinite observed convergence order",
                ));
            }
            observed_orders.push(order);
        }
        let asymptotic_order = *observed_orders.last().expect("at least 1 order");
        if (asymptotic_order - expected_order).abs() > order_tolerance {
            return Err(FormulationError::QoiConvergence(
                "asymptotic convergence order deviates beyond declared tolerance",
            ));
        }
        Ok(Self {
            expected_order,
            order_tolerance,
            levels,
            observed_orders,
            asymptotic_order,
        })
    }

    fn validate(&self) -> Result<(), FormulationError> {
        let recomputed = Self::from_ladder(
            self.expected_order,
            self.order_tolerance,
            self.levels.clone(),
        )?;
        if recomputed.observed_orders.len() != self.observed_orders.len()
            || recomputed
                .observed_orders
                .iter()
                .zip(&self.observed_orders)
                .any(|(a, b)| !b.is_finite() || (a - b).abs() > 1e-12)
            || (recomputed.asymptotic_order - self.asymptotic_order).abs() > 1e-12
        {
            return Err(FormulationError::QoiConvergence(
                "stored observed orders disagree with refinement ladder recomputation",
            ));
        }
        Ok(())
    }
}

/// Complete uncertified 8-lane formulation proof bundle filled by a PDE consumer.
#[derive(Debug, Clone, PartialEq)]
pub struct FormulationProofLane {
    /// Stable formulation identifier (e.g. `"e0b.heat_anisotropic_3d"`).
    pub formulation_id: String,
    /// Orientation contract of the primary unknown form.
    pub orientation: OrientationContract,
    /// SI dimensions of the primary unknown field.
    pub field_dims: Dims,
    /// SI dimensions of the bulk material coefficient.
    pub material_dims: Dims,
    /// Lane 1: exact subcomplex `dd = 0`.
    pub exact_sequence: ExactSequenceWitness,
    /// Lane 2: bounded commuting projection.
    pub commuting_projection: CommutingProjectionWitness,
    /// Lane 3: boundary/gauge treatment.
    pub boundary_gauge: BoundaryGaugeWitness,
    /// Lane 4: coercivity or discrete inf-sup.
    pub stability: StabilityWitness,
    /// Lane 5: discrete compactness / eigenmode check.
    pub compactness: CompactnessWitness,
    /// Lane 6: material positivity / monotonicity.
    pub material_law: MaterialLawWitness,
    /// Lane 7: quadrature consistency.
    pub quadrature: QuadratureWitness,
    /// Lane 8: QoI / MMS convergence order.
    pub qoi_convergence: QoiConvergenceWitness,
}

/// Certified formulation receipt minted ONLY after all 8 proof lanes pass validation.
#[derive(Debug, Clone, PartialEq)]
pub struct FormulationCertificate {
    lane: FormulationProofLane,
}

impl FormulationProofLane {
    /// Validate all eight FEEC formulation proof lanes and mint a [`FormulationCertificate`].
    pub fn certify(self) -> Result<FormulationCertificate, FormulationError> {
        if self.formulation_id.trim().is_empty() {
            return Err(FormulationError::InvalidIdentity(
                "formulation_id must be non-empty",
            ));
        }
        if self.exact_sequence.domain_dim != self.orientation.domain_dim() {
            return Err(FormulationError::ExactSequence(
                "exact-sequence domain_dim disagrees with orientation contract",
            ));
        }
        self.exact_sequence.validate()?;
        self.commuting_projection.validate()?;
        self.boundary_gauge.validate()?;
        self.stability.validate()?;
        self.compactness.validate()?;
        self.material_law.validate()?;
        self.quadrature.validate()?;
        self.qoi_convergence.validate()?;
        Ok(FormulationCertificate { lane: self })
    }
}

impl FormulationCertificate {
    /// Inspect the verified underlying proof-lane bundle.
    #[must_use]
    pub const fn lane(&self) -> &FormulationProofLane {
        &self.lane
    }

    /// Format a bounded, deterministic single-line structured summary suitable for
    /// G0/G1 logs and new-domains E2E receipts (retaining formulation ID, units,
    /// exact-sequence status, stability condition number, and per-level orders).
    #[must_use]
    pub fn structured_summary(&self) -> String {
        let l = &self.lane;
        let conds: Vec<String> = l
            .qoi_convergence
            .levels
            .iter()
            .map(|lv| format!("{:.3e}", lv.condition_number))
            .collect();
        let orders: Vec<String> = l
            .qoi_convergence
            .observed_orders
            .iter()
            .map(|o| format!("{o:.4}"))
            .collect();
        let dd_max = l
            .exact_sequence
            .d1_d0_max_abs
            .max(l.exact_sequence.d2_d1_max_abs.unwrap_or(0));
        format!(
            "formulation={} dim={} deg={} dd_max={} kappa={:.3e} conds=[{}] orders=[{}] asymptotic={:.4} expected={:.2}±{:.2} mat_contrast={:.3e} field_dims={:?} mat_dims={:?}",
            l.formulation_id,
            l.orientation.domain_dim(),
            l.orientation.degree(),
            dd_max,
            l.stability.condition_number(),
            conds.join(","),
            orders.join(","),
            l.qoi_convergence.asymptotic_order,
            l.qoi_convergence.expected_order,
            l.qoi_convergence.order_tolerance,
            l.material_law.contrast_ratio,
            l.field_dims.0,
            l.material_dims.0,
        )
    }
}
