//! Hiptmair–Xu / Auxiliary-Space Maxwell Solver (HX/AMS) preconditioner for
//! 3-D `H(curl)` SPD systems (`frankensim-ext-solver-hx-preconditioner-12l2`).
//!
//! # Mathematical Decomposition
//!
//! For a symmetric positive definite discrete curl-curl + mass edge operator
//! `A = d1^T M_2(nu) d1 + M_1(beta)` on a 3-D edge complex (lowest-order
//! Whitney / Nédélec 1-forms, or high-order spaces supplying explicit transfer
//! operators), the regular decomposition separates `H(curl)` into:
//!
//! ```text
//! V_h^edge = V_h^edge (edge smoother)
//!          + G H^1_h   (scalar gradient auxiliary space, d1 G = 0)
//!          + sum_c Pi_c H^1_h (vector nodal [H^1]^3 auxiliary spaces)
//!          + H         (harmonic / cohomology coarse space for beta_1 > 0)
//! ```
//!
//! where:
//! - `G` is the discrete gradient (`d0`, with one gauge vertex removed per
//!   pure-Neumann connected component so `A_G = G^T A G` is strictly SPD without
//!   altering `range(G)`),
//! - `Pi_c` (`c in {x, y, z}`) are the Whitney/Nédélec lowest-order vector
//!   nodal interpolation operators `(Pi_c u)_e = 0.5 * (u(a) + u(b)) * (x_b[c] - x_a[c])`
//!   (hypre AMS decoupled-coordinate formulation, Kolev & Vassilevski 2009),
//! - `H` is an explicit `k`-column cohomology/harmonic basis (`k = beta_1`)
//!   solved exactly via dense Cholesky on `A_H = H^T A H` — mathematically
//!   necessary on multiply-connected domains when `beta << nu`, because
//!   individual Cartesian components of a harmonic 1-form carry nonzero curl
//!   and would otherwise be mis-scaled by `1/nu` instead of `1/beta`,
//! - high-order `H(curl)` spaces supply their exact transfer matrices `(G, [Pi_c], H)`
//!   directly through [`HiptmairXuPreconditioner::from_transfers`].
//!
//! Both [`HxCycle::Additive`] and [`HxCycle::SymmetricMultiplicative`] (exact
//! palindrome subspace sweep) are unconditionally symmetric positive definite
//! whenever `A` is SPD, admitting use with [`crate::checked_cg`] and
//! [`crate::CgState`] as well as [`crate::FgmresState`].
//!
//! # Honesty & Explicit Assumptions
//!
//! - Boundary conditions, topology (`beta_1` vs attached cohomology basis), and
//!   declared/measured coefficient contrasts are recorded explicitly in
//!   [`HxAssumptions`].
//! - Iteration counts and component timings are measured and reported in
//!   [`HxSolveReport`] / [`HxComponentStats`] — never invented from the
//!   preconditioner family name.
//! - `#![forbid(unsafe_code)]`, deterministic inner products via [`crate::dot`],
//!   no FMA contractions in smoother sweeps, bounded setup budgets, and
//!   cooperative cancellation with zero partial publication.

#![forbid(unsafe_code)]

use core::cell::RefCell;
use core::fmt;
use std::time::Instant;

use fs_sparse::ops::{spgemm, symmetrize, transpose};
use fs_sparse::precond::{Chebyshev, Precond, SaAmg};
use fs_sparse::{Coo, Csr};

use crate::checked_cg::{CheckedCgConfig, CheckedCgError, CheckedCgSolution, checked_cg};
use crate::nonlinear::{
    AdmittedLinearSolver, DefinitenessEvidence, LinearSolverKind, LinearSystemFinding,
    LinearSystemVerifier, LinearVerificationError, NullspaceEvidence, PreconditionerClass,
    SolverAdmissionError, SourceCompatibility, SymmetryEvidence, admit_linear_solver,
    verify_linear_system,
};
use crate::op::{CsrOp, LinearOp};
use crate::{dot, norm2};

/// Maximum auxiliary subspace dimension solved by exact dense Cholesky before
/// handing off to nodal smoothed-aggregation AMG (`SaAmg`).
const DIRECT_AUX_CUTOFF: usize = 48;

/// Typed refusal surface for Hiptmair–Xu / AMS setup and checked solves.
#[derive(Debug, Clone, PartialEq)]
pub enum HxError {
    /// Invalid configuration parameter (omega, AMG strength, tolerance, etc.).
    InvalidConfig(&'static str),
    /// Vector or matrix dimension disagreement.
    DimensionMismatch {
        /// Expected length or dimension.
        expected: usize,
        /// Observed length or dimension.
        actual: usize,
        /// Context describing the mismatch.
        context: &'static str,
    },
    /// Matrix failed structural, finiteness, positive-diagonal, or symmetry admission.
    MalformedMatrix(&'static str),
    /// Declared edge, vertex, harmonic, or nonzero budget exceeded before commit.
    BudgetExceeded {
        /// Name of the exceeded budget field.
        field: &'static str,
        /// Required count.
        required: usize,
        /// Configured inclusive ceiling.
        limit: usize,
    },
    /// Invalid mesh topology, coordinates, or free-edge index map.
    InvalidGeometry(&'static str),
    /// Harmonic/cohomology basis had invalid shape, nonfinite entries, or failed SPD Cholesky.
    InvalidHarmonicBasis(&'static str),
    /// Caller-supplied high-order transfer operator failed validation.
    InvalidTransferOperator(&'static str),
    /// Linear solver admission refused the verified operator/source pair.
    AdmissionRefused(SolverAdmissionError),
    /// Linear verification failed before admission.
    VerificationRefused(LinearVerificationError),
    /// Underlying checked CG solve failed to converge or hit a refusal.
    SolveFailed(String),
    /// Cooperative cancellation was observed before setup or solve completion.
    Cancelled,
}

impl fmt::Display for HxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hiptmair-xu preconditioner error: {self:?}")
    }
}

impl std::error::Error for HxError {}

impl From<SolverAdmissionError> for HxError {
    fn from(value: SolverAdmissionError) -> Self {
        Self::AdmissionRefused(value)
    }
}

impl From<LinearVerificationError> for HxError {
    fn from(value: LinearVerificationError) -> Self {
        Self::VerificationRefused(value)
    }
}

/// Explicit boundary-condition classification recorded on the built preconditioner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HxBoundaryClass {
    /// All edges free (natural / zero tangential-H boundary); scalar gradient
    /// auxiliary space fixes one gauge vertex per connected component.
    Natural {
        /// Number of gauge vertices pinned (one per pure-Neumann component).
        gauge_vertices_pinned: usize,
    },
    /// Homogeneous essential tangential-trace Dirichlet boundary eliminated from
    /// both the edge matrix and the nodal auxiliary spaces.
    EssentialDirichlet {
        /// Number of eliminated essential edges.
        fixed_edges: usize,
        /// Number of eliminated essential vertices.
        fixed_vertices: usize,
    },
    /// Custom transfer operators supplied by caller (e.g. high-order Nédélec).
    TransferSupplied,
}

/// Explicit first-Betti topology classification and cohomology coarse-space status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HxTopologyClass {
    /// Simply connected (`beta_1 == 0`) or topology undeclared with zero harmonics.
    SimplyConnected,
    /// Multiply connected (`beta_1 > 0`); records whether the cohomology coarse
    /// space was actually attached or omitted (e.g. for ablation studies).
    MultiplyConnected {
        /// Declared or computed first Betti number `beta_1`.
        betti_1: usize,
        /// Number of attached cohomology basis columns.
        cohomology_dim: usize,
        /// `true` iff `cohomology_dim < betti_1` (cohomology coarse space missing/incomplete).
        cohomology_incomplete: bool,
    },
}

/// Explicit assumptions and measured matrix diagnostics retained on the preconditioner.
#[derive(Debug, Clone, PartialEq)]
pub struct HxAssumptions {
    /// Boundary-condition treatment.
    pub boundary: HxBoundaryClass,
    /// Topology and cohomology coarse-space status.
    pub topology: HxTopologyClass,
    /// Edge-space system dimension `n_free`.
    pub edge_dofs: usize,
    /// Active scalar gradient auxiliary DOFs.
    pub gradient_dofs: usize,
    /// Active vector nodal auxiliary DOFs per transfer component.
    pub vector_nodal_dofs: Vec<usize>,
    /// Active cohomology coarse-space dimension.
    pub cohomology_dofs: usize,
    /// Ratio `max_i A_ii / min_i A_ii` measured on the input edge matrix.
    pub measured_diagonal_ratio: f64,
    /// Whether transfers came from [`HiptmairXuPreconditioner::from_transfers`].
    pub high_order_transfer: bool,
    /// Optional caller-declared reluctivity/curl-weight contrast (for audit logging).
    pub declared_curl_contrast: Option<f64>,
    /// Optional caller-declared mass-weight contrast (for audit logging).
    pub declared_mass_contrast: Option<f64>,
}

/// Cycle combination rule for the HX auxiliary subspaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HxCycle {
    /// Pure additive Schwarz: `B = S + G B_G G^T + sum_c Pi_c B_c Pi_c^T + H A_H^{-1} H^T`.
    /// Unconditionally SPD for any SPD `A` and SPD subspace solvers.
    Additive,
    /// Exact symmetric palindrome multiplicative cycle:
    /// forward smooth -> gradient -> vector nodal (0..k) -> exact cohomology ->
    /// vector nodal (k-1..0) -> gradient -> adjoint backward smooth.
    /// Unconditionally SPD for any SPD `A` and contractive symmetric subspace solvers.
    SymmetricMultiplicative,
}

/// Edge-space smoother choice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HxSmootherKind {
    /// Exact SSOR / Symmetric Gauss–Seidel with relaxation `omega in (0, 2)` (default `1.0`).
    /// Strictly SPD on any SPD matrix with zero spectral-bound guesswork.
    SymmetricGaussSeidel {
        /// Relaxation parameter `omega in (0, 2)`.
        omega: f64,
    },
    /// Symmetric Chebyshev polynomial smoother via `fs_sparse::precond::Chebyshev`.
    Chebyshev {
        /// Polynomial degree (`1..=8`).
        degree: usize,
    },
}

/// Configuration for [`HiptmairXuPreconditioner`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HxConfig {
    /// Additive or symmetric-multiplicative cycle.
    pub cycle: HxCycle,
    /// Edge-space smoother.
    pub smoother: HxSmootherKind,
    /// Smoothed-aggregation AMG strength threshold `theta in (0, 1)`.
    pub amg_strength: f64,
    /// Chebyshev smoother degree inside nodal `SaAmg` (`1..=8`).
    pub amg_smoother_degree: usize,
    /// Include scalar-gradient auxiliary space `G`.
    pub use_scalar_gradient: bool,
    /// Include vector-nodal auxiliary spaces `Pi_c`.
    pub use_vector_nodal: bool,
    /// Include harmonic/cohomology coarse space `H` when supplied.
    pub use_cohomology_coarse: bool,
    /// Relative symmetry check tolerance on input `A`.
    pub symmetry_rel_tol: f64,
    /// Optional caller-declared curl-weight contrast recorded in [`HxAssumptions`].
    pub declared_curl_contrast: Option<f64>,
    /// Optional caller-declared mass-weight contrast recorded in [`HxAssumptions`].
    pub declared_mass_contrast: Option<f64>,
}

impl Default for HxConfig {
    fn default() -> Self {
        Self {
            cycle: HxCycle::SymmetricMultiplicative,
            smoother: HxSmootherKind::SymmetricGaussSeidel { omega: 1.0 },
            amg_strength: 0.08,
            amg_smoother_degree: 2,
            use_scalar_gradient: true,
            use_vector_nodal: true,
            use_cohomology_coarse: true,
            symmetry_rel_tol: 1.0e-11,
            declared_curl_contrast: None,
            declared_mass_contrast: None,
        }
    }
}

impl HxConfig {
    /// Validates every numeric control parameter.
    pub fn validate(&self) -> Result<(), HxError> {
        match self.smoother {
            HxSmootherKind::SymmetricGaussSeidel { omega } => {
                if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
                    return Err(HxError::InvalidConfig(
                        "SymmetricGaussSeidel omega must lie strictly in (0, 2)",
                    ));
                }
            }
            HxSmootherKind::Chebyshev { degree } => {
                if !(1..=8).contains(&degree) {
                    return Err(HxError::InvalidConfig(
                        "Chebyshev smoother degree must lie in 1..=8",
                    ));
                }
            }
        }
        if !self.amg_strength.is_finite() || self.amg_strength <= 0.0 || self.amg_strength >= 1.0 {
            return Err(HxError::InvalidConfig(
                "amg_strength must lie strictly in (0, 1)",
            ));
        }
        if !(1..=8).contains(&self.amg_smoother_degree) {
            return Err(HxError::InvalidConfig(
                "amg_smoother_degree must lie in 1..=8",
            ));
        }
        if !self.symmetry_rel_tol.is_finite() || self.symmetry_rel_tol <= 0.0 {
            return Err(HxError::InvalidConfig(
                "symmetry_rel_tol must be finite and strictly positive",
            ));
        }
        if let Some(c) = self.declared_curl_contrast
            && (!c.is_finite() || c < 1.0)
        {
            return Err(HxError::InvalidConfig(
                "declared_curl_contrast must be finite and >= 1.0",
            ));
        }
        if let Some(c) = self.declared_mass_contrast
            && (!c.is_finite() || c < 1.0)
        {
            return Err(HxError::InvalidConfig(
                "declared_mass_contrast must be finite and >= 1.0",
            ));
        }
        Ok(())
    }
}

/// Explicit memory and dimension ceilings enforced before allocating or assembling Galerkin products.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HxBudgets {
    /// Inclusive maximum free edge DOFs.
    pub max_edges: usize,
    /// Inclusive maximum vertices in the auxiliary mesh.
    pub max_vertices: usize,
    /// Inclusive maximum cohomology basis columns.
    pub max_harmonics: usize,
    /// Inclusive maximum nonzeros in `A` or any single Galerkin transfer/auxiliary matrix.
    pub max_nnz: usize,
}

impl HxBudgets {
    /// Validates that budgets are positive where required.
    pub fn validate(&self) -> Result<(), HxError> {
        if self.max_edges == 0 || self.max_nnz == 0 {
            return Err(HxError::InvalidConfig(
                "HxBudgets max_edges and max_nnz must be > 0",
            ));
        }
        Ok(())
    }
}

/// Deterministic operation counts and optional component timing breakdown for roofline analysis.
///
/// NOTE: Only the call counters (`applications`, `*_calls`) are deterministic replay
/// invariants; the `*_ns` wall-clock fields are informational telemetry for later
/// roofline lanes and MUST NOT enter deterministic hashes or verdicts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HxComponentStats {
    /// Total preconditioner applications `B * r`.
    pub applications: u64,
    /// Number of edge smoother sweeps executed.
    pub smoother_calls: u64,
    /// Number of scalar-gradient auxiliary solves executed.
    pub gradient_calls: u64,
    /// Number of vector-nodal auxiliary solves executed (summed across components).
    pub vector_nodal_calls: u64,
    /// Number of cohomology coarse-space solves executed.
    pub cohomology_calls: u64,
    /// Accumulated wall time in edge smoothing [ns] (non-deterministic telemetry).
    pub smoother_ns: u64,
    /// Accumulated wall time in scalar-gradient auxiliary space [ns].
    pub gradient_ns: u64,
    /// Accumulated wall time in vector-nodal auxiliary spaces [ns].
    pub vector_nodal_ns: u64,
    /// Accumulated wall time in cohomology coarse space [ns].
    pub cohomology_ns: u64,
    /// Accumulated wall time in multiplicative residual updates [ns].
    pub residual_ns: u64,
}

/// Exact dense SPD Cholesky factor `A = L L^T` for small auxiliary spaces and cohomology coarse space.
#[derive(Debug, Clone)]
struct DenseSpdFactor {
    n: usize,
    /// Row-major lower triangular factor `L` of length `n * n`.
    lower: Vec<f64>,
}

impl DenseSpdFactor {
    fn factor_dense(n: usize, sym_row_major: &[f64]) -> Result<Self, &'static str> {
        if sym_row_major.len() != n * n {
            return Err("dense matrix length mismatch");
        }
        let mut lower = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = sym_row_major[i * n + j];
                if !sum.is_finite() {
                    return Err("nonfinite entry in dense SPD matrix");
                }
                for k in 0..j {
                    sum -= lower[i * n + k] * lower[j * n + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return Err("dense matrix failed strict SPD Cholesky pivot check");
                    }
                    lower[i * n + j] = fs_math::det::sqrt(sum);
                } else {
                    lower[i * n + j] = sum / lower[j * n + j];
                }
            }
        }
        Ok(Self { n, lower })
    }

    fn factor_csr(a: &Csr) -> Result<Self, &'static str> {
        let n = a.nrows();
        let mut dense = vec![0.0_f64; n * n];
        for r in 0..n {
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                dense[r * n + c] = v;
            }
        }
        Self::factor_dense(n, &dense)
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        let n = self.n;
        // Forward substitution L y = rhs.
        for i in 0..n {
            let mut sum = rhs[i];
            let row_off = i * n;
            for k in 0..i {
                sum -= self.lower[row_off + k] * out[k];
            }
            out[i] = sum / self.lower[row_off + i];
        }
        // Backward substitution L^T x = y.
        for i in (0..n).rev() {
            let mut sum = out[i];
            for k in (i + 1)..n {
                sum -= self.lower[k * n + i] * out[k];
            }
            out[i] = sum / self.lower[i * n + i];
        }
    }
}

enum AuxiliarySolver {
    Direct(DenseSpdFactor),
    Amg(SaAmg),
}

impl AuxiliarySolver {
    fn build(a: &Csr, config: &HxConfig) -> Result<Self, HxError> {
        let n = a.nrows();
        if n == 0 {
            return Err(HxError::MalformedMatrix(
                "auxiliary solver cannot be constructed for empty matrix",
            ));
        }
        if n <= DIRECT_AUX_CUTOFF {
            let factor = DenseSpdFactor::factor_csr(a).map_err(HxError::MalformedMatrix)?;
            Ok(Self::Direct(factor))
        } else {
            Ok(Self::Amg(SaAmg::new(
                a,
                config.amg_strength,
                config.amg_smoother_degree,
            )))
        }
    }

    fn apply(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Self::Direct(factor) => factor.solve(rhs, out),
            Self::Amg(amg) => amg.apply(rhs, out),
        }
    }

    fn operator_complexity(&self) -> f64 {
        match self {
            Self::Direct(_) => 1.0,
            Self::Amg(amg) => amg.operator_complexity(),
        }
    }
}

/// One Galerkin auxiliary subspace `P B_aux P^T`.
struct AuxiliarySubspace {
    prolongator: Csr,
    restrictor: Csr,
    solver: AuxiliarySolver,
    aux_dofs: usize,
}

impl AuxiliarySubspace {
    fn build(
        edge_matrix: &Csr,
        prolongator: Csr,
        config: &HxConfig,
        budgets: &HxBudgets,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<Self>, HxError> {
        if cancelled() {
            return Err(HxError::Cancelled);
        }
        let aux_dofs = prolongator.ncols();
        if aux_dofs == 0 {
            return Ok(None);
        }
        if prolongator.nnz() > budgets.max_nnz {
            return Err(HxError::BudgetExceeded {
                field: "max_nnz",
                required: prolongator.nnz(),
                limit: budgets.max_nnz,
            });
        }
        let restrictor = transpose(&prolongator);
        if cancelled() {
            return Err(HxError::Cancelled);
        }
        let ap = spgemm(edge_matrix, &prolongator);
        if ap.nnz() > budgets.max_nnz {
            return Err(HxError::BudgetExceeded {
                field: "max_nnz",
                required: ap.nnz(),
                limit: budgets.max_nnz,
            });
        }
        if cancelled() {
            return Err(HxError::Cancelled);
        }
        let raw_galerkin = spgemm(&restrictor, &ap);
        if raw_galerkin.nnz() > budgets.max_nnz {
            return Err(HxError::BudgetExceeded {
                field: "max_nnz",
                required: raw_galerkin.nnz(),
                limit: budgets.max_nnz,
            });
        }
        let galerkin = symmetrize(&raw_galerkin);
        for row in 0..aux_dofs {
            let d = galerkin.get(row, row);
            if !d.is_finite() || d <= 0.0 {
                return Err(HxError::MalformedMatrix(
                    "auxiliary Galerkin matrix has non-positive or nonfinite diagonal",
                ));
            }
        }
        if cancelled() {
            return Err(HxError::Cancelled);
        }
        let solver = AuxiliarySolver::build(&galerkin, config)?;
        if cancelled() {
            return Err(HxError::Cancelled);
        }
        Ok(Some(Self {
            prolongator,
            restrictor,
            solver,
            aux_dofs,
        }))
    }

    /// Computes `out += P * B_aux * (P^T * r)`.
    fn add_correction(&self, r: &[f64], out: &mut [f64]) {
        let mut rc = vec![0.0_f64; self.aux_dofs];
        self.restrictor.spmv(r, &mut rc);
        let mut zc = vec![0.0_f64; self.aux_dofs];
        self.solver.apply(&rc, &mut zc);
        let mut up = vec![0.0_f64; out.len()];
        self.prolongator.spmv(&zc, &mut up);
        for (dst, &delta) in out.iter_mut().zip(&up) {
            *dst += delta;
        }
    }
}

/// Exact cohomology coarse space `H (H^T A H)^{-1} H^T`.
struct CohomologySpace {
    /// `k` basis vectors, each of length `n_free`.
    basis: Vec<Vec<f64>>,
    factor: DenseSpdFactor,
}

impl CohomologySpace {
    fn build(
        edge_matrix: &Csr,
        basis: &[Vec<f64>],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Option<Self>, HxError> {
        if basis.is_empty() {
            return Ok(None);
        }
        let n = edge_matrix.nrows();
        let k = basis.len();
        for col in basis {
            if cancelled() {
                return Err(HxError::Cancelled);
            }
            if col.len() != n {
                return Err(HxError::InvalidHarmonicBasis(
                    "harmonic basis vector length disagrees with edge matrix dimension",
                ));
            }
            if col.iter().any(|v| !v.is_finite()) {
                return Err(HxError::InvalidHarmonicBasis(
                    "harmonic basis contains nonfinite entries",
                ));
            }
            if norm2(col) == 0.0 {
                return Err(HxError::InvalidHarmonicBasis(
                    "harmonic basis contains zero vector",
                ));
            }
        }
        let mut a_h = vec![0.0_f64; k * k];
        let mut ah_col = vec![0.0_f64; n];
        for j in 0..k {
            if cancelled() {
                return Err(HxError::Cancelled);
            }
            edge_matrix.spmv(&basis[j], &mut ah_col);
            for i in 0..=j {
                let v = dot(&basis[i], &ah_col);
                if !v.is_finite() {
                    return Err(HxError::InvalidHarmonicBasis(
                        "nonfinite Galerkin entry H^T A H",
                    ));
                }
                a_h[i * k + j] = v;
                a_h[j * k + i] = v;
            }
        }
        let factor = DenseSpdFactor::factor_dense(k, &a_h).map_err(|_| {
            HxError::InvalidHarmonicBasis(
                "harmonic basis Galerkin matrix H^T A H is not strictly SPD (linearly dependent or non-SPD A)",
            )
        })?;
        Ok(Some(Self {
            basis: basis.to_vec(),
            factor,
        }))
    }

    fn add_correction(&self, r: &[f64], out: &mut [f64]) {
        let k = self.basis.len();
        let mut y = vec![0.0_f64; k];
        for (slot, col) in y.iter_mut().zip(&self.basis) {
            *slot = dot(col, r);
        }
        let mut coeff = vec![0.0_f64; k];
        self.factor.solve(&y, &mut coeff);
        for (col, &c) in self.basis.iter().zip(&coeff) {
            for (dst, &val) in out.iter_mut().zip(col) {
                *dst += c * val;
            }
        }
    }
}

enum EdgeSmoother {
    Sgs {
        omega: f64,
        diag: Vec<f64>,
    },
    Chebyshev(Chebyshev),
}

/// Validates square, finite, positive-diagonal, symmetric CSR matrix `A` and
/// returns `(min_diag, max_diag)`.
fn validate_spd_candidate_csr(
    a: &Csr,
    symmetry_rel_tol: f64,
    max_nnz: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(f64, f64), HxError> {
    let n = a.nrows();
    if n == 0 || n != a.ncols() {
        return Err(HxError::MalformedMatrix(
            "edge matrix must be nonempty and square",
        ));
    }
    if a.nnz() > max_nnz {
        return Err(HxError::BudgetExceeded {
            field: "max_nnz",
            required: a.nnz(),
            limit: max_nnz,
        });
    }
    let mut min_diag = f64::INFINITY;
    let mut max_diag = 0.0_f64;
    for r in 0..n {
        if r & 255 == 0 && cancelled() {
            return Err(HxError::Cancelled);
        }
        let (cols, vals) = a.row(r);
        let mut diag_val = None;
        let mut prev_col = None;
        for (&c, &v) in cols.iter().zip(vals) {
            if c >= n {
                return Err(HxError::MalformedMatrix(
                    "edge matrix column index out of bounds",
                ));
            }
            if prev_col.is_some_and(|p| c <= p) {
                return Err(HxError::MalformedMatrix(
                    "edge matrix row has unsorted or duplicate columns",
                ));
            }
            prev_col = Some(c);
            if !v.is_finite() {
                return Err(HxError::MalformedMatrix(
                    "edge matrix contains nonfinite entry",
                ));
            }
            if c == r {
                diag_val = Some(v);
            } else {
                let transpose_v = a.get(c, r);
                let scale = v.abs().max(transpose_v.abs());
                if scale > 0.0 && (v - transpose_v).abs() > symmetry_rel_tol * scale {
                    return Err(HxError::MalformedMatrix(
                        "edge matrix failed symmetry tolerance check",
                    ));
                }
            }
        }
        let Some(d) = diag_val else {
            return Err(HxError::MalformedMatrix(
                "edge matrix is missing a diagonal entry",
            ));
        };
        if !d.is_finite() || d <= 0.0 {
            return Err(HxError::MalformedMatrix(
                "edge matrix diagonal must be strictly positive finite",
            ));
        }
        min_diag = min_diag.min(d);
        max_diag = max_diag.max(d);
    }
    Ok((min_diag, max_diag))
}

/// Forward Gauss–Seidel / SOR solve `(D / omega + L) y = rhs` with zero FMA.
fn sgs_forward_solve(a: &Csr, diag: &[f64], omega: f64, rhs: &[f64], y: &mut [f64]) {
    let inv_omega = 1.0 / omega;
    for r in 0..a.nrows() {
        let (cols, vals) = a.row(r);
        let mut sum = rhs[r];
        for (&c, &v) in cols.iter().zip(vals) {
            if c < r {
                sum -= v * y[c];
            } else {
                break;
            }
        }
        y[r] = sum / (diag[r] * inv_omega);
    }
}

/// Backward Gauss–Seidel / SOR solve `(D / omega + L^T) z = rhs` with zero FMA.
fn sgs_backward_solve(a: &Csr, diag: &[f64], omega: f64, rhs: &[f64], z: &mut [f64]) {
    let inv_omega = 1.0 / omega;
    for r in (0..a.nrows()).rev() {
        let (cols, vals) = a.row(r);
        let mut sum = rhs[r];
        for (&c, &v) in cols.iter().zip(vals).rev() {
            if c > r {
                sum -= v * z[c];
            } else {
                break;
            }
        }
        z[r] = sum / (diag[r] * inv_omega);
    }
}

/// Hiptmair–Xu / Auxiliary-Space Maxwell Solver (HX/AMS) preconditioner for 3-D
/// `H(curl)` SPD problems.
///
/// Implements [`Precond`] (for [`crate::checked_cg`] and [`crate::CgState`]),
/// and therefore also [`crate::FlexiblePreconditioner`] (for [`crate::FgmresState`])
/// via the crate's blanket implementation.
pub struct HiptmairXuPreconditioner {
    edge_matrix: Csr,
    cycle: HxCycle,
    symmetry_rel_tol: f64,
    smoother: EdgeSmoother,
    gradient: Option<AuxiliarySubspace>,
    vector_nodal: Vec<AuxiliarySubspace>,
    cohomology: Option<CohomologySpace>,
    assumptions: HxAssumptions,
    stats: RefCell<HxComponentStats>,
}

impl HiptmairXuPreconditioner {
    /// Builds the lowest-order Whitney/Nédélec Hiptmair–Xu / AMS preconditioner
    /// from an edge matrix `A`, oriented mesh edges `edges` (`[a, b]` with `a != b`),
    /// vertex coordinates `positions`, strictly ascending `free_edges`, Dirichlet
    /// vertex mask `fixed_vertices`, optional harmonic basis columns `harmonics`,
    /// and optional first Betti number `betti_1`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_lowest_order_mesh(
        edge_matrix: &Csr,
        edges: &[[u32; 2]],
        positions: &[[f64; 3]],
        free_edges: &[usize],
        fixed_vertices: &[bool],
        harmonics: &[Vec<f64>],
        betti_1: Option<usize>,
        config: HxConfig,
        budgets: HxBudgets,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, HxError> {
        if cancelled() {
            return Err(HxError::Cancelled);
        }
        config.validate()?;
        budgets.validate()?;

        let n_free = free_edges.len();
        let n_verts = positions.len();
        if n_free == 0 || edges.is_empty() || n_verts == 0 {
            return Err(HxError::InvalidGeometry(
                "mesh must have nonzero vertices, edges, and free edge DOFs",
            ));
        }
        if n_free > budgets.max_edges {
            return Err(HxError::BudgetExceeded {
                field: "max_edges",
                required: n_free,
                limit: budgets.max_edges,
            });
        }
        if n_verts > budgets.max_vertices {
            return Err(HxError::BudgetExceeded {
                field: "max_vertices",
                required: n_verts,
                limit: budgets.max_vertices,
            });
        }
        if harmonics.len() > budgets.max_harmonics {
            return Err(HxError::BudgetExceeded {
                field: "max_harmonics",
                required: harmonics.len(),
                limit: budgets.max_harmonics,
            });
        }
        if betti_1.is_some_and(|b| harmonics.len() > b) {
            return Err(HxError::InvalidHarmonicBasis(
                "more harmonic vectors supplied than declared betti_1",
            ));
        }
        if fixed_vertices.len() != n_verts {
            return Err(HxError::DimensionMismatch {
                expected: n_verts,
                actual: fixed_vertices.len(),
                context: "fixed_vertices must match positions length",
            });
        }
        if edge_matrix.nrows() != n_free || edge_matrix.ncols() != n_free {
            return Err(HxError::DimensionMismatch {
                expected: n_free,
                actual: edge_matrix.nrows(),
                context: "edge_matrix dimension must equal free_edges.len()",
            });
        }
        for p in positions {
            if p.iter().any(|c| !c.is_finite()) {
                return Err(HxError::InvalidGeometry(
                    "vertex coordinates contain nonfinite values",
                ));
            }
        }
        let mut prev_edge = None;
        for &e in free_edges {
            if e >= edges.len() {
                return Err(HxError::InvalidGeometry("free_edges index out of bounds"));
            }
            if prev_edge.is_some_and(|p| e <= p) {
                return Err(HxError::InvalidGeometry(
                    "free_edges must be strictly ascending with no duplicates",
                ));
            }
            prev_edge = Some(e);
            let [a, b] = edges[e];
            if a as usize >= n_verts || b as usize >= n_verts || a == b {
                return Err(HxError::InvalidGeometry(
                    "edge endpoint out of bounds or self-loop",
                ));
            }
        }

        let (min_diag, max_diag) = validate_spd_candidate_csr(
            edge_matrix,
            config.symmetry_rel_tol,
            budgets.max_nnz,
            cancelled,
        )?;
        let measured_diagonal_ratio = max_diag / min_diag;

        // Determine active vertices touched by free edges and partition into
        // connected components under free edges to identify pure-Neumann components.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
        let mut touched = vec![false; n_verts];
        for &e in free_edges {
            let [a, b] = edges[e];
            let (au, bu) = (a as usize, b as usize);
            touched[au] = true;
            touched[bu] = true;
            adj[au].push(bu);
            adj[bu].push(au);
        }

        let mut visited = vec![false; n_verts];
        let mut gauge_pinned = vec![false; n_verts];
        let mut gauge_count = 0usize;
        for start in 0..n_verts {
            if !touched[start] || visited[start] {
                continue;
            }
            if cancelled() {
                return Err(HxError::Cancelled);
            }
            let mut stack = vec![start];
            visited[start] = true;
            let mut has_fixed = fixed_vertices[start];
            let mut lowest_free = if fixed_vertices[start] {
                usize::MAX
            } else {
                start
            };
            while let Some(u) = stack.pop() {
                for &v in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        if fixed_vertices[v] {
                            has_fixed = true;
                        } else {
                            lowest_free = lowest_free.min(v);
                        }
                        stack.push(v);
                    }
                }
            }
            if !has_fixed && lowest_free != usize::MAX {
                gauge_pinned[lowest_free] = true;
                gauge_count += 1;
            }
        }

        // Build discrete gradient G (free_edges x active_grad_vertices).
        let mut grad_col_of = vec![usize::MAX; n_verts];
        let mut n_grad_cols = 0usize;
        for v in 0..n_verts {
            if touched[v] && !fixed_vertices[v] && !gauge_pinned[v] {
                grad_col_of[v] = n_grad_cols;
                n_grad_cols += 1;
            }
        }
        let gradient = if config.use_scalar_gradient && n_grad_cols > 0 {
            let mut coo = Coo::with_capacity(n_free, n_grad_cols, 2 * n_free);
            for (row, &e) in free_edges.iter().enumerate() {
                let [a, b] = edges[e];
                let (au, bu) = (a as usize, b as usize);
                if grad_col_of[au] != usize::MAX {
                    coo.push(row, grad_col_of[au], -1.0);
                }
                if grad_col_of[bu] != usize::MAX {
                    coo.push(row, grad_col_of[bu], 1.0);
                }
            }
            let g_csr = coo.assemble();
            AuxiliarySubspace::build(edge_matrix, g_csr, &config, &budgets, cancelled)?
        } else {
            None
        };

        // Build Whitney/Nédélec vector nodal interpolators Pi_x, Pi_y, Pi_z.
        let mut vector_nodal = Vec::new();
        if config.use_vector_nodal {
            for axis in 0..3 {
                if cancelled() {
                    return Err(HxError::Cancelled);
                }
                // Include active non-Dirichlet vertices with nonzero coupling along this axis,
                // and remove one gauge vertex from each pure-Neumann bipartite connected component
                // of the axis-edge graph G_c. On such a component, u(v) = (-1)^{color(v)} lies in
                // ker(Pi_c) since (Pi_c u)_e = 0.5*(u_a + u_b)*(x_b[c] - x_a[c]) = 0; dropping
                // one vertex preserves range(Pi_c) identically while making Pi_c^T A Pi_c strictly SPD.
                let mut axis_active = vec![false; n_verts];
                let mut axis_adj: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
                let mut touches_fixed = vec![false; n_verts];
                for &e in free_edges {
                    let [a, b] = edges[e];
                    let (au, bu) = (a as usize, b as usize);
                    let delta = 0.5 * (positions[bu][axis] - positions[au][axis]);
                    if delta != 0.0 {
                        match (fixed_vertices[au], fixed_vertices[bu]) {
                            (false, false) => {
                                axis_active[au] = true;
                                axis_active[bu] = true;
                                axis_adj[au].push(bu);
                                axis_adj[bu].push(au);
                            }
                            (false, true) => {
                                axis_active[au] = true;
                                touches_fixed[au] = true;
                            }
                            (true, false) => {
                                axis_active[bu] = true;
                                touches_fixed[bu] = true;
                            }
                            (true, true) => {}
                        }
                    }
                }
                let mut color = vec![u8::MAX; n_verts];
                for start in 0..n_verts {
                    if !axis_active[start] || color[start] != u8::MAX {
                        continue;
                    }
                    let mut queue = std::collections::VecDeque::new();
                    color[start] = 0;
                    queue.push_back(start);
                    let mut comp_touches_fixed = touches_fixed[start];
                    let mut is_bipartite = true;
                    let mut lowest = start;
                    while let Some(u) = queue.pop_front() {
                        let cu = color[u];
                        for &v in &axis_adj[u] {
                            if color[v] == u8::MAX {
                                color[v] = 1 - cu;
                                comp_touches_fixed |= touches_fixed[v];
                                lowest = lowest.min(v);
                                queue.push_back(v);
                            } else if color[v] == cu {
                                is_bipartite = false;
                            }
                        }
                    }
                    if !comp_touches_fixed && is_bipartite {
                        axis_active[lowest] = false;
                    }
                }
                let mut col_of = vec![usize::MAX; n_verts];
                let mut n_cols = 0usize;
                for v in 0..n_verts {
                    if axis_active[v] {
                        col_of[v] = n_cols;
                        n_cols += 1;
                    }
                }
                if n_cols == 0 {
                    continue;
                }
                let mut coo = Coo::with_capacity(n_free, n_cols, 2 * n_free);
                for (row, &e) in free_edges.iter().enumerate() {
                    let [a, b] = edges[e];
                    let (au, bu) = (a as usize, b as usize);
                    let delta = 0.5 * (positions[bu][axis] - positions[au][axis]);
                    if delta != 0.0 {
                        if col_of[au] != usize::MAX {
                            coo.push(row, col_of[au], delta);
                        }
                        if col_of[bu] != usize::MAX {
                            coo.push(row, col_of[bu], delta);
                        }
                    }
                }
                let pi_csr = coo.assemble();
                if let Some(sub) =
                    AuxiliarySubspace::build(edge_matrix, pi_csr, &config, &budgets, cancelled)?
                {
                    vector_nodal.push(sub);
                }
            }
        }

        // Build cohomology / harmonic coarse space when requested and supplied.
        let cohomology = if config.use_cohomology_coarse {
            CohomologySpace::build(edge_matrix, harmonics, cancelled)?
        } else {
            None
        };

        let smoother = build_edge_smoother(edge_matrix, config.smoother)?;

        let fixed_edges_count = edges.len().saturating_sub(n_free);
        let fixed_verts_count = fixed_vertices.iter().filter(|&&f| f).count();
        let boundary = if fixed_edges_count == 0 && fixed_verts_count == 0 {
            HxBoundaryClass::Natural {
                gauge_vertices_pinned: gauge_count,
            }
        } else {
            HxBoundaryClass::EssentialDirichlet {
                fixed_edges: fixed_edges_count,
                fixed_vertices: fixed_verts_count,
            }
        };

        let attached_harmonics = cohomology.as_ref().map_or(0, |h| h.basis.len());
        let effective_betti = betti_1.unwrap_or(harmonics.len());
        let topology = if effective_betti == 0 && attached_harmonics == 0 {
            HxTopologyClass::SimplyConnected
        } else {
            HxTopologyClass::MultiplyConnected {
                betti_1: effective_betti,
                cohomology_dim: attached_harmonics,
                cohomology_incomplete: attached_harmonics < effective_betti,
            }
        };

        let assumptions = HxAssumptions {
            boundary,
            topology,
            edge_dofs: n_free,
            gradient_dofs: gradient.as_ref().map_or(0, |g| g.aux_dofs),
            vector_nodal_dofs: vector_nodal.iter().map(|v| v.aux_dofs).collect(),
            cohomology_dofs: attached_harmonics,
            measured_diagonal_ratio,
            high_order_transfer: false,
            declared_curl_contrast: config.declared_curl_contrast,
            declared_mass_contrast: config.declared_mass_contrast,
        };

        Ok(Self {
            edge_matrix: edge_matrix.clone(),
            cycle: config.cycle,
            symmetry_rel_tol: config.symmetry_rel_tol,
            smoother,
            gradient,
            vector_nodal,
            cohomology,
            assumptions,
            stats: RefCell::new(HxComponentStats::default()),
        })
    }

    /// Builds a high-order or custom-transfer HX preconditioner from explicit
    /// prolongator matrices: optional discrete gradient `gradient_transfer` (`G`),
    /// vector nodal transfers `vector_transfers` (`[Pi_0, ...]`), and optional
    /// cohomology basis `harmonics`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_transfers(
        edge_matrix: &Csr,
        gradient_transfer: Option<&Csr>,
        vector_transfers: &[&Csr],
        harmonics: &[Vec<f64>],
        betti_1: Option<usize>,
        config: HxConfig,
        budgets: HxBudgets,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, HxError> {
        if cancelled() {
            return Err(HxError::Cancelled);
        }
        config.validate()?;
        budgets.validate()?;
        let n = edge_matrix.nrows();
        if n > budgets.max_edges {
            return Err(HxError::BudgetExceeded {
                field: "max_edges",
                required: n,
                limit: budgets.max_edges,
            });
        }
        if harmonics.len() > budgets.max_harmonics {
            return Err(HxError::BudgetExceeded {
                field: "max_harmonics",
                required: harmonics.len(),
                limit: budgets.max_harmonics,
            });
        }
        if betti_1.is_some_and(|b| harmonics.len() > b) {
            return Err(HxError::InvalidHarmonicBasis(
                "more harmonic vectors supplied than declared betti_1",
            ));
        }
        let (min_diag, max_diag) = validate_spd_candidate_csr(
            edge_matrix,
            config.symmetry_rel_tol,
            budgets.max_nnz,
            cancelled,
        )?;
        let measured_diagonal_ratio = max_diag / min_diag;

        let validate_transfer = |p: &Csr| -> Result<(), HxError> {
            if p.nrows() != n {
                return Err(HxError::InvalidTransferOperator(
                    "transfer prolongator row count disagrees with edge matrix dimension",
                ));
            }
            if p.ncols() > budgets.max_vertices {
                return Err(HxError::BudgetExceeded {
                    field: "max_vertices",
                    required: p.ncols(),
                    limit: budgets.max_vertices,
                });
            }
            for r in 0..p.nrows() {
                let (cols, vals) = p.row(r);
                let mut prev = None;
                for (&c, &v) in cols.iter().zip(vals) {
                    if c >= p.ncols() {
                        return Err(HxError::InvalidTransferOperator(
                            "transfer prolongator column index out of bounds",
                        ));
                    }
                    if prev.is_some_and(|pc| c <= pc) {
                        return Err(HxError::InvalidTransferOperator(
                            "transfer prolongator row has unsorted or duplicate columns",
                        ));
                    }
                    prev = Some(c);
                    if !v.is_finite() {
                        return Err(HxError::InvalidTransferOperator(
                            "transfer prolongator contains nonfinite entries",
                        ));
                    }
                }
            }
            Ok(())
        };

        let gradient = if let (true, Some(g)) = (config.use_scalar_gradient, gradient_transfer) {
            validate_transfer(g)?;
            AuxiliarySubspace::build(edge_matrix, g.clone(), &config, &budgets, cancelled)?
        } else {
            None
        };

        let mut vector_nodal = Vec::new();
        if config.use_vector_nodal {
            for &pi in vector_transfers {
                validate_transfer(pi)?;
                if let Some(sub) =
                    AuxiliarySubspace::build(edge_matrix, pi.clone(), &config, &budgets, cancelled)?
                {
                    vector_nodal.push(sub);
                }
            }
        }

        let cohomology = if config.use_cohomology_coarse {
            CohomologySpace::build(edge_matrix, harmonics, cancelled)?
        } else {
            None
        };
        let smoother = build_edge_smoother(edge_matrix, config.smoother)?;
        let attached_harmonics = cohomology.as_ref().map_or(0, |h| h.basis.len());
        let effective_betti = betti_1.unwrap_or(harmonics.len());
        let topology = if effective_betti == 0 && attached_harmonics == 0 {
            HxTopologyClass::SimplyConnected
        } else {
            HxTopologyClass::MultiplyConnected {
                betti_1: effective_betti,
                cohomology_dim: attached_harmonics,
                cohomology_incomplete: attached_harmonics < effective_betti,
            }
        };

        let assumptions = HxAssumptions {
            boundary: HxBoundaryClass::TransferSupplied,
            topology,
            edge_dofs: n,
            gradient_dofs: gradient.as_ref().map_or(0, |g| g.aux_dofs),
            vector_nodal_dofs: vector_nodal.iter().map(|v| v.aux_dofs).collect(),
            cohomology_dofs: attached_harmonics,
            measured_diagonal_ratio,
            high_order_transfer: true,
            declared_curl_contrast: config.declared_curl_contrast,
            declared_mass_contrast: config.declared_mass_contrast,
        };

        Ok(Self {
            edge_matrix: edge_matrix.clone(),
            cycle: config.cycle,
            symmetry_rel_tol: config.symmetry_rel_tol,
            smoother,
            gradient,
            vector_nodal,
            cohomology,
            assumptions,
            stats: RefCell::new(HxComponentStats::default()),
        })
    }

    /// Explicit assumptions and measured diagnostics recorded on this preconditioner.
    #[must_use]
    pub const fn assumptions(&self) -> &HxAssumptions {
        &self.assumptions
    }

    /// Edge-space dimension `n_free`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.edge_matrix.nrows()
    }

    /// Operator complexity of the scalar-gradient auxiliary AMG hierarchy (1.0 when direct/absent).
    #[must_use]
    pub fn gradient_operator_complexity(&self) -> f64 {
        self.gradient
            .as_ref()
            .map_or(1.0, |g| g.solver.operator_complexity())
    }

    /// Operator complexities of each vector-nodal auxiliary AMG hierarchy.
    #[must_use]
    pub fn vector_nodal_operator_complexities(&self) -> Vec<f64> {
        self.vector_nodal
            .iter()
            .map(|v| v.solver.operator_complexity())
            .collect()
    }

    /// Snapshot of component call counts and optional timing telemetry.
    #[must_use]
    pub fn stats(&self) -> HxComponentStats {
        *self.stats.borrow()
    }

    /// Resets per-solve component counters and timings to zero.
    pub fn reset_stats(&self) {
        *self.stats.borrow_mut() = HxComponentStats::default();
    }

    fn apply_symmetric_smoother(&self, r: &[f64], out: &mut [f64]) {
        match &self.smoother {
            EdgeSmoother::Sgs { omega, diag } => {
                let n = r.len();
                let mut y = vec![0.0_f64; n];
                sgs_forward_solve(&self.edge_matrix, diag, *omega, r, &mut y);
                let scale = (2.0 - *omega) / *omega;
                for i in 0..n {
                    y[i] *= scale * diag[i];
                }
                sgs_backward_solve(&self.edge_matrix, diag, *omega, &y, out);
            }
            EdgeSmoother::Chebyshev(cheb) => {
                cheb.apply(r, out);
            }
        }
    }

    fn apply_additive(&self, r: &[f64], z: &mut [f64]) {
        let mut st = self.stats.borrow_mut();
        st.applications += 1;

        let t0 = Instant::now();
        self.apply_symmetric_smoother(r, z);
        st.smoother_calls += 1;
        st.smoother_ns = st
            .smoother_ns
            .saturating_add(t0.elapsed().as_nanos() as u64);

        if let Some(grad) = &self.gradient {
            let tg = Instant::now();
            grad.add_correction(r, z);
            st.gradient_calls += 1;
            st.gradient_ns = st
                .gradient_ns
                .saturating_add(tg.elapsed().as_nanos() as u64);
        }

        if !self.vector_nodal.is_empty() {
            let tv = Instant::now();
            for sub in &self.vector_nodal {
                sub.add_correction(r, z);
                st.vector_nodal_calls += 1;
            }
            st.vector_nodal_ns = st
                .vector_nodal_ns
                .saturating_add(tv.elapsed().as_nanos() as u64);
        }

        if let Some(coh) = &self.cohomology {
            let th = Instant::now();
            coh.add_correction(r, z);
            st.cohomology_calls += 1;
            st.cohomology_ns = st
                .cohomology_ns
                .saturating_add(th.elapsed().as_nanos() as u64);
        }
    }

    fn update_residual(&self, r: &[f64], z: &[f64], az: &mut [f64], res: &mut [f64], st: &mut HxComponentStats) {
        let tr = Instant::now();
        self.edge_matrix.spmv(z, az);
        for ((dst, &ri), &azi) in res.iter_mut().zip(r).zip(az.iter()) {
            *dst = ri - azi;
        }
        st.residual_ns = st
            .residual_ns
            .saturating_add(tr.elapsed().as_nanos() as u64);
    }

    fn apply_symmetric_multiplicative(&self, r: &[f64], z: &mut [f64]) {
        let n = r.len();
        let mut st = self.stats.borrow_mut();
        st.applications += 1;
        z.fill(0.0);
        let mut az = vec![0.0_f64; n];
        let mut res = r.to_vec();
        let mut delta = vec![0.0_f64; n];

        // 1. Forward edge pre-smooth.
        let t_pre = Instant::now();
        match &self.smoother {
            EdgeSmoother::Sgs { omega, diag } => {
                sgs_forward_solve(&self.edge_matrix, diag, *omega, &res, z);
            }
            EdgeSmoother::Chebyshev(cheb) => {
                cheb.apply(&res, z);
            }
        }
        st.smoother_calls += 1;
        st.smoother_ns = st
            .smoother_ns
            .saturating_add(t_pre.elapsed().as_nanos() as u64);

        // 2. Forward scalar-gradient correction.
        if let Some(grad) = &self.gradient {
            self.update_residual(r, z, &mut az, &mut res, &mut st);
            let tg = Instant::now();
            grad.add_correction(&res, z);
            st.gradient_calls += 1;
            st.gradient_ns = st
                .gradient_ns
                .saturating_add(tg.elapsed().as_nanos() as u64);
        }

        // 3. Forward vector-nodal corrections (0..k).
        for sub in &self.vector_nodal {
            self.update_residual(r, z, &mut az, &mut res, &mut st);
            let tv = Instant::now();
            sub.add_correction(&res, z);
            st.vector_nodal_calls += 1;
            st.vector_nodal_ns = st
                .vector_nodal_ns
                .saturating_add(tv.elapsed().as_nanos() as u64);
        }

        // 4. Center exact cohomology coarse solve (A-orthogonal projection: idempotent!).
        if let Some(coh) = &self.cohomology {
            self.update_residual(r, z, &mut az, &mut res, &mut st);
            let th = Instant::now();
            coh.add_correction(&res, z);
            st.cohomology_calls += 1;
            st.cohomology_ns = st
                .cohomology_ns
                .saturating_add(th.elapsed().as_nanos() as u64);
        }

        // 5. Reverse vector-nodal corrections (k-1..0) for exact symmetry.
        for sub in self.vector_nodal.iter().rev() {
            self.update_residual(r, z, &mut az, &mut res, &mut st);
            let tv = Instant::now();
            sub.add_correction(&res, z);
            st.vector_nodal_calls += 1;
            st.vector_nodal_ns = st
                .vector_nodal_ns
                .saturating_add(tv.elapsed().as_nanos() as u64);
        }

        // 6. Reverse scalar-gradient correction.
        if let Some(grad) = &self.gradient {
            self.update_residual(r, z, &mut az, &mut res, &mut st);
            let tg = Instant::now();
            grad.add_correction(&res, z);
            st.gradient_calls += 1;
            st.gradient_ns = st
                .gradient_ns
                .saturating_add(tg.elapsed().as_nanos() as u64);
        }

        // 7. Adjoint backward edge post-smooth.
        self.update_residual(r, z, &mut az, &mut res, &mut st);
        let t_post = Instant::now();
        match &self.smoother {
            EdgeSmoother::Sgs { omega, diag } => {
                sgs_backward_solve(&self.edge_matrix, diag, *omega, &res, &mut delta);
            }
            EdgeSmoother::Chebyshev(cheb) => {
                cheb.apply(&res, &mut delta);
            }
        }
        for (zi, &di) in z.iter_mut().zip(&delta) {
            *zi += di;
        }
        st.smoother_calls += 1;
        st.smoother_ns = st
            .smoother_ns
            .saturating_add(t_post.elapsed().as_nanos() as u64);
    }
}

fn build_edge_smoother(edge_matrix: &Csr, kind: HxSmootherKind) -> Result<EdgeSmoother, HxError> {
    match kind {
        HxSmootherKind::SymmetricGaussSeidel { omega } => {
            let diag = (0..edge_matrix.nrows())
                .map(|r| edge_matrix.get(r, r))
                .collect();
            Ok(EdgeSmoother::Sgs { omega, diag })
        }
        HxSmootherKind::Chebyshev { degree } => {
            Ok(EdgeSmoother::Chebyshev(Chebyshev::new(edge_matrix, degree, 30.0)))
        }
    }
}

impl Precond for HiptmairXuPreconditioner {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        assert_eq!(
            r.len(),
            self.edge_matrix.nrows(),
            "HX preconditioner input length mismatch"
        );
        assert_eq!(
            z.len(),
            self.edge_matrix.nrows(),
            "HX preconditioner output length mismatch"
        );
        match self.cycle {
            HxCycle::Additive => self.apply_additive(r, z),
            HxCycle::SymmetricMultiplicative => self.apply_symmetric_multiplicative(r, z),
        }
    }
}

/// Local structural verifier for SPD gauged `H(curl)` linear systems under fixed SPD HX preconditioning.
struct HxSpdVerifier<'a> {
    edge_matrix: &'a Csr,
    symmetry_rel_tol: f64,
}

impl LinearSystemVerifier for HxSpdVerifier<'_> {
    fn verifier_id(&self) -> &str {
        "fs-solver::hx::spd-fixed-precond-verifier.v1"
    }

    fn verify(
        &self,
        operator: &dyn LinearOp,
        rhs: &[f64],
    ) -> Result<LinearSystemFinding, LinearVerificationError> {
        let n = self.edge_matrix.nrows();
        if operator.n() != n || rhs.len() != n {
            return Err(LinearVerificationError::Dimension {
                operator: operator.n(),
                rhs: rhs.len(),
            });
        }
        // Verify RHS finiteness, operator symmetry, strictly positive diagonal,
        // and necessary 2x2 principal minor SPD positivity (a_rc^2 < a_rr * a_cc).
        for (idx, &val) in rhs.iter().enumerate() {
            if !val.is_finite() {
                return Err(LinearVerificationError::NonFiniteSource {
                    index: idx,
                    bits: val.to_bits(),
                });
            }
        }
        let mut is_symmetric = true;
        let mut definite = true;
        for r in 0..n {
            let (cols, vals) = self.edge_matrix.row(r);
            let d = self.edge_matrix.get(r, r);
            if !d.is_finite() || d <= 0.0 {
                definite = false;
            }
            for (&c, &v) in cols.iter().zip(vals) {
                if !v.is_finite() {
                    return Err(LinearVerificationError::NonFiniteSource {
                        index: r,
                        bits: v.to_bits(),
                    });
                }
                if c >= n {
                    definite = false;
                    is_symmetric = false;
                    continue;
                }
                if c != r {
                    let tv = self.edge_matrix.get(c, r);
                    let scale = v.abs().max(tv.abs());
                    if scale > 0.0 && (v - tv).abs() > self.symmetry_rel_tol * scale {
                        is_symmetric = false;
                    }
                    let dc = self.edge_matrix.get(c, c);
                    if !dc.is_finite() || dc <= 0.0 || v * v >= d * dc {
                        definite = false;
                    }
                }
            }
        }
        // Deterministic quadratic probes x^T A x > 0 across independent sign patterns.
        let mut ap = vec![0.0_f64; n];
        for pattern in 0..3 {
            if !definite {
                break;
            }
            let probe: Vec<f64> = (0..n)
                .map(|i| match pattern {
                    0 => 1.0,
                    1 => {
                        if i % 2 == 0 {
                            1.0
                        } else {
                            -0.75
                        }
                    }
                    _ => match i % 3 {
                        0 => 1.0,
                        1 => -0.5,
                        _ => -0.5,
                    },
                })
                .collect();
            operator.apply(&probe, &mut ap);
            let q = dot(&probe, &ap);
            if !q.is_finite() || q <= 0.0 {
                definite = false;
            }
        }
        Ok(LinearSystemFinding {
            symmetry: if is_symmetric {
                SymmetryEvidence::Symmetric
            } else {
                SymmetryEvidence::Nonsymmetric
            },
            definiteness: if definite {
                DefinitenessEvidence::PositiveDefinite
            } else {
                DefinitenessEvidence::Indefinite
            },
            nullspace: if definite {
                NullspaceEvidence::Trivial
            } else {
                NullspaceEvidence::Unresolved
            },
            source: SourceCompatibility::Compatible,
            preconditioner: PreconditionerClass::FixedSpd,
        })
    }
}

/// Complete checked solve outcome pairing `checked_cg`, solver admission receipt,
/// explicit HX assumptions, and per-component metrics.
#[derive(Debug, Clone)]
pub struct HxSolveReport {
    /// Checked CG solution vector and recomputed Euclidean residual receipt.
    pub solution: CheckedCgSolution,
    /// Solver admission receipt proving `LinearSolverKind::Cg` + `FixedSpd` admission.
    pub admission: AdmittedLinearSolver,
    /// Explicit assumptions recorded on the HX preconditioner.
    pub assumptions: HxAssumptions,
    /// Per-component call counts and optional timing telemetry spent during this solve.
    pub stats: HxComponentStats,
}

/// Solves an SPD `H(curl)` system `A x = rhs` using `checked_cg` preconditioned
/// by `precond`, enforcing E0b/solver admission rules and cooperative cancellation.
pub fn solve_hx_spd(
    edge_matrix: &Csr,
    precond: &HiptmairXuPreconditioner,
    rhs: &[f64],
    config: CheckedCgConfig,
    mut cancelled: impl FnMut() -> bool,
) -> Result<HxSolveReport, HxError> {
    if cancelled() {
        return Err(HxError::Cancelled);
    }
    let n = precond.dim();
    if edge_matrix.nrows() != n || edge_matrix.ncols() != n {
        return Err(HxError::DimensionMismatch {
            expected: n,
            actual: edge_matrix.nrows(),
            context: "edge_matrix must match preconditioner dimension",
        });
    }
    if rhs.len() != n {
        return Err(HxError::DimensionMismatch {
            expected: n,
            actual: rhs.len(),
            context: "rhs length must match preconditioner dimension",
        });
    }
    let op = CsrOp::symmetric(edge_matrix.clone());
    let verifier = HxSpdVerifier {
        edge_matrix,
        symmetry_rel_tol: precond.symmetry_rel_tol,
    };
    let verified = verify_linear_system(&op, rhs, &verifier)?;
    let admission = admit_linear_solver(LinearSolverKind::Cg, verified)?;

    precond.reset_stats();
    let solution = checked_cg(&op, precond, rhs, config, |_iters| {
        if cancelled() { Err(HxError::Cancelled) } else { Ok(()) }
    })
    .map_err(|err| match err {
        CheckedCgError::Interrupted(hx) => hx,
        other => HxError::SolveFailed(format!("{other:?}")),
    })?;

    Ok(HxSolveReport {
        solution,
        admission,
        assumptions: precond.assumptions().clone(),
        stats: precond.stats(),
    })
}
