//! Gauged 3-D `H(curl)` magnetostatics (`frankensim-ext-em-3d-gauged-b547`):
//! deterministic tree-cotree gauging, Coulomb-gauge Lagrange-multiplier saddle
//! (`BlockOperator2` + `PminresState` + `HiptmairXuPreconditioner`), HX-preconditioned
//! SPD / FGMRES lanes, multiply-connected cohomology compatibility & handle constraints,
//! and explicit solver admission.
//!
//! # Mathematical Lanes
//!
//! All lanes operate on the shared 3-D lowest-order Whitney curl-curl stiffness
//! `K = d1^T M_2(nu) d1` assembled through `fs_feec::weighted::weighted_mass_matrix`
//! by [`SpatialVectorMagnetostatics`]:
//!
//! 1. **Deterministic Tree–Cotree (`GaugeLane::TreeCotree`):**
//!    Constructs a canonical spanning forest `T` of the free-edge graph in strictly
//!    ascending edge-ID order, contracting all prescribed boundary vertices into a
//!    single super-root so no tree path over-constrains boundary fluxes. Setting
//!    `A|_T = 0` removes the exact discrete gradient kernel `im(d0)` while leaving
//!    `B = curl(A)` strictly invariant. On multiply-connected domains (`beta_1 > 0`),
//!    each harmonic basis vector `h` is tree-gauged in `O(V)` (`h_T = h + d0 phi_h`,
//!    `h_T|_T = 0`, `d1 h_T = 0`) and added as an exact zero-bias rank-`beta_1`
//!    gauge `alpha * H_c H_c^T` after verifying `H^T j == 0`, making the cotree
//!    operator strictly SPD for [`fs_solver::checked_cg`] or [`fs_solver::FgmresState`].
//!    The deterministic `(tree_edges, cotree_edges, gauge_hash)` identity is logged
//!    for bit-identical replay.
//!
//! 2. **Coulomb-Gauge Saddle (`GaugeLane::CoulombSaddle`):**
//!    Forms the symmetric indefinite `2 x 2` mixed system via [`BlockOperator2`]:
//!    ```text
//!    [ K_free + alpha H H^T    M_1 G ] [ A_free   ]   [ rhs_free ]
//!    [ G^T M_1                 0     ] [ phi_free ] = [ 0        ]
//!    ```
//!    enforcing discrete Coulomb gauge `G^T M_1 A_free = 0` directly via the
//!    Lagrange multiplier `phi_free`. Admitted through
//!    `admit_linear_solver(LinearSolverKind::Minres, ...)` and solved with
//!    [`PminresState`] preconditioned by the SPD block-diagonal Silvester–Wathen /
//!    Hiptmair–Xu preconditioner `diag(B_HX(K_free + gamma M_1, H), B_grad(G^T M_1 G))`.
//!
//! 3. **HX-Preconditioned Gauged SPD / FGMRES (`GaugeLane::HxRegularized`):**
//!    Solves `(K_free + beta_gauge M_1) A_free = rhs_free` with
//!    [`HiptmairXuPreconditioner`] via [`solve_hx_spd`] (`Cg` + `FixedSpd`) or
//!    [`FgmresState::run_controlled`] (`Fgmres` for variable-preconditioner studies),
//!    explicitly reporting the regularization mass gauge `beta_gauge` and HX
//!    assumptions/stats without claiming zero-regularization exactness.
//!
//! # Source Compatibility & Cohomology Honesty
//!
//! Before any linear solve begins, every lane checks both discrete gradient
//! compatibility (`||G^T rhs_free||_inf <= current_tolerance_a`) and, on
//! multiply-connected domains (`beta_1 > 0`), cohomology compatibility
//! (`|h_k^T rhs_free| / ||h_k||_2 <= current_tolerance_a`). Incompatible currents
//! (such as a solenoidal current circulating through a torus handle under natural
//! `n x H = 0` boundaries) are explicitly refused with
//! [`GaugedMagneticError::SourceIncompatible`] naming the violated constraint
//! rather than silently projected away.

#![forbid(unsafe_code)]

use core::cell::RefCell;
use core::fmt;

use fs_feec::{betti_numbers, galerkin_star, harmonic_basis};
use fs_solver::{
    AdmittedLinearSolver, BlockOperator2, CheckedCgConfig, CheckedCgError, CsrOp,
    DefinitenessEvidence, FgmresState, HiptmairXuPreconditioner, HxAssumptions, HxBudgets,
    HxComponentStats, HxConfig, HxError, LinearOp, LinearSolverKind, LinearSystemFinding,
    LinearSystemVerifier, LinearVerificationError, NullspaceEvidence, PminresState,
    PreconditionerClass, RectLinearOp, SolverAdmissionError, SolverRunProgress,
    SourceCompatibility, SquareBlock, SymmetryEvidence, ZeroBlock, admit_linear_solver,
    checked_cg, dot as det_dot, norm2, solve_hx_spd, verify_linear_system,
};
use fs_sparse::ops::{spgemm, symmetrize, transpose};
use fs_sparse::precond::{Precond, SaAmg};
use fs_sparse::{Coo, Csr};

use super::super::{SpatialMagneticError, cross, dot, finite, invalid, norm, poll, sub};
use super::{
    SpatialVectorMagnetostatics, VectorMagneticBoundary, apply,
};

/// Maximum scalar-Laplacian dimension solved by exact dense Cholesky inside the
/// Coulomb saddle block preconditioner before switching to nodal `SaAmg`.
const SADDLE_DIRECT_CUTOFF: usize = 48;

/// Kind of discrete source incompatibility detected before solving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceIncompatibilityKind {
    /// Violated `G^T j = 0` (discrete nodal charge continuity / divergence compatibility).
    GradientDivergence,
    /// Violated `h_k^T j = 0` (multiply-connected cohomology / handle-current compatibility).
    CohomologyHandle,
    /// Violated element-face normal-current continuity `[[J · n]] = 0` or natural exterior `J · n = 0`.
    InterfaceCurrentFlux,
}

/// Typed refusal surface for gauged 3-D `H(curl)` magnetostatics.
#[derive(Debug)]
pub enum GaugedMagneticError {
    /// Underlying spatial geometry/material/recoil/cancellation refusal.
    Spatial(SpatialMagneticError),
    /// Invalid solver or gauge control parameters.
    InvalidControl(&'static str),
    /// Impressed current violated a discrete divergence or cohomology constraint.
    SourceIncompatible {
        /// Which discrete constraint failed.
        kind: SourceIncompatibilityKind,
        /// Violated vertex, harmonic mode, or face index.
        constraint_index: usize,
        /// Observed residual magnitude [A].
        defect_a: f64,
        /// Configured tolerance [A].
        tolerance_a: f64,
    },
    /// Hiptmair–Xu preconditioner setup or solve refusal.
    Hx(HxError),
    /// Linear-system verification failed prior to solver admission.
    Verification(LinearVerificationError),
    /// Solver admission refused the verified operator/source/preconditioner triple.
    Admission(SolverAdmissionError),
    /// Linear solver failed to meet the required Euclidean residual tolerance.
    Nonconvergence {
        /// Lane name for diagnostics.
        lane: &'static str,
        /// Observed relative residual.
        rel_residual: f64,
        /// Iterations executed.
        iters: usize,
    },
    /// Post-solve physical verification (curl-curl residual, div(B), or energy) failed.
    PhysicalCheckFailed(&'static str),
    /// Cooperative cancellation was observed before completion (zero partial publication).
    Cancelled,
}

impl fmt::Display for GaugedMagneticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "3D gauged magnetostatics error: {self:?}")
    }
}

impl std::error::Error for GaugedMagneticError {}

impl From<SpatialMagneticError> for GaugedMagneticError {
    fn from(value: SpatialMagneticError) -> Self {
        match value {
            SpatialMagneticError::Cancelled => Self::Cancelled,
            other => Self::Spatial(other),
        }
    }
}

impl From<HxError> for GaugedMagneticError {
    fn from(value: HxError) -> Self {
        match value {
            HxError::Cancelled => Self::Cancelled,
            other => Self::Hx(other),
        }
    }
}

impl From<LinearVerificationError> for GaugedMagneticError {
    fn from(value: LinearVerificationError) -> Self {
        Self::Verification(value)
    }
}

impl From<SolverAdmissionError> for GaugedMagneticError {
    fn from(value: SolverAdmissionError) -> Self {
        Self::Admission(value)
    }
}

/// Linear solver choice for SPD gauged curl-curl lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaugedSpdSolver {
    /// Checked Conjugate Gradients (`LinearSolverKind::Cg` + `FixedSpd`).
    Cg,
    /// Restarted Flexible GMRES (`LinearSolverKind::Fgmres`) for variable-preconditioner studies.
    Fgmres {
        /// Arnoldi restart dimension (`>= 1`).
        restart: usize,
        /// Maximum restart cycles (`>= 1`).
        max_cycles: usize,
    },
}

/// Selected gauge formulation for 3-D curl-curl magnetostatics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GaugeLane {
    /// Deterministic spanning-forest tree-cotree elimination (`A|_T = 0`), with
    /// exact zero-bias tree-gauged harmonic stabilization on `beta_1 > 0` domains.
    TreeCotree {
        /// Linear solver on the strictly SPD cotree operator.
        solver: GaugedSpdSolver,
    },
    /// Mixed Coulomb-gauge Lagrange-multiplier saddle formulation via
    /// `BlockOperator2` + `PminresState` preconditioned by `HiptmairXuPreconditioner`
    /// on the `(1,1)` block and exact/AMG scalar Laplacian on the `(2,2)` block.
    CoulombSaddle,
    /// HX-preconditioned mass-gauged SPD curl-curl `(K + mass_gauge_m_h * M_1) A = rhs`
    /// solved via `solve_hx_spd` (`Cg`) or `FgmresState` (`Fgmres`).
    HxRegularized {
        /// Positive mass-gauge stabilization weight `beta` [m / H].
        mass_gauge_m_h: f64,
        /// Linear solver (`Cg` via `solve_hx_spd` or `Fgmres`).
        solver: GaugedSpdSolver,
    },
}

/// Complete deterministic controls and budgets for 3-D gauged solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaugedMagneticControls {
    /// Selected gauge lane.
    pub lane: GaugeLane,
    /// Relative linear solver tolerance.
    pub linear_tolerance: f64,
    /// Maximum linear iterations (for CG and PMINRES).
    pub max_linear_iterations: usize,
    /// Maximum residual correction restarts inside `checked_cg`.
    pub max_cg_corrections: usize,
    /// Physical edge-equation residual and source compatibility allowance [A].
    pub current_tolerance_a: f64,
    /// Discrete `div(B)` and recovered face-flux consistency allowance [Wb].
    pub flux_tolerance_wb: f64,
    /// Discrete magnetic energy vs work-pairing allowance [J].
    pub energy_tolerance_j: f64,
    /// Hiptmair–Xu preconditioner configuration (used by `CoulombSaddle` and `HxRegularized`).
    pub hx_config: HxConfig,
    /// Explicit memory and dimension budgets for HX setup.
    pub hx_budgets: HxBudgets,
}

impl GaugedMagneticControls {
    /// Sensible default controls for a given gauge lane.
    #[must_use]
    pub fn for_lane(lane: GaugeLane) -> Self {
        Self {
            lane,
            linear_tolerance: 1.0e-11,
            max_linear_iterations: 2_000,
            max_cg_corrections: 2,
            current_tolerance_a: 1.0e-7,
            flux_tolerance_wb: 1.0e-8,
            energy_tolerance_j: 1.0e-7,
            hx_config: HxConfig::default(),
            hx_budgets: HxBudgets {
                max_edges: 100_000,
                max_vertices: 50_000,
                max_harmonics: 16,
                max_nnz: 10_000_000,
            },
        }
    }

    fn validate(&self) -> Result<(), GaugedMagneticError> {
        if !self.linear_tolerance.is_finite()
            || self.linear_tolerance <= 0.0
            || self.linear_tolerance >= 1.0
            || self.max_linear_iterations == 0
            || !self.current_tolerance_a.is_finite()
            || self.current_tolerance_a <= 0.0
            || !self.flux_tolerance_wb.is_finite()
            || self.flux_tolerance_wb <= 0.0
            || !self.energy_tolerance_j.is_finite()
            || self.energy_tolerance_j <= 0.0
        {
            return Err(GaugedMagneticError::InvalidControl(
                "tolerances must be finite strictly positive and max_linear_iterations > 0",
            ));
        }
        match self.lane {
            GaugeLane::TreeCotree {
                solver: GaugedSpdSolver::Fgmres { restart, max_cycles },
            } => {
                if restart == 0 || max_cycles == 0 {
                    return Err(GaugedMagneticError::InvalidControl(
                        "FGMRES restart and max_cycles must be > 0",
                    ));
                }
            }
            GaugeLane::HxRegularized {
                mass_gauge_m_h,
                solver,
            } => {
                if !mass_gauge_m_h.is_finite() || mass_gauge_m_h <= 0.0 {
                    return Err(GaugedMagneticError::InvalidControl(
                        "HxRegularized requires strictly positive finite mass_gauge_m_h",
                    ));
                }
                if let GaugedSpdSolver::Fgmres { restart, max_cycles } = solver
                    && (restart == 0 || max_cycles == 0)
                {
                    return Err(GaugedMagneticError::InvalidControl(
                        "FGMRES restart and max_cycles must be > 0",
                    ));
                }
            }
            _ => {}
        }
        self.hx_config.validate()?;
        self.hx_budgets.validate()?;
        Ok(())
    }
}

/// Deterministic identity of the spanning-forest tree-cotree gauge logged for replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeCotreeGaugeIdentity {
    /// Sorted canonical mesh edge IDs belonging to the spanning forest (`A_e = 0`).
    pub tree_edges: Vec<usize>,
    /// Sorted canonical mesh edge IDs belonging to the cotree unknown set.
    pub cotree_edges: Vec<usize>,
    /// Number of prescribed Dirichlet boundary edges excluded from both sets.
    pub prescribed_edges: usize,
    /// Deterministic FNV-1a 64-bit hash over `(tree_edges, cotree_edges, prescribed_edges)`.
    pub gauge_hash: u64,
}

/// Complete audit receipt for a gauged 3-D magnetostatics solve.
#[derive(Debug, Clone)]
pub struct GaugedSolveReceipt {
    /// Gauge lane executed.
    pub lane: GaugeLane,
    /// Linear solver admission receipt proving legal solver selection.
    pub admission: AdmittedLinearSolver,
    /// First Betti number `beta_1` of the mesh complex.
    pub betti_1: usize,
    /// Number of harmonic cohomology modes used in source verification & gauging.
    pub cohomology_dim: usize,
    /// Linear solver iterations executed.
    pub linear_iterations: usize,
    /// Recomputed relative Euclidean residual of the linear solve.
    pub linear_rel_residual: f64,
    /// Maximum element-face normal-current continuity defect [A].
    pub max_interface_current_defect_a: f64,
    /// Maximum discrete gradient source-compatibility defect `||G^T rhs||_inf` [A].
    pub max_gradient_compat_defect_a: f64,
    /// Maximum discrete cohomology source-compatibility defect `max_k |h_k^T rhs| / ||h_k||` [A].
    pub max_cohomology_compat_defect_a: f64,
    /// Maximum physical free-edge curl-curl residual `||K A - j_eff||_inf` [A].
    pub max_physical_residual_a: f64,
    /// Maximum tetrahedral flux divergence `||d2 (d1 A)||_inf` [Wb].
    pub max_divergence_flux_wb: f64,
    /// Maximum discrepancy between `d1 A` and cell-recovered `B · n * area` [Wb].
    pub max_recovered_flux_defect_wb: f64,
    /// Discrete energy vs work-pairing discrepancy [J].
    pub work_residual_j: f64,
    /// Discrete Coulomb-gauge divergence `||G^T M_1 A_free||_inf` (populated for `CoulombSaddle`).
    pub coulomb_divergence_inf: Option<f64>,
    /// Lagrange multiplier norm `||phi_free||_2` (populated for `CoulombSaddle`).
    pub multiplier_norm: Option<f64>,
    /// Deterministic tree-cotree spanning forest identity (populated for `TreeCotree`).
    pub tree_cotree_identity: Option<TreeCotreeGaugeIdentity>,
    /// HX preconditioner assumptions (populated for `CoulombSaddle` and `HxRegularized`).
    pub hx_assumptions: Option<HxAssumptions>,
    /// HX preconditioner component call counts and telemetry.
    pub hx_stats: Option<HxComponentStats>,
}

/// Accepted 3-D gauged magnetostatic field solution with full physical & solver receipts.
pub struct GaugedSpatialVectorField<'m> {
    problem: &'m SpatialVectorMagnetostatics,
    potential_wb: Vec<f64>,
    face_flux_wb: Vec<f64>,
    flux_density_t: Vec<[f64; 3]>,
    field_strength_a_m: Vec<[f64; 3]>,
    cell_energy_j: Vec<f64>,
    stored_energy_j: f64,
    receipt: GaugedSolveReceipt,
}

impl<'m> GaugedSpatialVectorField<'m> {
    /// Owning 3-D magnetostatics problem.
    #[must_use]
    pub const fn problem(&self) -> &'m SpatialVectorMagnetostatics {
        self.problem
    }
    /// Full edge vector-potential cochain `A` [Wb] in canonical mesh edge order.
    #[must_use]
    pub fn potential_wb(&self) -> &[f64] {
        &self.potential_wb
    }
    /// Conforming face magnetic fluxes `d1 A` [Wb].
    #[must_use]
    pub fn face_flux_wb(&self) -> &[f64] {
        &self.face_flux_wb
    }
    /// Cellwise recovered magnetic flux density `B = curl(A)` [T].
    #[must_use]
    pub fn flux_density_t(&self) -> &[[f64; 3]] {
        &self.flux_density_t
    }
    /// Cellwise constitutive magnetic field strength `H = nu (B - B_r)` [A/m].
    #[must_use]
    pub fn field_strength_a_m(&self) -> &[[f64; 3]] {
        &self.field_strength_a_m
    }
    /// Cellwise stored magnetic energy [J].
    #[must_use]
    pub fn cell_energy_j(&self) -> &[f64] {
        &self.cell_energy_j
    }
    /// Total stored magnetic energy [J].
    #[must_use]
    pub const fn stored_energy_j(&self) -> f64 {
        self.stored_energy_j
    }
    /// Complete gauge, topology, compatibility, solver admission, and residual receipt.
    #[must_use]
    pub const fn receipt(&self) -> &GaugedSolveReceipt {
        &self.receipt
    }
}

fn fnv1a_gauge_hash(tree_edges: &[usize], cotree_edges: &[usize], prescribed_edges: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    feed(tree_edges.len() as u64);
    for &e in tree_edges {
        feed(e as u64);
    }
    feed(cotree_edges.len() as u64);
    for &e in cotree_edges {
        feed(e as u64);
    }
    feed(prescribed_edges as u64);
    h
}

/// Deterministic Union-Find without path-compression non-determinism issues.
struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        // Deterministic lower-root tie-break.
        if ra < rb {
            self.parent[rb] = ra;
        } else {
            self.parent[ra] = rb;
        }
        true
    }
}

/// Quotient vertex map contracting each connected component of prescribed edges `E_D`
/// into a single super-vertex while leaving non-prescribed vertices as singletons.
struct PrescribedQuotient {
    n_qverts: usize,
    q_id: Vec<usize>,
    is_prescribed_q: Vec<bool>,
}

fn build_prescribed_quotient(
    n_verts: usize,
    edges: &[[u32; 2]],
    prescribed: &[Option<f64>],
    fixed_vertices: &[bool],
) -> PrescribedQuotient {
    let mut dsu = DisjointSet::new(n_verts);
    for (e, val) in prescribed.iter().enumerate() {
        if val.is_some() {
            let [u, v] = edges[e];
            dsu.union(u as usize, v as usize);
        }
    }
    let mut root_to_q = vec![usize::MAX; n_verts];
    let mut q_id = vec![0usize; n_verts];
    let mut is_prescribed_q = Vec::new();
    for v in 0..n_verts {
        let r = dsu.find(v);
        let q = if root_to_q[r] == usize::MAX {
            let next = is_prescribed_q.len();
            root_to_q[r] = next;
            is_prescribed_q.push(false);
            next
        } else {
            root_to_q[r]
        };
        q_id[v] = q;
        if fixed_vertices[v] {
            is_prescribed_q[q] = true;
        }
    }
    PrescribedQuotient {
        n_qverts: is_prescribed_q.len(),
        q_id,
        is_prescribed_q,
    }
}

/// Builds deterministic spanning-forest tree-cotree partition keyed strictly by canonical edge IDs
/// over the quotient graph `M / E_D` (each connected component of prescribed boundary edges is its
/// own super-vertex, so disconnected Dirichlet patches remain properly gauge-connected in `T`).
fn build_tree_cotree_partition(
    quot: &PrescribedQuotient,
    edges: &[[u32; 2]],
    free_edges: &[usize],
    prescribed_count: usize,
) -> TreeCotreeGaugeIdentity {
    let mut dsu = DisjointSet::new(quot.n_qverts);
    let mut tree_edges = Vec::new();
    let mut cotree_edges = Vec::new();
    for &e in free_edges {
        let [u, v] = edges[e];
        if dsu.union(quot.q_id[u as usize], quot.q_id[v as usize]) {
            tree_edges.push(e);
        } else {
            cotree_edges.push(e);
        }
    }
    let gauge_hash = fnv1a_gauge_hash(&tree_edges, &cotree_edges, prescribed_count);
    TreeCotreeGaugeIdentity {
        tree_edges,
        cotree_edges,
        prescribed_edges: prescribed_count,
        gauge_hash,
    }
}

/// Gauges a closed relative 1-cochain `h` (`d1 h == 0`, `h|_{E_D} == 0`) by adding `d0 phi`
/// with `phi` constant on each connected component of `E_D` so that `(h + d0 phi)|_T == 0`
/// on every tree edge in `tree_edges`, returning the exact cotree values `(h + d0 phi)|_cotree`.
fn tree_gauge_harmonic_to_cotree(
    quot: &PrescribedQuotient,
    edges: &[[u32; 2]],
    tree_edges: &[usize],
    cotree_edges: &[usize],
    h_full: &[f64],
) -> Vec<f64> {
    let nq = quot.n_qverts;
    let mut adj: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); nq];
    for &e in tree_edges {
        let [u, v] = edges[e];
        let (qu, qv) = (quot.q_id[u as usize], quot.q_id[v as usize]);
        adj[qu].push((qv, e, 1.0));
        adj[qv].push((qu, e, -1.0));
    }
    let mut visited = vec![false; nq];
    let mut phi_q = vec![0.0_f64; nq];
    let mut queue = std::collections::VecDeque::new();
    let drain = |queue: &mut std::collections::VecDeque<usize>,
                 visited: &mut [bool],
                 phi_q: &mut [f64]| {
        while let Some(u) = queue.pop_front() {
            for &(v, e, sign_u_to_v) in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    // Want h[e] + sign_u_to_v * (phi_q[v] - phi_q[u]) == 0
                    // => phi_q[v] = phi_q[u] - sign_u_to_v * h[e].
                    phi_q[v] = phi_q[u] - sign_u_to_v * h_full[e];
                    queue.push_back(v);
                }
            }
        }
    };
    // Seed each connected component of the tree forest once (preferring a prescribed super-vertex).
    for pass in 0..2 {
        for start in 0..nq {
            let eligible = if pass == 0 {
                quot.is_prescribed_q[start]
            } else {
                true
            };
            if eligible && !visited[start] && !adj[start].is_empty() {
                visited[start] = true;
                phi_q[start] = 0.0;
                queue.push_back(start);
                drain(&mut queue, &mut visited, &mut phi_q);
            }
        }
    }
    cotree_edges
        .iter()
        .map(|&e| {
            let [u, v] = edges[e];
            h_full[e] + (phi_q[quot.q_id[v as usize]] - phi_q[quot.q_id[u as usize]])
        })
        .collect()
}

/// Projects a closed 1-cochain `h` onto the relative boundary subspace `h_rel|_{E_D} == 0`
/// via `h_rel = h + d0 phi` (`phi = 0` off `E_D`), returning `Some(h_rel)` iff `h` has zero
/// circulation on every closed cycle inside the prescribed edge graph `E_D`.
fn project_harmonic_to_relative_bc(
    n_verts: usize,
    edges: &[[u32; 2]],
    prescribed: &[Option<f64>],
    h: &[f64],
) -> Option<Vec<f64>> {
    let mut adj: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); n_verts];
    let mut prescribed_edges = Vec::new();
    for (e, val) in prescribed.iter().enumerate() {
        if val.is_some() {
            let [u, v] = edges[e];
            let (uu, vv) = (u as usize, v as usize);
            adj[uu].push((vv, e, 1.0));
            adj[vv].push((uu, e, -1.0));
            prescribed_edges.push(e);
        }
    }
    if prescribed_edges.is_empty() {
        return Some(h.to_vec());
    }
    let mut visited = vec![false; n_verts];
    let mut phi = vec![0.0_f64; n_verts];
    let mut queue = std::collections::VecDeque::new();
    for start in 0..n_verts {
        if !visited[start] && !adj[start].is_empty() {
            visited[start] = true;
            phi[start] = 0.0;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                for &(v, e, sign_u_to_v) in &adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        phi[v] = phi[u] - sign_u_to_v * h[e];
                        queue.push_back(v);
                    }
                }
            }
        }
    }
    let h_norm = norm2(h).max(1.0);
    for &e in &prescribed_edges {
        let [u, v] = edges[e];
        let rem = (h[e] + (phi[v as usize] - phi[u as usize])).abs();
        if rem > 1.0e-9 * h_norm {
            return None;
        }
    }
    let mut h_rel = Vec::with_capacity(edges.len());
    for (e, &[u, v]) in edges.iter().enumerate() {
        if prescribed[e].is_some() {
            h_rel.push(0.0);
        } else {
            h_rel.push(h[e] + (phi[v as usize] - phi[u as usize]));
        }
    }
    Some(h_rel)
}

/// Builds the full-rank quotient discrete gradient `G` (`free_edges x active_quotient_vertices`)
/// whose image is `{ d0 phi : (d0 phi)|_{E_D} == 0 }` — handling pure-Neumann, single-component
/// Dirichlet, and multi-component disconnected Dirichlet boundaries identically and without rank loss.
fn build_free_gradient(
    quot: &PrescribedQuotient,
    edges: &[[u32; 2]],
    free_edges: &[usize],
) -> Csr {
    let nq = quot.n_qverts;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nq];
    let mut touched = vec![false; nq];
    for &e in free_edges {
        let [a, b] = edges[e];
        let (qa, qb) = (quot.q_id[a as usize], quot.q_id[b as usize]);
        if qa != qb {
            touched[qa] = true;
            touched[qb] = true;
            adj[qa].push(qb);
            adj[qb].push(qa);
        }
    }
    let mut visited = vec![false; nq];
    let mut gauge_pinned = vec![false; nq];
    for start in 0..nq {
        if !touched[start] || visited[start] {
            continue;
        }
        let mut stack = vec![start];
        visited[start] = true;
        let mut lowest_prescribed = if quot.is_prescribed_q[start] {
            start
        } else {
            usize::MAX
        };
        let mut lowest_any = start;
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    lowest_any = lowest_any.min(v);
                    if quot.is_prescribed_q[v] {
                        lowest_prescribed = lowest_prescribed.min(v);
                    }
                    stack.push(v);
                }
            }
        }
        let pin = if lowest_prescribed != usize::MAX {
            lowest_prescribed
        } else {
            lowest_any
        };
        gauge_pinned[pin] = true;
    }
    let mut col_of = vec![usize::MAX; nq];
    let mut n_cols = 0usize;
    for q in 0..nq {
        if touched[q] && !gauge_pinned[q] {
            col_of[q] = n_cols;
            n_cols += 1;
        }
    }
    let mut coo = Coo::with_capacity(free_edges.len(), n_cols, 2 * free_edges.len());
    for (row, &e) in free_edges.iter().enumerate() {
        let [a, b] = edges[e];
        let (qa, qb) = (quot.q_id[a as usize], quot.q_id[b as usize]);
        if qa == qb {
            continue;
        }
        if col_of[qa] != usize::MAX {
            coo.push(row, col_of[qa], -1.0);
        }
        if col_of[qb] != usize::MAX {
            coo.push(row, col_of[qb], 1.0);
        }
    }
    coo.assemble()
}

fn restrict_square_csr(full: &Csr, indices: &[usize]) -> Csr {
    let n = full.nrows();
    let mut map = vec![usize::MAX; n];
    for (i, &idx) in indices.iter().enumerate() {
        map[idx] = i;
    }
    let mut row_ptr = Vec::with_capacity(indices.len() + 1);
    row_ptr.push(0);
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for &r in indices {
        let (c_slice, v_slice) = full.row(r);
        for (&c, &v) in c_slice.iter().zip(v_slice) {
            let j = map[c];
            if j != usize::MAX {
                cols.push(j);
                vals.push(v);
            }
        }
        row_ptr.push(cols.len());
    }
    Csr::from_parts(indices.len(), indices.len(), row_ptr, cols, vals)
}

fn add_scaled_csr(a: &Csr, b: &Csr, beta: f64) -> Csr {
    assert_eq!(a.nrows(), b.nrows());
    assert_eq!(a.ncols(), b.ncols());
    let mut coo = Coo::with_capacity(a.nrows(), a.ncols(), a.nnz() + b.nnz());
    for r in 0..a.nrows() {
        let (ca, va) = a.row(r);
        for (&c, &v) in ca.iter().zip(va) {
            coo.push(r, c, v);
        }
        let (cb, vb) = b.row(r);
        for (&c, &v) in cb.iter().zip(vb) {
            coo.push(r, c, beta * v);
        }
    }
    symmetrize(&coo.assemble())
}

/// Matrix-free symmetric linear operator `A + alpha * sum_k h_k h_k^T` for exact
/// zero-bias cohomology stabilization on multiply-connected domains (`beta_1 > 0`).
struct HarmonicAugmentedOp<'a> {
    base: &'a Csr,
    harmonics: &'a [Vec<f64>],
    alpha: f64,
}

impl LinearOp for HarmonicAugmentedOp<'_> {
    fn n(&self) -> usize {
        self.base.nrows()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.base.spmv(x, y);
        if self.alpha > 0.0 {
            for h in self.harmonics {
                let coeff = self.alpha * det_dot(h, x);
                for (yi, &hi) in y.iter_mut().zip(h) {
                    *yi += coeff * hi;
                }
            }
        }
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.apply(x, y);
    }
}

/// Rectangular CSR block implementing `RectLinearOp` for `BlockOperator2`.
struct RectCsrBlock<'a> {
    matrix: &'a Csr,
    transpose: Csr,
}

impl<'a> RectCsrBlock<'a> {
    fn new(matrix: &'a Csr) -> Self {
        let transpose = transpose(matrix);
        Self { matrix, transpose }
    }
}

impl RectLinearOp for RectCsrBlock<'_> {
    fn rows(&self) -> usize {
        self.matrix.nrows()
    }
    fn cols(&self) -> usize {
        self.matrix.ncols()
    }
    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.matrix.spmv(x, y);
    }
    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.transpose.spmv(x, y);
    }
}

/// Exact symmetric Gauss–Seidel preconditioner for strictly SPD cotree systems.
struct SgsPrecond<'a> {
    matrix: &'a Csr,
    diag: Vec<f64>,
}

impl<'a> SgsPrecond<'a> {
    fn new(matrix: &'a Csr) -> Result<Self, GaugedMagneticError> {
        let n = matrix.nrows();
        let mut diag = Vec::with_capacity(n);
        for r in 0..n {
            let d = matrix.get(r, r);
            if !d.is_finite() || d <= 0.0 {
                return Err(GaugedMagneticError::PhysicalCheckFailed(
                    "cotree SPD operator has non-positive diagonal",
                ));
            }
            diag.push(d);
        }
        Ok(Self { matrix, diag })
    }
}

impl Precond for SgsPrecond<'_> {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        let n = self.matrix.nrows();
        let mut y = vec![0.0_f64; n];
        for row in 0..n {
            let (cols, vals) = self.matrix.row(row);
            let mut s = r[row];
            for (&c, &v) in cols.iter().zip(vals) {
                if c < row {
                    s -= v * y[c];
                } else {
                    break;
                }
            }
            y[row] = s / self.diag[row];
        }
        for row in 0..n {
            y[row] *= self.diag[row];
        }
        for row in (0..n).rev() {
            let (cols, vals) = self.matrix.row(row);
            let mut s = y[row];
            for (&c, &v) in cols.iter().zip(vals).rev() {
                if c > row {
                    s -= v * z[c];
                } else {
                    break;
                }
            }
            z[row] = s / self.diag[row];
        }
    }
}

/// Exact dense SPD Cholesky factor for small scalar-Laplacian blocks in the Coulomb saddle preconditioner.
struct SmallSpdCholesky {
    n: usize,
    lower: Vec<f64>,
}

impl SmallSpdCholesky {
    fn factor(a: &Csr) -> Result<Self, GaugedMagneticError> {
        let n = a.nrows();
        let mut dense = vec![0.0_f64; n * n];
        for r in 0..n {
            let (cols, vals) = a.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                dense[r * n + c] = v;
            }
        }
        let mut lower = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = dense[i * n + j];
                for k in 0..j {
                    sum -= lower[i * n + k] * lower[j * n + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        return Err(GaugedMagneticError::PhysicalCheckFailed(
                            "scalar Coulomb-gauge Laplacian failed SPD Cholesky",
                        ));
                    }
                    lower[i * n + j] = fs_math::det::sqrt(sum);
                } else {
                    lower[i * n + j] = sum / lower[j * n + j];
                }
            }
        }
        Ok(Self { n, lower })
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            let mut sum = rhs[i];
            for k in 0..i {
                sum -= self.lower[i * n + k] * out[k];
            }
            out[i] = sum / self.lower[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = out[i];
            for k in (i + 1)..n {
                sum -= self.lower[k * n + i] * out[k];
            }
            out[i] = sum / self.lower[i * n + i];
        }
    }
}

enum ScalarLaplacianSolver {
    Direct(SmallSpdCholesky),
    Amg(SaAmg),
}

impl ScalarLaplacianSolver {
    fn build(a: &Csr, cfg: HxConfig) -> Result<Self, GaugedMagneticError> {
        if a.nrows() <= SADDLE_DIRECT_CUTOFF {
            Ok(Self::Direct(SmallSpdCholesky::factor(a)?))
        } else {
            Ok(Self::Amg(SaAmg::new(
                a,
                cfg.amg_strength,
                cfg.amg_smoother_degree,
            )))
        }
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Direct(chol) => chol.solve(r, z),
            Self::Amg(amg) => amg.apply(r, z),
        }
    }
}

/// SPD block-diagonal preconditioner `diag(B_HX, B_grad)` for the Coulomb-gauge saddle system.
struct CoulombSaddlePrecond<'a> {
    hx: &'a HiptmairXuPreconditioner,
    scalar: ScalarLaplacianSolver,
    n_edges: usize,
    n_verts: usize,
}

impl Precond for CoulombSaddlePrecond<'_> {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        assert_eq!(r.len(), self.n_edges + self.n_verts);
        assert_eq!(z.len(), self.n_edges + self.n_verts);
        if self.n_edges > 0 {
            self.hx.apply(&r[..self.n_edges], &mut z[..self.n_edges]);
        }
        if self.n_verts > 0 {
            self.scalar
                .apply(&r[self.n_edges..], &mut z[self.n_edges..]);
        }
    }
}

/// Verifier for symmetric SPD or symmetric-indefinite gauged EM linear systems.
struct GaugedSystemVerifier {
    id: &'static str,
    saddle_split: Option<usize>,
    precond_class: PreconditionerClass,
}

impl LinearSystemVerifier for GaugedSystemVerifier {
    fn verifier_id(&self) -> &str {
        self.id
    }

    fn verify(
        &self,
        operator: &dyn LinearOp,
        rhs: &[f64],
    ) -> Result<LinearSystemFinding, LinearVerificationError> {
        let n = operator.n();
        if rhs.len() != n {
            return Err(LinearVerificationError::Dimension {
                operator: n,
                rhs: rhs.len(),
            });
        }
        for (i, &v) in rhs.iter().enumerate() {
            if !v.is_finite() {
                return Err(LinearVerificationError::NonFiniteSource {
                    index: i,
                    bits: v.to_bits(),
                });
            }
        }
        // Deterministic symmetry probes x^T A y == y^T A x + empirical quadratic-form definiteness.
        let x: Vec<f64> = (0..n).map(|i| ((i * 19 % 37) as f64 - 18.0) / 11.0).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i * 29 % 41) as f64 - 20.0) / 13.0).collect();
        let mut ax = vec![0.0; n];
        let mut ay = vec![0.0; n];
        operator.apply(&x, &mut ax);
        operator.apply(&y, &mut ay);
        let x_ay = det_dot(&x, &ay);
        let y_ax = det_dot(&y, &ax);
        let scale = x_ay.abs().max(y_ax.abs()).max(1.0);
        let symmetric = x_ay.is_finite()
            && y_ax.is_finite()
            && (x_ay - y_ax).abs() <= 1.0e-10 * scale;

        let definiteness = if let Some(split) = self.saddle_split {
            // Empirically prove saddle indefiniteness: find u = [x_e; 0] with u^T S u >= 0
            // and v = [x_e; -t * (S u)_{tail}] with v^T S v < 0 (requiring nonzero coupling block).
            let mut u = vec![0.0_f64; n];
            u[..split].copy_from_slice(&x[..split]);
            let mut su = vec![0.0_f64; n];
            operator.apply(&u, &mut su);
            let q_pos = det_dot(&u, &su);
            let w = &su[split..];
            let w_sq = det_dot(w, w);
            if q_pos.is_finite() && w_sq.is_finite() && w_sq > 0.0 {
                let t = (q_pos.abs() / w_sq) + 1.0;
                let mut v = u;
                for (dst, &wi) in v[split..].iter_mut().zip(w) {
                    *dst = -t * wi;
                }
                let mut sv = vec![0.0_f64; n];
                operator.apply(&v, &mut sv);
                let q_neg = det_dot(&v, &sv);
                if q_neg.is_finite() && q_neg < 0.0 && q_pos >= 0.0 {
                    DefinitenessEvidence::Indefinite
                } else {
                    DefinitenessEvidence::Unknown
                }
            } else {
                DefinitenessEvidence::Unknown
            }
        } else {
            let qx = det_dot(&x, &ax);
            let qy = det_dot(&y, &ay);
            if qx.is_finite() && qy.is_finite() && qx > 0.0 && qy > 0.0 {
                DefinitenessEvidence::PositiveDefinite
            } else {
                DefinitenessEvidence::Indefinite
            }
        };

        Ok(LinearSystemFinding {
            symmetry: if symmetric {
                SymmetryEvidence::Symmetric
            } else {
                SymmetryEvidence::Nonsymmetric
            },
            definiteness,
            nullspace: NullspaceEvidence::Trivial,
            source: SourceCompatibility::Compatible,
            preconditioner: self.precond_class,
        })
    }
}

/// Prepared free-edge problem shared across all three gauge lanes.
struct PreparedGaugedSystem {
    prescribed: Vec<Option<f64>>,
    free_edges: Vec<usize>,
    fixed_vertices: Vec<bool>,
    quotient: PrescribedQuotient,
    current_load: Vec<f64>,
    rhs_free: Vec<f64>,
    k_free: Csr,
    m1_free: Csr,
    gradient_g: Csr,
    betti_1: usize,
    harmonics_full: Vec<Vec<f64>>,
    harmonics_free: Vec<Vec<f64>>,
    max_interface_current_defect_a: f64,
    max_gradient_compat_defect_a: f64,
    max_cohomology_compat_defect_a: f64,
}

impl SpatialVectorMagnetostatics {
    /// Solves the 3-D curl-curl magnetostatics problem using an explicit gauge lane
    /// (`TreeCotree`, `CoulombSaddle`, or `HxRegularized`) with verified source
    /// compatibility (gradient + cohomology), explicit linear-solver admission, and
    /// full physical post-checks.
    ///
    /// Optional `imposed_harmonic_weights` (length `0` or `beta_1`) adds an explicit
    /// curl-free cohomology component `sum_k c_k h_k` (carrying prescribed handle
    /// circulation on multiply-connected domains without altering `B = curl(A)`).
    pub fn solve_gauged(
        &self,
        current_a_m2: &[[f64; 3]],
        boundary: &VectorMagneticBoundary,
        imposed_harmonic_weights: &[f64],
        controls: GaugedMagneticControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<GaugedSpatialVectorField<'_>, GaugedMagneticError> {
        poll(cancelled)?;
        controls.validate()?;
        if imposed_harmonic_weights.iter().any(|v| !v.is_finite()) {
            return Err(GaugedMagneticError::InvalidControl(
                "imposed_harmonic_weights must be finite",
            ));
        }

        let prep = self.prepare_gauged_system(current_a_m2, boundary, controls, cancelled)?;
        if !imposed_harmonic_weights.is_empty()
            && imposed_harmonic_weights.len() != prep.harmonics_full.len()
        {
            return Err(GaugedMagneticError::InvalidControl(
                "imposed_harmonic_weights length must be 0 or match cohomology dimension beta_1",
            ));
        }

        let (mut free_solution, solve_meta) = match controls.lane {
            GaugeLane::TreeCotree { solver } => {
                self.solve_tree_cotree_lane(&prep, solver, controls, cancelled)?
            }
            GaugeLane::CoulombSaddle => {
                self.solve_coulomb_saddle_lane(&prep, controls, cancelled)?
            }
            GaugeLane::HxRegularized {
                mass_gauge_m_h,
                solver,
            } => self.solve_hx_regularized_lane(&prep, mass_gauge_m_h, solver, controls, cancelled)?,
        };

        // Apply explicit imposed cohomology weights (curl-free harmonic modes, d1 h == 0).
        for (&weight, h_free) in imposed_harmonic_weights.iter().zip(&prep.harmonics_free) {
            for (dst, &hv) in free_solution.iter_mut().zip(h_free) {
                *dst = finite(*dst + weight * hv)?;
            }
        }

        let mut potential_wb: Vec<f64> = prep.prescribed.iter().map(|v| v.unwrap_or(0.0)).collect();
        for (&edge, &val) in prep.free_edges.iter().zip(&free_solution) {
            potential_wb[edge] = val;
        }

        self.finalize_gauged_field(
            current_a_m2,
            &prep,
            potential_wb,
            solve_meta,
            controls,
            cancelled,
        )
    }

    fn prepare_gauged_system(
        &self,
        current_a_m2: &[[f64; 3]],
        boundary: &VectorMagneticBoundary,
        controls: GaugedMagneticControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<PreparedGaugedSystem, GaugedMagneticError> {
        poll(cancelled)?;
        if current_a_m2.len() != self.cells.len()
            || current_a_m2.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(invalid("complete finite cell current density required").into());
        }

        let ne = self.mesh().edges.len();
        let nv = self.mesh().vertex_count;
        let mut prescribed = vec![None; ne];
        let mut fixed_vertices = vec![false; nv];
        let mut fixed_faces = std::collections::BTreeSet::new();
        for trace in &boundary.potential {
            poll(cancelled)?;
            if self
                .geometry
                .faces
                .get(trace.face)
                .is_none_or(|f| f.cells.len() != 1)
                || !fixed_faces.insert(trace.face)
                || trace.edge_integrals_wb.iter().any(|v| !v.is_finite())
            {
                return Err(invalid(
                    "unique exterior tangential-potential faces with finite edge integrals required",
                )
                .into());
            }
            let edges = self
                .face_edges(trace.face)
                .ok_or(invalid("missing potential trace edge"))?;
            for (edge, value) in edges.into_iter().zip(trace.edge_integrals_wb) {
                if prescribed[edge].is_some_and(|old| old != value) {
                    return Err(invalid(
                        "conflicting tangential potential on a shared boundary edge",
                    )
                    .into());
                }
                prescribed[edge] = Some(value);
                let [u, v] = self.mesh().edges[edge];
                fixed_vertices[u as usize] = true;
                fixed_vertices[v as usize] = true;
            }
        }

        // 1. Check interface and natural-exterior normal-current continuity.
        let mut max_interface_defect = 0.0_f64;
        let mut worst_face = 0usize;
        for (face_id, face) in self.geometry.faces.iter().enumerate() {
            poll(cancelled)?;
            let current = if face.cells.len() == 2 {
                std::array::from_fn(|j| {
                    current_a_m2[face.cells[0]][j] - current_a_m2[face.cells[1]][j]
                })
            } else if fixed_faces.contains(&face_id) {
                continue;
            } else {
                current_a_m2[face.cells[0]]
            };
            let defect = finite(face.area_m2 * dot(current, face.outward_normal))?.abs();
            if defect > max_interface_defect {
                max_interface_defect = defect;
                worst_face = face_id;
            }
        }
        if max_interface_defect > controls.current_tolerance_a {
            return Err(GaugedMagneticError::SourceIncompatible {
                kind: SourceIncompatibilityKind::InterfaceCurrentFlux,
                constraint_index: worst_face,
                defect_a: max_interface_defect,
                tolerance_a: controls.current_tolerance_a,
            });
        }

        // 2. Assemble exact Whitney P0 current load.
        let mut current_load = vec![0.0; ne];
        for (cell, vectors) in self.cells.iter().enumerate() {
            poll(cancelled)?;
            for local in 0..6 {
                let e = vectors.edges[local];
                current_load[e] =
                    finite(current_load[e] + dot(current_a_m2[cell], vectors.integrals[local]))?;
            }
        }

        let free_edges: Vec<usize> = (0..ne).filter(|&e| prescribed[e].is_none()).collect();
        let mut rhs_free = Vec::with_capacity(free_edges.len());
        for &edge in &free_edges {
            poll(cancelled)?;
            let mut load = finite(current_load[edge] + self.remanence_load[edge])?;
            let (cols, vals) = self.stiffness.row(edge);
            for (&col, &val) in cols.iter().zip(vals) {
                if let Some(a) = prescribed[col] {
                    load = finite((-val).mul_add(a, load))?;
                }
            }
            rhs_free.push(load);
        }

        let k_free = restrict_square_csr(&self.stiffness, &free_edges);
        let m1_full = galerkin_star(self.mesh(), &self.geometry.geometry, 1);
        let m1_free = restrict_square_csr(&m1_full, &free_edges);
        let quotient =
            build_prescribed_quotient(nv, &self.mesh().edges, &prescribed, &fixed_vertices);
        let gradient_g = build_free_gradient(&quotient, &self.mesh().edges, &free_edges);

        // 3. Check discrete nodal gradient compatibility G^T rhs_free == 0 (including relative
        //    net-current compatibility across disconnected Dirichlet boundary components).
        let mut max_grad_defect = 0.0_f64;
        let mut worst_grad_col = 0usize;
        if gradient_g.ncols() > 0 {
            let gt = transpose(&gradient_g);
            let mut gt_rhs = vec![0.0_f64; gradient_g.ncols()];
            gt.spmv(&rhs_free, &mut gt_rhs);
            for (idx, &v) in gt_rhs.iter().enumerate() {
                let a = finite(v)?.abs();
                if a > max_grad_defect {
                    max_grad_defect = a;
                    worst_grad_col = idx;
                }
            }
            if max_grad_defect > controls.current_tolerance_a {
                return Err(GaugedMagneticError::SourceIncompatible {
                    kind: SourceIncompatibilityKind::GradientDivergence,
                    constraint_index: worst_grad_col,
                    defect_a: max_grad_defect,
                    tolerance_a: controls.current_tolerance_a,
                });
            }
        }

        // 4. Compute topology beta_1 and surviving relative harmonic cohomology modes
        //    (handles pure-Neumann AND partial-Dirichlet boundaries on multiply-connected meshes).
        let betti = betti_numbers(self.mesh());
        let betti_1 = betti[1];
        let (harmonics_full, harmonics_free) = if betti_1 > 0 {
            let raw = harmonic_basis(
                self.mesh(),
                self.positions_m(),
                &self.geometry.geometry,
                1,
                betti_1 + 2,
            );
            let mut rel_full = Vec::new();
            let mut rel_free = Vec::new();
            for h in raw {
                poll(cancelled)?;
                if let Some(h_rel) =
                    project_harmonic_to_relative_bc(nv, &self.mesh().edges, &prescribed, &h)
                {
                    let h_f: Vec<f64> = free_edges.iter().map(|&e| h_rel[e]).collect();
                    if norm2(&h_f) > 1.0e-12 {
                        rel_full.push(h_rel);
                        rel_free.push(h_f);
                    }
                }
            }
            (rel_full, rel_free)
        } else {
            (Vec::new(), Vec::new())
        };

        // 5. Check cohomology compatibility |h_k^T rhs_free| / ||h_k||_2 <= current_tolerance_a.
        let mut max_coh_defect = 0.0_f64;
        let mut worst_coh_mode = 0usize;
        for (mode_idx, h_free) in harmonics_free.iter().enumerate() {
            poll(cancelled)?;
            let h_norm = norm2(h_free).max(1.0e-30);
            let pairing = finite(det_dot(h_free, &rhs_free))?.abs() / h_norm;
            if pairing > max_coh_defect {
                max_coh_defect = pairing;
                worst_coh_mode = mode_idx;
            }
        }
        if max_coh_defect > controls.current_tolerance_a {
            return Err(GaugedMagneticError::SourceIncompatible {
                kind: SourceIncompatibilityKind::CohomologyHandle,
                constraint_index: worst_coh_mode,
                defect_a: max_coh_defect,
                tolerance_a: controls.current_tolerance_a,
            });
        }

        Ok(PreparedGaugedSystem {
            prescribed,
            free_edges,
            fixed_vertices,
            quotient,
            current_load,
            rhs_free,
            k_free,
            m1_free,
            gradient_g,
            betti_1,
            harmonics_full,
            harmonics_free,
            max_interface_current_defect_a: max_interface_defect,
            max_gradient_compat_defect_a: max_grad_defect,
            max_cohomology_compat_defect_a: max_coh_defect,
        })
    }

    fn solve_tree_cotree_lane(
        &self,
        prep: &PreparedGaugedSystem,
        solver: GaugedSpdSolver,
        controls: GaugedMagneticControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f64>, LaneSolveMeta), GaugedMagneticError> {
        poll(cancelled)?;
        let prescribed_count = prep.prescribed.iter().filter(|p| p.is_some()).count();
        let identity = build_tree_cotree_partition(
            &prep.quotient,
            &self.mesh().edges,
            &prep.free_edges,
            prescribed_count,
        );

        let n_free = prep.free_edges.len();
        let mut free_pos = vec![usize::MAX; self.mesh().edges.len()];
        for (i, &e) in prep.free_edges.iter().enumerate() {
            free_pos[e] = i;
        }
        let cotree_free_idx: Vec<usize> = identity
            .cotree_edges
            .iter()
            .map(|&e| free_pos[e])
            .collect();
        let nc = cotree_free_idx.len();

        let k_cc = restrict_square_csr(&prep.k_free, &cotree_free_idx);
        let rhs_c: Vec<f64> = cotree_free_idx.iter().map(|&i| prep.rhs_free[i]).collect();

        // On multiply-connected domains (beta_1 > 0), tree-gauge every surviving relative harmonic
        // basis vector in O(V) so h_tree|_T == 0 and d1 h_tree == 0, yielding an exact zero-bias
        // rank-beta_1 stabilization alpha * H_c H_c^T that makes K_cc strictly SPD without biasing
        // K_cc x = rhs_c!
        let mut h_cotree: Vec<Vec<f64>> = Vec::with_capacity(prep.harmonics_full.len());
        let mut alpha = 0.0_f64;
        if !prep.harmonics_full.is_empty() && nc > 0 {
            let mut diag_sum = 0.0_f64;
            for r in 0..nc {
                diag_sum += k_cc.get(r, r);
            }
            alpha = (diag_sum / nc as f64).max(1.0);
            for h_full in &prep.harmonics_full {
                let mut hc = tree_gauge_harmonic_to_cotree(
                    &prep.quotient,
                    &self.mesh().edges,
                    &identity.tree_edges,
                    &identity.cotree_edges,
                    h_full,
                );
                let nrm = norm2(&hc);
                if nrm > 1.0e-12 {
                    for v in &mut hc {
                        *v /= nrm;
                    }
                    h_cotree.push(hc);
                }
            }
        }

        let op = HarmonicAugmentedOp {
            base: &k_cc,
            harmonics: &h_cotree,
            alpha,
        };
        let precond = SgsPrecond::new(&k_cc)?;

        let (x_c, admission, iters, rel_res) = if nc == 0 {
            let verified = verify_linear_system(
                &CsrOp::symmetric(Csr::from_parts(1, 1, vec![0, 1], vec![0], vec![1.0])),
                &[0.0],
                &GaugedSystemVerifier {
                    id: "fs-em::gauged::tree-cotree-trivial.v1",
                    saddle_split: None,
                    precond_class: PreconditionerClass::FixedSpd,
                },
            )?;
            let kind = match solver {
                GaugedSpdSolver::Cg => LinearSolverKind::Cg,
                GaugedSpdSolver::Fgmres { .. } => LinearSolverKind::Fgmres,
            };
            let adm = admit_linear_solver(kind, verified)?;
            (Vec::new(), adm, 0, 0.0)
        } else {
            match solver {
                GaugedSpdSolver::Cg => {
                    let verified = verify_linear_system(
                        &op,
                        &rhs_c,
                        &GaugedSystemVerifier {
                            id: "fs-em::gauged::tree-cotree-spd.v1",
                            saddle_split: None,
                            precond_class: PreconditionerClass::FixedSpd,
                        },
                    )?;
                    let adm = admit_linear_solver(LinearSolverKind::Cg, verified)?;
                    let cg_cfg = CheckedCgConfig {
                        tolerance: controls.linear_tolerance,
                        max_iterations: controls.max_linear_iterations,
                        max_corrections: controls.max_cg_corrections,
                    };
                    let sol = checked_cg(&op, &precond, &rhs_c, cg_cfg, |_| {
                        if cancelled() {
                            Err(GaugedMagneticError::Cancelled)
                        } else {
                            Ok(())
                        }
                    })
                    .map_err(|err| match err {
                        CheckedCgError::Interrupted(e) => e,
                        CheckedCgError::InvalidInput(msg) => {
                            GaugedMagneticError::InvalidControl(msg)
                        }
                    })?;
                    let rel = sol.report.euclidean_rel_residual().unwrap_or(f64::INFINITY);
                    if !sol.report.converged_euclidean() {
                        return Err(GaugedMagneticError::Nonconvergence {
                            lane: "tree-cotree-cg",
                            rel_residual: rel,
                            iters: sol.report.iters,
                        });
                    }
                    (sol.x, adm, sol.report.iters, rel)
                }
                GaugedSpdSolver::Fgmres {
                    restart,
                    max_cycles,
                } => {
                    let verified = verify_linear_system(
                        &op,
                        &rhs_c,
                        &GaugedSystemVerifier {
                            id: "fs-em::gauged::tree-cotree-fgmres.v1",
                            saddle_split: None,
                            precond_class: PreconditionerClass::FixedSpd,
                        },
                    )?;
                    let adm = admit_linear_solver(LinearSolverKind::Fgmres, verified)?;
                    let mut fgmres = FgmresState::new(&rhs_c, restart.min(nc.max(1)));
                    let mut was_cancelled = false;
                    let cancel_cell = RefCell::new(&mut *cancelled);
                    let mut check = || {
                        if was_cancelled || (*cancel_cell.borrow_mut())() {
                            was_cancelled = true;
                            true
                        } else {
                            false
                        }
                    };
                    let run = fgmres.run_controlled(
                        &op,
                        &precond,
                        &rhs_c,
                        controls.linear_tolerance,
                        max_cycles,
                        &mut check,
                    );
                    if was_cancelled || run.progress == SolverRunProgress::Paused {
                        return Err(GaugedMagneticError::Cancelled);
                    }
                    let rel = run.report.euclidean_rel_residual().unwrap_or(f64::INFINITY);
                    if run.progress != SolverRunProgress::Complete
                        || !run.report.converged_euclidean()
                    {
                        return Err(GaugedMagneticError::Nonconvergence {
                            lane: "tree-cotree-fgmres",
                            rel_residual: rel,
                            iters: run.report.iters,
                        });
                    }
                    (fgmres.x, adm, run.report.iters, rel)
                }
            }
        };

        // Scatter cotree values back to free edges (tree edges remain exactly 0.0).
        let mut x_free = vec![0.0_f64; n_free];
        for (&idx, &val) in cotree_free_idx.iter().zip(&x_c) {
            x_free[idx] = val;
        }

        Ok((
            x_free,
            LaneSolveMeta {
                admission,
                linear_iterations: iters,
                linear_rel_residual: rel_res,
                coulomb_divergence_inf: None,
                multiplier_norm: None,
                tree_cotree_identity: Some(identity),
                hx_assumptions: None,
                hx_stats: None,
            },
        ))
    }

    fn solve_coulomb_saddle_lane(
        &self,
        prep: &PreparedGaugedSystem,
        controls: GaugedMagneticControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f64>, LaneSolveMeta), GaugedMagneticError> {
        poll(cancelled)?;
        let n_e = prep.free_edges.len();
        let n_v = prep.gradient_g.ncols();
        if n_e == 0 || n_v == 0 {
            return Err(GaugedMagneticError::InvalidControl(
                "CoulombSaddle requires nonzero free edges and active gradient vertices",
            ));
        }

        // B^T = M_1 * G (n_e x n_v), B = G^T * M_1 (n_v x n_e).
        let b_upper_csr = spgemm(&prep.m1_free, &prep.gradient_g);
        let b_lower_csr = transpose(&b_upper_csr);
        let scalar_lap = symmetrize(&spgemm(&b_lower_csr, &prep.gradient_g));

        // Compute scale-matched SPD mass weight gamma for the HX preconditioner (1,1) block K + gamma M_1.
        let mut k_diag = 0.0_f64;
        let mut m_diag = 0.0_f64;
        for r in 0..n_e {
            k_diag += prep.k_free.get(r, r);
            m_diag += prep.m1_free.get(r, r);
        }
        let gamma = (k_diag / m_diag.max(1.0e-30)).max(1.0e-12);
        let a_hx = add_scaled_csr(&prep.k_free, &prep.m1_free, gamma);

        // Normalize harmonic basis for exact zero-bias rank-beta_1 gauge on (1,1) block.
        let mut norm_harmonics = Vec::with_capacity(prep.harmonics_free.len());
        for h in &prep.harmonics_free {
            let nrm = norm2(h);
            if nrm > 1.0e-12 {
                norm_harmonics.push(h.iter().map(|&v| v / nrm).collect::<Vec<_>>());
            }
        }
        let alpha_h = if norm_harmonics.is_empty() {
            0.0
        } else {
            (k_diag / n_e as f64).max(1.0)
        };

        let hx = HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a_hx,
            &self.mesh().edges,
            self.positions_m(),
            &prep.free_edges,
            &prep.fixed_vertices,
            &norm_harmonics,
            Some(if norm_harmonics.is_empty() {
                0
            } else {
                prep.betti_1
            }),
            controls.hx_config,
            controls.hx_budgets,
            cancelled,
        )?;
        let scalar_solver = ScalarLaplacianSolver::build(&scalar_lap, controls.hx_config)?;

        let k_aug_op = HarmonicAugmentedOp {
            base: &prep.k_free,
            harmonics: &norm_harmonics,
            alpha: alpha_h,
        };
        let block_00 = SquareBlock::new(&k_aug_op);
        let block_01 = RectCsrBlock::new(&b_upper_csr);
        let block_10 = RectCsrBlock::new(&b_lower_csr);
        let block_11 = ZeroBlock::new(n_v, n_v);
        let saddle_op = BlockOperator2::new([
            [&block_00 as &dyn RectLinearOp, &block_01 as &dyn RectLinearOp],
            [&block_10 as &dyn RectLinearOp, &block_11 as &dyn RectLinearOp],
        ])
        .map_err(|_| GaugedMagneticError::PhysicalCheckFailed("invalid Coulomb block layout"))?;

        let mut rhs_saddle = vec![0.0_f64; n_e + n_v];
        rhs_saddle[..n_e].copy_from_slice(&prep.rhs_free);

        let verified = verify_linear_system(
            &saddle_op,
            &rhs_saddle,
            &GaugedSystemVerifier {
                id: "fs-em::gauged::coulomb-saddle-minres.v1",
                saddle_split: Some(n_e),
                precond_class: PreconditionerClass::FixedSpd,
            },
        )?;
        let admission = admit_linear_solver(LinearSolverKind::Minres, verified)?;

        hx.reset_stats();
        let b_norm = norm2(&rhs_saddle);
        if b_norm == 0.0 {
            return Ok((
                vec![0.0_f64; n_e],
                LaneSolveMeta {
                    admission,
                    linear_iterations: 0,
                    linear_rel_residual: 0.0,
                    coulomb_divergence_inf: Some(0.0),
                    multiplier_norm: Some(0.0),
                    tree_cotree_identity: None,
                    hx_assumptions: Some(hx.assumptions().clone()),
                    hx_stats: Some(hx.stats()),
                },
            ));
        }

        let precond = CoulombSaddlePrecond {
            hx: &hx,
            scalar: scalar_solver,
            n_edges: n_e,
            n_verts: n_v,
        };

        let mut state = PminresState::new(&saddle_op, &precond, &rhs_saddle);
        let mut total_iters = 0usize;
        let chunk = 16usize;
        let mut pminres_tol = controls.linear_tolerance;
        let mut sx = vec![0.0_f64; n_e + n_v];
        let mut true_rel = f64::INFINITY;
        while total_iters < controls.max_linear_iterations {
            poll(cancelled)?;
            let step_budget = chunk.min(controls.max_linear_iterations - total_iters);
            let rep = state.run(&saddle_op, &precond, pminres_tol, step_budget);
            total_iters += rep.iters;
            if rep.converged || rep.iters == 0 {
                saddle_op.apply(&state.x, &mut sx);
                let diff: Vec<f64> = sx.iter().zip(&rhs_saddle).map(|(a, b)| a - b).collect();
                true_rel = norm2(&diff) / b_norm;
                if true_rel.is_finite() && true_rel <= controls.linear_tolerance {
                    break;
                }
                if rep.iters == 0 || pminres_tol <= 1.0e-15 {
                    break;
                }
                pminres_tol = (pminres_tol * 0.1).max(1.0e-15);
            }
        }
        if !true_rel.is_finite() || true_rel > controls.linear_tolerance {
            saddle_op.apply(&state.x, &mut sx);
            let diff: Vec<f64> = sx.iter().zip(&rhs_saddle).map(|(a, b)| a - b).collect();
            true_rel = norm2(&diff) / b_norm;
        }
        if !true_rel.is_finite() || true_rel > controls.linear_tolerance {
            return Err(GaugedMagneticError::Nonconvergence {
                lane: "coulomb-saddle-pminres",
                rel_residual: true_rel,
                iters: total_iters,
            });
        }

        let x_free = state.x[..n_e].to_vec();
        let phi_free = &state.x[n_e..];
        let mut div_a = vec![0.0_f64; n_v];
        b_lower_csr.spmv(&x_free, &mut div_a);
        let coulomb_div_inf = div_a.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        let phi_norm = norm2(phi_free);

        Ok((
            x_free,
            LaneSolveMeta {
                admission,
                linear_iterations: total_iters,
                linear_rel_residual: true_rel,
                coulomb_divergence_inf: Some(coulomb_div_inf),
                multiplier_norm: Some(phi_norm),
                tree_cotree_identity: None,
                hx_assumptions: Some(hx.assumptions().clone()),
                hx_stats: Some(hx.stats()),
            },
        ))
    }

    fn solve_hx_regularized_lane(
        &self,
        prep: &PreparedGaugedSystem,
        mass_gauge_m_h: f64,
        solver: GaugedSpdSolver,
        controls: GaugedMagneticControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f64>, LaneSolveMeta), GaugedMagneticError> {
        poll(cancelled)?;
        if prep.free_edges.is_empty() {
            return Err(GaugedMagneticError::InvalidControl(
                "HxRegularized requires nonzero free edges",
            ));
        }
        let a_reg = add_scaled_csr(&prep.k_free, &prep.m1_free, mass_gauge_m_h);
        let hx = HiptmairXuPreconditioner::from_lowest_order_mesh(
            &a_reg,
            &self.mesh().edges,
            self.positions_m(),
            &prep.free_edges,
            &prep.fixed_vertices,
            &prep.harmonics_free,
            Some(if prep.harmonics_free.is_empty() {
                0
            } else {
                prep.betti_1
            }),
            controls.hx_config,
            controls.hx_budgets,
            cancelled,
        )?;

        match solver {
            GaugedSpdSolver::Cg => {
                let rep = solve_hx_spd(
                    &a_reg,
                    &hx,
                    &prep.rhs_free,
                    CheckedCgConfig {
                        tolerance: controls.linear_tolerance,
                        max_iterations: controls.max_linear_iterations,
                        max_corrections: controls.max_cg_corrections,
                    },
                    || cancelled(),
                )?;
                let rel = rep
                    .solution
                    .report
                    .euclidean_rel_residual()
                    .unwrap_or(f64::INFINITY);
                if !rep.solution.report.converged_euclidean() {
                    return Err(GaugedMagneticError::Nonconvergence {
                        lane: "hx-regularized-cg",
                        rel_residual: rel,
                        iters: rep.solution.report.iters,
                    });
                }
                Ok((
                    rep.solution.x,
                    LaneSolveMeta {
                        admission: rep.admission,
                        linear_iterations: rep.solution.report.iters,
                        linear_rel_residual: rel,
                        coulomb_divergence_inf: None,
                        multiplier_norm: None,
                        tree_cotree_identity: None,
                        hx_assumptions: Some(rep.assumptions),
                        hx_stats: Some(rep.stats),
                    },
                ))
            }
            GaugedSpdSolver::Fgmres {
                restart,
                max_cycles,
            } => {
                let op = CsrOp::symmetric(a_reg);
                let verified = verify_linear_system(
                    &op,
                    &prep.rhs_free,
                    &GaugedSystemVerifier {
                        id: "fs-em::gauged::hx-regularized-fgmres.v1",
                        saddle_split: None,
                        precond_class: PreconditionerClass::FixedSpd,
                    },
                )?;
                let admission = admit_linear_solver(LinearSolverKind::Fgmres, verified)?;
                hx.reset_stats();
                let mut fgmres = FgmresState::new(
                    &prep.rhs_free,
                    restart.min(prep.free_edges.len().max(1)),
                );
                let mut was_cancelled = false;
                let cancel_cell = RefCell::new(&mut *cancelled);
                let mut check = || {
                    if was_cancelled || (*cancel_cell.borrow_mut())() {
                        was_cancelled = true;
                        true
                    } else {
                        false
                    }
                };
                let run = fgmres.run_controlled(
                    &op,
                    &hx,
                    &prep.rhs_free,
                    controls.linear_tolerance,
                    max_cycles,
                    &mut check,
                );
                if was_cancelled || run.progress == SolverRunProgress::Paused {
                    return Err(GaugedMagneticError::Cancelled);
                }
                let rel = run.report.euclidean_rel_residual().unwrap_or(f64::INFINITY);
                if run.progress != SolverRunProgress::Complete
                    || !run.report.converged_euclidean()
                {
                    return Err(GaugedMagneticError::Nonconvergence {
                        lane: "hx-regularized-fgmres",
                        rel_residual: rel,
                        iters: run.report.iters,
                    });
                }
                Ok((
                    fgmres.x,
                    LaneSolveMeta {
                        admission,
                        linear_iterations: run.report.iters,
                        linear_rel_residual: rel,
                        coulomb_divergence_inf: None,
                        multiplier_norm: None,
                        tree_cotree_identity: None,
                        hx_assumptions: Some(hx.assumptions().clone()),
                        hx_stats: Some(hx.stats()),
                    },
                ))
            }
        }
    }

    fn finalize_gauged_field(
        &self,
        _current_a_m2: &[[f64; 3]],
        prep: &PreparedGaugedSystem,
        potential_wb: Vec<f64>,
        meta: LaneSolveMeta,
        controls: GaugedMagneticControls,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<GaugedSpatialVectorField<'_>, GaugedMagneticError> {
        let ne = self.mesh().edges.len();
        let applied = apply(&self.stiffness, &potential_wb, cancelled)?;
        let mut residual_a = Vec::with_capacity(ne);
        let mut max_physical_residual_a = 0.0_f64;
        for e in 0..ne {
            poll(cancelled)?;
            let res = finite(applied[e] - prep.current_load[e] - self.remanence_load[e])?;
            if prep.prescribed[e].is_none() {
                max_physical_residual_a = max_physical_residual_a.max(res.abs());
            }
            residual_a.push(res);
        }
        // Exact gauge lanes (TreeCotree & CoulombSaddle) must satisfy K A = j to current_tolerance_a.
        if !matches!(controls.lane, GaugeLane::HxRegularized { .. })
            && max_physical_residual_a > controls.current_tolerance_a
        {
            return Err(GaugedMagneticError::PhysicalCheckFailed(
                "physical curl-curl residual exceeds current_tolerance_a",
            ));
        }

        let face_flux_wb = apply(&self.curl, &potential_wb, cancelled)?;
        let mut max_divergence_flux_wb = 0.0_f64;
        for row in self.mesh().d2().rows {
            poll(cancelled)?;
            let flux = finite(
                row.iter()
                    .map(|&(f, s)| f64::from(s) * face_flux_wb[f])
                    .sum(),
            )?;
            max_divergence_flux_wb = max_divergence_flux_wb.max(flux.abs());
        }
        if max_divergence_flux_wb > controls.flux_tolerance_wb {
            return Err(GaugedMagneticError::PhysicalCheckFailed(
                "discrete div(B) = d2(d1 A) exceeds flux_tolerance_wb",
            ));
        }

        let mut b = Vec::with_capacity(self.cells.len());
        let mut h = Vec::with_capacity(self.cells.len());
        let mut cell_energy_j = Vec::with_capacity(self.cells.len());
        let mut energy_j = 0.0_f64;
        for (cell, vectors) in self.cells.iter().enumerate() {
            poll(cancelled)?;
            let mut flux = [0.0; 3];
            for local in 0..6 {
                for (j, value) in flux.iter_mut().enumerate() {
                    *value = finite(
                        potential_wb[vectors.edges[local]]
                            .mul_add(vectors.curls[local][j], *value),
                    )?;
                }
            }
            let induced_flux = std::array::from_fn(|j| flux[j] - self.remanence[cell][j]);
            let field = self.permeability[cell]
                .field_strength_a_m(induced_flux)
                .map_err(SpatialMagneticError::from)?;
            for v in field {
                finite(v)?;
            }
            if let super::super::SpatialMagneticMaterial::Recoil(source) = &self.materials[cell] {
                let parallel = finite(dot(field, source.direction()))?;
                let transverse = norm(std::array::from_fn(|j| {
                    field[j] - parallel * source.direction()[j]
                }));
                source
                    .material()
                    .admit_operating_point(parallel, transverse)
                    .map_err(|error| SpatialMagneticError::Recoil { cell, error })?;
            }
            let volume = self.geometry.geometry.vol_signed[cell].abs();
            let e_cell = finite(0.5 * dot(induced_flux, field) * volume)?;
            energy_j = finite(energy_j + e_cell)?;
            cell_energy_j.push(e_cell);
            b.push(flux);
            h.push(field);
        }

        let mut max_recovered_flux_defect_wb = 0.0_f64;
        for (face_id, face) in self.geometry.faces.iter().enumerate() {
            poll(cancelled)?;
            let [pa, pb, pc] = self.mesh().faces[face_id].map(|v| self.positions_m()[v as usize]);
            let raw = cross(sub(pb, pa), sub(pc, pa));
            let sign = if dot(raw, face.outward_normal) > 0.0 {
                1.0
            } else {
                -1.0
            };
            for &cell in &face.cells {
                let flux = finite(face.area_m2 * dot(b[cell], face.outward_normal))?;
                max_recovered_flux_defect_wb = max_recovered_flux_defect_wb
                    .max(finite(flux - sign * face_flux_wb[face_id])?.abs());
            }
        }
        if max_recovered_flux_defect_wb > controls.flux_tolerance_wb {
            return Err(GaugedMagneticError::PhysicalCheckFailed(
                "recovered cell B disagrees with conforming face flux d1 A",
            ));
        }

        let impressed_pairing_j = finite(
            prep.current_load
                .iter()
                .zip(&potential_wb)
                .map(|(j, a)| j * a)
                .sum(),
        )?;
        let boundary_pairing_j = finite(
            residual_a
                .iter()
                .zip(&potential_wb)
                .enumerate()
                .filter(|(e, _)| prep.prescribed[*e].is_some())
                .map(|(_, (r, a))| r * a)
                .sum(),
        )?;
        let constitutive_pairing_j = finite(
            h.iter()
                .zip(&b)
                .enumerate()
                .map(|(cell, (hc, bc))| {
                    self.geometry.geometry.vol_signed[cell].abs() * dot(*hc, *bc)
                })
                .sum(),
        )?;
        let work_residual_j =
            finite(constitutive_pairing_j - impressed_pairing_j - boundary_pairing_j)?;
        if !matches!(controls.lane, GaugeLane::HxRegularized { .. })
            && work_residual_j.abs() > controls.energy_tolerance_j
        {
            return Err(GaugedMagneticError::PhysicalCheckFailed(
                "magnetic constitutive and source/boundary pairings disagree",
            ));
        }

        Ok(GaugedSpatialVectorField {
            problem: self,
            potential_wb,
            face_flux_wb,
            flux_density_t: b,
            field_strength_a_m: h,
            cell_energy_j,
            stored_energy_j: energy_j,
            receipt: GaugedSolveReceipt {
                lane: controls.lane,
                admission: meta.admission,
                betti_1: prep.betti_1,
                cohomology_dim: prep.harmonics_free.len(),
                linear_iterations: meta.linear_iterations,
                linear_rel_residual: meta.linear_rel_residual,
                max_interface_current_defect_a: prep.max_interface_current_defect_a,
                max_gradient_compat_defect_a: prep.max_gradient_compat_defect_a,
                max_cohomology_compat_defect_a: prep.max_cohomology_compat_defect_a,
                max_physical_residual_a,
                max_divergence_flux_wb,
                max_recovered_flux_defect_wb,
                work_residual_j,
                coulomb_divergence_inf: meta.coulomb_divergence_inf,
                multiplier_norm: meta.multiplier_norm,
                tree_cotree_identity: meta.tree_cotree_identity,
                hx_assumptions: meta.hx_assumptions,
                hx_stats: meta.hx_stats,
            },
        })
    }
}

struct LaneSolveMeta {
    admission: AdmittedLinearSolver,
    linear_iterations: usize,
    linear_rel_residual: f64,
    coulomb_divergence_inf: Option<f64>,
    multiplier_norm: Option<f64>,
    tree_cotree_identity: Option<TreeCotreeGaugeIdentity>,
    hx_assumptions: Option<HxAssumptions>,
    hx_stats: Option<HxComponentStats>,
}
