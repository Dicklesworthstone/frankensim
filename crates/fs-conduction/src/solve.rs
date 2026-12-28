//! The solve driver: nonlinear iteration with a DECLARED globalization
//! and a DECLARED stop rule, linear solves through `fs-solver`, and a
//! resumable state that travels inside `fs-exec`'s versioned snapshot
//! envelope.
//!
//! # The stop rule (declared, not tuned in secret)
//!
//! An iterate is accepted when
//!
//! ```text
//!   ‖R(T)‖₂ ≤ max(residual_rtol · ‖R(T_anchor; A(T))‖₂ + residual_atol,
//!                 residual_roundoff_floor)
//! ```
//!
//! The reference field uses the midpoint of prescribed temperatures on free
//! vertices and the original Dirichlet values on fixed vertices. With no fixed
//! vertices, it uses the Robin reservoirs' conductance-weighted temperature.
//! Its imbalance measures heat sources and imposed temperature differences,
//! without scaling the tolerance by a large absolute-temperature lift. The
//! explicit rowwise floating-point allowance is included in the reported
//! threshold; it is not a spatial or continuum error certificate. A small
//! accepted step with an unresolved residual, or an exhausted iteration budget,
//! is [`crate::ConductionError::NotConverged`], never a converged field.
//!
//! # The globalization (declared per nonlinearity)
//!
//! - [`Nonlinearity::FixedPoint`]: Picard with a FIXED relaxation `ω`,
//!   `T ← T + ωδ` where `A_ff(T)δ = −R(T)`. The only backtracking is
//!   the ADMISSIBILITY guard: a trial iterate that leaves the material's
//!   sampled temperature span halves the step rather than extrapolating.
//! - [`Nonlinearity::Newton`]: Armijo backtracking on `‖R‖₂` with the
//!   declared constant `c`, shrink factor, and backtrack budget. The
//!   same admissibility guard applies, and an inadmissible trial counts
//!   as a rejected step.
//!
//! # Which Krylov method, and why
//!
//! The Picard operator `A(T)` is symmetric positive definite (the
//! conduction block is `V gᵀ K g` with SPD `K`; the Robin block is
//! `h ∫λλ` with `h > 0`), so the fixed-point path runs preconditioned CG.
//! The Newton Jacobian carries the `(V/4) gᵀ_a K'(T̄) ∇T_h` term, which is
//! rank-one per element and NOT symmetric when conductivity varies with
//! temperature, so genuinely nonlinear Newton steps run FGMRES (right-
//! preconditioned by smoothed-aggregation AMG on the SPD Picard operator
//! once the mesh grows past the restart-stagnation regime, or ILU(0) on
//! small meshes). When every assigned bulk material and surface coating
//! has constant conductivity (`K'(T) = 0`), the Newton Jacobian equals
//! `A(T)` identically and takes the same SPD PCG path. `fs-solver` reports
//! CG's residual as a [`ResidualClaim::RecursiveEstimate`]; this crate
//! therefore RECOMPUTES `‖b − Ax‖₂/‖b‖₂` after every solve and gates on
//! that recomputed number ([`LinearSolveEvidence::true_relative_residual`]).

use fs_exec::Cx;
use fs_exec::solver::{LegacySnapshotV1Adapter, LegacySolverStateV1, SnapshotError, codec};
use fs_solver::krylov::{CgState, ResidualClaim, SolveReport, StallDiagnosis};
use fs_solver::nonlinear::FgmresState;
use fs_solver::{CsrOp, norm2};
use fs_sparse::Csr;
use fs_sparse::precond::{Ilu0, Precond, SaAmg, ilu0, spectral_radius_upper_bound};

use crate::ConductionError;
use crate::assemble::{
    AssembledSystem, DofMap, assemble_jacobian_with_optional_interfaces,
    assemble_operator_scaled_with_interfaces, full_residual, reduce_matrix_and_lift, residual,
};
use crate::bc::{ThermalBc, ThermalBoundary};
use crate::field::ScalarField;
use crate::interface::{InterfaceFlux, ThermalInterfaces};
use crate::material::{ConductivityModel, ElementMaterials, ProvenanceClass, TemperatureSpan};
use crate::mesh::ConductionMesh;

mod anchoring;
pub(crate) use anchoring::require_anchored_components;

mod maximum;
pub use maximum::{LinearMaximumPolish, MaximumPhysicalGateRefusal, polish_linear_maximum};

mod neumann;
pub use neumann::{
    MeanTemperatureConfig, MeanTemperatureContactSolution, MeanTemperatureNewtonConfig,
    solve_mean_temperature, solve_mean_temperature_newton,
    solve_mean_temperature_newton_with_contacts, solve_mean_temperature_newton_with_interfaces,
    solve_mean_temperature_with_interfaces,
};

/// The pieces a conduction solve needs, borrowed together.
#[derive(Debug, Clone, Copy)]
pub struct ConductionProblem<'m> {
    /// The prepared mesh.
    pub mesh: &'m ConductionMesh,
    /// The boundary partition.
    pub boundary: &'m ThermalBoundary,
    /// The conductivity model. This is the UNIFORM fallback: it governs
    /// every element exactly when [`Self::element_materials`] is `None`.
    pub material: &'m ConductivityModel,
    /// The checked per-element constitutive assignment (the
    /// heterogeneous root, bead frankensim-s93ej.2). After a successful
    /// bind every tet samples the model named for its region;
    /// `element_scale` remains a density multiplier, never a material
    /// identity. Assignment validity against the mesh is enforced once
    /// at solver construction.
    pub element_materials: Option<&'m ElementMaterials>,
    /// The volumetric source, W/m³.
    pub source: &'m ScalarField,
}

/// Armijo backtracking parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineSearch {
    /// Sufficient-decrease constant `c ∈ (0, 1)`: accept when
    /// `‖R(T + αδ)‖ ≤ (1 − c α)‖R(T)‖`.
    pub armijo_c: f64,
    /// Step shrink factor per backtrack, in `(0, 1)`.
    pub shrink: f64,
    /// Maximum backtracks before the step is refused.
    pub max_backtracks: usize,
}

impl Default for LineSearch {
    fn default() -> Self {
        LineSearch {
            armijo_c: 1e-4,
            shrink: 0.5,
            max_backtracks: 24,
        }
    }
}

/// How the `k(T)` nonlinearity is driven, with its globalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Nonlinearity {
    /// Damped Picard: `T ← T + ωδ`, `A_ff(T)δ = −R(T)`, SPD, CG.
    FixedPoint {
        /// Relaxation `ω ∈ (0, 1]`.
        relaxation: f64,
        /// Admissibility backtracks allowed when a trial iterate leaves
        /// the material's sampled span.
        max_backtracks: usize,
    },
    /// Newton with Armijo backtracking, nonsymmetric Jacobian, FGMRES.
    Newton {
        /// The line-search parameters.
        line_search: LineSearch,
    },
}

impl Default for Nonlinearity {
    /// Newton: the only path that converges quadratically on a strongly
    /// temperature-dependent `k(T)`. A linear material makes damped
    /// Picard with `ω = 1` the cheaper equivalent, and callers who know
    /// that say so.
    fn default() -> Self {
        Nonlinearity::Newton {
            line_search: LineSearch::default(),
        }
    }
}

/// The declared stop rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StopRule {
    /// Relative residual tolerance against the heat imbalance of the
    /// boundary-anchored reference field, using the current material operator.
    /// Absolute-temperature Dirichlet and Robin lifts do not set this scale.
    pub residual_rtol: f64,
    /// Absolute residual floor (W, in the assembled load's units).
    pub residual_atol: f64,
    /// Accepted-step infinity-norm stagnation tolerance, K. A step this small
    /// refuses convergence unless the heat residual also passes its threshold.
    pub step_atol: f64,
    /// Iteration budget; exhausting it is a refusal.
    pub max_iterations: usize,
}

impl Default for StopRule {
    fn default() -> Self {
        StopRule {
            residual_rtol: 1e-10,
            residual_atol: 1e-30,
            step_atol: 1e-12,
            max_iterations: 50,
        }
    }
}

/// Linear-solve budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearConfig {
    /// Relative-residual tolerance handed to the Krylov method AND
    /// gated on this crate's recomputed Euclidean residual.
    pub tolerance: f64,
    /// Krylov iteration (CG) or restart-cycle (FGMRES) budget.
    pub max_iterations: usize,
    /// FGMRES restart length.
    pub restart: usize,
}

impl Default for LinearConfig {
    fn default() -> Self {
        LinearConfig {
            tolerance: 1e-12,
            max_iterations: 20_000,
            restart: 60,
        }
    }
}

/// Where the nonlinear iteration starts.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum InitialGuess {
    /// A uniform temperature, K.
    Uniform(f64),
    /// The arithmetic mean of prescribed Dirichlet values, projected into
    /// each free vertex's incident-material temperature support. Without
    /// Dirichlet data, use the midpoint of that support, then `0 K` for an
    /// unbounded model. An assigned model never uses the uniform fallback.
    #[default]
    DirichletMean,
    /// An explicit free-dof vector.
    Free(Vec<f64>),
}

/// The full solve configuration.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SolveConfig {
    /// Nonlinearity driver and globalization.
    pub nonlinearity: Nonlinearity,
    /// Stop rule.
    pub stop: StopRule,
    /// Linear-solve budget.
    pub linear: LinearConfig,
    /// Starting iterate.
    pub initial: InitialGuess,
}

impl SolveConfig {
    fn validate(&self) -> Result<(), ConductionError> {
        match self.nonlinearity {
            Nonlinearity::FixedPoint { relaxation, .. } => {
                if !(relaxation.is_finite() && relaxation > 0.0 && relaxation <= 1.0) {
                    return Err(ConductionError::Config {
                        parameter: "relaxation",
                        what: format!("omega = {relaxation} must lie in (0, 1]"),
                    });
                }
            }
            Nonlinearity::Newton { line_search } => {
                if !(line_search.armijo_c.is_finite()
                    && line_search.armijo_c > 0.0
                    && line_search.armijo_c < 1.0)
                {
                    return Err(ConductionError::Config {
                        parameter: "armijo_c",
                        what: format!("c = {} must lie in (0, 1)", line_search.armijo_c),
                    });
                }
                if !(line_search.shrink.is_finite()
                    && line_search.shrink > 0.0
                    && line_search.shrink < 1.0)
                {
                    return Err(ConductionError::Config {
                        parameter: "shrink",
                        what: format!("shrink = {} must lie in (0, 1)", line_search.shrink),
                    });
                }
            }
        }
        if !(self.stop.residual_rtol.is_finite() && self.stop.residual_rtol > 0.0) {
            return Err(ConductionError::Config {
                parameter: "residual_rtol",
                what: "must be finite and positive".to_string(),
            });
        }
        if self.stop.max_iterations == 0 {
            return Err(ConductionError::Config {
                parameter: "max_iterations",
                what: "must be at least one".to_string(),
            });
        }
        if !(self.linear.tolerance.is_finite() && self.linear.tolerance > 0.0) {
            return Err(ConductionError::Config {
                parameter: "linear tolerance",
                what: "must be finite and positive".to_string(),
            });
        }
        if self.linear.restart == 0 {
            return Err(ConductionError::Config {
                parameter: "restart",
                what: "must be at least one".to_string(),
            });
        }
        Ok(())
    }
}

/// Why the nonlinear iteration stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// `‖R‖₂` met the residual clause of the stop rule.
    ResidualTolerance,
    /// Historical step-only stop, retained for consumers of older reports.
    /// New solves require the heat residual to pass and never emit this reason.
    StepTolerance,
}

impl StopReason {
    /// A stable tag for structured logs.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            StopReason::ResidualTolerance => "residual-tolerance",
            StopReason::StepTolerance => "step-tolerance",
        }
    }
}

/// What one linear solve actually established.
///
/// `reported` is `fs-solver`'s own typed claim — for CG a
/// [`ResidualClaim::RecursiveEstimate`], which drifts in the dangerous
/// direction. `true_relative_residual` is this crate's RECOMPUTED
/// `‖b − Ax‖₂/‖b‖₂`, and `converged_true` gates on that number and on the
/// rounding of its own computation.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearSolveEvidence {
    /// Which nonlinear iteration produced it.
    pub nonlinear_iteration: usize,
    /// `"pcg"` or `"fgmres"`.
    pub method: &'static str,
    /// Krylov iterations performed.
    pub iterations: usize,
    /// The producing solver's typed claim, carried verbatim.
    pub reported: ResidualClaim,
    /// Recomputed `‖b − Ax‖₂/‖b‖₂`.
    pub true_relative_residual: f64,
    /// `true_relative_residual < tolerance`, or, for `"pcg"`, no more than
    /// rounding leaves in `b − Ax` (and below `f64::EPSILON.sqrt()`).
    pub converged_true: bool,
    /// The producing solver's stall diagnosis, when it did not converge.
    pub stall: Option<StallDiagnosis>,
}

/// The steady energy balance over the assembled operator.
///
/// The identity being checked: summing the discrete equations against
/// the constant test function `1 = Σ_i φ_i` gives
/// `Σ_i r_i = Q_robin_out + Q_neumann_out − Q_source`, and free rows have
/// `r_i = 0` only up to the ALGEBRAIC residual. So
/// `closure_w = −Σ_{free} r_i` exactly: this number measures how well
/// the linear solves closed the balance, not whether the boundary data
/// itself is right.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyBalance {
    /// `∫_Ω f dV`, W.
    pub source_w: f64,
    /// `∫_{Γ_N} q_n dA`, W (positive = leaving).
    pub neumann_out_w: f64,
    /// `∫_{Γ_R} h (T_h − T_ref) dA`, W (positive = leaving).
    pub robin_out_w: f64,
    /// `Σ_{v ∈ Γ_D} r_v`, W — net heat entering through Dirichlet rows.
    pub dirichlet_in_w: f64,
    /// `source + dirichlet_in − neumann_out − robin_out`, W.
    pub closure_w: f64,
    /// The largest term, used to normalize `closure_w`.
    pub scale_w: f64,
}

impl EnergyBalance {
    /// `|closure_w| / scale_w`.
    #[must_use]
    pub fn relative_closure(&self) -> f64 {
        self.closure_w.abs() / self.scale_w
    }
}

/// The integrated convective heat rate leaving the solid through ONE
/// named Robin region.
///
/// [`EnergyBalance::robin_out_w`] is the whole-domain total. This is the
/// same integral restricted to a single declared trace, which is what a
/// conjugate driver needs in order to hand a specific surface's heat to
/// a specific air path instead of attributing it to the domain.
///
/// Sign convention matches the balance: positive is heat LEAVING the
/// solid.
///
/// The means are AREA-WEIGHTED over the region's faces, each face
/// contributing its own vertex mean. The heat rate integrates the PRODUCT
/// of the P₁ fields exactly: spatially varying `h` and temperature cannot
/// generally be replaced by the product of their separate means.
#[derive(Debug, Clone, PartialEq)]
pub struct RobinFlux {
    /// The declared region name.
    pub region: String,
    /// Boundary faces the region owns.
    pub faces: usize,
    /// `∫ dA` over the region, m².
    pub area_m2: f64,
    /// Area-weighted mean `h`, W/(m²·K).
    pub mean_htc_w_per_m2_k: f64,
    /// Area-weighted mean wall temperature `T_h`, K.
    pub mean_wall_temperature_k: f64,
    /// Area-weighted mean `T_ref`, K.
    pub mean_reference_temperature_k: f64,
    /// `∫ h (T_h − T_ref) dA` over the region, W (positive = leaving).
    pub heat_rate_w: f64,
}

/// The report a solve returns alongside the field.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionReport {
    /// Nonlinear iterations performed.
    pub iterations: usize,
    /// `‖R‖₂` at the start of every iteration, in order.
    pub residual_history: Vec<f64>,
    /// `‖R‖₂` at the accepted solution.
    pub final_residual: f64,
    /// The stop rule's heat-residual target, raised when necessary to the
    /// rowwise floating-point evaluation allowance at the accepted solution.
    /// This actual acceptance threshold is not a continuum-error bound.
    pub residual_threshold: f64,
    /// Why it stopped.
    pub stop_reason: StopReason,
    /// One record per linear solve.
    pub linear: Vec<LinearSolveEvidence>,
    /// The energy-balance closure.
    pub energy: EnergyBalance,
    /// Whether every bulk conductivity number carried an `fs-matdb` receipt.
    /// Declared boundary sheet conductances have no implied material provenance.
    pub material_provenance: ProvenanceClass,
    /// How many `fs-matdb` receipts travel with this solve.
    pub material_receipts: usize,
    /// Deterministic FNV-1a identity of the per-element constitutive
    /// assignment (assignment order + stable `MaterialId`s), `None` on
    /// the uniform path. Two runs reporting the same identity executed
    /// the same constitutive contract.
    pub element_material_identity: Option<u64>,
    /// One evidence-bearing integrated heat rate per named interface.
    pub interface_fluxes: Vec<InterfaceFlux>,
    /// One integrated convective heat rate per named Robin region that
    /// owns at least one boundary face, in region-declaration order.
    ///
    /// A Robin region matching no face is legal and emits no row: it
    /// contributes nothing to the balance and has no area to average
    /// over. Summing `heat_rate_w` reproduces
    /// [`EnergyBalance::robin_out_w`] up to floating-point summation
    /// order — the total is NOT re-derived from these parts, so its
    /// value is unchanged by this decomposition.
    pub robin_fluxes: Vec<RobinFlux>,
    /// Free degrees of freedom.
    pub free_dofs: usize,
    /// Element count.
    pub elements: usize,
}

/// A solved field with its report.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionSolution {
    /// Nodal temperature over ALL vertices, K (Dirichlet values in
    /// place).
    pub temperature: Vec<f64>,
    /// The report.
    pub report: ConductionReport,
}

/// The resumable nonlinear-iteration state.
///
/// This is the whole thing: `clone()` is a checkpoint and
/// [`LegacySnapshotV1Adapter::seal`] is an explicitly restorable legacy-v1
/// snapshot inside `fs-exec`'s versioned envelope. It is not a v2 migration
/// receipt. A run resumed from a snapshot reproduces the
/// uninterrupted trajectory bitwise, because every linear solve starts
/// from `x₀ = 0` and is a pure function of the assembled system, which
/// is a pure function of this state.
#[derive(Debug, Clone, PartialEq)]
pub struct ConductionState {
    /// Iterations completed.
    pub iteration: usize,
    /// The free-dof temperature iterate, K.
    pub free_temperature: Vec<f64>,
    /// `‖R‖₂` observed at the start of every completed iteration.
    pub residual_history: Vec<f64>,
    /// Infinity norm of the last accepted step, K (`f64::INFINITY`
    /// before the first step, so stagnation cannot be reported early).
    pub last_step_norm: f64,
}

impl LegacySolverStateV1 for ConductionState {
    const TYPE_ID_V1: u64 = 0xf5c0_4d75_c710_0001;
    const SCHEMA_VERSION_V1: u32 = 1;

    fn encode_v1(&self, enc: &mut codec::Enc) {
        enc.put_u64(self.iteration as u64);
        enc.put_f64_slice(&self.free_temperature);
        enc.put_f64_slice(&self.residual_history);
        enc.put_f64(self.last_step_norm);
    }

    fn decode_v1(dec: &mut codec::Dec<'_>) -> Result<Self, codec::CodecError> {
        let iteration = dec.get_u64()? as usize;
        let free_temperature = dec.get_f64_vec()?;
        let residual_history = dec.get_f64_vec()?;
        let last_step_norm = dec.get_f64()?;
        Ok(ConductionState {
            iteration,
            free_temperature,
            residual_history,
            last_step_norm,
        })
    }
}

/// Diagonal (Jacobi) preconditioner. Deterministic, allocation-free at
/// apply time, and never a divide by zero: a zero diagonal falls back to
/// `1.0`, which is the identity on that row rather than an infinity.
#[derive(Debug, Clone)]
pub(crate) struct Jacobi {
    inv_diag: Vec<f64>,
}

impl Jacobi {
    fn new(a: &Csr) -> Jacobi {
        let inv_diag = (0..a.nrows())
            .map(|i| {
                let d = a.get(i, i);
                if d.is_finite() && d != 0.0 {
                    1.0 / d
                } else {
                    1.0
                }
            })
            .collect();
        Jacobi { inv_diag }
    }
}

impl Precond for Jacobi {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for ((zi, ri), di) in z.iter_mut().zip(r).zip(&self.inv_diag) {
            *zi = ri * di;
        }
    }
}

pub(crate) enum ChosenPrecond {
    Multigrid(Box<SaAmg>),
    Incomplete(Box<Ilu0>),
    Diagonal(Jacobi),
}

impl Precond for ChosenPrecond {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            ChosenPrecond::Multigrid(p) => p.apply(r, z),
            ChosenPrecond::Incomplete(p) => p.apply(r, z),
            ChosenPrecond::Diagonal(p) => p.apply(r, z),
        }
    }
}

/// Minimum unknowns where smoothed-aggregation AMG beats ILU(0) for SPD PCG
/// and eliminates `O(h^{-1})` iteration growth on refined 3D meshes.
const SPD_SA_AMG_MIN_DOFS: usize = 4096;

/// Minimum unknowns where restarted FGMRES(60) switches from local ILU(0) to
/// multilevel SA-AMG on the SPD conduction operator to prevent restart stalls
/// on thin-fin / low-Biot meshes.
const FGMRES_SA_AMG_MIN_DOFS: usize = 512;

/// Minimum unknowns that allow at least one SA-AMG coarsening step (`SaAmg`
/// stops coarsening at `n <= 64`).
const SA_AMG_COARSEN_FLOOR: usize = 65;

/// Deterministic admissibility guard so `SaAmg::new` is only invoked on
/// well-scaled symmetric matrices with strictly positive diagonals and
/// bounded spectral radii (zero panics across the crate boundary).
fn try_sa_amg(a: &Csr, min_dofs: usize) -> Option<SaAmg> {
    let n = a.nrows();
    if n != a.ncols() || n < min_dofs.max(SA_AMG_COARSEN_FLOOR) {
        return None;
    }
    for i in 0..n {
        let diag = a.get(i, i);
        if !(diag.is_finite() && diag > 1e-100 && diag < 1e100) {
            return None;
        }
        let (cols, vals) = a.row(i);
        let mut row_abs = 0.0_f64;
        for (&j, &v) in cols.iter().zip(vals) {
            if !v.is_finite() {
                return None;
            }
            row_abs += v.abs();
            if j != i {
                let vt = a.get(j, i);
                let scale = v.abs().max(vt.abs()).max(1e-300);
                if (v - vt).abs() > 1e-10 * scale {
                    return None;
                }
            }
        }
        let scaled_row = row_abs / diag;
        if !(scaled_row.is_finite() && scaled_row > 0.0 && scaled_row < 1e100) {
            return None;
        }
    }
    let bound = spectral_radius_upper_bound(a);
    if !(bound.is_finite() && bound > 0.0 && bound < 1e100 && bound / 30.0 > 0.0) {
        return None;
    }
    let amg = SaAmg::new(a, 0.08, 3);
    if amg.level_sizes.len() >= 2 && amg.operator_complexity() < 6.0 {
        Some(amg)
    } else {
        None
    }
}

/// Zero-clone borrowed symmetric CSR operator adapter for [`fs_solver::LinearOp`].
/// Bit-identical to [`CsrOp::symmetric`] (`spmv` uses the same row-ascending `mul_add` order).
pub(crate) struct SymmetricCsrRef<'a>(pub(crate) &'a Csr);

impl fs_solver::LinearOp for SymmetricCsrRef<'_> {
    fn n(&self) -> usize {
        self.0.nrows()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.0.spmv(x, y);
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        self.0.spmv(x, y);
    }

    fn apply_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), fs_solver::OperatorApplyError> {
        self.0
            .spmv_with_checkpoint(x, y, || if cancelled() { Err(()) } else { Ok(()) })
            .map_err(fs_solver::OperatorApplyError::from)
    }

    fn apply_transpose_controlled(
        &self,
        x: &[f64],
        y: &mut [f64],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<(), fs_solver::OperatorApplyError> {
        self.apply_controlled(x, y, cancelled)
    }
}

/// Deterministic preconditioner selection as a pure function of the matrix:
/// smoothed-aggregation AMG on large symmetric positive definite systems
/// (`n >= 4096`), ILU(0) on smaller or nonsymmetric systems, falling back to
/// SA-AMG (when admissible) and finally Jacobi if ILU(0) breaks down.
pub(crate) fn spd_preconditioner(a: &Csr) -> ChosenPrecond {
    if let Some(amg) = try_sa_amg(a, SPD_SA_AMG_MIN_DOFS) {
        return ChosenPrecond::Multigrid(Box::new(amg));
    }
    match ilu0(a) {
        Ok(p) => ChosenPrecond::Incomplete(Box::new(p)),
        Err(_) => match try_sa_amg(a, SA_AMG_COARSEN_FLOOR) {
            Some(amg) => ChosenPrecond::Multigrid(Box::new(amg)),
            None => ChosenPrecond::Diagonal(Jacobi::new(a)),
        },
    }
}

/// Deterministic right preconditioner for restarted FGMRES on a (possibly
/// nonsymmetric) Newton Jacobian. Uses smoothed-aggregation AMG on the SPD
/// Picard operator once the mesh is large enough for restarted ILU(0)-FGMRES
/// to stagnate, and ILU(0) on smaller systems.
fn general_preconditioner(a: &Csr, spd_reference: Option<&Csr>) -> ChosenPrecond {
    if a.nrows() >= FGMRES_SA_AMG_MIN_DOFS {
        if let Some(amg) = try_sa_amg(spd_reference.unwrap_or(a), FGMRES_SA_AMG_MIN_DOFS) {
            return ChosenPrecond::Multigrid(Box::new(amg));
        }
    }
    spd_preconditioner(a)
}

/// Preserve `Breakdown` and classify flat residual histories as `Plateau`
/// when `FgmresState::report` collapses non-breakdown stalls to `BudgetExhausted`.
fn refine_stall_diagnosis(report: &SolveReport, tol: f64) -> Option<StallDiagnosis> {
    if report.diagnosis != Some(StallDiagnosis::BudgetExhausted) {
        return report.diagnosis;
    }
    let history = &report.history;
    let last = *history.last()?;
    if !last.is_finite() {
        return Some(StallDiagnosis::Breakdown);
    }
    if last < tol {
        return None;
    }
    if history.len() >= 20 {
        let window = 50.min(history.len());
        let prev = history[history.len() - window];
        if prev.is_finite() && last > prev * 0.95 && last < prev * 1.05 {
            return Some(StallDiagnosis::Plateau);
        }
    }
    Some(StallDiagnosis::BudgetExhausted)
}

fn true_relative_residual(a: &Csr, b: &[f64], x: &[f64]) -> f64 {
    let mut ax = vec![0.0f64; b.len()];
    a.spmv(x, &mut ax);
    let r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    let bnorm = norm2(b);
    if bnorm > 0.0 {
        norm2(&r) / bnorm
    } else {
        norm2(&r)
    }
}

/// One assembled evaluation of the nonlinear residual at the current
/// iterate: the system, its Dirichlet-reduced form, the free-dof
/// residual, and the stop rule's threshold at this point.
struct Evaluated {
    system: AssembledSystem,
    a_ff: Csr,
    r: Vec<f64>,
    rnorm: f64,
    threshold: f64,
    full: Vec<f64>,
}

/// All report values that must be recomputed when a temperature field changes.
struct PhysicalReport {
    final_residual: f64,
    energy: EnergyBalance,
    interface_fluxes: Vec<InterfaceFlux>,
    robin_fluxes: Vec<RobinFlux>,
}

fn physical_report(
    problem: ConductionProblem<'_>,
    interfaces: Option<&ThermalInterfaces>,
    system: &AssembledSystem,
    dofs: &DofMap,
    temperature: &[f64],
) -> Result<PhysicalReport, ConductionError> {
    let (energy, robin_fluxes) = energy_balance(
        problem.mesh,
        problem.boundary,
        problem.source,
        system,
        dofs,
        temperature,
    );
    Ok(PhysicalReport {
        final_residual: norm2(&residual(system, dofs, temperature)),
        energy,
        interface_fluxes: interfaces
            .map(|value| value.fluxes(temperature))
            .transpose()?
            .unwrap_or_default(),
        robin_fluxes,
    })
}

// This is an algebraic reference, not a trial material state: conductivity is
// always evaluated at the actual iterate. Fixed temperatures take precedence:
// a weak Robin reservoir must not move the reference far from a prescribed wall
// and create an artificial bulk heat scale. Without fixed nodes, weight Robin
// reservoirs by their actual assembled conductance. Fixed values stay imposed,
// so source-free unequal Dirichlet data retain their physical driving scale.
// The reference depends only on the problem, not on legacy snapshot state.
fn heat_balance_reference(problem: &ConductionProblem<'_>, dofs: &DofMap) -> Vec<f64> {
    let reference = if dofs.fixed().is_empty() {
        robin_reference_temperature(problem)
    } else {
        let (low, high) = dofs.fixed().iter().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(low, high), &vertex| {
                let value = dofs.prescribed()[vertex];
                (low.min(value), high.max(value))
            },
        );
        low.midpoint(high)
    };
    let mut full = vec![reference; problem.mesh.vertex_count()];
    for &vertex in dofs.fixed() {
        full[vertex] = dofs.prescribed()[vertex];
    }
    full
}

fn robin_reference_temperature(problem: &ConductionProblem<'_>) -> f64 {
    let mut reference = 0.0;
    let mut conductance_scale = 0.0;
    let mut scaled_conductance = 0.0;
    for (slot, face) in problem.mesh.boundary().iter().enumerate() {
        let Some(ThermalBc::Robin { htc, t_ref }) = problem.boundary.condition_for(slot) else {
            continue;
        };
        let vertices = face.vertices.map(|vertex| vertex as usize);
        let block = crate::assemble::robin_face_matrix(face.area, vertices.map(|v| htc.at(v)));
        for (column, &vertex) in vertices.iter().enumerate() {
            // sum_a R_ab = integral h*lambda_b: summing the same cubic
            // moments as assembly retains P1 h/T_ref correlation and area.
            let weight: f64 = block.iter().map(|row| row[column]).sum();
            if weight == 0.0 {
                continue;
            }
            // Normalize weights before accumulating, avoiding both sum(h*T)
            // and a potentially overflowing total physical conductance.
            if weight > conductance_scale {
                scaled_conductance *= conductance_scale / weight;
                conductance_scale = weight;
            }
            let scaled_weight = weight / conductance_scale;
            scaled_conductance += scaled_weight;
            reference = (scaled_weight / scaled_conductance)
                .mul_add(t_ref.at(vertex) - reference, reference);
        }
    }
    reference
}

// The public residual and physical reports use the original assembled A*T-b.
// Near an isothermal state those large terms cancel, and storing T + delta_T
// can itself round away part of a small correction. A relative heat criterion
// must not demand residuals below that representation's floating-point scale.
// For m row entries use gamma = (2m+2)*eps/(1-(2m+2)*eps), conservatively allowing
// products, sums, subtraction and temperature rounding. This is a numerical
// allowance on the assembled equations, not a certified assembly/error bound.
fn residual_roundoff_floor(system: &AssembledSystem, dofs: &DofMap, temperature: &[f64]) -> f64 {
    let rows: Vec<f64> = dofs
        .free()
        .iter()
        .map(|&row| row_roundoff(&system.operator, row, temperature, system.load[row]))
        .collect();
    norm2(&rows)
}

fn row_roundoff(a: &Csr, row: usize, x: &[f64], load: f64) -> f64 {
    let (columns, values) = a.row(row);
    let magnitude = columns
        .iter()
        .zip(values)
        .fold(load.abs(), |sum, (&column, &value)| {
            value.abs().mul_add(x[column].abs(), sum)
        });
    let scaled_epsilon = (2.0 * columns.len() as f64 + 2.0) * f64::EPSILON;
    scaled_epsilon / (1.0 - scaled_epsilon) * magnitude
}

/// Whether the recomputed relative residual `truth` is no more than the
/// rounding of `b − Ax`, so that no tolerance below it can be met.
///
/// Rows that are stiff against the load leave such a residual: copper beside
/// foam, or a layer much thinner than its elements are wide. A solution with
/// fewer than half of its digits is refused whatever the rows say.
fn is_roundoff_residual(a: &Csr, b: &[f64], x: &[f64], truth: f64) -> bool {
    if !(truth < f64::EPSILON.sqrt()) {
        return false;
    }
    let rows: Vec<f64> = b
        .iter()
        .enumerate()
        .map(|(row, &load)| row_roundoff(a, row, x, load))
        .collect();
    let floor = norm2(&rows);
    floor.is_finite() && truth * norm2(b) <= floor
}

/// The resumable steady-conduction solver.
pub struct ConductionSolver<'m> {
    problem: ConductionProblem<'m>,
    interfaces: Option<&'m ThermalInterfaces>,
    element_materials: Option<&'m ElementMaterials>,
    dofs: DofMap,
    reference_temperature: Vec<f64>,
    config: SolveConfig,
    state: ConductionState,
    linear: Vec<LinearSolveEvidence>,
    last_system: Option<AssembledSystem>,
    stop_reason: Option<StopReason>,
    final_threshold: f64,
}

/// What one [`ConductionSolver::step`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// `‖R‖₂` at the START of the step.
    pub residual: f64,
    /// The stop rule's threshold at that point.
    pub threshold: f64,
    /// True when the stop rule fired and NO update was applied.
    pub converged: bool,
    /// Accepted step length `α` (1 when no backtracking happened).
    pub step_length: f64,
    /// Backtracks used.
    pub backtracks: usize,
    /// `‖ΔT‖∞` of the accepted step, K.
    pub step_norm: f64,
}

impl<'m> ConductionSolver<'m> {
    /// Build a solver over a problem.
    ///
    /// Fully prescribed fields still assemble the physical operator and
    /// report reservoir reactions, without nonlinear or Krylov iterations.
    ///
    /// # Errors
    /// [`ConductionError::Config`] for an inadmissible configuration;
    /// [`ConductionError::SingularPureNeumann`] when neither a Dirichlet
    /// nor a Robin row exists. At every step the assembled operator also
    /// checks that EVERY thermal component has a reservoir; finite contacts
    /// may supply its path to another body's Dirichlet or Robin boundary.
    /// [`ConductionError::FieldLength`] for a mis-sized initial guess.
    pub fn new(
        problem: ConductionProblem<'m>,
        config: SolveConfig,
    ) -> Result<ConductionSolver<'m>, ConductionError> {
        Self::new_inner(problem, None, config)
    }

    /// Prepare the original full initial field without performing a solve.
    ///
    /// This retains source/configuration admission, heterogeneous material-span
    /// initialization and exact prescribed values. It does not require a
    /// conduction-only anchor: a coupled owner may subsequently supply its
    /// physical radiation boundary. The numerical solve must still establish
    /// its own nonsingularity and constitutive/residual acceptance.
    pub fn initial_temperature(
        problem: ConductionProblem<'m>,
        config: &SolveConfig,
    ) -> Result<Vec<f64>, ConductionError> {
        config.validate()?;
        problem
            .source
            .validate("volumetric source", problem.mesh.vertex_count())?;
        if let Some(assigned) = problem.element_materials {
            assigned.validate_for(problem.mesh)?;
        }
        let dofs =
            DofMap::new_allow_fully_prescribed(problem.boundary, problem.mesh.vertex_count())?;
        let free = initial_free(&problem, &dofs, &config.initial)?;
        Ok(dofs.scatter(&free))
    }

    /// Build a solver with an explicitly complete matching-face interface set.
    ///
    /// # Errors
    /// The same refusals as [`ConductionSolver::new`].
    pub fn new_with_interfaces(
        problem: ConductionProblem<'m>,
        interfaces: &'m ThermalInterfaces,
        config: SolveConfig,
    ) -> Result<ConductionSolver<'m>, ConductionError> {
        Self::new_inner(problem, Some(interfaces), config)
    }

    fn new_inner(
        problem: ConductionProblem<'m>,
        interfaces: Option<&'m ThermalInterfaces>,
        config: SolveConfig,
    ) -> Result<ConductionSolver<'m>, ConductionError> {
        config.validate()?;
        problem
            .source
            .validate("volumetric source", problem.mesh.vertex_count())?;
        // The heterogeneous root is admitted ONCE, here, fail-closed:
        // a length mismatch or an unknown/empty assignment refuses
        // before any assembly work instead of at the first tile.
        if let Some(assigned) = problem.element_materials {
            assigned.validate_for(problem.mesh)?;
        }
        let dofs =
            DofMap::new_allow_fully_prescribed(problem.boundary, problem.mesh.vertex_count())?;
        if dofs.fixed().is_empty() && !problem.boundary.has_robin() {
            return Err(ConductionError::SingularPureNeumann);
        }
        let free_temperature = initial_free(&problem, &dofs, &config.initial)?;
        let reference_temperature = heat_balance_reference(&problem, &dofs);
        Ok(ConductionSolver {
            problem,
            interfaces,
            element_materials: problem.element_materials,
            dofs,
            reference_temperature,
            config,
            state: ConductionState {
                iteration: 0,
                free_temperature,
                residual_history: Vec::new(),
                last_step_norm: f64::INFINITY,
            },
            linear: Vec::new(),
            last_system: None,
            stop_reason: None,
            final_threshold: f64::NAN,
        })
    }

    /// The current resumable iterate (read-only view).
    #[must_use]
    pub const fn state(&self) -> &ConductionState {
        &self.state
    }

    /// Seal the current iterate into the legacy-v1 envelope under the
    /// caller's provenance stamp. The bytes round-trip through
    /// [`Self::restore`] and reproduce the uninterrupted trajectory
    /// bitwise; see [`ConductionState`].
    #[must_use]
    pub fn snapshot(&self, provenance: u64) -> Vec<u8> {
        LegacySnapshotV1Adapter::<ConductionState>::seal(&self.state, provenance)
    }

    /// Restore a sealed legacy-v1 state, replacing the current iterate.
    ///
    /// This is an unbounded compatibility parser: it validates the historical
    /// envelope but has no caller-pinned exact root or cancellation probe.
    /// Admission and migration owners must bound and authenticate bytes before
    /// calling it.
    ///
    /// # Errors
    /// [`ConductionError::Snapshot`] for any envelope or payload
    /// refusal, and [`ConductionError::FieldLength`] when the restored
    /// state does not match this problem's free-dof count.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<u64, ConductionError> {
        let opened = LegacySnapshotV1Adapter::<ConductionState>::open_untrusted(bytes).map_err(
            |e: SnapshotError| ConductionError::Snapshot {
                upstream: e.to_string(),
            },
        )?;
        let (state, source) = opened.into_parts();
        let provenance = source.info().provenance();
        if state.free_temperature.len() != self.dofs.n() {
            return Err(ConductionError::FieldLength {
                field: "restored free temperature",
                expected: self.dofs.n(),
                found: state.free_temperature.len(),
            });
        }
        self.state = state;
        self.last_system = None;
        self.stop_reason = None;
        Ok(provenance)
    }

    /// `Ok(Err(span))` when the trial leaves the material's sampled span:
    /// it has no merit value, and the span refusal is kept so a failed line
    /// search can say WHY every full step was rejected.
    fn merit(
        &self,
        cx: &Cx<'_>,
        free: &[f64],
    ) -> Result<Result<f64, ConductionError>, ConductionError> {
        let full = self.dofs.scatter(free);
        match assemble_operator_scaled_with_interfaces(
            cx,
            self.problem.mesh,
            self.problem.boundary,
            self.problem.material,
            self.problem.source,
            &full,
            None,
            self.interfaces,
            self.element_materials,
        ) {
            Ok(system) => {
                require_anchored_components(cx, self.problem, &self.dofs, &system.operator)?;
                Ok(Ok(norm2(&residual(&system, &self.dofs, &full))))
            }
            Err(span @ ConductionError::OutsideTemperatureSpan { .. }) => Ok(Err(span)),
            Err(other) => Err(other),
        }
    }

    fn evaluate(&self, cx: &Cx<'_>) -> Result<Evaluated, ConductionError> {
        cx.checkpoint().map_err(|_| ConductionError::Cancelled {
            stage: "nonlinear-iteration",
            at: self.state.iteration,
        })?;
        let full = self.dofs.scatter(&self.state.free_temperature);
        let system = assemble_operator_scaled_with_interfaces(
            cx,
            self.problem.mesh,
            self.problem.boundary,
            self.problem.material,
            self.problem.source,
            &full,
            None,
            self.interfaces,
            self.element_materials,
        )?;
        // Positive constitutive values can still round to zero after geometric
        // weighting. Recheck the represented graph at every current iterate.
        require_anchored_components(cx, self.problem, &self.dofs, &system.operator)?;
        let (a_ff, _) = reduce_matrix_and_lift(&system.operator, &self.dofs);
        let r = residual(&system, &self.dofs, &full);
        let rnorm = norm2(&r);
        let heat_scale = norm2(&residual(&system, &self.dofs, &self.reference_temperature));
        let roundoff_floor = residual_roundoff_floor(&system, &self.dofs, &full);
        let threshold = self
            .config
            .stop
            .residual_rtol
            .mul_add(heat_scale, self.config.stop.residual_atol)
            .max(roundoff_floor);
        Ok(Evaluated {
            system,
            a_ff,
            r,
            rnorm,
            threshold,
            full,
        })
    }

    /// One nonlinear iteration. Reports convergence WITHOUT updating
    /// when the stop rule already holds.
    ///
    /// # Errors
    /// Cancellation, material, line-search, and linear-solve refusals;
    /// [`ConductionError::NotConverged`] for a small step with unresolved heat.
    pub fn step(&mut self, cx: &Cx<'_>) -> Result<StepReport, ConductionError> {
        let ev = self.evaluate(cx)?;
        let rnorm = ev.rnorm;
        let threshold = ev.threshold;
        self.final_threshold = threshold;

        if rnorm <= threshold {
            self.stop_reason = Some(StopReason::ResidualTolerance);
            self.last_system = Some(ev.system);
            return Ok(StepReport {
                residual: rnorm,
                threshold,
                converged: true,
                step_length: 0.0,
                backtracks: 0,
                step_norm: 0.0,
            });
        }
        if self.state.last_step_norm <= self.config.stop.step_atol {
            return Err(ConductionError::NotConverged {
                iterations: self.state.iteration,
                residual: rnorm,
                threshold,
            });
        }

        let direction = self.direction(cx, &ev)?;
        let (accepted, alpha, backtracks) = self.globalize(cx, &direction, rnorm)?;

        let step_norm = accepted
            .iter()
            .zip(&self.state.free_temperature)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        self.state.free_temperature = accepted;
        self.state.residual_history.push(rnorm);
        self.state.last_step_norm = step_norm;
        self.state.iteration += 1;
        self.last_system = None;
        Ok(StepReport {
            residual: rnorm,
            threshold,
            converged: false,
            step_length: alpha,
            backtracks,
            step_norm,
        })
    }

    /// True when every assigned bulk material and active surface coating is
    /// temperature-independent, so the Newton Jacobian equals the SPD Picard
    /// operator `A_ff` identically.
    fn is_linear_operator(&self) -> bool {
        let bulk_dependent = match self.element_materials {
            Some(assigned) => assigned.is_temperature_dependent(),
            None => self.problem.material.is_temperature_dependent(),
        };
        !bulk_dependent
            && self
                .problem
                .boundary
                .surface_heat_conduction()
                .iter()
                .all(|sheet| !sheet.is_temperature_dependent())
    }

    /// The search direction for one iteration: the damped Picard update
    /// or the Newton step, each through its own Krylov method.
    fn direction(&mut self, cx: &Cx<'_>, ev: &Evaluated) -> Result<Vec<f64>, ConductionError> {
        let rhs: Vec<f64> = ev.r.iter().map(|v| -v).collect();
        match self.config.nonlinearity {
            Nonlinearity::FixedPoint { relaxation, .. } => {
                // Solve the heat imbalance directly. Solving A*y = b and
                // subtracting the absolute temperature would let the Krylov
                // tolerance hide a small but resolvable temperature change.
                let mut direction = self.solve_spd(&ev.a_ff, &rhs)?;
                for delta in &mut direction {
                    *delta *= relaxation;
                }
                Ok(direction)
            }
            Nonlinearity::Newton { .. } => {
                if self.is_linear_operator() {
                    // Constant conductivity => K'(T) == 0, so J_ff == A_ff is
                    // symmetric positive definite. Use un-restarted PCG instead
                    // of restarted FGMRES(60).
                    return self.solve_spd(&ev.a_ff, &rhs);
                }
                let jacobian = assemble_jacobian_with_optional_interfaces(
                    cx,
                    self.problem.mesh,
                    self.problem.boundary,
                    self.problem.material,
                    &ev.full,
                    self.interfaces,
                    self.element_materials,
                )?;
                let (j_ff, _) = reduce_matrix_and_lift(&jacobian, &self.dofs);
                self.solve_general(&j_ff, Some(&ev.a_ff), &rhs)
            }
        }
    }

    /// Apply the DECLARED globalization: Armijo sufficient decrease for
    /// Newton (`c > 0`), plain acceptance for damped Picard (`c = 0`).
    /// Both share the ADMISSIBILITY guard — a trial iterate outside the
    /// material's sampled span has no merit value at all, so it is
    /// rejected and the step is shrunk rather than extrapolated.
    ///
    /// Returns `(accepted iterate, step length, backtracks used)`.
    fn globalize(
        &mut self,
        cx: &Cx<'_>,
        direction: &[f64],
        base_residual: f64,
    ) -> Result<(Vec<f64>, f64, usize), ConductionError> {
        let (armijo_c, shrink, budget) = match self.config.nonlinearity {
            Nonlinearity::FixedPoint { max_backtracks, .. } => (0.0, 0.5, max_backtracks),
            Nonlinearity::Newton { line_search } => (
                line_search.armijo_c,
                line_search.shrink,
                line_search.max_backtracks,
            ),
        };
        let mut alpha = 1.0f64;
        let mut backtracks = 0usize;
        // The span refusal of the FULL step, if any. When the line search
        // then fails, the iterate is pinned against the material's validity
        // span with the solution beyond it: that, not "Armijo failed", is
        // the finding (the design runs outside the card's range).
        let mut full_step_span = None;
        loop {
            let candidate: Vec<f64> = self
                .state
                .free_temperature
                .iter()
                .zip(direction)
                .map(|(x, d)| alpha.mul_add(*d, *x))
                .collect();
            match self.merit(cx, &candidate)? {
                Ok(trial) if trial <= armijo_c.mul_add(-alpha, 1.0) * base_residual => {
                    return Ok((candidate, alpha, backtracks));
                }
                Ok(_) => {}
                Err(span) if backtracks == 0 => full_step_span = Some(span),
                Err(_) => {}
            }
            if backtracks >= budget {
                if let Some(span) = full_step_span {
                    return Err(span);
                }
                return Err(ConductionError::LineSearchFailed {
                    iteration: self.state.iteration,
                    backtracks,
                    smallest_step: alpha,
                    residual: base_residual,
                    threshold: self.final_threshold,
                });
            }
            backtracks += 1;
            alpha *= shrink;
        }
    }

    fn solve_spd(&mut self, a: &Csr, b: &[f64]) -> Result<Vec<f64>, ConductionError> {
        let precond = spd_preconditioner(a);
        let op = CsrOp::symmetric(a.clone());
        let mut cg = CgState::new(&op, &precond, b);
        let mut report = cg.run(
            &op,
            &precond,
            self.config.linear.tolerance,
            self.config.linear.max_iterations,
        );
        let mut x = cg.x;
        let mut total_iters = report.iters;
        let mut truth = true_relative_residual(a, b, &x);
        // Up to two defect-correction restarts within the declared iteration
        // budget if CG's recursive residual drifted below tolerance while the
        // recomputed Euclidean residual did not.
        let bnorm = norm2(b);
        for _ in 0..2 {
            if truth < self.config.linear.tolerance
                || !truth.is_finite()
                || !report.converged
                || total_iters >= self.config.linear.max_iterations
            {
                break;
            }
            let mut ax = vec![0.0f64; b.len()];
            a.spmv(&x, &mut ax);
            let defect: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
            let dnorm = norm2(&defect);
            if !(dnorm.is_finite() && dnorm > 0.0) {
                break;
            }
            let remaining = self.config.linear.max_iterations - total_iters;
            let local_tol = if bnorm > 0.0 {
                (self.config.linear.tolerance * bnorm / dnorm)
                    .min(0.5)
                    .max(f64::EPSILON)
            } else {
                self.config.linear.tolerance
            };
            let mut polish = CgState::new(&op, &precond, &defect);
            report = polish.run(&op, &precond, local_tol, remaining);
            total_iters += report.iters;
            for (xi, dxi) in x.iter_mut().zip(&polish.x) {
                *xi += dxi;
            }
            truth = true_relative_residual(a, b, &x);
        }
        let converged_true =
            truth < self.config.linear.tolerance || is_roundoff_residual(a, b, &x, truth);
        self.linear.push(LinearSolveEvidence {
            nonlinear_iteration: self.state.iteration,
            method: "pcg",
            iterations: total_iters,
            reported: report.residual_claim(),
            true_relative_residual: truth,
            converged_true,
            stall: if converged_true {
                None
            } else {
                report.diagnosis
            },
        });
        if converged_true {
            Ok(x)
        } else {
            Err(ConductionError::LinearSolveFailed {
                iteration: self.state.iteration,
                krylov_iterations: total_iters,
                true_relative_residual: truth,
                tolerance: self.config.linear.tolerance,
            })
        }
    }

    fn solve_general(
        &mut self,
        a: &Csr,
        spd_reference: Option<&Csr>,
        b: &[f64],
    ) -> Result<Vec<f64>, ConductionError> {
        let precond = general_preconditioner(a, spd_reference);
        let op = CsrOp::general(a.clone());
        let mut gm = FgmresState::new(b, self.config.linear.restart);
        let cycles = self
            .config
            .linear
            .max_iterations
            .div_ceil(self.config.linear.restart.max(1));
        let report = gm.run(
            &op,
            &precond,
            b,
            self.config.linear.tolerance,
            cycles.max(1),
        );
        let truth = true_relative_residual(a, b, &gm.x);
        let converged_true = truth < self.config.linear.tolerance;
        let stall = if converged_true {
            None
        } else {
            refine_stall_diagnosis(&report, self.config.linear.tolerance)
        };
        self.linear.push(LinearSolveEvidence {
            nonlinear_iteration: self.state.iteration,
            method: "fgmres",
            iterations: report.iters,
            reported: report.residual_claim(),
            true_relative_residual: truth,
            converged_true,
            stall,
        });
        if converged_true {
            Ok(gm.x)
        } else {
            Err(ConductionError::LinearSolveFailed {
                iteration: self.state.iteration,
                krylov_iterations: report.iters,
                true_relative_residual: truth,
                tolerance: self.config.linear.tolerance,
            })
        }
    }

    /// Iterate until the stop rule fires.
    ///
    /// # Errors
    /// [`ConductionError::NotConverged`] when the iteration budget runs
    /// out; every refusal [`ConductionSolver::step`] can produce.
    pub fn run(&mut self, cx: &Cx<'_>) -> Result<ConductionSolution, ConductionError> {
        loop {
            let report = self.step(cx)?;
            if report.converged {
                break;
            }
            if self.state.iteration >= self.config.stop.max_iterations {
                // Budget exhausted: evaluate the final iterate WITHOUT
                // updating it, so the refusal reports the residual of
                // the field the caller would have received.
                let ev = self.evaluate(cx)?;
                self.final_threshold = ev.threshold;
                if ev.rnorm <= ev.threshold {
                    self.stop_reason = Some(StopReason::ResidualTolerance);
                    self.last_system = Some(ev.system);
                    break;
                }
                return Err(ConductionError::NotConverged {
                    iterations: self.state.iteration,
                    residual: ev.rnorm,
                    threshold: ev.threshold,
                });
            }
        }
        self.finish()
    }

    fn finish(&mut self) -> Result<ConductionSolution, ConductionError> {
        let system = self
            .last_system
            .as_ref()
            .expect("a converged step caches its assembled system");
        let temperature = self.dofs.scatter(&self.state.free_temperature);
        let physical = physical_report(
            self.problem,
            self.interfaces,
            system,
            &self.dofs,
            &temperature,
        )?;
        Ok(ConductionSolution {
            temperature,
            report: ConductionReport {
                iterations: self.state.iteration,
                residual_history: self.state.residual_history.clone(),
                final_residual: physical.final_residual,
                residual_threshold: self.final_threshold,
                stop_reason: self
                    .stop_reason
                    .expect("a converged run records its stop reason"),
                linear: self.linear.clone(),
                energy: physical.energy,
                material_provenance: self.element_materials.map_or_else(
                    || self.problem.material.provenance(),
                    ElementMaterials::provenance,
                ),
                material_receipts: self.element_materials.map_or_else(
                    || self.problem.material.receipts().len(),
                    |assigned| assigned.receipts().len(),
                ),
                element_material_identity: self.element_materials.map(ElementMaterials::identity),
                interface_fluxes: physical.interface_fluxes,
                robin_fluxes: physical.robin_fluxes,
                free_dofs: self.dofs.n(),
                elements: self.problem.mesh.element_count(),
            },
        })
    }
}

fn initial_free(
    problem: &ConductionProblem<'_>,
    dofs: &DofMap,
    guess: &InitialGuess,
) -> Result<Vec<f64>, ConductionError> {
    let n = dofs.n();
    match guess {
        InitialGuess::Uniform(t) => {
            crate::require_finite("initial temperature", *t)?;
            Ok(vec![*t; n])
        }
        InitialGuess::Free(values) => {
            if values.len() != n {
                return Err(ConductionError::FieldLength {
                    field: "initial free temperature",
                    expected: n,
                    found: values.len(),
                });
            }
            for &v in values {
                crate::require_finite("initial temperature", v)?;
            }
            Ok(values.clone())
        }
        InitialGuess::DirichletMean => {
            let fixed = dofs.fixed();
            let preferred = if fixed.is_empty() {
                None
            } else {
                let sum: f64 = fixed.iter().map(|&v| dofs.prescribed()[v]).sum();
                Some(sum / fixed.len() as f64)
            };
            let guess_in_span = |span| match span {
                TemperatureSpan::Sampled { low, high } => {
                    preferred.map_or_else(|| f64::midpoint(low, high), |t| t.clamp(low, high))
                }
                TemperatureSpan::Unbounded => preferred.unwrap_or(0.0),
            };
            if problem.element_materials.is_none()
                && problem.boundary.surface_heat_conduction().is_empty()
            {
                let span = problem.material.temperature_span();
                if matches!(span, TemperatureSpan::Sampled { low, high } if low > high) {
                    return Err(ConductionError::Conductivity {
                        what: "principal conductivity components have disjoint temperature spans"
                            .to_string(),
                    });
                }
                return Ok(vec![guess_in_span(span); n]);
            }

            // A shared P1 vertex belongs to every incident material. Initialize
            // inside their intersection, never from the unused uniform fallback.
            // Distinct regions may have different intervals without requiring a
            // single global temperature supported by all of them.
            let mut spans = vec![TemperatureSpan::Unbounded; problem.mesh.vertex_count()];
            for (element, tet) in problem.mesh.complex().tets.iter().enumerate() {
                let material_span = match problem.element_materials {
                    Some(materials) => materials.model_for(element)?.temperature_span(),
                    None => problem.material.temperature_span(),
                };
                for &vertex in tet {
                    let vertex = vertex as usize;
                    let span = spans[vertex].intersect(material_span);
                    if matches!(span, TemperatureSpan::Sampled { low, high } if low > high) {
                        return Err(ConductionError::MaterialAssignment {
                            what: format!(
                                "incident conductivity materials have disjoint temperature spans at vertex {vertex}"
                            ),
                            fix: "use material data with common temperature support at shared vertices, or separate the traces with a declared contact interface".to_string(),
                        });
                    }
                    spans[vertex] = span;
                }
            }
            // Film support is local to its original trace, just like each
            // incident bulk law. A constant bulk must not seed a sampled film
            // with an unsupported default of zero kelvin.
            for sheet in problem.boundary.surface_heat_conduction() {
                for vertex in problem.mesh.boundary()[sheet.boundary_face()].vertices {
                    let span = spans[vertex as usize].intersect(sheet.temperature_span());
                    if matches!(span, TemperatureSpan::Sampled { low, high } if low > high) {
                        return Err(ConductionError::Conductivity {
                            what:
                                "incident bulk and film sources have disjoint temperature support"
                                    .into(),
                        });
                    }
                    spans[vertex as usize] = span;
                }
            }
            Ok(dofs
                .free()
                .iter()
                .map(|&v| guess_in_span(spans[v]))
                .collect())
        }
    }
}

/// Per-region Robin accumulators, kept beside the running whole-domain
/// total rather than replacing it: re-deriving `robin_out_w` as a sum of
/// these parts would change its last bits for no gain.
#[derive(Debug, Clone, Copy, Default)]
struct RobinAccumulator {
    faces: usize,
    area: f64,
    h_area: f64,
    wall_area: f64,
    ref_area: f64,
    heat: f64,
}

/// Project the per-region accumulators onto report rows, in region
/// declaration order, skipping regions that own no boundary face.
fn robin_region_fluxes(
    boundary: &ThermalBoundary,
    accumulators: &[RobinAccumulator],
) -> Vec<RobinFlux> {
    boundary
        .region_names()
        .iter()
        .zip(accumulators.iter())
        .filter(|(_, acc)| acc.faces > 0)
        .map(|(name, acc)| {
            // A region whose faces all have zero area is a degenerate
            // mesh, not a division to perform blindly.
            let inv_area = if acc.area > 0.0 { 1.0 / acc.area } else { 0.0 };
            RobinFlux {
                region: name.clone(),
                faces: acc.faces,
                area_m2: acc.area,
                mean_htc_w_per_m2_k: acc.h_area * inv_area,
                mean_wall_temperature_k: acc.wall_area * inv_area,
                mean_reference_temperature_k: acc.ref_area * inv_area,
                heat_rate_w: acc.heat,
            }
        })
        .collect()
}

pub(crate) fn energy_balance(
    mesh: &ConductionMesh,
    boundary: &ThermalBoundary,
    source: &ScalarField,
    system: &AssembledSystem,
    dofs: &DofMap,
    temperature: &[f64],
) -> (EnergyBalance, Vec<RobinFlux>) {
    let mut source_w = 0.0f64;
    for (e, tet) in mesh.complex().tets.iter().enumerate() {
        let volume = mesh.element_volume(e);
        let mut acc = 0.0f64;
        for &v in tet {
            acc += source.at(v as usize);
        }
        source_w += volume * acc / 4.0;
    }

    let mut neumann_out_w = 0.0f64;
    let mut robin_out_w = 0.0f64;
    let mut robin_regions = vec![RobinAccumulator::default(); boundary.region_names().len()];
    for (slot, face) in mesh.boundary().iter().enumerate() {
        let Some(condition) = boundary.condition_for(slot) else {
            continue;
        };
        let verts = [
            face.vertices[0] as usize,
            face.vertices[1] as usize,
            face.vertices[2] as usize,
        ];
        match condition {
            ThermalBc::Dirichlet { .. } => {}
            ThermalBc::Neumann { .. } | ThermalBc::NeumannVector { .. } => {
                let mean = condition.neumann_face_flux(face).iter().sum::<f64>() / 3.0;
                neumann_out_w = face.area.mul_add(mean, neumann_out_w);
            }
            ThermalBc::Robin { htc, t_ref } => {
                let h = verts.map(|v| htc.at(v));
                let h_bar = h.iter().sum::<f64>() / 3.0;
                let block = crate::assemble::robin_face_matrix(face.area, h);
                let delta = verts.map(|v| temperature[v] - t_ref.at(v));
                let mut heat = 0.0f64;
                for row in block {
                    for b in 0..3 {
                        heat = row[b].mul_add(delta[b], heat);
                    }
                }
                robin_out_w += heat;
                if let Some(region) = boundary.region_for(slot) {
                    let wall_bar = verts.iter().map(|&v| temperature[v]).sum::<f64>() / 3.0;
                    let ref_bar = verts.iter().map(|&v| t_ref.at(v)).sum::<f64>() / 3.0;
                    let acc = &mut robin_regions[region];
                    acc.faces += 1;
                    acc.area += face.area;
                    acc.h_area = face.area.mul_add(h_bar, acc.h_area);
                    acc.wall_area = face.area.mul_add(wall_bar, acc.wall_area);
                    acc.ref_area = face.area.mul_add(ref_bar, acc.ref_area);
                    acc.heat += heat;
                }
            }
        }
    }

    let robin_fluxes = robin_region_fluxes(boundary, &robin_regions);

    let dirichlet_in_w: f64 = if dofs.fixed().is_empty() {
        0.0
    } else {
        let r = full_residual(system, temperature);
        dofs.fixed().iter().map(|&v| r[v]).sum()
    };
    let closure_w = source_w + dirichlet_in_w - neumann_out_w - robin_out_w;
    let scale_w = source_w
        .abs()
        .max(neumann_out_w.abs())
        .max(robin_out_w.abs())
        .max(dirichlet_in_w.abs())
        .max(f64::MIN_POSITIVE);
    (
        EnergyBalance {
            source_w,
            neumann_out_w,
            robin_out_w,
            dirichlet_in_w,
            closure_w,
            scale_w,
        },
        robin_fluxes,
    )
}

/// Recover the per-element heat-flux vector `q_e = −<K(T_h)>_e ∇T_h`, W/m².
///
/// The material tensor is integrated over the P₁ temperature field, including
/// crossed source knots, so this returns the element-average physical flux.
/// P₁ gradients are element-wise constant, so this is the natural
/// (piecewise-constant, one-order-lower) flux. It is NOT a
/// flux-conserving recovery and this crate makes no superconvergence
/// claim about it.
///
/// # Errors
/// [`ConductionError::OutsideTemperatureSpan`] when any element vertex
/// leaves the material's sampled span; [`ConductionError::FieldLength`]
/// for a mis-sized field and [`ConductionError::NonFinite`] for invalid data.
pub fn element_heat_flux(
    mesh: &ConductionMesh,
    material: &ConductivityModel,
    temperature: &[f64],
) -> Result<Vec<[f64; 3]>, ConductionError> {
    if temperature.len() != mesh.vertex_count() {
        return Err(ConductionError::FieldLength {
            field: "temperature iterate",
            expected: mesh.vertex_count(),
            found: temperature.len(),
        });
    }
    let mut out = Vec::with_capacity(mesh.element_count());
    for e in 0..mesh.element_count() {
        let k = crate::assemble::checked_element_conductivity(
            None,
            mesh,
            e,
            material,
            temperature,
            false,
        )?
        .tensor;
        let grad = crate::assemble::element_gradient(mesh, e, temperature);
        let mut q = [0.0f64; 3];
        for (i, qi) in q.iter_mut().enumerate() {
            *qi = -k[i][0].mul_add(grad[0], k[i][1].mul_add(grad[1], k[i][2] * grad[2]));
        }
        out.push(q);
    }
    Ok(out)
}

/// [`element_heat_flux`] using the constitutive model assigned to each tet.
///
/// # Errors
/// Assignment validation plus [`element_heat_flux`].
pub fn element_heat_flux_assigned(
    mesh: &ConductionMesh,
    materials: &ElementMaterials,
    temperature: &[f64],
) -> Result<Vec<[f64; 3]>, ConductionError> {
    materials.validate_for(mesh)?;
    if temperature.len() != mesh.vertex_count() {
        return Err(ConductionError::FieldLength {
            field: "temperature iterate",
            expected: mesh.vertex_count(),
            found: temperature.len(),
        });
    }
    let mut out = Vec::with_capacity(mesh.element_count());
    for e in 0..mesh.element_count() {
        let material = materials.model_for(e)?;
        let k = crate::assemble::checked_element_conductivity(
            None,
            mesh,
            e,
            material,
            temperature,
            false,
        )?
        .tensor;
        let grad = crate::assemble::element_gradient(mesh, e, temperature);
        let mut q = [0.0f64; 3];
        for (i, qi) in q.iter_mut().enumerate() {
            *qi = -k[i][0].mul_add(grad[0], k[i][1].mul_add(grad[1], k[i][2] * grad[2]));
        }
        out.push(q);
    }
    Ok(out)
}

/// Solve a steady conduction problem to the configured stop rule.
///
/// # Errors
/// Every refusal [`ConductionSolver::new`] and
/// [`ConductionSolver::run`] can produce.
pub fn solve(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    config: SolveConfig,
) -> Result<ConductionSolution, ConductionError> {
    ConductionSolver::new(problem, config)?.run(cx)
}

/// Solve a steady conduction problem with matching-face contact resistance.
///
/// # Errors
/// Every refusal [`ConductionSolver::new_with_interfaces`] and
/// [`ConductionSolver::run`] can produce.
pub fn solve_with_interfaces(
    cx: &Cx<'_>,
    problem: ConductionProblem<'_>,
    interfaces: &ThermalInterfaces,
    config: SolveConfig,
) -> Result<ConductionSolution, ConductionError> {
    ConductionSolver::new_with_interfaces(problem, interfaces, config)?.run(cx)
}
