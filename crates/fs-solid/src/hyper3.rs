//! Three-dimensional finite-strain hyperelasticity on body-fitted linear
//! tetrahedra (plan §8.2): Total-Lagrangian kinematics, the fs-material
//! energy cards (exact AD first Piola–Kirchhoff stress and consistent 9x9
//! tangent), load stepping, and a globalized Newton method.
//!
//! # Discretization
//!
//! On each P1 tetrahedron the reference shape-function gradients `g_a`
//! (a = 0..4) are constant, so the deformation gradient
//! `F = I + sum_a u_a (x) g_a` is constant per element and one stress /
//! tangent evaluation is exact quadrature. With `V` the reference volume,
//!
//! ```text
//! internal force   r_(a,i)       = V sum_J P_iJ g_a,J
//! tangent          K_(a,i),(b,k) = V sum_(J,L) A_iJkL g_a,J g_b,L
//! potential        Pi(u) = sum_e V W(F_e) - f_ext . u
//! ```
//!
//! The static solve accepts DEAD (referential) nodal/body forces and, through
//! [`HyperTetProblem::solve_with_pressure`], uniform follower pressure on the
//! complete closed current boundary. [`HyperTetProblem::solve_with_face_pressures`]
//! admits an explicit pressure field, including loaded patches with zero pressure
//! elsewhere. Prescribed displacements and all loads ramp linearly over
//! `load_steps`. The original [`pressure`] owner supplies current-area forces
//! and their analytic tangent. Uniform pressure has conservative potential
//! `p (V_current - V_reference)`; face fields use residual globalization without
//! assigning a potential to their generally path-dependent work.
//! [`HyperTetProblem::solve_with_gravity`] instead samples an external
//! conservative body field on current volume quadrature positions while
//! retaining reference mass. Its analytic force derivative and potential
//! enter this same Newton and globalization owner, including with pressure.
//!
//! # Newton globalization
//!
//! Each step solves `K_ff d_f = -r_f - K_fp dp` where `dp` is the prescribed
//! increment still pending, i.e. the boundary motion enters through the
//! consistent linearization instead of a distorting jump in one element
//! layer. A trial state that inverts any element (`det F <= 0`, refused by
//! the material card) halves the step. While a prescribed increment is
//! pending the first admissible step is taken; once the boundary data are
//! fully applied an Armijo condition on the potential is enforced (or, on a
//! non-descent direction near a limit point, a decrease of the residual
//! norm). Material work uses each original law's direct potential increment,
//! accumulated in the same cell sweep as trial forces; an arbitrary material
//! energy datum does not set the Armijo tolerance. Custom laws that retain
//! endpoint subtraction retain its precision limits. Conservative pressure
//! work comes from the original pressure owner for every pressure profile.
//! Static convergence uses `||r_f|| <= relative_tolerance *
//! max(||f_int,f||, ||f_ext,f||, ||s_f||)`, with all norms restricted to free
//! equations and no pending boundary increment. The connected deformation
//! force scale is `s_i = sum_j |K_ij| |u_j - u_(3 floor(i/3) + j%3)|`.
//! It remains meaningful near stress-free rotations or thermal expansion,
//! while common translation, prescribed reactions and disconnected constrained
//! stiffness cannot loosen the equilibrium gate. An exactly zero residual
//! passes even when every force scale is zero.
//!
//! The tangent is SPD for stable states and is solved with ILU(0)-PCG; an
//! indefinite tangent (detected by a stalled CG) falls back to PMINRES with
//! an absolute-diagonal Jacobi preconditioner. The accepted linear residual
//! is the recomputed true residual.
//! Face fields use cancellable FGMRES on the complete nonsymmetric tangent,
//! with ILU(0) or absolute-diagonal preconditioning. Its true linear residual
//! and an Armijo decrease of the nonlinear residual are checked independently.
//!
//! # No-claim boundaries
//!
//! Static, isothermal, rate-independent hyperelasticity on conforming P1
//! tetrahedra (constant strain: volumetric locking for nearly incompressible
//! cards is NOT mitigated; no mixed/F-bar formulation). Face pressures are
//! prescribed in reference-face coordinates, not inferred from a fluid state.
//! No contact, no limit-point continuation (a solve that
//! passes a limit point refuses or must be driven by displacement), no
//! mesh-convergence claim from a single run. Determinism: sequential
//! assembly and solves in canonical order, bit-reproducible on one
//! ISA/toolchain profile.

use fs_exec::Cx;
use fs_material::hyper::Hyperelastic;
use fs_material::hyper::cards::FiniteStrainPotential;
use fs_material::thermochemical_gas::energy::parcel::ClosedGasParcel;
use fs_math::dd::Dd;
use fs_solver::krylov::{PminresState, StallDiagnosis};
use fs_solver::nonlinear::{FgmresState, SolverRunProgress};
use fs_solver::op::{CsrOp, LinearOp};
use fs_sparse::precond::{Ilu0, Precond, ilu0, pcg};
use fs_sparse::{Coo, Csr};

use crate::linear3::TetAssemblyBudget;

/// Current-area follower pressure for the native finite-strain geometry.
pub mod pressure;

/// Conservative body gravity sampled on the current material configuration.
pub mod gravity;

/// Immutable reference preparation for repeated finite-deformation evaluation.
pub mod prepared;

/// Original per-element stress, total strain, volume and material potential.
pub mod response;

/// Complete signed vibration spectra about the native finite-strain equilibrium.
pub mod vibration;

/// Retained multiplicative finite-strain plastic history on the native mesh.
pub mod plastic;

/// Retained finite-strain Maxwell histories on the same native equilibrium solver.
pub mod visco;

/// Taylor–Hood finite-strain solids with an independent continuous pressure field.
pub mod mixed;

/// Prepared, dimensionless dead-load paths through three-dimensional limit points.
pub mod continuation;

/// Newton / load-stepping controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyperTetSettings {
    /// Equal load increments from zero to the full load.
    pub load_steps: usize,
    /// Newton iterations allowed per load step.
    pub max_newton_iterations: usize,
    /// Relative force-residual gate (see module docs), strictly in (0, 1).
    pub relative_tolerance: f64,
    /// Step halvings allowed per Newton iteration.
    pub max_backtracks: usize,
    /// Relative residual required of each linear solve, strictly in (0, 1).
    pub linear_tolerance: f64,
    /// Iteration cap of each linear solve.
    pub max_linear_iterations: usize,
}

impl Default for HyperTetSettings {
    fn default() -> Self {
        Self {
            load_steps: 1,
            max_newton_iterations: 40,
            relative_tolerance: 1e-10,
            max_backtracks: 30,
            linear_tolerance: 1e-12,
            max_linear_iterations: 20_000,
        }
    }
}

/// Uniform or per-element finite-strain potentials in connectivity order.
///
/// A field may borrow native laws or complete source-bound laws. Each element
/// uses its own law for every trial energy, stress and tangent; coefficients
/// remain fixed over the load path and are never homogenized by the solver.
#[derive(Debug)]
pub enum HyperelasticLawField<'a, L: FiniteStrainPotential = Hyperelastic> {
    /// One law shared by every tetrahedron.
    Uniform(&'a L),
    /// Exactly one law for each tetrahedron.
    PerElement(&'a [L]),
}

impl<L: FiniteStrainPotential> Copy for HyperelasticLawField<'_, L> {}
impl<L: FiniteStrainPotential> Clone for HyperelasticLawField<'_, L> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<L: FiniteStrainPotential> HyperelasticLawField<'_, L> {
    fn validate_count(&self, expected: usize) -> Result<(), HyperTetError> {
        if let Self::PerElement(laws) = self
            && laws.len() != expected
        {
            return Err(HyperTetError::LawCountMismatch {
                expected,
                got: laws.len(),
            });
        }
        Ok(())
    }

    fn at(&self, element: usize) -> &L {
        match self {
            Self::Uniform(law) => law,
            Self::PerElement(laws) => &laws[element],
        }
    }
}

/// A static finite-strain problem on a tetrahedral mesh.
#[derive(Debug)]
pub struct HyperTetProblem<'a, L: FiniteStrainPotential = Hyperelastic> {
    /// Reference vertex coordinates, m.
    pub nodes_m: &'a [[f64; 3]],
    /// Four vertex indices per conforming tetrahedron.
    pub tetrahedra: &'a [[usize; 4]],
    /// Uniform or per-element native or source-bound finite-strain potentials.
    pub material: HyperelasticLawField<'a, L>,
    /// Prescribed displacements at full load: (`3 node + component`, m).
    pub prescribed_m: &'a [(usize, f64)],
    /// Dead nodal forces at full load: (`3 node + component`, N).
    pub nodal_forces_n: &'a [(usize, f64)],
    /// Dead body force per reference volume at full load, N/m^3.
    pub body_force_n_m3: [f64; 3],
    /// Size and element-quality envelope.
    pub budget: TetAssemblyBudget,
    /// Newton controls.
    pub settings: HyperTetSettings,
}

impl<L: FiniteStrainPotential> Copy for HyperTetProblem<'_, L> {}
impl<L: FiniteStrainPotential> Clone for HyperTetProblem<'_, L> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Evidence of one load step.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperLoadStep {
    /// Load factor in `(0, 1]`.
    pub load_factor: f64,
    /// Relative residual after each Newton iteration (first entry: before
    /// the first update).
    pub residual_history: Vec<f64>,
    /// Total step halvings.
    pub backtracks: usize,
    /// Total linear-solver iterations.
    pub linear_iterations: usize,
    /// Linear solves that fell back to PMINRES (indefinite tangent).
    pub indefinite_fallbacks: usize,
}

/// Converged finite-strain state.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperTetSolution {
    /// Nodal displacements, m.
    pub displacement_m: Vec<[f64; 3]>,
    /// Reaction forces at the prescribed DOFs (internal minus external), N,
    /// in the order of `prescribed_m`.
    pub reactions_n: Vec<(usize, f64)>,
    /// Material potential `sum V W(F)`, J.
    ///
    /// This is stored strain energy for a hyperelastic law. A frozen inelastic
    /// adapter supplies its reduced incremental potential instead; obtain
    /// physical stored energy and dissipation from that adapter's owner.
    pub strain_energy_j: f64,
    /// Smallest element `det F` in the converged state.
    pub min_det_f: f64,
    /// Per-load-step evidence.
    pub steps: Vec<HyperLoadStep>,
}

/// Joint equilibrium of the original solid and its ordered sealed gas stores.
#[derive(Debug)]
pub struct HyperTetCavitiesSolution<G = ClosedGasParcel> {
    /// Converged displacement, material potential and full support reactions.
    pub solid: HyperTetSolution,
    /// Accepted gas loads in the same order as the input cavity bindings.
    ///
    /// These are the actual source states used to admit the final equilibrium,
    /// including each gas inventory, volume, pressure, potential and tangent.
    /// Returning them does not repeat a thermodynamic solve. An empty input
    /// produces an empty vector and the native non-cavity solid result.
    pub cavities: Vec<pressure::cavity::TetCavityGasLoad<G>>,
}

/// Structured refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum HyperTetError {
    /// Inconsistent, out-of-budget, or non-finite input.
    InvalidInput {
        /// What was refused.
        what: String,
    },
    /// A per-element law field does not cover exactly the mesh connectivity.
    LawCountMismatch {
        /// Number of tetrahedra.
        expected: usize,
        /// Number of supplied laws.
        got: usize,
    },
    /// A reference tetrahedron is degenerate or inverted.
    DegenerateElement {
        /// Element index.
        element: usize,
        /// `det(J) / h_max^3` of the reference element.
        scaled_jacobian: f64,
    },
    /// The material refused the state of an element (in the converged or
    /// starting state; trial states are absorbed by step halving).
    MaterialRefused {
        /// Element index.
        element: usize,
        /// The card's message.
        what: String,
    },
    /// Newton did not reach the gate. Repair: more load steps.
    NewtonStalled {
        /// Load factor of the failing step.
        load_factor: f64,
        /// Relative residual history of that step.
        history: Vec<f64>,
    },
    /// A linear solve missed its recomputed residual gate.
    LinearSolveFailed {
        /// Load factor of the failing step.
        load_factor: f64,
        /// Recomputed relative residual reached.
        relative_residual: f64,
    },
    /// The context was cancelled.
    Cancelled,
}

impl core::fmt::Display for HyperTetError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput { what } => write!(f, "FS-SOLID-HYPER3-INPUT: {what}"),
            Self::LawCountMismatch { expected, got } => write!(
                f,
                "FS-SOLID-HYPER3-MATERIAL-FIELD: expected {expected} laws, got {got}"
            ),
            Self::DegenerateElement {
                element,
                scaled_jacobian,
            } => write!(
                f,
                "FS-SOLID-HYPER3-DEGENERATE: element {element} scaled Jacobian {scaled_jacobian:e}"
            ),
            Self::MaterialRefused { element, what } => {
                write!(f, "FS-SOLID-HYPER3-MATERIAL: element {element}: {what}")
            }
            Self::NewtonStalled {
                load_factor,
                history,
            } => write!(
                f,
                "FS-SOLID-HYPER3-NEWTON: load factor {load_factor} stalled after {} iterations (last relative residual {:e}); add load steps",
                history.len(),
                history.last().copied().unwrap_or(f64::NAN)
            ),
            Self::LinearSolveFailed {
                load_factor,
                relative_residual,
            } => write!(
                f,
                "FS-SOLID-HYPER3-LINEAR: load factor {load_factor}: linear residual {relative_residual:e}"
            ),
            Self::Cancelled => write!(f, "FS-SOLID-HYPER3-CANCELLED"),
        }
    }
}

impl std::error::Error for HyperTetError {}

/// Reference geometry of one element.
#[derive(Debug, Clone, Copy)]
struct Element {
    nodes: [usize; 4],
    gradients: [[f64; 3]; 4],
    volume: f64,
}

/// Per-element state for one displacement field.
struct Evaluated {
    internal: Vec<f64>,
    energy: f64,
    /// Present only for a trial paired with an already admitted configuration.
    energy_change: Option<Dd>,
    min_det_f: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |s, (x, y)| x.mul_add(*y, s))
}

fn norm(a: &[f64]) -> f64 {
    // Squaring dimensional forces directly can underflow to a false zero or
    // overflow even when their norm is representable. Preserve nonfinite input
    // as a refused norm rather than letting f64::max ignore a NaN.
    let scale = a.iter().fold(0.0_f64, |scale, &value| {
        if value.is_finite() {
            scale.max(value.abs())
        } else {
            f64::INFINITY
        }
    });
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let squared = a.iter().fold(0.0, |sum, &value| {
        let normalized = value / scale;
        normalized.mul_add(normalized, sum)
    });
    scale * fs_math::det::sqrt(squared)
}

fn checkpoint(cx: &Cx<'_>) -> Result<(), HyperTetError> {
    cx.checkpoint().map_err(|_| HyperTetError::Cancelled)
}

fn inertia_error(error: crate::inertia::InertiaError) -> HyperTetError {
    match error {
        crate::inertia::InertiaError::InvalidInput { what } => HyperTetError::InvalidInput { what },
        crate::inertia::InertiaError::Cancelled => HyperTetError::Cancelled,
    }
}

fn free_force_norm(force: &[f64], free: &[usize]) -> f64 {
    free.iter()
        .fold(0.0_f64, |value, &dof| value.hypot(force[dof]))
}

/// Force normalization on the actual unconstrained equations.
///
/// Each free row uses only displacement differences of its coupled nodes.
/// Prescribed reactions and unrelated stiff regions must not hide a free
/// force imbalance; a common translation must not create a deformation scale.
fn static_force_scale(
    tangent: &Csr,
    displacement: &[f64],
    internal: &[f64],
    external: &[f64],
    free: &[usize],
    cx: &Cx<'_>,
) -> Result<f64, HyperTetError> {
    let mut deformation_norm = 0.0_f64;
    for (row, &dof) in free.iter().enumerate() {
        if row % 256 == 0 {
            checkpoint(cx)?;
        }
        let origin = 3 * (dof / 3);
        let (columns, coefficients) = tangent.row(dof);
        let mut row_scale = 0.0;
        for (&column, &coefficient) in columns.iter().zip(coefficients) {
            if coefficient != 0.0 {
                let difference = displacement[column] - displacement[origin + column % 3];
                row_scale = coefficient.abs().mul_add(difference.abs(), row_scale);
            }
        }
        if !row_scale.is_finite() {
            return Err(HyperTetError::InvalidInput {
                what: "connected deformation force scale is not representable".into(),
            });
        }
        deformation_norm = deformation_norm.hypot(row_scale);
    }
    let scales = [
        free_force_norm(internal, free),
        free_force_norm(external, free),
        deformation_norm,
    ];
    if scales.iter().any(|value| !value.is_finite()) {
        return Err(HyperTetError::InvalidInput {
            what: "free force equilibrium normalization is not representable".into(),
        });
    }
    Ok(scales.into_iter().fold(0.0, f64::max))
}

/// `(a, b, c) -> (a x b) . c`.
fn triple(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    (a[1] * b[2] - a[2] * b[1]) * c[0]
        + (a[2] * b[0] - a[0] * b[2]) * c[1]
        + (a[0] * b[1] - a[1] * b[0]) * c[2]
}

impl<L: FiniteStrainPotential> HyperTetProblem<'_, L> {
    fn validate(&self) -> Result<Vec<Element>, HyperTetError> {
        self.validate_inputs()?;
        self.reference_elements()
    }

    fn validate_inputs(&self) -> Result<(), HyperTetError> {
        let invalid = |what: String| Err(HyperTetError::InvalidInput { what });
        let n = self.nodes_m.len();
        if n == 0 || self.tetrahedra.is_empty() {
            return invalid("empty mesh".into());
        }
        self.material.validate_count(self.tetrahedra.len())?;
        if n > self.budget.maximum_nodes || self.tetrahedra.len() > self.budget.maximum_tetrahedra {
            return invalid(format!(
                "{n} nodes / {} tetrahedra exceed the budget {:?}",
                self.tetrahedra.len(),
                self.budget
            ));
        }
        if self.nodes_m.iter().flatten().any(|v| !v.is_finite()) {
            return invalid("non-finite node coordinate".into());
        }
        let s = self.settings;
        if s.load_steps == 0
            || s.max_newton_iterations == 0
            || s.max_linear_iterations == 0
            || !(s.relative_tolerance.is_finite()
                && s.relative_tolerance > 0.0
                && s.relative_tolerance < 1.0)
            || !(s.linear_tolerance.is_finite()
                && s.linear_tolerance > 0.0
                && s.linear_tolerance < 1.0)
        {
            return invalid(format!("inadmissible settings {s:?}"));
        }
        let dofs = 3 * n;
        let mut prescribed = vec![false; dofs];
        for &(dof, value) in self.prescribed_m {
            if dof >= dofs || !value.is_finite() || prescribed[dof] {
                return invalid(format!(
                    "prescribed DOF {dof} = {value} is out of range, non-finite, or repeated"
                ));
            }
            prescribed[dof] = true;
        }
        for &(dof, value) in self.nodal_forces_n {
            if dof >= dofs || !value.is_finite() {
                return invalid(format!(
                    "nodal force on DOF {dof} = {value} is out of range or non-finite"
                ));
            }
        }
        if self.body_force_n_m3.iter().any(|v| !v.is_finite()) {
            return invalid("non-finite body force".into());
        }
        let free = dofs - self.prescribed_m.len();
        if free > self.budget.maximum_free_dofs {
            return invalid(format!("{free} free DOFs exceed the budget"));
        }
        Ok(())
    }

    fn reference_elements(&self) -> Result<Vec<Element>, HyperTetError> {
        let invalid = |what: String| Err(HyperTetError::InvalidInput { what });
        let n = self.nodes_m.len();
        let mut elements = Vec::with_capacity(self.tetrahedra.len());
        for (element, tet) in self.tetrahedra.iter().enumerate() {
            if tet.iter().any(|&v| v >= n) {
                return invalid(format!("element {element} names a missing vertex"));
            }
            let x = tet.map(|v| self.nodes_m[v]);
            let e = |k: usize| [x[k][0] - x[0][0], x[k][1] - x[0][1], x[k][2] - x[0][2]];
            let (e1, e2, e3) = (e(1), e(2), e(3));
            let det = triple(e1, e2, e3);
            let mut h_max = 0.0f64;
            for a in 0..4 {
                for b in a + 1..4 {
                    let d = [x[b][0] - x[a][0], x[b][1] - x[a][1], x[b][2] - x[a][2]];
                    h_max = h_max.max(fs_math::det::sqrt(dot(&d, &d)));
                }
            }
            let scaled = det / (h_max * h_max * h_max);
            if !(scaled.is_finite() && scaled >= self.budget.minimum_scaled_jacobian) {
                return Err(HyperTetError::DegenerateElement {
                    element,
                    scaled_jacobian: scaled,
                });
            }
            // Rows of D^-1 (D = [e1 e2 e3] as columns) are the gradients of
            // the barycentric coordinates of vertices 1..3.
            let cross = |a: [f64; 3], b: [f64; 3]| {
                [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]
            };
            let g1 = cross(e2, e3).map(|v| v / det);
            let g2 = cross(e3, e1).map(|v| v / det);
            let g3 = cross(e1, e2).map(|v| v / det);
            let g0 = [0, 1, 2].map(|k| -(g1[k] + g2[k] + g3[k]));
            elements.push(Element {
                nodes: *tet,
                gradients: [g0, g1, g2, g3],
                volume: det / 6.0,
            });
        }
        Ok(elements)
    }

    // Geometry admission belongs to this owner even when a material adapter
    // evaluates an elastic gradient relative to another stress-free state.
    fn deformation_jacobian(f: &[f64; 9]) -> Result<f64, String> {
        let j = f[0] * (f[4] * f[8] - f[5] * f[7]) - f[1] * (f[3] * f[8] - f[5] * f[6])
            + f[2] * (f[3] * f[7] - f[4] * f[6]);
        if f.iter().any(|value| !value.is_finite()) || !j.is_finite() || j <= 0.0 {
            Err(format!(
                "total deformation has nonpositive or nonfinite det F = {j}"
            ))
        } else {
            Ok(j)
        }
    }

    fn deformation_gradient(element: &Element, u: &[f64]) -> [f64; 9] {
        Self::deformation_gradient_with(element, |node| {
            [u[3 * node], u[3 * node + 1], u[3 * node + 2]]
        })
    }

    fn deformation_gradient_with(
        element: &Element,
        mut displacement_at_node: impl FnMut(usize) -> [f64; 3],
    ) -> [f64; 9] {
        let mut f = [0.0; 9];
        let first = displacement_at_node(element.nodes[0]);
        // Partition of unity removes the common displacement. Form relative
        // motion first so a large rigid translation cannot create strain.
        for (a, &node) in element.nodes.iter().enumerate().skip(1) {
            let displacement = displacement_at_node(node);
            for i in 0..3 {
                let ui = displacement[i] - first[i];
                for j in 0..3 {
                    f[3 * i + j] = ui.mul_add(element.gradients[a][j], f[3 * i + j]);
                }
            }
        }
        // Sum Grad(u) before adding I. Individually sub-ulp diagonal terms
        // can have a representable sum; accumulating into unity erases them
        // before the original material ever sees the deformation.
        for i in 0..3 {
            f[3 * i + i] += 1.0;
        }
        f
    }

    /// Internal force (all DOFs), material potential, and optionally its direct
    /// change from an already admitted configuration. The paired evaluation
    /// adds no force/tangent storage or second mesh sweep.
    /// `Err(element)` when the card refuses a state or its own increment.
    fn evaluate(
        &self,
        elements: &[Element],
        u: &[f64],
        before: Option<&[f64]>,
        cx: &Cx<'_>,
    ) -> Result<Result<Evaluated, (usize, String)>, HyperTetError> {
        let mut internal = vec![0.0f64; u.len()];
        let mut energy = 0.0f64;
        let mut energy_change = before.map(|_| Dd::ZERO);
        let mut min_det_f = f64::INFINITY;
        for (index, element) in elements.iter().enumerate() {
            if index % 4096 == 0 {
                checkpoint(cx)?;
            }
            let f = Self::deformation_gradient(element, u);
            let j = match Self::deformation_jacobian(&f) {
                Ok(j) => j,
                Err(what) => return Ok(Err((index, what))),
            };
            min_det_f = min_det_f.min(j);
            let material = self.material.at(index);
            let (p, w) = match material.stress_and_potential(&f) {
                Ok(response) => response,
                Err(error) => return Ok(Err((index, error.to_string()))),
            };
            if !w.is_finite() {
                return Ok(Err((
                    index,
                    format!("non-finite material potential at det F = {j}"),
                )));
            }
            energy = element.volume.mul_add(w, energy);
            if let Some(before) = before {
                let f_before = Self::deformation_gradient(element, before);
                let change = material.energy_density_increment(&f_before, &f);
                let sum = energy_change.as_mut().expect("paired material evaluation");
                *sum = *sum + Dd::from_f64(element.volume) * Dd::from_f64(change);
                if !change.is_finite() || !sum.to_f64().is_finite() {
                    return Ok(Err((
                        index,
                        "non-finite original material potential increment".into(),
                    )));
                }
            }
            for (a, &node) in element.nodes.iter().enumerate() {
                for i in 0..3 {
                    let mut s = 0.0;
                    for jj in 0..3 {
                        s = p[3 * i + jj].mul_add(element.gradients[a][jj], s);
                    }
                    internal[3 * node + i] = element.volume.mul_add(s, internal[3 * node + i]);
                }
            }
        }
        Ok(Ok(Evaluated {
            internal,
            energy,
            energy_change,
            min_det_f,
        }))
    }

    // The assembled and matrix-free paths retain the SAME original law and
    // total-reference kinematics, including any held material-history adapter.
    fn element_tangent(
        &self,
        index: usize,
        element: &Element,
        u: &[f64],
    ) -> Result<[[f64; 9]; 9], String> {
        let f = Self::deformation_gradient(element, u);
        Self::deformation_jacobian(&f)?;
        let tangent = self
            .material
            .at(index)
            .consistent_tangent(&f)
            .map_err(|error| error.to_string())?;
        if tangent.iter().flatten().any(|value| !value.is_finite()) {
            return Err("original material tangent is not finite".into());
        }
        Ok(tangent)
    }

    fn tangent(
        &self,
        elements: &[Element],
        u: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Result<Csr, (usize, String)>, HyperTetError> {
        let dofs = u.len();
        let mut coo = Coo::new(dofs, dofs);
        for (index, element) in elements.iter().enumerate() {
            if index % 4096 == 0 {
                checkpoint(cx)?;
            }
            let a4 = match self.element_tangent(index, element, u) {
                Ok(a4) => a4,
                Err(what) => return Ok(Err((index, what))),
            };
            let g = &element.gradients;
            for a in 0..4 {
                for i in 0..3 {
                    let row = 3 * element.nodes[a] + i;
                    for b in 0..4 {
                        for k in 0..3 {
                            let mut s = 0.0;
                            for jj in 0..3 {
                                for l in 0..3 {
                                    s = (a4[3 * i + jj][3 * k + l] * g[a][jj]).mul_add(g[b][l], s);
                                }
                            }
                            coo.push(row, 3 * element.nodes[b] + k, element.volume * s);
                        }
                    }
                }
            }
        }
        Ok(Ok(coo.assemble()))
    }

    fn external(&self, elements: &[Element], load: f64) -> Vec<f64> {
        let mut f = vec![0.0f64; 3 * self.nodes_m.len()];
        for &(dof, value) in self.nodal_forces_n {
            f[dof] += load * value;
        }
        if self.body_force_n_m3.iter().any(|&b| b != 0.0) {
            for element in elements {
                for &node in &element.nodes {
                    for i in 0..3 {
                        f[3 * node + i] += load * self.body_force_n_m3[i] * element.volume / 4.0;
                    }
                }
            }
        }
        f
    }

    /// Internal force vector `sum_e V P : grad N` over all DOFs (node-major
    /// xyz) at a full displacement field — the exact gradient of the stored
    /// energy, exposed for verification.
    ///
    /// # Errors
    /// Input/budget refusals, [`HyperTetError::MaterialRefused`].
    pub fn internal_force(
        &self,
        displacement_m: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Vec<f64>, HyperTetError> {
        let elements = self.validate()?;
        self.check_len(displacement_m)?;
        match self.evaluate(&elements, displacement_m, None, cx)? {
            Ok(evaluated) => Ok(evaluated.internal),
            Err((element, what)) => Err(HyperTetError::MaterialRefused { element, what }),
        }
    }

    /// Assembled consistent tangent over all DOFs at a full displacement
    /// field, exposed for verification.
    ///
    /// # Errors
    /// Input/budget refusals, [`HyperTetError::MaterialRefused`].
    pub fn tangent_matrix(
        &self,
        displacement_m: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Csr, HyperTetError> {
        let elements = self.validate()?;
        self.check_len(displacement_m)?;
        match self.tangent(&elements, displacement_m, cx)? {
            Ok(k) => Ok(k),
            Err((element, what)) => Err(HyperTetError::MaterialRefused { element, what }),
        }
    }

    /// Assemble the full consistent mass in the undeformed reference mesh.
    ///
    /// Each entry is a reference density, kg/m^3, in tetrahedron order. This
    /// delegates to the same P1 mass kernel as small-strain elasticity. Retain
    /// this matrix throughout a material motion: using deformed volume with
    /// fixed reference density would create or destroy mass.
    ///
    /// # Errors
    /// Invalid mesh, density, budget, unrepresentable mass, or cancellation.
    pub fn reference_mass_matrix(
        &self,
        reference_density_kg_m3: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Csr, HyperTetError> {
        checkpoint(cx)?;
        let elements = self.validate()?;
        if reference_density_kg_m3.len() != elements.len()
            || reference_density_kg_m3
                .iter()
                .any(|rho| !rho.is_finite() || *rho <= 0.0)
        {
            return Err(HyperTetError::InvalidInput {
                what: "one finite positive reference density is required per tetrahedron".into(),
            });
        }
        let dofs = 3 * self.nodes_m.len();
        let mut coo = Coo::new(dofs, dofs);
        for (index, (element, density)) in elements.iter().zip(reference_density_kg_m3).enumerate()
        {
            if index % 4096 == 0 {
                checkpoint(cx)?;
            }
            let scale = density * element.volume / 20.0;
            if !scale.is_finite() || scale <= 0.0 {
                return Err(HyperTetError::InvalidInput {
                    what: format!("element {index}: reference mass is not representable"),
                });
            }
            let local = crate::linear3::p1_tet_consistent_mass(element.volume, *density);
            for (a, &node_a) in element.nodes.iter().enumerate() {
                for (b, &node_b) in element.nodes.iter().enumerate() {
                    for component in 0..3 {
                        coo.push(
                            3 * node_a + component,
                            3 * node_b + component,
                            local[3 * a + component][3 * b + component],
                        );
                    }
                }
            }
        }
        let mass = coo.assemble();
        for row in 0..dofs {
            if row % 4096 == 0 {
                checkpoint(cx)?;
            }
            if mass.row(row).1.iter().any(|value| !value.is_finite()) {
                return Err(HyperTetError::InvalidInput {
                    what: "assembled reference mass is not finite".into(),
                });
            }
        }
        checkpoint(cx)?;
        Ok(mass)
    }

    /// Assemble the full consistent mass for a positive P1 reference density.
    ///
    /// Supply one density [kg/m³] per original mesh node. The shared inertia
    /// kernel integrates `rho * N_a * N_b` exactly, preserving the density's
    /// first and second moments instead of replacing it by a cell mean.
    /// Supported DOFs remain in this full matrix. The constitutive law still
    /// owns elastic response; the supplied density owns the original inventory.
    /// Retain this matrix through deformation: a current-density or current-
    /// volume substitution would change the mass of the closed specimen.
    ///
    /// # Errors
    /// Invalid mesh, density, budget, unrepresentable mass, an unreferenced
    /// node, or cancellation. No partial matrix is returned.
    pub fn reference_mass_matrix_with_nodal_density(
        &self,
        reference_nodal_density_kg_m3: &[f64],
        cx: &Cx<'_>,
    ) -> Result<Csr, HyperTetError> {
        checkpoint(cx)?;
        let elements = self.validate()?;
        if reference_nodal_density_kg_m3.len() != self.nodes_m.len() {
            return Err(HyperTetError::InvalidInput {
                what: "one finite positive reference density is required per node".into(),
            });
        }
        for (node, &density) in reference_nodal_density_kg_m3.iter().enumerate() {
            if node % 256 == 0 {
                checkpoint(cx)?;
            }
            if !density.is_finite() || density <= 0.0 {
                return Err(HyperTetError::InvalidInput {
                    what: "nodal reference densities must be finite and positive".into(),
                });
            }
        }
        let dofs = 3 * self.nodes_m.len();
        let mut coo = Coo::new(dofs, dofs);
        let mut total_mass_kg = 0.0;
        for element in &elements {
            checkpoint(cx)?;
            let local = crate::inertia::p1_tet_nodal_mass(
                element.volume,
                element
                    .nodes
                    .map(|node| reference_nodal_density_kg_m3[node]),
            )
            .map_err(inertia_error)?;
            total_mass_kg += local.mass_kg;
            if !total_mass_kg.is_finite() {
                return Err(HyperTetError::InvalidInput {
                    what: "total reference mass is not representable".into(),
                });
            }
            for (a, &node_a) in element.nodes.iter().enumerate() {
                for (b, &node_b) in element.nodes.iter().enumerate() {
                    for component in 0..3 {
                        coo.push(
                            3 * node_a + component,
                            3 * node_b + component,
                            local.coefficients[a][b],
                        );
                    }
                }
            }
        }
        let mass = coo.assemble();
        for row in 0..dofs {
            if row % 256 == 0 {
                checkpoint(cx)?;
            }
            if mass.get(row, row) <= 0.0 || mass.row(row).1.iter().any(|value| !value.is_finite()) {
                return Err(HyperTetError::InvalidInput {
                    what: "every node requires finite positive reference inertia".into(),
                });
            }
        }
        checkpoint(cx)?;
        Ok(mass)
    }

    /// Full dead-load vector at unit load, N, on the reference mesh.
    ///
    /// # Errors
    /// Invalid mesh, load, budget, accumulation overflow, or cancellation.
    pub fn external_force_n(&self, cx: &Cx<'_>) -> Result<Vec<f64>, HyperTetError> {
        checkpoint(cx)?;
        let elements = self.validate()?;
        let force = self.external(&elements, 1.0);
        checkpoint(cx)?;
        if force.iter().any(|value| !value.is_finite()) {
            return Err(HyperTetError::InvalidInput {
                what: "assembled dead force is not finite".into(),
            });
        }
        Ok(force)
    }

    /// Material potential, J, evaluated by the same material law and
    /// deformation gradient as the native force and tangent.
    ///
    /// The material's deformation domain is admitted before energy is returned.
    /// This equals stored strain energy for a hyperelastic material. A frozen
    /// inelastic adapter supplies its incremental potential; its original
    /// material owner reports physical storage and dissipation separately.
    ///
    /// # Errors
    /// Invalid input/budget, material-domain refusal, overflow, or cancellation.
    pub fn stored_energy_j(
        &self,
        displacement_m: &[f64],
        cx: &Cx<'_>,
    ) -> Result<f64, HyperTetError> {
        checkpoint(cx)?;
        let elements = self.validate()?;
        self.check_len(displacement_m)?;
        let evaluated = self
            .evaluate(&elements, displacement_m, None, cx)?
            .map_err(|(element, what)| HyperTetError::MaterialRefused { element, what })?;
        if !evaluated.energy.is_finite()
            || evaluated.internal.iter().any(|value| !value.is_finite())
        {
            return Err(HyperTetError::InvalidInput {
                what: "stored energy or internal force is not finite".into(),
            });
        }
        checkpoint(cx)?;
        Ok(evaluated.energy)
    }

    fn check_len(&self, u: &[f64]) -> Result<(), HyperTetError> {
        if u.len() == 3 * self.nodes_m.len() && u.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(HyperTetError::InvalidInput {
                what: "displacement must hold 3 finite values per node".into(),
            })
        }
    }

    /// Solve dead referential loads by load stepping and globalized Newton.
    ///
    /// # Errors
    /// See [`HyperTetError`].
    pub fn solve(&self, cx: &Cx<'_>) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_loaded(None, None, cx)
    }

    /// Solve one absolute dead-load endpoint from an existing displacement.
    ///
    /// The supplied displacement is the initial Newton iterate. The prescribed
    /// values and forces remain the full endpoint data; they are never ramped
    /// again from the reference state. Inelastic adapters must hold accepted
    /// material history fixed throughout this solve and commit it separately.
    ///
    /// # Errors
    /// Requires exactly one load step, finite displacement of the mesh's size,
    /// and the same material, geometry and equilibrium gates as [`Self::solve`].
    pub fn solve_from(
        &self,
        displacement_m: &[f64],
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_loaded_from(Some(displacement_m), None, None, None, None, cx)
    }

    /// Solve dead loads together with uniform current-area follower pressure.
    ///
    /// Positive differential pressure acts inward on the complete closed
    /// boundary; negative pressure prescribes outward traction. Pressure ramps
    /// with the dead loads and prescribed displacements. Every Newton and
    /// backtracking state uses its actual surface normals/areas, the analytic
    /// pressure tangent, and increments of the potential `p (V - V_reference)`.
    /// Reactions include pressure forces on prescribed coordinates.
    ///
    /// The surface must bind this exact reference mesh. This method does not
    /// infer a fluid equation of state, admit an open pressure patch, or follow
    /// an equilibrium branch through a limit point.
    ///
    /// # Errors
    /// Nonfinite pressure, a mismatched reference surface, or [`HyperTetError`].
    pub fn solve_with_pressure(
        &self,
        surface: &pressure::ClosedTetPressureSurface,
        pressure_pa: f64,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        checkpoint(cx)?;
        if !pressure_pa.is_finite() || !surface.matches_reference(self.nodes_m, self.tetrahedra) {
            return Err(HyperTetError::InvalidInput {
                what: "finite pressure and the exact reference pressure surface are required"
                    .into(),
            });
        }
        self.solve_loaded(
            (pressure_pa != 0.0).then_some((surface, pressure::TetPressure::Uniform(pressure_pa))),
            None,
            cx,
        )
    }

    /// Solve dead loads and a current-area pressure field on exterior faces.
    ///
    /// Values are signed Pa in the exact canonical order of `surface.faces()`;
    /// positive pressure compresses and zero selects an unloaded face. Every
    /// value ramps with the load factor. Current face geometry, full follower
    /// tangent and support reactions use the original pressure owner.
    ///
    /// An open loaded patch generally has a nonsymmetric tangent and no scalar
    /// potential. This path therefore uses FGMRES and residual globalization,
    /// without treating the pressure work as stored energy. An all-zero field
    /// follows the original dead-load solve exactly.
    ///
    /// # Errors
    /// Incomplete/nonfinite pressures, a mismatched reference surface, or
    /// [`HyperTetError`]. No equilibrium branch or structural stability is
    /// guaranteed beyond the reported force residual.
    pub fn solve_with_face_pressures(
        &self,
        surface: &pressure::ClosedTetPressureSurface,
        pressures_pa: &[f64],
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_with_pressure_field(surface, pressure::TetPressure::PerFace(pressures_pa), cx)
    }

    /// Solve dead loads and a current-area pressure field on the closed surface.
    ///
    /// Affine and planar free-surface fields are sampled at CURRENT coordinates
    /// with exact P1 wet-surface integration. Their gradient supplies physical
    /// buoyancy, and both field value and gradient ramp with the native load
    /// factor. A free surface keeps its zero plane fixed during that ramp.
    /// The consistent tangent and conservative work drive the original Newton
    /// and Armijo solve. Support reactions retain all pressure components.
    ///
    /// Uniform and per-face fields retain their existing semantics. Per-face
    /// fields use nonsymmetric residual globalization; spatial fields on the
    /// complete closed surface have a conservative volume-integral potential.
    /// At a whole face exactly on a free surface, Newton uses the declared
    /// dry-side generalized pressure tangent and the exact endpoint work.
    ///
    /// # Errors
    /// Invalid pressure data, a mismatched reference surface, or native solve
    /// errors. No equilibrium branch or structural stability is guaranteed
    /// beyond the reported force residual.
    pub fn solve_with_pressure_field(
        &self,
        surface: &pressure::ClosedTetPressureSurface,
        pressure: pressure::TetPressure<'_>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        checkpoint(cx)?;
        if !surface.matches_reference(self.nodes_m, self.tetrahedra) {
            return Err(HyperTetError::InvalidInput {
                what: "the exact reference pressure surface is required".into(),
            });
        }
        let unloaded = surface.validate_pressure(pressure, cx)?;
        self.solve_loaded((!unloaded).then_some((surface, pressure)), None, cx)
    }

    /// Solve dead loads and a sealed cavity whose pressure follows deformation.
    ///
    /// Every Newton and Armijo trial reconstructs the original reference parcel
    /// isentropically at the actual enclosed volume. Current pressure forces,
    /// geometric stiffness, source dp/dV, gas energy and support reactions all
    /// use that same state. The compressibility coupling stays rank one and its
    /// Krylov application uses O(solid DOFs) work and no per-apply allocation.
    ///
    /// The load steps scale the complete conservative cavity potential as a
    /// numerical continuation to the final physical endpoint; they do not
    /// change the parcel mass or advance physical time. The caller's gas remains
    /// unchanged. Its accepted endpoint can be recovered with
    /// [`pressure::cavity::ClosedTetCavity::adiabatic_gas_load`]. This is a static
    /// reversible adiabatic closure, with no heat exchange or gas transport.
    ///
    /// # Errors
    /// A mismatched cavity chart/reference parcel, source-domain exit, invalid
    /// exterior pressure or entropy controls, or native equilibrium refusal.
    pub fn solve_with_adiabatic_cavity<G: pressure::cavity::AdiabaticCavityGas>(
        &self,
        cavity: &pressure::cavity::ClosedTetCavity,
        gas: &G,
        exterior_pressure_pa: f64,
        controls: fs_material::thermochemical_gas::energy::entropy::GasEntropySolve,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        let cavity = pressure::cavity::equilibrium::AdiabaticCavity {
            cavity, reference: gas, exterior_pressure_pa, controls,
        };
        self.solve_with_adiabatic_cavity_loads(cavity, None, None, cx)
    }

    /// Equilibrate a sealed gas cavity, stationary gravity and boundary pressure.
    ///
    /// All loads act on the same current solid configuration and enter the
    /// native force balance, tangent, load continuation and support reactions
    /// exactly once. Gas calorics and volume work, material storage and an
    /// available gravity-source increment share conservative globalization.
    /// A per-face boundary pressure retains its nonsymmetric residual-based
    /// globalization. The optional boundary pressure is an ADDITIONAL load;
    /// the cavity already includes its declared exterior pressure.
    ///
    /// Gravity retains the original elementwise or nodal reference mass, and
    /// every gas trial retains the original parcel's mass, composition, source
    /// law and isentrope. No load is frozen at its reference configuration.
    /// The borrowed source parcels and callback bindings remain unchanged.
    ///
    /// # Errors
    /// A mismatched reference chart, invalid gas/density/pressure source,
    /// source-domain exit, cancellation or native equilibrium refusal.
    pub fn solve_with_adiabatic_cavity_loads<G: pressure::cavity::AdiabaticCavityGas>(
        &self,
        cavity: pressure::cavity::AdiabaticCavity<'_, G>,
        gravity: Option<(
            gravity::ReferenceGravityDensity<'_>,
            gravity::StationaryGravity3<'_>,
        )>,
        pressure: Option<(
            &pressure::ClosedTetPressureSurface,
            pressure::TetPressure<'_>,
        )>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_with_adiabatic_cavities(std::slice::from_ref(&cavity), gravity, pressure, cx)
            .map(|solution| solution.solid)
    }

    /// Equilibrate independent sealed gas cavities on one deforming solid.
    ///
    /// Each cavity retains its own mass, species, calorics, entropy controls and
    /// exterior pressure. Their current forces, geometric stiffness and acoustic
    /// rank-one terms add to the same native equilibrium; the solid transmits
    /// mechanical coupling between chambers. Gas inventories never mix.
    /// Conservative globalization sums their original caloric and volume-work
    /// increments in compensated precision, alongside material, gravity and
    /// optional boundary-pressure work. Accepted gas states are returned without
    /// a final source re-evaluation, in the caller's fixed order.
    /// Both original ideal and Peng–Robinson parcels use this same solver. The
    /// returned inventory retains its concrete source type; nonideal pressure,
    /// density-dependent stored energy and acoustic stiffness remain together.
    ///
    /// All cavities must bind this exact reference chart and distinct boundary
    /// faces. This prevents counting one gas boundary twice; it does not add a
    /// geometric self-intersection certificate to the original cavity admission.
    /// Empty and single-cavity slices retain their native loading semantics.
    ///
    /// # Errors
    /// A mismatched reference chart, overlapping cavity boundaries, invalid
    /// source, domain exit, cancellation or native equilibrium refusal. All
    /// borrowed gas inventories remain unchanged if any chamber refuses.
    pub fn solve_with_adiabatic_cavities<G: pressure::cavity::AdiabaticCavityGas>(
        &self,
        cavities: &[pressure::cavity::AdiabaticCavity<'_, G>],
        gravity: Option<(
            gravity::ReferenceGravityDensity<'_>,
            gravity::StationaryGravity3<'_>,
        )>,
        pressure: Option<(
            &pressure::ClosedTetPressureSurface,
            pressure::TetPressure<'_>,
        )>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetCavitiesSolution<G>, HyperTetError> {
        checkpoint(cx)?;
        let cavity_batch = pressure::cavity::equilibrium::CavityBatch::new(
            cavities, self.nodes_m, self.tetrahedra, cx,
        )?;
        let pressure = if let Some((surface, applied)) = pressure {
            if !surface.matches_reference(self.nodes_m, self.tetrahedra) {
                return Err(HyperTetError::InvalidInput {
                    what: "the exact reference pressure surface is required".into(),
                });
            }
            (!surface.validate_pressure(applied, cx)?).then_some((surface, applied))
        } else {
            None
        };
        self.solve_loaded_from_with_cavities(
            None, None, pressure, gravity, None, cavity_batch, cx,
        )
    }

    /// Solve dead loads and a stationary conservative gravity field.
    ///
    /// Every Newton and line-search trial samples its CURRENT quadrature
    /// positions. Force, analytic external tangent, potential and reactions use
    /// the same immutable reference densities as [`Self::reference_mass_matrix`].
    /// Gravity ramps with the native load factor. Four-point P1 integration is
    /// exact for affine acceleration; nonlinear fields need mesh refinement.
    ///
    /// # Errors
    /// Invalid densities/field, field-domain exit, or native equilibrium errors.
    pub fn solve_with_gravity(
        &self,
        reference_density_kg_m3: &[f64],
        field: &gravity::GravityField3<'_>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_loaded(
            None,
            Some((
                gravity::ReferenceGravityDensity::PerElement(reference_density_kg_m3),
                field,
            )),
            cx,
        )
    }

    /// Solve with positive P1 reference density on the original mesh nodes.
    ///
    /// The same native Newton and line-search owner samples current positions
    /// using fixed cubic reference-mass quadrature. Graded force, potential,
    /// tangent and support reactions retain the original density moments;
    /// current dilation never creates mass. The field is stationary and ramps
    /// with the native load factor, as in [`Self::solve_with_gravity`].
    ///
    /// # Errors
    /// Invalid nodal density/field, field-domain exit, or native equilibrium errors.
    pub fn solve_with_nodal_density_gravity(
        &self,
        reference_nodal_density_kg_m3: &[f64],
        field: &gravity::GravityField3<'_>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_loaded(
            None,
            Some((
                gravity::ReferenceGravityDensity::Nodal(reference_nodal_density_kg_m3),
                field,
            )),
            cx,
        )
    }

    /// Combine conservative gravity with the existing current-area pressure.
    ///
    /// A face pressure field keeps its nonsymmetric tangent and residual
    /// globalization. Uniform or spatial pressure and gravity share
    /// conservative Armijo work increments. Neither load is converted into a
    /// frozen dead force.
    ///
    /// # Errors
    /// Invalid density/field/pressure binding, domain exit, or native solve errors.
    pub fn solve_with_gravity_and_pressure(
        &self,
        reference_density_kg_m3: &[f64],
        field: &gravity::GravityField3<'_>,
        surface: &pressure::ClosedTetPressureSurface,
        applied_pressure: pressure::TetPressure<'_>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        checkpoint(cx)?;
        if !surface.matches_reference(self.nodes_m, self.tetrahedra) {
            return Err(HyperTetError::InvalidInput {
                what: "the exact reference pressure surface is required".into(),
            });
        }
        let unloaded = surface.validate_pressure(applied_pressure, cx)?;
        self.solve_loaded(
            (!unloaded).then_some((surface, applied_pressure)),
            Some((
                gravity::ReferenceGravityDensity::PerElement(reference_density_kg_m3),
                field,
            )),
            cx,
        )
    }

    /// Combine graded reference-density gravity and current-area pressure in
    /// the original conservative/follower-load Newton owner.
    ///
    /// # Errors
    /// Invalid nodal density/field/pressure binding, domain exit, or native solve errors.
    pub fn solve_with_nodal_density_gravity_and_pressure(
        &self,
        reference_nodal_density_kg_m3: &[f64],
        field: &gravity::GravityField3<'_>,
        surface: &pressure::ClosedTetPressureSurface,
        applied_pressure: pressure::TetPressure<'_>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        checkpoint(cx)?;
        if !surface.matches_reference(self.nodes_m, self.tetrahedra) {
            return Err(HyperTetError::InvalidInput {
                what: "the exact reference pressure surface is required".into(),
            });
        }
        let unloaded = surface.validate_pressure(applied_pressure, cx)?;
        self.solve_loaded(
            (!unloaded).then_some((surface, applied_pressure)),
            Some((
                gravity::ReferenceGravityDensity::Nodal(reference_nodal_density_kg_m3),
                field,
            )),
            cx,
        )
    }

    /// Solve with a stationary gravity owner and its original potential change.
    ///
    /// This entry accepts either elementwise or nodal reference density and an
    /// optional current-area pressure load. A source-owned potential increment
    /// enters conservative Armijo globalization in the same quadrature sweep as
    /// the trial gravity force, so a large arbitrary potential datum cannot hide
    /// a small step's work. Samples still own the force, analytic tangent and
    /// domain; the increment must describe that same stationary scalar field.
    /// A sample-only source retains the existing endpoint uncertainty fallback.
    ///
    /// # Errors
    /// Invalid density/source/pressure binding, source-domain exit or native
    /// equilibrium refusal. Increment refusal backtracks the trial; cancellation
    /// propagates without accepting another endpoint.
    pub fn solve_with_gravity_source(
        &self,
        reference_density: gravity::ReferenceGravityDensity<'_>,
        source: gravity::StationaryGravity3<'_>,
        pressure: Option<(
            &pressure::ClosedTetPressureSurface,
            pressure::TetPressure<'_>,
        )>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        checkpoint(cx)?;
        let pressure = if let Some((surface, applied)) = pressure {
            if !surface.matches_reference(self.nodes_m, self.tetrahedra) {
                return Err(HyperTetError::InvalidInput {
                    what: "the exact reference pressure surface is required".into(),
                });
            }
            (!surface.validate_pressure(applied, cx)?).then_some((surface, applied))
        } else {
            None
        };
        self.solve_loaded_from_with_cavities::<ClosedGasParcel>(
            None, None, pressure, Some((reference_density, source)), None,
            pressure::cavity::equilibrium::CavityBatch::empty(), cx,
        ).map(|solution| solution.solid)
    }

    fn solve_loaded(
        &self,
        pressure: Option<(
            &pressure::ClosedTetPressureSurface,
            pressure::TetPressure<'_>,
        )>,
        gravity: Option<(
            gravity::ReferenceGravityDensity<'_>,
            &gravity::GravityField3<'_>,
        )>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_loaded_from(None, None, pressure, gravity, None, cx)
    }

    fn solve_loaded_from(
        &self,
        initial_displacement: Option<&[f64]>,
        prepared_elements: Option<&[Element]>,
        pressure: Option<(
            &pressure::ClosedTetPressureSurface,
            pressure::TetPressure<'_>,
        )>,
        gravity: Option<(
            gravity::ReferenceGravityDensity<'_>,
            &gravity::GravityField3<'_>,
        )>,
        inertia: Option<&crate::inertia::BackwardEulerInertia<'_>>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetSolution, HyperTetError> {
        self.solve_loaded_from_with_cavities::<ClosedGasParcel>(
            initial_displacement, prepared_elements, pressure,
            gravity.map(|(density, field)| (density, gravity::StationaryGravity3::from_samples(field))),
            inertia, pressure::cavity::equilibrium::CavityBatch::empty(), cx,
        ).map(|solution| solution.solid)
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)] // one native Newton owner
    fn solve_loaded_from_with_cavities<G: pressure::cavity::AdiabaticCavityGas>(
        &self,
        initial_displacement: Option<&[f64]>,
        prepared_elements: Option<&[Element]>,
        pressure: Option<(
            &pressure::ClosedTetPressureSurface,
            pressure::TetPressure<'_>,
        )>,
        gravity: Option<(
            gravity::ReferenceGravityDensity<'_>,
            gravity::StationaryGravity3<'_>,
        )>,
        inertia: Option<&crate::inertia::BackwardEulerInertia<'_>>,
        cavity_batch: pressure::cavity::equilibrium::CavityBatch<'_, '_, G>,
        cx: &Cx<'_>,
    ) -> Result<HyperTetCavitiesSolution<G>, HyperTetError> {
        checkpoint(cx)?;
        self.validate_inputs()?;
        let cavities = cavity_batch.sources();
        if inertia.is_some()
            && (initial_displacement.is_none()
                || self.settings.load_steps != 1
                || gravity.is_some())
        {
            return Err(HyperTetError::InvalidInput {
                what: "finite inertia requires one accepted endpoint without gravity coupling".into(),
            });
        }
        if let Some(displacement) = initial_displacement {
            if self.settings.load_steps != 1 {
                return Err(HyperTetError::InvalidInput {
                    what: "continuation from an accepted displacement requires exactly one physical load endpoint"
                        .into(),
                });
            }
            self.check_len(displacement)?;
        }
        // Only an immutable native mesh owner may provide cached geometry.
        // Every endpoint still validates its supports, loads and free-DOF budget.
        let owned_elements;
        let elements = if let Some(elements) = prepared_elements {
            elements
        } else {
            owned_elements = self.reference_elements()?;
            &owned_elements
        };
        let gravity_weights = gravity
            .map(|(density, _)| {
                gravity::bind_reference_weights(elements, self.nodes_m.len(), density, cx)
            })
            .transpose()?;
        let n = self.nodes_m.len();
        let dofs = 3 * n;
        let mut is_prescribed = vec![false; dofs];
        for &(dof, _) in self.prescribed_m {
            is_prescribed[dof] = true;
        }
        let free: Vec<usize> = (0..dofs).filter(|&d| !is_prescribed[d]).collect();
        let mut row_of = vec![usize::MAX; dofs];
        for (row, &dof) in free.iter().enumerate() {
            row_of[dof] = row;
        }
        let mut u = initial_displacement.map_or_else(|| vec![0.0; dofs], <[f64]>::to_vec);
        let mut steps = Vec::with_capacity(self.settings.load_steps);
        let refused =
            |(element, what): (usize, String)| HyperTetError::MaterialRefused { element, what };
        let mut state = self.evaluate(elements, &u, None, cx)?.map_err(refused)?;
        if !state.energy.is_finite() || state.internal.iter().any(|value| !value.is_finite()) {
            return Err(HyperTetError::InvalidInput {
                what: "initial solid energy or internal force is not representable".into(),
            });
        }
        let mut material_free_norm = 0.0;
        if let Some(inertia) = inertia {
            material_free_norm = free_force_norm(&state.internal, &free);
            inertia
                .add_force(&u, &mut state.internal, cx)
                .map_err(inertia_error)?;
            inertia.potential(&u, cx).map_err(inertia_error)?;
        }
        let nonsymmetric = matches!(pressure, Some((_, pressure::TetPressure::PerFace(_))));
        let mut scaled_faces = Vec::new();
        let mut accepted_cavities = Vec::new();
        for step in 1..=self.settings.load_steps {
            let load = step as f64 / self.settings.load_steps as f64;
            let f_dead = self.external(elements, load);
            if let Some((_, pressure::TetPressure::PerFace(values))) = pressure {
                scaled_faces.clear();
                scaled_faces.reserve(values.len());
                for (index, &value) in values.iter().enumerate() {
                    if index % 1024 == 0 {
                        checkpoint(cx)?;
                    }
                    scaled_faces.push(load * value);
                }
            }
            let applied_pressure = pressure.map(|(surface, values)| {
                let values = match values {
                    pressure::TetPressure::Stratified {
                        profile,
                        load_factor,
                    } => pressure::TetPressure::Stratified {
                        profile,
                        load_factor: load * load_factor,
                    },
                    pressure::TetPressure::Uniform(value) => {
                        pressure::TetPressure::Uniform(load * value)
                    }
                    pressure::TetPressure::PerFace(_) => {
                        pressure::TetPressure::PerFace(&scaled_faces)
                    }
                    pressure::TetPressure::Affine {
                        origin_m,
                        pressure_pa,
                        gradient_pa_m,
                    } => pressure::TetPressure::Affine {
                        origin_m,
                        pressure_pa: load * pressure_pa,
                        gradient_pa_m: gradient_pa_m.map(|value| load * value),
                    },
                    pressure::TetPressure::FreeSurface {
                        origin_m,
                        pressure_pa,
                        gradient_pa_m,
                    } => pressure::TetPressure::FreeSurface {
                        origin_m,
                        pressure_pa: load * pressure_pa,
                        gradient_pa_m: gradient_pa_m.map(|value| load * value),
                    },
                };
                (surface, values)
            });
            // Accepted and trial states share one current-area load owner.
            // Its geometry admits the current volume together with the force;
            // interval pressure work is evaluated by that same owner below.
            let loaded = |displacement: &[f64], before: Option<&[f64]>| -> Result<
                (Vec<f64>, f64, Option<Dd>, f64, Vec<pressure::cavity::TetCavityGasLoad<G>>), HyperTetError,
            > {
                let mut force = f_dead.clone();
                let mut volume = 0.0;
                let mut gravity_potential = 0.0;
                let mut gravity_increment = None;
                let mut gravity_force_scale = 0.0;
                if let Some((surface, value)) = applied_pressure {
                    let (current_force, current_volume) =
                        surface.force_and_volume(displacement, value, cx)?;
                    for (total, current) in force.iter_mut().zip(current_force) {
                        *total += current;
                    }
                    volume = current_volume;
                }
                if let Some((_, source)) = gravity {
                    let sampled = gravity::evaluate_with_increment(
                        self.nodes_m,
                        elements,
                        gravity_weights.as_ref().expect("prepared gravity masses"),
                        displacement,
                        source,
                        before,
                        false,
                        cx,
                    )?;
                    for (total, current) in force.iter_mut().zip(sampled.force_n) {
                        *total = load.mul_add(current, *total);
                    }
                    gravity_potential = sampled.potential_energy_j;
                    gravity_increment = sampled.potential_energy_change_j;
                    gravity_force_scale =
                        load.abs() * free_force_norm(&sampled.force_bound_n, &free);
                }
                // Keep the source evaluation and its sparse/rank-one tangent
                // together: accepted trials need no second thermodynamic solve.
                let cavity_loads = cavity_batch.evaluate(displacement, cx)?;
                let mut combined = (cavities.len() > 1)
                    .then(|| force.iter().copied().map(Dd::from_f64).collect::<Vec<_>>());
                for current in &cavity_loads {
                    for (index, (total, &value)) in force.iter_mut().zip(&current.force_n).enumerate() {
                        if index % 256 == 0 { checkpoint(cx)?; }
                        if let Some(sum) = &mut combined {
                            sum[index] = sum[index] + Dd::from_f64(load) * Dd::from_f64(value);
                        } else {
                            *total = load.mul_add(value, *total);
                        }
                    }
                }
                if let Some(sum) = combined {
                    for (total, value) in force.iter_mut().zip(sum) {
                        *total = value.to_f64();
                    }
                }
                if !volume.is_finite()
                    || !gravity_potential.is_finite()
                    || !gravity_force_scale.is_finite()
                    || force.iter().any(|value| !value.is_finite())
                {
                    return Err(HyperTetError::InvalidInput {
                        what: "combined load, gravity potential or current pressure volume is not representable"
                            .into(),
                    });
                }
                Ok((force, gravity_potential, gravity_increment, gravity_force_scale, cavity_loads))
            };
            let (
                mut f_ext,
                mut current_gravity_potential,
                _,
                mut current_gravity_force_scale,
                mut current_cavities,
            ) = loaded(&u, None)?;
            let target: Vec<(usize, f64)> = self
                .prescribed_m
                .iter()
                .map(|&(dof, value)| (dof, load * value))
                .collect();
            let mut record = HyperLoadStep {
                load_factor: load,
                residual_history: Vec::new(),
                backtracks: 0,
                linear_iterations: 0,
                indefinite_fallbacks: 0,
            };
            let mut converged = false;
            for _ in 0..self.settings.max_newton_iterations {
                checkpoint(cx)?;
                let residual: Vec<f64> =
                    free.iter().map(|&d| state.internal[d] - f_ext[d]).collect();
                let pending: Vec<(usize, f64)> = target
                    .iter()
                    .map(|&(dof, value)| (dof, value - u[dof]))
                    .collect();
                let pending_any = pending.iter().any(|&(_, dp)| dp != 0.0);
                // The connected free-row tangent also provides a force scale
                // near stress-free states where internal forces vanish.
                let mut full = self.tangent(elements, &u, cx)?.map_err(refused)?;
                let pressure_tangent = applied_pressure
                    .map(|(surface, value)| surface.force_tangent(&u, value, cx))
                    .transpose()?;
                let gravity_tangent = if let Some((_, source)) = gravity {
                    gravity::evaluate(
                        self.nodes_m,
                        elements,
                        gravity_weights.as_ref().expect("prepared gravity masses"),
                        &u,
                        source.field(),
                        true,
                        cx,
                    )?
                    .tangent
                } else {
                    None
                };
                if pressure_tangent.is_some() || gravity_tangent.is_some() || inertia.is_some()
                    || !current_cavities.is_empty()
                {
                    let mut combined = Coo::new(dofs, dofs);
                    for row in 0..dofs {
                        if row % 4096 == 0 {
                            checkpoint(cx)?;
                        }
                        for (matrix, sign) in std::iter::once((&full, 1.0))
                            .chain(pressure_tangent.iter().map(|matrix| (matrix, -1.0)))
                            .chain(gravity_tangent.iter().map(|matrix| (matrix, -load)))
                            .chain(current_cavities.iter().map(|state| (state.force_tangent.geometric_part(), -load)))
                        {
                            let (columns, values) = matrix.row(row);
                            for (&column, &coefficient) in columns.iter().zip(values) {
                                combined.push(row, column, sign * coefficient);
                            }
                        }
                    }
                    if let Some(inertia) = inertia {
                        inertia
                            .add_tangent(&mut combined, cx)
                            .map_err(inertia_error)?;
                    }
                    full = combined.assemble();
                }
                for row in 0..dofs {
                    if row % 4096 == 0 {
                        checkpoint(cx)?;
                    }
                    if full.row(row).1.iter().any(|value| !value.is_finite()) {
                        return Err(HyperTetError::InvalidInput {
                            what: "solid minus external-load tangent is not representable".into(),
                        });
                    }
                }
                let mut scale = if let Some(inertia) = inertia {
                    // Momentum balance uses only physical forces on free rows;
                    // neither rigid travel nor unrelated support forces can
                    // inflate its acceptance threshold.
                    inertia
                        .force_scale(
                            &u,
                            &free,
                            material_free_norm,
                            free_force_norm(&f_ext, &free).max(current_gravity_force_scale),
                            cx,
                        )
                        .map_err(inertia_error)?
                } else {
                    static_force_scale(&full, &u, &state.internal, &f_ext, &free, cx)?
                        .max(current_gravity_force_scale)
                };
                if !current_cavities.is_empty() {
                    let acoustic_scale = pressure::cavity::equilibrium::acoustic_force_scale_many(
                        current_cavities.iter().map(|current| current.force_tangent.acoustic_rank_one_vector()),
                        &u, &free, cx,
                    )?;
                    scale = scale.max(load * acoustic_scale);
                }
                let residual_norm = norm(&residual);
                if !(scale.is_finite() && scale >= 0.0 && residual_norm.is_finite()) {
                    return Err(HyperTetError::InvalidInput {
                        what: "force residual or equilibrium normalization is not representable"
                            .into(),
                    });
                }
                let relative = if residual_norm == 0.0 {
                    0.0
                } else {
                    residual_norm / scale
                };
                if !relative.is_finite() {
                    return Err(HyperTetError::InvalidInput {
                        what: "nonzero force residual requires a representable positive equilibrium scale"
                            .into(),
                    });
                }
                record.residual_history.push(relative);
                if !pending_any && relative <= self.settings.relative_tolerance {
                    converged = true;
                    break;
                }
                // K_ff d = -r_f - K_fp dp.
                let mut coo = Coo::new(free.len(), free.len());
                let mut rhs: Vec<f64> = residual.iter().map(|r| -r).collect();
                let mut dp_full = vec![0.0f64; dofs];
                for &(dof, dp) in &pending {
                    dp_full[dof] = dp;
                }
                for (row, &dof) in free.iter().enumerate() {
                    let (cols, vals) = full.row(dof);
                    for (&c, &v) in cols.iter().zip(vals) {
                        if is_prescribed[c] {
                            rhs[row] = (-v).mul_add(dp_full[c], rhs[row]);
                        } else {
                            coo.push(row, row_of[c], v);
                        }
                    }
                }
                let kff = coo.assemble();
                for current in &current_cavities {
                    let weights = current.force_tangent.acoustic_rank_one_vector();
                    let prescribed_projection = weights.iter().zip(&dp_full)
                        .fold(0.0, |sum, (&w, &dp)| w.mul_add(dp, sum));
                    for (row, &dof) in free.iter().enumerate() {
                        rhs[row] = (-load * weights[dof]).mul_add(prescribed_projection, rhs[row]);
                    }
                }
                let acoustic = pressure::cavity::equilibrium::AcousticFactors::from_full_vectors(
                    current_cavities.iter().map(|current| current.force_tangent.acoustic_rank_one_vector()),
                    &free, load, cx,
                )?;
                let (direction, iterations, fallback) = if !current_cavities.is_empty() {
                    let (direction, iterations) =
                        self.general_linear_solve_with_acoustic(&kff, &acoustic, &rhs, load, cx)?;
                    (direction, iterations, false)
                } else if nonsymmetric {
                    let (direction, iterations) =
                        self.general_linear_solve(&kff, &rhs, load, cx)?;
                    (direction, iterations, false)
                } else {
                    self.linear_solve(&kff, &rhs, load)?
                };
                record.linear_iterations += iterations;
                record.indefinite_fallbacks += usize::from(fallback);
                // Line search on the joint (free, prescribed) update.
                let slope = dot(&residual, &direction);
                let energy_globalization = !pending_any && !nonsymmetric && slope < 0.0;
                let mut alpha = 1.0f64;
                let mut accepted = None;
                for _ in 0..=self.settings.max_backtracks {
                    let mut trial = u.clone();
                    for (row, &dof) in free.iter().enumerate() {
                        trial[dof] = alpha.mul_add(direction[row], trial[dof]);
                    }
                    for &(dof, dp) in &pending {
                        trial[dof] = alpha.mul_add(dp, trial[dof]);
                    }
                    if let Ok(mut evaluated) = self.evaluate(
                        elements, &trial, energy_globalization.then_some(u.as_slice()), cx,
                    )?
                        && evaluated.energy.is_finite()
                        && evaluated.internal.iter().all(|value| value.is_finite())
                    {
                        let mut trial_material_free_norm = 0.0;
                        let trial_inertia_change = if let Some(inertia) = inertia {
                            trial_material_free_norm = free_force_norm(&evaluated.internal, &free);
                            let evaluated_inertia = (|| {
                                inertia.add_force(&trial, &mut evaluated.internal, cx)?;
                                if energy_globalization {
                                    inertia.potential_increment(&u, &trial, cx)
                                } else {
                                    inertia.potential(&trial, cx).map(|_| 0.0)
                                }
                            })();
                            match evaluated_inertia {
                                Ok(value) => value,
                                Err(crate::inertia::InertiaError::Cancelled) => {
                                    return Err(HyperTetError::Cancelled);
                                }
                                Err(_) => {
                                    alpha *= 0.5;
                                    record.backtracks += 1;
                                    continue;
                                }
                            }
                        } else {
                            0.0
                        };
                        let (
                            trial_ext,
                            trial_gravity_potential,
                            trial_gravity_increment,
                            trial_gravity_force_scale,
                            trial_cavities,
                        ) = match loaded(&trial, energy_globalization.then_some(u.as_slice())) {
                                Ok(value) => value,
                                Err(HyperTetError::Cancelled) => {
                                    return Err(HyperTetError::Cancelled);
                                }
                                Err(_) => {
                                    alpha *= 0.5;
                                    record.backtracks += 1;
                                    continue;
                                }
                            };
                        let mut acceptable = if pending_any {
                            true
                        } else if energy_globalization {
                            // Compare work increments rather than subtracting
                            // large absolute potentials. The original material
                            // increment was formed in the trial force sweep.
                            let dead_work = f_dead
                                .iter()
                                .zip(trial.iter().zip(&u))
                                .fold(Dd::ZERO, |sum, (&force, (&after, &before))| {
                                    sum + Dd::from_f64(force)
                                        * (Dd::from_f64(after) - Dd::from_f64(before))
                                });
                            let material_change = evaluated.energy_change
                                .expect("Armijo trial has an original potential increment");
                            let inertia_change = Dd::from_f64(trial_inertia_change);
                            let pressure_change = match applied_pressure {
                                Some((
                                    surface,
                                    value @ (pressure::TetPressure::Uniform(_)
                                    | pressure::TetPressure::Affine { .. }
                                    | pressure::TetPressure::FreeSurface { .. }
                                    | pressure::TetPressure::Stratified { .. }),
                                )) => match surface.work_j(&u, &trial, value, cx) {
                                    Ok(work) => -work,
                                    Err(HyperTetError::Cancelled) => {
                                        return Err(HyperTetError::Cancelled);
                                    }
                                    Err(_) => {
                                        alpha *= 0.5;
                                        record.backtracks += 1;
                                        continue;
                                    }
                                },
                                _ => 0.0,
                            };
                            let gravity_change = Dd::from_f64(load)
                                * trial_gravity_increment.unwrap_or_else(|| {
                                    Dd::from_f64(trial_gravity_potential)
                                        - Dd::from_f64(current_gravity_potential)
                                });
                            let cavity_interval = cavities.iter()
                                .zip(current_cavities.iter().zip(&trial_cavities))
                                .try_fold((Dd::ZERO, 0.0_f64), |(sum, scale), (source, (before, after))| {
                                    source.potential_increment(before, after, cx)
                                        .map(|change| (sum + change, scale.max(change.to_f64().abs())))
                                });
                            let (cavity_change, cavity_work_scale) = match cavity_interval {
                                Ok((change, scale)) => (Dd::from_f64(load) * change, load * scale),
                                Err(HyperTetError::Cancelled) => {
                                    return Err(HyperTetError::Cancelled);
                                }
                                Err(_) => {
                                    alpha *= 0.5;
                                    record.backtracks += 1;
                                    continue;
                                }
                            };
                            let change = (material_change + inertia_change - dead_work
                                + Dd::from_f64(pressure_change) + gravity_change + cavity_change).to_f64();
                            let roundoff = 1e-12
                                * material_change.to_f64().abs()
                                    .max(inertia_change.to_f64().abs())
                                    .max(dead_work.to_f64().abs())
                                    .max(pressure_change.abs())
                                    .max(gravity_change.to_f64().abs())
                                    .max(cavity_change.to_f64().abs())
                                    .max(cavity_work_scale)
                                    .max((alpha * slope).abs());
                            // A legacy gravity callback may still have unresolved
                            // endpoint subtraction. Require actual residual
                            // decrease in that case; direct source increments
                            // need no datum-sized bound.
                            let endpoint_roundoff = if trial_gravity_increment.is_some() {
                                0.0
                            } else {
                                64.0 * f64::EPSILON * load
                                    * current_gravity_potential.abs().max(trial_gravity_potential.abs())
                            };
                            let armijo_bound = 1e-4 * alpha * slope + roundoff;
                            // Elastic and gravity work can each be large while
                            // their NET decrement is tiny. The relevant scale
                            // is distance to the Armijo decision boundary, not
                            // the sum of the cancelling component magnitudes.
                            if endpoint_roundoff > (change - armijo_bound).abs() {
                                let trial_residual: Vec<f64> = free
                                    .iter()
                                    .map(|&d| evaluated.internal[d] - trial_ext[d])
                                    .collect();
                                norm(&trial_residual) < (1.0 - 1e-4 * alpha) * residual_norm
                            } else {
                                change.is_finite() && change <= armijo_bound
                            }
                        } else {
                            let trial_residual: Vec<f64> = free
                                .iter()
                                .map(|&d| evaluated.internal[d] - trial_ext[d])
                                .collect();
                            let target = if nonsymmetric {
                                (1.0 - 1e-4 * alpha) * residual_norm
                            } else {
                                residual_norm
                            };
                            norm(&trial_residual) < target
                        };
                        // A force-balanced trial needs no resolvable final
                        // potential decrement. Static acceptance here uses ONLY
                        // the actual free internal/external force scale, which
                        // is a lower bound on the native static normalization;
                        // neither a stale tangent nor supported reactions can
                        // relax this gate. The next outer iteration still
                        // admits the current tangent and certifies convergence.
                        if !acceptable
                            && !pending_any
                            && target.iter().all(|&(dof, value)| trial[dof] == value)
                        {
                            let trial_residual: Vec<f64> = free
                                .iter()
                                .map(|&d| evaluated.internal[d] - trial_ext[d])
                                .collect();
                            let trial_scale = if let Some(inertia) = inertia {
                                inertia.force_scale(
                                    &trial,
                                    &free,
                                    trial_material_free_norm,
                                    free_force_norm(&trial_ext, &free)
                                        .max(trial_gravity_force_scale),
                                    cx,
                                ).map_err(inertia_error)?
                            } else {
                                free_force_norm(&evaluated.internal, &free)
                                    .max(free_force_norm(&trial_ext, &free))
                                    .max(trial_gravity_force_scale)
                            };
                            let trial_norm = norm(&trial_residual);
                            acceptable = trial_norm.is_finite() && trial_scale.is_finite()
                                && (trial_norm == 0.0
                                    || (trial_scale > 0.0 && trial_norm / trial_scale
                                        <= self.settings.relative_tolerance));
                        }
                        if acceptable {
                            accepted = Some((
                                trial,
                                evaluated,
                                trial_ext,
                                trial_gravity_potential,
                                trial_gravity_force_scale,
                                trial_cavities,
                                trial_material_free_norm,
                            ));
                            break;
                        }
                    }
                    alpha *= 0.5;
                    record.backtracks += 1;
                }
                let Some((
                    trial,
                    evaluated,
                    trial_ext,
                    trial_gravity_potential,
                    trial_gravity_force_scale,
                    trial_cavities,
                    trial_material_free_norm,
                )) = accepted
                else {
                    return Err(HyperTetError::NewtonStalled {
                        load_factor: load,
                        history: record.residual_history,
                    });
                };
                u = trial;
                state = evaluated;
                f_ext = trial_ext;
                current_gravity_potential = trial_gravity_potential;
                current_gravity_force_scale = trial_gravity_force_scale;
                current_cavities = trial_cavities;
                material_free_norm = trial_material_free_norm;
            }
            if !converged {
                return Err(HyperTetError::NewtonStalled {
                    load_factor: load,
                    history: record.residual_history,
                });
            }
            if step == self.settings.load_steps {
                accepted_cavities = current_cavities;
            }
            steps.push(record);
        }
        let mut f_ext = self.external(elements, 1.0);
        if let Some((surface, value)) = pressure {
            for (total, current) in f_ext.iter_mut().zip(surface.force_n(&u, value, cx)?) {
                *total += current;
            }
        }
        if let Some((_, source)) = gravity {
            let sampled = gravity::evaluate(
                self.nodes_m,
                elements,
                gravity_weights.as_ref().expect("prepared gravity masses"),
                &u,
                source.field(),
                false,
                cx,
            )?;
            for (total, current) in f_ext.iter_mut().zip(sampled.force_n) {
                *total += current;
            }
        }
        if accepted_cavities.len() > 1 {
            let mut sum: Vec<_> = f_ext.iter().copied().map(Dd::from_f64).collect();
            for current in &accepted_cavities {
                for (index, (total, &value)) in sum.iter_mut().zip(&current.force_n).enumerate() {
                    if index % 256 == 0 { checkpoint(cx)?; }
                    *total = *total + Dd::from_f64(value);
                }
            }
            for (total, value) in f_ext.iter_mut().zip(sum) {
                *total = value.to_f64();
            }
        } else if let Some(current) = accepted_cavities.first() {
            for (total, &value) in f_ext.iter_mut().zip(&current.force_n) {
                *total += value;
            }
        }
        let reactions_n: Vec<(usize, f64)> = self
            .prescribed_m
            .iter()
            .map(|&(dof, _)| (dof, state.internal[dof] - f_ext[dof]))
            .collect();
        if reactions_n.iter().any(|(_, force)| !force.is_finite()) {
            return Err(HyperTetError::InvalidInput {
                what: "support reaction is not representable".into(),
            });
        }
        Ok(HyperTetCavitiesSolution {
            solid: HyperTetSolution {
                displacement_m: u.as_chunks::<3>().0.to_vec(),
                reactions_n,
                strain_energy_j: state.energy,
                min_det_f: state.min_det_f,
                steps,
            },
            cavities: accepted_cavities,
        })
    }

    /// General follower loads must keep their nonsymmetric Jacobian. FGMRES
    /// is the existing generic owner; each restart respects the remaining
    /// iteration budget and cancellation is checked inside Arnoldi work.
    fn general_linear_solve(
        &self,
        kff: &Csr,
        rhs: &[f64],
        load: f64,
        cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, usize), HyperTetError> {
        self.general_linear_solve_with_acoustic(
            kff, &pressure::cavity::equilibrium::AcousticFactors::empty(), rhs, load, cx,
        )
    }

    fn general_linear_solve_with_acoustic(
        &self, kff: &Csr, acoustic: &pressure::cavity::equilibrium::AcousticFactors,
        rhs: &[f64], load: f64, cx: &Cx<'_>,
    ) -> Result<(Vec<f64>, usize), HyperTetError> {
        checkpoint(cx)?;
        if norm(rhs) == 0.0 {
            return Ok((vec![0.0; rhs.len()], 0));
        }
        if self.settings.max_linear_iterations == 0 {
            return Err(HyperTetError::LinearSolveFailed {
                load_factor: load,
                relative_residual: 1.0,
            });
        }
        let preconditioner = match ilu0(kff) {
            Ok(ilu) => GeneralPreconditioner::Ilu(ilu),
            Err(_) => {
                let mut diagonal: Vec<_> = (0..kff.nrows()).map(|i| kff.get(i, i)).collect();
                acoustic.add_diagonal(&mut diagonal, cx)?;
                GeneralPreconditioner::Jacobi(AbsJacobi {
                    inv: diagonal.into_iter().map(|value| {
                        let magnitude = value.abs();
                        if magnitude > 0.0 { 1.0 / magnitude } else { 1.0 }
                    }).collect(),
                })
            }
        };
        let op = pressure::cavity::equilibrium::AcousticTangent {
            sparse: CsrOp::general(kff.clone()), factors: acoustic,
        };
        let restart = rhs.len().min(32).min(self.settings.max_linear_iterations);
        let mut state = FgmresState::new(rhs, restart);
        while state.iters < self.settings.max_linear_iterations {
            state.restart = restart.min(self.settings.max_linear_iterations - state.iters);
            let before = state.iters;
            let report = state.run_cancellable(
                &op,
                &preconditioner,
                rhs,
                self.settings.linear_tolerance,
                1,
                cx,
            );
            match report.progress {
                SolverRunProgress::Paused => return Err(HyperTetError::Cancelled),
                SolverRunProgress::Complete => {}
                _ => {
                    return Err(HyperTetError::LinearSolveFailed {
                        load_factor: load,
                        relative_residual: f64::INFINITY,
                    });
                }
            }
            if report.report.converged
                || report.report.diagnosis == Some(StallDiagnosis::Breakdown)
                || state.iters == before
            {
                break;
            }
        }
        let mut applied = vec![0.0; rhs.len()];
        op.apply(&state.x, &mut applied);
        let residual: Vec<f64> = rhs.iter().zip(applied).map(|(b, a)| b - a).collect();
        let relative = norm(&residual) / norm(rhs).max(f64::MIN_POSITIVE);
        checkpoint(cx)?;
        if relative.is_finite()
            && relative <= 10.0 * self.settings.linear_tolerance
            && state.x.iter().all(|value| value.is_finite())
        {
            Ok((state.x, state.iters))
        } else {
            Err(HyperTetError::LinearSolveFailed {
                load_factor: load,
                relative_residual: relative,
            })
        }
    }

    /// PCG with ILU(0); on a stalled or non-finite CG (indefinite tangent),
    /// PMINRES with |diag| Jacobi. Returns (solution, iterations, fallback).
    fn linear_solve(
        &self,
        kff: &Csr,
        rhs: &[f64],
        load: f64,
    ) -> Result<(Vec<f64>, usize, bool), HyperTetError> {
        let tol = self.settings.linear_tolerance;
        let true_relative = |x: &[f64]| {
            let mut ax = vec![0.0f64; rhs.len()];
            kff.spmv(x, &mut ax);
            let r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
            norm(&r) / norm(rhs).max(f64::MIN_POSITIVE)
        };
        if norm(rhs) == 0.0 {
            return Ok((vec![0.0; rhs.len()], 0, false));
        }
        if let Ok(m) = ilu0(kff) {
            let mut x = vec![0.0f64; rhs.len()];
            let report = pcg(
                kff,
                rhs,
                &mut x,
                &m,
                tol,
                self.settings.max_linear_iterations,
            );
            if report.converged && x.iter().all(|v| v.is_finite()) {
                let rel = true_relative(&x);
                if rel <= 10.0 * tol {
                    return Ok((x, report.iters, false));
                }
            }
        }
        let jacobi = AbsJacobi {
            inv: (0..kff.nrows())
                .map(|i| {
                    let d = kff.get(i, i).abs();
                    if d > 0.0 { 1.0 / d } else { 1.0 }
                })
                .collect(),
        };
        let op = CsrOp::symmetric(kff.clone());
        let mut state = PminresState::new(&op, &jacobi, rhs);
        let _ = state.run(&op, &jacobi, tol, self.settings.max_linear_iterations);
        let rel = true_relative(&state.x);
        if rel.is_finite() && rel <= 1e3 * tol.max(1e-14) {
            Ok((state.x.clone(), state.iters, true))
        } else {
            Err(HyperTetError::LinearSolveFailed {
                load_factor: load,
                relative_residual: rel,
            })
        }
    }
}

enum GeneralPreconditioner {
    Ilu(Ilu0),
    Jacobi(AbsJacobi),
}

impl Precond for GeneralPreconditioner {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Ilu(ilu) => ilu.apply(r, z),
            Self::Jacobi(jacobi) => jacobi.apply(r, z),
        }
    }
}

struct AbsJacobi {
    inv: Vec<f64>,
}

impl Precond for AbsJacobi {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        for (zi, (ri, di)) in z.iter_mut().zip(r.iter().zip(&self.inv)) {
            *zi = ri * di;
        }
    }
}

#[cfg(test)]
mod force_norm_tests {
    use super::*;
    use fs_material::hyper::HyperelasticModel;

    #[test]
    fn relative_solver_controls_refuse_vacuous_convergence_gates() {
        let nodes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let tetrahedra = [[0, 1, 2, 3]];
        let material = Hyperelastic::new(
            HyperelasticModel::NeoHookean {
                mu: 1.0,
                lambda: 1.0,
            },
            2.0,
        )
        .unwrap();
        let base = HyperTetProblem {
            nodes_m: &nodes,
            tetrahedra: &tetrahedra,
            material: HyperelasticLawField::Uniform(&material),
            prescribed_m: &[],
            nodal_forces_n: &[],
            body_force_n_m3: [0.0; 3],
            budget: TetAssemblyBudget::standard(),
            settings: HyperTetSettings::default(),
        };

        for settings in [
            HyperTetSettings {
                relative_tolerance: 1.0,
                ..base.settings
            },
            HyperTetSettings {
                relative_tolerance: 2.0,
                ..base.settings
            },
            HyperTetSettings {
                linear_tolerance: 1.0,
                ..base.settings
            },
            HyperTetSettings {
                linear_tolerance: 2.0,
                ..base.settings
            },
            HyperTetSettings {
                max_linear_iterations: 0,
                ..base.settings
            },
        ] {
            let problem = HyperTetProblem { settings, ..base };
            assert!(matches!(
                problem.validate_inputs(),
                Err(HyperTetError::InvalidInput { .. })
            ));
        }

        assert!(base.validate_inputs().is_ok());
    }

    #[test]
    fn force_norm_preserves_representable_extremes_and_refuses_nonfinite_input() {
        for scale in [1e-300, 1.0, 1e300] {
            let actual = norm(&[3.0 * scale, 4.0 * scale]);
            assert!((actual / (5.0 * scale) - 1.0).abs() <= 4.0 * f64::EPSILON);
        }
        assert_eq!(norm(&[]), 0.0);
        assert_eq!(norm(&[0.0, -0.0]), 0.0);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!norm(&[0.0, value]).is_finite());
        }
    }
}
