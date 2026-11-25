//! The incompressible solver: BDM1–P0 saddle systems with interior-
//! penalty viscosity (full jumps — the normal component's jump is zero
//! by conformity, so the penalty acts tangentially exactly as the
//! H(div)-DG theory prescribes), fully weak Dirichlet velocity BCs,
//! upwinded DG convection on the normal-continuous advecting field
//! (w·n is single-valued on faces — H(div)'s gift to upwinding),
//! Picard iteration for steady NS, IMEX and fully implicit rheological BDF1
//! for transients, and the
//! discrete adjoint of the linearized system. Dirichlet velocity BCs
//! split by component: u·n STRONG (boundary-edge BDM dofs are exactly
//! the normal moments — identity rows), tangential weak via SIP;
//! one pressure pinned per connected fluid component by replacing its first
//! cell's continuity row (implied by the other rows and that component's
//! prescribed net flux).

use crate::bdm::{CellBasis, cell_basis, eval_basis, tri_quad};
use crate::trimesh::TriMesh;
use boundary::reaction::ReactionAssembly;
use fs_la::factor::lu;
use fs_sparse::{Coo, Csr};

mod sparse;

/// Discrete adjoints with checked dense and sparse transposed solves.
pub mod adjoint;
/// Checked steady velocity/total-traction boundary partition.
pub mod boundary;
/// Native BDM gradients and distributional curl, including tangential jumps.
pub mod kinematics;
/// Consistent constitutive and convecting-velocity residual derivatives.
pub mod linearization;
/// Material-bound flow sharing this solver's original assembly and time owners.
pub mod material;
/// Bounded damped Newton integration of stiff generalized-Newtonian flow.
pub mod newton;
/// Tiled parallel BDM1–P0 field assembly over `fs_exec::TilePool`.
pub mod parallel;
/// Spatial intrinsic-permeability tensors in the existing Stokes operator.
pub mod porous;
pub use parallel::{
    CELL_TILE, FACE_TILE, assembly_workers, with_assembly_workers, with_parallel_workers,
};
/// Estimated planar Smagorinsky stress on the original implicit flow solver.
#[cfg(feature = "experimental-sgs")]
pub mod sgs;
/// Conservative directional volume transport on the original BDM1 faces.
pub mod transport;

fn positive_viscosity(nu: f64) -> f64 {
    assert!(
        nu.is_finite() && nu > 0.0,
        "viscosity must be positive and finite"
    );
    nu
}

/// Unit-viscosity traction, retaining the original Laplacian path's order.
fn viscous_normal(grad: [[f64; 2]; 2], n: [f64; 2], symmetric: bool) -> [f64; 2] {
    if symmetric {
        let shear = grad[0][1] + grad[1][0];
        [
            2.0 * grad[0][0] * n[0] + shear * n[1],
            shear * n[0] + 2.0 * grad[1][1] * n[1],
        ]
    } else {
        [
            grad[0][0] * n[0] + grad[0][1] * n[1],
            grad[1][0] * n[0] + grad[1][1] * n[1],
        ]
    }
}

/// Integrate natural total traction against BDM1 basis function `local_dof`
/// on boundary edge `edge` at two-point Gauss site `q` (`0` or `1`).
///
/// Projecting onto `{normal, tangent}` uses the exact defining BDM1 normal
/// traces (`1` on `2*edge`, `±2*sqrt(3)` on `2*edge+1`, `0` on the other four
/// cell DOFs), matching the exact `B^T` pressure block without Vandermonde
/// roundoff leaking normal pressure loads into interior or odd DOFs.
#[allow(clippy::too_many_arguments)]
pub(super) fn total_traction_dof_load(
    edge: usize,
    global_dof: usize,
    q: usize,
    weight: f64,
    normal: [f64; 2],
    traction: [f64; 2],
    basis: &crate::bdm::CellBasis,
    local_dof: usize,
    point: [f64; 2],
) -> f64 {
    let tangent = [-normal[1], normal[0]];
    let normal_traction = traction[0] * normal[0] + traction[1] * normal[1];
    let tangential_traction = traction[0] * tangent[0] + traction[1] * tangent[1];
    let normal_trace = if global_dof == 2 * edge {
        1.0
    } else if global_dof == 2 * edge + 1 {
        let linear = 2.0 * 3.0_f64.sqrt();
        if q == 0 { -linear } else { linear }
    } else {
        0.0
    };
    let tangential_term = if tangential_traction == 0.0 {
        0.0
    } else {
        let vi = eval_basis(basis, local_dof, point);
        tangential_traction * (vi[0] * tangent[0] + vi[1] * tangent[1])
    };
    weight * (normal_traction * normal_trace + tangential_term)
}

// Shared with the retained transport records; two sites per sign branch.
const CONVECTION_EDGE_QUADRATURE_CAPACITY: usize = 4;

/// Integrate each polynomial branch of an upwind BDM1 face exactly.
/// The native normal moments give w.n = m0 + 12 m1 (s - 1/2), s in [0,1].
/// Splitting at its interior zero makes (w.n) u_up.v cubic on each segment;
/// two-point Gauss is then exact (NIST DLMF 3.5(v), https://dlmf.nist.gov/3.5.v).
/// The last value interpolates between the ORIGINAL two Gauss boundary samples,
/// defining one fixed affine boundary trace independent of the moving split.
/// No heap allocation, and non-reversing faces retain their original two sites.
fn convection_edge_quadrature(
    a: [f64; 2],
    b: [f64; 2],
    moments: [f64; 2],
) -> impl Iterator<Item = ([f64; 2], f64, f64)> {
    let original = crate::bdm::edge_gauss_pub(a, b);
    let mut points = [([0.0; 2], 0.0, 0.0); CONVECTION_EDGE_QUADRATURE_CAPACITY];
    points[0] = (original[0].0, original[0].1, 0.0);
    points[1] = (original[1].0, original[1].1, 1.0);
    let mut count = 2;
    // Scale BEFORE forming endpoint values so a representable pair of
    // moments cannot overflow merely while locating its zero.
    let scale = moments[0].abs().max(moments[1].abs());
    if scale > 0.0 && scale.is_finite() {
        let mean = moments[0] / scale;
        let slope = 6.0 * (moments[1] / scale);
        let (left, right) = (mean - slope, mean + slope);
        if (left < 0.0 && right > 0.0) || (left > 0.0 && right < 0.0) {
            let split = left.abs() / (left.abs() + right.abs());
            if split > 0.0 && split < 1.0 {
                let middle = core::array::from_fn(|axis| (1.0 - split) * a[axis] + split * b[axis]);
                let gauss = 0.5 / 3.0f64.sqrt();
                let local = [0.5 - gauss, 0.5 + gauss];
                for (segment, (start, end, lo, span)) in
                    [(a, middle, 0.0, split), (middle, b, split, 1.0 - split)]
                        .into_iter()
                        .enumerate()
                {
                    for (q, (point, weight)) in crate::bdm::edge_gauss_pub(start, end)
                        .into_iter()
                        .enumerate()
                    {
                        let s = lo + span * local[q];
                        let fraction = 0.5 + (s - 0.5) / (2.0 * gauss);
                        points[2 * segment + q] = (point, weight, fraction);
                    }
                }
                count = 4;
            }
        }
    }
    points.into_iter().take(count)
}

fn convection_boundary_trace(samples: [[f64; 2]; 2], fraction: f64) -> [f64; 2] {
    // Keep the original sample bits on an unsplit face. On a split face the
    // affine trace agrees with the data already defining the boundary moments.
    if fraction == 0.0 {
        return samples[0];
    }
    if fraction == 1.0 {
        return samples[1];
    }
    core::array::from_fn(|axis| (1.0 - fraction) * samples[0][axis] + fraction * samples[1][axis])
}

// BDM1 velocities are affine and test gradients are constant. Reuse the six
// basis values and advected test gradients at each of the ORIGINAL quadrature
// sites, and accumulate one local block before staging sparse entries. This
// retains the integration rule and each entry's within-cell summation order,
// while avoiding six duplicate COO entries per local matrix coefficient.
fn convection_cell_matrix(
    basis: &CellBasis,
    triangle: [[f64; 2]; 3],
    area: f64,
    advecting: [f64; 6],
) -> [[f64; 6]; 6] {
    let mut matrix = [[0.0; 6]; 6];
    for (point, weight) in tri_quad(triangle, area) {
        let values: [[f64; 2]; 6] = core::array::from_fn(|i| eval_basis(basis, i, point));
        let mut velocity = [0.0; 2];
        for (value, coefficient) in values.iter().zip(advecting) {
            velocity[0] += coefficient * value[0];
            velocity[1] += coefficient * value[1];
        }
        for (row, gradient) in matrix.iter_mut().zip(&basis.grad) {
            let derivative = [
                velocity[0] * gradient[0][0] + velocity[1] * gradient[0][1],
                velocity[0] * gradient[1][0] + velocity[1] * gradient[1][1],
            ];
            for (entry, value) in row.iter_mut().zip(values) {
                *entry += -weight * (value[0] * derivative[0] + value[1] * derivative[1]);
            }
        }
    }
    matrix
}

// Preserve primal insertion order. Only otherwise discarded normal momentum
// rows enter the optional, boundary-sized reaction matrix.
fn momentum_entry(
    matrix: &mut Coo,
    reaction: &mut Option<&mut ReactionAssembly>,
    constraints: &[Option<f64>],
    row: usize,
    column: usize,
    value: f64,
) {
    if constraints[row].is_none() {
        matrix.push(row, column, value);
    } else if let Some(reaction) = reaction {
        reaction.push(row, column, value);
    }
}

/// Solver parameters.
#[derive(Debug, Clone, Copy)]
pub struct FluxParams {
    /// Kinematic viscosity.
    pub nu: f64,
    /// SIP penalty constant (applied as σν/h per face).
    pub sigma: f64,
    /// Krylov tolerance.
    pub tol: f64,
    /// Krylov iteration cap.
    pub max_iters: usize,
}

impl Default for FluxParams {
    fn default() -> Self {
        FluxParams {
            nu: 1.0,
            sigma: 10.0,
            tol: 1e-10,
            max_iters: 40_000,
        }
    }
}

/// A discrete solution: velocity dofs (2 per edge) then pressures.
pub struct FluxSolution {
    /// Full dof vector.
    pub x: Vec<f64>,
    /// Velocity dof count (2 × edges).
    pub n_u: usize,
    /// GMRES iterations of the last solve.
    pub iters: usize,
    /// Final Euclidean relative residual of the original assembled equations.
    pub rel_residual: f64,
    /// Relative residual after dividing each equation and load by the largest
    /// absolute entry in its matrix row. This protects constraint equations
    /// from being hidden by large viscous momentum loads.
    /// Linear solves also retain the maximum relative defect of the equations
    /// after translating each component's constant pressure origin, so a large
    /// traction pressure cannot hide a small flow-driving load. The final check
    /// uses the returned pressure, including rounding during datum restoration.
    pub scaled_rel_residual: f64,
}

impl FluxSolution {
    /// Both independently recomputed equation defects satisfy the tolerance.
    #[must_use]
    pub fn converged(&self, tolerance: f64) -> bool {
        tolerance.is_finite()
            && tolerance > 0.0
            && self.rel_residual.is_finite()
            && self.scaled_rel_residual.is_finite()
            && self.rel_residual <= tolerance
            && self.scaled_rel_residual <= tolerance
    }
}

// Keep linear-solve diagnostics and the measured update distinct from the
// independently reassembled steady equations used for nonlinear acceptance.
pub(crate) struct SteadyPicardReport {
    pub(crate) solution: FluxSolution,
    pub(crate) iterations: usize,
    pub(crate) update: f64,
    pub(crate) nonlinear_residual: f64,
}

/// Accepted fully implicit generalized-Newtonian time step. The nonlinear
/// residual is independently reassembled at the returned velocity and viscosity.
pub struct FluxRheologyStep {
    /// Accepted endpoint velocity and pressure.
    pub solution: FluxSolution,
    /// Coupled viscosity/convection iterations.
    pub iterations: usize,
    /// Last relative velocity update.
    pub relative_update: f64,
    /// Larger of the original and row-equilibrated relative residuals of the
    /// independently reassembled nonlinear BDF1 equations.
    pub nonlinear_residual: f64,
}

/// A refused implicit step leaves the caller's previous state intact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluxRheologyError {
    /// Invalid dimensions, timestep or numerical controls.
    Invalid(&'static str),
    /// Prescribed normal boundary moments violate global mass conservation.
    IncompatibleBoundaryFlux {
        /// Connected fluid component (ordered by its first triangle).
        component: usize,
        /// Signed integrated outward boundary velocity.
        net_flux: f64,
        /// Integrated absolute normal-velocity contributions used for scaling.
        absolute_flux: f64,
    },
    /// Unconverged linearized saddle solve or nonfinite solver output.
    LinearConvergence {
        /// Picard iteration that failed.
        iteration: usize,
        /// Relative linear residual.
        residual: f64,
    },
    /// The coupled constitutive/momentum iteration exhausted its budget.
    NonlinearConvergence {
        /// Completed Picard iterations.
        iterations: usize,
        /// Last relative velocity update.
        relative_update: f64,
        /// Reassembled nonlinear residual at the last candidate.
        residual: f64,
    },
}

impl core::fmt::Display for FluxRheologyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Invalid(message) => write!(f, "implicit rheology: {message}"),
            Self::IncompatibleBoundaryFlux {
                component,
                net_flux,
                absolute_flux,
            } => write!(
                f,
                "implicit rheology: component {component} has incompatible boundary flux {net_flux} (absolute contributions {absolute_flux})"
            ),
            Self::LinearConvergence {
                iteration,
                residual,
            } => write!(
                f,
                "implicit rheology: linear solve {iteration} failed (residual {residual})"
            ),
            Self::NonlinearConvergence {
                iterations,
                relative_update,
                residual,
            } => write!(
                f,
                "implicit rheology: exhausted {iterations} iterations (update {relative_update}, nonlinear residual {residual})"
            ),
        }
    }
}

impl std::error::Error for FluxRheologyError {}

/// The assembled operator pieces for one mesh.
pub struct FluxSystem<'m> {
    /// The mesh.
    pub mesh: &'m TriMesh,
    /// Per-cell bases (built once).
    pub bases: Vec<CellBasis>,
    /// Velocity dof count.
    pub n_u: usize,
    /// Total dof count (velocity + pressure).
    pub n: usize,
    /// Edge-connected fluid components, prepared once for every solver path.
    pub(crate) pressure_component: Vec<usize>,
    /// First triangle in each component, in increasing triangle order.
    pressure_roots: Vec<usize>,
    // Signed local f = 2 Omega_z [1/s], zero on the original inertial path.
    coriolis_parameter_s_inv: f64,
    // Shared by scalar transport and every conservative momentum owner.
    density_reconstruction: transport::density::DensityReconstruction,
}

impl<'m> FluxSystem<'m> {
    /// Precompute the per-cell bases.
    #[must_use]
    pub fn new(mesh: &'m TriMesh) -> FluxSystem<'m> {
        let bases = (0..mesh.tris.len()).map(|t| cell_basis(mesh, t)).collect();
        let n_u = 2 * mesh.edges.len();
        let mut pressure_component = vec![usize::MAX; mesh.tris.len()];
        let mut pressure_roots = Vec::new();
        let mut stack = Vec::new();
        for start in 0..mesh.tris.len() {
            if pressure_component[start] != usize::MAX {
                continue;
            }
            let component = pressure_roots.len();
            pressure_roots.push(start);
            pressure_component[start] = component;
            stack.push(start);
            while let Some(cell) = stack.pop() {
                for &(edge, _) in &mesh.tri_edges[cell] {
                    let adjacent = mesh.edges[edge].tris;
                    let other = if adjacent.0 == cell {
                        adjacent.1
                    } else {
                        adjacent.0
                    };
                    if other != usize::MAX && pressure_component[other] == usize::MAX {
                        pressure_component[other] = component;
                        stack.push(other);
                    }
                }
            }
        }
        FluxSystem {
            mesh,
            bases,
            n_u,
            n: n_u + mesh.tris.len(),
            pressure_component,
            pressure_roots,
            coriolis_parameter_s_inv: 0.0,
            density_reconstruction: transport::density::DensityReconstruction::DonorCell,
        }
    }

    /// Configure constant planar Coriolis coupling for frame-relative velocity.
    ///
    /// The signed parameter is f = 2 Omega_z [1/s]. The momentum equation gains
    /// +f J u on the left, with J(u_x, u_y) = (-u_y, u_x): positive f turns an
    /// unforced velocity clockwise. Velocity, boundary data and loads use the
    /// same local frame. Centrifugal, Euler and origin acceleration, when
    /// applicable, remain explicit contributions to the existing body force.
    ///
    /// The native BDM operator integrates this skew coupling with the same
    /// current density metric as inertia. It contributes no instantaneous
    /// kinetic-energy work or viscous heat. BDF1 and BDF2 retain their existing
    /// time discretization; in particular, BDF1 damps inertial oscillations.
    /// Zero skips all additional assembly and preserves the original path.
    ///
    /// This is a local f-plane model on the fixed chart. The translating and
    /// rigid ALE owners interpret velocities relative to WORLD and refuse a
    /// nonzero parameter rather than mix their distinct coordinate laws.
    ///
    /// # Errors
    /// Refuses a nonfinite parameter. Checked assembly also refuses arithmetic
    /// overflow before publishing an operator or a solved field.
    pub fn with_coriolis_parameter(
        mut self,
        parameter_s_inv: f64,
    ) -> Result<Self, boundary::StokesBoundaryError> {
        if !parameter_s_inv.is_finite() {
            return Err(boundary::StokesBoundaryError::InvalidInput(
                "finite signed Coriolis parameter in inverse seconds required",
            ));
        }
        self.coriolis_parameter_s_inv = parameter_s_inv;
        Ok(self)
    }

    /// Configured signed local f = 2 Omega_z [1/s], zero by default.
    #[must_use]
    pub const fn coriolis_parameter(&self) -> f64 {
        self.coriolis_parameter_s_inv
    }

    /// Number of independently connected pressure domains.
    #[must_use]
    pub fn pressure_component_count(&self) -> usize {
        self.pressure_roots.len()
    }

    /// Triangle-to-component map, ordered by each component's first triangle.
    /// Vertex-only contact does not connect fluid pressure domains.
    #[must_use]
    pub fn pressure_components(&self) -> &[usize] {
        &self.pressure_component
    }

    /// Global velocity dof of (triangle-local dof i) on triangle `t`.
    fn dof(&self, t: usize, i: usize) -> usize {
        let (e, _) = self.mesh.tri_edges[t][i / 2];
        2 * e + (i % 2)
    }

    /// Assemble the Stokes operator and rhs for body force `f` and
    /// boundary velocity `g` (fully weak). `advect` optionally adds
    /// upwinded convection with the given BDM1 field (Picard).
    ///
    /// Returns (matrix, rhs).
    #[must_use]
    #[allow(clippy::too_many_lines)] // cell + face + boundary assembly, one narrative
    pub fn assemble(
        &self,
        params: FluxParams,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        advect: Option<&[f64]>,
    ) -> (Csr, Vec<f64>) {
        self.assemble_transient(params, f, g, advect, 0.0, None)
    }

    /// Assemble with an optional BDF1 mass term: `inv_dt`*M added to
    /// the velocity block and `inv_dt`*M*`uprev` to the rhs.
    #[must_use]
    #[allow(clippy::too_many_lines)] // cell + face + boundary assembly, one narrative
    pub fn assemble_transient(
        &self,
        params: FluxParams,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        advect: Option<&[f64]>,
        inv_dt: f64,
        uprev: Option<&[f64]>,
    ) -> (Csr, Vec<f64>) {
        self.assemble_operator(
            params, None, f, g, advect, inv_dt, uprev, None, None, None, None,
        )
    }

    /// Assemble `-div(2 nu D(u)) + grad(p) = f`, with
    /// `D(u) = (grad(u) + grad(u)^T)/2`. The viscosity callback receives
    /// the cell index and physical quadrature point, so jumps between
    /// materials have unambiguous one-sided traces. It returns positive
    /// finite kinematic viscosity [m²/s] for a constant reference density;
    /// `params.nu` is unused. Temperature-dependent dynamic viscosity must
    /// be divided by that same reference density, not a local density.
    ///
    /// Both volume stresses and face tractions use the symmetric gradient.
    /// Weighted SIP uses harmonic viscosity/normal-cell-height penalties
    /// across interfaces. Viscosity is evaluated once per quadrature point,
    /// outside the basis-pair loops. The existing constant-viscosity
    /// vector-Laplacian entry point remains available through `assemble`.
    ///
    /// # Panics
    /// If viscosity or the SIP penalty is not positive and finite.
    #[must_use]
    pub fn assemble_variable_viscosity(
        &self,
        params: FluxParams,
        viscosity: &dyn Fn(usize, [f64; 2]) -> f64,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        advect: Option<&[f64]>,
    ) -> (Csr, Vec<f64>) {
        self.assemble_viscous_transient(params, viscosity, f, g, advect, 0.0, None)
    }

    /// Variable-viscosity symmetric-stress assembly with the same BDF1
    /// mass term and previous-velocity load as `assemble_transient`.
    /// The caller supplies the viscosity at the implicit time level (or a
    /// declared lagged field), including any nonlinear constitutive update.
    ///
    /// # Panics
    /// If viscosity or the SIP penalty is not positive and finite.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_viscous_transient(
        &self,
        params: FluxParams,
        viscosity: &dyn Fn(usize, [f64; 2]) -> f64,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        advect: Option<&[f64]>,
        inv_dt: f64,
        uprev: Option<&[f64]>,
    ) -> (Csr, Vec<f64>) {
        assert!(
            params.sigma.is_finite() && params.sigma > 0.0,
            "SIP penalty must be positive and finite"
        );
        self.assemble_operator(
            params,
            Some(viscosity),
            f,
            g,
            advect,
            inv_dt,
            uprev,
            None,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn assemble_operator(
        &self,
        params: FluxParams,
        viscosity: Option<&dyn Fn(usize, [f64; 2]) -> f64>,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        advect: Option<&[f64]>,
        inv_dt: f64,
        uprev: Option<&[f64]>,
        history_rotation: Option<[f64; 2]>,
        boundary: Option<&boundary::AdmittedBoundary>,
        darcy: Option<&[porous::DarcyDrag]>,
        reactions: Option<&mut ReactionAssembly>,
    ) -> (Csr, Vec<f64>) {
        self.assemble_operator_with_inertia(
            params,
            viscosity,
            &|_, point| f(point),
            g,
            advect,
            inv_dt,
            uprev,
            history_rotation,
            boundary,
            darcy.map(porous::CellResistance::Darcy),
            reactions,
            None,
            None,
        )
    }

    // An optional fixed density metric changes only the consistent inertia.
    // Its admitted weights follow the original six-point cell quadrature.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn assemble_operator_with_inertia(
        &self,
        params: FluxParams,
        viscosity: Option<&dyn Fn(usize, [f64; 2]) -> f64>,
        f: &dyn Fn(usize, [f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        advect: Option<&[f64]>,
        inv_dt: f64,
        uprev: Option<&[f64]>,
        history_rotation: Option<[f64; 2]>,
        boundary: Option<&boundary::AdmittedBoundary>,
        resistance: Option<porous::CellResistance<'_>>,
        mut reactions: Option<&mut ReactionAssembly>,
        inertia_weights: Option<&[[f64; 6]]>,
        conservative: Option<&boundary::conservative::ConservativeMomentum>,
    ) -> (Csr, Vec<f64>) {
        let workers = parallel::assembly_workers();
        if workers > 1
            && self.mesh.tris.len() > parallel::CELL_TILE
            && self.n > 0
            && reactions.is_none()
            && conservative.is_none()
        {
            if let Some(assembled) = parallel::assemble_operator_with_inertia_tiled(
                self,
                params,
                viscosity,
                f,
                g,
                advect,
                inv_dt,
                uprev,
                history_rotation,
                boundary,
                resistance,
                inertia_weights,
                workers,
            ) {
                return assembled;
            }
        }
        let mesh = self.mesh;
        let nu = params.nu;
        let symmetric_stress = viscosity.is_some();
        let mut coo = Coo::new(self.n, self.n);
        let mut rhs = vec![0.0f64; self.n];
        // Velocity-edge normal moments are the BDM dofs, so u·n = g·n
        // is strong. Natural total-traction edges retain their normal dofs:
        // the boundary stress is supplied on the RHS, including pressure.
        // Each all-velocity component has one redundant continuity row,
        // replaced by a zero pressure datum. A traction in another component
        // cannot determine this component's independent pressure constant.
        let mut con: Vec<Option<f64>> = vec![None; self.n];
        for (e, edge) in mesh.edges.iter().enumerate() {
            if edge.tris.1 != usize::MAX || boundary.is_some_and(|data| data.is_traction(e)) {
                continue;
            }
            let (va, vb) = (mesh.verts[edge.verts.0], mesh.verts[edge.verts.1]);
            let nrm = edge.normal;
            let mut m0 = 0.0;
            let mut m1 = 0.0;
            for (q, (gx, w)) in crate::bdm::edge_gauss_pub(va, vb).into_iter().enumerate() {
                let gv = boundary.map_or_else(|| g(gx), |data| data.velocity(e, q));
                let gn = gv[0] * nrm[0] + gv[1] * nrm[1];
                let sl = ((gx[0] - va[0]) * (vb[0] - va[0]) + (gx[1] - va[1]) * (vb[1] - va[1]))
                    / (edge.len * edge.len)
                    - 0.5;
                m0 += w * gn / edge.len;
                m1 += w * gn * sl / edge.len;
            }
            con[2 * e] = Some(m0);
            con[2 * e + 1] = Some(m1);
        }
        for (component, &root) in self.pressure_roots.iter().enumerate() {
            if boundary.is_none_or(|data| !data.has_traction[component]) {
                con[self.n_u + root] = Some(0.0);
            }
        }
        // --- Cell terms: viscous stress, div coupling, load.
        for t in 0..mesh.tris.len() {
            let basis = &self.bases[t];
            let area = mesh.areas[t];
            let p: [[f64; 2]; 3] = core::array::from_fn(|k| mesh.verts[mesh.tris[t][k]]);
            // BDM1 gradients are constant: integrate the constitutive
            // coefficient only once, then reuse it for all 36 pairs.
            let integrated_nu = viscosity.map_or(nu * area, |field| {
                tri_quad(p, area)
                    .into_iter()
                    .map(|(q, w)| w * positive_viscosity(field(t, q)))
                    .sum::<f64>()
            });
            let drag_terms = resistance.map(|law| law.local_matrix_and_load(t, basis, p, area));
            let mut mass_quadrature = tri_quad(p, area);
            if let Some(weights) = inertia_weights {
                for (q, (_, weight)) in mass_quadrature.iter_mut().enumerate() {
                    *weight = weights[t][q];
                }
            }
            if self.coriolis_parameter_s_inv != 0.0 {
                // BDM coefficients are normal moments, not Cartesian pairs.
                // Integrate f * v.Ju in the ORIGINAL physical vector basis,
                // using the current inertia weights even for transported rho.
                // Accumulate each pair once and mirror it: the local operator
                // is exactly skew with a zero diagonal before constraints.
                let mut coriolis = [[0.0; 6]; 6];
                for (point, weight) in mass_quadrature {
                    let values: [[f64; 2]; 6] =
                        core::array::from_fn(|i| eval_basis(basis, i, point));
                    let scaled_weight = weight * self.coriolis_parameter_s_inv;
                    for i in 0..6 {
                        for j in (i + 1)..6 {
                            coriolis[i][j] += scaled_weight
                                * (values[i][1] * values[j][0] - values[i][0] * values[j][1]);
                        }
                    }
                }
                for (i, row) in coriolis.iter().enumerate() {
                    for (j, &value) in row.iter().enumerate().skip(i + 1) {
                        if value != 0.0 {
                            let (gi, gj) = (self.dof(t, i), self.dof(t, j));
                            momentum_entry(&mut coo, &mut reactions, &con, gi, gj, value);
                            momentum_entry(&mut coo, &mut reactions, &con, gj, gi, -value);
                        }
                    }
                }
            }
            // A rigid moving chart changes vector axes between time levels.
            // Integrate Q*u_old from its ORIGINAL cell field; rotating edge
            // coefficients would mix discontinuous tangential traces into
            // normal moments and is not an H(div) history transformation.
            // Six loads per cell reuse the original mass quadrature, with no
            // remap, global projection or second matrix.
            let rotated_history = history_rotation.zip(uprev).map(|([c, s], previous)| {
                let mut load = [0.0; 6];
                for (q, weight) in mass_quadrature {
                    let mut old = [0.0; 2];
                    let values: [[f64; 2]; 6] = core::array::from_fn(|j| eval_basis(basis, j, q));
                    for (j, value) in values.iter().enumerate() {
                        let coefficient = previous[self.dof(t, j)];
                        old[0] += coefficient * value[0];
                        old[1] += coefficient * value[1];
                    }
                    let rotated = [
                        c.mul_add(old[0], -s * old[1]),
                        s.mul_add(old[0], c * old[1]),
                    ];
                    for (i, value) in values.iter().enumerate() {
                        load[i] +=
                            inv_dt * weight * (value[0] * rotated[0] + value[1] * rotated[1]);
                    }
                }
                load
            });
            for i in 0..6 {
                let gi = self.dof(t, i);
                // Load.
                let mut fi = 0.0;
                for (q, w) in tri_quad(p, area) {
                    let v = eval_basis(basis, i, q);
                    let fv = f(t, q);
                    fi += w * (fv[0] * v[0] + fv[1] * v[1]);
                }
                rhs[gi] += fi;
                if let Some((_, load)) = &drag_terms {
                    if load[i] != 0.0 {
                        rhs[gi] += load[i];
                    }
                }
                if con[gi].is_none() || reactions.is_some() {
                    for j in 0..6 {
                        let gj = self.dof(t, j);
                        let mut visc = 0.0;
                        for r in 0..2 {
                            for c in 0..2 {
                                visc += basis.grad[i][r][c] * basis.grad[j][r][c];
                                if symmetric_stress {
                                    visc += basis.grad[i][r][c] * basis.grad[j][c][r];
                                }
                            }
                        }
                        let value = integrated_nu * visc;
                        momentum_entry(
                            &mut coo,
                            &mut reactions,
                            &con,
                            gi,
                            gj,
                            drag_terms
                                .as_ref()
                                .map_or(value, |(drag, _)| value + drag[i][j]),
                        );
                    }
                }
                // The defining mean normal moment gives the integrated
                // divergence EXACTLY: sign*edge length for even DOFs, zero
                // for odd DOFs. Reconstructed basis derivatives can lose this
                // Gauss identity through cancellation. Use the same shared
                // edge coefficient for B, its transpose and pressure reactions.
                if i % 2 == 0 {
                    let (edge, sign) = mesh.tri_edges[t][i / 2];
                    let integrated_div = sign * mesh.edges[edge].len;
                    let pdof = self.n_u + t;
                    if con[pdof].is_none() {
                        coo.push(pdof, gi, -integrated_div);
                    }
                    momentum_entry(&mut coo, &mut reactions, &con, gi, pdof, -integrated_div);
                }
                // BDF1 mass: (1/dt)(u, v) and (1/dt)(u_prev, v).
                if inv_dt > 0.0 && (con[gi].is_none() || reactions.is_some()) {
                    for j in 0..6 {
                        let gj = self.dof(t, j);
                        let mut mij = 0.0;
                        for (q, w) in mass_quadrature {
                            let bi = eval_basis(basis, i, q);
                            let bj = eval_basis(basis, j, q);
                            mij += w * (bi[0] * bj[0] + bi[1] * bj[1]);
                        }
                        momentum_entry(&mut coo, &mut reactions, &con, gi, gj, inv_dt * mij);
                        if history_rotation.is_none() {
                            if let Some(up) = uprev {
                                rhs[gi] += inv_dt * mij * up[gj];
                            }
                        }
                    }
                    if let Some(load) = &rotated_history {
                        rhs[gi] += load[i];
                    }
                }
            }
        }
        // --- Face terms.
        for (e, edge) in mesh.edges.iter().enumerate() {
            let (t0, t1) = edge.tris;
            let h = edge.len;
            let n = edge.normal;
            let (va, vb) = (mesh.verts[edge.verts.0], mesh.verts[edge.verts.1]);
            let gauss = crate::bdm::edge_gauss_pub(va, vb);
            if t1 == usize::MAX {
                if let Some(data) = boundary.filter(|data| data.is_traction(e)) {
                    // Natural total stress t = (2 nu D(u) - p I)n.
                    // No SIP or pressure-boundary matrix term remains here.
                    for (q, (gx, w)) in gauss.into_iter().enumerate() {
                        let traction = data.traction(e, q);
                        for i in 0..6 {
                            let gi = self.dof(t0, i);
                            if con[gi].is_none() || reactions.is_some() {
                                rhs[gi] += total_traction_dof_load(
                                    e,
                                    gi,
                                    q,
                                    w,
                                    n,
                                    traction,
                                    &self.bases[t0],
                                    i,
                                    gx,
                                );
                            }
                        }
                    }
                    continue;
                }
                if let Some(beta) = boundary.and_then(|data| data.tangential_resistance(e)) {
                    // Navier slip: the normal BDM moments are already strong.
                    // The original symmetric-stress volume/interior owner is
                    // unchanged. This tangential resistance IS the wall law,
                    // so no Dirichlet consistency or artificial penalty belongs
                    // on this face. Two Gauss points integrate the affine traces.
                    if beta == 0.0 {
                        continue;
                    }
                    let tangent = [-n[1], n[0]];
                    for (q, (gx, w)) in gauss.into_iter().enumerate() {
                        let wall = boundary.expect("admitted slip").velocity(e, q);
                        let wall_t = wall[0] * tangent[0] + wall[1] * tangent[1];
                        let weight_beta = w * beta;
                        let traces = core::array::from_fn::<_, 6, _>(|i| {
                            let v = eval_basis(&self.bases[t0], i, gx);
                            v[0] * tangent[0] + v[1] * tangent[1]
                        });
                        for (i, &vi_t) in traces.iter().enumerate() {
                            let gi = self.dof(t0, i);
                            for (j, &vj_t) in traces.iter().enumerate() {
                                let gj = self.dof(t0, j);
                                momentum_entry(
                                    &mut coo,
                                    &mut reactions,
                                    &con,
                                    gi,
                                    gj,
                                    weight_beta * vi_t * vj_t,
                                );
                            }
                            rhs[gi] += weight_beta * wall_t * vi_t;
                        }
                    }
                    continue;
                }
                // Velocity boundary: weak tangential data (normal is strong).
                for (q, (gx, w)) in gauss.into_iter().enumerate() {
                    let gval = boundary.map_or_else(|| g(gx), |data| data.velocity(e, q));
                    let local_nu = viscosity.map_or(nu, |field| positive_viscosity(field(t0, gx)));
                    let normal_height = if symmetric_stress {
                        2.0 * mesh.areas[t0] / h
                    } else {
                        h
                    };
                    let penalty = params.sigma * local_nu / normal_height;
                    if let Some(reactions) = &mut reactions {
                        reactions.viscosity(e, q, local_nu, penalty);
                    }
                    for i in 0..6 {
                        let gi = self.dof(t0, i);
                        let vi = eval_basis(&self.bases[t0], i, gx);
                        let gni = viscous_normal(self.bases[t0].grad[i], n, symmetric_stress);
                        for j in 0..6 {
                            let gj = self.dof(t0, j);
                            let vj = eval_basis(&self.bases[t0], j, gx);
                            let gnj = viscous_normal(self.bases[t0].grad[j], n, symmetric_stress);
                            let val = -local_nu * (gnj[0] * vi[0] + gnj[1] * vi[1])
                                - local_nu * (gni[0] * vj[0] + gni[1] * vj[1])
                                + penalty * (vi[0] * vj[0] + vi[1] * vj[1]);
                            momentum_entry(&mut coo, &mut reactions, &con, gi, gj, w * val);
                        }
                        // rhs consistency + penalty with g.
                        let val = -local_nu * (gni[0] * gval[0] + gni[1] * gval[1])
                            + penalty * (vi[0] * gval[0] + vi[1] * gval[1]);
                        rhs[gi] += w * val;
                    }
                }
            } else {
                // Interior SIP with full jumps (normal jump ≡ 0 by
                // conformity): sides (t0, +), (t1, −).
                let cells = [t0, t1];
                let side_sign = [1.0f64, -1.0f64];
                for (gx, w) in gauss {
                    let (traction_scale, penalty) =
                        viscosity.map_or(([0.5 * nu; 2], params.sigma * nu / h), |field| {
                            let nus = cells.map(|t| positive_viscosity(field(t, gx)));
                            let delta = core::array::from_fn::<_, 2, _>(|s| {
                                nus[s] * h / (2.0 * mesh.areas[cells[s]])
                            });
                            // Opposite-side weights avoid locking the
                            // less viscous material to its stiff neighbor.
                            // Scale before adding to avoid delta0*delta1.
                            let scale = delta[0].max(delta[1]);
                            let d = delta.map(|value| value / scale);
                            let weights = [d[1] / (d[0] + d[1]), d[0] / (d[0] + d[1])];
                            let harmonic = 2.0 * delta[0].min(delta[1]) / (1.0 + d[0].min(d[1]));
                            (
                                [weights[0] * nus[0], weights[1] * nus[1]],
                                params.sigma * harmonic,
                            )
                        });
                    // Weighted one-sided viscous tractions.
                    for (sa, &ta) in cells.iter().enumerate() {
                        for i in 0..6 {
                            let gi = self.dof(ta, i);
                            let va_ = eval_basis(&self.bases[ta], i, gx);
                            let ga_ = viscous_normal(self.bases[ta].grad[i], n, symmetric_stress);
                            for (sb, &tb) in cells.iter().enumerate() {
                                for j in 0..6 {
                                    let gj = self.dof(tb, j);
                                    let vb_ = eval_basis(&self.bases[tb], j, gx);
                                    let gb_ =
                                        viscous_normal(self.bases[tb].grad[j], n, symmetric_stress);
                                    // −{τ(u)n}·[[v]] − {τ(v)n}·[[u]] + penalty [[u]]·[[v]]
                                    let jump_v = side_sign[sa];
                                    let jump_u = side_sign[sb];
                                    let val = -traction_scale[sb]
                                        * (gb_[0] * va_[0] + gb_[1] * va_[1])
                                        * jump_v
                                        - traction_scale[sa]
                                            * (ga_[0] * vb_[0] + ga_[1] * vb_[1])
                                            * jump_u
                                        + penalty
                                            * (va_[0] * vb_[0] + va_[1] * vb_[1])
                                            * jump_v
                                            * jump_u;
                                    momentum_entry(&mut coo, &mut reactions, &con, gi, gj, w * val);
                                }
                            }
                        }
                    }
                }
            }
        }
        // --- Convection (Picard): −∫(u⊗w):∇v + face upwinding.
        if let Some(wfield) = advect {
            self.add_convection(
                &mut coo,
                &mut rhs,
                wfield,
                g,
                &con,
                boundary,
                reactions.as_deref_mut(),
            );
        }
        if let Some(transport) = conservative {
            transport.add_operator(
                self,
                &mut coo,
                &mut rhs,
                &con,
                boundary.expect("conservative momentum owns admitted boundaries"),
                reactions.as_deref_mut(),
            );
        }
        if let Some(reactions) = reactions {
            reactions.capture_rhs(&rhs);
        }
        // Constrained rows last: identity diagonal, prescribed value.
        for (d, c) in con.iter().enumerate() {
            if let Some(v) = c {
                coo.push(d, d, 1.0);
                rhs[d] = *v;
            }
        }
        (coo.assemble(), rhs)
    }

    /// Upwinded DG convection linearized about `wfield`.
    #[allow(clippy::too_many_arguments)]
    fn add_convection(
        &self,
        coo: &mut Coo,
        rhs: &mut [f64],
        wfield: &[f64],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        con: &[Option<f64>],
        boundary: Option<&boundary::AdmittedBoundary>,
        mut reactions: Option<&mut ReactionAssembly>,
    ) {
        let mesh = self.mesh;
        let w_at = |t: usize, x: [f64; 2]| -> [f64; 2] {
            let mut v = [0.0f64; 2];
            for i in 0..6 {
                let d = self.dof(t, i);
                let b = eval_basis(&self.bases[t], i, x);
                v[0] += wfield[d] * b[0];
                v[1] += wfield[d] * b[1];
            }
            v
        };
        // Cell term: −∫ (u ⊗ w) : ∇v.
        for t in 0..mesh.tris.len() {
            let p: [[f64; 2]; 3] = core::array::from_fn(|k| mesh.verts[mesh.tris[t][k]]);
            let dofs: [usize; 6] = core::array::from_fn(|i| self.dof(t, i));
            let matrix = convection_cell_matrix(
                &self.bases[t],
                p,
                mesh.areas[t],
                dofs.map(|dof| wfield[dof]),
            );
            for (row, &gi) in matrix.iter().zip(&dofs) {
                for (&value, &gj) in row.iter().zip(&dofs) {
                    momentum_entry(coo, &mut reactions, con, gi, gj, value);
                }
            }
        }
        // Face upwinding: ∫ (w·n) u_up · [[v]].
        for (edge_id, edge) in mesh.edges.iter().enumerate() {
            let (t0, t1) = edge.tris;
            let n = edge.normal;
            let (va, vb) = (mesh.verts[edge.verts.0], mesh.verts[edge.verts.1]);
            let open_policy = boundary.and_then(|data| data.open_policy(edge_id));
            let reservoir = boundary.and_then(|data| data.reservoir_velocity(edge_id));
            let slip = boundary
                .and_then(|data| data.tangential_resistance(edge_id))
                .is_some();
            let prescribed = (t1 == usize::MAX && open_policy.is_none() && !slip).then(|| {
                let points = crate::bdm::edge_gauss_pub(va, vb);
                core::array::from_fn(|q| {
                    boundary.map_or_else(|| g(points[q].0), |data| data.velocity(edge_id, q))
                })
            });
            for (gx, wq, fraction) in
                convection_edge_quadrature(va, vb, [wfield[2 * edge_id], wfield[2 * edge_id + 1]])
            {
                let wv = w_at(t0, gx); // normal-continuous: either side works
                let wn = wv[0] * n[0] + wv[1] * n[1];
                if t1 == usize::MAX {
                    // Boundary: inflow (wn < 0) brings g, outflow takes
                    // the interior trace.
                    for i in 0..6 {
                        let gi = self.dof(t0, i);
                        let vi = eval_basis(&self.bases[t0], i, gx);
                        if con[gi].is_some() && reactions.is_none() {
                            continue;
                        }
                        if wn >= 0.0 || slip || (open_policy.is_some() && reservoir.is_none()) {
                            // Slip does not prescribe incoming tangential
                            // momentum: use the interior trace on either sign.
                            // An impermeable wall has zero relative normal flux.
                            // Natural traction uses the interior trace even
                            // during inflow. The explicit dissipative policy
                            // adds -min(w.n,0) u to this conservative flux,
                            // equivalent to stress t + min(w.n,0) u.
                            let normal_flux = match open_policy {
                                Some(boundary::OpenBoundaryPolicy::DissipativeBackflow) => {
                                    wn.max(0.0)
                                }
                                _ => wn,
                            };
                            for j in 0..6 {
                                let gj = self.dof(t0, j);
                                let uj = eval_basis(&self.bases[t0], j, gx);
                                momentum_entry(
                                    coo,
                                    &mut reactions,
                                    con,
                                    gi,
                                    gj,
                                    wq * normal_flux * (uj[0] * vi[0] + uj[1] * vi[1]),
                                );
                            }
                        } else {
                            let gval = convection_boundary_trace(
                                reservoir.or(prescribed).expect("admitted inflow samples"),
                                fraction,
                            );
                            rhs[gi] -= wq * wn * (gval[0] * vi[0] + gval[1] * vi[1]);
                        }
                    }
                    continue;
                }
                // Interior: upwind side by sign(wn) (wn is outward from
                // t0 by the global normal convention).
                let up = if wn >= 0.0 { t0 } else { t1 };
                let cells = [t0, t1];
                let side_sign = [1.0f64, -1.0f64];
                for (sa, &ta) in cells.iter().enumerate() {
                    for i in 0..6 {
                        let gi = self.dof(ta, i);
                        let vi = eval_basis(&self.bases[ta], i, gx);
                        for j in 0..6 {
                            let gj = self.dof(up, j);
                            let uj = eval_basis(&self.bases[up], j, gx);
                            momentum_entry(
                                coo,
                                &mut reactions,
                                con,
                                gi,
                                gj,
                                wq * wn * (uj[0] * vi[0] + uj[1] * vi[1]) * side_sign[sa],
                            );
                        }
                    }
                }
            }
        }
    }

    /// Solve an assembled system: dense LU below the fixture cutoff,
    /// sparse block-preconditioned FGMRES above it. Both routes report
    /// the residual of the original assembled equations. Each route removes
    /// constant component pressure origins before solving and checks that the
    /// returned absolute pressures retain the resolved pressure differences.
    ///
    /// # Panics
    /// If the dense factorization hits a zero pivot (singular system).
    #[must_use]
    pub fn solve_linear(&self, a: &Csr, rhs: &[f64], params: FluxParams) -> FluxSolution {
        self.solve_linear_result(a, rhs, params)
            .expect("saddle system nonsingular")
    }

    fn solve_linear_result(
        &self,
        a: &Csr,
        rhs: &[f64],
        params: FluxParams,
    ) -> Result<FluxSolution, boundary::StokesBoundaryError> {
        if self.n <= 1500 {
            let original_rhs = rhs;
            let origin = sparse::pressure_origin(self, a, rhs);
            let rhs = origin.shifted_rhs.as_slice();
            let pressure_offsets = origin.offsets;
            let mut flat = a.to_dense();
            let mut x = rhs.to_vec();
            // Isolate prescribed velocity moments and pressure pins before
            // factorization. Leaving their columns in the free equations lets
            // pivoting contaminate exact zero wall flux with roundoff. This is
            // ordinary elimination of known values; the original CSR operator
            // and its reaction rows remain unchanged.
            let prescribed: Vec<bool> = (0..self.n)
                .map(|row| {
                    let (columns, values) = a.row(row);
                    columns == [row] && values == [1.0]
                })
                .collect();
            for row in 0..self.n {
                if prescribed[row] {
                    continue;
                }
                let (columns, values) = a.row(row);
                let mut reduced_rhs = fs_math::dd::Dd::from_f64(rhs[row]);
                for (&column, &value) in columns.iter().zip(values) {
                    if prescribed[column] {
                        reduced_rhs = reduced_rhs
                            - fs_math::dd::Dd::from_f64(value)
                                * fs_math::dd::Dd::from_f64(rhs[column]);
                        flat[row * self.n + column] = 0.0;
                    }
                }
                x[row] = reduced_rhs.to_f64();
            }
            let f = lu(&flat, self.n).map_err(|_| boundary::StokesBoundaryError::SingularSystem)?;
            f.solve(&mut x);
            let mut ax = vec![0.0f64; self.n];
            // Reuse the same LU for two residual corrections. Accumulate
            // the ORIGINAL CSR equations in double-double: ordinary SpMV
            // cancellation can conceal continuity defects near stagnation,
            // even while the global residual is already at f64 roundoff.
            // The solve count and original equations do not change.
            for _ in 0..2 {
                for (row, residual) in ax.iter_mut().enumerate() {
                    let (columns, values) = a.row(row);
                    let mut defect = fs_math::dd::Dd::from_f64(rhs[row]);
                    for (&column, &value) in columns.iter().zip(values) {
                        defect = defect
                            - fs_math::dd::Dd::from_f64(value)
                                * fs_math::dd::Dd::from_f64(x[column]);
                    }
                    *residual = defect.to_f64();
                }
                f.solve(&mut ax);
                for i in 0..self.n {
                    x[i] += ax[i];
                }
            }
            let (mut rel_residual, mut scaled_rel_residual) =
                sparse::residuals(a, rhs, &x, &mut ax);
            if pressure_offsets.iter().any(|offset| *offset != 0.0) {
                let shifted_residual = rel_residual.max(scaled_rel_residual);
                for (cell, &component) in self.pressure_component.iter().enumerate() {
                    x[self.n_u + cell] += pressure_offsets[component];
                }
                let (original_residual, original_scaled_residual) =
                    sparse::residuals(a, original_rhs, &x, &mut ax);
                rel_residual = original_residual;
                scaled_rel_residual = if origin.has_resolved_load {
                    // LU owns its factors. Reuse the now-unused dense input as
                    // returned-pressure scratch; no additional field is allocated.
                    flat.truncate(self.n);
                    let (returned_residual, returned_scaled_residual) =
                        sparse::returned_pressure_residuals(
                            self,
                            a,
                            rhs,
                            &pressure_offsets,
                            &x,
                            &mut flat,
                            &mut ax,
                        );
                    original_scaled_residual
                        .max(shifted_residual)
                        .max(returned_residual)
                        .max(returned_scaled_residual)
                } else {
                    original_scaled_residual
                };
            }
            return Ok(FluxSolution {
                x,
                n_u: self.n_u,
                iters: 0,
                rel_residual,
                scaled_rel_residual,
            });
        }
        Ok(self.solve_sparse(a, rhs, params))
    }

    /// Solve the transposed system with default linear-solver controls.
    /// Uses refined dense LU for small systems and sparse block FGMRES above
    /// the dense cutoff. Use `solve_adjoint_checked` for explicit tolerances,
    /// iteration budgets, convergence diagnostics and recoverable errors.
    ///
    /// # Panics
    /// On invalid input, detected singularity or failed convergence.
    #[must_use]
    pub fn solve_adjoint(&self, a: &Csr, j: &[f64]) -> Vec<f64> {
        self.solve_adjoint_checked(a, j, FluxParams::default())
            .expect("flow adjoint must converge")
            .multipliers
    }

    /// Picard iteration for steady NS: Stokes start, then relinearized
    /// convection. Early exit requires the velocity update and both original
    /// and row-scaled nonlinear endpoint residuals to meet `picard_tol`, with
    /// the last linear solve converged at `params.tol`.
    ///
    /// Returns (solution, Picard iterations, measured last relative update).
    /// The solution retains its LINEAR residuals. Reaching `max_picard` is
    /// not a nonlinear convergence certificate, even if the update is small.
    #[must_use]
    pub fn picard(
        &self,
        params: FluxParams,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        max_picard: usize,
        picard_tol: f64,
    ) -> (FluxSolution, usize, f64) {
        let report = self.picard_report(params, f, g, max_picard, picard_tol);
        (report.solution, report.iterations, report.update)
    }

    pub(crate) fn picard_report(
        &self,
        params: FluxParams,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        max_picard: usize,
        picard_tol: f64,
    ) -> SteadyPicardReport {
        let (a, rhs) = self.assemble(params, f, g, None);
        let initial = self.solve_linear(&a, &rhs, params);
        self.steady_picard(
            params,
            initial,
            &|velocity| self.assemble(params, f, g, Some(velocity)),
            max_picard,
            picard_tol,
        )
    }

    fn steady_picard(
        &self,
        params: FluxParams,
        mut solution: FluxSolution,
        assemble: &dyn Fn(&[f64]) -> (Csr, Vec<f64>),
        max_picard: usize,
        picard_tol: f64,
    ) -> SteadyPicardReport {
        let mut update = f64::INFINITY;
        let mut iterations = 0;
        let mut nonlinear_residual = f64::INFINITY;
        let mut endpoint = None;
        let mut residual = vec![0.0; self.n];
        for k in 0..max_picard {
            let (a, rhs) = endpoint
                .take()
                .unwrap_or_else(|| assemble(&solution.x[..self.n_u]));
            let next = self.solve_linear(&a, &rhs, params);
            let mut d2 = 0.0;
            let mut n2 = 0.0;
            for i in 0..self.n_u {
                d2 += (next.x[i] - solution.x[i]).powi(2);
                n2 += next.x[i].powi(2);
            }
            update = (d2 / n2.max(1e-300)).sqrt();
            solution = next;
            iterations = k + 1;
            if update < picard_tol || iterations == max_picard {
                let (a, rhs) = assemble(&solution.x[..self.n_u]);
                let (original, scaled) = sparse::residuals(&a, &rhs, &solution.x, &mut residual);
                nonlinear_residual = if original.is_finite() && scaled.is_finite() {
                    original.max(scaled)
                } else {
                    f64::INFINITY
                };
                if update < picard_tol
                    && nonlinear_residual <= picard_tol
                    && solution.converged(params.tol)
                {
                    break;
                }
                // The rejected endpoint is exactly the next frozen operator.
                endpoint = Some((a, rhs));
            }
        }
        SteadyPicardReport {
            solution,
            iterations,
            update,
            nonlinear_residual,
        }
    }

    /// Objective strain-rate invariant `sqrt(2 D:D)` [1/s] in each cell.
    /// BDM1 velocity is affine, so its gradient and rate are cellwise
    /// constant. Rigid translation and rigid rotation contribute no rate.
    ///
    /// # Panics
    /// If `velocity` is shorter than the velocity dof count.
    #[must_use]
    pub fn shear_rates(&self, velocity: &[f64]) -> Vec<f64> {
        assert!(velocity.len() >= self.n_u, "velocity dof count mismatch");
        self.bases
            .iter()
            .enumerate()
            .map(|(t, basis)| {
                let mut grad = [[0.0; 2]; 2];
                for i in 0..6 {
                    let u = velocity[self.dof(t, i)];
                    for (r, row) in grad.iter_mut().enumerate() {
                        for (c, value) in row.iter_mut().enumerate() {
                            *value += u * basis.grad[i][r][c];
                        }
                    }
                }
                (core::f64::consts::SQRT_2 * grad[0][0])
                    .hypot(core::f64::consts::SQRT_2 * grad[1][1])
                    .hypot(grad[0][1] + grad[1][0])
            })
            .collect()
    }

    /// Steady generalized-Newtonian Navier–Stokes: update both apparent
    /// viscosity and convection from the previous velocity. Early exit requires
    /// the relative velocity update and both nonlinear endpoint residuals to
    /// meet `picard_tol`, with the last linear solve converged at `params.tol`.
    ///
    /// `law(cell, point, shear_rate)` returns kinematic viscosity. The
    /// callback can capture a temperature/material field and evaluate a
    /// Carreau or regularized power law without a solver-specific fit.
    /// Its zero-shear value initializes the Stokes solve. Every iteration
    /// uses the full symmetric-stress operator, including face tractions.
    /// Returns the solution, iteration count, and measured last update.
    /// The solution retains its LINEAR residuals; exhausting the budget does
    /// not certify nonlinear convergence, even when the update is small.
    ///
    /// # Panics
    /// If constitutive values, penalty, or the convergence controls are invalid.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn picard_rheology(
        &self,
        params: FluxParams,
        law: &dyn Fn(usize, [f64; 2], f64) -> f64,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        max_picard: usize,
        picard_tol: f64,
    ) -> (FluxSolution, usize, f64) {
        assert!(
            max_picard > 0 && picard_tol.is_finite() && picard_tol > 0.0,
            "positive Picard budget and finite positive tolerance required"
        );
        let (a, rhs) = self.assemble_variable_viscosity(
            params,
            &|cell, point| law(cell, point, 0.0),
            f,
            g,
            None,
        );
        let initial = self.solve_linear(&a, &rhs, params);
        let report = self.steady_picard(
            params,
            initial,
            &|velocity| {
                let rates = self.shear_rates(velocity);
                self.assemble_variable_viscosity(
                    params,
                    &|cell, point| law(cell, point, rates[cell]),
                    f,
                    g,
                    Some(velocity),
                )
            },
            max_picard,
            picard_tol,
        );
        (report.solution, report.iterations, report.update)
    }

    /// One IMEX BDF1 step: implicit Stokes, convection lagged at the
    /// previous velocity (the H(div) flux w·n is single-valued, so the
    /// upwinding is well-posed without iteration).
    #[must_use]
    pub fn bdf1_step(
        &self,
        params: FluxParams,
        f: &dyn Fn([f64; 2]) -> [f64; 2],
        g: &dyn Fn([f64; 2]) -> [f64; 2],
        uprev: &[f64],
        dt: f64,
    ) -> FluxSolution {
        let (a, rhs) = self.assemble_transient(
            params,
            f,
            g,
            Some(&uprev[..self.n_u]),
            1.0 / dt,
            Some(uprev),
        );
        self.solve_linear(&a, &rhs, params)
    }

    /// One fully implicit generalized-Newtonian BDF1 step in seconds.
    /// Viscosity, symmetric traction and upwind convection all use the NEW
    /// velocity. `law(cell, point, shear_rate)` returns positive finite
    /// kinematic viscosity and can capture endpoint temperature/material data.
    /// Loads and boundary velocities also belong to that endpoint. Density
    /// remains the same constant reference density at both time levels.
    ///
    /// The previous velocity initializes Picard. Acceptance requires both a
    /// small velocity update and a small residual reassembled with the final
    /// constitutive state. A converged frozen-coefficient solve alone is not
    /// accepted. Residual reassembly is deferred until the update is small or
    /// the budget is exhausted, avoiding a second assembly on ordinary iterates.
    ///
    /// # Errors
    /// Refuses invalid controls/state, incompatible integrated boundary flux,
    /// unconverged linear or nonlinear solves, and nonfinite solver output.
    /// A refusal never mutates `previous_velocity`.
    /// # Panics
    /// Inherits positive-finite constitutive-law and nonsingular-mesh contracts
    /// from primitive assembly. Load and boundary samples must be finite.
    #[allow(clippy::too_many_arguments)]
    pub fn bdf1_rheology_step(
        &self,
        params: FluxParams,
        law: &dyn Fn(usize, [f64; 2], f64) -> f64,
        force: &dyn Fn([f64; 2]) -> [f64; 2],
        boundary: &dyn Fn([f64; 2]) -> [f64; 2],
        previous_velocity: &[f64],
        timestep_s: f64,
        maximum_iterations: usize,
        relative_tolerance: f64,
    ) -> Result<FluxRheologyStep, FluxRheologyError> {
        self.bdf1_rheology_step_checked(
            params,
            law,
            force,
            boundary,
            previous_velocity,
            timestep_s,
            maximum_iterations,
            relative_tolerance,
            &|| true,
        )
    }

    // Material owners retain their concrete query error outside the scalar
    // assembly callback. Stop after the already-started assembly, before any
    // linear solve; the owner returns its original error and publishes no state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bdf1_rheology_step_checked(
        &self,
        params: FluxParams,
        law: &dyn Fn(usize, [f64; 2], f64) -> f64,
        force: &dyn Fn([f64; 2]) -> [f64; 2],
        boundary: &dyn Fn([f64; 2]) -> [f64; 2],
        previous_velocity: &[f64],
        timestep_s: f64,
        maximum_iterations: usize,
        relative_tolerance: f64,
        source_is_valid: &dyn Fn() -> bool,
    ) -> Result<FluxRheologyStep, FluxRheologyError> {
        if self.mesh.tris.is_empty()
            || previous_velocity.len() != self.n_u
            || previous_velocity.iter().any(|value| !value.is_finite())
            || !timestep_s.is_finite()
            || timestep_s <= 0.0
            || !timestep_s.recip().is_finite()
            || maximum_iterations == 0
            || !relative_tolerance.is_finite()
            || relative_tolerance <= 0.0
            || !params.sigma.is_finite()
            || params.sigma <= 0.0
            || !params.tol.is_finite()
            || params.tol <= 0.0
            || params.max_iters == 0
        {
            return Err(FluxRheologyError::Invalid(
                "finite velocity dofs, positive timestep/tolerances and nonzero iteration budgets required",
            ));
        }
        // Each pressure pin omits one continuity equation. Its physical
        // compatibility follows from that component's boundary flux, not from
        // the residual of the pinned matrix. Use exactly the boundary moment
        // quadrature and outward normals used by assembly, with compensated
        // summation so a large balanced inflow/outflow is still admissible.
        let components = self.pressure_roots.len();
        let mut net_flux = vec![0.0; components];
        let mut compensation = vec![0.0; components];
        let mut absolute_flux = vec![0.0; components];
        for edge in &self.mesh.edges {
            if edge.tris.1 != usize::MAX {
                continue;
            }
            let component = self.pressure_component[edge.tris.0];
            let (va, vb) = (self.mesh.verts[edge.verts.0], self.mesh.verts[edge.verts.1]);
            for (point, weight) in crate::bdm::edge_gauss_pub(va, vb) {
                let velocity = boundary(point);
                let contributions = [
                    weight * velocity[0] * edge.normal[0],
                    weight * velocity[1] * edge.normal[1],
                ];
                if velocity
                    .iter()
                    .chain(contributions.iter())
                    .any(|v| !v.is_finite())
                {
                    return Err(FluxRheologyError::Invalid(
                        "boundary velocity must be finite",
                    ));
                }
                for value in contributions {
                    let corrected = value - compensation[component];
                    let sum = net_flux[component] + corrected;
                    compensation[component] = (sum - net_flux[component]) - corrected;
                    net_flux[component] = sum;
                    absolute_flux[component] += value.abs();
                }
            }
        }
        for component in 0..components {
            let net_flux = net_flux[component];
            let absolute_flux = absolute_flux[component];
            if !net_flux.is_finite() || !absolute_flux.is_finite() {
                return Err(FluxRheologyError::Invalid("boundary flux must be finite"));
            }
            if net_flux.abs() > 256.0 * f64::EPSILON * absolute_flux.max(f64::MIN_POSITIVE) {
                return Err(FluxRheologyError::IncompatibleBoundaryFlux {
                    component,
                    net_flux,
                    absolute_flux,
                });
            }
        }
        let inv_dt = timestep_s.recip();
        let mut current = vec![0.0; self.n];
        current[..self.n_u].copy_from_slice(previous_velocity);
        let assemble = |velocity: &[f64]| {
            let rates = self.shear_rates(velocity);
            self.assemble_viscous_transient(
                params,
                &|cell, point| law(cell, point, rates[cell]),
                force,
                boundary,
                Some(&velocity[..self.n_u]),
                inv_dt,
                Some(previous_velocity),
            )
        };
        for iteration in 1..=maximum_iterations {
            let (operator, rhs) = assemble(&current);
            if !source_is_valid() {
                return Err(FluxRheologyError::Invalid("constitutive source refused"));
            }
            let next = self.solve_linear(&operator, &rhs, params);
            if !next.converged(params.tol) || next.x.iter().any(|value| !value.is_finite()) {
                return Err(FluxRheologyError::LinearConvergence {
                    iteration,
                    residual: next.rel_residual.max(next.scaled_rel_residual),
                });
            }
            let mut difference = 0.0_f64;
            let mut magnitude = 0.0_f64;
            for i in 0..self.n_u {
                difference = difference.hypot(next.x[i] - current[i]);
                magnitude = magnitude.hypot(next.x[i]);
            }
            let update = difference / magnitude.max(f64::MIN_POSITIVE);
            if update <= relative_tolerance || iteration == maximum_iterations {
                let (nonlinear, rhs) = assemble(&next.x);
                if !source_is_valid() {
                    return Err(FluxRheologyError::Invalid("constitutive source refused"));
                }
                let mut residual = vec![0.0; self.n];
                let (original, scaled) =
                    sparse::residuals(&nonlinear, &rhs, &next.x, &mut residual);
                let defect = if original.is_finite() && scaled.is_finite() {
                    original.max(scaled)
                } else {
                    f64::INFINITY
                };
                if update <= relative_tolerance && defect <= relative_tolerance {
                    return Ok(FluxRheologyStep {
                        solution: next,
                        iterations: iteration,
                        relative_update: update,
                        nonlinear_residual: defect,
                    });
                }
                if iteration == maximum_iterations {
                    return Err(FluxRheologyError::NonlinearConvergence {
                        iterations: iteration,
                        relative_update: update,
                        residual: defect,
                    });
                }
            }
            current = next.x;
        }
        unreachable!("the nonzero iteration budget either accepts or refuses its final candidate")
    }

    /// Cell pressures shifted to zero area-weighted mean independently in
    /// each connected fluid component. Use the checked Stokes output to retain
    /// pressure datums fixed by prescribed total traction.
    #[must_use]
    pub fn pressure(&self, x: &[f64]) -> Vec<f64> {
        self.pressure_in_gauges(x, &vec![false; self.pressure_roots.len()])
    }

    fn pressure_in_gauges(&self, x: &[f64], has_traction: &[bool]) -> Vec<f64> {
        let mut total = vec![0.0; self.pressure_roots.len()];
        let mut mean = vec![0.0; self.pressure_roots.len()];
        for (cell, &component) in self.pressure_component.iter().enumerate() {
            if !has_traction[component] {
                let datum = x[self.n_u + self.pressure_roots[component]];
                total[component] += self.mesh.areas[cell];
                mean[component] += self.mesh.areas[cell] * (x[self.n_u + cell] - datum);
            }
        }
        self.pressure_component
            .iter()
            .enumerate()
            .map(|(cell, &component)| {
                if has_traction[component] {
                    x[self.n_u + cell]
                } else {
                    let datum = x[self.n_u + self.pressure_roots[component]];
                    (x[self.n_u + cell] - datum) - mean[component] / total[component]
                }
            })
            .collect()
    }

    /// Velocity from the triangle containing the physical point.
    ///
    /// At a shared edge or vertex, the lowest-index triangle supplies its
    /// one-sided trace. BDM1 preserves the normal trace across an edge, but
    /// its tangential component may jump; this method does not average it.
    ///
    /// # Panics
    /// If the point is outside the mesh or nonfinite, the vector is shorter
    /// than the velocity DOF count, or the local evaluation is nonfinite.
    /// Use [`Self::try_velocity_at`] for a recoverable absence of a sample.
    #[must_use]
    pub fn velocity_at(&self, x: &[f64], pt: [f64; 2]) -> [f64; 2] {
        self.try_velocity_at(x, pt)
            .expect("finite velocity sample inside the flow mesh required")
    }

    /// Checked containing-cell velocity sample, with no extrapolation.
    ///
    /// Returns `None` for a point outside the mesh (including holes), a
    /// nonfinite point, an incomplete velocity vector, or a nonfinite local
    /// evaluation. Only the containing cell's six velocity coefficients are
    /// read; pressure coefficients and other cells are not sampled. Geometry
    /// lookup is allocation-free and uses [`TriMesh::containing_cell`]'s
    /// deterministic shared-edge convention and local roundoff allowance.
    #[must_use]
    pub fn try_velocity_at(&self, x: &[f64], pt: [f64; 2]) -> Option<[f64; 2]> {
        if x.len() < self.n_u {
            return None;
        }
        let cell = self.mesh.containing_cell(pt)?;
        let mut v = [0.0f64; 2];
        for i in 0..6 {
            let b = eval_basis(&self.bases[cell], i, pt);
            v[0] += x[self.dof(cell, i)] * b[0];
            v[1] += x[self.dof(cell, i)] * b[1];
        }
        v.iter().all(|value| value.is_finite()).then_some(v)
    }

    /// Signed velocity mass pairing on the original BDM basis and quadrature.
    /// This is integral(left.right) dA, without density or the kinetic 1/2.
    /// Callers retain native velocity lengths and admit finite physical results.
    /// Direct pairing avoids subtracting nearly equal positive kinetic energies.
    pub(crate) fn mass_inner_product(&self, left: &[f64], right: &[f64]) -> f64 {
        use fs_math::dd::Dd;

        let mut total = Dd::ZERO;
        for t in 0..self.mesh.tris.len() {
            let p: [[f64; 2]; 3] = core::array::from_fn(|k| self.mesh.verts[self.mesh.tris[t][k]]);
            for (q, weight) in tri_quad(p, self.mesh.areas[t]) {
                let mut u = [0.0; 2];
                let mut v = [0.0; 2];
                for i in 0..6 {
                    let basis = eval_basis(&self.bases[t], i, q);
                    let dof = self.dof(t, i);
                    for axis in 0..2 {
                        u[axis] += left[dof] * basis[axis];
                        v[axis] += right[dof] * basis[axis];
                    }
                }
                let product = Dd::from_f64(u[0]) * Dd::from_f64(v[0])
                    + Dd::from_f64(u[1]) * Dd::from_f64(v[1]);
                total = total + Dd::from_f64(weight) * product;
            }
        }
        total.to_f64()
    }

    /// Kinetic energy of a discrete velocity.
    #[must_use]
    pub fn kinetic_energy(&self, x: &[f64]) -> f64 {
        let mut ke = 0.0;
        for t in 0..self.mesh.tris.len() {
            let p: [[f64; 2]; 3] = core::array::from_fn(|k| self.mesh.verts[self.mesh.tris[t][k]]);
            for (q, w) in tri_quad(p, self.mesh.areas[t]) {
                let mut uh = [0.0f64; 2];
                for i in 0..6 {
                    let b = eval_basis(&self.bases[t], i, q);
                    uh[0] += x[self.dof(t, i)] * b[0];
                    uh[1] += x[self.dof(t, i)] * b[1];
                }
                ke += 0.5 * w * (uh[0] * uh[0] + uh[1] * uh[1]);
            }
        }
        ke
    }

    /// L2 velocity error and worst per-cell divergence.
    #[must_use]
    pub fn velocity_error(&self, x: &[f64], exact: &dyn Fn([f64; 2]) -> [f64; 2]) -> (f64, f64) {
        let mesh = self.mesh;
        let mut l2 = 0.0;
        let mut worst_div = 0.0f64;
        for t in 0..mesh.tris.len() {
            let p: [[f64; 2]; 3] = core::array::from_fn(|k| mesh.verts[mesh.tris[t][k]]);
            let mut div = 0.0;
            for i in 0..6 {
                div += x[self.dof(t, i)] * self.bases[t].div[i];
            }
            worst_div = worst_div.max(div.abs());
            for (q, w) in tri_quad(p, mesh.areas[t]) {
                let mut uh = [0.0f64; 2];
                for i in 0..6 {
                    let b = eval_basis(&self.bases[t], i, q);
                    uh[0] += x[self.dof(t, i)] * b[0];
                    uh[1] += x[self.dof(t, i)] * b[1];
                }
                let ue = exact(q);
                l2 += w * ((ue[0] - uh[0]).powi(2) + (ue[1] - uh[1]).powi(2));
            }
        }
        (l2.sqrt(), worst_div)
    }
}

#[cfg(test)]
mod mass_tests {
    use super::*;

    #[test]
    fn g1_signed_mass_pairing_matches_affine_triangle_moments() {
        for triangle in [
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[2.0, -3.0], [4.0, -2.5], [2.3, -1.0]],
            [[-0.2, 0.7], [3.8, 0.7], [2.8, 0.72]],
        ] {
            let mesh = TriMesh::from_mesh2(&fs_solid::Mesh2 {
                nodes: triangle.to_vec(),
                elems: vec![vec![0, 1, 2]],
                patches: Vec::new(),
            });
            let system = FluxSystem::new(&mesh);
            let left = [0.7, -0.11, 0.4, 0.03, -0.9, 0.07];
            let right = [-0.3, 0.25, 0.6, -0.04, 0.8, 0.02];
            let values = |coefficients: &[f64]| {
                triangle.map(|point| {
                    let mut value = [0.0; 2];
                    for i in 0..6 {
                        let basis = eval_basis(&system.bases[0], i, point);
                        for axis in 0..2 {
                            value[axis] += coefficients[system.dof(0, i)] * basis[axis];
                        }
                    }
                    value
                })
            };
            let u = values(&left);
            let v = values(&right);
            // Independent affine triangle moments, without native quadrature:
            // integral(a*b) = area/12 * (sum(a)*sum(b) + sum(a*b)).
            let exact: f64 = (0..2)
                .map(|axis| {
                    let a: f64 = u.iter().map(|x| x[axis]).sum();
                    let b: f64 = v.iter().map(|x| x[axis]).sum();
                    let ab: f64 = u.iter().zip(v).map(|(x, y)| x[axis] * y[axis]).sum();
                    mesh.areas[0] / 12.0 * (a * b + ab)
                })
                .sum();
            let actual = system.mass_inner_product(&left, &right);
            let scale = (2.0 * system.kinetic_energy(&left)
                * 2.0 * system.kinetic_energy(&right))
                .sqrt();
            assert!((actual - exact).abs() <= 3e-13 * scale);
            assert!((system.mass_inner_product(&right, &left) - actual).abs() <= 3e-13 * scale);
            let negative = right.map(|x| -x);
            assert!((system.mass_inner_product(&left, &negative) + actual).abs() <= 3e-13 * scale);
            let norm = system.mass_inner_product(&left, &left);
            assert!((norm - 2.0 * system.kinetic_energy(&left)).abs() <= 3e-13 * norm);
            assert_eq!(system.mass_inner_product(&left, &[0.0; 6]), 0.0);
        }
    }
}

#[cfg(test)]
mod convection_tests {
    use super::*;

    #[test]
    fn local_convection_block_matches_exact_affine_moments_and_original_quadrature() {
        for triangle in [
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[2.0, -3.0], [4.0, -2.5], [2.3, -1.0]],
            [[-0.2, 0.7], [3.8, 0.7], [2.8, 0.72]],
        ] {
            let mesh = TriMesh::from_mesh2(&fs_solid::Mesh2 {
                nodes: triangle.to_vec(),
                elems: vec![vec![0, 1, 2]],
                patches: Vec::new(),
            });
            let basis = cell_basis(&mesh, 0);
            for scale in [0.0, -1.0, 0.125, 1000.0] {
                let advecting = [0.7, -0.11, 0.4, 0.03, -0.9, 0.07].map(|v| scale * v);
                let actual = convection_cell_matrix(&basis, triangle, mesh.areas[0], advecting);
                let velocity = |point| {
                    let mut result = [0.0; 2];
                    for (i, coefficient) in advecting.into_iter().enumerate() {
                        let value = eval_basis(&basis, i, point);
                        for axis in 0..2 {
                            result[axis] += coefficient * value[axis];
                        }
                    }
                    result
                };
                let vertices = triangle.map(velocity);
                for i in 0..6 {
                    let gradient = basis.grad[i];
                    for j in 0..6 {
                        // Independent affine triangle identity:
                        // integral(a*b) = area/12 * (sum(a)*sum(b) + sum(a*b)).
                        let trial = triangle.map(|point| eval_basis(&basis, j, point));
                        let mut exact = 0.0;
                        let mut magnitude = 0.0;
                        for r in 0..2 {
                            for c in 0..2 {
                                let a: f64 = trial.iter().map(|u| u[r]).sum();
                                let b: f64 = vertices.iter().map(|w| w[c]).sum();
                                let product: f64 =
                                    trial.iter().zip(&vertices).map(|(u, w)| u[r] * w[c]).sum();
                                let term =
                                    mesh.areas[0] / 12.0 * gradient[r][c] * (a * b + product);
                                exact -= term;
                                magnitude += term.abs();
                            }
                        }
                        let mut original = 0.0;
                        for (point, weight) in tri_quad(triangle, mesh.areas[0]) {
                            let w = velocity(point);
                            let u = eval_basis(&basis, j, point);
                            original += -weight
                                * (u[0] * (w[0] * gradient[0][0] + w[1] * gradient[0][1])
                                    + u[1] * (w[0] * gradient[1][0] + w[1] * gradient[1][1]));
                        }
                        assert_eq!(actual[i][j], original);
                        assert!(
                            (actual[i][j] - exact).abs() <= 8e-12 * magnitude.max(1.0),
                            "triangle={triangle:?}, scale={scale}, ({i},{j}): {} != {exact}",
                            actual[i][j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn convection_stages_one_cell_block_instead_of_six_duplicate_blocks() {
        let mesh = TriMesh::from_mesh2(&fs_solid::Mesh2::triangles(1.0, 1.0, 4, 3));
        let system = FluxSystem::new(&mesh);
        let mut operator = Coo::new(system.n, system.n);
        let mut rhs = vec![0.0; system.n];
        system.add_convection(
            &mut operator,
            &mut rhs,
            &vec![0.0; system.n_u],
            &|_| [0.0; 2],
            &vec![None; system.n],
            None,
            None,
        );
        // Zero advector has two unsplit face sites; both sides retain their
        // original matrix rows. Count the actual sparse staging, not a timing
        // assertion sensitive to the machine running this regression.
        let face_entries: usize = mesh
            .edges
            .iter()
            .map(|edge| 2 * 36 * if edge.tris.1 == usize::MAX { 1 } else { 2 })
            .sum();
        assert_eq!(operator.staged() - face_entries, 36 * mesh.tris.len());
        let mut residual = vec![1.0; system.n];
        operator
            .assemble()
            .spmv(&vec![2.0; system.n], &mut residual);
        assert!(residual.iter().all(|&value| value == 0.0));
        assert!(rhs.iter().all(|&value| value == 0.0));
    }

    // Antiderivative of (s-r) (a+b*s) (c+d*s), independent of quadrature.
    fn primitive(s: f64, r: f64, donor: [f64; 2], test: [f64; 2]) -> f64 {
        let q = [
            donor[0] * test[0],
            donor[0] * test[1] + donor[1] * test[0],
            donor[1] * test[1],
        ];
        -r * q[0] * s
            + (q[0] - r * q[1]) * s.powi(2) / 2.0
            + (q[1] - r * q[2]) * s.powi(3) / 3.0
            + q[2] * s.powi(4) / 4.0
    }

    #[test]
    fn reversing_face_flux_matches_piecewise_cubic_antiderivatives() {
        let a = [0.0, 0.0];
        let b = [2.0, 0.0];
        let donors = [[-0.3, 1.2], [2.0, 0.7]];
        let test = [0.4, 0.9];
        for root in [0.02, 0.25, 0.5, 0.92] {
            for direction in [-1.0, 1.0] {
                let moments = [direction * (0.5 - root), direction / 12.0];
                let flux = |s: f64| {
                    let normal = direction * (s - root);
                    let donor = donors[usize::from(normal >= 0.0)];
                    normal * (donor[0] + donor[1] * s) * (test[0] + test[1] * s)
                };
                let quadrature: Vec<_> = convection_edge_quadrature(a, b, moments).collect();
                assert_eq!(quadrature.len(), 4);
                let actual: f64 = quadrature
                    .iter()
                    .map(|(point, weight, _)| weight * flux(point[0] / 2.0))
                    .sum();
                let left = donors[usize::from(direction < 0.0)];
                let right = donors[usize::from(direction > 0.0)];
                let exact = 2.0
                    * direction
                    * (primitive(root, root, left, test) + primitive(1.0, root, right, test)
                        - primitive(root, root, right, test));
                assert!(
                    (actual - exact).abs() < 2e-15,
                    "root={root}, direction={direction}, {actual} != {exact}"
                );
                let unsplit: f64 = crate::bdm::edge_gauss_pub(a, b)
                    .into_iter()
                    .map(|(point, weight)| weight * flux(point[0] / 2.0))
                    .sum();
                assert!(
                    (unsplit - exact).abs() > 1e-5,
                    "the original rule must expose the missed branch"
                );
            }
        }
        for moments in [
            [0.0, 0.0],
            [1.0, 0.01],
            [-1.0, 0.01],
            [0.5, 1.0 / 12.0],
            [-0.5, 1.0 / 12.0],
        ] {
            let original = crate::bdm::edge_gauss_pub(a, b);
            let actual: Vec<_> = convection_edge_quadrature(a, b, moments).collect();
            assert_eq!(
                actual,
                vec![
                    (original[0].0, original[0].1, 0.0),
                    (original[1].0, original[1].1, 1.0)
                ]
            );
        }
    }

    #[test]
    fn reversing_interior_flux_preserves_exact_dg_jump_dissipation() {
        let mesh = TriMesh::from_mesh2(&fs_solid::Mesh2::triangles(1.0, 1.0, 1, 1));
        let system = FluxSystem::new(&mesh);
        let (edge_id, edge) = mesh
            .edges
            .iter()
            .enumerate()
            .find(|(_, edge)| edge.tris.1 != usize::MAX)
            .unwrap();
        // All mean normal moments are zero: w is exactly divergence-free
        // and has no boundary flow. Its interior trace reverses at mid-edge.
        let mut advecting = vec![0.0; system.n_u];
        advecting[2 * edge_id + 1] = 1.0 / 12.0;
        let mut transported = vec![0.0; system.n];
        transported[2 * edge_id] = 0.7;
        transported[2 * edge_id + 1] = -0.2;
        let mut operator = Coo::new(system.n, system.n);
        let mut rhs = vec![0.0; system.n];
        system.add_convection(
            &mut operator,
            &mut rhs,
            &advecting,
            &|_| [0.0; 2],
            &vec![None; system.n],
            None,
            None,
        );
        let mut residual = vec![0.0; system.n];
        operator.assemble().spmv(&transported, &mut residual);
        let energy: f64 = transported.iter().zip(residual).map(|(u, r)| u * r).sum();
        let a = mesh.verts[edge.verts.0];
        let b = mesh.verts[edge.verts.1];
        let jump_squared = |s: f64| {
            let point = core::array::from_fn(|axis| (1.0 - s) * a[axis] + s * b[axis]);
            let mut jump = [0.0; 2];
            for (cell, sign) in [(edge.tris.0, 1.0), (edge.tris.1, -1.0)] {
                for i in 0..6 {
                    let basis = eval_basis(&system.bases[cell], i, point);
                    for axis in 0..2 {
                        jump[axis] += sign * transported[system.dof(cell, i)] * basis[axis];
                    }
                }
            }
            jump[0] * jump[0] + jump[1] * jump[1]
        };
        let dissipation = |s: f64| 0.5 * (s - 0.5).abs() * jump_squared(s);
        // Independent Simpson integration is exact for each cubic branch:
        // u.C(w)u = 1/2 integral |w.n| |[u]|^2 on this closed domain.
        let exact: f64 = [(0.0, 0.5), (0.5, 1.0)]
            .into_iter()
            .map(|(lo, hi)| {
                (hi - lo) / 6.0
                    * (dissipation(lo) + 4.0 * dissipation(0.5 * (lo + hi)) + dissipation(hi))
            })
            .sum::<f64>()
            * edge.len;
        assert!(exact > 0.01);
        assert!(
            (energy - exact).abs() < 2e-13 * exact,
            "{energy} != {exact}"
        );
    }
}
