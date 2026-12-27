//! fs-solid — the elasticity core (plan §8.2, bead tfz.13): linear
//! elasticity through finite-strain hyperelasticity with a measured
//! locking-free path, on BOTH the body-fitted and the CutFEM-on-SDF
//! frontends (topology optimization solves THIS physics on octrees).
//!
//! Layer: L3. Constitutive laws live in fs-material (energies, exact
//! AD stresses, consistent tangents); this crate owns body-fitted
//! KINEMATICS, WEAK FORMS, and NEWTON LOOPS:
//! - [`mesh2`]: structured 2D body-fitted meshes — P1 triangles, Q1
//!   quads, and mapped quadrilateral panels (Cook's membrane).
//! - [`linear`]: plane-strain/plane-stress small-strain elasticity;
//!   standard displacement elements plus the B-BAR dilatation
//!   projection (the measured locking-free formulation).
//! - [`hyper2d`]: plane-strain and traction-free plane-stress finite-strain
//!   hyperelasticity through the native fs-material energies: exact residuals
//!   and consistent tangents from the 3D deformation gradient,
//!   Newton with backtracking line search and load stepping.
//! - [`cutfront`]: a source-compatible legacy constructor that validates an
//!   fs-material card and delegates vector Q1 CutFEM operations to the
//!   canonical fs-cutfem implementation.
//!
//! Element-selection guidance (fs-regime's structural indicators feed
//! these thresholds): [`select_formulation`] returns B-bar whenever
//! near-incompressibility (ν ≥ 0.45) or bending domination
//! (slenderness ≥ 5) threatens locking — the conformance battery
//! MEASURES the standard element's failure on exactly those regimes.
//! TDNNS-proper (normal-normal-stress continuity) awaits the
//! simplicial H(div)-family bead and is a recorded no-claim.

pub mod beamcol;
/// Spatial thermoviscoelastic gravity sag of anchored deposited roads.
pub mod bridge;
/// Directional crack-band geometry for the shared brittle constitutive law.
pub mod brittle;
/// Closed-cavity polytropic gas membrane law with exact PV work conservation and tangent stiffness.
pub mod cavity_gas;
/// Quasistatic cohesive interface failure and structural load redistribution.
pub mod cohesive;
#[cfg(feature = "contact")]
pub mod contact;
/// Resolved local continuum escalation and anti-double-indentation ownership
/// for finite-patch normal contact (bead `frankensim-b8bxd.5.3`).
pub mod contact_patch;
/// Rest-state surface dual-area contact quadrature weights (`flexvert_weight0`)
/// and deterministic pair-multiplicity stiffness divisors for 1D/2D/3D meshes.
pub mod contact_weights;
pub mod continuation;
/// Component-mode synthesis (Craig--Bampton + Rubin residual flexibility),
/// multi-rung solid fidelity policy, and energy-conserving rung handover.
pub mod craig_bampton;
/// Area-weighted dependent-normal Crouzeix–Raviart (CR1) curved-rest 2D shell
/// bending and large-angle wrapped dihedral-angle crease plasticity.
pub mod cr1_shell;
pub mod cutfront;
/// Atkins blade cutting, rotary slicing, grating/shredding, PSD comminution & topological splits.
pub mod cutting;
/// Thermoviscoelastic deposited strips with retained history and release geometry.
pub mod deposition;
/// 1D Discrete Elastic Rods (Bergou et al. 2008) with time-parallel Bishop
/// reference frames, per-edge axial twist DOFs, and St. Venant torsion.
#[cfg(feature = "der-rods")]
pub mod der_rod;
/// Transactional ductile-initiation gates on native plastic continuum steps.
pub mod ductile;
/// Complete-coordinate exact held/affine force dynamics on the original solid pencil.
pub mod dynamics;
/// Inversion-safe edge-length-squared hyperelasticity (Stable Neo-Hookean 3D tetrahedra
/// and StVK 2D/3D) with Kharevych cancellation-free Rayleigh damping.
pub mod edge_hyper;
/// Signed stress-life histories driven by the original tetrahedral load solver.
pub mod fatigue;
pub mod fiber;
/// Coupled implicit deformable–rigid contact stepping wiring K3 (`edge_hyper`),
/// K5 (`flex_interp`), K6 (`fs_contact::flex_passive_contact`), and H2 (`HybridRigidBlockPrecond`).
pub mod flex_contact_step;
/// Coarse-cage interpolated deformables (`flex_interp`): Lagrange solid cages and Coons TFI shell cages.
pub mod flex_interp;
/// Reduced flat-plate flexible-base structural response projection.
pub mod base_response;
/// Analytic parabolic suspension-cable, beam-deck deflection, and Selberg flutter screening model.
pub mod suspension_span;
pub mod frame2d;
/// Linear 3-D frames: releases, offsets, member loads and mechanism classification.
pub mod frame3d;
pub mod hyper2d;
/// Three-dimensional finite-strain hyperelasticity on linear tetrahedra.
pub mod hyper3;
/// Shared consistent reference mass and endpoint momentum integration.
mod inertia;
#[cfg(feature = "koiter-asymptotics")]
pub mod koiter;
pub mod linear;
pub mod linear3;
/// Consistent exterior pressure, traction and volume loads on P1 tetrahedra.
pub mod loads3;
/// Source-bound finite-deformation textile membranes on the shared P1 mesh.
pub mod membrane;
pub mod mesh2;
/// Moving force/couple ports on the native six-DOF shell trajectory.
pub mod moving_load;
/// History-dependent P1/Q1 plane-stress and plane-strain continua.
pub mod plastic2;
/// Retained membrane and bending plasticity on the native CST/DKT shell geometry.
pub mod plastic_shell;
/// Incremental small-strain inelasticity (J2 and any `SmallStrainLaw`) on tetrahedra.
pub mod plastic3;
/// Initial-stress vibration pencils from the existing thermal equilibrium owner.
pub mod prestress;
pub mod reduce;
pub mod rod;
pub mod shell;
pub mod shell_time;
pub mod stability;
/// Material-bound tensile assessments of native element and quadrature stresses.
pub mod strength;
/// Discrete-gradient 1-D thermo-elasto-plastic bar Component v1.
#[cfg(feature = "component")]
pub mod thermoelastic_bar;
/// Typed vector histories bound to body-fitted plane elasticity.
pub mod vector_boundary2;

pub use beamcol::{ForceBasedElement, PushoverStep};
pub use continuation::{ArcSettings, PathEvent, PathResidual, PathState, advance, switch_branch};
pub use cutfront::{
    BoundaryTraction, CutElasticity, CutSolution, CutStabilizationScaling, DesignBoxEdge, EdgeBand,
};
pub use fiber::{Fiber, FiberLaw, Section, SectionState, update_sections_batched};
pub use frame2d::{
    DynamicHistory, Frame2d, FrameElement, Geometry, Rayleigh, SectionModel, StaticStep,
};
pub use hyper2d::{HyperProblem, NewtonReport, NewtonSettings};
pub use hyper3::{
    HyperLoadStep, HyperTetError, HyperTetProblem, HyperTetSettings, HyperTetSolution,
    HyperelasticLawField,
};
pub use linear::{Formulation, LinearProblem, PlaneKind};
pub use linear3::hex::{HexConnectivity, HexElasticProblem, HexFamily, HexQuadrature};
pub use linear3::{
    MandelStiffness6, TetAssemblyBudget, TetDeformedMesh, TetElasticAssembly, TetElasticError,
    TetElasticMaterial, TetLinearElasticProblem, TetMaterialField, TetStaticSolveConfig,
    TetThermalDisplacementSolution, TetThermalLoad, TetThermalStrainField, TetThermalStrainState,
};
pub use mesh2::{Mesh2, Patch};
pub use plastic2::{
    PlaneAssemblyBudget, SmallStrainPlaneError, SmallStrainPlaneProblem, SmallStrainPlaneSolution,
};
pub use plastic3::hex::{HexAssemblyBudget, SmallStrainHexProblem, SmallStrainHexSolution};
pub use plastic3::{
    IncrementRecord, IncrementSettings, SmallStrainLawField, SmallStrainTetError,
    SmallStrainTetProblem, SmallStrainTetSolution,
};
pub use rod::{Rod, RodSection, TipLoad};
pub use shell::{
    AssemblyBudget, Damping, DampingModel, Mass, OperatorDiagnostics, ShellAssembly, ShellError,
    ShellIdentity, ShellMassFormulation, ShellMaterial, ShellMatrix, ShellNode, ShellPlate,
    ShellSupport, Stiffness,
};
pub use stability::{
    BucklingResult, buckling_loads, eigenvalue_derivative, expand_mode, group_stiffness,
    ks_aggregate, ks_aggregate_derivative, lambda_indicator, reduced_pencil,
};

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Teaching errors (P10).
#[derive(Debug, Clone, PartialEq)]
pub enum SolidError {
    /// The caller cancelled a context-aware solve before publication.
    Cancelled,
    /// The linear solve missed its residual gate. Repair: refine the
    /// load step, enable a stabilized formulation, or raise the
    /// iteration cap.
    SolveFailed {
        /// Iterations performed.
        iters: usize,
        /// Relative residual reached.
        rel_residual: f64,
    },
    /// Newton did not converge within the iteration budget. The
    /// carried history names the last residual norms; the repair is
    /// more load steps (the fixture battery demonstrates the recipe).
    NewtonStalled {
        /// Residual norms per iteration.
        history: Vec<f64>,
    },
    /// The material card refused a state (typically det F ≤ 0 under a
    /// too-aggressive step). Line search normally absorbs this; if it
    /// reaches you, the load step is too large.
    MaterialRefused {
        /// The material's own message.
        what: String,
    },
    /// A boundary condition named a patch the mesh does not carry.
    UnknownPatch {
        /// The requested patch.
        patch: Patch,
    },
    /// An fs-scenario boundary condition is outside this crate's
    /// elasticity surface (wrong physics or an unsupported kind).
    UnsupportedBc {
        /// What was requested.
        what: String,
    },
    /// A caller supplied inconsistent or non-finite input. Repair:
    /// fix the named input before entering the solver.
    InvalidInput {
        /// What was invalid.
        what: String,
    },
    /// A lower-level solver invariant was violated even though caller input
    /// had already passed validation. This indicates an implementation or
    /// retained-topology defect, not a repairable user parameter.
    InternalInvariant {
        /// The invariant failure reported by the owning implementation.
        what: String,
    },
}

impl core::fmt::Display for SolidError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SolidError::Cancelled => write!(f, "solid solve cancelled"),
            SolidError::SolveFailed {
                iters,
                rel_residual,
            } => write!(
                f,
                "linear solve stalled at {rel_residual:.3e} after {iters} \
                 iterations; refine load steps or switch formulation"
            ),
            SolidError::NewtonStalled { history } => write!(
                f,
                "Newton stalled after {} iterations (last residual \
                 {:.3e}); use more load steps",
                history.len(),
                history.last().copied().unwrap_or(f64::NAN)
            ),
            SolidError::MaterialRefused { what } => write!(
                f,
                "material card refused the state ({what}); reduce the \
                 load step"
            ),
            SolidError::UnknownPatch { patch } => {
                write!(f, "mesh carries no patch {patch:?}")
            }
            SolidError::UnsupportedBc { what } => write!(
                f,
                "fs-scenario condition outside the elasticity surface: {what}"
            ),
            SolidError::InvalidInput { what } => write!(f, "invalid input: {what}"),
            SolidError::InternalInvariant { what } => {
                write!(f, "internal solver invariant failed: {what}")
            }
        }
    }
}

impl std::error::Error for SolidError {}

/// Structural-regime indicators (fs-regime supplies these upstream;
/// the thresholds here are the documented element-selection policy).
#[derive(Debug, Clone, Copy)]
pub struct RegimeIndicators {
    /// Poisson ratio of the dominant material.
    pub poisson: f64,
    /// Characteristic length over thickness (bending domination).
    pub slenderness: f64,
}

/// Documented element-selection guidance: standard displacement
/// elements until near-incompressibility (ν ≥ 0.45) or bending
/// domination (slenderness ≥ 5) — then the B-bar projection. The
/// locking battery measures exactly this boundary.
#[must_use]
pub fn select_formulation(r: RegimeIndicators) -> Formulation {
    if r.poisson >= 0.45 || r.slenderness >= 5.0 {
        Formulation::BBar
    } else {
        Formulation::Standard
    }
}

/// Map an fs-scenario boundary condition onto this crate's elasticity
/// surface: `Dirichlet` and `Traction` under `Physics::Elasticity`
/// are accepted (the caller resolves the dimensioned value to
/// numbers — units plumbing is the scenario consumer's job).
///
/// # Errors
/// [`SolidError::UnsupportedBc`] for any other (physics, kind) pair.
pub fn accept_scenario_bc(
    bc: &fs_scenario::bc::BoundaryCondition,
) -> Result<fs_scenario::bc::BcKind, SolidError> {
    use fs_scenario::bc::{BcKind, Physics};
    if bc.physics != Physics::Elasticity {
        return Err(SolidError::UnsupportedBc {
            what: format!("physics {:?} (this crate is Elasticity)", bc.physics),
        });
    }
    match bc.kind {
        BcKind::Dirichlet | BcKind::Traction => Ok(bc.kind),
        other => Err(SolidError::UnsupportedBc {
            what: format!("kind {other:?} (supported: Dirichlet, Traction)"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_stamped() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn selection_policy_matches_doc() {
        let std_ = select_formulation(RegimeIndicators {
            poisson: 0.3,
            slenderness: 1.0,
        });
        let inc = select_formulation(RegimeIndicators {
            poisson: 0.4999,
            slenderness: 1.0,
        });
        let thin = select_formulation(RegimeIndicators {
            poisson: 0.3,
            slenderness: 10.0,
        });
        assert_eq!(std_, Formulation::Standard);
        assert_eq!(inc, Formulation::BBar);
        assert_eq!(thin, Formulation::BBar);
    }
}
