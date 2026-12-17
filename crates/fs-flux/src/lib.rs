//! fs-flux — incompressible Navier–Stokes, FEEC-native (plan §8.3
//! [F], bead tfz.17): H(div)-conforming BDM1 velocities with P0
//! pressures — EXACTLY divergence-free discrete velocities, so
//! velocity errors are independent of the pressure (the de Rham
//! exactness cashing out as PRESSURE-ROBUSTNESS, the correctness
//! property most production codes lack). Interior-penalty viscosity
//! (jumps are purely tangential by conformity), upwinded DG
//! convection on the single-valued face flux w·n, Picard steady
//! solves, IMEX and fully implicit rheological BDF1 transients, and discrete
//! adjoints. 2D
//! triangle-mesh instantiation; 3D BDM, higher order and projection time
//! stepping remain successors. The separate Cartesian gas owner offers
//! explicitly selected, exploratory local SGS stress/heat transport behind
//! `experimental-sgs`; the incompressible BDM solver has no turbulence closure.

#[cfg(feature = "continuum")]
pub mod ale;
#[cfg(feature = "continuum")]
pub mod bdm;
/// Newtonian circular-tube flow and gravity-aware capillary meniscus motion,
/// with explicit quasisteady and optional mean-flow inertial applicability.
/// Frozen unreached module (bead `frankensim-rc-1109-root-3gc12.8.4`).
#[cfg(feature = "capillary")]
pub mod capillary;
/// Material-driven spherical bubble dynamics with bounded adaptive stepping.
#[cfg(feature = "cavitation")]
pub mod cavitation;
/// Source-owned, conservative two-dimensional shock propagation and reflection.
#[cfg(feature = "experimental-compressible")]
pub mod compressible;
#[cfg(feature = "continuum")]
pub mod gas_film;
/// Hydraulic/pneumatic networks companion: aerated bulk modulus, MOC water hammer, cavitation, valves, accumulators.
#[cfg(feature = "continuum")]
pub mod hydraulics;
#[cfg(feature = "quarter-wave")]
pub mod lc;
/// Material-bound FEEC flow with coherent SI loads, pressure and kinetic energy.
#[cfg(feature = "continuum")]
pub use ns::material;
/// Conservative isothermal diffuse-interface dynamics from the original liquid law.
#[cfg(feature = "experimental-miscibility")]
pub mod miscibility;
#[cfg(feature = "continuum")]
pub mod ns;
/// Conservative isothermal solution transport through selective membranes.
/// Frozen unreached module (bead `frankensim-rc-1109-root-3gc12.8.4`).
#[cfg(feature = "osmosis")]
pub mod osmosis;
#[cfg(feature = "continuum")]
pub mod reduced_aero;
/// Generic exterior free-gas aerodynamic wrench adapter over `reduced_aero`.
#[cfg(feature = "continuum")]
pub mod external_air;
/// Reciprocal quasistatic Reynolds pressure for deforming thin-gap interfaces.
#[path = "gas_film/resistive.rs"]
pub mod resistive_film;
#[cfg(feature = "continuum")]
pub mod trimesh;
/// Analytic transonic lifting-line wing aerodynamics and root-bending screening model.
pub mod wing_analytic;

#[cfg(feature = "capillary")]
pub use capillary::inertia::{
    InertialCapillaryEnd, InertialCapillaryError, InertialCapillaryInput, InertialCapillarySolve,
    InertialCapillaryStep, InertialContactLine, step_inertial_circular_meniscus,
};
#[cfg(feature = "capillary")]
pub use capillary::{
    CircularCapillaryError, CircularCapillaryInput, CircularCapillaryStep, CircularMeniscusEnd,
    CircularMeniscusInput, CircularMeniscusStep, ContactLineCircularMeniscusInput,
    ContactLineCircularMeniscusStep, ContactLineMotion, InclinedCircularMeniscusInput,
    InclinedCircularMeniscusStep, InclinedTwoFluidCircularMeniscusInput,
    InclinedTwoFluidCircularMeniscusStep, TwoFluidCircularMeniscusInput,
    TwoFluidCircularMeniscusStep, step_newtonian_circular_capillary,
    step_newtonian_circular_meniscus, step_newtonian_contact_line_circular_meniscus,
    step_newtonian_inclined_circular_meniscus, step_newtonian_inclined_two_fluid_circular_meniscus,
    step_newtonian_two_fluid_circular_meniscus,
};
#[cfg(feature = "continuum")]
pub use gas_film::{
    AxisymmetricCapillaryVent, AxisymmetricCapillaryVentReport, AxisymmetricGasFilmReceipt,
    AxisymmetricGasFilmReservoir, AxisymmetricGasFilmReservoirReport, AxisymmetricGasFilmStep,
    CapillaryVent, CapillaryVentReport, ContactExclusionMask, GasFilmApplicability,
    GasFilmBoundaryTopology, GasFilmBudget, GasFilmCheckpoint, GasFilmError, GasFilmGrid1d,
    GasFilmIdentity, GasFilmInput, GasFilmInputAuthority, GasFilmReceipt, GasFilmReservoir,
    GasFilmReservoirReport, GasFilmStep, GasFilmUncertainty, IsothermalIdealGas, MovingWallInput,
    RoughnessPolicy, SlipPolicy, isothermal_compressible_reynolds_model_id,
    solve_isothermal_axisymmetric_gas_film_1d, solve_isothermal_gas_film_1d,
};
#[cfg(feature = "continuum")]
pub use material::{
    MaterialBoundaryLoad, MaterialBoundaryPower, MaterialBoundarySlipHeat,
    MaterialBoundarySlipPower, MaterialBoundaryTransport, MaterialBoundaryWrench,
    MaterialBrinkmanDragExchange, MaterialBrinkmanSolution, MaterialDissipatedHeat,
    MaterialFluxError, MaterialFluxNewtonStep, MaterialFluxNumerics, MaterialFluxRheologyPoint,
    MaterialFluxRheologySample, MaterialFluxRheologyStep, MaterialFluxSdirk2Step,
    MaterialFluxSolution, MaterialFluxSystem, MaterialFluxViscosityTangent,
    MaterialForchheimerSolution, MaterialNavierStokesBoundary, MaterialNavierStokesNewtonStep,
    MaterialNavierStokesRheologyStep, MaterialNavierStokesSdirk2Step, MaterialNavierStokesStep,
    MaterialStokesBoundary, MaterialStokesCell, MaterialStokesField, MaterialStokesFieldSolution,
    MaterialStokesFlowControlSolution, MaterialStokesResistancePort,
    MaterialStokesResistanceSolution, MaterialStokesRheologyNewtonSolution,
    MaterialStokesRheologySolution, MaterialStokesSolution, MaterialStokesWindkesselBalance,
    MaterialStokesWindkesselHistory, MaterialStokesWindkesselPort,
    MaterialStokesWindkesselSolution, MaterialViscousDissipation,
};
#[cfg(feature = "continuum")]
pub use ns::adjoint::{FluxAdjointError, FluxAdjointSolution};
#[cfg(feature = "continuum")]
pub use ns::boundary::{
    BoundaryLoad, BoundaryPower, BoundaryReactionOwner, BoundaryReactions, BoundaryTransport,
    BoundaryWrench, DiscreteBoundaryReaction, NavierStokesBoundary, NavierStokesControls,
    NavierStokesStep, OpenBoundaryPolicy, PreparedStokesFlowControl,
    PreparedStokesPressureResponse, StokesAssembly, StokesBoundary, StokesBoundaryError,
    StokesFlowControlSolution, StokesPressureReference, StokesResistancePort,
    StokesResistanceSolution, StokesRheologyControls, StokesRheologyNewtonSolution,
    StokesRheologySolution, StokesSolution, StokesWindkesselBalance, StokesWindkesselHistory,
    StokesWindkesselPort, StokesWindkesselSolution,
};
#[cfg(feature = "continuum")]
pub use ns::linearization::{
    FluxLinearizationError, FluxRheologyLinearization, FluxViscosityTangent,
};
#[cfg(feature = "continuum")]
pub use ns::newton::{FluxNewtonControls, FluxNewtonError, FluxNewtonStep};
#[cfg(feature = "continuum")]
pub use ns::porous::{
    BrinkmanAssembly, BrinkmanCell, BrinkmanDragExchange, ForchheimerCell, ForchheimerControls,
    ForchheimerSolution,
};
#[cfg(feature = "continuum")]
pub use ns::{FluxParams, FluxRheologyError, FluxRheologyStep, FluxSolution, FluxSystem};
#[cfg(feature = "continuum")]
pub use reduced_aero::{
    AlternativeWrenchSet, ApplicabilityEnvelope, BodyKinematics, CandidateWrench, ClosedRange,
    ComponentWrenches, ContributionFamily, CorrelationIdentity, CorrelationUncertainty,
    DiscGeometry, DiscPose, EdgeFlow, EstimateAuthority, FormDrag, GasProperties, GasPropertyCard,
    OrientationRateDamping, ReducedAeroComponents, ReducedAeroError, ReducedAeroInput,
    ReducedAeroModel, RotationalSkinFriction, SurfaceRoughness, Vec3, WorkReceipt, WorkWindow,
};
#[cfg(feature = "continuum")]
pub use trimesh::TriMesh;

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_stamped() {
        assert!(!super::VERSION.is_empty());
    }
}
