//! The versioned `.fsim` project schema (bead f85xj.6.1): the user-facing
//! contract for the ratified thermal-design-assurance vertical
//! (`frankensim-vertical-ratification-v1`).
//!
//! One semantic model, two spellings: a canonical s-expression grammar and an
//! isomorphic JSON rendering, both over `fs-ir`'s typed AST. Canonical bytes
//! are the checked s-expression render, hashed under
//! [`wire::FSIM_CANONICAL_DOMAIN`]; the JSON spelling reaches the same AST
//! and therefore the same canonical hash. The Five Explicits — units, seeds,
//! budgets, versions, capabilities — are mandatory sections; every omission
//! is a named [`fs_scenario::Violation`] with a fix, unknown fields are
//! refused, and the only defaults are receipted, never silent. Version bumps
//! travel through explicit [`migration`] receipts.

pub mod assignment;
pub mod bind;
pub mod decision;
pub mod fansystem;
pub mod interface_state;
pub mod kitchen_compile;
mod material_query;
pub mod migration;
pub mod spec;
pub mod study;
mod transient;
pub mod uncertainty;
pub mod wire;

/// The current `.fsim` study schema version.
pub const STUDY_FSIM_VERSION: u32 = 1;

/// The current `.fsim` project schema version. Readers admit exactly this version;
/// older envelopes must pass through [`migration::migrate_envelope`].
///
/// Version 5 adds optional ambient radiation on convective exterior surfaces
/// (bead q61wp.74), with an immutable emissivity card, explicit reservoir and
/// query temperatures, and declared coupling controls. Version-4 documents
/// carry no radiation declaration and migrate with a receipted envelope and
/// schema rewrite; no radiative exchange is inferred. Version 4 added
/// airflow-convection, version 3 conduction, and version 2 fan-system inputs.
/// Version 6 adds an optional declared relative conductivity tolerance on a
/// material binding, with a mandatory basis and source (bead q61wp.72); the
/// solve stage propagates it into the Parameters budget term. Version-5
/// documents declare none and migrate without inventing one.
/// Version 7 adds an optional declared surface-offset band per geometry
/// artifact, with a mandatory basis and source (bead q61wp.79); the solve stage
/// propagates it into the Geometry budget term. Version-6 documents declare
/// none and migrate without inventing one.
/// Version 11 adds explicit finite-time conduction, sourced regional heat
/// capacities and combined coarse/fine time-work limits. Older projects remain
/// steady after a receipted schema rewrite; no heat storage is inferred.
/// Version 12 adds optional sourced regional delivered-power schedules, with
/// every switch represented on both time grids. Older transient projects keep
/// their static power and migrate without inventing a workload history.
/// Version 13 adds optional stationary spatial total-enthalpy transport with
/// explicit regional curves, reference densities, initial enthalpies and
/// nonlinear work controls. Older projects keep their declared capacities.
/// Version 14 adds optional sourced conductivity multipliers linear in liquid
/// mass fraction per enthalpy region. Earlier projects retain their existing
/// base conductivity; migration never infers a phase-dependent scaling law.
/// Version 15 adds explicit regional initialization from each declared
/// enthalpy state. Existing temperature quantities remain uniform assertions;
/// migration never creates temperature differences between regions.
/// Version 16 adds explicit closed-enclosure gray-diffuse radiation. Older
/// projects migrate with no enclosure, preserving every ambient reservoir.
/// Version 17 adds optional, explicitly sourced areal heat capacities on
/// original thermal boundaries. Older projects acquire no coating storage.
/// Version 18 adds the optional `(scenario-assembly ...)` section lowering
/// directly to `fs_scenario::Scenario`, `AssemblyInput` / frozen v2
/// `AssemblyDescription`, and optional `Performance`. Older projects retain
/// their thermal-only payloads without inventing assembly or performance data.
/// Version 19 adds geometry-selected tube banks to airflow convection.
/// It also admits a stated relative error on a user-supplied convection
/// coefficient. Older projects retain their original uncertainty gaps.
/// Existing catalog strings retain their original meaning.
pub const FSIM_VERSION: u32 = 19;

pub use assignment::{
    ConductionInterfaceLimits, ConductionInterfaceResolution, ConductionSourceFace,
    GEOMETRY_ASSIGNMENT_REPORT_DOMAIN, GEOMETRY_SOURCE_IDENTITY_DOMAIN, GeometryResolution,
    ImportedMeshLibrary, ResolvedConductionInterfacePair, ResolvedGeometryArtifact,
    ResolvedProjectAssignment, geometry_source_identity, resolve_conduction_interface_pairs,
    resolve_geometry_assignments,
};
pub use bind::{
    Advisory, BindingRequirements, BindingTarget, CONTACT_RESISTANCE_DIMS,
    CONTACT_RESISTANCE_PROPERTY, CardLibrary, MaterialResolution, RequiredProperty,
    ResolvedBinding, ResolvedProperty, RetainedReceipt, TEMPERATURE_AXIS,
    THERMAL_CONDUCTIVITY_DIMS, THERMAL_CONDUCTIVITY_PROPERTY, lower_card_backed_thermal_interfaces,
    resolve_bindings,
};
pub use decision::{
    PROJECT_DECISION_CONTEXT_IDENTITY_DOMAIN, PROJECT_REQUIREMENT_IDENTITY_DOMAIN,
    PROJECT_SAFETY_FACTOR_IDENTITY_DOMAIN, ProjectDecisionAuthority, ProjectDecisionContext,
    ProjectDecisionError, project_decision_authorities, project_decision_authority,
};
pub use fs_io::{HalfSpaceSide, MeshSelector};
pub use material_query::{
    ClaimConditions, MaterialQuery, claim_conditions, conditions_row, conditions_text,
    material_query,
};
pub use migration::{
    MigratedOrNative, MigratedProject, MigrationRule, ProjectMigrationReceipt, migrate_envelope,
    parse_sexpr_migrating,
};
pub use spec::{
    ADMITTED_DEFAULTS, AirflowCorrelation, AirflowLeakage, Budgets, CoefficientError,
    ConductionEnclosure, ConductionRadiation, ConductionRegion, ConductionSetup,
    ConductionTransient, ConsequenceClass, Cooling, DecisionGate, DefaultPolicyEntry,
    DefaultReceipt, EnclosureRadiatingSurface, EnclosureViewFactorEvidence, EntityDecl, Envelope,
    Fan, FanCurveDecl, FanCurvePoint, FanToleranceBasis, GeometryArtifact, GeometryAssignment,
    InterfaceCardBinding, InterfaceState, LoweredProjectAssembly, MaterialBinding,
    MaterialTolerance, Metadata, OutputRequest, PerfectContactBinding, PowerDissipation,
    ProjectConfigurationState, ProjectNoteBinding, ProjectParameterAssignment,
    ProjectPerformanceSection, ProjectSpec, RadiatingSurface, RadiationEmissivityResponse,
    RadiationSpatialModel, RequirementDirection, RequirementSeverity, RequirementSource,
    RequirementSourceKind, RequirementSourceReview, SafetyFactorPolicy, ScenarioAssemblySection,
    Seeds, SolverSettings, SurfaceOffset, ThermalBoundary, ThermalBoundaryCondition, ThermalLimit,
    TransientBoundarySchedule, TransientBoundaryStep, TransientBoundaryTarget, TransientEnthalpy,
    TransientEnthalpyKnot, TransientInitialTemperature, TransientPhaseConductivity,
    TransientPowerStep, TransientRegionCapacity, TransientRegionEnthalpy, TransientRegionPower,
    TransientSurfaceCapacity, UnitsDoctrine, Vent, Versions, audit_default_receipts,
    lookup_default_policy, requirement_source_reviews,
};
pub use study::{
    StudyBudgets, StudyConstraints, StudyDomain, StudyHole, StudyObjective, StudyOptimizer,
    StudyPhysics, StudyScenario, StudySpec, canonical_study_hash, parse_study_json,
    parse_study_sexpr, print_study_json, print_study_sexpr,
};
pub use wire::{
    CanonicalizationReceipt, DecodedProject, ProjectError, canonical_hash, lower, parse_file,
    parse_json, parse_sexpr, parse_sexpr_lenient, print_json, print_sexpr, recognize,
};
