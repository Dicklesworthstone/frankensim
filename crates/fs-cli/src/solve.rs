//! Deterministic solve orchestration for the `solve` product verb
//! (bead frankensim-extreal-program-f85xj.6.5, slice 1).
//!
//! The driver composes surfaces that already exist separately — fs-session
//! budgets and metering, fs-exec cancellation and the versioned legacy
//! snapshot envelope, fs-ledger operations and content-addressed artifacts —
//! into one product path. Every stage is a ledgered operation carrying the
//! Five Explicits; the driver state after each completed stage is sealed
//! through the fs-exec legacy v1 snapshot envelope and retained as a ledger
//! artifact, so a killed or cancelled run resumes from durable evidence
//! alone. Stages whose authoritative producers are still open refuse with
//! `cli-solve-stage-gap` naming the owning bead; a skeleton run is never
//! presented as an integrated solve.
//!
//! Executing boundary (stated, not implied): `import-verify` and `assign`
//! execute against retained import evidence, `material-resolve` executes
//! against caller-supplied normalized card packs (bead frankensim-hp7tb),
//! and `flow-network` executes the declared Cooling lowering to an
//! interval-certified operating point (bead frankensim-frn2i.2). `conduction`
//! executes when the project declares an explicit conduction setup; older
//! projects without that optional setup refuse with `cli-solve-conduction-undeclared`.
//! `qoi` executes the request-selective declared region temperature maximum
//! when that exact producer is available; unsupported QoI families remain the
//! `cli-solve-qoi-undeclared` refusal. `report` projects the completed producer prefix
//! into retained HTML, JSON, and format-9 package artifacts.
//!
//! Card packs are invocation inputs, so their canonical set root is bound
//! into the run identity: a different pack set is a different run, never the
//! same run with a different answer. The exact pack bytes are retained
//! against the run's first operation alongside the project source, so resume
//! recovers them from the ledger no matter which stage was interrupted, and
//! re-deriving the run identity from the recovered set is what makes that
//! recovery an attestation rather than a restatement.

// Refusals are cold-path values carrying complete diagnostics; the crate's
// refusal idiom (`GeometryImportRefusal`) is by-value for the same reason.
#![allow(clippy::result_large_err)]

use std::cell::Cell;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::hash::BuildHasherDefault;
use std::ops::ControlFlow;
use std::rc::Rc;

use fs_airflow::qoi::{DiscretizationReceipt, JunctionRegion, QoiTermReceipt};
use fs_airflow::registered_qoi::{
    OutputQuery, QoiExecutionLimits, QoiSemanticId, extract_registered_junction_maximum_with_terms,
};
use fs_airflow::requirement_composition::{
    ComplianceOutcome, ThermalLimitSpec, compose_thermal_limits,
};
use fs_blake3::identity::ContentId;
use fs_blake3::{DomainHasher, hash_bytes};
use fs_evidence::ColorRank;
use fs_evidence::uncertainty::{BudgetTotal, EngineeringUncertaintyKind, TermValue};
use fs_exec::CancelGate;
use fs_exec::solver::{
    LegacySnapshotExpectationV1, LegacySnapshotLimitsV1, LegacySnapshotV1Adapter,
    LegacySnapshotV1Error, LegacySolverStateV1, codec,
};
use fs_io::{MESH_ASSIGNMENT_SEMANTICS_VERSION, MeshSelector, NamedFaceGroup};
use fs_ledger::{
    ArtifactInfo, BoundedOpArtifactEdges, CONTROLLED_ARTIFACT_TILE_LEN, ContentHash,
    ControlledOpRead, ControlledVisibleOpPage, EdgeRole, ExecMode, Ledger, LedgerError,
    MAIN_BRANCH, MAX_VISIBLE_OP_PAGE_ROWS, OpArtifactEdge, OpRow, OpVariableField,
    PrehashedOpContent, VisibleOpCursor, VisibleOpPage,
};
use fs_matdb::{ClaimId, SelectionPolicy};
use fs_project::spec::{
    ConductionSetup, RequirementDirection, RequirementSeverity, ThermalBoundaryCondition,
};
use fs_project::{
    BindingRequirements, BindingTarget, ConductionInterfaceLimits, DecodedProject, EntityDecl,
    GeometryArtifact, ImportedMeshLibrary, ProjectSpec, geometry_source_identity, resolve_bindings,
    resolve_conduction_interface_pairs, resolve_geometry_assignments,
};
use fs_rep_mesh::{Soup, TetComplex};
use fs_session::CapabilityToken;

use crate::cards::{CardPackKind, CardPackSet, CardPackSetBuilder, RawCardPack};
use crate::import::{explicits, json_string};
use crate::stage_driver::{
    DurableStageSession, PipelineSchema, ResumeAttestor, RetainedSideArtifact, SessionExplicits,
    StageDescriptor, StageExecution, StagePipeline, StageSessionView,
    derive_pipeline_capability_token, derive_run_id_bytes, discover_and_attest_resume,
    envelope_provenance, format_run_receipt_json, format_stage_ir, ledger_refusal,
    resolve_stage_consumption, validate_checkpoint_prefix_for, validate_state_shape_for,
};

mod input_propagation;
mod joint_parameters;

/// Domain separating solve-run identity derivation from every other hash.
pub const SOLVE_RUN_IDENTITY_DOMAIN: &str = "org.frankensim.fs-cli.solve-run.v1";
/// Driver semantics version bound into run identity and driver state.
///
/// Bumped to 3 when `material-resolve` stopped being a typed gap: the stage
/// set a run identity stands for changed, and the run preimage gained the
/// admitted card-pack-set root. A v2 checkpoint therefore cannot be mistaken
/// for a v3 run. Bumped to 4 when `flow-network` stopped being a typed gap
/// (frankensim-frn2i.2): v3 checkpoints cannot resume into a v4 stage set.
/// Bumped to 5 when projects carrying an explicit conduction setup began
/// executing the real volumetricizer and heterogeneous conduction solver.
/// Bumped to 6 when declared matching-P1 interfaces began executing through
/// region-owned traces and the card-backed contact operator.
/// Bumped to 7 when interface-resolution evidence identities switched from
/// ambiguous delimiter joining to length-framed fields. Bumped to 8 when the
/// request-selective temperature-maximum QoI became a real sixth producer and
/// report became the next typed stage gap. Bumped to 9 when report, package,
/// and run became real. Bumped to 10 when the conduction stage began
/// consuming the flow-network operating point through a declared
/// airflow-convection law (derived Robin rows, conjugate solid/air fixed
/// point, receipt schema v3): a v9 conduction checkpoint describes a solve
/// whose Robin rows were all declared, and cannot resume into a stage set
/// where some are derived. Bumped to 11 when fs-mesh facet recovery began
/// accepting any coplanar tiling and iterating to a fixed point: identical
/// inputs now volumetricize to a different (and, for finned bodies, an
/// existing rather than refused) tet complex, so a v10 conduction
/// checkpoint must not resume into it. Version 12 adds the uniform h-ladder.
/// Version 13 removes the unevaluated adaptive-convergence claim; old receipts
/// carrying that claim must not share a resumable run identity with this driver.
/// Version 14 executes bounded enriched-dual adaptive studies for linear solids.
/// Version 15 records uniform enrichment when marked refinement fails mesh quality.
/// Version 16 preserves finite contact through refinement and uses the actual
/// linear/nonlinear residual and Jacobian for enriched goal comparisons.
/// Version 17 closes the independent-air-branch feedback in adaptive goals.
/// Version 18 retains declared-input propagation in the conduction receipt,
/// admits refined meshes by dihedral floor alone (radius-edge is disclosed),
/// and measures boundary, model-form, solver and measurement budget terms.
/// Version 19 solves declared card-backed ambient radiation alongside the
/// conventional boundary, preserving separate convective and radiative power.
/// Version 20 measures adaptive accuracy on the temperature rise above the
/// coolest declared reference and lets a tolerance-met study supply the
/// Discretization term.
/// Version 21 moves declared radiative-reservoir temperatures with the
/// envelope in the boundary-condition propagation vertices.
/// Version 22 retains a componentwise adjoint roundoff bound on the published
/// temperature maximum and publishes it as the Roundoff budget term.
/// Version 23 propagates declared material conductivity tolerances (fsim v6)
/// into the Parameters budget term by bound re-solves.
/// Version 24 bounds linear solver error on the published region maximum,
/// including possible hot-node relocation, with outward residual/inverse analysis.
/// Version 25 allocates requested QoI accuracy to bounded linear maximum
/// corrections on each mesh, with independent physical residual revalidation.
/// Version 26 encloses linear solid/air maximum error with the complete affine
/// air-reference feedback, including the response solves' residual error.
/// Version 27 propagates declared surface-offset bands (fsim v7) into the
/// Geometry budget term by same-topology bound re-solves.
/// Version 28 verifies bounded approximate-inverse proposals when comparison
/// dominance cannot establish a linear maximum-error bound.
/// Version 29 balances coarse and enriched linear maximum errors against the
/// measured adaptive discretization estimate, re-probing every changed field.
/// Version 30 proves the solid inverse of systems above the dense proposal
/// cap by bounded interval LDL elimination before the shifted-Gram fallback,
/// so large obtuse-mesh rungs publish a verified coupled solver bound.
/// Version 31 atomically adopts physically accepted coupled corrections,
/// rebuilding the field, Robin boundary and live air receipt before export.
/// Version 32 adds opt-in native nominal-adjoint reports on the final field.
/// Version 33 retains the published mesh and field as VTU beside the solution
/// and names it in the conduction receipt (`field_artifact`).
/// Version 34 states, for an indeterminate requirement, the unmeasured terms
/// and the combined magnitude that would flip it to fail (report bytes).
/// Version 35 admits a `pressure-drop` scalar output beside the decision QoI.
/// Version 36 admits `fan-power` (fsim v9 fan efficiency) and gives every
/// additional row one shape: value, unit, certified `interval`, source.
/// Version 37 admits the surface family (mean, spread, std-dev) over a
/// declared surface named by the output's `:region` (fsim v9).
/// Version 38 retains original emissivity-law validity in radiation adjoints
/// through the shared physical owner; earlier receipts cannot resume into it.
/// Version 39 publishes complete prescribed air-inlet derivatives and
/// permits their use in nominal-adjoint uncertainty calibration.
/// Version 40 includes complete single-bank fan-speed controls in native
/// adjoints; old derivative receipts cannot resume into these semantics.
/// Version 41 differentiates independently controlled series/parallel fan banks;
/// earlier derivative receipts cannot resume into multi-bank calibration.
/// Version 42 publishes regional conductivity-multiplier controls through the
/// complete accepted thermal adjoint; earlier reports cannot substitute for them.
/// Version 43 propagates natural-convection card allowances through their full
/// fixed point and excludes frozen-coefficient error certificates/corrections.
/// Version 44 queries contact resistance at the declared manufactured joint
/// state and requires full temperature/state-band support on the same card.
/// Version 45 preserves independent radiative reservoirs in ambient sweeps
/// and retains refused joint input corners as unmeasured rather than zero.
/// Version 46 propagates declared manufactured-joint resistance bands jointly
/// with conductivity tolerances; unexecuted corner designs remain unmeasured.
/// Version 47 evaluates every declared boundary/model-form corner, including
/// stronger coefficients and cold-side deviations; unknown interaction is null.
/// Version 48 includes complete natural-convection coefficient feedback in
/// adaptive goals and admits only independently residual-checked comparisons.
/// Version 49 retains explicitly requested, nominal linear regional mean
/// enclosures without promoting the distinct maximum-temperature decision.
/// Version 50 executes declared finite-time storage with nested backward-Euler
/// grids and retains final-time evidence without steady-solution certificates.
/// Version 56 preserves original matching contacts and their source validity
/// in continuum regional mean bounds; earlier receipts cannot resume this path.
/// Version 57 carries total specific enthalpy as native transient history and
/// reports phase fractions without inferring latent state from temperature.
/// Version 58 couples native enthalpy to sourced ambient radiation and retains
/// the accepted physical residual, nonlinear heat and cumulative trial work.
/// Version 59 closes steady natural and forced convection on distinct surfaces
/// through the same solid, retaining each reservoir's independent heat account.
/// Version 60 couples native total enthalpy to physical natural convection,
/// including ambient radiation, with immutable history and full endpoint gates.
/// Version 61 applies declared regional liquid-fraction conductivity in native
/// enthalpy transport while retaining the sourced base tensor and exact tangent.
/// Version 62 initializes each declared body from its regional enthalpy state,
/// preserving explicit uniform-temperature assertions and initial source validity.
/// Version 63 admits complete steady mixed natural/forced-convection adjoints.
/// Version 64 admits distinct natural/forced boundaries in capacity transients.
/// Version 65 couples native total enthalpy to the retained quasi-steady fan
/// network, with updated-reference physical residual and actual-air heat gates.
/// Version 66 closes natural reservoirs, forced air and radiation together
/// over immutable native total-enthalpy history, including latent plateaus.
/// Version 67 differentiates accepted native enthalpy trajectories with exact
/// history, regional delivered-power and frozen-reference-density pullbacks.
/// Version 68 retains complete ambient-radiation feedback in native enthalpy
/// history, power and reference-density trajectory adjoints.
/// Version 69 adds sourced per-surface emissivity and reservoir-temperature
/// trajectory controls through the same complete enthalpy transpose.
/// Version 70 retains complete natural-convection and streamwise air feedback
/// in native enthalpy trajectory adjoints, including the original endpoint gates.
/// Version 71 preserves the original physical acceptance target and wall means
/// while binding complete convective enthalpy trajectory adjoints.
/// Version 72 adds physical natural reservoirs, branch inlets and independent
/// fan-bank speed controls to the complete native enthalpy trajectory adjoint.
/// Version 73 requires admitted two-sided wall and ambient neighborhoods for
/// natural-convection derivatives, including transient reservoir controls.
/// Version 74 returns regional conductivity and named matching-contact
/// resistance controls through the complete native enthalpy trajectory dual.
/// Version 75 differentiates native heat-capacity histories with complete
/// ambient-radiation feedback and original-convection/emissivity/reservoir controls.
/// Version 76 includes natural-convection and combined radiative feedback in
/// heat-capacity adjoints with independent physical natural-reservoir controls.
/// Version 77 requires the full capacity-storage airflow endpoint residual at
/// actual marched references, with an original target and counted physical audits.
/// Version 78 includes complete streamwise airflow feedback and physical inlet
/// and independent fan-bank speed controls in capacity-storage trajectory adjoints.
/// Version 79 admits mixed natural/forced-convection adaptive goals, with
/// optional ambient radiation and complete physical boundary-law feedback.
/// Version 80 admits unique prescribed baths in native enthalpy trajectories
/// and reports independent bath-temperature controls with complete fixed-row
/// semantics. Previous trajectory receipts and uncertainty calibrations must
/// not resume under these changed physical and derivative semantics.
/// Version 81 admits native transient spatial ladders with one shared forward
/// time-step allowance and explicit combined spatial/temporal error evidence.
/// Version 82 connects native closed gray-diffuse enclosure radiation to the
/// shared coupled solver, original convective air exchange and retained reports.
/// Frozen-enclosure derivative and algebraic-bound claims remain refused.
/// Version 83 retains the forward sampled thermal peak on native trajectories.
/// Version 84 connects reflected-enclosure exchange to native total-enthalpy
/// trajectories and full steady max/mean adjoints consumed by nominal-control UQ.
/// Version 85 composes steady enclosure derivatives with natural convection,
/// transported-air feedback, fan controls and the complete prescribed-value lift.
/// Version 86 completes both declared enclosure storage coordinates, dynamic
/// natural/air boundaries and final or sampled-peak trajectory sensitivities.
/// Version 87 connects original enthalpy convection controls to native
/// final-time nominal-adjoint uncertainty calibration.
/// Version 88 admits genuine vacuum and prescribed-flux enclosure patches,
/// preserving external heat accounts and complete steady/trajectory derivatives.
/// Version 89 selects local P1 radiation emission inside native enthalpy Newton
/// solves, retaining the same physical owner in natural and transported-air audits.
/// Version 90 connects pointwise enthalpy radiation to complete trajectory
/// adjoints, physical boundary controls and nominal-adjoint uncertainty studies.
/// Version 91 connects prescribed capacity baths and original heat-flux controls
/// to complete transient adjoints and native uncertainty calibration.
/// Version 92 connects the steady open-cavity model to the complete thermal
/// transpose with independently sourced emissivities and one black-bath control.
/// Version 93 connects native steady temperature-varying contact to the shared
/// source-backed physical residual/heat gates without frozen-contact bounds.
/// Version 94 carries the accepted contact temperature field into each next
/// natural/airflow response on the same mesh instead of restarting it cold.
/// Version 95 aligns both transient grids to prescribed boundary switches,
/// including trajectories with no regional power schedule.
/// Version 96 advances native capacity histories with the original evolving
/// contact law and retains the accepted face queries and physical heat balance.
/// Version 97 uses the complete coupled Newton owner for steady source-curve
/// contact, retaining its actual tangent, damping and numerical work evidence.
/// Version 98 carries continuous-curve capacity contact through the complete
/// transient Newton owner, including constant bulk and source-knot starts.
/// Version 99 advances source-backed temperature-dependent contact through
/// native total-enthalpy trajectories, retaining physical storage and source queries.
/// Version 100 composes steady source-contact Newton responses with
/// area-mean ambient radiation, preserving fresh endpoint gates and convection-
/// only air exchange without an artificial convection bath.
/// Version 101 adds pointwise ambient and enclosure radiation to the existing
/// source-contact enthalpy owner, retaining its complete physical endpoint gates.
/// Version 102 integrates source-surface enthalpy contact fixed points and
/// prescribed-bath storage through the shared physical endpoint owner.
/// Version 105 composes source-surface contact fixed points with local ambient
/// and enclosure radiation through prescribed, natural and transported-air heat.
/// Version 106 connects live capacity contact with natural convection.
/// Version 107 connects native selected-node adjoints to the complete smooth
/// source-contact/material tangent and independent whole-law resistance controls.
/// Version 108 composes live capacity contact with transported air and mixed
/// natural/forced convection under the same physical endpoint gates.
/// Version 109 composes source-surface steady contact fixed points with the
/// original area-mean ambient-radiation loop and shared physical endpoint audit.
/// Version 110 composes live capacity contact with area-mean ambient radiation
/// through prescribed, natural and transported-air boundary paths.
/// Version 111 connects live capacity contact to closed reflected-radiation
/// exchange through the same prescribed, natural and transported-air owners.
/// Version 112 carries the complete live-contact adjoint through natural
/// convection, retaining signed wall and ambient feedback at the physical field.
/// Version 113 composes steady live contact with closed area-mean enclosure
/// radiation, including fresh radiative nodal loads and reservoir reactions.
/// Version 114 carries live-contact adjoints through transported air and mixed
/// natural/forced convection, including inlet and native fan-speed controls.
/// Version 115 connects prescribed-boundary capacity histories to the complete
/// live-contact endpoint transpose, including the full prescribed-bath lift.
/// Version 116 composes steady live contact with open enclosure radiation,
/// retaining physical-surface heat separately from the explicit black reservoir.
/// Version 117 admits capacity trajectories with open enclosure exchange,
/// including live contact, natural convection and transported-air feedback.
/// Version 118 differentiates steady live-contact closed/open enclosures
/// through the complete material, contact, convection and radiosity dual.
/// Version 120 differentiates steady live contacts with ambient radiation,
/// including radiation-only traces and natural/transported-air feedback.
/// Version 121 adds complete prescribed-temperature controls and regional
/// volume-mean goals to those live-contact adjoints, including radiation.
/// Version 122 composes capacity/contact trajectories with ambient radiation
/// adjoints and admits radiation-only traces without convection controls.
/// Version 123 exposes whole-law contact and regional conductivity controls
/// throughout live-contact capacity histories through the same complete dual.
/// Version 124 composes those histories with natural and transported-air
/// sensitivities while retaining the solid and separate air-energy gates.
/// Version 125 reverses original live-contact total-enthalpy endpoints through
/// latent storage, phase conductivity and prescribed/natural/air boundaries.
/// Version 126 includes pointwise ambient and closed/open enclosure radiation
/// in those same live-contact enthalpy adjoints and physical heat accounts.
/// Version 127 admits explicit local-temperature source emissivity in the
/// pointwise enthalpy solve, including live contact and boundary feedback.
/// Version 128 differentiates original shared emissivity-source ordinates and
/// independent radiation reservoirs through those complete enthalpy histories.
/// Version 129 admits local-temperature material emission and reflection in
/// closed/open pointwise enthalpy enclosures, including source-backed contact.
/// Version 130 differentiates original material-emissivity sources through
/// closed/open enclosure histories, including one shared black-bath control.
/// Version 131 admits adaptive spatial refinement through original temperature-
/// dependent contacts, including complete natural and transported-air feedback.
/// Version 132 includes ambient radiation in those live-contact adaptive goals,
/// admitting radiation-only traces for fixed and live contact and measuring
/// adaptive rise tolerances from declared radiative reservoirs as well.
/// Version 133 admits closed/open reflected-enclosure adaptive goals through
/// original contact and convection plus complete physical radiative fluxes.
/// Version 134 shares the physical solve geometry across surface power, airflow
/// measures, retained fields and adjoints when propagating geometry offsets.
/// Version 135 includes declared thin-coating heat storage in both native
/// temperature grids and every coupled capacity response and energy audit.
/// Version 136 differentiates declared surface watts and duties through the
/// complete native capacity and total-enthalpy trajectories on physical traces.
/// Version 137 admits coated temperature-trajectory adjoints with complete
/// storage history and a capacity control that scales only volume storage.
/// Version 138 retains the paired radiation-on/off comparison for transient
/// projects, solving the radiation-off endpoint as its own trajectory pair.
/// Version 139 recovers flat faces whole where a body's own triangles need more
/// than a few points each: bodies with round faces, refused before, get a mesh,
/// and a body that took more points than that to mesh gets a different one.
/// Version 144 retains the version 142 answers and material bindings and
/// states interval bounds and required margins in the published evidence.
/// Version 145 varies user-supplied convection coefficients independently
/// of one another and of the coefficient range from the heat-transfer law.
/// Version 146 proves the guaranteed range of the hottest point for one material whose
/// conductivity varies with temperature too, on the finest solved mesh that is not too
/// large for it, and for a part that one surface cools in still air; it is the
/// discretization term wherever it is no wider than the estimate. Conductivity
/// tolerances of several bodies move one by one instead of together. A ladder whose
/// first subdivision is refused for a thin element starts from another mesh.
pub const SOLVE_DRIVER_VERSION: u32 = 146;

const SOLVE_STAGE_SCHEMA: &str = "frankensim.cli.solve-stage.v1";
const SOLVE_RUN_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-run-receipt.v1";
const IMPORT_VERIFY_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-import-verify-receipt.v1";
const ASSIGN_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-assignment-binding.v1";
const MATERIAL_RESOLVE_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-material-resolve-receipt.v1";
const IMPORT_IR_SCHEMA: &str = "frankensim.cli.geometry-import.v1";
const IMPORT_SUMMARY_SCHEMA: &str = "frankensim.cli.geometry-import-receipt.v1";

pub(crate) const PROJECT_SOURCE_KIND: &str = "solve-project-source";
const STAGE_STATE_KIND: &str = "solve-stage-state";
const STAGE_RECEIPT_KIND: &str = "solve-stage-receipt";
const RUN_RECEIPT_KIND: &str = "solve-run-receipt";
const MATERIAL_USAGE_KIND: &str = "solve-material-usage-receipt";
const CONDUCTION_SOLUTION_KIND: &str = "solve-conduction-solution";
/// The published mesh and field as ParaView-readable VTU (fs-viz), retained
/// beside the solution so `report` exports exactly these bytes.
pub(crate) const CONDUCTION_FIELD_VTU_KIND: &str = "solve-conduction-field-vtu";
const CONDUCTION_INTERFACE_EVIDENCE_KIND: &str = "solve-conduction-interface-evidence";
const IMPORT_SUMMARY_KIND: &str = "geometry-import-run-receipt";
const IMPORT_RAW_KIND: &str = "geometry-source";
const IMPORT_PROMOTION_KIND: &str = "geometry-import-receipt";
const IMPORT_MESH_KIND: &str = "geometry-mesh-ply";
const IMPORT_ASSIGNMENT_KIND: &str = "geometry-assignment-report";

const IMPORT_SOURCE_LABEL_AUTHORITY: &str = "caller-reported";
const IMPORT_SUMMARY_AUTHORITY: &str = "retained-import-and-assignment-evidence";
const IMPORT_SUMMARY_NO_CLAIM: &str = "the ledger binds exact raw bytes, fs-io receipts, one \
    promoted finite tessellation, and the project assignment report; the project row's legacy \
    FNV hook and a caller-supplied source label do not authenticate custody, physical/CAD \
    sameness, continuum coverage, units, or topology beyond the retained lower-layer claims";
const IMPORT_VERIFY_AUTHORITY: &str = "re-hashed retained import evidence";
const IMPORT_VERIFY_NO_CLAIM: &str =
    "does not prove the imported geometry is watertight, meshable, or physically meaningful";
const MATERIAL_RESOLVE_AUTHORITY: &str = "declared-binding-resolution-against-admitted-card-packs";
const FLOW_NETWORK_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-flow-network-receipt.v1";
const CONDUCTION_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-conduction-receipt.v7";
const CONDUCTION_SOLUTION_SCHEMA: &str = "frankensim.cli.solve-conduction-solution.v1";
const QOI_RECEIPT_SCHEMA: &str = "frankensim.cli.solve-qoi-candidate.v2";

mod adaptive_balance;
mod algebraic;
mod conjugate;
mod contact;
mod mean_bound;
mod natural;
mod nominal_adjoint;
mod peak_limit;
mod radiation;
mod recompute_cache;
mod report_stage;
mod transient;
pub(crate) use recompute_cache::{
    ExtractedSolveInputs, extract_solve_inputs_from_ledger, reimport_retained_geometry_for_fork,
    solve_project_with_recompute,
};
pub(crate) use report_stage::{CompletedRunExport, load_completed_run};
use report_stage::{ReportStageProduct, report_receipt};
const CONDUCTION_INTERFACE_EVIDENCE_SCHEMA: &str =
    "frankensim.cli.solve-conduction-interface-evidence.v2";
/// Specific gas constant of dry air, J/(kg·K); used only for the declared
/// envelope-derived density estimate (see FLOW_NETWORK_NO_CLAIM).
const AIR_SPECIFIC_GAS_CONSTANT: f64 = 287.05;
const FLOW_NETWORK_AUTHORITY: &str =
    "lossless-project-lowering-plus-interval-certified-operating-point";
const FLOW_NETWORK_UNDECLARED_AUTHORITY: &str = "declared-absence-of-an-air-network";
const FLOW_NETWORK_UNDECLARED_NO_CLAIM: &str = "the project declares no fan, fan system, vent, \
    airflow leakage or airflow-derived boundary, so no operating point exists and none is \
    claimed; every thermal boundary coefficient is the declared one";
const FLOW_NETWORK_NO_CLAIM: &str = "the stage proves the declared fan system lowered losslessly \
    and the enclosure network produced an interval-certified nominal operating point under the \
    declared orifice/leakage models; it does not authenticate manufacturer curve data, system \
    effects, compressibility, installation effects, or any experimental validation, and the \
    envelope-derived air density is a declared ideal-gas estimate, not a measurement";
const CONDUCTION_AUTHORITY: &str = "retained-promoted-mesh-plus-declared-region-seeds-plus-\
    audited-labeled-volume-plus-matdb-backed-heterogeneous-steady-conduction-and-explicit-matching-p1-contact";
const CONDUCTION_NO_CLAIM: &str = "the stage solves the declared finite mesh with static \
    Dirichlet, Neumann, and Robin laws, exact matching-P1 finite contact resistance, and audits \
    algebraic residual and energy closure; it does not authenticate source geometry or material \
    claims, establish mesh convergence, or support nonmatching or temperature-varying contact; \
    declared surface radiation closes an area-mean gray patch law against a black reservoir \
    with card-backed fixed emissivity, and carries its own physical and derivative limits; \
    when a declared airflow-convection law is present it closes ONE branch's solid/air fixed \
    point over card-derived Robin rows with frozen dry-air properties and a 1-D stream-wise air \
    chain, disclosing rather than propagating the flow bracket, and claims no experimental \
    validation and no maturity level for that exchange; mesh quality (dihedral, radius-edge, \
    flat and sliver tets), the flat-tet repair and the recovery budgets that produced the mesh \
    are DISCLOSED in this receipt; radius-edge is not enforced";
const MATERIAL_RESOLVE_NO_CLAIM: &str = "the stage proves that every declared region and \
    interface resolves to an admitted card whose selected claim covers the declared temperature \
    range, and retains that claim's replayable usage receipt; it does not authenticate the pack \
    producer, validate the claim against any external corpus, narrow or replace a claim's stated \
    uncertainty, or upgrade an Unstated uncertainty into a bound";
const ASSIGNMENT_REPORT_AUTHORITY: &str = "finite-tessellation-selection";
const ASSIGNMENT_REPORT_NO_CLAIM: &str = "selectors classify the supplied finite tessellation \
    only; caller-supplied source and subject identities are retained but not authenticated; no \
    between-facet, continuum-topology, self-intersection, CAD-semantic, or \
    physical-region-sameness claim is made";

/// Historical type identity of the driver state inside the legacy v1
/// snapshot envelope (`b"fsclisol"` as big-endian bytes).
const DRIVER_STATE_TYPE_ID_V1: u64 = 0x6673_636c_6973_6f6c;
const DRIVER_STATE_SCHEMA_VERSION_V1: u32 = 1;

/// Whole-envelope cap for a retained driver-state snapshot.
const MAX_STATE_ENVELOPE_BYTES: u64 = 4 * 1024 * 1024;
const STATE_HASH_POLL_BYTES: u32 = 64 * 1024;
/// Maximum solve-owned byte work between evidence cancellation observations.
const EVIDENCE_POLL_BYTES: usize = CONTROLLED_ARTIFACT_TILE_LEN;
/// Longest canonical signed/unsigned 64-bit JSON integer spelling.
const MAX_JSON_INTEGER_BYTES: usize = 20;
/// Longest finite Rust `f64::to_string()` spelling. The negative smallest
/// subnormal needs 327 bytes because finite `Display` uses fixed decimal text
/// at that magnitude.
const MAX_CANONICAL_F64_BYTES: usize = 327;
/// Longest canonical decimal spelling of a `u32`.
const MAX_CANONICAL_U32_BYTES: usize = 10;
/// Separator-inclusive bound for one canonical writer vertex line.
const MAX_CANONICAL_PLY_VERTEX_LINE_BYTES: usize = MAX_CANONICAL_F64_BYTES * 3 + 2;
/// Separator-inclusive bound for one canonical writer triangle line.
const MAX_CANONICAL_PLY_FACE_LINE_BYTES: usize = MAX_CANONICAL_U32_BYTES * 3 + 4;
/// Solve-local ceiling for retained names and identities that are compared or
/// hashed outside the JSON cursor. This retains the lower-layer 4-KiB default
/// and keeps every individual scalar operation below one evidence tile.
const MAX_SOLVE_EVIDENCE_LABEL_BYTES: usize = 4096;
type SolveEvidenceSet<T> = HashSet<T, BuildHasherDefault<DefaultHasher>>;

/// Read cap for stage receipts and import summaries consumed on resume.
pub(crate) const MAX_RECEIPT_READ_BYTES: u64 = 4 * 1024 * 1024;
/// Materialization cap for retained mesh and assignment-report evidence that
/// solve must parse. Raw sources and opaque promotion receipts are verified
/// incrementally and are not constrained by this parse envelope.
const MAX_PARSED_EVIDENCE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum opaque lower-layer receipt bytes solve will stream for one source.
const MAX_OPAQUE_IMPORT_RECEIPT_BYTES: u64 = 4 * 1024 * 1024;
/// Absolute project-wide solve-verification admitted-input/work envelope. The
/// effective cap is the smaller of this value and the project's declared
/// memory-budget value. This byte-total preflight is not a peak-allocation
/// proof: evidence materialization, incremental UTF-8 copies, and parser-owned
/// allocations can coexist within one candidate verification.
const MAX_TOTAL_SOLVE_EVIDENCE_BYTES: u64 = 512 * 1024 * 1024;
/// Invocation-wide cumulative work envelope for discovery and retained
/// evidence re-attestation. This deterministic conservative byte-equivalent
/// measure charges controlled input bytes once, accepted copy/comparison and
/// derived-output bytes, plus fixed proxies for ids/items. It is not exact CPU
/// accounting. The separate visible-id ceiling prevents a long history of tiny
/// rows from avoiding this byte envelope.
const MAX_SOLVE_INVOCATION_WORK_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum visible operation IDs examined by one solve invocation.
#[doc(hidden)]
pub const MAX_SOLVE_VISIBLE_OP_IDS: usize = 8192;
/// Maximum fixed-size descending pages consumed before an explicit refusal.
pub(crate) const MAX_SOLVE_VISIBLE_OP_PAGES: usize =
    MAX_SOLVE_VISIBLE_OP_IDS.div_ceil(MAX_VISIBLE_OP_PAGE_ROWS);
/// Byte-equivalent work charged for one fixed-size operation id.
const OP_ID_WORK_BYTES: u64 = 8;
/// Fixed byte-equivalent work charged for one typed operation sidecar.
const OP_CONTENT_IDENTITY_WORK_BYTES: u64 = 256;
/// Byte-equivalent work charged for one role-qualified content-hash edge.
const EDGE_ITEM_WORK_BYTES: u64 = 33;
/// Byte-equivalent work charged for one bounded project/assignment item.
const DERIVATION_ITEM_WORK_BYTES: u64 = 64;
/// Edge scan cap per operation while locating retained evidence.
pub(crate) const EDGE_SCAN_CAP: usize = 1024;
const QOI_REGION_POLL_ITEMS: usize = 1024;
/// Largest distinct claim-usage receipt set one `material-resolve` operation
/// retains. Together with the card-pack ceiling this keeps the stage's typed
/// edge set inside the ledger's bounded scan.
const MAX_MATERIAL_USAGE_RECEIPTS: usize = 512;
/// Read cap for one retained card pack recovered during resume. This mirrors
/// the admission ceiling so a pack that was admissible on the fresh path
/// cannot become unreadable on the resume path.
const MAX_CARD_PACK_READ_BYTES: u64 = crate::cards::MAX_CARD_PACK_BYTES;
/// Largest geometry set the solve evidence contract can attest completely.
/// One import operation has at most `4 * sources + 1` typed edges, so 255
/// sources fit under the ledger's 1024-edge bounded scan.
const SOLVE_MAX_IMPORT_SOURCES: usize = 255;

/// Stable solve evidence-verification phases exposed only for deterministic
/// conformance-test cancellation plans.
///
/// Production callers request cancellation through [`CancelGate`] directly.
/// This enum does not grant a callback or any publication authority.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveEvidencePhase {
    /// Read one descending, frozen-high-water page of visible operation ids.
    VisibleOpPage,
    /// Retrieve one bounded candidate operation row.
    CandidateOpRowRead,
    /// Convert one guarded candidate text field after controlled delivery.
    CandidateOpTextConversion,
    /// Recompute one candidate operation's typed content identity.
    OperationContentIdentity,
    /// Render the project-derived Five Explicits.
    FiveExplicitsRender,
    /// Compare retained and re-rendered Five Explicits in bounded tiles.
    FiveExplicitsCompare,
    /// Render the canonical project JSON once for import-row comparison.
    CanonicalProjectRender,
    /// Validate one decoded project through its lower-layer validator.
    ProjectValidation,
    /// Derive the canonical project and solve-run identities.
    ProjectIdentityDerive,
    /// Re-derive the project's stable entity identities.
    EntityResolution,
    /// Derive assignment identities, rows, or the canonical assignment receipt.
    AssignmentDerivation,
    /// Resolve declared bindings against the admitted card library, or build
    /// the canonical material-resolve receipt.
    MaterialBindingResolution,
    /// Lower the declared cooling fan system and solve the enclosure's
    /// network operating point, or build the canonical flow-network receipt.
    FlowNetworkSolve,
    /// Extract and compose the declared request-selective thermal QoI.
    QoiExtraction,
    /// Materialize one retained card pack during resume.
    ///
    /// The optional plan index is the pack's canonical position in the set.
    ResumeCardPackRead,
    /// Decode and re-admit one recovered card pack during resume.
    ResumeCardPackDecode,
    /// Construct one canonical stage receipt from already verified evidence.
    ReceiptDerivation,
    /// Retrieve one bounded operation edge page.
    EdgePageRead,
    /// Retrieve one bounded artifact descriptor used by discovery or re-attestation.
    ArtifactDescriptorRead,
    /// Retrieve one fixed operation-edge lineage seal.
    EdgeSealRead,
    /// Compare one bounded retained edge set with its exact expected set.
    EdgeSetCompare,
    /// Parse the retained geometry-import operation IR.
    ImportIrParse,
    /// Compare the import IR's embedded project with a canonical rendering.
    ImportIrCanonicalCompare,
    /// Check import-IR named-group face and name uniqueness without sorting.
    ImportIrDuplicateCheck,
    /// Materialize the retained geometry-import summary.
    ImportSummaryRead,
    /// Incrementally validate and copy the retained import summary as UTF-8.
    ImportSummaryUtf8,
    /// Parse the retained geometry-import summary.
    ImportSummaryParse,
    /// Verify one retained raw source without materializing it.
    RawSourceRead,
    /// Verify one opaque lower-layer promotion receipt.
    PromotionReceiptRead,
    /// Materialize one promoted canonical PLY.
    PromotedMeshRead,
    /// Check one promoted PLY's bounded canonical header and body shape.
    PromotedMeshPreflight,
    /// Decode and range-check one canonical promoted PLY payload.
    PromotedMeshDecode,
    /// Re-scan one promoted PLY for exact fs-io writer token spellings.
    PromotedMeshEncodeCompare,
    /// Range-check retained named-group face references in bounded tiles.
    NamedGroupFaceRange,
    /// Materialize one assignment report.
    AssignmentReportRead,
    /// Incrementally validate and copy one assignment report as UTF-8.
    AssignmentReportUtf8,
    /// Parse and re-attest one assignment report.
    AssignmentReportParse,
    /// Materialize the retained canonical project during resume.
    ResumeProjectRead,
    /// Incrementally validate and copy the retained canonical project.
    ResumeProjectUtf8,
    /// Strictly parse the retained project in one bounded opaque call.
    ResumeProjectParse,
    /// Compare the parser's canonical project with retained bytes in tiles.
    ResumeProjectCanonicalCompare,
    /// Materialize a retained driver checkpoint during resume.
    ResumeStateRead,
    /// Decode and inspect a retained driver checkpoint envelope.
    ResumeStateDecode,
    /// Materialize a retained stage receipt during resume.
    ResumeStageReceiptRead,
    /// Incrementally validate and copy a retained stage receipt as UTF-8.
    ResumeStageReceiptUtf8,
    /// Parse a retained import-verification receipt during resume.
    ResumeStageReceiptParse,
    /// Compare one reconstructed canonical stage receipt with retained bytes.
    ///
    /// The optional plan index is the completed-stage index for this phase.
    ResumeStageReceiptCanonicalCompare,
    /// Final gate observation after a successful stage body and before any
    /// clock, charge, or ledger publication for that stage.
    PrePublication,
}

/// Deterministic conformance-test plan that requests the supplied gate at one
/// typed evidence-work checkpoint.
///
/// `after_units` is a phase-relative lower bound. Byte phases observe it at
/// fixed boundaries no wider than [`EVIDENCE_POLL_BYTES`]; item and opaque-call
/// phases observe it before and after each owned item/call. A plan can only
/// request the gate once and cannot run caller code.
#[doc(hidden)]
#[derive(Debug)]
pub struct SolveCancellationPlan {
    phase: SolveEvidencePhase,
    /// Optional phase-defined item index: geometry-source index for import
    /// evidence, or completed-stage index for canonical stage receipts.
    source_index: Option<usize>,
    after_units: u64,
    fired: Cell<bool>,
}

impl SolveCancellationPlan {
    /// Construct a one-shot deterministic cancellation request.
    #[doc(hidden)]
    #[must_use]
    pub const fn new(
        phase: SolveEvidencePhase,
        source_index: Option<usize>,
        after_units: u64,
    ) -> Self {
        Self {
            phase,
            source_index,
            after_units,
            fired: Cell::new(false),
        }
    }

    /// Whether this plan reached its requested checkpoint.
    #[doc(hidden)]
    #[must_use]
    pub fn fired(&self) -> bool {
        self.fired.get()
    }

    fn observe(
        &self,
        gate: &CancelGate,
        phase: SolveEvidencePhase,
        source_index: Option<usize>,
        units: u64,
    ) {
        if !self.fired.get()
            && self.phase == phase
            && self.source_index == source_index
            && units >= self.after_units
        {
            self.fired.set(true);
            gate.request();
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct EvidenceCancelled;

#[derive(Debug, Clone, Copy)]
pub(crate) enum InvocationWorkExceeded {
    CumulativeBytes { attempted: u64 },
    VisibleIds { limit: usize },
    VisiblePages { limit: usize },
}

#[derive(Debug, Default)]
pub(crate) struct InvocationWorkLedger {
    used: Cell<u64>,
}

impl InvocationWorkLedger {
    fn charge(&self, bytes: u64) -> Result<u64, InvocationWorkExceeded> {
        let attempted =
            self.used
                .get()
                .checked_add(bytes)
                .ok_or(InvocationWorkExceeded::CumulativeBytes {
                    attempted: u64::MAX,
                })?;
        if attempted > MAX_SOLVE_INVOCATION_WORK_BYTES {
            return Err(InvocationWorkExceeded::CumulativeBytes { attempted });
        }
        self.used.set(attempted);
        Ok(attempted)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct EvidenceWork<'a> {
    gate: &'a CancelGate,
    plan: Option<&'a SolveCancellationPlan>,
    invocation: Option<&'a InvocationWorkLedger>,
}

impl<'a> EvidenceWork<'a> {
    pub(crate) const fn new(
        gate: &'a CancelGate,
        plan: Option<&'a SolveCancellationPlan>,
        invocation: &'a InvocationWorkLedger,
    ) -> Self {
        Self {
            gate,
            plan,
            invocation: Some(invocation),
        }
    }

    #[cfg(test)]
    const fn unmetered(gate: &'a CancelGate, plan: Option<&'a SolveCancellationPlan>) -> Self {
        Self {
            gate,
            plan,
            invocation: None,
        }
    }

    fn checkpoint(
        self,
        phase: SolveEvidencePhase,
        source_index: Option<usize>,
        units: u64,
    ) -> Result<(), EvidenceCancelled> {
        if let Some(plan) = self.plan {
            plan.observe(self.gate, phase, source_index, units);
        }
        if self.gate.is_requested() {
            Err(EvidenceCancelled)
        } else {
            Ok(())
        }
    }

    fn is_requested(self) -> bool {
        self.gate.is_requested()
    }

    fn charge(self, bytes: u64) -> Result<u64, InvocationWorkExceeded> {
        self.invocation
            .map_or(Ok(bytes), |meter| meter.charge(bytes))
    }
}

#[derive(Debug)]
pub(crate) enum EvidenceReadError {
    Cancelled,
    WorkEnvelope(InvocationWorkExceeded),
    Ledger(LedgerError),
}

#[derive(Debug)]
enum EvidenceUtf8Error {
    Cancelled,
    WorkEnvelope(InvocationWorkExceeded),
    Invalid(String),
}

#[derive(Debug)]
enum EvidenceCompareError {
    Cancelled,
    WorkEnvelope(InvocationWorkExceeded),
}

#[derive(Debug)]
enum ProjectRenderError {
    Cancelled,
    WorkEnvelope(InvocationWorkExceeded),
    Invalid(String),
}

#[derive(Debug)]
pub(crate) enum CandidateOpReadError {
    Cancelled,
    WorkEnvelope(InvocationWorkExceeded),
    Ledger(LedgerError),
}

#[derive(Debug)]
pub(crate) enum VisibleOpScanError {
    Cancelled,
    WorkEnvelope(InvocationWorkExceeded),
    Ledger(LedgerError),
}

#[derive(Default)]
struct CandidateOpFields {
    session: Vec<u8>,
    ir: Vec<u8>,
    seed: Vec<u8>,
    versions: Vec<u8>,
    budget: Vec<u8>,
    capability: Vec<u8>,
    diagnostic: Vec<u8>,
}

impl CandidateOpFields {
    fn field_mut(&mut self, field: OpVariableField) -> &mut Vec<u8> {
        match field {
            OpVariableField::Session => &mut self.session,
            OpVariableField::Ir => &mut self.ir,
            OpVariableField::Seed => &mut self.seed,
            OpVariableField::Versions => &mut self.versions,
            OpVariableField::Budget => &mut self.budget,
            OpVariableField::Capability => &mut self.capability,
            OpVariableField::Diagnostic => &mut self.diagnostic,
        }
    }
}

pub(crate) struct ControlledCandidateOp {
    pub(crate) row: OpRow,
    pub(crate) branch: i64,
    pub(crate) exec_mode: ExecMode,
    prehashed_content: PrehashedOpContent,
}

/// Cores leased by the slice-1 driver. The pipeline is single-threaded and
/// deterministic; the core-second grant is derived as `wall * CORES`.
const SOLVE_CORES: u64 = 1;

/// Canonical stage order. The ordinal is the array index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveStage {
    /// Verify retained import evidence against the run's pinned project.
    ImportVerify,
    /// Bind verified assignment evidence into the run's lineage.
    Assign,
    /// Resolve declared material/interface bindings against the admitted
    /// card packs (built at frankensim-hp7tb).
    MaterialResolve,
    /// Solve the enclosure flow network from the declared Cooling section
    /// (executes; bead frankensim-frn2i.2).
    FlowNetwork,
    /// Conduction solve over an explicitly declared domain; conjugate
    /// exchange remains successor scope under frankensim-s93ej.
    Conduction,
    /// QoI extraction against requirements (refuses by name when undeclared).
    Qoi,
    /// Product report, JSON twin, and evidence package projected from the
    /// retained stage receipts (executes; bead frankensim-rc-root-q61wp.12).
    Report,
}

impl SolveStage {
    /// All stages in execution order.
    pub const ALL: [SolveStage; 7] = [
        SolveStage::ImportVerify,
        SolveStage::Assign,
        SolveStage::MaterialResolve,
        SolveStage::FlowNetwork,
        SolveStage::Conduction,
        SolveStage::Qoi,
        SolveStage::Report,
    ];

    /// Stable kebab-case stage name used in IR, receipts, and diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            SolveStage::ImportVerify => "import-verify",
            SolveStage::Assign => "assign",
            SolveStage::MaterialResolve => "material-resolve",
            SolveStage::FlowNetwork => "flow-network",
            SolveStage::Conduction => "conduction",
            SolveStage::Qoi => "qoi",
            SolveStage::Report => "report",
        }
    }

    /// Capability verb the session token must grant for this stage.
    #[must_use]
    pub const fn verb(self) -> &'static str {
        match self {
            SolveStage::ImportVerify => "solve.import-verify",
            SolveStage::Assign => "solve.assign",
            SolveStage::MaterialResolve => "solve.material-resolve",
            SolveStage::FlowNetwork => "solve.flow-network",
            SolveStage::Conduction => "solve.conduction",
            SolveStage::Qoi => "solve.qoi",
            SolveStage::Report => "solve.report",
        }
    }

    /// The Beads id that owns this stage's authoritative producer when the
    /// stage is still a typed gap, or `None` when the stage executes.
    #[must_use]
    pub const fn gap_dependency(self) -> Option<&'static str> {
        match self {
            SolveStage::ImportVerify | SolveStage::Assign | SolveStage::MaterialResolve => None,
            SolveStage::FlowNetwork => None,
            // Conduction and QoI execute (s93ej / s2l9v landed); a project
            // that does not DECLARE their inputs refuses by name through
            // `declaration_gap`, which is a project defect, not a stage gap.
            SolveStage::Conduction | SolveStage::Qoi => None,
            SolveStage::Report => None,
        }
    }

    fn ordinal(self) -> u32 {
        match self {
            SolveStage::ImportVerify => 0,
            SolveStage::Assign => 1,
            SolveStage::MaterialResolve => 2,
            SolveStage::FlowNetwork => 3,
            SolveStage::Conduction => 4,
            SolveStage::Qoi => 5,
            SolveStage::Report => 6,
        }
    }

    fn from_ordinal(ordinal: u32) -> Option<SolveStage> {
        SolveStage::ALL.get(ordinal as usize).copied()
    }
}

impl StageDescriptor for SolveStage {
    fn all() -> &'static [Self] {
        &SolveStage::ALL
    }
    fn ordinal(self) -> u32 {
        SolveStage::ordinal(self)
    }
    fn name(self) -> &'static str {
        SolveStage::name(self)
    }
    fn verb(self) -> &'static str {
        SolveStage::verb(self)
    }
    fn gap_dependency(self) -> Option<&'static str> {
        SolveStage::gap_dependency(self)
    }
    fn names_ledger_operations(self) -> bool {
        // The import receipt holds `import_op`, and the report retains that receipt's hash.
        matches!(self, SolveStage::ImportVerify | SolveStage::Report)
    }
}

const THERMAL_PIPELINE_SCHEMA: PipelineSchema = PipelineSchema {
    driver_version: SOLVE_DRIVER_VERSION,
    stage_ir_schema: SOLVE_STAGE_SCHEMA,
    run_receipt_schema: SOLVE_RUN_RECEIPT_SCHEMA,
    progress_schema: "frankensim.cli.solve-progress.v1",
    refusal_schema: "frankensim.cli.solve-refusal.v1",
    source_artifact_kind: PROJECT_SOURCE_KIND,
    stage_state_kind: STAGE_STATE_KIND,
    stage_receipt_kind: STAGE_RECEIPT_KIND,
    run_receipt_kind: RUN_RECEIPT_KIND,
    refusal_artifact_kind: "solve-refusal",
    cores: SOLVE_CORES,
    terminal_verb: "solve.terminal",
    ledger_scope_prefix: "solve",
    session_open_prefix: "solve-open",
    meter_prefix: "solve-meter",
    resume_command_prefix: "frankensim solve --resume",
    budget_resume_hint: "raising budgets changes the project identity and starts a fresh                          run `frankensim solve <project> <ledger>`; completed artifacts                          deduplicate by content",
    incompatible_run_hint: "the run was retained by a different driver or stage-receipt schema; re-run the                             solve with this binary (the retained run stays in the ledger) or export it with                             the binary that produced it",
    unknown_run_hint: "pass the run id printed by `frankensim solve` and the same ledger path",
    run_noun: "solve run",
    terminal_fallback_stage: "qoi",
};

/// A stage whose producer exists but whose INPUTS the project does not
/// declare: `(code, what, fix)`. This is a refusal of the project (exit 4),
/// distinct from `cli-solve-stage-gap`, which names a stage with no
/// producer at all. Before this split an undeclared conduction section was
/// reported as "cannot execute until frankensim-s93ej supplies its
/// producer" — false once the producer existed.
fn declaration_gap(
    stage: SolveStage,
    spec: &ProjectSpec,
) -> Option<(&'static str, String, String)> {
    if stage_has_declared_producer(stage, spec) {
        return None;
    }
    match stage {
        SolveStage::Conduction => Some((
            "cli-solve-conduction-undeclared",
            "stage `conduction` needs a declared `cooling.conduction` section (at least one \
             seeded region and one boundary); this project declares none"
                .to_string(),
            "declare `cooling.conduction` with a strictly interior seed per region and a \
             boundary per exposed surface, or stop the study after flow-network"
                .to_string(),
        )),
        SolveStage::Qoi => Some((
            "cli-solve-qoi-undeclared",
            "stage `qoi` needs a `temperature-max` requirement on a declared conduction \
             region; this project declares none"
                .to_string(),
            "add a `t-limit` with `:qoi \"temperature-max\"` (sourced limit and margin) on a \
             region named in `cooling.conduction`, or drop the QoI output"
                .to_string(),
        )),
        SolveStage::ImportVerify
        | SolveStage::Assign
        | SolveStage::MaterialResolve
        | SolveStage::FlowNetwork
        | SolveStage::Report => None,
    }
}

/// Kernel bytes charged per facet Steiner point when the recovery budget is
/// derived from the declared memory budget: a point (24 B), about six
/// incident tets (16 B of indices plus 16 B of adjacency each) and the
/// kernel's bookkeeping, rounded up an order of magnitude so the derived
/// cap stays conservative. 64 MiB therefore admits 32 768 facet Steiner
/// points; the fixture default (4 000) is the floor whatever the budget.
const RECOVERY_BYTES_PER_STEINER: u64 = 2048;

/// Smallest dihedral angle (degrees) the conduction stage will solve on.
/// Below it an element is degenerate for P1 conduction (its stiffness is a
/// near-singular constraint, not a physical conductance); a flat tet (zero
/// volume) is the limiting case and refuses outright. MEASURED 2026-09-02
/// on the reference finned heatsink after fs-mesh's flat-tet repair: the
/// smallest dihedral is 6.1° (one fin: 6.4°), so a 1° floor sits 6x below
/// the fixtures. Slivers between 1° and 5° are DISCLOSED in the receipt's
/// quality census, not refused; refinement (bridge plan B2c) is what raises
/// them.
const CONDUCTION_MIN_DIHEDRAL_DEG: f64 = 1.0;
/// Dihedral floor for meshes the adaptive fidelity solves on: it bisects
/// locally, which can thin an element further.
///
/// The radius-edge ratio is deliberately NOT a refusal: it is the Delaunay
/// refiner's termination measure, not a P1 element-quality measure. Slivers
/// pass it with near-0/180 degree dihedrals, while a wall-constrained wedge
/// with a short edge fails it with benign angles (Shewchuk, "What is a good
/// linear finite element?", 2002). MEASURED 2026-09-24 on the reference
/// heatsink: refinement cannot insert non-encroaching circumcenters next to
/// the thin fins (`split_walls` is off), so the worst ratio stays 45.0 at any
/// memory budget while the smallest dihedral is 7.26 deg; a 2.0 radius-edge
/// refusal (b9da34573) silently disabled the h-ladder on every finned body.
/// The ratio stays disclosed in the receipt's quality census.
const CONDUCTION_REFINED_MIN_DIHEDRAL_DEG: f64 = 5.0;
/// Radius-edge bound locally bisected adaptive candidates may not exceed
/// unless the uniform enrichment they refine already does (see the adaptive
/// loop's no-degradation rule); it never refuses a solve by itself.
const ADAPTIVE_MAX_RADIUS_EDGE: f64 = 2.0;

/// Whether a ladder can start from this mesh: it passes the floor of a single solve, and so does its first subdivision, unless
/// that one is over the memory budget and never made. Later ones repeat the angles of the first (fs-mesh CONTRACT item 16).
fn ladder_can_start(base: &fs_mesh::LabeledTetComplex, max_tets: usize) -> bool {
    mesh_quality_refusal(&base.quality(), false).is_none()
        && (base.tets().len().saturating_mul(8) > max_tets
            || mesh_quality_refusal(&base.refine_uniform().quality(), false).is_none())
}

/// The quality-floor refusal for a retained complex: `(what, fix)` when the
/// mesh must not be solved on, `None` when it may (bridge plan B2b).
fn mesh_quality_refusal(
    census: &fs_mesh::QualityCensus,
    refined: bool,
) -> Option<(String, String)> {
    if census.flat_tets > 0 {
        return Some((
            format!(
                "the recovered mesh keeps {} zero-volume tet(s) after repair (tets {}, smallest \
                 dihedral {:.3} deg); a flat tet pins its four nodes to one temperature",
                census.flat_tets, census.tets, census.min_dihedral_deg
            ),
            "repair the region surface where coplanar quadruples remain (the receipt's \
             recovery.flat_tets row names how many were found and repaired), or raise \
             budgets.memory_bytes so recovery can spend more Steiner points"
                .to_string(),
        ));
    }
    let min_dihedral_floor = if refined {
        CONDUCTION_REFINED_MIN_DIHEDRAL_DEG
    } else {
        CONDUCTION_MIN_DIHEDRAL_DEG
    };
    if census.min_dihedral_deg < min_dihedral_floor {
        return Some((
            format!(
                "the recovered mesh's smallest dihedral angle is {:.4} deg, below the {} deg \
                 floor (tets {}, {} sliver(s) below 5 deg)",
                census.min_dihedral_deg, min_dihedral_floor, census.tets, census.slivers_below_5deg
            ),
            "repair or re-tessellate the region surface near the degenerate element, or raise \
             budgets.memory_bytes; mesh refinement that lifts sliver angles is not yet part of \
             the conduction stage"
                .to_string(),
        ));
    }
    None
}

fn recovery_budget(memory_bytes: u64) -> fs_mesh::RecoveryOptions {
    let floor = fs_mesh::RecoveryOptions::default();
    let derived =
        u32::try_from((memory_bytes / RECOVERY_BYTES_PER_STEINER).min(u64::from(u32::MAX)))
            .unwrap_or(u32::MAX);
    fs_mesh::RecoveryOptions {
        max_depth: floor.max_depth,
        max_steiner: floor.max_steiner.max(derived),
    }
}

fn stage_has_declared_producer(stage: SolveStage, spec: &ProjectSpec) -> bool {
    match stage {
        SolveStage::Conduction => spec
            .cooling
            .as_ref()
            .and_then(|cooling| cooling.conduction.as_ref())
            .is_some(),
        SolveStage::Qoi => has_declared_temperature_maximum(spec),
        SolveStage::ImportVerify
        | SolveStage::Assign
        | SolveStage::MaterialResolve
        | SolveStage::FlowNetwork
        | SolveStage::Report => false,
    }
}

fn has_declared_temperature_maximum(spec: &ProjectSpec) -> bool {
    let Some(setup) = spec
        .cooling
        .as_ref()
        .and_then(|cooling| cooling.conduction.as_ref())
    else {
        return false;
    };
    let outputs = spec.outputs.as_deref().unwrap_or(&[]);
    let requirements = spec.requirements.as_deref().unwrap_or(&[]);
    let matching_outputs = outputs
        .iter()
        .filter(|output| {
            output.kind == "scalar"
                && QoiSemanticId::parse(&output.name) == Some(QoiSemanticId::JunctionMaximum)
        })
        .count();
    let has_unsupported_scalar = outputs.iter().any(|output| {
        output.kind == "scalar"
            && !matches!(
                QoiSemanticId::parse(&output.name),
                Some(
                    QoiSemanticId::JunctionMaximum
                        | QoiSemanticId::PressureDrop
                        | QoiSemanticId::FanPower
                        | QoiSemanticId::SurfaceMeanTemperature
                        | QoiSemanticId::SurfaceTemperatureSpread
                        | QoiSemanticId::SurfaceTemperatureStdDev
                )
            )
    });
    matching_outputs == 1
        && !has_unsupported_scalar
        && requirements.len() == 1
        && requirements.iter().all(|requirement| {
            requirement.direction == RequirementDirection::AtMost
                && QoiSemanticId::parse(&requirement.qoi) == Some(QoiSemanticId::JunctionMaximum)
                && setup
                    .regions
                    .iter()
                    .any(|region| region.region == requirement.region)
        })
}

/// Content-derived run identity: the hash of the exact inputs that determine
/// the run's answer plus the driver semantics version. Budgets travel inside
/// the project hash, so raising a budget starts a new run whose completed
/// artifacts still deduplicate by content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolveRunId(ContentHash);

impl SolveRunId {
    /// Derive the run identity from the decoded project and the admitted
    /// card-pack set.
    ///
    /// The pack set is part of the run's answer, not an incidental
    /// invocation detail: two runs that bind different cards must not share
    /// one identity, because the driver would then see two competing
    /// checkpoints for what it believes is one run.
    #[must_use]
    pub fn derive(project: &DecodedProject, cards: &CardPackSet) -> SolveRunId {
        let project_hash = project.hash();
        Self::derive_with_project_hash(project, project_hash, cards.root())
    }

    #[cfg(test)]
    pub(crate) const fn from_content_hash(hash: ContentHash) -> SolveRunId {
        SolveRunId(hash)
    }

    fn derive_with_project_hash(
        project: &DecodedProject,
        project_hash: ContentHash,
        cards_root: ContentHash,
    ) -> SolveRunId {
        let spec = &project.spec;
        let (constellation, workspace) = spec.versions.as_ref().map_or(("", ""), |v| {
            (v.constellation.as_str(), v.workspace.as_str())
        });
        let seed = spec.seeds.as_ref().map_or(0, |s| s.root);
        SolveRunId(derive_run_id_bytes(
            SOLVE_RUN_IDENTITY_DOMAIN,
            project_hash,
            constellation,
            workspace,
            seed,
            cards_root,
            SOLVE_DRIVER_VERSION,
        ))
    }

    /// Parse the 64-hex user-facing run id.
    #[must_use]
    pub fn parse_hex(value: &str) -> Option<SolveRunId> {
        ContentHash::from_hex(value).map(SolveRunId)
    }

    /// Lowercase hexadecimal rendering (the user-facing run id).
    #[must_use]
    pub fn to_hex(self) -> String {
        self.0.to_hex()
    }

    /// Exact identity bytes; also the `session` value on every run op.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }

    /// Session identity for the governor: first eight identity bytes.
    pub(crate) fn session_u64(self) -> u64 {
        let bytes = self.0.as_bytes();
        u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])
    }
}

/// Derive the session capability token from project budgets. The project
/// declares wall-clock seconds, peak memory bytes, and relative accuracy;
/// core-seconds and the core ceiling are driver-derived because the slice-1
/// pipeline is single-threaded.
pub(crate) fn derive_capability_token(
    spec: &ProjectSpec,
    run: SolveRunId,
) -> Result<CapabilityToken, SolveRefusal> {
    let budgets = spec.budgets.as_ref().ok_or_else(|| {
        SolveRefusal::plain(
            "project-budgets-missing",
            "project budgets are unavailable at solve",
            "run strict project validation before solve",
        )
    })?;
    derive_pipeline_capability_token::<SolveStage>(
        run,
        budgets.solve_time.value,
        budgets.memory_bytes,
        &THERMAL_PIPELINE_SCHEMA,
    )
}

/// One completed stage retained inside the driver state.
///
/// This public shape is a codec and inspection surface only. Constructing a
/// value does not make the named operation or receipt eligible for resume;
/// [`resume_solve`] independently re-attests the complete retained lineage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompletedStage {
    /// Stage ordinal in [`SolveStage::ALL`] order.
    pub ordinal: u32,
    /// Ledger operation id of the stage.
    pub op_id: i64,
    /// Content hash of the stage receipt artifact.
    pub receipt: ContentHash,
}

/// Driver state sealed into the legacy v1 snapshot envelope after each
/// completed stage. Sealed checkpoints zero `consumed_core_s` and
/// `consumed_wall_s` so identical runs produce identical artifact hashes; live
/// consumption is persisted atomically in ledger `metrics` and restored into
/// these fields during resume attestation.
///
/// Codec validity is not resume authority. Callers may construct and seal
/// this public state, but [`resume_solve`] treats every decoded field as
/// untrusted until the ordered operation, receipt, checkpoint, project, and
/// predecessor lineage all match records emitted by this driver.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveDriverState {
    /// Run identity bytes.
    pub run: [u8; 32],
    /// Pinned project canonical hash.
    pub project: [u8; 32],
    /// Core-seconds charged so far.
    pub consumed_core_s: f64,
    /// Wall seconds charged so far.
    pub consumed_wall_s: f64,
    /// Completed stages in order.
    pub completed: Vec<CompletedStage>,
}

impl LegacySolverStateV1 for SolveDriverState {
    const SCHEMA_VERSION_V1: u32 = DRIVER_STATE_SCHEMA_VERSION_V1;
    const TYPE_ID_V1: u64 = DRIVER_STATE_TYPE_ID_V1;

    fn encode_v1(&self, enc: &mut codec::Enc) {
        for chunk in self.run.as_chunks::<8>().0 {
            enc.put_u64(u64::from_le_bytes(*chunk));
        }
        for chunk in self.project.as_chunks::<8>().0 {
            enc.put_u64(u64::from_le_bytes(*chunk));
        }
        enc.put_f64(self.consumed_core_s);
        enc.put_f64(self.consumed_wall_s);
        enc.put_u32(u32::try_from(self.completed.len()).expect("stage count fits u32"));
        for stage in &self.completed {
            enc.put_u32(stage.ordinal);
            enc.put_u64(stage.op_id.cast_unsigned());
            for chunk in stage.receipt.as_bytes().as_chunks::<8>().0 {
                enc.put_u64(u64::from_le_bytes(*chunk));
            }
        }
    }

    fn decode_v1(dec: &mut codec::Dec<'_>) -> Result<Self, codec::CodecError> {
        let mut run = [0u8; 32];
        for chunk in run.as_chunks_mut::<8>().0 {
            *chunk = dec.get_u64()?.to_le_bytes();
        }
        let mut project = [0u8; 32];
        for chunk in project.as_chunks_mut::<8>().0 {
            *chunk = dec.get_u64()?.to_le_bytes();
        }
        let consumed_core_s = dec.get_f64()?;
        let consumed_wall_s = dec.get_f64()?;
        let count = dec.get_u32()?;
        let mut completed = Vec::new();
        for _ in 0..count {
            let ordinal = dec.get_u32()?;
            let op_id = dec.get_u64()?.cast_signed();
            let mut receipt = [0u8; 32];
            for chunk in receipt.as_chunks_mut::<8>().0 {
                *chunk = dec.get_u64()?.to_le_bytes();
            }
            completed.push(CompletedStage {
                ordinal,
                op_id,
                receipt: ContentHash::from_slice(&receipt).expect("32-byte receipt hash"),
            });
        }
        Ok(SolveDriverState {
            run,
            project,
            consumed_core_s,
            consumed_wall_s,
            completed,
        })
    }
}

/// Structured solve refusal mirroring the import refusal shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolveRefusal {
    /// Stable machine code.
    pub code: &'static str,
    /// Stage under execution when refusing, if any.
    pub stage: Option<&'static str>,
    /// What was refused.
    pub what: String,
    /// Actionable fix.
    pub fix: String,
    /// Owning bead when the refusal is an unbuilt-producer gap.
    pub dependency: Option<&'static str>,
    /// Run identity when derivation succeeded before the refusal.
    pub run: Option<String>,
    /// Ledger op retaining the refusal, when recording succeeded.
    pub recorded_op: Option<i64>,
}

impl SolveRefusal {
    pub(crate) fn plain(
        code: &'static str,
        what: impl Into<String>,
        fix: impl Into<String>,
    ) -> SolveRefusal {
        SolveRefusal {
            code,
            stage: None,
            what: what.into(),
            fix: fix.into(),
            dependency: None,
            run: None,
            recorded_op: None,
        }
    }

    fn staged(
        code: &'static str,
        stage: SolveStage,
        what: impl Into<String>,
        fix: impl Into<String>,
    ) -> SolveRefusal {
        SolveRefusal {
            code,
            stage: Some(stage.name()),
            what: what.into(),
            fix: fix.into(),
            dependency: None,
            run: None,
            recorded_op: None,
        }
    }
}

impl core::fmt::Display for SolveRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {}", self.code, self.what)
    }
}

impl std::error::Error for SolveRefusal {}

/// Why a run stopped without refusing.
#[derive(Debug, Clone, PartialEq)]
pub enum SolveRunStatus {
    /// Every stage completed.
    Completed,
    /// Budget enforcement stopped the run after a completed stage; the
    /// completed prefix is durable and the run record names the resume path.
    BudgetExceeded {
        /// Exhausted resource name from the governor.
        resource: &'static str,
        /// Consumed amount in the resource's unit.
        used: f64,
        /// Granted amount in the resource's unit.
        granted: f64,
    },
    /// Cancellation was observed between stages; the completed prefix is
    /// durable and resumable.
    Cancelled,
}

/// One completed stage summary for rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct StageSummary {
    /// Stage name.
    pub stage: &'static str,
    /// Ledger op id.
    pub op_id: i64,
    /// Stage receipt artifact hash (hex).
    pub receipt: String,
    /// Measured wall seconds for the stage (reporting only, not identity).
    pub wall_s: f64,
}

/// Outcome of a solve or resume invocation that did not refuse.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveOutcome {
    /// User-facing run id (64 hex).
    pub run: String,
    /// Terminal status.
    pub status: SolveRunStatus,
    /// Stages completed by THIS invocation, in order.
    pub stages: Vec<StageSummary>,
    /// Stages completed before this invocation (resume prefix length).
    pub prior_stages: u32,
    /// Terminal run-receipt artifact hash (hex), when one was written.
    pub run_receipt: Option<String>,
    /// Per-stage selective recompute/reuse log (empty when resumed without new stages).
    pub recompute: Vec<crate::recompute_fork::StageRecomputeRecord>,
}

/// In-memory context threaded between stages; reconstructible from retained
/// stage receipts on resume.
#[derive(Debug, Default)]
struct StageContext {
    /// Exact import op selected by import verification.
    import_op: Option<i64>,
    /// Exact versioned import summary consumed by import verification.
    import_summary: Option<ContentHash>,
    /// Verified imports: (role, source identity, promoted mesh, report).
    verified_imports: Vec<VerifiedImport>,
    /// Importer-declared units and named groups, in project geometry order.
    import_sources: Vec<ImportIrSource>,
    /// Assignment resource envelope retained by the import operation.
    import_limits: Option<ImportIrLimits>,
    /// Native solved values needed by the request-selective QoI producer.
    /// Resume reconstructs these values by rerunning and byte-attesting the
    /// conduction producer; they are not decoded from a partial transport.
    qoi_inputs: Option<QoiStageInputs>,
    /// The flow-network stage's native operating point, consumed by a
    /// conduction stage that declares an airflow-convection law. Resume
    /// reconstructs it by rerunning and byte-attesting the flow-network
    /// producer; it is never decoded from the receipt's decimal strings.
    flow_network: Option<FlowNetworkHandoff>,
}

/// Native flow-network product handed to later stages.
#[derive(Debug)]
struct FlowNetworkHandoff {
    operating: fs_airflow::OperatingPoint,
    /// The envelope-derived ideal-gas density the network was lowered with.
    air_density_kg_m3: f64,
}

#[derive(Debug)]
struct QoiStageInputs {
    mesh: fs_conduction::ConductionMesh,
    solution: fs_conduction::ConductionSolution,
    element_regions: Vec<u32>,
    region_ids: BTreeMap<String, u32>,
    solution_artifact: ContentHash,
    /// An observed-order Richardson estimate from the h-ladder, when one ran.
    discretization: Option<LadderDiscretization>,
    /// Declared-input propagation, when the project declares an envelope.
    propagation: Option<InputPropagation>,
    /// Roundoff bound on the published maximum, when one is requested.
    roundoff: Option<PropagatedTerm>,
    /// Algebraic error of the actual published linear discrete maximum.
    /// Unsupported nonlinear/coupled models retain the propagation estimate.
    solver_algebraic: Option<PropagatedTerm>,
    /// Paired model comparison; this is never used as an error bound.
    radiation_sensitivity: Option<radiation::RadiationSensitivity>,
    /// Boundary-face slots of every declared surface on the published mesh.
    surface_slots: BTreeMap<String, Vec<usize>>,
}

#[derive(Debug)]
struct ConductionStageProduct {
    receipt: String,
    artifacts: Vec<RetainedSideArtifact>,
    qoi_inputs: QoiStageInputs,
}

/// `solver.fidelity` value that requests the uniform h-ladder. Any other
/// fidelity (the example's `auto` included) solves the audited base once:
/// three rungs of 1->8 refinement cost about seventy base solves, which is a
/// convergence STUDY the project asks for, not the default path. MEASURED
/// 2026-09-02 on the heatsink example (debug build): the three-rung ladder
/// took 142 s against the declared 60 s solve-time budget.
const SOLVER_FIDELITY_LADDER: &str = "ladder";
/// `solver.fidelity` value that requests goal-oriented adaptive refinement.
const SOLVER_FIDELITY_ADAPTIVE: &str = "adaptive";
/// Rungs the uniform h-ladder takes when the memory budget allows: three is
/// the minimum for an OBSERVED convergence order (Richardson over the last
/// three), so three is the target; the budget can stop it earlier.
const LADDER_RUNGS: usize = 3;
/// Uniform 1->8 refinement halves the mesh size exactly.
const LADDER_REFINEMENT_RATIO: f64 = 2.0;
/// Roache's grid-convergence-index safety factor for an observed order over
/// three grids (ASME V&V 20-2009, section 2-4).
const LADDER_SAFETY_FACTOR: f64 = 1.25;
/// Eça & Hoekstra's factor on the data range when no order is observable.
const LADDER_DATA_RANGE_FACTOR: f64 = 3.0;
/// Hard work cap in addition to the declared mesh and execution budgets.
const ADAPTIVE_MAX_SOLVES: usize = 17;

/// One solved rung: the region-owned mesh, its solution and what the receipt
/// and the QoI stage need from it.
struct RungSolved {
    census: fs_mesh::QualityCensus,
    mesh: fs_conduction::ConductionMesh,
    solution: fs_conduction::ConductionSolution,
    labels: Vec<u32>,
    interface_pair_count: usize,
    interface_evidence: Option<Vec<u8>>,
    conjugate_fragment: Option<String>,
    radiation_fragment: Option<String>,
    /// Powered-surface evidence (fsim v8), `None` when no surface carries power.
    surface_fragment: Option<String>,
    /// Natural-convection fixed point (fsim v10), `None` without such laws.
    natural_fragment: Option<String>,
    /// Nested finite-time histories and final-QoI comparison (fsim v11).
    transient_fragment: Option<String>,
    /// Final accepted step's physical storage rate and numerical balance.
    transient_energy_w: Option<(f64, f64)>,
    /// Fresh source-backed contact states and complete physical endpoint gates.
    temperature_contact_fragment: Option<String>,
    /// Boundary-face slots of every declared surface on this rung's mesh.
    surface_slots: BTreeMap<String, Vec<usize>>,
    adjoint_data: Option<RungAdjointData>,
    algebraic: algebraic::MaximumEvidence,
}

struct RungAdjointData {
    boundary: fs_conduction::ThermalBoundary,
    interfaces: Option<fs_conduction::ThermalInterfaces>,
    /// Pinned temperature-dependent sources and accepted final-rung watt gate.
    temperature_contact: Option<contact::Retained>,
    /// Original matching faces and source-backed resistances used to bind
    /// `interfaces`; continuum verification must preserve both traces.
    #[cfg(feature = "thermal-verification")]
    interface_surfaces: Vec<fs_conduction::InterfaceSurface>,
    source: fs_conduction::ScalarField,
    materials: fs_conduction::ElementMaterials,
    fallback: fs_conduction::ConductivityModel,
    linear: fs_conduction::LinearConfig,
    air_paths: Vec<fs_airflow::conjugate::AirPath>,
    /// The combined convective + radiative partition of a radiating solve.
    radiating_boundary: Option<fs_conduction::ThermalBoundary>,
    /// Exact card-backed constitutive laws from the accepted radiation producer.
    radiation_patches: Vec<fs_conduction::AmbientRadiationPatch>,
    /// Exact reflected-exchange model bound to this final mesh and card sources.
    enclosure: Option<fs_conduction::radiation::GrayDiffuseEnclosure>,
    /// The physical open model and the exact independently prescribed bath.
    open_enclosure: Option<(fs_conduction::radiation::OpenDiffuseEnclosure, f64)>,
    /// Original declared radiosity/heat allowance, retained across mesh rungs.
    enclosure_heat_tolerance_w: Option<f64>,
    /// Original natural laws, pressure and feedback budget on this mesh.
    natural_goal: Option<natural::adaptive::NaturalGoal>,
    /// The laws of still air whose settled films stand in `boundary`, and the
    /// pressure they were evaluated at.
    #[cfg(feature = "thermal-verification")]
    still_air: (Vec<natural::NaturalLaw>, f64),
}

/// A two-space observation of the actual nodal maximum. Absolute nodal dual
/// contributions only prioritize cells; they are not continuum error bounds.
struct AdaptiveProbe {
    signed_linear_change_k: f64,
    linearization_remainder_k: f64,
    maximum_remainder_k: f64,
    estimated_change_k: f64,
    measured_change_k: f64,
    dual_residual: f64,
    dual_iterations: usize,
    primal_residual: f64,
    uses_nonlinear_jacobian: bool,
    coupled_adjoint: Option<CoupledAdjointProbe>,
    scores: Vec<f64>,
}

struct CoupledAdjointProbe {
    branch_count: usize,
    iterations: usize,
    residual: f64,
    tolerance: f64,
}

/// Prolong each parent tetrahedron's P1 field using topological lineage.
/// Solver vertices are region-owned and may be renumbered; using geometric
/// vertex IDs to index a solved temperature vector would change the field.
fn adaptive_prolongation(
    cx: &fs_exec::Cx<'_>,
    complex: &fs_mesh::LabeledTetComplex,
    coarse: &RungSolved,
    split: &fs_mesh::TetRefinement,
    fine: &RungSolved,
) -> Result<Vec<f64>, SolveRefusal> {
    let invalid = || {
        conduction_error(
            "cli-solve-conduction-adaptive-transfer",
            "the enriched mesh cannot inherit the solved region-owned P1 field",
            "report the inconsistent tetrahedron/vertex lineage",
        )
    };
    let mut values = vec![None; fine.mesh.vertex_count()];
    for (index, tet) in split.tetrahedra().iter().enumerate() {
        if index % 256 == 0 {
            cx.checkpoint().map_err(|_| {
                conduction_error(
                    "cli-solve-cancelled",
                    "adaptive field transfer cancelled",
                    "resume the run",
                )
            })?;
        }
        let parent = index / 8;
        let source_tet = complex.tets()[parent];
        let solved_tet = coarse.mesh.complex().tets[parent];
        let at = |vertex| {
            source_tet
                .iter()
                .position(|&v| v == vertex)
                .map(|slot| coarse.solution.temperature[solved_tet[slot] as usize])
                .ok_or_else(invalid)
        };
        for (local, &vertex) in tet.iter().enumerate() {
            let value = if (vertex as usize) < complex.positions().len() {
                at(vertex)?
            } else {
                let [a, b] = split.midpoint_parents()[vertex as usize - complex.positions().len()];
                f64::midpoint(at(a)?, at(b)?)
            };
            let dof = fine.mesh.complex().tets[index][local] as usize;
            if values[dof].is_some_and(|previous| previous != value) {
                return Err(invalid());
            }
            values[dof] = Some(value);
        }
    }
    values
        .into_iter()
        .map(|value| value.ok_or_else(invalid))
        .collect()
}

fn adaptive_probe(
    cx: &fs_exec::Cx<'_>,
    coarse: &RungSolved,
    fine: &RungSolved,
    approximate: &[f64],
    region: u32,
) -> Result<AdaptiveProbe, SolveRefusal> {
    let data = fine
        .adjoint_data
        .as_ref()
        .expect("admitted adaptive thermal problem");
    let refusal = |error| {
        conduction_error(
            if matches!(error, fs_conduction::ConductionError::Cancelled { .. }) {
                "cli-solve-cancelled"
            } else {
                "cli-solve-conduction-adaptive-adjoint"
            },
            format!("enriched discrete-goal adjoint refused: {error}"),
            "inspect the material validity span and linear solver tolerance",
        )
    };
    let mut peak = None;
    for (tet, &label) in fine.mesh.complex().tets.iter().zip(&fine.labels) {
        if label != region {
            continue;
        }
        for &vertex in tet {
            let v = vertex as usize;
            if peak.is_none_or(|previous: usize| {
                fine.solution.temperature[v] > fine.solution.temperature[previous]
                    || (fine.solution.temperature[v] == fine.solution.temperature[previous]
                        && v < previous)
            }) {
                peak = Some(v);
            }
        }
    }
    let peak = peak.expect("declared goal region has tetrahedra");
    let mut weights = vec![0.0; fine.mesh.vertex_count()];
    weights[peak] = 1.0;
    let problem = fs_conduction::ConductionProblem {
        mesh: &fine.mesh,
        boundary: &data.boundary,
        material: &data.fallback,
        element_materials: Some(&data.materials),
        source: &data.source,
    };
    let (dual, coupled_adjoint) = if let Some(contact) = &data.temperature_contact {
        if data.interfaces.is_some()
            || data.natural_goal.is_some()
            || !data.air_paths.is_empty()
            || data.radiating_boundary.is_some()
            || !data.radiation_patches.is_empty()
            || data.enclosure.is_some()
            || data.open_enclosure.is_some()
        {
            return Err(conduction_error(
                "cli-solve-conduction-contact-composition",
                "adaptive source-backed contact requires its original law and prescribed thermal boundaries; frozen contact or boundary feedback cannot substitute",
                "use prescribed temperature, flux or Robin boundaries, or base/uniform-ladder fidelity for coupled boundary laws",
            ));
        }
        (
            contact.compare_goal(
                cx,
                problem,
                &fine.solution.temperature,
                approximate,
                data.linear,
                &weights,
            )?,
            None,
        )
    } else if let Some(natural) = &data.natural_goal {
        if !data.air_paths.is_empty() || data.radiating_boundary.is_some() {
            return Err(conduction_error(
                "cli-solve-conduction-natural-adaptive",
                "natural adaptive goals cannot freeze simultaneous airflow or radiation feedback",
                "use base or ladder fidelity for combined laws",
            ));
        }
        (
            natural.compare(
                cx,
                problem,
                data.interfaces.as_ref(),
                data.linear,
                &fine.solution.temperature,
                approximate,
                &weights,
            )?,
            None,
        )
    } else if data.air_paths.is_empty() {
        (
            fs_conduction::adjoint::compare_discrete_goal(
                cx,
                problem,
                data.interfaces.as_ref(),
                data.linear,
                &fine.solution.temperature,
                approximate,
                &weights,
            )
            .map_err(refusal)?,
            None,
        )
    } else {
        use fs_airflow::conjugate::goal::CoupledGoalError;
        let result = fs_airflow::conjugate::goal::compare_discrete_goal(
            cx,
            problem,
            data.interfaces.as_ref(),
            &data.air_paths,
            conjugate::goal_config(data.linear),
            &fine.solution.temperature,
            approximate,
            &weights,
        )
        .map_err(|error| {
            conduction_error(
                if matches!(
                    error,
                    CoupledGoalError::Interrupted
                        | CoupledGoalError::Solid(fs_conduction::ConductionError::Cancelled { .. })
                        | CoupledGoalError::Air(fs_airflow::AirflowError::Cancelled { .. })
                ) {
                    "cli-solve-cancelled"
                } else {
                    "cli-solve-conduction-adaptive-coupled-adjoint"
                },
                format!("enriched coupled-goal adjoint refused: {error}"),
                "inspect the material tangent, branch balance, and coupled residual tolerance",
            )
        })?;
        (
            result.goal,
            Some(CoupledAdjointProbe {
                branch_count: data.air_paths.len(),
                iterations: result.interface_iterations,
                residual: result.interface_residual,
                tolerance: result.interface_tolerance,
            }),
        )
    };
    let coarse_max = ladder_functional(
        &coarse.labels,
        &coarse.mesh.complex().tets,
        &coarse.solution.temperature,
        Some(region),
    );
    // max(T_f)-max(T_c) = [T_f(v*)-I T_c(v*)] + [I T_c(v*)-max(T_c)].
    // The second term records the nonsmooth maximum's actual change of owner.
    let remainder = approximate[peak] - coarse_max;
    let measured_change = fine.solution.temperature[peak] - coarse_max;
    let contribution: Vec<_> = dual
        .nodal_contributions
        .iter()
        .map(|value| value.abs())
        .collect();
    let mut incidence = vec![0usize; fine.mesh.vertex_count()];
    for tet in &fine.mesh.complex().tets {
        for &v in tet {
            incidence[v as usize] += 1;
        }
    }
    let mut scores = vec![0.0; coarse.mesh.element_count()];
    for (index, tet) in fine.mesh.complex().tets.iter().enumerate() {
        if index % 256 == 0 {
            cx.checkpoint().map_err(|_| {
                conduction_error(
                    "cli-solve-cancelled",
                    "adaptive marking cancelled",
                    "resume the run",
                )
            })?;
        }
        for &v in tet {
            scores[index / 8] += contribution[v as usize] / incidence[v as usize] as f64;
        }
    }
    let estimated_change =
        dual.signed_residual_change.abs() + dual.linearization_remainder.abs() + remainder.abs();
    if scores
        .iter()
        .chain([&estimated_change, &measured_change])
        .any(|value| !value.is_finite())
    {
        return Err(conduction_error(
            "cli-solve-conduction-adaptive-nonfinite",
            "adaptive goal arithmetic is nonfinite",
            "inspect input scales and material data",
        ));
    }
    Ok(AdaptiveProbe {
        signed_linear_change_k: dual.signed_residual_change,
        linearization_remainder_k: dual.linearization_remainder,
        maximum_remainder_k: remainder,
        estimated_change_k: estimated_change,
        measured_change_k: measured_change,
        dual_residual: dual.dual_relative_residual,
        dual_iterations: dual.dual_iterations,
        primal_residual: dual.primal_relative_residual,
        uses_nonlinear_jacobian: dual.uses_nonlinear_jacobian,
        coupled_adjoint,
        scores,
    })
}

fn adaptive_marks(scores: &[f64]) -> Vec<usize> {
    let total: f64 = scores.iter().sum();
    if total == 0.0 {
        return Vec::new();
    }
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let mut captured = 0.0;
    let mut marked = Vec::new();
    for index in order {
        captured += scores[index];
        marked.push(index);
        if captured >= total * 0.5 {
            break;
        }
    }
    marked.sort_unstable();
    marked
}

fn adaptive_deadline(deadline: Option<(std::time::Instant, f64)>) -> Result<(), SolveRefusal> {
    if deadline.is_some_and(|(started, available_s)| started.elapsed().as_secs_f64() >= available_s)
    {
        return Err(conduction_error(
            "cli-solve-conduction-adaptive-wall-budget",
            "adaptive conduction exhausted the remaining solve-time budget between numerical operations",
            "increase budgets.solve-time and rerun; completed preceding stages remain retained, but the unfinished conduction stage restarts",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn adaptive_study(
    cx: &fs_exec::Cx<'_>,
    mut complex: fs_mesh::LabeledTetComplex,
    mut solved: RungSolved,
    region: Option<u32>,
    accuracy_rel: f64,
    reference_k: Option<f64>,
    max_tets: usize,
    memory_bytes: u64,
    work: EvidenceWork<'_>,
    deadline: Option<(std::time::Instant, f64)>,
    solve_rung: impl Fn(&fs_mesh::LabeledTetComplex) -> Result<RungSolved, SolveRefusal>,
) -> Result<
    (
        fs_mesh::LabeledTetComplex,
        RungSolved,
        String,
        Option<LadderDiscretization>,
    ),
    SolveRefusal,
> {
    let mut solves = 1usize;
    // Largest |estimated| or |measured| enrichment change of the PUBLISHED
    // mesh, recorded only when the loop stops on its own tolerance test.
    let mut resolved_change_k: Option<f64> = None;
    let mut peak_tets = complex.tets().len();
    let mut uniform_quality_fallbacks = 0usize;
    let mut history = Vec::new();
    let mut achieved = None;
    let mut tolerance = None;
    let mut status = "unresolved";
    let mut stop = "memory-budget";
    let number = |value| {
        canonical_f64(value).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-adaptive-nonfinite",
                "nonfinite adaptive receipt value",
                "inspect the declared accuracy and physical scales",
            )
        })
    };
    let limits = fs_mesh::TetRefinementLimits {
        // Each vertex belongs to a tet, so this also bounds the output vertex
        // count. Like the existing ladder, this is not an allocator peak proof.
        max_vertices: max_tets.saturating_mul(4),
        max_tetrahedra: max_tets,
    };
    loop {
        adaptive_deadline(deadline)?;
        let Some(region) = region else {
            stop = "unsupported-temperature-goal";
            break;
        };
        let coarse_max = ladder_functional(
            &solved.labels,
            &solved.mesh.complex().tets,
            &solved.solution.temperature,
            Some(region),
        );
        // Accuracy is relative to the temperature RISE above the coolest
        // declared reference (inlet, fluid, Dirichlet or radiative bath): a
        // 1% tolerance on absolute kelvin is ~3 K near room temperature,
        // coarser than the whole rise of a lightly loaded part.
        let tolerance_k = accuracy_rel
            * reference_k.map_or(coarse_max.abs(), |reference| (coarse_max - reference).abs());
        tolerance = Some(number(tolerance_k)?);
        if solves >= ADAPTIVE_MAX_SOLVES {
            stop = "solve-count-limit";
            break;
        }
        let split =
            match fs_mesh::TetRefinement::build(cx, complex.positions(), complex.tets(), limits) {
                Ok(split) => split,
                Err(fs_mesh::TetRefinementError::OutputLimit) => break,
                Err(error) => {
                    return Err(conduction_error(
                        if error == fs_mesh::TetRefinementError::Cancelled {
                            "cli-solve-cancelled"
                        } else {
                            "cli-solve-conduction-adaptive-refine"
                        },
                        format!("uniform enrichment refused: {error}"),
                        "inspect mesh quality and cancellation",
                    ));
                }
            };
        let enriched = complex.refine_uniform();
        let mut fine = solve_rung(&enriched)?;
        solves += 1;
        peak_tets = peak_tets.max(enriched.tets().len());
        let balanced = adaptive_balance::probe_pair(
            cx,
            &complex,
            &split,
            &mut solved,
            &mut fine,
            region,
            memory_bytes,
            work,
            deadline,
        )?;
        drop(split);
        let probe = balanced.probe;
        // Corrections may move the hottest node and change the physical rise.
        // Publish and stop using the same current field as the new comparison.
        let coarse_max = ladder_functional(
            &solved.labels,
            &solved.mesh.complex().tets,
            &solved.solution.temperature,
            Some(region),
        );
        let tolerance_k = accuracy_rel
            * reference_k.map_or(coarse_max.abs(), |reference| (coarse_max - reference).abs());
        tolerance = Some(number(tolerance_k)?);
        let marks = adaptive_marks(&probe.scores);
        achieved = Some(number(probe.estimated_change_k)?);
        let coupled = match &probe.coupled_adjoint {
            Some(dual) => format!(
                "{{\"branch_count\":{},\"method\":\"analytic-air-solid-transpose-iqn-ils\",\
                 \"interface_iterations\":{},\"interface_iteration_limit\":32,\
                 \"interface_residual\":{},\"interface_tolerance\":{},\
                 \"reference_tolerance_k\":{}}}",
                dual.branch_count,
                dual.iterations,
                number(dual.residual)?,
                number(dual.tolerance)?,
                number(
                    conjugate::goal_config(fs_conduction::LinearConfig::default())
                        .primal
                        .temperature_tolerance_k
                )?,
            ),
            None => "null".to_string(),
        };
        history.push(format!(
            "{{\"mesh\":{},\"tets\":{},\"vertices\":{},\"t_max_k\":{},\
             \"min_dihedral_deg\":{},\"probe_tets\":{},\"probe_t_max_k\":{},\
             \"interface_pairs\":{},\"probe_interface_pairs\":{},\
             \"signed_linear_change_k\":{},\"linearization_remainder_k\":{},\"maximum_remainder_k\":{},\
             \"estimated_change_k\":{},\"measured_change_k\":{},\"tolerance_k\":{},\
             \"primal_residual\":{},\"dual_residual\":{},\"dual_iterations\":{},\
             \"uses_nonlinear_jacobian\":{},\"natural_coefficient_feedback\":{},\"coupled_adjoint\":{},\"algebraic_balance\":{},\"marked_cells\":{},\
             \"absolute_contribution_sum_k\":{}}}",
            history.len(),
            complex.tets().len(),
            complex.positions().len(),
            number(coarse_max)?,
            number(solved.census.min_dihedral_deg)?,
            enriched.tets().len(),
            number(ladder_functional(
                &fine.labels,
                &fine.mesh.complex().tets,
                &fine.solution.temperature,
                Some(region)
            ))?,
            solved.interface_pair_count,
            fine.interface_pair_count,
            number(probe.signed_linear_change_k)?,
            number(probe.linearization_remainder_k)?,
            number(probe.maximum_remainder_k)?,
            number(probe.estimated_change_k)?,
            number(probe.measured_change_k)?,
            number(tolerance_k)?,
            number(probe.primal_residual)?,
            number(probe.dual_residual)?,
            probe.dual_iterations,
            probe.uses_nonlinear_jacobian,
            fine.adjoint_data.as_ref().is_some_and(|data| data.natural_goal.is_some()),
            coupled,
            balanced.receipt,
            marks.len(),
            number(probe.scores.iter().sum())?,
        ));
        if !balanced.may_use_comparison {
            stop = "solver-algebraic-budget";
            break;
        }
        if probe.estimated_change_k <= tolerance_k && probe.measured_change_k.abs() <= tolerance_k {
            resolved_change_k = Some(
                probe
                    .estimated_change_k
                    .abs()
                    .max(probe.measured_change_k.abs()),
            );
            status = "observed-tolerance-met";
            stop = "enriched-maximum-comparison";
            break;
        }
        if solves >= ADAPTIVE_MAX_SOLVES {
            stop = "solve-count-limit";
            break;
        }
        if marks.is_empty() {
            // A zero marking signal is not success: use the already solved
            // global enrichment, then independently probe that mesh again.
            if enriched.tets().len().saturating_mul(8) > max_tets {
                break;
            }
            complex = enriched;
            solved = fine;
        } else {
            // Both the next local primal and its global probe must fit. Keep
            // the last evaluated field when only one solve remains, so its
            // retained discrepancy still belongs to the published mesh.
            if solves.saturating_add(2) > ADAPTIVE_MAX_SOLVES {
                stop = "solve-count-limit";
                break;
            }
            let next = match complex.refine_marked(cx, &marks, limits) {
                Ok(next) => next,
                Err(fs_mesh::TetRefinementError::OutputLimit) => break,
                Err(error) => {
                    return Err(conduction_error(
                        if error == fs_mesh::TetRefinementError::Cancelled {
                            "cli-solve-cancelled"
                        } else {
                            "cli-solve-conduction-adaptive-refine"
                        },
                        format!("marked refinement refused: {error}"),
                        "inspect mesh quality and cancellation",
                    ));
                }
            };
            // Preserve the last evaluated mesh if the next one could never
            // admit its required global probe inside the same mesh budget.
            if next.tets().len().saturating_mul(8) > max_tets {
                break;
            }
            // Edge-star bisection is conforming but has no shape-regularity
            // guarantee. Never solve an inadmissible candidate: the global
            // enrichment already passed the same floor and can be reused if
            // its own next probe fits. Other producer failures still refuse.
            // Solve admission is dihedral-only, but local bisection must also
            // not DEGRADE shape: a candidate whose worst radius-edge ratio
            // exceeds both the classical 2.0 bound and the uniform
            // enrichment's own ratio (uniform subdivision keeps shape
            // classes) falls back exactly like a sub-floor dihedral.
            let candidate_quality = next.quality();
            let degraded = candidate_quality.max_radius_edge
                > ADAPTIVE_MAX_RADIUS_EDGE.max(enriched.quality().max_radius_edge);
            if degraded || mesh_quality_refusal(&candidate_quality, true).is_some() {
                if enriched.tets().len().saturating_mul(8) > max_tets {
                    stop = "mesh-quality-refinement-budget";
                    break;
                }
                uniform_quality_fallbacks += 1;
                complex = enriched;
                solved = fine;
                continue;
            }
            drop(fine);
            drop(enriched);
            solved = solve_rung(&next)?;
            solves += 1;
            complex = next;
        }
    }
    let receipt = format!(
        "{{\"status\":{},\"stop\":{},\"method\":\"enriched-discrete-dual-marked-edge-stars\",\
         \"solved_meshes\":{},\"solve_limit\":{},\"peak_solved_tets\":{},\"tet_limit\":{},\
         \"uniform_quality_fallbacks\":{},\
         \"accuracy_rel\":{},\"tolerance_basis\":{},\"reference_k\":{},\"tolerance_k\":{},\"last_estimated_change_k\":{},\
         \"history\":[{}],\"continuum_error_bound\":false,\
         \"deadline_policy\":\"between-numerical-operations\",\"no_claim\":{}}}",
        json_string(status),
        json_string(stop),
        solves,
        ADAPTIVE_MAX_SOLVES,
        peak_tets,
        max_tets,
        uniform_quality_fallbacks,
        number(accuracy_rel)?,
        json_string(if reference_k.is_some() {
            "temperature-rise-above-coolest-declared-reference"
        } else {
            "absolute-maximum"
        }),
        match reference_k {
            Some(value) => number(value)?,
            None => "null".to_string(),
        },
        tolerance.as_deref().unwrap_or("null"),
        achieved.as_deref().unwrap_or("null"),
        history.join(","),
        json_string(
            "same-model nodal-maximum comparison against a globally enriched mesh; the actual residual/Jacobian retains fixed or admitted source-backed temperature contact, nonlinear conductivity, complete admitted natural-convection coefficient feedback, independent-branch air feedback at fixed mass flows and coefficients, and admitted area-mean ambient or closed/open reflected-enclosure radiation, with explicit linearization and maximum remainders; enclosure comparisons retain original convection and fresh physical radiative nodal loads, including prescribed-flux patches; transient adaptive compositions remain unsupported; incidence-distributed absolute contributions only mark cells; no continuum error, asymptotic order, equal-accuracy efficiency, physical validation, or complete uncertainty claim; output mesh counts do not certify allocator peak memory"
        ),
    );
    // The published mesh was just compared with its uniform ratio-2
    // enrichment. If the pointwise order is at least 1, its error is at most
    // change / (1 - 2^-1) = 2 x change (Richardson); that ASSUMED order is
    // the whole justification, so the term is Estimated, never a bound.
    let discretization = resolved_change_k.map(|change| LadderDiscretization {
        half_width_k: ADAPTIVE_ORDER_ONE_FACTOR * change,
        status: "adaptive-enrichment",
        order: None,
        rungs: solves,
    });
    Ok((complex, solved, receipt, discretization))
}

/// The coolest declared boundary temperature (fluid reference, airflow inlet,
/// Dirichlet value or declared radiative reservoir): the base the tolerance's
/// rise is measured from. `None` when no boundary temperature is declared.
fn coolest_declared_temperature(setup: &ConductionSetup) -> Option<f64> {
    setup
        .boundaries
        .iter()
        .filter_map(|boundary| match &boundary.condition {
            ThermalBoundaryCondition::Convection {
                reference_temperature,
                ..
            } => Some(reference_temperature.value),
            ThermalBoundaryCondition::AirflowConvection {
                inlet_temperature, ..
            } => Some(inlet_temperature.value),
            ThermalBoundaryCondition::FixedTemperature { temperature } => Some(temperature.value),
            ThermalBoundaryCondition::NaturalConvection {
                ambient_temperature,
                ..
            } => Some(ambient_temperature.value),
            _ => None,
        })
        .chain(
            setup
                .radiation
                .iter()
                .flat_map(|radiation| radiation.surfaces.iter())
                .map(|surface| surface.reservoir_temperature.value),
        )
        .chain(
            setup
                .enclosure_radiation
                .iter()
                .filter_map(|enclosure| enclosure.ambient_temperature)
                .map(|bath| bath.value),
        )
        .filter(|value| value.is_finite())
        .reduce(f64::min)
}

/// Richardson factor 1/(1 - 2^-p) at an assumed order p = 1 for one ratio-2
/// enrichment comparison.
const ADAPTIVE_ORDER_ONE_FACTOR: f64 = 2.0;

/// One row of the conduction receipt's `ladder.rungs`.
#[derive(Debug, Clone, Copy)]
struct LadderRung {
    rung: usize,
    tets: usize,
    vertices: usize,
    interface_pairs: usize,
    /// `(volume / tets)^(1/3)`, m — halves per rung by construction.
    h_m: f64,
    min_dihedral_deg: f64,
    /// The QoI stage's functional on this rung: the nodal temperature
    /// maximum over the ThermalLimit region (global maximum when the project
    /// declares no temperature-maximum limit).
    t_max_k: f64,
    nonlinear_iterations: usize,
    /// Krylov iterations summed over the nonlinear iterations.
    krylov_iterations: usize,
    /// The solver's final residual on this rung.
    final_residual: f64,
}

/// Richardson extrapolation over the ladder (`ladder.richardson`). Only an
/// `observed-order` estimate becomes the QoI budget's Discretization term;
/// every other status leaves that term NO-DATA with the reason disclosed.
#[derive(Debug, Clone)]
struct LadderEstimate {
    status: &'static str,
    stop: &'static str,
    rungs: usize,
    order: Option<f64>,
    extrapolated_k: Option<f64>,
    half_width_k: Option<f64>,
    detail: String,
}

/// The ThermalLimit region the QoI stage will extract on, if the project
/// declares exactly the temperature-maximum limit that producer admits.
fn ladder_target_region(spec: &ProjectSpec, region_ids: &BTreeMap<String, u32>) -> Option<u32> {
    spec.requirements
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .find(|requirement| {
            QoiSemanticId::parse(&requirement.qoi) == Some(QoiSemanticId::JunctionMaximum)
        })
        .and_then(|requirement| region_ids.get(&requirement.region).copied())
}

/// The QoI stage's junction maximum on one rung: the largest nodal
/// temperature over vertices of tets labelled `region` (all vertices when
/// there is no target region).
fn ladder_functional(
    labels: &[u32],
    tets: &[[u32; 4]],
    temperature: &[f64],
    region: Option<u32>,
) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for (tet, label) in tets.iter().zip(labels) {
        if region.is_some_and(|region| *label != region) {
            continue;
        }
        for &v in tet {
            best = best.max(temperature[v as usize]);
        }
    }
    best
}

/// `(total volume / tets)^(1/3)` through the routed power.
fn effective_h(positions: &[[f64; 3]], tets: &[[u32; 4]]) -> f64 {
    let mut volume = 0.0f64;
    for tet in tets {
        let [a, b, c, d] = tet.map(|v| positions[v as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]);
        volume += det.abs() / 6.0;
    }
    if tets.is_empty() {
        return 0.0;
    }
    fs_math::det::pow(volume / tets.len() as f64, 1.0 / 3.0)
}

fn ladder_row(
    rung: usize,
    complex: &fs_mesh::LabeledTetComplex,
    solved: &RungSolved,
    region: Option<u32>,
) -> LadderRung {
    LadderRung {
        rung,
        tets: complex.tets().len(),
        vertices: complex.positions().len(),
        interface_pairs: solved.interface_pair_count,
        h_m: effective_h(complex.positions(), complex.tets()),
        min_dihedral_deg: solved.census.min_dihedral_deg,
        t_max_k: ladder_functional(
            &solved.labels,
            &solved.mesh.complex().tets,
            &solved.solution.temperature,
            region,
        ),
        nonlinear_iterations: solved.solution.report.iterations,
        final_residual: solved.solution.report.final_residual,
        krylov_iterations: solved
            .solution
            .report
            .linear
            .iter()
            .map(|linear| linear.iterations)
            .sum::<usize>()
            .saturating_add(solved.algebraic.primal_iterations),
    }
}

/// The discretization half-width from the ladder, by the grid-refinement
/// procedure of Eça & Hoekstra (J. Comput. Phys. 262, 2014) with Roache's
/// grid convergence index at its core:
///
/// * `observed-order` — over the last three rungs (ratio 2) the differences
///   are monotone and the observed order `p = ln(|f2 - f1| / |f3 - f2|) / ln 2`
///   lies in `[0.5, 2]` (P1 nodal values converge at order 2): half-width
///   `1.25 |f3 - f2| / (2^p - 1)`, extrapolated `f3 + (f3 - f2)/(2^p - 1)`.
/// * `data-range` — anything else three rungs can show (oscillatory, stalled,
///   or an order outside `[0.5, 2]`): the conservative fallback
///   `3 x (max - min)` of the QoI over every rung, which bounds how far the
///   value moved across a factor four in mesh size. Disclosed as such: a
///   bound on the observed variation, not an asymptotic estimate.
/// * `converged-exactly` — three rungs agree bit-for-bit: half-width 0.
/// * `single-rung` / `two-rungs` — no estimate (NO-DATA with the reason).
fn richardson(rungs: &[LadderRung], stop: &'static str) -> LadderEstimate {
    let n = rungs.len();
    let none = |status: &'static str, detail: String| LadderEstimate {
        status,
        stop,
        rungs: n,
        order: None,
        extrapolated_k: None,
        half_width_k: None,
        detail,
    };
    if n < 2 {
        return none(
            "single-rung",
            format!(
                "the ladder stopped at one rung ({stop}); a grid-refinement estimate needs three"
            ),
        );
    }
    if n == 2 {
        let e21 = rungs[1].t_max_k - rungs[0].t_max_k;
        return none(
            "two-rungs",
            format!(
                "the ladder stopped at two rungs ({stop}); the coarse-to-fine change was {e21:e} K, not an observed order"
            ),
        );
    }
    let (f1, f2, f3) = (
        rungs[n - 3].t_max_k,
        rungs[n - 2].t_max_k,
        rungs[n - 1].t_max_k,
    );
    let e21 = f2 - f1;
    let e32 = f3 - f2;
    if e21 == 0.0 && e32 == 0.0 {
        return LadderEstimate {
            status: "converged-exactly",
            stop,
            rungs: n,
            order: None,
            extrapolated_k: Some(f3),
            half_width_k: Some(0.0),
            detail: "three consecutive rungs agree bit-for-bit".to_string(),
        };
    }
    let (low, high) = rungs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), row| {
            (low.min(row.t_max_k), high.max(row.t_max_k))
        });
    let data_range = |order: Option<f64>, why: String| LadderEstimate {
        status: "data-range",
        stop,
        rungs: n,
        order,
        extrapolated_k: None,
        half_width_k: Some(LADDER_DATA_RANGE_FACTOR * (high - low)),
        detail: format!(
            "{why}; Eça-Hoekstra fallback: {LADDER_DATA_RANGE_FACTOR} x the QoI range {:e} K over {n} rungs",
            high - low
        ),
    };
    if e32 == 0.0 || e21 == 0.0 {
        return data_range(
            None,
            format!(
                "consecutive changes {e21:e} K then {e32:e} K; one is exactly zero, so no order is observable"
            ),
        );
    }
    if (e21 > 0.0) != (e32 > 0.0) {
        return data_range(
            None,
            format!(
                "consecutive changes {e21:e} K then {e32:e} K alternate in sign; not in the asymptotic range"
            ),
        );
    }
    let order = fs_math::det::ln(e21.abs() / e32.abs()) / fs_math::det::ln(LADDER_REFINEMENT_RATIO);
    if !(0.5..=2.0).contains(&order) {
        return data_range(
            Some(order),
            format!(
                "observed order {order:.3} outside [0.5, 2] (P1 nodal maximum expects 2); changes {e21:e} K then {e32:e} K"
            ),
        );
    }
    let denominator = fs_math::det::pow(LADDER_REFINEMENT_RATIO, order) - 1.0;
    LadderEstimate {
        status: "observed-order",
        stop,
        rungs: n,
        order: Some(order),
        extrapolated_k: Some(f3 + e32 / denominator),
        half_width_k: Some(LADDER_SAFETY_FACTOR * e32.abs() / denominator),
        detail: format!(
            "Richardson over rungs {}-{} with ratio {LADDER_REFINEMENT_RATIO} and safety factor {LADDER_SAFETY_FACTOR} (grid convergence index)",
            n - 3,
            n - 1
        ),
    }
}

/// What the QoI stage may turn into the Discretization term.
#[derive(Debug, Clone, Copy)]
struct LadderDiscretization {
    half_width_k: f64,
    /// Spatial-estimate status, or transient-space-time for the additive
    /// observed spatial / assumed first-order temporal estimate.
    status: &'static str,
    order: Option<f64>,
    rungs: usize,
}

#[derive(Debug)]
struct QoiStageProduct {
    receipt: String,
    progress: QoiProgressSummary,
}

#[derive(Debug, Clone, Copy)]
struct QoiProgressSummary {
    qoi_count: usize,
    verdict: &'static str,
    weakest_term: Option<&'static str>,
    budget_terms_measured: usize,
    budget_terms_total: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VerifiedImport {
    role: String,
    source_identity: String,
    raw_source: ContentHash,
    promotion_receipt: ContentHash,
    promoted_mesh: ContentHash,
    assignment_report: ContentHash,
}

#[derive(Debug)]
struct ImportSummary {
    op_id: i64,
    artifact: ContentHash,
    entries: Vec<VerifiedImport>,
    sources: Vec<ImportIrSource>,
    limits: ImportIrLimits,
}

#[derive(Clone, Copy)]
struct RenderedExplicitsRef<'a> {
    seed: &'a [u8],
    versions: &'a str,
    budget: &'a str,
    capability: &'a str,
    canonical_project_json: &'a str,
}

#[derive(Clone, Copy)]
struct ImportCandidateLocator {
    op: i64,
    summary_artifact: ContentHash,
}

#[derive(Clone, Copy)]
struct StageRowExpectation<'a> {
    stage: SolveStage,
    run: SolveRunId,
    project_hash: ContentHash,
    explicits: RenderedExplicitsRef<'a>,
}

#[derive(Debug, Clone)]
struct ImportIrAttestation {
    limits: ImportIrLimits,
    sources: Vec<ImportIrSource>,
}

#[derive(Debug, Clone)]
struct ImportIrSource {
    length_unit: String,
    named_groups: Vec<NamedFaceGroup>,
    promotion_policy: ImportPromotionPolicy,
}

#[derive(Debug, Clone, Copy)]
enum ImportPromotionPolicy {
    Mesh { max_hole_edges: usize },
    FacetedStep { root_id: u64, target_h_bits: u64 },
}

#[derive(Debug)]
struct VerifiedResume {
    state: SolveDriverState,
    state_artifact: ContentHash,
    /// Canonical edge set re-attested for the last completed operation.
    /// Consumers that reread that operation must compare against this exact
    /// snapshot instead of trusting a later, independently mutable query.
    last_expected_edges: Vec<(EdgeRole, ContentHash)>,
    attestation: Rc<ResumeImportCache>,
    context: StageContext,
    /// Card packs recovered from the run's retained inputs and re-admitted
    /// through the same canonicalization the fresh path uses. The recovered
    /// set root must reproduce the requested run identity.
    cards: CardPackSet,
}

#[derive(Debug)]
struct ResumeImportCache {
    source_hash: ContentHash,
    project: DecodedProject,
    project_hash: ContentHash,
    versions: String,
    budget: String,
    capability: String,
    seed: [u8; 8],
    canonical_project_json: String,
}

impl ResumeImportCache {
    fn expectations(&self) -> RenderedExplicitsRef<'_> {
        RenderedExplicitsRef {
            seed: &self.seed,
            versions: &self.versions,
            budget: &self.budget,
            capability: &self.capability,
            canonical_project_json: &self.canonical_project_json,
        }
    }
}

/// Thermal solve pipeline hooks supplied to [`DurableStageSession`].
struct ThermalSolvePipeline<'a> {
    ledger: &'a Ledger,
    work: EvidenceWork<'a>,
    spec: &'a ProjectSpec,
    defaults: &'a [fs_project::DefaultReceipt],
    canonical_source: &'a str,
    /// The admitted card packs backing this run. On a fresh run these are the
    /// caller's inputs; on resume they are recovered from the ledger and
    /// re-attested against the run identity before the session opens.
    cards: &'a CardPackSet,
    project_hash: ContentHash,
    run: SolveRunId,
    wall_budget_s: f64,
    recompute_opts: crate::recompute_fork::RecomputeOptions,
    recompute_state: recompute_cache::ThermalRecomputeState,
}

#[derive(Default)]
struct ThermalStageCommit {
    qoi_inputs: Option<QoiStageInputs>,
    qoi_progress: Option<QoiProgressSummary>,
}

/// The terminal run-receipt bytes: a pure function of the run, its project,
/// the terminal status and the driver state, so a re-attested run can name
/// its retained receipt without writing it again.
fn run_receipt_json(
    run: SolveRunId,
    project_hash: ContentHash,
    status_name: &str,
    detail: &str,
    state: &SolveDriverState,
) -> String {
    format_run_receipt_json::<SolveStage>(
        SOLVE_RUN_RECEIPT_SCHEMA,
        run,
        project_hash,
        status_name,
        detail,
        state,
    )
}

/// Execute a fresh solve run against a validated project.
///
/// `canonical_source` must be the project's canonical s-expression render
/// (retained as the run's input artifact so resume can re-verify identity).
/// `clock` returns monotonic seconds and is only used for budget accounting
/// and reporting, never identity.
///
/// # Errors
/// [`SolveRefusal`] with a stable code; when the refusal happened inside a
/// stage its evidence is retained in the ledger first.
pub fn run_solve(
    ledger: &Ledger,
    gate: &CancelGate,
    clock: &mut dyn FnMut() -> f64,
    project: &DecodedProject,
    cards: &CardPackSet,
    progress_sink: &mut Vec<String>,
) -> Result<SolveOutcome, SolveRefusal> {
    run_solve_inner(ledger, gate, clock, project, cards, progress_sink, None)
}

/// Deterministic conformance-test entry point for requesting cancellation at
/// one typed evidence-work checkpoint.
///
/// The plan can only request `gate`; it cannot execute caller code or publish
/// ledger state.
#[doc(hidden)]
pub fn run_solve_with_cancellation_plan(
    ledger: &Ledger,
    gate: &CancelGate,
    clock: &mut dyn FnMut() -> f64,
    project: &DecodedProject,
    cards: &CardPackSet,
    progress_sink: &mut Vec<String>,
    plan: &SolveCancellationPlan,
) -> Result<SolveOutcome, SolveRefusal> {
    run_solve_inner(
        ledger,
        gate,
        clock,
        project,
        cards,
        progress_sink,
        Some(plan),
    )
}

fn run_solve_inner<'a>(
    ledger: &'a Ledger,
    gate: &'a CancelGate,
    clock: &'a mut dyn FnMut() -> f64,
    project: &'a DecodedProject,
    cards: &'a CardPackSet,
    progress_sink: &mut Vec<String>,
    plan: Option<&'a SolveCancellationPlan>,
) -> Result<SolveOutcome, SolveRefusal> {
    run_solve_inner_with_recompute(
        ledger,
        gate,
        clock,
        project,
        cards,
        progress_sink,
        plan,
        crate::recompute_fork::RecomputeOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_solve_inner_with_recompute<'a>(
    ledger: &'a Ledger,
    gate: &'a CancelGate,
    clock: &'a mut dyn FnMut() -> f64,
    project: &'a DecodedProject,
    cards: &'a CardPackSet,
    progress_sink: &mut Vec<String>,
    plan: Option<&'a SolveCancellationPlan>,
    recompute_opts: crate::recompute_fork::RecomputeOptions,
) -> Result<SolveOutcome, SolveRefusal> {
    recompute_opts.validate_stages(false)?;
    let invocation = InvocationWorkLedger::default();
    let work = EvidenceWork::new(gate, plan, &invocation);
    work.checkpoint(SolveEvidencePhase::ProjectValidation, None, 0)
        .map_err(|_| cancelled_before_run_refusal())?;
    let findings = project.findings();
    work.charge(u64::try_from(project.canonical.len()).map_err(|_| {
        invocation_work_refusal(
            None,
            None,
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?)
    .map_err(|error| invocation_work_refusal(None, None, error))?;
    work.checkpoint(SolveEvidencePhase::ProjectValidation, None, 1)
        .map_err(|_| cancelled_before_run_refusal())?;
    if !findings.is_empty() {
        return Err(SolveRefusal::plain(
            "cli-solve-project-invalid",
            format!("the project has {} validation findings", findings.len()),
            "run `frankensim validate` and repair every finding before solve",
        ));
    }
    work.checkpoint(SolveEvidencePhase::ProjectIdentityDerive, None, 0)
        .map_err(|_| cancelled_before_run_refusal())?;
    let project_hash = project.hash();
    let run = SolveRunId::derive_with_project_hash(project, project_hash, cards.root());
    work.charge(u64::try_from(project.canonical.len()).map_err(|_| {
        invocation_work_refusal(
            Some(run),
            None,
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?)
    .map_err(|error| invocation_work_refusal(Some(run), None, error))?;
    work.checkpoint(SolveEvidencePhase::ProjectIdentityDerive, None, 1)
        .map_err(|_| cancelled_fresh_refusal(run, None))?;
    // Identical inputs name the same run. When that run already completed
    // every stage, driving it again would compute and store the same result a
    // second time. Re-attest the sealed history instead and return it: same
    // identity, same receipt, nothing written. Any other discovery outcome
    // (no run, a partial or refused one) drives fresh, as before.
    if let Ok(retained) = load_latest_state(ledger, run, work, ResumeProof::SealedEvidence)
        && retained.state.completed.len() >= SolveStage::ALL.len()
    {
        let receipt = hash_bytes(
            run_receipt_json(run, project_hash, "completed", "", &retained.state).as_bytes(),
        );
        let retained_receipt = ledger
            .artifact_info(&receipt)
            .map_err(|error| resume_ledger("reading the retained run receipt failed", error))?
            .is_some_and(|info| info.kind == RUN_RECEIPT_KIND);
        return Ok(SolveOutcome {
            run: run.to_hex(),
            status: SolveRunStatus::Completed,
            stages: Vec::new(),
            prior_stages: u32::try_from(retained.state.completed.len()).unwrap_or(u32::MAX),
            run_receipt: retained_receipt.then(|| receipt.to_hex()),
            recompute: Vec::new(),
        });
    }
    let (mut session, wall_budget_s) =
        open_thermal_session(ledger, work, clock, project, project_hash, run, None)?;
    let mut pipeline = ThermalSolvePipeline {
        ledger,
        work,
        spec: &project.spec,
        defaults: &project.defaults,
        canonical_source: &project.canonical,
        cards,
        project_hash,
        run,
        wall_budget_s,
        recompute_opts,
        recompute_state: recompute_cache::ThermalRecomputeState::default(),
    };
    let state = SolveDriverState {
        run: *run.as_bytes(),
        project: *project_hash.as_bytes(),
        consumed_core_s: 0.0,
        consumed_wall_s: 0.0,
        completed: Vec::new(),
    };
    let outcome = session.drive(&mut pipeline, state, StageContext::default(), None);
    session.drain_progress(progress_sink);
    outcome
}

/// Resume a previously started run from its durable state.
///
/// # Errors
/// [`SolveRefusal`]; identity mismatches between the requested run id, the
/// retained project source, and the retained driver state all refuse.
pub fn resume_solve(
    ledger: &Ledger,
    gate: &CancelGate,
    clock: &mut dyn FnMut() -> f64,
    run_id_hex: &str,
    progress_sink: &mut Vec<String>,
) -> Result<SolveOutcome, SolveRefusal> {
    resume_solve_inner(ledger, gate, clock, run_id_hex, progress_sink, None)
}

/// Deterministic conformance-test entry point for requesting cancellation
/// while resume re-attests retained evidence.
#[doc(hidden)]
pub fn resume_solve_with_cancellation_plan(
    ledger: &Ledger,
    gate: &CancelGate,
    clock: &mut dyn FnMut() -> f64,
    run_id_hex: &str,
    progress_sink: &mut Vec<String>,
    plan: &SolveCancellationPlan,
) -> Result<SolveOutcome, SolveRefusal> {
    resume_solve_inner(ledger, gate, clock, run_id_hex, progress_sink, Some(plan))
}

fn resume_solve_inner<'a>(
    ledger: &'a Ledger,
    gate: &'a CancelGate,
    clock: &'a mut dyn FnMut() -> f64,
    run_id_hex: &str,
    progress_sink: &mut Vec<String>,
    plan: Option<&'a SolveCancellationPlan>,
) -> Result<SolveOutcome, SolveRefusal> {
    let run = SolveRunId::parse_hex(run_id_hex).ok_or_else(|| {
        SolveRefusal::plain(
            "cli-solve-run-id",
            format!("`{run_id_hex}` is not a 64-hex run id"),
            "pass the run id printed by `frankensim solve`",
        )
    })?;
    let invocation = InvocationWorkLedger::default();
    let work = EvidenceWork::new(gate, plan, &invocation);
    if work.is_requested() {
        return Err(cancelled_resume_refusal(run));
    }
    let verified = load_latest_state(ledger, run, work, ResumeProof::Replay)?;
    let VerifiedResume {
        state,
        state_artifact,
        attestation,
        context,
        cards,
        ..
    } = verified;
    let attestation = Rc::try_unwrap(attestation).unwrap_or_else(|_| {
        unreachable!("latest-state selection releases every non-selected attestation reference")
    });
    let ResumeImportCache {
        project,
        project_hash,
        versions,
        budget,
        capability,
        seed,
        ..
    } = attestation;
    let rendered_explicits = (versions, budget, capability, seed);
    if state.completed.len() >= SolveStage::ALL.len() {
        return Err(SolveRefusal::plain(
            "cli-solve-resume-complete",
            format!("run `{}` already completed every stage", run.to_hex()),
            "export it with `frankensim report <run-id> <ledger>` or `frankensim package <run-id> <ledger>`",
        ));
    }
    let (mut session, wall_budget_s) = open_thermal_session(
        ledger,
        work,
        clock,
        &project,
        project_hash,
        run,
        Some(rendered_explicits),
    )?;
    session.restore_budget(&state, state_artifact)?;
    let mut pipeline = ThermalSolvePipeline {
        ledger,
        work,
        spec: &project.spec,
        defaults: &project.defaults,
        canonical_source: &project.canonical,
        cards: &cards,
        project_hash,
        run,
        wall_budget_s,
        recompute_opts: crate::recompute_fork::RecomputeOptions::default(),
        recompute_state: recompute_cache::ThermalRecomputeState::default(),
    };
    let outcome = session.drive(&mut pipeline, state, context, Some(state_artifact));
    session.drain_progress(progress_sink);
    outcome
}

fn open_thermal_session<'a>(
    ledger: &'a Ledger,
    work: EvidenceWork<'a>,
    clock: &'a mut dyn FnMut() -> f64,
    project: &'a DecodedProject,
    project_hash: ContentHash,
    run: SolveRunId,
    rendered_explicits: Option<(String, String, String, [u8; 8])>,
) -> Result<(DurableStageSession<'a>, f64), SolveRefusal> {
    if ledger.in_transaction() {
        return Err(SolveRefusal::plain(
            "cli-solve-ledger-transaction",
            "the ledger connection is already inside a caller-owned transaction",
            "commit or roll back before solve so stage groups stay atomic",
        ));
    }
    let (versions_json, budget_json, capability_json, seed) =
        if let Some(rendered_explicits) = rendered_explicits {
            rendered_explicits
        } else {
            work.checkpoint(SolveEvidencePhase::FiveExplicitsRender, None, 0)
                .map_err(|_| cancelled_fresh_refusal(run, None))?;
            let rendered_explicits = explicits(&project.spec);
            work.checkpoint(SolveEvidencePhase::FiveExplicitsRender, None, 1)
                .map_err(|_| cancelled_fresh_refusal(run, None))?;
            let rendered_explicits = rendered_explicits.map_err(|refusal| SolveRefusal {
                code: "cli-solve-project-invalid",
                stage: None,
                what: refusal.what,
                fix: refusal.fix,
                dependency: None,
                run: Some(run.to_hex()),
                recorded_op: None,
            })?;
            let explicit_bytes = rendered_explicits
                .0
                .len()
                .checked_add(rendered_explicits.1.len())
                .and_then(|bytes| bytes.checked_add(rendered_explicits.2.len()))
                .and_then(|bytes| bytes.checked_add(rendered_explicits.3.len()))
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| {
                    invocation_work_refusal(
                        Some(run),
                        None,
                        InvocationWorkExceeded::CumulativeBytes {
                            attempted: u64::MAX,
                        },
                    )
                })?;
            work.charge(explicit_bytes)
                .map_err(|error| invocation_work_refusal(Some(run), None, error))?;
            rendered_explicits
        };
    let token = derive_capability_token(&project.spec, run)?;
    let wall_budget_s = token.wall_s;
    let session = DurableStageSession::open(
        ledger,
        clock,
        run,
        project_hash,
        &THERMAL_PIPELINE_SCHEMA,
        token,
        SessionExplicits {
            seed,
            versions_json,
            budget_json,
            capability_json,
        },
    )?;
    Ok((session, wall_budget_s))
}

impl StagePipeline for ThermalSolvePipeline<'_> {
    type Stage = SolveStage;
    type Context = StageContext;
    type StageCommit = ThermalStageCommit;

    fn schema(&self) -> &'static PipelineSchema {
        &THERMAL_PIPELINE_SCHEMA
    }

    fn canonical_source(&self) -> &[u8] {
        self.canonical_source.as_bytes()
    }

    fn seal_state(&self, run: SolveRunId, state: &SolveDriverState) -> Vec<u8> {
        LegacySnapshotV1Adapter::<SolveDriverState>::seal(state, envelope_provenance(run))
    }

    fn declaration_gap(&self, stage: Self::Stage) -> Option<(&'static str, String, String)> {
        declaration_gap(stage, self.spec)
    }

    fn is_cancelled(&self) -> bool {
        self.work.is_requested()
    }

    fn pre_publish_checkpoint(&self, stage: Self::Stage) -> Result<(), ()> {
        self.work
            .checkpoint(
                SolveEvidencePhase::PrePublication,
                None,
                u64::from(stage.ordinal()),
            )
            .map_err(|_| ())
    }

    fn execute_stage(
        &mut self,
        stage: Self::Stage,
        session: &StageSessionView<'_>,
        state: &SolveDriverState,
        context: &mut Self::Context,
    ) -> Result<StageExecution<Self::StageCommit>, SolveRefusal> {
        recompute_cache::execute_or_reuse_stage(self, stage, session, state, context)
    }

    fn note_stage_elapsed(&mut self, _stage: Self::Stage, elapsed_s: f64) {
        let run_hex = self.run.to_hex();
        self.recompute_state
            .flush_pending(self.ledger, &run_hex, elapsed_s);
    }

    fn take_recompute_records(&mut self) -> Vec<crate::recompute_fork::StageRecomputeRecord> {
        std::mem::take(&mut self.recompute_state.records)
    }

    fn format_stage_progress(
        &self,
        run_hex: &str,
        stage: Self::Stage,
        commit: &Self::StageCommit,
        elapsed_s: f64,
    ) -> Result<Option<String>, SolveRefusal> {
        let Some(qoi) = commit.qoi_progress else {
            return Ok(None);
        };
        let elapsed_ms = elapsed_s * 1000.0;
        if !elapsed_ms.is_finite() {
            return Err(SolveRefusal::staged(
                "cli-solve-budget",
                stage,
                "the finite QoI wall interval overflowed its millisecond progress field",
                "supply a bounded monotonic clock interval; no checkpoint was sealed",
            ));
        }
        Ok(Some(qoi_progress_line(
            run_hex,
            stage.ordinal(),
            "ok",
            elapsed_s,
            elapsed_ms,
            qoi,
        )))
    }

    fn commit_stage(&mut self, context: &mut Self::Context, commit: Self::StageCommit) {
        if let Some(inputs) = commit.qoi_inputs {
            context.qoi_inputs = Some(inputs);
        }
    }

    fn link_initial_extra_inputs(&self, _ledger: &Ledger, op: i64) -> Result<(), LedgerError> {
        // Card packs are run inputs, so they are retained against the
        // run's first operation exactly as the project source is.
        // Retaining them here rather than at `material-resolve` is
        // what lets a run cancelled during an earlier stage resume at
        // all: the recovered set is re-attested against the run
        // identity, which binds its canonical root.
        for pack in self.cards.iter() {
            let retained =
                self.ledger
                    .put_artifact(pack.kind().artifact_kind(), pack.bytes(), None)?;
            self.ledger.link(op, &retained.hash, EdgeRole::In)?;
        }
        Ok(())
    }

    fn link_stage_in_edges(
        &self,
        _ledger: &Ledger,
        op: i64,
        stage: Self::Stage,
        state_before: &SolveDriverState,
        context: &Self::Context,
    ) -> Result<(), LedgerError> {
        if stage == SolveStage::MaterialResolve {
            for pack in self.cards.iter() {
                self.ledger.link(op, &pack.artifact(), EdgeRole::In)?;
            }
        }
        if stage == SolveStage::Qoi {
            for required in [SolveStage::Conduction] {
                let completed = state_before
                    .completed
                    .get(required.ordinal() as usize)
                    .filter(|completed| completed.ordinal == required.ordinal())
                    .ok_or_else(|| LedgerError::Invalid {
                        field: "solve_qoi_prerequisite_receipt".to_string(),
                        problem: format!(
                            "QoI requires the completed {} stage receipt",
                            required.name()
                        ),
                    })?;
                self.ledger.link(op, &completed.receipt, EdgeRole::In)?;
            }
            let qoi_inputs = context
                .qoi_inputs
                .as_ref()
                .ok_or_else(|| LedgerError::Invalid {
                    field: "solve_qoi_inputs".to_string(),
                    problem: "QoI publication has no attested conduction solution input"
                        .to_string(),
                })?;
            self.ledger
                .link(op, &qoi_inputs.solution_artifact, EdgeRole::In)?;
        }
        if stage == SolveStage::Report {
            // The report projects every earlier receipt; link each as an
            // input so lineage queries reach the numbers it displays.
            for required in SolveStage::ALL
                .into_iter()
                .filter(|candidate| *candidate != SolveStage::Report)
            {
                let completed = state_before
                    .completed
                    .get(required.ordinal() as usize)
                    .filter(|completed| completed.ordinal == required.ordinal())
                    .ok_or_else(|| LedgerError::Invalid {
                        field: "solve_report_prerequisite_receipt".to_string(),
                        problem: format!(
                            "report requires the completed {} stage receipt",
                            required.name()
                        ),
                    })?;
                self.ledger.link(op, &completed.receipt, EdgeRole::In)?;
            }
        }
        if stage == SolveStage::ImportVerify {
            let import_summary = context.import_summary.ok_or_else(|| LedgerError::Invalid {
                field: "solve_import_summary".to_string(),
                problem: "import verification did not retain its exact summary input".to_string(),
            })?;
            self.ledger.link(op, &import_summary, EdgeRole::In)?;
            for entry in &context.verified_imports {
                self.ledger.link(op, &entry.promoted_mesh, EdgeRole::In)?;
                self.ledger
                    .link(op, &entry.assignment_report, EdgeRole::In)?;
            }
        }
        Ok(())
    }
}

impl ThermalSolvePipeline<'_> {
    /// Verify retained import evidence against the pinned project.
    fn stage_import_verify(
        &mut self,
        session: &StageSessionView<'_>,
        context: &mut StageContext,
    ) -> Result<String, SolveRefusal> {
        let stage = SolveStage::ImportVerify;
        let geometry = self.spec.geometry.as_deref().unwrap_or(&[]);
        if geometry.is_empty() {
            return Err(SolveRefusal::staged(
                "cli-solve-import-evidence",
                stage,
                "the project declares no geometry to verify",
                "declare geometry rows and import them before solve",
            ));
        }
        let canonical_project_json =
            render_canonical_project_json(self.spec, self.work).map_err(|error| match error {
                ProjectRenderError::Cancelled => cancelled_fresh_refusal(self.run, Some(stage)),
                ProjectRenderError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(self.run), Some(stage), error)
                }
                ProjectRenderError::Invalid(problem) => SolveRefusal::staged(
                    "cli-solve-project-invalid",
                    stage,
                    problem,
                    "run `frankensim validate` and repair the canonical project renderer",
                ),
            })?;
        let expectations = RenderedExplicitsRef {
            seed: session.seed,
            versions: session.versions_json,
            budget: session.budget_json,
            capability: session.capability_json,
            canonical_project_json: &canonical_project_json,
        };
        let summary = match find_import_summary(
            self.ledger,
            self.spec,
            self.project_hash,
            self.work,
            expectations,
        ) {
            Ok(Some(summary)) => summary,
            Ok(None) => {
                return Err(SolveRefusal::staged(
                    "cli-solve-import-evidence",
                    stage,
                    format!(
                        "no completed geometry import for project `{}` exists in the ledger",
                        self.project_hash.to_hex()
                    ),
                    "run `frankensim import` for this exact project first",
                ));
            }
            Err(ImportSummaryError::Unsupported(what)) => {
                return Err(SolveRefusal::staged(
                    "cli-solve-import-envelope",
                    stage,
                    what,
                    "reduce or split the retained geometry evidence to the documented solve envelope",
                ));
            }
            Err(ImportSummaryError::WorkEnvelope(error)) => {
                return Err(invocation_work_refusal(Some(self.run), Some(stage), error));
            }
            Err(ImportSummaryError::Ledger(error)) => {
                return Err(ledger_refusal(self.run, stage.name(), &error));
            }
            Err(ImportSummaryError::Invalid(what)) => {
                return Err(SolveRefusal::staged(
                    "cli-solve-import-evidence",
                    stage,
                    format!("the retained import candidate is internally inconsistent: {what}"),
                    "re-run `frankensim import` for this exact project",
                ));
            }
            Err(ImportSummaryError::Cancelled) => {
                return Err(cancelled_fresh_refusal(self.run, Some(stage)));
            }
        };
        let ImportSummary {
            op_id: import_op,
            artifact: import_summary,
            entries,
            sources,
            limits,
        } = summary;
        // Summary parsing has already checked every entry, in order, against
        // the same project geometry role and controlled source identity.
        // Candidate validation above streamed or materialized every retained
        // artifact exactly once under the solve evidence envelope.
        context.import_op = Some(import_op);
        context.import_summary = Some(import_summary);
        context.verified_imports = entries;
        context.import_sources = sources;
        context.import_limits = Some(limits);
        import_verify_receipt(
            self.run,
            self.project_hash,
            import_op,
            &context.verified_imports,
            self.work,
        )
        .map_err(|error| match error {
            EvidenceCompareError::Cancelled => cancelled_fresh_refusal(self.run, Some(stage)),
            EvidenceCompareError::WorkEnvelope(error) => {
                invocation_work_refusal(Some(self.run), Some(stage), error)
            }
        })
    }

    /// Bind verified assignment evidence to the run's declared targets.
    fn stage_assign(&mut self, context: &StageContext) -> Result<String, SolveRefusal> {
        assignment_receipt(self.spec, context, self.run, self.work, false)
    }

    /// Resolve every declared material and interface binding against the
    /// admitted card packs.
    fn stage_material_resolve(
        &mut self,
    ) -> Result<(String, Vec<RetainedSideArtifact>), SolveRefusal> {
        material_resolve_receipt(self.spec, self.cards, self.run, self.work, false)
    }

    fn stage_flow_network(&mut self, context: &mut StageContext) -> Result<String, SolveRefusal> {
        let (receipt, handoff) = flow_network_receipt(self.spec, self.run, self.work, false)?;
        context.flow_network = handoff;
        Ok(receipt)
    }

    fn stage_conduction(
        &mut self,
        context: &StageContext,
        state: &SolveDriverState,
    ) -> Result<ConductionStageProduct, SolveRefusal> {
        conduction_receipt(
            self.ledger,
            self.spec,
            self.cards,
            context,
            self.run,
            self.work,
            false,
            self.wall_budget_s - state.consumed_wall_s,
        )
    }

    fn stage_qoi(
        &mut self,
        context: &StageContext,
        state: &SolveDriverState,
    ) -> Result<QoiStageProduct, SolveRefusal> {
        qoi_receipt(
            self.spec,
            context,
            state,
            self.run,
            self.project_hash,
            self.work,
            false,
        )
    }

    /// Project the completed six-stage prefix into the report, JSON twin, and
    /// evidence package. Reads only retained receipts; adds no authority.
    fn stage_report(
        &mut self,
        state: &SolveDriverState,
    ) -> Result<ReportStageProduct, SolveRefusal> {
        report_receipt(
            self.ledger,
            self.spec,
            self.defaults,
            state,
            self.run,
            self.project_hash,
            self.work,
        )
    }
}

fn solve_stage_ir(stage: SolveStage, run: SolveRunId, project_hash: ContentHash) -> String {
    format_stage_ir(&THERMAL_PIPELINE_SCHEMA, stage, run, project_hash)
}

fn import_verify_receipt(
    run: SolveRunId,
    project_hash: ContentHash,
    import_op: i64,
    entries: &[VerifiedImport],
    work: EvidenceWork<'_>,
) -> Result<String, EvidenceCompareError> {
    let phase = SolveEvidencePhase::ReceiptDerivation;
    work.checkpoint(phase, None, 0)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    let mut receipt = format!(
        "{{\"schema\":{},\"run\":{},\"project_hash\":{},\"import_op\":{import_op},\"verified\":[",
        json_string(IMPORT_VERIFY_RECEIPT_SCHEMA),
        json_string(&run.to_hex()),
        json_string(&project_hash.to_hex()),
    );
    work.charge(u64::try_from(receipt.len()).map_err(|_| {
        EvidenceCompareError::WorkEnvelope(InvocationWorkExceeded::CumulativeBytes {
            attempted: u64::MAX,
        })
    })?)
    .map_err(EvidenceCompareError::WorkEnvelope)?;
    for (index, entry) in entries.iter().enumerate() {
        let units = u64::try_from(index).unwrap_or(u64::MAX);
        work.checkpoint(phase, None, units)
            .map_err(|_| EvidenceCompareError::Cancelled)?;
        let before = receipt.len();
        if index > 0 {
            receipt.push(',');
        }
        let _ = write!(
            receipt,
            "{{\"role\":{},\"source_identity\":{},\"raw_source\":{},\"promotion_receipt\":{},\"promoted_mesh\":{},\"assignment_report\":{}}}",
            json_string(&entry.role),
            json_string(&entry.source_identity),
            json_string(&entry.raw_source.to_hex()),
            json_string(&entry.promotion_receipt.to_hex()),
            json_string(&entry.promoted_mesh.to_hex()),
            json_string(&entry.assignment_report.to_hex()),
        );
        let appended =
            receipt
                .len()
                .checked_sub(before)
                .ok_or(EvidenceCompareError::WorkEnvelope(
                    InvocationWorkExceeded::CumulativeBytes {
                        attempted: u64::MAX,
                    },
                ))?;
        let charge = u64::try_from(appended)
            .ok()
            .and_then(|bytes| bytes.checked_add(DERIVATION_ITEM_WORK_BYTES))
            .ok_or(EvidenceCompareError::WorkEnvelope(
                InvocationWorkExceeded::CumulativeBytes {
                    attempted: u64::MAX,
                },
            ))?;
        work.charge(charge)
            .map_err(EvidenceCompareError::WorkEnvelope)?;
        work.checkpoint(phase, None, units.saturating_add(1))
            .map_err(|_| EvidenceCompareError::Cancelled)?;
    }
    let before = receipt.len();
    let _ = write!(
        receipt,
        "],\"authority\":{},\"no_claim\":{}}}",
        json_string(IMPORT_VERIFY_AUTHORITY),
        json_string(IMPORT_VERIFY_NO_CLAIM),
    );
    let suffix = receipt
        .len()
        .checked_sub(before)
        .ok_or(EvidenceCompareError::WorkEnvelope(
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        ))?;
    work.charge(u64::try_from(suffix).map_err(|_| {
        EvidenceCompareError::WorkEnvelope(InvocationWorkExceeded::CumulativeBytes {
            attempted: u64::MAX,
        })
    })?)
    .map_err(EvidenceCompareError::WorkEnvelope)?;
    work.checkpoint(phase, None, u64::MAX)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    Ok(receipt)
}

/// Canonical finite `f64` spelling, or `None` for a non-finite value.
///
/// The retained-receipt reader requires `value.to_string() == spelling`, so a
/// non-finite value has no admissible canonical form and must refuse rather
/// than reach a receipt.
fn canonical_f64(value: f64) -> Option<String> {
    value.is_finite().then(|| value.to_string())
}

fn material_nonfinite(stage: SolveStage, what: impl Into<String>) -> SolveRefusal {
    SolveRefusal::staged(
        "cli-solve-material-nonfinite",
        stage,
        what,
        "repair the card claim so every resolved endpoint is a finite quantity",
    )
}

fn dims_json(dims: [i8; 6]) -> String {
    let mut out = String::from("[");
    for (index, exponent) in dims.into_iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(out, "{exponent}");
    }
    out.push(']');
    out
}

fn required_properties_json(properties: &[fs_project::RequiredProperty]) -> String {
    let mut out = String::from("[");
    for (index, required) in properties.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"property\":{},\"dims\":{}}}",
            json_string(&required.property),
            dims_json(required.dims.0)
        );
    }
    out.push(']');
    out
}

fn uncertainty_json(
    stage: SolveStage,
    context: &str,
    uncertainty: &fs_matdb::UncertaintyModel,
) -> Result<String, SolveRefusal> {
    Ok(match *uncertainty {
        fs_matdb::UncertaintyModel::Unstated => "{\"kind\":\"unstated\"}".to_string(),
        fs_matdb::UncertaintyModel::HalfWidth {
            half_width,
            confidence,
        } => {
            let (half_width, confidence) = finite_pair(stage, context, half_width, confidence)?;
            format!(
                "{{\"kind\":\"half-width\",\"half_width\":{half_width},\"confidence\":{confidence}}}"
            )
        }
        fs_matdb::UncertaintyModel::RelativeHalfWidth {
            fraction,
            confidence,
        } => {
            let (fraction, confidence) = finite_pair(stage, context, fraction, confidence)?;
            format!(
                "{{\"kind\":\"relative-half-width\",\"fraction\":{fraction},\
                 \"confidence\":{confidence}}}"
            )
        }
        fs_matdb::UncertaintyModel::Range {
            half_width,
            relative,
        } => {
            let half_width = canonical_f64(half_width).ok_or_else(|| {
                material_nonfinite(stage, format!("{context} carries a non-finite value"))
            })?;
            format!(
                "{{\"kind\":\"range\",\"half_width\":{half_width},\"relative\":{relative},\
                 \"confidence\":null}}"
            )
        }
    })
}

fn finite_pair(
    stage: SolveStage,
    context: &str,
    first: f64,
    second: f64,
) -> Result<(String, String), SolveRefusal> {
    let first = canonical_f64(first).ok_or_else(|| {
        material_nonfinite(stage, format!("{context} carries a non-finite value"))
    })?;
    let second = canonical_f64(second).ok_or_else(|| {
        material_nonfinite(stage, format!("{context} carries a non-finite value"))
    })?;
    Ok((first, second))
}

/// Resolve the project's declared bindings against the admitted card packs
/// and render the canonical `material-resolve` stage receipt.
///
/// Deliberately a free function so resume can rebuild the byte-identical
/// receipt from re-attested evidence, exactly as [`assignment_receipt`] does.
///
/// The receipt names packs and cards by content root only. Caller paths never
/// appear, so the same content admitted from a different path reproduces the
/// same receipt — which is what lets resume, whose only inputs are the ledger
/// and the run id, reproduce it at all.
fn material_resolve_receipt(
    spec: &ProjectSpec,
    cards: &CardPackSet,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    resume: bool,
) -> Result<(String, Vec<RetainedSideArtifact>), SolveRefusal> {
    let stage = SolveStage::MaterialResolve;
    let cancelled = || {
        if resume {
            cancelled_resume_refusal(run)
        } else {
            cancelled_fresh_refusal(run, Some(stage))
        }
    };
    let phase = SolveEvidencePhase::MaterialBindingResolution;
    let mut units = 0u64;
    work.checkpoint(phase, None, units)
        .map_err(|_| cancelled())?;

    // Building the library never chooses a claim: every admitted card enters
    // with its complete claim set, and selection happens inside
    // `resolve_bindings`, which leaves a replayable receipt for what it used.
    let library = cards.library();
    for _ in 0..cards.len() {
        work.charge(DERIVATION_ITEM_WORK_BYTES)
            .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
        units = units.saturating_add(1);
        work.checkpoint(phase, None, units)
            .map_err(|_| cancelled())?;
    }

    let requirements = BindingRequirements::thermal_steady_v1();
    let resolution = resolve_bindings(spec, &library, &requirements);
    work.charge(DERIVATION_ITEM_WORK_BYTES)
        .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    units = units.saturating_add(1);
    work.checkpoint(phase, None, units)
        .map_err(|_| cancelled())?;

    if !resolution.admissible() {
        // The binding layer owns this vocabulary. Propagating its own stable
        // code keeps one diagnostic identity across the library boundary
        // instead of flattening every cause into one CLI code.
        let first = &resolution.violations[0];
        let mut what = format!(
            "{} declared material/interface binding violation(s) against the admitted card \
             packs; first: {}",
            resolution.violations.len(),
            first.what
        );
        for violation in resolution.violations.iter().skip(1).take(7) {
            let _ = write!(what, "; also [{}] {}", violation.code, violation.what);
        }
        if resolution.violations.len() > 8 {
            let _ = write!(
                what,
                "; and {} further violation(s)",
                resolution.violations.len() - 8
            );
        }
        return Err(SolveRefusal::staged(
            first.code,
            stage,
            what,
            first.fix.clone(),
        ));
    }

    let mut usages: Vec<RetainedSideArtifact> = Vec::new();
    let mut bindings = String::new();
    for (index, binding) in resolution.bindings.iter().enumerate() {
        if index > 0 {
            bindings.push(',');
        }
        let (target_kind, target_name) = match &binding.target {
            fs_project::BindingTarget::Region(name) => ("region", name),
            fs_project::BindingTarget::Interface(name) => ("interface", name),
        };
        let context = format!("{target_kind} `{target_name}`");
        let (range_lo, range_hi) = finite_pair(
            stage,
            &format!("{context} admitted range"),
            binding.range_lo,
            binding.range_hi,
        )?;
        let mut properties = String::new();
        for (property_index, property) in binding.properties.iter().enumerate() {
            if property_index > 0 {
                properties.push(',');
            }
            let property_context = format!("{context} property `{}`", property.property);
            let (value_lo, value_hi) = finite_pair(
                stage,
                &property_context,
                property.value_lo,
                property.value_hi,
            )?;
            let uncertainty = uncertainty_json(stage, &property_context, &property.uncertainty)?;
            for retained in [&property.receipt_lo, &property.receipt_hi] {
                let artifact = hash_bytes(&retained.bytes);
                if !usages.iter().any(|usage| usage.artifact == artifact) {
                    usages.push(RetainedSideArtifact {
                        kind: MATERIAL_USAGE_KIND,
                        artifact,
                        bytes: retained.bytes.clone(),
                    });
                }
            }
            let _ = write!(
                properties,
                "{{\"property\":{},\"value_lo\":{value_lo},\"value_hi\":{value_hi},\
                 \"dims\":{},\"uncertainty\":{uncertainty},\"unstated_uncertainty\":{},\
                 \"selected_claim\":{},\"regime_card\":{{\"name\":{},\"version\":{}}},\
                 \"provenance_source\":{},\"provenance_license\":{},\
                 \"usage_receipt_lo\":{{\"id\":{},\"artifact\":{}}},\
                 \"usage_receipt_hi\":{{\"id\":{},\"artifact\":{}}}}}",
                json_string(&property.property),
                dims_json(property.dims.0),
                property.unstated_uncertainty,
                json_string(&property.selected_claim),
                json_string(&property.regime_card.name),
                json_string(&property.regime_card.version),
                json_string(&property.provenance_source),
                json_string(&property.provenance_license),
                json_string(&property.receipt_lo.receipt_hash),
                json_string(&hash_bytes(&property.receipt_lo.bytes).to_hex()),
                json_string(&property.receipt_hi.receipt_hash),
                json_string(&hash_bytes(&property.receipt_hi.bytes).to_hex()),
            );
            work.charge(DERIVATION_ITEM_WORK_BYTES)
                .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
            units = units.saturating_add(1);
            work.checkpoint(phase, None, units)
                .map_err(|_| cancelled())?;
        }
        // Written only when the project states some, so that a binding without
        // conditions keeps the bytes it always had.
        let conditions = if binding.conditions.is_empty() {
            String::new()
        } else {
            format!(
                "\"conditions\":{},",
                json_string(&fs_project::conditions_text(&binding.conditions))
            )
        };
        let _ = write!(
            bindings,
            "{{\"target_kind\":{},\"target\":{},\"card\":{},\"card_identity\":{},\
             \"declared_source\":{},\"declared_interface_state\":{},\
             {conditions}\"range_lo\":{range_lo},\"range_hi\":{range_hi},\"pinned_claim\":{},\
             \"properties\":[{properties}]}}",
            json_string(target_kind),
            json_string(target_name),
            json_string(&binding.card),
            json_string(&binding.card_identity),
            json_string(&binding.declared_source),
            binding
                .declared_interface_state
                .as_ref()
                .map_or_else(|| "null".to_string(), |state| json_string(state)),
            binding
                .pinned_claim
                .as_ref()
                .map_or_else(|| "null".to_string(), |claim| json_string(claim)),
        );
        work.charge(DERIVATION_ITEM_WORK_BYTES)
            .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
        units = units.saturating_add(1);
        work.checkpoint(phase, None, units)
            .map_err(|_| cancelled())?;
    }

    if usages.len() > MAX_MATERIAL_USAGE_RECEIPTS {
        return Err(SolveRefusal::staged(
            "cli-solve-material-receipt-envelope",
            stage,
            format!(
                "resolving this project retains {} distinct claim-usage receipts, above the \
                 {MAX_MATERIAL_USAGE_RECEIPTS}-receipt stage envelope",
                usages.len()
            ),
            "reduce the number of declared bindings, or raise the documented stage envelope \
             deliberately",
        ));
    }

    let mut packs = String::new();
    for (index, pack) in cards.iter().enumerate() {
        if index > 0 {
            packs.push(',');
        }
        let _ = write!(
            packs,
            "{{\"kind\":{},\"root\":{},\"card\":{},\"identity\":{}}}",
            json_string(pack.kind().label()),
            json_string(&pack.root().to_hex()),
            json_string(&pack.card().to_hex()),
            json_string(pack.identity()),
        );
    }

    let mut advisories = String::new();
    for (index, advisory) in resolution.advisories.iter().enumerate() {
        if index > 0 {
            advisories.push(',');
        }
        let _ = write!(
            advisories,
            "{{\"code\":{},\"what\":{},\"note\":{}}}",
            json_string(advisory.code),
            json_string(&advisory.what),
            json_string(&advisory.note),
        );
    }

    let receipt = format!(
        "{{\"schema\":{},\"run\":{},\"pack_set_root\":{},\"packs\":[{packs}],\
         \"requirements\":{{\"temperature_axis\":{},\"material_properties\":{},\
         \"interface_properties\":{}}},\"bindings\":[{bindings}],\
         \"advisories\":[{advisories}],\"authority\":{},\"no_claim\":{}}}",
        json_string(MATERIAL_RESOLVE_RECEIPT_SCHEMA),
        json_string(&run.to_hex()),
        json_string(&cards.root().to_hex()),
        json_string(&requirements.temperature_axis),
        required_properties_json(&requirements.material_properties),
        required_properties_json(&requirements.interface_properties),
        json_string(MATERIAL_RESOLVE_AUTHORITY),
        json_string(MATERIAL_RESOLVE_NO_CLAIM),
    );
    work.charge(u64::try_from(receipt.len()).map_err(|_| {
        invocation_work_refusal(
            Some(run),
            Some(stage),
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?)
    .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    work.checkpoint(phase, None, u64::MAX)
        .map_err(|_| cancelled())?;
    Ok((receipt, usages))
}

fn flow_network_receipt(
    spec: &ProjectSpec,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    resume: bool,
) -> Result<(String, Option<FlowNetworkHandoff>), SolveRefusal> {
    let stage = SolveStage::FlowNetwork;
    let cancelled = || {
        if resume {
            cancelled_resume_refusal(run)
        } else {
            cancelled_fresh_refusal(run, Some(stage))
        }
    };
    let phase = SolveEvidencePhase::FlowNetworkSolve;
    let mut units = 0u64;
    work.checkpoint(phase, None, units)
        .map_err(|_| cancelled())?;

    let cooling = spec.cooling.as_ref().ok_or_else(|| {
        SolveRefusal::staged(
            "cli-solve-flow-network-no-cooling",
            stage,
            "the project declares no cooling section".to_string(),
            "declare the cooling section; the flow-network stage consumes declared fans, vents, and leakage",
        )
    })?;
    // A project with no air network at all (a solid cooled only by declared
    // coefficients) has nothing for this stage to certify: it retains that
    // absence as its receipt and hands conduction no operating point. Any
    // partial air declaration still refuses below; the stage never infers.
    let airflow_law = cooling.conduction.as_ref().is_some_and(|setup| {
        setup.boundaries.iter().any(|row| {
            matches!(
                row.condition,
                ThermalBoundaryCondition::AirflowConvection { .. }
            )
        })
    });
    if cooling.fans.is_empty()
        && cooling.vents.is_empty()
        && cooling.fan_system.is_none()
        && cooling.airflow_leakage.is_none()
        && !airflow_law
    {
        let receipt = format!(
            "{{\"schema\":{},\"run\":{},\"stage\":{},\"status\":\"not-declared\",\
             \"vent_count\":0,\"authority\":{},\"no_claim\":{}}}",
            json_string(FLOW_NETWORK_RECEIPT_SCHEMA),
            json_string(&run.to_hex()),
            json_string(stage.name()),
            json_string(FLOW_NETWORK_UNDECLARED_AUTHORITY),
            json_string(FLOW_NETWORK_UNDECLARED_NO_CLAIM),
        );
        work.charge(u64::try_from(receipt.len()).unwrap_or(u64::MAX))
            .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
        work.checkpoint(phase, None, u64::MAX)
            .map_err(|_| cancelled())?;
        return Ok((receipt, None));
    }
    let fan_system = cooling.fan_system.as_ref().ok_or_else(|| {
        SolveRefusal::staged(
            "cli-solve-flow-network-no-fan-system",
            stage,
            "the cooling section declares no fan system".to_string(),
            "declare `(fan-system ...)` under cooling (schema v2); the stage never infers banks, speeds, or topology",
        )
    })?;
    let leakage = cooling.airflow_leakage.as_ref().ok_or_else(|| {
        SolveRefusal::staged(
            "cli-solve-flow-network-no-leakage",
            stage,
            "the cooling section declares no airflow leakage area".to_string(),
            "declare `(airflow-leakage :area ...)`; the stage refuses to invent the mandatory leakage branch",
        )
    })?;
    let envelope = spec.envelope.as_ref().ok_or_else(|| {
        SolveRefusal::staged(
            "cli-solve-flow-network-no-envelope",
            stage,
            "the project declares no operating envelope".to_string(),
            "declare the envelope; the air density estimate needs ambient pressure and temperature",
        )
    })?;
    units = units.saturating_add(1);
    work.checkpoint(phase, None, units)
        .map_err(|_| cancelled())?;

    // Lossless lowering of the versioned fan-system declaration (bead
    // frn2i.1): every bank is consumed exactly once and the composite
    // carries member-bound provenance.
    let lowered = fs_project::fansystem::lower_fan_system(fan_system).map_err(|error| {
        SolveRefusal::staged(
            "cli-solve-flow-network-lowering",
            stage,
            format!("fan-system lowering refused: {}", error.detail),
            error.hint,
        )
    })?;
    work.charge(DERIVATION_ITEM_WORK_BYTES)
        .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    units = units.saturating_add(1);
    work.checkpoint(phase, None, units)
        .map_err(|_| cancelled())?;

    // Envelope-derived ideal-gas density at the ambient midpoint: a typed,
    // receipted estimate, never a measurement.
    let ambient_mid = (envelope.ambient_lo.value + envelope.ambient_hi.value) / 2.0;
    let air_density = envelope.pressure.value / (AIR_SPECIFIC_GAS_CONSTANT * ambient_mid);
    if !(air_density.is_finite() && air_density > 0.0) {
        return Err(SolveRefusal::staged(
            "cli-solve-flow-network-density",
            stage,
            format!("the envelope yields a non-positive or non-finite air density ({air_density})"),
            "check ambient temperature and pressure bounds",
        ));
    }
    let density = fs_qty::Density::new(air_density);

    // Vents lower to sharp-edged-orifice loss elements in parallel; the
    // declared leakage area is the mandatory leakage branch.
    let mut branches: Vec<fs_airflow::LossNetwork> = Vec::new();
    for vent in &cooling.vents {
        if vent.area.dims != fs_project::spec::dims::AREA {
            return Err(SolveRefusal::staged(
                "cli-solve-flow-network-vent-units",
                stage,
                format!(
                    "vent `{}` area carries dims {}",
                    vent.region,
                    vent.area.dims.unit_string()
                ),
                "vent areas must carry m^2 dimensions",
            ));
        }
        let element = fs_airflow::sharp_edged_orifice_loss(
            format!("vent:{}", vent.region),
            fs_qty::Area::new(vent.area.value),
            density,
        )
        .map_err(|error| {
            SolveRefusal::staged(
                "cli-solve-flow-network-vent",
                stage,
                format!("vent `{}` refused: {error}", vent.region),
                "declare a positive finite vent area",
            )
        })?;
        work.charge(DERIVATION_ITEM_WORK_BYTES)
            .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
        units = units.saturating_add(1);
        work.checkpoint(phase, None, units)
            .map_err(|_| cancelled())?;
        branches.push(fs_airflow::LossNetwork::Element(element));
    }
    if branches.is_empty() {
        return Err(SolveRefusal::staged(
            "cli-solve-flow-network-no-vents",
            stage,
            "the cooling section declares no vents".to_string(),
            "declare at least one vent area; the stage never invents flow paths",
        ));
    }
    let primary = if branches.len() == 1 {
        branches.pop().expect("one branch")
    } else {
        fs_airflow::LossNetwork::parallel(branches).map_err(|error| {
            SolveRefusal::staged(
                "cli-solve-flow-network-network",
                stage,
                format!("vent network composition refused: {error}"),
                "report this; validated vents cannot fail parallel composition",
            )
        })?
    };
    let leakage_element = if leakage.area.dims != fs_project::spec::dims::AREA {
        return Err(SolveRefusal::staged(
            "cli-solve-flow-network-leakage-units",
            stage,
            format!(
                "leakage area carries dims {}",
                leakage.area.dims.unit_string()
            ),
            "the leakage area must carry m^2 dimensions",
        ));
    } else {
        fs_airflow::sharp_edged_orifice_loss(
            "leakage",
            fs_qty::Area::new(leakage.area.value),
            density,
        )
        .map_err(|error| {
            SolveRefusal::staged(
                "cli-solve-flow-network-leakage",
                stage,
                format!("leakage lowering refused: {error}"),
                "declare a positive finite leakage area",
            )
        })?
    };
    let network = fs_airflow::EnclosureNetwork::new(
        primary,
        fs_airflow::LeakageElement::new(leakage_element),
    );
    units = units.saturating_add(1);
    work.checkpoint(phase, None, units)
        .map_err(|_| cancelled())?;

    let operating =
        fs_airflow::solve_operating_point(&lowered.system_bank, &network).map_err(|error| {
            SolveRefusal::staged(
                "cli-solve-flow-network-solve",
                stage,
                format!("the interval-certified operating-point solve refused: {error}"),
                "check fan domains against the network's resistance, or revisit the declaration",
            )
        })?;
    work.charge(DERIVATION_ITEM_WORK_BYTES)
        .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    units = units.saturating_add(1);
    work.checkpoint(phase, None, units)
        .map_err(|_| cancelled())?;

    let flow = operating.nominal_root.flow;
    let pressure_lo = operating.pressure.numerical.lo;
    let pressure_hi = operating.pressure.numerical.hi;
    let receipt = format!(
        "{{\"schema\":{},\"run\":{},\"stage\":{},\"declaration\":{},\
         \"composite\":{},\"density_estimate\":{},\"vent_count\":{},\
         \"operating_point\":{{\"flow_lo\":{},\"flow_hi\":{},\"flow_mid\":{},\
         \"pressure_lo\":{},\"pressure_hi\":{}}},\"leakage_fraction\":{},\
         \"authority\":{},\"no_claim\":{}}}",
        json_string(FLOW_NETWORK_RECEIPT_SCHEMA),
        json_string(&run.to_hex()),
        json_string(stage.name()),
        json_string(&lowered.declaration_identity),
        json_string(&lowered.system_bank.curve().source().identifier),
        json_string(&format!("ideal-gas:{air_density}")),
        cooling.vents.len(),
        json_string(&flow.lo().to_string()),
        json_string(&flow.hi().to_string()),
        json_string(&flow.midpoint().to_string()),
        json_string(&pressure_lo.to_string()),
        json_string(&pressure_hi.to_string()),
        json_string(&operating.leakage_fraction.to_string()),
        json_string(FLOW_NETWORK_AUTHORITY),
        json_string(FLOW_NETWORK_NO_CLAIM),
    );
    work.charge(u64::try_from(receipt.len()).map_err(|_| {
        invocation_work_refusal(
            Some(run),
            Some(stage),
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?)
    .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    work.checkpoint(phase, None, u64::MAX)
        .map_err(|_| cancelled())?;
    Ok((
        receipt,
        Some(FlowNetworkHandoff {
            operating,
            air_density_kg_m3: air_density,
        }),
    ))
}

fn qoi_error(code: &'static str, what: impl Into<String>, fix: impl Into<String>) -> SolveRefusal {
    SolveRefusal::staged(code, SolveStage::Qoi, what, fix)
}

#[derive(Debug, PartialEq, Eq)]
enum QoiRegionTraceError {
    Cancelled { completed_units: u64 },
    UnitCountOverflow,
}

fn trace_qoi_region_vertices(
    element_regions: &[u32],
    tets: &[[u32; 4]],
    vertex_count: usize,
    region_id: u32,
    work: EvidenceWork<'_>,
) -> Result<(Vec<usize>, u64), QoiRegionTraceError> {
    let mut completed_units = 0_u64;
    let mut selected_vertices = vec![false; vertex_count];
    for (labels, tets) in element_regions
        .chunks(QOI_REGION_POLL_ITEMS)
        .zip(tets.chunks(QOI_REGION_POLL_ITEMS))
    {
        work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_units)
            .map_err(|_| QoiRegionTraceError::Cancelled { completed_units })?;
        for (&label, tet) in labels.iter().zip(tets) {
            if label == region_id {
                for &vertex in tet {
                    selected_vertices[vertex as usize] = true;
                }
            }
        }
        completed_units = completed_units
            .checked_add(
                u64::try_from(labels.len()).map_err(|_| QoiRegionTraceError::UnitCountOverflow)?,
            )
            .ok_or(QoiRegionTraceError::UnitCountOverflow)?;
        work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_units)
            .map_err(|_| QoiRegionTraceError::Cancelled { completed_units })?;
    }

    let mut vertices = Vec::new();
    for (chunk_index, selected) in selected_vertices.chunks(QOI_REGION_POLL_ITEMS).enumerate() {
        work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_units)
            .map_err(|_| QoiRegionTraceError::Cancelled { completed_units })?;
        let base = chunk_index.saturating_mul(QOI_REGION_POLL_ITEMS);
        vertices.extend(
            selected
                .iter()
                .enumerate()
                .filter_map(|(offset, &is_selected)| is_selected.then_some(base + offset)),
        );
        completed_units = completed_units
            .checked_add(
                u64::try_from(selected.len())
                    .map_err(|_| QoiRegionTraceError::UnitCountOverflow)?,
            )
            .ok_or(QoiRegionTraceError::UnitCountOverflow)?;
        work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_units)
            .map_err(|_| QoiRegionTraceError::Cancelled { completed_units })?;
    }
    Ok((vertices, completed_units))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn qoi_receipt(
    spec: &ProjectSpec,
    context: &StageContext,
    state: &SolveDriverState,
    run: SolveRunId,
    project_hash: ContentHash,
    work: EvidenceWork<'_>,
    resume: bool,
) -> Result<QoiStageProduct, SolveRefusal> {
    let cancelled = || {
        if resume {
            cancelled_resume_refusal(run)
        } else {
            cancelled_fresh_refusal(run, Some(SolveStage::Qoi))
        }
    };
    work.checkpoint(SolveEvidencePhase::QoiExtraction, None, 0)
        .map_err(|_| cancelled())?;

    let inputs = context.qoi_inputs.as_ref().ok_or_else(|| {
        qoi_error(
            "cli-solve-qoi-no-conduction-inputs",
            "the QoI stage has no attested native conduction mesh and solution",
            "resume from or rerun the real conduction producer before extracting QoIs",
        )
    })?;
    if inputs.element_regions.len() != inputs.mesh.element_count() {
        return Err(qoi_error(
            "cli-solve-qoi-region-map",
            format!(
                "the conduction handoff carries {} element labels for {} elements",
                inputs.element_regions.len(),
                inputs.mesh.element_count()
            ),
            "report the inconsistent conduction-to-QoI handoff",
        ));
    }

    let outputs = spec.outputs.as_deref().unwrap_or(&[]);
    let requested = outputs
        .iter()
        .filter(|output| {
            output.kind == "scalar"
                && QoiSemanticId::parse(&output.name) == Some(QoiSemanticId::JunctionMaximum)
        })
        .collect::<Vec<_>>();
    if requested.len() != 1 {
        return Err(qoi_error(
            "cli-solve-qoi-output",
            format!(
                "the request-selective producer requires exactly one scalar temperature-maximum output, found {}",
                requested.len()
            ),
            "declare one scalar `temperature-max` output; other QoI families need their own authoritative declarations",
        ));
    }
    // Additional scalars ride beside the decision QoI with their own budgets;
    // requirements stay on the temperature maximum.
    let requested_family = |family: QoiSemanticId| {
        outputs.iter().any(|output| {
            output.kind == "scalar" && QoiSemanticId::parse(&output.name) == Some(family)
        })
    };
    let pressure_drop_requested = requested_family(QoiSemanticId::PressureDrop);
    let fan_power_requested = requested_family(QoiSemanticId::FanPower);
    if let Some(unsupported) = outputs.iter().find(|output| {
        output.kind == "scalar"
            && !matches!(
                QoiSemanticId::parse(&output.name),
                Some(
                    QoiSemanticId::JunctionMaximum
                        | QoiSemanticId::PressureDrop
                        | QoiSemanticId::FanPower
                        | QoiSemanticId::SurfaceMeanTemperature
                        | QoiSemanticId::SurfaceTemperatureSpread
                        | QoiSemanticId::SurfaceTemperatureStdDev
                )
            )
    }) {
        return Err(qoi_error(
            "cli-solve-qoi-unsupported-output",
            format!(
                "scalar output `{}` is not supported by the request-selective temperature-maximum producer",
                unsupported.name
            ),
            "remove the unsupported scalar or supply its missing declarations through its owning producer",
        ));
    }

    let requirements = spec.requirements.as_deref().unwrap_or(&[]);
    let matched = requirements
        .iter()
        .filter(|requirement| {
            QoiSemanticId::parse(&requirement.qoi) == Some(QoiSemanticId::JunctionMaximum)
        })
        .collect::<Vec<_>>();
    if matched.len() != 1 {
        return Err(qoi_error(
            "cli-solve-qoi-requirement",
            format!(
                "the request-selective producer requires exactly one temperature-maximum limit, found {}",
                matched.len()
            ),
            "declare one sourced at-most temperature-maximum ThermalLimit",
        ));
    }
    if matched.len() != requirements.len() {
        let unsupported = requirements
            .iter()
            .find(|requirement| {
                QoiSemanticId::parse(&requirement.qoi) != Some(QoiSemanticId::JunctionMaximum)
            })
            .expect("a requirement outside the singleton matched set exists");
        return Err(qoi_error(
            "cli-solve-qoi-unsupported-requirement",
            format!(
                "ThermalLimit `{}` is not evaluated by the request-selective temperature-maximum producer",
                unsupported.qoi
            ),
            "remove the unsupported limit or keep the QoI stage unavailable until its authoritative producer is wired",
        ));
    }
    let requirement = matched[0];
    if requirement.direction != RequirementDirection::AtMost {
        return Err(qoi_error(
            "cli-solve-qoi-requirement-direction",
            "temperature maximum currently supports only an at-most ThermalLimit",
            "declare an at-most effective temperature limit or use a producer for the requested direction",
        ));
    }
    if requirement.limit.dims != fs_project::spec::dims::TEMPERATURE
        || requirement.margin.dims != fs_project::spec::dims::TEMPERATURE
    {
        return Err(qoi_error(
            "cli-solve-qoi-requirement-units",
            format!(
                "temperature limit/margin carry dimensions `{}` and `{}` rather than kelvin",
                requirement.limit.dims.unit_string(),
                requirement.margin.dims.unit_string()
            ),
            "declare both the effective temperature limit and required margin with kelvin dimensions",
        ));
    }
    let region_id = *inputs.region_ids.get(&requirement.region).ok_or_else(|| {
        qoi_error(
            "cli-solve-qoi-region-unbound",
            format!(
                "ThermalLimit region `{}` is not a seeded conduction region",
                requirement.region
            ),
            "bind the limit to one exact declared conduction region",
        )
    })?;

    let memory_limit = spec
        .budgets
        .as_ref()
        .map(|budget| usize::try_from(budget.memory_bytes).unwrap_or(usize::MAX))
        .unwrap_or(QoiExecutionLimits::default().max_memory_bytes);
    let vertex_count = inputs.mesh.vertex_count();
    let element_count = inputs.mesh.element_count();
    let extractor_memory = vertex_count
        .saturating_mul(core::mem::size_of::<f64>())
        .saturating_add(element_count.saturating_mul(4 * core::mem::size_of::<usize>()))
        .saturating_add(1024);
    let region_trace_memory =
        vertex_count.saturating_mul(core::mem::size_of::<usize>().saturating_add(1));
    let estimated_memory = extractor_memory.saturating_add(region_trace_memory);
    if estimated_memory > memory_limit {
        return Err(qoi_error(
            "cli-solve-qoi-memory-limit",
            format!(
                "temperature-maximum extraction needs an estimated {estimated_memory} bytes, above the admitted {memory_limit}-byte memory budget"
            ),
            "raise the declared memory budget or reduce the retained conduction mesh",
        ));
    }
    let limits = QoiExecutionLimits {
        max_elements: element_count,
        max_vertices: vertex_count,
        max_queries: 1,
        max_memory_bytes: memory_limit,
    };
    let (vertices, mut completed_qoi_units) = trace_qoi_region_vertices(
        &inputs.element_regions,
        &inputs.mesh.complex().tets,
        vertex_count,
        region_id,
        work,
    )
    .map_err(|error| match error {
        QoiRegionTraceError::Cancelled { .. } => cancelled(),
        QoiRegionTraceError::UnitCountOverflow => qoi_error(
            "cli-solve-qoi-work-overflow",
            "the QoI region trace exceeded the representable completed-work count",
            "reduce the admitted conduction mesh or report the platform-size defect",
        ),
    })?;
    work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_qoi_units)
        .map_err(|_| cancelled())?;
    let junction =
        JunctionRegion::try_new(requirement.region.clone(), vertices).map_err(|error| {
            qoi_error(
                "cli-solve-qoi-region-unbound",
                format!(
                    "ThermalLimit region `{}` has no valid region-owned vertex trace: {error}",
                    requirement.region
                ),
                "repair the declared region seed and audited volumetric mesh",
            )
        })?;
    completed_qoi_units = completed_qoi_units.saturating_add(1);
    work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_qoi_units)
        .map_err(|_| cancelled())?;

    let conduction_receipt = state
        .completed
        .get(SolveStage::Conduction.ordinal() as usize)
        .filter(|completed| completed.ordinal == SolveStage::Conduction.ordinal())
        .map(|completed| completed.receipt)
        .ok_or_else(|| {
            qoi_error(
                "cli-solve-qoi-lineage",
                "the QoI stage has no completed conduction receipt",
                "rerun the ordered producer prefix",
            )
        })?;

    // The conduction stage's h-ladder, when it reached an OBSERVED order, is
    // the retained authority for the Discretization term: the receipt cites
    // the conduction receipt that carries the rungs and the estimate, and
    // fs-airflow's extractor binds the term's provenance to it. Any other
    // ladder outcome leaves the term NO-DATA with its reason in that receipt.
    let discretization = inputs
        .discretization
        .map(|ladder| {
            DiscretizationReceipt::try_new(
                ladder.half_width_k,
                fs_airflow::SourceProvenance::new(
                    match ladder.status {
                        "observed-order" => format!(
                            "Richardson extrapolation over the conduction stage's uniform h-ladder: observed order {:.4} over {} rungs, refinement ratio 2, safety factor 1.25 (Roache grid convergence index; ASME V&V 20-2009 section 2-4)",
                            ladder.order.unwrap_or(f64::NAN),
                            ladder.rungs
                        ),
                        "transient-space-time" => format!(
                            "additive space-time estimate for the final temperature maximum: spatial Richardson/GCI at the common fine time grid (observed order {:.4}, {} spatial rungs, ratio 2, safety factor 1.25), plus the final mesh's coarse/fine backward-Euler estimate (assumed temporal order one, safety factor 1.25); no continuum or continuous-time maximum bound",
                            ladder.order.unwrap_or(f64::NAN), ladder.rungs
                        ),
                        "adaptive-enrichment" => format!(
                            "goal-oriented adaptive refinement met its tolerance after {} solved meshes; half-width = 2 x the larger of the dual-weighted estimate and the measured change against the published mesh's uniform ratio-2 enrichment (Richardson at an ASSUMED pointwise order >= 1)",
                            ladder.rungs
                        ),
                        peak_limit::STATUS => "guaranteed range of the hottest point, proven on one of the solved meshes: equilibrated fluxes bound the energy error, and averaging balls on the heated surface turn it into a pointwise limit".to_string(),
                        "converged-exactly" => format!(
                            "the last three of {} uniform h-ladder rungs agree bit-for-bit",
                            ladder.rungs
                        ),
                        _ => format!(
                            "Eça & Hoekstra (J. Comput. Phys. 262, 2014) data-range fallback over the conduction stage's uniform h-ladder: 3 x the QoI range over {} rungs, refinement ratio 2 (no observable order)",
                            ladder.rungs
                        ),
                    },
                    format!("solve-conduction-receipt:{}", conduction_receipt.to_hex()),
                ),
            )
            .map_err(|error| {
                qoi_error(
                    "cli-solve-qoi-discretization-receipt",
                    format!("the ladder's discretization half-width was refused: {error}"),
                    "report the driver defect; an observed-order estimate is finite and non-negative by construction",
                )
            })
        })
        .transpose()?;
    let term_receipts = propagation_term_receipts(
        inputs.propagation.as_ref(),
        inputs.roundoff.as_ref(),
        inputs.solver_algebraic.as_ref(),
        conduction_receipt,
    )?;
    let query = OutputQuery::scalar_with_region(&requested[0].name, &requirement.region);
    let severity = match requirement.severity {
        RequirementSeverity::ReliabilityDerating => "reliability-derating",
        RequirementSeverity::DamageLimit => "damage-limit",
        RequirementSeverity::SafetyCritical => "safety-critical",
    };
    let requirement_id = format!(
        "{{\"qoi\":{},\"class\":{},\"region\":{},\"severity\":{},\"source\":{{\"kind\":{},\"document\":{},\"version\":{},\"locator\":{}}},\"safety_factor_source\":{{\"kind\":{},\"document\":{},\"version\":{},\"locator\":{}}}}}",
        json_string(&requirement.qoi),
        json_string(&requirement.class),
        json_string(&requirement.region),
        json_string(severity),
        json_string(requirement.source.kind.slug()),
        json_string(&requirement.source.document),
        json_string(&requirement.source.version),
        json_string(&requirement.source.locator),
        json_string(requirement.safety_factor.source.kind.slug()),
        json_string(&requirement.safety_factor.source.document),
        json_string(&requirement.safety_factor.source.version),
        json_string(&requirement.safety_factor.source.locator),
    );
    let requirement_spec = ThermalLimitSpec::try_new(
        requirement_id,
        QoiSemanticId::JunctionMaximum,
        requirement.region.clone(),
        requirement.limit.value,
        requirement.margin.value,
        requirement.safety_factor.factor,
        requirement.source.version.clone(),
    )
    .map_err(|error| {
        qoi_error(
            "cli-solve-qoi-requirement",
            format!("the admitted ThermalLimit did not lower: {error}"),
            "repair the sourced effective limit, margin, or safety-factor authority",
        )
    })?;

    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let ((extracted, composed), completed_qoi_units) = pool.scope(|arena| {
        let cx = fs_exec::Cx::new(
            work.gate,
            arena,
            fs_exec::StreamKey {
                seed: spec.seeds.as_ref().map_or(0, |seeds| seeds.root),
                kernel_id: 0x66_73_71_6f_69_6d_61_78,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_qoi_units)
            .map_err(|_| cancelled())?;
        let extracted = extract_registered_junction_maximum_with_terms(
            &[query],
            &inputs.mesh,
            &inputs.solution,
            &junction,
            discretization.as_ref(),
            &term_receipts,
            inputs.solution_artifact,
            limits,
            &cx,
        )
        .map_err(|error| match error {
            fs_airflow::registered_qoi::RegisteredQoiError::Cancelled => cancelled(),
            other => qoi_error(
                "cli-solve-qoi-extraction",
                format!("temperature-maximum extraction refused: {other}"),
                "repair the solved field, declared region, or QoI resource envelope",
            ),
        })?;
        let completed_after_extraction = completed_qoi_units.saturating_add(1);
        work.checkpoint(
            SolveEvidencePhase::QoiExtraction,
            None,
            completed_after_extraction,
        )
        .map_err(|_| cancelled())?;
        let composed = compose_thermal_limits(&extracted.rows, &[requirement_spec], false, &cx)
            .map_err(|error| match error {
                fs_airflow::requirement_composition::RequirementCompositionError::Cancelled => {
                    cancelled()
                }
                other => qoi_error(
                    "cli-solve-qoi-composition",
                    format!("thermal requirement composition refused: {other}"),
                    "repair the exact QoI-to-requirement binding",
                ),
            })?;
        let completed_after_composition = completed_after_extraction.saturating_add(1);
        work.checkpoint(
            SolveEvidencePhase::QoiExtraction,
            None,
            completed_after_composition,
        )
        .map_err(|_| cancelled())?;
        Ok::<_, SolveRefusal>(((extracted, composed), completed_after_composition))
    })?;
    work.checkpoint(SolveEvidencePhase::QoiExtraction, None, completed_qoi_units)
        .map_err(|_| cancelled())?;

    let row = extracted.rows.first().expect("one requested row");
    let evaluation = composed.evaluations.first().expect("one requirement");
    if row.color != ColorRank::Estimated
        || evaluation.witness.weakest_color != ColorRank::Estimated
        || (evaluation.outcome != ComplianceOutcome::Indeterminate
            && evaluation.outcome != ComplianceOutcome::Satisfied
            && evaluation.outcome != ComplianceOutcome::Violated)
    {
        return Err(qoi_error(
            "cli-solve-qoi-authority",
            format!(
                "the estimate-only producer unexpectedly yielded row color {:?}, verdict color {:?}, and outcome {}",
                row.color, evaluation.witness.weakest_color, evaluation.outcome
            ),
            "do not promote this producer without the separately admitted evidence path",
        ));
    }
    let scalar_requirement = fs_evidence::uncertainty::ScalarRequirement::try_new(
        &evaluation.identity_hash.to_hex(),
        row.uncertainty.qoi(),
        row.uncertainty.unit(),
        fs_evidence::uncertainty::RequirementRelation::AtMost,
        evaluation.effective_limit - evaluation.required_margin,
        fs_evidence::uncertainty::UncertaintyArtifactRef::new(
            "thermal-requirement",
            evaluation.identity_hash,
        )
        .expect("non-empty role"),
    )
    .map_err(|error| {
        qoi_error(
            "cli-solve-qoi-requirement",
            format!("scalar requirement admission refused: {error}"),
            "repair the declared thermal limit and required margin",
        )
    })?;
    let compliance_verdict = row
        .uncertainty
        .assess_requirement(row.value, &scalar_requirement, &[])
        .map_err(|error| {
            qoi_error(
                "cli-solve-qoi-compliance",
                format!("tri-state compliance assessment refused: {error}"),
                "repair the engineering uncertainty budget or requirement units",
            )
        })?;
    let _attribution = row
        .uncertainty
        .attribute_requirement(row.value, &scalar_requirement, &[])
        .map_err(|error| {
            qoi_error(
                "cli-solve-qoi-attribution",
                format!("uncertainty attribution refused: {error}"),
                "repair the engineering uncertainty budget or requirement units",
            )
        })?;
    let voi_cost_ctx = crate::voi_settle::RunCostContext::Cooling {
        base_tets: inputs.mesh.complex().tets.len().max(1),
        fidelity: spec
            .solver
            .as_ref()
            .map_or_else(|| "auto".to_string(), |s| s.fidelity.clone()),
        tolerance_rel: spec.solver.as_ref().map_or(1e-6, |s| s.tolerance_rel),
        file_wall_budget_s: spec
            .budgets
            .as_ref()
            .map_or(60.0, |b| b.solve_time.value),
        file_memory_bytes: spec
            .budgets
            .as_ref()
            .map_or(64 * 1024 * 1024, |b| b.memory_bytes),
        is_transient: transient::requested(spec),
        roundoff_supported: !transient::requested(spec),
    };
    let voi_candidates =
        crate::voi_settle::build_voi_candidates(&compliance_verdict, &voi_cost_ctx, None);
    let _voi_recommendations =
        fs_voi::recommend_unknown_resolutions(&compliance_verdict, &voi_candidates);
    let mut terms = Vec::with_capacity(EngineeringUncertaintyKind::ALL.len());
    let mut measured_terms = 0usize;
    let kelvin = |name: &str, value: f64| {
        canonical_f64(value).ok_or_else(|| {
            qoi_error(
                "cli-solve-qoi-nonfinite",
                format!("budget field `{name}` is non-finite ({value})"),
                "report the lower-layer budget defect",
            )
        })
    };
    for kind in EngineeringUncertaintyKind::ALL {
        let term = row.uncertainty.term(kind);
        match (term.value(), inputs.discretization) {
            (TermValue::Unknown { reason }, _) => terms.push(format!(
                "{{\"kind\":{},\"state\":\"no-data\",\"reason\":{},\"owner\":{},\"source\":{}}}",
                json_string(kind.name()),
                json_string(reason),
                json_string(term.provenance().role()),
                json_string(&term.provenance().digest().to_hex()),
            )),
            // The Discretization half-width from the ladder's receipt
            (TermValue::IntervalBound { lower, upper }, Some(ladder))
                if kind == EngineeringUncertaintyKind::Discretization
                    && term.provenance().role() == "thermal-qoi-discretization-receipt" =>
            {
                measured_terms += 1;
                let (method, factor) = match ladder.status {
                    "observed-order" => ("richardson-gci", LADDER_SAFETY_FACTOR),
                    "transient-space-time" => ("spatial-gci-plus-temporal-order-one", 1.0),
                    "adaptive-enrichment" => {
                        ("adaptive-enrichment-order-one", ADAPTIVE_ORDER_ONE_FACTOR)
                    }
                    "converged-exactly" => ("bitwise-agreement", 0.0),
                    peak_limit::STATUS => ("equilibrated-flux-point-bound", 1.0),
                    _ => ("eca-hoekstra-data-range", LADDER_DATA_RANGE_FACTOR),
                };
                let order = match ladder.order {
                    Some(order) => kelvin("discretization.order", order)?,
                    None => "null".to_string(),
                };
                terms.push(format!(
                    "{{\"kind\":{},\"state\":\"interval\",\"lower_kelvin\":{},\"upper_kelvin\":{},\
                     \"owner\":{},\"source\":{},\"derivation\":{{\"method\":{},\"ladder_status\":{},\
                     \"order\":{},\"rungs\":{},\"refinement_ratio\":{},\"safety_factor\":{},\
                     \"conduction_receipt\":{}}}}}",
                    json_string(kind.name()),
                    kelvin("discretization.lower", *lower)?,
                    kelvin("discretization.upper", *upper)?,
                    json_string(term.provenance().role()),
                    json_string(&term.provenance().digest().to_hex()),
                    json_string(method),
                    json_string(ladder.status),
                    order,
                    ladder.rungs,
                    // One mesh is not refined.
                    if ladder.status == peak_limit::STATUS { "null".to_string() }
                    else { kelvin("discretization.refinement_ratio", LADDER_REFINEMENT_RATIO)? },
                    kelvin("discretization.safety_factor", factor)?,
                    json_string(&conduction_receipt.to_hex()),
                ));
            }
            // Any other measured interval term (boundary, model form, solver).
            (TermValue::IntervalBound { lower, upper }, _) => {
                measured_terms += 1;
                let citation = term_receipts
                    .iter()
                    .find(|receipt| receipt.kind() == kind)
                    .map_or("", |receipt| receipt.source().citation.as_str());
                terms.push(format!(
                    "{{\"kind\":{},\"state\":\"interval\",\"lower_kelvin\":{},\"upper_kelvin\":{},\
                     \"owner\":{},\"source\":{},\"derivation\":{{\"method\":{}}}}}",
                    json_string(kind.name()),
                    kelvin(&format!("{}.lower", kind.name()), *lower)?,
                    kelvin(&format!("{}.upper", kind.name()), *upper)?,
                    json_string(term.provenance().role()),
                    json_string(&term.provenance().digest().to_hex()),
                    json_string(citation),
                ));
            }
            (TermValue::Negligible { justification }, _) => {
                measured_terms += 1;
                terms.push(format!(
                    "{{\"kind\":{},\"state\":\"negligible\",\"value\":0.0,\"reason\":{},\
                     \"owner\":{},\"source\":{}}}",
                    json_string(kind.name()),
                    json_string(justification),
                    json_string(term.provenance().role()),
                    json_string(&term.provenance().digest().to_hex()),
                ));
            }
            // Non-exhaustive fallback for other term representations
            _ => terms.push(format!(
                "{{\"kind\":{},\"state\":\"no-data\",\"reason\":{},\"owner\":{},\"source\":{}}}",
                json_string(kind.name()),
                json_string("unsupported-term-variant"),
                json_string(term.provenance().role()),
                json_string(&term.provenance().digest().to_hex()),
            )),
        }
    }
    let no_data_terms = terms.len() - measured_terms;
    let mut no_claim = if measured_terms == 0 {
        "all eight engineering uncertainty terms are explicit NO-DATA; this receipt makes no binary compliance, DWR, validation, measurement, package, promotion, or conjugate-exchange claim".to_string()
    } else if no_data_terms == 0 {
        "all eight engineering uncertainty terms carry Estimated evidence (see each term's derivation and the conduction receipt); the verdict is an Estimated decision, not a certificate".to_string()
    } else {
        format!(
            "{no_data_terms} of eight engineering uncertainty terms are explicit NO-DATA, so no binary compliance is claimed; measured terms are Estimated: discretization uses the retained mesh study, declared inputs use interval-vertex re-solves, and solver error uses the published linear system's outward maximum enclosure when available or an explicitly named tolerance comparison (see each derivation); measurement is negligible because no observation data enter; no validation, package, promotion, or conjugate-exchange claim"
        )
    };
    if transient::requested(spec) {
        no_claim.push_str(" Thermal outputs and the nominal requirement margin describe the declared final time only; no maximum over the continuous trajectory is claimed. The separately retained time-step comparison does not measure spatial error or complete the Discretization term.");
    }
    let nominal = canonical_f64(row.value).ok_or_else(|| {
        qoi_error(
            "cli-solve-qoi-nonfinite",
            "the extracted temperature maximum is non-finite",
            "report the lower-layer extraction defect",
        )
    })?;
    let limit = canonical_f64(evaluation.effective_limit).expect("admitted finite limit");
    let required_margin =
        canonical_f64(evaluation.required_margin).expect("admitted finite margin");
    let nominal_margin = canonical_f64(evaluation.achieved_margin).ok_or_else(|| {
        qoi_error(
            "cli-solve-qoi-nonfinite",
            "the nominal thermal margin is non-finite",
            "repair the effective limit and extracted temperature",
        )
    })?;
    let witness = evaluation
        .witness
        .primary_vertex
        .expect("junction maximum has a witness");
    let radiation_sensitivity = inputs
        .radiation_sensitivity
        .as_ref()
        .map(radiation::RadiationSensitivity::json)
        .transpose()?
        .unwrap_or_else(|| "null".to_string());
    // The receipt states the composition's actual outcome and budget total;
    // both were once hard-coded, which became false as soon as every term was
    // measured.
    let budget_total = match row.uncertainty.total() {
        BudgetTotal::Bounded {
            conservative_half_width,
        } => kelvin("budget conservative half-width", conservative_half_width)?,
        _ => json_string("unknown"),
    };
    // The pressure drop is the flow-network stage's certified operating
    // pressure as fs-airflow's registered QoI: same value and evidence, with
    // the pressure interval as its boundary-conditions term.
    let mut additional_rows = String::new();
    let mut push_row = |name: &str,
                        region: Option<&str>,
                        semantic: QoiSemanticId,
                        value: f64,
                        numerical: &fs_evidence::NumericalCertificate,
                        model: &fs_evidence::ModelEvidence,
                        identity: ContentHash,
                        source: &str|
     -> Result<(), SolveRefusal> {
        let color = fs_evidence::color_of(numerical, model).rank();
        if color != ColorRank::Estimated {
            return Err(qoi_error(
                "cli-solve-qoi-authority",
                format!("`{name}` unexpectedly carries colour {color:?}"),
                "do not promote this producer without the separately admitted evidence path",
            ));
        }
        let finite = |field: &str, value: f64| {
            canonical_f64(value).ok_or_else(|| {
                qoi_error(
                    "cli-solve-qoi-nonfinite",
                    format!("`{name}` field `{field}` is non-finite ({value})"),
                    "report the operating-point evidence defect",
                )
            })
        };
        let _ = write!(
            additional_rows,
            ",{{\"name\":{},\"semantic\":{},\"region\":{},\"value\":{},\"unit\":{},\
             \"color\":\"estimated\",\"identity\":{},\"interval\":{},\"source\":{}}}",
            json_string(name),
            json_string(semantic.as_str()),
            region.map_or_else(|| "null".to_string(), json_string),
            finite("value", value)?,
            json_string(semantic.units()),
            json_string(&identity.to_hex()),
            // An estimate without a numerical bound carries (-inf, inf):
            // stated as no interval, never refused and never invented.
            if numerical.lo.is_finite() && numerical.hi.is_finite() {
                format!(
                    "[{},{}]",
                    finite("lo", numerical.lo)?,
                    finite("hi", numerical.hi)?
                )
            } else {
                "null".to_string()
            },
            json_string(source),
        );
        Ok(())
    };
    let air_network = |name: &str| {
        context.flow_network.as_ref().ok_or_else(|| {
            qoi_error(
                "cli-solve-qoi-no-air-network",
                format!("a `{name}` output is declared but the project declares no air network"),
                "declare the fan system, vents and leakage, or remove the output",
            )
        })
    };
    if pressure_drop_requested {
        let handoff = air_network("pressure-drop")?;
        let qoi =
            fs_airflow::qoi::extract_pressure_drop_qoi(&handoff.operating).map_err(|error| {
                qoi_error(
                    "cli-solve-qoi-pressure-drop",
                    format!("pressure-drop extraction refused: {error}"),
                    "report the operating-point evidence defect",
                )
            })?;
        push_row(
            "pressure-drop",
            None,
            QoiSemanticId::PressureDrop,
            qoi.evidence.value.value(),
            &qoi.evidence.numerical,
            &qoi.evidence.model,
            qoi.uncertainty.content_id(),
            "flow-network operating pressure (certified interval)",
        )?;
    }
    if fan_power_requested {
        let handoff = air_network("fan-power")?;
        let efficiency = spec
            .cooling
            .as_ref()
            .and_then(|cooling| cooling.fan_efficiency.as_ref())
            .ok_or_else(|| {
                qoi_error(
                    "cli-solve-qoi-fan-power-no-efficiency",
                    "a `fan-power` output is declared but the cooling section cites no fan efficiency",
                    "declare a sourced `(fan-efficiency :static ...)` or `(fan-efficiency :total ... :outlet-area-per-fan ...)` under cooling",
                )
            })?;
        let system = spec
            .cooling
            .as_ref()
            .and_then(|cooling| cooling.fan_system.as_ref())
            .ok_or_else(|| {
                qoi_error(
                    "cli-solve-qoi-fan-power-no-system",
                    "fan-power needs the original fan-system declaration",
                    "retain the fan-system used by the flow-network solve",
                )
            })?;
        let power_spec = fs_project::fansystem::lower_fan_power(
            efficiency,
            system,
            fs_qty::Density::new(handoff.air_density_kg_m3),
        )
        .map_err(|error| qoi_error(error.code, error.detail, &error.hint))?;
        let fan_spec = fs_airflow::qoi::extract_fan_power_qoi(&handoff.operating, &power_spec)
            .map_err(|error| {
                qoi_error(
                    "cli-solve-qoi-fan-power",
                    format!("fan-power extraction refused: {error}"),
                    "declare an efficiency interval inside (0, 1] and a valid operating point",
                )
            })?;
        push_row(
            "fan-power",
            None,
            QoiSemanticId::FanPower,
            fan_spec.evidence.value.value(),
            &fan_spec.evidence.numerical,
            &fan_spec.evidence.model,
            fan_spec.uncertainty.content_id(),
            "mechanical shaft input over the operating envelope and cited static/total efficiency; total basis includes original outlet kinetic power, electrical drive losses are not included",
        )?;
    }
    // Surface family: each requested output names a declared surface whose
    // exterior faces the conduction stage located on the published mesh.
    let mut surface_rows = 0usize;
    for output in outputs.iter().filter(|output| output.kind == "scalar") {
        let semantic = match QoiSemanticId::parse(&output.name) {
            Some(
                family @ (QoiSemanticId::SurfaceMeanTemperature
                | QoiSemanticId::SurfaceTemperatureSpread
                | QoiSemanticId::SurfaceTemperatureStdDev),
            ) => family,
            _ => continue,
        };
        let region = output.region.as_deref().ok_or_else(|| {
            qoi_error(
                "cli-solve-qoi-surface-region",
                format!("surface output `{}` names no `:region`", output.name),
                "name the declared `(surface ...)` the family is taken over",
            )
        })?;
        let slots = inputs
            .surface_slots
            .get(region)
            .filter(|slots| !slots.is_empty())
            .ok_or_else(|| {
                qoi_error(
                    "cli-solve-qoi-surface-region",
                    format!("surface `{region}` has no exterior face on the published mesh"),
                    "select a nonempty exterior patch for the surface's assignment",
                )
            })?;
        let surface = fs_airflow::qoi::SurfaceRegion::try_new(region, slots.clone())
            .and_then(|surface| {
                fs_airflow::qoi::extract_surface_uniformity(
                    &inputs.mesh,
                    &inputs.solution,
                    &surface,
                )
            })
            .map_err(|error| {
                qoi_error(
                    "cli-solve-qoi-surface",
                    format!("surface QoI `{}` refused: {error}", output.name),
                    "report the conduction-to-QoI handoff defect",
                )
            })?;
        let (record, source) = match semantic {
            QoiSemanticId::SurfaceMeanTemperature => (
                &surface.mean_temperature,
                "exact P1 face-integral area mean over the declared surface",
            ),
            QoiSemanticId::SurfaceTemperatureSpread => (
                &surface.spread,
                "maximum minus minimum surface-vertex temperature",
            ),
            _ => (
                &surface.face_mean_standard_deviation,
                "area-weighted standard deviation of face-mean temperatures",
            ),
        };
        push_row(
            &output.name,
            Some(region),
            semantic,
            record.evidence.value.value(),
            &record.evidence.numerical,
            &record.evidence.model,
            record.uncertainty.content_id(),
            source,
        )?;
        surface_rows += 1;
    }
    let receipt = format!(
        "{{\"schema\":{},\"run\":{},\"stage\":\"qoi\",\"qoi\":[{{\"name\":{},\"semantic\":{},\"region\":{},\"value\":{},\"unit\":\"kelvin\",\"witness_vertex\":{},\"color\":\"estimated\",\"identity\":{}}}{}],\"requirements\":[{{\"id\":{},\"effective_limit_kelvin\":{},\"required_margin_kelvin\":{},\"nominal_margin_kelvin\":{},\"outcome\":{},\"identity\":{}}}],\"budget\":[{{\"identity\":{},\"qoi\":{},\"unit\":{},\"terms\":[{}],\"total\":{}}}],\"lineage\":{{\"project\":{},\"conduction_receipt\":{},\"conduction_solution\":{}}},\"composition_identity\":{},\"authority\":\"estimated-candidate\",\"no_claim\":{}}}",
        json_string(QOI_RECEIPT_SCHEMA),
        json_string(&run.to_hex()),
        json_string(&row.query_name),
        json_string(row.semantic_id.as_str()),
        json_string(&requirement.region),
        nominal,
        witness,
        json_string(&row.identity_hash.to_hex()),
        additional_rows,
        json_string(&evaluation.requirement_id),
        limit,
        required_margin,
        nominal_margin,
        json_string(evaluation.outcome.as_str()),
        json_string(&evaluation.identity_hash.to_hex()),
        json_string(&row.uncertainty.content_id().to_hex()),
        json_string(row.uncertainty.qoi()),
        json_string(row.uncertainty.unit()),
        terms.join(","),
        budget_total,
        json_string(&project_hash.to_hex()),
        json_string(&conduction_receipt.to_hex()),
        json_string(&inputs.solution_artifact.to_hex()),
        json_string(&composed.receipt_hash.to_hex()),
        json_string(&no_claim),
    );
    let mut receipt = receipt;
    if let Some(time) = spec
        .cooling
        .as_ref()
        .and_then(|cooling| cooling.conduction.as_ref())
        .and_then(|setup| setup.transient.as_ref())
    {
        receipt.pop();
        receipt.push_str(&format!(
            ",\"thermal_time_scope\":{{\"kind\":\"final\",\"time_s\":{},\"continuous_time_peak_measured\":false}}}}",
            canonical_f64(time.horizon.value).expect("admitted finite transient horizon"),
        ));
    }
    if inputs.radiation_sensitivity.is_some() {
        receipt.pop();
        receipt.push_str(&format!(
            ",\"model_form_sensitivity\":{{\"radiation\":{radiation_sensitivity}}}}}"
        ));
    }
    work.charge(u64::try_from(receipt.len()).map_err(|_| {
        invocation_work_refusal(
            Some(run),
            Some(SolveStage::Qoi),
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?)
    .map_err(|error| invocation_work_refusal(Some(run), Some(SolveStage::Qoi), error))?;
    work.checkpoint(SolveEvidencePhase::QoiExtraction, None, u64::MAX)
        .map_err(|_| cancelled())?;
    Ok(QoiStageProduct {
        receipt,
        progress: QoiProgressSummary {
            qoi_count: extracted.rows.len()
                + usize::from(pressure_drop_requested)
                + usize::from(fan_power_requested)
                + surface_rows,
            verdict: evaluation.outcome.as_str(),
            weakest_term: Some(match terms.len() - measured_terms {
                8 => "all-eight-no-data",
                0 => "none-no-data",
                _ => "some-no-data",
            }),
            budget_terms_measured: measured_terms,
            budget_terms_total: terms.len(),
        },
    })
}

#[derive(Debug)]
struct AssignmentSurface {
    triangles: Vec<[u32; 3]>,
    enclosed_volume: Option<f64>,
}

fn conduction_import_refusal(
    run: SolveRunId,
    resume: bool,
    error: ImportSummaryError,
) -> SolveRefusal {
    let stage = SolveStage::Conduction;
    match error {
        ImportSummaryError::Cancelled if resume => cancelled_resume_refusal(run),
        ImportSummaryError::Cancelled => cancelled_fresh_refusal(run, Some(stage)),
        ImportSummaryError::WorkEnvelope(error) => {
            invocation_work_refusal(Some(run), Some(stage), error)
        }
        ImportSummaryError::Ledger(error) => SolveRefusal::staged(
            "cli-solve-conduction-ledger",
            stage,
            format!("reading retained promoted geometry failed: {error}"),
            "repair or recreate the exact import evidence before solving",
        ),
        ImportSummaryError::Invalid(what) | ImportSummaryError::Unsupported(what) => {
            SolveRefusal::staged(
                "cli-solve-conduction-import",
                stage,
                what,
                "re-run geometry import under the documented solve evidence envelope",
            )
        }
    }
}

fn conduction_error(
    code: &'static str,
    what: impl Into<String>,
    fix: impl Into<String>,
) -> SolveRefusal {
    SolveRefusal::staged(code, SolveStage::Conduction, what, fix)
}

/// The refusal for a steady solve that fs-conduction refused. The caller
/// turns a cancellation into its own resume or fresh refusal first.
///
/// A radiation refusal carries advice about its own emissivity card (for a
/// surface the solve made hotter than the card covers: a card that goes
/// further, or more cooling). That advice is the fix, printed once; the
/// general advice below would send the reader to solver settings instead.
fn steady_solve_refusal(error: fs_conduction::ConductionError) -> SolveRefusal {
    match error {
        fs_conduction::ConductionError::OutsideTemperatureSpan {
            temperature,
            low,
            high,
        } => conduction_error(
            "cli-solve-conduction-material-span",
            format!(
                "the solution leaves the declared material validity span [{low}, {high}] K: the solver was driven to {temperature} K and every admissible step stalled at the span edge, so the design runs outside the range its conductivity card covers"
            ),
            "the part is too hot (or cold) for the declared range: add cooling or reduce power, or widen the binding's temp-lo/temp-hi only as far as the card is valid",
        ),
        fs_conduction::ConductionError::Radiation { surface, what, fix } => conduction_error(
            "cli-solve-conduction-solve",
            format!(
                "steady heterogeneous conduction solve refused: thermal radiation {surface:?} refused: {what}"
            ),
            fix,
        ),
        other => conduction_error(
            "cli-solve-conduction-solve",
            format!("steady heterogeneous conduction solve refused: {other}"),
            "inspect the declared boundary anchor, material span, and solver tolerance",
        ),
    }
}

fn assignment_limits(limits: ImportIrLimits) -> fs_io::AssignmentLimits {
    fs_io::AssignmentLimits {
        max_mesh_vertices: limits.max_mesh_vertices,
        max_mesh_faces: limits.max_mesh_faces,
        max_requests: limits.max_requests,
        max_named_groups: limits.max_named_groups,
        max_group_faces: limits.max_group_faces,
        max_selected_faces: limits.max_selected_faces,
        max_predicate_tests: limits.max_predicate_tests,
        max_label_bytes: limits.max_label_bytes,
    }
}

fn coordinate_key(point: [f64; 3]) -> [u64; 3] {
    fn component(value: f64) -> u64 {
        if value == 0.0 {
            0.0f64.to_bits()
        } else {
            value.to_bits()
        }
    }
    [
        component(point[0]),
        component(point[1]),
        component(point[2]),
    ]
}

fn sorted_face(mut face: [u32; 3]) -> [u32; 3] {
    face.sort_unstable();
    face
}

type CoordinateFaceKey = [[u64; 3]; 3];

fn coordinate_face_key(positions: &[[f64; 3]], face: [u32; 3]) -> CoordinateFaceKey {
    let mut key = face.map(|vertex| coordinate_key(positions[vertex as usize]));
    key.sort_unstable();
    key
}

fn build_conduction_surfaces(
    spec: &ProjectSpec,
    soups: &mut BTreeMap<String, Soup>,
    resolution: fs_project::GeometryResolution,
) -> Result<(Vec<[f64; 3]>, BTreeMap<String, AssignmentSurface>), SolveRefusal> {
    let mut vertex_by_bits = BTreeMap::<[u64; 3], u32>::new();
    let mut positions = Vec::<[f64; 3]>::new();
    let mut surfaces = BTreeMap::<String, AssignmentSurface>::new();

    for resolved in resolution.artifacts {
        let soup = soups.remove(&resolved.artifact_role).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-import",
                format!(
                    "assignment resolution returned unknown artifact role `{}`",
                    resolved.artifact_role
                ),
                "re-import the exact project geometry",
            )
        })?;
        let mut local_to_global = Vec::with_capacity(soup.positions.len());
        for point in &soup.positions {
            let key = coordinate_key([point.x, point.y, point.z]);
            let index = if let Some(index) = vertex_by_bits.get(&key) {
                *index
            } else {
                let index = u32::try_from(positions.len()).map_err(|_| {
                    conduction_error(
                        "cli-solve-conduction-mesh-budget",
                        "the merged conduction PLC exceeds the u32 vertex index space",
                        "split the model into bounded solve domains",
                    )
                })?;
                positions.push([point.x, point.y, point.z]);
                vertex_by_bits.insert(key, index);
                index
            };
            local_to_global.push(index);
        }
        for (entity, assignment) in resolved.entities.iter().zip(&resolved.report.assignments) {
            let mut triangles = Vec::with_capacity(assignment.faces.len());
            for &face in &assignment.faces {
                let local = *soup.triangles.get(face as usize).ok_or_else(|| {
                    conduction_error(
                        "cli-solve-conduction-assignment",
                        format!(
                            "assignment `{}` names missing face {face} on `{}`",
                            entity.declared_target, resolved.artifact_role
                        ),
                        "re-run geometry assignment against the retained promoted mesh",
                    )
                })?;
                triangles.push([
                    local_to_global[local[0] as usize],
                    local_to_global[local[1] as usize],
                    local_to_global[local[2] as usize],
                ]);
            }
            if surfaces
                .insert(
                    entity.declared_target.clone(),
                    AssignmentSurface {
                        triangles,
                        enclosed_volume: assignment.stats.enclosed_volume,
                    },
                )
                .is_some()
            {
                return Err(conduction_error(
                    "cli-solve-conduction-assignment",
                    format!(
                        "assignment target `{}` resolved more than once",
                        entity.declared_target
                    ),
                    "declare exactly one geometry assignment for each region or interface",
                ));
            }
        }
    }
    if !soups.is_empty() {
        return Err(conduction_error(
            "cli-solve-conduction-assignment",
            format!(
                "{} promoted geometry artifact(s) were not present in assignment resolution",
                soups.len()
            ),
            "assign every project geometry artifact before solving",
        ));
    }
    if positions.is_empty()
        || surfaces.is_empty()
        || spec.assignments.as_deref().unwrap_or(&[]).is_empty()
    {
        return Err(conduction_error(
            "cli-solve-conduction-assignment",
            "the declared conduction domain resolved to no vertices or selected surfaces",
            "declare and import a nonempty closed region surface",
        ));
    }
    Ok((positions, surfaces))
}

fn region_specs(
    spec: &ProjectSpec,
    setup: &ConductionSetup,
    positions: &[[f64; 3]],
    surfaces: &BTreeMap<String, AssignmentSurface>,
) -> Result<(Vec<fs_mesh::RegionSpec>, BTreeMap<String, u32>), SolveRefusal> {
    let seeds: BTreeMap<&str, [f64; 3]> = setup
        .regions
        .iter()
        .map(|row| {
            (
                row.region.as_str(),
                [row.seed[0].value, row.seed[1].value, row.seed[2].value],
            )
        })
        .collect();
    let mut regions = Vec::new();
    let mut ids = BTreeMap::new();
    for declaration in spec.assembly.as_deref().unwrap_or(&[]) {
        let EntityDecl::Region { name, .. } = declaration else {
            continue;
        };
        let id = u32::try_from(regions.len() + 1).map_err(|_| {
            conduction_error(
                "cli-solve-conduction-mesh-budget",
                "the project declares more regions than the u32 label space",
                "split the solve domain",
            )
        })?;
        let seed = *seeds.get(name.as_str()).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-seed",
                format!("region `{name}` has no declared strictly interior seed"),
                "add the region to cooling.conduction.regions",
            )
        })?;
        let surface = surfaces.get(name).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-region-surface",
                format!("region `{name}` has no resolved geometry-assignment surface"),
                "bind the region to one closed, consistently oriented surface selector",
            )
        })?;
        let volume = surface.enclosed_volume.ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-region-open",
                format!("assignment for region `{name}` is not a closed oriented surface"),
                "repair the promoted mesh or select a closed surface component",
            )
        })?;
        if !(volume.is_finite() && volume != 0.0) {
            return Err(conduction_error(
                "cli-solve-conduction-region-volume",
                format!("assignment for region `{name}` has invalid signed volume {volume}"),
                "repair the closed surface so it encloses a finite nonzero volume",
            ));
        }
        // Orient the region outward from the SIGNED volume of its own
        // surface (divergence theorem). `enclosed_volume` above is fs-io's
        // absolute value, so it cannot tell inward from outward; an inward
        // promoted surface reached the mesher that way (MEASURED 2026-09-02:
        // the rotated four-fin heatsink, inverted by the import repair's
        // centroid-winding vote, refused at fs-mesh's volume identity).
        let signed = surface
            .triangles
            .iter()
            .map(|&[a, b, c]| {
                let (a, b, c) = (
                    positions[a as usize],
                    positions[b as usize],
                    positions[c as usize],
                );
                a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum::<f64>()
            / 6.0;
        let triangles = if signed >= 0.0 {
            surface.triangles.clone()
        } else {
            surface
                .triangles
                .iter()
                .map(|triangle| [triangle[0], triangle[2], triangle[1]])
                .collect()
        };
        ids.insert(name.clone(), id);
        regions.push(fs_mesh::RegionSpec {
            id: fs_mesh::RegionId(id),
            kind: fs_mesh::RegionKind::Solid,
            seed,
            triangles,
        });
    }
    if regions.is_empty() {
        return Err(conduction_error(
            "cli-solve-conduction-regions-empty",
            "the project assembly declares no volumetric regions",
            "declare at least one region with a closed geometry assignment",
        ));
    }
    Ok((regions, ids))
}

/// Cuts the flat faces in which declared joints touch. Both bodies of a joint
/// then have the common part as the same facets, and the rest of each face
/// keeps its own boundary law.
fn match_joined_faces(
    spec: &ProjectSpec,
    region_ids: &BTreeMap<String, u32>,
    positions: &mut Vec<[f64; 3]>,
    regions: &mut [fs_mesh::RegionSpec],
    surfaces: &mut BTreeMap<String, AssignmentSurface>,
    cx: &fs_exec::Cx<'_>,
) -> Result<(), fs_mesh::MeshError> {
    let id = |name: &String| region_ids.get(name).map(|&id| fs_mesh::RegionId(id));
    let joined: Vec<_> = spec
        .assembly
        .iter()
        .flatten()
        .filter_map(|entity| match entity {
            EntityDecl::Interface { from, to, .. } => id(from).zip(id(to)),
            _ => None,
        })
        .collect();
    let patches: Vec<_> = surfaces
        .values()
        .map(|surface| surface.triangles.clone())
        .collect();
    let cut = fs_mesh::match_joined_faces(positions, regions, &patches, &joined, cx)?;
    for region in regions {
        region.triangles = cut.surface(region.id, &region.triangles);
    }
    for surface in surfaces.values_mut() {
        surface.triangles = cut.patch(&surface.triangles);
    }
    positions.extend_from_slice(&cut.crossings);
    Ok(())
}

fn material_models(
    spec: &ProjectSpec,
    cards: &CardPackSet,
    region_ids: &BTreeMap<String, u32>,
    conductivity_side: f64,
) -> Result<
    (
        fs_conduction::MaterialTable,
        BTreeMap<u32, fs_conduction::MaterialId>,
        fs_conduction::ConductivityModel,
    ),
    SolveRefusal,
> {
    let library = cards.library();
    let bindings = spec.materials.as_deref().unwrap_or(&[]);
    let mut entries = Vec::with_capacity(region_ids.len());
    let mut by_region = BTreeMap::new();
    let mut fallback = None;
    for (name, &region_id) in region_ids {
        let binding = bindings
            .iter()
            .find(|binding| binding.region == *name)
            .ok_or_else(|| {
                conduction_error(
                    "cli-solve-conduction-material",
                    format!("region `{name}` has no material binding"),
                    "bind every conduction region to one admitted material card",
                )
            })?;
        let card = library.material(&binding.card).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-material",
                format!(
                    "material card {} for region `{name}` is absent",
                    binding.card
                ),
                "supply the exact normalized material pack used by material-resolve",
            )
        })?;
        let table = binding_conductivity(binding, card.claims(), name)?;
        // A Parameters vertex re-solve moves every declared tolerance to one
        // bound together (lower conductivity heats the part). The published
        // solve (side 0) keeps the card's own sampled table and receipts.
        let table = match &binding.conductivity_tolerance {
            Some(tolerance) if conductivity_side != 0.0 => {
                scaled_conductivity(&table, 1.0 + conductivity_side * tolerance.rel, name)?
            }
            _ => table,
        };
        let model = fs_conduction::ConductivityModel::isotropic(table);
        let material_id = fs_conduction::MaterialId(region_id);
        fallback.get_or_insert_with(|| model.clone());
        entries.push((material_id, model));
        by_region.insert(region_id, material_id);
    }
    let table = fs_conduction::MaterialTable::new(entries).map_err(|error| {
        conduction_error(
            "cli-solve-conduction-material",
            format!("heterogeneous material table refused: {error}"),
            "bind each retained region to one valid conductivity model",
        )
    })?;
    Ok((
        table,
        by_region,
        fallback.expect("a nonempty region map produced one model"),
    ))
}

/// The bound card's conductivity over the binding's temperature range, under
/// the conditions the project states.
fn binding_conductivity(
    binding: &fs_project::MaterialBinding,
    claims: &fs_matdb::ClaimSet,
    region: &str,
) -> Result<fs_conduction::ConductivityTable, SolveRefusal> {
    use fs_conduction::ConductivityTable;
    const PROPERTY: &str = fs_project::THERMAL_CONDUCTIVITY_PROPERTY;
    const ONE: SelectionPolicy = SelectionPolicy::SingleClaimOnly;
    let refused = |error: &dyn core::fmt::Display| {
        conduction_error(
            "cli-solve-conduction-material",
            format!("conductivity sampling for region `{region}` refused: {error}"),
            "repair the card validity/claims or the project's admitted temperature range",
        )
    };
    let pin = binding
        .claim
        .as_deref()
        .map(|pin| parse_claim_id(pin, &format!("material binding for region `{region}`")))
        .transpose()?;
    let grid = [binding.temp_lo.value, binding.temp_hi.value];
    let target = format!("region `{region}`");
    let query = fs_project::material_query(&target, claims, PROPERTY, pin, &binding.query_at)
        .map_err(|v| conduction_error("cli-solve-conduction-material", v.what, v.fix))?;
    let Some(query) = query else {
        return match pin {
            Some(pin) => ConductivityTable::from_claims_pinned(claims, PROPERTY, &grid, pin),
            None => ConductivityTable::from_claims(claims, PROPERTY, &grid, ONE),
        }
        .map_err(|error| refused(&error));
    };
    let (key, axis) = (&query.key, query.temperature_axis.as_str());
    let points = [
        query.at(grid[0]).map_err(|error| refused(&error))?,
        query.at(grid[1]).map_err(|error| refused(&error))?,
    ];
    match pin {
        Some(pin) => {
            ConductivityTable::from_claims_pinned_at_query_points(claims, key, axis, &points, pin)
        }
        None => ConductivityTable::from_claims_at_query_points(claims, key, axis, &points, ONE),
    }
    .map_err(|error| refused(&error))
}

/// The card's sampled conductivity scaled by one factor over the same knots,
/// so the admitted temperature span is unchanged. Used only by Parameters
/// vertex re-solves, whose fields are never published.
fn scaled_conductivity(
    table: &fs_conduction::ConductivityTable,
    factor: f64,
    region: &str,
) -> Result<fs_conduction::ConductivityTable, SolveRefusal> {
    let knots: Vec<(f64, f64)> = table
        .knots()
        .iter()
        .map(|&(t, k)| (t, k * factor))
        .collect();
    let scaled = if knots.len() > 1 {
        fs_conduction::ConductivityTable::declared_curve(knots)
    } else {
        fs_conduction::ConductivityTable::declared(knots.first().map_or(f64::NAN, |knot| knot.1))
    };
    scaled.map_err(|error| {
        conduction_error(
            "cli-solve-conduction-material",
            format!("conductivity tolerance vertex for region `{region}` refused: {error}"),
            "declare a relative conductivity tolerance that keeps conductivity positive",
        )
    })
}

/// The same tet complex with every exterior boundary vertex of a region
/// assigned from an offset-declaring artifact moved by `side * offset` along
/// its area-weighted outward normal. Interior vertices stay put. A tet whose
/// signed volume falls below a tenth of its nominal value refuses: a thin
/// feature cannot take the declared band on this mesh, and it is never
/// approximated.
fn offset_mesh(
    spec: &ProjectSpec,
    mesh: &fs_conduction::ConductionMesh,
    labels: &[u32],
    region_ids: &BTreeMap<String, u32>,
    side: f64,
) -> Result<fs_conduction::ConductionMesh, SolveRefusal> {
    let offsets: BTreeMap<&str, f64> = spec
        .geometry
        .iter()
        .flatten()
        .filter_map(|artifact| {
            artifact
                .surface_offset
                .as_ref()
                .map(|o| (artifact.role.as_str(), o.offset_m))
        })
        .collect();
    let mut region_offset: BTreeMap<u32, f64> = BTreeMap::new();
    for assignment in spec.assignments.iter().flatten() {
        if let (Some(&offset), Some(&region)) = (
            offsets.get(assignment.artifact.as_str()),
            region_ids.get(&assignment.target),
        ) {
            let entry = region_offset.entry(region).or_insert(offset);
            *entry = entry.max(offset);
        }
    }
    let positions = mesh.positions();
    let mut normal = vec![[0.0f64; 3]; positions.len()];
    let mut offset = vec![0.0f64; positions.len()];
    for face in mesh.boundary() {
        let Some(&d) = region_offset.get(&labels[face.element]) else {
            continue;
        };
        for &vertex in &face.vertices {
            let v = vertex as usize;
            for c in 0..3 {
                normal[v][c] += face.area * face.outward_normal[c];
            }
            offset[v] = offset[v].max(d);
        }
    }
    let moved: Vec<[f64; 3]> = positions
        .iter()
        .zip(normal.iter().zip(&offset))
        .map(|(p, (n, &d))| {
            let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if d == 0.0 || length == 0.0 {
                *p
            } else {
                [0, 1, 2].map(|c| p[c] + side * d * n[c] / length)
            }
        })
        .collect();
    let tets = mesh.complex().tets.clone();
    let volume = |x: &[[f64; 3]], t: &[u32; 4]| {
        let [a, b, c, d] = t.map(|v| x[v as usize]);
        let (u, v, w) = (
            [0, 1, 2].map(|k| b[k] - a[k]),
            [0, 1, 2].map(|k| c[k] - a[k]),
            [0, 1, 2].map(|k| d[k] - a[k]),
        );
        u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0])
    };
    for (index, tet) in tets.iter().enumerate() {
        let (before, after) = (volume(positions, tet), volume(&moved, tet));
        if !(after.is_finite()
            && after.signum() == before.signum()
            && after.abs() >= 0.1 * before.abs())
        {
            return Err(conduction_error(
                "cli-solve-geometry-offset-inverts",
                format!(
                    "the declared surface offset collapses tet {index} below a tenth of its volume"
                ),
                "declare a smaller surface offset, or refine the mesh near thin features",
            ));
        }
    }
    fs_conduction::ConductionMesh::new_region_owned(
        TetComplex::from_tets(moved.len(), tets),
        moved,
        labels,
    )
    .map_err(|error| {
        conduction_error(
            "cli-solve-geometry-offset-mesh",
            format!("the surface-offset mesh was refused: {error}"),
            "declare a smaller surface offset",
        )
    })
}

fn parse_claim_id(pin: &str, target: &str) -> Result<ClaimId, SolveRefusal> {
    ContentHash::from_hex(pin).map(ClaimId).ok_or_else(|| {
        conduction_error(
            "cli-solve-conduction-pinned-claim",
            format!("{target} pins malformed claim `{pin}`"),
            "pin the exact 64-hex claim content hash admitted by material-resolve",
        )
    })
}

fn conduction_source(
    spec: &ProjectSpec,
    mesh: &fs_conduction::ConductionMesh,
    labels: &[u32],
    region_ids: &BTreeMap<String, u32>,
    audited: &fs_mesh::AuditedLabeledTetComplex,
    perturbed: bool,
) -> Result<fs_conduction::ScalarField, SolveRefusal> {
    let cooling = spec
        .cooling
        .as_ref()
        .expect("conduction setup implies cooling");
    if cooling.leakage.value != 0.0 {
        return Err(conduction_error(
            "cli-solve-conduction-leakage",
            format!(
                "cooling leakage declares {} W without a target region or boundary law",
                cooling.leakage.value
            ),
            "set leakage to zero or model the loss explicitly as regional power or boundary flux",
        ));
    }
    // Declared watts are conserved: a surface-offset vertex divides them by
    // the PERTURBED region volume. The nominal solve keeps the audited volume.
    let volumes: BTreeMap<u32, f64> = if perturbed {
        let mut volumes = BTreeMap::new();
        for (element, &label) in labels.iter().enumerate() {
            *volumes.entry(label).or_insert(0.0) += mesh.element_volume(element);
        }
        volumes
    } else {
        audited
            .witness()
            .per_region_auditor
            .iter()
            .map(|(region, volume)| (region.0, *volume))
            .collect()
    };
    let mut watts = BTreeMap::<u32, f64>::new();
    for &id in region_ids.values() {
        watts.insert(id, 0.0);
    }
    let surfaces = surface_heat(spec)?;
    for row in spec.power.as_deref().unwrap_or(&[]) {
        // Surface power is a boundary flux, lowered in `conduction_boundary`.
        if surfaces.names.contains(&row.region) {
            continue;
        }
        let id = *region_ids.get(&row.region).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-power",
                format!(
                    "power row targets unknown conduction region `{}`",
                    row.region
                ),
                "attach power only to a declared seeded region",
            )
        })?;
        let delivered = row.watts.value * row.duty;
        if !(delivered.is_finite() && delivered >= 0.0) {
            return Err(conduction_error(
                "cli-solve-conduction-power",
                format!("power for `{}` evaluates to {delivered} W", row.region),
                "declare finite non-negative watts and duty in 0..=1",
            ));
        }
        *watts.get_mut(&id).expect("region map initialized") += delivered;
    }
    let mut density = BTreeMap::new();
    for (&id, &power) in &watts {
        let volume = *volumes.get(&id).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-power",
                format!("audited volume carries no row for region {id}"),
                "report the inconsistent volumetricization result",
            )
        })?;
        if !(volume.is_finite() && volume > 0.0) {
            return Err(conduction_error(
                "cli-solve-conduction-power",
                format!("audited volume for region {id} is {volume} m^3"),
                "repair the volume mesh before distributing power",
            ));
        }
        density.insert(id, power / volume);
    }
    fs_conduction::PowerMap::regional_volumetric_source(mesh, labels, &density).map_err(|error| {
        conduction_error(
            "cli-solve-conduction-power",
            format!("regional power projection refused: {error}"),
            "map every retained tet label to one finite regional power density",
        )
    })
}

/// Declared assembly surfaces (fsim v8) and the delivered watts of every
/// `power` row that names one. Surface power enters as a uniform inward flux
/// over the surface's faces, never as a volumetric density.
struct SurfaceHeat {
    names: BTreeSet<String>,
    watts: BTreeMap<String, f64>,
}

fn surface_heat(spec: &ProjectSpec) -> Result<SurfaceHeat, SolveRefusal> {
    let names: BTreeSet<String> = spec
        .assembly
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter_map(|decl| match decl {
            EntityDecl::Surface { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    let mut watts = BTreeMap::new();
    for row in spec.power.as_deref().unwrap_or(&[]) {
        if !names.contains(&row.region) {
            continue;
        }
        let delivered = row.watts.value * row.duty;
        if !(delivered.is_finite() && delivered >= 0.0) {
            return Err(conduction_error(
                "cli-solve-conduction-power",
                format!(
                    "surface power for `{}` evaluates to {delivered} W",
                    row.region
                ),
                "declare finite non-negative watts and duty in 0..=1",
            ));
        }
        *watts.entry(row.region.clone()).or_insert(0.0) += delivered;
    }
    Ok(SurfaceHeat { names, watts })
}

/// The thermal boundary partition plus the exterior face area every target
/// owns after volumetricization (the wetted area a derived airflow row uses).
struct ConductionBoundaryLowering {
    boundary: fs_conduction::ThermalBoundary,
    target_area_m2: BTreeMap<String, f64>,
    /// Exterior boundary-face slots of every declared surface (fsim v8),
    /// for surface-scoped QoIs.
    surface_slots: BTreeMap<String, Vec<usize>>,
}

/// Lower the declared boundary laws. An `AirflowConvection` law lowers to a
/// Robin row ONLY from `derived` (target -> (h, T_ref)) supplied by the
/// conjugate exchange; without an entry it refuses rather than inventing a
/// coefficient.
///
/// The reference mesh retains the original assignment coordinates. The physical
/// mesh has the same numbered vertices and ordered boundary faces at the solve
/// geometry. Its native face areas keep total-watt sources fixed under shape
/// changes, while prescribed W/m² conditions retain their flux density.
fn conduction_boundary(
    setup: &ConductionSetup,
    mesh: &fs_conduction::ConductionMesh,
    physical_mesh: &fs_conduction::ConductionMesh,
    labeled: &fs_mesh::LabeledTetComplex,
    surfaces: &BTreeMap<String, AssignmentSurface>,
    regions: &[fs_mesh::RegionSpec],
    interface_faces: &BTreeSet<CoordinateFaceKey>,
    derived: &BTreeMap<String, (f64, f64)>,
    surface_heat: &SurfaceHeat,
) -> Result<ConductionBoundaryLowering, SolveRefusal> {
    let mut target_area_m2 = BTreeMap::new();
    let mut unique_facets = BTreeSet::new();
    for region in regions {
        for &triangle in &region.triangles {
            unique_facets.insert(sorted_face(triangle));
        }
    }
    let parent_by_facet: BTreeMap<[u32; 3], u32> = unique_facets
        .into_iter()
        .enumerate()
        .map(|(index, face)| (face, u32::try_from(index).expect("facet count fits u32")))
        .collect();
    let parent_by_boundary: BTreeMap<CoordinateFaceKey, u32> = labeled
        .source_faces()
        .iter()
        .map(|(face, parent)| (coordinate_face_key(labeled.positions(), *face), *parent))
        .collect();
    let mut builder = fs_conduction::ThermalBoundaryBuilder::new(mesh);
    // Facet parents claimed by declared surfaces. A surface is a patch of a
    // region's boundary (for example a chip footprint), so its faces are
    // carved out of every REGION-targeted row: the declared patch, not the
    // enclosing body's law, owns them.
    let parents_of = |target: &str| -> Result<BTreeSet<u32>, SolveRefusal> {
        let surface = surfaces.get(target).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-boundary",
                format!("thermal boundary target `{target}` has no resolved assignment"),
                "reference the exact target of one geometry assignment",
            )
        })?;
        surface
            .triangles
            .iter()
            .map(|&triangle| {
                parent_by_facet.get(&sorted_face(triangle)).copied().ok_or_else(|| {
                    conduction_error(
                        "cli-solve-conduction-boundary",
                        format!("thermal boundary `{target}` selects a face outside every volumetric region surface"),
                        "select only exterior faces of a declared conduction region",
                    )
                })
            })
            .collect()
    };
    let mut claimed = BTreeSet::new();
    for name in surface_heat.names.iter().filter(|name| {
        surface_heat.watts.contains_key(*name)
            || setup.boundaries.iter().any(|row| &row.target == *name)
    }) {
        claimed.extend(parents_of(name)?);
    }
    for (name, _) in &surface_heat.watts {
        if setup.boundaries.iter().any(|row| &row.target == name) {
            return Err(conduction_error(
                "cli-solve-conduction-surface-ambiguous",
                format!("surface `{name}` carries both a power row and a thermal boundary law"),
                "declare surface heat input either as power or as a heat-flux law, not both",
            ));
        }
    }
    for row in &setup.boundaries {
        let surface = surfaces.get(&row.target).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-boundary",
                format!(
                    "thermal boundary target `{}` has no resolved assignment",
                    row.target
                ),
                "reference the exact target of one geometry assignment",
            )
        })?;
        let mut parents = BTreeSet::new();
        for &triangle in &surface.triangles {
            let face = sorted_face(triangle);
            let parent = parent_by_facet.get(&face).ok_or_else(|| {
                conduction_error(
                    "cli-solve-conduction-boundary",
                    format!(
                        "thermal boundary `{}` selects a face outside every volumetric region surface",
                        row.target
                    ),
                    "select only exterior faces of a declared conduction region",
                )
            })?;
            parents.insert(*parent);
        }
        if !surface_heat.names.contains(&row.target) {
            parents.retain(|parent| !claimed.contains(parent));
        }
        let (matched, area_m2) = mesh
            .boundary()
            .iter()
            .enumerate()
            .filter(|(_, face)| {
                let key = coordinate_face_key(mesh.positions(), face.vertices);
                !interface_faces.contains(&key)
                    && parent_by_boundary
                        .get(&key)
                        .is_some_and(|parent| parents.contains(parent))
            })
            .fold((0usize, 0.0f64), |(count, area), (slot, _)| {
                (count + 1, area + physical_mesh.boundary()[slot].area)
            });
        target_area_m2.insert(row.target.clone(), area_m2);
        if matched == 0 {
            return Err(conduction_error(
                "cli-solve-conduction-boundary-empty",
                format!(
                    "thermal boundary `{}` selects no exterior face after volumetricization",
                    row.target
                ),
                "select a nonempty exterior face set; internal interfaces need contact lowering",
            ));
        }
        let condition = match &row.condition {
            ThermalBoundaryCondition::FixedTemperature { temperature } => {
                fs_conduction::ThermalBc::dirichlet(temperature.value)
            }
            ThermalBoundaryCondition::HeatFlux { outward_flux } => {
                fs_conduction::ThermalBc::neumann(outward_flux.value)
            }
            ThermalBoundaryCondition::Convection {
                coefficient,
                reference_temperature,
            } => fs_conduction::ThermalBc::robin(coefficient.value, reference_temperature.value),
            ThermalBoundaryCondition::NaturalConvection { .. } => {
                let (htc, t_ref) = derived.get(&row.target).copied().ok_or_else(|| {
                    conduction_error(
                        "cli-solve-conduction-natural-underived",
                        format!(
                            "natural convection on `{}` has no derived coefficient; the fixed point did not run",
                            row.target
                        ),
                        "report the driver defect; a derived Robin row is never invented",
                    )
                })?;
                fs_conduction::ThermalBc::robin(htc, t_ref)
            }
            ThermalBoundaryCondition::AirflowConvection { .. } => {
                let (htc, t_ref) = derived.get(&row.target).copied().ok_or_else(|| {
                    conduction_error(
                        "cli-solve-conduction-airflow-underived",
                        format!(
                            "airflow convection on `{}` has no derived coefficient and reference; the conjugate exchange did not run",
                            row.target
                        ),
                        "report the driver defect; a derived Robin row is never invented",
                    )
                })?;
                fs_conduction::ThermalBc::robin(htc, t_ref)
            }
        }
        .map_err(|error| {
            conduction_error(
                "cli-solve-conduction-boundary",
                format!("thermal boundary `{}` refused: {error}", row.target),
                "repair the declared boundary quantity",
            )
        })?;
        builder = builder
            .region(
                &row.target,
                |face| {
                    let key = coordinate_face_key(mesh.positions(), face.vertices);
                    !interface_faces.contains(&key)
                        && parent_by_boundary
                            .get(&key)
                            .is_some_and(|parent| parents.contains(parent))
                },
                condition,
            )
            .map_err(|error| {
                conduction_error(
                    "cli-solve-conduction-boundary",
                    format!("thermal boundary partition refused: {error}"),
                    "make declared thermal face sets non-overlapping and physically admissible",
                )
            })?;
    }
    let mut surface_slots = BTreeMap::new();
    for name in &surface_heat.names {
        let parents = parents_of(name)?;
        let slots = mesh
            .boundary()
            .iter()
            .enumerate()
            .filter(|(_, face)| {
                let key = coordinate_face_key(mesh.positions(), face.vertices);
                !interface_faces.contains(&key)
                    && parent_by_boundary
                        .get(&key)
                        .is_some_and(|parent| parents.contains(parent))
            })
            .map(|(slot, _)| slot)
            .collect::<Vec<_>>();
        surface_slots.insert(name.clone(), slots);
    }
    for (name, &watts) in &surface_heat.watts {
        let parents = parents_of(name)?;
        let in_surface = |face: &fs_conduction::BoundaryFace| {
            let key = coordinate_face_key(mesh.positions(), face.vertices);
            !interface_faces.contains(&key)
                && parent_by_boundary
                    .get(&key)
                    .is_some_and(|parent| parents.contains(parent))
        };
        let area_m2: f64 = mesh
            .boundary()
            .iter()
            .enumerate()
            .filter(|(_, face)| in_surface(face))
            .map(|(slot, _)| physical_mesh.boundary()[slot].area)
            .sum();
        if !(area_m2.is_finite() && area_m2 > 0.0) {
            return Err(conduction_error(
                "cli-solve-conduction-boundary-empty",
                format!(
                    "powered surface `{name}` selects no exterior face after volumetricization"
                ),
                "select a nonempty exterior patch of a declared region",
            ));
        }
        target_area_m2.insert(name.clone(), area_m2);
        // Uniform inward flux integrates to the declared watts on the actual
        // solve geometry. Even a nominally planar patch changes area when its
        // edge vertices move along the enclosing body's averaged normals.
        let condition = fs_conduction::ThermalBc::neumann(-watts / area_m2).map_err(|error| {
            conduction_error(
                "cli-solve-conduction-boundary",
                format!("surface heat input `{name}` refused: {error}"),
                "declare finite surface watts",
            )
        })?;
        builder = builder
            .region(name, |face| in_surface(face), condition)
            .map_err(|error| {
                conduction_error(
                    "cli-solve-conduction-boundary",
                    format!("thermal boundary partition refused: {error}"),
                    "make declared thermal face sets non-overlapping and physically admissible",
                )
            })?;
    }
    if setup.adiabatic_remainder {
        builder = builder.adiabatic_remainder();
    }
    let boundary = builder.finish().map_err(|error| {
        conduction_error(
            "cli-solve-conduction-boundary",
            format!("thermal boundary partition is incomplete: {error}"),
            "cover every exterior face or explicitly declare an adiabatic remainder",
        )
    })?;
    Ok(ConductionBoundaryLowering {
        boundary,
        target_area_m2,
        surface_slots,
    })
}

fn interface_resolution_root(
    resolution: &fs_project::ConductionInterfaceResolution,
) -> ContentHash {
    const ROW_DOMAIN: &str = "org.frankensim.fs-cli.conduction-interface-row.v2";
    const SET_DOMAIN: &str = "org.frankensim.fs-cli.conduction-interface-set.v2";

    fn absorb_text(hasher: &mut DomainHasher, text: &str) {
        hasher.update(&(text.len() as u128).to_le_bytes());
        hasher.update(text.as_bytes());
    }

    fn absorb_source(hasher: &mut DomainHasher, source: &fs_project::ConductionSourceFace) {
        absorb_text(hasher, &source.artifact);
        absorb_text(hasher, &source.source_identity);
        hasher.update(&source.face.to_le_bytes());
    }

    let mut set = DomainHasher::new(SET_DOMAIN);
    set.update(&(resolution.pairs.len() as u128).to_le_bytes());
    for pair in &resolution.pairs {
        let mut row = DomainHasher::new(ROW_DOMAIN);
        absorb_text(&mut row, &pair.interface);
        absorb_text(&mut row, &pair.from_region);
        absorb_text(&mut row, &pair.to_region);
        row.update(&(pair.from_boundary_slot as u128).to_le_bytes());
        row.update(&(pair.to_boundary_slot as u128).to_le_bytes());
        absorb_source(&mut row, &pair.from_source);
        absorb_source(&mut row, &pair.to_source);
        row.update(&(pair.interface_sources.len() as u128).to_le_bytes());
        for source in &pair.interface_sources {
            absorb_source(&mut row, source);
        }
        set.update(row.finalize().as_bytes());
    }
    set.finalize()
}

fn interface_evidence_bytes(
    run: SolveRunId,
    resolution: &fs_project::ConductionInterfaceResolution,
) -> Result<Vec<u8>, SolveRefusal> {
    let mut counts = BTreeMap::<&str, usize>::new();
    for pair in &resolution.pairs {
        *counts.entry(&pair.interface).or_default() += 1;
    }
    let interfaces = counts
        .into_iter()
        .map(|(name, pairs)| format!("{{\"name\":{},\"pair_count\":{pairs}}}", json_string(name)))
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!(
        "{{\"schema\":{},\"run\":{},\"pair_count\":{},\"source_faces_indexed\":{},\
         \"resolution_root\":{},\"interfaces\":[{}],\"authority\":{},\"no_claim\":{}}}",
        json_string(CONDUCTION_INTERFACE_EVIDENCE_SCHEMA),
        json_string(&run.to_hex()),
        resolution.pairs.len(),
        resolution.source_faces_indexed,
        json_string(&interface_resolution_root(resolution).to_hex()),
        interfaces,
        json_string("exact-imported-face-to-region-owned-matching-p1-lowering"),
        json_string(fs_project::ConductionInterfaceResolution::no_claim()),
    )
    .into_bytes())
}

fn nonmatching_interface_evidence_bytes(
    run: SolveRunId,
    interfaces: &[ResolvedNonmatchingInterface],
) -> Result<Vec<u8>, SolveRefusal> {
    let rows = interfaces
        .iter()
        .map(|row| {
            format!(
                "{{\"name\":{},\"side_a_faces\":{},\"side_b_faces\":{}}}",
                json_string(&row.name),
                row.side_a.len(),
                row.side_b.len(),
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let total_faces: usize = interfaces
        .iter()
        .map(|row| row.side_a.len() + row.side_b.len())
        .sum();
    Ok(format!(
        "{{\"schema\":{},\"run\":{},\"pair_count\":0,\"nonmatching_count\":{},\
         \"source_faces_indexed\":{},\"interfaces\":[{}],\"authority\":{},\"no_claim\":{}}}",
        json_string(CONDUCTION_INTERFACE_EVIDENCE_SCHEMA),
        json_string(&run.to_hex()),
        interfaces.len(),
        total_faces,
        rows,
        json_string("explicit-declared-nonmatching-partial-overlap-p1-lowering"),
        json_string(fs_project::ConductionInterfaceResolution::no_claim()),
    )
    .into_bytes())
}

#[derive(Debug, Clone)]
struct ResolvedNonmatchingInterface {
    name: String,
    side_a: Vec<usize>,
    side_b: Vec<usize>,
}

fn resolve_nonmatching_interfaces(
    spec: &ProjectSpec,
    mesh: &fs_conduction::ConductionMesh,
    labels: &[u32],
    labeled: &fs_mesh::LabeledTetComplex,
    surfaces: &BTreeMap<String, AssignmentSurface>,
    regions: &[fs_mesh::RegionSpec],
    region_ids: &BTreeMap<String, u32>,
) -> Result<Vec<ResolvedNonmatchingInterface>, SolveRefusal> {
    let mut unique_facets = BTreeSet::new();
    for region in regions {
        for &triangle in &region.triangles {
            unique_facets.insert(sorted_face(triangle));
        }
    }
    let parent_by_facet: BTreeMap<[u32; 3], u32> = unique_facets
        .into_iter()
        .enumerate()
        .map(|(index, face)| (face, u32::try_from(index).expect("facet count fits u32")))
        .collect();
    let mut parents_by_boundary: BTreeMap<CoordinateFaceKey, Vec<u32>> = BTreeMap::new();
    for &(face, parent) in labeled.source_faces() {
        parents_by_boundary
            .entry(coordinate_face_key(labeled.positions(), face))
            .or_default()
            .push(parent);
    }

    let mut resolved = Vec::new();
    for entity in spec.assembly.as_deref().unwrap_or(&[]) {
        let EntityDecl::Interface { name, from, to, .. } = entity else {
            continue;
        };
        let &from_id = region_ids.get(from).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-interface-region",
                format!("declared interface `{name}` references unknown from-region `{from}`"),
                "declare both regions in cooling.conduction.regions",
            )
        })?;
        let &to_id = region_ids.get(to).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-interface-region",
                format!("declared interface `{name}` references unknown to-region `{to}`"),
                "declare both regions in cooling.conduction.regions",
            )
        })?;
        let surface = surfaces.get(name).ok_or_else(|| {
            conduction_error(
                "project-conduction-interface-no-face-pair",
                format!("declared interface `{name}` has no resolved geometry assignment"),
                "assign the mating face set of this interface explicitly",
            )
        })?;
        let mut interface_parents = BTreeSet::new();
        for &tri in &surface.triangles {
            if let Some(&parent) = parent_by_facet.get(&sorted_face(tri)) {
                interface_parents.insert(parent);
            }
        }
        let mut side_a = Vec::new();
        let mut side_b = Vec::new();
        for (slot, face) in mesh.boundary().iter().enumerate() {
            let owner = labels[face.element];
            if owner != from_id && owner != to_id {
                continue;
            }
            let key = coordinate_face_key(mesh.positions(), face.vertices);
            let matches = parents_by_boundary
                .get(&key)
                .is_some_and(|ps| ps.iter().any(|p| interface_parents.contains(p)));
            if !matches {
                continue;
            }
            if owner == from_id {
                side_a.push(slot);
            } else {
                side_b.push(slot);
            }
        }
        // When the declared interface selector only fully contained one side's
        // smaller mating patch (for example a box selector sized to a die on a
        // larger PCB face), collect the opposing coplanar faces of the named
        // mating region whose bounding box overlaps the selected patch. Exact
        // coplanarity, opposing-normal, and positive overlap checks still run
        // inside `NonmatchingSurface::new_partial_overlap`.
        let complete_opposing =
            |known: &[usize], other_region: u32| -> Vec<usize> {
                if known.is_empty() {
                    return Vec::new();
                }
                let ref_face = &mesh.boundary()[known[0]];
                let origin = mesh.positions()[ref_face.vertices[0] as usize];
                let normal = ref_face.outward_normal;
                let mut min_pt = [f64::INFINITY; 3];
                let mut max_pt = [f64::NEG_INFINITY; 3];
                for &slot in known {
                    for &v in &mesh.boundary()[slot].vertices {
                        let p = mesh.positions()[v as usize];
                        for d in 0..3 {
                            min_pt[d] = min_pt[d].min(p[d]);
                            max_pt[d] = max_pt[d].max(p[d]);
                        }
                    }
                }
                let span = (0..3)
                    .map(|d| max_pt[d] - min_pt[d])
                    .fold(0.0_f64, f64::max)
                    .max(1e-6);
                let plane_tol = span * 5e-7;
                let mut other = Vec::new();
                for (slot, face) in mesh.boundary().iter().enumerate() {
                    if labels[face.element] != other_region {
                        continue;
                    }
                    let dot: f64 = (0..3).map(|d| face.outward_normal[d] * normal[d]).sum();
                    if dot > -1.0 + 1e-4 {
                        continue;
                    }
                    let mut f_min = [f64::INFINITY; 3];
                    let mut f_max = [f64::NEG_INFINITY; 3];
                    let mut on_plane = true;
                    for &v in &face.vertices {
                        let p = mesh.positions()[v as usize];
                        let dist: f64 = (0..3).map(|d| (p[d] - origin[d]) * normal[d]).sum();
                        if dist.abs() > plane_tol {
                            on_plane = false;
                            break;
                        }
                        for d in 0..3 {
                            f_min[d] = f_min[d].min(p[d]);
                            f_max[d] = f_max[d].max(p[d]);
                        }
                    }
                    if on_plane
                        && (0..3).all(|d| {
                            f_max[d] >= min_pt[d] - plane_tol && f_min[d] <= max_pt[d] + plane_tol
                        })
                    {
                        other.push(slot);
                    }
                }
                other
            };
        if side_a.is_empty() && !side_b.is_empty() {
            side_a = complete_opposing(&side_b, from_id);
        } else if side_b.is_empty() && !side_a.is_empty() {
            side_b = complete_opposing(&side_a, to_id);
        }
        if side_a.is_empty() || side_b.is_empty() {
            return Err(conduction_error(
                "project-conduction-interface-no-face-pair",
                format!(
                    "declared interface `{name}` between `{from}` and `{to}` did not resolve opposing boundary traces (from: {} faces, to: {} faces)",
                    side_a.len(),
                    side_b.len()
                ),
                "select the coplanar mating faces of the two joined regions explicitly",
            ));
        }
        resolved.push(ResolvedNonmatchingInterface {
            name: name.clone(),
            side_a,
            side_b,
        });
    }
    Ok(resolved)
}

fn lower_thermal_interfaces(
    spec: &ProjectSpec,
    cards: &CardPackSet,
    cx: &fs_exec::Cx<'_>,
    mesh: &fs_conduction::ConductionMesh,
    boundary: &fs_conduction::ThermalBoundary,
    resolution: &fs_project::ConductionInterfaceResolution,
    nonmatching: &[ResolvedNonmatchingInterface],
) -> Result<Option<fs_conduction::ThermalInterfaces>, SolveRefusal> {
    let surfaces = lower_thermal_interface_surfaces(spec, cards, resolution)?;
    let nonmatching_surfaces =
        lower_nonmatching_interface_surfaces(spec, cards, mesh, nonmatching)?;
    bind_thermal_interfaces(cx, mesh, boundary, surfaces, nonmatching_surfaces)
}

fn resolve_interface_resistance(
    spec: &ProjectSpec,
    library: &fs_project::CardLibrary,
    bindings: &fs_project::MaterialResolution,
    requirements: &BindingRequirements,
    name: &str,
) -> Result<fs_conduction::InterfaceResistance, SolveRefusal> {
    let binding = bindings
        .bindings
        .iter()
        .find(|binding| {
            matches!(&binding.target, BindingTarget::Interface(target) if target == name)
        })
        .ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-interface-card",
                format!("declared interface `{name}` has no resolved card binding"),
                "bind every declared interface to one admitted finite-resistance card",
            )
        })?;
    let property = binding
        .properties
        .iter()
        .find(|property| {
            property.property == fs_conduction::AREA_SPECIFIC_THERMAL_RESISTANCE_PROPERTY
        })
        .ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-interface-card",
                format!("interface `{name}` resolved no thermal-contact resistance"),
                "supply the property required by the thermal steady binding contract",
            )
        })?;
    let card = library.interface(&binding.card).ok_or_else(|| {
        conduction_error(
            "cli-solve-conduction-interface-card",
            format!("interface card {} for `{name}` is absent", binding.card),
            "supply the exact normalized interface pack used by material-resolve",
        )
    })?;
    let selected = parse_claim_id(&property.selected_claim, name)?;
    let claim = card.claims().claim(selected).ok_or_else(|| {
        conduction_error(
            "cli-solve-conduction-interface-card",
            format!("interface `{name}` selected claim is absent"),
            "resolve the interface against the supplied immutable card",
        )
    })?;
    // Binding already proves continuous support by this same claim.
    // Equal endpoints alone do not prove a piecewise-linear law constant.
    let interior_varies = match &claim.value {
        fs_matdb::PropertyValue::Curve {
            abscissa, knots, ..
        } if abscissa.as_str() == requirements.temperature_axis.as_str() => knots.iter().any(|(t, value)| {
            (binding.range_lo..=binding.range_hi).contains(t)
                && value.to_bits() != property.value_lo.to_bits()
        }),
        // A manufactured-state curve is evaluated at one fixed state.
        // Pressure/thickness knots are not temperatures, even if their
        // numerical coordinates happen to lie in the temperature range.
        _ => false,
    };
    if property.value_lo.to_bits() != property.value_hi.to_bits() || interior_varies {
        return Err(conduction_error(
            "cli-solve-conduction-interface-temperature-variation",
            format!(
                "interface `{name}` resistance is not constant over [{2}, {3}] K (endpoint values {0}, {1} m^2 K/W)",
                property.value_lo, property.value_hi, binding.range_lo, binding.range_hi
            ),
            "use a constant-within-validity contact claim until temperature-dependent contact is coupled into the nonlinear solve",
        ));
    }
    let declared = spec
        .interface_cards
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .find(|row| row.interface == name)
        .ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-interface-card",
                format!("resolved interface `{name}` has no original manufactured state"),
                "preserve the original interface binding through thermal lowering",
            )
        })?;
    let point = fs_project::interface_state::query_point(
        &declared.state,
        &requirements.temperature_axis,
        binding.range_lo,
        fs_project::interface_state::StatePoint::Nominal,
    )
    .map_err(|error| {
        conduction_error(
            "cli-solve-conduction-interface-card",
            format!("interface `{name}` query point refused: {}", error.detail),
            "repair the admitted temperature range or manufactured joint state",
        )
    })?;
    match binding.pinned_claim.as_deref() {
        Some(pin) => fs_conduction::InterfaceResistance::from_card_pinned(
            name,
            card,
            &point,
            parse_claim_id(pin, &format!("interface binding `{name}`"))?,
        ),
        None => fs_conduction::InterfaceResistance::from_card(
            name,
            card,
            &point,
            SelectionPolicy::SingleClaimOnly,
        ),
    }
    .map_err(|error| {
        conduction_error(
            "cli-solve-conduction-interface-card",
            format!("interface resistance for `{name}` refused: {error}"),
            "repair the selected contact claim or its validity range",
        )
    })
}

fn lower_thermal_interface_surfaces(
    spec: &ProjectSpec,
    cards: &CardPackSet,
    resolution: &fs_project::ConductionInterfaceResolution,
) -> Result<Vec<fs_conduction::InterfaceSurface>, SolveRefusal> {
    if resolution.pairs.is_empty() {
        return Ok(Vec::new());
    }
    let library = cards.library();
    let requirements = BindingRequirements::thermal_steady_v1();
    let bindings = resolve_bindings(spec, &library, &requirements);
    if !bindings.admissible() {
        let first = &bindings.violations[0];
        return Err(conduction_error(
            first.code,
            format!(
                "conduction interface material replay found {} violation(s); first: {}",
                bindings.violations.len(),
                first.what
            ),
            first.fix.clone(),
        ));
    }

    let mut pairs_by_interface = BTreeMap::<&str, Vec<fs_conduction::InterfaceFacePair>>::new();
    for pair in &resolution.pairs {
        pairs_by_interface
            .entry(&pair.interface)
            .or_default()
            .push(pair.face_pair());
    }
    let mut surfaces = Vec::with_capacity(pairs_by_interface.len());
    for (name, pairs) in pairs_by_interface {
        let resistance =
            resolve_interface_resistance(spec, &library, &bindings, &requirements, name)?;
        surfaces.push(
            fs_conduction::InterfaceSurface::new(name, pairs, resistance).map_err(|error| {
                conduction_error(
                    "cli-solve-conduction-interface-surface",
                    format!("interface surface `{name}` refused: {error}"),
                    "repair the exact interface pair lowering",
                )
            })?,
        );
    }
    Ok(surfaces)
}

fn lower_nonmatching_interface_surfaces(
    spec: &ProjectSpec,
    cards: &CardPackSet,
    mesh: &fs_conduction::ConductionMesh,
    nonmatching: &[ResolvedNonmatchingInterface],
) -> Result<Vec<fs_conduction::interface::NonmatchingSurface>, SolveRefusal> {
    if nonmatching.is_empty() {
        return Ok(Vec::new());
    }
    let library = cards.library();
    let requirements = BindingRequirements::thermal_steady_v1();
    let bindings = resolve_bindings(spec, &library, &requirements);
    if !bindings.admissible() {
        let first = &bindings.violations[0];
        return Err(conduction_error(
            first.code,
            format!(
                "conduction interface material replay found {} violation(s); first: {}",
                bindings.violations.len(),
                first.what
            ),
            first.fix.clone(),
        ));
    }
    let mut surfaces = Vec::with_capacity(nonmatching.len());
    for row in nonmatching {
        let resistance =
            resolve_interface_resistance(spec, &library, &bindings, &requirements, &row.name)?;
        // Compute planar scale matching `fs_conduction::interface::nonmatching::Bound::refine`
        // so `plane_tolerance_m / scale <= 1e-6` holds on millimeter-scale parts.
        let min_slot = row
            .side_a
            .iter()
            .chain(&row.side_b)
            .copied()
            .min()
            .expect("nonempty nonmatching interface");
        let origin = mesh.positions()[mesh.boundary()[min_slot].vertices[0] as usize];
        let mut scale = 0.0_f64;
        for &slot in row.side_a.iter().chain(&row.side_b) {
            for &v in &mesh.boundary()[slot].vertices {
                let p = mesh.positions()[v as usize];
                for d in 0..3 {
                    scale = scale.max((p[d] - origin[d]).abs());
                }
            }
        }
        let plane_tolerance_m = (scale * 5e-7).max(0.0);
        let options = fs_conduction::interface::NonmatchingOptions {
            plane_tolerance_m,
            coverage_relative_tolerance: 1e-6,
            max_pair_tests: 50_000_000,
            max_overlap_triangles: 500_000,
        };
        surfaces.push(
            fs_conduction::interface::NonmatchingSurface::new_partial_overlap(
                &row.name,
                row.side_a.clone(),
                row.side_b.clone(),
                resistance,
                options,
            )
            .map_err(|error| {
                conduction_error(
                    "cli-solve-conduction-interface-surface",
                    format!("nonmatching interface `{}` refused: {error}", row.name),
                    "ensure the declared mating traces are coplanar with opposing normals and positive overlap",
                )
            })?,
        );
    }
    Ok(surfaces)
}

fn bind_thermal_interfaces(
    cx: &fs_exec::Cx<'_>,
    mesh: &fs_conduction::ConductionMesh,
    boundary: &fs_conduction::ThermalBoundary,
    surfaces: Vec<fs_conduction::InterfaceSurface>,
    nonmatching: Vec<fs_conduction::interface::NonmatchingSurface>,
) -> Result<Option<fs_conduction::ThermalInterfaces>, SolveRefusal> {
    if surfaces.is_empty() && nonmatching.is_empty() {
        return Ok(None);
    }
    let bound = if nonmatching.is_empty() {
        fs_conduction::ThermalInterfaces::new(mesh, boundary, surfaces)
    } else {
        fs_conduction::ThermalInterfaces::with_nonmatching(cx, mesh, boundary, surfaces, nonmatching)
    };
    bound.map(Some).map_err(|error| {
        conduction_error(
            "cli-solve-conduction-interface-bind",
            format!("contact operator binding refused: {error}"),
            "ensure every declared contact trace has one card, positive coplanar overlap, and no external boundary law",
        )
    })
}

#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
/// Volumetricize through a one-entry, per-thread memo of the last result.
///
/// Meshing is a deterministic function of the PLC and the policy, and the
/// declared-input propagation re-solves the SAME geometry (boundary,
/// parameter and geometry vertices move values or, for geometry, positions on
/// the already-built topology). Re-meshing it for every vertex was over half
/// of a solve's wall time on a 3k-facet body. The key is the exact input
/// (float `Debug` is round-trip exact), so a hit returns the byte-identical
/// complex a fresh call would build; a requested cancellation is still
/// honoured before the cached complex is returned.
fn volumetricize_memo(
    ledger: &Ledger,
    run: SolveRunId,
    body: fs_mesh::UnverifiedPlc,
    policy: fs_mesh::VolumetricPolicy,
    cx: &fs_exec::Cx<'_>,
) -> Result<fs_mesh::AuditedLabeledTetComplex, fs_mesh::VolumetricError> {
    type Memo = Option<(SolveRunId, ContentHash, fs_mesh::AuditedLabeledTetComplex)>;
    thread_local! {
        static MEMO: std::cell::RefCell<Memo> = const { std::cell::RefCell::new(None) };
    }
    let key = hash_bytes(format!("{:?}", (&body, &policy)).as_bytes());
    let hit = MEMO.with(|memo| {
        memo.borrow()
            .as_ref()
            .filter(|(cached_run, cached_key, _)| *cached_run == run && *cached_key == key)
            .map(|(_, _, audited)| audited.clone())
    });
    if let Some(audited) = hit {
        cx.checkpoint()
            .map_err(|_| fs_mesh::VolumetricError::Mesh(fs_mesh::MeshError::Cancelled))?;
        return Ok(audited);
    }
    let audited =
        recompute_cache::volumetricize_with_ledger_cache(ledger, run, key, body, policy, cx)?;
    MEMO.with(|memo| *memo.borrow_mut() = Some((run, key, audited.clone())));
    Ok(audited)
}

/// Volumetricize one or more solid regions.
///
/// Always tries the combined PLC first so single-body and conforming
/// multi-region assemblies stay bit-identical to the original path. When an
/// assembly has two or more regions and combined recovery refuses (for example
/// non-conforming coplanar partial-overlap faces or touching edges across
/// multi-solid STL bodies) or leaves a quality-rejected sliver, each region is
/// volumetricized independently in its own compacted vertex space and merged
/// via [`fs_mesh::AuditedLabeledTetComplex::merge_disjoint`] while mapping
/// `source_faces` back to the combined parent-facet table.
#[allow(clippy::too_many_arguments)]
fn volumetricize_regions_memo(
    ledger: &Ledger,
    run: SolveRunId,
    positions: Vec<[f64; 3]>,
    regions: &[fs_mesh::RegionSpec],
    surfaces: &BTreeMap<String, AssignmentSurface>,
    policy: fs_mesh::VolumetricPolicy,
    adaptive_requested: bool,
    cx: &fs_exec::Cx<'_>,
) -> Result<fs_mesh::AuditedLabeledTetComplex, fs_mesh::VolumetricError> {
    // Two or more solid regions that share NO input facet (e.g. separate-piece,
    // partial-overlap, or touching-edge multi-solid STLs) must be meshed
    // independently so non-conforming coplanar contacts do not spend minutes in
    // combined segment recovery or synthesize undeclared coincident subfaces.
    // Single-body assemblies, cavities, and conforming multi-region assemblies
    // sharing at least one exact input facet stay on the unchanged combined path.
    let has_cavity = regions
        .iter()
        .any(|region| region.kind != fs_mesh::RegionKind::Solid);
    let mut facet_owners = BTreeMap::<[u32; 3], usize>::new();
    for region in regions {
        let mut local = BTreeSet::new();
        for &tri in &region.triangles {
            local.insert(sorted_face(tri));
        }
        for face in local {
            *facet_owners.entry(face).or_insert(0) += 1;
        }
    }
    let has_shared_facet = facet_owners.values().any(|&count| count >= 2);
    let disjoint_solids = regions.len() >= 2 && !has_cavity && !has_shared_facet;

    let combined = if disjoint_solids {
        None
    } else {
        let declared: Vec<Vec<[u32; 3]>> = surfaces
            .values()
            .map(|surface| surface.triangles.clone())
            .collect();
        let combined_body = fs_mesh::UnverifiedPlc::new(positions.clone(), regions.to_vec())
            .allowing_whole_walls(declared);
        let res = volumetricize_memo(ledger, run, combined_body, policy.clone(), cx);
        if regions.len() < 2 {
            return res;
        }
        let fallback_needed = match &res {
            Ok(audited) => {
                mesh_quality_refusal(&audited.labeled().quality(), adaptive_requested).is_some()
            }
            Err(fs_mesh::VolumetricError::Mesh(fs_mesh::MeshError::Cancelled)) => return res,
            Err(_) => true,
        };
        if !fallback_needed {
            return res;
        }
        Some(res)
    };

    let parent_by_facet: BTreeMap<[u32; 3], u32> = facet_owners
        .into_keys()
        .enumerate()
        .map(|(index, face)| (face, u32::try_from(index).expect("facet count fits u32")))
        .collect();

    let mut parts = Vec::with_capacity(regions.len());
    for region in regions {
        let mut global_to_local = BTreeMap::<u32, u32>::new();
        let mut local_positions = Vec::<[f64; 3]>::new();
        let mut local_to_global = Vec::<u32>::new();
        let mut local_triangles = Vec::with_capacity(region.triangles.len());
        let mut region_global_facets = BTreeSet::new();
        for &tri in &region.triangles {
            region_global_facets.insert(sorted_face(tri));
            let mut remapped = [0u32; 3];
            for (slot, &g_idx) in tri.iter().enumerate() {
                let l_idx = if let Some(&existing) = global_to_local.get(&g_idx) {
                    existing
                } else {
                    let next = u32::try_from(local_positions.len()).map_err(|_| {
                        fs_mesh::VolumetricError::Budget {
                            what: "vertices",
                            requested: local_positions.len(),
                            maximum: u32::MAX as usize,
                        }
                    })?;
                    local_positions.push(positions[g_idx as usize]);
                    local_to_global.push(g_idx);
                    global_to_local.insert(g_idx, next);
                    next
                };
                remapped[slot] = l_idx;
            }
            local_triangles.push(remapped);
        }
        let mut local_unique_facets = BTreeSet::new();
        for &tri in &local_triangles {
            local_unique_facets.insert(sorted_face(tri));
        }
        let mut parent_map = Vec::with_capacity(local_unique_facets.len());
        for l_face in local_unique_facets {
            let g_face = sorted_face([
                local_to_global[l_face[0] as usize],
                local_to_global[l_face[1] as usize],
                local_to_global[l_face[2] as usize],
            ]);
            parent_map.push(parent_by_facet[&g_face]);
        }
        let mut local_patches = Vec::new();
        for surface in surfaces.values() {
            let mut patch = Vec::new();
            for &tri in &surface.triangles {
                if region_global_facets.contains(&sorted_face(tri))
                    && let (Some(&a), Some(&b), Some(&c)) = (
                        global_to_local.get(&tri[0]),
                        global_to_local.get(&tri[1]),
                        global_to_local.get(&tri[2]),
                    )
                {
                    patch.push([a, b, c]);
                }
            }
            if !patch.is_empty() {
                local_patches.push(patch);
            }
        }
        let local_region = fs_mesh::RegionSpec {
            id: region.id,
            kind: region.kind,
            seed: region.seed,
            triangles: local_triangles,
        };
        let mut local_policy = policy.clone();
        local_policy.max_vertices = local_positions.len();
        let local_body = fs_mesh::UnverifiedPlc::new(local_positions, vec![local_region])
            .allowing_whole_walls(local_patches);
        let audited_part = match volumetricize_memo(ledger, run, local_body, local_policy, cx) {
            Ok(part) => part,
            Err(fs_mesh::VolumetricError::Mesh(fs_mesh::MeshError::Cancelled)) => {
                return Err(fs_mesh::VolumetricError::Mesh(
                    fs_mesh::MeshError::Cancelled,
                ));
            }
            Err(error) => return combined.unwrap_or(Err(error)),
        };
        parts.push((audited_part, Some(parent_map)));
    }
    match fs_mesh::AuditedLabeledTetComplex::merge_disjoint(parts) {
        Ok(merged) => Ok(merged),
        Err(error) => combined.unwrap_or(Err(error)),
    }
}

fn conduction_solve_receipt(
    ledger: &Ledger,
    spec: &ProjectSpec,
    cards: &CardPackSet,
    context: &StageContext,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    resume: bool,
    available_wall_s: f64,
    flow_override: Option<&FlowNetworkHandoff>,
    htc_scale: f64,
    conductivity_side: f64,
    geometry_side: f64,
) -> Result<ConductionStageProduct, SolveRefusal> {
    transient::admit(spec)?;
    let transient_requested = transient::requested(spec);
    let mixed_requested = spec
        .cooling
        .as_ref()
        .and_then(|c| c.conduction.as_ref())
        .is_some_and(natural::has_mixed_boundaries);
    // Output intent is admitted before geometry/numerical work. Propagation
    // vertices must not masquerade as the nominal report or repeat its adjoint.
    let adjoint_requested = nominal_adjoint::requested(spec)?
        && flow_override.is_none()
        && htc_scale == 1.0
        && conductivity_side == 0.0
        && geometry_side == 0.0;
    let mean_bound_requested = mean_bound::requested(spec)?
        && flow_override.is_none()
        && htc_scale == 1.0
        && conductivity_side == 0.0
        && geometry_side == 0.0;
    // The published field alone is bounded, never a propagation vertex.
    let range_wanted = !transient_requested
        && flow_override.is_none()
        && htc_scale == 1.0
        && conductivity_side == 0.0
        && geometry_side == 0.0
        && temperature_maximum_region(spec).is_some()
        && !surface_heat(spec)?.watts.is_empty();
    let temperature_contact = contact::prepare(spec, cards)?.map(std::sync::Arc::new);
    if temperature_contact.is_some() {
        contact::admit(spec, adjoint_requested, mean_bound_requested)?;
    }
    // A timed partial field is never published: the ordinary staged refusal
    // retains the last completed pipeline prefix. Successful receipts replay
    // numerically without making their identity depend on replay machine speed.
    let deadline = (!resume
        && (transient_requested
            || mixed_requested
            || temperature_contact.is_some()
            || spec
                .solver
                .as_ref()
                .is_some_and(|solver| solver.fidelity == SOLVER_FIDELITY_ADAPTIVE)))
    .then(|| (std::time::Instant::now(), available_wall_s));
    let check_deadline = || {
        if transient_requested {
            transient::check_deadline(deadline)
        } else if mixed_requested {
            if deadline.is_some_and(|(started, available_s)| {
                started.elapsed().as_secs_f64() >= available_s
            }) {
                Err(conduction_error(
                    "cli-solve-conduction-mixed-wall-budget",
                    "mixed steady convection exhausted the remaining solve-time budget between solid responses",
                    "increase budgets.solve-time and rerun; the accepted pipeline prefix remains retained",
                ))
            } else {
                Ok(())
            }
        } else if temperature_contact.is_some() {
            if deadline.is_some_and(|(started, available_s)| {
                started.elapsed().as_secs_f64() >= available_s
            }) {
                Err(conduction_error(
                    "cli-solve-conduction-contact-wall-budget",
                    "temperature-varying contact exhausted the remaining solve-time budget",
                    "increase budgets.solve-time and rerun; the accepted pipeline prefix remains retained",
                ))
            } else {
                Ok(())
            }
        } else {
            adaptive_deadline(deadline)
        }
    };
    let stage = SolveStage::Conduction;
    let cancelled = || {
        if resume {
            cancelled_resume_refusal(run)
        } else {
            cancelled_fresh_refusal(run, Some(stage))
        }
    };
    work.checkpoint(SolveEvidencePhase::AssignmentDerivation, None, 0)
        .map_err(|_| cancelled())?;
    check_deadline()?;
    let setup = spec
        .cooling
        .as_ref()
        .and_then(|cooling| cooling.conduction.as_ref())
        .ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-no-setup",
                "the project declares no explicit conduction setup",
                "declare region seeds and thermal boundary laws under cooling.conduction",
            )
        })?;
    // Admit only natural cards with a complete boundary-law tangent; mixed
    // comparisons retain both their coefficient and air-reference feedback.
    natural::admit_fidelity(spec, setup)?;
    // The patch-mean radiation closure retains its original physical laws in
    // both the primal and the complete enriched-goal comparison.
    let radiation = radiation::lower(spec, setup, cards)?;
    let geometry = spec.geometry.as_deref().unwrap_or(&[]);
    if geometry.len() != context.verified_imports.len()
        || geometry.len() != context.import_sources.len()
    {
        return Err(conduction_error(
            "cli-solve-conduction-import",
            "verified import entries, importer metadata, and project geometry differ in cardinality",
            "restart from a freshly attested import operation",
        ));
    }
    let limits = context.import_limits.ok_or_else(|| {
        conduction_error(
            "cli-solve-conduction-import",
            "the verified import context carries no assignment resource envelope",
            "restart from a freshly attested import operation",
        )
    })?;

    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let result = pool.scope(|arena| {
        let cx = fs_exec::Cx::new(
            work.gate,
            arena,
            fs_exec::StreamKey {
                seed: spec.seeds.as_ref().map_or(0, |seeds| seeds.root),
                kernel_id: 0x66_73_63_6f_6e_64_75_63,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        let mut library = ImportedMeshLibrary::new();
        let mut soups = BTreeMap::new();
        for (index, ((artifact, entry), source)) in geometry
            .iter()
            .zip(&context.verified_imports)
            .zip(&context.import_sources)
            .enumerate()
        {
            let bytes = read_parsed_import_artifact(
                ledger,
                work,
                entry.promoted_mesh,
                "promoted mesh",
                index,
                SolveEvidencePhase::PromotedMeshRead,
            )
            .map_err(|error| conduction_import_refusal(run, resume, error))?;
            let soup = fs_io::ply::read_ply(&bytes).map_err(|error| {
                conduction_error(
                    "cli-solve-conduction-import",
                    format!("promoted PLY for `{}` refused: {error}", artifact.role),
                    "re-run import so the retained artifact is canonical fs-io PLY",
                )
            })?;
            library.insert(
                artifact,
                soup.clone(),
                source.length_unit.clone(),
                source.named_groups.clone(),
            );
            soups.insert(artifact.role.clone(), soup);
        }
        let resolution =
            resolve_geometry_assignments(spec, &library, assignment_limits(limits), &cx);
        if work.is_requested() {
            return Err(cancelled());
        }
        if !resolution.admissible() {
            let first = &resolution.violations[0];
            return Err(conduction_error(
                first.code,
                format!(
                    "conduction assignment replay found {} violation(s); first: {}",
                    resolution.violations.len(),
                    first.what
                ),
                first.fix.clone(),
            ));
        }
        let (mut positions, mut surfaces) =
            build_conduction_surfaces(spec, &mut soups, resolution)?;
        let (mut regions, region_ids) = region_specs(spec, setup, &positions, &surfaces)?;
        match_joined_faces(
            spec,
            &region_ids,
            &mut positions,
            &mut regions,
            &mut surfaces,
            &cx,
        )
        .map_err(|_| cancelled())?;
        if context
            .import_sources
            .iter()
            .any(|source| source.length_unit != "m")
        {
            return Err(conduction_error(
                "cli-solve-conduction-length-unit",
                "the conduction stage currently admits promoted coordinates only in metres",
                "write the shape in metres (a file in mm times 0.001) and import it with `--unit m`",
            ));
        }
        let memory_bytes = spec
            .budgets
            .as_ref()
            .map_or(0, |budgets| budgets.memory_bytes);
        let adaptive_requested = spec.solver.as_ref()
            .is_some_and(|solver| solver.fidelity == SOLVER_FIDELITY_ADAPTIVE);
        let max_tets = usize::try_from(memory_bytes / 256)
            .unwrap_or(usize::MAX)
            .clamp(1, 4_000_000);
        // The recovery budget follows the same declared memory budget, with
        // the fixture-proven default as a FLOOR: a small declared budget
        // cannot starve recovery below today's behaviour, and a large one
        // lets real bodies (Steiner need grows with facet area over feature
        // size squared) recover instead of refusing at the fixture cap.
        let refinement = spec.solver.as_ref().and_then(|solver| {
            if solver.fidelity == SOLVER_FIDELITY_LADDER || solver.fidelity == SOLVER_FIDELITY_ADAPTIVE {
                Some(fs_mesh::RefinementOptions::default())
            } else {
                None
            }
        });
        let policy = fs_mesh::VolumetricPolicy {
            length_unit: "m".to_string(),
            recovery: recovery_budget(memory_bytes),
            max_vertices: positions.len(),
            max_tets,
            refinement,
        };
        let ladder_requested = spec
            .solver
            .as_ref()
            .is_some_and(|solver| solver.fidelity == SOLVER_FIDELITY_LADDER);
        let unrefined = ladder_requested.then(|| fs_mesh::VolumetricPolicy {
            refinement: None,
            ..policy.clone()
        });
        let volumetricized = |policy| {
            volumetricize_regions_memo(
                ledger,
                run,
                positions.clone(),
                &regions,
                &surfaces,
                policy,
                adaptive_requested,
                &cx,
            )
            .map_err(|error| match error {
                fs_mesh::VolumetricError::Mesh(fs_mesh::MeshError::Cancelled) => cancelled(),
                other => conduction_error(
                    "cli-solve-conduction-volumetricize",
                    format!("constrained volumetricization refused: {other}"),
                    "repair region surfaces/seeds or increase the declared memory budget",
                ),
            })
        };
        let mut audited = volumetricized(policy)?;
        // The points a ladder's base gets for better shapes can leave one element so thin that the first subdivision
        // falls below the angle floor. The mesh without them then takes its place, when it passes that step itself.
        let mut plain_base = false;
        if let Some(policy) = unrefined
            && !ladder_can_start(audited.labeled(), max_tets)
        {
            match volumetricized(policy) {
                Ok(other) if ladder_can_start(other.labeled(), max_tets) => {
                    audited = other;
                    plain_base = true;
                }
                Err(error) if error.code == "cli-solve-cancelled" => return Err(error),
                _ => {}
            }
        }
        let ladder_region = ladder_target_region(spec, &region_ids);
        // The published solve bounds its maximum's roundoff; the propagation's
        // perturbed re-solves (which arrive with a flow override) do not.
        let roundoff_wanted = !transient_requested && temperature_contact.is_none()
            && setup.enclosure_radiation.is_none()
            && flow_override.is_none() && temperature_maximum_region(spec).is_some();
        // One solid solve on one rung of the h-ladder. Everything below the
        // volumetric audit depends on the rung's complex (element materials,
        // the region-owned mesh, source lumping, interface lowering, boundary
        // lowering by parent facet, the conjugate exchange), so it is one
        // function of the labeled complex and runs once per rung.
        let spatial_time_work = transient::spatial::SpatialWork::new(spec)?;
        let solve_rung = |labeled: &fs_mesh::LabeledTetComplex| -> Result<RungSolved, SolveRefusal> {
        check_deadline()?;
        let census = labeled.quality();
        // A ladder measures the error of the answer the base mesh gives, so
        // it starts from every mesh a single solve accepts, and each rung is
        // held to the same floor. MEASURED 2026-12-22: uniform refinement
        // leaves the chip heatsink at 1.12 deg on all three rungs and takes
        // the plain one from 6.08 to 5.27 deg.
        if let Some((what, fix)) = mesh_quality_refusal(&census, adaptive_requested) {
            return Err(conduction_error(
                "cli-solve-conduction-mesh-quality",
                what,
                fix,
            ));
        }
        let labels: Vec<u32> = labeled
            .region_of_tet()
            .iter()
            .map(|region| region.0)
            .collect();
        let (table, region_to_material, fallback) =
            material_models(spec, cards, &region_ids, conductivity_side)?;
        let element_materials =
            fs_conduction::ElementMaterials::from_region_ids(table, &labels, &region_to_material)
                .map_err(|error| {
                conduction_error(
                    "cli-solve-conduction-operator",
                    format!("heterogeneous material assignment refused: {error}"),
                    "repair region labels or material bindings",
                )
            })?;
        let mesh = fs_conduction::ConductionMesh::new_region_owned(
            TetComplex::from_tets(labeled.positions().len(), labeled.tets().to_vec()),
            labeled.positions().to_vec(),
            &labels,
        )
        .map_err(|error| {
            conduction_error(
                "cli-solve-conduction-operator",
                format!("region-owned conduction mesh binding refused: {error}"),
                "repair the audited tet complex or its region labels",
            )
        })?;
        element_materials.validate_for(&mesh).map_err(|error| {
            conduction_error(
                "cli-solve-conduction-operator",
                format!("heterogeneous material assignment does not fit the mesh: {error}"),
                "report the inconsistent region-owned mesh lowering",
            )
        })?;
        // A Geometry vertex re-solve moves every declared surface offset to one
        // bound on the SAME topology, so the nominal lowering (coordinate
        // keyed) stays valid while the solve, the source and the wetted
        // areas see the perturbed geometry.
        let perturbed = if geometry_side == 0.0 {
            None
        } else {
            Some(offset_mesh(spec, &mesh, &labels, &region_ids, geometry_side)?)
        };
        let solve_mesh = perturbed.as_ref().unwrap_or(&mesh);
        let source =
            conduction_source(spec, solve_mesh, &labels, &region_ids, &audited, perturbed.is_some())?;
        let surface_heat_inputs = surface_heat(spec)?;
        let interface_resolution = resolve_conduction_interface_pairs(
            spec,
            &library,
            assignment_limits(limits),
            ConductionInterfaceLimits {
                max_source_faces: ConductionInterfaceLimits::DEFAULT
                    .max_source_faces
                    .min(u64::try_from(limits.max_selected_faces).unwrap_or(u64::MAX)),
            },
            &mesh,
            &cx,
        );
        if work.is_requested() {
            return Err(cancelled());
        }
        let nonmatching_interfaces = if interface_resolution.admissible() {
            Vec::new()
        } else if temperature_contact.is_none()
            && interface_resolution
                .violations
                .iter()
                .all(|v| v.code == "project-conduction-interface-no-face-pair")
        {
            resolve_nonmatching_interfaces(
                spec,
                &mesh,
                &labels,
                labeled,
                &surfaces,
                &regions,
                &region_ids,
            )?
        } else {
            let first = &interface_resolution.violations[0];
            return Err(conduction_error(
                first.code,
                format!(
                    "conduction interface lowering found {} violation(s); first: {}",
                    interface_resolution.violations.len(),
                    first.what
                ),
                first.fix.clone(),
            ));
        };
        if perturbed.is_some()
            && (!interface_resolution.pairs.is_empty() || !nonmatching_interfaces.is_empty())
        {
            return Err(conduction_error(
                "cli-solve-geometry-offset-interfaces",
                "a surface-offset vertex cannot yet move a body that carries contact interfaces",
                "declare no surface offset on contact-coupled artifacts until interface geometry is perturbed consistently",
            ));
        }
        let interface_faces = interface_resolution
            .pairs
            .iter()
            .flat_map(|pair| [pair.from_boundary_slot, pair.to_boundary_slot])
            .chain(
                nonmatching_interfaces
                    .iter()
                    .flat_map(|row| row.side_a.iter().chain(&row.side_b).copied()),
            )
            .map(|slot| coordinate_face_key(mesh.positions(), mesh.boundary()[slot].vertices))
            .collect::<BTreeSet<_>>();
        // One solid solve against a given set of derived Robin rows (empty
        // when no airflow-convection law is declared). The conjugate
        // exchange calls it once per outer iteration and once more at the
        // converged references so the published field is exactly the one
        // the balance audit describes.
        let temperature_contact_fragment = std::cell::RefCell::new(None);
        let temperature_contact_work = std::cell::RefCell::new(contact::Work::default());
        // Complete contact adjoints re-query the original wall laws and march
        // actual air references before enforcing the unchanged physical gate.
        let strict_boundary_feedback = adaptive_requested
            || (adjoint_requested && temperature_contact.is_some());
        let mut solid_config = fs_conduction::SolveConfig::default();
        if let Some(solver) = &spec.solver {
            solid_config.stop.residual_rtol = solver.tolerance_rel;
            // Keep recomputed Krylov error below the declared nonlinear stop.
            solid_config.linear.tolerance = (solver.tolerance_rel * 1e-2).max(1e-13);
        }
        // The rounding bound of a still-air part goes through the derivative of
        // the complete system, which admits only a state at the linear
        // tolerance. Where the conductivity follows the temperature, the
        // declared nonlinear stop alone is looser than that. Its passes also go
        // on from the field of the pass before, and with the looser stop the
        // last ones would accept that field without a step.
        let still_air_passes = !transient_requested
            && temperature_contact.is_none()
            && conjugate::airflow_laws(setup)?.is_empty()
            && !natural::natural_laws(setup)?.is_empty();
        if adaptive_requested || still_air_passes {
            // Leave room below the physical gate of the enriched comparison
            // and of that derivative.
            solid_config.stop.residual_rtol = solid_config.linear.tolerance * 0.5;
            solid_config.stop.residual_atol = 0.0;
            solid_config.stop.step_atol = 0.0;
            solid_config.linear.tolerance *= 0.1;
        }
        if let Some(envelope) = &spec.envelope {
            solid_config.initial = fs_conduction::InitialGuess::Uniform(
                (envelope.ambient_lo.value + envelope.ambient_hi.value) / 2.0,
            );
        }
        // A kelvin-only outer stop can exceed the original contact watt gate
        // on high-conductance walls. Share the primal's exact allowance with
        // the physical boundary iterations, without relaxing the comparison.
        let contact_boundary_tolerance = if adaptive_requested && temperature_contact.is_some() {
            Some(contact::watt_tolerance(&cx, solve_mesh, &source, &solid_config)?)
        } else { None };
        // The passes differ only in the film coefficient. The stop is measured
        // from a fixed reference field, so where a pass starts changes its work
        // and not its accuracy.
        let last_field = std::cell::RefCell::new(None::<Vec<f64>>);
        let solve_once = |derived: &BTreeMap<String, (f64, f64)>| -> Result<
            radiation::SolidSolution,
            SolveRefusal,
        > {
            check_deadline()?;
            let lowering = conduction_boundary(
                setup,
                &mesh,
                solve_mesh,
                labeled,
                &surfaces,
                &regions,
                &interface_faces,
                derived,
                &surface_heat_inputs,
            )?;
            let boundary = lowering.boundary;
            let interfaces = if temperature_contact.is_none() {
                lower_thermal_interfaces(
                    spec,
                    cards,
                    &cx,
                    &mesh,
                    &boundary,
                    &interface_resolution,
                    &nonmatching_interfaces,
                )?
            } else { None };
            let mut config = solid_config.clone();
            if let Some(field) = last_field.borrow().as_ref() {
                config.initial = fs_conduction::InitialGuess::Free(Vec::clone(field));
            }
            let problem = fs_conduction::ConductionProblem {
                mesh: solve_mesh,
                boundary: &boundary,
                material: &fallback,
                element_materials: Some(&element_materials),
                source: &source,
            };
            if let Some(contacts) = &temperature_contact {
                let (solid, receipt) = contacts.solve(&cx, problem, &interface_resolution,
                    config, limits.max_selected_faces, radiation.as_ref(),
                    &mut temperature_contact_work.borrow_mut())?;
                check_deadline()?;
                *temperature_contact_fragment.borrow_mut() = Some(receipt);
                return Ok(solid);
            }
            let solved = radiation::solve(&cx, problem, interfaces.as_ref(), config, radiation.as_ref())
            .map_err(|error| match error {
                fs_conduction::ConductionError::Cancelled { .. } => cancelled(),
                other => steady_solve_refusal(other),
            })?;
            if still_air_passes {
                let free = fs_conduction::DofMap::new(&boundary, solve_mesh.vertex_count())
                    .map_err(|error| conduction_error(
                        "cli-solve-conduction-solve",
                        format!("the free vertices of the solved boundary cannot be listed: {error}"),
                        "report the boundary binding defect",
                    ))?;
                *last_field.borrow_mut() = Some(free.gather(&solved.conduction.temperature));
            }
            Ok(solved)
        };
        let laws = conjugate::airflow_laws(setup)?;
        // Apply a discrepancy vertex to the constitutive law, not only its
        // initial/final Robin row. Every Picard update must retain this scale.
        let natural_laws = natural::natural_laws_scaled(setup, htc_scale)?;
        let airflow_path = if laws.is_empty() {
            None
        } else {
            let handoff = flow_override.or(context.flow_network.as_ref()).ok_or_else(|| {
                conduction_error(
                    "cli-solve-conduction-airflow-no-flow-network",
                    "an airflow-convection law is declared but the flow-network stage handed off no operating point",
                    "resume from or rerun the flow-network producer before the conduction stage",
                )
            })?;
            // Area pass: lower the partition once with placeholder rows
            // (unit coefficient at the inlet) purely to read each target's
            // retained exterior area; nothing is solved against them.
            let mut placeholder: BTreeMap<String, (f64, f64)> = laws
                .iter()
                .map(|law| (law.target.clone(), (1.0, law.inlet_temperature_k)))
                .collect();
            if !natural_laws.is_empty() {
                let pressure_pa = spec.envelope.as_ref().map_or(101_325.0, |e| e.pressure.value);
                let coefficients = natural::initial_coefficients(&natural_laws, pressure_pa)?;
                placeholder.extend(natural_laws.iter().map(|law| {
                    (law.target.clone(), (coefficients[&law.target], law.ambient_k))
                }));
            }
            let placeholder_lowering = conduction_boundary(
                setup,
                &mesh,
                solve_mesh,
                labeled,
                &surfaces,
                &regions,
                &interface_faces,
                &placeholder,
                &surface_heat_inputs,
            )?;
            let areas = placeholder_lowering.target_area_m2;
            let path = conjugate::derive_air_path(
                &laws,
                &handoff.operating,
                handoff.air_density_kg_m3,
                |target| areas.get(target).copied(),
                htc_scale,
            )?;
            Some(path)
        };
        let mut natural_fragment = None;
        let mut transient_fragment = None;
        let mut transient_energy_w = None;
        let (solid, conjugate_fragment, derived_boundary, air_paths) = if transient_requested {
            // This initial boundary supplies each card-derived coefficient.
            // The transient owner replaces its references in every counted
            // air/solid response while retaining one physical old field.
            let mut initial_derived = airflow_path.as_ref().map_or_else(BTreeMap::new, |path| {
                let inlets: BTreeMap<_, _> = laws.iter()
                    .map(|law| (law.target.as_str(), law.inlet_temperature_k)).collect();
                path.segments.iter().map(|segment| {
                    (segment.target.clone(), (segment.htc_w_m2_k, inlets[segment.target.as_str()]))
                }).collect()
            });
            let pressure_pa = spec.envelope.as_ref().map_or(101_325.0, |e| e.pressure.value);
            if !natural_laws.is_empty() {
                let coefficients = natural::initial_coefficients(&natural_laws, pressure_pa)?;
                initial_derived.extend(natural_laws.iter().map(|law| {
                    (law.target.clone(), (coefficients[&law.target], law.ambient_k))
                }));
            }
            let boundary = conduction_boundary(
                setup, &mesh, solve_mesh, labeled, &surfaces, &regions, &interface_faces,
                &initial_derived, &surface_heat_inputs,
            )?.boundary;
            let interfaces = if temperature_contact.is_none() {
                lower_thermal_interfaces(
                    spec,
                    cards,
                    &cx,
                    &mesh,
                    &boundary,
                    &interface_resolution,
                    &nonmatching_interfaces,
                )?
            } else { None };
            let transient_contacts = temperature_contact.as_ref().map(|prepared| {
                prepared.bind(&cx, solve_mesh, &boundary, &interface_resolution,
                    limits.max_selected_faces)
            }).transpose()?;
            let mut linear = fs_conduction::LinearConfig::default();
            if let Some(solver) = &spec.solver {
                linear.tolerance = (solver.tolerance_rel * 1e-2).max(1e-13);
            }
            let problem = fs_conduction::ConductionProblem {
                mesh: solve_mesh, boundary: &boundary, material: &fallback,
                element_materials: Some(&element_materials), source: &source,
            };
            if let Some(study) = &spatial_time_work {
                study.begin_rung()?;
            }
            let time = transient::solve(
                &cx, spec, problem, interfaces.as_ref(), transient_contacts.as_ref(),
                temperature_contact.as_ref().is_some_and(|prepared| prepared.supports_coupled_newton()),
                interface_resolution.pairs.len(),
                &labels, &region_ids,
                radiation.as_ref(), airflow_path.as_ref(), &natural_laws,
                pressure_pa, linear, deadline,
            )?;
            if let Some(study) = &spatial_time_work {
                study.finish_rung(time.temporal_half_width_k)?;
            }
            transient_energy_w = Some((time.endpoint_storage_w, time.endpoint_energy_residual_w));
            transient_fragment = Some(time.receipt);
            natural_fragment = time.natural_receipt;
            // The spatial-study owner retains this rung's temporal evidence.
            // A single trajectory still cannot fill full Discretization.
            (time.solution, time.conjugate_receipt, time.derived_boundary,
                airflow_path.as_ref().map_or_else(Vec::new, conjugate::ConjugatePath::air_paths))
        } else if !laws.is_empty() && !natural_laws.is_empty() {
            let path = airflow_path.as_ref().expect("declared airflow was lowered");
            let pressure_pa = spec.envelope.as_ref().map_or(101_325.0, |e| e.pressure.value);
            let mixed = natural::solve_mixed_steady(
                &cx, &natural_laws, pressure_pa, path,
                strict_boundary_feedback.then(|| spec.solver.as_ref().map_or(
                    fs_conduction::LinearConfig::default().tolerance,
                    |solver| (solver.tolerance_rel * 1e-2).max(1e-13),
                )),
                contact_boundary_tolerance,
                solve_once,
            )?;
            natural_fragment = Some(mixed.natural_receipt);
            let exchange = mixed.exchange;
            let fragment = conjugate::receipt_fragment(path, &exchange.outcome)?;
            (exchange.solid, Some(fragment), exchange.derived, path.air_paths())
        } else if laws.is_empty()
            && !natural_laws.is_empty()
        {
            // Natural convection: h depends on the solved wall-to-ambient
            // difference; Picard on the card until every h settles.
            let pressure_pa = spec.envelope.as_ref().map_or(101_325.0, |e| e.pressure.value);
            let mut htc = natural::initial_coefficients(&natural_laws, pressure_pa)?;
            // The goal owner checks the COMPLETE physical residual, not only
            // the last frozen Robin solve. Leave room below its stricter gate.
            let natural_tolerance = if strict_boundary_feedback {
                let goal_tolerance = spec.solver.as_ref().map_or(
                    fs_conduction::LinearConfig::default().tolerance,
                    |solver| (solver.tolerance_rel * 1e-2).max(1e-13),
                );
                natural::TOLERANCE_REL.min(goal_tolerance * 0.1)
            } else { natural::TOLERANCE_REL };
            let mut iterations = 0usize;
            loop {
                iterations += 1;
                let derived: BTreeMap<String, (f64, f64)> = natural_laws
                    .iter()
                    .map(|law| (law.target.clone(), (htc[&law.target], law.ambient_k)))
                    .collect();
                let solution = solve_once(&derived)?;
                let mut next = BTreeMap::new();
                let mut converged = Vec::with_capacity(natural_laws.len());
                let mut worst = 0.0f64;
                let mut boundary_heat_change_w = 0.0f64;
                for law in &natural_laws {
                    let flux = solution
                        .convective_robin_fluxes()
                        .iter()
                        .find(|flux| flux.region == law.target)
                        .ok_or_else(|| {
                            conduction_error(
                                "cli-solve-conduction-natural-region",
                                format!("the conduction report has no Robin decomposition for `{}`", law.target),
                                "report the driver defect; every natural-convection target lowers to a Robin region",
                            )
                        })?;
                    let coefficient = natural::coefficient(
                        law,
                        flux.mean_wall_temperature_k - law.ambient_k,
                        pressure_pa,
                    )?;
                    let current = htc[&law.target];
                    worst = worst.max((coefficient.htc_w_m2_k - current).abs() / current);
                    boundary_heat_change_w += (coefficient.htc_w_m2_k - current).abs()
                        * flux.area_m2 * (flux.mean_wall_temperature_k - law.ambient_k).abs();
                    next.insert(law.target.clone(), coefficient.htc_w_m2_k);
                    converged.push(natural::Converged {
                        law: law.clone(),
                        coefficient,
                        mean_wall_k: flux.mean_wall_temperature_k,
                        heat_rate_w: flux.heat_rate_w,
                    });
                }
                if worst <= natural_tolerance && contact_boundary_tolerance.is_none_or(
                    |tolerance| boundary_heat_change_w.is_finite()
                        && boundary_heat_change_w <= tolerance * 0.25,
                ) {
                    natural_fragment = Some(natural::receipt_fragment(&converged, iterations)?);
                    break (solution, None, derived, Vec::new());
                }
                if iterations >= natural::MAX_ITERATIONS {
                    return Err(conduction_error(
                        "cli-solve-conduction-natural-unconverged",
                        format!(
                            "the natural-convection fixed point moved h by {worst:e} (relative) after {iterations} iterations"
                        ),
                        "report the driver defect with the project; the map is a strong contraction for heated walls",
                    ));
                }
                htc = next;
            }
        } else if laws.is_empty() {
            (solve_once(&BTreeMap::new())?, None, BTreeMap::new(), Vec::new())
        } else {
            let path = airflow_path.as_ref().expect("declared airflow was lowered");
            let exchange = conjugate::solve_steady_exchange(
                &cx, path, strict_boundary_feedback, contact_boundary_tolerance, solve_once,
            )?;
            let fragment = conjugate::receipt_fragment(path, &exchange.outcome)?;
            (exchange.solid, Some(fragment), exchange.derived, path.air_paths())
        };
        let radiation_fragment = solid.radiation_receipt(radiation.as_ref())?;
        let radiation_patches = solid.radiation_patches();
        let enclosure = solid.enclosure_model().cloned();
        let open_enclosure = solid.open_enclosure_model().map(|(model, bath)| (model.clone(), bath));
        let radiating_boundary = solid.combined_boundary;
        let solution = solid.conduction;
        let interface_evidence = if !interface_resolution.pairs.is_empty() {
            Some(interface_evidence_bytes(run, &interface_resolution)?)
        } else if !nonmatching_interfaces.is_empty() {
            Some(nonmatching_interface_evidence_bytes(
                run,
                &nonmatching_interfaces,
            )?)
        } else {
            None
        };
        let surface_slots = if surface_heat_inputs.names.is_empty() {
            BTreeMap::new()
        } else {
            conduction_boundary(setup, &mesh, solve_mesh, labeled, &surfaces, &regions,
                &interface_faces, &derived_boundary, &surface_heat_inputs)?.surface_slots
        };
        let surface_fragment = if surface_heat_inputs.watts.is_empty() {
            None
        } else {
            // Each powered surface's measured area and delivered watts, plus
            // the hottest vertex: the footprint falsifiers (area equals the
            // declared patch; moving the patch moves the hot spot).
            let areas = conduction_boundary(setup, &mesh, solve_mesh, labeled, &surfaces, &regions,
                &interface_faces, &derived_boundary, &surface_heat_inputs)?.target_area_m2;
            let finite = |value: f64| {
                canonical_f64(value).ok_or_else(|| {
                    conduction_error(
                        "cli-solve-conduction-nonfinite",
                        format!("surface heat evidence is non-finite ({value})"),
                        "report the solver defect; non-finite evidence is never published",
                    )
                })
            };
            let mut rows = Vec::new();
            for (name, &watts) in &surface_heat_inputs.watts {
                let area = areas.get(name).copied().unwrap_or(f64::NAN);
                rows.push(format!(
                    "{{\"name\":{},\"watts\":{},\"area_m2\":{},\"flux_w_per_m2\":{}}}",
                    json_string(name),
                    finite(watts)?,
                    finite(area)?,
                    finite(watts / area)?,
                ));
            }
            let hottest = solution
                .temperature
                .iter()
                .enumerate()
                .fold(0, |best, (index, &t)| if t > solution.temperature[best] { index } else { best });
            let [x, y, z] = solve_mesh.positions()[hottest];
            Some(format!(
                "{{\"surfaces\":[{}],\"hottest_vertex_m\":[{},{},{}]}}",
                rows.join(","),
                finite(x)?,
                finite(y)?,
                finite(z)?,
            ))
        };
        let adjoint_data = if adaptive_requested || roundoff_wanted || adjoint_requested || mean_bound_requested || range_wanted {
            let boundary = conduction_boundary(setup, &mesh, solve_mesh, labeled, &surfaces, &regions,
                &interface_faces, &derived_boundary, &surface_heat_inputs)?.boundary;
            let interface_surfaces = if temperature_contact.is_none() {
                lower_thermal_interface_surfaces(spec, cards, &interface_resolution)?
            } else { Vec::new() };
            let nonmatching_surfaces = if temperature_contact.is_none() {
                lower_nonmatching_interface_surfaces(spec, cards, &mesh, &nonmatching_interfaces)?
            } else { Vec::new() };
            let interfaces = bind_thermal_interfaces(
                &cx,
                &mesh,
                &boundary,
                interface_surfaces.clone(),
                nonmatching_surfaces,
            )?;
            let retained_contact = temperature_contact.as_ref().map(|prepared| {
                // Both steady contact owners publish their original physical
                // watt allowance here after checking residual and heat closure.
                contact::Retained::new(std::sync::Arc::clone(prepared),
                    interface_resolution.clone(), solution.report.residual_threshold)
            }).transpose()?;
            let mut linear = fs_conduction::LinearConfig::default();
            if let Some(solver) = &spec.solver {
                linear.tolerance = (solver.tolerance_rel * 1e-2).max(1e-13);
            }
            Some(RungAdjointData {
                boundary, interfaces,
                temperature_contact: retained_contact,
                #[cfg(feature = "thermal-verification")]
                interface_surfaces,
                source,
                materials: element_materials, fallback, linear, air_paths,
                radiating_boundary, radiation_patches, enclosure, open_enclosure,
                enclosure_heat_tolerance_w: setup.enclosure_radiation.as_ref()
                    .map(|declaration| declaration.heat_tolerance.value),
                #[cfg(feature = "thermal-verification")]
                still_air: (natural_laws.clone(),
                    spec.envelope.as_ref().map_or(101_325.0, |e| e.pressure.value)),
                natural_goal: if adaptive_requested && !natural_laws.is_empty() {
                    Some(natural::adaptive::NaturalGoal::new(natural_laws,
                        spec.envelope.as_ref().map_or(101_325.0, |e| e.pressure.value),
                        memory_bytes)?)
                } else { None },
            })
        } else { None };
        check_deadline()?;
        let mut solved = RungSolved {
            census,
            // QoIs and rebuilt operators must retain the geometry actually solved.
            mesh: perturbed.unwrap_or(mesh),
            solution,
            labels,
            interface_pair_count: interface_resolution.pairs.len(),
            interface_evidence,
            conjugate_fragment,
            radiation_fragment,
            surface_fragment,
            natural_fragment,
            transient_fragment,
            transient_energy_w,
            temperature_contact_fragment: temperature_contact_fragment.into_inner(),
            surface_slots,
            adjoint_data,
            algebraic: algebraic::MaximumEvidence::default(),
        };
        if roundoff_wanted && let Some(region) = temperature_maximum_region(spec) {
            let evidence = algebraic::maximum_term(
                &cx, &mut solved, region, &region_ids, memory_bytes,
                spec.budgets.as_ref().expect("admitted solve budgets").accuracy_rel,
                coolest_declared_temperature(setup), work,
            )?;
            solved.algebraic = evidence;
        }
        check_deadline()?;
        Ok(solved)
        };
        // The h-ladder: rung 0 is the audited base; every further rung is one
        // uniform 1->8 refinement (fs-mesh CONTRACT item 16), taken while the
        // next rung still fits the declared memory budget and the ladder is
        // short of LADDER_RUNGS. Each solve rebuilds region-owned traces and
        // resolves their subtriangles against the declared source faces, so
        // finite contact, boundary laws and source ownership survive refinement.
        let mut complex = audited.labeled().clone();
        let mut solved = solve_rung(&complex)?;
        let mut adaptive_discretization: Option<LadderDiscretization> = None;
        let adaptive_fragment = if adaptive_requested {
            let budgets = spec.budgets.as_ref().expect("admitted solve budgets");
            let (adaptive_complex, adaptive_solved, receipt, estimate) = adaptive_study(
                &cx, complex, solved, ladder_region, budgets.accuracy_rel,
                coolest_declared_temperature(setup), max_tets, memory_bytes, work, deadline, &solve_rung,
            )?;
            complex = adaptive_complex;
            solved = adaptive_solved;
            adaptive_discretization = estimate;
            Some(receipt)
        } else { None };
        let mut rungs = vec![ladder_row(0, &complex, &solved, ladder_region)];
        let mut ladder_stop: &'static str = "complete";
        let trace_ladder = std::env::var_os("FS_CLI_TRACE_LADDER").is_some();
        // The guaranteed range holds for the solved shape, whichever of its meshes proves
        // it: the finest one it is affordable on is kept where the published one is not.
        let mut proving: Option<RungSolved> = None;
        loop {
            if !ladder_requested {
                ladder_stop = if adaptive_requested {
                    // Nonuniform adaptive history has its own receipt and must
                    // never be interpreted as a uniform Richardson ladder.
                    "fidelity-adaptive-study"
                } else {
                    "fidelity-single-rung"
                };
                break;
            }
            if rungs.len() >= LADDER_RUNGS {
                break;
            }
            if complex.tets().len().saturating_mul(8) > max_tets {
                ladder_stop = "memory-budget";
                break;
            }
            if spatial_time_work.as_ref().is_some_and(|study| !study.can_start_rung()) {
                ladder_stop = "time-step-budget";
                break;
            }
            if work.is_requested() {
                return Err(cancelled());
            }
            let finer = complex.refine_uniform();
            // One subdivision can split a thin element of an accepted mesh into thinner ones. The meshes solved
            // so far keep their answer then, as they do when the next one does not fit the memory budget.
            if mesh_quality_refusal(&finer.quality(), adaptive_requested).is_some() {
                ladder_stop = "mesh-quality";
                break;
            }
            complex = finer;
            let rung_started = std::time::Instant::now();
            let finer = solve_rung(&complex).map_err(|error| {
                if matches!(error.code, "cli-solve-cancelled" | "cli-solve-work-envelope") {
                    error
                } else {
                    conduction_error(
                        error.code,
                        format!(
                            "h-ladder rung {} ({} tets, {} vertices): {}",
                            rungs.len(),
                            complex.tets().len(),
                            complex.positions().len(),
                            error.what
                        ),
                        error.fix,
                    )
                }
            })?;
            let coarser = std::mem::replace(&mut solved, finer);
            if range_wanted
                && peak_limit::affordable(&coarser.mesh, memory_bytes).is_ok()
                && peak_limit::affordable(&solved.mesh, memory_bytes).is_err()
            {
                proving = Some(coarser);
            }
            rungs.push(ladder_row(rungs.len(), &complex, &solved, ladder_region));
            if trace_ladder {
                let row = rungs[rungs.len() - 1];
                eprintln!(
                    "TRACE ladder rung {}: {} tets, {} vertices, h {:.4e} m, T_max {:.6} K, {} Krylov iterations, {:.2}s",
                    row.rung,
                    row.tets,
                    row.vertices,
                    row.h_m,
                    row.t_max_k,
                    row.krylov_iterations,
                    rung_started.elapsed().as_secs_f64()
                );
            }
        }
        let mut estimate = richardson(&rungs, ladder_stop);
        if plain_base {
            estimate.detail.push_str(
                "; the base mesh has no points added for shape, because the first subdivision of the one with them fell below the angle floor",
            );
        }
        let space_time = spatial_time_work.as_ref()
            .map(|study| study.report(&estimate)).transpose()?;
        let roundoff = match temperature_maximum_region(spec) {
            Some(region) if roundoff_wanted => Some(roundoff_term(&cx, spec, &solved, region, &region_ids, work)?),
            _ => None,
        };
        check_deadline()?;
        // Only the final accepted rung is linearized. No coarse/provisional
        // field, reconstructed surrogate, or additional primal is published.
        let nominal_adjoint_fragment = if adjoint_requested {
            Some(nominal_adjoint::extract(&cx, spec, &solved, &region_ids, &audited, work)?)
        } else { None };
        let mean_bound_fragment = if mean_bound_requested {
            Some(mean_bound::extract(&cx, spec, cards, &solved, &region_ids, work)?)
        } else { None };
        let range = match rungs.last() {
            Some(published) if range_wanted => peak_limit::extract(
                &cx, &solved, proving.as_ref(), published.t_max_k, region_ids.len(), memory_bytes, work)?,
            _ => None,
        };
        check_deadline()?;
        Ok((audited, solved, region_ids, rungs, estimate, space_time, adaptive_fragment, adaptive_discretization, roundoff, nominal_adjoint_fragment, mean_bound_fragment, range))
    })?;
    let (
        audited,
        solved,
        region_ids,
        ladder_rungs,
        ladder_estimate,
        space_time,
        adaptive_fragment,
        adaptive_discretization,
        roundoff,
        nominal_adjoint_fragment,
        mean_bound_fragment,
        range,
    ) = result;
    let nominal_adjoint_fragment = nominal_adjoint_fragment.map_or_else(String::new, |receipt| {
        format!(",\"nominal_adjoint\":{receipt}")
    });
    let mean_bound_fragment = mean_bound_fragment.map_or_else(String::new, |receipt| {
        format!(",\"volume_mean_bound\":{receipt}")
    });
    let (range_fragment, range_discretization) = range.map_or_else(
        || (String::new(), None),
        |range| {
            (
                format!(",\"hottest_point\":{}", range.receipt),
                range.discretization,
            )
        },
    );
    let RungSolved {
        census,
        mesh,
        solution,
        labels: element_regions,
        interface_pair_count,
        interface_evidence,
        conjugate_fragment,
        radiation_fragment,
        surface_fragment,
        natural_fragment,
        transient_fragment,
        transient_energy_w,
        temperature_contact_fragment,
        surface_slots,
        adjoint_data: _,
        algebraic,
    } = solved;
    let solver_algebraic = algebraic.term;
    work.checkpoint(SolveEvidencePhase::AssignmentDerivation, None, 1)
        .map_err(|_| cancelled())?;

    let mut temperatures = String::new();
    for (index, &temperature) in solution.temperature.iter().enumerate() {
        if index > 0 {
            temperatures.push(',');
        }
        temperatures.push_str(&canonical_f64(temperature).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-nonfinite",
                format!("solution vertex {index} has non-finite temperature {temperature}"),
                "report the solver defect; non-finite fields are never published",
            )
        })?);
    }
    let solution_bytes = format!(
        "{{\"schema\":{},\"run\":{},\"temperature_unit\":\"K\",\"temperature\":[{}]}}",
        json_string(CONDUCTION_SOLUTION_SCHEMA),
        json_string(&run.to_hex()),
        temperatures
    )
    .into_bytes();
    let solution_artifact = hash_bytes(&solution_bytes);
    // The published mesh, its nodal temperatures and each element's region
    // label as deterministic VTU (round-trip-exact `{:.17e}` coordinates), so
    // the field opens in ParaView/VisIt from the run's own retained bytes.
    let field_vtu = {
        let mut grid = fs_viz::vtu::UnstructuredGrid::new();
        for &[x, y, z] in mesh.positions() {
            grid.add_point(x, y, z);
        }
        for tet in &mesh.complex().tets {
            grid.add_tetra(
                tet[0] as usize,
                tet[1] as usize,
                tet[2] as usize,
                tet[3] as usize,
            );
        }
        grid.add_array(
            fs_viz::vtu::DataArray::new_point_scalar("temperature", solution.temperature.clone())
                .with_unit("K"),
        );
        grid.add_array(fs_viz::vtu::DataArray::new_cell_int32(
            "region_label",
            element_regions
                .iter()
                .map(|&label| i32::try_from(label).unwrap_or(i32::MAX))
                .collect(),
        ));
        fs_viz::vtu::VtuWriter::write_ascii(&grid)
            .map_err(|error| {
                conduction_error(
                    "cli-solve-conduction-field",
                    format!("the published field does not form a valid VTU grid: {error:?}"),
                    "report the driver defect; the published mesh and field must agree",
                )
            })?
            .into_bytes()
    };
    let field_artifact = hash_bytes(&field_vtu);
    let finite = |name: &str, value: f64| {
        canonical_f64(value).ok_or_else(|| {
            conduction_error(
                "cli-solve-conduction-nonfinite",
                format!("conduction report field `{name}` is non-finite ({value})"),
                "report the solver defect; non-finite evidence is never published",
            )
        })
    };
    let min_temperature = solution
        .temperature
        .iter()
        .copied()
        .reduce(f64::min)
        .expect("conduction solution is nonempty");
    let max_temperature = solution
        .temperature
        .iter()
        .copied()
        .reduce(f64::max)
        .expect("conduction solution is nonempty");
    let report = &solution.report;
    let interface_evidence_artifact = interface_evidence.as_deref().map(hash_bytes);
    let interface_evidence_json = interface_evidence_artifact
        .map(|artifact| json_string(&artifact.to_hex()))
        .unwrap_or_else(|| "null".to_string());
    let interface_fluxes = report
        .interface_fluxes
        .iter()
        .map(|flux| {
            Ok(format!(
                "{{\"interface\":{},\"area_m2\":{},\"conductance_w_per_k\":{},\
                 \"mean_jump_k\":{},\"heat_rate_a_to_b_w\":{},\"card\":{}}}",
                json_string(&flux.interface),
                finite("interface.area_m2", flux.area_m2)?,
                finite("interface.conductance_w_per_k", flux.conductance_w_per_k)?,
                finite("interface.mean_jump_k", flux.mean_jump_k)?,
                finite("interface.heat_rate_a_to_b_w", flux.heat_rate_a_to_b_w)?,
                json_string(&flux.card_identity.to_hex()),
            ))
        })
        .collect::<Result<Vec<_>, SolveRefusal>>()?
        .join(",");
    let method = match audited.witness().method {
        fs_mesh::VolumeMethod::ExactDyadic => "exact-dyadic",
        fs_mesh::VolumeMethod::MeasuredF64 => "measured-f64",
    };
    let recovery_evidence = audited.labeled().recovery();
    let memory_bytes = spec
        .budgets
        .as_ref()
        .map_or(0, |budgets| budgets.memory_bytes);
    // Absent for a body meshed by its own triangles: its receipt keeps its bytes.
    let whole_walls = recovery_evidence
        .whole_walls
        .map_or_else(String::new, |walls| {
            format!(",\"whole_walls\":{}", walls.to_json())
        });
    let ladder_rows_json = ladder_rungs
        .iter()
        .map(|row| {
            Ok(format!(
                "{{\"rung\":{},\"tets\":{},\"vertices\":{},\"interface_pairs\":{},\"h_m\":{},\"min_dihedral_deg\":{},\
                 \"t_max_k\":{},\"nonlinear_iterations\":{},\"krylov_iterations\":{},\
                 \"final_residual\":{}}}",
                row.rung,
                row.tets,
                row.vertices,
                row.interface_pairs,
                finite("ladder.h_m", row.h_m)?,
                finite("ladder.min_dihedral_deg", row.min_dihedral_deg)?,
                finite("ladder.t_max_k", row.t_max_k)?,
                row.nonlinear_iterations,
                row.krylov_iterations,
                finite("ladder.final_residual", row.final_residual)?,
            ))
        })
        .collect::<Result<Vec<_>, SolveRefusal>>()?
        .join(",");
    let optional = |name: &str, value: Option<f64>| -> Result<String, SolveRefusal> {
        value.map_or(Ok("null".to_string()), |value| finite(name, value))
    };
    let ladder_estimate_json = format!(
        "{{\"status\":{},\"rungs\":{},\"ratio\":{},\"safety_factor\":{},\"order\":{},\
         \"extrapolated_k\":{},\"half_width_k\":{},\"detail\":{}}}",
        json_string(ladder_estimate.status),
        ladder_estimate.rungs,
        finite("ladder.ratio", LADDER_REFINEMENT_RATIO)?,
        finite("ladder.safety_factor", LADDER_SAFETY_FACTOR)?,
        optional("ladder.order", ladder_estimate.order)?,
        optional("ladder.extrapolated_k", ladder_estimate.extrapolated_k)?,
        optional("ladder.half_width_k", ladder_estimate.half_width_k)?,
        json_string(&ladder_estimate.detail),
    );
    let (space_time_json, space_time_discretization) = space_time.map_or_else(
        || (String::new(), None),
        |(receipt, term)| (format!(",\"space_time\":{receipt}"), term),
    );
    // A transient maximum needs BOTH spatial and temporal evidence. A
    // fixed-time-grid spatial difference alone cannot fill Discretization.
    let discretization = if transient_requested {
        space_time_discretization
    } else {
        let estimated = ladder_estimate
            .half_width_k
            .map(|half_width_k| LadderDiscretization {
                half_width_k,
                status: ladder_estimate.status,
                order: ladder_estimate.order,
                rungs: ladder_estimate.rungs,
            })
            .or(adaptive_discretization);
        peak_limit::narrower(range_discretization, estimated)
    };
    // For a transient field the net input is physical heat storage. Numerical
    // closure additionally subtracts the independently checked final ΔU/dt.
    let (energy_closure_w, energy_relative_closure, storage_fragment) = match transient_energy_w {
        Some((storage_w, residual_w)) => {
            let scale_w = report.energy.scale_w.max(storage_w.abs());
            (
                -residual_w,
                residual_w.abs() / scale_w,
                format!(",\"storage_w\":{}", finite("energy.storage_w", storage_w)?),
            )
        }
        None => (
            report.energy.closure_w,
            report.energy.relative_closure(),
            String::new(),
        ),
    };
    let transient_json = transient_fragment
        .as_ref()
        .map_or_else(String::new, |fragment| format!(",\"transient\":{fragment}"));
    let contact_json = temperature_contact_fragment
        .as_ref()
        .map_or_else(String::new, |fragment| {
            format!(",\"temperature_contact\":{fragment}")
        });
    let receipt = format!(
        "{{\"schema\":{},\"run\":{},\"stage\":\"conduction\",\
         \"mesh\":{{\"vertices\":{},\"elements\":{},\"boundary_faces\":{},\
         \"regions\":{},\"length_unit\":\"m\",\"volume_audit\":{},\"quality\":{}}},\
         \"material_assignment\":\"{:016x}\",\"solution_artifact\":{},\"field_artifact\":{},\
         \"temperature\":{{\"unit\":\"K\",\"min\":{},\"max\":{}}},\
         \"interfaces\":{{\"pair_count\":{},\"evidence_artifact\":{},\"fluxes\":[{}]}},\
         \"solver\":{{\"iterations\":{},\"stop_reason\":{},\"final_residual\":{},\
         \"residual_threshold\":{},\"free_dofs\":{}}},\
         \"energy\":{{\"source_w\":{},\"neumann_out_w\":{},\"robin_out_w\":{},\
         \"dirichlet_in_w\":{},\"closure_w\":{},\"relative_closure\":{}{storage_fragment}}},\
         \"recovery\":{{\"memory_bytes\":{},\"max_depth\":{},\"max_steiner\":{},\
         \"segments\":{},\"facets\":{},\"flat_tets\":{}{whole_walls}}},\
         \"ladder\":{{\"rungs\":[{}],\"stop\":{},\"richardson\":{}{space_time_json}}},\
         \"adaptive\":{},\"conjugate\":{},\"radiation\":{},\"solver_control\":{},{}\"authority\":{},\"no_claim\":{}{nominal_adjoint_fragment}{mean_bound_fragment}{range_fragment}{transient_json}{contact_json}}}",
        json_string(CONDUCTION_RECEIPT_SCHEMA),
        json_string(&run.to_hex()),
        mesh.vertex_count(),
        mesh.element_count(),
        mesh.boundary().len(),
        audited.witness().per_region_auditor.len(),
        json_string(method),
        census.to_json(),
        report
            .element_material_identity
            .expect("heterogeneous assignment"),
        json_string(&solution_artifact.to_hex()),
        json_string(&field_artifact.to_hex()),
        finite("temperature.min", min_temperature)?,
        finite("temperature.max", max_temperature)?,
        interface_pair_count,
        interface_evidence_json,
        interface_fluxes,
        report.iterations,
        json_string(report.stop_reason.tag()),
        finite("final_residual", report.final_residual)?,
        finite("residual_threshold", report.residual_threshold)?,
        report.free_dofs,
        finite("energy.source_w", report.energy.source_w)?,
        finite("energy.neumann_out_w", report.energy.neumann_out_w)?,
        finite("energy.robin_out_w", report.energy.robin_out_w)?,
        finite("energy.dirichlet_in_w", report.energy.dirichlet_in_w)?,
        finite("energy.closure_w", energy_closure_w)?,
        finite("energy.relative_closure", energy_relative_closure)?,
        memory_bytes,
        recovery_evidence.options.max_depth,
        recovery_evidence.options.max_steiner,
        recovery_evidence.segments.to_json(),
        recovery_evidence.facets.to_json(),
        audited.labeled().flat_repair().to_json(),
        ladder_rows_json,
        json_string(ladder_estimate.stop),
        ladder_estimate_json,
        adaptive_fragment.as_deref().unwrap_or("null"),
        conjugate_fragment.as_deref().unwrap_or("null"),
        radiation_fragment.as_deref().unwrap_or("null"),
        algebraic.control_json.as_deref().unwrap_or("null"),
        // Absent (not null) without powered surfaces: pre-v8 receipts keep
        // their exact bytes.
        format!(
            "{}{}",
            surface_fragment
                .map(|fragment| format!("\"surface_heat\":{fragment},"))
                .unwrap_or_default(),
            natural_fragment
                .map(|fragment| format!("\"natural_convection\":{fragment},"))
                .unwrap_or_default()
        ),
        json_string(if transient_requested {
            "retained-promoted-mesh-plus-declared-region-seeds-plus-audited-labeled-volume-plus-matdb-backed-transient-conduction-and-declared-storage"
        } else {
            CONDUCTION_AUTHORITY
        }),
        json_string(if transient_requested {
            transient::no_claim(spec)
        } else if temperature_contact_fragment.is_some() {
            contact::NO_CLAIM
        } else {
            CONDUCTION_NO_CLAIM
        }),
    );
    let charge = solution_bytes
        .len()
        .checked_add(field_vtu.len())
        .and_then(|bytes| bytes.checked_add(receipt.len()))
        .and_then(|bytes| bytes.checked_add(interface_evidence.as_ref().map_or(0, Vec::len)))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| {
            invocation_work_refusal(
                Some(run),
                Some(stage),
                InvocationWorkExceeded::CumulativeBytes {
                    attempted: u64::MAX,
                },
            )
        })?;
    work.charge(charge)
        .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    work.checkpoint(SolveEvidencePhase::AssignmentDerivation, None, u64::MAX)
        .map_err(|_| cancelled())?;
    let mut artifacts = vec![
        RetainedSideArtifact {
            kind: CONDUCTION_SOLUTION_KIND,
            artifact: solution_artifact,
            bytes: solution_bytes,
        },
        RetainedSideArtifact {
            kind: CONDUCTION_FIELD_VTU_KIND,
            artifact: field_artifact,
            bytes: field_vtu,
        },
    ];
    if let (Some(artifact), Some(bytes)) = (interface_evidence_artifact, interface_evidence) {
        artifacts.push(RetainedSideArtifact {
            kind: CONDUCTION_INTERFACE_EVIDENCE_KIND,
            artifact,
            bytes,
        });
    }
    Ok(ConductionStageProduct {
        receipt,
        artifacts,
        qoi_inputs: QoiStageInputs {
            mesh,
            solution,
            element_regions,
            region_ids,
            solution_artifact,
            discretization,
            propagation: None,
            roundoff,
            solver_algebraic,
            radiation_sensitivity: None,
            surface_slots,
        },
    })
}

/// Roundoff of the published nodal maximum: fs-conduction's componentwise
/// bound through the adjoint of the exact operator behind the published
/// field (bead frankensim-rc-root-q61wp.73). Only the solid discrete system at
/// the converged state is covered; air-network arithmetic is not. Where natural
/// convection sets the film coefficient, the adjoint is that of the complete
/// system, in which the coefficient follows the wall.
fn roundoff_term(
    cx: &fs_exec::Cx<'_>,
    spec: &ProjectSpec,
    solved: &RungSolved,
    region: &str,
    region_ids: &BTreeMap<String, u32>,
    work: EvidenceWork<'_>,
) -> Result<PropagatedTerm, SolveRefusal> {
    let unmeasured = |reason: &str| {
        Ok(PropagatedTerm::Unmeasured {
            reason: reason.to_string(),
        })
    };
    let Some(data) = &solved.adjoint_data else {
        return unmeasured("the published rung retained no final-state operator");
    };
    let Some(&region_id) = region_ids.get(region) else {
        return unmeasured("the temperature-maximum region has no element label");
    };
    let (vertices, _) = trace_qoi_region_vertices(
        &solved.labels,
        &solved.mesh.complex().tets,
        solved.mesh.vertex_count(),
        region_id,
        work,
    )
    .map_err(|_| {
        conduction_error(
            "cli-solve-conduction-roundoff",
            "the roundoff region trace was cancelled or overflowed",
            "rerun the solve",
        )
    })?;
    let temperature = &solved.solution.temperature;
    let Some(&vertex) = vertices
        .iter()
        .max_by(|&&a, &&b| temperature[a].total_cmp(&temperature[b]))
    else {
        return unmeasured("the temperature-maximum region has no vertices");
    };
    if solved.natural_fragment.is_some() {
        return match nominal_adjoint::roundoff::bound(cx, spec, solved, vertex) {
            Ok(bound) => Ok(PropagatedTerm::Measured {
                half_width_k: bound.half_width_k,
                method: "componentwise-adjoint-roundoff-bound",
                detail: format!(
                    "gamma_k (|b| + |A||T|) per row of the assembled solid operator at the published state plus the rounding of the film coefficient, mapped to the hottest region vertex through the complete derivative, in which the coefficient follows the wall; gamma {:e}, k {}, adjoint residual {:e}; assembled magnitudes only; Estimated",
                    bound.gamma, bound.operations, bound.adjoint_relative_residual
                ),
                vertices: Vec::new(),
            }),
            Err(refusal) if refusal.code == "cli-solve-cancelled" => Err(refusal),
            Err(refusal) => Ok(PropagatedTerm::Unmeasured {
                reason: format!("natural-convection roundoff bound refused: {}", refusal.what),
            }),
        };
    }
    let problem = fs_conduction::ConductionProblem {
        mesh: &solved.mesh,
        boundary: data.radiating_boundary.as_ref().unwrap_or(&data.boundary),
        material: &data.fallback,
        element_materials: Some(&data.materials),
        source: &data.source,
    };
    match fs_conduction::roundoff::nodal_roundoff_bound(
        cx,
        problem,
        data.interfaces.as_ref(),
        temperature,
        vertex,
        data.linear,
    ) {
        Ok(bound) => Ok(PropagatedTerm::Measured {
            half_width_k: bound.half_width_k,
            method: "componentwise-adjoint-roundoff-bound",
            detail: format!(
                "gamma_k (|b| + |A||T|) per row of the assembled solid operator at the published state, mapped through its adjoint at the hottest region vertex; gamma {:e}, k {}, adjoint residual {:e}; assembled magnitudes only, air-network arithmetic excluded; Estimated",
                bound.gamma, bound.operations, bound.adjoint_relative_residual
            ),
            vertices: Vec::new(),
        }),
        Err(fs_conduction::ConductionError::Cancelled { .. }) => Err(conduction_error(
            "cli-solve-cancelled",
            "the roundoff adjoint was cancelled",
            "rerun the solve",
        )),
        Err(error) => Ok(PropagatedTerm::Unmeasured {
            reason: format!("roundoff bound refused: {error}"),
        }),
    }
}

/// Declared-input propagation for the temperature-maximum budget (bead
/// frankensim-rc-root-q61wp.72).
///
/// Every declared input here is an INTERVAL (the operating envelope, a fan
/// tolerance, a card's discrepancy allowance), so the propagation is interval
/// vertex enumeration through real re-solves, not sampling: the producers run
/// again on a perturbed project at base fidelity, and each term's half-width
/// is the largest deviation of the region maximum from the base-fidelity
/// nominal. Monotone response in each input is ASSUMED (it holds for these
/// inputs physically: hotter inlet, weaker fan and smaller coefficient all
/// heat the part); one joint worst corner is re-solved and any excess over
/// the summed half-widths is charged to the boundary term, so an interaction
/// cannot hide. Every value is Estimated.
#[derive(Debug, Clone)]
struct InputPropagation {
    /// Base-fidelity nominal for input deviations. The solver term may instead
    /// describe the published field; its own method/detail states that basis.
    nominal_k: f64,
    boundary: PropagatedTerm,
    model_form: PropagatedTerm,
    solver_algebraic: PropagatedTerm,
    parameters: PropagatedTerm,
    geometry: PropagatedTerm,
    /// Deviation of the joint worst corner beyond the summed half-widths.
    interaction_excess_k: f64,
}

#[derive(Debug, Clone)]
enum PropagatedTerm {
    Measured {
        half_width_k: f64,
        method: &'static str,
        detail: String,
        vertices: Vec<(String, f64)>,
    },
    Unmeasured {
        reason: String,
    },
    /// A bounded budget explanation with full diagnostics in the conduction receipt.
    UnmeasuredWithDetail {
        reason: String,
        detail: String,
    },
}

impl PropagatedTerm {
    fn half_width(&self) -> Option<f64> {
        match self {
            Self::Measured { half_width_k, .. } => Some(*half_width_k),
            Self::Unmeasured { .. } | Self::UnmeasuredWithDetail { .. } => None,
        }
    }

    fn json(&self) -> Result<String, SolveRefusal> {
        let number = |name: &str, value: f64| {
            canonical_f64(value).ok_or_else(|| {
                conduction_error(
                    "cli-solve-conduction-propagation",
                    format!("propagation field `{name}` is non-finite ({value})"),
                    "report the propagation defect",
                )
            })
        };
        Ok(match self {
            Self::Measured {
                half_width_k,
                method,
                detail,
                vertices,
            } => {
                let rows = vertices
                    .iter()
                    .map(|(label, value)| {
                        Ok(format!(
                            "{{\"vertex\":{},\"t_max_k\":{}}}",
                            json_string(label),
                            number(label, *value)?
                        ))
                    })
                    .collect::<Result<Vec<_>, SolveRefusal>>()?
                    .join(",");
                format!(
                    "{{\"state\":\"measured\",\"half_width_k\":{},\"method\":{},\"detail\":{},\"vertices\":[{}]}}",
                    number("half_width_k", *half_width_k)?,
                    json_string(method),
                    json_string(detail),
                    rows
                )
            }
            Self::Unmeasured { reason } => {
                format!(
                    "{{\"state\":\"no-data\",\"reason\":{}}}",
                    json_string(reason)
                )
            }
            Self::UnmeasuredWithDetail { reason, detail } => {
                format!(
                    "{{\"state\":\"no-data\",\"reason\":{},\"detail\":{}}}",
                    json_string(reason),
                    json_string(detail)
                )
            }
        })
    }
}

impl InputPropagation {
    fn json(&self) -> Result<String, SolveRefusal> {
        Ok(format!(
            "{{\"nominal_base_k\":{},\"boundary_conditions\":{},\"model_form\":{},\"solver_algebraic\":{},\"parameters\":{},\"geometry\":{},\"interaction_excess_k\":{},\"authority\":\"Estimated\",\"no_claim\":{}}}",
            canonical_f64(self.nominal_k).ok_or_else(|| conduction_error(
                "cli-solve-conduction-propagation",
                "the base nominal maximum is non-finite",
                "report the propagation defect",
            ))?,
            self.boundary.json()?,
            self.model_form.json()?,
            self.solver_algebraic.json()?,
            self.parameters.json()?,
            self.geometry.json()?,
            canonical_f64(self.interaction_excess_k).unwrap_or_else(|| "null".to_string()),
            json_string(PROPAGATION_NO_CLAIM),
        ))
    }
}

const PROPAGATION_NO_CLAIM: &str = "input terms use interval vertex enumeration through base-fidelity re-solves of the declared operating envelope, fan-curve tolerance and convection-card discrepancy allowance; monotone response per input is assumed; every distinct ambient/fan-pressure endpoint is crossed with both common coefficient extremes when the individual terms are measurable; all joint results are retained and any refused corner leaves the boundary contribution unmeasured; unavailable interaction is null, not zero; the boundary vertices move only fluid inlet/reference temperatures; independently declared radiative reservoirs stay fixed and require explicitly declared study inputs to vary; the model-form term covers only the card allowance on the derived coefficient; a separately retained radiation-on/off sensitivity does not bound omitted physics or radiation-model error; declared material conductivity tolerances move together to each bound for the Parameters term; when manufactured-joint bands are declared, all independent contact resistance extrema (including interior source knots) are crossed with those common conductivity extremes; unprovided material uncertainties and parameter/ambient interactions are not bounded; solver-algebraic uses its separately named published-field linear enclosure or base-field tolerance comparison; declared surface-offset bands move the exterior surface together to each bound on the same topology for the Geometry term (roundoff is bounded separately on the published solve); Estimated, not a certificate";

/// Budget receipts the QoI stage may cite: the propagation's measured terms
/// (each citing the conduction receipt that retains its vertices) and the
/// measurement source, which is negligible because this pipeline ingests no
/// observation or comparison data.
fn propagation_term_receipts(
    propagation: Option<&InputPropagation>,
    roundoff: Option<&PropagatedTerm>,
    solver_algebraic: Option<&PropagatedTerm>,
    conduction_receipt: ContentHash,
) -> Result<Vec<QoiTermReceipt>, SolveRefusal> {
    let refused = |error: fs_airflow::qoi::QoiError| {
        qoi_error(
            "cli-solve-qoi-term-receipt",
            format!("a propagated budget term was refused: {error}"),
            "report the propagation defect; half-widths are finite and non-negative by construction",
        )
    };
    let cite = |detail: &str| {
        fs_airflow::SourceProvenance::new(
            detail.to_string(),
            format!("solve-conduction-receipt:{}", conduction_receipt.to_hex()),
        )
    };
    let mut receipts = vec![QoiTermReceipt::negligible(
        EngineeringUncertaintyKind::Measurement,
        "the prediction ingests no observation or comparison data; declared inputs are carried by their own sources",
        cite("design-stage prediction without measured inputs"),
    )
    .map_err(refused)?];
    let mut terms: Vec<(EngineeringUncertaintyKind, &PropagatedTerm)> = Vec::new();
    if let Some(propagation) = propagation {
        terms.extend([
            (
                EngineeringUncertaintyKind::BoundaryConditions,
                &propagation.boundary,
            ),
            (
                EngineeringUncertaintyKind::ModelForm,
                &propagation.model_form,
            ),
            (
                EngineeringUncertaintyKind::Parameters,
                &propagation.parameters,
            ),
            (EngineeringUncertaintyKind::Geometry, &propagation.geometry),
        ]);
    }
    if let Some(term) = solver_algebraic.or_else(|| propagation.map(|p| &p.solver_algebraic)) {
        terms.push((EngineeringUncertaintyKind::SolverAlgebraic, term));
    }
    if let Some(roundoff) = roundoff {
        terms.push((EngineeringUncertaintyKind::Roundoff, roundoff));
    }
    for (kind, term) in terms {
        receipts.push(
            match term {
                PropagatedTerm::Measured {
                    half_width_k,
                    method,
                    detail,
                    vertices,
                } => {
                    // The re-solved region maxima travel with the derivation, so a
                    // reader can see each bound's direction, not only the width.
                    let solved = vertices
                        .iter()
                        .map(|(label, value)| format!("{label} = {value} K"))
                        .collect::<Vec<_>>()
                        .join("; ");
                    let solved = if solved.is_empty() {
                        String::new()
                    } else {
                        format!("; re-solved maxima: {solved}")
                    };
                    QoiTermReceipt::interval(
                        kind,
                        *half_width_k,
                        cite(&format!("{method}: {detail}{solved}")),
                    )
                }
                PropagatedTerm::Unmeasured { reason }
                | PropagatedTerm::UnmeasuredWithDetail { reason, .. } => QoiTermReceipt::gap(
                    kind,
                    reason.clone(),
                    cite("declared-input propagation gap"),
                ),
            }
            .map_err(refused)?,
        );
    }
    Ok(receipts)
}

/// The single temperature-maximum requirement region, when the project
/// declares one (the QoI stage enforces the singleton; absence skips).
fn temperature_maximum_region(spec: &ProjectSpec) -> Option<&str> {
    let requirements = spec.requirements.as_deref()?;
    let mut matched = requirements.iter().filter(|requirement| {
        QoiSemanticId::parse(&requirement.qoi) == Some(QoiSemanticId::JunctionMaximum)
    });
    let first = matched.next()?;
    matched.next().is_none().then_some(first.region.as_str())
}

/// Largest nodal temperature over the requirement region of one solve.
fn region_maximum(
    inputs: &QoiStageInputs,
    region: &str,
    work: EvidenceWork<'_>,
) -> Result<Option<f64>, SolveRefusal> {
    let Some(&region_id) = inputs.region_ids.get(region) else {
        return Ok(None);
    };
    let (vertices, _) = trace_qoi_region_vertices(
        &inputs.element_regions,
        &inputs.mesh.complex().tets,
        inputs.mesh.vertex_count(),
        region_id,
        work,
    )
    .map_err(|_| {
        conduction_error(
            "cli-solve-conduction-propagation",
            "the propagation region trace was cancelled or overflowed",
            "rerun the solve",
        )
    })?;
    Ok(vertices
        .iter()
        .map(|&vertex| inputs.solution.temperature[vertex])
        .fold(None, |best: Option<f64>, value| {
            Some(best.map_or(value, |best| best.max(value)))
        }))
}

/// A copy of the project that solves once on the base mesh: vertex runs
/// measure input sensitivity, not discretization, and must not repeat the
/// h-ladder or the adaptive loop.
fn base_fidelity(spec: &ProjectSpec) -> ProjectSpec {
    let mut base = spec.clone();
    if let Some(solver) = base.solver.as_mut()
        && (solver.fidelity == SOLVER_FIDELITY_LADDER
            || solver.fidelity == SOLVER_FIDELITY_ADAPTIVE)
    {
        solver.fidelity = "auto".to_string();
    }
    base
}

/// Vary only fluid temperatures under the declared ambient envelope.
/// A radiative reservoir is independently declared, even when numerically equal
/// to the nominal fluid ambient; no thermal or probabilistic coupling is inferred.
fn with_inlet_temperature(spec: &ProjectSpec, temperature_k: f64) -> ProjectSpec {
    input_propagation::with_fluid_temperature(spec, temperature_k)
}

/// Scale every declared fan-curve pressure by `factor`.
fn with_fan_pressure_scale(spec: &ProjectSpec, factor: f64) -> ProjectSpec {
    let mut perturbed = spec.clone();
    if let Some(system) = perturbed
        .cooling
        .as_mut()
        .and_then(|cooling| cooling.fan_system.as_mut())
    {
        for bank in &mut system.banks {
            for point in &mut bank.curve.points {
                point.static_pressure.value *= factor;
            }
        }
    }
    perturbed
}

/// Each author-supplied film is a separate input. A hot fluid on one face
/// and a cold fluid on the other can cancel if scaled in lockstep.
#[derive(Clone)]
struct FilmCorner<'a> {
    cards: f64,
    targets: Vec<(&'a str, f64)>,
}

impl FilmCorner<'_> {
    fn apply(&self, spec: &mut ProjectSpec) {
        if let Some(setup) = spec.cooling.as_mut().and_then(|c| c.conduction.as_mut()) {
            for boundary in &mut setup.boundaries {
                if let ThermalBoundaryCondition::Convection { coefficient, .. } =
                    &mut boundary.condition
                    && let Some((_, scale)) = self
                        .targets
                        .iter()
                        .find(|(target, _)| *target == boundary.target)
                {
                    coefficient.value *= *scale;
                }
            }
        }
    }
}

fn film_corners<'a>(
    card_error: Option<f64>,
    stated: &[(&'a str, f64)],
) -> Result<Vec<(String, FilmCorner<'a>)>, String> {
    let mut choices = vec![(
        String::new(),
        FilmCorner {
            cards: 1.0,
            targets: Vec::new(),
        },
    )];
    for (target, error) in card_error
        .filter(|e| *e != 0.0)
        .map(|e| (None, e))
        .into_iter()
        .chain(stated.iter().map(|&(name, e)| (Some(name), e)))
    {
        if choices.len() * 2 > input_propagation::MAX_CORNERS {
            return Err("independent film errors exceed the eight model vertices available".into());
        }
        let mut next = Vec::with_capacity(choices.len() * 2);
        for (name, corner) in choices {
            for scale in [1.0 - error, 1.0 + error] {
                let mut perturbed = corner.clone();
                if let Some(target) = target {
                    perturbed.targets.push((target, scale));
                } else {
                    perturbed.cards = scale;
                }
                let sep = if name.is_empty() { "" } else { ", " };
                let label =
                    target.map_or_else(|| "card coefficient".to_owned(), |t| format!("film `{t}`"));
                next.push((format!("{name}{sep}{label} x{scale}"), perturbed));
            }
        }
        choices = next;
    }
    Ok(choices)
}

/// Largest declared relative fan pressure tolerance with an empirical basis.
fn fan_pressure_tolerance(spec: &ProjectSpec) -> f64 {
    spec.cooling
        .as_ref()
        .and_then(|cooling| cooling.fan_system.as_ref())
        .map_or(0.0, |system| {
            system
                .banks
                .iter()
                .filter(|bank| {
                    bank.curve.tolerance_basis != fs_project::spec::FanToleranceBasis::Analytic
                })
                .map(|bank| bank.curve.pressure_tolerance_rel)
                .fold(0.0, f64::max)
        })
}

#[allow(clippy::too_many_arguments)]
fn propagate_declared_inputs(
    ledger: &Ledger,
    spec: &ProjectSpec,
    cards: &CardPackSet,
    context: &StageContext,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    resume: bool,
    available_wall_s: f64,
    published_solver_algebraic: Option<&PropagatedTerm>,
) -> Result<Option<InputPropagation>, SolveRefusal> {
    let (Some(region), Some(envelope)) = (temperature_maximum_region(spec), spec.envelope.as_ref())
    else {
        return Ok(None);
    };
    let mut base = base_fidelity(spec);
    // These solves measure input effects on the existing decision maximum.
    // Their diagnostic receipts are discarded, so a requested nominal bound
    // or adjoint must neither consume extra work nor reject an input vertex.
    if let Some(outputs) = &mut base.outputs {
        outputs.retain(|output| {
            !matches!(
                output.name.as_str(),
                "temperature-volume-mean-bound"
                    | "temperature-max-adjoint"
                    | "temperature-max-contact-adjoint"
                    | "temperature-max-boundary-adjoint"
                    | "temperature-max-contact-boundary-adjoint"
                    | "temperature-volume-mean-adjoint"
            )
        });
    }
    let solve = |project: &ProjectSpec,
                 htc_scale: f64,
                 conductivity_side: f64,
                 geometry_side: f64|
     -> Result<Option<f64>, SolveRefusal> {
        let (_, handoff) = flow_network_receipt(project, run, work, resume)?;
        let product = conduction_solve_receipt(
            ledger,
            project,
            cards,
            context,
            run,
            work,
            resume,
            available_wall_s,
            handoff.as_ref(),
            htc_scale,
            conductivity_side,
            geometry_side,
        )?;
        region_maximum(&product.qoi_inputs, region, work)
    };
    let Some(nominal) = solve(&base, 1.0, 0.0, 0.0)? else {
        return Ok(None);
    };
    let deviation = |values: &[(String, f64)]| {
        values
            .iter()
            .map(|(_, value)| (value - nominal).abs())
            .fold(0.0, f64::max)
    };
    // A refused vertex (for example a fan curve that no longer reaches an
    // operating point) leaves its term NO-DATA with the refusal as reason.
    let vertex_at = |label: String,
                     project: &ProjectSpec,
                     htc_scale: f64,
                     conductivity_side: f64,
                     geometry_side: f64|
     -> Result<Result<(String, f64), String>, SolveRefusal> {
        match solve(project, htc_scale, conductivity_side, geometry_side) {
            Ok(Some(value)) => Ok(Ok((label, value))),
            Ok(None) => Ok(Err(format!("vertex `{label}` produced no region maximum"))),
            Err(error)
                if matches!(
                    error.code,
                    "cli-solve-cancelled" | "cli-solve-work-envelope"
                ) =>
            {
                Err(error)
            }
            Err(error) => Ok(Err(format!(
                "vertex `{label}` refused: {} ({})",
                error.what, error.code
            ))),
        }
    };
    let vertex_with =
        |label: String, project: &ProjectSpec, htc_scale: f64, conductivity_side: f64| {
            vertex_at(label, project, htc_scale, conductivity_side, 0.0)
        };
    let vertex = |label: String,
                  project: &ProjectSpec,
                  htc_scale: f64|
     -> Result<Result<(String, f64), String>, SolveRefusal> {
        vertex_at(label, project, htc_scale, 0.0, 0.0)
    };

    // Boundary and operating conditions: inlet/reference temperature across
    // the declared ambient envelope, crossed with the fan-curve tolerance.
    let (lo, hi) = (envelope.ambient_lo.value, envelope.ambient_hi.value);
    let tolerance = fan_pressure_tolerance(spec);
    let fan_factors: Vec<f64> = if tolerance > 0.0 {
        vec![1.0 - tolerance, 1.0 + tolerance]
    } else {
        vec![1.0]
    };
    let mut boundary_values = Vec::new();
    // (inlet temperature, fan factor, region maximum) per boundary vertex.
    let mut boundary_points: Vec<(f64, f64, f64)> = Vec::new();
    let mut boundary_refusal = None;
    for temperature in [lo, hi] {
        for &factor in &fan_factors {
            let project =
                with_fan_pressure_scale(&with_inlet_temperature(&base, temperature), factor);
            match vertex(
                format!("inlet {temperature} K, fan pressure x{factor}"),
                &project,
                1.0,
            )? {
                Ok(row) => {
                    boundary_points.push((temperature, factor, row.1));
                    boundary_values.push(row);
                }
                Err(reason) => boundary_refusal = boundary_refusal.or(Some(reason)),
            }
        }
    }
    let boundary = match boundary_refusal {
        Some(reason) => PropagatedTerm::Unmeasured { reason },
        None => PropagatedTerm::Measured {
            half_width_k: deviation(&boundary_values),
            method: "interval-vertex-resolve",
            detail: format!(
                "fluid inlet/reference temperature over the declared ambient envelope [{lo}, {hi}] K crossed with the declared fan-curve pressure tolerance of {tolerance} (0 when none is declared); independently declared radiative reservoirs remain fixed"
            ),
            vertices: boundary_values.clone(),
        },
    };

    // Model form: the convection card's declared discrepancy allowance on
    // the derived coefficient, or the error the project states for a
    // coefficient of its own. Without one its error is unknown.
    let setup = spec
        .cooling
        .as_ref()
        .and_then(|cooling| cooling.conduction.as_ref());
    let mut allowance: Option<f64> = None;
    let mut model_gap = None;
    let mut stated = Vec::new();
    for boundary in setup.map_or(&[][..], |setup| &setup.boundaries[..]) {
        match &boundary.condition {
            ThermalBoundaryCondition::AirflowConvection {
                correlation: fs_project::AirflowCorrelation::TubeBank(bank),
                ..
            } => {
                // The geometry selects a bank card outside the duct catalog.
                model_gap = Some(format!(
                    "card `{}` has unquantified model discrepancy",
                    bank.card_name()
                ));
            }
            ThermalBoundaryCondition::AirflowConvection { correlation, .. } => {
                let correlation_name = correlation.name();
                let card = fs_convection::correlation_catalog()
                    .into_iter()
                    .find(|card| card.id.name() == correlation_name);
                match card {
                    Some(card) => {
                        allowance = Some(allowance.unwrap_or(0.0).max(card.model.discrepancy_rel))
                    }
                    None => {
                        model_gap =
                            Some(format!("card `{correlation_name}` is not in the catalog"))
                    }
                }
            }
            ThermalBoundaryCondition::NaturalConvection { correlation, .. } => {
                let card = fs_convection::correlation_catalog()
                    .into_iter()
                    .find(|card| card.id.name() == correlation.as_str());
                match card {
                    Some(card) => {
                        allowance = Some(allowance.unwrap_or(0.0).max(card.model.discrepancy_rel))
                    }
                    None => model_gap = Some(format!("card `{correlation}` is not in the catalog")),
                }
            }
            ThermalBoundaryCondition::Convection { .. } => {
                match setup.and_then(|setup| setup.coefficient_error(&boundary.target)) {
                    Some(relative) => {
                        stated.push((boundary.target.as_str(), relative));
                    }
                    None => {
                        model_gap = Some(format!(
                            "the declared convection coefficient on `{}` carries no discrepancy allowance",
                            boundary.target
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    let corners = if !stated.is_empty() && model_gap.is_none() {
        film_corners(allowance, &stated).unwrap_or_else(|why| {
            model_gap = Some(why);
            Vec::new()
        })
    } else {
        Vec::new()
    };
    let model_form = match (model_gap, allowance) {
        (Some(reason), _) => PropagatedTerm::Unmeasured { reason },
        (None, _) if !corners.is_empty() => {
            let mut values = Vec::new();
            let mut refusal = None;
            for (label, corner) in &corners {
                let mut project = base.clone();
                corner.apply(&mut project);
                match vertex(label.clone(), &project, corner.cards)? {
                    Ok(row) => values.push(row),
                    Err(reason) => {
                        refusal = Some(reason);
                        break;
                    }
                }
            }
            match refusal {
                Some(reason) => PropagatedTerm::Unmeasured { reason },
                None => PropagatedTerm::Measured {
                    half_width_k: deviation(&values),
                    method: "interval-vertex-resolve",
                    detail: format!(
                        "each stated coefficient varied independently by its author-supplied allowance ({}). Card coefficients use their shared discrepancy scale. Estimated vertex range.",
                        stated
                            .iter()
                            .map(|(name, e)| format!("`{name}` ±{e} relative"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    vertices: values,
                },
            }
        }
        (None, None) => PropagatedTerm::Unmeasured {
            reason: "no convection closure is declared, so no card allowance exists to propagate"
                .to_string(),
        },
        (None, Some(rel)) => {
            let mut values = Vec::new();
            let mut refusal = None;
            for scale in [1.0 - rel, 1.0 + rel] {
                match vertex(format!("card coefficient x{scale}"), &base, scale)? {
                    Ok(row) => values.push(row),
                    Err(reason) => refusal = refusal.or(Some(reason)),
                }
            }
            match refusal {
                Some(reason) => PropagatedTerm::Unmeasured { reason },
                None => PropagatedTerm::Measured {
                    half_width_k: deviation(&values),
                    method: "interval-vertex-resolve",
                    detail: format!(
                        "every card-derived coefficient scaled by 1 -/+ {rel}, the largest declared card discrepancy allowance (an engineering allowance, not a validated interval)"
                    ),
                    vertices: values,
                },
            }
        }
    };

    // Complete boundary/model-form corner design, with at most eight distinct
    // re-solves. Stronger convection can amplify either heating or cooling.
    // Charge excess over the separate widths once; do not publish a subset.
    let (boundary, interaction_excess_k) = if let Some(mf) = model_form.half_width()
        && !corners.is_empty()
    {
        input_propagation::account_joint_vertices(
            boundary,
            mf,
            nominal,
            &boundary_points,
            &corners,
            input_propagation::MAX_CORNERS,
            |label, temperature, factor, corner| {
                let mut project =
                    with_fan_pressure_scale(&with_inlet_temperature(&base, temperature), factor);
                corner.apply(&mut project);
                vertex(label, &project, corner.cards)
            },
        )?
    } else if let (Some(_), Some(mf), Some(rel)) =
        (boundary.half_width(), model_form.half_width(), allowance)
    {
        input_propagation::account_joint_design(
            boundary,
            mf,
            nominal,
            &boundary_points,
            rel,
            input_propagation::MAX_CORNERS,
            |label, temperature, factor, scale| {
                let project =
                    with_fan_pressure_scale(&with_inlet_temperature(&base, temperature), factor);
                vertex(label, &project, scale)
            },
        )?
    } else {
        // Missing individual evidence does not establish zero interaction.
        // The existing JSON projection represents this unknown as null.
        (boundary, f64::NAN)
    };

    // A linear enclosure belongs to the published mesh and actual field,
    // including an adaptive/ladder endpoint. Do not replace it with a base
    // mesh tolerance comparison or repeat a primal solve to estimate it.
    // Unsupported nonlinear/coupled models keep the explicitly Estimated
    // 100x tighter base-solve comparison, which is not an error bound.
    let mut tight = base.clone();
    let solver_algebraic = if let Some(term) = published_solver_algebraic {
        term.clone()
    } else {
        match tight.solver.as_mut() {
            None => PropagatedTerm::Unmeasured {
                reason: "no solver tolerance is declared".to_string(),
            },
            Some(solver) => {
                let declared = solver.tolerance_rel;
                solver.tolerance_rel = declared * 1e-2;
                match vertex(format!("tolerance {declared} x 0.01"), &tight, 1.0)? {
                    Ok(row) => PropagatedTerm::Measured {
                        half_width_k: (row.1 - nominal).abs(),
                        method: "tolerance-tightening-resolve",
                        detail: format!(
                            "the base nominal re-solved with the declared relative tolerance {declared} tightened 100x; the change is the Estimated effect of stopping at the declared tolerance"
                        ),
                        vertices: vec![row],
                    },
                    Err(reason) => PropagatedTerm::Unmeasured { reason },
                }
            }
        }
    };

    // Parameters: every declared material conductivity tolerance moved to its
    // lower and then its upper bound together. Undeclared stays NO-DATA; the
    // card claims themselves state no conductivity uncertainty.
    let declared: Vec<String> = spec
        .materials
        .iter()
        .flatten()
        .filter_map(|binding| {
            binding.conductivity_tolerance.as_ref().map(|t| {
                format!(
                    "`{}` +/-{} ({}: {})",
                    binding.region, t.rel, t.basis, t.source
                )
            })
        })
        .collect();
    let parameters = if declared.is_empty() {
        PropagatedTerm::Unmeasured {
            reason: "no material binding declares a conductivity tolerance and the bound cards state none".to_string(),
        }
    } else {
        let mut values = Vec::new();
        let mut refusal = None;
        for side in [-1.0, 1.0] {
            match vertex_with(
                format!(
                    "declared conductivity at its {} bound",
                    if side < 0.0 { "lower" } else { "upper" }
                ),
                &base,
                1.0,
                side,
            )? {
                Ok(row) => values.push(row),
                Err(reason) => refusal = refusal.or(Some(reason)),
            }
        }
        match refusal {
            Some(reason) => PropagatedTerm::Unmeasured { reason },
            None => PropagatedTerm::Measured {
                half_width_k: deviation(&values),
                method: "interval-vertex-resolve",
                detail: format!(
                    "every declared relative conductivity tolerance moved to its bounds together: {}; an engineering declaration, not a validated statistical interval",
                    declared.join("; ")
                ),
                vertices: values,
            },
        }
    };

    // Extend declared-parameter propagation without changing the original
    // conductivity-only path or inventing distributions from joint tolerances.
    let parameters = joint_parameters::propagate(
        &base,
        cards,
        nominal,
        parameters,
        work,
        |label, project, side| vertex_with(label, project, 1.0, side),
    )?;

    // Geometry: every declared surface-offset band moved outward and then
    // inward together, re-solved on the same topology. Undeclared stays
    // NO-DATA; a refused vertex (for example a band a thin fin cannot take)
    // keeps it NO-DATA with that reason.
    let offsets: Vec<String> = spec
        .geometry
        .iter()
        .flatten()
        .filter_map(|artifact| {
            artifact.surface_offset.as_ref().map(|o| {
                format!(
                    "`{}` +/-{} m ({}: {})",
                    artifact.role, o.offset_m, o.basis, o.source
                )
            })
        })
        .collect();
    let geometry = if offsets.is_empty() {
        PropagatedTerm::Unmeasured {
            reason: "no geometry artifact declares a surface-offset band".to_string(),
        }
    } else {
        let mut values = Vec::new();
        let mut refusal = None;
        for side in [-1.0, 1.0] {
            let label = format!(
                "declared surface offset {}",
                if side < 0.0 { "inward" } else { "outward" }
            );
            match vertex_at(label, &base, 1.0, 0.0, side)? {
                Ok(row) => values.push(row),
                Err(reason) => refusal = refusal.or(Some(reason)),
            }
        }
        match refusal {
            Some(reason) => PropagatedTerm::Unmeasured { reason },
            None => PropagatedTerm::Measured {
                half_width_k: deviation(&values),
                method: "interval-vertex-resolve",
                detail: format!(
                    "every declared uniform normal surface-offset band moved to its bounds together on the same mesh topology: {}; an engineering declaration, not a measured as-built deviation",
                    offsets.join("; ")
                ),
                vertices: values,
            },
        }
    };

    Ok(Some(InputPropagation {
        nominal_k: nominal,
        boundary,
        model_form,
        solver_algebraic,
        parameters,
        geometry,
        interaction_excess_k,
    }))
}

/// The conduction stage: the nominal solve plus, when the project declares
/// an envelope and one temperature-maximum requirement, the declared-input
/// propagation retained in the same receipt (so resume replays it).
#[allow(clippy::too_many_arguments)]
fn conduction_receipt(
    ledger: &Ledger,
    spec: &ProjectSpec,
    cards: &CardPackSet,
    context: &StageContext,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    resume: bool,
    available_wall_s: f64,
) -> Result<ConductionStageProduct, SolveRefusal> {
    let mut product = conduction_solve_receipt(
        ledger,
        spec,
        cards,
        context,
        run,
        work,
        resume,
        available_wall_s,
        None,
        1.0,
        0.0,
        0.0,
    )?;
    // The declared time-work cap includes exactly one coarse and one nested
    // fine trajectory. Steady perturbation re-solves and their certificates
    // describe a different equation and cannot enter this final-time budget.
    if transient::requested(spec) {
        // A finite-time capacity model still has an ordinary radiation-off
        // endpoint: the same transient without radiation, solved as its own
        // coarse/fine pair (docs/NATIVE_RADIATION_ONLY.md). A base-fidelity
        // nominal is already the radiation-on side; a ladder nominal is
        // compared at base fidelity, so measure_sensitivity re-solves it.
        let radiates = spec
            .cooling
            .as_ref()
            .and_then(|cooling| cooling.conduction.as_ref())
            .is_some_and(|setup| setup.radiation.is_some() || setup.enclosure_radiation.is_some());
        if radiates {
            let base_mesh = spec.solver.as_ref().is_none_or(|solver| {
                solver.fidelity != SOLVER_FIDELITY_LADDER
                    && solver.fidelity != SOLVER_FIDELITY_ADAPTIVE
            });
            let radiation_on_k = match temperature_maximum_region(spec) {
                Some(region) if base_mesh => region_maximum(&product.qoi_inputs, region, work)?,
                _ => None,
            };
            attach_radiation_sensitivity(
                &mut product,
                ledger,
                spec,
                cards,
                context,
                run,
                work,
                resume,
                available_wall_s,
                radiation_on_k,
            )?;
        }
        return Ok(product);
    }
    if let Some(propagation) = propagate_declared_inputs(
        ledger,
        spec,
        cards,
        context,
        run,
        work,
        resume,
        available_wall_s,
        product.qoi_inputs.solver_algebraic.as_ref(),
    )? {
        let closing = product.receipt.pop();
        debug_assert_eq!(
            closing,
            Some('}'),
            "a conduction receipt is one JSON object"
        );
        product.receipt.push_str(",\"propagation\":");
        product.receipt.push_str(&propagation.json()?);
        product.receipt.push('}');
        product.qoi_inputs.propagation = Some(propagation);
    }
    if let Some(term) = &product.qoi_inputs.solver_algebraic {
        product.receipt.pop();
        product.receipt.push_str(",\"solver_algebraic\":");
        product.receipt.push_str(&term.json()?);
        product.receipt.push('}');
    }
    if let Some(roundoff) = &product.qoi_inputs.roundoff {
        let closing = product.receipt.pop();
        debug_assert_eq!(
            closing,
            Some('}'),
            "a conduction receipt is one JSON object"
        );
        product.receipt.push_str(",\"roundoff\":");
        product.receipt.push_str(&roundoff.json()?);
        product.receipt.push('}');
    }
    let radiation_on_k = product
        .qoi_inputs
        .propagation
        .as_ref()
        .map(|propagation| propagation.nominal_k);
    attach_radiation_sensitivity(
        &mut product,
        ledger,
        spec,
        cards,
        context,
        run,
        work,
        resume,
        available_wall_s,
        radiation_on_k,
    )?;
    Ok(product)
}

/// Retain the paired radiation-on/off comparison, when the project radiates,
/// in the conduction receipt and the QoI stage inputs.
#[allow(clippy::too_many_arguments)]
fn attach_radiation_sensitivity(
    product: &mut ConductionStageProduct,
    ledger: &Ledger,
    spec: &ProjectSpec,
    cards: &CardPackSet,
    context: &StageContext,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    resume: bool,
    available_wall_s: f64,
    radiation_on_k: Option<f64>,
) -> Result<(), SolveRefusal> {
    if let Some(sensitivity) = radiation::measure_sensitivity(
        ledger,
        spec,
        cards,
        context,
        run,
        work,
        resume,
        available_wall_s,
        radiation_on_k,
    )? {
        product.receipt.pop();
        product.receipt.push_str(&format!(
            ",\"model_form_sensitivity\":{{\"radiation\":{}}}}}",
            sensitivity.json()?,
        ));
        product.qoi_inputs.radiation_sensitivity = Some(sensitivity);
    }
    Ok(())
}

fn assignment_receipt(
    spec: &ProjectSpec,
    context: &StageContext,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    resume: bool,
) -> Result<String, SolveRefusal> {
    let stage = SolveStage::Assign;
    let cancelled = || {
        if resume {
            cancelled_resume_refusal(run)
        } else {
            cancelled_fresh_refusal(run, Some(stage))
        }
    };
    work.checkpoint(SolveEvidencePhase::AssignmentDerivation, None, 0)
        .map_err(|_| cancelled())?;
    let assignments = spec.assignments.as_deref().unwrap_or(&[]);
    if assignments.is_empty() {
        work.checkpoint(SolveEvidencePhase::AssignmentDerivation, None, 1)
            .map_err(|_| cancelled())?;
        return Err(SolveRefusal::staged(
            "cli-solve-assignment",
            stage,
            "the project declares no geometry assignments",
            "declare assignments before solve",
        ));
    }
    let mut rows = String::new();
    let mut assignment_units = 0u64;
    for (index, assignment) in assignments.iter().enumerate() {
        work.checkpoint(
            SolveEvidencePhase::AssignmentDerivation,
            None,
            assignment_units,
        )
        .map_err(|_| cancelled())?;
        let mut imported = None;
        for entry in &context.verified_imports {
            let matches = evidence_bytes_equal(
                entry.role.as_bytes(),
                assignment.artifact.as_bytes(),
                work,
                SolveEvidencePhase::AssignmentDerivation,
                None,
            )
            .map_err(|error| match error {
                EvidenceCompareError::Cancelled => cancelled(),
                EvidenceCompareError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(stage), error)
                }
            })?;
            work.charge(DERIVATION_ITEM_WORK_BYTES)
                .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
            assignment_units = assignment_units.saturating_add(1);
            work.checkpoint(
                SolveEvidencePhase::AssignmentDerivation,
                None,
                assignment_units,
            )
            .map_err(|_| cancelled())?;
            if matches {
                imported = Some(entry);
                break;
            }
        }
        work.charge(DERIVATION_ITEM_WORK_BYTES)
            .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
        assignment_units = assignment_units.saturating_add(1);
        work.checkpoint(
            SolveEvidencePhase::AssignmentDerivation,
            None,
            assignment_units,
        )
        .map_err(|_| cancelled())?;
        let imported = imported.ok_or_else(|| {
            SolveRefusal::staged(
                "cli-solve-assignment",
                stage,
                format!(
                    "assignment target `{}` references geometry role `{}` with no \
                         verified import",
                    assignment.target, assignment.artifact
                ),
                "verify the import stage covers every assigned geometry role",
            )
        })?;
        if index > 0 {
            rows.push(',');
        }
        let _ = write!(
            rows,
            "{{\"target\":{},\"artifact_role\":{},\"length_unit\":{},\"promoted_mesh\":{},\"assignment_report\":{}}}",
            json_string(&assignment.target),
            json_string(&assignment.artifact),
            json_string(&assignment.length_unit),
            json_string(&imported.promoted_mesh.to_hex()),
            json_string(&imported.assignment_report.to_hex()),
        );
    }
    let receipt = format!(
        "{{\"schema\":{},\"run\":{},\"bindings\":[{rows}],\"authority\":\"declared targets \
         bound to verified import evidence\",\"no_claim\":\"selector re-resolution against \
         the mesh is the import's retained report; this stage does not re-run it\"}}",
        json_string(ASSIGN_RECEIPT_SCHEMA),
        json_string(&run.to_hex()),
    );
    work.checkpoint(SolveEvidencePhase::AssignmentDerivation, None, u64::MAX)
        .map_err(|_| cancelled())?;
    work.charge(u64::try_from(receipt.len()).map_err(|_| {
        invocation_work_refusal(
            Some(run),
            Some(stage),
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?)
    .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    Ok(receipt)
}

fn qoi_progress_line(
    run: &str,
    ordinal: u32,
    status: &str,
    wall_s: f64,
    elapsed_ms: f64,
    summary: QoiProgressSummary,
) -> String {
    let weakest_term = summary
        .weakest_term
        .map_or_else(|| "null".to_string(), json_string);
    format!(
        "{{\"schema\":\"frankensim.cli.solve-progress.v1\",\"run\":{},\"stage\":\"qoi\",\"ordinal\":{ordinal},\"status\":{},\"wall_s\":{wall_s},\"elapsed_ms\":{},\"qoi_count\":{},\"verdict\":{},\"weakest_term\":{weakest_term},\"budget_terms_measured\":{},\"budget_terms_total\":{}}}",
        json_string(run),
        json_string(status),
        elapsed_ms,
        summary.qoi_count,
        json_string(summary.verdict),
        summary.budget_terms_measured,
        summary.budget_terms_total,
    )
}

#[derive(Debug)]
enum ImportSummaryError {
    Cancelled,
    WorkEnvelope(InvocationWorkExceeded),
    Ledger(LedgerError),
    Invalid(String),
    Unsupported(String),
}

impl From<LedgerError> for ImportSummaryError {
    fn from(error: LedgerError) -> Self {
        Self::Ledger(error)
    }
}

impl From<EvidenceReadError> for ImportSummaryError {
    fn from(error: EvidenceReadError) -> Self {
        match error {
            EvidenceReadError::Cancelled => Self::Cancelled,
            EvidenceReadError::WorkEnvelope(error) => Self::WorkEnvelope(error),
            EvidenceReadError::Ledger(error) => Self::Ledger(error),
        }
    }
}

impl From<CandidateOpReadError> for ImportSummaryError {
    fn from(error: CandidateOpReadError) -> Self {
        match error {
            CandidateOpReadError::Cancelled => Self::Cancelled,
            CandidateOpReadError::WorkEnvelope(error) => Self::WorkEnvelope(error),
            CandidateOpReadError::Ledger(error) => Self::Ledger(error),
        }
    }
}

impl From<VisibleOpScanError> for ImportSummaryError {
    fn from(error: VisibleOpScanError) -> Self {
        match error {
            VisibleOpScanError::Cancelled => Self::Cancelled,
            VisibleOpScanError::WorkEnvelope(error) => Self::WorkEnvelope(error),
            VisibleOpScanError::Ledger(error) => Self::Ledger(error),
        }
    }
}

fn materialize_evidence_artifact(
    ledger: &Ledger,
    work: EvidenceWork<'_>,
    artifact: ContentHash,
    cap: u64,
    phase: SolveEvidencePhase,
    source_index: Option<usize>,
) -> Result<Option<Vec<u8>>, EvidenceReadError> {
    let _span = TraceSpan::new("materialize_evidence_artifact");
    work.checkpoint(phase, source_index, 0)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let mut bytes = Vec::new();
    let mut processed = 0u64;
    let controlled = ledger.read_artifact_chunks_bounded_controlled(&artifact, cap, &mut |tile| {
        if work.checkpoint(phase, source_index, processed).is_err() {
            return ControlFlow::Break(EvidenceReadError::Cancelled);
        }
        let Ok(tile_len) = u64::try_from(tile.len()) else {
            return ControlFlow::Break(EvidenceReadError::Ledger(LedgerError::Invalid {
                field: "solve evidence materialization".to_string(),
                problem: "tile length is outside the ledger byte range".to_string(),
            }));
        };
        if let Err(error) = work.charge(tile_len) {
            return ControlFlow::Break(EvidenceReadError::WorkEnvelope(error));
        }
        if bytes.try_reserve(tile.len()).is_err() {
            return ControlFlow::Break(EvidenceReadError::Ledger(LedgerError::Invalid {
                field: "solve evidence materialization".to_string(),
                problem: "allocation refused under the admitted evidence envelope".to_string(),
            }));
        }
        bytes.extend_from_slice(tile);
        let Some(next) = processed.checked_add(tile_len) else {
            return ControlFlow::Break(EvidenceReadError::Ledger(LedgerError::Invalid {
                field: "solve evidence materialization".to_string(),
                problem: "materialized byte count overflowed u64".to_string(),
            }));
        };
        processed = next;
        if work.checkpoint(phase, source_index, processed).is_err() {
            return ControlFlow::Break(EvidenceReadError::Cancelled);
        }
        ControlFlow::Continue(())
    });
    work.checkpoint(phase, source_index, processed)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let controlled = controlled.map_err(EvidenceReadError::Ledger)?;
    match controlled {
        None => Ok(None),
        Some(ControlFlow::Break(error)) => Err(error),
        Some(ControlFlow::Continue(streamed)) if streamed == processed => Ok(Some(bytes)),
        Some(ControlFlow::Continue(streamed)) => {
            Err(EvidenceReadError::Ledger(LedgerError::Invalid {
                field: "solve evidence materialization".to_string(),
                problem: format!(
                    "controlled read completed {streamed} bytes but delivered {processed}"
                ),
            }))
        }
    }
}

fn verify_evidence_artifact(
    ledger: &Ledger,
    work: EvidenceWork<'_>,
    artifact: ContentHash,
    cap: u64,
    phase: SolveEvidencePhase,
    source_index: Option<usize>,
) -> Result<Option<u64>, EvidenceReadError> {
    let _span = TraceSpan::new("verify_evidence_artifact");
    work.checkpoint(phase, source_index, 0)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let mut processed = 0u64;
    let controlled = ledger.read_artifact_chunks_bounded_controlled(&artifact, cap, &mut |tile| {
        if work.checkpoint(phase, source_index, processed).is_err() {
            return ControlFlow::Break(EvidenceReadError::Cancelled);
        }
        let Ok(tile_len) = u64::try_from(tile.len()) else {
            return ControlFlow::Break(EvidenceReadError::Ledger(LedgerError::Invalid {
                field: "solve evidence verification".to_string(),
                problem: "tile length is outside the ledger byte range".to_string(),
            }));
        };
        if let Err(error) = work.charge(tile_len) {
            return ControlFlow::Break(EvidenceReadError::WorkEnvelope(error));
        }
        let Some(next) = processed.checked_add(tile_len) else {
            return ControlFlow::Break(EvidenceReadError::Ledger(LedgerError::Invalid {
                field: "solve evidence verification".to_string(),
                problem: "verified byte count overflowed u64".to_string(),
            }));
        };
        processed = next;
        if work.checkpoint(phase, source_index, processed).is_err() {
            return ControlFlow::Break(EvidenceReadError::Cancelled);
        }
        ControlFlow::Continue(())
    });
    work.checkpoint(phase, source_index, processed)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let controlled = controlled.map_err(EvidenceReadError::Ledger)?;
    match controlled {
        None => Ok(None),
        Some(ControlFlow::Break(error)) => Err(error),
        Some(ControlFlow::Continue(streamed)) if streamed == processed => Ok(Some(streamed)),
        Some(ControlFlow::Continue(streamed)) => {
            Err(EvidenceReadError::Ledger(LedgerError::Invalid {
                field: "solve evidence verification".to_string(),
                problem: format!(
                    "controlled read completed {streamed} bytes but delivered {processed}"
                ),
            }))
        }
    }
}

fn evidence_utf8_string(
    bytes: &[u8],
    work: EvidenceWork<'_>,
    phase: SolveEvidencePhase,
    source_index: Option<usize>,
    label: &str,
) -> Result<String, EvidenceUtf8Error> {
    work.checkpoint(phase, source_index, 0)
        .map_err(|_| EvidenceUtf8Error::Cancelled)?;
    let mut output = String::new();
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let proposed_end = cursor
            .checked_add(EVIDENCE_POLL_BYTES)
            .unwrap_or(bytes.len())
            .min(bytes.len());
        let mut end = proposed_end;
        if end < bytes.len() {
            let mut backed_up = 0usize;
            while end > cursor && bytes[end] & 0b1100_0000 == 0b1000_0000 {
                end -= 1;
                backed_up += 1;
                if backed_up > 3 {
                    end = proposed_end;
                    break;
                }
            }
        }
        if end == cursor {
            end = proposed_end;
        }
        let tile = &bytes[cursor..end];
        let text = core::str::from_utf8(tile);
        let inspected = u64::try_from(end)
            .map_err(|_| EvidenceUtf8Error::Invalid(format!("{label} length is outside u64")))?;
        work.checkpoint(phase, source_index, inspected)
            .map_err(|_| EvidenceUtf8Error::Cancelled)?;
        let text = text.map_err(|error| {
            EvidenceUtf8Error::Invalid(format!(
                "{label} is not UTF-8 at byte {}",
                cursor.saturating_add(error.valid_up_to())
            ))
        })?;
        let reserve = output.try_reserve(text.len());
        work.checkpoint(phase, source_index, inspected)
            .map_err(|_| EvidenceUtf8Error::Cancelled)?;
        reserve.map_err(|_| {
            EvidenceUtf8Error::Invalid(format!("{label} UTF-8 output allocation was refused"))
        })?;
        let tile_len = u64::try_from(tile.len()).map_err(|_| {
            EvidenceUtf8Error::WorkEnvelope(InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            })
        })?;
        work.charge(tile_len)
            .map_err(EvidenceUtf8Error::WorkEnvelope)?;
        output.push_str(text);
        cursor = end;
        let processed = u64::try_from(cursor)
            .map_err(|_| EvidenceUtf8Error::Invalid(format!("{label} length is outside u64")))?;
        work.checkpoint(phase, source_index, processed)
            .map_err(|_| EvidenceUtf8Error::Cancelled)?;
    }
    let completed = u64::try_from(cursor)
        .map_err(|_| EvidenceUtf8Error::Invalid(format!("{label} length is outside u64")))?;
    work.checkpoint(phase, source_index, completed)
        .map_err(|_| EvidenceUtf8Error::Cancelled)?;
    Ok(output)
}

fn evidence_bytes_equal(
    left: &[u8],
    right: &[u8],
    work: EvidenceWork<'_>,
    phase: SolveEvidencePhase,
    source_index: Option<usize>,
) -> Result<bool, EvidenceCompareError> {
    let _span = TraceSpan::new("evidence_bytes_equal");
    work.checkpoint(phase, source_index, 0)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    if left.len() != right.len() {
        work.checkpoint(phase, source_index, 0)
            .map_err(|_| EvidenceCompareError::Cancelled)?;
        return Ok(false);
    }
    let mut compared = 0u64;
    for (left_tile, right_tile) in left
        .chunks(EVIDENCE_POLL_BYTES)
        .zip(right.chunks(EVIDENCE_POLL_BYTES))
    {
        work.checkpoint(phase, source_index, compared)
            .map_err(|_| EvidenceCompareError::Cancelled)?;
        let matches = left_tile == right_tile;
        let tile_len = u64::try_from(left_tile.len()).map_err(|_| {
            EvidenceCompareError::WorkEnvelope(InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            })
        })?;
        compared = compared
            .checked_add(tile_len)
            .ok_or(EvidenceCompareError::WorkEnvelope(
                InvocationWorkExceeded::CumulativeBytes {
                    attempted: u64::MAX,
                },
            ))?;
        work.checkpoint(phase, source_index, compared)
            .map_err(|_| EvidenceCompareError::Cancelled)?;
        work.charge(tile_len)
            .map_err(EvidenceCompareError::WorkEnvelope)?;
        if !matches {
            return Ok(false);
        }
    }
    Ok(true)
}

fn render_canonical_project_json(
    spec: &ProjectSpec,
    work: EvidenceWork<'_>,
) -> Result<String, ProjectRenderError> {
    let phase = SolveEvidencePhase::CanonicalProjectRender;
    work.checkpoint(phase, None, 0)
        .map_err(|_| ProjectRenderError::Cancelled)?;
    let rendered = fs_project::print_json(spec);
    work.checkpoint(phase, None, 1)
        .map_err(|_| ProjectRenderError::Cancelled)?;
    let rendered = rendered.map_err(|error| {
        ProjectRenderError::Invalid(format!("canonical project JSON failed: {error:?}"))
    })?;
    let bytes = u64::try_from(rendered.len()).map_err(|_| {
        ProjectRenderError::WorkEnvelope(InvocationWorkExceeded::CumulativeBytes {
            attempted: u64::MAX,
        })
    })?;
    work.charge(bytes)
        .map_err(ProjectRenderError::WorkEnvelope)?;
    Ok(rendered)
}

fn five_explicits_match(
    row: &OpRow,
    expectations: RenderedExplicitsRef<'_>,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<bool, EvidenceCompareError> {
    let phase = SolveEvidencePhase::FiveExplicitsCompare;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    let fields: [(&[u8], &[u8]); 4] = [
        (row.seed.as_slice(), expectations.seed),
        (row.versions.as_bytes(), expectations.versions.as_bytes()),
        (row.budget.as_bytes(), expectations.budget.as_bytes()),
        (
            row.capability.as_bytes(),
            expectations.capability.as_bytes(),
        ),
    ];
    let mut compared = 0u64;
    for (retained, expected) in fields {
        if retained.len() != expected.len() {
            let next = compared.saturating_add(1);
            work.checkpoint(phase, plan_index, next)
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            work.charge(1).map_err(EvidenceCompareError::WorkEnvelope)?;
            return Ok(false);
        }
        for (retained_tile, expected_tile) in retained
            .chunks(EVIDENCE_POLL_BYTES)
            .zip(expected.chunks(EVIDENCE_POLL_BYTES))
        {
            work.checkpoint(phase, plan_index, compared)
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            let matches = retained_tile == expected_tile;
            let tile_len = u64::try_from(retained_tile.len()).unwrap_or(u64::MAX);
            compared = compared.saturating_add(tile_len);
            work.checkpoint(phase, plan_index, compared)
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            work.charge(tile_len)
                .map_err(EvidenceCompareError::WorkEnvelope)?;
            if !matches {
                return Ok(false);
            }
        }
    }
    work.checkpoint(phase, plan_index, u64::MAX)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    Ok(true)
}

fn geometry_source_identity_controlled(
    artifact: &GeometryArtifact,
    work: EvidenceWork<'_>,
    source_index: usize,
) -> Result<String, EvidenceCompareError> {
    let phase = SolveEvidencePhase::ProjectIdentityDerive;
    let plan_index = Some(source_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    let identity = geometry_source_identity(artifact);
    work.checkpoint(phase, plan_index, 1)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    let charge = u64::try_from(identity.len())
        .ok()
        .and_then(|bytes| bytes.checked_add(DERIVATION_ITEM_WORK_BYTES))
        .ok_or(EvidenceCompareError::WorkEnvelope(
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        ))?;
    work.charge(charge)
        .map_err(EvidenceCompareError::WorkEnvelope)?;
    Ok(identity)
}

fn controlled_candidate_text(
    op: i64,
    field: &'static str,
    bytes: Vec<u8>,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<String, CandidateOpReadError> {
    let phase = SolveEvidencePhase::CandidateOpTextConversion;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| CandidateOpReadError::Cancelled)?;
    let converted = String::from_utf8(bytes);
    work.checkpoint(phase, plan_index, 1)
        .map_err(|_| CandidateOpReadError::Cancelled)?;
    converted.map_err(|_| {
        CandidateOpReadError::Ledger(LedgerError::OpCorrupt {
            op,
            detail: format!(
                "controlled {field} delivery was not UTF-8 despite the guarded text-field read"
            ),
        })
    })
}

pub(crate) fn read_visible_op_page(
    ledger: &Ledger,
    cursor: Option<VisibleOpCursor>,
    work: EvidenceWork<'_>,
    page_index: usize,
) -> Result<VisibleOpPage, VisibleOpScanError> {
    let _span = TraceSpan::new("read_visible_op_page");
    let phase = SolveEvidencePhase::VisibleOpPage;
    let plan_index = Some(page_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| VisibleOpScanError::Cancelled)?;
    let mut examined_rows = 0u64;
    let controlled = ledger.visible_op_ids_page_controlled(
        MAIN_BRANCH,
        cursor,
        MAX_VISIBLE_OP_PAGE_ROWS,
        |progress| {
            if work
                .checkpoint(phase, plan_index, progress.examined_rows)
                .is_err()
            {
                return ControlFlow::Break(VisibleOpScanError::Cancelled);
            }
            let Some(delta) = progress.examined_rows.checked_sub(examined_rows) else {
                return ControlFlow::Break(VisibleOpScanError::Ledger(LedgerError::Invalid {
                    field: "visible_op_page.progress".to_string(),
                    problem: "controlled visible-op progress regressed".to_string(),
                }));
            };
            let Some(charge) = delta.checked_mul(OP_ID_WORK_BYTES) else {
                return ControlFlow::Break(VisibleOpScanError::WorkEnvelope(
                    InvocationWorkExceeded::CumulativeBytes {
                        attempted: u64::MAX,
                    },
                ));
            };
            if let Err(error) = work.charge(charge) {
                return ControlFlow::Break(VisibleOpScanError::WorkEnvelope(error));
            }
            examined_rows = progress.examined_rows;
            if work
                .checkpoint(phase, plan_index, progress.examined_rows)
                .is_err()
            {
                ControlFlow::Break(VisibleOpScanError::Cancelled)
            } else {
                ControlFlow::Continue(())
            }
        },
    );
    work.checkpoint(phase, plan_index, u64::MAX)
        .map_err(|_| VisibleOpScanError::Cancelled)?;
    let controlled = controlled.map_err(VisibleOpScanError::Ledger)?;
    match controlled {
        ControlledVisibleOpPage::Break { reason, .. } => Err(reason),
        ControlledVisibleOpPage::Complete(page) => Ok(page),
    }
}

pub(crate) fn read_op_edges_controlled(
    ledger: &Ledger,
    op: i64,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<BoundedOpArtifactEdges, EvidenceReadError> {
    let phase = SolveEvidencePhase::EdgePageRead;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let result = ledger.op_artifact_edges_bounded(op, EDGE_SCAN_CAP);
    work.checkpoint(phase, plan_index, 1)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let page = result.map_err(EvidenceReadError::Ledger)?;
    let observed_items = page
        .edges
        .len()
        .checked_add(usize::from(page.truncated))
        .and_then(|count| u64::try_from(count).ok())
        .and_then(|count| count.checked_mul(EDGE_ITEM_WORK_BYTES))
        .ok_or(EvidenceReadError::WorkEnvelope(
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        ))?;
    work.charge(observed_items)
        .map_err(EvidenceReadError::WorkEnvelope)?;
    Ok(page)
}

pub(crate) fn read_artifact_info_controlled(
    ledger: &Ledger,
    artifact: &ContentHash,
    work: EvidenceWork<'_>,
    descriptor_index: usize,
) -> Result<Option<ArtifactInfo>, EvidenceReadError> {
    let _span = TraceSpan::new("read_artifact_info_controlled");
    let phase = SolveEvidencePhase::ArtifactDescriptorRead;
    let plan_index = Some(descriptor_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let result = {
        let _raw = TraceSpan::new("raw.artifact_info");
        ledger.artifact_info(artifact)
    };
    work.checkpoint(phase, plan_index, 1)
        .map_err(|_| EvidenceReadError::Cancelled)?;
    let info = result.map_err(EvidenceReadError::Ledger)?;
    let variable_bytes = match info.as_ref() {
        Some(info) => info
            .kind
            .len()
            .checked_add(info.meta.as_ref().map_or(0, String::len))
            .ok_or(EvidenceReadError::WorkEnvelope(
                InvocationWorkExceeded::CumulativeBytes {
                    attempted: u64::MAX,
                },
            ))?,
        None => 0,
    };
    let charge = u64::try_from(variable_bytes)
        .ok()
        .and_then(|bytes| bytes.checked_add(DERIVATION_ITEM_WORK_BYTES))
        .ok_or(EvidenceReadError::WorkEnvelope(
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        ))?;
    work.charge(charge)
        .map_err(EvidenceReadError::WorkEnvelope)?;
    Ok(info)
}

/// How often a read of one operation begins again.
const OPERATION_READS: u32 = 8;

/// Read again when an operation did not hold still. The ledger counts every write of every program, so a run in another
/// terminal looks like damage to the one that reads. Real damage is there each time, and is refused after the last.
fn settled<T>(
    mut read: impl FnMut() -> Result<T, CandidateOpReadError>,
) -> Result<T, CandidateOpReadError> {
    for again in 1..OPERATION_READS {
        match read() {
            Err(CandidateOpReadError::Ledger(LedgerError::OpCorrupt { .. })) => {
                std::thread::sleep(std::time::Duration::from_millis(1 << again));
            }
            settled => return settled,
        }
    }
    read()
}

pub(crate) fn read_candidate_op(
    ledger: &Ledger,
    op: i64,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<Option<ControlledCandidateOp>, CandidateOpReadError> {
    settled(|| read_candidate_op_once(ledger, op, work, candidate_index))
}

fn read_candidate_op_once(
    ledger: &Ledger,
    op: i64,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<Option<ControlledCandidateOp>, CandidateOpReadError> {
    let _span = TraceSpan::new("read_candidate_op");
    let phase = SolveEvidencePhase::CandidateOpRowRead;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| CandidateOpReadError::Cancelled)?;
    let mut fields = CandidateOpFields::default();
    let mut delivered = 0u64;
    let raw_span = TraceSpan::new("raw.read_op_fields_controlled");
    let controlled = ledger.read_op_fields_controlled(op, |field, offset, tile| {
        let callback_units = delivered.saturating_add(1);
        if work.checkpoint(phase, plan_index, callback_units).is_err() {
            return ControlFlow::Break(CandidateOpReadError::Cancelled);
        }
        let output = fields.field_mut(field);
        let expected_offset = u64::try_from(output.len()).unwrap_or(u64::MAX);
        if offset != expected_offset {
            return ControlFlow::Break(CandidateOpReadError::Ledger(LedgerError::OpCorrupt {
                op,
                detail: format!(
                    "controlled {} field resumed at byte {offset}, expected {expected_offset}",
                    field.as_str()
                ),
            }));
        }
        let tile_len = u64::try_from(tile.len()).unwrap_or(u64::MAX);
        if let Err(error) = work.charge(tile_len) {
            return ControlFlow::Break(CandidateOpReadError::WorkEnvelope(error));
        }
        if output.try_reserve(tile.len()).is_err() {
            return ControlFlow::Break(CandidateOpReadError::Ledger(LedgerError::Invalid {
                field: format!("op.{field}", field = field.as_str()),
                problem: format!(
                    "allocation for controlled operation {op} field {} was refused",
                    field.as_str()
                ),
            }));
        }
        output.extend_from_slice(tile);
        delivered = delivered.saturating_add(tile_len);
        if work
            .checkpoint(phase, plan_index, delivered.saturating_add(1))
            .is_err()
        {
            ControlFlow::Break(CandidateOpReadError::Cancelled)
        } else {
            ControlFlow::Continue(())
        }
    });
    drop(raw_span);
    work.checkpoint(phase, plan_index, u64::MAX)
        .map_err(|_| CandidateOpReadError::Cancelled)?;
    let controlled = controlled.map_err(CandidateOpReadError::Ledger)?;
    let complete = match controlled {
        ControlledOpRead::NotFound => return Ok(None),
        ControlledOpRead::Break(error) => return Err(error),
        ControlledOpRead::Complete(complete) => complete,
    };
    let metadata = complete.metadata;
    let exact_len = |field: &'static str,
                     expected: Option<u64>,
                     observed: usize|
     -> Result<(), CandidateOpReadError> {
        let observed = u64::try_from(observed).unwrap_or(u64::MAX);
        if expected.map_or(observed == 0, |expected| expected == observed) {
            Ok(())
        } else {
            Err(CandidateOpReadError::Ledger(LedgerError::OpCorrupt {
                op,
                detail: format!(
                    "controlled {field} delivery length {observed} disagrees with metadata \
                     length {expected:?}"
                ),
            }))
        }
    };
    exact_len("session", metadata.session_len, fields.session.len())?;
    exact_len("IR", Some(metadata.ir_len), fields.ir.len())?;
    exact_len("seed", Some(metadata.seed_len), fields.seed.len())?;
    exact_len(
        "versions",
        Some(metadata.versions_len),
        fields.versions.len(),
    )?;
    exact_len("budget", Some(metadata.budget_len), fields.budget.len())?;
    exact_len(
        "capability",
        Some(metadata.capability_len),
        fields.capability.len(),
    )?;
    exact_len(
        "diagnostic",
        metadata.diagnostic_len,
        fields.diagnostic.len(),
    )?;
    let session = metadata.session_len.map(|_| fields.session);
    let diagnostic = if metadata.diagnostic_len.is_some() {
        Some(controlled_candidate_text(
            op,
            "diagnostic",
            fields.diagnostic,
            work,
            candidate_index,
        )?)
    } else {
        None
    };
    let row = OpRow {
        id: metadata.id,
        session,
        ir: controlled_candidate_text(op, "IR", fields.ir, work, candidate_index)?,
        seed: fields.seed,
        versions: controlled_candidate_text(
            op,
            "versions",
            fields.versions,
            work,
            candidate_index,
        )?,
        budget: controlled_candidate_text(op, "budget", fields.budget, work, candidate_index)?,
        capability: controlled_candidate_text(
            op,
            "capability",
            fields.capability,
            work,
            candidate_index,
        )?,
        t_start: metadata.t_start,
        t_end: metadata.t_end,
        outcome: metadata.outcome.map(|outcome| outcome.as_str().to_string()),
        diag: diagnostic,
    };
    Ok(Some(ControlledCandidateOp {
        row,
        branch: metadata.branch,
        exec_mode: metadata.exec_mode,
        prehashed_content: complete.prehashed_content,
    }))
}

/// Verify the content identity of an operation whose row was read and checked before. When the ledger was written to since
/// then, the operation is read again, and has to be the one that was checked.
fn verify_candidate_op_identity(
    ledger: &Ledger,
    candidate: &ControlledCandidateOp,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<(), CandidateOpReadError> {
    match verify_candidate_op_identity_once(ledger, candidate, work, candidate_index) {
        Err(CandidateOpReadError::Ledger(LedgerError::OpCorrupt { .. })) => {}
        verified => return verified,
    }
    let op = candidate.row.id;
    settled(|| {
        let now = read_candidate_op_once(ledger, op, work, candidate_index)?.filter(|now| {
            now.row == candidate.row
                && now.branch == candidate.branch
                && now.exec_mode == candidate.exec_mode
        });
        let Some(now) = now else {
            return Err(CandidateOpReadError::Ledger(LedgerError::OpCorrupt {
                op,
                detail: "the operation is not the one that was checked before".to_owned(),
            }));
        };
        verify_candidate_op_identity_once(ledger, &now, work, candidate_index)
    })
}

fn verify_candidate_op_identity_once(
    ledger: &Ledger,
    candidate: &ControlledCandidateOp,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<(), CandidateOpReadError> {
    let phase = SolveEvidencePhase::OperationContentIdentity;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| CandidateOpReadError::Cancelled)?;
    let result = ledger.verify_op_content_identity_prehashed(&candidate.prehashed_content);
    work.checkpoint(phase, plan_index, u64::MAX)
        .map_err(|_| CandidateOpReadError::Cancelled)?;
    work.charge(OP_CONTENT_IDENTITY_WORK_BYTES)
        .map_err(CandidateOpReadError::WorkEnvelope)?;
    result.map_err(CandidateOpReadError::Ledger)?;
    Ok(())
}

/// Locate the latest completed canonical import op for this exact project.
///
/// Invalid decoys are ignored; database/read failures and truncated edge
/// scans are not. A candidate becomes usable only after its versioned IR,
/// Five Explicits, complete typed edge set, and whole summary payload match
/// the import driver's writer contract.
fn find_import_summary(
    ledger: &Ledger,
    spec: &ProjectSpec,
    project_hash: ContentHash,
    work: EvidenceWork<'_>,
    expectations: RenderedExplicitsRef<'_>,
) -> Result<Option<ImportSummary>, ImportSummaryError> {
    let mut cursor = None;
    let mut page_index = 0usize;
    let mut candidate_index = 0usize;
    let mut visible_ids = 0usize;
    loop {
        if page_index >= MAX_SOLVE_VISIBLE_OP_PAGES {
            return Err(ImportSummaryError::WorkEnvelope(
                InvocationWorkExceeded::VisiblePages {
                    limit: MAX_SOLVE_VISIBLE_OP_PAGES,
                },
            ));
        }
        let page = read_visible_op_page(ledger, cursor, work, page_index)?;
        page_index = page_index.saturating_add(1);
        if page.truncated != page.next_cursor.is_some() {
            return Err(ImportSummaryError::Ledger(LedgerError::Invalid {
                field: "visible_op_page".to_string(),
                problem: "controlled page truncation and continuation disagree".to_string(),
            }));
        }
        'candidate: for id in page.op_ids {
            if visible_ids >= MAX_SOLVE_VISIBLE_OP_IDS {
                return Err(ImportSummaryError::WorkEnvelope(
                    InvocationWorkExceeded::VisibleIds {
                        limit: MAX_SOLVE_VISIBLE_OP_IDS,
                    },
                ));
            }
            visible_ids = visible_ids.saturating_add(1);
            let this_candidate = candidate_index;
            candidate_index = candidate_index.saturating_add(1);
            let Some(candidate) = read_candidate_op(ledger, id, work, this_candidate)? else {
                continue;
            };
            let attestation = match attest_import_row(
                ledger,
                spec,
                id,
                &candidate,
                work,
                this_candidate,
                expectations,
            ) {
                Ok(attestation) => attestation,
                Err(ImportSummaryError::Invalid(_)) => continue,
                Err(error @ ImportSummaryError::Cancelled)
                | Err(error @ ImportSummaryError::WorkEnvelope(_))
                | Err(error @ ImportSummaryError::Unsupported(_))
                | Err(error @ ImportSummaryError::Ledger(_)) => return Err(error),
            };
            let edges = read_op_edges_controlled(ledger, id, work, this_candidate)?;
            if edges.truncated {
                return Err(ImportSummaryError::Ledger(LedgerError::Invalid {
                    field: "geometry_import_edges".to_string(),
                    problem: format!(
                        "operation {id} exceeds the complete {EDGE_SCAN_CAP}-edge import scan"
                    ),
                }));
            }
            let expected_edge_count = attestation
                .sources
                .len()
                .checked_mul(4)
                .and_then(|count| count.checked_add(1))
                .expect("solve source cap makes import edge count representable");
            if edges.edges.len() != expected_edge_count {
                continue;
            }
            let mut raw_inputs = 0usize;
            let mut promotion_outputs = 0usize;
            let mut mesh_outputs = 0usize;
            let mut assignment_outputs = 0usize;
            let mut summary_artifact = None;
            for (descriptor_index, edge) in edges.edges.iter().enumerate() {
                let Some(info) =
                    read_artifact_info_controlled(ledger, &edge.artifact, work, descriptor_index)?
                else {
                    continue 'candidate;
                };
                match (edge.role, info.kind.as_str()) {
                    (EdgeRole::In, IMPORT_RAW_KIND) => raw_inputs += 1,
                    (EdgeRole::Out, IMPORT_PROMOTION_KIND) => promotion_outputs += 1,
                    (EdgeRole::Out, IMPORT_MESH_KIND) => mesh_outputs += 1,
                    (EdgeRole::Out, IMPORT_ASSIGNMENT_KIND) => assignment_outputs += 1,
                    (EdgeRole::Out, IMPORT_SUMMARY_KIND) if summary_artifact.is_none() => {
                        summary_artifact = Some(edge.artifact);
                    }
                    _ => continue 'candidate,
                }
            }
            let source_count = attestation.sources.len();
            if raw_inputs != source_count
                || promotion_outputs != source_count
                || mesh_outputs != source_count
                || assignment_outputs != source_count
            {
                continue;
            }
            let Some(summary_artifact) = summary_artifact else {
                continue;
            };
            match validate_import_evidence(
                ledger,
                spec,
                project_hash,
                id,
                summary_artifact,
                &attestation,
                &edges.edges,
                work,
                this_candidate,
            ) {
                Ok(summary) => return Ok(Some(summary)),
                Err(ImportSummaryError::Invalid(_)) => {}
                Err(error @ ImportSummaryError::Cancelled)
                | Err(error @ ImportSummaryError::WorkEnvelope(_))
                | Err(error @ ImportSummaryError::Unsupported(_))
                | Err(error @ ImportSummaryError::Ledger(_)) => return Err(error),
            }
        }
        match page.next_cursor {
            Some(next) => {
                if visible_ids >= MAX_SOLVE_VISIBLE_OP_IDS {
                    return Err(ImportSummaryError::WorkEnvelope(
                        InvocationWorkExceeded::VisibleIds {
                            limit: MAX_SOLVE_VISIBLE_OP_IDS,
                        },
                    ));
                }
                cursor = Some(next);
            }
            None => return Ok(None),
        }
    }
}

thread_local! {
    /// Export-trace accumulators: helper name → (calls, seconds). Populated only
    /// when `FS_CLI_TRACE_EXPORT` is set; dumped by `dump_trace_spans`.
    static TRACE_SPANS: std::cell::RefCell<BTreeMap<&'static str, (u64, f64)>> =
        std::cell::RefCell::new(BTreeMap::new());
}

struct TraceSpan {
    name: &'static str,
    start: Option<std::time::Instant>,
}

impl TraceSpan {
    fn new(name: &'static str) -> Self {
        let start = std::env::var_os("FS_CLI_TRACE_EXPORT").map(|_| std::time::Instant::now());
        Self { name, start }
    }
}

impl Drop for TraceSpan {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let secs = start.elapsed().as_secs_f64();
            TRACE_SPANS.with(|spans| {
                let mut spans = spans.borrow_mut();
                let entry = spans.entry(self.name).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += secs;
            });
        }
    }
}

pub(crate) fn dump_trace_spans() {
    TRACE_SPANS.with(|spans| {
        for (name, (calls, secs)) in spans.borrow().iter() {
            eprintln!("TRACE span {name}: {calls} calls, {secs:.3}s");
        }
    });
}

/// Load and independently attest the latest sealed driver state for a run.
///
/// The legacy envelope expectation used while decoding is only a bounded
/// codec check: its byte identity is derived from the candidate bytes and
/// grants no authority. Resume eligibility comes exclusively from
/// [`validate_resume_candidate`], which re-attests the complete canonical
/// operation and checkpoint chain before a governor is opened.
struct ThermalResumeAttestor {
    import_cache: Option<Rc<ResumeImportCache>>,
    proof: ResumeProof,
}

impl ResumeAttestor for ThermalResumeAttestor {
    type Stage = SolveStage;
    type Verified = VerifiedResume;

    fn schema(&self) -> &'static PipelineSchema {
        &THERMAL_PIPELINE_SCHEMA
    }

    fn decode_state(
        &self,
        ledger: &Ledger,
        run: SolveRunId,
        artifact: ContentHash,
        work: EvidenceWork<'_>,
    ) -> Result<SolveDriverState, SolveRefusal> {
        decode_driver_state(ledger, run, artifact, work)
    }

    fn validate_candidate(
        &mut self,
        ledger: &Ledger,
        run: SolveRunId,
        state: SolveDriverState,
        state_artifact: ContentHash,
        discovery_op: i64,
        work: EvidenceWork<'_>,
    ) -> Result<Self::Verified, SolveRefusal> {
        validate_resume_candidate(
            ledger,
            run,
            state,
            state_artifact,
            discovery_op,
            work,
            &mut self.import_cache,
            self.proof,
        )
    }

    fn completed_len(verified: &Self::Verified) -> usize {
        verified.state.completed.len()
    }
}

fn load_latest_state(
    ledger: &Ledger,
    run: SolveRunId,
    work: EvidenceWork<'_>,
    proof: ResumeProof,
) -> Result<VerifiedResume, SolveRefusal> {
    let mut attestor = ThermalResumeAttestor {
        import_cache: None,
        proof,
    };
    let best = discover_and_attest_resume(ledger, run, work, &mut attestor)?;
    drop(attestor.import_cache);
    Ok(best)
}

#[allow(clippy::too_many_lines)]
/// How a retained run is proven before a verb consumes it.
///
/// Both modes verify the same ledger evidence: driver-state shape, per-stage
/// row identity (run, project hash, driver version, explicits), artifact-edge
/// seals, exact lineage edges, and recovered card packs reproducing the run
/// identity. They differ in what proves a retained *receipt*.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResumeProof {
    /// Re-execute every retained stage and require the rebuilt receipt to be
    /// bitwise the retained one. `solve --resume` continues computing from
    /// the verified state, so it must know this binary reproduces it. Costs
    /// a full solve.
    Replay,
    /// Re-hash every retained receipt against the hash the sealed driver
    /// state recorded, and take stage outputs from the sealed operation
    /// itself (kinds checked, exactly one solution artifact). Proves the run
    /// is the recorded, sealed history under this driver version; does not
    /// prove this binary would compute it again. Exports only re-emit what
    /// was recorded, so this is their proof, and they disclose it. MEASURED
    /// 2026-09-02 (bridge plan B8a): the replay made `report`/`package` cost
    /// twice the solve (3.4 s of a 4.2 s validation on the heatsink example).
    SealedEvidence,
}

impl ResumeProof {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Replay => "replayed-stages",
            Self::SealedEvidence => "sealed-evidence",
        }
    }
}

/// Sealed-evidence proof of one retained receipt: its retained bytes re-hash
/// to the receipt hash the sealed driver state recorded for that stage.
fn require_sealed_receipt(
    run: SolveRunId,
    stage: SolveStage,
    recorded: ContentHash,
    receipt_text: &str,
    work: EvidenceWork<'_>,
    index: usize,
) -> Result<(), SolveRefusal> {
    work.checkpoint(
        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
        Some(index),
        0,
    )
    .map_err(|_| cancelled_resume_refusal(run))?;
    let actual = hash_bytes(receipt_text.as_bytes());
    if actual != recorded {
        return Err(resume_identity(format!(
            "the retained {} receipt re-hashes to {}, not the sealed driver state's {}",
            stage.name(),
            actual.to_hex(),
            recorded.to_hex()
        )));
    }
    Ok(())
}

/// Sealed conduction outputs: every `Out` edge of the sealed conduction
/// operation other than its receipt and checkpoint, each retained with a
/// conduction output kind, exactly one of them the solution the QoI stage
/// consumed.
struct SealedConductionOutputs {
    out_edges: Vec<(EdgeRole, ContentHash)>,
    solution: ContentHash,
}

fn sealed_conduction_outputs(
    ledger: &Ledger,
    run: SolveRunId,
    stage: SolveStage,
    edges: &[OpArtifactEdge],
    receipt: ContentHash,
    checkpoint: ContentHash,
    work: EvidenceWork<'_>,
    index: usize,
) -> Result<SealedConductionOutputs, SolveRefusal> {
    let mut out_edges = Vec::new();
    let mut solution = None;
    for edge in edges {
        if edge.role != EdgeRole::Out || edge.artifact == receipt || edge.artifact == checkpoint {
            continue;
        }
        let info = read_artifact_info_controlled(ledger, &edge.artifact, work, index)
            .map_err(|error| match error {
                EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
                EvidenceReadError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(stage), error)
                }
                EvidenceReadError::Ledger(error) => {
                    resume_ledger("reading a conduction output descriptor failed", error)
                }
            })?
            .ok_or_else(|| {
                resume_identity(format!(
                    "the sealed conduction output {} is not retained",
                    edge.artifact.to_hex()
                ))
            })?;
        match info.kind.as_str() {
            CONDUCTION_SOLUTION_KIND => {
                if solution.replace(edge.artifact).is_some() {
                    return Err(resume_identity(
                        "the sealed conduction operation retains more than one solution artifact",
                    ));
                }
            }
            CONDUCTION_INTERFACE_EVIDENCE_KIND | CONDUCTION_FIELD_VTU_KIND => {}
            other => {
                return Err(resume_identity(format!(
                    "the sealed conduction output {} has kind `{other}`, not a conduction output kind",
                    edge.artifact.to_hex()
                )));
            }
        }
        out_edges.push((EdgeRole::Out, edge.artifact));
    }
    let solution = solution.ok_or_else(|| {
        resume_identity("the sealed conduction operation retains no solution artifact")
    })?;
    Ok(SealedConductionOutputs {
        out_edges,
        solution,
    })
}

fn validate_resume_candidate(
    ledger: &Ledger,
    run: SolveRunId,
    mut state: SolveDriverState,
    state_artifact: ContentHash,
    discovery_op: i64,
    work: EvidenceWork<'_>,
    import_cache: &mut Option<Rc<ResumeImportCache>>,
    proof: ResumeProof,
) -> Result<VerifiedResume, SolveRefusal> {
    let _span = TraceSpan::new("validate_resume_candidate");
    validate_state_shape(&state, run)?;
    let first = state
        .completed
        .first()
        .expect("state shape requires a completed prefix");
    let first_edges = resume_edges(ledger, run, SolveStage::ImportVerify, first.op_id, work, 0)?;
    require_stage_edge_seal(
        ledger,
        run,
        SolveStage::ImportVerify,
        first.op_id,
        first_edges.len(),
        work,
        0,
    )?;
    let (project_source, retained_source) =
        read_retained_project_source(ledger, run, &first_edges, work)?;
    let attestation = if let Some(cached) = import_cache
        .as_ref()
        .filter(|cached| cached.source_hash == project_source)
    {
        let canonical_matches = evidence_bytes_equal(
            cached.project.canonical.as_bytes(),
            retained_source.as_bytes(),
            work,
            SolveEvidencePhase::ResumeProjectCanonicalCompare,
            None,
        )
        .map_err(|error| match error {
            EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
            EvidenceCompareError::WorkEnvelope(error) => {
                invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
            }
        })?;
        if !canonical_matches {
            return Err(resume_identity(
                "the retained project source is not the cached canonical project",
            ));
        }
        Rc::clone(cached)
    } else {
        let attested = Rc::new(attest_retained_project(
            run,
            project_source,
            &retained_source,
            work,
        )?);
        if import_cache.is_none() {
            *import_cache = Some(Rc::clone(&attested));
        }
        attested
    };
    let project = &attestation.project;
    let project_hash = attestation.project_hash;
    let expectations = attestation.expectations();
    if state.project != *project_hash.as_bytes() {
        return Err(resume_identity(
            "the retained driver state carries a different project identity",
        ));
    }

    let mut context = StageContext::default();
    let mut recovered_cards: Option<CardPackSet> = None;
    let mut predecessor_state = None;
    let mut predecessor_checkpoint: Option<SolveDriverState> = None;
    let mut resolved_consumption: Option<(f64, f64)> = None;
    let mut last_expected_edges = Vec::new();
    let mut sealed_solution: Option<ContentHash> = None;
    for (index, completed) in state.completed.iter().enumerate() {
        let stage = SolveStage::ALL[index];
        if stage.gap_dependency().is_some() || declaration_gap(stage, &project.spec).is_some() {
            return Err(resume_identity(format!(
                "driver version {SOLVE_DRIVER_VERSION} cannot have completed stage `{}`: the \
                 project does not declare its producer inputs",
                stage.name()
            )));
        }
        let candidate = read_candidate_op(ledger, completed.op_id, work, index)
            .map_err(|error| match error {
                CandidateOpReadError::Cancelled => cancelled_resume_refusal(run),
                CandidateOpReadError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(stage), error)
                }
                CandidateOpReadError::Ledger(error) => {
                    resume_ledger("reading a completed solve operation failed", error)
                }
            })?
            .ok_or_else(|| {
                resume_identity(format!(
                    "completed stage {index} names missing operation {}",
                    completed.op_id
                ))
            })?;
        validate_stage_row(
            ledger,
            &candidate,
            StageRowExpectation {
                stage,
                run,
                project_hash,
                explicits: expectations,
            },
            work,
            index,
        )?;
        let edges = if index == 0 {
            first_edges.clone()
        } else {
            resume_edges(ledger, run, stage, completed.op_id, work, index)?
        };
        if index > 0 {
            require_stage_edge_seal(
                ledger,
                run,
                stage,
                completed.op_id,
                edges.len(),
                work,
                index,
            )?;
        }
        require_artifact_kind_resume(
            ledger,
            run,
            stage,
            completed.receipt,
            STAGE_RECEIPT_KIND,
            "stage receipt",
            work,
            index,
        )?;
        let has_receipt =
            has_edge_controlled(&edges, EdgeRole::Out, completed.receipt, work, index).map_err(
                |error| match error {
                    EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                    EvidenceCompareError::WorkEnvelope(error) => {
                        invocation_work_refusal(Some(run), Some(stage), error)
                    }
                },
            )?;
        if !has_receipt {
            return Err(resume_identity(format!(
                "stage `{}` receipt {} is not an Out edge of operation {}",
                stage.name(),
                completed.receipt.to_hex(),
                completed.op_id
            )));
        }

        let checkpoint_outputs =
            artifacts_with_kind_resume(ledger, run, &edges, EdgeRole::Out, STAGE_STATE_KIND, work)?;
        if checkpoint_outputs.len() != 1 {
            return Err(resume_identity(format!(
                "stage `{}` operation {} has {} checkpoint outputs; exactly one is required",
                stage.name(),
                completed.op_id,
                checkpoint_outputs.len()
            )));
        }
        let checkpoint_hash = checkpoint_outputs[0];
        let checkpoint = decode_driver_state(ledger, run, checkpoint_hash, work)?;
        validate_checkpoint_prefix(&checkpoint, &state, index, predecessor_checkpoint.as_ref())?;
        let stage_consumption = resolve_stage_consumption(
            ledger,
            completed.op_id,
            completed.ordinal,
            &checkpoint,
            resolved_consumption,
            SOLVE_CORES,
        )?;

        if let Some(predecessor) = predecessor_state {
            let has_predecessor =
                has_edge_controlled(&edges, EdgeRole::In, predecessor, work, index).map_err(
                    |error| match error {
                        EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                        EvidenceCompareError::WorkEnvelope(error) => {
                            invocation_work_refusal(Some(run), Some(stage), error)
                        }
                    },
                )?;
            if !has_predecessor {
                return Err(resume_identity(format!(
                    "stage `{}` operation {} does not consume predecessor checkpoint {}",
                    stage.name(),
                    completed.op_id,
                    predecessor.to_hex()
                )));
            }
        }

        let receipt_text = read_text_resume(
            ledger,
            run,
            completed.receipt,
            MAX_RECEIPT_READ_BYTES,
            "stage receipt",
            work,
            SolveEvidencePhase::ResumeStageReceiptRead,
            SolveEvidencePhase::ResumeStageReceiptUtf8,
        )?;
        let mut expected_edges = vec![
            (EdgeRole::Out, completed.receipt),
            (EdgeRole::Out, checkpoint_hash),
        ];
        let mut validated_qoi_inputs = None;
        match stage {
            SolveStage::ImportVerify => {
                expected_edges.push((EdgeRole::In, project_source));
                // Card packs are retained against this first operation, so
                // recovery happens here regardless of which later stage was
                // interrupted.
                let (packs, pack_artifacts) = recover_card_packs_resume(ledger, run, &edges, work)?;
                // The complete run preimage is only available now. Deriving
                // it here is what turns pack recovery into an attestation:
                // any added, dropped, or substituted pack moves the identity
                // and cannot present itself as this run.
                let rederived =
                    SolveRunId::derive_with_project_hash(project, project_hash, packs.root());
                if rederived != run {
                    return Err(resume_identity(format!(
                        "the retained project and card packs re-derive run `{}` but resume \
                         requested `{}`",
                        rederived.to_hex(),
                        run.to_hex()
                    )));
                }
                for artifact in pack_artifacts {
                    expected_edges.push((EdgeRole::In, artifact));
                }
                recovered_cards = Some(packs);
                let summary_inputs = artifacts_with_kind_resume(
                    ledger,
                    run,
                    &edges,
                    EdgeRole::In,
                    IMPORT_SUMMARY_KIND,
                    work,
                )?;
                if summary_inputs.len() != 1 {
                    return Err(resume_identity(format!(
                        "import-verify operation {} has {} geometry-import summary inputs; exactly one is required",
                        completed.op_id,
                        summary_inputs.len()
                    )));
                }
                let summary_hash = summary_inputs[0];
                let (import_op, _receipt_entries) = parse_import_verify_receipt(
                    &receipt_text,
                    run,
                    project_hash,
                    work,
                )
                .map_err(|error| match error {
                    ImportSummaryError::Cancelled => cancelled_resume_refusal(run),
                    ImportSummaryError::WorkEnvelope(error) => {
                        invocation_work_refusal(Some(run), Some(stage), error)
                    }
                    ImportSummaryError::Invalid(what) => {
                        resume_identity(format!("invalid import-verify receipt: {what}"))
                    }
                    ImportSummaryError::Ledger(error) => {
                        resume_ledger("parsing retained import-verify receipt failed", error)
                    }
                    ImportSummaryError::Unsupported(what) => resume_import_envelope(run, what),
                })?;
                let summary = validate_import_candidate(
                    ledger,
                    &project.spec,
                    project_hash,
                    ImportCandidateLocator {
                        op: import_op,
                        summary_artifact: summary_hash,
                    },
                    work,
                    index,
                    expectations,
                )
                .map_err(|error| match error {
                    ImportSummaryError::Cancelled => cancelled_resume_refusal(run),
                    ImportSummaryError::WorkEnvelope(error) => {
                        invocation_work_refusal(Some(run), Some(stage), error)
                    }
                    ImportSummaryError::Ledger(error) => {
                        resume_ledger("re-attesting retained import evidence failed", error)
                    }
                    ImportSummaryError::Invalid(what) => resume_identity(format!(
                        "the retained import lineage is not canonical: {what}"
                    )),
                    ImportSummaryError::Unsupported(what) => resume_import_envelope(
                        run,
                        format!(
                            "the retained import lineage exceeds the solve evidence envelope: {what}"
                        ),
                    ),
                })?;
                let receipt_stage_index = Some(index);
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    0,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let expected_receipt =
                    import_verify_receipt(run, project_hash, summary.op_id, &summary.entries, work)
                        .map_err(|error| match error {
                            EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                            EvidenceCompareError::WorkEnvelope(error) => {
                                invocation_work_refusal(Some(run), Some(stage), error)
                            }
                        })?;
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    1,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let receipt_matches = evidence_bytes_equal(
                    receipt_text.as_bytes(),
                    expected_receipt.as_bytes(),
                    work,
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                )
                .map_err(|error| match error {
                    EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                    EvidenceCompareError::WorkEnvelope(error) => {
                        invocation_work_refusal(Some(run), Some(stage), error)
                    }
                })?;
                if !receipt_matches {
                    return Err(resume_identity(
                        "the retained import-verify receipt is not the canonical driver receipt",
                    ));
                }
                for entry in &summary.entries {
                    expected_edges.push((EdgeRole::In, entry.promoted_mesh));
                    expected_edges.push((EdgeRole::In, entry.assignment_report));
                }
                expected_edges.push((EdgeRole::In, summary_hash));
                context.import_op = Some(summary.op_id);
                context.import_summary = Some(summary.artifact);
                context.import_sources = summary.sources;
                context.import_limits = Some(summary.limits);
                context.verified_imports = summary.entries;
            }
            SolveStage::Assign => {
                let receipt_stage_index = Some(index);
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    0,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let expected_receipt = assignment_receipt(&project.spec, &context, run, work, true);
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    1,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let expected_receipt = match expected_receipt {
                    Ok(receipt) => receipt,
                    Err(error)
                        if matches!(
                            error.code,
                            "cli-solve-cancelled" | "cli-solve-work-envelope"
                        ) =>
                    {
                        return Err(error);
                    }
                    Err(error) => {
                        return Err(resume_identity(format!(
                            "the retained assignment context cannot be reconstructed: {}",
                            error.what
                        )));
                    }
                };
                let receipt_matches = evidence_bytes_equal(
                    receipt_text.as_bytes(),
                    expected_receipt.as_bytes(),
                    work,
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                )
                .map_err(|error| match error {
                    EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                    EvidenceCompareError::WorkEnvelope(error) => {
                        invocation_work_refusal(Some(run), Some(stage), error)
                    }
                })?;
                if !receipt_matches {
                    return Err(resume_identity(
                        "the retained assignment receipt is not the canonical driver receipt",
                    ));
                }
                let predecessor = predecessor_state.ok_or_else(|| {
                    resume_identity(
                        "the retained assign stage has no verified import-stage predecessor",
                    )
                })?;
                expected_edges.push((EdgeRole::In, predecessor));
            }
            SolveStage::MaterialResolve => {
                let cards = recovered_cards.as_ref().ok_or_else(|| {
                    resume_identity(
                        "the retained material-resolve stage has no recovered card-pack set",
                    )
                })?;
                let receipt_stage_index = Some(index);
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    0,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let rebuilt = material_resolve_receipt(&project.spec, cards, run, work, true);
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    1,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let (expected_receipt, usages) = match rebuilt {
                    Ok(rebuilt) => rebuilt,
                    Err(error)
                        if matches!(
                            error.code,
                            "cli-solve-cancelled" | "cli-solve-work-envelope"
                        ) =>
                    {
                        return Err(error);
                    }
                    Err(error) => {
                        return Err(resume_identity(format!(
                            "the retained material bindings no longer resolve against the \
                             recovered card packs: {}",
                            error.what
                        )));
                    }
                };
                let receipt_matches = evidence_bytes_equal(
                    receipt_text.as_bytes(),
                    expected_receipt.as_bytes(),
                    work,
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                )
                .map_err(|error| match error {
                    EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                    EvidenceCompareError::WorkEnvelope(error) => {
                        invocation_work_refusal(Some(run), Some(stage), error)
                    }
                })?;
                if !receipt_matches {
                    return Err(resume_identity(
                        "the retained material-resolve receipt is not the canonical driver receipt",
                    ));
                }
                for pack in cards.iter() {
                    expected_edges.push((EdgeRole::In, pack.artifact()));
                }
                for usage in &usages {
                    expected_edges.push((EdgeRole::Out, usage.artifact));
                }
                let predecessor = predecessor_state.ok_or_else(|| {
                    resume_identity(
                        "the retained material-resolve stage has no verified assign-stage \
                         predecessor",
                    )
                })?;
                expected_edges.push((EdgeRole::In, predecessor));
            }
            SolveStage::FlowNetwork => {
                let receipt_stage_index = Some(index);
                if proof == ResumeProof::Replay {
                    work.checkpoint(
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                        0,
                    )
                    .map_err(|_| cancelled_resume_refusal(run))?;
                    let rebuilt = flow_network_receipt(&project.spec, run, work, true).map(
                        |(receipt, handoff)| {
                            context.flow_network = handoff;
                            receipt
                        },
                    );
                    work.checkpoint(
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                        1,
                    )
                    .map_err(|_| cancelled_resume_refusal(run))?;
                    let expected_receipt = match rebuilt {
                        Ok(rebuilt) => rebuilt,
                        Err(error)
                            if matches!(
                                error.code,
                                "cli-solve-cancelled" | "cli-solve-work-envelope"
                            ) =>
                        {
                            return Err(error);
                        }
                        Err(error) => {
                            return Err(resume_identity(format!(
                                "the retained cooling declaration no longer lowers or solves: {}",
                                error.what
                            )));
                        }
                    };
                    let receipt_matches = evidence_bytes_equal(
                        receipt_text.as_bytes(),
                        expected_receipt.as_bytes(),
                        work,
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                    )
                    .map_err(|error| match error {
                        EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                        EvidenceCompareError::WorkEnvelope(error) => {
                            invocation_work_refusal(Some(run), Some(stage), error)
                        }
                    })?;
                    if !receipt_matches {
                        return Err(resume_identity(
                            "the retained flow-network receipt is not the canonical driver receipt",
                        ));
                    }
                } else {
                    require_sealed_receipt(
                        run,
                        stage,
                        completed.receipt,
                        &receipt_text,
                        work,
                        index,
                    )?;
                }
                let predecessor = predecessor_state.ok_or_else(|| {
                    resume_identity(
                        "the retained flow-network stage has no verified material-resolve-stage \
                         predecessor",
                    )
                })?;
                expected_edges.push((EdgeRole::In, predecessor));
            }
            SolveStage::Conduction => {
                let cards = recovered_cards.as_ref().ok_or_else(|| {
                    resume_identity("the retained conduction stage has no recovered card-pack set")
                })?;
                let receipt_stage_index = Some(index);
                if proof == ResumeProof::Replay {
                    work.checkpoint(
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                        0,
                    )
                    .map_err(|_| cancelled_resume_refusal(run))?;
                    let rebuilt = conduction_receipt(
                        ledger,
                        &project.spec,
                        cards,
                        &context,
                        run,
                        work,
                        true,
                        0.0,
                    );
                    work.checkpoint(
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                        1,
                    )
                    .map_err(|_| cancelled_resume_refusal(run))?;
                    let ConductionStageProduct {
                        receipt: expected_receipt,
                        artifacts: outputs,
                        qoi_inputs,
                    } = match rebuilt {
                        Ok(rebuilt) => rebuilt,
                        Err(error)
                            if matches!(
                                error.code,
                                "cli-solve-cancelled" | "cli-solve-work-envelope"
                            ) =>
                        {
                            return Err(error);
                        }
                        Err(error) => {
                            return Err(resume_identity(format!(
                                "the retained conduction problem no longer reproduces: {}",
                                error.what
                            )));
                        }
                    };
                    let receipt_matches = evidence_bytes_equal(
                        receipt_text.as_bytes(),
                        expected_receipt.as_bytes(),
                        work,
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                    )
                    .map_err(|error| match error {
                        EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                        EvidenceCompareError::WorkEnvelope(error) => {
                            invocation_work_refusal(Some(run), Some(stage), error)
                        }
                    })?;
                    if !receipt_matches {
                        return Err(resume_identity(
                            "the retained conduction receipt is not the canonical driver receipt",
                        ));
                    }
                    for output in &outputs {
                        require_artifact_kind_resume(
                            ledger,
                            run,
                            stage,
                            output.artifact,
                            output.kind,
                            "conduction side artifact",
                            work,
                            index,
                        )?;
                        expected_edges.push((EdgeRole::Out, output.artifact));
                    }
                    validated_qoi_inputs = Some(qoi_inputs);
                } else {
                    require_sealed_receipt(
                        run,
                        stage,
                        completed.receipt,
                        &receipt_text,
                        work,
                        index,
                    )?;
                    let sealed = sealed_conduction_outputs(
                        ledger,
                        run,
                        stage,
                        &edges,
                        completed.receipt,
                        checkpoint_hash,
                        work,
                        index,
                    )?;
                    expected_edges.extend(sealed.out_edges);
                    sealed_solution = Some(sealed.solution);
                }
                let predecessor = predecessor_state.ok_or_else(|| {
                    resume_identity(
                        "the retained conduction stage has no verified flow-network predecessor",
                    )
                })?;
                expected_edges.push((EdgeRole::In, predecessor));
            }
            SolveStage::Qoi => {
                let receipt_stage_index = Some(index);
                if proof == ResumeProof::Replay {
                    work.checkpoint(
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                        0,
                    )
                    .map_err(|_| cancelled_resume_refusal(run))?;
                    let rebuilt = qoi_receipt(
                        &project.spec,
                        &context,
                        &state,
                        run,
                        project_hash,
                        work,
                        true,
                    );
                    work.checkpoint(
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                        1,
                    )
                    .map_err(|_| cancelled_resume_refusal(run))?;
                    let expected_receipt = match rebuilt {
                        Ok(product) => product.receipt,
                        Err(error)
                            if matches!(
                                error.code,
                                "cli-solve-cancelled" | "cli-solve-work-envelope"
                            ) =>
                        {
                            return Err(error);
                        }
                        Err(error) => {
                            return Err(resume_identity(format!(
                                "the retained QoI no longer reproduces: {}",
                                error.what
                            )));
                        }
                    };
                    let receipt_matches = evidence_bytes_equal(
                        receipt_text.as_bytes(),
                        expected_receipt.as_bytes(),
                        work,
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        receipt_stage_index,
                    )
                    .map_err(|error| match error {
                        EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                        EvidenceCompareError::WorkEnvelope(error) => {
                            invocation_work_refusal(Some(run), Some(stage), error)
                        }
                    })?;
                    if !receipt_matches {
                        return Err(resume_identity(
                            "the retained QoI receipt is not the canonical driver receipt",
                        ));
                    }
                } else {
                    require_sealed_receipt(
                        run,
                        stage,
                        completed.receipt,
                        &receipt_text,
                        work,
                        index,
                    )?;
                }
                let predecessor = predecessor_state.ok_or_else(|| {
                    resume_identity(
                        "the retained QoI stage has no verified conduction-stage predecessor",
                    )
                })?;
                expected_edges.push((EdgeRole::In, predecessor));
                for required in [SolveStage::Conduction] {
                    let completed = state
                        .completed
                        .get(required.ordinal() as usize)
                        .filter(|completed| completed.ordinal == required.ordinal())
                        .ok_or_else(|| {
                            resume_identity(format!(
                                "the retained QoI stage has no verified {} receipt",
                                required.name()
                            ))
                        })?;
                    expected_edges.push((EdgeRole::In, completed.receipt));
                }
                let solution_artifact = match proof {
                    ResumeProof::Replay => context
                        .qoi_inputs
                        .as_ref()
                        .map(|inputs| inputs.solution_artifact)
                        .ok_or_else(|| {
                            resume_identity(
                                "the retained QoI stage has no rebuilt conduction inputs",
                            )
                        })?,
                    ResumeProof::SealedEvidence => sealed_solution.ok_or_else(|| {
                        resume_identity(
                            "the retained QoI stage has no sealed conduction solution artifact",
                        )
                    })?,
                };
                expected_edges.push((EdgeRole::In, solution_artifact));
            }
            SolveStage::Report => {
                let receipt_stage_index = Some(index);
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    0,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let rebuilt = report_receipt(
                    ledger,
                    &project.spec,
                    &project.defaults,
                    &state,
                    run,
                    project_hash,
                    work,
                );
                work.checkpoint(
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                    1,
                )
                .map_err(|_| cancelled_resume_refusal(run))?;
                let ReportStageProduct {
                    receipt: expected_receipt,
                    artifacts: outputs,
                } = match rebuilt {
                    Ok(rebuilt) => rebuilt,
                    Err(error)
                        if matches!(
                            error.code,
                            "cli-solve-cancelled" | "cli-solve-work-envelope"
                        ) =>
                    {
                        return Err(error);
                    }
                    Err(error) => {
                        return Err(resume_identity(format!(
                            "the retained report no longer reproduces: {}",
                            error.what
                        )));
                    }
                };
                let receipt_matches = evidence_bytes_equal(
                    receipt_text.as_bytes(),
                    expected_receipt.as_bytes(),
                    work,
                    SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                    receipt_stage_index,
                )
                .map_err(|error| match error {
                    EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                    EvidenceCompareError::WorkEnvelope(error) => {
                        invocation_work_refusal(Some(run), Some(stage), error)
                    }
                })?;
                if !receipt_matches {
                    return Err(resume_identity(
                        "the retained report receipt is not the canonical driver receipt",
                    ));
                }
                for output in &outputs {
                    require_artifact_kind_resume(
                        ledger,
                        run,
                        stage,
                        output.artifact,
                        output.kind,
                        "report side artifact",
                        work,
                        index,
                    )?;
                    let expected_len = u64::try_from(output.bytes.len()).map_err(|_| {
                        resume_identity(
                            "the regenerated report artifact length is outside the ledger byte range",
                        )
                    })?;
                    let retained_len = verify_evidence_artifact(
                        ledger,
                        work,
                        output.artifact,
                        expected_len,
                        SolveEvidencePhase::ResumeStageReceiptCanonicalCompare,
                        Some(index),
                    )
                    .map_err(|error| match error {
                        EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
                        EvidenceReadError::WorkEnvelope(error) => {
                            invocation_work_refusal(Some(run), Some(stage), error)
                        }
                        EvidenceReadError::Ledger(error) => {
                            resume_ledger("verifying a retained report artifact failed", error)
                        }
                    })?
                    .ok_or_else(|| {
                        resume_identity(format!(
                            "the retained report side artifact {} is missing",
                            output.artifact.to_hex()
                        ))
                    })?;
                    if retained_len != expected_len {
                        return Err(resume_identity(format!(
                            "the retained report side artifact {} has length {retained_len}, not the regenerated length {expected_len}",
                            output.artifact.to_hex()
                        )));
                    }
                    expected_edges.push((EdgeRole::Out, output.artifact));
                }
                let predecessor = predecessor_state.ok_or_else(|| {
                    resume_identity(
                        "the retained report stage has no verified QoI-stage predecessor",
                    )
                })?;
                expected_edges.push((EdgeRole::In, predecessor));
                for required in SolveStage::ALL
                    .into_iter()
                    .filter(|candidate| *candidate != SolveStage::Report)
                {
                    let completed = state
                        .completed
                        .get(required.ordinal() as usize)
                        .filter(|completed| completed.ordinal == required.ordinal())
                        .ok_or_else(|| {
                            resume_identity(format!(
                                "the retained report stage has no verified {} receipt",
                                required.name()
                            ))
                        })?;
                    expected_edges.push((EdgeRole::In, completed.receipt));
                }
            }
        }
        require_exact_edges(
            run,
            stage,
            completed.op_id,
            &edges,
            &expected_edges,
            work,
            index,
        )?;
        if index + 1 == state.completed.len() {
            last_expected_edges = expected_edges.clone();
        }
        if let Some(inputs) = validated_qoi_inputs {
            context.qoi_inputs = Some(inputs);
        }

        if index + 1 == state.completed.len() {
            if discovery_op != completed.op_id {
                return Err(resume_identity(format!(
                    "candidate checkpoint was discovered on operation {discovery_op}, not its last completed operation {}",
                    completed.op_id
                )));
            }
            if checkpoint_hash != state_artifact {
                return Err(resume_identity(format!(
                    "saved checkpoint {} is not the checkpoint Out edge of the last completed operation {}",
                    state_artifact.to_hex(),
                    completed.op_id
                )));
            }
            if checkpoint != state {
                return Err(resume_identity(
                    "the last completed operation's checkpoint does not equal the candidate state",
                ));
            }
        }
        predecessor_state = Some(checkpoint_hash);
        predecessor_checkpoint = Some(checkpoint);
        resolved_consumption = Some(stage_consumption);
    }
    if let Some((consumed_core_s, consumed_wall_s)) = resolved_consumption {
        state.consumed_core_s = consumed_core_s;
        state.consumed_wall_s = consumed_wall_s;
    }

    let cards = recovered_cards.ok_or_else(|| {
        resume_identity(
            "the candidate has no re-attested card-pack set; every run retains its inputs against \
             its first operation",
        )
    })?;
    Ok(VerifiedResume {
        state,
        state_artifact,
        last_expected_edges,
        attestation,
        context,
        cards,
    })
}

fn validate_state_shape(state: &SolveDriverState, run: SolveRunId) -> Result<(), SolveRefusal> {
    let _span = TraceSpan::new("validate_state_shape");
    validate_state_shape_for::<SolveStage>(state, run, SOLVE_CORES)
}

fn validate_stage_row(
    ledger: &Ledger,
    candidate: &ControlledCandidateOp,
    expected: StageRowExpectation<'_>,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<(), SolveRefusal> {
    let _span = TraceSpan::new("validate_stage_row");
    let StageRowExpectation {
        stage,
        run,
        project_hash,
        explicits,
    } = expected;
    let row = &candidate.row;
    let ordinal = stage.ordinal();
    if row.id <= 0
        || row.session.as_deref() != Some(run.as_bytes().as_slice())
        || row.outcome.as_deref() != Some("ok")
        || row.diag.is_some()
        || row.t_start != i64::from(ordinal) * 2
        || row.t_end != Some(i64::from(ordinal) * 2 + 1)
        || row.ir != solve_stage_ir(stage, run, project_hash)
    {
        return Err(resume_identity(format!(
            "operation {} does not match canonical stage `{}` semantics",
            row.id,
            stage.name()
        )));
    }
    let explicits_match = five_explicits_match(row, explicits, work, candidate_index).map_err(
        |error| match error {
            EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
            EvidenceCompareError::WorkEnvelope(error) => {
                invocation_work_refusal(Some(run), Some(stage), error)
            }
        },
    )?;
    if !explicits_match {
        return Err(resume_identity(format!(
            "operation {} does not match canonical stage `{}` Five Explicits",
            row.id,
            stage.name()
        )));
    }
    if candidate.branch != MAIN_BRANCH || candidate.exec_mode != ExecMode::Deterministic {
        return Err(resume_identity(format!(
            "operation {} is not a deterministic main-branch stage operation",
            row.id
        )));
    }
    verify_candidate_op_identity(ledger, candidate, work, candidate_index).map_err(|error| {
        match error {
            CandidateOpReadError::Cancelled => cancelled_resume_refusal(run),
            CandidateOpReadError::WorkEnvelope(error) => {
                invocation_work_refusal(Some(run), Some(stage), error)
            }
            CandidateOpReadError::Ledger(error) => {
                resume_ledger("validating solve operation content identity failed", error)
            }
        }
    })?;
    Ok(())
}

fn validate_checkpoint_prefix(
    checkpoint: &SolveDriverState,
    final_state: &SolveDriverState,
    index: usize,
    predecessor: Option<&SolveDriverState>,
) -> Result<(), SolveRefusal> {
    let _span = TraceSpan::new("validate_checkpoint_prefix");
    validate_checkpoint_prefix_for(checkpoint, final_state, index, predecessor, SOLVE_CORES)
}

fn resume_edges(
    ledger: &Ledger,
    run: SolveRunId,
    stage: SolveStage,
    op: i64,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<Vec<OpArtifactEdge>, SolveRefusal> {
    let _span = TraceSpan::new("resume_edges");
    let edges =
        read_op_edges_controlled(ledger, op, work, candidate_index).map_err(
            |error| match error {
                EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
                EvidenceReadError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(stage), error)
                }
                EvidenceReadError::Ledger(error) => {
                    resume_ledger("reading solve operation edges failed", error)
                }
            },
        )?;
    if edges.truncated {
        return Err(resume_identity(format!(
            "operation {op} exceeds the complete {EDGE_SCAN_CAP}-edge resume scan"
        )));
    }
    Ok(edges.edges)
}

fn require_stage_edge_seal(
    ledger: &Ledger,
    run: SolveRunId,
    stage: SolveStage,
    op: i64,
    edge_count: usize,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<(), SolveRefusal> {
    let _span = TraceSpan::new("require_stage_edge_seal");
    let phase = SolveEvidencePhase::EdgeSealRead;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let seal = ledger.op_artifact_edge_seal(op);
    work.checkpoint(phase, plan_index, 1)
        .map_err(|_| cancelled_resume_refusal(run))?;
    work.charge(DERIVATION_ITEM_WORK_BYTES)
        .map_err(|error| invocation_work_refusal(Some(run), Some(stage), error))?;
    let seal =
        seal.map_err(|error| resume_ledger("validating solve operation edge seal failed", error))?;
    if seal != Some(edge_count) {
        return Err(resume_identity(format!(
            "operation {op} lacks the driver's exact {edge_count}-edge lineage seal"
        )));
    }
    Ok(())
}

fn read_retained_project_source(
    ledger: &Ledger,
    run: SolveRunId,
    edges: &[OpArtifactEdge],
    work: EvidenceWork<'_>,
) -> Result<(ContentHash, String), SolveRefusal> {
    let _span = TraceSpan::new("read_retained_project_source");
    let mut sources = Vec::new();
    for (descriptor_index, edge) in edges.iter().enumerate() {
        if edge.role != EdgeRole::In {
            continue;
        }
        let info = read_artifact_info_controlled(ledger, &edge.artifact, work, descriptor_index)
            .map_err(|error| match error {
                EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
                EvidenceReadError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
                }
                EvidenceReadError::Ledger(error) => {
                    resume_ledger("reading the retained project failed", error)
                }
            })?
            .ok_or_else(|| {
                resume_identity(format!(
                    "the first stage links missing artifact {}",
                    edge.artifact.to_hex()
                ))
            })?;
        if info.kind == PROJECT_SOURCE_KIND {
            sources.push(edge.artifact);
        }
    }
    if sources.len() != 1 {
        return Err(resume_identity(format!(
            "the first stage operation has {} retained project inputs; exactly one is required",
            sources.len()
        )));
    }
    let source_hash = sources[0];
    let bytes = materialize_evidence_artifact(
        ledger,
        work,
        source_hash,
        crate::MAX_PROJECT_BYTES,
        SolveEvidencePhase::ResumeProjectRead,
        None,
    )
    .map_err(|error| match error {
        EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
        EvidenceReadError::WorkEnvelope(error) => {
            invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
        }
        EvidenceReadError::Ledger(error) => {
            resume_ledger("reading the retained project failed", error)
        }
    })?
    .ok_or_else(|| resume_identity("the retained project source is missing"))?;
    let source = evidence_utf8_string(
        &bytes,
        work,
        SolveEvidencePhase::ResumeProjectUtf8,
        None,
        "retained project source",
    )
    .map_err(|error| match error {
        EvidenceUtf8Error::Cancelled => cancelled_resume_refusal(run),
        EvidenceUtf8Error::WorkEnvelope(error) => {
            invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
        }
        EvidenceUtf8Error::Invalid(problem) => resume_identity(problem),
    })?;
    Ok((source_hash, source))
}

fn attest_retained_project(
    run: SolveRunId,
    source_hash: ContentHash,
    source: &str,
    work: EvidenceWork<'_>,
) -> Result<ResumeImportCache, SolveRefusal> {
    let _span = TraceSpan::new("attest_retained_project");
    work.checkpoint(SolveEvidencePhase::ResumeProjectParse, None, 0)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let project = fs_project::parse_sexpr_migrating(source).map(|migrated| migrated.decoded);
    work.checkpoint(SolveEvidencePhase::ResumeProjectParse, None, 1)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let project = project.map_err(|error| {
        resume_identity(format!(
            "the retained project source no longer parses strictly: {} ({})",
            error.code, error.detail
        ))
    })?;
    work.checkpoint(SolveEvidencePhase::ProjectValidation, None, 0)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let findings = project.findings();
    work.checkpoint(SolveEvidencePhase::ProjectValidation, None, 1)
        .map_err(|_| cancelled_resume_refusal(run))?;
    work.charge(u64::try_from(project.canonical.len()).map_err(|_| {
        invocation_work_refusal(
            Some(run),
            Some(SolveStage::ImportVerify),
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?)
    .map_err(|error| invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error))?;
    if !findings.is_empty() {
        return Err(resume_identity(
            "the retained project source has validation findings",
        ));
    }
    let canonical_matches = evidence_bytes_equal(
        project.canonical.as_bytes(),
        source.as_bytes(),
        work,
        SolveEvidencePhase::ResumeProjectCanonicalCompare,
        None,
    )
    .map_err(|error| match error {
        EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
        EvidenceCompareError::WorkEnvelope(error) => {
            invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
        }
    })?;
    if !canonical_matches {
        return Err(resume_identity(
            "the retained project source is not the exact canonical project",
        ));
    }
    work.checkpoint(SolveEvidencePhase::ProjectIdentityDerive, None, 0)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let project_hash = project.hash();
    work.checkpoint(SolveEvidencePhase::ProjectIdentityDerive, None, 1)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let identity_bytes = u64::try_from(project.canonical.len()).map_err(|_| {
        invocation_work_refusal(
            Some(run),
            Some(SolveStage::ImportVerify),
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        )
    })?;
    work.charge(identity_bytes).map_err(|error| {
        invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
    })?;
    // Run identity now binds the admitted card-pack set as well as the
    // project, so it cannot be re-derived here: the packs are recovered from
    // the run's first operation, which the caller re-attests. The complete
    // re-derivation lives in that stage's arm and always executes, because a
    // checkpoint exists only after the first stage completes.
    work.checkpoint(SolveEvidencePhase::FiveExplicitsRender, None, 0)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let rendered_explicits = explicits(&project.spec);
    work.checkpoint(SolveEvidencePhase::FiveExplicitsRender, None, 1)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let (versions, budget, capability, seed) = rendered_explicits.map_err(|error| {
        resume_identity(format!(
            "the retained project cannot reproduce the stage Five Explicits: {}",
            error.what
        ))
    })?;
    let explicit_bytes = versions
        .len()
        .checked_add(budget.len())
        .and_then(|bytes| bytes.checked_add(capability.len()))
        .and_then(|bytes| bytes.checked_add(seed.len()))
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| {
            invocation_work_refusal(
                Some(run),
                Some(SolveStage::ImportVerify),
                InvocationWorkExceeded::CumulativeBytes {
                    attempted: u64::MAX,
                },
            )
        })?;
    work.charge(explicit_bytes).map_err(|error| {
        invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
    })?;
    let canonical_project_json =
        render_canonical_project_json(&project.spec, work).map_err(|error| match error {
            ProjectRenderError::Cancelled => cancelled_resume_refusal(run),
            ProjectRenderError::WorkEnvelope(error) => {
                invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
            }
            ProjectRenderError::Invalid(problem) => resume_identity(problem),
        })?;
    Ok(ResumeImportCache {
        source_hash,
        project,
        project_hash,
        versions,
        budget,
        capability,
        seed,
        canonical_project_json,
    })
}

pub(crate) fn resume_identity(what: impl Into<String>) -> SolveRefusal {
    SolveRefusal::plain(
        "cli-solve-resume-identity",
        what,
        "verify ledger integrity; codec validity alone cannot authorize resume",
    )
}

fn cancelled_before_run_refusal() -> SolveRefusal {
    SolveRefusal::plain(
        "cli-solve-cancelled",
        "cancellation observed while validating the project before solve; no solve publication \
         was made",
        "retry the fresh solve with a new cancellation gate",
    )
}

pub(crate) fn cancelled_fresh_refusal_named(
    run: SolveRunId,
    stage: Option<&'static str>,
) -> SolveRefusal {
    SolveRefusal {
        code: "cli-solve-cancelled",
        stage,
        what: "cancellation observed during bounded solve derivation; no new solve publication \
               was made"
            .to_string(),
        fix: "retry the fresh solve with a new cancellation gate".to_string(),
        dependency: None,
        run: Some(run.to_hex()),
        recorded_op: None,
    }
}

fn cancelled_fresh_refusal(run: SolveRunId, stage: Option<SolveStage>) -> SolveRefusal {
    cancelled_fresh_refusal_named(run, stage.map(SolveStage::name))
}

pub(crate) fn invocation_work_refusal_named(
    run: Option<SolveRunId>,
    stage: Option<&'static str>,
    exceeded: InvocationWorkExceeded,
) -> SolveRefusal {
    let what = match exceeded {
        InvocationWorkExceeded::CumulativeBytes { attempted } => format!(
            "solve discovery and re-attestation attempted {attempted} cumulative work bytes above \
             the invocation envelope {MAX_SOLVE_INVOCATION_WORK_BYTES}"
        ),
        InvocationWorkExceeded::VisibleIds { limit } => format!(
            "solve discovery reached the invocation ceiling of {limit} visible operation ids \
             while additional frozen-history rows remained"
        ),
        InvocationWorkExceeded::VisiblePages { limit } => format!(
            "solve discovery reached the invocation ceiling of {limit} visible-operation pages \
             while additional frozen-history rows remained"
        ),
    };
    SolveRefusal {
        code: "cli-solve-work-envelope",
        stage,
        what,
        fix: "compact or split unrelated ledger history, or reduce retained candidate evidence, \
              then retry; the driver will not report a false not-found result"
            .to_string(),
        dependency: None,
        run: run.map(|run| run.to_hex()),
        recorded_op: None,
    }
}

fn invocation_work_refusal(
    run: Option<SolveRunId>,
    stage: Option<SolveStage>,
    exceeded: InvocationWorkExceeded,
) -> SolveRefusal {
    invocation_work_refusal_named(run, stage.map(SolveStage::name), exceeded)
}

pub(crate) fn cancelled_resume_refusal_named(
    run: SolveRunId,
    stage: Option<&'static str>,
    schema: &PipelineSchema,
) -> SolveRefusal {
    SolveRefusal {
        code: "cli-solve-cancelled",
        stage,
        what: "cancellation observed while re-attesting retained solve evidence; no new solve \
               publication was made"
            .to_string(),
        fix: format!(
            "retry `{} {} <ledger>` with a fresh cancellation gate",
            schema.resume_command_prefix,
            run.to_hex()
        ),
        dependency: None,
        run: Some(run.to_hex()),
        recorded_op: None,
    }
}

fn cancelled_resume_refusal(run: SolveRunId) -> SolveRefusal {
    cancelled_resume_refusal_named(
        run,
        Some(SolveStage::ImportVerify.name()),
        &THERMAL_PIPELINE_SCHEMA,
    )
}

fn resume_import_envelope(run: SolveRunId, what: impl Into<String>) -> SolveRefusal {
    let _span = TraceSpan::new("resume_import_envelope");
    SolveRefusal {
        code: "cli-solve-import-envelope",
        stage: Some(SolveStage::ImportVerify.name()),
        what: what.into(),
        fix: "reduce or split the retained geometry evidence to the documented solve envelope"
            .to_string(),
        dependency: None,
        run: Some(run.to_hex()),
        recorded_op: None,
    }
}

pub(crate) fn resume_ledger(context: &str, error: LedgerError) -> SolveRefusal {
    SolveRefusal::plain(
        "cli-solve-ledger",
        format!("{context}: {error}"),
        "verify ledger integrity and retry",
    )
}

fn decode_driver_state(
    ledger: &Ledger,
    run: SolveRunId,
    artifact: ContentHash,
    work: EvidenceWork<'_>,
) -> Result<SolveDriverState, SolveRefusal> {
    let _span = TraceSpan::new("decode_driver_state");
    let bytes = materialize_evidence_artifact(
        ledger,
        work,
        artifact,
        MAX_STATE_ENVELOPE_BYTES,
        SolveEvidencePhase::ResumeStateRead,
        None,
    )
    .map_err(|error| match error {
        EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
        EvidenceReadError::WorkEnvelope(error) => {
            invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
        }
        EvidenceReadError::Ledger(error) => {
            resume_ledger("reading a retained driver checkpoint failed", error)
        }
    })?
    .ok_or_else(|| {
        resume_identity(format!(
            "retained driver checkpoint {} is missing",
            artifact.to_hex()
        ))
    })?;
    // The completing controlled ledger read above already validates and
    // supplies the exact content identity. Parsing that fixed 32-byte identity
    // avoids a second whole-envelope hash pass; a callback stop returns before
    // this decode path.
    // This self-derived expectation is deliberately only a bounded codec and
    // corruption check. `validate_resume_candidate` supplies the independent
    // semantic/lineage admission that makes the decoded value usable.
    let expectation = LegacySnapshotExpectationV1::new(
        ContentId::parse_slice(artifact.as_bytes()).expect("ledger content hash is 32 bytes"),
        DRIVER_STATE_TYPE_ID_V1,
        DRIVER_STATE_SCHEMA_VERSION_V1,
        envelope_provenance(run),
    );
    let limits = LegacySnapshotLimitsV1::new(MAX_STATE_ENVELOPE_BYTES, STATE_HASH_POLL_BYTES);
    let mut decode_polls = 0u64;
    work.checkpoint(SolveEvidencePhase::ResumeStateDecode, None, 0)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let opened = LegacySnapshotV1Adapter::<SolveDriverState>::open_expected(
        &bytes,
        expectation,
        limits,
        || {
            let units = decode_polls.saturating_mul(u64::from(STATE_HASH_POLL_BYTES));
            decode_polls = decode_polls.saturating_add(1);
            work.checkpoint(SolveEvidencePhase::ResumeStateDecode, None, units)
                .is_err()
        },
    );
    let decoded_units = u64::try_from(bytes.len()).map_err(|_| {
        resume_identity("the retained driver state length is outside the decode checkpoint range")
    })?;
    work.checkpoint(SolveEvidencePhase::ResumeStateDecode, None, decoded_units)
        .map_err(|_| cancelled_resume_refusal(run))?;
    let opened = opened.map_err(|error| {
        if matches!(error, LegacySnapshotV1Error::Cancelled { .. }) {
            cancelled_resume_refusal(run)
        } else {
            resume_identity(format!(
                "the retained driver state failed bounded envelope admission: {error:?}"
            ))
        }
    })?;
    Ok(opened.into_parts().0)
}

fn require_artifact_kind_resume(
    ledger: &Ledger,
    run: SolveRunId,
    stage: SolveStage,
    artifact: ContentHash,
    expected_kind: &str,
    label: &str,
    work: EvidenceWork<'_>,
    descriptor_index: usize,
) -> Result<(), SolveRefusal> {
    let _span = TraceSpan::new("require_artifact_kind_resume");
    let info = read_artifact_info_controlled(ledger, &artifact, work, descriptor_index)
        .map_err(|error| match error {
            EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
            EvidenceReadError::WorkEnvelope(error) => {
                invocation_work_refusal(Some(run), Some(stage), error)
            }
            EvidenceReadError::Ledger(error) => {
                resume_ledger("reading an artifact descriptor failed", error)
            }
        })?
        .ok_or_else(|| {
            resume_identity(format!(
                "the retained {label} {} is missing",
                artifact.to_hex()
            ))
        })?;
    if info.kind != expected_kind {
        return Err(resume_identity(format!(
            "the retained {label} {} has kind `{}`, not `{expected_kind}`",
            artifact.to_hex(),
            info.kind
        )));
    }
    Ok(())
}

/// Recover the run's admitted card packs from the retained inputs of its
/// first operation and re-admit them through the fresh path's canonicalizer.
///
/// This is recovery, not authority. What makes it an attestation is the
/// caller's follow-up check that the recovered set root reproduces the
/// requested run identity: adding, dropping, or substituting a pack moves
/// that identity, so a tampered input set cannot present itself as this run.
fn recover_card_packs_resume(
    ledger: &Ledger,
    run: SolveRunId,
    edges: &[OpArtifactEdge],
    work: EvidenceWork<'_>,
) -> Result<(CardPackSet, Vec<ContentHash>), SolveRefusal> {
    let _span = TraceSpan::new("recover_card_packs_resume");
    let mut builder = CardPackSetBuilder::new();
    let mut artifacts = Vec::new();
    for kind in [CardPackKind::Material, CardPackKind::Interface] {
        let retained = artifacts_with_kind_resume(
            ledger,
            run,
            edges,
            EdgeRole::In,
            kind.artifact_kind(),
            work,
        )?;
        for (index, artifact) in retained.into_iter().enumerate() {
            let bytes = materialize_evidence_artifact(
                ledger,
                work,
                artifact,
                MAX_CARD_PACK_READ_BYTES,
                SolveEvidencePhase::ResumeCardPackRead,
                Some(index),
            )
            .map_err(|error| match error {
                EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
                EvidenceReadError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(SolveStage::MaterialResolve), error)
                }
                EvidenceReadError::Ledger(error) => {
                    resume_ledger("reading a retained card pack failed", error)
                }
            })?
            .ok_or_else(|| {
                resume_identity(format!(
                    "the run's retained {} pack {} exceeds the {MAX_CARD_PACK_READ_BYTES}-byte \
                     read envelope or is missing",
                    kind.label(),
                    artifact.to_hex()
                ))
            })?;
            work.checkpoint(SolveEvidencePhase::ResumeCardPackDecode, Some(index), 0)
                .map_err(|_| cancelled_resume_refusal(run))?;
            builder
                .push(RawCardPack {
                    kind,
                    source: format!("ledger artifact {}", artifact.to_hex()),
                    bytes,
                    expect: None,
                })
                .map_err(|refusal| {
                    resume_identity(format!(
                        "a retained card pack no longer re-admits: {}",
                        refusal.what
                    ))
                })?;
            work.checkpoint(SolveEvidencePhase::ResumeCardPackDecode, Some(index), 1)
                .map_err(|_| cancelled_resume_refusal(run))?;
            artifacts.push(artifact);
        }
    }
    let set = builder.finish().map_err(|refusal| {
        resume_identity(format!(
            "the retained card-pack set no longer canonicalizes: {}",
            refusal.what
        ))
    })?;
    if set.len() != artifacts.len() {
        return Err(resume_identity(format!(
            "the run retains {} card-pack artifacts but only {} distinct packs; a retained \
             input set cannot contain duplicates",
            artifacts.len(),
            set.len()
        )));
    }
    Ok((set, artifacts))
}

fn artifacts_with_kind_resume(
    ledger: &Ledger,
    run: SolveRunId,
    edges: &[OpArtifactEdge],
    role: EdgeRole,
    kind: &str,
    work: EvidenceWork<'_>,
) -> Result<Vec<ContentHash>, SolveRefusal> {
    let _span = TraceSpan::new("artifacts_with_kind_resume");
    let mut matches = Vec::new();
    for (descriptor_index, edge) in edges.iter().enumerate() {
        if edge.role != role {
            continue;
        }
        let info = read_artifact_info_controlled(ledger, &edge.artifact, work, descriptor_index)
            .map_err(|error| match error {
                EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
                EvidenceReadError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
                }
                EvidenceReadError::Ledger(error) => {
                    resume_ledger("reading an artifact descriptor failed", error)
                }
            })?
            .ok_or_else(|| {
                resume_identity(format!(
                    "operation lineage names missing artifact {}",
                    edge.artifact.to_hex()
                ))
            })?;
        if info.kind == kind {
            matches.push(edge.artifact);
        }
    }
    Ok(matches)
}

fn read_text_resume(
    ledger: &Ledger,
    run: SolveRunId,
    artifact: ContentHash,
    cap: u64,
    label: &str,
    work: EvidenceWork<'_>,
    read_phase: SolveEvidencePhase,
    text_phase: SolveEvidencePhase,
) -> Result<String, SolveRefusal> {
    let _span = TraceSpan::new("read_text_resume");
    let bytes = materialize_evidence_artifact(ledger, work, artifact, cap, read_phase, None)
        .map_err(|error| match error {
            EvidenceReadError::Cancelled => cancelled_resume_refusal(run),
            EvidenceReadError::WorkEnvelope(error) => {
                invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
            }
            EvidenceReadError::Ledger(error) => {
                resume_ledger(&format!("reading the retained {label} failed"), error)
            }
        })?
        .ok_or_else(|| {
            resume_identity(format!(
                "the retained {label} {} is missing",
                artifact.to_hex()
            ))
        })?;
    evidence_utf8_string(&bytes, work, text_phase, None, label).map_err(|error| match error {
        EvidenceUtf8Error::Cancelled => cancelled_resume_refusal(run),
        EvidenceUtf8Error::WorkEnvelope(error) => {
            invocation_work_refusal(Some(run), Some(SolveStage::ImportVerify), error)
        }
        EvidenceUtf8Error::Invalid(problem) => resume_identity(format!(
            "the retained {label} {} is invalid: {problem}",
            artifact.to_hex()
        )),
    })
}

fn has_edge_controlled(
    edges: &[OpArtifactEdge],
    role: EdgeRole,
    artifact: ContentHash,
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<bool, EvidenceCompareError> {
    let _span = TraceSpan::new("has_edge_controlled");
    let phase = SolveEvidencePhase::EdgeSetCompare;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    for (index, edge) in edges.iter().enumerate() {
        let units = u64::try_from(index).unwrap_or(u64::MAX).saturating_add(1);
        work.checkpoint(phase, plan_index, units)
            .map_err(|_| EvidenceCompareError::Cancelled)?;
        let matches = edge.role == role && edge.artifact == artifact;
        work.checkpoint(phase, plan_index, units.saturating_add(1))
            .map_err(|_| EvidenceCompareError::Cancelled)?;
        work.charge(EDGE_ITEM_WORK_BYTES)
            .map_err(EvidenceCompareError::WorkEnvelope)?;
        if matches {
            work.checkpoint(phase, plan_index, u64::MAX)
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            return Ok(true);
        }
    }
    work.checkpoint(phase, plan_index, u64::MAX)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    Ok(false)
}

fn edge_sets_match_controlled(
    edges: &[OpArtifactEdge],
    expected: &[(EdgeRole, ContentHash)],
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<bool, EvidenceCompareError> {
    let phase = SolveEvidencePhase::EdgeSetCompare;
    let plan_index = Some(candidate_index);
    work.checkpoint(phase, plan_index, 0)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    if edges.len() != expected.len() {
        work.checkpoint(phase, plan_index, 1)
            .map_err(|_| EvidenceCompareError::Cancelled)?;
        work.charge(1).map_err(EvidenceCompareError::WorkEnvelope)?;
        return Ok(false);
    }
    let mut comparisons = 0u64;
    for (role, artifact) in expected {
        let mut found = false;
        for edge in edges {
            work.checkpoint(phase, plan_index, comparisons.saturating_add(1))
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            let matches = edge.role == *role && edge.artifact == *artifact;
            comparisons = comparisons.saturating_add(1);
            work.checkpoint(phase, plan_index, comparisons.saturating_add(1))
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            work.charge(EDGE_ITEM_WORK_BYTES)
                .map_err(EvidenceCompareError::WorkEnvelope)?;
            if matches {
                found = true;
                break;
            }
        }
        if !found {
            return Ok(false);
        }
    }
    for edge in edges {
        let mut found = false;
        for (role, artifact) in expected {
            work.checkpoint(phase, plan_index, comparisons.saturating_add(1))
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            let matches = edge.role == *role && edge.artifact == *artifact;
            comparisons = comparisons.saturating_add(1);
            work.checkpoint(phase, plan_index, comparisons.saturating_add(1))
                .map_err(|_| EvidenceCompareError::Cancelled)?;
            work.charge(EDGE_ITEM_WORK_BYTES)
                .map_err(EvidenceCompareError::WorkEnvelope)?;
            if matches {
                found = true;
                break;
            }
        }
        if !found {
            return Ok(false);
        }
    }
    work.checkpoint(phase, plan_index, u64::MAX)
        .map_err(|_| EvidenceCompareError::Cancelled)?;
    Ok(true)
}

fn require_exact_edges(
    run: SolveRunId,
    stage: SolveStage,
    op: i64,
    edges: &[OpArtifactEdge],
    expected: &[(EdgeRole, ContentHash)],
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<(), SolveRefusal> {
    let _span = TraceSpan::new("require_exact_edges");
    let matches =
        edge_sets_match_controlled(edges, expected, work, candidate_index).map_err(|error| {
            match error {
                EvidenceCompareError::Cancelled => cancelled_resume_refusal(run),
                EvidenceCompareError::WorkEnvelope(error) => {
                    invocation_work_refusal(Some(run), Some(stage), error)
                }
            }
        })?;
    if !matches {
        return Err(resume_identity(format!(
            "stage `{}` operation {op} has {} artifact edges, not the driver's exact {}-edge set",
            stage.name(),
            edges.len(),
            expected.len()
        )));
    }
    Ok(())
}

fn validate_import_candidate(
    ledger: &Ledger,
    spec: &ProjectSpec,
    project_hash: ContentHash,
    locator: ImportCandidateLocator,
    work: EvidenceWork<'_>,
    candidate_index: usize,
    expectations: RenderedExplicitsRef<'_>,
) -> Result<ImportSummary, ImportSummaryError> {
    let _span = TraceSpan::new("validate_import_candidate");
    let ImportCandidateLocator {
        op,
        summary_artifact,
    } = locator;
    let candidate = read_candidate_op(ledger, op, work, candidate_index)?.ok_or_else(|| {
        ImportSummaryError::Invalid(format!("import summary names missing operation {op}"))
    })?;
    let attestation = attest_import_row(
        ledger,
        spec,
        op,
        &candidate,
        work,
        candidate_index,
        expectations,
    )?;
    let edges = read_op_edges_controlled(ledger, op, work, candidate_index)?;
    if edges.truncated {
        return Err(ImportSummaryError::Invalid(format!(
            "import operation {op} exceeds the complete {EDGE_SCAN_CAP}-edge scan"
        )));
    }
    validate_import_evidence(
        ledger,
        spec,
        project_hash,
        op,
        summary_artifact,
        &attestation,
        &edges.edges,
        work,
        candidate_index,
    )
}

fn attest_import_row(
    ledger: &Ledger,
    spec: &ProjectSpec,
    op: i64,
    candidate: &ControlledCandidateOp,
    work: EvidenceWork<'_>,
    candidate_index: usize,
    expectations: RenderedExplicitsRef<'_>,
) -> Result<ImportIrAttestation, ImportSummaryError> {
    let row = &candidate.row;
    if op <= 0
        || row.id != op
        || row.session.is_some()
        || row.outcome.as_deref() != Some("ok")
        || row.diag.is_some()
        || row.t_start != 0
        || row.t_end != Some(1)
    {
        return Err(ImportSummaryError::Invalid(format!(
            "operation {op} is not a canonical completed import operation"
        )));
    }
    let attestation = validate_import_ir(&row.ir, spec, expectations.canonical_project_json, work)?;
    if attestation.sources.len() > SOLVE_MAX_IMPORT_SOURCES {
        return Err(ImportSummaryError::Unsupported(format!(
            "import operation {op} carries {} sources above the solve evidence cap {SOLVE_MAX_IMPORT_SOURCES}",
            attestation.sources.len()
        )));
    }
    let explicits_match = five_explicits_match(row, expectations, work, candidate_index).map_err(
        |error| match error {
            EvidenceCompareError::Cancelled => ImportSummaryError::Cancelled,
            EvidenceCompareError::WorkEnvelope(error) => ImportSummaryError::WorkEnvelope(error),
        },
    )?;
    if !explicits_match {
        return Err(ImportSummaryError::Invalid(format!(
            "import operation {op} does not carry the project's exact Five Explicits"
        )));
    }
    if candidate.branch != MAIN_BRANCH || candidate.exec_mode != ExecMode::Deterministic {
        return Err(ImportSummaryError::Invalid(format!(
            "import operation {op} is not deterministic on the main branch"
        )));
    }
    verify_candidate_op_identity(ledger, candidate, work, candidate_index)?;
    Ok(attestation)
}

fn validate_import_evidence(
    ledger: &Ledger,
    spec: &ProjectSpec,
    project_hash: ContentHash,
    op: i64,
    summary_artifact: ContentHash,
    attestation: &ImportIrAttestation,
    edges: &[OpArtifactEdge],
    work: EvidenceWork<'_>,
    candidate_index: usize,
) -> Result<ImportSummary, ImportSummaryError> {
    let has_summary = has_edge_controlled(
        edges,
        EdgeRole::Out,
        summary_artifact,
        work,
        candidate_index,
    )
    .map_err(|error| match error {
        EvidenceCompareError::Cancelled => ImportSummaryError::Cancelled,
        EvidenceCompareError::WorkEnvelope(error) => ImportSummaryError::WorkEnvelope(error),
    })?;
    if !has_summary {
        return Err(ImportSummaryError::Invalid(format!(
            "summary {} is not an Out edge of import operation {op}",
            summary_artifact.to_hex()
        )));
    }
    require_import_artifact_kind(
        ledger,
        summary_artifact,
        IMPORT_SUMMARY_KIND,
        "import summary",
        work,
        0,
    )?;
    let summary_len = import_artifact_len(ledger, summary_artifact, "import summary", work, 0)?;
    if summary_len > MAX_RECEIPT_READ_BYTES {
        return Err(ImportSummaryError::Unsupported(format!(
            "import summary is {summary_len} bytes above the solve receipt envelope {MAX_RECEIPT_READ_BYTES}"
        )));
    }
    let bytes = materialize_evidence_artifact(
        ledger,
        work,
        summary_artifact,
        MAX_RECEIPT_READ_BYTES,
        SolveEvidencePhase::ImportSummaryRead,
        None,
    )?
    .ok_or_else(|| {
        ImportSummaryError::Invalid(format!(
            "import summary {} is missing",
            summary_artifact.to_hex()
        ))
    })?;
    let text = evidence_utf8_string(
        &bytes,
        work,
        SolveEvidencePhase::ImportSummaryUtf8,
        None,
        "import summary",
    )
    .map_err(|error| match error {
        EvidenceUtf8Error::Cancelled => ImportSummaryError::Cancelled,
        EvidenceUtf8Error::WorkEnvelope(error) => ImportSummaryError::WorkEnvelope(error),
        EvidenceUtf8Error::Invalid(problem) => ImportSummaryError::Invalid(format!(
            "import summary {} is invalid: {problem}",
            summary_artifact.to_hex()
        )),
    })?;
    let entries = parse_geometry_import_summary(&text, spec, project_hash, work)?;
    let mut expected_edges = vec![(EdgeRole::Out, summary_artifact)];
    for (source_index, entry) in entries.iter().enumerate() {
        let descriptor_base = source_index.saturating_mul(4).saturating_add(1);
        require_import_artifact_kind(
            ledger,
            entry.raw_source,
            IMPORT_RAW_KIND,
            "raw source",
            work,
            descriptor_base,
        )?;
        require_import_artifact_kind(
            ledger,
            entry.promotion_receipt,
            IMPORT_PROMOTION_KIND,
            "promotion receipt",
            work,
            descriptor_base.saturating_add(1),
        )?;
        require_import_artifact_kind(
            ledger,
            entry.promoted_mesh,
            IMPORT_MESH_KIND,
            "promoted mesh",
            work,
            descriptor_base.saturating_add(2),
        )?;
        require_import_artifact_kind(
            ledger,
            entry.assignment_report,
            IMPORT_ASSIGNMENT_KIND,
            "assignment report",
            work,
            descriptor_base.saturating_add(3),
        )?;
        expected_edges.push((EdgeRole::In, entry.raw_source));
        expected_edges.push((EdgeRole::Out, entry.promotion_receipt));
        expected_edges.push((EdgeRole::Out, entry.promoted_mesh));
        expected_edges.push((EdgeRole::Out, entry.assignment_report));
    }
    let edges_match = edge_sets_match_controlled(edges, &expected_edges, work, candidate_index)
        .map_err(|error| match error {
            EvidenceCompareError::Cancelled => ImportSummaryError::Cancelled,
            EvidenceCompareError::WorkEnvelope(error) => ImportSummaryError::WorkEnvelope(error),
        })?;
    if !edges_match {
        return Err(ImportSummaryError::Invalid(format!(
            "import operation {op} has {} artifact edges, not the exact typed {}-edge set",
            edges.len(),
            expected_edges.len()
        )));
    }
    validate_import_admission_evidence(
        ledger,
        spec,
        summary_artifact,
        &entries,
        attestation,
        work,
    )?;
    Ok(ImportSummary {
        op_id: op,
        artifact: summary_artifact,
        entries,
        sources: attestation.sources.clone(),
        limits: attestation.limits,
    })
}

fn require_import_artifact_kind(
    ledger: &Ledger,
    artifact: ContentHash,
    expected_kind: &str,
    label: &str,
    work: EvidenceWork<'_>,
    descriptor_index: usize,
) -> Result<(), ImportSummaryError> {
    let info = read_artifact_info_controlled(ledger, &artifact, work, descriptor_index)?
        .ok_or_else(|| {
            ImportSummaryError::Invalid(format!(
                "{label} artifact {} is missing",
                artifact.to_hex()
            ))
        })?;
    if info.kind != expected_kind {
        return Err(ImportSummaryError::Invalid(format!(
            "{label} artifact {} has kind `{}`, not `{expected_kind}`",
            artifact.to_hex(),
            info.kind
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn validate_import_admission_evidence(
    ledger: &Ledger,
    spec: &ProjectSpec,
    summary_artifact: ContentHash,
    entries: &[VerifiedImport],
    attestation: &ImportIrAttestation,
    work: EvidenceWork<'_>,
) -> Result<(), ImportSummaryError> {
    let geometry = spec.geometry.as_deref().unwrap_or(&[]);
    if entries.len() != geometry.len() || attestation.sources.len() != geometry.len() {
        return Err(ImportSummaryError::Invalid(
            "import IR, summary, and project geometry cardinalities differ".to_string(),
        ));
    }
    let assignments = spec.assignments.as_deref().unwrap_or(&[]);
    if assignments.len() > attestation.limits.max_requests {
        return Err(ImportSummaryError::Invalid(format!(
            "project declares {} assignment requests above import IR max_requests {}",
            assignments.len(),
            attestation.limits.max_requests
        )));
    }
    let mut entity_violations = Vec::new();
    work.checkpoint(SolveEvidencePhase::EntityResolution, None, 0)
        .map_err(|_| ImportSummaryError::Cancelled)?;
    let entity_ids = spec.resolve_entities(&mut entity_violations);
    work.checkpoint(SolveEvidencePhase::EntityResolution, None, 1)
        .map_err(|_| ImportSummaryError::Cancelled)?;
    let entity_items = entity_ids
        .len()
        .checked_add(entity_violations.len())
        .and_then(|count| u64::try_from(count).ok())
        .and_then(|count| count.checked_mul(DERIVATION_ITEM_WORK_BYTES))
        .ok_or(ImportSummaryError::WorkEnvelope(
            InvocationWorkExceeded::CumulativeBytes {
                attempted: u64::MAX,
            },
        ))?;
    work.charge(entity_items)
        .map_err(ImportSummaryError::WorkEnvelope)?;
    if !entity_violations.is_empty() {
        return Err(ImportSummaryError::Invalid(
            "project entity identities cannot be re-derived for assignment evidence".to_string(),
        ));
    }

    let source_cap = u64::try_from(attestation.limits.max_source_bytes).map_err(|_| {
        ImportSummaryError::Invalid(
            "import IR max_source_bytes is outside the ledger byte range".to_string(),
        )
    })?;
    let total_cap = u64::try_from(attestation.limits.max_total_source_bytes).map_err(|_| {
        ImportSummaryError::Invalid(
            "import IR max_total_source_bytes is outside the ledger byte range".to_string(),
        )
    })?;
    let project_memory_cap = spec
        .budgets
        .as_ref()
        .map(|budget| budget.memory_bytes)
        .ok_or_else(|| {
            ImportSummaryError::Invalid(
                "project has no memory budget for the solve evidence envelope".to_string(),
            )
        })?;
    let solve_total_cap = project_memory_cap.min(MAX_TOTAL_SOLVE_EVIDENCE_BYTES);
    let raw_stream_cap = source_cap.min(solve_total_cap);
    let mut preflight_raw_bytes = 0u64;
    let mut preflight_evidence_bytes =
        import_artifact_len(ledger, summary_artifact, "import summary", work, 0)?;
    for (source_index, entry) in entries.iter().enumerate() {
        let descriptor_base = source_index.saturating_mul(4).saturating_add(1);
        let raw_len = import_artifact_len(
            ledger,
            entry.raw_source,
            "raw source",
            work,
            descriptor_base,
        )?;
        if raw_len > source_cap {
            return Err(ImportSummaryError::Invalid(format!(
                "source {source_index} raw artifact is {raw_len} bytes above max_source_bytes {}",
                attestation.limits.max_source_bytes
            )));
        }
        preflight_raw_bytes = preflight_raw_bytes.checked_add(raw_len).ok_or_else(|| {
            ImportSummaryError::Invalid(
                "aggregate retained raw-source byte count overflowed u64".to_string(),
            )
        })?;
        let promotion_len = import_artifact_len(
            ledger,
            entry.promotion_receipt,
            "promotion receipt",
            work,
            descriptor_base.saturating_add(1),
        )?;
        if promotion_len > MAX_OPAQUE_IMPORT_RECEIPT_BYTES {
            return Err(ImportSummaryError::Unsupported(format!(
                "source {source_index} promotion receipt is {promotion_len} bytes above the solve opaque-receipt envelope {MAX_OPAQUE_IMPORT_RECEIPT_BYTES}"
            )));
        }
        let mesh_len = import_artifact_len(
            ledger,
            entry.promoted_mesh,
            "promoted mesh",
            work,
            descriptor_base.saturating_add(2),
        )?;
        if mesh_len > MAX_PARSED_EVIDENCE_BYTES {
            return Err(ImportSummaryError::Unsupported(format!(
                "source {source_index} promoted mesh is {mesh_len} bytes above the solve parse envelope {MAX_PARSED_EVIDENCE_BYTES}"
            )));
        }
        let report_len = import_artifact_len(
            ledger,
            entry.assignment_report,
            "assignment report",
            work,
            descriptor_base.saturating_add(3),
        )?;
        if report_len > MAX_PARSED_EVIDENCE_BYTES {
            return Err(ImportSummaryError::Unsupported(format!(
                "source {source_index} assignment report is {report_len} bytes above the solve parse envelope {MAX_PARSED_EVIDENCE_BYTES}"
            )));
        }
        for length in [raw_len, promotion_len, mesh_len, report_len] {
            preflight_evidence_bytes =
                preflight_evidence_bytes
                    .checked_add(length)
                    .ok_or_else(|| {
                        ImportSummaryError::Unsupported(
                            "project-wide solve evidence byte count overflowed u64".to_string(),
                        )
                    })?;
        }
    }
    if preflight_raw_bytes > total_cap {
        return Err(ImportSummaryError::Invalid(format!(
            "aggregate retained raw sources reached {preflight_raw_bytes} bytes above max_total_source_bytes {}",
            attestation.limits.max_total_source_bytes
        )));
    }
    if preflight_evidence_bytes > solve_total_cap {
        return Err(ImportSummaryError::Unsupported(format!(
            "retained import evidence totals {preflight_evidence_bytes} bytes above the effective solve envelope {solve_total_cap} (project memory {project_memory_cap}, hard cap {MAX_TOTAL_SOLVE_EVIDENCE_BYTES})"
        )));
    }

    let mut total_raw_bytes = 0u64;
    let mut total_selected_faces = 0usize;

    for (source_index, ((artifact, entry), source)) in geometry
        .iter()
        .zip(entries)
        .zip(&attestation.sources)
        .enumerate()
    {
        let effective_label_max = attestation
            .limits
            .max_label_bytes
            .min(MAX_SOLVE_EVIDENCE_LABEL_BYTES);
        if entry.source_identity.len() > effective_label_max {
            return Err(ImportSummaryError::Invalid(format!(
                "source {source_index} identity exceeds the effective solve label ceiling {effective_label_max}"
            )));
        }
        // These policy values are retained so they are never silently
        // discarded. Lower-layer receipts may retain the corresponding
        // repair/root/spacing values, but solve deliberately does not parse,
        // cross-check, or replay those promotion semantics. The contract
        // therefore makes no semantic claim for these values beyond exact
        // writer grammar and basic scalar admission.
        match source.promotion_policy {
            ImportPromotionPolicy::Mesh { max_hole_edges } => {
                let _unreplayed_mesh_repair_cap = max_hole_edges;
            }
            ImportPromotionPolicy::FacetedStep {
                root_id,
                target_h_bits,
            } => {
                let _unreplayed_step_policy = (root_id, target_h_bits);
            }
        }

        let raw_len = verify_evidence_artifact(
            ledger,
            work,
            entry.raw_source,
            raw_stream_cap,
            SolveEvidencePhase::RawSourceRead,
            Some(source_index),
        )
            .map_err(|error| match error {
                EvidenceReadError::Cancelled => ImportSummaryError::Cancelled,
                EvidenceReadError::WorkEnvelope(error) => {
                    ImportSummaryError::WorkEnvelope(error)
                }
                EvidenceReadError::Ledger(LedgerError::ArtifactReadLimit {
                    observed,
                    ..
                }) if observed > source_cap => {
                    ImportSummaryError::Invalid(format!(
                        "source {source_index} raw artifact exceeds max_source_bytes {}",
                        attestation.limits.max_source_bytes
                    ))
                }
                EvidenceReadError::Ledger(LedgerError::ArtifactReadLimit {
                    observed,
                    ..
                }) => {
                    ImportSummaryError::Unsupported(format!(
                        "source {source_index} raw artifact is {observed} bytes above the effective solve stream envelope {raw_stream_cap}"
                    ))
                }
                EvidenceReadError::Ledger(error) => ImportSummaryError::Ledger(error),
            })?
            .ok_or_else(|| {
                ImportSummaryError::Invalid(format!(
                    "source {source_index} raw artifact {} is missing",
                    entry.raw_source.to_hex()
                ))
            })?;
        total_raw_bytes = total_raw_bytes.checked_add(raw_len).ok_or_else(|| {
            ImportSummaryError::Invalid(
                "aggregate retained raw-source byte count overflowed u64".to_string(),
            )
        })?;
        if total_raw_bytes > total_cap {
            return Err(ImportSummaryError::Invalid(format!(
                "aggregate retained raw sources reached {total_raw_bytes} bytes above max_total_source_bytes {}",
                attestation.limits.max_total_source_bytes
            )));
        }
        verify_evidence_artifact(
            ledger,
            work,
            entry.promotion_receipt,
            MAX_OPAQUE_IMPORT_RECEIPT_BYTES,
            SolveEvidencePhase::PromotionReceiptRead,
            Some(source_index),
        )?
        .ok_or_else(|| {
            ImportSummaryError::Invalid(format!(
                "source {source_index} promotion receipt {} is missing",
                entry.promotion_receipt.to_hex()
            ))
        })?;

        let mesh_bytes = read_parsed_import_artifact(
            ledger,
            work,
            entry.promoted_mesh,
            "promoted mesh",
            source_index,
            SolveEvidencePhase::PromotedMeshRead,
        )?;
        let ply_shape = match preflight_canonical_ply(
            &mesh_bytes,
            attestation.limits.max_mesh_vertices,
            attestation.limits.max_mesh_faces,
            work,
            source_index,
        ) {
            Ok(shape) => shape,
            Err(ImportSummaryError::Cancelled) => return Err(ImportSummaryError::Cancelled),
            Err(ImportSummaryError::Invalid(what)) => {
                return Err(ImportSummaryError::Invalid(format!(
                    "source {source_index} promoted PLY is not canonical: {what}"
                )));
            }
            Err(error) => return Err(error),
        };
        validate_canonical_ply_payload(&mesh_bytes, ply_shape, work, source_index).map_err(
            |error| match error {
                ImportSummaryError::Cancelled => ImportSummaryError::Cancelled,
                ImportSummaryError::Invalid(what) => ImportSummaryError::Invalid(format!(
                    "source {source_index} promoted PLY does not decode canonically: {what}"
                )),
                error => error,
            },
        )?;
        verify_canonical_ply_writer_spelling(&mesh_bytes, ply_shape, work, source_index).map_err(
            |error| match error {
                ImportSummaryError::Cancelled => ImportSummaryError::Cancelled,
                ImportSummaryError::Invalid(what) => ImportSummaryError::Invalid(format!(
                    "source {source_index} promoted PLY is not exact writer output: {what}"
                )),
                error => error,
            },
        )?;
        validate_named_group_face_ranges(
            &source.named_groups,
            ply_shape.faces,
            work,
            source_index,
        )?;

        let assignment_phase = SolveEvidencePhase::AssignmentDerivation;
        let assignment_plan_index = Some(source_index);
        work.checkpoint(assignment_phase, assignment_plan_index, 0)
            .map_err(|_| ImportSummaryError::Cancelled)?;
        let mut assignment_units = 0u64;
        let mut rows = Vec::new();
        let reserve = rows.try_reserve_exact(assignments.len());
        work.checkpoint(assignment_phase, assignment_plan_index, 1)
            .map_err(|_| ImportSummaryError::Cancelled)?;
        reserve.map_err(|_| {
            ImportSummaryError::Invalid("assignment-row filter allocation was refused".to_string())
        })?;
        for assignment in assignments {
            work.checkpoint(
                assignment_phase,
                assignment_plan_index,
                assignment_units.saturating_add(2),
            )
            .map_err(|_| ImportSummaryError::Cancelled)?;
            let selected = assignment.artifact == artifact.role;
            assignment_units = assignment_units.saturating_add(1);
            work.checkpoint(
                assignment_phase,
                assignment_plan_index,
                assignment_units.saturating_add(2),
            )
            .map_err(|_| ImportSummaryError::Cancelled)?;
            work.charge(DERIVATION_ITEM_WORK_BYTES)
                .map_err(ImportSummaryError::WorkEnvelope)?;
            if selected {
                rows.push(assignment);
            }
        }
        let mut expected_subjects = Vec::new();
        let reserve = expected_subjects.try_reserve_exact(rows.len());
        work.checkpoint(
            assignment_phase,
            assignment_plan_index,
            assignment_units.saturating_add(2),
        )
        .map_err(|_| ImportSummaryError::Cancelled)?;
        reserve.map_err(|_| {
            ImportSummaryError::Invalid(
                "assignment subject-attestation allocation refused".to_string(),
            )
        })?;
        let mut geometric_requests = 0u64;
        for row in &rows {
            work.checkpoint(
                assignment_phase,
                assignment_plan_index,
                assignment_units.saturating_add(2),
            )
            .map_err(|_| ImportSummaryError::Cancelled)?;
            let derived = (|| -> Result<(String, bool), ImportSummaryError> {
                let entity = entity_ids.get(&row.target).ok_or_else(|| {
                    ImportSummaryError::Invalid(format!(
                        "assignment target `{}` has no re-derived entity identity",
                        row.target
                    ))
                })?;
                let subject = entity.token();
                if subject.len() > effective_label_max {
                    return Err(ImportSummaryError::Invalid(format!(
                        "assignment subject `{subject}` exceeds the effective solve label ceiling {effective_label_max}"
                    )));
                }
                if let MeshSelector::NamedGroup { name } = &row.selector {
                    if name.len() > effective_label_max {
                        return Err(ImportSummaryError::Invalid(format!(
                            "named-group selector `{name}` exceeds the effective solve label ceiling {effective_label_max}"
                        )));
                    }
                }
                if let MeshSelector::ExplicitFaceSet { faces, .. } = &row.selector {
                    if faces.len() > attestation.limits.max_selected_faces {
                        return Err(ImportSummaryError::Invalid(format!(
                            "assignment `{}` explicit face set exceeds max_selected_faces {}",
                            row.target, attestation.limits.max_selected_faces
                        )));
                    }
                }
                let geometric = matches!(
                    &row.selector,
                    MeshSelector::HalfSpace { .. }
                        | MeshSelector::Box { .. }
                        | MeshSelector::Cylinder { .. }
                        | MeshSelector::NearestDatum { .. }
                );
                Ok((subject, geometric))
            })();
            assignment_units = assignment_units.saturating_add(1);
            work.checkpoint(
                assignment_phase,
                assignment_plan_index,
                assignment_units.saturating_add(2),
            )
            .map_err(|_| ImportSummaryError::Cancelled)?;
            let extra_items = match &row.selector {
                MeshSelector::ExplicitFaceSet { faces, .. } => faces.len(),
                _ => 0,
            };
            let charge = u64::try_from(extra_items)
                .ok()
                .and_then(|items| items.checked_mul(4))
                .and_then(|bytes| bytes.checked_add(DERIVATION_ITEM_WORK_BYTES))
                .ok_or(ImportSummaryError::WorkEnvelope(
                    InvocationWorkExceeded::CumulativeBytes {
                        attempted: u64::MAX,
                    },
                ))?;
            work.charge(charge)
                .map_err(ImportSummaryError::WorkEnvelope)?;
            let (subject, geometric) = derived?;
            if geometric {
                geometric_requests = geometric_requests.checked_add(1).ok_or_else(|| {
                    ImportSummaryError::Invalid(
                        "geometric assignment request count overflowed u64".to_string(),
                    )
                })?;
            }
            expected_subjects.push((subject, row.allow_overlap));
        }
        work.checkpoint(assignment_phase, assignment_plan_index, u64::MAX)
            .map_err(|_| ImportSummaryError::Cancelled)?;
        let face_count = u64::try_from(ply_shape.faces).map_err(|_| {
            ImportSummaryError::Invalid(
                "promoted mesh face count is outside the predicate-work range".to_string(),
            )
        })?;
        let predicate_tests = geometric_requests.checked_mul(face_count).ok_or_else(|| {
            ImportSummaryError::Invalid(
                "assignment predicate-work count overflowed u64".to_string(),
            )
        })?;
        if predicate_tests > attestation.limits.max_predicate_tests {
            return Err(ImportSummaryError::Invalid(format!(
                "source {source_index} requires {predicate_tests} predicate tests above max_predicate_tests {}",
                attestation.limits.max_predicate_tests
            )));
        }

        let report_bytes = read_parsed_import_artifact(
            ledger,
            work,
            entry.assignment_report,
            "assignment report",
            source_index,
            SolveEvidencePhase::AssignmentReportRead,
        )?;
        let report_text = evidence_utf8_string(
            &report_bytes,
            work,
            SolveEvidencePhase::AssignmentReportUtf8,
            Some(source_index),
            "assignment report",
        )
        .map_err(|error| match error {
            EvidenceUtf8Error::Cancelled => ImportSummaryError::Cancelled,
            EvidenceUtf8Error::WorkEnvelope(error) => ImportSummaryError::WorkEnvelope(error),
            EvidenceUtf8Error::Invalid(problem) => ImportSummaryError::Invalid(format!(
                "source {source_index} assignment report is invalid: {problem}"
            )),
        })?;
        let selected = parse_assignment_report_counts(
            &report_text,
            &entry.source_identity,
            &source.length_unit,
            &expected_subjects,
            ply_shape.faces,
            work,
            source_index,
        )
        .map_err(|error| match error {
            ImportSummaryError::Cancelled => ImportSummaryError::Cancelled,
            ImportSummaryError::Invalid(what) => ImportSummaryError::Invalid(format!(
                "source {source_index} assignment report is not canonical: {what}"
            )),
            error => error,
        })?;
        total_selected_faces = total_selected_faces.checked_add(selected).ok_or_else(|| {
            ImportSummaryError::Invalid(
                "project-wide selected-face count overflowed usize".to_string(),
            )
        })?;
        if total_selected_faces > attestation.limits.max_selected_faces {
            return Err(ImportSummaryError::Invalid(format!(
                "project-wide assignment reports select {total_selected_faces} faces above max_selected_faces {}",
                attestation.limits.max_selected_faces
            )));
        }
    }
    Ok(())
}

fn import_artifact_len(
    ledger: &Ledger,
    artifact: ContentHash,
    label: &str,
    work: EvidenceWork<'_>,
    descriptor_index: usize,
) -> Result<u64, ImportSummaryError> {
    read_artifact_info_controlled(ledger, &artifact, work, descriptor_index)?
        .map(|info| info.len)
        .ok_or_else(|| {
            ImportSummaryError::Invalid(format!(
                "{label} artifact {} is missing",
                artifact.to_hex()
            ))
        })
}

fn read_parsed_import_artifact(
    ledger: &Ledger,
    work: EvidenceWork<'_>,
    artifact: ContentHash,
    label: &str,
    source_index: usize,
    phase: SolveEvidencePhase,
) -> Result<Vec<u8>, ImportSummaryError> {
    let _span = TraceSpan::new("read_parsed_import_artifact");
    let info =
        read_artifact_info_controlled(ledger, &artifact, work, source_index)?.ok_or_else(|| {
            ImportSummaryError::Invalid(format!(
                "source {source_index} {label} artifact {} is missing",
                artifact.to_hex()
            ))
        })?;
    if info.len > MAX_PARSED_EVIDENCE_BYTES {
        return Err(ImportSummaryError::Unsupported(format!(
            "source {source_index} {label} is {} bytes above the solve parse envelope {MAX_PARSED_EVIDENCE_BYTES}",
            info.len
        )));
    }
    materialize_evidence_artifact(
        ledger,
        work,
        artifact,
        MAX_PARSED_EVIDENCE_BYTES,
        phase,
        Some(source_index),
    )?
    .ok_or_else(|| {
        ImportSummaryError::Invalid(format!(
            "source {source_index} {label} artifact {} disappeared",
            artifact.to_hex()
        ))
    })
}

#[derive(Debug, Clone, Copy)]
struct CanonicalPlyShape {
    body_start: usize,
    vertices: usize,
    faces: usize,
}

fn preflight_canonical_ply(
    bytes: &[u8],
    max_vertices: usize,
    max_faces: usize,
    work: EvidenceWork<'_>,
    source_index: usize,
) -> Result<CanonicalPlyShape, ImportSummaryError> {
    work.checkpoint(
        SolveEvidencePhase::PromotedMeshPreflight,
        Some(source_index),
        0,
    )
    .map_err(|_| ImportSummaryError::Cancelled)?;
    let result = preflight_canonical_ply_inner(bytes, max_vertices, max_faces, work, source_index);
    let completion_units = u64::try_from(bytes.len()).map_err(|_| {
        ImportSummaryError::Invalid("PLY artifact length is outside u64".to_string())
    })?;
    work.checkpoint(
        SolveEvidencePhase::PromotedMeshPreflight,
        Some(source_index),
        completion_units,
    )
    .map_err(|_| ImportSummaryError::Cancelled)?;
    result
}

fn preflight_canonical_ply_inner(
    bytes: &[u8],
    max_vertices: usize,
    max_faces: usize,
    work: EvidenceWork<'_>,
    source_index: usize,
) -> Result<CanonicalPlyShape, ImportSummaryError> {
    const END_HEADER: &[u8] = b"end_header\n";
    const MAX_CANONICAL_HEADER_BYTES: usize = 256;
    let header_prefix = &bytes[..bytes.len().min(MAX_CANONICAL_HEADER_BYTES)];
    let header_end = header_prefix
        .windows(END_HEADER.len())
        .position(|window| window == END_HEADER)
        .and_then(|offset| offset.checked_add(END_HEADER.len()))
        .ok_or_else(|| {
            ImportSummaryError::Invalid(
                "the exact bounded `end_header\\n` terminator is missing".to_string(),
            )
        })?;
    let header = core::str::from_utf8(&bytes[..header_end])
        .map_err(|_| ImportSummaryError::Invalid("the header is not UTF-8".to_string()))?;
    let header = header.strip_suffix('\n').ok_or_else(|| {
        ImportSummaryError::Invalid("the header is not newline-terminated".to_string())
    })?;
    let mut lines = header.split('\n');
    if lines.next() != Some("ply") || lines.next() != Some("format ascii 1.0") {
        return Err(ImportSummaryError::Invalid(
            "the magic or ASCII format line differs from the fs-io writer".to_string(),
        ));
    }
    let vertices = parse_canonical_ply_count(
        lines.next().ok_or_else(|| {
            ImportSummaryError::Invalid("the vertex element line is missing".to_string())
        })?,
        "element vertex ",
        "vertex",
    )
    .map_err(ImportSummaryError::Invalid)?;
    if lines.next() != Some("property double x")
        || lines.next() != Some("property double y")
        || lines.next() != Some("property double z")
    {
        return Err(ImportSummaryError::Invalid(
            "the vertex property lines differ from the fs-io writer".to_string(),
        ));
    }
    let faces = parse_canonical_ply_count(
        lines.next().ok_or_else(|| {
            ImportSummaryError::Invalid("the face element line is missing".to_string())
        })?,
        "element face ",
        "face",
    )
    .map_err(ImportSummaryError::Invalid)?;
    if lines.next() != Some("property list uchar uint vertex_indices")
        || lines.next() != Some("end_header")
        || lines.next().is_some()
    {
        return Err(ImportSummaryError::Invalid(
            "the face property or header shape differs from the fs-io writer".to_string(),
        ));
    }
    if vertices > max_vertices || faces > max_faces {
        return Err(ImportSummaryError::Invalid(format!(
            "declared counts {vertices} vertices and {faces} faces exceed frozen caps {max_vertices} and {max_faces}"
        )));
    }
    if vertices == 0 || faces == 0 {
        return Err(ImportSummaryError::Invalid(
            "the canonical promoted mesh must contain at least one vertex and one face".to_string(),
        ));
    }

    let expected_records = vertices.checked_add(faces).ok_or_else(|| {
        ImportSummaryError::Invalid("the declared body-record count overflows usize".to_string())
    })?;
    let body = &bytes[header_end..];
    if !body.is_empty() && body.last() != Some(&b'\n') {
        return Err(ImportSummaryError::Invalid(
            "the body is not newline-terminated".to_string(),
        ));
    }
    let mut body_records = 0usize;
    let mut inspected = 0u64;
    for tile in body.chunks(EVIDENCE_POLL_BYTES) {
        work.checkpoint(
            SolveEvidencePhase::PromotedMeshPreflight,
            Some(source_index),
            inspected,
        )
        .map_err(|_| ImportSummaryError::Cancelled)?;
        body_records = body_records
            .checked_add(tile.iter().filter(|byte| **byte == b'\n').count())
            .ok_or_else(|| {
                ImportSummaryError::Invalid("PLY body-record count overflowed usize".to_string())
            })?;
        inspected = inspected
            .checked_add(u64::try_from(tile.len()).map_err(|_| {
                ImportSummaryError::Invalid("PLY body length is outside u64".to_string())
            })?)
            .ok_or_else(|| {
                ImportSummaryError::Invalid("PLY body byte count overflowed u64".to_string())
            })?;
        work.checkpoint(
            SolveEvidencePhase::PromotedMeshPreflight,
            Some(source_index),
            inspected,
        )
        .map_err(|_| ImportSummaryError::Cancelled)?;
    }
    if body_records != expected_records {
        return Err(ImportSummaryError::Invalid(format!(
            "the body has {body_records} newline-terminated records but the header declares {expected_records}"
        )));
    }
    Ok(CanonicalPlyShape {
        body_start: header_end,
        vertices,
        faces,
    })
}

fn parse_canonical_ply_count(line: &str, prefix: &str, label: &str) -> Result<usize, String> {
    let spelling = line
        .strip_prefix(prefix)
        .ok_or_else(|| format!("the {label} element line differs from the fs-io writer"))?;
    if spelling.is_empty()
        || spelling.len() > MAX_JSON_INTEGER_BYTES
        || !spelling.bytes().all(|byte| byte.is_ascii_digit())
        || (spelling.len() > 1 && spelling.starts_with('0'))
    {
        return Err(format!(
            "the {label} count is not a canonical unsigned decimal"
        ));
    }
    let count = spelling
        .parse::<usize>()
        .map_err(|_| format!("the {label} count is outside usize"))?;
    if count.to_string() != spelling {
        return Err(format!(
            "the {label} count is not the writer's canonical decimal spelling"
        ));
    }
    Ok(count)
}

fn validate_canonical_ply_payload(
    bytes: &[u8],
    shape: CanonicalPlyShape,
    work: EvidenceWork<'_>,
    source_index: usize,
) -> Result<(), ImportSummaryError> {
    work.checkpoint(
        SolveEvidencePhase::PromotedMeshDecode,
        Some(source_index),
        0,
    )
    .map_err(|_| ImportSummaryError::Cancelled)?;
    let result = walk_canonical_ply_payload(
        bytes,
        shape,
        work,
        source_index,
        SolveEvidencePhase::PromotedMeshDecode,
        false,
    );
    let completion_units = u64::try_from(bytes.len()).map_err(|_| {
        ImportSummaryError::Invalid("PLY artifact length is outside u64".to_string())
    })?;
    work.checkpoint(
        SolveEvidencePhase::PromotedMeshDecode,
        Some(source_index),
        completion_units,
    )
    .map_err(|_| ImportSummaryError::Cancelled)?;
    result
}

fn verify_canonical_ply_writer_spelling(
    bytes: &[u8],
    shape: CanonicalPlyShape,
    work: EvidenceWork<'_>,
    source_index: usize,
) -> Result<(), ImportSummaryError> {
    work.checkpoint(
        SolveEvidencePhase::PromotedMeshEncodeCompare,
        Some(source_index),
        0,
    )
    .map_err(|_| ImportSummaryError::Cancelled)?;
    let result = walk_canonical_ply_payload(
        bytes,
        shape,
        work,
        source_index,
        SolveEvidencePhase::PromotedMeshEncodeCompare,
        true,
    );
    let completion_units = u64::try_from(bytes.len()).map_err(|_| {
        ImportSummaryError::Invalid("PLY artifact length is outside u64".to_string())
    })?;
    work.checkpoint(
        SolveEvidencePhase::PromotedMeshEncodeCompare,
        Some(source_index),
        completion_units,
    )
    .map_err(|_| ImportSummaryError::Cancelled)?;
    result
}

fn walk_canonical_ply_payload(
    bytes: &[u8],
    shape: CanonicalPlyShape,
    work: EvidenceWork<'_>,
    source_index: usize,
    phase: SolveEvidencePhase,
    require_writer_spelling: bool,
) -> Result<(), ImportSummaryError> {
    work.checkpoint(phase, Some(source_index), 0)
        .map_err(|_| ImportSummaryError::Cancelled)?;
    let body = bytes.get(shape.body_start..).ok_or_else(|| {
        ImportSummaryError::Invalid(
            "the canonical PLY body offset is outside the retained artifact".to_string(),
        )
    })?;
    let mut cursor = 0usize;
    for record in 0..shape.vertices {
        let line = next_bounded_ply_line(
            body,
            &mut cursor,
            MAX_CANONICAL_PLY_VERTEX_LINE_BYTES,
            work,
            source_index,
            phase,
            "vertex",
            record,
        );
        let current = u64::try_from(cursor).map_err(|_| {
            ImportSummaryError::Invalid("PLY body cursor is outside u64".to_string())
        })?;
        work.checkpoint(phase, Some(source_index), current)
            .map_err(|_| ImportSummaryError::Cancelled)?;
        let line = line?;
        let parsed = parse_canonical_ply_vertex_line(line, require_writer_spelling);
        work.checkpoint(phase, Some(source_index), current)
            .map_err(|_| ImportSummaryError::Cancelled)?;
        parsed.map_err(|problem| {
            ImportSummaryError::Invalid(format!("vertex record {record}: {problem}"))
        })?;
    }
    for record in 0..shape.faces {
        let line = next_bounded_ply_line(
            body,
            &mut cursor,
            MAX_CANONICAL_PLY_FACE_LINE_BYTES,
            work,
            source_index,
            phase,
            "face",
            record,
        );
        let current = u64::try_from(cursor).map_err(|_| {
            ImportSummaryError::Invalid("PLY body cursor is outside u64".to_string())
        })?;
        work.checkpoint(phase, Some(source_index), current)
            .map_err(|_| ImportSummaryError::Cancelled)?;
        let line = line?;
        let parsed = parse_canonical_ply_face_line(line, shape.vertices, require_writer_spelling);
        work.checkpoint(phase, Some(source_index), current)
            .map_err(|_| ImportSummaryError::Cancelled)?;
        parsed.map_err(|problem| {
            ImportSummaryError::Invalid(format!("face record {record}: {problem}"))
        })?;
    }
    let completion = u64::try_from(cursor)
        .map_err(|_| ImportSummaryError::Invalid("PLY body cursor is outside u64".to_string()))?;
    work.checkpoint(phase, Some(source_index), completion)
        .map_err(|_| ImportSummaryError::Cancelled)?;
    if cursor != body.len() {
        return Err(ImportSummaryError::Invalid(format!(
            "canonical PLY parser consumed {cursor} of {} body bytes",
            body.len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn next_bounded_ply_line<'a>(
    body: &'a [u8],
    cursor: &mut usize,
    max_line_bytes: usize,
    work: EvidenceWork<'_>,
    source_index: usize,
    phase: SolveEvidencePhase,
    record_kind: &str,
    record: usize,
) -> Result<&'a str, ImportSummaryError> {
    debug_assert!(max_line_bytes < EVIDENCE_POLL_BYTES);
    let before = u64::try_from(*cursor).map_err(|_| {
        ImportSummaryError::Invalid("PLY body cursor is outside the cancellation range".to_string())
    })?;
    work.checkpoint(phase, Some(source_index), before)
        .map_err(|_| ImportSummaryError::Cancelled)?;
    let remaining = body.get(*cursor..).ok_or_else(|| {
        ImportSummaryError::Invalid("PLY body cursor advanced past the artifact".to_string())
    })?;
    let search_bytes = max_line_bytes.checked_add(1).ok_or_else(|| {
        ImportSummaryError::Invalid("PLY line-search bound overflowed usize".to_string())
    })?;
    let inspected = &remaining[..remaining.len().min(search_bytes)];
    let newline = inspected
        .iter()
        .position(|byte| *byte == b'\n')
        .ok_or_else(|| {
            if remaining.len() > max_line_bytes {
                ImportSummaryError::Invalid(format!(
                    "{record_kind} record {record} exceeds the {max_line_bytes}-byte canonical line bound"
                ))
            } else {
                ImportSummaryError::Invalid(format!(
                    "{record_kind} record {record} is not newline-terminated"
                ))
            }
        })?;
    if newline > max_line_bytes {
        return Err(ImportSummaryError::Invalid(format!(
            "{record_kind} record {record} exceeds the {max_line_bytes}-byte canonical line bound"
        )));
    }
    let line = core::str::from_utf8(&remaining[..newline]).map_err(|_| {
        ImportSummaryError::Invalid(format!(
            "{record_kind} record {record} is not ASCII-compatible UTF-8"
        ))
    })?;
    *cursor = cursor
        .checked_add(newline)
        .and_then(|offset| offset.checked_add(1))
        .ok_or_else(|| {
            ImportSummaryError::Invalid("PLY body cursor overflowed usize".to_string())
        })?;
    let after = u64::try_from(*cursor).map_err(|_| {
        ImportSummaryError::Invalid("PLY body cursor is outside the cancellation range".to_string())
    })?;
    work.checkpoint(phase, Some(source_index), after)
        .map_err(|_| ImportSummaryError::Cancelled)?;
    Ok(line)
}

fn parse_canonical_ply_vertex_line(
    line: &str,
    require_writer_spelling: bool,
) -> Result<(), String> {
    let mut fields = line.split(' ');
    let x = fields
        .next()
        .ok_or_else(|| "x coordinate is missing".to_string())?;
    let y = fields
        .next()
        .ok_or_else(|| "y coordinate is missing".to_string())?;
    let z = fields
        .next()
        .ok_or_else(|| "z coordinate is missing".to_string())?;
    if fields.next().is_some() {
        return Err("vertex line does not contain exactly three single-space fields".to_string());
    }
    for (axis, spelling) in [("x", x), ("y", y), ("z", z)] {
        if spelling.is_empty() || spelling.len() > MAX_CANONICAL_F64_BYTES {
            return Err(format!(
                "{axis} coordinate exceeds the {MAX_CANONICAL_F64_BYTES}-byte finite-f64 token bound"
            ));
        }
        let value = spelling
            .parse::<f64>()
            .map_err(|_| format!("{axis} coordinate is not an f64"))?;
        if !value.is_finite() {
            return Err(format!("{axis} coordinate is not finite"));
        }
        if require_writer_spelling && value.to_string() != spelling {
            return Err(format!(
                "{axis} coordinate is not the writer's canonical finite-f64 spelling"
            ));
        }
    }
    Ok(())
}

fn parse_canonical_ply_face_line(
    line: &str,
    vertices: usize,
    require_writer_spelling: bool,
) -> Result<(), String> {
    let mut fields = line.split(' ');
    if fields.next() != Some("3") {
        return Err("face line does not begin with the canonical triangle arity `3`".to_string());
    }
    let a = fields
        .next()
        .ok_or_else(|| "first face index is missing".to_string())?;
    let b = fields
        .next()
        .ok_or_else(|| "second face index is missing".to_string())?;
    let c = fields
        .next()
        .ok_or_else(|| "third face index is missing".to_string())?;
    if fields.next().is_some() {
        return Err("face line does not contain exactly four single-space fields".to_string());
    }
    for (ordinal, spelling) in [("first", a), ("second", b), ("third", c)] {
        if spelling.is_empty()
            || spelling.len() > MAX_CANONICAL_U32_BYTES
            || !spelling.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(format!(
                "{ordinal} face index exceeds the {MAX_CANONICAL_U32_BYTES}-byte unsigned token bound"
            ));
        }
        let value = spelling
            .parse::<u32>()
            .map_err(|_| format!("{ordinal} face index is outside u32"))?;
        let value_usize =
            usize::try_from(value).map_err(|_| format!("{ordinal} face index is outside usize"))?;
        if value_usize >= vertices {
            return Err(format!(
                "{ordinal} face index {value} is outside the {vertices}-vertex mesh"
            ));
        }
        if require_writer_spelling && value.to_string() != spelling {
            return Err(format!(
                "{ordinal} face index is not the writer's canonical u32 spelling"
            ));
        }
    }
    Ok(())
}

fn validate_named_group_face_ranges(
    groups: &[NamedFaceGroup],
    mesh_faces: usize,
    work: EvidenceWork<'_>,
    source_index: usize,
) -> Result<(), ImportSummaryError> {
    const FACE_REFERENCES_PER_TILE: usize = EVIDENCE_POLL_BYTES / core::mem::size_of::<u32>();

    let mut inspected_bytes = 0u64;
    work.checkpoint(
        SolveEvidencePhase::NamedGroupFaceRange,
        Some(source_index),
        inspected_bytes,
    )
    .map_err(|_| ImportSummaryError::Cancelled)?;
    for group in groups {
        for tile in group.faces.chunks(FACE_REFERENCES_PER_TILE) {
            work.checkpoint(
                SolveEvidencePhase::NamedGroupFaceRange,
                Some(source_index),
                inspected_bytes,
            )
            .map_err(|_| ImportSummaryError::Cancelled)?;
            let mut range_error = None;
            let mut inspected_faces = 0usize;
            for face in tile {
                inspected_faces += 1;
                let face = match usize::try_from(*face) {
                    Ok(face) => face,
                    Err(_) => {
                        range_error = Some(format!(
                            "source {source_index} named group `{}` carries a face outside usize",
                            group.name
                        ));
                        break;
                    }
                };
                if face >= mesh_faces {
                    range_error = Some(format!(
                        "source {source_index} named group `{}` references face {face} outside the {mesh_faces}-face promoted mesh",
                        group.name
                    ));
                    break;
                }
            }
            let tile_bytes = inspected_faces
                .checked_mul(core::mem::size_of::<u32>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| {
                    ImportSummaryError::Invalid(
                        "named-group face-range work overflowed u64".to_string(),
                    )
                })?;
            inspected_bytes = inspected_bytes.checked_add(tile_bytes).ok_or_else(|| {
                ImportSummaryError::Invalid(
                    "named-group face-range byte count overflowed u64".to_string(),
                )
            })?;
            work.checkpoint(
                SolveEvidencePhase::NamedGroupFaceRange,
                Some(source_index),
                inspected_bytes,
            )
            .map_err(|_| ImportSummaryError::Cancelled)?;
            if let Some(problem) = range_error {
                return Err(ImportSummaryError::Invalid(problem));
            }
        }
    }
    Ok(())
}

fn parse_assignment_report_counts(
    text: &str,
    expected_source: &str,
    expected_unit: &str,
    expected_assignments: &[(String, bool)],
    mesh_faces: usize,
    work: EvidenceWork<'_>,
    source_index: usize,
) -> Result<usize, ImportSummaryError> {
    let mut cursor = JsonCursor::with_work(
        text,
        work,
        SolveEvidencePhase::AssignmentReportParse,
        Some(source_index),
    );
    let result = parse_assignment_report_counts_cursor(
        &mut cursor,
        expected_source,
        expected_unit,
        expected_assignments,
        mesh_faces,
    );
    let final_poll = cursor.checkpoint_current("after assignment-report parsing");
    if cursor.cancellation_observed() {
        Err(ImportSummaryError::Cancelled)
    } else {
        final_poll.map_err(ImportSummaryError::Invalid)?;
        result.map_err(ImportSummaryError::Invalid)
    }
}

fn parse_assignment_report_counts_cursor(
    cursor: &mut JsonCursor<'_>,
    expected_source: &str,
    expected_unit: &str,
    expected_assignments: &[(String, bool)],
    mesh_faces: usize,
) -> Result<usize, String> {
    cursor.expect("{\"kind\":")?;
    if cursor.parse_string()? != "mesh-assignment-receipt" {
        return Err("kind is not mesh-assignment-receipt".to_string());
    }
    cursor.expect(",\"version\":")?;
    if cursor.parse_string()? != MESH_ASSIGNMENT_SEMANTICS_VERSION {
        return Err("version does not match the fs-io writer".to_string());
    }
    cursor.expect(",\"source_identity\":")?;
    let source_identity = cursor.parse_string()?;
    require_solve_evidence_label(
        &source_identity,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES,
        "assignment-report source identity",
    )?;
    if source_identity != expected_source {
        return Err("source identity differs from the import summary".to_string());
    }
    cursor.expect(",\"length_unit\":")?;
    let length_unit = cursor.parse_string()?;
    require_solve_evidence_label(
        &length_unit,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES,
        "assignment-report length unit",
    )?;
    if length_unit != expected_unit {
        return Err("length unit differs from the import IR".to_string());
    }
    for field in [
        "source_mesh_fingerprint",
        "named_groups_fingerprint",
        "requests_fingerprint",
        "assignments_fingerprint",
    ] {
        cursor.expect(&format!(",\"{field}\":"))?;
        let fingerprint = cursor.parse_string()?;
        require_lower_hex_16(&fingerprint, field)?;
    }
    cursor.expect(",\"assignments\":[")?;
    let mut selected = 0usize;
    for (index, (expected_subject, expected_overlap)) in expected_assignments.iter().enumerate() {
        if index > 0 {
            cursor.expect(",")?;
        }
        cursor.expect("{\"subject\":")?;
        let subject = cursor.parse_string()?;
        require_solve_evidence_label(
            &subject,
            MAX_SOLVE_EVIDENCE_LABEL_BYTES,
            "assignment-report subject",
        )?;
        if subject != *expected_subject {
            return Err(format!("assignment row {index} has the wrong subject"));
        }
        cursor.expect(",\"selector_fingerprint\":")?;
        let selector_fingerprint = cursor.parse_string()?;
        require_lower_hex_16(&selector_fingerprint, "selector_fingerprint")?;
        cursor.expect(",\"face_count\":")?;
        let face_count = cursor.parse_usize()?;
        if face_count == 0 || face_count > mesh_faces {
            return Err(format!(
                "assignment row {index} face_count {face_count} is outside 1..={mesh_faces}"
            ));
        }
        selected = selected
            .checked_add(face_count)
            .ok_or_else(|| "assignment face_count sum overflowed usize".to_string())?;
        cursor.expect(",\"surface_area\":")?;
        let surface_area = cursor.parse_canonical_finite_f64()?;
        if surface_area <= 0.0 {
            return Err(format!(
                "assignment row {index} surface area is not positive"
            ));
        }
        cursor.expect(",\"enclosed_volume\":")?;
        if cursor.peek() == Some(b'n') {
            cursor.expect("null")?;
        } else {
            let _ = cursor.parse_canonical_finite_f64()?;
        }
        cursor.expect(",\"bounds_min\":[")?;
        parse_finite_vector3(cursor)?;
        cursor.expect("],\"bounds_max\":[")?;
        parse_finite_vector3(cursor)?;
        cursor.expect("],\"allow_overlap\":")?;
        cursor.expect(if *expected_overlap { "true" } else { "false" })?;
        cursor.expect("}")?;
    }
    cursor.expect("]")?;
    cursor.expect(",\"authority\":")?;
    if cursor.parse_string()? != ASSIGNMENT_REPORT_AUTHORITY {
        return Err("assignment authority differs from the writer".to_string());
    }
    cursor.expect(",\"no_claim\":")?;
    if cursor.parse_string()? != ASSIGNMENT_REPORT_NO_CLAIM {
        return Err("assignment no-claim differs from the writer".to_string());
    }
    cursor.expect("}")?;
    cursor.finish()?;
    Ok(selected)
}

fn require_lower_hex_16(value: &str, label: &str) -> Result<(), String> {
    if value.len() == 16
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(format!("{label} is not 16 lowercase hex digits"))
    }
}

fn parse_finite_vector3(cursor: &mut JsonCursor<'_>) -> Result<(), String> {
    let _ = cursor.parse_canonical_finite_f64()?;
    cursor.expect(",")?;
    let _ = cursor.parse_canonical_finite_f64()?;
    cursor.expect(",")?;
    let _ = cursor.parse_canonical_finite_f64()?;
    Ok(())
}

fn validate_import_ir(
    ir: &str,
    spec: &ProjectSpec,
    canonical_project_json: &str,
    work: EvidenceWork<'_>,
) -> Result<ImportIrAttestation, ImportSummaryError> {
    let mut cursor = JsonCursor::with_work(ir, work, SolveEvidencePhase::ImportIrParse, None);
    let result = validate_import_ir_cursor(&mut cursor, spec, canonical_project_json, work);
    let final_poll = cursor.checkpoint_current("after import-IR parsing");
    if let Some(error) = cursor.work_exceeded {
        Err(ImportSummaryError::WorkEnvelope(error))
    } else if cursor.cancellation_observed() {
        Err(ImportSummaryError::Cancelled)
    } else {
        final_poll.map_err(ImportSummaryError::Invalid)?;
        result.map_err(ImportSummaryError::Invalid)
    }
}

fn validate_import_ir_cursor(
    cursor: &mut JsonCursor<'_>,
    spec: &ProjectSpec,
    canonical_project_json: &str,
    work: EvidenceWork<'_>,
) -> Result<ImportIrAttestation, String> {
    cursor.expect("{\"schema\":")?;
    let schema = cursor.parse_string()?;
    if schema != IMPORT_IR_SCHEMA {
        return Err(format!(
            "import IR schema is `{schema}`, not `{IMPORT_IR_SCHEMA}`"
        ));
    }
    cursor.expect(",\"project\":")?;
    let project_json = cursor.take_value()?;
    let canonical_matches = match evidence_bytes_equal(
        project_json.as_bytes(),
        canonical_project_json.as_bytes(),
        work,
        SolveEvidencePhase::ImportIrCanonicalCompare,
        None,
    ) {
        Ok(matches) => matches,
        Err(EvidenceCompareError::Cancelled) => {
            cursor.cancelled = true;
            return Err("solve evidence canonical-project comparison stopped".to_string());
        }
        Err(EvidenceCompareError::WorkEnvelope(error)) => {
            cursor.work_exceeded = Some(error);
            return Err(
                "solve evidence canonical-project comparison exceeded the work envelope"
                    .to_string(),
            );
        }
    };
    if !canonical_matches {
        return Err("import IR does not embed the exact canonical project JSON".to_string());
    }
    let limits = parse_import_ir_limits(cursor)?;
    cursor.expect(",\"sources\":[")?;
    let geometry = spec.geometry.as_deref().unwrap_or(&[]);
    if geometry.len() > limits.max_sources {
        return Err(format!(
            "import IR declares {} project sources above its max_sources {}",
            geometry.len(),
            limits.max_sources
        ));
    }
    let mut sources = Vec::new();
    sources
        .try_reserve_exact(geometry.len())
        .map_err(|_| "import IR source-attestation allocation refused".to_string())?;
    for (index, artifact) in geometry.iter().enumerate() {
        if index > 0 {
            cursor.expect(",")?;
        }
        cursor.expect("{\"source_identity\":")?;
        let source_identity = cursor.parse_string()?;
        require_solve_evidence_label(
            &source_identity,
            limits.max_label_bytes,
            &format!("import IR source {index} identity"),
        )?;
        let expected_identity = match geometry_source_identity_controlled(artifact, work, index) {
            Ok(identity) => identity,
            Err(EvidenceCompareError::Cancelled) => {
                cursor.cancelled = true;
                return Err("project source-identity derivation stopped".to_string());
            }
            Err(EvidenceCompareError::WorkEnvelope(error)) => {
                cursor.work_exceeded = Some(error);
                return Err(
                    "project source-identity derivation exceeded the work envelope".to_string(),
                );
            }
        };
        if source_identity != expected_identity {
            return Err(format!(
                "import IR source {index} identity `{source_identity}` does not match `{expected_identity}`"
            ));
        }
        cursor.expect(",\"policy\":")?;
        sources.push(parse_import_ir_policy(
            cursor, spec, artifact, index, limits, work,
        )?);
        cursor.expect("}")?;
    }
    cursor.expect("]}")?;
    cursor.finish()?;
    Ok(ImportIrAttestation { limits, sources })
}

#[derive(Debug, Clone, Copy)]
struct ImportIrLimits {
    max_sources: usize,
    max_source_bytes: usize,
    max_total_source_bytes: usize,
    max_mesh_vertices: usize,
    max_mesh_faces: usize,
    max_requests: usize,
    max_named_groups: usize,
    max_group_faces: usize,
    max_selected_faces: usize,
    max_predicate_tests: u64,
    max_label_bytes: usize,
}

fn parse_import_ir_limits(cursor: &mut JsonCursor<'_>) -> Result<ImportIrLimits, String> {
    cursor.expect(",\"limits\":{\"max_sources\":")?;
    let max_sources = cursor.parse_usize()?;
    cursor.expect(",\"max_source_bytes\":")?;
    let max_source_bytes = cursor.parse_usize()?;
    cursor.expect(",\"max_total_source_bytes\":")?;
    let max_total_source_bytes = cursor.parse_usize()?;
    if max_sources == 0 || max_source_bytes == 0 || max_total_source_bytes == 0 {
        return Err("import IR source-count and byte limits are not positive".to_string());
    }
    cursor.expect(",\"assignment\":{\"max_mesh_vertices\":")?;
    let max_mesh_vertices = cursor.parse_usize()?;
    cursor.expect(",\"max_mesh_faces\":")?;
    let max_mesh_faces = cursor.parse_usize()?;
    cursor.expect(",\"max_requests\":")?;
    let max_requests = cursor.parse_usize()?;
    cursor.expect(",\"max_named_groups\":")?;
    let max_named_groups = cursor.parse_usize()?;
    cursor.expect(",\"max_group_faces\":")?;
    let max_group_faces = cursor.parse_usize()?;
    cursor.expect(",\"max_selected_faces\":")?;
    let max_selected_faces = cursor.parse_usize()?;
    cursor.expect(",\"max_predicate_tests\":")?;
    let max_predicate_tests = cursor.parse_u64()?;
    cursor.expect(",\"max_label_bytes\":")?;
    let max_label_bytes = cursor.parse_usize()?;
    cursor.expect("}}")?;
    if [
        max_mesh_vertices,
        max_mesh_faces,
        max_requests,
        max_named_groups,
        max_group_faces,
        max_selected_faces,
        max_label_bytes,
    ]
    .contains(&0)
        || max_predicate_tests == 0
    {
        return Err("import IR assignment limits are not all positive".to_string());
    }
    Ok(ImportIrLimits {
        max_sources,
        max_source_bytes,
        max_total_source_bytes,
        max_mesh_vertices,
        max_mesh_faces,
        max_requests,
        max_named_groups,
        max_group_faces,
        max_selected_faces,
        max_predicate_tests,
        max_label_bytes,
    })
}

fn parse_import_ir_policy(
    cursor: &mut JsonCursor<'_>,
    spec: &ProjectSpec,
    artifact: &GeometryArtifact,
    source_index: usize,
    limits: ImportIrLimits,
    work: EvidenceWork<'_>,
) -> Result<ImportIrSource, String> {
    cursor.expect("{\"kind\":")?;
    let kind = cursor.parse_string()?;
    let source = match kind.as_str() {
        "mesh" => {
            if !matches!(artifact.format.as_str(), "stl" | "obj" | "ply") {
                return Err(format!(
                    "import IR source {source_index} uses mesh policy for project format `{}`",
                    artifact.format
                ));
            }
            cursor.expect(",\"length_unit\":")?;
            let length_unit = cursor.parse_string()?;
            validate_import_ir_unit(
                spec,
                artifact,
                source_index,
                &length_unit,
                limits.max_label_bytes,
            )?;
            cursor.expect(",\"max_hole_edges\":")?;
            let max_hole_edges = cursor.parse_usize()?;
            cursor.expect(",\"named_groups\":")?;
            let named_groups = parse_import_ir_named_groups(cursor, source_index, limits, work)?;
            ImportIrSource {
                length_unit,
                named_groups,
                promotion_policy: ImportPromotionPolicy::Mesh { max_hole_edges },
            }
        }
        "faceted-step" => {
            if artifact.format != "step" {
                return Err(format!(
                    "import IR source {source_index} uses faceted-step policy for project format `{}`",
                    artifact.format
                ));
            }
            cursor.expect(",\"root_id\":")?;
            let root_id = cursor.parse_u64()?;
            if root_id == 0 {
                return Err(format!(
                    "import IR source {source_index} has a zero faceted-step root"
                ));
            }
            cursor.expect(",\"length_unit\":")?;
            let length_unit = cursor.parse_string()?;
            validate_import_ir_unit(
                spec,
                artifact,
                source_index,
                &length_unit,
                limits.max_label_bytes,
            )?;
            cursor.expect(",\"target_h_bits\":")?;
            let target_h_bits = cursor.parse_string()?;
            if target_h_bits.len() != 16
                || !target_h_bits
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(format!(
                    "import IR source {source_index} target_h_bits is not 16 lowercase hex digits"
                ));
            }
            let bits = u64::from_str_radix(&target_h_bits, 16).map_err(|_| {
                format!("import IR source {source_index} target_h_bits is outside u64")
            })?;
            let target_h = f64::from_bits(bits);
            if !target_h.is_finite() || target_h <= 0.0 {
                return Err(format!(
                    "import IR source {source_index} target spacing is not positive and finite"
                ));
            }
            cursor.expect(",\"named_groups\":")?;
            let named_groups = parse_import_ir_named_groups(cursor, source_index, limits, work)?;
            ImportIrSource {
                length_unit,
                named_groups,
                promotion_policy: ImportPromotionPolicy::FacetedStep {
                    root_id,
                    target_h_bits: bits,
                },
            }
        }
        _ => {
            return Err(format!(
                "import IR source {source_index} policy kind `{kind}` is not a versioned writer kind"
            ));
        }
    };
    cursor.expect("}")?;
    Ok(source)
}

fn require_solve_evidence_label(
    value: &str,
    declared_max: usize,
    label: &str,
) -> Result<(), String> {
    let effective_max = declared_max.min(MAX_SOLVE_EVIDENCE_LABEL_BYTES);
    if value.len() > effective_max {
        Err(format!(
            "{label} is {} bytes above the solve label ceiling {effective_max}",
            value.len()
        ))
    } else {
        Ok(())
    }
}

fn validate_import_ir_unit(
    spec: &ProjectSpec,
    artifact: &GeometryArtifact,
    source_index: usize,
    unit: &str,
    max_label_bytes: usize,
) -> Result<(), String> {
    require_solve_evidence_label(
        unit,
        max_label_bytes,
        &format!("import IR source {source_index} length unit"),
    )?;
    if unit.is_empty() || unit.trim() != unit || unit.chars().any(char::is_control) {
        return Err(format!(
            "import IR source {source_index} carries an invalid length-unit spelling"
        ));
    }
    for assignment in spec
        .assignments
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter(|assignment| assignment.artifact == artifact.role)
    {
        if assignment.length_unit != unit {
            return Err(format!(
                "import IR source {source_index} unit `{unit}` differs from assignment `{}` unit `{}`",
                assignment.target, assignment.length_unit
            ));
        }
    }
    Ok(())
}

fn import_ir_duplicate_checkpoint(
    cursor: &mut JsonCursor<'_>,
    work: EvidenceWork<'_>,
    source_index: usize,
    units: u64,
    context: &str,
) -> Result<(), String> {
    if work
        .checkpoint(
            SolveEvidencePhase::ImportIrDuplicateCheck,
            Some(source_index),
            units,
        )
        .is_err()
    {
        cursor.cancelled = true;
        Err(format!("solve evidence parsing stopped {context}"))
    } else {
        Ok(())
    }
}

fn parse_import_ir_named_groups(
    cursor: &mut JsonCursor<'_>,
    source_index: usize,
    limits: ImportIrLimits,
    work: EvidenceWork<'_>,
) -> Result<Vec<NamedFaceGroup>, String> {
    cursor.expect("[")?;
    let mut groups = 0usize;
    let mut face_references = 0usize;
    let mut duplicate_units = 0u64;
    let mut named_groups = Vec::new();
    if cursor.peek() != Some(b']') {
        loop {
            groups = groups
                .checked_add(1)
                .ok_or_else(|| "import IR named-group count overflowed usize".to_string())?;
            if groups > limits.max_named_groups {
                return Err(format!(
                    "import IR source {source_index} exceeds max_named_groups {}",
                    limits.max_named_groups
                ));
            }
            cursor.expect("{\"name\":")?;
            let name = cursor.parse_string()?;
            require_solve_evidence_label(
                &name,
                limits.max_label_bytes,
                &format!("import IR source {source_index} named-group label"),
            )?;
            if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
                return Err(format!(
                    "import IR source {source_index} named-group label is not nonempty, trim-canonical, control-free, and bounded"
                ));
            }
            cursor.checkpoint_current("before named-group allocation")?;
            let group_reserve = named_groups.try_reserve(1);
            cursor.checkpoint_current("after named-group allocation")?;
            group_reserve.map_err(|_| "import IR named-group allocation refused".to_string())?;
            cursor.expect(",\"faces\":[")?;
            if cursor.peek() == Some(b']') {
                return Err(format!(
                    "import IR source {source_index} named group has no faces"
                ));
            }
            let mut group_faces = Vec::new();
            loop {
                let face = cursor.parse_u64()?;
                let face = u32::try_from(face).map_err(|_| {
                    format!("import IR source {source_index} named-group face is outside u32")
                })?;
                face_references = face_references.checked_add(1).ok_or_else(|| {
                    "import IR named-group face count overflowed usize".to_string()
                })?;
                if face_references > limits.max_group_faces {
                    return Err(format!(
                        "import IR source {source_index} exceeds max_group_faces {}",
                        limits.max_group_faces
                    ));
                }
                cursor.checkpoint_current("before named-group face allocation")?;
                let face_reserve = group_faces.try_reserve(1);
                cursor.checkpoint_current("after named-group face allocation")?;
                face_reserve
                    .map_err(|_| "import IR named-group face allocation refused".to_string())?;
                group_faces.push(face);
                match cursor.peek() {
                    Some(b',') => cursor.expect(",")?,
                    Some(b']') => break,
                    _ => {
                        return Err(cursor.problem("expected `,` or `]` after named-group face"));
                    }
                }
            }
            import_ir_duplicate_checkpoint(
                cursor,
                work,
                source_index,
                duplicate_units,
                "before named-group face-set allocation",
            )?;
            let mut seen_faces = SolveEvidenceSet::default();
            let reserve = seen_faces.try_reserve(group_faces.len());
            import_ir_duplicate_checkpoint(
                cursor,
                work,
                source_index,
                duplicate_units,
                "after named-group face-set allocation",
            )?;
            reserve.map_err(|_| {
                "import IR named-group face duplicate-set allocation refused".to_string()
            })?;
            let faces_per_tile = (EVIDENCE_POLL_BYTES / core::mem::size_of::<u32>()).max(1);
            for tile in group_faces.chunks(faces_per_tile) {
                import_ir_duplicate_checkpoint(
                    cursor,
                    work,
                    source_index,
                    duplicate_units,
                    "before named-group face duplicate tile",
                )?;
                let mut duplicate = None;
                let mut inspected = 0usize;
                for face in tile {
                    inspected += 1;
                    if !seen_faces.insert(*face) {
                        duplicate = Some(*face);
                        break;
                    }
                }
                let inspected_bytes = inspected
                    .checked_mul(core::mem::size_of::<u32>())
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    .ok_or_else(|| {
                        "import IR named-group duplicate-work count overflowed u64".to_string()
                    })?;
                duplicate_units =
                    duplicate_units
                        .checked_add(inspected_bytes)
                        .ok_or_else(|| {
                            "import IR named-group duplicate-work count overflowed u64".to_string()
                        })?;
                import_ir_duplicate_checkpoint(
                    cursor,
                    work,
                    source_index,
                    duplicate_units,
                    "after named-group face duplicate tile",
                )?;
                if let Some(duplicate) = duplicate {
                    return Err(format!(
                        "import IR source {source_index} named group repeats face {duplicate}"
                    ));
                }
            }
            named_groups.push(NamedFaceGroup {
                name,
                faces: group_faces,
            });
            cursor.expect("]}")?;
            match cursor.peek() {
                Some(b',') => cursor.expect(",")?,
                Some(b']') => break,
                _ => {
                    return Err(cursor.problem("expected `,` or `]` after import named group"));
                }
            }
        }
    }
    cursor.expect("]")?;
    import_ir_duplicate_checkpoint(
        cursor,
        work,
        source_index,
        duplicate_units,
        "before named-group name-set allocation",
    )?;
    let mut seen_names = SolveEvidenceSet::default();
    let reserve = seen_names.try_reserve(named_groups.len());
    import_ir_duplicate_checkpoint(
        cursor,
        work,
        source_index,
        duplicate_units,
        "after named-group name-set allocation",
    )?;
    reserve
        .map_err(|_| "import IR named-group name duplicate-set allocation refused".to_string())?;
    for group in &named_groups {
        import_ir_duplicate_checkpoint(
            cursor,
            work,
            source_index,
            duplicate_units,
            "before named-group name duplicate item",
        )?;
        let mut key = String::new();
        let key_reserve = key.try_reserve_exact(group.name.len());
        import_ir_duplicate_checkpoint(
            cursor,
            work,
            source_index,
            duplicate_units,
            "after named-group name-key allocation",
        )?;
        key_reserve
            .map_err(|_| "import IR named-group duplicate-key allocation refused".to_string())?;
        key.push_str(&group.name);
        let inserted = seen_names.insert(key);
        let name_bytes = u64::try_from(group.name.len())
            .map_err(|_| "import IR named-group name length is outside u64".to_string())?;
        duplicate_units = duplicate_units.checked_add(name_bytes).ok_or_else(|| {
            "import IR named-group duplicate-work count overflowed u64".to_string()
        })?;
        import_ir_duplicate_checkpoint(
            cursor,
            work,
            source_index,
            duplicate_units,
            "after named-group name duplicate item",
        )?;
        if !inserted {
            return Err(format!(
                "import IR source {source_index} repeats named group `{}`",
                group.name
            ));
        }
    }
    Ok(named_groups)
}

fn parse_geometry_import_summary(
    text: &str,
    spec: &ProjectSpec,
    project_hash: ContentHash,
    work: EvidenceWork<'_>,
) -> Result<Vec<VerifiedImport>, ImportSummaryError> {
    let mut cursor =
        JsonCursor::with_work(text, work, SolveEvidencePhase::ImportSummaryParse, None);
    let result = parse_geometry_import_summary_cursor(&mut cursor, spec, project_hash, work);
    let final_poll = cursor.checkpoint_current("after import-summary parsing");
    if let Some(error) = cursor.work_exceeded {
        Err(ImportSummaryError::WorkEnvelope(error))
    } else if cursor.cancellation_observed() {
        Err(ImportSummaryError::Cancelled)
    } else {
        final_poll.map_err(ImportSummaryError::Invalid)?;
        result.map_err(ImportSummaryError::Invalid)
    }
}

fn parse_geometry_import_summary_cursor(
    cursor: &mut JsonCursor<'_>,
    spec: &ProjectSpec,
    project_hash: ContentHash,
    work: EvidenceWork<'_>,
) -> Result<Vec<VerifiedImport>, String> {
    cursor.expect("{\"schema\":")?;
    let schema = cursor.parse_string()?;
    if schema != IMPORT_SUMMARY_SCHEMA {
        return Err(format!(
            "summary schema is `{schema}`, not `{IMPORT_SUMMARY_SCHEMA}`"
        ));
    }
    cursor.expect(",\"project_hash\":")?;
    let retained_project = cursor.parse_string()?;
    if retained_project != project_hash.to_hex() {
        return Err(format!(
            "summary project hash `{retained_project}` does not match `{}`",
            project_hash.to_hex()
        ));
    }
    cursor.expect(",\"artifacts\":[")?;
    let mut entries = Vec::new();
    if cursor.peek() != Some(b']') {
        loop {
            entries.push(parse_geometry_import_entry(cursor, project_hash)?);
            match cursor.peek() {
                Some(b',') => cursor.expect(",")?,
                Some(b']') => break,
                _ => return Err(cursor.problem("expected `,` or `]` after import artifact")),
            }
        }
    }
    cursor.expect("]")?;
    cursor.expect(",\"assignment_table\":")?;
    let _assignment_table = cursor.parse_string()?;
    cursor.expect(",\"authority\":")?;
    let authority = cursor.parse_string()?;
    if authority != IMPORT_SUMMARY_AUTHORITY {
        return Err(format!(
            "summary authority is `{authority}`, not `{IMPORT_SUMMARY_AUTHORITY}`"
        ));
    }
    cursor.expect(",\"no_claim\":")?;
    let no_claim = cursor.parse_string()?;
    if no_claim != IMPORT_SUMMARY_NO_CLAIM {
        return Err("summary no-claim boundary does not match the versioned writer".to_string());
    }
    cursor.expect("}")?;
    cursor.finish()?;

    let geometry = spec.geometry.as_deref().unwrap_or(&[]);
    if entries.len() != geometry.len() {
        return Err(format!(
            "summary carries {} artifacts but the project declares {}",
            entries.len(),
            geometry.len()
        ));
    }
    for (index, (entry, artifact)) in entries.iter().zip(geometry).enumerate() {
        let expected_identity = match geometry_source_identity_controlled(artifact, work, index) {
            Ok(identity) => identity,
            Err(EvidenceCompareError::Cancelled) => {
                cursor.cancelled = true;
                return Err("project source-identity derivation stopped".to_string());
            }
            Err(EvidenceCompareError::WorkEnvelope(error)) => {
                cursor.work_exceeded = Some(error);
                return Err(
                    "project source-identity derivation exceeded the work envelope".to_string(),
                );
            }
        };
        if entry.role != artifact.role || entry.source_identity != expected_identity {
            return Err(format!(
                "summary artifact {index} does not match project role `{}` and source identity `{expected_identity}`",
                artifact.role
            ));
        }
    }
    Ok(entries)
}

fn parse_geometry_import_entry(
    cursor: &mut JsonCursor<'_>,
    project_hash: ContentHash,
) -> Result<VerifiedImport, String> {
    cursor.expect("{\"role\":")?;
    let role = cursor.parse_string()?;
    require_solve_evidence_label(
        &role,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES,
        "summary artifact role",
    )?;
    cursor.expect(",\"source_label\":")?;
    let source_label = cursor.parse_string()?;
    require_solve_evidence_label(
        &source_label,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES,
        "summary source label",
    )?;
    if source_label.is_empty() || source_label.chars().any(char::is_control) {
        return Err("summary source label violates the import writer bound".to_string());
    }
    cursor.expect(",\"source_label_authority\":")?;
    let source_label_authority = cursor.parse_string()?;
    if source_label_authority != IMPORT_SOURCE_LABEL_AUTHORITY {
        return Err("summary source-label authority is not caller-reported".to_string());
    }
    cursor.expect(",\"source_identity\":")?;
    let source_identity = cursor.parse_string()?;
    require_solve_evidence_label(
        &source_identity,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES,
        "summary source identity",
    )?;
    cursor.expect(",\"raw_source\":")?;
    let raw_source = parse_hash_string(cursor, "raw_source")?;
    cursor.expect(",\"promotion_receipt\":")?;
    let promotion_receipt = parse_hash_string(cursor, "promotion_receipt")?;
    cursor.expect(",\"promoted_mesh\":")?;
    let promoted_mesh = parse_hash_string(cursor, "promoted_mesh")?;
    cursor.expect(",\"assignment_report\":")?;
    let assignment_report = parse_hash_string(cursor, "assignment_report")?;
    cursor.expect(",\"import_record\":")?;
    let import_record = cursor.parse_string()?;
    let max_import_record_bytes = MAX_SOLVE_EVIDENCE_LABEL_BYTES
        .checked_add(65)
        .expect("solve label ceiling plus hash separator fits usize");
    if import_record.len() > max_import_record_bytes {
        return Err(format!(
            "summary import record is {} bytes above the solve composite-record ceiling {max_import_record_bytes}",
            import_record.len()
        ));
    }
    let expected_record = format!("{}:{source_identity}", project_hash.to_hex());
    if import_record != expected_record {
        return Err(format!(
            "summary import record `{import_record}` does not match `{expected_record}`"
        ));
    }
    cursor.expect("}")?;
    Ok(VerifiedImport {
        role,
        source_identity,
        raw_source,
        promotion_receipt,
        promoted_mesh,
        assignment_report,
    })
}

fn parse_import_verify_receipt(
    text: &str,
    run: SolveRunId,
    project_hash: ContentHash,
    work: EvidenceWork<'_>,
) -> Result<(i64, Vec<VerifiedImport>), ImportSummaryError> {
    let mut cursor = JsonCursor::with_work(
        text,
        work,
        SolveEvidencePhase::ResumeStageReceiptParse,
        None,
    );
    let result = parse_import_verify_receipt_cursor(&mut cursor, run, project_hash);
    let final_poll = cursor.checkpoint_current("after stage-receipt parsing");
    if cursor.cancellation_observed() {
        Err(ImportSummaryError::Cancelled)
    } else {
        final_poll.map_err(ImportSummaryError::Invalid)?;
        result.map_err(ImportSummaryError::Invalid)
    }
}

fn parse_import_verify_receipt_cursor(
    cursor: &mut JsonCursor<'_>,
    run: SolveRunId,
    project_hash: ContentHash,
) -> Result<(i64, Vec<VerifiedImport>), String> {
    cursor.expect("{\"schema\":")?;
    let schema = cursor.parse_string()?;
    if schema != IMPORT_VERIFY_RECEIPT_SCHEMA {
        return Err(format!(
            "receipt schema is `{schema}`, not `{IMPORT_VERIFY_RECEIPT_SCHEMA}`"
        ));
    }
    cursor.expect(",\"run\":")?;
    let retained_run = cursor.parse_string()?;
    if retained_run != run.to_hex() {
        return Err(format!(
            "receipt run `{retained_run}` does not match `{}`",
            run.to_hex()
        ));
    }
    cursor.expect(",\"project_hash\":")?;
    let retained_project = cursor.parse_string()?;
    if retained_project != project_hash.to_hex() {
        return Err(format!(
            "receipt project `{retained_project}` does not match `{}`",
            project_hash.to_hex()
        ));
    }
    cursor.expect(",\"import_op\":")?;
    let import_op = cursor.parse_i64()?;
    if import_op <= 0 {
        return Err("receipt import operation id is not positive".to_string());
    }
    cursor.expect(",\"verified\":[")?;
    let mut entries = Vec::new();
    if cursor.peek() != Some(b']') {
        loop {
            entries.push(parse_verified_import_entry(cursor)?);
            match cursor.peek() {
                Some(b',') => cursor.expect(",")?,
                Some(b']') => break,
                _ => return Err(cursor.problem("expected `,` or `]` after verified import")),
            }
        }
    }
    if entries.is_empty() {
        return Err("receipt verified-import array is empty".to_string());
    }
    cursor.expect("]")?;
    cursor.expect(",\"authority\":")?;
    let authority = cursor.parse_string()?;
    if authority != IMPORT_VERIFY_AUTHORITY {
        return Err("receipt authority does not match the versioned writer".to_string());
    }
    cursor.expect(",\"no_claim\":")?;
    let no_claim = cursor.parse_string()?;
    if no_claim != IMPORT_VERIFY_NO_CLAIM {
        return Err("receipt no-claim boundary does not match the versioned writer".to_string());
    }
    cursor.expect("}")?;
    cursor.finish()?;
    Ok((import_op, entries))
}

fn parse_verified_import_entry(cursor: &mut JsonCursor<'_>) -> Result<VerifiedImport, String> {
    cursor.expect("{\"role\":")?;
    let role = cursor.parse_string()?;
    require_solve_evidence_label(
        &role,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES,
        "stage-receipt artifact role",
    )?;
    cursor.expect(",\"source_identity\":")?;
    let source_identity = cursor.parse_string()?;
    require_solve_evidence_label(
        &source_identity,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES,
        "stage-receipt source identity",
    )?;
    cursor.expect(",\"raw_source\":")?;
    let raw_source = parse_hash_string(cursor, "raw_source")?;
    cursor.expect(",\"promotion_receipt\":")?;
    let promotion_receipt = parse_hash_string(cursor, "promotion_receipt")?;
    cursor.expect(",\"promoted_mesh\":")?;
    let promoted_mesh = parse_hash_string(cursor, "promoted_mesh")?;
    cursor.expect(",\"assignment_report\":")?;
    let assignment_report = parse_hash_string(cursor, "assignment_report")?;
    cursor.expect("}")?;
    Ok(VerifiedImport {
        role,
        source_identity,
        raw_source,
        promotion_receipt,
        promoted_mesh,
        assignment_report,
    })
}

pub(crate) fn parse_hash_string(
    cursor: &mut JsonCursor<'_>,
    field: &str,
) -> Result<ContentHash, String> {
    let value = cursor.parse_string()?;
    let hash = ContentHash::from_hex(&value)
        .ok_or_else(|| format!("field `{field}` is not a 64-hex content hash"))?;
    if value != hash.to_hex() {
        return Err(format!(
            "field `{field}` is not the canonical lowercase hash spelling"
        ));
    }
    Ok(hash)
}

pub(crate) struct JsonCursor<'a> {
    input: &'a str,
    pos: usize,
    poll: Option<JsonPoll<'a>>,
    cancelled: bool,
    work_exceeded: Option<InvocationWorkExceeded>,
}

struct JsonPoll<'a> {
    work: EvidenceWork<'a>,
    phase: SolveEvidencePhase,
    source_index: Option<usize>,
    next_boundary: u64,
}

impl<'a> JsonCursor<'a> {
    pub(crate) fn new(input: &'a str) -> Self {
        Self {
            input,
            pos: 0,
            poll: None,
            cancelled: false,
            work_exceeded: None,
        }
    }

    fn with_work(
        input: &'a str,
        work: EvidenceWork<'a>,
        phase: SolveEvidencePhase,
        source_index: Option<usize>,
    ) -> Self {
        let cancelled = work.checkpoint(phase, source_index, 0).is_err();
        Self {
            input,
            pos: 0,
            poll: Some(JsonPoll {
                work,
                phase,
                source_index,
                next_boundary: u64::try_from(EVIDENCE_POLL_BYTES).expect("stride fits u64"),
            }),
            cancelled,
            work_exceeded: None,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.input.as_bytes().get(self.pos).copied()
    }

    fn problem(&self, what: &str) -> String {
        format!("{what} at byte {}", self.pos)
    }

    pub(crate) fn expect(&mut self, expected: &str) -> Result<(), String> {
        if self.cancelled {
            return Err("solve evidence parsing stopped at phase entry".to_string());
        }
        if self.input[self.pos..].starts_with(expected) {
            self.advance(expected.len())
        } else {
            Err(self.problem(&format!("expected `{expected}`")))
        }
    }

    pub(crate) fn finish(&mut self) -> Result<(), String> {
        if self.cancelled {
            return Err("solve evidence parsing stopped at phase entry".to_string());
        }
        if self.pos == self.input.len() {
            self.poll_completion()?;
            Ok(())
        } else {
            Err(self.problem("trailing bytes after complete JSON value"))
        }
    }

    fn cancellation_observed(&self) -> bool {
        self.cancelled
    }

    fn checkpoint_current(&mut self, context: &str) -> Result<(), String> {
        if self.cancelled {
            return Err(format!("solve evidence parsing stopped {context}"));
        }
        let Some(poll) = &self.poll else {
            return Ok(());
        };
        let units =
            u64::try_from(self.pos).map_err(|_| "JSON cursor is outside u64".to_string())?;
        if poll
            .work
            .checkpoint(poll.phase, poll.source_index, units)
            .is_err()
        {
            self.cancelled = true;
            Err(format!("solve evidence parsing stopped {context}"))
        } else {
            Ok(())
        }
    }

    fn advance(&mut self, bytes: usize) -> Result<(), String> {
        if self.cancelled {
            return Err("solve evidence parsing stopped at phase entry".to_string());
        }
        let end = self
            .pos
            .checked_add(bytes)
            .ok_or_else(|| self.problem("JSON cursor offset overflow"))?;
        if end > self.input.len() {
            return Err(self.problem("JSON cursor advanced past input"));
        }
        if let Some(poll) = &mut self.poll {
            let end_units =
                u64::try_from(end).map_err(|_| "JSON cursor is outside u64".to_string())?;
            while poll.next_boundary <= end_units {
                if poll
                    .work
                    .checkpoint(poll.phase, poll.source_index, poll.next_boundary)
                    .is_err()
                {
                    self.cancelled = true;
                    return Err("solve evidence parsing stopped at a fixed checkpoint".to_string());
                }
                poll.next_boundary = poll
                    .next_boundary
                    .saturating_add(u64::try_from(EVIDENCE_POLL_BYTES).expect("stride fits u64"));
            }
            self.pos = end;
            if poll.work.plan.is_some()
                && poll
                    .work
                    .checkpoint(poll.phase, poll.source_index, end_units)
                    .is_err()
            {
                self.cancelled = true;
                return Err("solve evidence parsing stopped at a planned checkpoint".to_string());
            }
            return Ok(());
        }
        self.pos = end;
        Ok(())
    }

    fn poll_completion(&mut self) -> Result<(), String> {
        self.checkpoint_current("at completion")
    }

    pub(crate) fn parse_string(&mut self) -> Result<String, String> {
        self.expect("\"")?;
        let mut value = String::new();
        loop {
            let character = self.input[self.pos..]
                .chars()
                .next()
                .ok_or_else(|| self.problem("unterminated JSON string"))?;
            self.advance(character.len_utf8())?;
            match character {
                '"' => return Ok(value),
                '\\' => {
                    let escape = self.input[self.pos..]
                        .chars()
                        .next()
                        .ok_or_else(|| self.problem("unterminated JSON escape"))?;
                    self.advance(escape.len_utf8())?;
                    match escape {
                        '"' => value.push('"'),
                        '\\' => value.push('\\'),
                        'n' => value.push('\n'),
                        'r' => value.push('\r'),
                        't' => value.push('\t'),
                        'u' => {
                            let scalar = self.parse_hex_quad()?;
                            if scalar > 0x1f || matches!(scalar, 0x09 | 0x0a | 0x0d) {
                                return Err(self.problem(
                                    "non-canonical Unicode escape; writer emits raw scalars or named whitespace escapes",
                                ));
                            }
                            value.push(
                                char::from_u32(u32::from(scalar))
                                    .expect("control code is a valid Unicode scalar"),
                            );
                        }
                        _ => return Err(self.problem("non-canonical JSON escape")),
                    }
                }
                character if character <= '\u{1f}' => {
                    return Err(self.problem("unescaped control character in JSON string"));
                }
                character => value.push(character),
            }
        }
    }

    fn parse_hex_quad(&mut self) -> Result<u16, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| self.problem("Unicode escape offset overflow"))?;
        let digits = self
            .input
            .get(self.pos..end)
            .ok_or_else(|| self.problem("short Unicode escape"))?;
        if !digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(self.problem("non-lowercase-hex Unicode escape"));
        }
        let value =
            u16::from_str_radix(digits, 16).map_err(|_| self.problem("invalid Unicode escape"))?;
        self.advance(4)?;
        Ok(value)
    }

    fn parse_i64(&mut self) -> Result<i64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.advance(1)?;
        }
        match self.peek() {
            Some(b'0') => {
                self.advance(1)?;
                if self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    return Err(self.problem("leading zero in JSON integer"));
                }
            }
            Some(b'1'..=b'9') => {
                self.advance(1)?;
                while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    self.advance(1)?;
                }
            }
            _ => return Err(self.problem("expected JSON integer")),
        }
        let spelling = &self.input[start..self.pos];
        if spelling.len() > MAX_JSON_INTEGER_BYTES {
            return Err(self.problem("JSON integer exceeds the canonical i64 width"));
        }
        spelling
            .parse::<i64>()
            .map_err(|_| self.problem("JSON integer is outside i64"))
    }

    pub(crate) fn parse_u64(&mut self) -> Result<u64, String> {
        let start = self.pos;
        match self.peek() {
            Some(b'0') => {
                self.advance(1)?;
                if self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    return Err(self.problem("leading zero in JSON unsigned integer"));
                }
            }
            Some(b'1'..=b'9') => {
                self.advance(1)?;
                while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    self.advance(1)?;
                }
            }
            _ => return Err(self.problem("expected JSON unsigned integer")),
        }
        let spelling = &self.input[start..self.pos];
        if spelling.len() > MAX_JSON_INTEGER_BYTES {
            return Err(self.problem("JSON unsigned integer exceeds the canonical u64 width"));
        }
        spelling
            .parse::<u64>()
            .map_err(|_| self.problem("JSON unsigned integer is outside u64"))
    }

    fn parse_usize(&mut self) -> Result<usize, String> {
        let value = self.parse_u64()?;
        usize::try_from(value).map_err(|_| self.problem("JSON unsigned integer is outside usize"))
    }

    fn parse_canonical_finite_f64(&mut self) -> Result<f64, String> {
        let start = self.pos;
        self.skip_number()?;
        let spelling = &self.input[start..self.pos];
        if spelling.len() > MAX_CANONICAL_F64_BYTES {
            return Err(self.problem("JSON number exceeds the canonical finite-f64 width"));
        }
        let value = spelling
            .parse::<f64>()
            .map_err(|_| self.problem("JSON number is outside f64"))?;
        if !value.is_finite() {
            return Err(self.problem("JSON number is not finite"));
        }
        if value.to_string() != spelling {
            return Err(self.problem("JSON number is not the canonical Rust writer spelling"));
        }
        Ok(value)
    }

    fn take_value(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        self.skip_value(0)?;
        Ok(&self.input[start..self.pos])
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err(self.problem("JSON nesting exceeds 64"));
        }
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.advance(1)?;
                if self.peek() == Some(b'}') {
                    self.advance(1)?;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(":")?;
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.advance(1)?,
                        Some(b'}') => {
                            self.advance(1)?;
                            return Ok(());
                        }
                        _ => return Err(self.problem("expected `,` or `}` in JSON object")),
                    }
                }
            }
            Some(b'[') => {
                self.advance(1)?;
                if self.peek() == Some(b']') {
                    self.advance(1)?;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.advance(1)?,
                        Some(b']') => {
                            self.advance(1)?;
                            return Ok(());
                        }
                        _ => return Err(self.problem("expected `,` or `]` in JSON array")),
                    }
                }
            }
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            Some(b't') => self.expect("true"),
            Some(b'f') => self.expect("false"),
            Some(b'n') => self.expect("null"),
            _ => Err(self.problem("expected JSON value")),
        }
    }

    fn skip_number(&mut self) -> Result<(), String> {
        if self.peek() == Some(b'-') {
            self.advance(1)?;
        }
        match self.peek() {
            Some(b'0') => {
                self.advance(1)?;
                if self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    return Err(self.problem("leading zero in JSON number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.advance(1)?;
                while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                    self.advance(1)?;
                }
            }
            _ => return Err(self.problem("invalid JSON number")),
        }
        if self.peek() == Some(b'.') {
            self.advance(1)?;
            let fraction_start = self.pos;
            while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                self.advance(1)?;
            }
            if self.pos == fraction_start {
                return Err(self.problem("empty JSON number fraction"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.advance(1)?;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance(1)?;
            }
            let exponent_start = self.pos;
            while self.peek().is_some_and(|byte| byte.is_ascii_digit()) {
                self.advance(1)?;
            }
            if self.pos == exponent_start {
                return Err(self.problem("empty JSON number exponent"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn opposite_film_errors_can_move_an_equilibrium_when_common_scaling_cannot() {
        // Two equal conductances join a small body to reservoirs at 300 and
        // 350 K. Uniform scaling always predicts 325 K. The mixed corners
        // of two 10% errors move the equilibrium by 2.5 K either way.
        let films = [("cold", 0.1), ("hot", 0.1)];
        let choices = super::film_corners(None, &films).unwrap();
        assert_eq!(choices.len(), 4);
        let mut temperatures = Vec::new();
        for (_, corner) in choices {
            assert_eq!(corner.cards, 1.0);
            let (a, b) = (corner.targets[0].1, corner.targets[1].1);
            temperatures.push((300.0 * a + 350.0 * b) / (a + b));
        }
        temperatures.sort_by(f64::total_cmp);
        for (t, expected) in temperatures.iter().zip([322.5, 325.0, 325.0, 327.5]) {
            assert!((t - expected).abs() < 1e-10);
        }
        let varied = super::film_corners(Some(0.3), &[("x", 0.1), ("y", 0.2)]).unwrap();
        assert_eq!(varied.len(), 8);
        assert_eq!(varied[0].1.targets, [("x", 0.9), ("y", 0.8)]);
        assert_eq!(varied[0].1.cards, 0.7);
        assert!(super::film_corners(Some(0.3), &[("x", 0.1), ("y", 0.2), ("z", 0.1)]).is_err());
    }

    #[test]
    fn g0_surface_power_uses_physical_area_and_preserves_assignment_identity() {
        use std::collections::{BTreeMap, BTreeSet};

        use fs_conduction::{ConductionMesh, ScalarField, ThermalBc};
        use fs_exec::{Budget, Cx, ExecMode, StreamKey};
        use fs_rep_mesh::TetComplex;

        let gate = CancelGate::new_clock_free();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 7,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let positions = vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];
            let triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
            let regions = vec![fs_mesh::RegionSpec {
                id: fs_mesh::RegionId(1),
                kind: fs_mesh::RegionKind::Solid,
                seed: [0.1, 0.1, 0.1],
                triangles: triangles.clone(),
            }];
            let audited = fs_mesh::volumetricize(
                fs_mesh::UnverifiedPlc::new(positions, regions.clone()),
                fs_mesh::VolumetricPolicy::fixture_default("m"),
                &cx,
            )
            .unwrap();
            let labeled = audited.labeled();
            let labels: Vec<u32> = labeled.region_of_tet().iter().map(|id| id.0).collect();
            let mesh = ConductionMesh::new_region_owned(
                TetComplex::from_tets(labeled.positions().len(), labeled.tets().to_vec()),
                labeled.positions().to_vec(),
                &labels,
            )
            .unwrap();
            let surfaces = BTreeMap::from([
                (
                    "heater".to_string(),
                    super::AssignmentSurface {
                        triangles: vec![triangles[0]],
                        enclosed_volume: None,
                    },
                ),
                (
                    "flux".to_string(),
                    super::AssignmentSurface {
                        triangles: vec![triangles[1]],
                        enclosed_volume: None,
                    },
                ),
            ]);
            let setup = fs_project::ConductionSetup {
                regions: Vec::new(),
                boundaries: vec![fs_project::spec::ThermalBoundary {
                    target: "flux".to_string(),
                    condition: fs_project::ThermalBoundaryCondition::HeatFlux {
                        outward_flux: fs_qty::QtyAny::new(2.0, fs_project::spec::dims::HEAT_FLUX),
                    },
                }],
                coefficient_errors: Vec::new(),
                adiabatic_remainder: true,
                radiation: None,
                enclosure_radiation: None,
                transient: None,
            };
            let heat = super::SurfaceHeat {
                names: BTreeSet::from(["heater".to_string(), "flux".to_string()]),
                watts: BTreeMap::from([("heater".to_string(), 7.0)]),
            };
            let lower = |physical_mesh: &ConductionMesh| {
                super::conduction_boundary(
                    &setup,
                    &mesh,
                    physical_mesh,
                    labeled,
                    &surfaces,
                    &regions,
                    &BTreeSet::new(),
                    &BTreeMap::new(),
                    &heat,
                )
                .unwrap()
            };
            let nominal = lower(&mesh);
            for scale in [0.75, 1.0, 1.25] {
                let physical = ConductionMesh::new(
                    mesh.complex().clone(),
                    mesh.positions()
                        .iter()
                        .map(|p| p.map(|x| scale * x))
                        .collect(),
                )
                .unwrap();
                let lowered = lower(&physical);
                assert_eq!(lowered.surface_slots, nominal.surface_slots);
                assert_eq!(
                    lowered.boundary.region_names(),
                    nominal.boundary.region_names()
                );
                let mut heater_outward_w = 0.0;
                let mut prescribed_outward_w = 0.0;
                for (slot, face) in physical.boundary().iter().enumerate() {
                    let Some(region) = lowered.boundary.region_for(slot) else {
                        continue;
                    };
                    let Some(ThermalBc::Neumann {
                        outward_flux: ScalarField::Uniform(flux),
                    }) = lowered.boundary.condition_for(slot)
                    else {
                        panic!("both authored surface laws are uniform Neumann rows")
                    };
                    match lowered.boundary.region_names()[region].as_str() {
                        "heater" => heater_outward_w += *flux * face.area,
                        "flux" => {
                            assert_eq!(*flux, 2.0, "prescribed flux keeps its W/m² value");
                            prescribed_outward_w += *flux * face.area;
                        }
                        _ => panic!("lowering invented a boundary region"),
                    }
                }
                assert!(
                    (heater_outward_w + 7.0).abs() < 1e-12,
                    "declared watts must survive changed surface area: {heater_outward_w}"
                );
                assert!(
                    (prescribed_outward_w - scale * scale).abs() < 1e-12,
                    "prescribed density must integrate over the physical half-unit face"
                );
                for target in ["heater", "flux"] {
                    assert!((lowered.target_area_m2[target] - 0.5 * scale * scale).abs() < 1e-12);
                }
            }
        });
    }

    #[test]
    fn envelope_vertices_move_inlet_reference_and_radiative_reservoirs_together() {
        let source = include_str!("../../../data/reference-project/cooling-radiation.fsim");
        let spec = fs_project::parse_sexpr_migrating(source)
            .expect("radiation reference")
            .decoded
            .spec;
        let moved = super::with_inlet_temperature(&spec, 313.15);
        let setup = moved
            .cooling
            .as_ref()
            .and_then(|c| c.conduction.as_ref())
            .expect("conduction");
        let mut fluid_rows = 0;
        for boundary in &setup.boundaries {
            match &boundary.condition {
                fs_project::spec::ThermalBoundaryCondition::Convection {
                    reference_temperature,
                    ..
                } => {
                    fluid_rows += 1;
                    assert_eq!(reference_temperature.value, 313.15);
                }
                fs_project::spec::ThermalBoundaryCondition::AirflowConvection {
                    inlet_temperature,
                    ..
                } => {
                    fluid_rows += 1;
                    assert_eq!(inlet_temperature.value, 313.15);
                }
                _ => {}
            }
        }
        assert!(fluid_rows > 0, "the fixture declares a fluid boundary");
        let surfaces = &setup
            .radiation
            .as_ref()
            .expect("declared radiation")
            .surfaces;
        assert!(!surfaces.is_empty());
        assert!(
            surfaces
                .iter()
                .all(|surface| surface.reservoir_temperature.value == 293.15)
        );
        // The input project is untouched.
        let original = spec
            .cooling
            .as_ref()
            .and_then(|c| c.conduction.as_ref())
            .unwrap();
        assert!(
            original
                .radiation
                .as_ref()
                .unwrap()
                .surfaces
                .iter()
                .all(|surface| surface.reservoir_temperature.value == 293.15)
        );
    }
    use super::{
        CONDUCTION_MIN_DIHEDRAL_DEG, CandidateOpReadError, EVIDENCE_POLL_BYTES, EvidenceReadError,
        EvidenceUtf8Error, EvidenceWork, InvocationWorkExceeded, InvocationWorkLedger, JsonCursor,
        MAX_CANONICAL_F64_BYTES, MAX_CANONICAL_PLY_VERTEX_LINE_BYTES,
        MAX_SOLVE_EVIDENCE_LABEL_BYTES, MAX_SOLVE_INVOCATION_WORK_BYTES, OPERATION_READS,
        SolveCancellationPlan, SolveEvidencePhase, evidence_bytes_equal, evidence_utf8_string,
        interface_resolution_root, materialize_evidence_artifact, mesh_quality_refusal,
        parse_canonical_ply_face_line, parse_canonical_ply_vertex_line, preflight_canonical_ply,
        read_candidate_op, require_solve_evidence_label, settled, validate_named_group_face_ranges,
        verify_candidate_op_identity, verify_candidate_op_identity_once, verify_evidence_artifact,
    };
    use fs_exec::CancelGate;
    use fs_io::NamedFaceGroup;
    use fs_ledger::{Ledger, LedgerError, hash_bytes};
    use fs_project::{
        ConductionInterfaceResolution, ConductionSourceFace, ResolvedConductionInterfacePair,
    };

    #[test]
    fn adaptive_deadline_refuses_zero_and_negative_remaining_budget() {
        for seconds in [0.0, -1.0] {
            let refusal =
                super::adaptive_deadline(Some((std::time::Instant::now(), seconds))).unwrap_err();
            assert_eq!(refusal.code, "cli-solve-conduction-adaptive-wall-budget");
            assert!(refusal.fix.contains("unfinished conduction stage restarts"));
        }
        assert!(super::adaptive_deadline(None).is_ok());
        assert!(super::adaptive_deadline(Some((std::time::Instant::now(), 60.0))).is_ok());
    }

    #[test]
    fn interface_resolution_identity_length_frames_user_controlled_names() {
        let source = ConductionSourceFace {
            artifact: "mesh".to_string(),
            source_identity: "geometry:0123".to_string(),
            face: 7,
        };
        let resolution = |interface: &str, from_region: &str| ConductionInterfaceResolution {
            violations: Vec::new(),
            pairs: vec![ResolvedConductionInterfacePair {
                interface: interface.to_string(),
                from_region: from_region.to_string(),
                to_region: "sink".to_string(),
                from_boundary_slot: 1,
                to_boundary_slot: 2,
                from_source: source.clone(),
                to_source: source.clone(),
                interface_sources: vec![source.clone()],
            }],
            source_faces_indexed: 1,
        };
        let shifted_left = resolution("joint|hot", "cold");
        let shifted_right = resolution("joint", "hot|cold");

        assert_eq!(
            format!(
                "{}|{}|{}",
                shifted_left.pairs[0].interface,
                shifted_left.pairs[0].from_region,
                shifted_left.pairs[0].to_region
            ),
            format!(
                "{}|{}|{}",
                shifted_right.pairs[0].interface,
                shifted_right.pairs[0].from_region,
                shifted_right.pairs[0].to_region
            ),
            "the former delimiter-joined prefix collides for these distinct declarations"
        );
        assert_ne!(
            interface_resolution_root(&shifted_left),
            interface_resolution_root(&shifted_right),
            "length framing must keep the two semantic rows distinct"
        );
    }

    #[test]
    fn invocation_work_ledger_admits_exact_cap_and_refuses_plus_one_without_advancing() {
        let meter = InvocationWorkLedger::default();
        assert_eq!(
            meter
                .charge(MAX_SOLVE_INVOCATION_WORK_BYTES)
                .expect("the exact invocation-work cap is admitted"),
            MAX_SOLVE_INVOCATION_WORK_BYTES
        );
        let attempted = MAX_SOLVE_INVOCATION_WORK_BYTES
            .checked_add(1)
            .expect("1-GiB cap plus one fits u64");
        assert!(matches!(
            meter.charge(1),
            Err(InvocationWorkExceeded::CumulativeBytes {
                attempted: observed
            }) if observed == attempted
        ));
        assert_eq!(
            meter.used.get(),
            MAX_SOLVE_INVOCATION_WORK_BYTES,
            "a refused charge must not advance deterministic work accounting"
        );
        assert_eq!(
            meter.charge(0).expect("zero-byte retry remains admitted"),
            MAX_SOLVE_INVOCATION_WORK_BYTES
        );
    }

    #[test]
    fn utf8_copy_and_direct_comparison_charge_each_accepted_tile_once() {
        let gate = CancelGate::new_clock_free();
        let utf8_meter = InvocationWorkLedger::default();
        let decoded = evidence_utf8_string(
            b"abc",
            EvidenceWork::new(&gate, None, &utf8_meter),
            SolveEvidencePhase::ImportSummaryUtf8,
            None,
            "charged UTF-8",
        )
        .expect("valid UTF-8 is copied");
        assert_eq!(decoded, "abc");
        assert_eq!(utf8_meter.used.get(), 3);

        let compare_meter = InvocationWorkLedger::default();
        assert!(
            evidence_bytes_equal(
                b"abc",
                b"abc",
                EvidenceWork::new(&gate, None, &compare_meter),
                SolveEvidencePhase::ImportIrCanonicalCompare,
                None,
            )
            .expect("equal bytes compare")
        );
        assert_eq!(compare_meter.used.get(), 3);

        let invalid_meter = InvocationWorkLedger::default();
        assert!(matches!(
            evidence_utf8_string(
                &[0x80],
                EvidenceWork::new(&gate, None, &invalid_meter),
                SolveEvidencePhase::ImportSummaryUtf8,
                None,
                "invalid UTF-8",
            ),
            Err(EvidenceUtf8Error::Invalid(_))
        ));
        assert_eq!(
            invalid_meter.used.get(),
            0,
            "a rejected UTF-8 tile is not charged as accepted copy work"
        );
    }

    #[test]
    fn canonical_ply_finite_float_bound_covers_writer_extremes() {
        let smallest_subnormal = f64::from_bits(1);
        let cases = [
            ("maximum", f64::MAX, 309usize),
            ("minimum-positive", f64::MIN_POSITIVE, 326),
            ("smallest-subnormal", smallest_subnormal, 326),
            ("negative-smallest-subnormal", -smallest_subnormal, 327),
            ("negative-zero", -0.0, 2),
        ];
        for (label, value, expected_len) in cases {
            let spelling = value.to_string();
            assert_eq!(
                spelling.len(),
                expected_len,
                "{label} writer spelling changed"
            );
            assert!(
                spelling.len() <= MAX_CANONICAL_F64_BYTES,
                "{label} exceeds the solve finite-f64 token bound"
            );
            let line = format!("{spelling} {spelling} {spelling}");
            assert!(line.len() <= MAX_CANONICAL_PLY_VERTEX_LINE_BYTES);
            parse_canonical_ply_vertex_line(&line, true)
                .unwrap_or_else(|error| panic!("{label} writer line refused: {error}"));
        }
        parse_canonical_ply_face_line("3 0 1 2", 3, true).expect("canonical in-range triangle");
        assert!(
            parse_canonical_ply_face_line("3 00 1 2", 3, true)
                .expect_err("leading zero is not writer output")
                .contains("canonical u32")
        );
        assert!(
            parse_canonical_ply_face_line("3 0 1 3", 3, true)
                .expect_err("index equal to vertex count is out of range")
                .contains("outside")
        );
    }

    #[test]
    fn incremental_utf8_handles_boundaries_errors_empty_and_cancellation() {
        let gate = CancelGate::new_clock_free();
        let mut split_scalar = vec![b'a'; EVIDENCE_POLL_BYTES - 1];
        split_scalar.extend_from_slice("🦀z".as_bytes());
        let decoded = evidence_utf8_string(
            &split_scalar,
            EvidenceWork::unmetered(&gate, None),
            SolveEvidencePhase::ImportSummaryUtf8,
            None,
            "split scalar",
        )
        .expect("four-byte scalar crossing the tile boundary is valid");
        let mut expected = "a".repeat(EVIDENCE_POLL_BYTES - 1);
        expected.push_str("🦀z");
        assert_eq!(decoded, expected);

        let invalid_gate = CancelGate::new_clock_free();
        let mut invalid = vec![b'a'; EVIDENCE_POLL_BYTES];
        invalid.push(0x80);
        invalid.push(b'z');
        let error = evidence_utf8_string(
            &invalid,
            EvidenceWork::unmetered(&invalid_gate, None),
            SolveEvidencePhase::ImportSummaryUtf8,
            None,
            "invalid boundary",
        )
        .expect_err("a standalone continuation byte is invalid");
        assert!(
            matches!(
                &error,
                EvidenceUtf8Error::Invalid(problem)
                    if problem.contains(&format!("byte {EVIDENCE_POLL_BYTES}"))
            ),
            "{error:?}"
        );

        let empty_gate = CancelGate::new_clock_free();
        assert_eq!(
            evidence_utf8_string(
                b"",
                EvidenceWork::unmetered(&empty_gate, None),
                SolveEvidencePhase::ImportSummaryUtf8,
                None,
                "empty",
            )
            .expect("empty UTF-8"),
            ""
        );

        let cancel_gate = CancelGate::new_clock_free();
        let plan = SolveCancellationPlan::new(
            SolveEvidencePhase::ImportSummaryUtf8,
            None,
            EVIDENCE_POLL_BYTES as u64,
        );
        let cancelled = evidence_utf8_string(
            &vec![b'a'; EVIDENCE_POLL_BYTES + 1],
            EvidenceWork::unmetered(&cancel_gate, Some(&plan)),
            SolveEvidencePhase::ImportSummaryUtf8,
            None,
            "cancelled",
        );
        assert!(matches!(cancelled, Err(EvidenceUtf8Error::Cancelled)));
        assert!(plan.fired());

        let invalid_cancel_gate = CancelGate::new_clock_free();
        let invalid_plan =
            SolveCancellationPlan::new(SolveEvidencePhase::ImportSummaryUtf8, None, 1);
        let invalid_cancelled = evidence_utf8_string(
            &[0x80],
            EvidenceWork::unmetered(&invalid_cancel_gate, Some(&invalid_plan)),
            SolveEvidencePhase::ImportSummaryUtf8,
            None,
            "planned invalid",
        );
        assert!(matches!(
            invalid_cancelled,
            Err(EvidenceUtf8Error::Cancelled)
        ));
        assert!(invalid_plan.fired());
    }

    #[test]
    fn json_cursor_phase_entry_prioritizes_immediate_cancellation() {
        let malformed_gate = CancelGate::new_clock_free();
        malformed_gate.request();
        let mut malformed = JsonCursor::with_work(
            "!",
            EvidenceWork::unmetered(&malformed_gate, None),
            SolveEvidencePhase::ImportIrParse,
            None,
        );
        assert!(malformed.cancellation_observed());
        assert!(
            malformed
                .expect("{")
                .expect_err("requested gate stops before inspecting the first invalid byte")
                .contains("phase entry")
        );
        assert_eq!(malformed.pos, 0);

        let valid_gate = CancelGate::new_clock_free();
        valid_gate.request();
        let mut valid = JsonCursor::with_work(
            "{}",
            EvidenceWork::unmetered(&valid_gate, None),
            SolveEvidencePhase::ImportIrParse,
            None,
        );
        assert!(
            valid
                .expect("{")
                .expect_err("requested gate stops valid input at phase entry")
                .contains("phase entry")
        );
        assert_eq!(valid.pos, 0);

        let planned_gate = CancelGate::new_clock_free();
        let plan = SolveCancellationPlan::new(SolveEvidencePhase::ImportIrParse, None, 0);
        let planned = JsonCursor::with_work(
            "{}",
            EvidenceWork::unmetered(&planned_gate, Some(&plan)),
            SolveEvidencePhase::ImportIrParse,
            None,
        );
        assert!(plan.fired());
        assert!(planned.cancellation_observed());
        assert!(planned_gate.is_requested());

        let late_gate = CancelGate::new_clock_free();
        let mut late = JsonCursor::with_work(
            "{!",
            EvidenceWork::unmetered(&late_gate, None),
            SolveEvidencePhase::ImportIrParse,
            None,
        );
        late.expect("{").expect("first token");
        late_gate.request();
        let syntax = late.expect("\"schema\":");
        assert!(syntax.is_err(), "the next token is deliberately invalid");
        assert!(
            late.checkpoint_current("after deliberate syntax error")
                .is_err()
        );
        assert!(late.cancellation_observed());
    }

    /// A run in another terminal writes to the same ledger between two reads of one operation. It broke nothing.
    #[test]
    fn a_write_of_another_run_is_not_taken_for_damage() {
        let ledger = Ledger::open(":memory:").expect("ledger");
        let explicits = fs_ledger::FiveExplicits {
            seed: b"seed",
            versions: "{\"v\":1}",
            budget: "{\"b\":1}",
            capability: "{\"c\":1}",
        };
        let write = |ir: &str, at: i64| {
            let begun = ledger.begin_op(None, ir, &explicits, at);
            begun.expect("operation")
        };
        let gate = CancelGate::new_clock_free();
        let work = EvidenceWork::unmetered(&gate, None);
        let ours = write("{\"op\":\"ours\"}", 0);
        let mut read = read_candidate_op(&ledger, ours, work, 0)
            .ok()
            .flatten()
            .expect("our row");
        write("{\"op\":\"theirs\"}", 1);
        assert!(verify_candidate_op_identity_once(&ledger, &read, work, 0).is_err());
        assert!(verify_candidate_op_identity(&ledger, &read, work, 0).is_ok());
        // Another row than the one that was checked is still refused.
        read.row.ir.push(' ');
        assert!(matches!(
            verify_candidate_op_identity(&ledger, &read, work, 0),
            Err(CandidateOpReadError::Ledger(LedgerError::OpCorrupt { op, .. })) if op == ours
        ));
        // Whatever stays wrong is refused after the last read.
        let mut reads = 0;
        let broken = settled(|| -> Result<(), _> {
            reads += 1;
            let detail = String::new();
            Err(CandidateOpReadError::Ledger(LedgerError::OpCorrupt {
                op: ours,
                detail,
            }))
        });
        assert!(broken.is_err() && reads == OPERATION_READS);
    }

    #[test]
    fn evidence_reads_observe_phase_entry_before_empty_or_missing_dispatch() {
        let ledger = Ledger::open(":memory:").expect("ledger");
        let empty = ledger
            .put_artifact("empty-evidence", b"", None)
            .expect("empty artifact");
        let empty_gate = CancelGate::new_clock_free();
        let empty_plan = SolveCancellationPlan::new(SolveEvidencePhase::RawSourceRead, Some(0), 0);
        let empty_result = materialize_evidence_artifact(
            &ledger,
            EvidenceWork::unmetered(&empty_gate, Some(&empty_plan)),
            empty.hash,
            0,
            SolveEvidencePhase::RawSourceRead,
            Some(0),
        );
        assert!(matches!(empty_result, Err(EvidenceReadError::Cancelled)));
        assert!(empty_plan.fired());

        let missing_gate = CancelGate::new_clock_free();
        missing_gate.request();
        let missing = hash_bytes(b"missing-evidence-artifact");
        let missing_result = verify_evidence_artifact(
            &ledger,
            EvidenceWork::unmetered(&missing_gate, None),
            missing,
            1,
            SolveEvidencePhase::PromotionReceiptRead,
            Some(0),
        );
        assert!(matches!(missing_result, Err(EvidenceReadError::Cancelled)));
    }

    #[test]
    fn bounded_error_paths_poll_before_classifying_the_result() {
        let compare_gate = CancelGate::new_clock_free();
        let compare_plan =
            SolveCancellationPlan::new(SolveEvidencePhase::ResumeProjectCanonicalCompare, None, 1);
        let compared = evidence_bytes_equal(
            b"a",
            b"b",
            EvidenceWork::unmetered(&compare_gate, Some(&compare_plan)),
            SolveEvidencePhase::ResumeProjectCanonicalCompare,
            None,
        );
        assert!(compared.is_err(), "post-compare checkpoint wins");
        assert!(compare_plan.fired());

        let range_gate = CancelGate::new_clock_free();
        let range_plan =
            SolveCancellationPlan::new(SolveEvidencePhase::NamedGroupFaceRange, Some(0), 4);
        let groups = [NamedFaceGroup {
            name: "bounded-group".to_string(),
            faces: vec![4],
        }];
        let range = validate_named_group_face_ranges(
            &groups,
            4,
            EvidenceWork::unmetered(&range_gate, Some(&range_plan)),
            0,
        );
        assert!(matches!(range, Err(super::ImportSummaryError::Cancelled)));
        assert!(range_plan.fired());

        let preflight_gate = CancelGate::new_clock_free();
        let preflight_plan =
            SolveCancellationPlan::new(SolveEvidencePhase::PromotedMeshPreflight, Some(0), 3);
        let preflight = preflight_canonical_ply(
            b"bad",
            1,
            1,
            EvidenceWork::unmetered(&preflight_gate, Some(&preflight_plan)),
            0,
        );
        assert!(matches!(
            preflight,
            Err(super::ImportSummaryError::Cancelled)
        ));
        assert!(preflight_plan.fired());
    }

    #[test]
    fn solve_evidence_label_ceiling_is_explicit_at_the_boundary() {
        let exact = "l".repeat(MAX_SOLVE_EVIDENCE_LABEL_BYTES);
        require_solve_evidence_label(&exact, usize::MAX, "exact solve-label boundary fixture")
            .expect("exact 4-KiB label is admitted");
        let oversized = format!("{exact}x");
        assert!(
            require_solve_evidence_label(
                &oversized,
                usize::MAX,
                "oversized solve-label boundary fixture",
            )
            .expect_err("limit plus one is refused")
            .contains("solve label ceiling")
        );
    }

    #[test]
    fn qoi_region_trace_polls_during_vertex_compaction() {
        let element_count = 257;
        let element_regions = vec![7; element_count];
        let tets = (0..element_count)
            .map(|element| {
                let base = u32::try_from(element * 4).unwrap();
                [base, base + 1, base + 2, base + 3]
            })
            .collect::<Vec<_>>();
        let vertex_count = element_count * 4;
        let cancellation_boundary =
            u64::try_from(element_count + super::QOI_REGION_POLL_ITEMS).unwrap();
        let gate = CancelGate::new_clock_free();
        let plan = SolveCancellationPlan::new(
            SolveEvidencePhase::QoiExtraction,
            None,
            cancellation_boundary,
        );

        let traced = super::trace_qoi_region_vertices(
            &element_regions,
            &tets,
            vertex_count,
            7,
            EvidenceWork::unmetered(&gate, Some(&plan)),
        );

        assert_eq!(
            traced,
            Err(super::QoiRegionTraceError::Cancelled {
                completed_units: cancellation_boundary,
            })
        );
        assert!(plan.fired());
        assert!(gate.is_requested());
    }

    fn census(
        flat_tets: u32,
        min_dihedral_deg: f64,
        slivers_below_5deg: u32,
    ) -> fs_mesh::QualityCensus {
        fs_mesh::QualityCensus {
            tets: 700,
            vertices: 250,
            min_dihedral_deg,
            max_radius_edge: 12.0,
            slivers_below_5deg,
            flat_tets,
        }
    }

    #[test]
    fn mesh_quality_floor_refuses_flat_tets_and_sub_floor_dihedrals_only() {
        // A surviving flat tet refuses regardless of the angle statistics.
        let flat = mesh_quality_refusal(&census(1, 6.0, 0), false).expect("flat tet refuses");
        assert!(flat.0.contains("zero-volume"), "{}", flat.0);
        // Below the floor refuses and names the floor and the sliver count.
        let thin = mesh_quality_refusal(&census(0, 0.4, 3), false).expect("sub-floor refuses");
        assert!(
            thin.0
                .contains(&format!("{CONDUCTION_MIN_DIHEDRAL_DEG} deg floor")),
            "{}",
            thin.0
        );
        assert!(thin.0.contains("3 sliver(s)"), "{}", thin.0);
        // The measured fixture floor (6.1 deg) and a 1-5 deg sliver both solve:
        // slivers are disclosed, not refused.
        assert!(mesh_quality_refusal(&census(0, 6.084, 0), false).is_none());
        assert!(mesh_quality_refusal(&census(0, 2.5, 4), false).is_none());
        // Exactly the floor is admitted (the floor is a strict lower bound).
        assert!(mesh_quality_refusal(&census(0, CONDUCTION_MIN_DIHEDRAL_DEG, 0), false).is_none());
        // Refined meshes enforce the stricter >= 5 deg dihedral floor.
        assert!(mesh_quality_refusal(&census(0, 4.9, 0), true).is_some());
        assert!(mesh_quality_refusal(&census(0, 4.9, 0), false).is_none());
        // Radius-edge is disclosed, never refused: the measured heatsink
        // (ratio 45.0, smallest dihedral 7.26 deg) must reach the ladder.
        let mut refined_census = census(0, 7.26, 0);
        refined_census.max_radius_edge = 45.0028;
        assert!(mesh_quality_refusal(&refined_census, true).is_none());
        // ...but a refined mesh with a sub-floor dihedral still refuses
        // whatever its radius-edge ratio.
        refined_census.min_dihedral_deg = 4.0;
        refined_census.max_radius_edge = 1.1;
        assert!(mesh_quality_refusal(&refined_census, true).is_some());
    }

    /// Falsifier for the sealed-evidence export proof (B8a): the retained
    /// receipt bytes must re-hash to the hash the sealed driver state
    /// recorded; one changed byte after sealing refuses with the
    /// resume-identity code. Without this check an export would happily
    /// project a receipt somebody rewrote in place.
    #[test]
    fn sealed_receipt_proof_rehashes_the_retained_bytes() {
        let gate = CancelGate::new_clock_free();
        let invocation = super::InvocationWorkLedger::default();
        let work = super::EvidenceWork::new(&gate, None, &invocation);
        let run = super::SolveRunId::parse_hex(
            "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",
        )
        .expect("64-hex run id");
        let text = "{\"schema\":\"frankensim.cli.solve-conduction-receipt.v6\",\"value\":1}";
        let recorded = hash_bytes(text.as_bytes());
        super::require_sealed_receipt(run, super::SolveStage::Conduction, recorded, text, work, 4)
            .expect("the sealed bytes prove themselves");
        let tampered = "{\"schema\":\"frankensim.cli.solve-conduction-receipt.v6\",\"value\":2}";
        let refusal = super::require_sealed_receipt(
            run,
            super::SolveStage::Conduction,
            recorded,
            tampered,
            work,
            4,
        )
        .expect_err("one changed byte after sealing must refuse");
        assert_eq!(refusal.code, "cli-solve-resume-identity");
        assert!(refusal.what.contains("re-hashes to"), "{}", refusal.what);
        assert!(
            refusal.what.contains(&recorded.to_hex()),
            "{}",
            refusal.what
        );
    }

    /// A surface the solve heats past its emissivity card is refused with the
    /// card's own advice as the fix, once, and not with advice about solver
    /// settings; other refusals keep the general advice.
    #[test]
    fn a_radiation_refusal_gives_the_emissivity_cards_advice_as_its_fix() {
        let card_advice = "the emissivity claim holds only up to 333.15 K: use a card or claim measured to a higher temperature, or keep the ambient-radiation surface temperature at or below 333.15 K (for a surface the solve heats: more cooling or less heat)";
        let refusal = super::steady_solve_refusal(fs_conduction::ConductionError::Radiation {
            surface: "body".to_string(),
            what: "ambient-radiation surface temperature 338.0379694159909 K is outside the selected emissivity claim's retained validity [293.15, 333.15] K".to_string(),
            fix: card_advice.to_string(),
        });
        assert_eq!(refusal.code, "cli-solve-conduction-solve");
        assert_eq!(refusal.stage, Some(super::SolveStage::Conduction.name()));
        assert_eq!(refusal.fix, card_advice);
        assert!(
            refusal.what.contains("thermal radiation \"body\" refused"),
            "{}",
            refusal.what
        );
        assert!(
            refusal.what.contains("[293.15, 333.15] K"),
            "{}",
            refusal.what
        );
        assert!(
            !refusal.what.contains("fix:"),
            "the advice is printed once: {}",
            refusal.what
        );

        let other =
            super::steady_solve_refusal(fs_conduction::ConductionError::SingularPureNeumann);
        assert_eq!(other.code, "cli-solve-conduction-solve");
        assert!(other.fix.contains("solver tolerance"), "{}", other.fix);
    }
}
