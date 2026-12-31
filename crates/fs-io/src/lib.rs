//! fs-io (plan patch Rev J): import/export with QUARANTINE — the world
//! boundary. Real workflows ingest dirty geometry and emit useful
//! artifacts, but NO imported artifact becomes a trusted value without a
//! certification receipt: imports land as [`Quarantined`] and promote to
//! `Evidence` only after the repair suite + validity checks pass.
//! Parsers treat every byte as hostile: bounded resources, structured
//! rejection, never a panic.
//!
//! Layer: L2 (MORPH). Runtime deps: `std`, fs-rep-mesh (repair/validity),
//! fs-rep-sdf, fs-exec, fs-evidence, fs-geom, fs-obs, fs-math. PNG/EXR
//! export is fs-img's job (L5); ledger `imports` rows are written HELM-side
//! from the receipts this crate emits (L2 must not call L6).

pub mod asset_cache;
pub mod association;
pub mod cae_matrix;
pub mod catalog;
pub mod export;
pub mod gmsh;
pub mod inp_bdf;
pub mod mjcf;
pub mod mjcf_writer;
pub mod obj;
pub mod ply;
pub mod power_table;
pub mod quarantine;
pub mod representation;
pub mod selection;
pub mod skin;
pub mod step;
pub mod step_brep;
pub mod step_faceted;
pub mod step_faceted_export;
pub mod step_import;
pub mod stl;
pub mod supplier_corpus;
pub mod tabular_export;
pub mod urdf;
pub mod xml;

pub use asset_cache::{
    AssetCache, AssetCacheError, AssetPathError, CompiledAssetCache, CompiledFlexFcmCacheKey,
    CompiledMeshCacheKey, CompiledMeshEntry, DEFAULT_MAX_ZIP_ENTRIES, DEFAULT_MAX_ZIP_TOTAL_BYTES,
    MjzBundleAsset, MjzEntryError, MjzPackReceipt, ResolvedAssetPath, ZipReadError, ZipReadLimits,
    ZipWriteError, crc32_ieee, hash_asset_bytes, hash_mesh_vertices, pack_mjz_bundle,
    pack_stored_zip, package_roots_from_path_list,
    resolve_asset_uri, resolve_mjz_entry_xml, strip_asset_path_validated, unpack_stored_zip,
    validate_asset_subdir, validate_relative_asset_path,
};
pub use association::{
    AddedRegion, AssociationDecision, AssociationDrift, AssociationPolicy, AssociationReceipt,
    AssociationRefusal, AssociationReport, AssociationVerdict, MESH_ASSOCIATION_POLL_STRIDE,
    MESH_ASSOCIATION_SEMANTICS_VERSION, MigrationAction, RegionChange, RigidTransform3,
    SurfaceFingerprint, TopologySignature, associate_mesh_assignments,
};
pub use cae_matrix::{
    CAE_CAPABILITY_MATRIX, CaeCapabilityEntry, CaeDirection, CaeEvidenceClass, CaeQuarantineStatus,
};
pub use catalog::{
    CATALOG_CANCELLATION_POLL_STRIDE, CATALOG_CSV_PARSER_VERSION, CATALOG_JSON_PARSER_VERSION,
    CATALOG_READ_RECEIPT_VERSION, CATALOG_SCHEMA_VERSION, Catalog, CatalogCancellationEvidence,
    CatalogCsvLimits, CatalogFormat, CatalogInputIdentity, CatalogJsonLimits,
    CatalogProjectionLimits, CatalogRead, CatalogReadAuthority, CatalogReadCounters,
    CatalogReadLimits, CatalogReadReceipt, CatalogSchemaLimits, CatalogSchemaReceipt, ColumnKind,
    ColumnSpec, Schema, SchemaDefinitionRefusal,
};
pub use export::{export_3mf, export_glb, export_vtk};
pub use gmsh::{
    GmshElement, GmshElementType, GmshLimits, GmshMesh, GmshNode, GmshReceipt, parse_gmsh,
    parse_gmsh_bytes, parse_gmsh_bytes_with_limits, parse_gmsh_with_limits, write_gmsh_msh2,
};
pub use inp_bdf::{
    FeBoundaryCondition, FeElement, FeFrequencyStep, FeMaterial, FeMechanicalCondition, FeModel,
    FeNode, FeSection, FeTemperature, InpBdfReceipt, NASTRAN_ALL_ELEMENTS,
    NASTRAN_COORDINATE_SYSTEMS, NASTRAN_QUIET_CONTROL, NASTRAN_QUIET_PARAM, NASTRAN_ROTATION,
    parse_abaqus_inp, parse_nastran_bdf,
};
pub use quarantine::{
    CensusRefusal, IMPORT_CENSUS_SEMANTICS_VERSION, ImportCensusPolicy, ImportCensusReport,
    ImportDefect, ImportGeometryBudgetInput, ImportPromotionError, ImportPromotionPolicy,
    ImportPromotionReceipt, ImportReceipt, ImportRefusalThresholds, IntersectionCensusEvidence,
    IntersectionInspection, PromotedBodies, PromotionRefusal, Quarantined, census_with_policy,
    promote, promote_bodies, promote_with_policy,
};
pub use representation::{
    DeclaredLoop, FRAME_TOLERANCE, Frame, LengthUnit, MAX_DECLARED_LOOPS, MAX_PARTS, MatchedLoop,
    MaterialRef, PartMap, PartSelector, REPRESENTATION_SEMANTICS_VERSION, ReferenceState,
    Representation, RepresentationDeclaration, RepresentationReceipt, RepresentationRefusal,
    ThicknessField, admit_representation,
};
pub use selection::{
    AssignmentLimits, AssignmentReceipt, AssignmentRefusal, AssignmentReport, AssignmentRequest,
    AssignmentStats, HalfSpaceSide, MESH_ASSIGNMENT_POLL_STRIDE, MESH_ASSIGNMENT_SEMANTICS_VERSION,
    MeshSelector, NamedFaceGroup, ResolvedAssignment, resolve_mesh_assignments,
};
pub use obj::{ObjDocument, ObjExtendedDocument, ObjFaceVertex, ObjRegion, read_obj, read_obj_document, read_obj_extended, write_obj};
pub use skin::{
    SkinAsset, SkinBone, SkinLimits, parse_skn_bytes, parse_skn_bytes_with_limits, write_skn_bytes,
};
pub use step::{
    ParsedStep, STEP_SYNTAX_VERSION, StepDocument, StepEntity, StepHeader, StepInstance,
    StepLimits, StepProfileHint, StepStructureReceipt, StepValue, parse_step,
    parse_step_with_limits, write_step, write_step_with_limits,
};
pub use step_brep::{
    DecodedStepBrep, DraftUndercutReceipt, DrainabilityReceipt, ExportedStepBrep,
    ManufacturingCheckConfig, ManufacturingPredicateReceipt, MinThicknessReceipt,
    STEP_BREP_DECODER_VERSION, STEP_BREP_EXPORT_VERSION, STEP_BREP_MATERIALIZER_NAME,
    STEP_MANUFACTURING_RECEIPT_VERSION, STEP_NURBS_REFIT_VERSION, SdfRefitStrategy,
    SdfToStepExportConfig, SdfToStepExportOutcome, StepBSplineCurve, StepBSplineSurface,
    StepBrepCurve, StepBrepDecodeReceipt, StepBrepEdge, StepBrepExportConfig,
    StepBrepExportReceipt, StepBrepFace, StepBrepImportOutcome, StepBrepLimits, StepBrepLoop,
    StepBrepOrientedEdge, StepBrepProfile, StepBrepRefusal, StepBrepSolid, StepBrepSurface,
    StepBrepTessellation, StepBrepTessellationReceipt, StepBrepVertex, StepExportDeviationReceipt,
    StepLengthUnit, StepPlace, StepPlacedSolid, StepRoundTripReceipt, decode_step_brep,
    evaluate_manufacturing_predicates, export_step_brep, import_step_brep_to_sdf,
    refit_sdf_to_step_brep, soup_to_planar_step_brep, step_brep_import_converter_spec,
    step_brep_solids, step_nurbs_refit_export_converter_spec, tessellate_step_brep,
};
pub use step_faceted::{
    DecodedFacetedBrep, STEP_FACETED_DECODER_VERSION, STEP_FACETED_MATERIALIZER_NAME,
    StepFacetedImportOutcome, StepFacetedImportRefusal, StepFacetedLimits, StepFacetedProfile,
    StepFacetedReceipt, StepFacetedRefusal, decode_faceted_brep_with_limits, import_faceted_brep,
};
pub use step_faceted_export::{
    ExportedFacetedBrep, STEP_FACETED_EXPORT_VERSION, StepFacetedExportLimits,
    StepFacetedExportMetadata, StepFacetedExportReceipt, StepFacetedExportRefusal,
    export_decoded_faceted_brep, export_decoded_faceted_brep_with_limits,
};
pub use step_import::{
    MAX_STEP_ADAPTER_ID_BYTES, MAX_STEP_LOCALIZED_DEFECTS, MAX_STEP_TESSELLATION_TRIANGLES,
    MAX_STEP_TESSELLATION_VERTICES, MAX_STEP_TOPOLOGY_AUXILIARY_BYTES,
    STEP_IMPORT_SEMANTICS_VERSION, STEP_TESSELLATION_FINGERPRINT_DOMAIN, StepImportOutcome,
    StepImportReceipt, StepImportRefusal, StepMeshDefect, StepMeshDefectKind,
    StepTessellatorIdentity, import_step_tessellation,
};
pub use supplier_corpus::{
    AnnotationAgreement, CorpusAnnotationAuthority, CorpusExpectedFinding, CorpusExpectedOutcome,
    CorpusManifest, CorpusManifestError, CorpusObservation, CorpusQualityTier, CorpusRunError,
    CorpusScorecard, CorpusScorecardRow, CorpusSourceKind, CorpusVerdict, ImportScorecardMetrics,
    MINIMUM_RETAINED_SUPPLIER_CASES, SUPPLIER_CORPUS_MANIFEST_HEADER,
    SUPPLIER_CORPUS_MANIFEST_IDENTITY_DOMAIN, SUPPLIER_CORPUS_SEMANTICS_VERSION,
    SUPPLIER_CORPUS_SUMMARY_SEMANTICS_VERSION, SupplierCadFormat, SupplierCorpusCase,
    SupplierCorpusPolicy, parse_supplier_corpus_manifest, run_supplier_corpus,
};
pub use tabular_export::{
    TabularColumn, TabularData, TabularDataset, TabularReceipt, export_arrow_ipc_stream,
    export_tabular_csv,
};
pub use mjcf::{
    MjcfActuator, MjcfActuatorKind, MjcfActuatorTarget, MjcfAdhesionSide, MjcfAngleUnit,
    MjcfAssets, MjcfAttach, MjcfBody, MjcfCamera, MjcfCameraProjection, MjcfCompiler,
    MjcfContactExclude, MjcfContactPair, MjcfCustom, MjcfCustomNumeric, MjcfCustomText,
    MjcfCustomTuple, MjcfCustomTupleElement, MjcfDefaultClass, MjcfDocument, MjcfEquality,
    MjcfEqualityKind, MjcfError, MjcfFixedTendonJoint, MjcfFlexComp, MjcfFlexCompType,
    MjcfFlexContact, MjcfFlexDof, MjcfFlexEdge, MjcfFlexEdgeEquality, MjcfFlexElastic2d,
    MjcfFlexElasticity, MjcfFlexPin, MjcfFlexSelfCollide, MjcfGeom, MjcfGeomType, MjcfHfieldAsset,
    MjcfInertial, MjcfJoint, MjcfJointType, MjcfKeyframe, MjcfLight, MjcfLightType, MjcfLimited,
    MjcfMaterialAsset, MjcfMeshAsset, MjcfMeshInertia, MjcfOption, MjcfParseOptions,
    MjcfPluginInstance, MjcfPose, MjcfSensor, MjcfSensorKind, MjcfSite, MjcfSkin, MjcfSkinBone,
    MjcfSolRef, MjcfSpatialTendonNode, MjcfTendon, ElementKeyMap, MAX_SPEC_EDIT_HISTORY,
    MjcfTendonKind, MjcfTextureAsset, SpecEditSession, TransmissionKind, generate_builtin_mesh,
    lookup_mjcf_attribute_dims, parse_mjcf_bytes, parse_mjcf_str, parse_mjcf_str_with_options,
    sensor_output_dims,
};
pub use urdf::{
    AttributeDimensionRecord, ImportAuthority, ImportFormat, InertiaFromGeom,
    InferredInertiaRecord, ParseMode, RepairedInertiaRecord, ResolvedAssetRecord,
    RobotImportReceipt, UnsupportedElement, UrdfCalibration, UrdfCompiler, UrdfDocument, UrdfError,
    UrdfGeom, UrdfGeomRole, UrdfGeometry, UrdfInertial, UrdfJoint, UrdfJointDynamics,
    UrdfJointLimit, UrdfJointType, UrdfLink, UrdfMaterial, UrdfMeshAsset, UrdfMimic, UrdfOrigin,
    UrdfParseOptions, UrdfSafetyController, WeldedLinkRecord, parse_urdf_bytes, parse_urdf_str,
    parse_urdf_str_with_options, rpy_to_matrix_extrinsic_xyz, rpy_to_quat_extrinsic_xyz,
};
pub use xml::{
    DEFAULT_MAX_XML_ATTRIBUTES, DEFAULT_MAX_XML_BYTES, DEFAULT_MAX_XML_DEPTH,
    DEFAULT_MAX_XML_NODES, DEFAULT_MAX_XML_TEXT_BYTES, XmlAttribute, XmlDocument, XmlElement,
    XmlError, XmlLimits, XmlSpan, parse_xml_bytes, parse_xml_bytes_with_limits, parse_xml_str,
    parse_xml_str_with_limits,
};

use core::fmt;

/// Crate version (compile-time stamp).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Hard cap on elements a parser will allocate for (bounded resource
/// consumption on hostile input; ~100M vertices/faces).
pub const MAX_ELEMENTS: usize = 100_000_000;

/// Structured I/O failures (Decalogue P10) — hostile input is REFUSED,
/// never trusted or panicked on.
#[derive(Debug, Clone, PartialEq)]
pub enum IoError {
    /// Structurally invalid bytes for the declared format.
    Malformed {
        /// Byte or line position where parsing failed.
        at: usize,
        /// Diagnosis.
        what: String,
    },
    /// Valid-looking input outside the implemented subset.
    Unsupported {
        /// What was encountered.
        what: String,
    },
    /// Input exceeds declared resource bounds.
    ResourceBound {
        /// What bound.
        what: String,
    },
    /// Catalog value fails its schema.
    Schema {
        /// Row (1-based, excluding the header).
        row: usize,
        /// Column name.
        column: String,
        /// Diagnosis with the offending text.
        what: String,
    },
    /// An fs-exec cancellation request was observed before publication.
    Cancelled {
        /// Stable catalog stage that observed the request.
        stage: &'static str,
        /// Deterministic byte, row, field, or schema position within the stage.
        at: usize,
    },
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IoError::Malformed { at, what } => write!(f, "malformed input at {at}: {what}"),
            IoError::Unsupported { what } => write!(f, "unsupported: {what}"),
            IoError::ResourceBound { what } => write!(f, "resource bound exceeded: {what}"),
            IoError::Schema { row, column, what } => {
                write!(
                    f,
                    "schema violation at row {row}, column {column:?}: {what}"
                )
            }
            IoError::Cancelled { stage, at } => {
                write!(f, "catalog operation cancelled at {stage} position {at}")
            }
        }
    }
}

impl std::error::Error for IoError {}
