//! Checked engineering-workflow and quarantined interoperability receipts.
//!
//! This module binds the ordered E7 engineering workflow to one exact admitted
//! Machine graph. It also admits receipts for FMI 3.0.2 or SSP 2.0 artifact
//! coordinates supplied with a nominal adapter and isolation-receipt
//! coordinate. Foreign execution is never performed here, and its outputs can
//! enter only at [`ColorRank::Estimated`] with unbounded dispersion. Attempts
//! to claim `Validated` or `Verified` evidence refuse instead of being silently
//! demoted or laundered.
//!
//! Admission proves bounded structure, stable-ID closure, exact external
//! artifact coordinates, and deterministic receipt identity. The additive
//! model-description preflight checks bounded UTF-8 bytes, the required root
//! coordinate, and exact raw-byte identity before a typed checked draft can be
//! admitted. It is not full XML/XSD or archive validation and does not
//! authenticate an adapter or isolation receipt, execute an FMU, establish unit
//! compatibility, or validate a foreign model.

use core::fmt;
use core::fmt::Write as _;
use core::num::NonZeroU64;

use std::collections::BTreeMap;

use fs_blake3::identity::{
    CanonicalEncoder, CanonicalError, CanonicalLimits, CanonicalSchema, Field, FieldSpec,
    IdentityReceipt, NeverCancel, ProblemSemanticId, StrongIdentity, WireType,
};
use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_evidence::{COLOR_ALGEBRA_VERSION, ColorRank};
use fs_exec::{Cancelled, Cx};
use fs_geom::{Aabb, Chart, Point3, Vec3};

use crate::IR_VERSION;

use super::{
    AdmittedMachineGraph, MachineClock, MachineGraphIdV1, MachineIdError, MaterialTarget,
    RelationMode, StateSlotId, SurfacePatchId, TerminalCausality, TerminalId, TerminalShape,
};

/// Identity-schema version for the admitted engineering workflow.
pub const MACHINE_WORKFLOW_SCHEMA_VERSION_V1: u32 = 1;
/// Identity-schema version for one quarantined foreign execution receipt.
pub const FOREIGN_EXECUTION_SCHEMA_VERSION_V1: u32 = 1;
/// Schema version for pure-Rust deterministic SSP 2.0 export receipts.
pub const SSP20_EXPORT_SCHEMA_VERSION_V1: u32 = 1;
/// Exact number of stages in the version-one engineering workflow.
pub const MACHINE_WORKFLOW_STAGE_COUNT_V1: usize = 10;
/// Maximum foreign output bindings retained by one execution receipt.
pub const MAX_FOREIGN_OUTPUT_BINDINGS_V1: usize = 4_096;
/// Maximum raw FMI model-description or SSP system-structure bytes preflighted.
pub const MAX_INTEROP_MODEL_DESCRIPTION_BYTES_V1: usize = 4 * 1_024 * 1_024;
/// Maximum bytes inspected before and through the root start tag.
pub const MAX_INTEROP_ROOT_PREFIX_BYTES_V1: usize = 64 * 1_024;
/// Maximum attributes accepted on an interop document root.
pub const MAX_INTEROP_ROOT_ATTRIBUTES_V1: usize = 64;
/// Maximum UTF-8 bytes permitted in an exported SSP 2.0 system name.
pub const MAX_SSP20_EXPORT_NAME_BYTES_V1: usize = 128;
/// Maximum deterministic grid samples evaluated for one region predicate binding.
pub const MAX_REGION_PREDICATE_SAMPLES_V1: usize = 65_536;
/// SSP 2.0 `<Annotation type="...">` carrying FrankenSim durable identity metadata.
pub const SSP20_FRANKENSIM_ANNOTATION_TYPE_V1: &str = "org.frankensim.machine-ir.identity.v1";
/// Mandatory marker bound into every foreign execution identity.
pub const FOREIGN_EXECUTION_NO_AUTHORITY_POLICY_V1: &str =
    "foreign-execution-estimated-only-no-native-authority";

const SSP20_SYSTEM_STRUCTURE_NAMESPACE_V1: &str =
    "http://ssp-standard.org/SSP1/SystemStructureDescription";

// This is an interop-schema tag, not ColorRank's Rust discriminant.
const FOREIGN_ESTIMATED_RANK_CODE_V1: u64 = 1;

const WORKFLOW_IDENTITY_LIMITS: CanonicalLimits =
    CanonicalLimits::new(256 * 1_024, 128 * 1_024, 4, 64, 64);
// max_fields must admit every ForeignExecutionIdentitySchemaV1 field (14).
const FOREIGN_EXECUTION_IDENTITY_LIMITS: CanonicalLimits =
    CanonicalLimits::new(8 * 1_024 * 1_024, 4 * 1_024 * 1_024, 14, 64, 8_192);

/// Refusal from constructing an exact external interoperability artifact ref.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InteropReferenceErrorV1 {
    /// The namespace violates the bounded Machine-IR key grammar.
    Namespace(MachineIdError),
    /// An all-zero digest cannot identify external artifact content.
    ZeroDigest,
}

impl InteropReferenceErrorV1 {
    /// Stable diagnostic code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Namespace(_) => "InteropReferenceNamespace",
            Self::ZeroDigest => "InteropReferenceZeroDigest",
        }
    }
}

impl fmt::Display for InteropReferenceErrorV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Namespace(error) => write!(formatter, "invalid interop namespace: {error}"),
            Self::ZeroDigest => formatter.write_str("interop artifact digest must not be all zero"),
        }
    }
}

impl std::error::Error for InteropReferenceErrorV1 {}

/// Bounded, versioned, content-addressed external artifact coordinate.
///
/// The coordinate is nominal. This module binds it exactly but does not
/// authenticate the owner, bytes, schema implementation, or process that
/// supplied it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InteropArtifactRefV1 {
    namespace: Box<str>,
    schema_version: NonZeroU64,
    content_hash: ContentHash,
}

impl InteropArtifactRefV1 {
    /// Construct one exact external artifact coordinate.
    ///
    /// # Errors
    /// Refuses a noncanonical namespace or all-zero digest.
    pub fn new(
        namespace: impl Into<String>,
        schema_version: NonZeroU64,
        content_hash: ContentHash,
    ) -> Result<Self, InteropReferenceErrorV1> {
        let namespace = namespace.into();
        super::validate_canonical_key("interop-artifact-ref", &namespace)
            .map_err(InteropReferenceErrorV1::Namespace)?;
        if content_hash.as_bytes() == &[0; 32] {
            return Err(InteropReferenceErrorV1::ZeroDigest);
        }
        Ok(Self {
            namespace: namespace.into_boxed_str(),
            schema_version,
            content_hash,
        })
    }

    /// External schema namespace.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// Explicit nonzero external schema version.
    #[must_use]
    pub const fn schema_version(&self) -> NonZeroU64 {
        self.schema_version
    }

    /// Exact caller-supplied artifact content hash.
    #[must_use]
    pub const fn content_hash(&self) -> ContentHash {
        self.content_hash
    }

    fn canonical_row(&self) -> Vec<u8> {
        let mut row = Vec::with_capacity(self.namespace.len() + 48);
        append_bytes(&mut row, self.namespace.as_bytes());
        row.extend_from_slice(&self.schema_version.get().to_le_bytes());
        row.extend_from_slice(self.content_hash.as_bytes());
        row
    }
}

/// Ordered stage in the version-one end-to-end engineering workflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MachineWorkflowStageV1 {
    /// Import or create parameterized geometry.
    ImportOrCreateGeometry,
    /// Assemble bodies and declare joints/interfaces.
    AssembleAndJoint,
    /// Bind materials, interfaces, and as-built state.
    BindMachineState,
    /// Declare IC/BC, drives, loads, tolerances, faults, and hazards.
    DeclareScenario,
    /// Choose ContextOfUse, QoIs, acceptance criteria, and budgets.
    ChooseDecisionContext,
    /// Admit fidelity, solver, and escalation policy.
    AdmitExecutionPolicy,
    /// Calibrate only on declared training data.
    CalibrateTrainingData,
    /// Verify and validate against declared holdouts.
    ValidateHoldouts,
    /// Simulate, quantify uncertainty, or optimize under the admitted policy.
    SimulateUqOptimize,
    /// Export replay, evidence, and the decision package.
    ExportDecisionPackage,
}

impl MachineWorkflowStageV1 {
    /// The one canonical version-one stage order.
    pub const ORDERED: [Self; MACHINE_WORKFLOW_STAGE_COUNT_V1] = [
        Self::ImportOrCreateGeometry,
        Self::AssembleAndJoint,
        Self::BindMachineState,
        Self::DeclareScenario,
        Self::ChooseDecisionContext,
        Self::AdmitExecutionPolicy,
        Self::CalibrateTrainingData,
        Self::ValidateHoldouts,
        Self::SimulateUqOptimize,
        Self::ExportDecisionPackage,
    ];

    /// Stable machine-readable stage name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ImportOrCreateGeometry => "import-or-create-geometry",
            Self::AssembleAndJoint => "assemble-and-joint",
            Self::BindMachineState => "bind-machine-state",
            Self::DeclareScenario => "declare-scenario",
            Self::ChooseDecisionContext => "choose-decision-context",
            Self::AdmitExecutionPolicy => "admit-execution-policy",
            Self::CalibrateTrainingData => "calibrate-training-data",
            Self::ValidateHoldouts => "validate-holdouts",
            Self::SimulateUqOptimize => "simulate-uq-optimize",
            Self::ExportDecisionPackage => "export-decision-package",
        }
    }

    const fn code(self) -> u64 {
        match self {
            Self::ImportOrCreateGeometry => 1,
            Self::AssembleAndJoint => 2,
            Self::BindMachineState => 3,
            Self::DeclareScenario => 4,
            Self::ChooseDecisionContext => 5,
            Self::AdmitExecutionPolicy => 6,
            Self::CalibrateTrainingData => 7,
            Self::ValidateHoldouts => 8,
            Self::SimulateUqOptimize => 9,
            Self::ExportDecisionPackage => 10,
        }
    }
}

/// One asserted stage artifact in the checked workflow spine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineWorkflowStepV1 {
    /// Exact stage represented by this artifact.
    pub stage: MachineWorkflowStageV1,
    /// Caller-asserted content-addressed artifact coordinate for this stage.
    pub artifact: InteropArtifactRefV1,
}

impl MachineWorkflowStepV1 {
    fn canonical_row(&self) -> Vec<u8> {
        let artifact = self.artifact.canonical_row();
        let mut row = Vec::with_capacity(16 + artifact.len());
        row.extend_from_slice(&self.stage.code().to_le_bytes());
        append_bytes(&mut row, &artifact);
        row
    }
}

/// Draft of the complete checked engineering workflow spine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineWorkflowDraftV1 {
    /// Exact Machine graph the workflow claims to extend.
    pub machine_graph_id: MachineGraphIdV1,
    /// Caller order must equal [`MachineWorkflowStageV1::ORDERED`].
    pub steps: Vec<MachineWorkflowStepV1>,
}

/// Canonical identity schema for one admitted engineering workflow.
pub enum MachineWorkflowIdentitySchemaV1 {}

impl CanonicalSchema for MachineWorkflowIdentitySchemaV1 {
    const DOMAIN: &'static str = "org.frankensim.fs-ir.machine.workflow.v1";
    const NAME: &'static str = "admitted-machine-workflow";
    const VERSION: u32 = MACHINE_WORKFLOW_SCHEMA_VERSION_V1;
    const CONTEXT: &'static str =
        "exact Machine graph and complete ordered content-addressed engineering workflow";
    const FIELDS: &'static [FieldSpec] = &[
        FieldSpec::required("workflow-schema-version", WireType::U64),
        FieldSpec::required("frankenscript-ir-version", WireType::U64),
        FieldSpec::required("machine-graph", WireType::Bytes),
        FieldSpec::required("ordered-stage-artifacts", WireType::OrderedBytes),
    ];
}

/// Strong semantic identity of one admitted engineering workflow.
pub type MachineWorkflowIdV1 = ProblemSemanticId<MachineWorkflowIdentitySchemaV1>;

/// Refusal from admitting a complete engineering workflow spine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachineWorkflowRefusalV1 {
    /// The draft names a different Machine graph than the supplied authority.
    MachineGraphMismatch {
        /// Graph named by the draft.
        declared: MachineGraphIdV1,
        /// Exact supplied admitted graph.
        supplied: MachineGraphIdV1,
    },
    /// The workflow omitted or added a stage.
    StageCount {
        /// Submitted stage count.
        actual: usize,
        /// Exact version-one stage count.
        expected: usize,
    },
    /// One position does not contain the required stage.
    StageOrder {
        /// Zero-based position.
        index: usize,
        /// Required stage at this position.
        expected: MachineWorkflowStageV1,
        /// Submitted stage at this position.
        actual: MachineWorkflowStageV1,
    },
    /// Canonical identity publication was refused.
    Identity(CanonicalError),
}

impl MachineWorkflowRefusalV1 {
    /// Stable diagnostic code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::MachineGraphMismatch { .. } => "MachineWorkflowGraphMismatch",
            Self::StageCount { .. } => "MachineWorkflowStageCount",
            Self::StageOrder { .. } => "MachineWorkflowStageOrder",
            Self::Identity(_) => "MachineWorkflowIdentity",
        }
    }

    /// Actionable deterministic repair hint.
    #[must_use]
    pub const fn fix(&self) -> &'static str {
        match self {
            Self::MachineGraphMismatch { .. } => {
                "bind the workflow draft to the exact supplied admitted Machine graph"
            }
            Self::StageCount { .. } | Self::StageOrder { .. } => {
                "supply every version-one workflow stage exactly once in canonical order"
            }
            Self::Identity(_) => "reduce the bounded workflow payload and retry admission",
        }
    }
}

impl fmt::Display for MachineWorkflowRefusalV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MachineGraphMismatch { .. } => {
                formatter.write_str("workflow draft is bound to another Machine graph")
            }
            Self::StageCount { actual, expected } => write!(
                formatter,
                "workflow has {actual} stages; version one requires {expected}"
            ),
            Self::StageOrder {
                index,
                expected,
                actual,
            } => write!(
                formatter,
                "workflow stage {index} is {}; expected {}",
                actual.name(),
                expected.name()
            ),
            Self::Identity(error) => write!(formatter, "workflow identity refused: {error}"),
        }
    }
}

impl std::error::Error for MachineWorkflowRefusalV1 {}

/// Admitted exact-graph, exact-order engineering workflow spine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedMachineWorkflowV1 {
    machine_graph_id: MachineGraphIdV1,
    steps: Box<[MachineWorkflowStepV1]>,
    receipt: IdentityReceipt<MachineWorkflowIdV1>,
}

impl MachineWorkflowDraftV1 {
    /// Admit the complete workflow against one exact Machine graph.
    ///
    /// # Errors
    /// Refuses a graph rebind, missing/extra/reordered stage, or bounded
    /// identity-publication failure.
    pub fn admit_against(
        self,
        graph: &AdmittedMachineGraph,
    ) -> Result<AdmittedMachineWorkflowV1, MachineWorkflowRefusalV1> {
        let supplied = graph.identity();
        if self.machine_graph_id != supplied {
            return Err(MachineWorkflowRefusalV1::MachineGraphMismatch {
                declared: self.machine_graph_id,
                supplied,
            });
        }
        if self.steps.len() != MACHINE_WORKFLOW_STAGE_COUNT_V1 {
            return Err(MachineWorkflowRefusalV1::StageCount {
                actual: self.steps.len(),
                expected: MACHINE_WORKFLOW_STAGE_COUNT_V1,
            });
        }
        for (index, (step, expected)) in self
            .steps
            .iter()
            .zip(MachineWorkflowStageV1::ORDERED)
            .enumerate()
        {
            if step.stage != expected {
                return Err(MachineWorkflowRefusalV1::StageOrder {
                    index,
                    expected,
                    actual: step.stage,
                });
            }
        }

        let rows = self
            .steps
            .iter()
            .map(MachineWorkflowStepV1::canonical_row)
            .collect::<Vec<_>>();
        let receipt = encode_workflow_identity(supplied, &rows)
            .map_err(MachineWorkflowRefusalV1::Identity)?;
        Ok(AdmittedMachineWorkflowV1 {
            machine_graph_id: supplied,
            steps: self.steps.into_boxed_slice(),
            receipt,
        })
    }
}

impl AdmittedMachineWorkflowV1 {
    /// Exact admitted Machine graph identity.
    #[must_use]
    pub const fn machine_graph_id(&self) -> MachineGraphIdV1 {
        self.machine_graph_id
    }

    /// Complete canonical workflow stages and their artifact coordinates.
    #[must_use]
    pub fn steps(&self) -> &[MachineWorkflowStepV1] {
        &self.steps
    }

    /// Strong semantic identity of this workflow spine.
    #[must_use]
    pub const fn identity(&self) -> MachineWorkflowIdV1 {
        self.receipt.id()
    }

    /// Complete canonical-preimage receipt for collision adjudication.
    #[must_use]
    pub const fn identity_receipt(&self) -> IdentityReceipt<MachineWorkflowIdV1> {
        self.receipt
    }
}

/// Closed caller-declared interchange standard/version coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InterchangeStandardV1 {
    /// Functional Mock-up Interface 3.0.2.
    Fmi302,
    /// System Structure and Parameterization 2.0.
    Ssp20,
}

impl InterchangeStandardV1 {
    /// Stable standard family name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fmi302 => "fmi",
            Self::Ssp20 => "ssp",
        }
    }

    /// Exact admitted external standard version.
    #[must_use]
    pub const fn version(self) -> &'static str {
        match self {
            Self::Fmi302 => "3.0.2",
            Self::Ssp20 => "2.0",
        }
    }

    /// Root element required by this coordinate's model-description document.
    #[must_use]
    pub const fn model_description_root(self) -> &'static str {
        match self {
            Self::Fmi302 => "fmiModelDescription",
            Self::Ssp20 => "SystemStructureDescription",
        }
    }

    /// Version written in this coordinate's model-description root attribute.
    ///
    /// FMI patch releases share the `fmiVersion="3.0"` XML schema coordinate,
    /// so this deliberately differs from [`Self::version`] for FMI 3.0.2.
    #[must_use]
    pub const fn model_description_version(self) -> &'static str {
        match self {
            Self::Fmi302 => "3.0",
            Self::Ssp20 => "2.0",
        }
    }

    const fn code(self) -> u64 {
        match self {
            Self::Fmi302 => 1,
            Self::Ssp20 => 2,
        }
    }
}

/// Fail-closed refusal from bounded FMI/SSP root-coordinate preflight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelDescriptionPreflightRefusalV1 {
    /// Raw model-description bytes exceeded the public input cap.
    TooLarge {
        /// Submitted byte length.
        actual: usize,
        /// Versioned maximum byte length.
        max: usize,
    },
    /// Input was not valid UTF-8.
    InvalidUtf8 {
        /// First byte not known to be valid UTF-8.
        valid_up_to: usize,
    },
    /// XML-forbidden NUL appeared in the input.
    NulByte {
        /// Exact byte offset.
        offset: usize,
    },
    /// A DTD or entity declaration was refused by the structural preflight.
    ForbiddenDeclaration {
        /// Stable declaration kind.
        kind: &'static str,
        /// Exact byte offset.
        offset: usize,
    },
    /// FMI modelDescription.xml omitted its required leading XML declaration.
    MissingXmlDeclaration,
    /// The root start tag was not reached within the public prefix bound.
    RootPrefixTooLarge {
        /// Versioned maximum prefix length.
        max: usize,
    },
    /// The XML declaration or root start tag violated the bounded grammar.
    Malformed {
        /// Exact byte offset where the refusal was detected.
        offset: usize,
        /// Stable bounded grammar rule.
        rule: &'static str,
    },
    /// The root start tag exceeded the public attribute-count cap.
    TooManyAttributes {
        /// Submitted attribute count at refusal.
        actual: usize,
        /// Versioned maximum attribute count.
        max: usize,
    },
    /// Two root attributes used the same exact qualified name.
    DuplicateAttribute {
        /// Repeated bounded attribute name.
        name: String,
    },
    /// The first element was not the standard's required root.
    WrongRoot {
        /// Required unqualified or local root name.
        expected: &'static str,
        /// Submitted bounded qualified root name.
        actual: String,
    },
    /// A required root attribute was absent.
    MissingAttribute {
        /// Required attribute name.
        name: &'static str,
    },
    /// A required identifying attribute was empty.
    EmptyAttribute {
        /// Required attribute name.
        name: &'static str,
    },
    /// A required attribute did not have the exact standard value.
    WrongAttributeValue {
        /// Checked attribute name.
        name: String,
        /// Required exact value.
        expected: &'static str,
        /// Submitted bounded value.
        actual: String,
    },
    /// The caller-declared artifact digest did not identify the inspected bytes.
    ContentHashMismatch {
        /// Digest bound by the draft's artifact coordinate.
        declared: ContentHash,
        /// Digest of the exact inspected bytes.
        actual: ContentHash,
    },
}

impl ModelDescriptionPreflightRefusalV1 {
    /// Stable diagnostic rule code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::TooLarge { .. } => "InteropModelDescriptionSize",
            Self::InvalidUtf8 { .. } => "InteropModelDescriptionUtf8",
            Self::NulByte { .. } => "InteropModelDescriptionNul",
            Self::ForbiddenDeclaration { .. } => "InteropModelDescriptionDeclaration",
            Self::MissingXmlDeclaration => "InteropModelDescriptionXmlDeclaration",
            Self::RootPrefixTooLarge { .. } => "InteropModelDescriptionRootPrefix",
            Self::Malformed { .. } => "InteropModelDescriptionMalformed",
            Self::TooManyAttributes { .. } => "InteropModelDescriptionAttributeLimit",
            Self::DuplicateAttribute { .. } => "InteropModelDescriptionDuplicateAttribute",
            Self::WrongRoot { .. } => "InteropModelDescriptionRoot",
            Self::MissingAttribute { .. } => "InteropModelDescriptionMissingAttribute",
            Self::EmptyAttribute { .. } => "InteropModelDescriptionEmptyAttribute",
            Self::WrongAttributeValue { .. } => "InteropModelDescriptionAttributeValue",
            Self::ContentHashMismatch { .. } => "InteropModelDescriptionContentHash",
        }
    }

    /// Actionable deterministic repair hint.
    #[must_use]
    pub const fn fix(&self) -> &'static str {
        match self {
            Self::TooLarge { .. } => {
                "supply the bounded model-description XML separately from archive payloads"
            }
            Self::InvalidUtf8 { .. } | Self::NulByte { .. } => {
                "encode the model-description document as valid NUL-free UTF-8"
            }
            Self::ForbiddenDeclaration { .. } => {
                "remove DTD and entity declarations before structural preflight"
            }
            Self::MissingXmlDeclaration => {
                "start FMI modelDescription.xml with an XML 1.0 UTF-8 declaration"
            }
            Self::RootPrefixTooLarge { .. } | Self::TooManyAttributes { .. } => {
                "reduce prolog or root-tag complexity and retry"
            }
            Self::Malformed { .. } | Self::DuplicateAttribute { .. } => {
                "supply a single bounded root start tag with unique quoted attributes"
            }
            Self::WrongRoot { .. }
            | Self::MissingAttribute { .. }
            | Self::EmptyAttribute { .. }
            | Self::WrongAttributeValue { .. } => {
                "supply the exact root, namespace, version, and identifying attributes required by the declared standard"
            }
            Self::ContentHashMismatch { .. } => {
                "bind the model-description artifact coordinate to the exact inspected raw bytes"
            }
        }
    }
}

impl fmt::Display for ModelDescriptionPreflightRefusalV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { actual, max } => {
                write!(
                    formatter,
                    "model-description has {actual} bytes; maximum is {max}"
                )
            }
            Self::InvalidUtf8 { valid_up_to } => {
                write!(
                    formatter,
                    "model-description is not UTF-8 at byte {valid_up_to}"
                )
            }
            Self::NulByte { offset } => {
                write!(formatter, "model-description contains NUL at byte {offset}")
            }
            Self::ForbiddenDeclaration { kind, offset } => write!(
                formatter,
                "model-description contains forbidden {kind} declaration at byte {offset}"
            ),
            Self::MissingXmlDeclaration => formatter.write_str(
                "FMI modelDescription.xml is missing its leading XML 1.0 UTF-8 declaration",
            ),
            Self::RootPrefixTooLarge { max } => write!(
                formatter,
                "model-description root was not reached within {max} bytes"
            ),
            Self::Malformed { offset, rule } => {
                write!(
                    formatter,
                    "malformed model-description at byte {offset}: {rule}"
                )
            }
            Self::TooManyAttributes { actual, max } => write!(
                formatter,
                "model-description root has at least {actual} attributes; maximum is {max}"
            ),
            Self::DuplicateAttribute { name } => {
                write!(
                    formatter,
                    "model-description root repeats attribute {name:?}"
                )
            }
            Self::WrongRoot { expected, actual } => write!(
                formatter,
                "model-description root is {actual:?}; expected {expected:?}"
            ),
            Self::MissingAttribute { name } => {
                write!(
                    formatter,
                    "model-description root is missing attribute {name:?}"
                )
            }
            Self::EmptyAttribute { name } => {
                write!(
                    formatter,
                    "model-description root attribute {name:?} is empty"
                )
            }
            Self::WrongAttributeValue {
                name,
                expected,
                actual,
            } => write!(
                formatter,
                "model-description root attribute {name:?} is {actual:?}; expected {expected:?}"
            ),
            Self::ContentHashMismatch { declared, actual } => write!(
                formatter,
                "model-description digest {} does not match inspected bytes {}",
                declared.to_hex(),
                actual.to_hex()
            ),
        }
    }
}

impl std::error::Error for ModelDescriptionPreflightRefusalV1 {}

/// Opaque evidence that exact bounded bytes passed structural root preflight.
///
/// This receipt proves only the checks named by this module. It is not an XML
/// well-formedness, XSD-conformance, archive-safety, or executable-model claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteropModelDescriptionPreflightV1 {
    standard: InterchangeStandardV1,
    content_hash: ContentHash,
    byte_len: usize,
    root_attribute_count: usize,
}

impl InteropModelDescriptionPreflightV1 {
    /// Exact declared standard whose root coordinate was checked.
    #[must_use]
    pub const fn standard(&self) -> InterchangeStandardV1 {
        self.standard
    }

    /// Hash of the exact raw bytes inspected.
    #[must_use]
    pub const fn content_hash(&self) -> ContentHash {
        self.content_hash
    }

    /// Exact bounded raw byte length inspected.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Number of unique attributes parsed from the root start tag.
    #[must_use]
    pub const fn root_attribute_count(&self) -> usize {
        self.root_attribute_count
    }
}

/// Stable Machine-IR target associated with one quarantined foreign output.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ForeignOutputTargetV1 {
    /// A declared Machine graph terminal.
    Terminal(TerminalId),
    /// A state slot directly owned by one declared subsystem.
    StateSlot(StateSlotId),
}

impl ForeignOutputTargetV1 {
    /// Stable target role.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Terminal(_) => "terminal",
            Self::StateSlot(_) => "state-slot",
        }
    }

    /// Human-auditable canonical Machine key.
    #[must_use]
    pub fn canonical_key(&self) -> &str {
        match self {
            Self::Terminal(id) => id.canonical_key(),
            Self::StateSlot(id) => id.canonical_key(),
        }
    }

    fn canonical_row(&self) -> Vec<u8> {
        let mut row = Vec::with_capacity(self.canonical_key().len() + 48);
        match self {
            Self::Terminal(id) => {
                row.extend_from_slice(&1_u64.to_le_bytes());
                append_bytes(&mut row, id.canonical_key().as_bytes());
                row.extend_from_slice(id.identity().as_bytes());
            }
            Self::StateSlot(id) => {
                row.extend_from_slice(&2_u64.to_le_bytes());
                append_bytes(&mut row, id.canonical_key().as_bytes());
                row.extend_from_slice(id.identity().as_bytes());
            }
        }
        row
    }

    fn exists_in(&self, graph: &AdmittedMachineGraph) -> bool {
        match self {
            Self::Terminal(id) => graph.terminals().iter().any(|terminal| &terminal.id == id),
            Self::StateSlot(id) => graph.subsystems().iter().any(|subsystem| {
                subsystem
                    .state_slots
                    .iter()
                    .any(|candidate| candidate == id)
            }),
        }
    }
}

/// One opaque foreign output artifact bound to a stable Machine target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignOutputBindingV1 {
    /// Bounded canonical output name, unique within one execution.
    pub name: String,
    /// Exact Machine terminal or state slot associated with the output.
    pub target: ForeignOutputTargetV1,
    /// Opaque content-addressed output artifact.
    pub artifact: InteropArtifactRefV1,
}

impl ForeignOutputBindingV1 {
    fn canonical_row(&self) -> Vec<u8> {
        let target = self.target.canonical_row();
        let artifact = self.artifact.canonical_row();
        let mut row = Vec::with_capacity(self.name.len() + target.len() + artifact.len() + 24);
        append_bytes(&mut row, self.name.as_bytes());
        append_bytes(&mut row, &target);
        append_bytes(&mut row, &artifact);
        row
    }
}

/// Draft receipt for output coordinates claimed from outside the trusted graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignExecutionDraftV1 {
    /// Exact Machine graph the outputs claim to target.
    pub machine_graph_id: MachineGraphIdV1,
    /// Exact admitted workflow associated with the boundary crossing.
    pub workflow_id: MachineWorkflowIdV1,
    /// Caller-declared FMI 3.0.2 or SSP 2.0 coordinate.
    pub standard: InterchangeStandardV1,
    /// Caller-supplied coordinate for imported model-description/system-structure bytes.
    pub model_description: InteropArtifactRefV1,
    /// Caller-supplied adapter implementation coordinate.
    pub adapter: InteropArtifactRefV1,
    /// Caller-supplied nominal isolation/execution receipt coordinate.
    pub isolation_receipt: InteropArtifactRefV1,
    /// Evidence strength requested by the caller. Only `Estimated` is legal.
    pub claimed_rank: ColorRank,
    /// Opaque output artifacts and their stable Machine targets.
    pub outputs: Vec<ForeignOutputBindingV1>,
}

/// Foreign-execution draft whose exact model-description bytes were preflighted.
///
/// The inner draft is deliberately private so its standard and content hash
/// cannot be rebound after the preflight receipt is minted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightedForeignExecutionDraftV1 {
    draft: ForeignExecutionDraftV1,
    preflight: InteropModelDescriptionPreflightV1,
}

impl PreflightedForeignExecutionDraftV1 {
    /// Retained bounded structural-preflight evidence.
    #[must_use]
    pub const fn preflight(&self) -> InteropModelDescriptionPreflightV1 {
        self.preflight
    }

    /// Admit the checked draft against one exact workflow and Machine graph.
    ///
    /// # Errors
    /// Returns the same graph, workflow, output, evidence, or identity refusal
    /// as [`ForeignExecutionDraftV1::admit_against`].
    pub fn admit_against(
        self,
        workflow: &AdmittedMachineWorkflowV1,
        graph: &AdmittedMachineGraph,
    ) -> Result<PreflightedAdmittedForeignExecutionV1, ForeignExecutionRefusalV1> {
        let execution = self.draft.admit_against(workflow, graph)?;
        Ok(PreflightedAdmittedForeignExecutionV1 {
            execution,
            preflight: self.preflight,
        })
    }
}

/// Canonical identity schema for one quarantined foreign execution receipt.
pub enum ForeignExecutionIdentitySchemaV1 {}

impl CanonicalSchema for ForeignExecutionIdentitySchemaV1 {
    const DOMAIN: &'static str = "org.frankensim.fs-ir.machine.foreign-execution.v1";
    const NAME: &'static str = "admitted-foreign-execution";
    const VERSION: u32 = FOREIGN_EXECUTION_SCHEMA_VERSION_V1;
    const CONTEXT: &'static str = "exact Machine workflow and bounded FMI or SSP output quarantine with Estimated-only evidence";
    const FIELDS: &'static [FieldSpec] = &[
        FieldSpec::required("foreign-execution-schema-version", WireType::U64),
        FieldSpec::required("frankenscript-ir-version", WireType::U64),
        FieldSpec::required("machine-graph", WireType::Bytes),
        FieldSpec::required("machine-workflow", WireType::Bytes),
        FieldSpec::required("interchange-standard", WireType::U64),
        FieldSpec::required("model-description", WireType::Bytes),
        FieldSpec::required("adapter", WireType::Bytes),
        FieldSpec::required("isolation-receipt", WireType::Bytes),
        FieldSpec::required("color-algebra-version", WireType::U64),
        FieldSpec::required("evidence-rank", WireType::U64),
        FieldSpec::required("estimator-identity", WireType::Utf8),
        FieldSpec::required("estimated-dispersion-bits", WireType::U64),
        FieldSpec::required("no-authority-policy", WireType::Utf8),
        FieldSpec::required("canonical-output-bindings", WireType::OrderedBytes),
    ];
}

/// Strong semantic identity of one quarantined foreign execution.
pub type ForeignExecutionIdV1 = ProblemSemanticId<ForeignExecutionIdentitySchemaV1>;

/// Fail-closed refusal from admitting foreign outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForeignExecutionRefusalV1 {
    /// The supplied workflow was admitted against another graph.
    WorkflowGraphMismatch,
    /// The draft names another graph.
    MachineGraphMismatch,
    /// The draft names another workflow.
    WorkflowIdentityMismatch,
    /// An execution with no outputs has no consumable boundary artifact.
    NoOutputs,
    /// The public output-binding cap was exceeded.
    TooManyOutputs {
        /// Submitted bindings.
        actual: usize,
        /// Versioned maximum.
        max: usize,
    },
    /// Foreign output tried to claim native certificate authority.
    EvidenceLaundering {
        /// Caller-requested rank.
        claimed: ColorRank,
        /// Strongest rank this boundary can admit.
        maximum: ColorRank,
    },
    /// One output name violates the bounded canonical key grammar.
    InvalidOutputName {
        /// Submitted position before canonicalization.
        index: usize,
        /// Exact naming refusal.
        error: MachineIdError,
    },
    /// Two outputs share a name.
    DuplicateOutputName {
        /// First submitted position.
        first_index: usize,
        /// Duplicate submitted position.
        duplicate_index: usize,
        /// Bounded canonical name.
        name: String,
    },
    /// Two outputs compete for the same stable target.
    DuplicateOutputTarget {
        /// First submitted position.
        first_index: usize,
        /// Duplicate submitted position.
        duplicate_index: usize,
        /// Repeated stable target.
        target: ForeignOutputTargetV1,
    },
    /// An output target is absent from the supplied admitted graph.
    UnknownOutputTarget {
        /// Submitted position.
        index: usize,
        /// Foreign target.
        target: ForeignOutputTargetV1,
    },
    /// Canonical identity publication was refused.
    Identity(CanonicalError),
}

impl ForeignExecutionRefusalV1 {
    /// Stable diagnostic rule code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::WorkflowGraphMismatch => "ForeignExecutionWorkflowGraphMismatch",
            Self::MachineGraphMismatch => "ForeignExecutionGraphMismatch",
            Self::WorkflowIdentityMismatch => "ForeignExecutionWorkflowMismatch",
            Self::NoOutputs => "ForeignExecutionNoOutputs",
            Self::TooManyOutputs { .. } => "ForeignExecutionOutputLimit",
            Self::EvidenceLaundering { .. } => "ForeignExecutionEvidenceLaundering",
            Self::InvalidOutputName { .. } => "ForeignExecutionOutputName",
            Self::DuplicateOutputName { .. } => "ForeignExecutionDuplicateOutputName",
            Self::DuplicateOutputTarget { .. } => "ForeignExecutionDuplicateOutputTarget",
            Self::UnknownOutputTarget { .. } => "ForeignExecutionUnknownOutputTarget",
            Self::Identity(_) => "ForeignExecutionIdentity",
        }
    }

    /// Actionable deterministic repair hint.
    #[must_use]
    pub const fn fix(&self) -> &'static str {
        match self {
            Self::WorkflowGraphMismatch
            | Self::MachineGraphMismatch
            | Self::WorkflowIdentityMismatch => {
                "bind the draft, admitted workflow, and supplied Machine graph to the same exact identities"
            }
            Self::NoOutputs => "supply at least one content-addressed foreign output binding",
            Self::TooManyOutputs { .. } => {
                "split the external execution into bounded independently receipted batches"
            }
            Self::EvidenceLaundering { .. } => {
                "declare foreign outputs Estimated and retain native validation or verification as a separate downstream operation"
            }
            Self::InvalidOutputName { .. } => {
                "use a bounded lowercase slash-separated canonical output name"
            }
            Self::DuplicateOutputName { .. } => "give every foreign output a unique stable name",
            Self::DuplicateOutputTarget { .. } => {
                "merge competing foreign values before binding one output to the Machine target"
            }
            Self::UnknownOutputTarget { .. } => {
                "bind the output to a terminal or state slot in the supplied admitted Machine graph"
            }
            Self::Identity(_) => "reduce the bounded execution payload and retry admission",
        }
    }
}

impl fmt::Display for ForeignExecutionRefusalV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WorkflowGraphMismatch => {
                formatter.write_str("workflow belongs to another Machine graph")
            }
            Self::MachineGraphMismatch => {
                formatter.write_str("foreign execution draft names another Machine graph")
            }
            Self::WorkflowIdentityMismatch => {
                formatter.write_str("foreign execution draft names another workflow")
            }
            Self::NoOutputs => formatter.write_str("foreign execution contains no outputs"),
            Self::TooManyOutputs { actual, max } => {
                write!(
                    formatter,
                    "foreign execution has {actual} outputs; maximum is {max}"
                )
            }
            Self::EvidenceLaundering { claimed, maximum } => write!(
                formatter,
                "foreign execution claimed {claimed:?}; maximum admissible rank is {maximum:?}"
            ),
            Self::InvalidOutputName { index, error } => {
                write!(
                    formatter,
                    "foreign output {index} has an invalid name: {error}"
                )
            }
            Self::DuplicateOutputName {
                first_index,
                duplicate_index,
                name,
            } => write!(
                formatter,
                "foreign outputs {first_index} and {duplicate_index} share name {name:?}"
            ),
            Self::DuplicateOutputTarget {
                first_index,
                duplicate_index,
                target,
            } => write!(
                formatter,
                "foreign outputs {first_index} and {duplicate_index} share target {}:{}",
                target.kind(),
                target.canonical_key()
            ),
            Self::UnknownOutputTarget { index, target } => write!(
                formatter,
                "foreign output {index} targets unknown {}:{}",
                target.kind(),
                target.canonical_key()
            ),
            Self::Identity(error) => {
                write!(formatter, "foreign execution identity refused: {error}")
            }
        }
    }
}

impl std::error::Error for ForeignExecutionRefusalV1 {}

/// Admitted foreign execution receipt whose outputs remain Estimated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedForeignExecutionV1 {
    machine_graph_id: MachineGraphIdV1,
    workflow_id: MachineWorkflowIdV1,
    standard: InterchangeStandardV1,
    model_description: InteropArtifactRefV1,
    adapter: InteropArtifactRefV1,
    isolation_receipt: InteropArtifactRefV1,
    outputs: Box<[ForeignOutputBindingV1]>,
    estimator_identity: Box<str>,
    receipt: IdentityReceipt<ForeignExecutionIdV1>,
}

/// Admitted Estimated-only foreign execution retaining byte-preflight evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreflightedAdmittedForeignExecutionV1 {
    execution: AdmittedForeignExecutionV1,
    preflight: InteropModelDescriptionPreflightV1,
}

impl PreflightedAdmittedForeignExecutionV1 {
    /// The ordinary quarantined execution receipt.
    #[must_use]
    pub const fn execution(&self) -> &AdmittedForeignExecutionV1 {
        &self.execution
    }

    /// Retained bounded structural-preflight evidence for the exact model bytes.
    #[must_use]
    pub const fn preflight(&self) -> InteropModelDescriptionPreflightV1 {
        self.preflight
    }

    /// Explicitly discard the extra preflight evidence and retain the execution.
    #[must_use]
    pub fn into_execution(self) -> AdmittedForeignExecutionV1 {
        self.execution
    }
}

impl ForeignExecutionDraftV1 {
    /// Check exact bounded FMI/SSP model-description bytes and consume the draft.
    ///
    /// The preflight validates UTF-8 and a bounded root start tag, refuses DTD
    /// and entity declarations, enforces the standard-specific root/version/
    /// namespace/identity attributes, and checks the raw-byte content hash. It
    /// does not validate the complete XML document, XSD, FMU/SSP archive, or
    /// executable model.
    ///
    /// # Errors
    /// Refuses oversized or malformed input, a mismatched standard coordinate,
    /// unsafe declarations, or bytes not identified by `model_description`.
    pub fn preflight_model_description(
        self,
        bytes: &[u8],
    ) -> Result<PreflightedForeignExecutionDraftV1, ModelDescriptionPreflightRefusalV1> {
        let preflight = preflight_model_description_bytes(self.standard, bytes)?;
        if preflight.content_hash != self.model_description.content_hash() {
            return Err(ModelDescriptionPreflightRefusalV1::ContentHashMismatch {
                declared: self.model_description.content_hash(),
                actual: preflight.content_hash,
            });
        }
        Ok(PreflightedForeignExecutionDraftV1 {
            draft: self,
            preflight,
        })
    }

    /// Admit foreign outputs against one exact workflow and Machine graph.
    ///
    /// # Errors
    /// Refuses identity rebinding, empty/oversized/ambiguous output sets,
    /// targets outside the graph, evidence stronger than `Estimated`, or a
    /// bounded canonical-identity failure.
    pub fn admit_against(
        self,
        workflow: &AdmittedMachineWorkflowV1,
        graph: &AdmittedMachineGraph,
    ) -> Result<AdmittedForeignExecutionV1, ForeignExecutionRefusalV1> {
        if workflow.machine_graph_id() != graph.identity() {
            return Err(ForeignExecutionRefusalV1::WorkflowGraphMismatch);
        }
        if self.machine_graph_id != graph.identity() {
            return Err(ForeignExecutionRefusalV1::MachineGraphMismatch);
        }
        if self.workflow_id != workflow.identity() {
            return Err(ForeignExecutionRefusalV1::WorkflowIdentityMismatch);
        }
        if self.outputs.is_empty() {
            return Err(ForeignExecutionRefusalV1::NoOutputs);
        }
        if self.outputs.len() > MAX_FOREIGN_OUTPUT_BINDINGS_V1 {
            return Err(ForeignExecutionRefusalV1::TooManyOutputs {
                actual: self.outputs.len(),
                max: MAX_FOREIGN_OUTPUT_BINDINGS_V1,
            });
        }
        if self.claimed_rank != ColorRank::Estimated {
            return Err(ForeignExecutionRefusalV1::EvidenceLaundering {
                claimed: self.claimed_rank,
                maximum: ColorRank::Estimated,
            });
        }

        let mut names = BTreeMap::<String, usize>::new();
        let mut targets = BTreeMap::<ForeignOutputTargetV1, usize>::new();
        for (index, output) in self.outputs.iter().enumerate() {
            super::validate_canonical_key("foreign-output", &output.name)
                .map_err(|error| ForeignExecutionRefusalV1::InvalidOutputName { index, error })?;
            if let Some(&first_index) = names.get(&output.name) {
                return Err(ForeignExecutionRefusalV1::DuplicateOutputName {
                    first_index,
                    duplicate_index: index,
                    name: output.name.clone(),
                });
            }
            if !output.target.exists_in(graph) {
                return Err(ForeignExecutionRefusalV1::UnknownOutputTarget {
                    index,
                    target: output.target.clone(),
                });
            }
            if let Some(&first_index) = targets.get(&output.target) {
                return Err(ForeignExecutionRefusalV1::DuplicateOutputTarget {
                    first_index,
                    duplicate_index: index,
                    target: output.target.clone(),
                });
            }
            names.insert(output.name.clone(), index);
            targets.insert(output.target.clone(), index);
        }

        let mut outputs = self.outputs;
        outputs.sort_by(|left, right| {
            left.name
                .cmp(&right.name)
                .then_with(|| left.target.cmp(&right.target))
        });
        let rows = outputs
            .iter()
            .map(ForeignOutputBindingV1::canonical_row)
            .collect::<Vec<_>>();
        let model_row = self.model_description.canonical_row();
        let adapter_row = self.adapter.canonical_row();
        let isolation_row = self.isolation_receipt.canonical_row();
        let estimator_hash = hash_domain(
            "org.frankensim.fs-ir.machine.external-adapter-estimator.v1",
            &adapter_row,
        );
        let estimator_identity = format!("external-adapter:{}", estimator_hash.to_hex());
        let receipt = encode_foreign_execution_identity(
            graph.identity(),
            workflow.identity(),
            self.standard,
            &model_row,
            &adapter_row,
            &isolation_row,
            &estimator_identity,
            &rows,
        )
        .map_err(ForeignExecutionRefusalV1::Identity)?;
        Ok(AdmittedForeignExecutionV1 {
            machine_graph_id: graph.identity(),
            workflow_id: workflow.identity(),
            standard: self.standard,
            model_description: self.model_description,
            adapter: self.adapter,
            isolation_receipt: self.isolation_receipt,
            outputs: outputs.into_boxed_slice(),
            estimator_identity: estimator_identity.into_boxed_str(),
            receipt,
        })
    }
}

impl AdmittedForeignExecutionV1 {
    /// Exact Machine graph whose stable targets the outputs reference.
    #[must_use]
    pub const fn machine_graph_id(&self) -> MachineGraphIdV1 {
        self.machine_graph_id
    }

    /// Exact checked workflow authorizing the boundary crossing.
    #[must_use]
    pub const fn workflow_id(&self) -> MachineWorkflowIdV1 {
        self.workflow_id
    }

    /// Exact caller-declared external standard/version coordinate.
    #[must_use]
    pub const fn standard(&self) -> InterchangeStandardV1 {
        self.standard
    }

    /// Caller-supplied imported model-description coordinate.
    #[must_use]
    pub const fn model_description(&self) -> &InteropArtifactRefV1 {
        &self.model_description
    }

    /// Caller-supplied adapter coordinate.
    #[must_use]
    pub const fn adapter(&self) -> &InteropArtifactRefV1 {
        &self.adapter
    }

    /// Caller-supplied nominal isolation receipt coordinate.
    #[must_use]
    pub const fn isolation_receipt(&self) -> &InteropArtifactRefV1 {
        &self.isolation_receipt
    }

    /// Canonically ordered opaque foreign outputs and their stable targets.
    #[must_use]
    pub fn outputs(&self) -> &[ForeignOutputBindingV1] {
        &self.outputs
    }

    /// Forced evidence rank. No stronger variant can be stored in this type.
    #[must_use]
    pub const fn evidence_rank(&self) -> ColorRank {
        ColorRank::Estimated
    }

    /// Deterministic external-adapter estimator identity.
    #[must_use]
    pub fn estimator_identity(&self) -> &str {
        &self.estimator_identity
    }

    /// Foreign execution carries no finite dispersion claim.
    #[must_use]
    pub const fn estimated_dispersion(&self) -> f64 {
        f64::INFINITY
    }

    /// Mandatory policy marker denying native authority inheritance.
    #[must_use]
    pub const fn no_authority_policy(&self) -> &'static str {
        FOREIGN_EXECUTION_NO_AUTHORITY_POLICY_V1
    }

    /// Strong semantic identity of this complete quarantine receipt.
    #[must_use]
    pub const fn identity(&self) -> ForeignExecutionIdV1 {
        self.receipt.id()
    }

    /// Complete canonical-preimage receipt for collision adjudication.
    #[must_use]
    pub const fn identity_receipt(&self) -> IdentityReceipt<ForeignExecutionIdV1> {
        self.receipt
    }
}

#[derive(Debug)]
struct XmlRootAttribute<'a> {
    name: &'a str,
    value: &'a str,
}

#[derive(Debug)]
struct XmlRootStartTag<'a> {
    name: &'a str,
    attributes: Vec<XmlRootAttribute<'a>>,
}

fn preflight_model_description_bytes(
    standard: InterchangeStandardV1,
    bytes: &[u8],
) -> Result<InteropModelDescriptionPreflightV1, ModelDescriptionPreflightRefusalV1> {
    if bytes.len() > MAX_INTEROP_MODEL_DESCRIPTION_BYTES_V1 {
        return Err(ModelDescriptionPreflightRefusalV1::TooLarge {
            actual: bytes.len(),
            max: MAX_INTEROP_MODEL_DESCRIPTION_BYTES_V1,
        });
    }
    let source = core::str::from_utf8(bytes).map_err(|error| {
        ModelDescriptionPreflightRefusalV1::InvalidUtf8 {
            valid_up_to: error.valid_up_to(),
        }
    })?;
    if let Some(offset) = bytes.iter().position(|byte| *byte == 0) {
        return Err(ModelDescriptionPreflightRefusalV1::NulByte { offset });
    }
    for (needle, kind) in [
        (b"<!DOCTYPE".as_slice(), "DOCTYPE"),
        (b"<!ENTITY".as_slice(), "ENTITY"),
    ] {
        if let Some(offset) = find_bytes(bytes, needle) {
            return Err(ModelDescriptionPreflightRefusalV1::ForbiddenDeclaration { kind, offset });
        }
    }

    let root = scan_xml_root_start_tag(source, standard)?;
    validate_model_description_root(standard, &root)?;
    Ok(InteropModelDescriptionPreflightV1 {
        standard,
        content_hash: hash_bytes(bytes),
        byte_len: bytes.len(),
        root_attribute_count: root.attributes.len(),
    })
}

fn scan_xml_root_start_tag(
    source: &str,
    standard: InterchangeStandardV1,
) -> Result<XmlRootStartTag<'_>, ModelDescriptionPreflightRefusalV1> {
    let bytes = source.as_bytes();
    let mut cursor = usize::from(bytes.starts_with(&[0xef, 0xbb, 0xbf])) * 3;
    let has_declaration = bytes.get(cursor..).is_some_and(|tail| {
        tail.starts_with(b"<?xml") && tail.get(5).is_some_and(|byte| is_xml_space(*byte))
    });

    if standard == InterchangeStandardV1::Fmi302 && !has_declaration {
        return Err(ModelDescriptionPreflightRefusalV1::MissingXmlDeclaration);
    }
    if has_declaration {
        let close = find_before_root_limit(bytes, cursor + 5, b"?>")?;
        if standard == InterchangeStandardV1::Fmi302
            && bytes[cursor..close]
                .iter()
                .any(|byte| matches!(byte, b'\r' | b'\n'))
        {
            return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                offset: cursor,
                rule: "FMI XML declaration must remain on the first line",
            });
        }
        let declaration = parse_xml_attributes(source, cursor + 5, close)?;
        require_exact_attribute(&declaration, "version", "1.0")?;
        let encoding = declaration
            .iter()
            .find(|attribute| attribute.name == "encoding")
            .map(|attribute| attribute.value);
        if standard == InterchangeStandardV1::Fmi302 && encoding.is_none() {
            return Err(ModelDescriptionPreflightRefusalV1::MissingAttribute { name: "encoding" });
        }
        if let Some(encoding) = encoding.filter(|encoding| !encoding.eq_ignore_ascii_case("UTF-8"))
        {
            return Err(ModelDescriptionPreflightRefusalV1::WrongAttributeValue {
                name: "encoding".to_owned(),
                expected: "UTF-8",
                actual: encoding.to_owned(),
            });
        }
        cursor = close + 2;
    }

    loop {
        skip_xml_space(bytes, &mut cursor);
        if cursor >= MAX_INTEROP_ROOT_PREFIX_BYTES_V1 {
            return Err(ModelDescriptionPreflightRefusalV1::RootPrefixTooLarge {
                max: MAX_INTEROP_ROOT_PREFIX_BYTES_V1,
            });
        }
        if bytes
            .get(cursor..)
            .is_some_and(|tail| tail.starts_with(b"<!--"))
        {
            let close = find_before_root_limit(bytes, cursor + 4, b"-->")?;
            cursor = close + 3;
            continue;
        }
        if bytes
            .get(cursor..)
            .is_some_and(|tail| tail.starts_with(b"<?"))
        {
            if bytes
                .get(cursor..)
                .is_some_and(|tail| tail.starts_with(b"<?xml"))
            {
                return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                    offset: cursor,
                    rule: "XML declaration must precede whitespace and processing instructions",
                });
            }
            let close = find_before_root_limit(bytes, cursor + 2, b"?>")?;
            cursor = close + 2;
            continue;
        }
        break;
    }

    if bytes.get(cursor) != Some(&b'<') {
        return Err(ModelDescriptionPreflightRefusalV1::Malformed {
            offset: cursor.min(bytes.len()),
            rule: "expected root element start tag",
        });
    }
    let close = find_root_tag_close(bytes, cursor)?;
    let name_start = cursor + 1;
    let name_end = parse_xml_name_end(bytes, name_start, close)?;
    if name_end < close && !is_xml_space(bytes[name_end]) {
        return Err(ModelDescriptionPreflightRefusalV1::Malformed {
            offset: name_end,
            rule: "expected whitespace after root element name",
        });
    }
    let attributes = parse_xml_attributes(source, name_end, close)?;
    Ok(XmlRootStartTag {
        name: &source[name_start..name_end],
        attributes,
    })
}

fn validate_model_description_root(
    standard: InterchangeStandardV1,
    root: &XmlRootStartTag<'_>,
) -> Result<(), ModelDescriptionPreflightRefusalV1> {
    match standard {
        InterchangeStandardV1::Fmi302 => {
            if root.name != standard.model_description_root() {
                return Err(ModelDescriptionPreflightRefusalV1::WrongRoot {
                    expected: standard.model_description_root(),
                    actual: root.name.to_owned(),
                });
            }
            if let Some(namespace) = root
                .attributes
                .iter()
                .find(|attribute| attribute.name == "xmlns")
                .map(|attribute| attribute.value)
                .filter(|namespace| !namespace.is_empty())
            {
                return Err(ModelDescriptionPreflightRefusalV1::WrongAttributeValue {
                    name: "xmlns".to_owned(),
                    expected: "",
                    actual: namespace.to_owned(),
                });
            }
            require_exact_attribute(
                &root.attributes,
                "fmiVersion",
                standard.model_description_version(),
            )?;
            require_nonempty_attribute(&root.attributes, "modelName")?;
            require_nonempty_attribute(&root.attributes, "instantiationToken")?;
        }
        InterchangeStandardV1::Ssp20 => {
            let namespace_attribute = match root.name.split_once(':') {
                None if root.name == standard.model_description_root() => "xmlns".to_owned(),
                Some((prefix, local))
                    if !prefix.is_empty()
                        && !matches!(prefix, "xml" | "xmlns")
                        && !local.contains(':')
                        && local == standard.model_description_root() =>
                {
                    format!("xmlns:{prefix}")
                }
                _ => {
                    return Err(ModelDescriptionPreflightRefusalV1::WrongRoot {
                        expected: standard.model_description_root(),
                        actual: root.name.to_owned(),
                    });
                }
            };
            let namespace = root
                .attributes
                .iter()
                .find(|attribute| attribute.name == namespace_attribute)
                .map(|attribute| attribute.value)
                .ok_or(ModelDescriptionPreflightRefusalV1::MissingAttribute {
                    name: "root namespace declaration",
                })?;
            if namespace != SSP20_SYSTEM_STRUCTURE_NAMESPACE_V1 {
                return Err(ModelDescriptionPreflightRefusalV1::WrongAttributeValue {
                    name: namespace_attribute,
                    expected: SSP20_SYSTEM_STRUCTURE_NAMESPACE_V1,
                    actual: namespace.to_owned(),
                });
            }
            require_exact_attribute(
                &root.attributes,
                "version",
                standard.model_description_version(),
            )?;
            require_nonempty_attribute(&root.attributes, "name")?;
        }
    }
    Ok(())
}

fn require_attribute<'a>(
    attributes: &[XmlRootAttribute<'a>],
    name: &'static str,
) -> Result<&'a str, ModelDescriptionPreflightRefusalV1> {
    attributes
        .iter()
        .find(|attribute| attribute.name == name)
        .map(|attribute| attribute.value)
        .ok_or(ModelDescriptionPreflightRefusalV1::MissingAttribute { name })
}

fn require_nonempty_attribute(
    attributes: &[XmlRootAttribute<'_>],
    name: &'static str,
) -> Result<(), ModelDescriptionPreflightRefusalV1> {
    if require_attribute(attributes, name)?.is_empty() {
        return Err(ModelDescriptionPreflightRefusalV1::EmptyAttribute { name });
    }
    Ok(())
}

fn require_exact_attribute(
    attributes: &[XmlRootAttribute<'_>],
    name: &'static str,
    expected: &'static str,
) -> Result<(), ModelDescriptionPreflightRefusalV1> {
    let actual = require_attribute(attributes, name)?;
    if actual != expected {
        return Err(ModelDescriptionPreflightRefusalV1::WrongAttributeValue {
            name: name.to_owned(),
            expected,
            actual: actual.to_owned(),
        });
    }
    Ok(())
}

fn parse_xml_attributes<'a>(
    source: &'a str,
    mut cursor: usize,
    end: usize,
) -> Result<Vec<XmlRootAttribute<'a>>, ModelDescriptionPreflightRefusalV1> {
    let bytes = source.as_bytes();
    let mut attributes = Vec::new();
    while cursor < end {
        let before_space = cursor;
        skip_xml_space_until(bytes, &mut cursor, end);
        if cursor == end {
            break;
        }
        if cursor == before_space {
            return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                offset: cursor,
                rule: "expected whitespace before attribute",
            });
        }
        if bytes[cursor] == b'/' {
            return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                offset: cursor,
                rule: "model-description root cannot be self-closing",
            });
        }
        let name_start = cursor;
        let name_end = parse_xml_name_end(bytes, name_start, end)?;
        cursor = name_end;
        skip_xml_space_until(bytes, &mut cursor, end);
        if bytes.get(cursor) != Some(&b'=') {
            return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                offset: cursor.min(end),
                rule: "expected equals sign after attribute name",
            });
        }
        cursor += 1;
        skip_xml_space_until(bytes, &mut cursor, end);
        let quote = *bytes
            .get(cursor)
            .ok_or(ModelDescriptionPreflightRefusalV1::Malformed {
                offset: cursor.min(end),
                rule: "expected quoted attribute value",
            })?;
        if !matches!(quote, b'\'' | b'"') {
            return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                offset: cursor,
                rule: "expected single- or double-quoted attribute value",
            });
        }
        cursor += 1;
        let value_start = cursor;
        while cursor < end && bytes[cursor] != quote {
            if bytes[cursor] == b'<' {
                return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                    offset: cursor,
                    rule: "raw less-than sign is forbidden in an attribute value",
                });
            }
            cursor += 1;
        }
        if cursor == end {
            return Err(ModelDescriptionPreflightRefusalV1::Malformed {
                offset: cursor,
                rule: "unterminated attribute value",
            });
        }
        let name = &source[name_start..name_end];
        if attributes
            .iter()
            .any(|attribute: &XmlRootAttribute<'_>| attribute.name == name)
        {
            return Err(ModelDescriptionPreflightRefusalV1::DuplicateAttribute {
                name: name.to_owned(),
            });
        }
        if attributes.len() == MAX_INTEROP_ROOT_ATTRIBUTES_V1 {
            return Err(ModelDescriptionPreflightRefusalV1::TooManyAttributes {
                actual: attributes.len() + 1,
                max: MAX_INTEROP_ROOT_ATTRIBUTES_V1,
            });
        }
        attributes.push(XmlRootAttribute {
            name,
            value: &source[value_start..cursor],
        });
        cursor += 1;
    }
    Ok(attributes)
}

fn parse_xml_name_end(
    bytes: &[u8],
    start: usize,
    end: usize,
) -> Result<usize, ModelDescriptionPreflightRefusalV1> {
    let Some(&first) = bytes.get(start).filter(|_| start < end) else {
        return Err(ModelDescriptionPreflightRefusalV1::Malformed {
            offset: start.min(end),
            rule: "missing XML name",
        });
    };
    if !is_xml_name_start(first) {
        return Err(ModelDescriptionPreflightRefusalV1::Malformed {
            offset: start,
            rule: "XML name must start with an ASCII letter, underscore, or colon",
        });
    }
    let mut cursor = start + 1;
    while cursor < end && is_xml_name_continue(bytes[cursor]) {
        cursor += 1;
    }
    Ok(cursor)
}

const fn is_xml_name_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || matches!(byte, b'_' | b':')
}

const fn is_xml_name_continue(byte: u8) -> bool {
    is_xml_name_start(byte) || byte.is_ascii_digit() || matches!(byte, b'-' | b'.')
}

fn skip_xml_space(bytes: &[u8], cursor: &mut usize) {
    let limit = bytes.len().min(MAX_INTEROP_ROOT_PREFIX_BYTES_V1);
    while *cursor < limit && is_xml_space(bytes[*cursor]) {
        *cursor += 1;
    }
}

fn skip_xml_space_until(bytes: &[u8], cursor: &mut usize, end: usize) {
    while *cursor < end && is_xml_space(bytes[*cursor]) {
        *cursor += 1;
    }
}

const fn is_xml_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
}

fn find_root_tag_close(
    bytes: &[u8],
    start: usize,
) -> Result<usize, ModelDescriptionPreflightRefusalV1> {
    let limit = bytes.len().min(MAX_INTEROP_ROOT_PREFIX_BYTES_V1);
    let mut cursor = start + 1;
    let mut quote = None;
    while cursor < limit {
        match (quote, bytes[cursor]) {
            (Some(open), byte) if byte == open => quote = None,
            (None, byte @ (b'\'' | b'"')) => quote = Some(byte),
            (None, b'>') => return Ok(cursor),
            _ => {}
        }
        cursor += 1;
    }
    if bytes.len() >= MAX_INTEROP_ROOT_PREFIX_BYTES_V1 {
        Err(ModelDescriptionPreflightRefusalV1::RootPrefixTooLarge {
            max: MAX_INTEROP_ROOT_PREFIX_BYTES_V1,
        })
    } else {
        Err(ModelDescriptionPreflightRefusalV1::Malformed {
            offset: bytes.len(),
            rule: "unterminated root start tag",
        })
    }
}

fn find_before_root_limit(
    bytes: &[u8],
    start: usize,
    needle: &[u8],
) -> Result<usize, ModelDescriptionPreflightRefusalV1> {
    let limit = bytes.len().min(MAX_INTEROP_ROOT_PREFIX_BYTES_V1);
    if start <= limit
        && needle.len() <= limit.saturating_sub(start)
        && let Some(relative) = find_bytes(&bytes[start..limit], needle)
    {
        return Ok(start + relative);
    }
    if bytes.len() >= MAX_INTEROP_ROOT_PREFIX_BYTES_V1 {
        Err(ModelDescriptionPreflightRefusalV1::RootPrefixTooLarge {
            max: MAX_INTEROP_ROOT_PREFIX_BYTES_V1,
        })
    } else {
        Err(ModelDescriptionPreflightRefusalV1::Malformed {
            offset: bytes.len(),
            rule: "unterminated XML declaration, comment, or processing instruction",
        })
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn encode_workflow_identity(
    graph: MachineGraphIdV1,
    rows: &[Vec<u8>],
) -> Result<IdentityReceipt<MachineWorkflowIdV1>, CanonicalError> {
    CanonicalEncoder::<MachineWorkflowIdV1, _>::new(WORKFLOW_IDENTITY_LIMITS, NeverCancel)?
        .u64(
            Field::new(0, "workflow-schema-version"),
            u64::from(MACHINE_WORKFLOW_SCHEMA_VERSION_V1),
        )?
        .u64(
            Field::new(1, "frankenscript-ir-version"),
            u64::from(IR_VERSION),
        )?
        .bytes(Field::new(2, "machine-graph"), graph.as_bytes())?
        .ordered_bytes(
            Field::new(3, "ordered-stage-artifacts"),
            rows.len() as u64,
            rows.iter().map(Vec::as_slice),
        )?
        .finish()
}

#[allow(clippy::too_many_arguments)]
fn encode_foreign_execution_identity(
    graph: MachineGraphIdV1,
    workflow: MachineWorkflowIdV1,
    standard: InterchangeStandardV1,
    model_description: &[u8],
    adapter: &[u8],
    isolation_receipt: &[u8],
    estimator_identity: &str,
    outputs: &[Vec<u8>],
) -> Result<IdentityReceipt<ForeignExecutionIdV1>, CanonicalError> {
    CanonicalEncoder::<ForeignExecutionIdV1, _>::new(
        FOREIGN_EXECUTION_IDENTITY_LIMITS,
        NeverCancel,
    )?
    .u64(
        Field::new(0, "foreign-execution-schema-version"),
        u64::from(FOREIGN_EXECUTION_SCHEMA_VERSION_V1),
    )?
    .u64(
        Field::new(1, "frankenscript-ir-version"),
        u64::from(IR_VERSION),
    )?
    .bytes(Field::new(2, "machine-graph"), graph.as_bytes())?
    .bytes(Field::new(3, "machine-workflow"), workflow.as_bytes())?
    .u64(Field::new(4, "interchange-standard"), standard.code())?
    .bytes(Field::new(5, "model-description"), model_description)?
    .bytes(Field::new(6, "adapter"), adapter)?
    .bytes(Field::new(7, "isolation-receipt"), isolation_receipt)?
    .u64(
        Field::new(8, "color-algebra-version"),
        u64::from(COLOR_ALGEBRA_VERSION),
    )?
    .u64(
        Field::new(9, "evidence-rank"),
        FOREIGN_ESTIMATED_RANK_CODE_V1,
    )?
    .utf8(Field::new(10, "estimator-identity"), estimator_identity)?
    .u64(
        Field::new(11, "estimated-dispersion-bits"),
        f64::INFINITY.to_bits(),
    )?
    .utf8(
        Field::new(12, "no-authority-policy"),
        FOREIGN_EXECUTION_NO_AUTHORITY_POLICY_V1,
    )?
    .ordered_bytes(
        Field::new(13, "canonical-output-bindings"),
        outputs.len() as u64,
        outputs.iter().map(Vec::as_slice),
    )?
    .finish()
}

fn append_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// Fail-closed refusal from exporting an admitted Machine graph as SSP 2.0 XML.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ssp20ExportRefusalV1 {
    /// Export system name was empty or whitespace-only.
    EmptySystemName,
    /// Export system name exceeded the public byte bound.
    SystemNameTooLong {
        /// Submitted UTF-8 byte length.
        actual: usize,
        /// Versioned maximum byte length.
        max: usize,
    },
    /// Export system name contained a control byte not permitted in attributes.
    ForbiddenSystemNameCharacter {
        /// Byte offset in the submitted name.
        offset: usize,
        /// Offending byte.
        byte: u8,
    },
    /// Supplied workflow was admitted against a different Machine graph.
    WorkflowGraphMismatch {
        /// Graph bound to the supplied workflow.
        workflow_graph: MachineGraphIdV1,
        /// Exact supplied admitted graph.
        supplied_graph: MachineGraphIdV1,
    },
    /// Rendered SSP 2.0 XML exceeded the bounded model-description cap.
    ExportTooLarge {
        /// Rendered byte length.
        actual: usize,
        /// Versioned maximum byte length.
        max: usize,
    },
    /// Internal preflight invariant failed on the exported SSP 2.0 bytes.
    PreflightInvariantFailed(ModelDescriptionPreflightRefusalV1),
}

impl Ssp20ExportRefusalV1 {
    /// Stable diagnostic rule code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptySystemName => "Ssp20ExportEmptySystemName",
            Self::SystemNameTooLong { .. } => "Ssp20ExportSystemNameTooLong",
            Self::ForbiddenSystemNameCharacter { .. } => "Ssp20ExportForbiddenNameByte",
            Self::WorkflowGraphMismatch { .. } => "Ssp20ExportWorkflowGraphMismatch",
            Self::ExportTooLarge { .. } => "Ssp20ExportTooLarge",
            Self::PreflightInvariantFailed(_) => "Ssp20ExportPreflightFailed",
        }
    }

    /// Actionable deterministic repair hint.
    #[must_use]
    pub const fn fix(&self) -> &'static str {
        match self {
            Self::EmptySystemName
            | Self::SystemNameTooLong { .. }
            | Self::ForbiddenSystemNameCharacter { .. } => {
                "supply a non-empty, control-free SSP 2.0 system name within the byte cap"
            }
            Self::WorkflowGraphMismatch { .. } => {
                "supply either no workflow or one admitted against the exact exported Machine graph"
            }
            Self::ExportTooLarge { .. } => {
                "partition the Machine graph before exporting within the bounded SSP 2.0 byte cap"
            }
            Self::PreflightInvariantFailed(_) => {
                "inspect the preflight refusal and repair the SSP 2.0 root coordinate"
            }
        }
    }
}

impl fmt::Display for Ssp20ExportRefusalV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySystemName => {
                formatter.write_str("SSP 2.0 export system name must not be empty")
            }
            Self::SystemNameTooLong { actual, max } => write!(
                formatter,
                "SSP 2.0 export system name has {actual} bytes; maximum is {max}"
            ),
            Self::ForbiddenSystemNameCharacter { offset, byte } => write!(
                formatter,
                "SSP 2.0 export system name contains forbidden control byte 0x{byte:02x} at offset {offset}"
            ),
            Self::WorkflowGraphMismatch { .. } => {
                formatter.write_str("workflow supplied to SSP 2.0 export belongs to another Machine graph")
            }
            Self::ExportTooLarge { actual, max } => write!(
                formatter,
                "exported SSP 2.0 document has {actual} bytes; maximum is {max}"
            ),
            Self::PreflightInvariantFailed(err) => {
                write!(formatter, "exported SSP 2.0 failed structural preflight: {err}")
            }
        }
    }
}

impl std::error::Error for Ssp20ExportRefusalV1 {}

/// Pure-Rust deterministic SSP 2.0 export preserving durable Machine-IR identity.
///
/// The exported XML carries every subsystem, terminal, state slot, owned
/// geometry/contact handle, and directed relation together with exact 64-hex
/// FrankenSim durable identities in `org.frankensim.machine-ir.identity.v1`
/// annotations, and is self-checked through the SSP 2.0 structural preflight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ssp20MachineExportV1 {
    system_name: Box<str>,
    machine_graph_id: MachineGraphIdV1,
    workflow_id: Option<MachineWorkflowIdV1>,
    xml: String,
    content_hash: ContentHash,
    preflight: InteropModelDescriptionPreflightV1,
    component_count: usize,
    connector_count: usize,
    connection_count: usize,
}

impl Ssp20MachineExportV1 {
    /// Exported SSP 2.0 system name.
    #[must_use]
    pub fn system_name(&self) -> &str {
        &self.system_name
    }

    /// Exact admitted Machine graph identity embedded in the export.
    #[must_use]
    pub const fn machine_graph_id(&self) -> MachineGraphIdV1 {
        self.machine_graph_id
    }

    /// Exact admitted workflow identity embedded in the export, when supplied.
    #[must_use]
    pub const fn workflow_id(&self) -> Option<MachineWorkflowIdV1> {
        self.workflow_id
    }

    /// Complete deterministic UTF-8 SSP 2.0 `SystemStructureDescription` XML.
    #[must_use]
    pub fn xml(&self) -> &str {
        &self.xml
    }

    /// Raw UTF-8 bytes of the exported SSP 2.0 document.
    #[must_use]
    pub fn xml_bytes(&self) -> &[u8] {
        self.xml.as_bytes()
    }

    /// Deterministic BLAKE3 content hash of the exact exported XML bytes.
    #[must_use]
    pub const fn content_hash(&self) -> ContentHash {
        self.content_hash
    }

    /// Structural preflight receipt proving the exported bytes conform to the
    /// SSP 2.0 root-coordinate boundary checked on import.
    #[must_use]
    pub const fn preflight(&self) -> InteropModelDescriptionPreflightV1 {
        self.preflight
    }

    /// Number of exported SSP `<Component>` elements (one per subsystem).
    #[must_use]
    pub const fn component_count(&self) -> usize {
        self.component_count
    }

    /// Number of exported SSP `<Connector>` elements (one per terminal).
    #[must_use]
    pub const fn connector_count(&self) -> usize {
        self.connector_count
    }

    /// Number of exported SSP `<Connection>` elements (one per relation).
    #[must_use]
    pub const fn connection_count(&self) -> usize {
        self.connection_count
    }

    /// Build an exact [`InteropArtifactRefV1`] referencing these exported SSP
    /// bytes for round-trip consumption or ledger recording.
    ///
    /// # Errors
    /// Refuses a noncanonical artifact namespace.
    pub fn artifact_ref(
        &self,
        namespace: impl Into<String>,
    ) -> Result<InteropArtifactRefV1, InteropReferenceErrorV1> {
        let schema_version = NonZeroU64::new(u64::from(SSP20_EXPORT_SCHEMA_VERSION_V1))
            .expect("SSP20_EXPORT_SCHEMA_VERSION_V1 is nonzero");
        InteropArtifactRefV1::new(namespace, schema_version, self.content_hash)
    }
}

/// Export an admitted Machine graph (and optional checked workflow) to
/// deterministic SSP 2.0 `SystemStructureDescription` XML without losing
/// durable FrankenSim identities.
///
/// # Errors
/// Refuses an invalid system name, a workflow bound to another Machine graph,
/// or an export exceeding [`MAX_INTEROP_MODEL_DESCRIPTION_BYTES_V1`].
#[allow(clippy::too_many_lines)]
pub fn export_machine_graph_ssp20_v1(
    graph: &AdmittedMachineGraph,
    system_name: &str,
    workflow: Option<&AdmittedMachineWorkflowV1>,
) -> Result<Ssp20MachineExportV1, Ssp20ExportRefusalV1> {
    if system_name.trim().is_empty() {
        return Err(Ssp20ExportRefusalV1::EmptySystemName);
    }
    if system_name.len() > MAX_SSP20_EXPORT_NAME_BYTES_V1 {
        return Err(Ssp20ExportRefusalV1::SystemNameTooLong {
            actual: system_name.len(),
            max: MAX_SSP20_EXPORT_NAME_BYTES_V1,
        });
    }
    for (offset, byte) in system_name.bytes().enumerate() {
        if byte < 0x20 || byte == 0x7f {
            return Err(Ssp20ExportRefusalV1::ForbiddenSystemNameCharacter { offset, byte });
        }
    }
    if let Some(wf) = workflow
        && wf.machine_graph_id() != graph.identity()
    {
        return Err(Ssp20ExportRefusalV1::WorkflowGraphMismatch {
            workflow_graph: wf.machine_graph_id(),
            supplied_graph: graph.identity(),
        });
    }

    let mut subsystems: Vec<_> = graph.subsystems().iter().collect();
    subsystems.sort_by(|a, b| a.id.canonical_key().cmp(b.id.canonical_key()));

    let mut terminals_by_owner: BTreeMap<&str, Vec<_>> = BTreeMap::new();
    let mut terminal_owner_by_key: BTreeMap<&str, &str> = BTreeMap::new();
    for terminal in graph.terminals() {
        terminals_by_owner
            .entry(terminal.owner.canonical_key())
            .or_default()
            .push(terminal);
        terminal_owner_by_key.insert(
            terminal.id.canonical_key(),
            terminal.owner.canonical_key(),
        );
    }
    for list in terminals_by_owner.values_mut() {
        list.sort_by(|a, b| a.id.canonical_key().cmp(b.id.canonical_key()));
    }

    let mut relations: Vec<_> = graph.relations().iter().collect();
    relations.sort_by(|a, b| a.id.canonical_key().cmp(b.id.canonical_key()));

    let mut clocks: Vec<_> = graph.clocks().iter().collect();
    clocks.sort_by(|a, b| a.id.canonical_key().cmp(b.id.canonical_key()));

    let mut ports: Vec<_> = graph.ports().iter().collect();
    ports.sort_by(|a, b| a.id.canonical_key().cmp(b.id.canonical_key()));

    let mut materials: Vec<_> = graph.materials().iter().collect();
    materials.sort_by(|a, b| {
        material_target_key(&a.target).cmp(material_target_key(&b.target))
    });

    let mut interfaces: Vec<_> = graph.interfaces().iter().collect();
    interfaces.sort_by(|a, b| a.id.canonical_key().cmp(b.id.canonical_key()));

    let escaped_name = xml_escape_attr(system_name);
    let graph_hex = graph.identity().to_hex();
    let mut xml = String::with_capacity(2_048);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        xml,
        "<SystemStructureDescription xmlns=\"{SSP20_SYSTEM_STRUCTURE_NAMESPACE_V1}\" version=\"2.0\" name=\"{escaped_name}\">"
    );
    let _ = writeln!(xml, "  <System name=\"{escaped_name}\">");

    xml.push_str("    <Elements>\n");
    for subsystem in &subsystems {
        let sub_key = xml_escape_attr(subsystem.id.canonical_key());
        let sub_hex = subsystem.id.identity().to_hex();
        let model_ns = xml_escape_attr(subsystem.model.namespace());
        let model_ver = subsystem.model.schema_version().get();
        let model_hex = hex_32(&subsystem.model.semantic_digest());
        let _ = writeln!(
            xml,
            "      <Component type=\"application/x-frankensim-subsystem\" name=\"{sub_key}\" source=\"frankensim://{model_ns}@v{model_ver}#{model_hex}\">"
        );

        let owned_terminals = terminals_by_owner
            .get(subsystem.id.canonical_key())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        xml.push_str("        <Connectors>\n");
        for term in owned_terminals {
            let term_key = xml_escape_attr(term.id.canonical_key());
            let term_hex = term.id.identity().to_hex();
            let ssp_kind = match term.causality {
                TerminalCausality::Input | TerminalCausality::ExternalInput => "input",
                TerminalCausality::Output => "output",
            };
            let fs_causality = match term.causality {
                TerminalCausality::Input => "input",
                TerminalCausality::Output => "output",
                TerminalCausality::ExternalInput => "external-input",
            };
            let clock_key = xml_escape_attr(term.clock.canonical_key());
            let frame_key = xml_escape_attr(term.frame.canonical_key());
            let dims = term.quantity.dims().0;
            let shape = format_terminal_shape(term.shape);
            let _ = writeln!(
                xml,
                "          <Connector name=\"{term_key}\" kind=\"{ssp_kind}\">"
            );
            xml.push_str("            <Real/>\n");
            xml.push_str("            <Annotations>\n");
            let _ = writeln!(
                xml,
                "              <Annotation type=\"{SSP20_FRANKENSIM_ANNOTATION_TYPE_V1}\">"
            );
            let _ = writeln!(
                xml,
                "                <FrankenSimTerminal id=\"{term_hex}\" key=\"{term_key}\" causality=\"{fs_causality}\" clock=\"{clock_key}\" frame=\"{frame_key}\" dims=\"{},{},{},{},{},{}\" shape=\"{shape}\"/>",
                dims[0], dims[1], dims[2], dims[3], dims[4], dims[5]
            );
            xml.push_str("              </Annotation>\n");
            xml.push_str("            </Annotations>\n");
            xml.push_str("          </Connector>\n");
        }
        xml.push_str("        </Connectors>\n");

        xml.push_str("        <Annotations>\n");
        let _ = writeln!(
            xml,
            "          <Annotation type=\"{SSP20_FRANKENSIM_ANNOTATION_TYPE_V1}\">"
        );
        let _ = writeln!(
            xml,
            "            <FrankenSimSubsystem id=\"{sub_hex}\" key=\"{sub_key}\" modelNamespace=\"{model_ns}\" modelVersion=\"{model_ver}\" modelDigest=\"{model_hex}\">"
        );

        let mut bodies: Vec<_> = subsystem.bodies.iter().collect();
        bodies.sort_by(|a, b| a.canonical_key().cmp(b.canonical_key()));
        for body in bodies {
            let _ = writeln!(
                xml,
                "              <Body key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(body.canonical_key()),
                body.identity().to_hex()
            );
        }
        let mut patches: Vec<_> = subsystem.surface_patches.iter().collect();
        patches.sort_by(|a, b| a.canonical_key().cmp(b.canonical_key()));
        for patch in patches {
            let _ = writeln!(
                xml,
                "              <SurfacePatch key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(patch.canonical_key()),
                patch.identity().to_hex()
            );
        }
        let mut features: Vec<_> = subsystem.contact_features.iter().collect();
        features.sort_by(|a, b| a.canonical_key().cmp(b.canonical_key()));
        for feat in features {
            let _ = writeln!(
                xml,
                "              <ContactFeature key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(feat.canonical_key()),
                feat.identity().to_hex()
            );
        }
        let mut states: Vec<_> = subsystem.state_slots.iter().collect();
        states.sort_by(|a, b| a.canonical_key().cmp(b.canonical_key()));
        for state in states {
            let _ = writeln!(
                xml,
                "              <StateSlot key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(state.canonical_key()),
                state.identity().to_hex()
            );
        }

        xml.push_str("            </FrankenSimSubsystem>\n");
        xml.push_str("          </Annotation>\n");
        xml.push_str("        </Annotations>\n");
        xml.push_str("      </Component>\n");
    }
    xml.push_str("    </Elements>\n");

    xml.push_str("    <Connections>\n");
    for rel in &relations {
        let src_key = rel.source.canonical_key();
        let dst_key = rel.target.canonical_key();
        let src_owner = terminal_owner_by_key.get(src_key).copied().unwrap_or("");
        let dst_owner = terminal_owner_by_key.get(dst_key).copied().unwrap_or("");
        let rel_key = xml_escape_attr(rel.id.canonical_key());
        let rel_hex = rel.id.identity().to_hex();
        let _ = writeln!(
            xml,
            "      <Connection startElement=\"{}\" startConnector=\"{}\" endElement=\"{}\" endConnector=\"{}\">",
            xml_escape_attr(src_owner),
            xml_escape_attr(src_key),
            xml_escape_attr(dst_owner),
            xml_escape_attr(dst_key)
        );
        xml.push_str("        <Annotations>\n");
        let _ = writeln!(
            xml,
            "          <Annotation type=\"{SSP20_FRANKENSIM_ANNOTATION_TYPE_V1}\">"
        );
        match &rel.mode {
            RelationMode::Algebraic { solve_policy } => {
                let policy_attr = solve_policy.as_ref().map_or_else(String::new, |p| {
                    format!(
                        " solvePolicy=\"{}@v{}#{}\"",
                        xml_escape_attr(p.namespace()),
                        p.schema_version().get(),
                        hex_32(&p.semantic_digest())
                    )
                });
                let _ = writeln!(
                    xml,
                    "            <FrankenSimRelation id=\"{rel_hex}\" key=\"{rel_key}\" mode=\"algebraic\"{policy_attr}/>"
                );
            }
            RelationMode::Stateful { state_slot } => {
                let _ = writeln!(
                    xml,
                    "            <FrankenSimRelation id=\"{rel_hex}\" key=\"{rel_key}\" mode=\"stateful\" stateSlotKey=\"{}\" stateSlotId=\"{}\"/>",
                    xml_escape_attr(state_slot.canonical_key()),
                    state_slot.identity().to_hex()
                );
            }
        }
        xml.push_str("          </Annotation>\n");
        xml.push_str("        </Annotations>\n");
        xml.push_str("      </Connection>\n");
    }
    xml.push_str("    </Connections>\n");
    xml.push_str("  </System>\n");

    xml.push_str("  <Annotations>\n");
    let _ = writeln!(
        xml,
        "    <Annotation type=\"{SSP20_FRANKENSIM_ANNOTATION_TYPE_V1}\">"
    );
    let workflow_attr = workflow.map_or_else(String::new, |wf| {
        format!(" workflowId=\"{}\"", wf.identity().to_hex())
    });
    let _ = writeln!(
        xml,
        "      <FrankenSimMachineIdentity schemaVersion=\"{SSP20_EXPORT_SCHEMA_VERSION_V1}\" irVersion=\"{IR_VERSION}\" machineGraphId=\"{graph_hex}\"{workflow_attr} clocks=\"{}\" ports=\"{}\" materials=\"{}\" interfaces=\"{}\">",
        clocks.len(),
        ports.len(),
        materials.len(),
        interfaces.len()
    );
    for clock in &clocks {
        let mode = match clock.clock {
            MachineClock::Continuous => "continuous".to_owned(),
            MachineClock::Periodic {
                period_ns,
                phase_ns,
            } => format!("periodic:{}:{}", period_ns.get(), phase_ns),
            MachineClock::EventDriven => "event-driven".to_owned(),
        };
        let _ = writeln!(
            xml,
            "        <Clock key=\"{}\" id=\"{}\" mode=\"{mode}\"/>",
            xml_escape_attr(clock.id.canonical_key()),
            clock.id.identity().to_hex()
        );
    }
    for port in &ports {
        let _ = writeln!(
            xml,
            "        <Port key=\"{}\" id=\"{}\" owner=\"{}\" effort=\"{}\" flow=\"{}\"/>",
            xml_escape_attr(port.id.canonical_key()),
            port.id.identity().to_hex(),
            xml_escape_attr(port.owner.canonical_key()),
            xml_escape_attr(port.effort.canonical_key()),
            xml_escape_attr(port.flow.canonical_key())
        );
    }
    for mat in &materials {
        let (target_kind, target_key, target_hex) = match &mat.target {
            MaterialTarget::Body(id) => ("body", id.canonical_key(), id.identity().to_hex()),
            MaterialTarget::SurfacePatch(id) => {
                ("surface-patch", id.canonical_key(), id.identity().to_hex())
            }
        };
        let _ = writeln!(
            xml,
            "        <MaterialBinding targetKind=\"{target_kind}\" targetKey=\"{}\" targetId=\"{target_hex}\" material=\"{}@v{}#{}\"/>",
            xml_escape_attr(target_key),
            xml_escape_attr(mat.material.namespace()),
            mat.material.schema_version().get(),
            hex_32(&mat.material.semantic_digest())
        );
    }
    for iface in &interfaces {
        let _ = writeln!(
            xml,
            "        <InterfaceBinding key=\"{}\" id=\"{}\" negative=\"{}\" positive=\"{}\" card=\"{}@v{}#{}\"/>",
            xml_escape_attr(iface.id.canonical_key()),
            iface.id.identity().to_hex(),
            xml_escape_attr(iface.negative.canonical_key()),
            xml_escape_attr(iface.positive.canonical_key()),
            xml_escape_attr(iface.interface.namespace()),
            iface.interface.schema_version().get(),
            hex_32(&iface.interface.semantic_digest())
        );
    }
    xml.push_str("      </FrankenSimMachineIdentity>\n");
    xml.push_str("    </Annotation>\n");
    xml.push_str("  </Annotations>\n");
    xml.push_str("</SystemStructureDescription>\n");

    if xml.len() > MAX_INTEROP_MODEL_DESCRIPTION_BYTES_V1 {
        return Err(Ssp20ExportRefusalV1::ExportTooLarge {
            actual: xml.len(),
            max: MAX_INTEROP_MODEL_DESCRIPTION_BYTES_V1,
        });
    }

    let preflight = preflight_model_description_bytes(InterchangeStandardV1::Ssp20, xml.as_bytes())
        .map_err(Ssp20ExportRefusalV1::PreflightInvariantFailed)?;
    let content_hash = preflight.content_hash();

    Ok(Ssp20MachineExportV1 {
        system_name: system_name.into(),
        machine_graph_id: graph.identity(),
        workflow_id: workflow.map(AdmittedMachineWorkflowV1::identity),
        xml,
        content_hash,
        preflight,
        component_count: subsystems.len(),
        connector_count: graph.terminals().len(),
        connection_count: relations.len(),
    })
}

/// Verify that an exported SSP 2.0 XML document preserves the exact durable
/// identity of an admitted Machine graph (and optional workflow) across every
/// subsystem, terminal, state slot, owned geometry handle, and relation.
#[must_use]
pub fn ssp20_export_preserves_machine_identity_v1(
    xml: &str,
    graph: &AdmittedMachineGraph,
    workflow: Option<&AdmittedMachineWorkflowV1>,
) -> bool {
    let graph_needle = format!("machineGraphId=\"{}\"", graph.identity().to_hex());
    if !xml.contains(&graph_needle) {
        return false;
    }
    if let Some(wf) = workflow {
        let wf_needle = format!("workflowId=\"{}\"", wf.identity().to_hex());
        if !xml.contains(&wf_needle) {
            return false;
        }
    }
    for sub in graph.subsystems() {
        let sub_needle = format!(
            "id=\"{}\" key=\"{}\"",
            sub.id.identity().to_hex(),
            xml_escape_attr(sub.id.canonical_key())
        );
        if !xml.contains(&sub_needle) {
            return false;
        }
        for body in &sub.bodies {
            let needle = format!(
                "<Body key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(body.canonical_key()),
                body.identity().to_hex()
            );
            if !xml.contains(&needle) {
                return false;
            }
        }
        for patch in &sub.surface_patches {
            let needle = format!(
                "<SurfacePatch key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(patch.canonical_key()),
                patch.identity().to_hex()
            );
            if !xml.contains(&needle) {
                return false;
            }
        }
        for feat in &sub.contact_features {
            let needle = format!(
                "<ContactFeature key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(feat.canonical_key()),
                feat.identity().to_hex()
            );
            if !xml.contains(&needle) {
                return false;
            }
        }
        for state in &sub.state_slots {
            let needle = format!(
                "<StateSlot key=\"{}\" id=\"{}\"/>",
                xml_escape_attr(state.canonical_key()),
                state.identity().to_hex()
            );
            if !xml.contains(&needle) {
                return false;
            }
        }
    }
    for term in graph.terminals() {
        let needle = format!(
            "<FrankenSimTerminal id=\"{}\" key=\"{}\"",
            term.id.identity().to_hex(),
            xml_escape_attr(term.id.canonical_key())
        );
        if !xml.contains(&needle) {
            return false;
        }
    }
    for rel in graph.relations() {
        let needle = format!(
            "<FrankenSimRelation id=\"{}\" key=\"{}\"",
            rel.id.identity().to_hex(),
            xml_escape_attr(rel.id.canonical_key())
        );
        if !xml.contains(&needle) {
            return false;
        }
    }
    true
}

/// Geometric predicate attaching a durable Machine-IR surface patch and
/// `fs-scenario` boundary-condition region name to an implicit-geometry
/// region rather than a fragile B-rep face index.
///
/// Because membership is defined by spatial bounds and optional outward-normal
/// orientation on the zero-level boundary `|phi(x)| <= boundary_tolerance_m`,
/// a topology-changing parameter sweep (adding holes, splitting faces, merging
/// features) preserves the binding without orphaning the boundary condition as
/// long as non-empty boundary support remains inside the predicate.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionPredicateSpecV1 {
    /// Durable Machine-IR surface patch identity owned by the admitted graph.
    pub surface_patch: SurfacePatchId,
    /// Canonical `fs-scenario` BC region name attached to this predicate.
    pub scenario_region: String,
    /// Axis-aligned search box defining the spatial predicate region (metres).
    pub bounds: Aabb,
    /// Positive band half-width around the zero level set (metres).
    pub boundary_tolerance_m: f64,
    /// Optional outward unit-normal orientation filter `(unit_direction, min_cos)`.
    pub normal_alignment: Option<(Vec3, f64)>,
    /// Deterministic sampling grid `[nx, ny, nz]` over `bounds`.
    pub sample_grid: [usize; 3],
}

/// Fail-closed refusal from evaluating a geometric-predicate BC binding.
#[derive(Debug, Clone, PartialEq)]
pub enum RegionPredicateRefusalV1 {
    /// The surface patch is not owned by any subsystem in the admitted graph.
    UnknownSurfacePatch {
        /// Missing durable surface patch key.
        patch_key: String,
    },
    /// The `fs-scenario` region key violated canonical key syntax.
    InvalidScenarioRegion(MachineIdError),
    /// The search box had non-finite or inverted bounds.
    InvalidBounds,
    /// Boundary band tolerance was non-finite or non-positive.
    InvalidBoundaryTolerance {
        /// Supplied tolerance in metres.
        tolerance_m: f64,
    },
    /// Outward-normal alignment direction or cosine threshold was invalid.
    InvalidNormalAlignment,
    /// Sample grid was zero on an axis or exceeded the deterministic cap.
    InvalidSampleGrid {
        /// Submitted grid counts.
        grid: [usize; 3],
        /// Versioned maximum total samples.
        max_samples: usize,
    },
    /// No boundary points of the geometry satisfied the predicate (orphaned BC).
    OrphanedBoundaryCondition {
        /// Durable surface patch key whose support vanished.
        patch_key: String,
        /// Scenario BC region key that would have been orphaned.
        scenario_region: String,
        /// Number of deterministic grid samples inspected.
        evaluated_samples: usize,
    },
    /// Evaluation stopped cleanly due to cooperative cancellation.
    Cancelled,
}

impl RegionPredicateRefusalV1 {
    /// Stable diagnostic rule code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::UnknownSurfacePatch { .. } => "RegionPredicateUnknownSurfacePatch",
            Self::InvalidScenarioRegion(_) => "RegionPredicateInvalidScenarioRegion",
            Self::InvalidBounds => "RegionPredicateInvalidBounds",
            Self::InvalidBoundaryTolerance { .. } => "RegionPredicateInvalidTolerance",
            Self::InvalidNormalAlignment => "RegionPredicateInvalidNormalAlignment",
            Self::InvalidSampleGrid { .. } => "RegionPredicateInvalidSampleGrid",
            Self::OrphanedBoundaryCondition { .. } => "RegionPredicateOrphanedBc",
            Self::Cancelled => "RegionPredicateCancelled",
        }
    }

    /// Actionable deterministic repair hint.
    #[must_use]
    pub const fn fix(&self) -> &'static str {
        match self {
            Self::UnknownSurfacePatch { .. } => {
                "declare the surface patch on a subsystem of the admitted Machine graph before binding"
            }
            Self::InvalidScenarioRegion(_) => {
                "supply a canonical lowercase slash-separated scenario region key"
            }
            Self::InvalidBounds => {
                "supply finite axis-aligned bounds with min <= max on every coordinate"
            }
            Self::InvalidBoundaryTolerance { .. } => {
                "supply a finite strictly positive boundary tolerance in metres"
            }
            Self::InvalidNormalAlignment => {
                "supply a finite nonzero direction vector and cosine threshold in [-1, 1]"
            }
            Self::InvalidSampleGrid { .. } => {
                "supply strictly positive grid counts whose product fits within MAX_REGION_PREDICATE_SAMPLES_V1"
            }
            Self::OrphanedBoundaryCondition { .. } => {
                "widen or relocate the geometric predicate or constrain the parameter sweep so the BC retains boundary support"
            }
            Self::Cancelled => "retry predicate binding with an uncancelled execution context",
        }
    }
}

impl fmt::Display for RegionPredicateRefusalV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSurfacePatch { patch_key } => write!(
                formatter,
                "surface patch {patch_key:?} is not owned by the supplied Machine graph"
            ),
            Self::InvalidScenarioRegion(err) => {
                write!(formatter, "invalid scenario region key: {err}")
            }
            Self::InvalidBounds => {
                formatter.write_str("region predicate bounds must be finite with min <= max")
            }
            Self::InvalidBoundaryTolerance { tolerance_m } => write!(
                formatter,
                "region predicate boundary tolerance {tolerance_m} m must be finite and positive"
            ),
            Self::InvalidNormalAlignment => formatter.write_str(
                "region predicate normal alignment requires a finite nonzero direction and cosine in [-1, 1]",
            ),
            Self::InvalidSampleGrid { grid, max_samples } => write!(
                formatter,
                "region predicate sample grid {grid:?} must be positive and within {max_samples} samples"
            ),
            Self::OrphanedBoundaryCondition {
                patch_key,
                scenario_region,
                evaluated_samples,
            } => write!(
                formatter,
                "boundary condition region {scenario_region:?} on surface patch {patch_key:?} was orphaned (0/{evaluated_samples} samples matched)"
            ),
            Self::Cancelled => formatter.write_str("region predicate binding cancelled"),
        }
    }
}

impl std::error::Error for RegionPredicateRefusalV1 {}

impl From<Cancelled> for RegionPredicateRefusalV1 {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Admitted receipt proving a geometric-predicate BC binding resolved to
/// non-empty boundary support on a concrete `fs_geom::Chart` while preserving
/// durable Machine-IR and scenario identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedRegionPredicateBindingV1 {
    machine_graph_id: MachineGraphIdV1,
    surface_patch: SurfacePatchId,
    scenario_region: Box<str>,
    matched_samples: usize,
    total_samples: usize,
    content_hash: ContentHash,
}

impl AdmittedRegionPredicateBindingV1 {
    /// Exact admitted Machine graph owning the surface patch.
    #[must_use]
    pub const fn machine_graph_id(&self) -> MachineGraphIdV1 {
        self.machine_graph_id
    }

    /// Durable Machine-IR surface patch identity preserved across topology changes.
    #[must_use]
    pub const fn surface_patch(&self) -> &SurfacePatchId {
        &self.surface_patch
    }

    /// Canonical `fs-scenario` boundary-condition region name.
    #[must_use]
    pub fn scenario_region(&self) -> &str {
        &self.scenario_region
    }

    /// Number of deterministic grid samples lying on the geometry boundary inside the predicate.
    #[must_use]
    pub const fn matched_samples(&self) -> usize {
        self.matched_samples
    }

    /// Total deterministic grid samples evaluated.
    #[must_use]
    pub const fn total_samples(&self) -> usize {
        self.total_samples
    }

    /// Content-addressed receipt hash over graph, patch, region, and matched samples.
    #[must_use]
    pub const fn content_hash(&self) -> ContentHash {
        self.content_hash
    }
}

/// Evaluate a geometric-predicate boundary-condition binding against an
/// admitted Machine graph and implicit geometry [`Chart`] under cooperative
/// cancellation.
///
/// # Errors
/// Refuses unknown surface patches, invalid predicate geometry/grid bounds,
/// cancellation, or an orphaned BC whose boundary support is empty.
pub fn evaluate_region_predicate_binding_v1(
    graph: &AdmittedMachineGraph,
    chart: &dyn Chart,
    spec: &RegionPredicateSpecV1,
    cx: &Cx<'_>,
) -> Result<AdmittedRegionPredicateBindingV1, RegionPredicateRefusalV1> {
    let patch_exists = graph.subsystems().iter().any(|sub| {
        sub.surface_patches
            .iter()
            .any(|candidate| candidate == &spec.surface_patch)
    });
    if !patch_exists {
        return Err(RegionPredicateRefusalV1::UnknownSurfacePatch {
            patch_key: spec.surface_patch.canonical_key().to_owned(),
        });
    }
    super::validate_canonical_key("scenario-region", &spec.scenario_region)
        .map_err(RegionPredicateRefusalV1::InvalidScenarioRegion)?;

    let b = spec.bounds;
    let bounds_ok = b.min.x.is_finite()
        && b.min.y.is_finite()
        && b.min.z.is_finite()
        && b.max.x.is_finite()
        && b.max.y.is_finite()
        && b.max.z.is_finite()
        && b.min.x <= b.max.x
        && b.min.y <= b.max.y
        && b.min.z <= b.max.z;
    if !bounds_ok {
        return Err(RegionPredicateRefusalV1::InvalidBounds);
    }
    if !spec.boundary_tolerance_m.is_finite() || spec.boundary_tolerance_m <= 0.0 {
        return Err(RegionPredicateRefusalV1::InvalidBoundaryTolerance {
            tolerance_m: spec.boundary_tolerance_m,
        });
    }

    let normalized_align = match spec.normal_alignment {
        None => None,
        Some((dir, min_cos)) => {
            if !dir.x.is_finite()
                || !dir.y.is_finite()
                || !dir.z.is_finite()
                || !min_cos.is_finite()
                || !(-1.0..=1.0).contains(&min_cos)
            {
                return Err(RegionPredicateRefusalV1::InvalidNormalAlignment);
            }
            let norm = dir.norm();
            if !norm.is_finite() || norm <= 0.0 {
                return Err(RegionPredicateRefusalV1::InvalidNormalAlignment);
            }
            Some((dir.scale(1.0 / norm), min_cos))
        }
    };

    let [nx, ny, nz] = spec.sample_grid;
    let total_samples = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .unwrap_or(usize::MAX);
    if nx == 0 || ny == 0 || nz == 0 || total_samples > MAX_REGION_PREDICATE_SAMPLES_V1 {
        return Err(RegionPredicateRefusalV1::InvalidSampleGrid {
            grid: spec.sample_grid,
            max_samples: MAX_REGION_PREDICATE_SAMPLES_V1,
        });
    }

    let mut matched_samples = 0usize;
    let mut hash_input = Vec::with_capacity(384);
    hash_input.extend_from_slice(graph.identity().as_bytes());
    hash_input.extend_from_slice(spec.surface_patch.identity().as_bytes());
    append_bytes(&mut hash_input, spec.scenario_region.as_bytes());
    for coord in [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z] {
        let canonical = if coord == 0.0 { 0.0_f64 } else { coord };
        hash_input.extend_from_slice(&canonical.to_bits().to_le_bytes());
    }
    hash_input.extend_from_slice(&spec.boundary_tolerance_m.to_bits().to_le_bytes());
    match normalized_align {
        None => hash_input.push(0),
        Some((dir, min_cos)) => {
            hash_input.push(1);
            for v in [dir.x, dir.y, dir.z, min_cos] {
                let canonical = if v == 0.0 { 0.0_f64 } else { v };
                hash_input.extend_from_slice(&canonical.to_bits().to_le_bytes());
            }
        }
    }
    for n in spec.sample_grid {
        hash_input.extend_from_slice(&(n as u64).to_le_bytes());
    }
    hash_input.extend_from_slice(&(total_samples as u64).to_le_bytes());

    let mut index = 0usize;
    for ix in 0..nx {
        let tx = grid_fraction(ix, nx);
        let x = b.min.x + tx * (b.max.x - b.min.x);
        for iy in 0..ny {
            let ty = grid_fraction(iy, ny);
            let y = b.min.y + ty * (b.max.y - b.min.y);
            for iz in 0..nz {
                if index & 63 == 0 {
                    cx.checkpoint()?;
                }
                index += 1;
                let tz = grid_fraction(iz, nz);
                let z = b.min.z + tz * (b.max.z - b.min.z);
                let sample = chart.eval(Point3::new(x, y, z), cx);
                if !sample.signed_distance.is_finite()
                    || sample.signed_distance.abs() > spec.boundary_tolerance_m
                {
                    continue;
                }
                if let Some((ref_dir, min_cos)) = normalized_align {
                    let Some(grad) = sample.gradient else {
                        continue;
                    };
                    let gnorm = grad.norm();
                    if !gnorm.is_finite() || gnorm <= 0.0 {
                        continue;
                    }
                    let cos_theta = grad.scale(1.0 / gnorm).dot(ref_dir);
                    if !cos_theta.is_finite() || cos_theta < min_cos {
                        continue;
                    }
                }
                matched_samples += 1;
                hash_input.extend_from_slice(&(ix as u32).to_le_bytes());
                hash_input.extend_from_slice(&(iy as u32).to_le_bytes());
                hash_input.extend_from_slice(&(iz as u32).to_le_bytes());
            }
        }
    }

    if matched_samples == 0 {
        return Err(RegionPredicateRefusalV1::OrphanedBoundaryCondition {
            patch_key: spec.surface_patch.canonical_key().to_owned(),
            scenario_region: spec.scenario_region.clone(),
            evaluated_samples: total_samples,
        });
    }

    hash_input.extend_from_slice(&(matched_samples as u64).to_le_bytes());
    let content_hash = hash_domain(
        "org.frankensim.fs-ir.machine.region-predicate-binding.v1",
        &hash_input,
    );

    Ok(AdmittedRegionPredicateBindingV1 {
        machine_graph_id: graph.identity(),
        surface_patch: spec.surface_patch.clone(),
        scenario_region: spec.scenario_region.clone().into_boxed_str(),
        matched_samples,
        total_samples,
        content_hash,
    })
}

fn grid_fraction(index: usize, count: usize) -> f64 {
    if count <= 1 {
        0.5
    } else {
        (index as f64) / ((count - 1) as f64)
    }
}

fn material_target_key(target: &MaterialTarget) -> &str {
    match target {
        MaterialTarget::Body(id) => id.canonical_key(),
        MaterialTarget::SurfacePatch(id) => id.canonical_key(),
    }
}

fn format_terminal_shape(shape: TerminalShape) -> String {
    match shape {
        TerminalShape::Scalar => "scalar".to_owned(),
        TerminalShape::Vector { components } => format!("vector:{}", components.get()),
        TerminalShape::Tensor { rows, columns } => format!("tensor:{}x{}", rows.get(), columns.get()),
        TerminalShape::FieldTrace { components } => format!("field-trace:{}", components.get()),
    }
}

fn hex_32(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn xml_escape_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}
