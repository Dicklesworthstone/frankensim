//! Typed verification journeys and scoped receipt algebra (V.4.1).
//!
//! This module binds user intent before execution: one journey identity,
//! one claim stratum, one manifest-resolved profile, the Five Explicits,
//! an artifact sandbox, a public-surface identity, workload scale, and
//! inspectable defaults.  The phase graph is explicit and fail-closed.
//!
//! Operation, attempt, job, and campaign receipts are distinct types.
//! Each owns its own execution and requested-predicate axes; a receipt may
//! content-reference another scope but cannot mutate or reinterpret it.
//! Scientific truth remains orthogonal to execution, evidence integrity,
//! evidence completeness, domain applicability, operational support, and
//! promotion.  Process codes project only an [`OperationReceipt`].
//!
//! No-claims: these records specify and content-address intent and results.
//! They do not execute a journey, authenticate evidence, or prove a claim.

use core::fmt;
use std::collections::BTreeSet;

use fs_blake3::{ContentHash, hash_domain};

use crate::FiveExplicits;
use crate::v1::{
    ClaimRelationReceipt, ClaimRevision, ClaimRevisionId, JourneyId, NormalizedGraph, V1Error,
    admit_graph,
};
use crate::v1_selection::{ProfileId, Stratum};

const JOURNEY_DOMAIN: &str = "org.frankensim.fs-vmanifest.journey.v1";
const CLAIM_RECORD_DOMAIN: &str = "org.frankensim.fs-vmanifest.claim-record.v1";
const OPERATION_RECEIPT_DOMAIN: &str = "org.frankensim.fs-vmanifest.operation-receipt.v1";
const ATTEMPT_RECEIPT_DOMAIN: &str = "org.frankensim.fs-vmanifest.attempt-receipt.v1";
const JOB_RECEIPT_DOMAIN: &str = "org.frankensim.fs-vmanifest.job-receipt.v1";
const CAMPAIGN_RECEIPT_DOMAIN: &str = "org.frankensim.fs-vmanifest.campaign-receipt.v1";
/// Domain for the sealed v0-to-v1 scientific-axis migration receipt.
pub const LEGACY_ASSESSMENT_MIGRATION_IDENTITY_DOMAIN: &str =
    "org.frankensim.fs-vmanifest.legacy-assessment-migration.v1";
/// Schema version of the sealed v0-to-v1 scientific-axis migration receipt.
pub const LEGACY_ASSESSMENT_MIGRATION_SCHEMA_VERSION: u32 = 1;
const MAX_ID_BYTES: usize = 128;
const MAX_TEXT_BYTES: usize = 4096;
const MAX_REFERENCES: usize = 65_536;

/// Stable refusal from the Journey DSL or receipt algebra.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JourneyError {
    rule: &'static str,
    detail: String,
}

impl JourneyError {
    fn new(rule: &'static str, detail: impl Into<String>) -> Self {
        Self {
            rule,
            detail: detail.into(),
        }
    }

    /// Stable rule slug suitable for agent handling.
    #[must_use]
    pub const fn rule(&self) -> &'static str {
        self.rule
    }

    /// Human-readable refusal detail.
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for JourneyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.rule, self.detail)
    }
}

impl std::error::Error for JourneyError {}

impl From<V1Error> for JourneyError {
    fn from(value: V1Error) -> Self {
        Self::new(value.rule(), value.to_string())
    }
}

fn validate_id(kind: &'static str, value: &str) -> Result<(), JourneyError> {
    if value.is_empty() || value.len() > MAX_ID_BYTES {
        return Err(JourneyError::new(
            "journey-id-bounds",
            format!(
                "{kind} id length {} outside 1..={MAX_ID_BYTES}",
                value.len()
            ),
        ));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_.:/".contains(&b))
    {
        return Err(JourneyError::new(
            "journey-id-bounds",
            format!("{kind} id {value:?} outside [a-z0-9-_.:/]"),
        ));
    }
    Ok(())
}

fn validate_text(field: &'static str, value: &str) -> Result<(), JourneyError> {
    if value.trim().is_empty() || value.len() > MAX_TEXT_BYTES {
        return Err(JourneyError::new(
            "journey-field-bounds",
            format!(
                "{field} length {} outside the nonblank 1..={MAX_TEXT_BYTES} range",
                value.len()
            ),
        ));
    }
    Ok(())
}

fn push_text(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u32).to_be_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn push_hash(bytes: &mut Vec<u8>, value: ContentHash) {
    bytes.extend_from_slice(value.as_bytes());
}

fn validate_profile(profile: &ProfileId) -> Result<(), JourneyError> {
    if let ProfileId::Composite(composite) = profile {
        validate_id("composite profile", &composite.id)?;
        if composite.version == 0 {
            return Err(JourneyError::new(
                "journey-profile-version",
                "composite profile version must be nonzero",
            ));
        }
        composite.validate()?;
    }
    Ok(())
}

/// Production phases admitted by a verification journey.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum JourneyPhase {
    /// Discover available public surfaces and journey templates.
    Discover = 0,
    /// Check identities, capabilities, budgets, and local prerequisites.
    Preflight = 1,
    /// Author a new journey manifest.
    Author = 2,
    /// Import an existing typed manifest.
    Import = 3,
    /// Validate schema and semantic admission constraints.
    Validate = 4,
    /// Estimate cost, error, and resource envelopes.
    Estimate = 5,
    /// Freeze the execution and evidence plan.
    Plan = 6,
    /// Submit the planned request.
    Submit = 7,
    /// Apply capability, budget, and policy admission.
    Admit = 8,
    /// Await an execution allocation.
    Queue = 9,
    /// Execute admitted work.
    Execute = 10,
    /// Observe live bounded telemetry and progress.
    Observe = 11,
    /// Persist a resumable checkpoint.
    Checkpoint = 12,
    /// Pause after draining to a declared boundary.
    Pause = 13,
    /// Move resumable state to another admitted execution context.
    Migrate = 14,
    /// Request cancellation and drain/finalize its scope.
    Cancel = 15,
    /// Resume from an admitted checkpoint.
    Resume = 16,
    /// Fork a new lineage from an admitted checkpoint.
    Fork = 17,
    /// Inspect retained receipts and artifacts.
    Inspect = 18,
    /// Verify requested predicates and scientific evidence.
    Verify = 19,
    /// Produce a bounded result report.
    Report = 20,
    /// Apply publication policy and share admitted artifacts.
    Share = 21,
    /// Replay retained intent and provenance.
    Replay = 22,
}

impl JourneyPhase {
    /// Complete stable phase inventory.
    pub const ALL: [Self; 23] = [
        Self::Discover,
        Self::Preflight,
        Self::Author,
        Self::Import,
        Self::Validate,
        Self::Estimate,
        Self::Plan,
        Self::Submit,
        Self::Admit,
        Self::Queue,
        Self::Execute,
        Self::Observe,
        Self::Checkpoint,
        Self::Pause,
        Self::Migrate,
        Self::Cancel,
        Self::Resume,
        Self::Fork,
        Self::Inspect,
        Self::Verify,
        Self::Report,
        Self::Share,
        Self::Replay,
    ];

    /// Whether the production graph admits this direct transition.
    #[must_use]
    pub const fn allows(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Discover, Self::Preflight)
                | (Self::Preflight, Self::Author | Self::Import)
                | (Self::Author | Self::Import, Self::Validate)
                | (Self::Validate, Self::Estimate | Self::Plan)
                | (Self::Estimate, Self::Plan)
                | (Self::Plan, Self::Submit)
                | (Self::Submit, Self::Admit)
                | (Self::Admit, Self::Queue)
                | (Self::Queue, Self::Execute | Self::Cancel)
                | (
                    Self::Execute,
                    Self::Observe | Self::Checkpoint | Self::Pause | Self::Cancel
                )
                | (
                    Self::Observe,
                    Self::Execute
                        | Self::Checkpoint
                        | Self::Pause
                        | Self::Cancel
                        | Self::Inspect
                        | Self::Verify
                )
                | (
                    Self::Checkpoint,
                    Self::Execute
                        | Self::Pause
                        | Self::Migrate
                        | Self::Cancel
                        | Self::Resume
                        | Self::Fork
                )
                | (
                    Self::Pause,
                    Self::Resume | Self::Migrate | Self::Fork | Self::Cancel
                )
                | (Self::Migrate, Self::Resume | Self::Cancel)
                | (Self::Cancel, Self::Inspect | Self::Report | Self::Replay)
                | (Self::Resume, Self::Execute | Self::Observe)
                | (Self::Fork, Self::Plan | Self::Submit)
                | (Self::Inspect, Self::Verify | Self::Report | Self::Replay)
                | (Self::Verify, Self::Report | Self::Share | Self::Replay)
                | (Self::Report, Self::Share | Self::Replay)
                | (Self::Share, Self::Replay)
                | (Self::Replay, Self::Inspect | Self::Verify | Self::Report)
        )
    }
}

/// Stateful phase cursor that retains the exact transition history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JourneyCursor {
    journey: JourneyId,
    phase: JourneyPhase,
    history: Vec<JourneyPhase>,
}

impl JourneyCursor {
    /// Start a validated manifest in `discover`.
    pub fn new(manifest: &JourneyManifest) -> Result<Self, JourneyError> {
        manifest.validate()?;
        Ok(Self {
            journey: manifest.journey.clone(),
            phase: JourneyPhase::Discover,
            history: vec![JourneyPhase::Discover],
        })
    }

    /// Advance exactly one legal edge; illegal jumps leave the cursor unchanged.
    pub fn transition(&mut self, next: JourneyPhase) -> Result<(), JourneyError> {
        if !self.phase.allows(next) {
            return Err(JourneyError::new(
                "journey-illegal-transition",
                format!("{:?} cannot transition directly to {next:?}", self.phase),
            ));
        }
        self.phase = next;
        self.history.push(next);
        Ok(())
    }

    #[must_use]
    /// Current phase.
    pub const fn phase(&self) -> JourneyPhase {
        self.phase
    }

    #[must_use]
    /// Exact admitted phase history, including the initial discovery phase.
    pub fn history(&self) -> &[JourneyPhase] {
        &self.history
    }

    #[must_use]
    /// Governing stable journey identity.
    pub fn journey(&self) -> &JourneyId {
        &self.journey
    }
}

/// Bounded relative output namespace for one journey.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactSandbox {
    /// Normalized path relative to the admitted artifact root.
    pub relative_root: String,
    /// Maximum artifact objects admitted for the journey.
    pub max_artifacts: u32,
    /// Maximum cumulative artifact bytes admitted for the journey.
    pub max_bytes: u64,
    /// Explicit retention rule bound into manifest identity.
    pub retention_policy: String,
}

impl ArtifactSandbox {
    /// Validate relative-path normalization and nonzero bounds.
    pub fn validate(&self) -> Result<(), JourneyError> {
        validate_text("artifact-sandbox root", &self.relative_root)?;
        if self.relative_root.starts_with('/')
            || self.relative_root.starts_with('\\')
            || self.relative_root.contains('\\')
            || self.relative_root.contains(':')
            || self
                .relative_root
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err(JourneyError::new(
                "journey-artifact-sandbox",
                "artifact root must be a normalized relative path without parent traversal",
            ));
        }
        if self.max_artifacts == 0 || self.max_bytes == 0 {
            return Err(JourneyError::new(
                "journey-artifact-sandbox",
                "artifact count and byte budgets must both be nonzero",
            ));
        }
        validate_text("artifact retention policy", &self.retention_policy)
    }
}

/// Content identity of the public command/catalog surface used by the journey.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicSurfaceIdentity {
    /// Stable public catalog/grammar id.
    pub catalog: String,
    /// Version of the public schema.
    pub schema_version: u32,
    /// Content digest of the exact public surface.
    pub content_digest: ContentHash,
}

impl PublicSurfaceIdentity {
    /// Validate the catalog id and nonzero schema version.
    pub fn validate(&self) -> Result<(), JourneyError> {
        validate_id("public-surface catalog", &self.catalog)?;
        if self.schema_version == 0 {
            return Err(JourneyError::new(
                "journey-public-surface",
                "public-surface schema version must be nonzero",
            ));
        }
        Ok(())
    }
}

/// Workload magnitude, deliberately orthogonal to campaign profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadScale {
    /// Logical cases selected before shard placement.
    pub logical_cases: u64,
    /// Exact number of deterministic shards.
    pub shards: u32,
    /// Maximum concurrent workers requested by this scale.
    pub max_concurrency: u32,
}

impl WorkloadScale {
    /// Refuse zero-valued scale axes.
    pub fn validate(self) -> Result<(), JourneyError> {
        if self.logical_cases == 0 || self.shards == 0 || self.max_concurrency == 0 {
            return Err(JourneyError::new(
                "journey-workload-scale",
                "logical cases, shards, and max concurrency must all be nonzero",
            ));
        }
        Ok(())
    }
}

/// Inspectable defaults; every duration has an explicit unit in its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JourneyDefaults {
    /// Default per-operation timeout in nanoseconds.
    pub operation_timeout_ns: u64,
    /// Default cancellation-drain timeout in nanoseconds.
    pub drain_timeout_ns: u64,
    /// Default maximum attempt count.
    pub max_attempts: u32,
}

impl JourneyDefaults {
    /// Refuse defaults whose bounded quantities are zero.
    pub fn validate(self) -> Result<(), JourneyError> {
        if self.operation_timeout_ns == 0 || self.drain_timeout_ns == 0 || self.max_attempts == 0 {
            return Err(JourneyError::new(
                "journey-defaults",
                "operation timeout, drain timeout, and attempt count must be nonzero",
            ));
        }
        Ok(())
    }
}

/// Frozen user intent for one verification journey.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JourneyManifest {
    /// Stable identity of the verification journey.
    pub journey: JourneyId,
    /// Journey DSL schema version.
    pub schema_version: u32,
    /// Mandatory units, seeds, budgets, versions, and capabilities.
    pub explicits: FiveExplicits,
    /// Bounded artifact namespace.
    pub artifact_sandbox: ArtifactSandbox,
    /// Exact public command/catalog surface.
    pub public_surface: PublicSurfaceIdentity,
    /// Scientific claim surface, orthogonal to profile intensity.
    pub stratum: Stratum,
    /// Exactly one atomic or manifest-defined composite profile.
    pub profile: ProfileId,
    /// Digest of the deterministic selection expansion and semantic diff.
    pub selection_digest: ContentHash,
    /// Workload magnitude, separate from profile identity.
    pub scale: WorkloadScale,
    /// Inspectable default operation policy.
    pub defaults: JourneyDefaults,
}

impl JourneyManifest {
    /// Validate every manifest authority and bound.
    pub fn validate(&self) -> Result<(), JourneyError> {
        if self.schema_version == 0 {
            return Err(JourneyError::new(
                "journey-schema-version",
                "journey schema version must be nonzero",
            ));
        }
        for (field, value) in [
            ("units", self.explicits.units),
            ("seeds", self.explicits.seeds),
            ("budgets", self.explicits.budgets),
            ("versions", self.explicits.versions),
            ("capabilities", self.explicits.capabilities),
        ] {
            validate_text(field, value).map_err(|_| {
                JourneyError::new(
                    "journey-five-explicits",
                    format!("Five Explicits field {field} is missing or out of bounds"),
                )
            })?;
        }
        self.artifact_sandbox.validate()?;
        self.public_surface.validate()?;
        self.scale.validate()?;
        self.defaults.validate()?;
        validate_profile(&self.profile)
    }

    /// Domain-separated identity of every semantic manifest field.
    pub fn digest(&self) -> Result<ContentHash, JourneyError> {
        self.validate()?;
        let mut bytes = Vec::new();
        push_text(&mut bytes, self.journey.as_str());
        bytes.extend_from_slice(&self.schema_version.to_be_bytes());
        for value in [
            self.explicits.units,
            self.explicits.seeds,
            self.explicits.budgets,
            self.explicits.versions,
            self.explicits.capabilities,
        ] {
            push_text(&mut bytes, value);
        }
        push_text(&mut bytes, &self.artifact_sandbox.relative_root);
        bytes.extend_from_slice(&self.artifact_sandbox.max_artifacts.to_be_bytes());
        bytes.extend_from_slice(&self.artifact_sandbox.max_bytes.to_be_bytes());
        push_text(&mut bytes, &self.artifact_sandbox.retention_policy);
        push_text(&mut bytes, &self.public_surface.catalog);
        bytes.extend_from_slice(&self.public_surface.schema_version.to_be_bytes());
        push_hash(&mut bytes, self.public_surface.content_digest);
        push_text(&mut bytes, self.stratum.name());
        push_text(&mut bytes, &self.profile.render());
        if let ProfileId::Composite(composite) = &self.profile {
            push_hash(&mut bytes, composite.digest());
        }
        push_hash(&mut bytes, self.selection_digest);
        bytes.extend_from_slice(&self.scale.logical_cases.to_be_bytes());
        bytes.extend_from_slice(&self.scale.shards.to_be_bytes());
        bytes.extend_from_slice(&self.scale.max_concurrency.to_be_bytes());
        bytes.extend_from_slice(&self.defaults.operation_timeout_ns.to_be_bytes());
        bytes.extend_from_slice(&self.defaults.drain_timeout_ns.to_be_bytes());
        bytes.extend_from_slice(&self.defaults.max_attempts.to_be_bytes());
        Ok(hash_domain(JOURNEY_DOMAIN, &bytes))
    }
}

/// One exact claim revision plus the exact graph needed to interpret it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimRecord {
    /// Exact revision being adjudicated.
    pub subject: ClaimRevisionId,
    /// Revisions needed to interpret the subject's relation graph.
    pub revisions: Vec<ClaimRevision>,
    /// Typed, checker-receipted graph edges between exact revisions.
    pub relations: Vec<ClaimRelationReceipt>,
}

impl ClaimRecord {
    /// Validate and normalize the exact relation graph.
    pub fn normalized_graph(&self) -> Result<NormalizedGraph, JourneyError> {
        let graph = admit_graph(&self.revisions, &self.relations)?;
        if !graph.revisions().contains(&self.subject) {
            return Err(JourneyError::new(
                "journey-claim-subject",
                "claim subject is not one of the exact admitted revisions",
            ));
        }
        Ok(graph)
    }

    /// Claim identity includes the exact subject and normalized relation graph.
    pub fn digest(&self) -> Result<ContentHash, JourneyError> {
        let graph = self.normalized_graph()?;
        let mut bytes = Vec::new();
        push_hash(&mut bytes, self.subject);
        push_hash(&mut bytes, graph.digest());
        Ok(hash_domain(CLAIM_RECORD_DOMAIN, &bytes))
    }

    /// Return the exact subject revision when present.
    #[must_use]
    pub fn subject_revision(&self) -> Option<&ClaimRevision> {
        self.revisions.iter().find(|revision| {
            revision
                .revision_id()
                .is_ok_and(|revision_id| revision_id == self.subject)
        })
    }
}

/// Execution state at exactly one receipt scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ExecutionDisposition {
    /// Scope exists but has not entered a queue.
    Pending = 0,
    /// Scope is admitted and queued.
    Queued = 1,
    /// Scope is actively executing.
    Running = 2,
    /// Scope drained to a resumable paused boundary.
    Paused = 3,
    /// Scope state migrated and awaits/undergoes resume.
    Migrated = 4,
    /// Scope reached its normal completion boundary.
    Completed = 5,
    /// Scope completed with a non-infrastructure operational failure.
    Failed = 6,
    /// Cancellation won and all scoped work drained/finalized.
    CancelledAndDrained = 7,
    /// Independent timeout won and finalization completed.
    TimedOutFinalized = 8,
    /// Supervisor, transport, authentication, or publication failed.
    InfrastructureFailed = 9,
    /// Declared total resource budget was exhausted and finalized.
    BudgetExhaustedFinalized = 10,
}

/// Truth of the predicate requested by exactly one receipt scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RequestedPredicateOutcome {
    /// The exact requested operation predicate is true.
    Satisfied = 0,
    /// The exact requested operation predicate is false.
    Unsatisfied = 1,
    /// Schema validation or admission rejected the request.
    InvalidSchemaOrAdmission = 2,
    /// Truth is unknown or required operation evidence is incomplete.
    IndeterminateOrIncomplete = 3,
    /// Domain applicability or admitted capabilities do not support it.
    Unsupported = 4,
    /// Cancellation won and its scope drained.
    CancelledAndDrained = 5,
    /// Timeout won and the scope finalized.
    TimeoutFinalized = 6,
    /// Infrastructure prevented a trustworthy operation result.
    InfrastructureError = 7,
    /// Integrity or security checks failed.
    IntegrityOrSecurityFailure = 8,
    /// The operation exhausted its declared total budget and finalized.
    BudgetExhaustedFinalized = 9,
}

/// The two orthogonal operational axes common to each distinct receipt type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceiptOutcome {
    /// Execution disposition at this receipt's scope only.
    pub execution: ExecutionDisposition,
    /// Requested predicate at this receipt's scope only.
    pub predicate: RequestedPredicateOutcome,
}

impl ReceiptOutcome {
    /// Refuse favorable contradictions between terminal execution and predicate.
    pub fn validate(self) -> Result<(), JourneyError> {
        let required = match self.execution {
            ExecutionDisposition::Pending
            | ExecutionDisposition::Queued
            | ExecutionDisposition::Running
            | ExecutionDisposition::Paused
            | ExecutionDisposition::Migrated => {
                Some(RequestedPredicateOutcome::IndeterminateOrIncomplete)
            }
            ExecutionDisposition::CancelledAndDrained => {
                Some(RequestedPredicateOutcome::CancelledAndDrained)
            }
            ExecutionDisposition::TimedOutFinalized => {
                Some(RequestedPredicateOutcome::TimeoutFinalized)
            }
            ExecutionDisposition::InfrastructureFailed => {
                Some(RequestedPredicateOutcome::InfrastructureError)
            }
            ExecutionDisposition::BudgetExhaustedFinalized => {
                Some(RequestedPredicateOutcome::BudgetExhaustedFinalized)
            }
            ExecutionDisposition::Completed | ExecutionDisposition::Failed => None,
        };
        if required.is_some_and(|required| required != self.predicate) {
            return Err(JourneyError::new(
                "journey-outcome-inconsistent",
                format!(
                    "execution {:?} requires predicate {:?}, not {:?}",
                    self.execution, required, self.predicate
                ),
            ));
        }
        Ok(())
    }
}

/// Scientific adjudication; deliberately has no `Unsupported` or `Partial` state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ClaimAdjudication {
    /// No scientific verdict has been requested or completed.
    Pending = 0,
    /// Admitted evidence supports the exact claim revision.
    Supported = 1,
    /// The frozen acceptance predicate failed without a matched refutation.
    Failed = 2,
    /// An admitted strength-matched counterexample refutes the exact revision.
    Refuted = 3,
    /// Admitted information does not determine the claim.
    Unknown = 4,
}

/// Method family that produced admitted evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EvidenceMethod {
    /// Focused local/unit checks.
    Unit = 0,
    /// Generative algebraic/property checks.
    Property = 1,
    /// Manufactured-solution convergence evidence.
    ManufacturedSolution = 2,
    /// Canonical benchmark evidence.
    Benchmark = 3,
    /// Metamorphic relation evidence.
    Metamorphic = 4,
    /// Fault, cancellation, and chaos evidence.
    Chaos = 5,
    /// Cross-run/thread/ISA determinism audit.
    DeterminismAudit = 6,
    /// Evidence from an independent admitted oracle.
    IndependentOracle = 7,
    /// Machine-checkable formal proof evidence.
    FormalProof = 8,
}

/// Canonically ordered set of admitted evidence methods.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EvidenceMethodSet(BTreeSet<EvidenceMethod>);

impl EvidenceMethodSet {
    /// Canonicalize an arbitrary method iterator into a set.
    #[must_use]
    pub fn new(methods: impl IntoIterator<Item = EvidenceMethod>) -> Self {
        Self(methods.into_iter().collect())
    }

    /// Iterate in stable enum order.
    #[must_use]
    pub fn iter(&self) -> impl Iterator<Item = EvidenceMethod> + '_ {
        self.0.iter().copied()
    }

    /// Whether no evidence method was admitted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Epistemic strength independent of claim truth and execution success.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EpistemicGrade {
    /// No epistemic authority.
    None = 0,
    /// Exploratory evidence only.
    Exploratory = 1,
    /// Multiple admitted methods corroborate the claim.
    Corroborated = 2,
    /// Frozen certification obligations are discharged.
    Certified = 3,
}

/// Whether the exact frozen claim domain applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DomainApplicability {
    /// Input and conditions are inside the exact claim domain.
    Admitted = 0,
    /// Well-formed input lies outside the exact claim domain.
    OutsideDomain = 1,
    /// Applicability cannot be determined.
    Indeterminate = 2,
}

/// Whether admitted capabilities implement the requested operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum OperationalSupport {
    /// Admitted capabilities implement the requested operation.
    Supported = 0,
    /// At least one required admitted capability is unavailable.
    MissingCapability = 1,
}

/// Presence of evidence required by the frozen acceptance card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EvidenceCompleteness {
    /// Every required evidence component is present.
    Complete = 0,
    /// Some, but not all, required evidence is present.
    Partial = 1,
    /// No required evidence is present.
    None = 2,
}

/// Integrity of evidence bytes, custody, lineage, and checker execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum EvidenceIntegrity {
    /// Bytes, custody, lineage, and checker execution verified.
    Verified = 0,
    /// At least one applicable integrity predicate failed.
    Failed = 1,
    /// Integrity could not be determined.
    Unknown = 2,
}

/// Exact authority transition caused by a scoped receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PromotionEffect {
    /// Admit promotion to the targeted authority tier.
    Promote = 0,
    /// Preserve current authority without promotion.
    Hold = 1,
    /// Block promotion while retaining current authority.
    Block = 2,
    /// Revoke authority previously granted to this exact revision/scope.
    Revoke = 3,
}

/// Exact scientific axes carried by job and campaign receipts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScientificAssessment {
    /// Exact subject revision and its typed relation graph.
    pub claim: ClaimRecord,
    /// Scientific adjudication, independent of execution/support.
    pub adjudication: ClaimAdjudication,
    /// Exact admitted evidence methods.
    pub methods: EvidenceMethodSet,
    /// Epistemic strength of the admitted evidence set.
    pub grade: EpistemicGrade,
    /// Applicability to the frozen claim domain.
    pub domain: DomainApplicability,
    /// Capability support for the requested operation.
    pub support: OperationalSupport,
    /// Presence of every required evidence component.
    pub completeness: EvidenceCompleteness,
    /// Integrity of evidence, custody, lineage, and checker execution.
    pub integrity: EvidenceIntegrity,
    /// Exact effect on promotion authority.
    pub promotion: PromotionEffect,
}

impl ScientificAssessment {
    /// Validate the claim graph and fail-closed promotion conjunction.
    pub fn validate(&self) -> Result<(), JourneyError> {
        self.claim.normalized_graph()?;
        if self.promotion == PromotionEffect::Promote
            && !(self.adjudication == ClaimAdjudication::Supported
                && self.domain == DomainApplicability::Admitted
                && self.support == OperationalSupport::Supported
                && self.completeness == EvidenceCompleteness::Complete
                && self.integrity == EvidenceIntegrity::Verified
                && !self.methods.is_empty()
                && matches!(
                    self.grade,
                    EpistemicGrade::Corroborated | EpistemicGrade::Certified
                ))
        {
            return Err(JourneyError::new(
                "journey-promotion-laundering",
                "promotion requires supported, applicable, operationally supported, complete, verified, nonempty corroborated evidence",
            ));
        }
        Ok(())
    }

    fn encode(&self, bytes: &mut Vec<u8>) -> Result<(), JourneyError> {
        push_hash(bytes, self.claim.digest()?);
        bytes.push(self.adjudication as u8);
        bytes.extend_from_slice(&(self.methods.0.len() as u32).to_be_bytes());
        for method in self.methods.iter() {
            bytes.push(method as u8);
        }
        bytes.push(self.grade as u8);
        bytes.push(self.domain as u8);
        bytes.push(self.support as u8);
        bytes.push(self.completeness as u8);
        bytes.push(self.integrity as u8);
        bytes.push(self.promotion as u8);
        Ok(())
    }
}

/// Collapsed scientific verdict stored by the legacy v0 journey schema.
///
/// `Partial` and `Unsupported` deliberately have no direct counterparts in
/// [`ClaimAdjudication`]. The migration adapter retains them as unresolved
/// loss instead of manufacturing a weaker claim or guessing whether support
/// failed because of domain applicability or capability availability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LegacyClaimStateV0 {
    /// No scientific adjudication had completed.
    Pending = 0,
    /// The legacy aggregate reported support.
    Supported = 1,
    /// The frozen acceptance predicate failed without a refutation claim.
    Failed = 2,
    /// The legacy aggregate reported a strength-matched refutation.
    Refuted = 3,
    /// Available information did not determine the claim.
    Unknown = 4,
    /// The old aggregate collapsed a weaker claim and/or partial evidence.
    Partial = 5,
    /// The old aggregate collapsed outside-domain and missing-capability causes.
    Unsupported = 6,
}

/// Combined evidence state stored by the legacy v0 journey schema.
///
/// Separate completeness and integrity axes can be recovered only when the
/// legacy variant explicitly carried that fact. Missing axes remain absent in
/// the migration receipt and are listed in its loss set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LegacyCombinedEvidenceV0 {
    /// No required evidence was present; integrity was not recorded.
    Absent = 0,
    /// Some required evidence was present; integrity was not recorded.
    Partial = 1,
    /// All required evidence was present; integrity was not recorded.
    Complete = 2,
    /// Integrity was verified; completeness was not recorded.
    Verified = 3,
    /// Completeness and integrity were both explicitly affirmative.
    CompleteAndVerified = 4,
    /// Integrity failed; completeness was not recorded.
    IntegrityFailed = 5,
}

/// Exact semantic information unavailable in a legacy migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LegacyAssessmentMigrationLoss {
    /// `Partial` did not distinguish a weaker claim from incomplete evidence.
    PartialClaimMeaningCollapsed = 0,
    /// `Unsupported` did not distinguish domain from capability support.
    UnsupportedCauseCollapsed = 1,
    /// The legacy evidence state did not determine completeness.
    EvidenceCompletenessMissing = 2,
    /// The legacy evidence state did not determine integrity.
    EvidenceIntegrityMissing = 3,
    /// The legacy aggregate did not identify evidence methods.
    EvidenceMethodsMissing = 4,
    /// The legacy aggregate did not retain an epistemic grade.
    EpistemicGradeMissing = 5,
    /// The legacy aggregate did not retain domain applicability separately.
    DomainApplicabilityMissing = 6,
    /// The legacy aggregate did not retain operational support separately.
    OperationalSupportMissing = 7,
    /// The legacy aggregate did not retain a promotion effect.
    PromotionEffectMissing = 8,
}

/// Sealed, content-addressed report of a legacy assessment migration.
///
/// Optional v1 axes contain only facts exactly recoverable from v0. Every
/// absent or collapsed fact is named in `losses`; consequently this receipt
/// cannot itself be converted into [`ScientificAssessment`] or promotion
/// authority. A higher layer must supply and receipt independent resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyAssessmentMigration {
    legacy_claim_state: LegacyClaimStateV0,
    legacy_evidence: LegacyCombinedEvidenceV0,
    adjudication: Option<ClaimAdjudication>,
    methods: Option<EvidenceMethodSet>,
    grade: Option<EpistemicGrade>,
    domain: Option<DomainApplicability>,
    support: Option<OperationalSupport>,
    completeness: Option<EvidenceCompleteness>,
    integrity: Option<EvidenceIntegrity>,
    promotion: Option<PromotionEffect>,
    losses: BTreeSet<LegacyAssessmentMigrationLoss>,
}

impl LegacyAssessmentMigration {
    /// Exact legacy claim state retained by the migration receipt.
    #[must_use]
    pub const fn legacy_claim_state(&self) -> LegacyClaimStateV0 {
        self.legacy_claim_state
    }

    /// Exact legacy combined evidence state retained by the receipt.
    #[must_use]
    pub const fn legacy_evidence(&self) -> LegacyCombinedEvidenceV0 {
        self.legacy_evidence
    }

    /// Exactly recoverable v1 adjudication, if the old state was not collapsed.
    #[must_use]
    pub const fn adjudication(&self) -> Option<ClaimAdjudication> {
        self.adjudication
    }

    /// Exactly recoverable evidence methods; v0 did not carry them.
    #[must_use]
    pub fn methods(&self) -> Option<&EvidenceMethodSet> {
        self.methods.as_ref()
    }

    /// Exactly recoverable epistemic grade; v0 did not carry it.
    #[must_use]
    pub const fn grade(&self) -> Option<EpistemicGrade> {
        self.grade
    }

    /// Exactly recoverable domain applicability; v0 did not separate it.
    #[must_use]
    pub const fn domain(&self) -> Option<DomainApplicability> {
        self.domain
    }

    /// Exactly recoverable operational support; v0 did not separate it.
    #[must_use]
    pub const fn support(&self) -> Option<OperationalSupport> {
        self.support
    }

    /// Exactly recoverable evidence completeness.
    #[must_use]
    pub const fn completeness(&self) -> Option<EvidenceCompleteness> {
        self.completeness
    }

    /// Exactly recoverable evidence integrity.
    #[must_use]
    pub const fn integrity(&self) -> Option<EvidenceIntegrity> {
        self.integrity
    }

    /// Exactly recoverable promotion effect; v0 did not carry it.
    #[must_use]
    pub const fn promotion(&self) -> Option<PromotionEffect> {
        self.promotion
    }

    /// Canonically ordered missing/collapsed semantic facts.
    #[must_use]
    pub fn losses(&self) -> impl Iterator<Item = LegacyAssessmentMigrationLoss> + '_ {
        self.losses.iter().copied()
    }

    /// Whether every axis required for a v1 scientific assessment was retained.
    #[must_use]
    pub fn is_authority_complete(&self) -> bool {
        self.adjudication.is_some()
            && self
                .methods
                .as_ref()
                .is_some_and(|methods| !methods.is_empty())
            && self.grade.is_some()
            && self.domain.is_some()
            && self.support.is_some()
            && self.completeness.is_some()
            && self.integrity.is_some()
            && self.promotion.is_some()
            && self.losses.is_empty()
    }

    /// Domain-separated identity of the exact old states, recovered axes, and
    /// complete loss set.
    #[must_use]
    pub fn digest(&self) -> ContentHash {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&LEGACY_ASSESSMENT_MIGRATION_SCHEMA_VERSION.to_be_bytes());
        bytes.push(self.legacy_claim_state as u8);
        bytes.push(self.legacy_evidence as u8);
        encode_optional_tag(&mut bytes, self.adjudication.map(|value| value as u8));
        match &self.methods {
            Some(methods) => {
                bytes.push(1);
                bytes.extend_from_slice(&(methods.0.len() as u32).to_be_bytes());
                for method in methods.iter() {
                    bytes.push(method as u8);
                }
            }
            None => bytes.push(0),
        }
        encode_optional_tag(&mut bytes, self.grade.map(|value| value as u8));
        encode_optional_tag(&mut bytes, self.domain.map(|value| value as u8));
        encode_optional_tag(&mut bytes, self.support.map(|value| value as u8));
        encode_optional_tag(&mut bytes, self.completeness.map(|value| value as u8));
        encode_optional_tag(&mut bytes, self.integrity.map(|value| value as u8));
        encode_optional_tag(&mut bytes, self.promotion.map(|value| value as u8));
        bytes.extend_from_slice(&(self.losses.len() as u32).to_be_bytes());
        for loss in &self.losses {
            bytes.push(*loss as u8);
        }
        hash_domain(LEGACY_ASSESSMENT_MIGRATION_IDENTITY_DOMAIN, &bytes)
    }
}

/// Migrate the collapsed legacy v0 claim/evidence pair without guessing.
///
/// The returned sealed receipt preserves all exactly recoverable axes and
/// lists every unavailable or ambiguous axis. In particular `Partial` never
/// becomes a favorable adjudication and `Unsupported` never chooses between
/// outside-domain and missing-capability.
#[must_use]
pub fn migrate_legacy_assessment_v0(
    claim_state: LegacyClaimStateV0,
    evidence: LegacyCombinedEvidenceV0,
) -> LegacyAssessmentMigration {
    let mut losses = BTreeSet::from([
        LegacyAssessmentMigrationLoss::EvidenceMethodsMissing,
        LegacyAssessmentMigrationLoss::EpistemicGradeMissing,
        LegacyAssessmentMigrationLoss::DomainApplicabilityMissing,
        LegacyAssessmentMigrationLoss::OperationalSupportMissing,
        LegacyAssessmentMigrationLoss::PromotionEffectMissing,
    ]);
    let adjudication = match claim_state {
        LegacyClaimStateV0::Pending => Some(ClaimAdjudication::Pending),
        LegacyClaimStateV0::Supported => Some(ClaimAdjudication::Supported),
        LegacyClaimStateV0::Failed => Some(ClaimAdjudication::Failed),
        LegacyClaimStateV0::Refuted => Some(ClaimAdjudication::Refuted),
        LegacyClaimStateV0::Unknown => Some(ClaimAdjudication::Unknown),
        LegacyClaimStateV0::Partial => {
            losses.insert(LegacyAssessmentMigrationLoss::PartialClaimMeaningCollapsed);
            None
        }
        LegacyClaimStateV0::Unsupported => {
            losses.insert(LegacyAssessmentMigrationLoss::UnsupportedCauseCollapsed);
            None
        }
    };
    let (completeness, integrity) = match evidence {
        LegacyCombinedEvidenceV0::Absent => (Some(EvidenceCompleteness::None), None),
        LegacyCombinedEvidenceV0::Partial => (Some(EvidenceCompleteness::Partial), None),
        LegacyCombinedEvidenceV0::Complete => (Some(EvidenceCompleteness::Complete), None),
        LegacyCombinedEvidenceV0::Verified => (None, Some(EvidenceIntegrity::Verified)),
        LegacyCombinedEvidenceV0::CompleteAndVerified => (
            Some(EvidenceCompleteness::Complete),
            Some(EvidenceIntegrity::Verified),
        ),
        LegacyCombinedEvidenceV0::IntegrityFailed => (None, Some(EvidenceIntegrity::Failed)),
    };
    if completeness.is_none() {
        losses.insert(LegacyAssessmentMigrationLoss::EvidenceCompletenessMissing);
    }
    if integrity.is_none() {
        losses.insert(LegacyAssessmentMigrationLoss::EvidenceIntegrityMissing);
    }
    LegacyAssessmentMigration {
        legacy_claim_state: claim_state,
        legacy_evidence: evidence,
        adjudication,
        methods: None,
        grade: None,
        domain: None,
        support: None,
        completeness,
        integrity,
        promotion: None,
        losses,
    }
}

/// Retained conditional skip; never represented by a missing row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedSkip {
    /// Stable identity of the retained skip.
    pub id: String,
    /// Exact conditional predicate that triggered the skip.
    pub predicate: String,
    /// Human/agent-readable reason.
    pub reason: String,
    /// Authority responsible for discharging or reviewing it.
    pub owner: String,
    /// Explicit effect on promotion while the skip remains live.
    pub promotion_effect: PromotionEffect,
}

impl TypedSkip {
    fn validate(&self) -> Result<(), JourneyError> {
        validate_id("skip", &self.id)?;
        validate_text("skip predicate", &self.predicate)?;
        validate_text("skip reason", &self.reason)?;
        validate_text("skip owner", &self.owner)
    }

    fn encode(&self, bytes: &mut Vec<u8>) {
        push_text(bytes, &self.id);
        push_text(bytes, &self.predicate);
        push_text(bytes, &self.reason);
        push_text(bytes, &self.owner);
        bytes.push(self.promotion_effect as u8);
    }
}

/// User-requested predicate family for an operation receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum OperationVerb {
    /// Query retained state without re-adjudicating it.
    Status = 0,
    /// Request cancellation; acceptance precedes terminal drain evidence.
    Cancel = 1,
    /// Request evidence that supports the exact claim.
    Prove = 2,
    /// Request a determinate adjudication, including valid refutation.
    Adjudicate = 3,
    /// Execute admitted planned work.
    Execute = 4,
    /// Verify an exact requested predicate.
    Verify = 5,
    /// Apply publication policy and share artifacts.
    Share = 6,
    /// Replay retained intent and provenance.
    Replay = 7,
}

/// Stable process projection of the current operation only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ProcessCode {
    /// Requested operation predicate satisfied.
    Satisfied = 0,
    /// Requested operation predicate unsatisfied.
    Unsatisfied = 10,
    /// Invalid schema or admission.
    InvalidSchemaOrAdmission = 11,
    /// Indeterminate result or incomplete required operation evidence.
    IndeterminateOrIncomplete = 12,
    /// Requested operation unsupported.
    Unsupported = 13,
    /// Requested operation cancelled and drained.
    CancelledAndDrained = 14,
    /// Requested operation timed out and finalized.
    TimeoutFinalized = 15,
    /// Infrastructure failure prevented a trustworthy result.
    InfrastructureError = 16,
    /// Integrity or security failure prevented a trustworthy result.
    IntegrityOrSecurityFailure = 17,
    /// Requested operation exhausted its budget and finalized.
    BudgetExhaustedFinalized = 18,
}

impl ProcessCode {
    /// Numeric process status used by command surfaces.
    #[must_use]
    pub const fn value(self) -> u8 {
        self as u8
    }
}

/// Receipt for exactly one user-requested operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationReceipt {
    /// Stable id of this user-requested operation.
    pub operation_id: String,
    /// Journey whose intent governs the operation.
    pub journey: JourneyId,
    /// Exact requested operation predicate family.
    pub verb: OperationVerb,
    /// Phase in which the operation was receipted.
    pub phase: JourneyPhase,
    /// Operation-scoped execution and predicate axes.
    pub outcome: ReceiptOutcome,
    /// Optional immutable reference to another scoped receipt.
    pub referenced_receipt: Option<ContentHash>,
    /// Every conditional skip retained by this operation.
    pub skips: Vec<TypedSkip>,
}

impl OperationReceipt {
    /// Validate id, scoped outcome, caps, and retained skips.
    pub fn validate(&self) -> Result<(), JourneyError> {
        validate_id("operation", &self.operation_id)?;
        self.outcome.validate()?;
        if self.skips.len() > MAX_REFERENCES {
            return Err(JourneyError::new(
                "journey-receipt-cap",
                "operation skip count exceeds the receipt cap",
            ));
        }
        let mut ids = BTreeSet::new();
        for skip in &self.skips {
            skip.validate()?;
            if !ids.insert(skip.id.as_str()) {
                return Err(JourneyError::new(
                    "journey-duplicate-skip",
                    format!("duplicate typed skip {:?}", skip.id),
                ));
            }
        }
        Ok(())
    }

    /// Create a scoped query/adjudication operation referencing, not embedding,
    /// a job receipt. Status and cancellation acceptance describe the operation
    /// itself and therefore remain satisfied even when the job is not green.
    pub fn for_job(
        operation_id: impl Into<String>,
        verb: OperationVerb,
        phase: JourneyPhase,
        job: &JobReceipt,
    ) -> Result<Self, JourneyError> {
        job.validate()?;
        let predicate = match verb {
            OperationVerb::Status | OperationVerb::Cancel => RequestedPredicateOutcome::Satisfied,
            OperationVerb::Prove | OperationVerb::Adjudicate => predicate_for_science(verb, job),
            OperationVerb::Execute
            | OperationVerb::Verify
            | OperationVerb::Share
            | OperationVerb::Replay => job.outcome.predicate,
        };
        let receipt = Self {
            operation_id: operation_id.into(),
            journey: job.journey.clone(),
            verb,
            phase,
            outcome: ReceiptOutcome {
                execution: ExecutionDisposition::Completed,
                predicate,
            },
            referenced_receipt: Some(job.digest()?),
            skips: Vec::new(),
        };
        receipt.validate()?;
        Ok(receipt)
    }

    /// Domain-separated content identity of the operation receipt.
    pub fn digest(&self) -> Result<ContentHash, JourneyError> {
        self.validate()?;
        let mut bytes = Vec::new();
        push_text(&mut bytes, &self.operation_id);
        push_text(&mut bytes, self.journey.as_str());
        bytes.push(self.verb as u8);
        bytes.push(self.phase as u8);
        bytes.push(self.outcome.execution as u8);
        bytes.push(self.outcome.predicate as u8);
        match self.referenced_receipt {
            Some(reference) => {
                bytes.push(1);
                push_hash(&mut bytes, reference);
            }
            None => bytes.push(0),
        }
        bytes.extend_from_slice(&(self.skips.len() as u32).to_be_bytes());
        for skip in &self.skips {
            skip.encode(&mut bytes);
        }
        Ok(hash_domain(OPERATION_RECEIPT_DOMAIN, &bytes))
    }

    /// Project only this operation's requested predicate. Referenced job or
    /// campaign receipts are deliberately not traversed.
    #[must_use]
    pub const fn process_code(&self) -> ProcessCode {
        match self.outcome.predicate {
            RequestedPredicateOutcome::Satisfied => ProcessCode::Satisfied,
            RequestedPredicateOutcome::Unsatisfied => ProcessCode::Unsatisfied,
            RequestedPredicateOutcome::InvalidSchemaOrAdmission => {
                ProcessCode::InvalidSchemaOrAdmission
            }
            RequestedPredicateOutcome::IndeterminateOrIncomplete => {
                ProcessCode::IndeterminateOrIncomplete
            }
            RequestedPredicateOutcome::Unsupported => ProcessCode::Unsupported,
            RequestedPredicateOutcome::CancelledAndDrained => ProcessCode::CancelledAndDrained,
            RequestedPredicateOutcome::TimeoutFinalized => ProcessCode::TimeoutFinalized,
            RequestedPredicateOutcome::InfrastructureError => ProcessCode::InfrastructureError,
            RequestedPredicateOutcome::IntegrityOrSecurityFailure => {
                ProcessCode::IntegrityOrSecurityFailure
            }
            RequestedPredicateOutcome::BudgetExhaustedFinalized => {
                ProcessCode::BudgetExhaustedFinalized
            }
        }
    }

    /// Human projection bound to the same receipt digest as the JSONL surface.
    pub fn render_pretty(&self) -> Result<String, JourneyError> {
        Ok(format!(
            "operation={} verb={:?} phase={:?} code={} digest={}",
            self.operation_id,
            self.verb,
            self.phase,
            self.process_code().value(),
            self.digest()?.to_hex()
        ))
    }

    /// Bounded machine projection. Restricted ids make its string fields
    /// JSON-safe without a second escaping grammar.
    pub fn render_json_line(&self) -> Result<String, JourneyError> {
        Ok(format!(
            "{{\"schema\":\"journey-operation-v1\",\"operation\":\"{}\",\"verb\":\"{:?}\",\"phase\":\"{:?}\",\"process_code\":{},\"digest\":\"{}\"}}",
            self.operation_id,
            self.verb,
            self.phase,
            self.process_code().value(),
            self.digest()?.to_hex()
        ))
    }
}

fn predicate_for_science(verb: OperationVerb, job: &JobReceipt) -> RequestedPredicateOutcome {
    if job.science.integrity == EvidenceIntegrity::Failed {
        return RequestedPredicateOutcome::IntegrityOrSecurityFailure;
    }
    match job.outcome.execution {
        ExecutionDisposition::CancelledAndDrained => {
            return RequestedPredicateOutcome::CancelledAndDrained;
        }
        ExecutionDisposition::TimedOutFinalized => {
            return RequestedPredicateOutcome::TimeoutFinalized;
        }
        ExecutionDisposition::InfrastructureFailed => {
            return RequestedPredicateOutcome::InfrastructureError;
        }
        ExecutionDisposition::BudgetExhaustedFinalized => {
            return RequestedPredicateOutcome::BudgetExhaustedFinalized;
        }
        _ => {}
    }
    if job.science.domain == DomainApplicability::OutsideDomain
        || job.science.support == OperationalSupport::MissingCapability
    {
        return RequestedPredicateOutcome::Unsupported;
    }
    if job.science.domain == DomainApplicability::Indeterminate
        || job.science.integrity == EvidenceIntegrity::Unknown
        || job.science.completeness != EvidenceCompleteness::Complete
    {
        return RequestedPredicateOutcome::IndeterminateOrIncomplete;
    }
    match (verb, job.science.adjudication) {
        (OperationVerb::Prove, ClaimAdjudication::Supported) => {
            RequestedPredicateOutcome::Satisfied
        }
        (OperationVerb::Prove, ClaimAdjudication::Failed | ClaimAdjudication::Refuted) => {
            RequestedPredicateOutcome::Unsatisfied
        }
        (
            OperationVerb::Adjudicate,
            ClaimAdjudication::Supported | ClaimAdjudication::Failed | ClaimAdjudication::Refuted,
        ) => RequestedPredicateOutcome::Satisfied,
        _ => RequestedPredicateOutcome::IndeterminateOrIncomplete,
    }
}

/// Receipt for one concrete execution attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptReceipt {
    /// Stable id of the concrete attempt.
    pub attempt_id: String,
    /// Stable parent job id.
    pub job_id: String,
    /// Governing journey id.
    pub journey: JourneyId,
    /// Exact attempt-level requested predicate id.
    pub requested_predicate: String,
    /// Phase at which this attempt receipt was finalized or observed.
    pub phase: JourneyPhase,
    /// Attempt-scoped execution and predicate axes.
    pub outcome: ReceiptOutcome,
    /// Optional immutable predecessor attempt reference.
    pub parent_attempt: Option<ContentHash>,
    /// Ordered content identities of produced artifacts.
    pub artifacts: Vec<ContentHash>,
}

impl AttemptReceipt {
    /// Validate ids, scoped outcome, bounds, and duplicate references.
    pub fn validate(&self) -> Result<(), JourneyError> {
        validate_id("attempt", &self.attempt_id)?;
        validate_id("job", &self.job_id)?;
        validate_id("attempt requested predicate", &self.requested_predicate)?;
        self.outcome.validate()?;
        validate_hash_references("attempt artifacts", &self.artifacts)
    }

    /// Domain-separated content identity of the attempt receipt.
    pub fn digest(&self) -> Result<ContentHash, JourneyError> {
        self.validate()?;
        let mut bytes = Vec::new();
        push_text(&mut bytes, &self.attempt_id);
        push_text(&mut bytes, &self.job_id);
        push_text(&mut bytes, self.journey.as_str());
        push_text(&mut bytes, &self.requested_predicate);
        bytes.push(self.phase as u8);
        encode_outcome(&mut bytes, self.outcome);
        encode_optional_hash(&mut bytes, self.parent_attempt);
        encode_hashes(&mut bytes, &self.artifacts);
        Ok(hash_domain(ATTEMPT_RECEIPT_DOMAIN, &bytes))
    }
}

/// Receipt aggregating attempts for exactly one job and one exact claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobReceipt {
    /// Stable id of the aggregate job.
    pub job_id: String,
    /// Governing journey id.
    pub journey: JourneyId,
    /// Exact job-level requested predicate id.
    pub requested_predicate: String,
    /// Phase at which this job receipt was finalized or observed.
    pub phase: JourneyPhase,
    /// Job-scoped execution and predicate axes.
    pub outcome: ReceiptOutcome,
    /// Ordered immutable references to attempt receipts.
    pub attempts: Vec<ContentHash>,
    /// Exact scientific axes for this job scope.
    pub science: ScientificAssessment,
    /// Every conditional skip retained by this job.
    pub skips: Vec<TypedSkip>,
}

impl JobReceipt {
    /// Validate ids, scope axes, references, claim science, and skips.
    pub fn validate(&self) -> Result<(), JourneyError> {
        validate_id("job", &self.job_id)?;
        validate_id("job requested predicate", &self.requested_predicate)?;
        self.outcome.validate()?;
        validate_hash_references("job attempts", &self.attempts)?;
        self.science.validate()?;
        validate_skips(&self.skips)
    }

    /// Domain-separated content identity of the job receipt.
    pub fn digest(&self) -> Result<ContentHash, JourneyError> {
        self.validate()?;
        let mut bytes = Vec::new();
        push_text(&mut bytes, &self.job_id);
        push_text(&mut bytes, self.journey.as_str());
        push_text(&mut bytes, &self.requested_predicate);
        bytes.push(self.phase as u8);
        encode_outcome(&mut bytes, self.outcome);
        encode_hashes(&mut bytes, &self.attempts);
        self.science.encode(&mut bytes)?;
        encode_skips(&mut bytes, &self.skips);
        Ok(hash_domain(JOB_RECEIPT_DOMAIN, &bytes))
    }
}

/// Receipt aggregating jobs for one manifest-resolved campaign run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CampaignReceipt {
    /// Stable id of this one-profile campaign run.
    pub campaign_id: String,
    /// Governing journey id.
    pub journey: JourneyId,
    /// Exact manifest authority used for selection and execution.
    pub manifest_digest: ContentHash,
    /// Core or Max claim surface.
    pub stratum: Stratum,
    /// Exactly one manifest-resolved profile.
    pub profile: ProfileId,
    /// Exact deterministic selection expansion.
    pub selection_digest: ContentHash,
    /// Exact campaign-level aggregate predicate id.
    pub requested_predicate: String,
    /// Phase at which this campaign receipt was finalized or observed.
    pub phase: JourneyPhase,
    /// Campaign-scoped execution and predicate axes.
    pub outcome: ReceiptOutcome,
    /// Ordered immutable references to job receipts.
    pub jobs: Vec<ContentHash>,
    /// Exact scientific axes for this campaign scope.
    pub science: ScientificAssessment,
    /// Every conditional skip retained by this campaign.
    pub skips: Vec<TypedSkip>,
}

impl CampaignReceipt {
    /// Validate ids, selection/profile, scope axes, science, and skips.
    pub fn validate(&self) -> Result<(), JourneyError> {
        validate_id("campaign", &self.campaign_id)?;
        validate_id("campaign requested predicate", &self.requested_predicate)?;
        self.outcome.validate()?;
        validate_hash_references("campaign jobs", &self.jobs)?;
        validate_profile(&self.profile)?;
        self.science.validate()?;
        validate_skips(&self.skips)
    }

    /// Domain-separated content identity of the campaign receipt.
    pub fn digest(&self) -> Result<ContentHash, JourneyError> {
        self.validate()?;
        let mut bytes = Vec::new();
        push_text(&mut bytes, &self.campaign_id);
        push_text(&mut bytes, self.journey.as_str());
        push_hash(&mut bytes, self.manifest_digest);
        push_text(&mut bytes, self.stratum.name());
        push_text(&mut bytes, &self.profile.render());
        if let ProfileId::Composite(composite) = &self.profile {
            push_hash(&mut bytes, composite.digest());
        }
        push_hash(&mut bytes, self.selection_digest);
        push_text(&mut bytes, &self.requested_predicate);
        bytes.push(self.phase as u8);
        encode_outcome(&mut bytes, self.outcome);
        encode_hashes(&mut bytes, &self.jobs);
        self.science.encode(&mut bytes)?;
        encode_skips(&mut bytes, &self.skips);
        Ok(hash_domain(CAMPAIGN_RECEIPT_DOMAIN, &bytes))
    }
}

fn validate_hash_references(
    what: &'static str,
    references: &[ContentHash],
) -> Result<(), JourneyError> {
    if references.len() > MAX_REFERENCES {
        return Err(JourneyError::new(
            "journey-receipt-cap",
            format!("{what} exceeds {MAX_REFERENCES} entries"),
        ));
    }
    let mut seen = BTreeSet::new();
    for reference in references {
        if !seen.insert(*reference) {
            return Err(JourneyError::new(
                "journey-duplicate-reference",
                format!("{what} contains duplicate digest {}", reference.to_hex()),
            ));
        }
    }
    Ok(())
}

fn validate_skips(skips: &[TypedSkip]) -> Result<(), JourneyError> {
    if skips.len() > MAX_REFERENCES {
        return Err(JourneyError::new(
            "journey-receipt-cap",
            "typed skip count exceeds the receipt cap",
        ));
    }
    let mut seen = BTreeSet::new();
    for skip in skips {
        skip.validate()?;
        if !seen.insert(skip.id.as_str()) {
            return Err(JourneyError::new(
                "journey-duplicate-skip",
                format!("duplicate typed skip {:?}", skip.id),
            ));
        }
    }
    Ok(())
}

fn encode_outcome(bytes: &mut Vec<u8>, outcome: ReceiptOutcome) {
    bytes.push(outcome.execution as u8);
    bytes.push(outcome.predicate as u8);
}

fn encode_optional_tag(bytes: &mut Vec<u8>, value: Option<u8>) {
    match value {
        Some(value) => {
            bytes.push(1);
            bytes.push(value);
        }
        None => bytes.push(0),
    }
}

fn encode_optional_hash(bytes: &mut Vec<u8>, value: Option<ContentHash>) {
    match value {
        Some(value) => {
            bytes.push(1);
            push_hash(bytes, value);
        }
        None => bytes.push(0),
    }
}

fn encode_hashes(bytes: &mut Vec<u8>, values: &[ContentHash]) {
    bytes.extend_from_slice(&(values.len() as u32).to_be_bytes());
    for value in values {
        push_hash(bytes, *value);
    }
}

fn encode_skips(bytes: &mut Vec<u8>, skips: &[TypedSkip]) {
    bytes.extend_from_slice(&(skips.len() as u32).to_be_bytes());
    for skip in skips {
        skip.encode(bytes);
    }
}

/// Wire schema identifier for bounded redacted `fs-obs` journey projections.
pub const JOURNEY_PROJECTION_SCHEMA: &str = "frankensim.fs-obs.journey-projection.v1";
/// Projection rule version bound into every emitted JSONL and pretty record.
pub const JOURNEY_PROJECTION_RULE_VERSION: u32 = 1;
/// Domain tag separating journey projection digests from receipt digests.
pub const JOURNEY_PROJECTION_DOMAIN: &str = "org.frankensim.fs-vmanifest.journey-projection.v1";
/// Domain tag separating expanded per-profile campaign run specs.
pub const CAMPAIGN_RUN_SPEC_DOMAIN: &str = "org.frankensim.fs-vmanifest.campaign-run-spec.v1";
/// Hard byte cap for one serialized JSONL or pretty projection record.
pub const MAX_PROJECTION_WIRE_BYTES: usize = 65_536;
/// Hard cap on retained diagnostic strings per projection record.
pub const MAX_PROJECTION_DIAGNOSTICS: usize = 64;

/// Explicit phase-control actions tested across every [`JourneyPhase`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PhaseControlAction {
    /// Request cancellation transition (`-> Cancel`).
    Cancel = 0,
    /// Request pause transition (`-> Pause`).
    Pause = 1,
    /// Request migration transition (`-> Migrate`).
    Migrate = 2,
    /// Request resume transition (`-> Resume`).
    Resume = 3,
    /// Request fork transition (`-> Fork`).
    Fork = 4,
}

impl PhaseControlAction {
    /// Target phase named by this control action.
    #[must_use]
    pub const fn target_phase(self) -> JourneyPhase {
        match self {
            Self::Cancel => JourneyPhase::Cancel,
            Self::Pause => JourneyPhase::Pause,
            Self::Migrate => JourneyPhase::Migrate,
            Self::Resume => JourneyPhase::Resume,
            Self::Fork => JourneyPhase::Fork,
        }
    }
}

impl JourneyCursor {
    /// Apply one phase-control action (`Cancel`, `Pause`, `Migrate`, `Resume`,
    /// or `Fork`). Illegal transitions refuse without mutating cursor state.
    pub fn apply_control(&mut self, action: PhaseControlAction) -> Result<(), JourneyError> {
        self.transition(action.target_phase())
    }
}

/// Validate a proposed phase-transition edge list against the production
/// journey phase graph.
///
/// Refuses empty graphs, self-loops, duplicate edges, transitions disallowed by
/// [`JourneyPhase::allows`], graphs missing [`JourneyPhase::Discover`], and any
/// vertex unreachable from [`JourneyPhase::Discover`].
pub fn validate_phase_graph(edges: &[(JourneyPhase, JourneyPhase)]) -> Result<(), JourneyError> {
    if edges.is_empty() {
        return Err(JourneyError::new(
            "journey-malformed-phase-graph",
            "phase graph must contain at least one edge",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut vertices = BTreeSet::new();
    let mut adj: std::collections::BTreeMap<JourneyPhase, Vec<JourneyPhase>> =
        std::collections::BTreeMap::new();
    for &(from, to) in edges {
        if from == to {
            return Err(JourneyError::new(
                "journey-malformed-phase-graph",
                format!("self-loop on phase {from:?} is forbidden"),
            ));
        }
        if !from.allows(to) {
            return Err(JourneyError::new(
                "journey-malformed-phase-graph",
                format!("disallowed phase graph edge {from:?} -> {to:?}"),
            ));
        }
        if !seen.insert((from, to)) {
            return Err(JourneyError::new(
                "journey-malformed-phase-graph",
                format!("duplicate phase graph edge {from:?} -> {to:?}"),
            ));
        }
        vertices.insert(from);
        vertices.insert(to);
        adj.entry(from).or_default().push(to);
    }
    if !vertices.contains(&JourneyPhase::Discover) {
        return Err(JourneyError::new(
            "journey-malformed-phase-graph",
            "phase graph must include Discover as its entry vertex",
        ));
    }
    let mut reachable = BTreeSet::new();
    let mut stack = vec![JourneyPhase::Discover];
    while let Some(node) = stack.pop() {
        if reachable.insert(node) {
            if let Some(nexts) = adj.get(&node) {
                for &nxt in nexts {
                    if !reachable.contains(&nxt) {
                        stack.push(nxt);
                    }
                }
            }
        }
    }
    if reachable.len() != vertices.len() {
        return Err(JourneyError::new(
            "journey-malformed-phase-graph",
            format!(
                "phase graph has {} unreachable vertex/vertices from Discover",
                vertices.len() - reachable.len()
            ),
        ));
    }
    Ok(())
}

/// One expanded, single-profile campaign run derived from a multi-profile suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CampaignRunSpec {
    /// Deterministic stable run identifier (`<journey>/<profile>`).
    pub run_id: String,
    /// Exact governing journey manifest bound to this single atomic or composite profile.
    pub manifest: JourneyManifest,
    /// Content digest of `manifest`.
    pub manifest_digest: ContentHash,
    /// Domain-separated content digest of this expanded run spec.
    pub run_digest: ContentHash,
}

/// Expand a multi-profile suite request into separate single-profile
/// [`CampaignRunSpec`] entries, each producing its own separately retained
/// [`CampaignReceipt`].
///
/// Refuses empty profile lists, duplicate rendered profiles, or invalid
/// composite definitions.
pub fn expand_campaign_runs(
    base: &JourneyManifest,
    requested_profiles: &[ProfileId],
) -> Result<Vec<CampaignRunSpec>, JourneyError> {
    base.validate()?;
    if requested_profiles.is_empty() {
        return Err(JourneyError::new(
            "journey-profile-expansion-empty",
            "multi-profile expansion requires at least one profile",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(requested_profiles.len());
    for profile in requested_profiles {
        validate_profile(profile)?;
        let rendered = profile.render();
        if !seen.insert(rendered.clone()) {
            return Err(JourneyError::new(
                "journey-duplicate-profile-expansion",
                format!("duplicate profile {rendered:?} in multi-profile expansion"),
            ));
        }
        let mut run_manifest = base.clone();
        run_manifest.profile = profile.clone();
        let manifest_digest = run_manifest.digest()?;
        let safe_profile = rendered.replace('@', "-");
        let run_id = format!("{}/{safe_profile}", base.journey.as_str());
        validate_id("campaign-run", &run_id)?;
        let mut bytes = Vec::new();
        push_text(&mut bytes, &run_id);
        push_hash(&mut bytes, manifest_digest);
        let run_digest = hash_domain(CAMPAIGN_RUN_SPEC_DOMAIN, &bytes);
        out.push(CampaignRunSpec {
            run_id,
            manifest: run_manifest,
            manifest_digest,
            run_digest,
        });
    }
    Ok(out)
}

/// Mutation-testable guard mask covering every fail-closed V.4.1 projection,
/// receipt, promotion, and redaction invariant. Production code ALWAYS runs
/// [`JourneyGuardMask::ALL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JourneyGuardMask {
    /// Enforce nonblank Five Explicits on `JourneyManifest`.
    pub check_five_explicits: bool,
    /// Enforce consistency between terminal `ExecutionDisposition` and `RequestedPredicateOutcome`.
    pub check_outcome_consistency: bool,
    /// Enforce fail-closed scientific promotion conjunction.
    pub check_promotion_conjunction: bool,
    /// Enforce `EvidenceIntegrity::Failed` precedence over favorable adjudication.
    pub check_integrity_precedence: bool,
    /// Keep `TimedOutFinalized` and `BudgetExhaustedFinalized` strictly distinct.
    pub check_timeout_vs_budget_separation: bool,
    /// Enforce `OperationVerb::Prove` returning `Unsatisfied` on `Refuted`/`Failed`.
    pub check_prove_refutation_unsatisfied: bool,
    /// Derive `Unsupported` strictly from `OutsideDomain` or `MissingCapability`.
    pub check_unsupported_derivation: bool,
    /// Require `EvidenceCompleteness::Complete` before projecting favorable truth.
    pub check_completeness_required_for_truth: bool,
    /// Refuse deleted/empty `requested_predicate` on scoped receipts.
    pub check_deleted_predicate_refusal: bool,
    /// Redact declared secret material from JSONL and pretty projections.
    pub check_secret_redaction: bool,
}

impl JourneyGuardMask {
    /// All V.4.1 guards active (mandatory for production calls).
    pub const ALL: Self = Self {
        check_five_explicits: true,
        check_outcome_consistency: true,
        check_promotion_conjunction: true,
        check_integrity_precedence: true,
        check_timeout_vs_budget_separation: true,
        check_prove_refutation_unsatisfied: true,
        check_unsupported_derivation: true,
        check_completeness_required_for_truth: true,
        check_deleted_predicate_refusal: true,
        check_secret_redaction: true,
    };
}

/// Validate a [`JourneyManifest`] under an explicit [`JourneyGuardMask`]
/// (production callers use [`JourneyManifest::validate`]).
pub fn validate_manifest_with_mask(
    manifest: &JourneyManifest,
    mask: JourneyGuardMask,
) -> Result<(), JourneyError> {
    if manifest.schema_version == 0 {
        return Err(JourneyError::new(
            "journey-schema-version",
            "journey schema version must be nonzero",
        ));
    }
    if mask.check_five_explicits {
        for (field, value) in [
            ("units", manifest.explicits.units),
            ("seeds", manifest.explicits.seeds),
            ("budgets", manifest.explicits.budgets),
            ("versions", manifest.explicits.versions),
            ("capabilities", manifest.explicits.capabilities),
        ] {
            validate_text(field, value).map_err(|_| {
                JourneyError::new(
                    "journey-five-explicits",
                    format!("Five Explicits field {field} is missing or out of bounds"),
                )
            })?;
        }
    }
    manifest.artifact_sandbox.validate()?;
    manifest.public_surface.validate()?;
    manifest.scale.validate()?;
    manifest.defaults.validate()?;
    validate_profile(&manifest.profile)
}

/// Validate a [`ReceiptOutcome`] under an explicit [`JourneyGuardMask`].
pub fn validate_outcome_with_mask(
    outcome: ReceiptOutcome,
    mask: JourneyGuardMask,
) -> Result<(), JourneyError> {
    if !mask.check_outcome_consistency {
        return Ok(());
    }
    outcome.validate()
}

/// Validate a [`ScientificAssessment`] under an explicit [`JourneyGuardMask`].
pub fn validate_science_with_mask(
    science: &ScientificAssessment,
    mask: JourneyGuardMask,
) -> Result<(), JourneyError> {
    science.claim.normalized_graph()?;
    if mask.check_promotion_conjunction {
        return science.validate();
    }
    Ok(())
}

/// Project an [`OperationReceipt`] referencing `job` under an explicit
/// [`JourneyGuardMask`] for mutation testing of every projection edge.
pub fn project_operation_for_job_with_mask(
    operation_id: impl Into<String>,
    verb: OperationVerb,
    phase: JourneyPhase,
    job: &JobReceipt,
    mask: JourneyGuardMask,
) -> Result<OperationReceipt, JourneyError> {
    if mask.check_deleted_predicate_refusal {
        validate_id("job requested predicate", &job.requested_predicate)?;
    }
    validate_id("job", &job.job_id)?;
    validate_outcome_with_mask(job.outcome, mask)?;
    validate_hash_references("job attempts", &job.attempts)?;
    validate_science_with_mask(&job.science, mask)?;
    validate_skips(&job.skips)?;

    let predicate = match verb {
        OperationVerb::Status | OperationVerb::Cancel => RequestedPredicateOutcome::Satisfied,
        OperationVerb::Prove | OperationVerb::Adjudicate => {
            predicate_for_science_with_mask(verb, job, mask)
        }
        OperationVerb::Execute
        | OperationVerb::Verify
        | OperationVerb::Share
        | OperationVerb::Replay => job.outcome.predicate,
    };
    let receipt = OperationReceipt {
        operation_id: operation_id.into(),
        journey: job.journey.clone(),
        verb,
        phase,
        outcome: ReceiptOutcome {
            execution: ExecutionDisposition::Completed,
            predicate,
        },
        referenced_receipt: Some(if mask.check_deleted_predicate_refusal {
            job.digest()?
        } else {
            hash_domain(JOB_RECEIPT_DOMAIN, job.job_id.as_bytes())
        }),
        skips: Vec::new(),
    };
    validate_id("operation", &receipt.operation_id)?;
    validate_outcome_with_mask(receipt.outcome, mask)?;
    Ok(receipt)
}

fn predicate_for_science_with_mask(
    verb: OperationVerb,
    job: &JobReceipt,
    mask: JourneyGuardMask,
) -> RequestedPredicateOutcome {
    if mask.check_integrity_precedence && job.science.integrity == EvidenceIntegrity::Failed {
        return RequestedPredicateOutcome::IntegrityOrSecurityFailure;
    }
    match job.outcome.execution {
        ExecutionDisposition::CancelledAndDrained => {
            return RequestedPredicateOutcome::CancelledAndDrained;
        }
        ExecutionDisposition::TimedOutFinalized => {
            return RequestedPredicateOutcome::TimeoutFinalized;
        }
        ExecutionDisposition::InfrastructureFailed => {
            return RequestedPredicateOutcome::InfrastructureError;
        }
        ExecutionDisposition::BudgetExhaustedFinalized => {
            return if mask.check_timeout_vs_budget_separation {
                RequestedPredicateOutcome::BudgetExhaustedFinalized
            } else {
                RequestedPredicateOutcome::TimeoutFinalized
            };
        }
        _ => {}
    }
    if mask.check_unsupported_derivation
        && (job.science.domain == DomainApplicability::OutsideDomain
            || job.science.support == OperationalSupport::MissingCapability)
    {
        return RequestedPredicateOutcome::Unsupported;
    }
    if job.science.domain == DomainApplicability::Indeterminate
        || (mask.check_integrity_precedence && job.science.integrity == EvidenceIntegrity::Unknown)
        || (mask.check_completeness_required_for_truth
            && job.science.completeness != EvidenceCompleteness::Complete)
    {
        return RequestedPredicateOutcome::IndeterminateOrIncomplete;
    }
    match (verb, job.science.adjudication) {
        (OperationVerb::Prove, ClaimAdjudication::Supported) => {
            RequestedPredicateOutcome::Satisfied
        }
        (OperationVerb::Prove, ClaimAdjudication::Failed | ClaimAdjudication::Refuted) => {
            if mask.check_prove_refutation_unsatisfied {
                RequestedPredicateOutcome::Unsatisfied
            } else {
                RequestedPredicateOutcome::Satisfied
            }
        }
        (
            OperationVerb::Adjudicate,
            ClaimAdjudication::Supported | ClaimAdjudication::Failed | ClaimAdjudication::Refuted,
        ) => RequestedPredicateOutcome::Satisfied,
        _ => RequestedPredicateOutcome::IndeterminateOrIncomplete,
    }
}

/// Distinct scope tag carried by durable wire projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ReceiptScopeKind {
    /// One user-requested operation (the sole scope that carries `process_code`).
    Operation = 0,
    /// One concrete execution attempt.
    Attempt = 1,
    /// One aggregate job and exact claim revision.
    Job = 2,
    /// One single-profile campaign run.
    Campaign = 3,
}

impl ReceiptScopeKind {
    /// Stable lowercase wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Operation => "operation",
            Self::Attempt => "attempt",
            Self::Job => "job",
            Self::Campaign => "campaign",
        }
    }

    fn parse(s: &str) -> Result<Self, JourneyError> {
        match s {
            "operation" => Ok(Self::Operation),
            "attempt" => Ok(Self::Attempt),
            "job" => Ok(Self::Job),
            "campaign" => Ok(Self::Campaign),
            other => Err(JourneyError::new(
                "journey-wire-invalid",
                format!("unknown receipt scope {other:?}"),
            )),
        }
    }
}

/// Owned copy of [`FiveExplicits`] retained in durable wire projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiveExplicitsOwned {
    /// Declared unit system and conventions.
    pub units: String,
    /// Declared deterministic RNG stream/seed specification.
    pub seeds: String,
    /// Declared time/memory/accuracy budgets.
    pub budgets: String,
    /// Declared schema/toolchain/fixture versions.
    pub versions: String,
    /// Declared admitted runtime capabilities.
    pub capabilities: String,
}

impl From<FiveExplicits> for FiveExplicitsOwned {
    fn from(value: FiveExplicits) -> Self {
        Self {
            units: value.units.to_owned(),
            seeds: value.seeds.to_owned(),
            budgets: value.budgets.to_owned(),
            versions: value.versions.to_owned(),
            capabilities: value.capabilities.to_owned(),
        }
    }
}

/// Oracle, TCB, tolerance derivation, diagnostics, and replay metadata retained
/// in bounded redacted `fs-obs` JSONL/pretty logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleTcbContext {
    /// Independent oracle or checker identity.
    pub oracle_id: String,
    /// Declared trusted-computing-base boundary.
    pub tcb_boundary: String,
    /// Tolerance derivation or rule reference.
    pub tolerance_derivation: String,
    /// Replay pointer or command reference.
    pub replay_pointer: String,
    /// Bounded diagnostic notes (redacted before emission).
    pub diagnostics: Vec<String>,
}

impl OracleTcbContext {
    /// Validate nonblank, control-free oracle/TCB/tolerance/replay fields and diagnostic count cap.
    pub fn validate(&self) -> Result<(), JourneyError> {
        for (field, value) in [
            ("oracle_id", self.oracle_id.as_str()),
            ("tcb_boundary", self.tcb_boundary.as_str()),
            ("tolerance_derivation", self.tolerance_derivation.as_str()),
            ("replay_pointer", self.replay_pointer.as_str()),
        ] {
            validate_text(field, value)?;
            if value.chars().any(char::is_control) {
                return Err(JourneyError::new(
                    "journey-wire-control-char",
                    format!("{field} cannot contain control characters"),
                ));
            }
        }
        if self.diagnostics.len() > MAX_PROJECTION_DIAGNOSTICS {
            return Err(JourneyError::new(
                "journey-wire-cap",
                format!(
                    "diagnostic count {} exceeds cap {MAX_PROJECTION_DIAGNOSTICS}",
                    self.diagnostics.len()
                ),
            ));
        }
        Ok(())
    }
}

/// Projected scientific axes retained on `Job` and `Campaign` wire records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectedScienceSummary {
    /// Exact claim subject revision digest hex.
    pub claim_subject_hex: String,
    /// Normalized claim record + relation graph digest hex.
    pub claim_digest_hex: String,
    /// Scientific adjudication label.
    pub adjudication: &'static str,
    /// Ordered admitted evidence method labels.
    pub methods: Vec<&'static str>,
    /// Epistemic grade label.
    pub grade: &'static str,
    /// Domain applicability label.
    pub domain: &'static str,
    /// Operational support label.
    pub support: &'static str,
    /// Evidence completeness label.
    pub completeness: &'static str,
    /// Evidence integrity label.
    pub integrity: &'static str,
    /// Authority promotion effect label.
    pub promotion: &'static str,
}

/// Complete durable wire/log projection for one scoped V.4.1 receipt, supporting
/// bounded redacted `fs-obs` JSONL and semantically equivalent human pretty output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JourneyProjectionRecord {
    /// Wire schema identifier ([`JOURNEY_PROJECTION_SCHEMA`]).
    pub schema: &'static str,
    /// Process-projection rule version ([`JOURNEY_PROJECTION_RULE_VERSION`]).
    pub projection_rule_version: u32,
    /// Receipt scope (`operation`, `attempt`, `job`, or `campaign`).
    pub scope: ReceiptScopeKind,
    /// Stable receipt identifier at this scope.
    pub receipt_id: String,
    /// Hex-encoded content digest of the exact underlying receipt.
    pub receipt_digest_hex: String,
    /// Governing journey identifier.
    pub journey_id: String,
    /// Optional governing manifest digest hex.
    pub manifest_digest_hex: Option<String>,
    /// Optional claim stratum (`core` or `max`).
    pub stratum: Option<&'static str>,
    /// Optional manifest-resolved profile name.
    pub profile: Option<String>,
    /// Optional Five Explicits bound into the governing manifest.
    pub explicits: Option<FiveExplicitsOwned>,
    /// Optional operation verb (`Some` only for `Operation` scope).
    pub verb: Option<&'static str>,
    /// Journey phase at receipt emission.
    pub phase: &'static str,
    /// Scoped execution disposition.
    pub execution: &'static str,
    /// Scoped requested predicate outcome.
    pub requested_predicate_outcome: &'static str,
    /// Optional scoped requested predicate identifier (Attempt/Job/Campaign).
    pub requested_predicate_id: Option<String>,
    /// Projected numeric process exit code (`Some` ONLY for `Operation` scope).
    pub process_code: Option<u8>,
    /// Optional scientific axes (`Some` for `Job` and `Campaign` scopes).
    pub science: Option<ProjectedScienceSummary>,
    /// Optional oracle/TCB/tolerance/replay/diagnostics context.
    pub oracle_tcb: Option<OracleTcbContext>,
    /// Bounded hex digests of referenced child/target receipts.
    pub referenced_receipts: Vec<String>,
    /// Bounded retained typed skip IDs.
    pub skip_ids: Vec<String>,
    /// Bounded hex digests of produced artifacts.
    pub artifact_digests: Vec<String>,
}

/// Parsed representation produced identically by [`parse_jsonl_projection`] and
/// [`parse_pretty_projection`] to verify machine/human semantic equivalence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedJourneyProjection {
    /// Parsed schema identifier.
    pub schema: String,
    /// Parsed projection rule version.
    pub projection_rule_version: u32,
    /// Parsed receipt scope.
    pub scope: ReceiptScopeKind,
    /// Parsed receipt identifier.
    pub receipt_id: String,
    /// Parsed receipt digest hex (64 lowercase hex chars).
    pub receipt_digest_hex: String,
    /// Parsed journey identifier.
    pub journey_id: String,
    /// Parsed optional manifest digest hex.
    pub manifest_digest_hex: Option<String>,
    /// Parsed optional stratum name.
    pub stratum: Option<String>,
    /// Parsed optional profile name.
    pub profile: Option<String>,
    /// Parsed optional operation verb.
    pub verb: Option<String>,
    /// Parsed journey phase name.
    pub phase: String,
    /// Parsed execution disposition name.
    pub execution: String,
    /// Parsed requested predicate outcome name.
    pub requested_predicate_outcome: String,
    /// Parsed optional requested predicate identifier.
    pub requested_predicate_id: Option<String>,
    /// Parsed optional process code (present iff `scope == ReceiptScopeKind::Operation`).
    pub process_code: Option<u8>,
    /// Parsed optional claim adjudication (Job/Campaign).
    pub claim_adjudication: Option<String>,
    /// Parsed optional completeness axis (Job/Campaign).
    pub completeness: Option<String>,
    /// Parsed optional integrity axis (Job/Campaign).
    pub integrity: Option<String>,
    /// Parsed optional promotion axis (Job/Campaign).
    pub promotion: Option<String>,
    /// Parsed optional oracle identifier.
    pub oracle_id: Option<String>,
    /// Parsed optional replay pointer.
    pub replay_pointer: Option<String>,
    /// Parsed projection digest hex (64 lowercase hex chars).
    pub projection_digest_hex: String,
}

impl JourneyProjectionRecord {
    /// Project an [`OperationReceipt`] into a durable wire/log record.
    pub fn from_operation(
        receipt: &OperationReceipt,
        manifest: Option<&JourneyManifest>,
        oracle_tcb: Option<OracleTcbContext>,
    ) -> Result<Self, JourneyError> {
        let receipt_digest = receipt.digest()?;
        let (manifest_digest_hex, stratum, profile, explicits) = extract_manifest_meta(manifest)?;
        if let Some(ctx) = &oracle_tcb {
            ctx.validate()?;
        }
        Ok(Self {
            schema: JOURNEY_PROJECTION_SCHEMA,
            projection_rule_version: JOURNEY_PROJECTION_RULE_VERSION,
            scope: ReceiptScopeKind::Operation,
            receipt_id: receipt.operation_id.clone(),
            receipt_digest_hex: receipt_digest.to_hex(),
            journey_id: receipt.journey.as_str().to_owned(),
            manifest_digest_hex,
            stratum,
            profile,
            explicits,
            verb: Some(verb_name(receipt.verb)),
            phase: phase_name(receipt.phase),
            execution: execution_name(receipt.outcome.execution),
            requested_predicate_outcome: predicate_outcome_name(receipt.outcome.predicate),
            requested_predicate_id: None,
            process_code: Some(receipt.process_code().value()),
            science: None,
            oracle_tcb,
            referenced_receipts: receipt
                .referenced_receipt
                .into_iter()
                .map(|h| h.to_hex())
                .collect(),
            skip_ids: receipt.skips.iter().map(|s| s.id.clone()).collect(),
            artifact_digests: Vec::new(),
        })
    }

    /// Project an [`AttemptReceipt`] into a durable wire/log record (`process_code = None`).
    pub fn from_attempt(
        receipt: &AttemptReceipt,
        manifest: Option<&JourneyManifest>,
        oracle_tcb: Option<OracleTcbContext>,
    ) -> Result<Self, JourneyError> {
        let receipt_digest = receipt.digest()?;
        let (manifest_digest_hex, stratum, profile, explicits) = extract_manifest_meta(manifest)?;
        if let Some(ctx) = &oracle_tcb {
            ctx.validate()?;
        }
        Ok(Self {
            schema: JOURNEY_PROJECTION_SCHEMA,
            projection_rule_version: JOURNEY_PROJECTION_RULE_VERSION,
            scope: ReceiptScopeKind::Attempt,
            receipt_id: receipt.attempt_id.clone(),
            receipt_digest_hex: receipt_digest.to_hex(),
            journey_id: receipt.journey.as_str().to_owned(),
            manifest_digest_hex,
            stratum,
            profile,
            explicits,
            verb: None,
            phase: phase_name(receipt.phase),
            execution: execution_name(receipt.outcome.execution),
            requested_predicate_outcome: predicate_outcome_name(receipt.outcome.predicate),
            requested_predicate_id: Some(receipt.requested_predicate.clone()),
            process_code: None,
            science: None,
            oracle_tcb,
            referenced_receipts: receipt
                .parent_attempt
                .into_iter()
                .map(|h| h.to_hex())
                .collect(),
            skip_ids: Vec::new(),
            artifact_digests: receipt.artifacts.iter().map(ContentHash::to_hex).collect(),
        })
    }

    /// Project a [`JobReceipt`] into a durable wire/log record (`process_code = None`).
    pub fn from_job(
        receipt: &JobReceipt,
        manifest: Option<&JourneyManifest>,
        oracle_tcb: Option<OracleTcbContext>,
    ) -> Result<Self, JourneyError> {
        let receipt_digest = receipt.digest()?;
        let (manifest_digest_hex, stratum, profile, explicits) = extract_manifest_meta(manifest)?;
        if let Some(ctx) = &oracle_tcb {
            ctx.validate()?;
        }
        Ok(Self {
            schema: JOURNEY_PROJECTION_SCHEMA,
            projection_rule_version: JOURNEY_PROJECTION_RULE_VERSION,
            scope: ReceiptScopeKind::Job,
            receipt_id: receipt.job_id.clone(),
            receipt_digest_hex: receipt_digest.to_hex(),
            journey_id: receipt.journey.as_str().to_owned(),
            manifest_digest_hex,
            stratum,
            profile,
            explicits,
            verb: None,
            phase: phase_name(receipt.phase),
            execution: execution_name(receipt.outcome.execution),
            requested_predicate_outcome: predicate_outcome_name(receipt.outcome.predicate),
            requested_predicate_id: Some(receipt.requested_predicate.clone()),
            process_code: None,
            science: Some(project_science(&receipt.science)?),
            oracle_tcb,
            referenced_receipts: receipt.attempts.iter().map(ContentHash::to_hex).collect(),
            skip_ids: receipt.skips.iter().map(|s| s.id.clone()).collect(),
            artifact_digests: Vec::new(),
        })
    }

    /// Project a [`CampaignReceipt`] into a durable wire/log record (`process_code = None`).
    pub fn from_campaign(
        receipt: &CampaignReceipt,
        manifest: Option<&JourneyManifest>,
        oracle_tcb: Option<OracleTcbContext>,
    ) -> Result<Self, JourneyError> {
        let receipt_digest = receipt.digest()?;
        let (_, _, _, explicits) = extract_manifest_meta(manifest)?;
        if let Some(ctx) = &oracle_tcb {
            ctx.validate()?;
        }
        Ok(Self {
            schema: JOURNEY_PROJECTION_SCHEMA,
            projection_rule_version: JOURNEY_PROJECTION_RULE_VERSION,
            scope: ReceiptScopeKind::Campaign,
            receipt_id: receipt.campaign_id.clone(),
            receipt_digest_hex: receipt_digest.to_hex(),
            journey_id: receipt.journey.as_str().to_owned(),
            manifest_digest_hex: Some(receipt.manifest_digest.to_hex()),
            stratum: Some(receipt.stratum.name()),
            profile: Some(receipt.profile.render()),
            explicits,
            verb: None,
            phase: phase_name(receipt.phase),
            execution: execution_name(receipt.outcome.execution),
            requested_predicate_outcome: predicate_outcome_name(receipt.outcome.predicate),
            requested_predicate_id: Some(receipt.requested_predicate.clone()),
            process_code: None,
            science: Some(project_science(&receipt.science)?),
            oracle_tcb,
            referenced_receipts: receipt.jobs.iter().map(ContentHash::to_hex).collect(),
            skip_ids: receipt.skips.iter().map(|s| s.id.clone()).collect(),
            artifact_digests: Vec::new(),
        })
    }

    /// Deterministic domain-separated BLAKE3 digest of this redacted projection.
    #[must_use]
    pub fn projection_digest(&self, secrets: &[&str], redact: bool) -> ContentHash {
        let mut bytes = Vec::new();
        push_text(&mut bytes, self.schema);
        bytes.extend_from_slice(&self.projection_rule_version.to_be_bytes());
        bytes.push(self.scope as u8);
        push_text(&mut bytes, &self.receipt_id);
        push_text(&mut bytes, &self.receipt_digest_hex);
        push_text(&mut bytes, &self.journey_id);
        push_opt_text(&mut bytes, self.manifest_digest_hex.as_deref());
        push_opt_text(&mut bytes, self.stratum);
        push_opt_text(&mut bytes, self.profile.as_deref());
        push_opt_text(&mut bytes, self.verb);
        push_text(&mut bytes, self.phase);
        push_text(&mut bytes, self.execution);
        push_text(&mut bytes, self.requested_predicate_outcome);
        push_opt_text(&mut bytes, self.requested_predicate_id.as_deref());
        encode_optional_tag(&mut bytes, self.process_code);
        if let Some(sci) = &self.science {
            bytes.push(1);
            push_text(&mut bytes, &sci.claim_subject_hex);
            push_text(&mut bytes, &sci.claim_digest_hex);
            push_text(&mut bytes, sci.adjudication);
            push_text(&mut bytes, sci.grade);
            push_text(&mut bytes, sci.domain);
            push_text(&mut bytes, sci.support);
            push_text(&mut bytes, sci.completeness);
            push_text(&mut bytes, sci.integrity);
            push_text(&mut bytes, sci.promotion);
        } else {
            bytes.push(0);
        }
        if let Some(ctx) = &self.oracle_tcb {
            bytes.push(1);
            push_text(&mut bytes, &redact_str(&ctx.oracle_id, secrets, redact));
            push_text(&mut bytes, &redact_str(&ctx.tcb_boundary, secrets, redact));
            push_text(
                &mut bytes,
                &redact_str(&ctx.tolerance_derivation, secrets, redact),
            );
            push_text(
                &mut bytes,
                &redact_str(&ctx.replay_pointer, secrets, redact),
            );
        } else {
            bytes.push(0);
        }
        hash_domain(JOURNEY_PROJECTION_DOMAIN, &bytes)
    }

    /// Render a bounded, secret-redacted `fs-obs` JSONL record (production redaction active).
    pub fn render_jsonl(&self, secrets: &[&str]) -> Result<String, JourneyError> {
        self.render_jsonl_with_mask(secrets, JourneyGuardMask::ALL)
    }

    /// Render a bounded JSONL record under an explicit [`JourneyGuardMask`].
    pub fn render_jsonl_with_mask(
        &self,
        secrets: &[&str],
        mask: JourneyGuardMask,
    ) -> Result<String, JourneyError> {
        if (self.scope == ReceiptScopeKind::Operation) != self.process_code.is_some() {
            return Err(JourneyError::new(
                "journey-wire-scope-code",
                "process_code is permitted if and only if scope is operation",
            ));
        }
        let redact = mask.check_secret_redaction;
        let digest_hex = self.projection_digest(secrets, redact).to_hex();
        let mut out = String::with_capacity(512);
        out.push('{');
        push_json_kv(&mut out, "schema", self.schema, false);
        push_json_num(
            &mut out,
            "projection_rule_version",
            u64::from(self.projection_rule_version),
            true,
        );
        push_json_kv(&mut out, "scope", self.scope.as_str(), true);
        push_json_kv(&mut out, "receipt_id", &self.receipt_id, true);
        push_json_kv(&mut out, "receipt_digest", &self.receipt_digest_hex, true);
        push_json_kv(&mut out, "journey", &self.journey_id, true);
        push_json_opt_kv(
            &mut out,
            "manifest_digest",
            self.manifest_digest_hex.as_deref(),
            true,
        );
        push_json_opt_kv(&mut out, "stratum", self.stratum, true);
        push_json_opt_kv(&mut out, "profile", self.profile.as_deref(), true);
        push_json_opt_kv(&mut out, "verb", self.verb, true);
        push_json_kv(&mut out, "phase", self.phase, true);
        push_json_kv(&mut out, "execution", self.execution, true);
        push_json_kv(
            &mut out,
            "requested_predicate_outcome",
            self.requested_predicate_outcome,
            true,
        );
        push_json_opt_kv(
            &mut out,
            "requested_predicate_id",
            self.requested_predicate_id.as_deref(),
            true,
        );
        match self.process_code {
            Some(code) => push_json_num(&mut out, "process_code", u64::from(code), true),
            None => out.push_str(",\"process_code\":null"),
        }
        if let Some(exp) = &self.explicits {
            let u = redact_str(&exp.units, secrets, redact);
            let s = redact_str(&exp.seeds, secrets, redact);
            let b = redact_str(&exp.budgets, secrets, redact);
            let v = redact_str(&exp.versions, secrets, redact);
            let c = redact_str(&exp.capabilities, secrets, redact);
            push_json_kv(&mut out, "explicits_units", &u, true);
            push_json_kv(&mut out, "explicits_seeds", &s, true);
            push_json_kv(&mut out, "explicits_budgets", &b, true);
            push_json_kv(&mut out, "explicits_versions", &v, true);
            push_json_kv(&mut out, "explicits_capabilities", &c, true);
        }
        if let Some(sci) = &self.science {
            push_json_kv(&mut out, "claim_subject", &sci.claim_subject_hex, true);
            push_json_kv(&mut out, "claim_digest", &sci.claim_digest_hex, true);
            push_json_kv(&mut out, "claim_adjudication", sci.adjudication, true);
            let methods_joined = sci.methods.join(",");
            push_json_kv(&mut out, "evidence_methods", &methods_joined, true);
            push_json_kv(&mut out, "epistemic_grade", sci.grade, true);
            push_json_kv(&mut out, "domain_applicability", sci.domain, true);
            push_json_kv(&mut out, "operational_support", sci.support, true);
            push_json_kv(&mut out, "evidence_completeness", sci.completeness, true);
            push_json_kv(&mut out, "evidence_integrity", sci.integrity, true);
            push_json_kv(&mut out, "promotion_effect", sci.promotion, true);
        } else {
            out.push_str(",\"claim_adjudication\":null,\"evidence_completeness\":null,\"evidence_integrity\":null,\"promotion_effect\":null");
        }
        if let Some(ctx) = &self.oracle_tcb {
            let oid = redact_str(&ctx.oracle_id, secrets, redact);
            let tcb = redact_str(&ctx.tcb_boundary, secrets, redact);
            let tol = redact_str(&ctx.tolerance_derivation, secrets, redact);
            let rep = redact_str(&ctx.replay_pointer, secrets, redact);
            let diags: Vec<String> = ctx
                .diagnostics
                .iter()
                .take(MAX_PROJECTION_DIAGNOSTICS)
                .map(|d| redact_str(d, secrets, redact))
                .collect();
            push_json_kv(&mut out, "oracle_id", &oid, true);
            push_json_kv(&mut out, "tcb_boundary", &tcb, true);
            push_json_kv(&mut out, "tolerance_derivation", &tol, true);
            push_json_kv(&mut out, "replay_pointer", &rep, true);
            push_json_kv(&mut out, "diagnostics", &diags.join(" | "), true);
        } else {
            out.push_str(",\"oracle_id\":null,\"replay_pointer\":null");
        }
        push_json_kv(
            &mut out,
            "referenced_receipts",
            &self.referenced_receipts.join(","),
            true,
        );
        push_json_kv(&mut out, "skip_ids", &self.skip_ids.join(","), true);
        push_json_kv(
            &mut out,
            "artifact_digests",
            &self.artifact_digests.join(","),
            true,
        );
        push_json_kv(&mut out, "projection_digest", &digest_hex, true);
        out.push('}');
        if out.len() > MAX_PROJECTION_WIRE_BYTES {
            return Err(JourneyError::new(
                "journey-wire-cap",
                format!(
                    "JSONL projection length {} exceeds cap {MAX_PROJECTION_WIRE_BYTES}",
                    out.len()
                ),
            ));
        }
        Ok(out)
    }

    /// Render a bounded, secret-redacted human pretty projection semantically
    /// equivalent to [`Self::render_jsonl`].
    pub fn render_pretty(&self, secrets: &[&str]) -> Result<String, JourneyError> {
        if (self.scope == ReceiptScopeKind::Operation) != self.process_code.is_some() {
            return Err(JourneyError::new(
                "journey-wire-scope-code",
                "process_code is permitted if and only if scope is operation",
            ));
        }
        let digest_hex = self.projection_digest(secrets, true).to_hex();
        let mut lines = Vec::with_capacity(24);
        lines.push(format!("schema={}", self.schema));
        lines.push(format!(
            "projection_rule_version={}",
            self.projection_rule_version
        ));
        lines.push(format!("scope={}", self.scope.as_str()));
        lines.push(format!("receipt_id={}", self.receipt_id));
        lines.push(format!("receipt_digest={}", self.receipt_digest_hex));
        lines.push(format!("journey={}", self.journey_id));
        lines.push(format!(
            "manifest_digest={}",
            self.manifest_digest_hex.as_deref().unwrap_or("none")
        ));
        lines.push(format!("stratum={}", self.stratum.unwrap_or("none")));
        lines.push(format!(
            "profile={}",
            self.profile.as_deref().unwrap_or("none")
        ));
        lines.push(format!("verb={}", self.verb.unwrap_or("none")));
        lines.push(format!("phase={}", self.phase));
        lines.push(format!("execution={}", self.execution));
        lines.push(format!(
            "requested_predicate_outcome={}",
            self.requested_predicate_outcome
        ));
        lines.push(format!(
            "requested_predicate_id={}",
            self.requested_predicate_id.as_deref().unwrap_or("none")
        ));
        lines.push(match self.process_code {
            Some(c) => format!("process_code={c}"),
            None => "process_code=none".to_owned(),
        });
        if let Some(sci) = &self.science {
            lines.push(format!("claim_adjudication={}", sci.adjudication));
            lines.push(format!("evidence_completeness={}", sci.completeness));
            lines.push(format!("evidence_integrity={}", sci.integrity));
            lines.push(format!("promotion_effect={}", sci.promotion));
        } else {
            lines.push("claim_adjudication=none".to_owned());
            lines.push("evidence_completeness=none".to_owned());
            lines.push("evidence_integrity=none".to_owned());
            lines.push("promotion_effect=none".to_owned());
        }
        if let Some(ctx) = &self.oracle_tcb {
            lines.push(format!(
                "oracle_id={}",
                sanitize_pretty_line(&redact_str(&ctx.oracle_id, secrets, true))
            ));
            lines.push(format!(
                "replay_pointer={}",
                sanitize_pretty_line(&redact_str(&ctx.replay_pointer, secrets, true))
            ));
        } else {
            lines.push("oracle_id=none".to_owned());
            lines.push("replay_pointer=none".to_owned());
        }
        lines.push(format!("projection_digest={digest_hex}"));
        let out = lines.join("\n");
        if out.len() > MAX_PROJECTION_WIRE_BYTES {
            return Err(JourneyError::new(
                "journey-wire-cap",
                format!(
                    "pretty projection length {} exceeds cap {MAX_PROJECTION_WIRE_BYTES}",
                    out.len()
                ),
            ));
        }
        Ok(out)
    }
}

/// Strictly parse one bounded `fs-obs` JSONL projection line emitted by
/// [`JourneyProjectionRecord::render_jsonl`].
pub fn parse_jsonl_projection(line: &str) -> Result<ParsedJourneyProjection, JourneyError> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_PROJECTION_WIRE_BYTES {
        return Err(JourneyError::new(
            "journey-wire-cap",
            "JSONL projection line is empty or exceeds wire byte cap",
        ));
    }
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(JourneyError::new(
            "journey-wire-invalid",
            "JSONL projection must be a single JSON object",
        ));
    }
    let map = parse_flat_json_object(trimmed)?;
    build_parsed_projection(&map)
}

/// Strictly parse one bounded human pretty projection emitted by
/// [`JourneyProjectionRecord::render_pretty`].
pub fn parse_pretty_projection(text: &str) -> Result<ParsedJourneyProjection, JourneyError> {
    if text.trim().is_empty() || text.len() > MAX_PROJECTION_WIRE_BYTES {
        return Err(JourneyError::new(
            "journey-wire-cap",
            "pretty projection is empty or exceeds wire byte cap",
        ));
    }
    let mut map: std::collections::BTreeMap<String, Option<String>> =
        std::collections::BTreeMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(JourneyError::new(
                "journey-wire-invalid",
                format!("malformed pretty projection line {line:?}"),
            ));
        };
        let opt_val = if v == "none" {
            None
        } else {
            Some(v.to_owned())
        };
        if map.insert(k.to_owned(), opt_val).is_some() {
            return Err(JourneyError::new(
                "journey-wire-invalid",
                format!("duplicate key {k:?} in pretty projection"),
            ));
        }
    }
    build_parsed_projection(&map)
}

/// Verify machine/human semantic equivalence between a JSONL projection and its
/// pretty projection; refuses on any semantic divergence.
pub fn verify_jsonl_pretty_equivalence(
    jsonl: &str,
    pretty: &str,
) -> Result<ParsedJourneyProjection, JourneyError> {
    let from_jsonl = parse_jsonl_projection(jsonl)?;
    let from_pretty = parse_pretty_projection(pretty)?;
    if from_jsonl != from_pretty {
        return Err(JourneyError::new(
            "journey-projection-divergence",
            "JSONL and pretty projections disagree on semantic fields",
        ));
    }
    Ok(from_jsonl)
}

/// Verify both JSONL/pretty semantic equivalence and exact `projection_digest`
/// integrity against the source [`JourneyProjectionRecord`].
pub fn verify_projection_integrity(
    record: &JourneyProjectionRecord,
    secrets: &[&str],
    jsonl: &str,
    pretty: &str,
) -> Result<ParsedJourneyProjection, JourneyError> {
    let parsed = verify_jsonl_pretty_equivalence(jsonl, pretty)?;
    let expected = record.projection_digest(secrets, true).to_hex();
    if parsed.projection_digest_hex != expected {
        return Err(JourneyError::new(
            "journey-projection-tampered",
            format!(
                "projection digest mismatch: expected {expected}, observed {}",
                parsed.projection_digest_hex
            ),
        ));
    }
    Ok(parsed)
}

fn build_parsed_projection(
    map: &std::collections::BTreeMap<String, Option<String>>,
) -> Result<ParsedJourneyProjection, JourneyError> {
    let req = |key: &str| -> Result<String, JourneyError> {
        map.get(key)
            .and_then(|v| v.clone())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                JourneyError::new(
                    "journey-wire-missing",
                    format!("missing required wire field {key:?}"),
                )
            })
    };
    let opt = |key: &str| -> Option<String> { map.get(key).and_then(|v| v.clone()) };

    let schema = req("schema")?;
    if schema != JOURNEY_PROJECTION_SCHEMA {
        return Err(JourneyError::new(
            "journey-wire-schema",
            format!("unsupported journey projection schema {schema:?}"),
        ));
    }
    let rule_ver_str = req("projection_rule_version")?;
    let projection_rule_version: u32 = rule_ver_str.parse().map_err(|_| {
        JourneyError::new(
            "journey-wire-invalid",
            format!("invalid projection_rule_version {rule_ver_str:?}"),
        )
    })?;
    if projection_rule_version != JOURNEY_PROJECTION_RULE_VERSION {
        return Err(JourneyError::new(
            "journey-wire-schema",
            format!("unsupported projection_rule_version {projection_rule_version}"),
        ));
    }
    let scope = ReceiptScopeKind::parse(&req("scope")?)?;
    let receipt_digest_hex = req("receipt_digest")?;
    validate_hex64("receipt_digest", &receipt_digest_hex)?;
    let projection_digest_hex = req("projection_digest")?;
    validate_hex64("projection_digest", &projection_digest_hex)?;

    let process_code = match opt("process_code") {
        Some(raw) => {
            let parsed: u8 = raw.parse().map_err(|_| {
                JourneyError::new(
                    "journey-wire-invalid",
                    format!("invalid process_code {raw:?}"),
                )
            })?;
            Some(parsed)
        }
        None => None,
    };
    if (scope == ReceiptScopeKind::Operation) != process_code.is_some() {
        return Err(JourneyError::new(
            "journey-wire-scope-code",
            "process_code presence disagrees with receipt scope",
        ));
    }
    let manifest_digest_hex = opt("manifest_digest");
    if let Some(hex) = &manifest_digest_hex {
        validate_hex64("manifest_digest", hex)?;
    }

    Ok(ParsedJourneyProjection {
        schema,
        projection_rule_version,
        scope,
        receipt_id: req("receipt_id")?,
        receipt_digest_hex,
        journey_id: req("journey")?,
        manifest_digest_hex,
        stratum: opt("stratum"),
        profile: opt("profile"),
        verb: opt("verb"),
        phase: req("phase")?,
        execution: req("execution")?,
        requested_predicate_outcome: req("requested_predicate_outcome")?,
        requested_predicate_id: opt("requested_predicate_id"),
        process_code,
        claim_adjudication: opt("claim_adjudication"),
        completeness: opt("evidence_completeness"),
        integrity: opt("evidence_integrity"),
        promotion: opt("promotion_effect"),
        oracle_id: opt("oracle_id"),
        replay_pointer: opt("replay_pointer"),
        projection_digest_hex,
    })
}

fn validate_hex64(field: &str, value: &str) -> Result<(), JourneyError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(JourneyError::new(
            "journey-wire-invalid",
            format!("{field} must be 64 lowercase hex characters"),
        ));
    }
    Ok(())
}

fn parse_flat_json_object(
    src: &str,
) -> Result<std::collections::BTreeMap<String, Option<String>>, JourneyError> {
    let bytes = src.as_bytes();
    let mut i = 1usize; // skip '{'
    let end = bytes.len() - 1; // index of '}'
    let mut map = std::collections::BTreeMap::new();
    while i < end {
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= end {
            break;
        }
        let key = parse_json_str(src, &mut i)?;
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= end || bytes[i] != b':' {
            return Err(JourneyError::new(
                "journey-wire-invalid",
                "expected ':' after JSON object key",
            ));
        }
        i += 1;
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val = if src[i..end].starts_with("null") {
            i += 4;
            None
        } else if i < end && bytes[i] == b'"' {
            Some(parse_json_str(src, &mut i)?)
        } else {
            let start = i;
            while i < end && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == start {
                return Err(JourneyError::new(
                    "journey-wire-invalid",
                    format!("unexpected JSON value token for key {key:?}"),
                ));
            }
            Some(src[start..i].to_owned())
        };
        if map.insert(key.clone(), val).is_some() {
            return Err(JourneyError::new(
                "journey-wire-invalid",
                format!("duplicate JSON key {key:?}"),
            ));
        }
        while i < end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < end {
            if bytes[i] != b',' {
                return Err(JourneyError::new(
                    "journey-wire-invalid",
                    "expected ',' between JSON fields",
                ));
            }
            i += 1;
        }
    }
    Ok(map)
}

fn parse_json_str(src: &str, idx: &mut usize) -> Result<String, JourneyError> {
    let bytes = src.as_bytes();
    if *idx >= bytes.len() || bytes[*idx] != b'"' {
        return Err(JourneyError::new(
            "journey-wire-invalid",
            "expected opening '\"' for JSON string",
        ));
    }
    *idx += 1;
    let mut out = String::new();
    while *idx < bytes.len() {
        let ch = src[*idx..]
            .chars()
            .next()
            .ok_or_else(|| JourneyError::new("journey-wire-invalid", "unterminated JSON string"))?;
        *idx += ch.len_utf8();
        match ch {
            '"' => return Ok(out),
            '\\' => {
                let esc = src[*idx..].chars().next().ok_or_else(|| {
                    JourneyError::new("journey-wire-invalid", "truncated JSON escape")
                })?;
                *idx += esc.len_utf8();
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => {
                        return Err(JourneyError::new(
                            "journey-wire-invalid",
                            format!("unsupported JSON escape \\{other}"),
                        ));
                    }
                }
            }
            c if c.is_control() => {
                return Err(JourneyError::new(
                    "journey-wire-invalid",
                    "unescaped control character in JSON string",
                ));
            }
            c => out.push(c),
        }
    }
    Err(JourneyError::new(
        "journey-wire-invalid",
        "unterminated JSON string",
    ))
}

fn extract_manifest_meta(
    manifest: Option<&JourneyManifest>,
) -> Result<
    (
        Option<String>,
        Option<&'static str>,
        Option<String>,
        Option<FiveExplicitsOwned>,
    ),
    JourneyError,
> {
    if let Some(m) = manifest {
        let digest_hex = m.digest()?.to_hex();
        Ok((
            Some(digest_hex),
            Some(m.stratum.name()),
            Some(m.profile.render()),
            Some(FiveExplicitsOwned::from(m.explicits)),
        ))
    } else {
        Ok((None, None, None, None))
    }
}

fn project_science(
    science: &ScientificAssessment,
) -> Result<ProjectedScienceSummary, JourneyError> {
    science.validate()?;
    Ok(ProjectedScienceSummary {
        claim_subject_hex: science.claim.subject.to_hex(),
        claim_digest_hex: science.claim.digest()?.to_hex(),
        adjudication: adjudication_name(science.adjudication),
        methods: science.methods.iter().map(method_name).collect(),
        grade: grade_name(science.grade),
        domain: domain_name(science.domain),
        support: support_name(science.support),
        completeness: completeness_name(science.completeness),
        integrity: integrity_name(science.integrity),
        promotion: promotion_name(science.promotion),
    })
}

fn push_opt_text(bytes: &mut Vec<u8>, value: Option<&str>) {
    match value {
        Some(v) => {
            bytes.push(1);
            push_text(bytes, v);
        }
        None => bytes.push(0),
    }
}

fn redact_str(input: &str, secrets: &[&str], redact: bool) -> String {
    let mut out = input.to_owned();
    if redact {
        for &sec in secrets {
            if !sec.is_empty() {
                out = out.replace(sec, "[REDACTED]");
            }
        }
    }
    out
}

fn sanitize_pretty_line(input: &str) -> String {
    input.replace(['\n', '\r'], " ")
}

fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn push_json_kv(out: &mut String, key: &str, val: &str, comma: bool) {
    if comma {
        out.push(',');
    }
    out.push('"');
    out.push_str(key);
    out.push_str("\":\"");
    out.push_str(&escape_json(val));
    out.push('"');
}

fn push_json_opt_kv(out: &mut String, key: &str, val: Option<&str>, comma: bool) {
    match val {
        Some(v) => push_json_kv(out, key, v, comma),
        None => {
            if comma {
                out.push(',');
            }
            out.push('"');
            out.push_str(key);
            out.push_str("\":null");
        }
    }
}

fn push_json_num(out: &mut String, key: &str, val: u64, comma: bool) {
    use core::fmt::Write as _;
    if comma {
        out.push(',');
    }
    let _ = write!(out, "\"{key}\":{val}");
}

const fn phase_name(phase: JourneyPhase) -> &'static str {
    match phase {
        JourneyPhase::Discover => "discover",
        JourneyPhase::Preflight => "preflight",
        JourneyPhase::Author => "author",
        JourneyPhase::Import => "import",
        JourneyPhase::Validate => "validate",
        JourneyPhase::Estimate => "estimate",
        JourneyPhase::Plan => "plan",
        JourneyPhase::Submit => "submit",
        JourneyPhase::Admit => "admit",
        JourneyPhase::Queue => "queue",
        JourneyPhase::Execute => "execute",
        JourneyPhase::Observe => "observe",
        JourneyPhase::Checkpoint => "checkpoint",
        JourneyPhase::Pause => "pause",
        JourneyPhase::Migrate => "migrate",
        JourneyPhase::Cancel => "cancel",
        JourneyPhase::Resume => "resume",
        JourneyPhase::Fork => "fork",
        JourneyPhase::Inspect => "inspect",
        JourneyPhase::Verify => "verify",
        JourneyPhase::Report => "report",
        JourneyPhase::Share => "share",
        JourneyPhase::Replay => "replay",
    }
}

const fn verb_name(verb: OperationVerb) -> &'static str {
    match verb {
        OperationVerb::Status => "status",
        OperationVerb::Cancel => "cancel",
        OperationVerb::Prove => "prove",
        OperationVerb::Adjudicate => "adjudicate",
        OperationVerb::Execute => "execute",
        OperationVerb::Verify => "verify",
        OperationVerb::Share => "share",
        OperationVerb::Replay => "replay",
    }
}

const fn execution_name(exec: ExecutionDisposition) -> &'static str {
    match exec {
        ExecutionDisposition::Pending => "pending",
        ExecutionDisposition::Queued => "queued",
        ExecutionDisposition::Running => "running",
        ExecutionDisposition::Paused => "paused",
        ExecutionDisposition::Migrated => "migrated",
        ExecutionDisposition::Completed => "completed",
        ExecutionDisposition::Failed => "failed",
        ExecutionDisposition::CancelledAndDrained => "cancelled-and-drained",
        ExecutionDisposition::TimedOutFinalized => "timed-out-finalized",
        ExecutionDisposition::InfrastructureFailed => "infrastructure-failed",
        ExecutionDisposition::BudgetExhaustedFinalized => "budget-exhausted-finalized",
    }
}

const fn predicate_outcome_name(pred: RequestedPredicateOutcome) -> &'static str {
    match pred {
        RequestedPredicateOutcome::Satisfied => "satisfied",
        RequestedPredicateOutcome::Unsatisfied => "unsatisfied",
        RequestedPredicateOutcome::InvalidSchemaOrAdmission => "invalid-schema-or-admission",
        RequestedPredicateOutcome::IndeterminateOrIncomplete => "indeterminate-or-incomplete",
        RequestedPredicateOutcome::Unsupported => "unsupported",
        RequestedPredicateOutcome::CancelledAndDrained => "cancelled-and-drained",
        RequestedPredicateOutcome::TimeoutFinalized => "timeout-finalized",
        RequestedPredicateOutcome::InfrastructureError => "infrastructure-error",
        RequestedPredicateOutcome::IntegrityOrSecurityFailure => "integrity-or-security-failure",
        RequestedPredicateOutcome::BudgetExhaustedFinalized => "budget-exhausted-finalized",
    }
}

const fn adjudication_name(adj: ClaimAdjudication) -> &'static str {
    match adj {
        ClaimAdjudication::Pending => "pending",
        ClaimAdjudication::Supported => "supported",
        ClaimAdjudication::Failed => "failed",
        ClaimAdjudication::Refuted => "refuted",
        ClaimAdjudication::Unknown => "unknown",
    }
}

const fn method_name(m: EvidenceMethod) -> &'static str {
    match m {
        EvidenceMethod::Unit => "unit",
        EvidenceMethod::Property => "property",
        EvidenceMethod::ManufacturedSolution => "manufactured-solution",
        EvidenceMethod::Benchmark => "benchmark",
        EvidenceMethod::Metamorphic => "metamorphic",
        EvidenceMethod::Chaos => "chaos",
        EvidenceMethod::DeterminismAudit => "determinism-audit",
        EvidenceMethod::IndependentOracle => "independent-oracle",
        EvidenceMethod::FormalProof => "formal-proof",
    }
}

const fn grade_name(g: EpistemicGrade) -> &'static str {
    match g {
        EpistemicGrade::None => "none",
        EpistemicGrade::Exploratory => "exploratory",
        EpistemicGrade::Corroborated => "corroborated",
        EpistemicGrade::Certified => "certified",
    }
}

const fn domain_name(d: DomainApplicability) -> &'static str {
    match d {
        DomainApplicability::Admitted => "admitted",
        DomainApplicability::OutsideDomain => "outside-domain",
        DomainApplicability::Indeterminate => "indeterminate",
    }
}

const fn support_name(s: OperationalSupport) -> &'static str {
    match s {
        OperationalSupport::Supported => "supported",
        OperationalSupport::MissingCapability => "missing-capability",
    }
}

const fn completeness_name(c: EvidenceCompleteness) -> &'static str {
    match c {
        EvidenceCompleteness::Complete => "complete",
        EvidenceCompleteness::Partial => "partial",
        EvidenceCompleteness::None => "none",
    }
}

const fn integrity_name(i: EvidenceIntegrity) -> &'static str {
    match i {
        EvidenceIntegrity::Verified => "verified",
        EvidenceIntegrity::Failed => "failed",
        EvidenceIntegrity::Unknown => "unknown",
    }
}

const fn promotion_name(p: PromotionEffect) -> &'static str {
    match p {
        PromotionEffect::Promote => "promote",
        PromotionEffect::Hold => "hold",
        PromotionEffect::Block => "block",
        PromotionEffect::Revoke => "revoke",
    }
}
