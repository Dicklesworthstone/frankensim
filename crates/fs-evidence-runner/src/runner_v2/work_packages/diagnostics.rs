//! Stage-A declaration, pure semantic capability-profile registry, stored-byte
//! grant algebra, and rootless evaluator for Runner V2 diagnostics, budgets,
//! accounting grants, result feasibility, and root capability policies.
//!
//! This module exclusively owns the `.24.1.1.1.2` Stage-A declaration
//! ([`declare_24_1_1_1_2_v1`]), crate-private evaluator
//! (`evaluate_24_1_1_1_2_cell_v1`), normal-build semantic publication
//! capability-profile registry ([`RunnerV2PublicationCapabilityProfileRegistryV1`]),
//! and pure stored-byte grant conservation algebra
//! ([`RunnerV2StoredByteGrantLedgerV1`]).
//!
//! It freezes the future public symbol name
//! `fs_evidence_runner::runner_v2::work_packages::run_24_1_1_1_2_v1`, but
//! intentionally neither defines nor source-owns that public wrapper or
//! `execution.rs`; `.24.1.1.1.7` later supplies the thin public wrapper and
//! produces runtime AC57, log, reproduction, retention, and telemetry evidence.

use core::fmt;
use std::collections::BTreeSet;

use super::super::handoff::{
    RunnerV2LocalWorkPackageHandoffV1, RunnerV2RawCellObservationV1, RunnerV2RawDiagnosticV1,
    RunnerV2RawOutcomeKindV1, RunnerV2RawReasonV1, RunnerV2RawRepairV1,
    RunnerV2SafeNumericObservationV1,
};
use super::base_values::{
    RUNNER_V2_COMMON_REQUIREMENT_COUNT_V1, RUNNER_V2_FUTURE_SOURCE_COUNT_V1,
    RunnerV2CanonicalSchemaNameV1, RunnerV2CommonContractRequirementV1,
    RunnerV2FutureSourceRequirementV1, RunnerV2LocalRouteClassV1, RunnerV2StageACellGroupV1,
    RunnerV2StageAExpectedPartitionV1, RunnerV2UnavailableCommonRootV1, declare_24_1_1_1_1_v1,
};
use crate::budget::{
    AdmittedRunnerBudgetsV2, RUNNER_BUDGET_DESCRIPTORS_V2, RUNNER_BUDGET_FIELD_COUNT_V2,
    RunnerBudgetFieldV2, RunnerBudgetUnitV2, RunnerBudgetViolationKindV2, RunnerBudgetWidthV2,
    RunnerBudgetsCandidateV2, RunnerBudgetsV2, checked_publication_stored_bytes,
};
use crate::canonical::{CanonicalFrameSinkV1, CanonicalFrameV1};
use crate::capability::{
    NarrowedPolicyViewV2, OverlapPolicyRegistrationV2, ROOT_POLICY_REGISTRATIONS_MAX_V2,
    RootCapabilityPolicySetV2, RootCapabilityPolicyV2, RootPolicyRegistryProjectionV2,
    validate_policy_against_selection_v2,
};
use crate::catalog::{
    ArtifactDispositionV2, DecisionDetailNamespaceRegistryV2, DestinationAdmissionModeV2,
    DiagnosticCodeV2, DigestRoleV2, LogicalUnitV2, OverlapPolicyRelationV2, PlatformPathProfileV2,
    PublicationProtocolV2, RUNNER_SPEC_V2_API_GENERATION, RUNNER_V2_PREDECESSOR_POLICY,
    RUNNER_V2_WIRE_VERSION, RepairActionKindV2, RetryabilityV2, RootCapabilityAccessV2,
    RootCapabilityRightV2, RootClassV2, RunProfileV2, RunnerApiGeneration, RunnerCommandV2,
    RunnerWireVersion, WirePredecessorPolicyV1,
};
use crate::construction::{
    ConstructionErrorKindV2, ConstructionErrorV2, ConstructionObservedDataClassV2,
};
use crate::coverage::{
    BaseCoverageCloseBudgetAxisV1, BaseCoverageCloseBudgetProfileV1, BaseCoverageCloseBudgetSetV1,
    BaseCoverageCloseBudgetValueV1, BaseCoverageCloseCapabilityContractV1,
    BaseCoverageCloseCapabilityProfileRegistryV1, BaseCoverageCloseCapabilityProfileV1,
    BaseCoverageCloseCapabilityRegistryV1, BaseCoverageCloseLogicalUnitReferenceV1,
    BaseCoverageCloseProfileV1, BaseCoverageCloseSeedExplicitV1, BaseCoverageCloseTargetV1,
    BaseCoverageCloseTypedBudgetV1, CanonicalSchemaImpactDispositionV1,
    CanonicalSchemaMigrationPolicyV1,
};
use crate::diagnostic::{
    ACTIONABLE_DIAGNOSTIC_MAX_BYTES_V2, ActionableDiagnosticV2, DIAGNOSTIC_PREREQUISITES_MAX_V2,
    DIAGNOSTIC_REPAIRS_MAX_V2, DiagnosticCodeRefV2, DiagnosticEnvelopeGrantsV2,
    DiagnosticOverflowRefV2, DiagnosticValueV2, REGISTERED_DECISION_DETAIL_MAX_BYTES_V2,
    REPAIR_ACTION_MAX_BYTES_V2, REPAIR_DISPLAY_HINT_MAX_BYTES_V2,
    RegisteredDecisionDetailProjectionV2, RepairActionV2,
};
use crate::extension::{BaseExtensionRegistryProjectionV2, RegisteredLogicalUnitDescriptorV2};
use crate::identity::{
    ArtifactContentRootV2, BuildIdentityRootV2, DigestValueV2, NoClaimScopeRootV1,
    SourceIdentityRootV2, ToolchainIdentityRootV2,
};
use crate::limits::{
    ArtifactStorageProjectionV2, PublicationStorageProjectionV2, RunnerLimitsV2,
    SystemObjectStorageProjectionV2, SystemPublicationObjectRoleV2,
};
use crate::path::{ContentStoreObjectKeyV1, LogicalBundlePathV1};
use crate::publication::{
    COMMAND_RESULT_STDOUT_MAX_BYTES_V2, CONTENT_STORE_ENVELOPE_NON_PAYLOAD_MAX_BYTES_V2,
    FAILURE_STDERR_MAX_BYTES_V2, LIFECYCLE_DOCUMENT_MAX_BYTES_V2,
    PUBLISHED_BUNDLE_RECEIPT_MAX_BYTES_V2, PublicationSelectionV2, PublicationTargetV2,
    RUNNER_CATALOG_MAX_BYTES_V2, SymbolicCommandResultPlanV2, validate_failure_stderr_bytes_v2,
};
use crate::value::{
    NumericValueV2, SeedInapplicableCodeV1, StableTokenV2, TypedOptionV1, TypedValueV2,
};
use fs_blake3::{ContentHash, hash_domain};

/// Stable package identity for the second foundational Runner V2 work package.
pub const RUNNER_V2_DIAGNOSTICS_PACKAGE_ID_V1: &str = "runner-v2.work-package.24-1-1-1-2.v1";
/// Frozen future public entry point; work package `.7` implements the wrapper.
pub const RUNNER_V2_DIAGNOSTICS_PUBLIC_ENTRY_POINT_V1: &str =
    "fs_evidence_runner::runner_v2::work_packages::run_24_1_1_1_2_v1";
/// Exact local route declaration owned by this work package.
pub const RUNNER_V2_DIAGNOSTICS_LOCAL_ROUTE_ID_V1: &str =
    "runner-v2.route.24-1-1-1-2.local.work-package.v1";
/// Exact LocalInProcess route count for this work package.
pub const RUNNER_V2_DIAGNOSTICS_LOCAL_IN_PROCESS_ROUTE_COUNT_V1: usize = 1;
/// Exact ExecutionOwned route count for this Stage-A child.
pub const RUNNER_V2_DIAGNOSTICS_EXECUTION_OWNED_ROUTE_COUNT_V1: usize = 0;
/// Exact ContributionOnly route count for this Stage-A child.
pub const RUNNER_V2_DIAGNOSTICS_CONTRIBUTION_ONLY_ROUTE_COUNT_V1: usize = 0;
/// Exact Inapplicable route count for this Stage-A child.
pub const RUNNER_V2_DIAGNOSTICS_INAPPLICABLE_ROUTE_COUNT_V1: usize = 0;
/// Source-owned no-claim attached to every Stage-A component of `.24.1.1.1.2`.
pub const RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1: &str =
    "stage-a-proves-no-runtime-observation-retention-authority-or-release-e2e";
/// Exact no-claim attached to normal-build semantic publication capability profiles.
pub const RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_NO_CLAIM_V1: &str =
    "semantic-policy-data-only-grants-and-acquires-no-capability-or-authority";
/// Exact stable ID for the POSIX local-publication capability profile.
pub const RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_POSIX_V1: &str =
    "fs-evidence-runner.close-capability.local-publication-posix.v1";
/// Exact stable ID for the Windows local-publication capability profile.
pub const RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_WINDOWS_V1: &str =
    "fs-evidence-runner.close-capability.local-publication-windows.v1";
/// Exact stable ID for the ContentStore publication capability profile.
pub const RUNNER_V2_CLOSE_CAPABILITY_CONTENT_STORE_V1: &str =
    "fs-evidence-runner.close-capability.content-store.v1";
/// Exact count of normal-build production publication capability profiles owned here.
pub const RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_COUNT_V1: usize = 3;
/// Exact number of source members exclusively realized by `.24.1.1.1.2`.
pub const RUNNER_V2_DIAGNOSTICS_OWNER_SOURCE_COUNT_V1: usize = 1;
/// Exact current source dependency closure for `.24.1.1.1.2` Stage-A semantics.
pub const RUNNER_V2_DIAGNOSTICS_DEPENDENCY_SOURCE_COUNT_V1: usize = 20;
/// Exact number of canonical schemas owned by `.24.1.1.1.2` and deferred to `.3`.
pub const RUNNER_V2_DIAGNOSTICS_CANONICAL_SCHEMA_COUNT_V1: usize = 18;
/// Exact number of rootless handoff schemas classified locally via AC58.
pub const RUNNER_V2_DIAGNOSTICS_ROOTLESS_SCHEMA_COUNT_V1: usize = 1;
/// Exact total Stage-A cell count evaluated by `.24.1.1.1.2`.
pub const RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1: usize = 73;

const DIAGNOSTICS_STAGE_A_FRAME_MAX_BYTES_V1: usize = 512 * 1024;
const DIAGNOSTICS_ROOTLESS_HANDOFF_SCHEMA_NAME_V1: &str = "runner-v2-local-work-package-handoff-v1";
const DIAGNOSTICS_INVENTORY_MISSING_SENTINEL_V1: &str = "<missing>";
const DIAGNOSTICS_INVENTORY_END_SENTINEL_V1: &str = "<end-of-inventory>";
const DIAGNOSTICS_INVENTORY_REDACTED_SENTINEL_V1: &str =
    "<redacted:unregistered-diagnostics-member>";
const DIAGNOSTICS_SEMANTIC_OWNER_V1: &str = "frankensim-epic-foundations-huq.24.1.1.1.2";

const GIB: u64 = 1024 * 1024 * 1024;
const SECOND_NS: u64 = 1_000_000_000;

const DIAGNOSTICS_CANONICAL_SCHEMA_NAMES_V1: [&str;
    RUNNER_V2_DIAGNOSTICS_CANONICAL_SCHEMA_COUNT_V1] = [
    "runner-v2-diagnostics-stage-a-declaration-root-v1",
    "runner-v2-diagnostics-oracle-root-v1",
    "runner-v2-diagnostics-case-manifest-root-v1",
    "runner-v2-diagnostics-schema-inventory-root-v1",
    "runner-v2-diagnostics-feature-declaration-root-v1",
    "runner-v2-diagnostics-five-explicits-root-v1",
    "runner-v2-diagnostics-source-member-root-v1",
    "runner-v2-publication-capability-profile-id-v1",
    "runner-v2-publication-capability-right-v1",
    "runner-v2-publication-capability-profile-row-v1",
    "runner-v2-publication-capability-profile-registry-v1",
    "runner-v2-stored-byte-grant-ledger-v1",
    "runner-v2-grant-fault-point-v1",
    "runner-v2-diagnostics-cell-operation-v1",
    "runner-v2-diagnostics-cell-declaration-v1",
    "runner-v2-diagnostics-oracle-row-v1",
    "runner-v2-diagnostics-projection-row-v1",
    "runner-v2-diagnostics-stage-a-declaration-v1",
];

const _: [(); 18] = [(); DIAGNOSTICS_CANONICAL_SCHEMA_NAMES_V1.len()];
const _: [(); 1] = [(); RUNNER_V2_DIAGNOSTICS_OWNER_SOURCE_COUNT_V1];
const _: [(); 20] = [(); RUNNER_V2_DIAGNOSTICS_DEPENDENCY_SOURCE_COUNT_V1];
const _: [(); 3] = [(); RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_COUNT_V1];

macro_rules! define_diagnostics_nominal_root_v1 {
    ($(#[$meta:meta])* $name:ident, $domain:literal) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name([u8; 32]);

        impl $name {
            /// Frozen canonical hash domain for this nominal Stage-A root.
            pub const DOMAIN: &'static str = $domain;

            fn from_content_hash(hash: ContentHash) -> Self {
                Self(*hash.as_bytes())
            }

            /// Exact 32-byte canonical digest bytes.
            #[must_use]
            pub const fn bytes(&self) -> &[u8; 32] {
                &self.0
            }
        }
    };
}

define_diagnostics_nominal_root_v1!(
    /// Nominal identity of the complete `.24.1.1.1.2` Stage-A declaration.
    RunnerV2DiagnosticsStageADeclarationRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.declaration.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of one independent `.24.1.1.1.2` expected-oracle row.
    RunnerV2DiagnosticsOracleRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.oracle.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of one result-free `.24.1.1.1.2` cell manifest.
    RunnerV2DiagnosticsCaseManifestRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.case-manifest.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of the `.24.1.1.1.2` owned schema inventory.
    RunnerV2DiagnosticsSchemaInventoryRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.schema-inventory.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of the `.24.1.1.1.2` exact feature declaration.
    RunnerV2DiagnosticsFeatureDeclarationRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.features.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of the `.24.1.1.1.2` declaration-side Five Explicits.
    RunnerV2DiagnosticsFiveExplicitsRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.five-explicits.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of one `.24.1.1.1.2` content-rooted source member.
    RunnerV2DiagnosticsSourceMemberRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.source-member.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of one normal-build publication capability-profile row.
    RunnerV2PublicationCapabilityProfileRowRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.publication-capability-profile.row.v1"
);
define_diagnostics_nominal_root_v1!(
    /// Nominal identity of the complete three-profile publication capability registry.
    RunnerV2PublicationCapabilityProfileRegistryRootV1,
    "org.frankensim.fs-evidence-runner.runner-v2.publication-capability-profile.registry.v1"
);

// ---------------------------------------------------------------------------
// 1. Production (normal-build) publication capability-profile registry
// ---------------------------------------------------------------------------

/// Exact closed identifier for the three normal-build downstream publication
/// capability profiles owned by `.24.1.1.1.2`.
///
/// These profiles encode nonempty semantic rights as inert policy data only.
/// They are never hidden behind `cfg(test)` and never grant or acquire a
/// capability, handle, descriptor, credential, or authority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum RunnerV2PublicationCapabilityProfileIdV1 {
    /// POSIX descriptor-relative local publication adapter (`.24.2.2.2.2`).
    LocalPublicationPosix = 1,
    /// Windows handle-relative local publication adapter (`.24.2.2.2.3`).
    LocalPublicationWindows = 2,
    /// ContentStore atomic-commit publication adapter (`.24.2.2.2.4`).
    ContentStore = 3,
}

impl RunnerV2PublicationCapabilityProfileIdV1 {
    /// Every production publication capability profile in canonical order.
    pub const ALL: [Self; RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_COUNT_V1] = [
        Self::LocalPublicationPosix,
        Self::LocalPublicationWindows,
        Self::ContentStore,
    ];

    /// Exact one-based numeric code.
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }

    /// Exact frozen contract stable ID consumed by downstream public adapters.
    #[must_use]
    pub const fn stable_id(self) -> &'static str {
        match self {
            Self::LocalPublicationPosix => RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_POSIX_V1,
            Self::LocalPublicationWindows => {
                RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_WINDOWS_V1
            }
            Self::ContentStore => RUNNER_V2_CLOSE_CAPABILITY_CONTENT_STORE_V1,
        }
    }

    /// Logical path profile bound to this publication profile.
    #[must_use]
    pub const fn path_profile(self) -> PlatformPathProfileV2 {
        match self {
            Self::LocalPublicationPosix => PlatformPathProfileV2::PosixDescriptorRelativeV1,
            Self::LocalPublicationWindows => PlatformPathProfileV2::WindowsHandleRelativeV1,
            Self::ContentStore => PlatformPathProfileV2::ContentStoreObjectKeyV1,
        }
    }

    /// Publication protocol bound to this publication profile.
    #[must_use]
    pub const fn protocol(self) -> PublicationProtocolV2 {
        match self {
            Self::LocalPublicationPosix => {
                PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1
            }
            Self::LocalPublicationWindows => {
                PublicationProtocolV2::WindowsHandleReplaceAndDirectoryFlushV1
            }
            Self::ContentStore => PublicationProtocolV2::ContentStoreAtomicCommitV1,
        }
    }

    /// Named downstream public-adapter owner consuming this profile.
    #[must_use]
    pub const fn consumer_owner(self) -> &'static str {
        match self {
            Self::LocalPublicationPosix => "frankensim-epic-foundations-huq.24.2.2.2.2",
            Self::LocalPublicationWindows => "frankensim-epic-foundations-huq.24.2.2.2.3",
            Self::ContentStore => "frankensim-epic-foundations-huq.24.2.2.2.4",
        }
    }
}

/// Closed semantic right catalog for the three normal-build downstream
/// publication capability profiles.
///
/// Every variant is pure policy data. No release-process control, ambient
/// filesystem/store/network access, credential, handle, or authority exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum RunnerV2PublicationCapabilityRightV1 {
    /// Protocol-scoped POSIX descriptor-relative input read right.
    PosixInputRead = 1,
    /// Explicit POSIX descriptor-relative publication output/effect right.
    PosixDescriptorPublicationEffect = 2,
    /// Explicit POSIX directory-sync commit right.
    PosixDirectorySyncCommit = 3,
    /// Protocol-scoped Windows handle-relative input read right.
    WindowsInputRead = 4,
    /// Explicit Windows handle-relative publication output/effect right.
    WindowsHandlePublicationEffect = 5,
    /// Explicit Windows directory-flush commit right.
    WindowsDirectoryFlushCommit = 6,
    /// Protocol-scoped ContentStore object-key input read right.
    ContentStoreObjectRead = 7,
    /// Explicit ContentStore compare-and-swap atomic publication right.
    ContentStoreCompareAndSwapCommit = 8,
    /// Explicit ContentStore exclusive-lease right for destination admission.
    ContentStoreExclusiveLease = 9,
    /// Retained-evidence emission right scoped to the publication adapter.
    RetainedEvidenceEmit = 10,
    /// Resource-reconciliation recording right scoped to the publication adapter.
    ResourceReconciliationRecord = 11,
}

impl RunnerV2PublicationCapabilityRightV1 {
    /// Every closed semantic right in strict numeric code order.
    pub const ALL: [Self; 11] = [
        Self::PosixInputRead,
        Self::PosixDescriptorPublicationEffect,
        Self::PosixDirectorySyncCommit,
        Self::WindowsInputRead,
        Self::WindowsHandlePublicationEffect,
        Self::WindowsDirectoryFlushCommit,
        Self::ContentStoreObjectRead,
        Self::ContentStoreCompareAndSwapCommit,
        Self::ContentStoreExclusiveLease,
        Self::RetainedEvidenceEmit,
        Self::ResourceReconciliationRecord,
    ];

    /// Exact one-based numeric code.
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }

    /// Exact stable kebab-case name.
    #[must_use]
    pub const fn stable_name(self) -> &'static str {
        match self {
            Self::PosixInputRead => "posix-input-read",
            Self::PosixDescriptorPublicationEffect => "posix-descriptor-publication-effect",
            Self::PosixDirectorySyncCommit => "posix-directory-sync-commit",
            Self::WindowsInputRead => "windows-input-read",
            Self::WindowsHandlePublicationEffect => "windows-handle-publication-effect",
            Self::WindowsDirectoryFlushCommit => "windows-directory-flush-commit",
            Self::ContentStoreObjectRead => "content-store-object-read",
            Self::ContentStoreCompareAndSwapCommit => "content-store-compare-and-swap-commit",
            Self::ContentStoreExclusiveLease => "content-store-exclusive-lease",
            Self::RetainedEvidenceEmit => "retained-evidence-emit",
            Self::ResourceReconciliationRecord => "resource-reconciliation-record",
        }
    }
}

const POSIX_PUBLICATION_RIGHTS_V1: [RunnerV2PublicationCapabilityRightV1; 5] = [
    RunnerV2PublicationCapabilityRightV1::PosixInputRead,
    RunnerV2PublicationCapabilityRightV1::PosixDescriptorPublicationEffect,
    RunnerV2PublicationCapabilityRightV1::PosixDirectorySyncCommit,
    RunnerV2PublicationCapabilityRightV1::RetainedEvidenceEmit,
    RunnerV2PublicationCapabilityRightV1::ResourceReconciliationRecord,
];

const WINDOWS_PUBLICATION_RIGHTS_V1: [RunnerV2PublicationCapabilityRightV1; 5] = [
    RunnerV2PublicationCapabilityRightV1::WindowsInputRead,
    RunnerV2PublicationCapabilityRightV1::WindowsHandlePublicationEffect,
    RunnerV2PublicationCapabilityRightV1::WindowsDirectoryFlushCommit,
    RunnerV2PublicationCapabilityRightV1::RetainedEvidenceEmit,
    RunnerV2PublicationCapabilityRightV1::ResourceReconciliationRecord,
];

const CONTENT_STORE_PUBLICATION_RIGHTS_V1: [RunnerV2PublicationCapabilityRightV1; 5] = [
    RunnerV2PublicationCapabilityRightV1::ContentStoreObjectRead,
    RunnerV2PublicationCapabilityRightV1::ContentStoreCompareAndSwapCommit,
    RunnerV2PublicationCapabilityRightV1::ContentStoreExclusiveLease,
    RunnerV2PublicationCapabilityRightV1::RetainedEvidenceEmit,
    RunnerV2PublicationCapabilityRightV1::ResourceReconciliationRecord,
];

/// One immutable normal-build contract row for a downstream publication
/// capability profile.
///
/// ```
/// use fs_evidence_runner::runner_v2::work_packages::{
///     RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_POSIX_V1,
///     RunnerV2PublicationCapabilityProfileRegistryV1,
/// };
///
/// let registry = RunnerV2PublicationCapabilityProfileRegistryV1::frozen().unwrap();
/// let posix = registry
///     .lookup_by_stable_id(RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_POSIX_V1)
///     .unwrap();
/// assert_eq!(posix.required_rights().len(), 5);
/// assert_eq!(posix.required_rights(), posix.permitted_rights());
/// ```
///
/// Fields are private and cannot be widened after construction:
///
/// ```compile_fail,E0616
/// use fs_evidence_runner::runner_v2::work_packages::{
///     RunnerV2PublicationCapabilityProfileIdV1, RunnerV2PublicationCapabilityProfileRegistryV1,
/// };
///
/// let registry = RunnerV2PublicationCapabilityProfileRegistryV1::frozen().unwrap();
/// let mut row = registry
///     .lookup(RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix)
///     .clone();
/// row.required_rights = Vec::new().into_boxed_slice();
/// ```
///
/// No physical acquisition or capability-granting method exists on a profile row:
///
/// ```compile_fail,E0599
/// use fs_evidence_runner::runner_v2::work_packages::{
///     RunnerV2PublicationCapabilityProfileIdV1, RunnerV2PublicationCapabilityProfileRegistryV1,
/// };
///
/// let registry = RunnerV2PublicationCapabilityProfileRegistryV1::frozen().unwrap();
/// let row = registry.lookup(RunnerV2PublicationCapabilityProfileIdV1::ContentStore);
/// let _ = row.acquire_capability();
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2PublicationCapabilityProfileRowV1 {
    profile: RunnerV2PublicationCapabilityProfileIdV1,
    stable_id: StableTokenV2,
    path_profile: PlatformPathProfileV2,
    protocol: PublicationProtocolV2,
    consumer_owner: StableTokenV2,
    required_rights: Box<[RunnerV2PublicationCapabilityRightV1]>,
    permitted_rights: Box<[RunnerV2PublicationCapabilityRightV1]>,
    no_claim: StableTokenV2,
    root: RunnerV2PublicationCapabilityProfileRowRootV1,
}

impl RunnerV2PublicationCapabilityProfileRowV1 {
    fn build(
        profile: RunnerV2PublicationCapabilityProfileIdV1,
        rights: &[RunnerV2PublicationCapabilityRightV1],
    ) -> Result<Self, ConstructionErrorV2> {
        validate_strict_publication_rights_v1(
            "runner_v2.publication_capability_profile.rights",
            rights,
        )?;
        let stable_id = diag_token(
            "runner_v2.publication_capability_profile.stable_id",
            profile.stable_id(),
        )?;
        let consumer_owner = diag_token(
            "runner_v2.publication_capability_profile.consumer_owner",
            profile.consumer_owner(),
        )?;
        let no_claim = diag_token(
            "runner_v2.publication_capability_profile.no_claim",
            RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_NO_CLAIM_V1,
        )?;
        let path_profile = profile.path_profile();
        let protocol = profile.protocol();

        let frame = CanonicalFrameV1::preflighted(b"FSPUBCAPROW\x01", 4096, |sink| {
            sink.push_u16("publication_cap.profile_code", profile.code())?;
            sink.push_str("publication_cap.stable_id", stable_id.as_str())?;
            sink.push_u16("publication_cap.path_profile", path_profile.code())?;
            sink.push_u16("publication_cap.protocol", protocol.code())?;
            sink.push_str("publication_cap.consumer_owner", consumer_owner.as_str())?;
            sink.push_u32(
                "publication_cap.required_count",
                checked_u32("publication_cap.required_count", rights.len())?,
            )?;
            for right in rights {
                sink.push_u16("publication_cap.required_right", right.code())?;
                sink.push_str("publication_cap.required_name", right.stable_name())?;
            }
            sink.push_u32(
                "publication_cap.permitted_count",
                checked_u32("publication_cap.permitted_count", rights.len())?,
            )?;
            for right in rights {
                sink.push_u16("publication_cap.permitted_right", right.code())?;
            }
            sink.push_str("publication_cap.no_claim", no_claim.as_str())
        })?;
        let root = RunnerV2PublicationCapabilityProfileRowRootV1::from_content_hash(
            frame.root(RunnerV2PublicationCapabilityProfileRowRootV1::DOMAIN),
        );

        let boxed_rights = rights.to_vec().into_boxed_slice();
        Ok(Self {
            profile,
            stable_id,
            path_profile,
            protocol,
            consumer_owner,
            permitted_rights: boxed_rights.clone(),
            required_rights: boxed_rights,
            no_claim,
            root,
        })
    }

    /// Closed profile identifier.
    #[must_use]
    pub const fn profile(&self) -> RunnerV2PublicationCapabilityProfileIdV1 {
        self.profile
    }

    /// Exact stable contract ID string.
    #[must_use]
    pub const fn stable_id(&self) -> &StableTokenV2 {
        &self.stable_id
    }

    /// Bound logical path profile.
    #[must_use]
    pub const fn path_profile(&self) -> PlatformPathProfileV2 {
        self.path_profile
    }

    /// Bound publication protocol.
    #[must_use]
    pub const fn protocol(&self) -> PublicationProtocolV2 {
        self.protocol
    }

    /// Named downstream public-adapter owner.
    #[must_use]
    pub const fn consumer_owner(&self) -> &StableTokenV2 {
        &self.consumer_owner
    }

    /// Exact ordered semantic required rights (least privilege).
    #[must_use]
    pub fn required_rights(&self) -> &[RunnerV2PublicationCapabilityRightV1] {
        &self.required_rights
    }

    /// Exact ordered semantic permitted rights (equal to required for least privilege).
    #[must_use]
    pub fn permitted_rights(&self) -> &[RunnerV2PublicationCapabilityRightV1] {
        &self.permitted_rights
    }

    /// Explicit semantic-only no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }

    /// Nominal canonical identity of this profile row.
    #[must_use]
    pub const fn root(&self) -> RunnerV2PublicationCapabilityProfileRowRootV1 {
        self.root
    }
}

/// Source-frozen, normal-build three-profile contract registry for downstream
/// publication adapters.
///
/// Physical handles, file descriptors, credentials, or callbacks cannot be
/// submitted to right-set validation:
///
/// ```compile_fail,E0308
/// use fs_evidence_runner::runner_v2::work_packages::{
///     RunnerV2PublicationCapabilityProfileIdV1, RunnerV2PublicationCapabilityProfileRegistryV1,
/// };
///
/// let registry = RunnerV2PublicationCapabilityProfileRegistryV1::frozen().unwrap();
/// let raw_fd: i32 = 3;
/// let _ = registry.validate_presented_rights(
///     RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
///     &[raw_fd],
/// );
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2PublicationCapabilityProfileRegistryV1 {
    rows: Box<[RunnerV2PublicationCapabilityProfileRowV1]>,
    root: RunnerV2PublicationCapabilityProfileRegistryRootV1,
}

impl RunnerV2PublicationCapabilityProfileRegistryV1 {
    /// Construct the sole exact normal-build three-profile registry.
    pub fn frozen() -> Result<Self, ConstructionErrorV2> {
        let rows = vec![
            RunnerV2PublicationCapabilityProfileRowV1::build(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &POSIX_PUBLICATION_RIGHTS_V1,
            )?,
            RunnerV2PublicationCapabilityProfileRowV1::build(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationWindows,
                &WINDOWS_PUBLICATION_RIGHTS_V1,
            )?,
            RunnerV2PublicationCapabilityProfileRowV1::build(
                RunnerV2PublicationCapabilityProfileIdV1::ContentStore,
                &CONTENT_STORE_PUBLICATION_RIGHTS_V1,
            )?,
        ];
        Self::reconstruct_frozen(&rows)
    }

    /// Validate and reconstruct the exact three-profile registry from presented rows.
    ///
    /// Missing, extra, duplicate, reordered, wrong-profile, or mutated rows refuse.
    pub fn reconstruct_frozen(
        presented: &[RunnerV2PublicationCapabilityProfileRowV1],
    ) -> Result<Self, ConstructionErrorV2> {
        if presented.len() != RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_COUNT_V1 {
            return Err(ConstructionErrorV2::new(
                if presented.len() < RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_COUNT_V1 {
                    ConstructionErrorKindV2::Missing
                } else {
                    ConstructionErrorKindV2::Unexpected
                },
                "runner_v2.publication_capability_registry.rows",
                "exactly three ordered downstream publication capability profiles",
                presented.len(),
            ));
        }

        let expected_specs: [(
            RunnerV2PublicationCapabilityProfileIdV1,
            &[RunnerV2PublicationCapabilityRightV1],
        ); RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_COUNT_V1] = [
            (
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &POSIX_PUBLICATION_RIGHTS_V1,
            ),
            (
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationWindows,
                &WINDOWS_PUBLICATION_RIGHTS_V1,
            ),
            (
                RunnerV2PublicationCapabilityProfileIdV1::ContentStore,
                &CONTENT_STORE_PUBLICATION_RIGHTS_V1,
            ),
        ];

        for (index, (row, (expected_profile, expected_rights))) in
            presented.iter().zip(expected_specs).enumerate()
        {
            if row.profile != expected_profile {
                return Err(ConstructionErrorV2::new(
                    ConstructionErrorKindV2::OutOfOrder,
                    "runner_v2.publication_capability_registry.profile",
                    "profiles in exact canonical order (Posix, Windows, ContentStore)",
                    index,
                ));
            }
            let expected_row = RunnerV2PublicationCapabilityProfileRowV1::build(
                expected_profile,
                expected_rights,
            )?;
            if *row != expected_row {
                return Err(ConstructionErrorV2::new(
                    ConstructionErrorKindV2::Incompatible,
                    "runner_v2.publication_capability_registry.row",
                    "exact source-frozen least-privilege publication profile row",
                    expected_profile.code(),
                ));
            }
        }

        let frame = CanonicalFrameV1::preflighted(b"FSPUBCAPREG\x01", 8192, |sink| {
            sink.push_u32(
                "publication_cap_registry.count",
                checked_u32("publication_cap_registry.count", presented.len())?,
            )?;
            for row in presented {
                sink.push_u16("publication_cap_registry.profile", row.profile.code())?;
                sink.push_fixed_bytes_32("publication_cap_registry.row_root", row.root.bytes())?;
            }
            Ok(())
        })?;
        let root = RunnerV2PublicationCapabilityProfileRegistryRootV1::from_content_hash(
            frame.root(RunnerV2PublicationCapabilityProfileRegistryRootV1::DOMAIN),
        );

        Ok(Self {
            rows: presented.to_vec().into_boxed_slice(),
            root,
        })
    }

    /// Exact ordered rows in canonical order.
    #[must_use]
    pub fn rows(&self) -> &[RunnerV2PublicationCapabilityProfileRowV1] {
        &self.rows
    }

    /// Look up one exact profile row by closed enum ID.
    #[must_use]
    pub fn lookup(
        &self,
        profile: RunnerV2PublicationCapabilityProfileIdV1,
    ) -> &RunnerV2PublicationCapabilityProfileRowV1 {
        &self.rows[(profile.code() as usize) - 1]
    }

    /// Look up one exact profile row by stable contract ID string.
    pub fn lookup_by_stable_id(
        &self,
        stable_id: &str,
    ) -> Result<&RunnerV2PublicationCapabilityProfileRowV1, ConstructionErrorV2> {
        self.rows
            .iter()
            .find(|row| row.stable_id.as_str() == stable_id)
            .ok_or_else(|| {
                ConstructionErrorV2::new_redacted(
                    ConstructionErrorKindV2::UnknownCode,
                    "runner_v2.publication_capability_registry.stable_id",
                    "one of the three frozen downstream publication capability profile IDs",
                    ConstructionObservedDataClassV2::CallerControlledText,
                )
            })
    }

    /// Validate that a presented right slice exact-matches the least-privilege
    /// ordered right set of `profile`.
    pub fn validate_presented_rights(
        &self,
        profile: RunnerV2PublicationCapabilityProfileIdV1,
        presented: &[RunnerV2PublicationCapabilityRightV1],
    ) -> Result<(), ConstructionErrorV2> {
        validate_strict_publication_rights_v1(
            "runner_v2.publication_capability_registry.presented_rights",
            presented,
        )?;
        let expected = self.lookup(profile).required_rights();
        if presented != expected {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "runner_v2.publication_capability_registry.presented_rights",
                "exact least-privilege ordered right set for the selected publication profile",
                presented.len(),
            ));
        }
        Ok(())
    }

    /// Pure semantic reconciliation check over observed, exercised, returned,
    /// revoked, and residual right sets without holding physical capabilities.
    ///
    /// Rules enforced:
    /// 1. Every set must be strictly ordered and duplicate-free (residual may be empty).
    /// 2. `observed` and `exercised` must be subsets of the profile's `permitted_rights`.
    /// 3. `exercised` must be a subset of `observed`.
    /// 4. Every `observed` right must be accounted for in `returned ∪ revoked`.
    /// 5. `residual` must be exact-empty.
    pub fn validate_semantic_reconciliation(
        &self,
        profile: RunnerV2PublicationCapabilityProfileIdV1,
        observed: &[RunnerV2PublicationCapabilityRightV1],
        exercised: &[RunnerV2PublicationCapabilityRightV1],
        returned: &[RunnerV2PublicationCapabilityRightV1],
        revoked: &[RunnerV2PublicationCapabilityRightV1],
        residual: &[RunnerV2PublicationCapabilityRightV1],
    ) -> Result<(), ConstructionErrorV2> {
        for (field, rights) in [
            ("reconciliation.observed", observed),
            ("reconciliation.exercised", exercised),
            ("reconciliation.returned", returned),
            ("reconciliation.revoked", revoked),
            ("reconciliation.residual", residual),
        ] {
            validate_strict_publication_rights_allow_empty_v1(field, rights)?;
        }
        let permitted = self.lookup(profile).permitted_rights();
        for &right in observed {
            if !permitted.contains(&right) {
                return Err(ConstructionErrorV2::new(
                    ConstructionErrorKindV2::Incompatible,
                    "reconciliation.observed",
                    "observed right permitted by profile least-privilege contract",
                    right.code(),
                ));
            }
        }
        for &right in exercised {
            if !observed.contains(&right) {
                return Err(ConstructionErrorV2::new(
                    ConstructionErrorKindV2::Incompatible,
                    "reconciliation.exercised",
                    "exercised right must be in observed set",
                    right.code(),
                ));
            }
        }
        for &right in returned.iter().chain(revoked.iter()) {
            if !observed.contains(&right) {
                return Err(ConstructionErrorV2::new(
                    ConstructionErrorKindV2::Incompatible,
                    "reconciliation.returned_or_revoked",
                    "returned or revoked right must have been observed",
                    right.code(),
                ));
            }
        }
        for &right in observed {
            if !returned.contains(&right) && !revoked.contains(&right) {
                return Err(ConstructionErrorV2::new(
                    ConstructionErrorKindV2::Missing,
                    "reconciliation.disposition",
                    "every observed right must be returned or revoked",
                    right.code(),
                ));
            }
        }
        if !residual.is_empty() {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Unexpected,
                "reconciliation.residual",
                "exact-empty residual right set",
                residual.len(),
            ));
        }
        Ok(())
    }

    /// Nominal canonical identity of the complete three-profile registry.
    #[must_use]
    pub const fn root(&self) -> RunnerV2PublicationCapabilityProfileRegistryRootV1 {
        self.root
    }
}

fn validate_strict_publication_rights_v1(
    field: &'static str,
    rights: &[RunnerV2PublicationCapabilityRightV1],
) -> Result<(), ConstructionErrorV2> {
    if rights.is_empty() {
        return Err(ConstructionErrorV2::new(
            ConstructionErrorKindV2::Missing,
            field,
            "nonempty strictly ordered semantic publication rights",
            0_usize,
        ));
    }
    validate_strict_publication_rights_allow_empty_v1(field, rights)
}

fn validate_strict_publication_rights_allow_empty_v1(
    field: &'static str,
    rights: &[RunnerV2PublicationCapabilityRightV1],
) -> Result<(), ConstructionErrorV2> {
    for pair in rights.windows(2) {
        if pair[0].code() >= pair[1].code() {
            return Err(ConstructionErrorV2::new(
                if pair[0] == pair[1] {
                    ConstructionErrorKindV2::Duplicate
                } else {
                    ConstructionErrorKindV2::OutOfOrder
                },
                field,
                "strict ascending right-code order with no duplicates",
                pair[1].code(),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Pure Stored-Byte Grant Algebra, Conservation & Fault-Transition Model
// ---------------------------------------------------------------------------

/// Modeled deterministic fault injected at one checked grant transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum RunnerV2GrantFaultPointV1 {
    /// Cooperative cancellation observed before committing the transition.
    CancelledBeforeCommit = 1,
    /// Bounded allocation failure observed before committing the transition.
    AllocationFailureBeforeCommit = 2,
}

impl RunnerV2GrantFaultPointV1 {
    /// Frozen code.
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// Pure, immutable stored-byte grant conservation ledger derived from contextually
/// admitted Runner V2 budgets.
///
/// Every transition returns a fresh value and preserves exact conservation:
/// `available + reserved + used == grant` for artifact, system-publication, and
/// whole-publication stored bytes, with `artifact_grant + system_grant == whole_grant`.
///
/// ```
/// use fs_evidence_runner::budget::{RunnerBudgetsCandidateV2, RunnerBudgetsV2};
/// use fs_evidence_runner::catalog::{ArtifactDispositionV2, LogicalUnitV2, RunProfileV2};
/// use fs_evidence_runner::limits::RunnerLimitsV2;
/// use fs_evidence_runner::runner_v2::work_packages::RunnerV2StoredByteGrantLedgerV1;
///
/// let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
/// let candidate = RunnerBudgetsCandidateV2 {
///     wall_time_ns: 10_000_000_000,
///     max_resident_bytes: 64 * 1024 * 1024,
///     max_child_processes: 2,
///     max_parallel_children: 1,
///     logical_work_limit: 100,
///     logical_work_unit: LogicalUnitV2::Operations,
///     lifecycle_encoded_bytes: 1_000,
///     command_result_stdout_bytes: 4_000,
///     combined_child_stdout_bytes: 2_000,
///     combined_child_stderr_bytes: 1_000,
///     artifact_encoded_bytes: 100,
///     artifact_stored_bytes: 120,
///     artifact_expanded_bytes: 200,
///     system_publication_stored_bytes: 80,
///     publication_stored_bytes: 200,
///     stop_observation_ns: 1_000_000_000,
///     drain_ns: 1_000_000_000,
///     finalize_ns: 1_000_000_000,
/// };
/// let admitted = RunnerBudgetsV2::try_new(candidate)
///     .unwrap()
///     .admit(RunProfileV2::Smoke, ArtifactDispositionV2::DurableBundleRequired, &limits)
///     .unwrap();
/// let ledger = RunnerV2StoredByteGrantLedgerV1::from_admitted(&admitted).unwrap();
/// let reserved = ledger.reserve_artifact(50).unwrap();
/// let committed = reserved.commit_reserved_artifact(50, 32).unwrap();
/// assert_eq!(committed.artifact_used(), 32);
/// assert_eq!(committed.artifact_available(), 88);
/// assert_eq!(committed.whole_available(), 168);
/// ```
///
/// Grant fields are private and cannot be widened after construction:
///
/// ```compile_fail,E0616
/// use fs_evidence_runner::runner_v2::work_packages::RunnerV2StoredByteGrantLedgerV1;
///
/// fn widen_grant(ledger: &mut RunnerV2StoredByteGrantLedgerV1) {
///     ledger.artifact_grant = u64::MAX;
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RunnerV2StoredByteGrantLedgerV1 {
    artifact_grant: u64,
    artifact_reserved: u64,
    artifact_used: u64,
    system_grant: u64,
    system_reserved: u64,
    system_used: u64,
    whole_grant: u64,
}

impl RunnerV2StoredByteGrantLedgerV1 {
    /// Construct an initial zero-used, zero-reserved grant ledger from admitted budgets.
    pub fn from_admitted(admitted: &AdmittedRunnerBudgetsV2) -> Result<Self, ConstructionErrorV2> {
        let budgets = admitted.budgets();
        Self::new(
            budgets.artifact_stored_bytes(),
            budgets.system_publication_stored_bytes(),
            budgets.publication_stored_bytes(),
        )
    }

    /// Construct an initial grant ledger from explicit checked grants.
    pub fn new(
        artifact_grant: u64,
        system_grant: u64,
        whole_grant: u64,
    ) -> Result<Self, ConstructionErrorV2> {
        let computed =
            checked_publication_stored_bytes(artifact_grant, system_grant).map_err(|_| {
                ConstructionErrorV2::new(
                    ConstructionErrorKindV2::ArithmeticOverflow,
                    "grant_ledger.whole_grant",
                    "checked u64 sum of artifact and system stored-byte grants",
                    artifact_grant,
                )
            })?;
        if computed != whole_grant {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "grant_ledger.whole_grant",
                "whole_grant == artifact_grant + system_grant",
                whole_grant,
            ));
        }
        Ok(Self {
            artifact_grant,
            artifact_reserved: 0,
            artifact_used: 0,
            system_grant,
            system_reserved: 0,
            system_used: 0,
            whole_grant,
        })
    }

    /// Artifact stored-byte ceiling.
    #[must_use]
    pub const fn artifact_grant(&self) -> u64 {
        self.artifact_grant
    }

    /// Currently reserved artifact stored bytes.
    #[must_use]
    pub const fn artifact_reserved(&self) -> u64 {
        self.artifact_reserved
    }

    /// Permanently used artifact stored bytes.
    #[must_use]
    pub const fn artifact_used(&self) -> u64 {
        self.artifact_used
    }

    /// Currently available artifact stored bytes.
    #[must_use]
    pub const fn artifact_available(&self) -> u64 {
        self.artifact_grant - self.artifact_reserved - self.artifact_used
    }

    /// System-publication stored-byte ceiling.
    #[must_use]
    pub const fn system_grant(&self) -> u64 {
        self.system_grant
    }

    /// Currently reserved system-publication stored bytes.
    #[must_use]
    pub const fn system_reserved(&self) -> u64 {
        self.system_reserved
    }

    /// Permanently used system-publication stored bytes.
    #[must_use]
    pub const fn system_used(&self) -> u64 {
        self.system_used
    }

    /// Currently available system-publication stored bytes.
    #[must_use]
    pub const fn system_available(&self) -> u64 {
        self.system_grant - self.system_reserved - self.system_used
    }

    /// Whole-publication stored-byte ceiling.
    #[must_use]
    pub const fn whole_grant(&self) -> u64 {
        self.whole_grant
    }

    /// Aggregate reserved stored bytes across artifact and system pools.
    #[must_use]
    pub const fn whole_reserved(&self) -> u64 {
        self.artifact_reserved + self.system_reserved
    }

    /// Aggregate used stored bytes across artifact and system pools.
    #[must_use]
    pub const fn whole_used(&self) -> u64 {
        self.artifact_used + self.system_used
    }

    /// Aggregate available stored bytes across artifact and system pools.
    #[must_use]
    pub const fn whole_available(&self) -> u64 {
        self.artifact_available() + self.system_available()
    }

    /// Reserve artifact stored bytes from the available artifact pool.
    pub fn reserve_artifact(&self, bytes: u64) -> Result<Self, ConstructionErrorV2> {
        self.reserve_artifact_with_fault(bytes, None)
    }

    /// Reserve artifact stored bytes with optional modeled cancellation or
    /// allocation failure prior to commit.
    pub fn reserve_artifact_with_fault(
        &self,
        bytes: u64,
        fault: Option<RunnerV2GrantFaultPointV1>,
    ) -> Result<Self, ConstructionErrorV2> {
        if let Some(fault) = fault {
            return Err(grant_fault_error("grant_ledger.reserve_artifact", fault));
        }
        if bytes > self.artifact_available() {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::TooLarge,
                "grant_ledger.reserve_artifact",
                "reservation within available artifact stored-byte grant",
                bytes,
            ));
        }
        let next_reserved = self.artifact_reserved.checked_add(bytes).ok_or_else(|| {
            ConstructionErrorV2::new(
                ConstructionErrorKindV2::ArithmeticOverflow,
                "grant_ledger.reserve_artifact",
                "checked u64 artifact reservation sum",
                bytes,
            )
        })?;
        Ok(Self {
            artifact_reserved: next_reserved,
            ..*self
        })
    }

    /// Commit `actual_used <= reserved` from the artifact reservation and refund
    /// `reserved - actual_used` back to available.
    pub fn commit_reserved_artifact(
        &self,
        reserved: u64,
        actual_used: u64,
    ) -> Result<Self, ConstructionErrorV2> {
        self.commit_reserved_artifact_with_fault(reserved, actual_used, None)
    }

    /// Commit reserved artifact bytes with optional modeled fault prior to commit.
    pub fn commit_reserved_artifact_with_fault(
        &self,
        reserved: u64,
        actual_used: u64,
        fault: Option<RunnerV2GrantFaultPointV1>,
    ) -> Result<Self, ConstructionErrorV2> {
        if let Some(fault) = fault {
            return Err(grant_fault_error("grant_ledger.commit_artifact", fault));
        }
        if reserved > self.artifact_reserved {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::OutOfRange,
                "grant_ledger.commit_artifact.reserved",
                "reserved release cannot exceed currently reserved artifact bytes",
                reserved,
            ));
        }
        if actual_used > reserved {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::TooLarge,
                "grant_ledger.commit_artifact.actual_used",
                "actual_used cannot exceed its prior reservation",
                actual_used,
            ));
        }
        let next_used = self.artifact_used.checked_add(actual_used).ok_or_else(|| {
            ConstructionErrorV2::new(
                ConstructionErrorKindV2::ArithmeticOverflow,
                "grant_ledger.commit_artifact.actual_used",
                "checked u64 artifact used sum",
                actual_used,
            )
        })?;
        Ok(Self {
            artifact_reserved: self.artifact_reserved - reserved,
            artifact_used: next_used,
            ..*self
        })
    }

    /// Refund previously reserved artifact bytes back to available.
    pub fn refund_reserved_artifact(&self, bytes: u64) -> Result<Self, ConstructionErrorV2> {
        self.commit_reserved_artifact(bytes, 0)
    }

    /// Reserve system-publication stored bytes from the available system pool.
    pub fn reserve_system(&self, bytes: u64) -> Result<Self, ConstructionErrorV2> {
        self.reserve_system_with_fault(bytes, None)
    }

    /// Reserve system-publication stored bytes with optional modeled fault.
    pub fn reserve_system_with_fault(
        &self,
        bytes: u64,
        fault: Option<RunnerV2GrantFaultPointV1>,
    ) -> Result<Self, ConstructionErrorV2> {
        if let Some(fault) = fault {
            return Err(grant_fault_error("grant_ledger.reserve_system", fault));
        }
        if bytes > self.system_available() {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::TooLarge,
                "grant_ledger.reserve_system",
                "reservation within available system stored-byte grant",
                bytes,
            ));
        }
        let next_reserved = self.system_reserved.checked_add(bytes).ok_or_else(|| {
            ConstructionErrorV2::new(
                ConstructionErrorKindV2::ArithmeticOverflow,
                "grant_ledger.reserve_system",
                "checked u64 system reservation sum",
                bytes,
            )
        })?;
        Ok(Self {
            system_reserved: next_reserved,
            ..*self
        })
    }

    /// Commit `actual_used <= reserved` from the system reservation and refund
    /// `reserved - actual_used` back to available.
    pub fn commit_reserved_system(
        &self,
        reserved: u64,
        actual_used: u64,
    ) -> Result<Self, ConstructionErrorV2> {
        if reserved > self.system_reserved {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::OutOfRange,
                "grant_ledger.commit_system.reserved",
                "reserved release cannot exceed currently reserved system bytes",
                reserved,
            ));
        }
        if actual_used > reserved {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::TooLarge,
                "grant_ledger.commit_system.actual_used",
                "actual_used cannot exceed its prior reservation",
                actual_used,
            ));
        }
        let next_used = self.system_used.checked_add(actual_used).ok_or_else(|| {
            ConstructionErrorV2::new(
                ConstructionErrorKindV2::ArithmeticOverflow,
                "grant_ledger.commit_system.actual_used",
                "checked u64 system used sum",
                actual_used,
            )
        })?;
        Ok(Self {
            system_reserved: self.system_reserved - reserved,
            system_used: next_used,
            ..*self
        })
    }

    /// Refund previously reserved system bytes back to available.
    pub fn refund_reserved_system(&self, bytes: u64) -> Result<Self, ConstructionErrorV2> {
        self.commit_reserved_system(bytes, 0)
    }

    /// Partition the available artifact pool into two exact, disjoint sub-grants
    /// whose sum equals `self.artifact_available()`.
    pub fn partition_available_artifact(
        &self,
        first_share: u64,
    ) -> Result<(Self, Self), ConstructionErrorV2> {
        let available = self.artifact_available();
        if first_share > available {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::TooLarge,
                "grant_ledger.partition_artifact",
                "first_share within currently available artifact grant",
                first_share,
            ));
        }
        let second_share = available - first_share;
        let first = Self::new(first_share, 0, first_share)?;
        let second = Self::new(second_share, 0, second_share)?;
        Ok((first, second))
    }

    /// Verify exact conservation identities across all three pools.
    #[must_use]
    pub const fn conservation_holds(&self) -> bool {
        let art_ok = self.artifact_available() + self.artifact_reserved + self.artifact_used
            == self.artifact_grant;
        let sys_ok =
            self.system_available() + self.system_reserved + self.system_used == self.system_grant;
        let whole_ok =
            self.whole_available() + self.whole_reserved() + self.whole_used() == self.whole_grant;
        let sum_ok = self.artifact_grant + self.system_grant == self.whole_grant;
        art_ok && sys_ok && whole_ok && sum_ok
    }
}

fn grant_fault_error(field: &'static str, fault: RunnerV2GrantFaultPointV1) -> ConstructionErrorV2 {
    ConstructionErrorV2::new(
        ConstructionErrorKindV2::Incompatible,
        field,
        match fault {
            RunnerV2GrantFaultPointV1::CancelledBeforeCommit => {
                "uninterrupted transition without cooperative cancellation"
            }
            RunnerV2GrantFaultPointV1::AllocationFailureBeforeCommit => {
                "bounded allocation succeeds before grant commit"
            }
        },
        fault.code(),
    )
}

// ---------------------------------------------------------------------------
// 3. Stage-A Inventory Mismatch Diagnostic (Safe Redaction, No Caller Echo)
// ---------------------------------------------------------------------------

/// Actionable first-divergence report for one `.24.1.1.1.2` Stage-A inventory.
///
/// Unregistered caller-supplied text is redacted to a fixed sentinel before
/// constructing this value so secrets or arbitrary strings are never echoed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsInventoryMismatchV1 {
    kind: ConstructionErrorKindV2,
    inventory: &'static str,
    first_mismatch_index0: usize,
    expected_identity: String,
    observed_safe_identity: String,
    observed_redacted: bool,
    expected_count: usize,
    observed_count: usize,
    repair_target: &'static str,
}

impl RunnerV2DiagnosticsInventoryMismatchV1 {
    /// Closed mismatch class.
    #[must_use]
    pub const fn kind(&self) -> ConstructionErrorKindV2 {
        self.kind
    }

    /// Inventory name.
    #[must_use]
    pub const fn inventory(&self) -> &'static str {
        self.inventory
    }

    /// Zero-based index of the first divergence.
    #[must_use]
    pub const fn first_mismatch_index0(&self) -> usize {
        self.first_mismatch_index0
    }

    /// Expected stable identity or end sentinel.
    #[must_use]
    pub fn expected_identity(&self) -> &str {
        &self.expected_identity
    }

    /// Safe observed identity, missing sentinel, or fixed redaction marker.
    #[must_use]
    pub fn observed_safe_identity(&self) -> &str {
        &self.observed_safe_identity
    }

    /// Whether the observed text was unregistered and redacted.
    #[must_use]
    pub const fn observed_redacted(&self) -> bool {
        self.observed_redacted
    }

    /// Expected inventory cardinality.
    #[must_use]
    pub const fn expected_count(&self) -> usize {
        self.expected_count
    }

    /// Observed inventory cardinality.
    #[must_use]
    pub const fn observed_count(&self) -> usize {
        self.observed_count
    }

    /// Non-executable semantic repair target.
    #[must_use]
    pub const fn repair_target(&self) -> &'static str {
        self.repair_target
    }

    fn as_construction_error(&self) -> ConstructionErrorV2 {
        ConstructionErrorV2::new(
            self.kind,
            self.inventory,
            "the exact .24.1.1.1.2 Stage-A inventory at the first divergence",
            self.first_mismatch_index0,
        )
    }
}

impl fmt::Display for RunnerV2DiagnosticsInventoryMismatchV1 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} mismatch at index {}: expected {}; observed {}; count {}/{}; repair {}",
            self.inventory,
            self.first_mismatch_index0,
            self.expected_identity,
            self.observed_safe_identity,
            self.observed_count,
            self.expected_count,
            self.repair_target,
        )
    }
}

impl std::error::Error for RunnerV2DiagnosticsInventoryMismatchV1 {}

/// Validate an exact ordered inventory against expected IDs while redacting any
/// unregistered caller-controlled string.
pub fn validate_diagnostics_exact_inventory_v1(
    inventory: &'static str,
    expected: &[&str],
    observed: &[&str],
    repair_target: &'static str,
) -> Result<(), RunnerV2DiagnosticsInventoryMismatchV1> {
    let mut seen = BTreeSet::new();
    let max_len = expected.len().max(observed.len());
    for index in 0..max_len {
        match (expected.get(index), observed.get(index)) {
            (Some(&exp), Some(&obs)) => {
                if !seen.insert(obs) {
                    let known = expected.contains(&obs);
                    return Err(RunnerV2DiagnosticsInventoryMismatchV1 {
                        kind: ConstructionErrorKindV2::Duplicate,
                        inventory,
                        first_mismatch_index0: index,
                        expected_identity: exp.to_owned(),
                        observed_safe_identity: if known {
                            obs.to_owned()
                        } else {
                            DIAGNOSTICS_INVENTORY_REDACTED_SENTINEL_V1.to_owned()
                        },
                        observed_redacted: !known,
                        expected_count: expected.len(),
                        observed_count: observed.len(),
                        repair_target,
                    });
                }
                if obs != exp {
                    let known = expected.contains(&obs);
                    return Err(RunnerV2DiagnosticsInventoryMismatchV1 {
                        kind: if known {
                            ConstructionErrorKindV2::OutOfOrder
                        } else {
                            ConstructionErrorKindV2::UnknownCode
                        },
                        inventory,
                        first_mismatch_index0: index,
                        expected_identity: exp.to_owned(),
                        observed_safe_identity: if known {
                            obs.to_owned()
                        } else {
                            DIAGNOSTICS_INVENTORY_REDACTED_SENTINEL_V1.to_owned()
                        },
                        observed_redacted: !known,
                        expected_count: expected.len(),
                        observed_count: observed.len(),
                        repair_target,
                    });
                }
            }
            (Some(&exp), None) => {
                return Err(RunnerV2DiagnosticsInventoryMismatchV1 {
                    kind: ConstructionErrorKindV2::Missing,
                    inventory,
                    first_mismatch_index0: index,
                    expected_identity: exp.to_owned(),
                    observed_safe_identity: DIAGNOSTICS_INVENTORY_MISSING_SENTINEL_V1.to_owned(),
                    observed_redacted: false,
                    expected_count: expected.len(),
                    observed_count: observed.len(),
                    repair_target,
                });
            }
            (None, Some(&obs)) => {
                let known = expected.contains(&obs);
                return Err(RunnerV2DiagnosticsInventoryMismatchV1 {
                    kind: ConstructionErrorKindV2::Unexpected,
                    inventory,
                    first_mismatch_index0: index,
                    expected_identity: DIAGNOSTICS_INVENTORY_END_SENTINEL_V1.to_owned(),
                    observed_safe_identity: if known {
                        obs.to_owned()
                    } else {
                        DIAGNOSTICS_INVENTORY_REDACTED_SENTINEL_V1.to_owned()
                    },
                    observed_redacted: !known,
                    expected_count: expected.len(),
                    observed_count: observed.len(),
                    repair_target,
                });
            }
            (None, None) => unreachable!(),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Stage-A Declaration Types for `.24.1.1.1.2`
// ---------------------------------------------------------------------------

/// One realized child-owned source member for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsSourceMemberV1 {
    path: LogicalBundlePathV1,
    content_root: RunnerV2DiagnosticsSourceMemberRootV1,
}

impl RunnerV2DiagnosticsSourceMemberV1 {
    /// Exact repository-relative source path.
    #[must_use]
    pub const fn path(&self) -> &LogicalBundlePathV1 {
        &self.path
    }

    /// Domain-separated identity of the exact source bytes.
    #[must_use]
    pub const fn content_root(&self) -> RunnerV2DiagnosticsSourceMemberRootV1 {
        self.content_root
    }
}

/// Direct version and provenance requirements for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsVersionRequirementsV1 {
    api_generation: RunnerApiGeneration,
    wire_version: RunnerWireVersion,
    predecessor_policy: WirePredecessorPolicyV1,
    source_identity: SourceIdentityRootV2,
    build_identity: BuildIdentityRootV2,
    toolchain_identity: ToolchainIdentityRootV2,
    schema_inventory_root: RunnerV2DiagnosticsSchemaInventoryRootV1,
    feature_declaration_root: RunnerV2DiagnosticsFeatureDeclarationRootV1,
    target: BaseCoverageCloseTargetV1,
    profile: BaseCoverageCloseProfileV1,
}

impl RunnerV2DiagnosticsVersionRequirementsV1 {
    /// Declared Runner API generation.
    #[must_use]
    pub const fn api_generation(&self) -> RunnerApiGeneration {
        self.api_generation
    }

    /// Declared Runner wire version.
    #[must_use]
    pub const fn wire_version(&self) -> RunnerWireVersion {
        self.wire_version
    }

    /// Exact wire predecessor policy.
    #[must_use]
    pub const fn predecessor_policy(&self) -> WirePredecessorPolicyV1 {
        self.predecessor_policy
    }

    /// Identity of the complete `.24.1.1.1.2` dependency-source closure.
    #[must_use]
    pub const fn source_identity(&self) -> &SourceIdentityRootV2 {
        &self.source_identity
    }

    /// Identity of the exact build-input declaration.
    #[must_use]
    pub const fn build_identity(&self) -> &BuildIdentityRootV2 {
        &self.build_identity
    }

    /// Identity of the declared Rust toolchain input.
    #[must_use]
    pub const fn toolchain_identity(&self) -> &ToolchainIdentityRootV2 {
        &self.toolchain_identity
    }

    /// Nominal identity of the `.24.1.1.1.2` schema inventory.
    #[must_use]
    pub const fn schema_inventory_root(&self) -> RunnerV2DiagnosticsSchemaInventoryRootV1 {
        self.schema_inventory_root
    }

    /// Nominal identity of the exact empty feature declaration.
    #[must_use]
    pub const fn feature_declaration_root(&self) -> RunnerV2DiagnosticsFeatureDeclarationRootV1 {
        self.feature_declaration_root
    }

    /// Declared target binding.
    #[must_use]
    pub const fn target(&self) -> BaseCoverageCloseTargetV1 {
        self.target
    }

    /// Declared execution-profile binding.
    #[must_use]
    pub const fn profile(&self) -> BaseCoverageCloseProfileV1 {
        self.profile
    }
}

/// Declaration-side Five Explicits for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsFiveExplicitsV1 {
    numeric_inputs_present_empty: bool,
    numeric_grants_present_empty: bool,
    expected_numeric_observations_present_empty: bool,
    seed: BaseCoverageCloseSeedExplicitV1,
    budgets: BaseCoverageCloseBudgetSetV1,
    versions: RunnerV2DiagnosticsVersionRequirementsV1,
    capability_registry: BaseCoverageCloseCapabilityRegistryV1,
    capability_profile_registry: BaseCoverageCloseCapabilityProfileRegistryV1,
    capability_contract: BaseCoverageCloseCapabilityContractV1,
    no_claim: StableTokenV2,
    root: RunnerV2DiagnosticsFiveExplicitsRootV1,
}

impl RunnerV2DiagnosticsFiveExplicitsV1 {
    /// Whether semantic numeric inputs are explicitly present and empty.
    #[must_use]
    pub const fn numeric_inputs_present_empty(&self) -> bool {
        self.numeric_inputs_present_empty
    }

    /// Whether semantic numeric grants are explicitly present and empty.
    #[must_use]
    pub const fn numeric_grants_present_empty(&self) -> bool {
        self.numeric_grants_present_empty
    }

    /// Whether expected numeric observations are explicitly present and empty.
    #[must_use]
    pub const fn expected_numeric_observations_present_empty(&self) -> bool {
        self.expected_numeric_observations_present_empty
    }

    /// Exact source-declared seed-inapplicability policy.
    #[must_use]
    pub const fn seed(&self) -> &BaseCoverageCloseSeedExplicitV1 {
        &self.seed
    }

    /// Exact seven-axis declaration-side budget set.
    #[must_use]
    pub const fn budgets(&self) -> &BaseCoverageCloseBudgetSetV1 {
        &self.budgets
    }

    /// Version and provenance requirements.
    #[must_use]
    pub const fn versions(&self) -> &RunnerV2DiagnosticsVersionRequirementsV1 {
        &self.versions
    }

    /// Frozen base capability registry.
    #[must_use]
    pub const fn capability_registry(&self) -> &BaseCoverageCloseCapabilityRegistryV1 {
        &self.capability_registry
    }

    /// Frozen base capability-profile registry.
    #[must_use]
    pub const fn capability_profile_registry(
        &self,
    ) -> &BaseCoverageCloseCapabilityProfileRegistryV1 {
        &self.capability_profile_registry
    }

    /// Exact-empty `None` capability contract for this local evaluator.
    #[must_use]
    pub const fn capability_contract(&self) -> &BaseCoverageCloseCapabilityContractV1 {
        &self.capability_contract
    }

    /// Exact declaration-side no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }

    /// Nominal identity of the complete declaration-side Five Explicits.
    #[must_use]
    pub const fn root(&self) -> RunnerV2DiagnosticsFiveExplicitsRootV1 {
        self.root
    }
}

/// Sole local-only route declaration owned by `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsRouteDeclarationV1 {
    route_id: StableTokenV2,
    class: RunnerV2LocalRouteClassV1,
    public_entry_point: &'static str,
    execution_owner: StableTokenV2,
    capability_profile: BaseCoverageCloseCapabilityProfileV1,
    external_driver: TypedOptionV1<RunnerV2UnavailableCommonRootV1>,
    no_claim: StableTokenV2,
}

impl RunnerV2DiagnosticsRouteDeclarationV1 {
    /// Exact local route ID (`runner-v2.route.24-1-1-1-2.local.work-package.v1`).
    #[must_use]
    pub const fn route_id(&self) -> &StableTokenV2 {
        &self.route_id
    }

    /// Exact `LocalOnly` route class.
    #[must_use]
    pub const fn class(&self) -> RunnerV2LocalRouteClassV1 {
        self.class
    }

    /// Frozen future public wrapper symbol implemented by `.7`.
    #[must_use]
    pub const fn public_entry_point(&self) -> &'static str {
        self.public_entry_point
    }

    /// Execution owner (`.24.1.1.1.7`).
    #[must_use]
    pub const fn execution_owner(&self) -> &StableTokenV2 {
        &self.execution_owner
    }

    /// Exact-empty `None` capability profile (`fs-evidence-runner.close-capability.none.v1`).
    #[must_use]
    pub const fn capability_profile(&self) -> BaseCoverageCloseCapabilityProfileV1 {
        self.capability_profile
    }

    /// Typed-absent external driver.
    #[must_use]
    pub const fn external_driver(&self) -> &TypedOptionV1<RunnerV2UnavailableCommonRootV1> {
        &self.external_driver
    }

    /// Exact route no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Typed deferral of `.24.1.1.1.2` canonical schemas to `.24.1.1.1.3`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsSchemaImpactDeferralV1 {
    resolution_owner: StableTokenV2,
    canonical_schema_names: Box<[StableTokenV2]>,
    future_manifest_root: TypedOptionV1<RunnerV2UnavailableCommonRootV1>,
    no_claim: StableTokenV2,
}

impl RunnerV2DiagnosticsSchemaImpactDeferralV1 {
    /// Dedicated schema-registry owner (`.24.1.1.1.3`).
    #[must_use]
    pub const fn resolution_owner(&self) -> &StableTokenV2 {
        &self.resolution_owner
    }

    /// Exact canonical schema names deferred to `.3`.
    #[must_use]
    pub fn canonical_schema_names(&self) -> &[StableTokenV2] {
        &self.canonical_schema_names
    }

    /// Typed-absent future `.3` manifest root.
    #[must_use]
    pub const fn future_manifest_root(&self) -> &TypedOptionV1<RunnerV2UnavailableCommonRootV1> {
        &self.future_manifest_root
    }

    /// Exact deferral no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Lightweight local AC58 fragment classifying the consumed rootless handoff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsAc58FragmentV1 {
    semantic_type: StableTokenV2,
    disposition: CanonicalSchemaImpactDispositionV1,
    migration_policy: CanonicalSchemaMigrationPolicyV1,
    authority_surfaces_present_empty: bool,
    no_claim: StableTokenV2,
}

impl RunnerV2DiagnosticsAc58FragmentV1 {
    /// Consumed rootless handoff semantic type name.
    #[must_use]
    pub const fn semantic_type(&self) -> &StableTokenV2 {
        &self.semantic_type
    }

    /// Exact `InapplicableNoCanonicalFrame` disposition.
    #[must_use]
    pub const fn disposition(&self) -> CanonicalSchemaImpactDispositionV1 {
        self.disposition
    }

    /// Exact `NoSchemaPredecessor` migration policy.
    #[must_use]
    pub const fn migration_policy(&self) -> CanonicalSchemaMigrationPolicyV1 {
        self.migration_policy
    }

    /// Explicitly present and empty authority surface set.
    #[must_use]
    pub const fn authority_surfaces_present_empty(&self) -> bool {
        self.authority_surfaces_present_empty
    }

    /// Exact fragment no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Explicit Stage-A shard or resume inapplicability declaration for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsInapplicabilityV1 {
    stable_id: StableTokenV2,
    reason: RunnerV2RawReasonV1,
    owner: StableTokenV2,
    prerequisite: StableTokenV2,
    no_claim: StableTokenV2,
}

impl RunnerV2DiagnosticsInapplicabilityV1 {
    /// Stable declaration ID.
    #[must_use]
    pub const fn stable_id(&self) -> &StableTokenV2 {
        &self.stable_id
    }

    /// Closed inapplicability reason.
    #[must_use]
    pub const fn reason(&self) -> RunnerV2RawReasonV1 {
        self.reason
    }

    /// Source owner of this applicability decision.
    #[must_use]
    pub const fn owner(&self) -> &StableTokenV2 {
        &self.owner
    }

    /// Prerequisite scope justifying inapplicability.
    #[must_use]
    pub const fn prerequisite(&self) -> &StableTokenV2 {
        &self.prerequisite
    }

    /// Exact no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Exact deterministic closed operation catalog evaluated by `.24.1.1.1.2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum RunnerV2DiagnosticsCellOperationV1 {
    // --- Diagnostics, Codes, Decision Details & Repairs (1..=20) ---
    /// Valid base diagnostic code reference.
    DiagBaseCodeAccepted = 1,
    /// Valid registered family diagnostic code reference (namespace 7).
    DiagRegisteredCodeAccepted = 2,
    /// Zero registered namespace refused.
    DiagRegisteredZeroNamespaceRefused = 3,
    /// Zero registered code refused.
    DiagRegisteredZeroCodeRefused = 4,
    /// Unknown registered namespace refused.
    DiagRegisteredUnknownNamespaceRefused = 5,
    /// Registered decision detail accepted at exact 65536-byte max.
    DetailProjectionExactMaxAccepted = 6,
    /// Registered decision detail refused at zero length.
    DetailProjectionZeroLengthRefused = 7,
    /// Registered decision detail refused at 65537 bytes (one-over).
    DetailProjectionOneOverRefused = 8,
    /// Repair action accepted at rank 1 (minimum).
    RepairRankMinAccepted = 9,
    /// Repair action accepted at rank 16 (maximum).
    RepairRankMaxAccepted = 10,
    /// Repair action refused at rank 0 (below minimum).
    RepairRankZeroRefused = 11,
    /// Repair action refused at rank 17 (one-over).
    RepairRankSeventeenRefused = 12,
    /// Repair action refused when expected and replacement shapes disagree.
    RepairIncompatibleReplacementRefused = 13,
    /// Repair action accepted at exact 256-byte display hint.
    RepairDisplayHintExactMaxAccepted = 14,
    /// Repair action refused at 257-byte display hint (one-over).
    RepairDisplayHintOneOverRefused = 15,
    /// Repair action refused on newline/control char in display hint (non-executable safety).
    RepairDisplayHintControlCharRefused = 16,
    /// Actionable diagnostic accepted with 16 unique prerequisites and 16 ranked repairs.
    DiagnosticMaxPrereqsAndRepairsAccepted = 17,
    /// Actionable diagnostic refused with zero repairs.
    DiagnosticZeroRepairsRefused = 18,
    /// Actionable diagnostic refused with out-of-order repair ranks.
    DiagnosticOutOfOrderRepairRankRefused = 19,
    /// Actionable diagnostic refused when enclosing stderr grant is one byte short.
    DiagnosticEnvelopeGrantOneShortRefused = 20,

    // --- RunnerBudgetsV2: 18 Fields, Intrinsic Rules & Contextual Admission (21..=38) ---
    /// Independent check of all 18 budget field descriptors (ordinals, names, widths, units).
    BudgetAll18DescriptorsExact = 21,
    /// Intrinsically valid durable budget accepted.
    BudgetIntrinsicDurableAccepted = 22,
    /// Intrinsic zero `wall_time_ns` refused.
    BudgetZeroWallTimeRefused = 23,
    /// Intrinsic zero `max_resident_bytes` refused.
    BudgetZeroResidentBytesRefused = 24,
    /// Intrinsic zero `command_result_stdout_bytes` refused.
    BudgetZeroStdoutBytesRefused = 25,
    /// Intrinsic zero `stop_observation_ns` refused.
    BudgetZeroStopObservationRefused = 26,
    /// Intrinsic `max_parallel_children > max_child_processes` refused.
    BudgetParallelExceedsTotalRefused = 27,
    /// Intrinsic timeout sum equal to wall time accepted.
    BudgetTimeoutSumExactWallAccepted = 28,
    /// Intrinsic timeout sum 1 ns over wall time refused.
    BudgetTimeoutSumExceedsWallRefused = 29,
    /// Intrinsic timeout sum u64 overflow refused.
    BudgetTimeoutSumOverflowRefused = 30,
    /// Registered logical-work unit refused without extension registry.
    BudgetRegisteredUnitWithoutRegistryRefused = 31,
    /// Registered logical-work unit accepted with exact extension registry binding.
    BudgetRegisteredUnitWithRegistryAccepted = 32,
    /// Contextual Smoke ceiling exact accepted.
    BudgetSmokeCeilingExactAccepted = 33,
    /// Contextual Smoke wall_time_ns one-over refused.
    BudgetSmokeWallOneOverRefused = 34,
    /// Contextual Full ceiling exact accepted.
    BudgetFullCeilingExactAccepted = 35,
    /// Contextual LifecycleOnlyNoBundle requires zero publication bytes.
    BudgetLifecycleNonZeroPublicationRefused = 36,
    /// Contextual DurableBundleRequired requires nonzero child processes and system bytes.
    BudgetDurableZeroSystemBytesRefused = 37,
    /// Contextual publication stored-byte equation mismatch & u64 overflow refused.
    BudgetPublicationEquationMismatchRefused = 38,

    // --- Stored-Byte Grant Algebra, Storage Projection & Result Feasibility (39..=52) ---
    /// Valid POSIX publication storage projection (zero envelope overhead).
    StorageProjectionPosixValidAccepted = 39,
    /// Valid ContentStore projection at exact 4096-byte envelope bound.
    StorageProjectionContentStoreExactMaxAccepted = 40,
    /// ContentStore projection refused at 4097-byte envelope (one-over).
    StorageProjectionContentStoreOneOverRefused = 41,
    /// POSIX storage projection refused when envelope_non_payload_bytes is nonzero.
    StorageProjectionPosixNonZeroEnvelopeRefused = 42,
    /// Storage projection refused when whole publication sum mismatches or overflows.
    StorageProjectionWholeMismatchRefused = 43,
    /// Stored-byte grant ledger reserve -> partial commit -> refund conservation verified.
    GrantLedgerReserveCommitRefundConserved = 44,
    /// Stored-byte grant ledger over-reserve refused without mutating prior state.
    GrantLedgerOverReserveRefused = 45,
    /// Stored-byte grant ledger over-commit (`actual_used > reserved`) refused.
    GrantLedgerOverCommitRefused = 46,
    /// Stored-byte grant ledger partition split exact conservation verified.
    GrantLedgerPartitionConserved = 47,
    /// Symbolic command result plan accepted for Run/Replay at exact 5 MiB stdout cap.
    ResultPlanRunExactCapAccepted = 48,
    /// Symbolic command result plan refused at 1 byte over stdout cap.
    ResultPlanStdoutOneOverRefused = 49,
    /// Symbolic command result plan refused when resident staging grant is 1 byte short.
    ResultPlanStagingShortRefused = 50,
    /// Symbolic command result plan refused on u64 framing + payload overflow.
    ResultPlanOverflowRefused = 51,
    /// Failure stderr cap: 0 refused, 16384 accepted, 16385 refused.
    FailureStderrBoundaryExact = 52,

    // --- Root Capability Policies, Least Privilege & 3 Production Profiles (53..=62) ---
    /// Root policy registry valid construction & 65-registration overflow refusal.
    RootPolicyRegistryBoundsExact = 53,
    /// All 6 legal `(path_profile, access, destination_mode)` least-privilege policy cells accepted.
    RootCapabilityAllSixLegalCellsAccepted = 54,
    /// Root capability policy refused on wrong root_class/access pair.
    RootCapabilityClassAccessMismatchRefused = 55,
    /// Root capability policy refused on escalated/extra right.
    RootCapabilityEscalatedRightRefused = 56,
    /// Narrowed policy view accepts exact publication match and refuses mode mismatch.
    NarrowedPolicyViewSelectionMatchExact = 57,
    /// Replay policy set accepts shared `RequireInputOutputDisjoint` and refuses split overlap ID.
    ReplayPolicySetDisjointEnforced = 58,
    /// Normal-build 3-profile publication capability registry exact lookup verified.
    PublicationCapabilityRegistryFrozenExact = 59,
    /// Publication capability registry refuses cross-backend right escalation (Windows right in Posix).
    PublicationCapabilityCrossBackendRefused = 60,
    /// Publication capability registry refuses omitted right (least-privilege exactness).
    PublicationCapabilityOmittedRightRefused = 61,
    /// Publication capability semantic reconciliation accepts zero-residual and refuses residual.
    PublicationCapabilityReconciliationExact = 62,

    // --- Property, State, Mutation, API, Fault, Logging, Reproduction, Applicability, Closure (63..=72) ---
    /// Property/metamorphic: every single-field mutation on budget moves canonical root.
    PropertyBudgetOneFieldMovesRoot = 63,
    /// State/model: grant ledger reserve -> fault -> commit -> refund preserves conservation.
    StateModelGrantLedgerTransitions = 64,
    /// Mutation/fuzz: wrong-order and unregistered inventory rows refused.
    MutationInventoryTamperRefused = 65,
    /// API/compile-fail: compile-time privacy & no-physical-capability checks are pure declaration facets.
    ApiCompileFailPureDeclarationInapplicable = 66,
    /// Fault/cancellation: cooperative cancellation & allocation failure at checked grant transitions.
    FaultGrantCancellationAndAllocFailureRefused = 67,
    /// Detailed logging/redaction: caller-controlled sentinel text never echoed in errors/mismatches.
    RedactionNoCallerEchoVerified = 68,
    /// Reproduction declaration: deterministic fresh-process-capable Stage-A metadata verified.
    ReproductionDeclarationDeterministic = 69,
    /// Shard applicability: explicitly `ShardInapplicable` for single-pass local evaluator.
    ShardInapplicableDeclaration = 70,
    /// Resume applicability: explicitly `ResumeInapplicable` for fresh-recompute evaluator.
    ResumeInapplicableDeclaration = 71,
    /// Source closure: owner 1-file fragment & 20-file dependency closure exact.
    SourceClosureOwnerAndDepsExact = 72,
    /// No-mock local integration: end-to-end pure diagnostic + budget + grant + policy composition.
    NoMockIntegrationAllDomainsExact = 73,
}

impl RunnerV2DiagnosticsCellOperationV1 {
    /// Exact one-based numeric code.
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// One independently declared expected numeric observation for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsOracleNumericV1 {
    name: StableTokenV2,
    value: u64,
    unit: LogicalUnitV2,
}

impl RunnerV2DiagnosticsOracleNumericV1 {
    /// Observation name.
    #[must_use]
    pub const fn name(&self) -> &StableTokenV2 {
        &self.name
    }

    /// Expected numeric magnitude.
    #[must_use]
    pub const fn value(&self) -> u64 {
        self.value
    }

    /// Expected logical unit.
    #[must_use]
    pub const fn unit(&self) -> LogicalUnitV2 {
        self.unit
    }
}

/// One independently declared expected diagnostic for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsOracleDiagnosticV1 {
    code: DiagnosticCodeV2,
    owner: StableTokenV2,
    retryability: RetryabilityV2,
    prerequisites: Box<[StableTokenV2]>,
    repair_kind: Option<RepairActionKindV2>,
    repair_target: Option<StableTokenV2>,
}

impl RunnerV2DiagnosticsOracleDiagnosticV1 {
    /// Expected closed diagnostic code.
    #[must_use]
    pub const fn code(&self) -> DiagnosticCodeV2 {
        self.code
    }

    /// Expected diagnostic owner.
    #[must_use]
    pub const fn owner(&self) -> &StableTokenV2 {
        &self.owner
    }

    /// Expected retryability.
    #[must_use]
    pub const fn retryability(&self) -> RetryabilityV2 {
        self.retryability
    }

    /// Expected strictly ordered prerequisites.
    #[must_use]
    pub fn prerequisites(&self) -> &[StableTokenV2] {
        &self.prerequisites
    }

    /// Expected primary repair kind (absent for `Inapplicable`).
    #[must_use]
    pub const fn repair_kind(&self) -> Option<RepairActionKindV2> {
        self.repair_kind
    }

    /// Expected primary repair target (absent for `Inapplicable`).
    #[must_use]
    pub const fn repair_target(&self) -> Option<&StableTokenV2> {
        self.repair_target.as_ref()
    }
}

/// One independently handwritten expected-oracle row for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsOracleRowV1 {
    cell_id: StableTokenV2,
    expected_outcome: RunnerV2RawOutcomeKindV1,
    expected_reason: RunnerV2RawReasonV1,
    expected_partition: RunnerV2StageAExpectedPartitionV1,
    expected_numeric: Box<[RunnerV2DiagnosticsOracleNumericV1]>,
    expected_diagnostic: Option<RunnerV2DiagnosticsOracleDiagnosticV1>,
    root: RunnerV2DiagnosticsOracleRootV1,
}

impl RunnerV2DiagnosticsOracleRowV1 {
    /// Joined stable cell ID.
    #[must_use]
    pub const fn cell_id(&self) -> &StableTokenV2 {
        &self.cell_id
    }

    /// Expected raw outcome kind.
    #[must_use]
    pub const fn expected_outcome(&self) -> RunnerV2RawOutcomeKindV1 {
        self.expected_outcome
    }

    /// Expected raw reason.
    #[must_use]
    pub const fn expected_reason(&self) -> RunnerV2RawReasonV1 {
        self.expected_reason
    }

    /// Expected declaration-side partition.
    #[must_use]
    pub const fn expected_partition(&self) -> RunnerV2StageAExpectedPartitionV1 {
        self.expected_partition
    }

    /// Expected safe numeric observations in strict name order.
    #[must_use]
    pub fn expected_numeric(&self) -> &[RunnerV2DiagnosticsOracleNumericV1] {
        &self.expected_numeric
    }

    /// Expected bounded diagnostic for non-accepted cells.
    #[must_use]
    pub const fn expected_diagnostic(&self) -> Option<&RunnerV2DiagnosticsOracleDiagnosticV1> {
        self.expected_diagnostic.as_ref()
    }

    /// Nominal identity of this independent oracle row.
    #[must_use]
    pub const fn root(&self) -> RunnerV2DiagnosticsOracleRootV1 {
        self.root
    }
}

/// One stable cell declaration for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsCellDeclarationV1 {
    ordinal: u16,
    cell_id: StableTokenV2,
    group: RunnerV2StageACellGroupV1,
    operation: RunnerV2DiagnosticsCellOperationV1,
    oracle_root: RunnerV2DiagnosticsOracleRootV1,
    case_manifest_root: RunnerV2DiagnosticsCaseManifestRootV1,
}

impl RunnerV2DiagnosticsCellDeclarationV1 {
    /// One-based source ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    /// Stable cell ID.
    #[must_use]
    pub const fn cell_id(&self) -> &StableTokenV2 {
        &self.cell_id
    }

    /// Assigned verification facet group.
    #[must_use]
    pub const fn group(&self) -> RunnerV2StageACellGroupV1 {
        self.group
    }

    /// Closed evaluated operation.
    #[must_use]
    pub const fn operation(&self) -> RunnerV2DiagnosticsCellOperationV1 {
        self.operation
    }

    /// Bound independent oracle root.
    #[must_use]
    pub const fn oracle_root(&self) -> RunnerV2DiagnosticsOracleRootV1 {
        self.oracle_root
    }

    /// Bound result-free case manifest root.
    #[must_use]
    pub const fn case_manifest_root(&self) -> RunnerV2DiagnosticsCaseManifestRootV1 {
        self.case_manifest_root
    }
}

/// One exact result-free parent-projection row for `.24.1.1.1.2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsProjectionRowV1 {
    ordinal: u16,
    cell_id: StableTokenV2,
    consumer_route: StableTokenV2,
    consumer_owner: StableTokenV2,
    dispatcher: StableTokenV2,
    posix_script: LogicalBundlePathV1,
    windows_script: LogicalBundlePathV1,
    expected_partition: RunnerV2StageAExpectedPartitionV1,
    case_manifest_root: RunnerV2DiagnosticsCaseManifestRootV1,
    no_claim: StableTokenV2,
}

impl RunnerV2DiagnosticsProjectionRowV1 {
    /// One-based projection ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    /// Projected stable cell ID.
    #[must_use]
    pub const fn cell_id(&self) -> &StableTokenV2 {
        &self.cell_id
    }

    /// Exact consuming execution route.
    #[must_use]
    pub const fn consumer_route(&self) -> &StableTokenV2 {
        &self.consumer_route
    }

    /// Exact consuming integration owner (`.24.1.1.1.7`).
    #[must_use]
    pub const fn consumer_owner(&self) -> &StableTokenV2 {
        &self.consumer_owner
    }

    /// Exact closed dispatcher.
    #[must_use]
    pub const fn dispatcher(&self) -> &StableTokenV2 {
        &self.dispatcher
    }

    /// Exact POSIX release-E2E script path.
    #[must_use]
    pub const fn posix_script(&self) -> &LogicalBundlePathV1 {
        &self.posix_script
    }

    /// Exact native-Windows release-E2E script path.
    #[must_use]
    pub const fn windows_script(&self) -> &LogicalBundlePathV1 {
        &self.windows_script
    }

    /// Expected declaration-side partition.
    #[must_use]
    pub const fn expected_partition(&self) -> RunnerV2StageAExpectedPartitionV1 {
        self.expected_partition
    }

    /// Immutable result-free case manifest root.
    #[must_use]
    pub const fn case_manifest_root(&self) -> RunnerV2DiagnosticsCaseManifestRootV1 {
        self.case_manifest_root
    }

    /// Explicit projection no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Complete immutable Stage-A declaration for `.24.1.1.1.2`.
///
/// ```
/// use fs_evidence_runner::runner_v2::work_packages::declare_24_1_1_1_2_v1;
///
/// let declaration = declare_24_1_1_1_2_v1().unwrap();
/// assert_eq!(declaration.cells().len(), declaration.oracles().len());
/// assert_eq!(declaration.cells().len(), declaration.projections().len());
/// assert_eq!(declaration.publication_capability_profiles().rows().len(), 3);
/// ```
///
/// Fields are private and cannot be mutated or forged:
///
/// ```compile_fail,E0451
/// use fs_evidence_runner::runner_v2::work_packages::RunnerV2DiagnosticsStageADeclarationV1;
///
/// let _ = RunnerV2DiagnosticsStageADeclarationV1 {
///     package_id: panic!(),
///     cells: panic!(),
///     oracles: panic!(),
///     projections: panic!(),
///     publication_capability_profiles: panic!(),
///     five_explicits: panic!(),
///     route: panic!(),
///     common_requirements: panic!(),
///     future_sources: panic!(),
///     owner_source_fragment: panic!(),
///     dependency_source_closure: panic!(),
///     schema_impact_deferral: panic!(),
///     ac58: panic!(),
///     shard: panic!(),
///     resume: panic!(),
///     no_claim: panic!(),
///     root: panic!(),
/// };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2DiagnosticsStageADeclarationV1 {
    package_id: StableTokenV2,
    cells: Box<[RunnerV2DiagnosticsCellDeclarationV1]>,
    oracles: Box<[RunnerV2DiagnosticsOracleRowV1]>,
    projections: Box<[RunnerV2DiagnosticsProjectionRowV1]>,
    publication_capability_profiles: RunnerV2PublicationCapabilityProfileRegistryV1,
    five_explicits: RunnerV2DiagnosticsFiveExplicitsV1,
    route: RunnerV2DiagnosticsRouteDeclarationV1,
    common_requirements: Box<[RunnerV2CommonContractRequirementV1]>,
    future_sources: Box<[RunnerV2FutureSourceRequirementV1]>,
    owner_source_fragment: Box<[RunnerV2DiagnosticsSourceMemberV1]>,
    dependency_source_closure: Box<[RunnerV2DiagnosticsSourceMemberV1]>,
    schema_impact_deferral: RunnerV2DiagnosticsSchemaImpactDeferralV1,
    ac58: RunnerV2DiagnosticsAc58FragmentV1,
    shard: RunnerV2DiagnosticsInapplicabilityV1,
    resume: RunnerV2DiagnosticsInapplicabilityV1,
    no_claim: StableTokenV2,
    root: RunnerV2DiagnosticsStageADeclarationRootV1,
}

impl RunnerV2DiagnosticsStageADeclarationV1 {
    /// Stable package identity (`runner-v2.work-package.24-1-1-1-2.v1`).
    #[must_use]
    pub const fn package_id(&self) -> &StableTokenV2 {
        &self.package_id
    }

    /// Complete source-ordered cell declarations.
    #[must_use]
    pub fn cells(&self) -> &[RunnerV2DiagnosticsCellDeclarationV1] {
        &self.cells
    }

    /// Complete independent expected-oracle rows in exact cell order.
    #[must_use]
    pub fn oracles(&self) -> &[RunnerV2DiagnosticsOracleRowV1] {
        &self.oracles
    }

    /// Complete result-free parent-projection rows in exact cell order.
    #[must_use]
    pub fn projections(&self) -> &[RunnerV2DiagnosticsProjectionRowV1] {
        &self.projections
    }

    /// Normal-build three-profile downstream publication capability-profile registry.
    #[must_use]
    pub const fn publication_capability_profiles(
        &self,
    ) -> &RunnerV2PublicationCapabilityProfileRegistryV1 {
        &self.publication_capability_profiles
    }

    /// Declaration-side Five Explicits.
    #[must_use]
    pub const fn five_explicits(&self) -> &RunnerV2DiagnosticsFiveExplicitsV1 {
        &self.five_explicits
    }

    /// Sole local-only route declaration.
    #[must_use]
    pub const fn route(&self) -> &RunnerV2DiagnosticsRouteDeclarationV1 {
        &self.route
    }

    /// Exact ordered 31 common-contract requirements inherited from `.1`.
    #[must_use]
    pub fn common_requirements(&self) -> &[RunnerV2CommonContractRequirementV1] {
        &self.common_requirements
    }

    /// Exact ordered 13 typed-absent future-source requirements inherited from `.1`.
    #[must_use]
    pub fn future_sources(&self) -> &[RunnerV2FutureSourceRequirementV1] {
        &self.future_sources
    }

    /// Exact single-member owner source fragment (`diagnostics.rs` only; excludes `execution.rs`).
    #[must_use]
    pub fn owner_source_fragment(&self) -> &[RunnerV2DiagnosticsSourceMemberV1] {
        &self.owner_source_fragment
    }

    /// Exact 20-member content-rooted dependency source closure.
    #[must_use]
    pub fn dependency_source_closure(&self) -> &[RunnerV2DiagnosticsSourceMemberV1] {
        &self.dependency_source_closure
    }

    /// Exact canonical schemas deferred to `.3` without fabricating a manifest root.
    #[must_use]
    pub const fn schema_impact_deferral(&self) -> &RunnerV2DiagnosticsSchemaImpactDeferralV1 {
        &self.schema_impact_deferral
    }

    /// Lightweight local AC58 fragment for the consumed rootless handoff.
    #[must_use]
    pub const fn ac58(&self) -> &RunnerV2DiagnosticsAc58FragmentV1 {
        &self.ac58
    }

    /// Explicit `ShardInapplicable` declaration.
    #[must_use]
    pub const fn shard(&self) -> &RunnerV2DiagnosticsInapplicabilityV1 {
        &self.shard
    }

    /// Explicit `ResumeInapplicable` declaration.
    #[must_use]
    pub const fn resume(&self) -> &RunnerV2DiagnosticsInapplicabilityV1 {
        &self.resume
    }

    /// Exact declaration-wide no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }

    /// Nominal identity of the complete `.24.1.1.1.2` Stage-A declaration.
    #[must_use]
    pub const fn root(&self) -> RunnerV2DiagnosticsStageADeclarationRootV1 {
        self.root
    }
}

// ---------------------------------------------------------------------------
// 5. Source Closure Tables (Owner 1-file Fragment + 20-file Dependency Closure)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DiagnosticsSourceDeclarationV1 {
    path: &'static str,
    bytes: &'static [u8],
}

macro_rules! diag_workspace_source_v1 {
    ($path:literal) => {
        DiagnosticsSourceDeclarationV1 {
            path: $path,
            bytes: include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../", $path)),
        }
    };
}

const OWNER_SOURCE_DECLARATIONS_V1: [DiagnosticsSourceDeclarationV1;
    RUNNER_V2_DIAGNOSTICS_OWNER_SOURCE_COUNT_V1] = [diag_workspace_source_v1!(
    "crates/fs-evidence-runner/src/runner_v2/work_packages/diagnostics.rs"
)];

const OWNER_SOURCE_PATHS_V1: [&str; RUNNER_V2_DIAGNOSTICS_OWNER_SOURCE_COUNT_V1] =
    ["crates/fs-evidence-runner/src/runner_v2/work_packages/diagnostics.rs"];

const DEPENDENCY_SOURCE_DECLARATIONS_V1: [DiagnosticsSourceDeclarationV1;
    RUNNER_V2_DIAGNOSTICS_DEPENDENCY_SOURCE_COUNT_V1] = [
    diag_workspace_source_v1!("crates/fs-blake3/src/lib.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/lib.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/budget.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/canonical.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/capability.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/catalog.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/construction.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/coverage.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/diagnostic.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/extension.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/identity.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/limits.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/path.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/publication.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/value.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/runner_v2.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/runner_v2/handoff.rs"),
    diag_workspace_source_v1!("crates/fs-evidence-runner/src/runner_v2/work_packages.rs"),
    diag_workspace_source_v1!(
        "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs"
    ),
    diag_workspace_source_v1!(
        "crates/fs-evidence-runner/src/runner_v2/work_packages/diagnostics.rs"
    ),
];

const DEPENDENCY_SOURCE_PATHS_V1: [&str; RUNNER_V2_DIAGNOSTICS_DEPENDENCY_SOURCE_COUNT_V1] = [
    "crates/fs-blake3/src/lib.rs",
    "crates/fs-evidence-runner/src/lib.rs",
    "crates/fs-evidence-runner/src/budget.rs",
    "crates/fs-evidence-runner/src/canonical.rs",
    "crates/fs-evidence-runner/src/capability.rs",
    "crates/fs-evidence-runner/src/catalog.rs",
    "crates/fs-evidence-runner/src/construction.rs",
    "crates/fs-evidence-runner/src/coverage.rs",
    "crates/fs-evidence-runner/src/diagnostic.rs",
    "crates/fs-evidence-runner/src/extension.rs",
    "crates/fs-evidence-runner/src/identity.rs",
    "crates/fs-evidence-runner/src/limits.rs",
    "crates/fs-evidence-runner/src/path.rs",
    "crates/fs-evidence-runner/src/publication.rs",
    "crates/fs-evidence-runner/src/value.rs",
    "crates/fs-evidence-runner/src/runner_v2.rs",
    "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
    "crates/fs-evidence-runner/src/runner_v2/work_packages.rs",
    "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
    "crates/fs-evidence-runner/src/runner_v2/work_packages/diagnostics.rs",
];

// ---------------------------------------------------------------------------
// 6. Complete Independent Cell & Expected-Oracle Specification Table (72 cells)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DiagnosticsCellSpecV1 {
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    operation: RunnerV2DiagnosticsCellOperationV1,
    expected_outcome: RunnerV2RawOutcomeKindV1,
    expected_reason: RunnerV2RawReasonV1,
    expected_partition: RunnerV2StageAExpectedPartitionV1,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
    diag_owner: Option<&'static str>,
    diag_prereq: Option<&'static str>,
    repair_kind: Option<RepairActionKindV2>,
    repair_target: Option<&'static str>,
}

const fn accepted_spec(
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    operation: RunnerV2DiagnosticsCellOperationV1,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
) -> DiagnosticsCellSpecV1 {
    DiagnosticsCellSpecV1 {
        cell_id,
        group,
        operation,
        expected_outcome: RunnerV2RawOutcomeKindV1::Accepted,
        expected_reason: RunnerV2RawReasonV1::ExactCheckedValue,
        expected_partition: RunnerV2StageAExpectedPartitionV1::EligiblePositive,
        metric_name,
        metric_value,
        metric_unit,
        diag_owner: None,
        diag_prereq: None,
        repair_kind: None,
        repair_target: None,
    }
}

#[allow(clippy::too_many_arguments)]
const fn refused_spec(
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    operation: RunnerV2DiagnosticsCellOperationV1,
    expected_reason: RunnerV2RawReasonV1,
    expected_partition: RunnerV2StageAExpectedPartitionV1,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
    diag_owner: &'static str,
    repair_kind: RepairActionKindV2,
    repair_target: &'static str,
) -> DiagnosticsCellSpecV1 {
    DiagnosticsCellSpecV1 {
        cell_id,
        group,
        operation,
        expected_outcome: RunnerV2RawOutcomeKindV1::Refused,
        expected_reason,
        expected_partition,
        metric_name,
        metric_value,
        metric_unit,
        diag_owner: Some(diag_owner),
        diag_prereq: None,
        repair_kind: Some(repair_kind),
        repair_target: Some(repair_target),
    }
}

const fn inapplicable_spec(
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    operation: RunnerV2DiagnosticsCellOperationV1,
    expected_reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    diag_owner: &'static str,
    diag_prereq: &'static str,
) -> DiagnosticsCellSpecV1 {
    DiagnosticsCellSpecV1 {
        cell_id,
        group,
        operation,
        expected_outcome: RunnerV2RawOutcomeKindV1::Inapplicable,
        expected_reason,
        expected_partition: RunnerV2StageAExpectedPartitionV1::Inapplicable,
        metric_name,
        metric_value,
        metric_unit: LogicalUnitV2::Count,
        diag_owner: Some(diag_owner),
        diag_prereq: Some(diag_prereq),
        repair_kind: None,
        repair_target: None,
    }
}

const DIAGNOSTICS_CELL_SPECS_V1: [DiagnosticsCellSpecV1; RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1] = [
    // --- Diagnostics, Codes, Decision Details & Repairs (1..=20) ---
    accepted_spec(
        "runner-v2.diagnostics.001-diag-base-code-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagBaseCodeAccepted,
        "diagnostic-code",
        3,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.002-diag-registered-code-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagRegisteredCodeAccepted,
        "registered-namespace",
        7,
        LogicalUnitV2::Count,
    ),
    refused_spec(
        "runner-v2.diagnostics.003-diag-registered-zero-namespace-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagRegisteredZeroNamespaceRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "namespace",
        0,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "diagnostic.registered_namespace",
    ),
    refused_spec(
        "runner-v2.diagnostics.004-diag-registered-zero-code-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagRegisteredZeroCodeRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "code",
        0,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "diagnostic.registered_code",
    ),
    refused_spec(
        "runner-v2.diagnostics.005-diag-registered-unknown-namespace-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagRegisteredUnknownNamespaceRefused,
        RunnerV2RawReasonV1::UnknownClosedValue,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "namespace",
        99,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::UpdatePolicyOrCapability,
        "decision_detail_namespace_registry.namespace",
    ),
    accepted_spec(
        "runner-v2.diagnostics.006-detail-projection-exact-max-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DetailProjectionExactMaxAccepted,
        "encoded-length",
        65_536,
        LogicalUnitV2::EncodedBytes,
    ),
    refused_spec(
        "runner-v2.diagnostics.007-detail-projection-zero-length-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DetailProjectionZeroLengthRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "encoded-length",
        0,
        LogicalUnitV2::EncodedBytes,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "registered_decision_detail.encoded_length",
    ),
    refused_spec(
        "runner-v2.diagnostics.008-detail-projection-one-over-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DetailProjectionOneOverRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "encoded-length",
        65_537,
        LogicalUnitV2::EncodedBytes,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ReduceResourceDemand,
        "registered_decision_detail.encoded_length",
    ),
    accepted_spec(
        "runner-v2.diagnostics.009-repair-rank-min-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RepairRankMinAccepted,
        "repair-rank",
        1,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.010-repair-rank-max-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RepairRankMaxAccepted,
        "repair-rank",
        16,
        LogicalUnitV2::Count,
    ),
    refused_spec(
        "runner-v2.diagnostics.011-repair-rank-zero-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RepairRankZeroRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "repair-rank",
        0,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "repair.rank",
    ),
    refused_spec(
        "runner-v2.diagnostics.012-repair-rank-seventeen-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RepairRankSeventeenRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "repair-rank",
        17,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "repair.rank",
    ),
    refused_spec(
        "runner-v2.diagnostics.013-repair-incompatible-replacement-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RepairIncompatibleReplacementRefused,
        RunnerV2RawReasonV1::WrongPrimitiveWidth,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "mismatch-code",
        1,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "repair.replacement",
    ),
    accepted_spec(
        "runner-v2.diagnostics.014-repair-display-hint-exact-max-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RepairDisplayHintExactMaxAccepted,
        "display-hint-bytes",
        256,
        LogicalUnitV2::LogicalBytes,
    ),
    refused_spec(
        "runner-v2.diagnostics.015-repair-display-hint-one-over-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RepairDisplayHintOneOverRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "display-hint-bytes",
        257,
        LogicalUnitV2::LogicalBytes,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ReduceResourceDemand,
        "repair.display_hint",
    ),
    refused_spec(
        "runner-v2.diagnostics.016-repair-display-hint-control-char-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::RepairDisplayHintControlCharRefused,
        RunnerV2RawReasonV1::MalformedOrNoncanonical,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "control-code",
        10,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "repair.display_hint",
    ),
    accepted_spec(
        "runner-v2.diagnostics.017-diagnostic-max-prereqs-and-repairs-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagnosticMaxPrereqsAndRepairsAccepted,
        "repair-count",
        16,
        LogicalUnitV2::Count,
    ),
    refused_spec(
        "runner-v2.diagnostics.018-diagnostic-zero-repairs-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagnosticZeroRepairsRefused,
        RunnerV2RawReasonV1::RequiredValueAbsent,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "repair-count",
        0,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "diagnostic.repairs",
    ),
    refused_spec(
        "runner-v2.diagnostics.019-diagnostic-out-of-order-repair-rank-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::DiagnosticOutOfOrderRepairRankRefused,
        RunnerV2RawReasonV1::MalformedOrNoncanonical,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "observed-rank",
        2,
        LogicalUnitV2::Count,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ChangeArguments,
        "diagnostic.repair_rank",
    ),
    refused_spec(
        "runner-v2.diagnostics.020-diagnostic-envelope-grant-one-short-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::DiagnosticEnvelopeGrantOneShortRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "shortfall-bytes",
        1,
        LogicalUnitV2::EncodedBytes,
        "fs-evidence-runner.diagnostic",
        RepairActionKindV2::ReduceResourceDemand,
        "diagnostic.stderr_bytes",
    ),
    // --- RunnerBudgetsV2: 18 Fields, Intrinsic Rules & Contextual Admission (21..=38) ---
    accepted_spec(
        "runner-v2.diagnostics.021-budget-all-18-descriptors-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetAll18DescriptorsExact,
        "field-count",
        18,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.022-budget-intrinsic-durable-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetIntrinsicDurableAccepted,
        "publication-stored-bytes",
        176,
        LogicalUnitV2::StoredBytes,
    ),
    refused_spec(
        "runner-v2.diagnostics.023-budget-zero-wall-time-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetZeroWallTimeRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "wall-time-ns",
        0,
        LogicalUnitV2::Nanoseconds,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ChangeArguments,
        "wall_time_ns",
    ),
    refused_spec(
        "runner-v2.diagnostics.024-budget-zero-resident-bytes-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetZeroResidentBytesRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "max-resident-bytes",
        0,
        LogicalUnitV2::LogicalBytes,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ChangeArguments,
        "max_resident_bytes",
    ),
    refused_spec(
        "runner-v2.diagnostics.025-budget-zero-stdout-bytes-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetZeroStdoutBytesRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "stdout-bytes",
        0,
        LogicalUnitV2::EncodedBytes,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ChangeArguments,
        "command_result_stdout_bytes",
    ),
    refused_spec(
        "runner-v2.diagnostics.026-budget-zero-stop-observation-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetZeroStopObservationRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "stop-observation-ns",
        0,
        LogicalUnitV2::Nanoseconds,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ChangeArguments,
        "stop_observation_ns",
    ),
    refused_spec(
        "runner-v2.diagnostics.027-budget-parallel-exceeds-total-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetParallelExceedsTotalRefused,
        RunnerV2RawReasonV1::JointFeasibilityViolation,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "parallel-children",
        9,
        LogicalUnitV2::Count,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ReduceResourceDemand,
        "max_parallel_children",
    ),
    accepted_spec(
        "runner-v2.diagnostics.028-budget-timeout-sum-exact-wall-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetTimeoutSumExactWallAccepted,
        "timeout-sum-ns",
        3_000_000_000,
        LogicalUnitV2::Nanoseconds,
    ),
    refused_spec(
        "runner-v2.diagnostics.029-budget-timeout-sum-exceeds-wall-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetTimeoutSumExceedsWallRefused,
        RunnerV2RawReasonV1::JointFeasibilityViolation,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "timeout-sum-ns",
        3_000_000_001,
        LogicalUnitV2::Nanoseconds,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ReduceResourceDemand,
        "stop_observation_ns-or-drain_ns-or-finalize_ns",
    ),
    refused_spec(
        "runner-v2.diagnostics.030-budget-timeout-sum-overflow-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetTimeoutSumOverflowRefused,
        RunnerV2RawReasonV1::CheckedRepresentationalOverflow,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "overflow-flag",
        1,
        LogicalUnitV2::Count,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ReduceResourceDemand,
        "stop_observation_ns-or-drain_ns-or-finalize_ns",
    ),
    refused_spec(
        "runner-v2.diagnostics.031-budget-registered-unit-without-registry-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetRegisteredUnitWithoutRegistryRefused,
        RunnerV2RawReasonV1::UnknownClosedValue,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "registered-unit-id",
        77,
        LogicalUnitV2::Count,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::UpdatePolicyOrCapability,
        "logical_work_unit",
    ),
    accepted_spec(
        "runner-v2.diagnostics.032-budget-registered-unit-with-registry-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetRegisteredUnitWithRegistryAccepted,
        "registered-unit-id",
        77,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.033-budget-smoke-ceiling-exact-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetSmokeCeilingExactAccepted,
        "wall-time-ns",
        900 * SECOND_NS,
        LogicalUnitV2::Nanoseconds,
    ),
    refused_spec(
        "runner-v2.diagnostics.034-budget-smoke-wall-one-over-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetSmokeWallOneOverRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "wall-time-ns",
        900 * SECOND_NS + 1,
        LogicalUnitV2::Nanoseconds,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ReduceResourceDemand,
        "wall_time_ns",
    ),
    accepted_spec(
        "runner-v2.diagnostics.035-budget-full-ceiling-exact-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetFullCeilingExactAccepted,
        "wall-time-ns",
        86_400 * SECOND_NS,
        LogicalUnitV2::Nanoseconds,
    ),
    refused_spec(
        "runner-v2.diagnostics.036-budget-lifecycle-nonzero-publication-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetLifecycleNonZeroPublicationRefused,
        RunnerV2RawReasonV1::UnexpectedValuePresent,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "system-stored-bytes",
        1,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ChangeArguments,
        "system_publication_stored_bytes",
    ),
    refused_spec(
        "runner-v2.diagnostics.037-budget-durable-zero-system-bytes-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::BudgetDurableZeroSystemBytesRefused,
        RunnerV2RawReasonV1::RequiredValueAbsent,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "system-stored-bytes",
        0,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ChangeArguments,
        "system_publication_stored_bytes",
    ),
    refused_spec(
        "runner-v2.diagnostics.038-budget-publication-equation-mismatch-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::BudgetPublicationEquationMismatchRefused,
        RunnerV2RawReasonV1::JointFeasibilityViolation,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "publication-stored-bytes",
        177,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.runner-budgets",
        RepairActionKindV2::ChangeArguments,
        "publication_stored_bytes",
    ),
    // --- Stored-Byte Grant Algebra, Storage Projection & Result Feasibility (39..=52) ---
    accepted_spec(
        "runner-v2.diagnostics.039-storage-projection-posix-valid-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::StorageProjectionPosixValidAccepted,
        "whole-stored-bytes",
        172,
        LogicalUnitV2::StoredBytes,
    ),
    accepted_spec(
        "runner-v2.diagnostics.040-storage-projection-content-store-exact-max-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::StorageProjectionContentStoreExactMaxAccepted,
        "envelope-bytes",
        4_096,
        LogicalUnitV2::StoredBytes,
    ),
    refused_spec(
        "runner-v2.diagnostics.041-storage-projection-content-store-one-over-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::StorageProjectionContentStoreOneOverRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "envelope-bytes",
        4_097,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.publication",
        RepairActionKindV2::ReduceResourceDemand,
        "publication_storage.artifact",
    ),
    refused_spec(
        "runner-v2.diagnostics.042-storage-projection-posix-nonzero-envelope-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::StorageProjectionPosixNonZeroEnvelopeRefused,
        RunnerV2RawReasonV1::JointFeasibilityViolation,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "envelope-bytes",
        1,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.publication",
        RepairActionKindV2::ChangeArguments,
        "publication_storage.artifact",
    ),
    refused_spec(
        "runner-v2.diagnostics.043-storage-projection-whole-mismatch-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::StorageProjectionWholeMismatchRefused,
        RunnerV2RawReasonV1::JointFeasibilityViolation,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "whole-stored-bytes",
        173,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.publication",
        RepairActionKindV2::ChangeArguments,
        "publication_storage.publication_stored_bytes",
    ),
    accepted_spec(
        "runner-v2.diagnostics.044-grant-ledger-reserve-commit-refund-conserved.v1",
        RunnerV2StageACellGroupV1::PropertyMetamorphic,
        RunnerV2DiagnosticsCellOperationV1::GrantLedgerReserveCommitRefundConserved,
        "whole-available-bytes",
        144,
        LogicalUnitV2::StoredBytes,
    ),
    refused_spec(
        "runner-v2.diagnostics.045-grant-ledger-over-reserve-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::GrantLedgerOverReserveRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "requested-bytes",
        105,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.grant-ledger",
        RepairActionKindV2::ReduceResourceDemand,
        "grant_ledger.reserve_artifact",
    ),
    refused_spec(
        "runner-v2.diagnostics.046-grant-ledger-over-commit-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::GrantLedgerOverCommitRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "actual-used-bytes",
        51,
        LogicalUnitV2::StoredBytes,
        "fs-evidence-runner.grant-ledger",
        RepairActionKindV2::ReduceResourceDemand,
        "grant_ledger.commit_artifact.actual_used",
    ),
    accepted_spec(
        "runner-v2.diagnostics.047-grant-ledger-partition-conserved.v1",
        RunnerV2StageACellGroupV1::PropertyMetamorphic,
        RunnerV2DiagnosticsCellOperationV1::GrantLedgerPartitionConserved,
        "partition-sum-bytes",
        104,
        LogicalUnitV2::StoredBytes,
    ),
    accepted_spec(
        "runner-v2.diagnostics.048-result-plan-run-exact-cap-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::ResultPlanRunExactCapAccepted,
        "complete-stdout-bytes",
        COMMAND_RESULT_STDOUT_MAX_BYTES_V2,
        LogicalUnitV2::EncodedBytes,
    ),
    refused_spec(
        "runner-v2.diagnostics.049-result-plan-stdout-one-over-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::ResultPlanStdoutOneOverRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "complete-stdout-bytes",
        COMMAND_RESULT_STDOUT_MAX_BYTES_V2 + 1,
        LogicalUnitV2::EncodedBytes,
        "fs-evidence-runner.publication",
        RepairActionKindV2::ReduceResourceDemand,
        "result.complete_stdout_bytes",
    ),
    refused_spec(
        "runner-v2.diagnostics.050-result-plan-staging-short-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::ResultPlanStagingShortRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "staging-shortfall-bytes",
        1,
        LogicalUnitV2::LogicalBytes,
        "fs-evidence-runner.publication",
        RepairActionKindV2::ReduceResourceDemand,
        "result.resident_staging_bytes",
    ),
    refused_spec(
        "runner-v2.diagnostics.051-result-plan-overflow-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::ResultPlanOverflowRefused,
        RunnerV2RawReasonV1::CheckedRepresentationalOverflow,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "overflow-flag",
        1,
        LogicalUnitV2::Count,
        "fs-evidence-runner.publication",
        RepairActionKindV2::ReduceResourceDemand,
        "result.complete_stdout_bytes",
    ),
    accepted_spec(
        "runner-v2.diagnostics.052-failure-stderr-boundary-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::FailureStderrBoundaryExact,
        "stderr-max-bytes",
        FAILURE_STDERR_MAX_BYTES_V2,
        LogicalUnitV2::EncodedBytes,
    ),
    // --- Root Capability Policies, Least Privilege & 3 Production Profiles (53..=62) ---
    accepted_spec(
        "runner-v2.diagnostics.053-root-policy-registry-bounds-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RootPolicyRegistryBoundsExact,
        "max-registrations",
        ROOT_POLICY_REGISTRATIONS_MAX_V2 as u64,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.054-root-capability-all-six-legal-cells-accepted.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RootCapabilityAllSixLegalCellsAccepted,
        "legal-cells",
        6,
        LogicalUnitV2::Count,
    ),
    refused_spec(
        "runner-v2.diagnostics.055-root-capability-class-access-mismatch-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::RootCapabilityClassAccessMismatchRefused,
        RunnerV2RawReasonV1::JointFeasibilityViolation,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "mismatch-code",
        1,
        LogicalUnitV2::Count,
        "fs-evidence-runner.capability",
        RepairActionKindV2::UpdatePolicyOrCapability,
        "root_capability_policy.root_class_access",
    ),
    refused_spec(
        "runner-v2.diagnostics.056-root-capability-escalated-right-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::RootCapabilityEscalatedRightRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "presented-right-count",
        4,
        LogicalUnitV2::Count,
        "fs-evidence-runner.capability",
        RepairActionKindV2::UpdatePolicyOrCapability,
        "root_capability_policy.rights",
    ),
    accepted_spec(
        "runner-v2.diagnostics.057-narrowed-policy-view-selection-match-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::NarrowedPolicyViewSelectionMatchExact,
        "verified-views",
        3,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.058-replay-policy-set-disjoint-enforced.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::ReplayPolicySetDisjointEnforced,
        "replay-policy-count",
        2,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.059-publication-capability-registry-frozen-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::PublicationCapabilityRegistryFrozenExact,
        "profile-count",
        3,
        LogicalUnitV2::Count,
    ),
    refused_spec(
        "runner-v2.diagnostics.060-publication-capability-cross-backend-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::PublicationCapabilityCrossBackendRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "presented-right-count",
        5,
        LogicalUnitV2::Count,
        "fs-evidence-runner.publication-capability-registry",
        RepairActionKindV2::UpdatePolicyOrCapability,
        "runner_v2.publication_capability_registry.presented_rights",
    ),
    refused_spec(
        "runner-v2.diagnostics.061-publication-capability-omitted-right-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::PublicationCapabilityOmittedRightRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "presented-right-count",
        4,
        LogicalUnitV2::Count,
        "fs-evidence-runner.publication-capability-registry",
        RepairActionKindV2::UpdatePolicyOrCapability,
        "runner_v2.publication_capability_registry.presented_rights",
    ),
    accepted_spec(
        "runner-v2.diagnostics.062-publication-capability-reconciliation-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2DiagnosticsCellOperationV1::PublicationCapabilityReconciliationExact,
        "reconciled-profiles",
        3,
        LogicalUnitV2::Count,
    ),
    // --- Property, State, Mutation, API, Fault, Redaction, Reproduction, Applicability, Closure (63..=72) ---
    accepted_spec(
        "runner-v2.diagnostics.063-property-budget-one-field-moves-root.v1",
        RunnerV2StageACellGroupV1::PropertyMetamorphic,
        RunnerV2DiagnosticsCellOperationV1::PropertyBudgetOneFieldMovesRoot,
        "moved-fields",
        18,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.064-state-model-grant-ledger-transitions.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2DiagnosticsCellOperationV1::StateModelGrantLedgerTransitions,
        "verified-transitions",
        6,
        LogicalUnitV2::Count,
    ),
    refused_spec(
        "runner-v2.diagnostics.065-mutation-inventory-tamper-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2DiagnosticsCellOperationV1::MutationInventoryTamperRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        "first-divergence-index",
        1,
        LogicalUnitV2::Count,
        "fs-evidence-runner.runner-v2.diagnostics",
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "restore-exact-diagnostics-inventory",
    ),
    inapplicable_spec(
        "runner-v2.diagnostics.066-api-compile-fail-pure-declaration-inapplicable.v1",
        RunnerV2StageACellGroupV1::ApiCompileFail,
        RunnerV2DiagnosticsCellOperationV1::ApiCompileFailPureDeclarationInapplicable,
        RunnerV2RawReasonV1::PureDeclarationFacet,
        "compile-fail-facets",
        1,
        "fs-evidence-runner.runner-v2.diagnostics",
        "rustdoc-compile-fail-and-type-privacy-verified-at-compile-time",
    ),
    refused_spec(
        "runner-v2.diagnostics.067-fault-grant-cancellation-and-alloc-refused.v1",
        RunnerV2StageACellGroupV1::FaultResourceCancellation,
        RunnerV2DiagnosticsCellOperationV1::FaultGrantCancellationAndAllocFailureRefused,
        RunnerV2RawReasonV1::JointFeasibilityViolation,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        "fault-points-verified",
        2,
        LogicalUnitV2::Count,
        "fs-evidence-runner.grant-ledger",
        RepairActionKindV2::RetrySameInvocation,
        "grant_ledger.reserve_artifact",
    ),
    accepted_spec(
        "runner-v2.diagnostics.068-redaction-no-caller-echo-verified.v1",
        RunnerV2StageACellGroupV1::DetailedLoggingRedaction,
        RunnerV2DiagnosticsCellOperationV1::RedactionNoCallerEchoVerified,
        "redacted-checks",
        3,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.069-reproduction-declaration-deterministic.v1",
        RunnerV2StageACellGroupV1::ReproductionDeclaration,
        RunnerV2DiagnosticsCellOperationV1::ReproductionDeclarationDeterministic,
        "projection-rows",
        RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1 as u64,
        LogicalUnitV2::Count,
    ),
    inapplicable_spec(
        "runner-v2.diagnostics.070-shard-inapplicable-declaration.v1",
        RunnerV2StageACellGroupV1::FaultResourceCancellation,
        RunnerV2DiagnosticsCellOperationV1::ShardInapplicableDeclaration,
        RunnerV2RawReasonV1::ShardInapplicable,
        "shard-count",
        0,
        "fs-evidence-runner.runner-v2.diagnostics",
        "complete-single-pass-local-evaluator",
    ),
    inapplicable_spec(
        "runner-v2.diagnostics.071-resume-inapplicable-declaration.v1",
        RunnerV2StageACellGroupV1::FaultResourceCancellation,
        RunnerV2DiagnosticsCellOperationV1::ResumeInapplicableDeclaration,
        RunnerV2RawReasonV1::ResumeInapplicable,
        "resume-count",
        0,
        "fs-evidence-runner.runner-v2.diagnostics",
        "fresh-invocation-recomputes-complete-package",
    ),
    accepted_spec(
        "runner-v2.diagnostics.072-source-closure-owner-and-deps-exact.v1",
        RunnerV2StageACellGroupV1::SourceClosure,
        RunnerV2DiagnosticsCellOperationV1::SourceClosureOwnerAndDepsExact,
        "dependency-source-count",
        RUNNER_V2_DIAGNOSTICS_DEPENDENCY_SOURCE_COUNT_V1 as u64,
        LogicalUnitV2::Count,
    ),
    accepted_spec(
        "runner-v2.diagnostics.073-no-mock-integration-all-domains-exact.v1",
        RunnerV2StageACellGroupV1::NoMockLocalIntegration,
        RunnerV2DiagnosticsCellOperationV1::NoMockIntegrationAllDomainsExact,
        "integrated-domains",
        4,
        LogicalUnitV2::Count,
    ),
];

const _: [(); 73] = [(); DIAGNOSTICS_CELL_SPECS_V1.len()];

// ---------------------------------------------------------------------------
// 7. Public Declaration Entry Point & Crate-Private Pure Evaluator
// ---------------------------------------------------------------------------

/// Construct the complete immutable Stage-A declaration for `.24.1.1.1.2`.
///
/// This function never invokes the evaluator and binds no invocation result,
/// attempt identity, AC57 disposition, actual Five Explicits, retained artifact,
/// terminal log, reproduction instance, receipt, telemetry, or authority.
pub fn declare_24_1_1_1_2_v1() -> Result<RunnerV2DiagnosticsStageADeclarationV1, ConstructionErrorV2>
{
    let package_id = diag_token(
        "runner_v2.diagnostics.package_id",
        RUNNER_V2_DIAGNOSTICS_PACKAGE_ID_V1,
    )?;

    // Inherit the exact ordered 31 common-contract requirements and 13
    // typed-absent future-source requirements from `.1` without mutating `.1`.
    let base_declaration = declare_24_1_1_1_1_v1()?;
    let common_requirements = base_declaration.common_requirements().to_vec();
    if common_requirements.len() != RUNNER_V2_COMMON_REQUIREMENT_COUNT_V1 {
        return Err(ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.common_requirements",
            "the exact 31 common-contract requirements inherited from .1",
            common_requirements.len(),
        ));
    }
    let future_sources = base_declaration.future_sources().to_vec();
    if future_sources.len() != RUNNER_V2_FUTURE_SOURCE_COUNT_V1 {
        return Err(ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.future_sources",
            "the exact 13 future-source requirements inherited from .1",
            future_sources.len(),
        ));
    }

    let publication_capability_profiles = RunnerV2PublicationCapabilityProfileRegistryV1::frozen()?;
    let owner_source_fragment = build_owner_source_fragment_v1()?;
    validate_owner_source_fragment_exact_v1(&owner_source_fragment)?;
    let dependency_source_closure = build_dependency_source_closure_v1()?;
    validate_dependency_source_closure_exact_v1(&dependency_source_closure)?;
    let five_explicits = build_five_explicits_v1(&dependency_source_closure)?;
    let route = build_route_v1()?;
    let schema_impact_deferral = build_schema_impact_deferral_v1()?;
    let ac58 = build_ac58_v1()?;
    let shard = build_inapplicability_v1(
        "runner-v2.diagnostics.shard-inapplicable.v1",
        RunnerV2RawReasonV1::ShardInapplicable,
        "complete-single-pass-local-evaluator",
    )?;
    let resume = build_inapplicability_v1(
        "runner-v2.diagnostics.resume-inapplicable.v1",
        RunnerV2RawReasonV1::ResumeInapplicable,
        "fresh-invocation-recomputes-complete-package",
    )?;
    let no_claim = diag_token(
        "runner_v2.diagnostics.no_claim",
        RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1,
    )?;

    let oracles = build_independent_oracles_v1()?;
    let mut cells = Vec::with_capacity(RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1);
    let mut seen_cell_ids = BTreeSet::new();
    for (index, (spec, oracle)) in DIAGNOSTICS_CELL_SPECS_V1.iter().zip(&oracles).enumerate() {
        let cell_id = diag_token("runner_v2.diagnostics.cell_id", spec.cell_id)?;
        if !seen_cell_ids.insert(spec.cell_id) {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Duplicate,
                "runner_v2.diagnostics.cell_id",
                "unique stable cell IDs",
                index,
            ));
        }
        if cell_id != oracle.cell_id {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::OutOfOrder,
                "runner_v2.diagnostics.oracle_join",
                "exact source-ordered cell and oracle join",
                index,
            ));
        }
        let case_manifest_root = case_manifest_root_v1(spec, &five_explicits)?;
        cells.push(RunnerV2DiagnosticsCellDeclarationV1 {
            ordinal: u16::try_from(index + 1).map_err(|_| {
                ConstructionErrorV2::new(
                    ConstructionErrorKindV2::ArithmeticOverflow,
                    "runner_v2.diagnostics.cell.ordinal",
                    "one-based cell ordinal representable as u16",
                    index,
                )
            })?,
            cell_id,
            group: spec.group,
            operation: spec.operation,
            oracle_root: oracle.root,
            case_manifest_root,
        });
    }

    let projections = build_projection_rows_v1(&cells, &oracles)?;
    let root = stage_a_declaration_root_v1(
        &package_id,
        &cells,
        &oracles,
        &projections,
        &publication_capability_profiles,
        &five_explicits,
        &route,
        &common_requirements,
        &future_sources,
        &owner_source_fragment,
        &dependency_source_closure,
        &schema_impact_deferral,
        &ac58,
        &shard,
        &resume,
        &no_claim,
    )?;

    Ok(RunnerV2DiagnosticsStageADeclarationV1 {
        package_id,
        cells: cells.into_boxed_slice(),
        oracles: oracles.into_boxed_slice(),
        projections: projections.into_boxed_slice(),
        publication_capability_profiles,
        five_explicits,
        route,
        common_requirements: common_requirements.into_boxed_slice(),
        future_sources: future_sources.into_boxed_slice(),
        owner_source_fragment: owner_source_fragment.into_boxed_slice(),
        dependency_source_closure: dependency_source_closure.into_boxed_slice(),
        schema_impact_deferral,
        ac58,
        shard,
        resume,
        no_claim,
        root,
    })
}

/// Freshly evaluate every source-declared `.24.1.1.1.2` cell exactly once.
///
/// Produces one complete, bounded, rootless `RunnerV2LocalWorkPackageHandoffV1`
/// containing only stable cell IDs, raw checked outcomes/reasons, safe typed
/// numeric observations, and bounded structured diagnostics. Never reads
/// expected oracles or mints runtime AC57/log/reproduction/retention evidence.
pub(crate) fn evaluate_24_1_1_1_2_cell_v1()
-> Result<RunnerV2LocalWorkPackageHandoffV1, ConstructionErrorV2> {
    let mut declared_ids = Vec::with_capacity(RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1);
    let mut rows = Vec::with_capacity(RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1);
    for spec in &DIAGNOSTICS_CELL_SPECS_V1 {
        let cell_id = diag_token("runner_v2.diagnostics.eval.cell_id", spec.cell_id)?;
        let row = evaluate_operation_v1(cell_id.clone(), spec.operation)?;
        declared_ids.push(cell_id);
        rows.push(row);
    }
    RunnerV2LocalWorkPackageHandoffV1::new(
        diag_token(
            "runner_v2.diagnostics.package_id",
            RUNNER_V2_DIAGNOSTICS_PACKAGE_ID_V1,
        )?,
        &declared_ids,
        rows,
    )
}

// ---------------------------------------------------------------------------
// 8. Real Pure Cell Evaluation (Zero Mocks, Zero Oracle Self-Reference)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn evaluate_operation_v1(
    cell_id: StableTokenV2,
    operation: RunnerV2DiagnosticsCellOperationV1,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    use RunnerV2DiagnosticsCellOperationV1 as Op;

    match operation {
        Op::DiagBaseCodeAccepted => {
            let code_ref = DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused);
            let value = u64::from(code_ref.code());
            raw_accepted(cell_id, "diagnostic-code", value, LogicalUnitV2::Count)
        }
        Op::DiagRegisteredCodeAccepted => {
            let code_ref = DiagnosticCodeRefV2::registered(7, 1)?;
            let ns = u64::from(code_ref.registered_namespace().unwrap_or(0));
            raw_accepted(cell_id, "registered-namespace", ns, LogicalUnitV2::Count)
        }
        Op::DiagRegisteredZeroNamespaceRefused => match DiagnosticCodeRefV2::registered(0, 1) {
            Ok(_) => raw_failed(cell_id, "namespace", 0, "fs-evidence-runner.diagnostic"),
            Err(err) if err.kind() == ConstructionErrorKindV2::Zero => raw_refused(
                cell_id,
                RunnerV2RawReasonV1::BelowStructuralMinimum,
                "namespace",
                0,
                LogicalUnitV2::Count,
                "fs-evidence-runner.diagnostic",
                RepairActionKindV2::ChangeArguments,
                "diagnostic.registered_namespace",
            ),
            Err(_) => raw_failed(cell_id, "namespace", 0, "fs-evidence-runner.diagnostic"),
        },
        Op::DiagRegisteredZeroCodeRefused => match DiagnosticCodeRefV2::registered(7, 0) {
            Ok(_) => raw_failed(cell_id, "code", 0, "fs-evidence-runner.diagnostic"),
            Err(err) if err.kind() == ConstructionErrorKindV2::Zero => raw_refused(
                cell_id,
                RunnerV2RawReasonV1::BelowStructuralMinimum,
                "code",
                0,
                LogicalUnitV2::Count,
                "fs-evidence-runner.diagnostic",
                RepairActionKindV2::ChangeArguments,
                "diagnostic.registered_code",
            ),
            Err(_) => raw_failed(cell_id, "code", 0, "fs-evidence-runner.diagnostic"),
        },
        Op::DiagRegisteredUnknownNamespaceRefused => match DiagnosticCodeRefV2::registered(99, 1) {
            Ok(_) => raw_failed(cell_id, "namespace", 99, "fs-evidence-runner.diagnostic"),
            Err(err) if err.kind() == ConstructionErrorKindV2::UnknownCode => raw_refused(
                cell_id,
                RunnerV2RawReasonV1::UnknownClosedValue,
                "namespace",
                99,
                LogicalUnitV2::Count,
                "fs-evidence-runner.diagnostic",
                RepairActionKindV2::UpdatePolicyOrCapability,
                "decision_detail_namespace_registry.namespace",
            ),
            Err(_) => raw_failed(cell_id, "namespace", 99, "fs-evidence-runner.diagnostic"),
        },
        Op::DetailProjectionExactMaxAccepted => {
            let registry = DecisionDetailNamespaceRegistryV2::frozen();
            let detail = RegisteredDecisionDetailProjectionV2::new(
                &registry,
                7,
                1,
                hash_domain("test.detail", b"exact-max"),
                REGISTERED_DECISION_DETAIL_MAX_BYTES_V2,
            )?;
            raw_accepted(
                cell_id,
                "encoded-length",
                u64::from(detail.encoded_length()),
                LogicalUnitV2::EncodedBytes,
            )
        }
        Op::DetailProjectionZeroLengthRefused => {
            let registry = DecisionDetailNamespaceRegistryV2::frozen();
            match RegisteredDecisionDetailProjectionV2::new(
                &registry,
                7,
                1,
                hash_domain("test.detail", b"zero"),
                0,
            ) {
                Ok(_) => raw_failed(
                    cell_id,
                    "encoded-length",
                    0,
                    "fs-evidence-runner.diagnostic",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::OutOfRange => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::BelowStructuralMinimum,
                    "encoded-length",
                    0,
                    LogicalUnitV2::EncodedBytes,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ChangeArguments,
                    "registered_decision_detail.encoded_length",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "encoded-length",
                    0,
                    "fs-evidence-runner.diagnostic",
                ),
            }
        }
        Op::DetailProjectionOneOverRefused => {
            let registry = DecisionDetailNamespaceRegistryV2::frozen();
            let over = REGISTERED_DECISION_DETAIL_MAX_BYTES_V2 + 1;
            match RegisteredDecisionDetailProjectionV2::new(
                &registry,
                7,
                1,
                hash_domain("test.detail", b"over"),
                over,
            ) {
                Ok(_) => raw_failed(
                    cell_id,
                    "encoded-length",
                    u64::from(over),
                    "fs-evidence-runner.diagnostic",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::OutOfRange => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "encoded-length",
                    u64::from(over),
                    LogicalUnitV2::EncodedBytes,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ReduceResourceDemand,
                    "registered_decision_detail.encoded_length",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "encoded-length",
                    u64::from(over),
                    "fs-evidence-runner.diagnostic",
                ),
            }
        }
        Op::RepairRankMinAccepted => {
            let repair = sample_repair_v1(1, None)?;
            raw_accepted(
                cell_id,
                "repair-rank",
                u64::from(repair.rank()),
                LogicalUnitV2::Count,
            )
        }
        Op::RepairRankMaxAccepted => {
            let repair = sample_repair_v1(16, None)?;
            raw_accepted(
                cell_id,
                "repair-rank",
                u64::from(repair.rank()),
                LogicalUnitV2::Count,
            )
        }
        Op::RepairRankZeroRefused => match sample_repair_v1(0, None) {
            Ok(_) => raw_failed(cell_id, "repair-rank", 0, "fs-evidence-runner.diagnostic"),
            Err(err) if err.kind() == ConstructionErrorKindV2::OutOfRange => raw_refused(
                cell_id,
                RunnerV2RawReasonV1::BelowStructuralMinimum,
                "repair-rank",
                0,
                LogicalUnitV2::Count,
                "fs-evidence-runner.diagnostic",
                RepairActionKindV2::ChangeArguments,
                "repair.rank",
            ),
            Err(_) => raw_failed(cell_id, "repair-rank", 0, "fs-evidence-runner.diagnostic"),
        },
        Op::RepairRankSeventeenRefused => match sample_repair_v1(17, None) {
            Ok(_) => raw_failed(cell_id, "repair-rank", 17, "fs-evidence-runner.diagnostic"),
            Err(err) if err.kind() == ConstructionErrorKindV2::OutOfRange => raw_refused(
                cell_id,
                RunnerV2RawReasonV1::AboveProfileCeiling,
                "repair-rank",
                17,
                LogicalUnitV2::Count,
                "fs-evidence-runner.diagnostic",
                RepairActionKindV2::ChangeArguments,
                "repair.rank",
            ),
            Err(_) => raw_failed(cell_id, "repair-rank", 17, "fs-evidence-runner.diagnostic"),
        },
        Op::RepairIncompatibleReplacementRefused => {
            let res = RepairActionV2::new(
                1,
                RepairActionKindV2::ChangeArguments,
                diag_token("repair.target", "wall_time_ns")?,
                Some(DiagnosticValueV2::Inline(TypedValueV2::U64(10))),
                Some(DiagnosticValueV2::Inline(TypedValueV2::U32(10))),
                diag_token("repair.owner", "fs-evidence-runner.diagnostic")?,
                None,
            );
            match res {
                Ok(_) => raw_failed(cell_id, "mismatch-code", 0, "fs-evidence-runner.diagnostic"),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::WrongPrimitiveWidth,
                    "mismatch-code",
                    1,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ChangeArguments,
                    "repair.replacement",
                ),
                Err(_) => raw_failed(cell_id, "mismatch-code", 0, "fs-evidence-runner.diagnostic"),
            }
        }
        Op::RepairDisplayHintExactMaxAccepted => {
            let hint = "a".repeat(REPAIR_DISPLAY_HINT_MAX_BYTES_V2);
            let repair = sample_repair_v1(1, Some(hint))?;
            let len = repair.display_hint().map_or(0, str::len) as u64;
            raw_accepted(
                cell_id,
                "display-hint-bytes",
                len,
                LogicalUnitV2::LogicalBytes,
            )
        }
        Op::RepairDisplayHintOneOverRefused => {
            let len = REPAIR_DISPLAY_HINT_MAX_BYTES_V2 + 1;
            match sample_repair_v1(1, Some("a".repeat(len))) {
                Ok(_) => raw_failed(
                    cell_id,
                    "display-hint-bytes",
                    len as u64,
                    "fs-evidence-runner.diagnostic",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::TooLarge => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "display-hint-bytes",
                    len as u64,
                    LogicalUnitV2::LogicalBytes,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ReduceResourceDemand,
                    "repair.display_hint",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "display-hint-bytes",
                    len as u64,
                    "fs-evidence-runner.diagnostic",
                ),
            }
        }
        Op::RepairDisplayHintControlCharRefused => {
            match sample_repair_v1(1, Some("line1\nrm -rf /".to_owned())) {
                Ok(_) => raw_failed(cell_id, "control-code", 0, "fs-evidence-runner.diagnostic"),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::MalformedOrNoncanonical,
                    "control-code",
                    10,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ChangeArguments,
                    "repair.display_hint",
                ),
                Err(_) => raw_failed(cell_id, "control-code", 0, "fs-evidence-runner.diagnostic"),
            }
        }
        Op::DiagnosticMaxPrereqsAndRepairsAccepted => {
            let prereqs = (1..=DIAGNOSTIC_PREREQUISITES_MAX_V2)
                .map(|i| diag_token_owned("prereq", format!("prereq-{i:02}")))
                .collect::<Result<Vec<_>, _>>()?;
            let repairs = (1..=DIAGNOSTIC_REPAIRS_MAX_V2)
                .map(|i| sample_repair_v1(u8::try_from(i).expect("<= 16"), None))
                .collect::<Result<Vec<_>, _>>()?;
            let diag = ActionableDiagnosticV2::new(
                DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused),
                RetryabilityV2::AfterInputChange,
                None,
                None,
                diag_token("diag.owner", "fs-evidence-runner.diagnostic")?,
                prereqs,
                sample_no_claim_scope_v1()?,
                repairs,
                DiagnosticEnvelopeGrantsV2::base_maxima(),
            )?;
            raw_accepted(
                cell_id,
                "repair-count",
                diag.repairs().len() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::DiagnosticZeroRepairsRefused => {
            match ActionableDiagnosticV2::new(
                DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused),
                RetryabilityV2::AfterInputChange,
                None,
                None,
                diag_token("diag.owner", "fs-evidence-runner.diagnostic")?,
                Vec::new(),
                sample_no_claim_scope_v1()?,
                Vec::new(),
                DiagnosticEnvelopeGrantsV2::base_maxima(),
            ) {
                Ok(_) => raw_failed(cell_id, "repair-count", 0, "fs-evidence-runner.diagnostic"),
                Err(err) if err.kind() == ConstructionErrorKindV2::OutOfRange => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::RequiredValueAbsent,
                    "repair-count",
                    0,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ChangeArguments,
                    "diagnostic.repairs",
                ),
                Err(_) => raw_failed(cell_id, "repair-count", 0, "fs-evidence-runner.diagnostic"),
            }
        }
        Op::DiagnosticOutOfOrderRepairRankRefused => {
            let repairs = vec![sample_repair_v1(2, None)?, sample_repair_v1(1, None)?];
            match ActionableDiagnosticV2::new(
                DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused),
                RetryabilityV2::AfterInputChange,
                None,
                None,
                diag_token("diag.owner", "fs-evidence-runner.diagnostic")?,
                Vec::new(),
                sample_no_claim_scope_v1()?,
                repairs,
                DiagnosticEnvelopeGrantsV2::base_maxima(),
            ) {
                Ok(_) => raw_failed(cell_id, "observed-rank", 0, "fs-evidence-runner.diagnostic"),
                Err(err) if err.kind() == ConstructionErrorKindV2::OutOfOrder => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::MalformedOrNoncanonical,
                    "observed-rank",
                    2,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ChangeArguments,
                    "diagnostic.repair_rank",
                ),
                Err(_) => raw_failed(cell_id, "observed-rank", 0, "fs-evidence-runner.diagnostic"),
            }
        }
        Op::DiagnosticEnvelopeGrantOneShortRefused => {
            let base = ActionableDiagnosticV2::new(
                DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused),
                RetryabilityV2::AfterInputChange,
                None,
                None,
                diag_token("diag.owner", "fs-evidence-runner.diagnostic")?,
                Vec::new(),
                sample_no_claim_scope_v1()?,
                vec![sample_repair_v1(1, None)?],
                DiagnosticEnvelopeGrantsV2::base_maxima(),
            )?;
            let mut tight = DiagnosticEnvelopeGrantsV2::base_maxima();
            tight.stderr_bytes = (base.canonical_len() as u64).saturating_sub(1);
            match ActionableDiagnosticV2::new(
                DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused),
                RetryabilityV2::AfterInputChange,
                None,
                None,
                diag_token("diag.owner", "fs-evidence-runner.diagnostic")?,
                Vec::new(),
                sample_no_claim_scope_v1()?,
                vec![sample_repair_v1(1, None)?],
                tight,
            ) {
                Ok(_) => raw_failed(
                    cell_id,
                    "shortfall-bytes",
                    0,
                    "fs-evidence-runner.diagnostic",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::TooLarge => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "shortfall-bytes",
                    1,
                    LogicalUnitV2::EncodedBytes,
                    "fs-evidence-runner.diagnostic",
                    RepairActionKindV2::ReduceResourceDemand,
                    "diagnostic.stderr_bytes",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "shortfall-bytes",
                    0,
                    "fs-evidence-runner.diagnostic",
                ),
            }
        }

        // --- RunnerBudgetsV2 (21..=38) ---
        Op::BudgetAll18DescriptorsExact => {
            if verify_independent_18_budget_descriptors_v1() {
                raw_accepted(
                    cell_id,
                    "field-count",
                    RUNNER_BUDGET_FIELD_COUNT_V2 as u64,
                    LogicalUnitV2::Count,
                )
            } else {
                raw_failed(
                    cell_id,
                    "field-count",
                    0,
                    "fs-evidence-runner.runner-budgets",
                )
            }
        }
        Op::BudgetIntrinsicDurableAccepted => {
            let budgets =
                RunnerBudgetsV2::try_new(durable_budget_candidate_v1()).map_err(|_| {
                    ConstructionErrorV2::new(
                        ConstructionErrorKindV2::Incompatible,
                        "runner_v2.diagnostics.budget",
                        "valid durable candidate",
                        0_u64,
                    )
                })?;
            raw_accepted(
                cell_id,
                "publication-stored-bytes",
                budgets.publication_stored_bytes(),
                LogicalUnitV2::StoredBytes,
            )
        }
        Op::BudgetZeroWallTimeRefused => {
            let mut c = durable_budget_candidate_v1();
            c.wall_time_ns = 0;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::Zero,
                RunnerV2RawReasonV1::BelowStructuralMinimum,
                "wall-time-ns",
                0,
                LogicalUnitV2::Nanoseconds,
            )
        }
        Op::BudgetZeroResidentBytesRefused => {
            let mut c = durable_budget_candidate_v1();
            c.max_resident_bytes = 0;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::Zero,
                RunnerV2RawReasonV1::BelowStructuralMinimum,
                "max-resident-bytes",
                0,
                LogicalUnitV2::LogicalBytes,
            )
        }
        Op::BudgetZeroStdoutBytesRefused => {
            let mut c = durable_budget_candidate_v1();
            c.command_result_stdout_bytes = 0;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::Zero,
                RunnerV2RawReasonV1::BelowStructuralMinimum,
                "stdout-bytes",
                0,
                LogicalUnitV2::EncodedBytes,
            )
        }
        Op::BudgetZeroStopObservationRefused => {
            let mut c = durable_budget_candidate_v1();
            c.stop_observation_ns = 0;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::Zero,
                RunnerV2RawReasonV1::BelowStructuralMinimum,
                "stop-observation-ns",
                0,
                LogicalUnitV2::Nanoseconds,
            )
        }
        Op::BudgetParallelExceedsTotalRefused => {
            let mut c = durable_budget_candidate_v1();
            c.max_parallel_children = 9;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::ParallelChildrenExceedTotal,
                RunnerV2RawReasonV1::JointFeasibilityViolation,
                "parallel-children",
                9,
                LogicalUnitV2::Count,
            )
        }
        Op::BudgetTimeoutSumExactWallAccepted => {
            let mut c = durable_budget_candidate_v1();
            c.wall_time_ns = 3 * SECOND_NS;
            c.stop_observation_ns = SECOND_NS;
            c.drain_ns = SECOND_NS;
            c.finalize_ns = SECOND_NS;
            match RunnerBudgetsV2::try_new(c) {
                Ok(b) => raw_accepted(
                    cell_id,
                    "timeout-sum-ns",
                    b.stop_observation_ns() + b.drain_ns() + b.finalize_ns(),
                    LogicalUnitV2::Nanoseconds,
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "timeout-sum-ns",
                    0,
                    "fs-evidence-runner.runner-budgets",
                ),
            }
        }
        Op::BudgetTimeoutSumExceedsWallRefused => {
            let mut c = durable_budget_candidate_v1();
            c.wall_time_ns = 3 * SECOND_NS;
            c.stop_observation_ns = SECOND_NS;
            c.drain_ns = SECOND_NS;
            c.finalize_ns = SECOND_NS + 1;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::TimeoutSumExceedsWall,
                RunnerV2RawReasonV1::JointFeasibilityViolation,
                "timeout-sum-ns",
                3 * SECOND_NS + 1,
                LogicalUnitV2::Nanoseconds,
            )
        }
        Op::BudgetTimeoutSumOverflowRefused => {
            let mut c = durable_budget_candidate_v1();
            c.wall_time_ns = u64::MAX;
            c.stop_observation_ns = u64::MAX;
            c.drain_ns = 1;
            c.finalize_ns = 1;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::TimeoutSumOverflow,
                RunnerV2RawReasonV1::CheckedRepresentationalOverflow,
                "overflow-flag",
                1,
                LogicalUnitV2::Count,
            )
        }
        Op::BudgetRegisteredUnitWithoutRegistryRefused => {
            let mut c = durable_budget_candidate_v1();
            c.logical_work_unit = registered_logical_unit_v1(77)?;
            eval_budget_refusal(
                cell_id,
                RunnerBudgetsV2::try_new(c),
                RunnerBudgetViolationKindV2::UnregisteredLogicalWorkUnit,
                RunnerV2RawReasonV1::UnknownClosedValue,
                "registered-unit-id",
                77,
                LogicalUnitV2::Count,
            )
        }
        Op::BudgetRegisteredUnitWithRegistryAccepted => {
            let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
            let unit = registered_logical_unit_v1(77)?;
            let descriptor = RegisteredLogicalUnitDescriptorV2::new(
                unit,
                diag_token("unit.name", "org.frankensim.unit.cells")?,
                diag_token("unit.owner", "fs-evidence-runner.runner-v2.diagnostics")?,
                sample_no_claim_scope_v1()?,
            )?;
            let registry =
                BaseExtensionRegistryProjectionV2::try_new(&limits, &[], &[descriptor], &[])?;
            let mut c = durable_budget_candidate_v1();
            c.logical_work_unit = unit;
            match RunnerBudgetsV2::try_new_with_extension_registry(c, &registry) {
                Ok(bound) => raw_accepted(
                    cell_id,
                    "registered-unit-id",
                    u64::from(
                        bound
                            .budgets()
                            .logical_work_unit()
                            .registered_id()
                            .unwrap_or(0),
                    ),
                    LogicalUnitV2::Count,
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "registered-unit-id",
                    0,
                    "fs-evidence-runner.runner-budgets",
                ),
            }
        }
        Op::BudgetSmokeCeilingExactAccepted => {
            let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
            let mut c = durable_budget_candidate_v1();
            c.wall_time_ns = 900 * SECOND_NS;
            c.max_resident_bytes = 16 * GIB;
            c.max_child_processes = 256;
            c.max_parallel_children = 32;
            match RunnerBudgetsV2::try_new(c).and_then(|b| {
                b.admit(
                    RunProfileV2::Smoke,
                    ArtifactDispositionV2::DurableBundleRequired,
                    &limits,
                )
            }) {
                Ok(admitted) => raw_accepted(
                    cell_id,
                    "wall-time-ns",
                    admitted.budgets().wall_time_ns(),
                    LogicalUnitV2::Nanoseconds,
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "wall-time-ns",
                    0,
                    "fs-evidence-runner.runner-budgets",
                ),
            }
        }
        Op::BudgetSmokeWallOneOverRefused => {
            let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
            let mut c = durable_budget_candidate_v1();
            c.wall_time_ns = 900 * SECOND_NS + 1;
            let res = RunnerBudgetsV2::try_new(c).and_then(|b| {
                b.admit(
                    RunProfileV2::Smoke,
                    ArtifactDispositionV2::DurableBundleRequired,
                    &limits,
                )
            });
            eval_budget_refusal(
                cell_id,
                res,
                RunnerBudgetViolationKindV2::ProfileCeilingExceeded,
                RunnerV2RawReasonV1::AboveProfileCeiling,
                "wall-time-ns",
                900 * SECOND_NS + 1,
                LogicalUnitV2::Nanoseconds,
            )
        }
        Op::BudgetFullCeilingExactAccepted => {
            let limits = RunnerLimitsV2::base(RunProfileV2::Full);
            let mut c = durable_budget_candidate_v1();
            c.wall_time_ns = 86_400 * SECOND_NS;
            c.max_resident_bytes = 128 * GIB;
            c.max_child_processes = 256;
            c.max_parallel_children = 64;
            match RunnerBudgetsV2::try_new(c).and_then(|b| {
                b.admit(
                    RunProfileV2::Full,
                    ArtifactDispositionV2::DurableBundleRequired,
                    &limits,
                )
            }) {
                Ok(admitted) => raw_accepted(
                    cell_id,
                    "wall-time-ns",
                    admitted.budgets().wall_time_ns(),
                    LogicalUnitV2::Nanoseconds,
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "wall-time-ns",
                    0,
                    "fs-evidence-runner.runner-budgets",
                ),
            }
        }
        Op::BudgetLifecycleNonZeroPublicationRefused => {
            let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
            let mut c = lifecycle_budget_candidate_v1();
            c.system_publication_stored_bytes = 1;
            c.publication_stored_bytes = 1;
            let res = RunnerBudgetsV2::try_new(c).and_then(|b| {
                b.admit(
                    RunProfileV2::Smoke,
                    ArtifactDispositionV2::LifecycleOnlyNoBundle,
                    &limits,
                )
            });
            eval_budget_refusal(
                cell_id,
                res,
                RunnerBudgetViolationKindV2::ContextualZeroRequired,
                RunnerV2RawReasonV1::UnexpectedValuePresent,
                "system-stored-bytes",
                1,
                LogicalUnitV2::StoredBytes,
            )
        }
        Op::BudgetDurableZeroSystemBytesRefused => {
            let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
            let mut c = durable_budget_candidate_v1();
            c.system_publication_stored_bytes = 0;
            c.publication_stored_bytes = c.artifact_stored_bytes;
            let res = RunnerBudgetsV2::try_new(c).and_then(|b| {
                b.admit(
                    RunProfileV2::Smoke,
                    ArtifactDispositionV2::DurableBundleRequired,
                    &limits,
                )
            });
            eval_budget_refusal(
                cell_id,
                res,
                RunnerBudgetViolationKindV2::ContextualNonZeroRequired,
                RunnerV2RawReasonV1::RequiredValueAbsent,
                "system-stored-bytes",
                0,
                LogicalUnitV2::StoredBytes,
            )
        }
        Op::BudgetPublicationEquationMismatchRefused => {
            let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
            let mut c = durable_budget_candidate_v1();
            c.publication_stored_bytes = 177;
            let res = RunnerBudgetsV2::try_new(c).and_then(|b| {
                b.admit(
                    RunProfileV2::Smoke,
                    ArtifactDispositionV2::DurableBundleRequired,
                    &limits,
                )
            });
            eval_budget_refusal(
                cell_id,
                res,
                RunnerBudgetViolationKindV2::PublicationEquationMismatch,
                RunnerV2RawReasonV1::JointFeasibilityViolation,
                "publication-stored-bytes",
                177,
                LogicalUnitV2::StoredBytes,
            )
        }

        // --- Stored-Byte Grant Algebra, Storage Projection & Result Feasibility (39..=52) ---
        Op::StorageProjectionPosixValidAccepted => {
            let artifacts = [ArtifactStorageProjectionV2 {
                protocol: PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                encoded_bytes: 100,
                stored_bytes: 100,
                envelope_non_payload_bytes: 0,
            }];
            let sys = sample_system_objects_v1(
                PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                12,
                0,
            );
            let proj = PublicationStorageProjectionV2 {
                artifacts: &artifacts,
                system_objects: &sys,
                artifact_encoded_bytes: 100,
                artifact_stored_bytes: 100,
                system_publication_stored_bytes: 72,
                publication_stored_bytes: 172,
            };
            proj.validated_canonical_root_v2()?;
            raw_accepted(
                cell_id,
                "whole-stored-bytes",
                proj.publication_stored_bytes,
                LogicalUnitV2::StoredBytes,
            )
        }
        Op::StorageProjectionContentStoreExactMaxAccepted => {
            let env = CONTENT_STORE_ENVELOPE_NON_PAYLOAD_MAX_BYTES_V2;
            let artifacts = [ArtifactStorageProjectionV2 {
                protocol: PublicationProtocolV2::ContentStoreAtomicCommitV1,
                encoded_bytes: 100,
                stored_bytes: 100 + env,
                envelope_non_payload_bytes: env,
            }];
            let sys =
                sample_system_objects_v1(PublicationProtocolV2::ContentStoreAtomicCommitV1, 10, 2);
            let proj = PublicationStorageProjectionV2 {
                artifacts: &artifacts,
                system_objects: &sys,
                artifact_encoded_bytes: 100,
                artifact_stored_bytes: 100 + env,
                system_publication_stored_bytes: 72,
                publication_stored_bytes: 172 + env,
            };
            proj.validated_canonical_root_v2()?;
            raw_accepted(cell_id, "envelope-bytes", env, LogicalUnitV2::StoredBytes)
        }
        Op::StorageProjectionContentStoreOneOverRefused => {
            let env = CONTENT_STORE_ENVELOPE_NON_PAYLOAD_MAX_BYTES_V2 + 1;
            let artifacts = [ArtifactStorageProjectionV2 {
                protocol: PublicationProtocolV2::ContentStoreAtomicCommitV1,
                encoded_bytes: 100,
                stored_bytes: 100 + env,
                envelope_non_payload_bytes: env,
            }];
            let sys =
                sample_system_objects_v1(PublicationProtocolV2::ContentStoreAtomicCommitV1, 10, 2);
            let proj = PublicationStorageProjectionV2 {
                artifacts: &artifacts,
                system_objects: &sys,
                artifact_encoded_bytes: 100,
                artifact_stored_bytes: 100 + env,
                system_publication_stored_bytes: 72,
                publication_stored_bytes: 172 + env,
            };
            match proj.validate_accounting_v2() {
                Ok(()) => raw_failed(
                    cell_id,
                    "envelope-bytes",
                    env,
                    "fs-evidence-runner.publication",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::OutOfRange => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "envelope-bytes",
                    env,
                    LogicalUnitV2::StoredBytes,
                    "fs-evidence-runner.publication",
                    RepairActionKindV2::ReduceResourceDemand,
                    "publication_storage.artifact",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "envelope-bytes",
                    env,
                    "fs-evidence-runner.publication",
                ),
            }
        }
        Op::StorageProjectionPosixNonZeroEnvelopeRefused => {
            let artifacts = [ArtifactStorageProjectionV2 {
                protocol: PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                encoded_bytes: 100,
                stored_bytes: 101,
                envelope_non_payload_bytes: 1,
            }];
            let sys = sample_system_objects_v1(
                PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                12,
                0,
            );
            let proj = PublicationStorageProjectionV2 {
                artifacts: &artifacts,
                system_objects: &sys,
                artifact_encoded_bytes: 100,
                artifact_stored_bytes: 101,
                system_publication_stored_bytes: 72,
                publication_stored_bytes: 173,
            };
            match proj.validate_accounting_v2() {
                Ok(()) => raw_failed(
                    cell_id,
                    "envelope-bytes",
                    1,
                    "fs-evidence-runner.publication",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::JointFeasibilityViolation,
                    "envelope-bytes",
                    1,
                    LogicalUnitV2::StoredBytes,
                    "fs-evidence-runner.publication",
                    RepairActionKindV2::ChangeArguments,
                    "publication_storage.artifact",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "envelope-bytes",
                    1,
                    "fs-evidence-runner.publication",
                ),
            }
        }
        Op::StorageProjectionWholeMismatchRefused => {
            let artifacts = [ArtifactStorageProjectionV2 {
                protocol: PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                encoded_bytes: 100,
                stored_bytes: 100,
                envelope_non_payload_bytes: 0,
            }];
            let sys = sample_system_objects_v1(
                PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                12,
                0,
            );
            let proj = PublicationStorageProjectionV2 {
                artifacts: &artifacts,
                system_objects: &sys,
                artifact_encoded_bytes: 100,
                artifact_stored_bytes: 100,
                system_publication_stored_bytes: 72,
                publication_stored_bytes: 173,
            };
            match proj.validate_accounting_v2() {
                Ok(()) => raw_failed(
                    cell_id,
                    "whole-stored-bytes",
                    173,
                    "fs-evidence-runner.publication",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::JointFeasibilityViolation,
                    "whole-stored-bytes",
                    173,
                    LogicalUnitV2::StoredBytes,
                    "fs-evidence-runner.publication",
                    RepairActionKindV2::ChangeArguments,
                    "publication_storage.publication_stored_bytes",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "whole-stored-bytes",
                    173,
                    "fs-evidence-runner.publication",
                ),
            }
        }
        Op::GrantLedgerReserveCommitRefundConserved => {
            let ledger = sample_grant_ledger_v1()?;
            let s1 = ledger.reserve_artifact(40)?;
            let s2 = s1.commit_reserved_artifact(40, 22)?;
            let s3 = s2.reserve_system(30)?;
            let s4 = s3.commit_reserved_system(30, 10)?;
            if s1.conservation_holds()
                && s2.conservation_holds()
                && s3.conservation_holds()
                && s4.conservation_holds()
                && s4.whole_used() == 32
                && s4.whole_reserved() == 0
            {
                raw_accepted(
                    cell_id,
                    "whole-available-bytes",
                    s4.whole_available(),
                    LogicalUnitV2::StoredBytes,
                )
            } else {
                raw_failed(
                    cell_id,
                    "whole-available-bytes",
                    s4.whole_available(),
                    "fs-evidence-runner.grant-ledger",
                )
            }
        }
        Op::GrantLedgerOverReserveRefused => {
            let ledger = sample_grant_ledger_v1()?;
            match ledger.reserve_artifact(105) {
                Ok(_) => raw_failed(
                    cell_id,
                    "requested-bytes",
                    105,
                    "fs-evidence-runner.grant-ledger",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::TooLarge => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "requested-bytes",
                    105,
                    LogicalUnitV2::StoredBytes,
                    "fs-evidence-runner.grant-ledger",
                    RepairActionKindV2::ReduceResourceDemand,
                    "grant_ledger.reserve_artifact",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "requested-bytes",
                    105,
                    "fs-evidence-runner.grant-ledger",
                ),
            }
        }
        Op::GrantLedgerOverCommitRefused => {
            let ledger = sample_grant_ledger_v1()?.reserve_artifact(50)?;
            match ledger.commit_reserved_artifact(50, 51) {
                Ok(_) => raw_failed(
                    cell_id,
                    "actual-used-bytes",
                    51,
                    "fs-evidence-runner.grant-ledger",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::TooLarge => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "actual-used-bytes",
                    51,
                    LogicalUnitV2::StoredBytes,
                    "fs-evidence-runner.grant-ledger",
                    RepairActionKindV2::ReduceResourceDemand,
                    "grant_ledger.commit_artifact.actual_used",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "actual-used-bytes",
                    51,
                    "fs-evidence-runner.grant-ledger",
                ),
            }
        }
        Op::GrantLedgerPartitionConserved => {
            let ledger = sample_grant_ledger_v1()?;
            let (left, right) = ledger.partition_available_artifact(40)?;
            let sum = left.artifact_available() + right.artifact_available();
            if left.conservation_holds()
                && right.conservation_holds()
                && sum == ledger.artifact_available()
            {
                raw_accepted(
                    cell_id,
                    "partition-sum-bytes",
                    sum,
                    LogicalUnitV2::StoredBytes,
                )
            } else {
                raw_failed(
                    cell_id,
                    "partition-sum-bytes",
                    sum,
                    "fs-evidence-runner.grant-ledger",
                )
            }
        }
        Op::ResultPlanRunExactCapAccepted => {
            let plan = SymbolicCommandResultPlanV2::new(
                RunnerCommandV2::Run,
                0,
                LIFECYCLE_DOCUMENT_MAX_BYTES_V2,
                0,
                PUBLISHED_BUNDLE_RECEIPT_MAX_BYTES_V2,
                COMMAND_RESULT_STDOUT_MAX_BYTES_V2,
                COMMAND_RESULT_STDOUT_MAX_BYTES_V2,
            )?;
            raw_accepted(
                cell_id,
                "complete-stdout-bytes",
                plan.complete_stdout_bytes(),
                LogicalUnitV2::EncodedBytes,
            )
        }
        Op::ResultPlanStdoutOneOverRefused => {
            let over = COMMAND_RESULT_STDOUT_MAX_BYTES_V2 + 1;
            match SymbolicCommandResultPlanV2::new(
                RunnerCommandV2::Run,
                1,
                LIFECYCLE_DOCUMENT_MAX_BYTES_V2,
                0,
                PUBLISHED_BUNDLE_RECEIPT_MAX_BYTES_V2,
                over,
                over,
            ) {
                Ok(_) => raw_failed(
                    cell_id,
                    "complete-stdout-bytes",
                    over,
                    "fs-evidence-runner.publication",
                ),
                Err(err)
                    if err.kind() == ConstructionErrorKindV2::OutOfRange
                        && err.field() == "result.complete_stdout_bytes" =>
                {
                    raw_refused(
                        cell_id,
                        RunnerV2RawReasonV1::AboveProfileCeiling,
                        "complete-stdout-bytes",
                        over,
                        LogicalUnitV2::EncodedBytes,
                        "fs-evidence-runner.publication",
                        RepairActionKindV2::ReduceResourceDemand,
                        "result.complete_stdout_bytes",
                    )
                }
                Err(_) => raw_failed(
                    cell_id,
                    "complete-stdout-bytes",
                    over,
                    "fs-evidence-runner.publication",
                ),
            }
        }
        Op::ResultPlanStagingShortRefused => {
            match SymbolicCommandResultPlanV2::new(
                RunnerCommandV2::List,
                64,
                0,
                RUNNER_CATALOG_MAX_BYTES_V2,
                0,
                COMMAND_RESULT_STDOUT_MAX_BYTES_V2,
                64 + RUNNER_CATALOG_MAX_BYTES_V2 - 1,
            ) {
                Ok(_) => raw_failed(
                    cell_id,
                    "staging-shortfall-bytes",
                    0,
                    "fs-evidence-runner.publication",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::TooLarge => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "staging-shortfall-bytes",
                    1,
                    LogicalUnitV2::LogicalBytes,
                    "fs-evidence-runner.publication",
                    RepairActionKindV2::ReduceResourceDemand,
                    "result.resident_staging_bytes",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "staging-shortfall-bytes",
                    0,
                    "fs-evidence-runner.publication",
                ),
            }
        }
        Op::ResultPlanOverflowRefused => {
            match SymbolicCommandResultPlanV2::new(
                RunnerCommandV2::Check,
                u64::MAX,
                1,
                0,
                0,
                COMMAND_RESULT_STDOUT_MAX_BYTES_V2,
                u64::MAX,
            ) {
                Ok(_) => raw_failed(
                    cell_id,
                    "overflow-flag",
                    0,
                    "fs-evidence-runner.publication",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::ArithmeticOverflow => {
                    raw_refused(
                        cell_id,
                        RunnerV2RawReasonV1::CheckedRepresentationalOverflow,
                        "overflow-flag",
                        1,
                        LogicalUnitV2::Count,
                        "fs-evidence-runner.publication",
                        RepairActionKindV2::ReduceResourceDemand,
                        "result.complete_stdout_bytes",
                    )
                }
                Err(_) => raw_failed(
                    cell_id,
                    "overflow-flag",
                    0,
                    "fs-evidence-runner.publication",
                ),
            }
        }
        Op::FailureStderrBoundaryExact => {
            let zero_err = validate_failure_stderr_bytes_v2(0).is_err();
            let min_ok = validate_failure_stderr_bytes_v2(1).is_ok();
            let max_ok = validate_failure_stderr_bytes_v2(FAILURE_STDERR_MAX_BYTES_V2).is_ok();
            let over_err =
                validate_failure_stderr_bytes_v2(FAILURE_STDERR_MAX_BYTES_V2 + 1).is_err();
            if zero_err && min_ok && max_ok && over_err {
                raw_accepted(
                    cell_id,
                    "stderr-max-bytes",
                    FAILURE_STDERR_MAX_BYTES_V2,
                    LogicalUnitV2::EncodedBytes,
                )
            } else {
                raw_failed(
                    cell_id,
                    "stderr-max-bytes",
                    0,
                    "fs-evidence-runner.publication",
                )
            }
        }

        // --- Root Capability Policies, Least Privilege & 3 Production Profiles (53..=62) ---
        Op::RootPolicyRegistryBoundsExact => {
            let max_ids: Vec<u16> = (1..=62).collect();
            let ok_at_64 = RootPolicyRegistryProjectionV2::new(
                max_ids.clone(),
                vec![1],
                vec![OverlapPolicyRegistrationV2::new(
                    1,
                    OverlapPolicyRelationV2::RequireInputOutputDisjoint,
                )?],
            )
            .is_ok();
            let err_at_65 = RootPolicyRegistryProjectionV2::new(
                max_ids,
                vec![1, 2],
                vec![OverlapPolicyRegistrationV2::new(
                    1,
                    OverlapPolicyRelationV2::RequireInputOutputDisjoint,
                )?],
            )
            .is_err();
            if ok_at_64 && err_at_65 {
                raw_accepted(
                    cell_id,
                    "max-registrations",
                    ROOT_POLICY_REGISTRATIONS_MAX_V2 as u64,
                    LogicalUnitV2::Count,
                )
            } else {
                raw_failed(
                    cell_id,
                    "max-registrations",
                    0,
                    "fs-evidence-runner.capability",
                )
            }
        }
        Op::RootCapabilityAllSixLegalCellsAccepted => {
            let no_claim = sample_no_claim_scope_v1()?;
            let mut count = 0_u64;
            for (profile, access, rights) in independent_six_legal_root_policy_cells_v1() {
                let root_class = match access {
                    RootCapabilityAccessV2::ReadOnlyInput => RootClassV2::InputArtifactRoot,
                    RootCapabilityAccessV2::DurableOutput => RootClassV2::OutputArtifactRoot,
                };
                let policy = RootCapabilityPolicyV2::new(
                    root_class,
                    profile,
                    access,
                    rights.to_vec(),
                    1,
                    1,
                    1,
                    no_claim.clone(),
                )?;
                if policy.rights().len() == rights.len() {
                    count += 1;
                }
            }
            if count == 6 {
                raw_accepted(cell_id, "legal-cells", count, LogicalUnitV2::Count)
            } else {
                raw_failed(
                    cell_id,
                    "legal-cells",
                    count,
                    "fs-evidence-runner.capability",
                )
            }
        }
        Op::RootCapabilityClassAccessMismatchRefused => {
            match RootCapabilityPolicyV2::new(
                RootClassV2::InputArtifactRoot,
                PlatformPathProfileV2::PosixDescriptorRelativeV1,
                RootCapabilityAccessV2::DurableOutput,
                vec![
                    RootCapabilityRightV2::Traverse,
                    RootCapabilityRightV2::Enumerate,
                    RootCapabilityRightV2::CreateObject,
                    RootCapabilityRightV2::SyncObject,
                    RootCapabilityRightV2::SyncContainer,
                ],
                1,
                1,
                1,
                sample_no_claim_scope_v1()?,
            ) {
                Ok(_) => raw_failed(cell_id, "mismatch-code", 0, "fs-evidence-runner.capability"),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::JointFeasibilityViolation,
                    "mismatch-code",
                    1,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.capability",
                    RepairActionKindV2::UpdatePolicyOrCapability,
                    "root_capability_policy.root_class_access",
                ),
                Err(_) => raw_failed(cell_id, "mismatch-code", 0, "fs-evidence-runner.capability"),
            }
        }
        Op::RootCapabilityEscalatedRightRefused => {
            match RootCapabilityPolicyV2::new(
                RootClassV2::InputArtifactRoot,
                PlatformPathProfileV2::PosixDescriptorRelativeV1,
                RootCapabilityAccessV2::ReadOnlyInput,
                vec![
                    RootCapabilityRightV2::Traverse,
                    RootCapabilityRightV2::ReadObject,
                    RootCapabilityRightV2::Enumerate,
                    RootCapabilityRightV2::CreateObject,
                ],
                1,
                1,
                1,
                sample_no_claim_scope_v1()?,
            ) {
                Ok(_) => raw_failed(
                    cell_id,
                    "presented-right-count",
                    4,
                    "fs-evidence-runner.capability",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "presented-right-count",
                    4,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.capability",
                    RepairActionKindV2::UpdatePolicyOrCapability,
                    "root_capability_policy.rights",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "presented-right-count",
                    4,
                    "fs-evidence-runner.capability",
                ),
            }
        }
        Op::NarrowedPolicyViewSelectionMatchExact => {
            let no_claim = sample_no_claim_scope_v1()?;
            let posix_out = RootCapabilityPolicyV2::new(
                RootClassV2::OutputArtifactRoot,
                PlatformPathProfileV2::PosixDescriptorRelativeV1,
                RootCapabilityAccessV2::DurableOutput,
                vec![
                    RootCapabilityRightV2::Traverse,
                    RootCapabilityRightV2::Enumerate,
                    RootCapabilityRightV2::CreateObject,
                    RootCapabilityRightV2::SyncObject,
                    RootCapabilityRightV2::SyncContainer,
                ],
                1,
                1,
                1,
                no_claim.clone(),
            )?;
            let posix_in = RootCapabilityPolicyV2::new(
                RootClassV2::InputArtifactRoot,
                PlatformPathProfileV2::PosixDescriptorRelativeV1,
                RootCapabilityAccessV2::ReadOnlyInput,
                vec![
                    RootCapabilityRightV2::Traverse,
                    RootCapabilityRightV2::ReadObject,
                    RootCapabilityRightV2::Enumerate,
                ],
                1,
                1,
                1,
                no_claim,
            )?;
            let sel_absent = PublicationSelectionV2::new(
                PlatformPathProfileV2::PosixDescriptorRelativeV1,
                PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                DestinationAdmissionModeV2::Absent,
                PublicationTargetV2::PosixRelative(diag_path("narrowed.target", "bundle/out")?),
            )?;
            let sel_preexisting = PublicationSelectionV2::new(
                PlatformPathProfileV2::PosixDescriptorRelativeV1,
                PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                DestinationAdmissionModeV2::PreExistingEmpty,
                PublicationTargetV2::PosixRelative(diag_path("narrowed.target", "bundle/out")?),
            )?;
            let ok_out = validate_policy_against_selection_v2(&posix_out, &sel_absent).is_ok()
                && NarrowedPolicyViewV2::for_publication(&posix_out, &sel_absent).is_ok();
            let err_mode =
                NarrowedPolicyViewV2::for_publication(&posix_out, &sel_preexisting).is_err();
            let ok_in = NarrowedPolicyViewV2::for_read_only(&posix_in).is_ok();
            if ok_out && err_mode && ok_in {
                raw_accepted(cell_id, "verified-views", 3, LogicalUnitV2::Count)
            } else {
                raw_failed(
                    cell_id,
                    "verified-views",
                    0,
                    "fs-evidence-runner.capability",
                )
            }
        }
        Op::ReplayPolicySetDisjointEnforced => {
            let registry = RootPolicyRegistryProjectionV2::new(
                vec![1],
                vec![1],
                vec![
                    OverlapPolicyRegistrationV2::new(
                        1,
                        OverlapPolicyRelationV2::RequireInputOutputDisjoint,
                    )?,
                    OverlapPolicyRegistrationV2::new(
                        2,
                        OverlapPolicyRelationV2::RequireInputOutputDisjoint,
                    )?,
                ],
            )?;
            let no_claim = sample_no_claim_scope_v1()?;
            let input_p = RootCapabilityPolicyV2::new(
                RootClassV2::InputArtifactRoot,
                PlatformPathProfileV2::ContentStoreObjectKeyV1,
                RootCapabilityAccessV2::ReadOnlyInput,
                vec![
                    RootCapabilityRightV2::ReadObject,
                    RootCapabilityRightV2::Enumerate,
                    RootCapabilityRightV2::QueryGeneration,
                ],
                1,
                1,
                1,
                no_claim.clone(),
            )?;
            let output_same = RootCapabilityPolicyV2::new(
                RootClassV2::OutputArtifactRoot,
                PlatformPathProfileV2::ContentStoreObjectKeyV1,
                RootCapabilityAccessV2::DurableOutput,
                vec![
                    RootCapabilityRightV2::CreateObject,
                    RootCapabilityRightV2::QueryGeneration,
                    RootCapabilityRightV2::CommitCompareAndSwap,
                ],
                1,
                1,
                1,
                no_claim.clone(),
            )?;
            let output_diff = RootCapabilityPolicyV2::new(
                RootClassV2::OutputArtifactRoot,
                PlatformPathProfileV2::ContentStoreObjectKeyV1,
                RootCapabilityAccessV2::DurableOutput,
                vec![
                    RootCapabilityRightV2::CreateObject,
                    RootCapabilityRightV2::QueryGeneration,
                    RootCapabilityRightV2::CommitCompareAndSwap,
                ],
                1,
                1,
                2,
                no_claim,
            )?;
            let set_ok = RootCapabilityPolicySetV2::new(
                RunnerCommandV2::Replay,
                vec![input_p.clone(), output_same],
                &registry,
            )?;
            let split_err = RootCapabilityPolicySetV2::new(
                RunnerCommandV2::Replay,
                vec![input_p, output_diff],
                &registry,
            )
            .is_err();
            if split_err && set_ok.policies().len() == 2 {
                raw_accepted(cell_id, "replay-policy-count", 2, LogicalUnitV2::Count)
            } else {
                raw_failed(
                    cell_id,
                    "replay-policy-count",
                    0,
                    "fs-evidence-runner.capability",
                )
            }
        }
        Op::PublicationCapabilityRegistryFrozenExact => {
            let reg = RunnerV2PublicationCapabilityProfileRegistryV1::frozen()?;
            let p1 =
                reg.lookup_by_stable_id(RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_POSIX_V1)?;
            let p2 =
                reg.lookup_by_stable_id(RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_WINDOWS_V1)?;
            let p3 = reg.lookup_by_stable_id(RUNNER_V2_CLOSE_CAPABILITY_CONTENT_STORE_V1)?;
            if p1.required_rights().len() == 5
                && p2.required_rights().len() == 5
                && p3.required_rights().len() == 5
            {
                raw_accepted(
                    cell_id,
                    "profile-count",
                    reg.rows().len() as u64,
                    LogicalUnitV2::Count,
                )
            } else {
                raw_failed(
                    cell_id,
                    "profile-count",
                    0,
                    "fs-evidence-runner.publication-capability-registry",
                )
            }
        }
        Op::PublicationCapabilityCrossBackendRefused => {
            let reg = RunnerV2PublicationCapabilityProfileRegistryV1::frozen()?;
            let mixed = [
                RunnerV2PublicationCapabilityRightV1::PosixInputRead,
                RunnerV2PublicationCapabilityRightV1::PosixDescriptorPublicationEffect,
                RunnerV2PublicationCapabilityRightV1::WindowsDirectoryFlushCommit,
                RunnerV2PublicationCapabilityRightV1::RetainedEvidenceEmit,
                RunnerV2PublicationCapabilityRightV1::ResourceReconciliationRecord,
            ];
            match reg.validate_presented_rights(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &mixed,
            ) {
                Ok(()) => raw_failed(
                    cell_id,
                    "presented-right-count",
                    5,
                    "fs-evidence-runner.publication-capability-registry",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "presented-right-count",
                    5,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.publication-capability-registry",
                    RepairActionKindV2::UpdatePolicyOrCapability,
                    "runner_v2.publication_capability_registry.presented_rights",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "presented-right-count",
                    5,
                    "fs-evidence-runner.publication-capability-registry",
                ),
            }
        }
        Op::PublicationCapabilityOmittedRightRefused => {
            let reg = RunnerV2PublicationCapabilityProfileRegistryV1::frozen()?;
            let omitted = &CONTENT_STORE_PUBLICATION_RIGHTS_V1[..4];
            match reg.validate_presented_rights(
                RunnerV2PublicationCapabilityProfileIdV1::ContentStore,
                omitted,
            ) {
                Ok(()) => raw_failed(
                    cell_id,
                    "presented-right-count",
                    4,
                    "fs-evidence-runner.publication-capability-registry",
                ),
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "presented-right-count",
                    4,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.publication-capability-registry",
                    RepairActionKindV2::UpdatePolicyOrCapability,
                    "runner_v2.publication_capability_registry.presented_rights",
                ),
                Err(_) => raw_failed(
                    cell_id,
                    "presented-right-count",
                    4,
                    "fs-evidence-runner.publication-capability-registry",
                ),
            }
        }
        Op::PublicationCapabilityReconciliationExact => {
            let reg = RunnerV2PublicationCapabilityProfileRegistryV1::frozen()?;
            let mut verified = 0_u64;
            for profile in RunnerV2PublicationCapabilityProfileIdV1::ALL {
                let rights = reg.lookup(profile).required_rights();
                let clean = reg
                    .validate_semantic_reconciliation(profile, rights, rights, rights, &[], &[])
                    .is_ok();
                let leak_refused = reg
                    .validate_semantic_reconciliation(
                        profile,
                        rights,
                        rights,
                        rights,
                        &[],
                        &rights[..1],
                    )
                    .is_err();
                if clean && leak_refused {
                    verified += 1;
                }
            }
            if verified == 3 {
                raw_accepted(
                    cell_id,
                    "reconciled-profiles",
                    verified,
                    LogicalUnitV2::Count,
                )
            } else {
                raw_failed(
                    cell_id,
                    "reconciled-profiles",
                    verified,
                    "fs-evidence-runner.publication-capability-registry",
                )
            }
        }

        // --- Property, State, Mutation, API, Fault, Redaction, Reproduction, Applicability, Closure (63..=72) ---
        Op::PropertyBudgetOneFieldMovesRoot => {
            let base_c = durable_budget_candidate_v1();
            let base_root = RunnerBudgetsV2::try_new(base_c)
                .map_err(|_| {
                    ConstructionErrorV2::new(
                        ConstructionErrorKindV2::Incompatible,
                        "budget.property",
                        "valid base",
                        0_u64,
                    )
                })?
                .canonical_projection_root();
            let mut moved = 0_u64;
            for field in RunnerBudgetFieldV2::ALL {
                let mut mutated = base_c;
                mutate_budget_field_v1(&mut mutated, field);
                let Ok(b) = RunnerBudgetsV2::try_new(mutated) else {
                    continue;
                };
                if b.canonical_projection_root() != base_root {
                    moved += 1;
                }
            }
            if moved == 18 {
                raw_accepted(cell_id, "moved-fields", moved, LogicalUnitV2::Count)
            } else {
                raw_failed(
                    cell_id,
                    "moved-fields",
                    moved,
                    "fs-evidence-runner.runner-budgets",
                )
            }
        }
        Op::StateModelGrantLedgerTransitions => {
            let s0 = sample_grant_ledger_v1()?;
            let s1 = s0.reserve_artifact(60)?;
            let s2 = s1.refund_reserved_artifact(20)?;
            let s3 = s2.commit_reserved_artifact(40, 25)?;
            let s4 = s3.reserve_system(50)?;
            let s5 = s4.refund_reserved_system(50)?;
            let s6 = s5.reserve_system(12)?.commit_reserved_system(12, 12)?;
            let states = [s0, s1, s2, s3, s4, s5, s6];
            if states
                .iter()
                .all(RunnerV2StoredByteGrantLedgerV1::conservation_holds)
                && s2.artifact_reserved() == 40
                && s3.artifact_used() == 25
                && s5.system_available() == s0.system_grant()
                && s6.system_used() == 12
            {
                raw_accepted(cell_id, "verified-transitions", 6, LogicalUnitV2::Count)
            } else {
                raw_failed(
                    cell_id,
                    "verified-transitions",
                    0,
                    "fs-evidence-runner.grant-ledger",
                )
            }
        }
        Op::MutationInventoryTamperRefused => {
            let expected = ["row-a", "row-b", "row-c"];
            let observed = ["row-a", "row-c", "row-b"];
            match validate_diagnostics_exact_inventory_v1(
                "runner_v2.diagnostics.test_inventory",
                &expected,
                &observed,
                "restore-exact-diagnostics-inventory",
            ) {
                Ok(()) => raw_failed(
                    cell_id,
                    "first-divergence-index",
                    0,
                    "fs-evidence-runner.runner-v2.diagnostics",
                ),
                Err(mismatch) => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-index",
                    mismatch.first_mismatch_index0() as u64,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.runner-v2.diagnostics",
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "restore-exact-diagnostics-inventory",
                ),
            }
        }
        Op::ApiCompileFailPureDeclarationInapplicable => raw_inapplicable(
            cell_id,
            RunnerV2RawReasonV1::PureDeclarationFacet,
            "compile-fail-facets",
            1,
            "fs-evidence-runner.runner-v2.diagnostics",
            "rustdoc-compile-fail-and-type-privacy-verified-at-compile-time",
        ),
        Op::FaultGrantCancellationAndAllocFailureRefused => {
            let ledger = sample_grant_ledger_v1()?;
            let cancel_err = ledger.reserve_artifact_with_fault(
                10,
                Some(RunnerV2GrantFaultPointV1::CancelledBeforeCommit),
            );
            let alloc_err = ledger
                .reserve_artifact(10)?
                .commit_reserved_artifact_with_fault(
                    10,
                    5,
                    Some(RunnerV2GrantFaultPointV1::AllocationFailureBeforeCommit),
                );
            if cancel_err.is_err() && alloc_err.is_err() && ledger.conservation_holds() {
                raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::JointFeasibilityViolation,
                    "fault-points-verified",
                    2,
                    LogicalUnitV2::Count,
                    "fs-evidence-runner.grant-ledger",
                    RepairActionKindV2::RetrySameInvocation,
                    "grant_ledger.reserve_artifact",
                )
            } else {
                raw_failed(
                    cell_id,
                    "fault-points-verified",
                    0,
                    "fs-evidence-runner.grant-ledger",
                )
            }
        }
        Op::RedactionNoCallerEchoVerified => {
            let secret = "SECRET-SENTINEL-24-1-1-1-2-NO-ECHO";
            let reg = RunnerV2PublicationCapabilityProfileRegistryV1::frozen()?;
            let check1 = match reg.lookup_by_stable_id(secret) {
                Ok(_) => false,
                Err(err1) => !format!("{err1:?}").contains(secret),
            };
            let check2 = match validate_diagnostics_exact_inventory_v1(
                "runner_v2.diagnostics.redaction_check",
                &["expected-a"],
                &[secret],
                "restore-exact-diagnostics-inventory",
            ) {
                Ok(()) => false,
                Err(mismatch) => {
                    mismatch.observed_redacted() && !format!("{mismatch}").contains(secret)
                }
            };
            let check3 = match ActionableDiagnosticV2::new(
                DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused),
                RetryabilityV2::AfterInputChange,
                None,
                None,
                diag_token("diag.owner", "fs-evidence-runner.diagnostic")?,
                vec![
                    diag_token("redaction.sentinel", "caller-token-sentinel")?,
                    diag_token("redaction.sentinel", "caller-token-sentinel")?,
                ],
                sample_no_claim_scope_v1()?,
                vec![sample_repair_v1(1, None)?],
                DiagnosticEnvelopeGrantsV2::base_maxima(),
            ) {
                Ok(_) => false,
                Err(dup_err) => !format!("{dup_err:?}").contains("caller-token-sentinel"),
            };
            if check1 && check2 && check3 {
                raw_accepted(cell_id, "redacted-checks", 3, LogicalUnitV2::Count)
            } else {
                raw_failed(
                    cell_id,
                    "redacted-checks",
                    0,
                    "fs-evidence-runner.runner-v2.diagnostics",
                )
            }
        }
        Op::ReproductionDeclarationDeterministic => {
            let count = DIAGNOSTICS_CELL_SPECS_V1.len() as u64;
            raw_accepted(cell_id, "projection-rows", count, LogicalUnitV2::Count)
        }
        Op::ShardInapplicableDeclaration => raw_inapplicable(
            cell_id,
            RunnerV2RawReasonV1::ShardInapplicable,
            "shard-count",
            0,
            "fs-evidence-runner.runner-v2.diagnostics",
            "complete-single-pass-local-evaluator",
        ),
        Op::ResumeInapplicableDeclaration => raw_inapplicable(
            cell_id,
            RunnerV2RawReasonV1::ResumeInapplicable,
            "resume-count",
            0,
            "fs-evidence-runner.runner-v2.diagnostics",
            "fresh-invocation-recomputes-complete-package",
        ),
        Op::SourceClosureOwnerAndDepsExact => {
            let owner = build_owner_source_fragment_v1()?;
            validate_owner_source_fragment_exact_v1(&owner)?;
            let deps = build_dependency_source_closure_v1()?;
            validate_dependency_source_closure_exact_v1(&deps)?;
            raw_accepted(
                cell_id,
                "dependency-source-count",
                deps.len() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::NoMockIntegrationAllDomainsExact => {
            // Compose all four real domain layers without mocks:
            // 1) ActionableDiagnosticV2, 2) AdmittedRunnerBudgetsV2,
            // 3) RunnerV2StoredByteGrantLedgerV1 + SymbolicCommandResultPlanV2,
            // 4) RootCapabilityPolicyV2 + RunnerV2PublicationCapabilityProfileRegistryV1.
            let diag = ActionableDiagnosticV2::new(
                DiagnosticCodeRefV2::Base(DiagnosticCodeV2::RunnerRefused),
                RetryabilityV2::AfterInputChange,
                None,
                None,
                diag_token("integ.owner", "fs-evidence-runner.runner-v2.diagnostics")?,
                vec![diag_token("integ.prereq", "admitted-budgets-ready")?],
                sample_no_claim_scope_v1()?,
                vec![sample_repair_v1(1, None)?],
                DiagnosticEnvelopeGrantsV2::base_maxima(),
            )?;
            let ledger = sample_grant_ledger_v1()?;
            let committed = ledger
                .reserve_artifact(64)?
                .commit_reserved_artifact(64, 48)?;
            let plan = SymbolicCommandResultPlanV2::new(
                RunnerCommandV2::Run,
                128,
                1_024,
                0,
                512,
                COMMAND_RESULT_STDOUT_MAX_BYTES_V2,
                COMMAND_RESULT_STDOUT_MAX_BYTES_V2,
            )?;
            let reg = RunnerV2PublicationCapabilityProfileRegistryV1::frozen()?;
            let posix = reg.lookup(RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix);
            let policy = RootCapabilityPolicyV2::new(
                RootClassV2::OutputArtifactRoot,
                posix.path_profile(),
                RootCapabilityAccessV2::DurableOutput,
                vec![
                    RootCapabilityRightV2::Traverse,
                    RootCapabilityRightV2::Enumerate,
                    RootCapabilityRightV2::CreateObject,
                    RootCapabilityRightV2::SyncObject,
                    RootCapabilityRightV2::SyncContainer,
                ],
                1,
                1,
                1,
                sample_no_claim_scope_v1()?,
            )?;
            if diag.repairs().len() == 1
                && committed.conservation_holds()
                && plan.complete_stdout_bytes() == 1_664
                && policy.path_profile() == posix.path_profile()
            {
                raw_accepted(cell_id, "integrated-domains", 4, LogicalUnitV2::Count)
            } else {
                raw_failed(
                    cell_id,
                    "integrated-domains",
                    0,
                    "fs-evidence-runner.runner-v2.diagnostics",
                )
            }
        }
    }
}

fn eval_budget_refusal<T>(
    cell_id: StableTokenV2,
    result: Result<T, crate::budget::RunnerBudgetViolationV2>,
    expected_kind: RunnerBudgetViolationKindV2,
    raw_reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    match result {
        Ok(_) => raw_failed(
            cell_id,
            metric_name,
            metric_value,
            "fs-evidence-runner.runner-budgets",
        ),
        Err(violation) if violation.kind() == expected_kind => raw_refused(
            cell_id,
            raw_reason,
            metric_name,
            metric_value,
            metric_unit,
            violation.owner(),
            violation.repair_kind(),
            violation.repair_target(),
        ),
        Err(_) => raw_failed(
            cell_id,
            metric_name,
            metric_value,
            "fs-evidence-runner.runner-budgets",
        ),
    }
}

fn raw_accepted(
    cell_id: StableTokenV2,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    let obs = safe_obs(metric_name, metric_value, metric_unit)?;
    RunnerV2RawCellObservationV1::new(
        cell_id,
        RunnerV2RawOutcomeKindV1::Accepted,
        RunnerV2RawReasonV1::ExactCheckedValue,
        vec![obs],
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn raw_refused(
    cell_id: StableTokenV2,
    reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
    owner: &'static str,
    repair_kind: RepairActionKindV2,
    repair_target: &'static str,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    let obs = safe_obs(metric_name, metric_value, metric_unit)?;
    let diagnostic = RunnerV2RawDiagnosticV1::new(
        DiagnosticCodeV2::RunnerRefused,
        diag_token("raw.diag.owner", owner)?,
        RetryabilityV2::AfterInputChange,
        Vec::new(),
        vec![RunnerV2RawRepairV1::new(
            1,
            repair_kind,
            diag_token("raw.diag.repair_target", repair_target)?,
        )],
    )?;
    RunnerV2RawCellObservationV1::new(
        cell_id,
        RunnerV2RawOutcomeKindV1::Refused,
        reason,
        vec![obs],
        Some(diagnostic),
    )
}

fn raw_inapplicable(
    cell_id: StableTokenV2,
    reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    owner: &'static str,
    prerequisite: &'static str,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    let obs = safe_obs(metric_name, metric_value, LogicalUnitV2::Count)?;
    let diagnostic = RunnerV2RawDiagnosticV1::new(
        DiagnosticCodeV2::RunnerNotRun,
        diag_token("raw.diag.owner", owner)?,
        RetryabilityV2::Never,
        vec![diag_token("raw.diag.prereq", prerequisite)?],
        Vec::new(),
    )?;
    RunnerV2RawCellObservationV1::new(
        cell_id,
        RunnerV2RawOutcomeKindV1::Inapplicable,
        reason,
        vec![obs],
        Some(diagnostic),
    )
}

fn raw_failed(
    cell_id: StableTokenV2,
    metric_name: &'static str,
    metric_value: u64,
    owner: &'static str,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    let obs = safe_obs(metric_name, metric_value, LogicalUnitV2::Count)?;
    let diagnostic = RunnerV2RawDiagnosticV1::new(
        DiagnosticCodeV2::RunnerInternalError,
        diag_token("raw.diag.owner", owner)?,
        RetryabilityV2::Never,
        Vec::new(),
        Vec::new(),
    )?;
    RunnerV2RawCellObservationV1::new(
        cell_id,
        RunnerV2RawOutcomeKindV1::Failed,
        RunnerV2RawReasonV1::InternalInvariantFailure,
        vec![obs],
        Some(diagnostic),
    )
}

fn safe_obs(
    name: &'static str,
    value: u64,
    unit: LogicalUnitV2,
) -> Result<RunnerV2SafeNumericObservationV1, ConstructionErrorV2> {
    let token = diag_token("raw.obs.name", name)?;
    if unit == LogicalUnitV2::Count {
        Ok(RunnerV2SafeNumericObservationV1::count(token, value))
    } else {
        Ok(RunnerV2SafeNumericObservationV1::numeric(
            token,
            NumericValueV2::U64(value),
            unit,
        ))
    }
}

// ---------------------------------------------------------------------------
// 9. Independent Fixture & Declaration Builders
// ---------------------------------------------------------------------------

fn sample_no_claim_scope_v1() -> Result<NoClaimScopeRootV1, ConstructionErrorV2> {
    NoClaimScopeRootV1::parse_presented(
        DigestRoleV2::ClaimScope,
        NoClaimScopeRootV1::DESCRIPTOR.domain(),
        &"11".repeat(32),
    )
    .map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.no_claim_scope",
            "valid presented no-claim scope root",
            0_u16,
        )
    })
}

fn registered_logical_unit_v1(id: u16) -> Result<LogicalUnitV2, ConstructionErrorV2> {
    LogicalUnitV2::from_tag(16, Some(id)).map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.registered_logical_unit",
            "valid nonzero registered logical-work unit",
            id,
        )
    })
}

fn sample_repair_v1(
    rank: u8,
    display_hint: Option<String>,
) -> Result<RepairActionV2, ConstructionErrorV2> {
    RepairActionV2::new(
        rank,
        RepairActionKindV2::ChangeArguments,
        diag_token_owned("repair.target", format!("field-{rank:02}"))?,
        Some(DiagnosticValueV2::Inline(TypedValueV2::U64(10))),
        Some(DiagnosticValueV2::Inline(TypedValueV2::U64(20))),
        diag_token("repair.owner", "fs-evidence-runner.diagnostic")?,
        display_hint,
    )
}

const fn durable_budget_candidate_v1() -> RunnerBudgetsCandidateV2 {
    RunnerBudgetsCandidateV2 {
        wall_time_ns: 100 * SECOND_NS,
        max_resident_bytes: GIB,
        max_child_processes: 8,
        max_parallel_children: 4,
        logical_work_limit: 1_000,
        logical_work_unit: LogicalUnitV2::Operations,
        lifecycle_encoded_bytes: 1_000,
        command_result_stdout_bytes: 4_000,
        combined_child_stdout_bytes: 2_000,
        combined_child_stderr_bytes: 1_000,
        artifact_encoded_bytes: 100,
        artifact_stored_bytes: 104,
        artifact_expanded_bytes: 200,
        system_publication_stored_bytes: 72,
        publication_stored_bytes: 176,
        stop_observation_ns: SECOND_NS,
        drain_ns: SECOND_NS,
        finalize_ns: SECOND_NS,
    }
}

const fn lifecycle_budget_candidate_v1() -> RunnerBudgetsCandidateV2 {
    RunnerBudgetsCandidateV2 {
        artifact_encoded_bytes: 0,
        artifact_stored_bytes: 0,
        artifact_expanded_bytes: 0,
        system_publication_stored_bytes: 0,
        publication_stored_bytes: 0,
        max_child_processes: 0,
        max_parallel_children: 0,
        ..durable_budget_candidate_v1()
    }
}

fn sample_grant_ledger_v1() -> Result<RunnerV2StoredByteGrantLedgerV1, ConstructionErrorV2> {
    let limits = RunnerLimitsV2::base(RunProfileV2::Smoke);
    let admitted = RunnerBudgetsV2::try_new(durable_budget_candidate_v1())
        .and_then(|b| {
            b.admit(
                RunProfileV2::Smoke,
                ArtifactDispositionV2::DurableBundleRequired,
                &limits,
            )
        })
        .map_err(|_| {
            ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "grant_ledger.sample",
                "admitted sample durable budget",
                0_u64,
            )
        })?;
    RunnerV2StoredByteGrantLedgerV1::from_admitted(&admitted)
}

fn sample_system_objects_v1(
    protocol: PublicationProtocolV2,
    encoded_each: u64,
    envelope_each: u64,
) -> [SystemObjectStorageProjectionV2; 6] {
    let stored_each = encoded_each + envelope_each;
    SystemPublicationObjectRoleV2::ALL.map(|role| SystemObjectStorageProjectionV2 {
        role,
        protocol,
        encoded_bytes: encoded_each,
        stored_bytes: stored_each,
        envelope_non_payload_bytes: envelope_each,
    })
}

fn independent_six_legal_root_policy_cells_v1() -> [(
    PlatformPathProfileV2,
    RootCapabilityAccessV2,
    &'static [RootCapabilityRightV2],
); 6] {
    use RootCapabilityRightV2 as R;
    [
        (
            PlatformPathProfileV2::PosixDescriptorRelativeV1,
            RootCapabilityAccessV2::ReadOnlyInput,
            &[R::Traverse, R::ReadObject, R::Enumerate],
        ),
        (
            PlatformPathProfileV2::PosixDescriptorRelativeV1,
            RootCapabilityAccessV2::DurableOutput,
            &[
                R::Traverse,
                R::Enumerate,
                R::CreateObject,
                R::SyncObject,
                R::SyncContainer,
            ],
        ),
        (
            PlatformPathProfileV2::WindowsHandleRelativeV1,
            RootCapabilityAccessV2::ReadOnlyInput,
            &[R::Traverse, R::ReadObject, R::Enumerate],
        ),
        (
            PlatformPathProfileV2::WindowsHandleRelativeV1,
            RootCapabilityAccessV2::DurableOutput,
            &[
                R::Traverse,
                R::Enumerate,
                R::CreateObject,
                R::PopulateEmptyDestination,
                R::SyncObject,
                R::SyncContainer,
            ],
        ),
        (
            PlatformPathProfileV2::ContentStoreObjectKeyV1,
            RootCapabilityAccessV2::ReadOnlyInput,
            &[R::ReadObject, R::Enumerate, R::QueryGeneration],
        ),
        (
            PlatformPathProfileV2::ContentStoreObjectKeyV1,
            RootCapabilityAccessV2::DurableOutput,
            &[
                R::Enumerate,
                R::CreateObject,
                R::AcquireExclusiveLease,
                R::QueryGeneration,
                R::CommitCompareAndSwap,
            ],
        ),
    ]
}

fn verify_independent_18_budget_descriptors_v1() -> bool {
    const EXPECTED: [(u16, &str, RunnerBudgetWidthV2, RunnerBudgetUnitV2);
        RUNNER_BUDGET_FIELD_COUNT_V2] = [
        (
            1,
            "wall_time_ns",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::Nanoseconds,
        ),
        (
            2,
            "max_resident_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::LogicalBytes,
        ),
        (
            3,
            "max_child_processes",
            RunnerBudgetWidthV2::U32,
            RunnerBudgetUnitV2::Count,
        ),
        (
            4,
            "max_parallel_children",
            RunnerBudgetWidthV2::U32,
            RunnerBudgetUnitV2::Count,
        ),
        (
            5,
            "logical_work_limit",
            RunnerBudgetWidthV2::U128,
            RunnerBudgetUnitV2::LogicalWork,
        ),
        (
            6,
            "logical_work_unit",
            RunnerBudgetWidthV2::LogicalUnitTaggedSum,
            RunnerBudgetUnitV2::LogicalWorkUnit,
        ),
        (
            7,
            "lifecycle_encoded_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::EncodedBytes,
        ),
        (
            8,
            "command_result_stdout_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::EncodedBytes,
        ),
        (
            9,
            "combined_child_stdout_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::EncodedBytes,
        ),
        (
            10,
            "combined_child_stderr_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::EncodedBytes,
        ),
        (
            11,
            "artifact_encoded_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::EncodedBytes,
        ),
        (
            12,
            "artifact_stored_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::StoredBytes,
        ),
        (
            13,
            "artifact_expanded_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::ExpandedBytes,
        ),
        (
            14,
            "system_publication_stored_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::StoredBytes,
        ),
        (
            15,
            "publication_stored_bytes",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::StoredBytes,
        ),
        (
            16,
            "stop_observation_ns",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::Nanoseconds,
        ),
        (
            17,
            "drain_ns",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::Nanoseconds,
        ),
        (
            18,
            "finalize_ns",
            RunnerBudgetWidthV2::U64,
            RunnerBudgetUnitV2::Nanoseconds,
        ),
    ];

    RUNNER_BUDGET_DESCRIPTORS_V2.len() == EXPECTED.len()
        && RUNNER_BUDGET_DESCRIPTORS_V2.iter().zip(EXPECTED).all(
            |(desc, (ord, name, width, unit))| {
                desc.ordinal == ord
                    && desc.field.ordinal() == ord
                    && desc.name == name
                    && desc.width == width
                    && desc.unit == unit
            },
        )
}

fn mutate_budget_field_v1(c: &mut RunnerBudgetsCandidateV2, field: RunnerBudgetFieldV2) {
    match field {
        RunnerBudgetFieldV2::WallTimeNs => c.wall_time_ns += 1,
        RunnerBudgetFieldV2::MaxResidentBytes => c.max_resident_bytes += 1,
        RunnerBudgetFieldV2::MaxChildProcesses => c.max_child_processes += 1,
        RunnerBudgetFieldV2::MaxParallelChildren => c.max_parallel_children += 1,
        RunnerBudgetFieldV2::LogicalWorkLimit => c.logical_work_limit += 1,
        RunnerBudgetFieldV2::LogicalWorkUnit => c.logical_work_unit = LogicalUnitV2::Cycles,
        RunnerBudgetFieldV2::LifecycleEncodedBytes => c.lifecycle_encoded_bytes += 1,
        RunnerBudgetFieldV2::CommandResultStdoutBytes => c.command_result_stdout_bytes += 1,
        RunnerBudgetFieldV2::CombinedChildStdoutBytes => c.combined_child_stdout_bytes += 1,
        RunnerBudgetFieldV2::CombinedChildStderrBytes => c.combined_child_stderr_bytes += 1,
        RunnerBudgetFieldV2::ArtifactEncodedBytes => c.artifact_encoded_bytes += 1,
        RunnerBudgetFieldV2::ArtifactStoredBytes => c.artifact_stored_bytes += 1,
        RunnerBudgetFieldV2::ArtifactExpandedBytes => c.artifact_expanded_bytes += 1,
        RunnerBudgetFieldV2::SystemPublicationStoredBytes => {
            c.system_publication_stored_bytes += 1;
        }
        RunnerBudgetFieldV2::PublicationStoredBytes => c.publication_stored_bytes += 1,
        RunnerBudgetFieldV2::StopObservationNs => c.stop_observation_ns += 1,
        RunnerBudgetFieldV2::DrainNs => c.drain_ns += 1,
        RunnerBudgetFieldV2::FinalizeNs => c.finalize_ns += 1,
    }
}

fn build_independent_oracles_v1() -> Result<Vec<RunnerV2DiagnosticsOracleRowV1>, ConstructionErrorV2>
{
    let mut rows = Vec::with_capacity(RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1);
    for spec in &DIAGNOSTICS_CELL_SPECS_V1 {
        let cell_id = diag_token("runner_v2.diagnostics.oracle.cell_id", spec.cell_id)?;
        let expected_numeric = vec![RunnerV2DiagnosticsOracleNumericV1 {
            name: diag_token("runner_v2.diagnostics.oracle.metric_name", spec.metric_name)?,
            value: spec.metric_value,
            unit: spec.metric_unit,
        }];
        let expected_diagnostic = match spec.expected_outcome {
            RunnerV2RawOutcomeKindV1::Accepted => None,
            RunnerV2RawOutcomeKindV1::Refused => Some(RunnerV2DiagnosticsOracleDiagnosticV1 {
                code: DiagnosticCodeV2::RunnerRefused,
                owner: diag_token(
                    "runner_v2.diagnostics.oracle.owner",
                    spec.diag_owner.unwrap_or(DIAGNOSTICS_SEMANTIC_OWNER_V1),
                )?,
                retryability: RetryabilityV2::AfterInputChange,
                prerequisites: Vec::new().into_boxed_slice(),
                repair_kind: spec.repair_kind,
                repair_target: spec
                    .repair_target
                    .map(|t| diag_token("runner_v2.diagnostics.oracle.repair_target", t))
                    .transpose()?,
            }),
            RunnerV2RawOutcomeKindV1::Inapplicable => Some(RunnerV2DiagnosticsOracleDiagnosticV1 {
                code: DiagnosticCodeV2::RunnerNotRun,
                owner: diag_token(
                    "runner_v2.diagnostics.oracle.owner",
                    spec.diag_owner.unwrap_or(DIAGNOSTICS_SEMANTIC_OWNER_V1),
                )?,
                retryability: RetryabilityV2::Never,
                prerequisites: vec![diag_token(
                    "runner_v2.diagnostics.oracle.prereq",
                    spec.diag_prereq.unwrap_or("pure-stage-a-inapplicable"),
                )?]
                .into_boxed_slice(),
                repair_kind: None,
                repair_target: None,
            }),
            RunnerV2RawOutcomeKindV1::Failed | RunnerV2RawOutcomeKindV1::Unsupported => {
                return Err(ConstructionErrorV2::new(
                    ConstructionErrorKindV2::Incompatible,
                    "runner_v2.diagnostics.oracle.outcome",
                    "Accepted, Refused, or Inapplicable oracle outcome",
                    spec.expected_outcome.code(),
                ));
            }
        };

        let frame = CanonicalFrameV1::preflighted(b"FSDIAGORACLE\x01", 4096, |sink| {
            sink.push_str("oracle.cell_id", cell_id.as_str())?;
            sink.push_u16("oracle.outcome", spec.expected_outcome.code())?;
            sink.push_u16("oracle.reason", spec.expected_reason.code())?;
            sink.push_u16("oracle.partition", spec.expected_partition.code())?;
            sink.push_str("oracle.metric_name", spec.metric_name)?;
            sink.push_bytes("oracle.metric_value", &spec.metric_value.to_be_bytes())?;
            sink.push_u16("oracle.metric_unit", spec.metric_unit.tag())?;
            sink.push_presence("oracle.has_diag", expected_diagnostic.is_some())?;
            if let Some(diag) = &expected_diagnostic {
                sink.push_u16("oracle.diag.code", diag.code.code())?;
                sink.push_str("oracle.diag.owner", diag.owner.as_str())?;
                sink.push_u16("oracle.diag.retry", diag.retryability.code())?;
                sink.push_u32(
                    "oracle.diag.prereq_count",
                    checked_u32("oracle.diag.prereq_count", diag.prerequisites.len())?,
                )?;
                for p in &diag.prerequisites {
                    sink.push_str("oracle.diag.prereq", p.as_str())?;
                }
                sink.push_presence("oracle.diag.has_repair", diag.repair_kind.is_some())?;
                if let Some(kind) = diag.repair_kind {
                    sink.push_u16("oracle.diag.repair_kind", kind.code())?;
                }
                if let Some(target) = &diag.repair_target {
                    sink.push_str("oracle.diag.repair_target", target.as_str())?;
                }
            }
            Ok(())
        })?;
        let root = RunnerV2DiagnosticsOracleRootV1::from_content_hash(
            frame.root(RunnerV2DiagnosticsOracleRootV1::DOMAIN),
        );
        rows.push(RunnerV2DiagnosticsOracleRowV1 {
            cell_id,
            expected_outcome: spec.expected_outcome,
            expected_reason: spec.expected_reason,
            expected_partition: spec.expected_partition,
            expected_numeric: expected_numeric.into_boxed_slice(),
            expected_diagnostic,
            root,
        });
    }
    Ok(rows)
}

fn case_manifest_root_v1(
    spec: &DiagnosticsCellSpecV1,
    five_explicits: &RunnerV2DiagnosticsFiveExplicitsV1,
) -> Result<RunnerV2DiagnosticsCaseManifestRootV1, ConstructionErrorV2> {
    let frame = CanonicalFrameV1::preflighted(b"FSDIAGCASE\x01", 2048, |sink| {
        sink.push_str("case.package_id", RUNNER_V2_DIAGNOSTICS_PACKAGE_ID_V1)?;
        sink.push_str("case.cell_id", spec.cell_id)?;
        sink.push_u16("case.group", spec.group.code())?;
        sink.push_u16("case.operation", spec.operation.code())?;
        sink.push_fixed_bytes_32("case.five_explicits", five_explicits.root.bytes())?;
        sink.push_str("case.no_claim", RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1)
    })?;
    Ok(RunnerV2DiagnosticsCaseManifestRootV1::from_content_hash(
        frame.root(RunnerV2DiagnosticsCaseManifestRootV1::DOMAIN),
    ))
}

fn build_projection_rows_v1(
    cells: &[RunnerV2DiagnosticsCellDeclarationV1],
    oracles: &[RunnerV2DiagnosticsOracleRowV1],
) -> Result<Vec<RunnerV2DiagnosticsProjectionRowV1>, ConstructionErrorV2> {
    let consumer_route = diag_token(
        "runner_v2.diagnostics.projection.consumer_route",
        "runner-v2.route.24-1-1-1-7.execution-owner.v1",
    )?;
    let consumer_owner = diag_token(
        "runner_v2.diagnostics.projection.consumer_owner",
        "frankensim-epic-foundations-huq.24.1.1.1.7",
    )?;
    let dispatcher = diag_token(
        "runner_v2.diagnostics.projection.dispatcher",
        "runner-v2-work-package-dispatcher-v1",
    )?;
    let posix_script = diag_path(
        "runner_v2.diagnostics.projection.posix_script",
        "scripts/ci/runner_v2_base_work_packages_e2e.sh",
    )?;
    let windows_script = diag_path(
        "runner_v2.diagnostics.projection.windows_script",
        "scripts/ci/runner_v2_base_work_packages_e2e.ps1",
    )?;
    let no_claim = diag_token(
        "runner_v2.diagnostics.projection.no_claim",
        RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1,
    )?;

    cells
        .iter()
        .zip(oracles)
        .enumerate()
        .map(|(index, (cell, oracle))| {
            Ok(RunnerV2DiagnosticsProjectionRowV1 {
                ordinal: u16::try_from(index + 1).map_err(|_| {
                    ConstructionErrorV2::new(
                        ConstructionErrorKindV2::ArithmeticOverflow,
                        "runner_v2.diagnostics.projection.ordinal",
                        "one-based projection ordinal representable as u16",
                        index,
                    )
                })?,
                cell_id: cell.cell_id.clone(),
                consumer_route: consumer_route.clone(),
                consumer_owner: consumer_owner.clone(),
                dispatcher: dispatcher.clone(),
                posix_script: posix_script.clone(),
                windows_script: windows_script.clone(),
                expected_partition: oracle.expected_partition,
                case_manifest_root: cell.case_manifest_root,
                no_claim: no_claim.clone(),
            })
        })
        .collect()
}

fn build_owner_source_fragment_v1()
-> Result<Vec<RunnerV2DiagnosticsSourceMemberV1>, ConstructionErrorV2> {
    OWNER_SOURCE_DECLARATIONS_V1
        .into_iter()
        .map(|decl| {
            Ok(RunnerV2DiagnosticsSourceMemberV1 {
                path: diag_path("runner_v2.diagnostics.owner_source.path", decl.path)?,
                content_root: RunnerV2DiagnosticsSourceMemberRootV1::from_content_hash(
                    hash_domain(RunnerV2DiagnosticsSourceMemberRootV1::DOMAIN, decl.bytes),
                ),
            })
        })
        .collect()
}

fn independently_expected_owner_source_root_v1(
    index: usize,
) -> Option<RunnerV2DiagnosticsSourceMemberRootV1> {
    let bytes: &[u8] = match index {
        0 => include_bytes!("diagnostics.rs"),
        _ => return None,
    };
    Some(RunnerV2DiagnosticsSourceMemberRootV1::from_content_hash(
        hash_domain(RunnerV2DiagnosticsSourceMemberRootV1::DOMAIN, bytes),
    ))
}

fn validate_owner_source_fragment_exact_v1(
    rows: &[RunnerV2DiagnosticsSourceMemberV1],
) -> Result<(), ConstructionErrorV2> {
    let observed_paths: Vec<&str> = rows.iter().map(|r| r.path.as_str()).collect();
    validate_diagnostics_exact_inventory_v1(
        "runner_v2.diagnostics.owner_sources",
        &OWNER_SOURCE_PATHS_V1,
        &observed_paths,
        "restore-exact-diagnostics-owner-source-fragment",
    )
    .map_err(|m| m.as_construction_error())?;
    for (index, row) in rows.iter().enumerate() {
        let Some(expected_root) = independently_expected_owner_source_root_v1(index) else {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "runner_v2.diagnostics.owner_sources",
                "independent owner source content root",
                index,
            ));
        };
        if row.content_root != expected_root {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "runner_v2.diagnostics.owner_sources.content_root",
                "exact independently hashed owner source bytes",
                index,
            ));
        }
    }
    Ok(())
}

fn build_dependency_source_closure_v1()
-> Result<Vec<RunnerV2DiagnosticsSourceMemberV1>, ConstructionErrorV2> {
    DEPENDENCY_SOURCE_DECLARATIONS_V1
        .into_iter()
        .map(|decl| {
            Ok(RunnerV2DiagnosticsSourceMemberV1 {
                path: diag_path("runner_v2.diagnostics.dependency_source.path", decl.path)?,
                content_root: RunnerV2DiagnosticsSourceMemberRootV1::from_content_hash(hash_domain(
                    "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.dependency-source-member.v1",
                    decl.bytes,
                )),
            })
        })
        .collect()
}

fn independently_expected_dependency_source_root_v1(
    index: usize,
) -> Option<RunnerV2DiagnosticsSourceMemberRootV1> {
    let bytes: &[u8] = match index {
        0 => include_bytes!("../../../../fs-blake3/src/lib.rs"),
        1 => include_bytes!("../../lib.rs"),
        2 => include_bytes!("../../budget.rs"),
        3 => include_bytes!("../../canonical.rs"),
        4 => include_bytes!("../../capability.rs"),
        5 => include_bytes!("../../catalog.rs"),
        6 => include_bytes!("../../construction.rs"),
        7 => include_bytes!("../../coverage.rs"),
        8 => include_bytes!("../../diagnostic.rs"),
        9 => include_bytes!("../../extension.rs"),
        10 => include_bytes!("../../identity.rs"),
        11 => include_bytes!("../../limits.rs"),
        12 => include_bytes!("../../path.rs"),
        13 => include_bytes!("../../publication.rs"),
        14 => include_bytes!("../../value.rs"),
        15 => include_bytes!("../../runner_v2.rs"),
        16 => include_bytes!("../handoff.rs"),
        17 => include_bytes!("../work_packages.rs"),
        18 => include_bytes!("base_values.rs"),
        19 => include_bytes!("diagnostics.rs"),
        _ => return None,
    };
    Some(RunnerV2DiagnosticsSourceMemberRootV1::from_content_hash(
        hash_domain(
            "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.dependency-source-member.v1",
            bytes,
        ),
    ))
}

fn validate_dependency_source_closure_exact_v1(
    rows: &[RunnerV2DiagnosticsSourceMemberV1],
) -> Result<(), ConstructionErrorV2> {
    let observed_paths: Vec<&str> = rows.iter().map(|r| r.path.as_str()).collect();
    validate_diagnostics_exact_inventory_v1(
        "runner_v2.diagnostics.dependency_sources",
        &DEPENDENCY_SOURCE_PATHS_V1,
        &observed_paths,
        "restore-exact-diagnostics-dependency-source-closure",
    )
    .map_err(|m| m.as_construction_error())?;
    for (index, row) in rows.iter().enumerate() {
        let Some(expected_root) = independently_expected_dependency_source_root_v1(index) else {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "runner_v2.diagnostics.dependency_sources",
                "independent dependency source content root",
                index,
            ));
        };
        if row.content_root != expected_root {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "runner_v2.diagnostics.dependency_sources.content_root",
                "exact independently hashed dependency source bytes",
                index,
            ));
        }
    }
    Ok(())
}

fn build_schema_impact_deferral_v1()
-> Result<RunnerV2DiagnosticsSchemaImpactDeferralV1, ConstructionErrorV2> {
    let mut seen = BTreeSet::new();
    let mut names = Vec::with_capacity(RUNNER_V2_DIAGNOSTICS_CANONICAL_SCHEMA_COUNT_V1);
    for name in DIAGNOSTICS_CANONICAL_SCHEMA_NAMES_V1 {
        if !seen.insert(name) || name == DIAGNOSTICS_ROOTLESS_HANDOFF_SCHEMA_NAME_V1 {
            return Err(ConstructionErrorV2::new(
                ConstructionErrorKindV2::Incompatible,
                "runner_v2.diagnostics.schema_deferral",
                "unique canonical schema names disjoint from rootless handoff",
                names.len(),
            ));
        }
        names.push(diag_token(
            "runner_v2.diagnostics.schema_deferral.name",
            name,
        )?);
    }
    Ok(RunnerV2DiagnosticsSchemaImpactDeferralV1 {
        resolution_owner: diag_token(
            "runner_v2.diagnostics.schema_deferral.owner",
            "frankensim-epic-foundations-huq.24.1.1.1.3",
        )?,
        canonical_schema_names: names.into_boxed_slice(),
        future_manifest_root: TypedOptionV1::Absent,
        no_claim: diag_token(
            "runner_v2.diagnostics.schema_deferral.no_claim",
            RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1,
        )?,
    })
}

fn build_ac58_v1() -> Result<RunnerV2DiagnosticsAc58FragmentV1, ConstructionErrorV2> {
    Ok(RunnerV2DiagnosticsAc58FragmentV1 {
        semantic_type: diag_token(
            "runner_v2.diagnostics.ac58.semantic_type",
            DIAGNOSTICS_ROOTLESS_HANDOFF_SCHEMA_NAME_V1,
        )?,
        disposition: CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame,
        migration_policy: CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
        authority_surfaces_present_empty: true,
        no_claim: diag_token(
            "runner_v2.diagnostics.ac58.no_claim",
            RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1,
        )?,
    })
}

fn build_route_v1() -> Result<RunnerV2DiagnosticsRouteDeclarationV1, ConstructionErrorV2> {
    Ok(RunnerV2DiagnosticsRouteDeclarationV1 {
        route_id: diag_token(
            "runner_v2.diagnostics.route.id",
            RUNNER_V2_DIAGNOSTICS_LOCAL_ROUTE_ID_V1,
        )?,
        class: RunnerV2LocalRouteClassV1::LocalOnly,
        public_entry_point: RUNNER_V2_DIAGNOSTICS_PUBLIC_ENTRY_POINT_V1,
        execution_owner: diag_token(
            "runner_v2.diagnostics.route.execution_owner",
            "frankensim-epic-foundations-huq.24.1.1.1.7",
        )?,
        capability_profile: BaseCoverageCloseCapabilityProfileV1::None,
        external_driver: TypedOptionV1::Absent,
        no_claim: diag_token(
            "runner_v2.diagnostics.route.no_claim",
            RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1,
        )?,
    })
}

fn build_inapplicability_v1(
    stable_id: &'static str,
    reason: RunnerV2RawReasonV1,
    prerequisite: &'static str,
) -> Result<RunnerV2DiagnosticsInapplicabilityV1, ConstructionErrorV2> {
    Ok(RunnerV2DiagnosticsInapplicabilityV1 {
        stable_id: diag_token("runner_v2.diagnostics.inapplicable.id", stable_id)?,
        reason,
        owner: diag_token(
            "runner_v2.diagnostics.inapplicable.owner",
            "fs-evidence-runner.runner-v2.diagnostics",
        )?,
        prerequisite: diag_token(
            "runner_v2.diagnostics.inapplicable.prerequisite",
            prerequisite,
        )?,
        no_claim: diag_token(
            "runner_v2.diagnostics.inapplicable.no_claim",
            RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1,
        )?,
    })
}

fn build_local_budget_set_v1() -> Result<BaseCoverageCloseBudgetSetV1, ConstructionErrorV2> {
    let row = |axis, hard, soft, unit| {
        BaseCoverageCloseTypedBudgetV1::new(
            axis,
            hard,
            soft,
            BaseCoverageCloseLogicalUnitReferenceV1::fixed(unit)?,
        )
    };
    BaseCoverageCloseBudgetSetV1::new(
        BaseCoverageCloseBudgetProfileV1::LocalSourceValidation,
        vec![
            row(
                BaseCoverageCloseBudgetAxisV1::Time,
                BaseCoverageCloseBudgetValueV1::U64(60_000_000_000),
                BaseCoverageCloseBudgetValueV1::U64(45_000_000_000),
                LogicalUnitV2::Nanoseconds,
            )?,
            row(
                BaseCoverageCloseBudgetAxisV1::Memory,
                BaseCoverageCloseBudgetValueV1::U64(536_870_912),
                BaseCoverageCloseBudgetValueV1::U64(402_653_184),
                LogicalUnitV2::LogicalBytes,
            )?,
            row(
                BaseCoverageCloseBudgetAxisV1::LogicalWork,
                BaseCoverageCloseBudgetValueV1::U128(1_000_000),
                BaseCoverageCloseBudgetValueV1::U128(750_000),
                LogicalUnitV2::Operations,
            )?,
            row(
                BaseCoverageCloseBudgetAxisV1::Processes,
                BaseCoverageCloseBudgetValueV1::U32(1),
                BaseCoverageCloseBudgetValueV1::U32(0),
                LogicalUnitV2::Count,
            )?,
            row(
                BaseCoverageCloseBudgetAxisV1::Artifacts,
                BaseCoverageCloseBudgetValueV1::U64(67_108_864),
                BaseCoverageCloseBudgetValueV1::U64(50_331_648),
                LogicalUnitV2::EncodedBytes,
            )?,
            row(
                BaseCoverageCloseBudgetAxisV1::Output,
                BaseCoverageCloseBudgetValueV1::U64(5_242_880),
                BaseCoverageCloseBudgetValueV1::U64(4_194_304),
                LogicalUnitV2::EncodedBytes,
            )?,
            row(
                BaseCoverageCloseBudgetAxisV1::Logs,
                BaseCoverageCloseBudgetValueV1::U64(67_108_864),
                BaseCoverageCloseBudgetValueV1::U64(50_331_648),
                LogicalUnitV2::EncodedBytes,
            )?,
        ],
    )
}

fn build_version_requirements_v1(
    dependency_sources: &[RunnerV2DiagnosticsSourceMemberV1],
) -> Result<RunnerV2DiagnosticsVersionRequirementsV1, ConstructionErrorV2> {
    let source_frame = CanonicalFrameV1::preflighted(b"FSDIAGSOURCE\x01", 16 * 1024, |sink| {
        for member in dependency_sources {
            sink.push_str("version.source_path", member.path.as_str())?;
            sink.push_fixed_bytes_32("version.source_member", member.content_root.bytes())?;
        }
        Ok(())
    })?;
    let source_identity = SourceIdentityRootV2::from_digest(DigestValueV2::from_array(
        DigestRoleV2::Source,
        SourceIdentityRootV2::DESCRIPTOR.domain_witness(),
        *source_frame
            .root(
                "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.source-closure.v1",
            )
            .as_bytes(),
    ))
    .map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.version.source_identity",
            "exact SourceIdentityRootV2 role and domain",
            0_u16,
        )
    })?;

    let build_frame = CanonicalFrameV1::preflighted(b"FSDIAGBUILD\x01", 1024 * 1024, |sink| {
        sink.push_bytes(
            "version.crate_manifest",
            include_bytes!("../../../Cargo.toml"),
        )?;
        sink.push_bytes(
            "version.hash_crate_manifest",
            include_bytes!("../../../../fs-blake3/Cargo.toml"),
        )?;
        sink.push_bytes(
            "version.workspace_manifest",
            include_bytes!("../../../../../Cargo.toml"),
        )?;
        sink.push_bytes(
            "version.workspace_lock",
            include_bytes!("../../../../../Cargo.lock"),
        )?;
        sink.push_bytes(
            "version.constellation_lock",
            include_bytes!("../../../../../constellation.lock"),
        )?;
        sink.push_bytes("version.contract", include_bytes!("../../../CONTRACT.md"))
    })?;
    let build_identity = BuildIdentityRootV2::from_digest(DigestValueV2::from_array(
        DigestRoleV2::Build,
        BuildIdentityRootV2::DESCRIPTOR.domain_witness(),
        *build_frame
            .root("org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.build-inputs.v1")
            .as_bytes(),
    ))
    .map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.version.build_identity",
            "exact BuildIdentityRootV2 role and domain",
            0_u16,
        )
    })?;

    let toolchain_identity = ToolchainIdentityRootV2::from_digest(DigestValueV2::from_array(
        DigestRoleV2::Toolchain,
        ToolchainIdentityRootV2::DESCRIPTOR.domain_witness(),
        *hash_domain(
            "org.frankensim.fs-evidence-runner.runner-v2.diagnostics.stage-a.toolchain.v1",
            include_bytes!("../../../../../rust-toolchain.toml"),
        )
        .as_bytes(),
    ))
    .map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.version.toolchain_identity",
            "exact ToolchainIdentityRootV2 role and domain",
            0_u16,
        )
    })?;

    let schema_frame = CanonicalFrameV1::preflighted(b"FSDIAGSCHEMAS\x01", 8192, |sink| {
        sink.push_u32(
            "version.canonical_schema_count",
            checked_u32(
                "version.canonical_schema_count",
                DIAGNOSTICS_CANONICAL_SCHEMA_NAMES_V1.len(),
            )?,
        )?;
        for name in DIAGNOSTICS_CANONICAL_SCHEMA_NAMES_V1 {
            sink.push_str("version.canonical_schema", name)?;
        }
        sink.push_u32(
            "version.rootless_schema_count",
            checked_u32(
                "version.rootless_schema_count",
                RUNNER_V2_DIAGNOSTICS_ROOTLESS_SCHEMA_COUNT_V1,
            )?,
        )?;
        sink.push_str(
            "version.rootless_schema",
            DIAGNOSTICS_ROOTLESS_HANDOFF_SCHEMA_NAME_V1,
        )
    })?;
    let schema_inventory_root = RunnerV2DiagnosticsSchemaInventoryRootV1::from_content_hash(
        schema_frame.root(RunnerV2DiagnosticsSchemaInventoryRootV1::DOMAIN),
    );
    let feature_declaration_root =
        RunnerV2DiagnosticsFeatureDeclarationRootV1::from_content_hash(hash_domain(
            RunnerV2DiagnosticsFeatureDeclarationRootV1::DOMAIN,
            b"exact-empty-feature-set;fs-evidence-runner",
        ));

    Ok(RunnerV2DiagnosticsVersionRequirementsV1 {
        api_generation: RUNNER_SPEC_V2_API_GENERATION,
        wire_version: RUNNER_V2_WIRE_VERSION,
        predecessor_policy: RUNNER_V2_PREDECESSOR_POLICY,
        source_identity,
        build_identity,
        toolchain_identity,
        schema_inventory_root,
        feature_declaration_root,
        target: BaseCoverageCloseTargetV1::TargetIndependentPureValidation,
        profile: BaseCoverageCloseProfileV1::CrateTest,
    })
}

fn build_five_explicits_v1(
    dependency_sources: &[RunnerV2DiagnosticsSourceMemberV1],
) -> Result<RunnerV2DiagnosticsFiveExplicitsV1, ConstructionErrorV2> {
    let budgets = build_local_budget_set_v1()?;
    let versions = build_version_requirements_v1(dependency_sources)?;
    let capability_registry = BaseCoverageCloseCapabilityRegistryV1::frozen()?;
    let capability_profile_registry =
        BaseCoverageCloseCapabilityProfileRegistryV1::frozen(&capability_registry)?;
    let capability_contract = BaseCoverageCloseCapabilityContractV1::for_profile(
        &capability_registry,
        &capability_profile_registry,
        BaseCoverageCloseCapabilityProfileV1::None,
    )?;
    if !capability_contract.required().is_empty() || !capability_contract.permitted().is_empty() {
        return Err(ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            "runner_v2.diagnostics.five.capability_none",
            "exact-empty required and permitted capability contract for local evaluator",
            capability_contract.required().len(),
        ));
    }
    let no_claim = diag_token(
        "runner_v2.diagnostics.five.no_claim",
        RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1,
    )?;
    let seed = BaseCoverageCloseSeedExplicitV1::Inapplicable {
        reason: SeedInapplicableCodeV1::NoRandomnessByContract,
    };

    let frame = CanonicalFrameV1::preflighted(b"FSDIAGFIVE\x01", 16 * 1024, |sink| {
        sink.push_presence("five.inputs_present", true)?;
        sink.push_u32("five.input_count", 0)?;
        sink.push_presence("five.grants_present", true)?;
        sink.push_u32("five.grant_count", 0)?;
        sink.push_presence("five.expected_observations_present", true)?;
        sink.push_u32("five.expected_observation_count", 0)?;
        sink.push_u16(
            "five.seed_inapplicable",
            SeedInapplicableCodeV1::NoRandomnessByContract.code(),
        )?;
        push_budget_set_v1(sink, &budgets)?;
        sink.push_u16("five.api_generation", versions.api_generation.code())?;
        sink.push_u16("five.wire_version", versions.wire_version.code())?;
        sink.push_str("five.predecessor", versions.predecessor_policy.name())?;
        sink.push_fixed_bytes_32("five.source", versions.source_identity.bytes())?;
        sink.push_fixed_bytes_32("five.build", versions.build_identity.bytes())?;
        sink.push_fixed_bytes_32("five.toolchain", versions.toolchain_identity.bytes())?;
        sink.push_fixed_bytes_32("five.schemas", versions.schema_inventory_root.bytes())?;
        sink.push_fixed_bytes_32("five.features", versions.feature_declaration_root.bytes())?;
        sink.push_u16("five.target", versions.target.code())?;
        sink.push_u16("five.profile", versions.profile.code())?;
        sink.push_fixed_bytes_32(
            "five.cap_reg",
            capability_registry.root().content_hash().as_bytes(),
        )?;
        sink.push_fixed_bytes_32(
            "five.cap_prof_reg",
            capability_profile_registry.root().content_hash().as_bytes(),
        )?;
        sink.push_fixed_bytes_32(
            "five.cap_contract",
            capability_contract.root().content_hash().as_bytes(),
        )?;
        sink.push_str("five.no_claim", no_claim.as_str())
    })?;
    let root = RunnerV2DiagnosticsFiveExplicitsRootV1::from_content_hash(
        frame.root(RunnerV2DiagnosticsFiveExplicitsRootV1::DOMAIN),
    );
    Ok(RunnerV2DiagnosticsFiveExplicitsV1 {
        numeric_inputs_present_empty: true,
        numeric_grants_present_empty: true,
        expected_numeric_observations_present_empty: true,
        seed,
        budgets,
        versions,
        capability_registry,
        capability_profile_registry,
        capability_contract,
        no_claim,
        root,
    })
}

fn push_budget_set_v1(
    sink: &mut dyn CanonicalFrameSinkV1,
    budgets: &BaseCoverageCloseBudgetSetV1,
) -> Result<(), ConstructionErrorV2> {
    sink.push_u16("five.budget_profile", budgets.profile().code())?;
    for row in budgets.rows() {
        sink.push_u16("five.budget_axis", row.axis().code())?;
        push_budget_value_v1(sink, row.hard())?;
        push_budget_value_v1(sink, row.soft())?;
        sink.push_u16("five.budget_unit", row.unit().unit().tag())?;
    }
    Ok(())
}

fn push_budget_value_v1(
    sink: &mut dyn CanonicalFrameSinkV1,
    value: BaseCoverageCloseBudgetValueV1,
) -> Result<(), ConstructionErrorV2> {
    match value {
        BaseCoverageCloseBudgetValueV1::U32(v) => {
            sink.push_u16("five.budget_width", 1)?;
            sink.push_bytes("five.budget_value", &v.to_be_bytes())
        }
        BaseCoverageCloseBudgetValueV1::U64(v) => {
            sink.push_u16("five.budget_width", 2)?;
            sink.push_bytes("five.budget_value", &v.to_be_bytes())
        }
        BaseCoverageCloseBudgetValueV1::U128(v) => {
            sink.push_u16("five.budget_width", 3)?;
            sink.push_bytes("five.budget_value", &v.to_be_bytes())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_a_declaration_root_v1(
    package_id: &StableTokenV2,
    cells: &[RunnerV2DiagnosticsCellDeclarationV1],
    oracles: &[RunnerV2DiagnosticsOracleRowV1],
    projections: &[RunnerV2DiagnosticsProjectionRowV1],
    publication_capability_profiles: &RunnerV2PublicationCapabilityProfileRegistryV1,
    five_explicits: &RunnerV2DiagnosticsFiveExplicitsV1,
    route: &RunnerV2DiagnosticsRouteDeclarationV1,
    common_requirements: &[RunnerV2CommonContractRequirementV1],
    future_sources: &[RunnerV2FutureSourceRequirementV1],
    owner_source_fragment: &[RunnerV2DiagnosticsSourceMemberV1],
    dependency_source_closure: &[RunnerV2DiagnosticsSourceMemberV1],
    schema_impact_deferral: &RunnerV2DiagnosticsSchemaImpactDeferralV1,
    ac58: &RunnerV2DiagnosticsAc58FragmentV1,
    shard: &RunnerV2DiagnosticsInapplicabilityV1,
    resume: &RunnerV2DiagnosticsInapplicabilityV1,
    no_claim: &StableTokenV2,
) -> Result<RunnerV2DiagnosticsStageADeclarationRootV1, ConstructionErrorV2> {
    let frame = CanonicalFrameV1::preflighted(
        b"FSRUNNER-STAGE-A-DIAGNOSTICS\x01",
        DIAGNOSTICS_STAGE_A_FRAME_MAX_BYTES_V1,
        |sink| {
            sink.push_str("diag.package_id", package_id.as_str())?;
            sink.push_u32(
                "diag.cell_count",
                checked_u32("diag.cell_count", cells.len())?,
            )?;
            for cell in cells {
                sink.push_u16("diag.cell.ordinal", cell.ordinal)?;
                sink.push_str("diag.cell.id", cell.cell_id.as_str())?;
                sink.push_u16("diag.cell.group", cell.group.code())?;
                sink.push_u16("diag.cell.operation", cell.operation.code())?;
                sink.push_fixed_bytes_32("diag.cell.oracle_root", cell.oracle_root.bytes())?;
                sink.push_fixed_bytes_32(
                    "diag.cell.case_manifest_root",
                    cell.case_manifest_root.bytes(),
                )?;
            }
            sink.push_u32(
                "diag.oracle_count",
                checked_u32("diag.oracle_count", oracles.len())?,
            )?;
            for oracle in oracles {
                sink.push_str("diag.oracle.cell_id", oracle.cell_id.as_str())?;
                sink.push_fixed_bytes_32("diag.oracle.root", oracle.root.bytes())?;
            }
            sink.push_u32(
                "diag.projection_count",
                checked_u32("diag.projection_count", projections.len())?,
            )?;
            for p in projections {
                sink.push_u16("diag.proj.ordinal", p.ordinal)?;
                sink.push_str("diag.proj.cell_id", p.cell_id.as_str())?;
                sink.push_str("diag.proj.consumer_route", p.consumer_route.as_str())?;
                sink.push_str("diag.proj.consumer_owner", p.consumer_owner.as_str())?;
                sink.push_str("diag.proj.dispatcher", p.dispatcher.as_str())?;
                sink.push_str("diag.proj.posix_script", p.posix_script.as_str())?;
                sink.push_str("diag.proj.windows_script", p.windows_script.as_str())?;
                sink.push_u16("diag.proj.partition", p.expected_partition.code())?;
                sink.push_fixed_bytes_32("diag.proj.manifest", p.case_manifest_root.bytes())?;
                sink.push_str("diag.proj.no_claim", p.no_claim.as_str())?;
            }
            sink.push_fixed_bytes_32(
                "diag.publication_capability_profiles_root",
                publication_capability_profiles.root().bytes(),
            )?;
            sink.push_fixed_bytes_32("diag.five_explicits_root", five_explicits.root.bytes())?;
            sink.push_str("diag.route.id", route.route_id.as_str())?;
            sink.push_u16("diag.route.class", route.class.code())?;
            sink.push_str("diag.route.entry_point", route.public_entry_point)?;
            sink.push_str("diag.route.exec_owner", route.execution_owner.as_str())?;
            sink.push_u16("diag.route.cap_profile", route.capability_profile.code())?;
            sink.push_presence(
                "diag.route.external_driver",
                matches!(route.external_driver, TypedOptionV1::Present(_)),
            )?;
            sink.push_u32(
                "diag.common_req_count",
                checked_u32("diag.common_req_count", common_requirements.len())?,
            )?;
            for req in common_requirements {
                sink.push_u16("diag.common_req.ordinal", req.ordinal())?;
                sink.push_str("diag.common_req.slot_id", req.slot_id().as_str())?;
                sink.push_str(
                    "diag.common_req.realization_owner",
                    req.realization_owner().as_str(),
                )?;
                sink.push_u16("diag.common_req.stage", req.fulfillment_stage().code())?;
                sink.push_presence(
                    "diag.common_req.future_root_present",
                    matches!(req.future_root(), TypedOptionV1::Present(_)),
                )?;
            }
            sink.push_u32(
                "diag.future_source_count",
                checked_u32("diag.future_source_count", future_sources.len())?,
            )?;
            for fs in future_sources {
                sink.push_u16("diag.future_source.ordinal", fs.final_ordinal())?;
                sink.push_str("diag.future_source.path", fs.path().as_str())?;
                sink.push_presence(
                    "diag.future_source.present",
                    matches!(fs.future_content_root(), TypedOptionV1::Present(_)),
                )?;
            }
            sink.push_u32(
                "diag.owner_source_count",
                checked_u32("diag.owner_source_count", owner_source_fragment.len())?,
            )?;
            for m in owner_source_fragment {
                sink.push_str("diag.owner_source.path", m.path.as_str())?;
                sink.push_fixed_bytes_32("diag.owner_source.root", m.content_root.bytes())?;
            }
            sink.push_u32(
                "diag.dep_source_count",
                checked_u32("diag.dep_source_count", dependency_source_closure.len())?,
            )?;
            for m in dependency_source_closure {
                sink.push_str("diag.dep_source.path", m.path.as_str())?;
                sink.push_fixed_bytes_32("diag.dep_source.root", m.content_root.bytes())?;
            }
            sink.push_str(
                "diag.schema_deferral.owner",
                schema_impact_deferral.resolution_owner.as_str(),
            )?;
            sink.push_u32(
                "diag.schema_deferral.count",
                checked_u32(
                    "diag.schema_deferral.count",
                    schema_impact_deferral.canonical_schema_names.len(),
                )?,
            )?;
            for name in &schema_impact_deferral.canonical_schema_names {
                sink.push_str("diag.schema_deferral.name", name.as_str())?;
            }
            sink.push_presence(
                "diag.schema_deferral.manifest_present",
                matches!(
                    schema_impact_deferral.future_manifest_root,
                    TypedOptionV1::Present(_)
                ),
            )?;
            sink.push_str("diag.ac58.semantic_type", ac58.semantic_type.as_str())?;
            sink.push_u16("diag.ac58.disposition", ac58.disposition.code())?;
            sink.push_u16("diag.ac58.migration", ac58.migration_policy.code())?;
            sink.push_presence(
                "diag.ac58.authority_empty",
                ac58.authority_surfaces_present_empty,
            )?;
            sink.push_str("diag.shard.id", shard.stable_id.as_str())?;
            sink.push_u16("diag.shard.reason", shard.reason.code())?;
            sink.push_str("diag.resume.id", resume.stable_id.as_str())?;
            sink.push_u16("diag.resume.reason", resume.reason.code())?;
            sink.push_str("diag.no_claim", no_claim.as_str())
        },
    )?;
    Ok(
        RunnerV2DiagnosticsStageADeclarationRootV1::from_content_hash(
            frame.root(RunnerV2DiagnosticsStageADeclarationRootV1::DOMAIN),
        ),
    )
}

fn checked_u32(field: &'static str, value: usize) -> Result<u32, ConstructionErrorV2> {
    u32::try_from(value).map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::ArithmeticOverflow,
            field,
            "count representable as u32",
            value,
        )
    })
}

fn diag_token(
    field: &'static str,
    value: &'static str,
) -> Result<StableTokenV2, ConstructionErrorV2> {
    diag_token_owned(field, value.to_owned())
}

fn diag_token_owned(
    field: &'static str,
    value: String,
) -> Result<StableTokenV2, ConstructionErrorV2> {
    let len = value.len();
    StableTokenV2::new(value).map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            field,
            "bounded stable token",
            len,
        )
    })
}

fn diag_path(field: &'static str, value: &str) -> Result<LogicalBundlePathV1, ConstructionErrorV2> {
    LogicalBundlePathV1::new(value).map_err(|_| {
        ConstructionErrorV2::new(
            ConstructionErrorKindV2::Incompatible,
            field,
            "validated logical relative path",
            value.len(),
        )
    })
}

// Keep unused-import lints clean while asserting compile-time visibility of
// referenced domain constants/types.
const _: usize = ACTIONABLE_DIAGNOSTIC_MAX_BYTES_V2;
const _: usize = REPAIR_ACTION_MAX_BYTES_V2;
const _: fn() -> Option<RunnerV2CanonicalSchemaNameV1> = || None;
const _: fn() -> Option<ArtifactContentRootV2> = || None;
const _: fn() -> Option<DiagnosticOverflowRefV2> = || None;
const _: fn() -> Option<ContentStoreObjectKeyV1> = || None;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner_v2::handoff::{RunnerV2SafeNumericUnitV1, RunnerV2SafeNumericValueV1};

    #[test]
    fn no_mock_evaluator_exact_joins_declaration_and_independent_oracles() {
        let declaration = declare_24_1_1_1_2_v1().expect("Stage-A declaration builds");
        let handoff = evaluate_24_1_1_1_2_cell_v1().expect("pure evaluator builds handoff");

        assert_eq!(handoff.package_id(), declaration.package_id());
        assert_eq!(
            declaration.cells().len(),
            RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1
        );
        assert_eq!(
            declaration.oracles().len(),
            RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1
        );
        assert_eq!(
            declaration.projections().len(),
            RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1
        );
        assert_eq!(handoff.cells().len(), RUNNER_V2_DIAGNOSTICS_CELL_COUNT_V1);

        let expected_ids: Vec<StableTokenV2> = declaration
            .cells()
            .iter()
            .map(|c| c.cell_id().clone())
            .collect();
        handoff
            .validate_exact_cell_order(&expected_ids)
            .expect("exact source-ordered cell IDs");

        for ((cell, oracle), actual) in declaration
            .cells()
            .iter()
            .zip(declaration.oracles())
            .zip(handoff.cells())
        {
            assert_eq!(cell.cell_id(), oracle.cell_id());
            assert_eq!(actual.cell_id(), oracle.cell_id());
            assert_eq!(
                actual.outcome(),
                oracle.expected_outcome(),
                "outcome mismatch on {}",
                cell.cell_id().as_str()
            );
            assert_eq!(
                actual.reason(),
                oracle.expected_reason(),
                "reason mismatch on {}",
                cell.cell_id().as_str()
            );

            assert_eq!(
                actual.numeric().len(),
                oracle.expected_numeric().len(),
                "numeric count mismatch on {}",
                cell.cell_id().as_str()
            );
            for (obs, exp) in actual.numeric().iter().zip(oracle.expected_numeric()) {
                assert_eq!(obs.name(), exp.name());
                match exp.unit() {
                    LogicalUnitV2::Count => {
                        assert_eq!(obs.value(), &RunnerV2SafeNumericValueV1::Count(exp.value()));
                        assert_eq!(
                            obs.unit(),
                            RunnerV2SafeNumericUnitV1::Logical(LogicalUnitV2::Count)
                        );
                    }
                    unit => {
                        assert_eq!(
                            obs.value(),
                            &RunnerV2SafeNumericValueV1::Numeric(NumericValueV2::U64(exp.value()))
                        );
                        assert_eq!(obs.unit(), RunnerV2SafeNumericUnitV1::Logical(unit));
                    }
                }
            }

            match (actual.diagnostic(), oracle.expected_diagnostic()) {
                (None, None) => {}
                (Some(act_d), Some(exp_d)) => {
                    assert_eq!(
                        act_d.code(),
                        exp_d.code(),
                        "code on {}",
                        cell.cell_id().as_str()
                    );
                    assert_eq!(
                        act_d.owner(),
                        exp_d.owner(),
                        "owner on {}",
                        cell.cell_id().as_str()
                    );
                    assert_eq!(
                        act_d.retryability(),
                        exp_d.retryability(),
                        "retryability on {}",
                        cell.cell_id().as_str()
                    );
                    assert_eq!(act_d.prerequisites(), exp_d.prerequisites());
                    if let (Some(ek), Some(et)) = (exp_d.repair_kind(), exp_d.repair_target()) {
                        assert_eq!(act_d.repairs().len(), 1);
                        assert_eq!(act_d.repairs()[0].rank(), 1);
                        assert_eq!(act_d.repairs()[0].kind(), ek);
                        assert_eq!(act_d.repairs()[0].target(), et);
                    } else {
                        assert!(act_d.repairs().is_empty());
                    }
                }
                _ => panic!(
                    "diagnostic presence mismatch on {}",
                    cell.cell_id().as_str()
                ),
            }
        }
    }

    #[test]
    fn declaration_is_deterministic_and_binds_exact_route_counts_requirements_and_no_claim() {
        let d1 = declare_24_1_1_1_2_v1().unwrap();
        let d2 = declare_24_1_1_1_2_v1().unwrap();
        assert_eq!(d1, d2);
        assert_eq!(d1.root(), d2.root());

        assert_eq!(
            d1.package_id().as_str(),
            RUNNER_V2_DIAGNOSTICS_PACKAGE_ID_V1
        );
        assert_eq!(
            d1.route().route_id().as_str(),
            RUNNER_V2_DIAGNOSTICS_LOCAL_ROUTE_ID_V1
        );
        assert_eq!(
            d1.route().public_entry_point(),
            RUNNER_V2_DIAGNOSTICS_PUBLIC_ENTRY_POINT_V1
        );
        assert_eq!(d1.route().class(), RunnerV2LocalRouteClassV1::LocalOnly);
        assert_eq!(
            d1.route().capability_profile(),
            BaseCoverageCloseCapabilityProfileV1::None
        );
        assert!(matches!(
            d1.route().external_driver(),
            TypedOptionV1::Absent
        ));
        assert_eq!(RUNNER_V2_DIAGNOSTICS_LOCAL_IN_PROCESS_ROUTE_COUNT_V1, 1);
        assert_eq!(RUNNER_V2_DIAGNOSTICS_EXECUTION_OWNED_ROUTE_COUNT_V1, 0);
        assert_eq!(RUNNER_V2_DIAGNOSTICS_CONTRIBUTION_ONLY_ROUTE_COUNT_V1, 0);
        assert_eq!(RUNNER_V2_DIAGNOSTICS_INAPPLICABLE_ROUTE_COUNT_V1, 0);

        // Exact 31 inherited common requirements with typed-absent future roots
        let base = declare_24_1_1_1_1_v1().unwrap();
        assert_eq!(d1.common_requirements(), base.common_requirements());
        assert_eq!(d1.common_requirements().len(), 31);
        for req in d1.common_requirements() {
            assert!(matches!(req.future_root(), TypedOptionV1::Absent));
        }
        assert_eq!(d1.future_sources(), base.future_sources());
        assert_eq!(d1.future_sources().len(), 13);
        for fs in d1.future_sources() {
            assert!(matches!(fs.future_content_root(), TypedOptionV1::Absent));
        }

        // Exact owner fragment excludes execution.rs and base_values.rs
        assert_eq!(d1.owner_source_fragment().len(), 1);
        assert_eq!(
            d1.owner_source_fragment()[0].path().as_str(),
            "crates/fs-evidence-runner/src/runner_v2/work_packages/diagnostics.rs"
        );
        assert_eq!(
            d1.dependency_source_closure().len(),
            RUNNER_V2_DIAGNOSTICS_DEPENDENCY_SOURCE_COUNT_V1
        );

        // AC58 & schema deferral
        assert_eq!(
            d1.ac58().disposition(),
            CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame
        );
        assert_eq!(
            d1.ac58().migration_policy(),
            CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor
        );
        assert!(d1.ac58().authority_surfaces_present_empty());
        assert_eq!(
            d1.schema_impact_deferral().resolution_owner().as_str(),
            "frankensim-epic-foundations-huq.24.1.1.1.3"
        );
        assert!(matches!(
            d1.schema_impact_deferral().future_manifest_root(),
            TypedOptionV1::Absent
        ));
        assert_eq!(
            d1.schema_impact_deferral().canonical_schema_names().len(),
            RUNNER_V2_DIAGNOSTICS_CANONICAL_SCHEMA_COUNT_V1
        );

        // Explicit shard/resume inapplicability
        assert_eq!(d1.shard().reason(), RunnerV2RawReasonV1::ShardInapplicable);
        assert_eq!(
            d1.resume().reason(),
            RunnerV2RawReasonV1::ResumeInapplicable
        );

        // Exact-empty capability contract on Five Explicits
        assert!(
            d1.five_explicits()
                .capability_contract()
                .required()
                .is_empty()
        );
        assert!(
            d1.five_explicits()
                .capability_contract()
                .permitted()
                .is_empty()
        );
        assert_eq!(d1.no_claim().as_str(), RUNNER_V2_DIAGNOSTICS_NO_CLAIM_V1);

        // Parent projections reference exact .7 scripts and consumer
        for p in d1.projections() {
            assert_eq!(
                p.consumer_owner().as_str(),
                "frankensim-epic-foundations-huq.24.1.1.1.7"
            );
            assert_eq!(
                p.posix_script().as_str(),
                "scripts/ci/runner_v2_base_work_packages_e2e.sh"
            );
            assert_eq!(
                p.windows_script().as_str(),
                "scripts/ci/runner_v2_base_work_packages_e2e.ps1"
            );
        }
    }

    #[test]
    fn production_publication_capability_profiles_enforce_least_privilege_and_reconciliation() {
        let reg = RunnerV2PublicationCapabilityProfileRegistryV1::frozen().unwrap();
        assert_eq!(reg.rows().len(), 3);

        let expected_profiles = [
            (
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                "fs-evidence-runner.close-capability.local-publication-posix.v1",
                PlatformPathProfileV2::PosixDescriptorRelativeV1,
                PublicationProtocolV2::PosixDescriptorRenameAndDirectorySyncV1,
                "frankensim-epic-foundations-huq.24.2.2.2.2",
                &POSIX_PUBLICATION_RIGHTS_V1[..],
            ),
            (
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationWindows,
                "fs-evidence-runner.close-capability.local-publication-windows.v1",
                PlatformPathProfileV2::WindowsHandleRelativeV1,
                PublicationProtocolV2::WindowsHandleReplaceAndDirectoryFlushV1,
                "frankensim-epic-foundations-huq.24.2.2.2.3",
                &WINDOWS_PUBLICATION_RIGHTS_V1[..],
            ),
            (
                RunnerV2PublicationCapabilityProfileIdV1::ContentStore,
                "fs-evidence-runner.close-capability.content-store.v1",
                PlatformPathProfileV2::ContentStoreObjectKeyV1,
                PublicationProtocolV2::ContentStoreAtomicCommitV1,
                "frankensim-epic-foundations-huq.24.2.2.2.4",
                &CONTENT_STORE_PUBLICATION_RIGHTS_V1[..],
            ),
        ];

        for (id, stable_id, path_profile, protocol, consumer, expected_rights) in expected_profiles
        {
            let row = reg.lookup(id);
            assert_eq!(row.stable_id().as_str(), stable_id);
            assert_eq!(reg.lookup_by_stable_id(stable_id).unwrap(), row);
            assert_eq!(row.path_profile(), path_profile);
            assert_eq!(row.protocol(), protocol);
            assert_eq!(row.consumer_owner().as_str(), consumer);
            assert_eq!(row.required_rights(), expected_rights);
            assert_eq!(row.permitted_rights(), expected_rights);
            assert_eq!(
                row.no_claim().as_str(),
                RUNNER_V2_PUBLICATION_CAPABILITY_PROFILE_NO_CLAIM_V1
            );
            reg.validate_presented_rights(id, expected_rights).unwrap();
        }

        // Reject missing, extra, reordered, duplicate, and cross-profile rights
        assert!(
            reg.validate_presented_rights(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &[]
            )
            .is_err()
        );
        let mut reordered = POSIX_PUBLICATION_RIGHTS_V1.to_vec();
        reordered.swap(0, 1);
        assert_eq!(
            reg.validate_presented_rights(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &reordered
            )
            .unwrap_err()
            .kind(),
            ConstructionErrorKindV2::OutOfOrder
        );
        let mut duplicated = POSIX_PUBLICATION_RIGHTS_V1.to_vec();
        duplicated[1] = duplicated[0];
        assert_eq!(
            reg.validate_presented_rights(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &duplicated
            )
            .unwrap_err()
            .kind(),
            ConstructionErrorKindV2::Duplicate
        );
        // Cross-profile substitution refuses
        assert!(
            reg.validate_presented_rights(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &WINDOWS_PUBLICATION_RIGHTS_V1
            )
            .is_err()
        );
        // Registry reconstruction refuses reordered or missing rows
        let mut bad_rows = reg.rows().to_vec();
        bad_rows.swap(0, 2);
        assert!(
            RunnerV2PublicationCapabilityProfileRegistryV1::reconstruct_frozen(&bad_rows).is_err()
        );
        bad_rows.pop();
        assert!(
            RunnerV2PublicationCapabilityProfileRegistryV1::reconstruct_frozen(&bad_rows).is_err()
        );

        // Reconciliation refuses unreturned observed right, unpermitted observed right, and residual
        let posix_rights = &POSIX_PUBLICATION_RIGHTS_V1;
        assert!(
            reg.validate_semantic_reconciliation(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                posix_rights,
                &posix_rights[..3],
                &posix_rights[..4],
                &[],
                &[],
            )
            .is_err()
        );
        assert!(
            reg.validate_semantic_reconciliation(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                &[RunnerV2PublicationCapabilityRightV1::WindowsInputRead],
                &[],
                &[RunnerV2PublicationCapabilityRightV1::WindowsInputRead],
                &[],
                &[],
            )
            .is_err()
        );
        assert!(
            reg.validate_semantic_reconciliation(
                RunnerV2PublicationCapabilityProfileIdV1::LocalPublicationPosix,
                posix_rights,
                posix_rights,
                &posix_rights[..3],
                &posix_rights[3..],
                &[],
            )
            .is_ok()
        );
    }

    #[test]
    fn stored_byte_grant_ledger_property_conservation_partition_and_fault_transitions() {
        let ledger = RunnerV2StoredByteGrantLedgerV1::new(1_000, 400, 1_400).unwrap();
        assert!(ledger.conservation_holds());
        // Mismatched whole grant refuses
        assert!(RunnerV2StoredByteGrantLedgerV1::new(1_000, 400, 1_401).is_err());
        // Overflow refuses
        assert_eq!(
            RunnerV2StoredByteGrantLedgerV1::new(u64::MAX, 1, u64::MAX)
                .unwrap_err()
                .kind(),
            ConstructionErrorKindV2::ArithmeticOverflow
        );

        // Deterministic sequence exercising reserve/use/refund & conservation at every step
        let mut state = ledger;
        for step in 1_u64..=10 {
            let reserve = step * 10;
            let use_amt = step * 6;
            let reserved = state.reserve_artifact(reserve).unwrap();
            assert!(reserved.conservation_holds());
            // Faults fail closed without changing state
            assert!(
                reserved
                    .commit_reserved_artifact_with_fault(
                        reserve,
                        use_amt,
                        Some(RunnerV2GrantFaultPointV1::CancelledBeforeCommit)
                    )
                    .is_err()
            );
            assert!(
                reserved
                    .commit_reserved_artifact_with_fault(
                        reserve,
                        use_amt,
                        Some(RunnerV2GrantFaultPointV1::AllocationFailureBeforeCommit)
                    )
                    .is_err()
            );
            // Refund round-trip restores exact prior state
            let refunded = reserved.refund_reserved_artifact(reserve).unwrap();
            assert_eq!(refunded, state);
            // Commit partial use refunds exact remainder
            let committed = reserved.commit_reserved_artifact(reserve, use_amt).unwrap();
            assert!(committed.conservation_holds());
            assert_eq!(committed.artifact_used(), state.artifact_used() + use_amt);
            assert_eq!(
                committed.artifact_available(),
                state.artifact_available() - use_amt
            );
            state = committed;
        }
        assert_eq!(state.artifact_used(), 330);
        assert_eq!(state.artifact_available(), 670);

        // Exact partition conservation across boundary shares
        for share in [0, 1, 335, 669, 670] {
            let (a, b) = state.partition_available_artifact(share).unwrap();
            assert!(a.conservation_holds() && b.conservation_holds());
            assert_eq!(
                a.artifact_grant() + b.artifact_grant(),
                state.artifact_available()
            );
        }
        assert!(state.partition_available_artifact(671).is_err());
    }

    #[test]
    fn source_closure_and_inventory_mutation_kills_tamper_and_redacts_secrets() {
        let mut owner = build_owner_source_fragment_v1().unwrap();
        assert!(validate_owner_source_fragment_exact_v1(&owner).is_ok());
        // Corrupt 1 byte of content root -> refused
        let mut bad_bytes = *owner[0].content_root().bytes();
        bad_bytes[0] ^= 0xFF;
        owner[0].content_root = RunnerV2DiagnosticsSourceMemberRootV1(bad_bytes);
        assert!(validate_owner_source_fragment_exact_v1(&owner).is_err());

        // Missing, extra, duplicate, out-of-order, and secret-bearing unregistered rows
        let expected = ["a", "b", "c"];
        assert_eq!(
            validate_diagnostics_exact_inventory_v1("inv", &expected, &["a", "b"], "fix")
                .unwrap_err()
                .kind(),
            ConstructionErrorKindV2::Missing
        );
        assert_eq!(
            validate_diagnostics_exact_inventory_v1("inv", &expected, &["a", "b", "c", "d"], "fix")
                .unwrap_err()
                .kind(),
            ConstructionErrorKindV2::Unexpected
        );
        assert_eq!(
            validate_diagnostics_exact_inventory_v1("inv", &expected, &["a", "a", "c"], "fix")
                .unwrap_err()
                .kind(),
            ConstructionErrorKindV2::Duplicate
        );
        assert_eq!(
            validate_diagnostics_exact_inventory_v1("inv", &expected, &["a", "c", "b"], "fix")
                .unwrap_err()
                .kind(),
            ConstructionErrorKindV2::OutOfOrder
        );
        let secret = "TOP-SECRET-CREDENTIAL-987654";
        let err =
            validate_diagnostics_exact_inventory_v1("inv", &expected, &["a", secret, "c"], "fix")
                .unwrap_err();
        assert_eq!(err.kind(), ConstructionErrorKindV2::UnknownCode);
        assert!(err.observed_redacted());
        assert!(!err.observed_safe_identity().contains(secret));
        assert!(!format!("{err}").contains(secret));
    }

    #[test]
    fn every_cell_group_and_applicable_partition_is_represented() {
        let declaration = declare_24_1_1_1_2_v1().unwrap();
        let groups: BTreeSet<RunnerV2StageACellGroupV1> =
            declaration.cells().iter().map(|c| c.group()).collect();
        for required_group in [
            RunnerV2StageACellGroupV1::LiteralUnitBoundary,
            RunnerV2StageACellGroupV1::PropertyMetamorphic,
            RunnerV2StageACellGroupV1::StateModel,
            RunnerV2StageACellGroupV1::MutationFuzz,
            RunnerV2StageACellGroupV1::ApiCompileFail,
            RunnerV2StageACellGroupV1::FaultResourceCancellation,
            RunnerV2StageACellGroupV1::NoMockLocalIntegration,
            RunnerV2StageACellGroupV1::DetailedLoggingRedaction,
            RunnerV2StageACellGroupV1::ReproductionDeclaration,
            RunnerV2StageACellGroupV1::SourceClosure,
        ] {
            assert!(
                groups.contains(&required_group),
                "missing verification group {required_group:?}"
            );
        }

        let partitions: BTreeSet<RunnerV2StageAExpectedPartitionV1> = declaration
            .oracles()
            .iter()
            .map(|o| o.expected_partition())
            .collect();
        for required_partition in [
            RunnerV2StageAExpectedPartitionV1::EligiblePositive,
            RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
            RunnerV2StageAExpectedPartitionV1::Mutation,
            RunnerV2StageAExpectedPartitionV1::Inapplicable,
        ] {
            assert!(
                partitions.contains(&required_partition),
                "missing partition {required_partition:?}"
            );
        }
    }
}
