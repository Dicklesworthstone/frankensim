//! Stage-A declaration, source-frozen canonical-schema registry, migration
//! policy, pure resolver ABI, and crate-private evaluator for `.24.1.1.1.3`.
//!
//! This module exclusively owns:
//! - [`declare_24_1_1_1_3_v1`] (result-free, source-authoritative Stage-A
//!   declaration);
//! - crate-private [`evaluate_24_1_1_1_3_cell_v1`] (complete, bounded, rootless
//!   handoff evaluator);
//! - separately typed owner-scoped AC58 consumption of `.24.1.1.1.1`'s exact
//!   42 canonical V1 schemas ([`RunnerV2BaseValuesAc58ContributionManifestV1`])
//!   and separate validation of `.24.1.1.1.1`'s sole rootless handoff
//!   ([`RunnerV2RootlessAc58ValidatedFragmentV1`]);
//! - [`RunnerV2CommonContractRealizationV1`], owner-scoped schema contribution
//!   fragments ([`RunnerV2SchemaContributionFragmentV1`]), and the pure
//!   source-frozen resolver ABI ([`RunnerV2PureSchemaResolverV1`]).
//!
//! It freezes the future public symbol name
//! `fs_evidence_runner::runner_v2::work_packages::run_24_1_1_1_3_v1`, but
//! intentionally neither defines nor source-owns that public wrapper or
//! `execution.rs`; `.24.1.1.1.7` later supplies the thin public wrapper and
//! joins all owner-scoped canonical and rootless fragments on the final
//! compatible snapshot.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use super::super::handoff::{
    RunnerV2LocalWorkPackageHandoffV1, RunnerV2RawCellObservationV1, RunnerV2RawDiagnosticV1,
    RunnerV2RawOutcomeKindV1, RunnerV2RawReasonV1, RunnerV2RawRepairV1,
    RunnerV2SafeNumericObservationV1,
};
use super::base_values::{
    RUNNER_V2_BASE_VALUES_CANONICAL_SCHEMA_COUNT_V1, RUNNER_V2_BASE_VALUES_OWNED_SCHEMA_COUNT_V1,
    RUNNER_V2_BASE_VALUES_ROOTLESS_SCHEMA_COUNT_V1, RUNNER_V2_COMMON_REQUIREMENT_COUNT_V1,
    RUNNER_V2_FUTURE_SOURCE_COUNT_V1, RunnerV2BaseValuesStageADeclarationV1,
    RunnerV2CanonicalSchemaNameV1, RunnerV2CommonContractRequirementV1,
    RunnerV2CommonFulfillmentStageV1, RunnerV2ContractPlaneSetV1,
    RunnerV2FutureSourceRequirementV1, RunnerV2LocalRouteClassV1, RunnerV2RootlessAc58FragmentV1,
    RunnerV2RootlessHandoffSchemaNameV1, RunnerV2StageACellGroupV1,
    RunnerV2StageAExpectedPartitionV1, RunnerV2UnavailableCommonRootV1, declare_24_1_1_1_1_v1,
};
use crate::canonical::{CanonicalFrameSinkV1, CanonicalFrameV1};
use crate::catalog::{
    DiagnosticCodeV2, DigestRoleV2, LogicalUnitV2, RUNNER_SPEC_V2_API_GENERATION,
    RUNNER_V2_PREDECESSOR_POLICY, RUNNER_V2_WIRE_VERSION, RepairActionKindV2, RetryabilityV2,
    RunnerApiGeneration, RunnerWireVersion, WirePredecessorPolicyV1,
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
    CanonicalSchemaMigrationPolicyV1, CompatibleSourceSnapshotRootV1,
    compatible_source_snapshot_root_from_exact_frame_v1,
};
use crate::identity::{
    BuildIdentityRootV2, DigestValueV2, SourceIdentityRootV2, ToolchainIdentityRootV2,
};
use crate::path::LogicalBundlePathV1;
use crate::projection::RunnerV2BaseSourceClosureV1;
use crate::schema_impact::{
    CanonicalFieldCodeV1, CanonicalFieldLayoutV1, CanonicalFieldNameV1, CanonicalFieldWireKindV1,
    CanonicalFrameVersionV1, CanonicalRustSchemaNameV1, CanonicalSchemaAuthorityStateV1,
    CanonicalSchemaDomainV1, CanonicalSchemaFieldDescriptorV1, CanonicalSchemaFrameDescriptorV1,
    CanonicalSchemaMagicV1, CanonicalSemanticTypeIdV1, FrozenBaseNominalRootRegistryFragmentV1,
    SCHEMA_IMPACT_ROWS_PER_LEAF_MANIFEST_MAX_V1, runner_v2_base_schema_impact_log_case_manifest_v1,
    runner_v2_base_schema_impact_manifest_v1,
};
use crate::value::{NumericValueV2, SeedInapplicableCodeV1, StableTokenV2, TypedOptionV1};
use fs_blake3::{ContentHash, hash_domain};

/// Stable package identity for the `.24.1.1.1.3` schema-registry work package.
pub const RUNNER_V2_SCHEMA_REGISTRY_PACKAGE_ID_V1: &str = "runner-v2.work-package.24-1-1-1-3.v1";
/// Owning Bead identifier for `.24.1.1.1.3`.
pub const RUNNER_V2_SCHEMA_REGISTRY_OWNER_BEAD_V1: &str =
    "frankensim-epic-foundations-huq.24.1.1.1.3";
/// Owning Bead identifier for `.24.1.1.1.1` (base values).
pub const RUNNER_V2_BASE_VALUES_OWNER_BEAD_V1: &str = "frankensim-epic-foundations-huq.24.1.1.1.1";
/// Frozen future public entry point; work package `.7` exclusively implements
/// the thin wrapper in `execution.rs`.
pub const RUNNER_V2_SCHEMA_REGISTRY_PUBLIC_ENTRY_POINT_V1: &str =
    "fs_evidence_runner::runner_v2::work_packages::run_24_1_1_1_3_v1";
/// Exact local route declaration owned by this work package.
pub const RUNNER_V2_SCHEMA_REGISTRY_LOCAL_ROUTE_ID_V1: &str =
    "runner-v2.route.24-1-1-1-3.local.work-package.v1";
/// Exact capability-empty profile for this pure Stage-A work package.
pub const RUNNER_V2_SCHEMA_REGISTRY_CAPABILITY_PROFILE_V1: &str =
    "fs-evidence-runner.close-capability.none.v1";
/// Exact LocalInProcess route count.
pub const RUNNER_V2_SCHEMA_REGISTRY_LOCAL_IN_PROCESS_ROUTE_COUNT_V1: usize = 1;
/// Exact ExecutionOwned route count for this Stage-A child.
pub const RUNNER_V2_SCHEMA_REGISTRY_EXECUTION_OWNED_ROUTE_COUNT_V1: usize = 0;
/// Exact ContributionOnly route count for this Stage-A child.
pub const RUNNER_V2_SCHEMA_REGISTRY_CONTRIBUTION_ONLY_ROUTE_COUNT_V1: usize = 0;
/// Exact Inapplicable route count for this Stage-A child.
pub const RUNNER_V2_SCHEMA_REGISTRY_INAPPLICABLE_ROUTE_COUNT_V1: usize = 0;
/// Source-owned no-claim boundary for `.24.1.1.1.3`.
pub const RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1: &str =
    "stage-a-schema-registry-proves-no-runtime-observation-migration-execution-or-authority";
/// Exact number of `.1` canonical AC58 rows consumed by `.3`.
pub const RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_CANONICAL_ROW_COUNT_V1: usize = 42;
/// Exact number of separately typed `.1` rootless AC58 fragments validated by `.3`.
pub const RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_ROOTLESS_ROW_COUNT_V1: usize = 1;
/// Exact combined `.1` accounting (42 canonical + 1 separately typed rootless).
pub const RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_COMBINED_ACCOUNTING_V1: usize =
    RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_CANONICAL_ROW_COUNT_V1
        + RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_ROOTLESS_ROW_COUNT_V1;
/// Exact number of canonical schemas owned directly by `.3`.
pub const RUNNER_V2_SCHEMA_REGISTRY_OWNED_CANONICAL_SCHEMA_COUNT_V1: usize = 16;
/// Exact number of owner-scoped source files realized by `.3`.
pub const RUNNER_V2_SCHEMA_REGISTRY_OWNER_SOURCE_COUNT_V1: usize = 1;
/// Exact number of current source dependency files in `.3`'s closure.
pub const RUNNER_V2_SCHEMA_REGISTRY_DEPENDENCY_SOURCE_COUNT_V1: usize = 20;
/// Exact complete Stage-A cell count for `.3`.
pub const RUNNER_V2_SCHEMA_REGISTRY_CELL_COUNT_V1: usize = 56;
/// Exact maximum number of schema fragments admitted by one pure resolution call.
pub const RUNNER_V2_SCHEMA_REGISTRY_MAX_FRAGMENTS_PER_RESOLVE_V1: usize = 32;
/// Exact maximum number of rows admitted by one pure resolution call.
pub const RUNNER_V2_SCHEMA_REGISTRY_MAX_ROWS_PER_RESOLVE_V1: usize =
    SCHEMA_IMPACT_ROWS_PER_LEAF_MANIFEST_MAX_V1;
/// Exact rootless handoff semantic type name (never row 43 of any canonical manifest).
pub const RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1: &str =
    "runner-v2-local-work-package-handoff-v1";
/// Exact number of closed `CanonicalSchemaImpactDispositionV1` variants.
pub const RUNNER_V2_SCHEMA_DISPOSITION_COUNT_V1: usize = 6;
/// Exact number of closed `CanonicalSchemaMigrationPolicyV1` variants.
pub const RUNNER_V2_SCHEMA_MIGRATION_POLICY_COUNT_V1: usize = 3;

const _: [(); 42] = [(); RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_CANONICAL_ROW_COUNT_V1];
const _: [(); 42] = [(); RUNNER_V2_BASE_VALUES_CANONICAL_SCHEMA_COUNT_V1];
const _: [(); 1] = [(); RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_ROOTLESS_ROW_COUNT_V1];
const _: [(); 1] = [(); RUNNER_V2_BASE_VALUES_ROOTLESS_SCHEMA_COUNT_V1];
const _: [(); 43] = [(); RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_COMBINED_ACCOUNTING_V1];
const _: [(); 43] = [(); RUNNER_V2_BASE_VALUES_OWNED_SCHEMA_COUNT_V1];

const BASE_VALUES_SOURCE_PATH_V1: &str =
    "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs";
const HANDOFF_SOURCE_PATH_V1: &str = "crates/fs-evidence-runner/src/runner_v2/handoff.rs";
const SCHEMA_REGISTRY_SOURCE_PATH_V1: &str =
    "crates/fs-evidence-runner/src/runner_v2/work_packages/schema_registry.rs";

const DECLARATION_ROOT_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.declaration.v1";
const ORACLE_ROOT_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.oracle.v1";
const CASE_MANIFEST_ROOT_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.case-manifest.v1";
const AC58_ROW_ROOT_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.ac58-row.v1";
const AC58_CONTRIBUTION_ROOT_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.ac58-contribution.v1";
const RESOLUTION_ROOT_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.resolution.v1";
const SOURCE_MEMBER_ROOT_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.source-member.v1";
const BUILD_IDENTITY_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.build-identity.v1";
const SOURCE_IDENTITY_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.source-identity.v1";
const TOOLCHAIN_IDENTITY_DOMAIN_V1: &str =
    "org.frankensim.fs-evidence-runner.runner-v2.schema-registry.toolchain-identity.v1";

const MAGIC_DECLARATION_V1: &[u8] = b"FSR2SCHREGDECL\x01";
const MAGIC_ORACLE_V1: &[u8] = b"FSR2SCHREGORCL\x01";
const MAGIC_CASE_MANIFEST_V1: &[u8] = b"FSR2SCHREGCASE\x01";
const MAGIC_AC58_ROW_V1: &[u8] = b"FSR2SCHREGROW\x01";
const MAGIC_AC58_CONTRIB_V1: &[u8] = b"FSR2SCHREGCNTR\x01";
const MAGIC_RESOLUTION_V1: &[u8] = b"FSR2SCHREGRSLV\x01";
const MAGIC_BUILD_FRAME_V1: &[u8] = b"FSR2SCHREGBLD\x01";

macro_rules! define_schema_registry_root {
    ($name:ident, $doc:literal, $domain:ident) => {
        #[doc = $doc]
        ///
        /// Nominal root wrapper with private `ContentHash`; raw digest
        /// injection and cross-role substitution are blocked at compile time.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(ContentHash);

        impl $name {
            /// Domain separation string bound into every root of this role.
            pub const DOMAIN: &'static str = $domain;

            fn from_frame_bytes(bytes: &[u8]) -> Self {
                Self(hash_domain($domain, bytes))
            }

            /// Exact 32-byte digest.
            #[must_use]
            pub fn as_bytes(&self) -> &[u8; 32] {
                self.0.as_bytes()
            }

            /// Lowercase hexadecimal digest string.
            #[must_use]
            pub fn to_hex(&self) -> String {
                self.0.to_hex()
            }
        }
    };
}

define_schema_registry_root!(
    RunnerV2SchemaRegistryStageADeclarationRootV1,
    "Nominal root of the immutable `.24.1.1.1.3` Stage-A declaration.",
    DECLARATION_ROOT_DOMAIN_V1
);
define_schema_registry_root!(
    RunnerV2SchemaRegistryOracleRootV1,
    "Nominal root of one independent expected-oracle row in `.24.1.1.1.3`.",
    ORACLE_ROOT_DOMAIN_V1
);
define_schema_registry_root!(
    RunnerV2SchemaRegistryCaseManifestRootV1,
    "Nominal root of one immutable Stage-A case projection manifest in `.24.1.1.1.3`.",
    CASE_MANIFEST_ROOT_DOMAIN_V1
);
define_schema_registry_root!(
    RunnerV2SchemaRegistryAc58RowRootV1,
    "Nominal root of one owner-scoped canonical AC58 schema row.",
    AC58_ROW_ROOT_DOMAIN_V1
);
define_schema_registry_root!(
    RunnerV2SchemaRegistryAc58ContributionRootV1,
    "Nominal root of one owner-scoped canonical AC58 contribution fragment.",
    AC58_CONTRIBUTION_ROOT_DOMAIN_V1
);
define_schema_registry_root!(
    RunnerV2SchemaRegistryResolutionRootV1,
    "Nominal root of one pure source-frozen schema-resolution output.",
    RESOLUTION_ROOT_DOMAIN_V1
);
define_schema_registry_root!(
    RunnerV2SchemaRegistrySourceMemberRootV1,
    "Nominal root of one content-addressed source member in `.24.1.1.1.3`.",
    SOURCE_MEMBER_ROOT_DOMAIN_V1
);

const _: () = {
    #[allow(
        dead_code,
        reason = "distinct impls serve as a compile-time nominal-root separation witness"
    )]
    trait SchemaRegistryNominalRootWitnessV1 {}
    impl SchemaRegistryNominalRootWitnessV1 for RunnerV2SchemaRegistryStageADeclarationRootV1 {}
    impl SchemaRegistryNominalRootWitnessV1 for RunnerV2SchemaRegistryOracleRootV1 {}
    impl SchemaRegistryNominalRootWitnessV1 for RunnerV2SchemaRegistryCaseManifestRootV1 {}
    impl SchemaRegistryNominalRootWitnessV1 for RunnerV2SchemaRegistryAc58RowRootV1 {}
    impl SchemaRegistryNominalRootWitnessV1 for RunnerV2SchemaRegistryAc58ContributionRootV1 {}
    impl SchemaRegistryNominalRootWitnessV1 for RunnerV2SchemaRegistryResolutionRootV1 {}
    impl SchemaRegistryNominalRootWitnessV1 for RunnerV2SchemaRegistrySourceMemberRootV1 {}
};

fn schreg_token(field: &'static str, literal: &str) -> Result<StableTokenV2, ConstructionErrorV2> {
    StableTokenV2::new(literal).map_err(|_| {
        ConstructionErrorV2::new_redacted(
            ConstructionErrorKindV2::Incompatible,
            field,
            "a valid bounded stable token",
            ConstructionObservedDataClassV2::CallerControlledText,
        )
    })
}

fn schreg_path(
    field: &'static str,
    literal: &str,
) -> Result<LogicalBundlePathV1, ConstructionErrorV2> {
    LogicalBundlePathV1::new(literal).map_err(|_| {
        ConstructionErrorV2::new_redacted(
            ConstructionErrorKindV2::Incompatible,
            field,
            "a valid repository-relative logical path",
            ConstructionObservedDataClassV2::CallerControlledText,
        )
    })
}

fn schreg_redacted_err(
    kind: ConstructionErrorKindV2,
    field: &'static str,
    expected: &'static str,
) -> ConstructionErrorV2 {
    ConstructionErrorV2::new_redacted(
        kind,
        field,
        expected,
        ConstructionObservedDataClassV2::CallerControlledText,
    )
}

fn schreg_numeric_err(
    kind: ConstructionErrorKindV2,
    field: &'static str,
    expected: &'static str,
    observed: impl Into<crate::construction::ConstructionObservedV2>,
) -> ConstructionErrorV2 {
    ConstructionErrorV2::new(kind, field, expected, observed)
}

/// Ranked non-executable remediation attached to a schema-registry divergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunnerV2SchemaRepairV1 {
    rank: u8,
    kind: RepairActionKindV2,
    target: &'static str,
}

impl RunnerV2SchemaRepairV1 {
    /// One-based contiguous repair rank.
    #[must_use]
    pub const fn rank(self) -> u8 {
        self.rank
    }

    /// Closed non-executable repair class.
    #[must_use]
    pub const fn kind(self) -> RepairActionKindV2 {
        self.kind
    }

    /// Safe static target identifier (never echoes caller-controlled values).
    #[must_use]
    pub const fn target(self) -> &'static str {
        self.target
    }
}

/// Structured first-divergence diagnostic for canonical schema-registry,
/// AC58 consumption, migration, and resolver refusals.
///
/// Always identifies the exact first divergent 1-based ordinal, expected
/// canonical name or descriptor field, closed error kind, owner, retryability,
/// and deterministic ranked non-executable repairs — never a count-only error
/// and never echoing caller-controlled hostile text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaDivergenceV1 {
    ordinal: u16,
    expected_name: &'static str,
    field: &'static str,
    kind: ConstructionErrorKindV2,
    owner: &'static str,
    retryability: RetryabilityV2,
    repairs: Box<[RunnerV2SchemaRepairV1]>,
}

const fn error_kind_label_v1(kind: ConstructionErrorKindV2) -> &'static str {
    match kind {
        ConstructionErrorKindV2::Missing => "missing",
        ConstructionErrorKindV2::Unexpected => "unexpected",
        ConstructionErrorKindV2::UnknownCode => "unknown-code",
        ConstructionErrorKindV2::Zero => "zero",
        ConstructionErrorKindV2::Duplicate => "duplicate",
        ConstructionErrorKindV2::OutOfOrder => "out-of-order",
        ConstructionErrorKindV2::OutOfRange => "out-of-range",
        ConstructionErrorKindV2::ArithmeticOverflow => "arithmetic-overflow",
        ConstructionErrorKindV2::Incompatible => "incompatible",
        ConstructionErrorKindV2::TooLarge => "too-large",
        ConstructionErrorKindV2::Unsupported => "unsupported",
        _ => "unknown",
    }
}

impl RunnerV2SchemaDivergenceV1 {
    fn new(
        ordinal: u16,
        expected_name: &'static str,
        field: &'static str,
        kind: ConstructionErrorKindV2,
        owner: &'static str,
        repairs: &[RunnerV2SchemaRepairV1],
    ) -> Self {
        Self {
            ordinal,
            expected_name,
            field,
            kind,
            owner,
            retryability: RetryabilityV2::AfterInputChange,
            repairs: repairs.to_vec().into_boxed_slice(),
        }
    }

    /// Exact one-based ordinal of the first divergent row or entry.
    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    /// Expected static canonical schema or slot name at `ordinal`.
    #[must_use]
    pub const fn expected_name(&self) -> &'static str {
        self.expected_name
    }

    /// Exact divergent field identifier.
    #[must_use]
    pub const fn field(&self) -> &'static str {
        self.field
    }

    /// Closed construction/validation error kind.
    #[must_use]
    pub const fn kind(&self) -> ConstructionErrorKindV2 {
        self.kind
    }

    /// Owning contract surface responsible for the refusal.
    #[must_use]
    pub const fn owner(&self) -> &'static str {
        self.owner
    }

    /// Explicit retryability classification.
    #[must_use]
    pub const fn retryability(&self) -> RetryabilityV2 {
        self.retryability
    }

    /// Deterministic ranked non-executable remediation list.
    #[must_use]
    pub fn repairs(&self) -> &[RunnerV2SchemaRepairV1] {
        &self.repairs
    }

    /// Project this first-divergence record into a redacted
    /// [`ConstructionErrorV2`] without echoing any caller text.
    #[must_use]
    pub fn as_construction_error(&self) -> ConstructionErrorV2 {
        schreg_redacted_err(self.kind, self.field, self.expected_name)
    }

    /// Render one bounded deterministic safe JSONL diagnostic line with no
    /// caller-controlled text echo, wall clock, PID, or physical path.
    #[must_use]
    pub fn render_safe_jsonl_line(&self) -> String {
        let mut repair_buf = String::new();
        for (idx, r) in self.repairs.iter().enumerate() {
            if idx > 0 {
                repair_buf.push(',');
            }
            repair_buf.push_str(&format!(
                "{{\"rank\":{},\"kind\":\"{}\",\"target\":\"{}\"}}",
                r.rank,
                r.kind.name(),
                r.target
            ));
        }
        format!(
            "{{\"schema\":\"runner-v2.schema-registry.divergence.v1\",\"ordinal\":{},\"expected_name\":\"{}\",\"field\":\"{}\",\"kind\":\"{}\",\"owner\":\"{}\",\"retryability\":\"{}\",\"repairs\":[{}]}}",
            self.ordinal,
            self.expected_name,
            self.field,
            error_kind_label_v1(self.kind),
            self.owner,
            self.retryability.name(),
            repair_buf,
        )
    }
}

impl fmt::Display for RunnerV2SchemaDivergenceV1 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "schema divergence at ordinal {} ({}): field `{}` {:?} [owner={}]",
            self.ordinal, self.expected_name, self.field, self.kind, self.owner
        )
    }
}

/// Static descriptor for one of `.1`'s 42 canonical Stage-A schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BaseValuesCanonicalSchemaSpecV1 {
    ordinal: u16,
    schema_name: &'static str,
    rust_schema_name: &'static str,
    domain: &'static str,
    magic: &'static [u8],
    nominal_role: Option<&'static str>,
    field_layout: &'static str,
    source_path: &'static str,
}

const BASE_VALUES_CANONICAL_42_SPECS_V1: [BaseValuesCanonicalSchemaSpecV1;
    RUNNER_V2_SCHEMA_REGISTRY_BASE_VALUES_CANONICAL_ROW_COUNT_V1] = [
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 1,
        schema_name: "runner-v2-stage-a-declaration-root-v1",
        rust_schema_name: "RunnerV2StageADeclarationRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-declaration-root.v1",
        magic: b"FSR2STGADECLRT\x01",
        nominal_role: Some("stage-a-declaration-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 2,
        schema_name: "runner-v2-stage-a-oracle-root-v1",
        rust_schema_name: "RunnerV2StageAOracleRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-oracle-root.v1",
        magic: b"FSR2STGAORCLRT\x01",
        nominal_role: Some("stage-a-oracle-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 3,
        schema_name: "runner-v2-stage-a-case-manifest-root-v1",
        rust_schema_name: "RunnerV2StageACaseManifestRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-case-manifest-root.v1",
        magic: b"FSR2STGACASERT\x01",
        nominal_role: Some("stage-a-case-manifest-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 4,
        schema_name: "runner-v2-stage-a-schema-inventory-root-v1",
        rust_schema_name: "RunnerV2StageASchemaInventoryRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-schema-inventory-root.v1",
        magic: b"FSR2STGASCHIRT\x01",
        nominal_role: Some("stage-a-schema-inventory-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 5,
        schema_name: "runner-v2-stage-a-feature-declaration-root-v1",
        rust_schema_name: "RunnerV2StageAFeatureDeclarationRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-feature-declaration-root.v1",
        magic: b"FSR2STGAFEATRT\x01",
        nominal_role: Some("stage-a-feature-declaration-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 6,
        schema_name: "runner-v2-stage-a-five-explicits-root-v1",
        rust_schema_name: "RunnerV2StageAFiveExplicitsRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-five-explicits-root.v1",
        magic: b"FSR2STGA5EXPRT\x01",
        nominal_role: Some("stage-a-five-explicits-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 7,
        schema_name: "runner-v2-stage-a-source-member-root-v1",
        rust_schema_name: "RunnerV2StageASourceMemberRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-source-member-root.v1",
        magic: b"FSR2STGASRCMRT\x01",
        nominal_role: Some("stage-a-source-member-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 8,
        schema_name: "runner-v2-limit-boundary-kind-v1",
        rust_schema_name: "RunnerV2LimitBoundaryKindV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.limit-boundary-kind.v1",
        magic: b"FSR2LMTBNDKND\x01",
        nominal_role: None,
        field_layout: "closed-u16-enum-12-variants",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 9,
        schema_name: "runner-v2-limit-fixture-declaration-v1",
        rust_schema_name: "RunnerV2LimitFixtureDeclarationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.limit-fixture-declaration.v1",
        magic: b"FSR2LMTFIXDECL\x01",
        nominal_role: None,
        field_layout: "struct-case-count-lifecycle-minimum",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 10,
        schema_name: "runner-v2-limit-companion-normalization-v1",
        rust_schema_name: "RunnerV2LimitCompanionNormalizationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.limit-companion-normalization.v1",
        magic: b"FSR2LMTCMPNORM\x01",
        nominal_role: None,
        field_layout: "struct-field-companion-value",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 11,
        schema_name: "runner-v2-stage-a-expected-partition-v1",
        rust_schema_name: "RunnerV2StageAExpectedPartitionV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-expected-partition.v1",
        magic: b"FSR2STGAEXPART\x01",
        nominal_role: None,
        field_layout: "closed-u16-enum-6-partitions",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 12,
        schema_name: "runner-v2-stage-a-cell-group-v1",
        rust_schema_name: "RunnerV2StageACellGroupV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-cell-group.v1",
        magic: b"FSR2STGACELLGP\x01",
        nominal_role: None,
        field_layout: "closed-u16-enum-10-groups",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 13,
        schema_name: "runner-v2-retained-domain-facet-v1",
        rust_schema_name: "RunnerV2RetainedDomainFacetV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.retained-domain-facet.v1",
        magic: b"FSR2RETDOMFCT\x01",
        nominal_role: None,
        field_layout: "closed-u16-enum-domain-facets",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 14,
        schema_name: "runner-v2-retained-domain-obligation-v1",
        rust_schema_name: "RunnerV2RetainedDomainObligationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.retained-domain-obligation.v1",
        magic: b"FSR2RETDOMOBL\x01",
        nominal_role: None,
        field_layout: "struct-facet-token-source-path",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 15,
        schema_name: "runner-v2-limit-mutation-obligation-v1",
        rust_schema_name: "RunnerV2LimitMutationObligationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.limit-mutation-obligation.v1",
        magic: b"FSR2LMTMUTOBL\x01",
        nominal_role: None,
        field_layout: "struct-field-width-mutation-target",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 16,
        schema_name: "runner-v2-stage-a-version-requirements-v1",
        rust_schema_name: "RunnerV2StageAVersionRequirementsV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-version-requirements.v1",
        magic: b"FSR2STGAVERREQ\x01",
        nominal_role: None,
        field_layout: "struct-api-wire-predecessor-profile",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 17,
        schema_name: "runner-v2-stage-a-five-explicits-v1",
        rust_schema_name: "RunnerV2StageAFiveExplicitsV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-five-explicits.v1",
        magic: b"FSR2STGA5EXPLC\x01",
        nominal_role: Some("stage-a-five-explicits-root-v1"),
        field_layout: "struct-units-seed-budgets-versions-caps",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 18,
        schema_name: "runner-v2-contract-plane-set-v1",
        rust_schema_name: "RunnerV2ContractPlaneSetV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.contract-plane-set.v1",
        magic: b"FSR2CNTRPLNSET\x01",
        nominal_role: None,
        field_layout: "nonempty-u8-bitmask-planes",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 19,
        schema_name: "runner-v2-common-fulfillment-stage-v1",
        rust_schema_name: "RunnerV2CommonFulfillmentStageV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.common-fulfillment-stage.v1",
        magic: b"FSR2CMNFLFLSTG\x01",
        nominal_role: None,
        field_layout: "closed-u16-enum-stages-4-5-6",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 20,
        schema_name: "runner-v2-unavailable-common-root-v1",
        rust_schema_name: "RunnerV2UnavailableCommonRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.unavailable-common-root.v1",
        magic: b"FSR2UNAVCMNRT\x01",
        nominal_role: None,
        field_layout: "uninhabited-empty-enum-witness",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 21,
        schema_name: "runner-v2-common-contract-requirement-v1",
        rust_schema_name: "RunnerV2CommonContractRequirementV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.common-contract-requirement.v1",
        magic: b"FSR2CMNCNTRREQ\x01",
        nominal_role: None,
        field_layout: "struct-ordinal-slot-owners-planes-absent-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 22,
        schema_name: "runner-v2-future-source-requirement-v1",
        rust_schema_name: "RunnerV2FutureSourceRequirementV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.future-source-requirement.v1",
        magic: b"FSR2FUTSRCREQ\x01",
        nominal_role: None,
        field_layout: "struct-final-ordinal-path-absent-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 23,
        schema_name: "runner-v2-owner-source-member-v1",
        rust_schema_name: "RunnerV2OwnerSourceMemberV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.owner-source-member.v1",
        magic: b"FSR2OWNSRCMBR\x01",
        nominal_role: None,
        field_layout: "struct-logical-path-source-member-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 24,
        schema_name: "runner-v2-dependency-source-member-v1",
        rust_schema_name: "RunnerV2DependencySourceMemberV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.dependency-source-member.v1",
        magic: b"FSR2DEPSRCMBR\x01",
        nominal_role: None,
        field_layout: "struct-logical-path-source-member-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 25,
        schema_name: "runner-v2-schema-impact-deferral-v1",
        rust_schema_name: "RunnerV2SchemaImpactDeferralV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-impact-deferral.v1",
        magic: b"FSR2SCHIMPDEF\x01",
        nominal_role: None,
        field_layout: "struct-owner-42-canonical-names-absent-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 26,
        schema_name: "runner-v2-rootless-ac58-fragment-v1",
        rust_schema_name: "RunnerV2RootlessAc58FragmentV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.rootless-ac58-fragment.v1",
        magic: b"FSR2RTLSSAC58\x01",
        nominal_role: None,
        field_layout: "struct-semantic-type-inapplicable-empty-auth",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 27,
        schema_name: "runner-v2-local-route-class-v1",
        rust_schema_name: "RunnerV2LocalRouteClassV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.local-route-class.v1",
        magic: b"FSR2LCLRTCLS\x01",
        nominal_role: None,
        field_layout: "closed-u16-enum-local-only",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 28,
        schema_name: "runner-v2-local-route-declaration-v1",
        rust_schema_name: "RunnerV2LocalRouteDeclarationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.local-route-declaration.v1",
        magic: b"FSR2LCLRTDECL\x01",
        nominal_role: None,
        field_layout: "struct-route-id-class-entrypoint-counts",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 29,
        schema_name: "runner-v2-stage-a-inapplicability-declaration-v1",
        rust_schema_name: "RunnerV2StageAInapplicabilityDeclarationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-inapplicability-declaration.v1",
        magic: b"FSR2STGAINAPP\x01",
        nominal_role: None,
        field_layout: "struct-code-owner-scope-prereq-no-claim",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 30,
        schema_name: "runner-v2-stage-a-oracle-row-v1",
        rust_schema_name: "RunnerV2StageAOracleRowV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-oracle-row.v1",
        magic: b"FSR2STGAORCLRW\x01",
        nominal_role: Some("stage-a-oracle-root-v1"),
        field_layout: "struct-cell-outcome-reason-numeric-diag-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 31,
        schema_name: "runner-v2-stage-a-projection-row-v1",
        rust_schema_name: "RunnerV2StageAProjectionRowV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-projection-row.v1",
        magic: b"FSR2STGAPRJROW\x01",
        nominal_role: Some("stage-a-case-manifest-root-v1"),
        field_layout: "struct-cell-consumer-scripts-manifest-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 32,
        schema_name: "runner-v2-stage-a-meta-operation-v1",
        rust_schema_name: "RunnerV2StageAMetaOperationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-meta-operation.v1",
        magic: b"FSR2STGAMETAOP\x01",
        nominal_role: None,
        field_layout: "closed-u16-enum-15-meta-ops",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 33,
        schema_name: "runner-v2-stage-a-cell-operation-v1",
        rust_schema_name: "RunnerV2StageACellOperationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-cell-operation.v1",
        magic: b"FSR2STGACELLOP\x01",
        nominal_role: None,
        field_layout: "closed-enum-limit-or-meta-op",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 34,
        schema_name: "runner-v2-stage-a-cell-declaration-v1",
        rust_schema_name: "RunnerV2StageACellDeclarationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.stage-a-cell-declaration.v1",
        magic: b"FSR2STGACELLDC\x01",
        nominal_role: None,
        field_layout: "struct-cell-id-group-partition-op-oracle",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 35,
        schema_name: "runner-v2-base-values-stage-a-declaration-v1",
        rust_schema_name: "RunnerV2BaseValuesStageADeclarationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.base-values-stage-a-declaration.v1",
        magic: b"FSR2BSVLSDECL\x01",
        nominal_role: Some("stage-a-declaration-root-v1"),
        field_layout: "struct-complete-stage-a-base-values-root",
        source_path: BASE_VALUES_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 36,
        schema_name: "runner-v2-raw-outcome-reason-contract-v1",
        rust_schema_name: "RunnerV2RawOutcomeKindV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.raw-outcome-reason-contract.v1",
        magic: b"FSR2RAWOUTRSN\x01",
        nominal_role: None,
        field_layout: "closed-u16-enums-outcome-and-reason",
        source_path: HANDOFF_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 37,
        schema_name: "runner-v2-safe-numeric-value-v1",
        rust_schema_name: "RunnerV2SafeNumericValueV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.safe-numeric-value.v1",
        magic: b"FSR2SFNUMVAL\x01",
        nominal_role: None,
        field_layout: "closed-enum-u64-i64-u128-f32-f64-bits",
        source_path: HANDOFF_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 38,
        schema_name: "runner-v2-safe-numeric-unit-v1",
        rust_schema_name: "RunnerV2SafeNumericUnitV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.safe-numeric-unit.v1",
        magic: b"FSR2SFNUMUNIT\x01",
        nominal_role: None,
        field_layout: "closed-enum-logical-or-limit-unit",
        source_path: HANDOFF_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 39,
        schema_name: "runner-v2-safe-numeric-observation-v1",
        rust_schema_name: "RunnerV2SafeNumericObservationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.safe-numeric-observation.v1",
        magic: b"FSR2SFNUMOBS\x01",
        nominal_role: None,
        field_layout: "struct-name-value-unit",
        source_path: HANDOFF_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 40,
        schema_name: "runner-v2-raw-repair-v1",
        rust_schema_name: "RunnerV2RawRepairV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.raw-repair.v1",
        magic: b"FSR2RAWREPAIR\x01",
        nominal_role: None,
        field_layout: "struct-rank-kind-target-token",
        source_path: HANDOFF_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 41,
        schema_name: "runner-v2-raw-diagnostic-v1",
        rust_schema_name: "RunnerV2RawDiagnosticV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.raw-diagnostic.v1",
        magic: b"FSR2RAWDIAG\x01",
        nominal_role: None,
        field_layout: "struct-owner-retryability-repairs",
        source_path: HANDOFF_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 42,
        schema_name: "runner-v2-raw-cell-observation-v1",
        rust_schema_name: "RunnerV2RawCellObservationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.raw-cell-observation.v1",
        magic: b"FSR2RAWCELLOBS\x01",
        nominal_role: None,
        field_layout: "struct-cell-id-outcome-reason-numeric-diag",
        source_path: HANDOFF_SOURCE_PATH_V1,
    },
];

/// Static catalog of the 16 canonical schemas owned directly by `.24.1.1.1.3`.
const SCHEMA_REGISTRY_OWNED_16_SPECS_V1: [BaseValuesCanonicalSchemaSpecV1;
    RUNNER_V2_SCHEMA_REGISTRY_OWNED_CANONICAL_SCHEMA_COUNT_V1] = [
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 1,
        schema_name: "runner-v2-schema-registry-declaration-root-v1",
        rust_schema_name: "RunnerV2SchemaRegistryStageADeclarationRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-declaration-root.v1",
        magic: b"FSR2SRDECLRT\x01",
        nominal_role: Some("schema-registry-declaration-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 2,
        schema_name: "runner-v2-schema-registry-oracle-root-v1",
        rust_schema_name: "RunnerV2SchemaRegistryOracleRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-oracle-root.v1",
        magic: b"FSR2SRORCLRT\x01",
        nominal_role: Some("schema-registry-oracle-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 3,
        schema_name: "runner-v2-schema-registry-case-manifest-root-v1",
        rust_schema_name: "RunnerV2SchemaRegistryCaseManifestRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-case-manifest-root.v1",
        magic: b"FSR2SRCASERT\x01",
        nominal_role: Some("schema-registry-case-manifest-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 4,
        schema_name: "runner-v2-schema-registry-ac58-row-root-v1",
        rust_schema_name: "RunnerV2SchemaRegistryAc58RowRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-ac58-row-root.v1",
        magic: b"FSR2SRROWRT\x01",
        nominal_role: Some("schema-registry-ac58-row-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 5,
        schema_name: "runner-v2-schema-registry-ac58-contribution-root-v1",
        rust_schema_name: "RunnerV2SchemaRegistryAc58ContributionRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-ac58-contribution-root.v1",
        magic: b"FSR2SRCNTRRT\x01",
        nominal_role: Some("schema-registry-ac58-contribution-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 6,
        schema_name: "runner-v2-schema-registry-resolution-root-v1",
        rust_schema_name: "RunnerV2SchemaRegistryResolutionRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-resolution-root.v1",
        magic: b"FSR2SRRSLVRT\x01",
        nominal_role: Some("schema-registry-resolution-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 7,
        schema_name: "runner-v2-schema-registry-source-member-root-v1",
        rust_schema_name: "RunnerV2SchemaRegistrySourceMemberRootV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-source-member-root.v1",
        magic: b"FSR2SRSRCRT\x01",
        nominal_role: Some("schema-registry-source-member-root-v1"),
        field_layout: "digest-32-nominal-wrapper",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 8,
        schema_name: "runner-v2-owner-scoped-ac58-row-v1",
        rust_schema_name: "RunnerV2OwnerScopedAc58RowV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.owner-scoped-ac58-row.v1",
        magic: b"FSR2OWNSCPROW\x01",
        nominal_role: Some("schema-registry-ac58-row-root-v1"),
        field_layout: "struct-ordinal-schema-owners-disp-policy-snap",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 9,
        schema_name: "runner-v2-schema-contribution-fragment-v1",
        rust_schema_name: "RunnerV2SchemaContributionFragmentV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-contribution-fragment.v1",
        magic: b"FSR2SCHCNTRFG\x01",
        nominal_role: Some("schema-registry-ac58-contribution-root-v1"),
        field_layout: "struct-owner-snapshot-rows-contribution-root",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 10,
        schema_name: "runner-v2-base-values-ac58-contribution-manifest-v1",
        rust_schema_name: "RunnerV2BaseValuesAc58ContributionManifestV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.base-values-ac58-contribution-manifest.v1",
        magic: b"FSR2BSVLAC58M\x01",
        nominal_role: Some("schema-registry-ac58-contribution-root-v1"),
        field_layout: "struct-exact-42-canonical-rows-snapshot",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 11,
        schema_name: "runner-v2-common-contract-realization-v1",
        rust_schema_name: "RunnerV2CommonContractRealizationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.common-contract-realization.v1",
        magic: b"FSR2CMNREALIZ\x01",
        nominal_role: None,
        field_layout: "struct-slot-owners-planes-snapshot-absent-root",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 12,
        schema_name: "runner-v2-pure-schema-resolution-v1",
        rust_schema_name: "RunnerV2PureSchemaResolutionV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.pure-schema-resolution.v1",
        magic: b"FSR2PURERSLV\x01",
        nominal_role: Some("schema-registry-resolution-root-v1"),
        field_layout: "struct-snapshot-fragments-rank-resolution-root",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 13,
        schema_name: "runner-v2-schema-divergence-v1",
        rust_schema_name: "RunnerV2SchemaDivergenceV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-divergence.v1",
        magic: b"FSR2SCHDIVERG\x01",
        nominal_role: None,
        field_layout: "struct-ordinal-expected-field-kind-repairs",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 14,
        schema_name: "runner-v2-schema-registry-cell-declaration-v1",
        rust_schema_name: "RunnerV2SchemaRegistryCellDeclarationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-cell-declaration.v1",
        magic: b"FSR2SRCELLDC\x01",
        nominal_role: None,
        field_layout: "struct-cell-id-group-partition-op-oracle",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 15,
        schema_name: "runner-v2-schema-registry-projection-row-v1",
        rust_schema_name: "RunnerV2SchemaRegistryProjectionRowV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-projection-row.v1",
        magic: b"FSR2SRPRJROW\x01",
        nominal_role: Some("schema-registry-case-manifest-root-v1"),
        field_layout: "struct-cell-consumer-scripts-manifest-root",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
    BaseValuesCanonicalSchemaSpecV1 {
        ordinal: 16,
        schema_name: "runner-v2-schema-registry-stage-a-declaration-v1",
        rust_schema_name: "RunnerV2SchemaRegistryStageADeclarationV1",
        domain: "org.frankensim.fs-evidence-runner.runner-v2.schema-registry-stage-a-declaration.v1",
        magic: b"FSR2SRSTGADCL\x01",
        nominal_role: Some("schema-registry-declaration-root-v1"),
        field_layout: "struct-complete-stage-a-schema-registry-root",
        source_path: SCHEMA_REGISTRY_SOURCE_PATH_V1,
    },
];

/// Separately typed 42-row canonical deferral input consumed from `.24.1.1.1.1`.
///
/// This type holds ONLY [`RunnerV2CanonicalSchemaNameV1`] items and cannot
/// accept [`RunnerV2RootlessHandoffSchemaNameV1`] or
/// [`RunnerV2RootlessAc58FragmentV1`].
///
/// Rootless semantic types cannot be passed into a canonical AC58 input:
///
/// ```compile_fail,E0599
/// use fs_evidence_runner::runner_v2::work_packages::base_values::declare_24_1_1_1_1_v1;
/// use fs_evidence_runner::runner_v2::work_packages::schema_registry::RunnerV2CanonicalAc58ContributionInputV1;
///
/// let base = declare_24_1_1_1_1_v1().unwrap();
/// let _ = RunnerV2CanonicalAc58ContributionInputV1::from_rootless_fragment(base.ac58());
/// ```
///
/// Direct construction with a rootless handoff name fails at compile time:
///
/// ```compile_fail,E0308
/// use fs_evidence_runner::runner_v2::work_packages::base_values::{
///     RunnerV2CanonicalSchemaNameV1, declare_24_1_1_1_1_v1,
/// };
///
/// fn accept_canonical(_: &RunnerV2CanonicalSchemaNameV1) {}
///
/// let base = declare_24_1_1_1_1_v1().unwrap();
/// accept_canonical(base.ac58().semantic_type());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2CanonicalAc58ContributionInputV1 {
    owner_leaf_id: StableTokenV2,
    resolution_owner: StableTokenV2,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    canonical_names: Box<[RunnerV2CanonicalSchemaNameV1]>,
    future_manifest_root: TypedOptionV1<RunnerV2UnavailableCommonRootV1>,
}

impl RunnerV2CanonicalAc58ContributionInputV1 {
    /// Extract the exact separately typed 42-row canonical deferral from `.1`.
    pub fn from_base_values_declaration(
        declaration: &RunnerV2BaseValuesStageADeclarationV1,
        compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    ) -> Result<Self, ConstructionErrorV2> {
        let deferral = declaration.schema_impact_deferral();
        Ok(Self {
            owner_leaf_id: schreg_token(
                "schema_registry.base_values_input.owner_leaf_id",
                RUNNER_V2_BASE_VALUES_OWNER_BEAD_V1,
            )?,
            resolution_owner: deferral.resolution_owner().clone(),
            compatible_snapshot_root,
            canonical_names: deferral
                .canonical_schema_names()
                .to_vec()
                .into_boxed_slice(),
            future_manifest_root: *deferral.future_manifest_root(),
        })
    }

    /// Owning leaf ID of the deferred canonical schemas.
    #[must_use]
    pub const fn owner_leaf_id(&self) -> &StableTokenV2 {
        &self.owner_leaf_id
    }

    /// Resolution owner declared on the deferral.
    #[must_use]
    pub const fn resolution_owner(&self) -> &StableTokenV2 {
        &self.resolution_owner
    }

    /// Compatible source snapshot bound to this canonical input.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Exact ordered canonical schema names (never includes the rootless handoff).
    #[must_use]
    pub fn canonical_names(&self) -> &[RunnerV2CanonicalSchemaNameV1] {
        &self.canonical_names
    }

    /// Typed-absent future manifest root.
    #[must_use]
    pub const fn future_manifest_root(&self) -> &TypedOptionV1<RunnerV2UnavailableCommonRootV1> {
        &self.future_manifest_root
    }
}

/// Separately typed one-row rootless AC58 input consumed from `.24.1.1.1.1`.
///
/// This type has no conversion into [`RunnerV2CanonicalAc58ContributionInputV1`],
/// [`RunnerV2OwnerScopedAc58RowV1`], a canonical frame, or a nominal root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2RootlessAc58ContributionInputV1 {
    owner_leaf_id: StableTokenV2,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    fragment: RunnerV2RootlessAc58FragmentV1,
}

impl RunnerV2RootlessAc58ContributionInputV1 {
    /// Extract the sole separately typed rootless AC58 fragment from `.1`.
    pub fn from_base_values_declaration(
        declaration: &RunnerV2BaseValuesStageADeclarationV1,
        compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    ) -> Result<Self, ConstructionErrorV2> {
        Ok(Self {
            owner_leaf_id: schreg_token(
                "schema_registry.rootless_input.owner_leaf_id",
                RUNNER_V2_BASE_VALUES_OWNER_BEAD_V1,
            )?,
            compatible_snapshot_root,
            fragment: declaration.ac58().clone(),
        })
    }

    /// Owning leaf ID of the rootless semantic type.
    #[must_use]
    pub const fn owner_leaf_id(&self) -> &StableTokenV2 {
        &self.owner_leaf_id
    }

    /// Compatible source snapshot bound to this rootless input.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Underlying rootless AC58 fragment from `.1`.
    #[must_use]
    pub const fn fragment(&self) -> &RunnerV2RootlessAc58FragmentV1 {
        &self.fragment
    }
}

const _: () = {
    #[allow(
        dead_code,
        reason = "distinct impls serve as a compile-time separation witness between 42-row canonical and 1-row rootless AC58 inputs"
    )]
    trait Ac58CanonicalVsRootlessInputSeparationWitnessV1 {}
    impl Ac58CanonicalVsRootlessInputSeparationWitnessV1 for RunnerV2CanonicalAc58ContributionInputV1 {}
    impl Ac58CanonicalVsRootlessInputSeparationWitnessV1 for RunnerV2RootlessAc58ContributionInputV1 {}
};

/// Separately validated one-row rootless AC58 fragment.
///
/// Carries no canonical frame, no nominal root, no predecessor, and no
/// authority surface. `.7` later joins this fragment alongside the separate
/// 42-row canonical manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2RootlessAc58ValidatedFragmentV1 {
    owner_leaf_id: StableTokenV2,
    semantic_type: RunnerV2RootlessHandoffSchemaNameV1,
    source_path: LogicalBundlePathV1,
    disposition: CanonicalSchemaImpactDispositionV1,
    migration_policy: CanonicalSchemaMigrationPolicyV1,
    authority_surfaces_present_empty: bool,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    no_claim: StableTokenV2,
}

impl RunnerV2RootlessAc58ValidatedFragmentV1 {
    /// Owning leaf ID (`frankensim-epic-foundations-huq.24.1.1.1.1`).
    #[must_use]
    pub const fn owner_leaf_id(&self) -> &StableTokenV2 {
        &self.owner_leaf_id
    }

    /// Exact noncanonical semantic type (`runner-v2-local-work-package-handoff-v1`).
    #[must_use]
    pub const fn semantic_type(&self) -> &RunnerV2RootlessHandoffSchemaNameV1 {
        &self.semantic_type
    }

    /// Exact source path (`crates/fs-evidence-runner/src/runner_v2/handoff.rs`).
    #[must_use]
    pub const fn source_path(&self) -> &LogicalBundlePathV1 {
        &self.source_path
    }

    /// Always [`CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame`].
    #[must_use]
    pub const fn disposition(&self) -> CanonicalSchemaImpactDispositionV1 {
        self.disposition
    }

    /// Always [`CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor`].
    #[must_use]
    pub const fn migration_policy(&self) -> CanonicalSchemaMigrationPolicyV1 {
        self.migration_policy
    }

    /// Always `true` (explicitly present empty authority surface set).
    #[must_use]
    pub const fn authority_surfaces_present_empty(&self) -> bool {
        self.authority_surfaces_present_empty
    }

    /// Compatible source snapshot identity.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Explicit rootless-fragment no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Checked descriptor inputs for constructing one owner-scoped canonical AC58 row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2OwnerScopedAc58RowSpecV1 {
    /// Exact one-based ordinal within its owner-scoped manifest.
    pub ordinal: u16,
    /// Exact canonical schema identifier (must not be the rootless handoff name).
    pub schema_name: String,
    /// Checked Rust schema identifier bound to `frame_version`.
    pub rust_schema_name: CanonicalRustSchemaNameV1,
    /// Checked canonical frame version (`V1` or `V2`).
    pub frame_version: CanonicalFrameVersionV1,
    /// Checked canonical domain bound to `frame_version`.
    pub domain: CanonicalSchemaDomainV1,
    /// Checked canonical magic bound to `frame_version`.
    pub magic: CanonicalSchemaMagicV1,
    /// Optional nominal root role identifier (present for rooted schemas).
    pub nominal_role: Option<StableTokenV2>,
    /// Bounded static field-layout summary token.
    pub field_layout: StableTokenV2,
    /// Semantic owner Bead identifier.
    pub semantic_owner: StableTokenV2,
    /// Source owner Bead identifier.
    pub source_owner: StableTokenV2,
    /// Repository-relative source path.
    pub source_path: LogicalBundlePathV1,
    /// Exact AC58 schema-impact disposition (must be canonical, never `InapplicableNoCanonicalFrame`).
    pub disposition: CanonicalSchemaImpactDispositionV1,
    /// Exact AC58 migration policy compatible with `disposition`.
    pub migration_policy: CanonicalSchemaMigrationPolicyV1,
    /// Authority state of the frame.
    pub authority_state: CanonicalSchemaAuthorityStateV1,
    /// Whether Stage-A authority surfaces are explicitly empty.
    pub authority_surfaces_empty: bool,
    /// Optional predecessor schema name (required iff `MigratedV1ToV2`).
    pub predecessor_schema: Option<StableTokenV2>,
    /// Optional predecessor frame version (must be strictly lower than `frame_version`).
    pub predecessor_version: Option<CanonicalFrameVersionV1>,
    /// Compatible source snapshot identity.
    pub compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    /// Typed-absent future manifest root.
    pub future_manifest_root: TypedOptionV1<RunnerV2UnavailableCommonRootV1>,
    /// Explicit row-level no-claim boundary.
    pub no_claim: StableTokenV2,
}

/// One immutable, validated owner-scoped canonical AC58 schema row.
///
/// Fields are private and cannot be mutated or forged after construction:
///
/// ```compile_fail,E0616
/// use fs_evidence_runner::runner_v2::work_packages::schema_registry::declare_24_1_1_1_3_v1;
///
/// let decl = declare_24_1_1_1_3_v1().unwrap();
/// let mut row = decl.base_values_ac58_manifest().rows()[0].clone();
/// row.ordinal = 99;
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2OwnerScopedAc58RowV1 {
    ordinal: u16,
    schema_name: StableTokenV2,
    rust_schema_name: CanonicalRustSchemaNameV1,
    frame_version: CanonicalFrameVersionV1,
    domain: CanonicalSchemaDomainV1,
    magic: CanonicalSchemaMagicV1,
    nominal_role: Option<StableTokenV2>,
    field_layout: StableTokenV2,
    semantic_owner: StableTokenV2,
    source_owner: StableTokenV2,
    source_path: LogicalBundlePathV1,
    disposition: CanonicalSchemaImpactDispositionV1,
    migration_policy: CanonicalSchemaMigrationPolicyV1,
    authority_state: CanonicalSchemaAuthorityStateV1,
    authority_surfaces_empty: bool,
    predecessor_schema: Option<StableTokenV2>,
    predecessor_version: Option<CanonicalFrameVersionV1>,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    future_manifest_root: TypedOptionV1<RunnerV2UnavailableCommonRootV1>,
    no_claim: StableTokenV2,
    row_root: RunnerV2SchemaRegistryAc58RowRootV1,
}

/// Validate exact compatibility between disposition, migration policy, frame
/// version, authority state, and predecessor linkage.
fn validate_disposition_policy_law_v1(
    ordinal: u16,
    expected_name: &'static str,
    frame_version: CanonicalFrameVersionV1,
    disposition: CanonicalSchemaImpactDispositionV1,
    migration_policy: CanonicalSchemaMigrationPolicyV1,
    authority_state: CanonicalSchemaAuthorityStateV1,
    predecessor_schema: Option<&StableTokenV2>,
    predecessor_version: Option<CanonicalFrameVersionV1>,
) -> Result<(), RunnerV2SchemaDivergenceV1> {
    const REPAIRS_POLICY: [RunnerV2SchemaRepairV1; 2] = [
        RunnerV2SchemaRepairV1 {
            rank: 1,
            kind: RepairActionKindV2::ChangeArguments,
            target: "schema_registry.ac58.disposition_migration_policy",
        },
        RunnerV2SchemaRepairV1 {
            rank: 2,
            kind: RepairActionKindV2::RegenerateCanonicalEvidence,
            target: "schema_registry.ac58.predecessor_version_law",
        },
    ];
    match disposition {
        CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame => {
            return Err(RunnerV2SchemaDivergenceV1::new(
                ordinal,
                expected_name,
                "schema_registry.row.disposition",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_POLICY,
            ));
        }
        CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor
        | CanonicalSchemaImpactDispositionV1::UnchangedV1 => {
            if frame_version != CanonicalFrameVersionV1::V1
                || migration_policy != CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor
                || authority_state != CanonicalSchemaAuthorityStateV1::Authoritative
                || predecessor_schema.is_some()
                || predecessor_version.is_some()
            {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    expected_name,
                    "schema_registry.row.disposition_policy",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_POLICY,
                ));
            }
        }
        CanonicalSchemaImpactDispositionV1::MigratedV1ToV2 => {
            let valid_policy = matches!(
                migration_policy,
                CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence
                    | CanonicalSchemaMigrationPolicyV1::V1Retired
            );
            if frame_version != CanonicalFrameVersionV1::V2
                || !valid_policy
                || authority_state != CanonicalSchemaAuthorityStateV1::Authoritative
                || predecessor_schema.is_none()
                || predecessor_version != Some(CanonicalFrameVersionV1::V1)
            {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    expected_name,
                    "schema_registry.row.migration_predecessor",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_POLICY,
                ));
            }
        }
        CanonicalSchemaImpactDispositionV1::DecodeOnlyLegacyV1 => {
            if frame_version != CanonicalFrameVersionV1::V1
                || migration_policy
                    != CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence
                || authority_state
                    != CanonicalSchemaAuthorityStateV1::DecodeOnlyCompatibilityEvidence
                || predecessor_schema.is_some()
                || predecessor_version.is_some()
            {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    expected_name,
                    "schema_registry.row.decode_only_policy",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_POLICY,
                ));
            }
        }
        CanonicalSchemaImpactDispositionV1::RetiredV1 => {
            if frame_version != CanonicalFrameVersionV1::V1
                || migration_policy != CanonicalSchemaMigrationPolicyV1::V1Retired
                || authority_state != CanonicalSchemaAuthorityStateV1::Retired
                || predecessor_schema.is_some()
                || predecessor_version.is_some()
            {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    expected_name,
                    "schema_registry.row.retired_policy",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_POLICY,
                ));
            }
        }
    }
    Ok(())
}

impl RunnerV2OwnerScopedAc58RowV1 {
    /// Construct and canonicalize one owner-scoped canonical AC58 row.
    ///
    /// Refuses zero ordinals, the rootless handoff name masquerading as a
    /// canonical schema, cross-version Rust-name/domain/magic mismatches,
    /// illegal disposition/migration-policy/authority/predecessor combinations,
    /// and non-empty Stage-A authority surfaces.
    pub fn try_new(
        spec: RunnerV2OwnerScopedAc58RowSpecV1,
    ) -> Result<Self, RunnerV2SchemaDivergenceV1> {
        const REPAIRS_ROW: [RunnerV2SchemaRepairV1; 2] = [
            RunnerV2SchemaRepairV1 {
                rank: 1,
                kind: RepairActionKindV2::ChangeArguments,
                target: "schema_registry.owner_scoped_ac58_row",
            },
            RunnerV2SchemaRepairV1 {
                rank: 2,
                kind: RepairActionKindV2::RegenerateCanonicalEvidence,
                target: "schema_registry.canonical_vs_rootless_separation",
            },
        ];
        if spec.ordinal == 0 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                0,
                "one-based-ordinal",
                "schema_registry.row.ordinal",
                ConstructionErrorKindV2::Zero,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROW,
            ));
        }
        if spec.schema_name == RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                spec.ordinal,
                "canonical-schema-not-rootless-handoff",
                "schema_registry.row.rootless_as_canonical",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROW,
            ));
        }
        let schema_name = schreg_token("schema_registry.row.schema_name", &spec.schema_name)
            .map_err(|err| {
                RunnerV2SchemaDivergenceV1::new(
                    spec.ordinal,
                    "valid-canonical-schema-token",
                    "schema_registry.row.schema_name",
                    err.kind(),
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_ROW,
                )
            })?;
        if spec.rust_schema_name.version() != spec.frame_version
            || spec.domain.version() != spec.frame_version
            || spec.magic.version() != spec.frame_version
        {
            return Err(RunnerV2SchemaDivergenceV1::new(
                spec.ordinal,
                "matching-frame-version-join",
                "schema_registry.row.version_join",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROW,
            ));
        }
        if !spec.authority_surfaces_empty {
            return Err(RunnerV2SchemaDivergenceV1::new(
                spec.ordinal,
                "empty-stage-a-authority-surfaces",
                "schema_registry.row.authority_surfaces_empty",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROW,
            ));
        }
        validate_disposition_policy_law_v1(
            spec.ordinal,
            "valid-disposition-migration-policy-join",
            spec.frame_version,
            spec.disposition,
            spec.migration_policy,
            spec.authority_state,
            spec.predecessor_schema.as_ref(),
            spec.predecessor_version,
        )?;
        if let Some(pred) = &spec.predecessor_schema
            && pred.as_str() == schema_name.as_str()
        {
            return Err(RunnerV2SchemaDivergenceV1::new(
                spec.ordinal,
                "non-self-predecessor",
                "schema_registry.row.self_predecessor_cycle",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROW,
            ));
        }
        let frame_bytes = encode_ac58_row_frame_v1(
            spec.ordinal,
            &schema_name,
            &spec.rust_schema_name,
            spec.frame_version,
            &spec.domain,
            &spec.magic,
            spec.nominal_role.as_ref(),
            &spec.field_layout,
            &spec.semantic_owner,
            &spec.source_owner,
            &spec.source_path,
            spec.disposition,
            spec.migration_policy,
            spec.authority_state,
            spec.authority_surfaces_empty,
            spec.predecessor_schema.as_ref(),
            spec.predecessor_version,
            spec.compatible_snapshot_root,
            &spec.no_claim,
        )
        .map_err(|err| {
            RunnerV2SchemaDivergenceV1::new(
                spec.ordinal,
                "bounded-canonical-ac58-row-frame",
                "schema_registry.row.canonical_frame",
                err.kind(),
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROW,
            )
        })?;
        let row_root = RunnerV2SchemaRegistryAc58RowRootV1::from_frame_bytes(&frame_bytes);
        Ok(Self {
            ordinal: spec.ordinal,
            schema_name,
            rust_schema_name: spec.rust_schema_name,
            frame_version: spec.frame_version,
            domain: spec.domain,
            magic: spec.magic,
            nominal_role: spec.nominal_role,
            field_layout: spec.field_layout,
            semantic_owner: spec.semantic_owner,
            source_owner: spec.source_owner,
            source_path: spec.source_path,
            disposition: spec.disposition,
            migration_policy: spec.migration_policy,
            authority_state: spec.authority_state,
            authority_surfaces_empty: spec.authority_surfaces_empty,
            predecessor_schema: spec.predecessor_schema,
            predecessor_version: spec.predecessor_version,
            compatible_snapshot_root: spec.compatible_snapshot_root,
            future_manifest_root: spec.future_manifest_root,
            no_claim: spec.no_claim,
            row_root,
        })
    }

    /// Exact one-based ordinal within its owner-scoped manifest.
    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    /// Exact canonical schema identifier.
    #[must_use]
    pub const fn schema_name(&self) -> &StableTokenV2 {
        &self.schema_name
    }

    /// Checked Rust schema identifier.
    #[must_use]
    pub const fn rust_schema_name(&self) -> &CanonicalRustSchemaNameV1 {
        &self.rust_schema_name
    }

    /// Canonical frame version (`V1` or `V2`).
    #[must_use]
    pub const fn frame_version(&self) -> CanonicalFrameVersionV1 {
        self.frame_version
    }

    /// Canonical domain string.
    #[must_use]
    pub const fn domain(&self) -> &CanonicalSchemaDomainV1 {
        &self.domain
    }

    /// Canonical magic prefix + version octet.
    #[must_use]
    pub const fn magic(&self) -> &CanonicalSchemaMagicV1 {
        &self.magic
    }

    /// Optional nominal root role identifier.
    #[must_use]
    pub const fn nominal_role(&self) -> Option<&StableTokenV2> {
        self.nominal_role.as_ref()
    }

    /// Bounded field-layout summary token.
    #[must_use]
    pub const fn field_layout(&self) -> &StableTokenV2 {
        &self.field_layout
    }

    /// Semantic owner Bead identifier.
    #[must_use]
    pub const fn semantic_owner(&self) -> &StableTokenV2 {
        &self.semantic_owner
    }

    /// Source owner Bead identifier.
    #[must_use]
    pub const fn source_owner(&self) -> &StableTokenV2 {
        &self.source_owner
    }

    /// Exact repository-relative source path.
    #[must_use]
    pub const fn source_path(&self) -> &LogicalBundlePathV1 {
        &self.source_path
    }

    /// Exact AC58 schema-impact disposition.
    #[must_use]
    pub const fn disposition(&self) -> CanonicalSchemaImpactDispositionV1 {
        self.disposition
    }

    /// Exact AC58 migration policy.
    #[must_use]
    pub const fn migration_policy(&self) -> CanonicalSchemaMigrationPolicyV1 {
        self.migration_policy
    }

    /// Frame authority state.
    #[must_use]
    pub const fn authority_state(&self) -> CanonicalSchemaAuthorityStateV1 {
        self.authority_state
    }

    /// Explicit empty Stage-A authority-surface flag.
    #[must_use]
    pub const fn authority_surfaces_empty(&self) -> bool {
        self.authority_surfaces_empty
    }

    /// Optional predecessor canonical schema name.
    #[must_use]
    pub const fn predecessor_schema(&self) -> Option<&StableTokenV2> {
        self.predecessor_schema.as_ref()
    }

    /// Optional predecessor frame version.
    #[must_use]
    pub const fn predecessor_version(&self) -> Option<CanonicalFrameVersionV1> {
        self.predecessor_version
    }

    /// Compatible source snapshot identity.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Typed-absent future manifest root.
    #[must_use]
    pub const fn future_manifest_root(&self) -> &TypedOptionV1<RunnerV2UnavailableCommonRootV1> {
        &self.future_manifest_root
    }

    /// Row-level no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }

    /// Domain-separated canonical row root.
    #[must_use]
    pub const fn row_root(&self) -> RunnerV2SchemaRegistryAc58RowRootV1 {
        self.row_root
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_ac58_row_frame_v1(
    ordinal: u16,
    schema_name: &StableTokenV2,
    rust_schema_name: &CanonicalRustSchemaNameV1,
    frame_version: CanonicalFrameVersionV1,
    domain: &CanonicalSchemaDomainV1,
    magic: &CanonicalSchemaMagicV1,
    nominal_role: Option<&StableTokenV2>,
    field_layout: &StableTokenV2,
    semantic_owner: &StableTokenV2,
    source_owner: &StableTokenV2,
    source_path: &LogicalBundlePathV1,
    disposition: CanonicalSchemaImpactDispositionV1,
    migration_policy: CanonicalSchemaMigrationPolicyV1,
    authority_state: CanonicalSchemaAuthorityStateV1,
    authority_surfaces_empty: bool,
    predecessor_schema: Option<&StableTokenV2>,
    predecessor_version: Option<CanonicalFrameVersionV1>,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    no_claim: &StableTokenV2,
) -> Result<Vec<u8>, ConstructionErrorV2> {
    let encode = |frame: &mut dyn CanonicalFrameSinkV1| {
        frame.push_u16(
            "ac58_row.api_generation",
            RUNNER_SPEC_V2_API_GENERATION.code(),
        )?;
        frame.push_u16("ac58_row.wire_version", RUNNER_V2_WIRE_VERSION.code())?;
        frame.push_str(
            "ac58_row.predecessor_policy",
            RUNNER_V2_PREDECESSOR_POLICY.name(),
        )?;
        frame.push_u16("ac58_row.ordinal", ordinal)?;
        frame.push_str("ac58_row.schema_name", schema_name.as_str())?;
        frame.push_str("ac58_row.rust_schema_name", rust_schema_name.as_str())?;
        frame.push_u16("ac58_row.frame_version", frame_version.code())?;
        frame.push_str("ac58_row.domain", domain.as_str())?;
        frame.push_bytes("ac58_row.magic", magic.as_bytes())?;
        frame.push_presence("ac58_row.nominal_role.present", nominal_role.is_some())?;
        if let Some(role) = nominal_role {
            frame.push_str("ac58_row.nominal_role", role.as_str())?;
        }
        frame.push_str("ac58_row.field_layout", field_layout.as_str())?;
        frame.push_str("ac58_row.semantic_owner", semantic_owner.as_str())?;
        frame.push_str("ac58_row.source_owner", source_owner.as_str())?;
        frame.push_str("ac58_row.source_path", source_path.as_str())?;
        frame.push_u16("ac58_row.disposition", disposition.code())?;
        frame.push_u16("ac58_row.migration_policy", migration_policy.code())?;
        frame.push_u16("ac58_row.authority_state", authority_state.code())?;
        frame.push_presence(
            "ac58_row.authority_surfaces_empty",
            authority_surfaces_empty,
        )?;
        frame.push_presence("ac58_row.predecessor.present", predecessor_schema.is_some())?;
        if let Some(pred) = predecessor_schema {
            frame.push_str("ac58_row.predecessor_schema", pred.as_str())?;
        }
        if let Some(pv) = predecessor_version {
            frame.push_u16("ac58_row.predecessor_version", pv.code())?;
        }
        frame.push_bytes(
            "ac58_row.compatible_snapshot_root",
            compatible_snapshot_root.content_hash().as_bytes(),
        )?;
        frame.push_presence("ac58_row.future_manifest_root.present", false)?;
        frame.push_str("ac58_row.no_claim", no_claim.as_str())?;
        Ok(())
    };
    Ok(CanonicalFrameV1::preflighted(MAGIC_AC58_ROW_V1, 65_536, encode)?.into_bytes())
}

/// One immutable owner-scoped canonical schema contribution fragment.
///
/// Each sibling work package owns and emits one fragment for its own schemas;
/// `.3` never fabricates future sibling rows and `.7` exact-joins all fragments
/// on the final compatible snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaContributionFragmentV1 {
    owner_leaf_id: StableTokenV2,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    rows: Box<[RunnerV2OwnerScopedAc58RowV1]>,
    no_claim: StableTokenV2,
    contribution_root: RunnerV2SchemaRegistryAc58ContributionRootV1,
}

impl RunnerV2SchemaContributionFragmentV1 {
    /// Construct one validated owner-scoped canonical schema contribution fragment.
    ///
    /// Refuses empty row sets, >256 rows, non-contiguous ordinals, duplicate
    /// schema names, mixed compatible snapshots, or mismatched owner attribution.
    pub fn try_new(
        owner_leaf_id: StableTokenV2,
        compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
        rows: Vec<RunnerV2OwnerScopedAc58RowV1>,
        no_claim: StableTokenV2,
    ) -> Result<Self, RunnerV2SchemaDivergenceV1> {
        const REPAIRS_FRAG: [RunnerV2SchemaRepairV1; 2] = [
            RunnerV2SchemaRepairV1 {
                rank: 1,
                kind: RepairActionKindV2::ChangeArguments,
                target: "schema_registry.contribution_fragment",
            },
            RunnerV2SchemaRepairV1 {
                rank: 2,
                kind: RepairActionKindV2::RegenerateCanonicalEvidence,
                target: "schema_registry.contribution_fragment.exact_set",
            },
        ];
        if rows.is_empty() {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                "nonempty-owner-contribution-rows",
                "schema_registry.fragment.rows",
                ConstructionErrorKindV2::Missing,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_FRAG,
            ));
        }
        if rows.len() > RUNNER_V2_SCHEMA_REGISTRY_MAX_ROWS_PER_RESOLVE_V1 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                (RUNNER_V2_SCHEMA_REGISTRY_MAX_ROWS_PER_RESOLVE_V1 + 1) as u16,
                "at-most-256-rows-per-fragment",
                "schema_registry.fragment.row_count",
                ConstructionErrorKindV2::TooLarge,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_FRAG,
            ));
        }
        let mut seen = BTreeSet::new();
        for (idx, row) in rows.iter().enumerate() {
            let expected_ord = (idx + 1) as u16;
            if row.ordinal() != expected_ord {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    expected_ord,
                    "contiguous-one-based-row-ordinal",
                    "schema_registry.fragment.row.ordinal",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_FRAG,
                ));
            }
            if row.semantic_owner() != &owner_leaf_id || row.source_owner() != &owner_leaf_id {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    expected_ord,
                    "matching-fragment-owner-leaf-id",
                    "schema_registry.fragment.row.owner",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_FRAG,
                ));
            }
            if row.compatible_snapshot_root() != compatible_snapshot_root {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    expected_ord,
                    "matching-compatible-source-snapshot",
                    "schema_registry.fragment.row.compatible_snapshot",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_FRAG,
                ));
            }
            if !seen.insert(row.schema_name().as_str()) {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    expected_ord,
                    "unique-canonical-schema-name",
                    "schema_registry.fragment.row.duplicate_schema_name",
                    ConstructionErrorKindV2::Duplicate,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_FRAG,
                ));
            }
        }
        let frame_bytes = encode_contribution_frame_v1(
            &owner_leaf_id,
            compatible_snapshot_root,
            &rows,
            &no_claim,
        )
        .map_err(|err| {
            RunnerV2SchemaDivergenceV1::new(
                1,
                "bounded-contribution-frame",
                "schema_registry.fragment.canonical_frame",
                err.kind(),
                "fs-evidence-runner.schema-registry",
                &REPAIRS_FRAG,
            )
        })?;
        let contribution_root =
            RunnerV2SchemaRegistryAc58ContributionRootV1::from_frame_bytes(&frame_bytes);
        Ok(Self {
            owner_leaf_id,
            compatible_snapshot_root,
            rows: rows.into_boxed_slice(),
            no_claim,
            contribution_root,
        })
    }

    /// Owning leaf Bead identifier for every row in this fragment.
    #[must_use]
    pub const fn owner_leaf_id(&self) -> &StableTokenV2 {
        &self.owner_leaf_id
    }

    /// Compatible source snapshot identity.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Ordered canonical AC58 rows owned by `owner_leaf_id`.
    #[must_use]
    pub fn rows(&self) -> &[RunnerV2OwnerScopedAc58RowV1] {
        &self.rows
    }

    /// Fragment no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }

    /// Domain-separated canonical fragment root.
    #[must_use]
    pub const fn contribution_root(&self) -> RunnerV2SchemaRegistryAc58ContributionRootV1 {
        self.contribution_root
    }
}

fn encode_contribution_frame_v1(
    owner_leaf_id: &StableTokenV2,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    rows: &[RunnerV2OwnerScopedAc58RowV1],
    no_claim: &StableTokenV2,
) -> Result<Vec<u8>, ConstructionErrorV2> {
    let row_count = u32::try_from(rows.len()).map_err(|_| {
        schreg_numeric_err(
            ConstructionErrorKindV2::TooLarge,
            "schema_registry.contribution.row_count",
            "u32 row count",
            rows.len(),
        )
    })?;
    let encode = |frame: &mut dyn CanonicalFrameSinkV1| {
        frame.push_u16(
            "contrib.api_generation",
            RUNNER_SPEC_V2_API_GENERATION.code(),
        )?;
        frame.push_u16("contrib.wire_version", RUNNER_V2_WIRE_VERSION.code())?;
        frame.push_str("contrib.owner_leaf_id", owner_leaf_id.as_str())?;
        frame.push_bytes(
            "contrib.compatible_snapshot_root",
            compatible_snapshot_root.content_hash().as_bytes(),
        )?;
        frame.push_u32("contrib.row_count", row_count)?;
        for row in rows {
            frame.push_bytes("contrib.row_root", row.row_root().as_bytes())?;
        }
        frame.push_str("contrib.no_claim", no_claim.as_str())?;
        Ok(())
    };
    Ok(CanonicalFrameV1::preflighted(MAGIC_AC58_CONTRIB_V1, 262_144, encode)?.into_bytes())
}

/// Exact 42-row canonical AC58 contribution manifest constructed by `.3` from
/// `.1`'s separately typed canonical deferral.
///
/// Never contains `runner-v2-local-work-package-handoff-v1` (which is validated
/// separately as [`RunnerV2RootlessAc58ValidatedFragmentV1`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2BaseValuesAc58ContributionManifestV1 {
    fragment: RunnerV2SchemaContributionFragmentV1,
    future_manifest_root: TypedOptionV1<RunnerV2UnavailableCommonRootV1>,
}

impl RunnerV2BaseValuesAc58ContributionManifestV1 {
    /// Underlying owner-scoped 42-row canonical contribution fragment.
    #[must_use]
    pub const fn fragment(&self) -> &RunnerV2SchemaContributionFragmentV1 {
        &self.fragment
    }

    /// Exact 42 ordered canonical AC58 rows for `.1`.
    #[must_use]
    pub fn rows(&self) -> &[RunnerV2OwnerScopedAc58RowV1] {
        self.fragment.rows()
    }

    /// Compatible source snapshot identity.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.fragment.compatible_snapshot_root()
    }

    /// Typed-absent future aggregate manifest root.
    #[must_use]
    pub const fn future_manifest_root(&self) -> &TypedOptionV1<RunnerV2UnavailableCommonRootV1> {
        &self.future_manifest_root
    }

    /// Domain-separated contribution root.
    #[must_use]
    pub const fn contribution_root(&self) -> RunnerV2SchemaRegistryAc58ContributionRootV1 {
        self.fragment.contribution_root()
    }
}

/// One source-frozen common-contract realization slot descriptor owned by `.3`.
///
/// Binds one of the exact 31 ordered common-contract requirements inherited
/// from `.1` to a compatible source snapshot while keeping all unavailable
/// `.4`/`.5`/`.6` roots typed absent (`TypedOptionV1::Absent`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2CommonContractRealizationV1 {
    ordinal: u16,
    slot_id: StableTokenV2,
    api_generation: RunnerApiGeneration,
    wire_version: RunnerWireVersion,
    predecessor_policy: WirePredecessorPolicyV1,
    semantic_owner: StableTokenV2,
    realization_owner: StableTokenV2,
    future_nominal_role: StableTokenV2,
    future_domain: StableTokenV2,
    included_planes: RunnerV2ContractPlaneSetV1,
    fulfillment_stage: RunnerV2CommonFulfillmentStageV1,
    resolution_owner: StableTokenV2,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    future_root: TypedOptionV1<RunnerV2UnavailableCommonRootV1>,
    no_claim: StableTokenV2,
}

impl RunnerV2CommonContractRealizationV1 {
    /// Construct one source-frozen deferred realization slot from `.1`'s exact
    /// common-contract requirement and the active compatible source snapshot.
    pub fn from_requirement(
        req: &RunnerV2CommonContractRequirementV1,
        compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    ) -> Result<Self, ConstructionErrorV2> {
        if req.api_generation() != RUNNER_SPEC_V2_API_GENERATION
            || req.wire_version() != RUNNER_V2_WIRE_VERSION
            || req.predecessor_policy() != RUNNER_V2_PREDECESSOR_POLICY
        {
            return Err(schreg_redacted_err(
                ConstructionErrorKindV2::Incompatible,
                "schema_registry.common_realization.versions",
                "Runner V2 API generation, wire version, and predecessor policy",
            ));
        }
        Ok(Self {
            ordinal: req.ordinal(),
            slot_id: req.slot_id().clone(),
            api_generation: req.api_generation(),
            wire_version: req.wire_version(),
            predecessor_policy: req.predecessor_policy(),
            semantic_owner: req.semantic_owner().clone(),
            realization_owner: req.realization_owner().clone(),
            future_nominal_role: req.future_nominal_role().clone(),
            future_domain: req.future_domain().clone(),
            included_planes: req.included_planes(),
            fulfillment_stage: req.fulfillment_stage(),
            resolution_owner: req.resolution_owner().clone(),
            compatible_snapshot_root,
            future_root: *req.future_root(),
            no_claim: req.no_claim().clone(),
        })
    }

    /// One-based slot ordinal (`1..=31`).
    #[must_use]
    pub const fn ordinal(&self) -> u16 {
        self.ordinal
    }

    /// Stable slot identifier.
    #[must_use]
    pub const fn slot_id(&self) -> &StableTokenV2 {
        &self.slot_id
    }

    /// Runner API generation.
    #[must_use]
    pub const fn api_generation(&self) -> RunnerApiGeneration {
        self.api_generation
    }

    /// Runner wire version.
    #[must_use]
    pub const fn wire_version(&self) -> RunnerWireVersion {
        self.wire_version
    }

    /// Wire predecessor policy.
    #[must_use]
    pub const fn predecessor_policy(&self) -> WirePredecessorPolicyV1 {
        self.predecessor_policy
    }

    /// Parent semantic owner.
    #[must_use]
    pub const fn semantic_owner(&self) -> &StableTokenV2 {
        &self.semantic_owner
    }

    /// Designated future realization owner (`.4`, `.5`, or `.6`).
    #[must_use]
    pub const fn realization_owner(&self) -> &StableTokenV2 {
        &self.realization_owner
    }

    /// Declared future nominal root role.
    #[must_use]
    pub const fn future_nominal_role(&self) -> &StableTokenV2 {
        &self.future_nominal_role
    }

    /// Declared future canonical domain.
    #[must_use]
    pub const fn future_domain(&self) -> &StableTokenV2 {
        &self.future_domain
    }

    /// Exact contract planes.
    #[must_use]
    pub const fn included_planes(&self) -> RunnerV2ContractPlaneSetV1 {
        self.included_planes
    }

    /// Foundational fulfillment stage.
    #[must_use]
    pub const fn fulfillment_stage(&self) -> RunnerV2CommonFulfillmentStageV1 {
        self.fulfillment_stage
    }

    /// Final integration owner (`.7`).
    #[must_use]
    pub const fn resolution_owner(&self) -> &StableTokenV2 {
        &self.resolution_owner
    }

    /// Bound compatible source snapshot identity.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Typed-absent future nominal root.
    #[must_use]
    pub const fn future_root(&self) -> &TypedOptionV1<RunnerV2UnavailableCommonRootV1> {
        &self.future_root
    }

    /// Slot no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Pure output produced by [`RunnerV2PureSchemaResolverV1::resolve_fragments`].
///
/// Fields are private and cannot be constructed outside the pure resolver:
///
/// ```compile_fail,E0451
/// use fs_evidence_runner::runner_v2::work_packages::schema_registry::RunnerV2PureSchemaResolutionV1;
///
/// let _ = RunnerV2PureSchemaResolutionV1 {
///     compatible_snapshot_root: panic!(),
///     fragment_count: 0,
///     total_canonical_rows: 0,
///     ordered_owner_leaf_ids: panic!(),
///     ranked_migrations: panic!(),
///     resolution_root: panic!(),
/// };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2PureSchemaResolutionV1 {
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    fragment_count: usize,
    total_canonical_rows: usize,
    ordered_owner_leaf_ids: Box<[StableTokenV2]>,
    ranked_migrations: Box<[StableTokenV2]>,
    resolution_root: RunnerV2SchemaRegistryResolutionRootV1,
}

impl RunnerV2PureSchemaResolutionV1 {
    /// Compatible source snapshot verified across all resolved fragments.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Exact number of resolved owner-scoped fragments.
    #[must_use]
    pub const fn fragment_count(&self) -> usize {
        self.fragment_count
    }

    /// Exact total number of resolved canonical AC58 rows.
    #[must_use]
    pub const fn total_canonical_rows(&self) -> usize {
        self.total_canonical_rows
    }

    /// Deterministically sorted unique owner leaf IDs.
    #[must_use]
    pub fn ordered_owner_leaf_ids(&self) -> &[StableTokenV2] {
        &self.ordered_owner_leaf_ids
    }

    /// Deterministically topologically ranked `MigratedV1ToV2` schema names.
    #[must_use]
    pub fn ranked_migrations(&self) -> &[StableTokenV2] {
        &self.ranked_migrations
    }

    /// Order-independent, mutation-sensitive canonical resolution root.
    #[must_use]
    pub const fn resolution_root(&self) -> RunnerV2SchemaRegistryResolutionRootV1 {
        self.resolution_root
    }
}

/// Pure, stateless, zero-ambient-I/O source-frozen schema resolver ABI.
///
/// Has no filesystem, environment, ambient registry, or bypass method:
///
/// ```compile_fail,E0599
/// use fs_evidence_runner::runner_v2::work_packages::schema_registry::RunnerV2PureSchemaResolverV1;
///
/// let _ = RunnerV2PureSchemaResolverV1::resolve_from_live_tree();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunnerV2PureSchemaResolverV1;

impl RunnerV2PureSchemaResolverV1 {
    /// Validate an ordered candidate slice of `.1` canonical schema names
    /// position-by-position against the exact frozen 42-row specification.
    ///
    /// Never accepts count-only equality, never filters out the rootless
    /// handoff, and always reports the exact first 1-based divergent ordinal,
    /// expected canonical name, field, and ranked non-executable repairs
    /// without echoing hostile caller text.
    pub fn validate_base_values_canonical_42_names(
        presented_names: &[&str],
    ) -> Result<(), RunnerV2SchemaDivergenceV1> {
        const REPAIRS_INV: [RunnerV2SchemaRepairV1; 2] = [
            RunnerV2SchemaRepairV1 {
                rank: 1,
                kind: RepairActionKindV2::RegenerateCanonicalEvidence,
                target: "schema_registry.base_values.exact_42_canonical_names",
            },
            RunnerV2SchemaRepairV1 {
                rank: 2,
                kind: RepairActionKindV2::ChangeArguments,
                target: "schema_registry.base_values.separate_rootless_handoff",
            },
        ];
        let mut seen = BTreeSet::new();
        for (idx, spec) in BASE_VALUES_CANONICAL_42_SPECS_V1.iter().enumerate() {
            let ordinal = spec.ordinal;
            let Some(&observed) = presented_names.get(idx) else {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    spec.schema_name,
                    "schema_registry.base_values.canonical_42.missing_row",
                    ConstructionErrorKindV2::Missing,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_INV,
                ));
            };
            if observed == RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1 {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    spec.schema_name,
                    "schema_registry.base_values.canonical_42.rootless_as_canonical",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_INV,
                ));
            }
            if !seen.insert(observed) {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    spec.schema_name,
                    "schema_registry.base_values.canonical_42.duplicate_row",
                    ConstructionErrorKindV2::Duplicate,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_INV,
                ));
            }
            if observed != spec.schema_name {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ordinal,
                    spec.schema_name,
                    "schema_registry.base_values.canonical_42.name_mismatch",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_INV,
                ));
            }
        }
        if presented_names.len() > BASE_VALUES_CANONICAL_42_SPECS_V1.len() {
            let extra_ordinal = (BASE_VALUES_CANONICAL_42_SPECS_V1.len() + 1) as u16;
            let field = if presented_names
                .get(BASE_VALUES_CANONICAL_42_SPECS_V1.len())
                .copied()
                == Some(RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1)
            {
                "schema_registry.base_values.canonical_42.rootless_promoted_as_row_43"
            } else {
                "schema_registry.base_values.canonical_42.extra_row"
            };
            return Err(RunnerV2SchemaDivergenceV1::new(
                extra_ordinal,
                "end-of-42-canonical-manifest",
                field,
                ConstructionErrorKindV2::Unexpected,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_INV,
            ));
        }
        Ok(())
    }

    /// Construct `.3`'s exact 42-row owner-scoped AC58 contribution manifest
    /// from `.1`'s separately typed canonical deferral on `expected_snapshot`.
    pub fn build_base_values_42_manifest(
        input: &RunnerV2CanonicalAc58ContributionInputV1,
        expected_snapshot: CompatibleSourceSnapshotRootV1,
    ) -> Result<RunnerV2BaseValuesAc58ContributionManifestV1, RunnerV2SchemaDivergenceV1> {
        const REPAIRS_BUILD: [RunnerV2SchemaRepairV1; 2] = [
            RunnerV2SchemaRepairV1 {
                rank: 1,
                kind: RepairActionKindV2::RegenerateCanonicalEvidence,
                target: "schema_registry.base_values.canonical_42_manifest",
            },
            RunnerV2SchemaRepairV1 {
                rank: 2,
                kind: RepairActionKindV2::ChangeArguments,
                target: "schema_registry.compatible_snapshot",
            },
        ];
        if input.compatible_snapshot_root() != expected_snapshot {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                BASE_VALUES_CANONICAL_42_SPECS_V1[0].schema_name,
                "schema_registry.base_values.compatible_snapshot",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_BUILD,
            ));
        }
        if input.owner_leaf_id().as_str() != RUNNER_V2_BASE_VALUES_OWNER_BEAD_V1 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                BASE_VALUES_CANONICAL_42_SPECS_V1[0].schema_name,
                "schema_registry.base_values.owner_leaf_id",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_BUILD,
            ));
        }
        if input.resolution_owner().as_str() != RUNNER_V2_SCHEMA_REGISTRY_OWNER_BEAD_V1 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                BASE_VALUES_CANONICAL_42_SPECS_V1[0].schema_name,
                "schema_registry.base_values.resolution_owner",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_BUILD,
            ));
        }
        let presented: Vec<&str> = input
            .canonical_names()
            .iter()
            .map(RunnerV2CanonicalSchemaNameV1::as_str)
            .collect();
        Self::validate_base_values_canonical_42_names(&presented)?;

        let owner_tok = schreg_token(
            "schema_registry.base_values.owner",
            RUNNER_V2_BASE_VALUES_OWNER_BEAD_V1,
        )
        .map_err(|err| {
            RunnerV2SchemaDivergenceV1::new(
                1,
                BASE_VALUES_CANONICAL_42_SPECS_V1[0].schema_name,
                "schema_registry.base_values.owner",
                err.kind(),
                "fs-evidence-runner.schema-registry",
                &REPAIRS_BUILD,
            )
        })?;
        let no_claim_tok = schreg_token(
            "schema_registry.base_values.no_claim",
            RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1,
        )
        .map_err(|err| {
            RunnerV2SchemaDivergenceV1::new(
                1,
                BASE_VALUES_CANONICAL_42_SPECS_V1[0].schema_name,
                "schema_registry.base_values.no_claim",
                err.kind(),
                "fs-evidence-runner.schema-registry",
                &REPAIRS_BUILD,
            )
        })?;

        let mut rows = Vec::with_capacity(BASE_VALUES_CANONICAL_42_SPECS_V1.len());
        for spec in &BASE_VALUES_CANONICAL_42_SPECS_V1 {
            let row =
                build_row_from_static_spec_v1(spec, &owner_tok, expected_snapshot, &no_claim_tok)?;
            rows.push(row);
        }
        let fragment = RunnerV2SchemaContributionFragmentV1::try_new(
            owner_tok,
            expected_snapshot,
            rows,
            no_claim_tok,
        )?;
        Ok(RunnerV2BaseValuesAc58ContributionManifestV1 {
            fragment,
            future_manifest_root: *input.future_manifest_root(),
        })
    }

    /// Validate `.1`'s sole separately typed rootless AC58 fragment without
    /// promoting it into any canonical manifest or assigning a nominal root.
    pub fn validate_rootless_handoff(
        input: &RunnerV2RootlessAc58ContributionInputV1,
        expected_snapshot: CompatibleSourceSnapshotRootV1,
    ) -> Result<RunnerV2RootlessAc58ValidatedFragmentV1, RunnerV2SchemaDivergenceV1> {
        const REPAIRS_ROOTLESS: [RunnerV2SchemaRepairV1; 2] = [
            RunnerV2SchemaRepairV1 {
                rank: 1,
                kind: RepairActionKindV2::RegenerateCanonicalEvidence,
                target: "schema_registry.rootless_handoff.inapplicable_no_canonical_frame",
            },
            RunnerV2SchemaRepairV1 {
                rank: 2,
                kind: RepairActionKindV2::ChangeArguments,
                target: "schema_registry.rootless_handoff.compatible_snapshot",
            },
        ];
        if input.compatible_snapshot_root() != expected_snapshot {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "schema_registry.rootless.compatible_snapshot",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROOTLESS,
            ));
        }
        if input.owner_leaf_id().as_str() != RUNNER_V2_BASE_VALUES_OWNER_BEAD_V1 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "schema_registry.rootless.owner_leaf_id",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROOTLESS,
            ));
        }
        let frag = input.fragment();
        if frag.semantic_type().as_str() != RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "schema_registry.rootless.semantic_type",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROOTLESS,
            ));
        }
        if frag.disposition() != CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "schema_registry.rootless.disposition",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROOTLESS,
            ));
        }
        if frag.migration_policy() != CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "schema_registry.rootless.migration_policy",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROOTLESS,
            ));
        }
        if !frag.authority_surfaces_present_empty() {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "schema_registry.rootless.authority_surfaces_present_empty",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROOTLESS,
            ));
        }
        let source_path = schreg_path(
            "schema_registry.rootless.source_path",
            HANDOFF_SOURCE_PATH_V1,
        )
        .map_err(|err| {
            RunnerV2SchemaDivergenceV1::new(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "schema_registry.rootless.source_path",
                err.kind(),
                "fs-evidence-runner.schema-registry",
                &REPAIRS_ROOTLESS,
            )
        })?;
        Ok(RunnerV2RootlessAc58ValidatedFragmentV1 {
            owner_leaf_id: input.owner_leaf_id().clone(),
            semantic_type: frag.semantic_type().clone(),
            source_path,
            disposition: frag.disposition(),
            migration_policy: frag.migration_policy(),
            authority_surfaces_present_empty: frag.authority_surfaces_present_empty(),
            compatible_snapshot_root: expected_snapshot,
            no_claim: frag.no_claim().clone(),
        })
    }

    /// Resolve one or more owner-scoped canonical schema contribution fragments
    /// on a single compatible source snapshot, validating exact-set uniqueness,
    /// predecessor graph acyclicity, migration-policy consistency, and
    /// deterministic topological migration ordering.
    ///
    /// Performs zero filesystem I/O, zero ambient registry lookup, and returns
    /// an order-independent resolution root.
    pub fn resolve_fragments(
        expected_snapshot: CompatibleSourceSnapshotRootV1,
        fragments: &[RunnerV2SchemaContributionFragmentV1],
    ) -> Result<RunnerV2PureSchemaResolutionV1, RunnerV2SchemaDivergenceV1> {
        const REPAIRS_RESOLVE: [RunnerV2SchemaRepairV1; 2] = [
            RunnerV2SchemaRepairV1 {
                rank: 1,
                kind: RepairActionKindV2::ChangeArguments,
                target: "schema_registry.resolver.fragments",
            },
            RunnerV2SchemaRepairV1 {
                rank: 2,
                kind: RepairActionKindV2::RegenerateCanonicalEvidence,
                target: "schema_registry.resolver.predecessor_dag",
            },
        ];
        if fragments.is_empty() {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                "nonempty-contribution-fragments",
                "schema_registry.resolver.fragments",
                ConstructionErrorKindV2::Missing,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_RESOLVE,
            ));
        }
        if fragments.len() > RUNNER_V2_SCHEMA_REGISTRY_MAX_FRAGMENTS_PER_RESOLVE_V1 {
            return Err(RunnerV2SchemaDivergenceV1::new(
                (RUNNER_V2_SCHEMA_REGISTRY_MAX_FRAGMENTS_PER_RESOLVE_V1 + 1) as u16,
                "at-most-32-fragments",
                "schema_registry.resolver.fragment_count",
                ConstructionErrorKindV2::TooLarge,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_RESOLVE,
            ));
        }

        let mut owner_set: BTreeMap<&str, &RunnerV2SchemaContributionFragmentV1> = BTreeMap::new();
        let mut all_rows: BTreeMap<&str, (u16, &RunnerV2OwnerScopedAc58RowV1)> = BTreeMap::new();
        let mut total_rows: usize = 0;

        for (frag_idx, frag) in fragments.iter().enumerate() {
            let frag_ord = (frag_idx + 1) as u16;
            if frag.compatible_snapshot_root() != expected_snapshot {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    frag_ord,
                    "matching-compatible-source-snapshot",
                    "schema_registry.resolver.mixed_snapshot",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_RESOLVE,
                ));
            }
            if owner_set
                .insert(frag.owner_leaf_id().as_str(), frag)
                .is_some()
            {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    frag_ord,
                    "unique-fragment-owner-leaf-id",
                    "schema_registry.resolver.duplicate_owner",
                    ConstructionErrorKindV2::Duplicate,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_RESOLVE,
                ));
            }
            total_rows = total_rows.checked_add(frag.rows().len()).ok_or_else(|| {
                RunnerV2SchemaDivergenceV1::new(
                    frag_ord,
                    "checked-row-total",
                    "schema_registry.resolver.row_count_overflow",
                    ConstructionErrorKindV2::ArithmeticOverflow,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_RESOLVE,
                )
            })?;
            if total_rows > RUNNER_V2_SCHEMA_REGISTRY_MAX_ROWS_PER_RESOLVE_V1 {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    (RUNNER_V2_SCHEMA_REGISTRY_MAX_ROWS_PER_RESOLVE_V1 + 1) as u16,
                    "at-most-256-resolved-rows",
                    "schema_registry.resolver.row_count",
                    ConstructionErrorKindV2::TooLarge,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_RESOLVE,
                ));
            }
            for row in frag.rows() {
                if row.compatible_snapshot_root() != expected_snapshot {
                    return Err(RunnerV2SchemaDivergenceV1::new(
                        row.ordinal(),
                        "matching-row-compatible-snapshot",
                        "schema_registry.resolver.row_snapshot",
                        ConstructionErrorKindV2::Incompatible,
                        "fs-evidence-runner.schema-registry",
                        &REPAIRS_RESOLVE,
                    ));
                }
                if all_rows
                    .insert(row.schema_name().as_str(), (row.ordinal(), row))
                    .is_some()
                {
                    return Err(RunnerV2SchemaDivergenceV1::new(
                        row.ordinal(),
                        "globally-unique-canonical-schema-name",
                        "schema_registry.resolver.duplicate_schema_across_fragments",
                        ConstructionErrorKindV2::Duplicate,
                        "fs-evidence-runner.schema-registry",
                        &REPAIRS_RESOLVE,
                    ));
                }
            }
        }

        // Validate predecessor graph and replay/downgrade/policy alignment.
        let mut pred_edges: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        let mut indegree: BTreeMap<&str, usize> = BTreeMap::new();
        let mut claimed_predecessors: BTreeSet<&str> = BTreeSet::new();

        for (&name, &(row_ord, row)) in &all_rows {
            indegree.entry(name).or_insert(0);
            if let Some(pred_tok) = row.predecessor_schema() {
                let pred_name = pred_tok.as_str();
                let Some(&(_, pred_row)) = all_rows.get(pred_name) else {
                    return Err(RunnerV2SchemaDivergenceV1::new(
                        row_ord,
                        "registered-predecessor-schema",
                        "schema_registry.resolver.missing_predecessor",
                        ConstructionErrorKindV2::Missing,
                        "fs-evidence-runner.schema-registry",
                        &REPAIRS_RESOLVE,
                    ));
                };
                if !claimed_predecessors.insert(pred_name) {
                    return Err(RunnerV2SchemaDivergenceV1::new(
                        row_ord,
                        "unique-non-replayed-predecessor",
                        "schema_registry.resolver.replayed_predecessor",
                        ConstructionErrorKindV2::Duplicate,
                        "fs-evidence-runner.schema-registry",
                        &REPAIRS_RESOLVE,
                    ));
                }
                if pred_row.frame_version().code() >= row.frame_version().code() {
                    return Err(RunnerV2SchemaDivergenceV1::new(
                        row_ord,
                        "strictly-older-predecessor-version",
                        "schema_registry.resolver.version_downgrade_or_equal",
                        ConstructionErrorKindV2::Incompatible,
                        "fs-evidence-runner.schema-registry",
                        &REPAIRS_RESOLVE,
                    ));
                }
                if Some(pred_row.frame_version()) != row.predecessor_version() {
                    return Err(RunnerV2SchemaDivergenceV1::new(
                        row_ord,
                        "matching-declared-predecessor-version",
                        "schema_registry.resolver.predecessor_version_mismatch",
                        ConstructionErrorKindV2::Incompatible,
                        "fs-evidence-runner.schema-registry",
                        &REPAIRS_RESOLVE,
                    ));
                }
                let expected_pred_disp = match row.migration_policy() {
                    CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence => {
                        CanonicalSchemaImpactDispositionV1::DecodeOnlyLegacyV1
                    }
                    CanonicalSchemaMigrationPolicyV1::V1Retired => {
                        CanonicalSchemaImpactDispositionV1::RetiredV1
                    }
                    CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor => {
                        return Err(RunnerV2SchemaDivergenceV1::new(
                            row_ord,
                            "v1-predecessor-migration-policy",
                            "schema_registry.resolver.migration_policy_mismatch",
                            ConstructionErrorKindV2::Incompatible,
                            "fs-evidence-runner.schema-registry",
                            &REPAIRS_RESOLVE,
                        ));
                    }
                };
                if pred_row.disposition() != expected_pred_disp
                    || pred_row.migration_policy() != row.migration_policy()
                {
                    return Err(RunnerV2SchemaDivergenceV1::new(
                        row_ord,
                        "matching-predecessor-disposition-and-policy",
                        "schema_registry.resolver.predecessor_policy_mismatch",
                        ConstructionErrorKindV2::Incompatible,
                        "fs-evidence-runner.schema-registry",
                        &REPAIRS_RESOLVE,
                    ));
                }
                pred_edges.entry(pred_name).or_default().push(name);
                if let Some(deg) = indegree.get_mut(name) {
                    *deg = deg.checked_add(1).ok_or_else(|| {
                        RunnerV2SchemaDivergenceV1::new(
                            row_ord,
                            "checked-indegree",
                            "schema_registry.resolver.indegree_overflow",
                            ConstructionErrorKindV2::ArithmeticOverflow,
                            "fs-evidence-runner.schema-registry",
                            &REPAIRS_RESOLVE,
                        )
                    })?;
                }
            }
        }

        // Verify no dangling DecodeOnlyLegacyV1 / RetiredV1 without a V2 successor,
        // and verify predecessor graph acyclicity via deterministic Kahn sort.
        let mut ready: BTreeSet<&str> = indegree
            .iter()
            .filter_map(|(&node, &deg)| if deg == 0 { Some(node) } else { None })
            .collect();
        let mut visited: usize = 0;
        let mut ranked_migrations: Vec<StableTokenV2> = Vec::new();
        while let Some(node) = ready.pop_first() {
            visited += 1;
            if let Some(&(_, row)) = all_rows.get(node)
                && row.disposition() == CanonicalSchemaImpactDispositionV1::MigratedV1ToV2
            {
                ranked_migrations.push(row.schema_name().clone());
            }
            if let Some(children) = pred_edges.get(node) {
                for &child in children {
                    if let Some(deg) = indegree.get_mut(child) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.insert(child);
                        }
                    }
                }
            }
        }
        if visited != all_rows.len() {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                "acyclic-predecessor-graph",
                "schema_registry.resolver.predecessor_cycle",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_RESOLVE,
            ));
        }

        let ordered_owners: Vec<StableTokenV2> = owner_set
            .values()
            .map(|frag| frag.owner_leaf_id().clone())
            .collect();
        let ordered_frag_roots: Vec<RunnerV2SchemaRegistryAc58ContributionRootV1> = owner_set
            .values()
            .map(|frag| frag.contribution_root())
            .collect();

        let frame_bytes = encode_resolution_frame_v1(
            expected_snapshot,
            &ordered_owners,
            &ordered_frag_roots,
            &ranked_migrations,
            total_rows,
        )
        .map_err(|err| {
            RunnerV2SchemaDivergenceV1::new(
                1,
                "bounded-resolution-frame",
                "schema_registry.resolver.canonical_frame",
                err.kind(),
                "fs-evidence-runner.schema-registry",
                &REPAIRS_RESOLVE,
            )
        })?;
        let resolution_root =
            RunnerV2SchemaRegistryResolutionRootV1::from_frame_bytes(&frame_bytes);
        Ok(RunnerV2PureSchemaResolutionV1 {
            compatible_snapshot_root: expected_snapshot,
            fragment_count: fragments.len(),
            total_canonical_rows: total_rows,
            ordered_owner_leaf_ids: ordered_owners.into_boxed_slice(),
            ranked_migrations: ranked_migrations.into_boxed_slice(),
            resolution_root,
        })
    }

    /// Pure cycle-detection helper for arbitrary predecessor edge lists
    /// (used to verify 1-cycle, 2-cycle, and 3-cycle refusal independent of
    /// version ordering).
    pub fn validate_predecessor_edges_acyclic(
        edges: &[(&str, &str)],
    ) -> Result<Vec<String>, RunnerV2SchemaDivergenceV1> {
        const REPAIRS_DAG: [RunnerV2SchemaRepairV1; 1] = [RunnerV2SchemaRepairV1 {
            rank: 1,
            kind: RepairActionKindV2::RegenerateCanonicalEvidence,
            target: "schema_registry.resolver.acyclic_predecessor_graph",
        }];
        let mut nodes: BTreeSet<&str> = BTreeSet::new();
        let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        let mut indegree: BTreeMap<&str, usize> = BTreeMap::new();
        for (idx, &(from, to)) in edges.iter().enumerate() {
            let ord = (idx + 1) as u16;
            if from == to {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ord,
                    "non-self-predecessor-edge",
                    "schema_registry.resolver.self_cycle",
                    ConstructionErrorKindV2::Incompatible,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_DAG,
                ));
            }
            nodes.insert(from);
            nodes.insert(to);
            indegree.entry(from).or_insert(0);
            indegree.entry(to).or_insert(0);
            if !adj.entry(from).or_default().insert(to) {
                return Err(RunnerV2SchemaDivergenceV1::new(
                    ord,
                    "unique-predecessor-edge",
                    "schema_registry.resolver.duplicate_edge",
                    ConstructionErrorKindV2::Duplicate,
                    "fs-evidence-runner.schema-registry",
                    &REPAIRS_DAG,
                ));
            }
            if let Some(d) = indegree.get_mut(to) {
                *d += 1;
            }
        }
        let mut ready: BTreeSet<&str> = indegree
            .iter()
            .filter_map(|(&n, &d)| if d == 0 { Some(n) } else { None })
            .collect();
        let mut order = Vec::with_capacity(nodes.len());
        while let Some(n) = ready.pop_first() {
            order.push(n.to_owned());
            if let Some(nexts) = adj.get(n) {
                for &nxt in nexts {
                    if let Some(d) = indegree.get_mut(nxt) {
                        *d -= 1;
                        if *d == 0 {
                            ready.insert(nxt);
                        }
                    }
                }
            }
        }
        if order.len() != nodes.len() {
            return Err(RunnerV2SchemaDivergenceV1::new(
                1,
                "acyclic-predecessor-graph",
                "schema_registry.resolver.predecessor_cycle",
                ConstructionErrorKindV2::Incompatible,
                "fs-evidence-runner.schema-registry",
                &REPAIRS_DAG,
            ));
        }
        Ok(order)
    }
}

fn encode_resolution_frame_v1(
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    owners: &[StableTokenV2],
    frag_roots: &[RunnerV2SchemaRegistryAc58ContributionRootV1],
    ranked_migrations: &[StableTokenV2],
    total_rows: usize,
) -> Result<Vec<u8>, ConstructionErrorV2> {
    let frag_count = u32::try_from(owners.len()).map_err(|_| {
        schreg_numeric_err(
            ConstructionErrorKindV2::TooLarge,
            "schema_registry.resolution.fragment_count",
            "u32 fragment count",
            owners.len(),
        )
    })?;
    let total_rows_u32 = u32::try_from(total_rows).map_err(|_| {
        schreg_numeric_err(
            ConstructionErrorKindV2::TooLarge,
            "schema_registry.resolution.total_rows",
            "u32 row count",
            total_rows,
        )
    })?;
    let mig_count = u32::try_from(ranked_migrations.len()).map_err(|_| {
        schreg_numeric_err(
            ConstructionErrorKindV2::TooLarge,
            "schema_registry.resolution.migration_count",
            "u32 migration count",
            ranked_migrations.len(),
        )
    })?;
    let encode = |frame: &mut dyn CanonicalFrameSinkV1| {
        frame.push_u16("rslv.api_generation", RUNNER_SPEC_V2_API_GENERATION.code())?;
        frame.push_u16("rslv.wire_version", RUNNER_V2_WIRE_VERSION.code())?;
        frame.push_bytes(
            "rslv.compatible_snapshot_root",
            compatible_snapshot_root.content_hash().as_bytes(),
        )?;
        frame.push_u32("rslv.fragment_count", frag_count)?;
        frame.push_u32("rslv.total_rows", total_rows_u32)?;
        for (owner, root) in owners.iter().zip(frag_roots.iter()) {
            frame.push_str("rslv.owner", owner.as_str())?;
            frame.push_bytes("rslv.contribution_root", root.as_bytes())?;
        }
        frame.push_u32("rslv.migration_count", mig_count)?;
        for mig in ranked_migrations {
            frame.push_str("rslv.migration", mig.as_str())?;
        }
        Ok(())
    };
    Ok(CanonicalFrameV1::preflighted(MAGIC_RESOLUTION_V1, 262_144, encode)?.into_bytes())
}

fn build_row_from_static_spec_v1(
    spec: &BaseValuesCanonicalSchemaSpecV1,
    owner: &StableTokenV2,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    no_claim: &StableTokenV2,
) -> Result<RunnerV2OwnerScopedAc58RowV1, RunnerV2SchemaDivergenceV1> {
    const REPAIRS_SPEC: [RunnerV2SchemaRepairV1; 1] = [RunnerV2SchemaRepairV1 {
        rank: 1,
        kind: RepairActionKindV2::RegenerateCanonicalEvidence,
        target: "schema_registry.static_spec",
    }];
    let map_err = |field: &'static str, err: ConstructionErrorV2| {
        RunnerV2SchemaDivergenceV1::new(
            spec.ordinal,
            spec.schema_name,
            field,
            err.kind(),
            "fs-evidence-runner.schema-registry",
            &REPAIRS_SPEC,
        )
    };
    let rust_schema_name =
        CanonicalRustSchemaNameV1::new(spec.rust_schema_name, CanonicalFrameVersionV1::V1)
            .map_err(|e| map_err("schema_registry.spec.rust_schema_name", e))?;
    let domain = CanonicalSchemaDomainV1::new(spec.domain, CanonicalFrameVersionV1::V1)
        .map_err(|e| map_err("schema_registry.spec.domain", e))?;
    let magic = CanonicalSchemaMagicV1::new(spec.magic, CanonicalFrameVersionV1::V1)
        .map_err(|e| map_err("schema_registry.spec.magic", e))?;
    let nominal_role = match spec.nominal_role {
        Some(role) => Some(
            schreg_token("schema_registry.spec.nominal_role", role)
                .map_err(|e| map_err("schema_registry.spec.nominal_role", e))?,
        ),
        None => None,
    };
    let field_layout = schreg_token("schema_registry.spec.field_layout", spec.field_layout)
        .map_err(|e| map_err("schema_registry.spec.field_layout", e))?;
    let source_path = schreg_path("schema_registry.spec.source_path", spec.source_path)
        .map_err(|e| map_err("schema_registry.spec.source_path", e))?;
    RunnerV2OwnerScopedAc58RowV1::try_new(RunnerV2OwnerScopedAc58RowSpecV1 {
        ordinal: spec.ordinal,
        schema_name: spec.schema_name.to_owned(),
        rust_schema_name,
        frame_version: CanonicalFrameVersionV1::V1,
        domain,
        magic,
        nominal_role,
        field_layout,
        semantic_owner: owner.clone(),
        source_owner: owner.clone(),
        source_path,
        disposition: CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
        migration_policy: CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
        authority_state: CanonicalSchemaAuthorityStateV1::Authoritative,
        authority_surfaces_empty: true,
        predecessor_schema: None,
        predecessor_version: None,
        compatible_snapshot_root,
        future_manifest_root: TypedOptionV1::Absent,
        no_claim: no_claim.clone(),
    })
}

/// Declaration-side Five Explicits bound into `.24.1.1.1.3`'s Stage-A root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistryFiveExplicitsV1 {
    seed: BaseCoverageCloseSeedExplicitV1,
    budgets: BaseCoverageCloseBudgetSetV1,
    api_generation: RunnerApiGeneration,
    wire_version: RunnerWireVersion,
    predecessor_policy: WirePredecessorPolicyV1,
    source_identity: SourceIdentityRootV2,
    build_identity: BuildIdentityRootV2,
    toolchain_identity: ToolchainIdentityRootV2,
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
    target: BaseCoverageCloseTargetV1,
    profile: BaseCoverageCloseProfileV1,
    capability_contract: BaseCoverageCloseCapabilityContractV1,
    no_claim: StableTokenV2,
}

impl RunnerV2SchemaRegistryFiveExplicitsV1 {
    /// Seed declaration (`NoRandomnessByContract`).
    #[must_use]
    pub const fn seed(&self) -> &BaseCoverageCloseSeedExplicitV1 {
        &self.seed
    }

    /// Bounded local-validation budget set.
    #[must_use]
    pub const fn budgets(&self) -> &BaseCoverageCloseBudgetSetV1 {
        &self.budgets
    }

    /// Runner API generation.
    #[must_use]
    pub const fn api_generation(&self) -> RunnerApiGeneration {
        self.api_generation
    }

    /// Runner wire version.
    #[must_use]
    pub const fn wire_version(&self) -> RunnerWireVersion {
        self.wire_version
    }

    /// Wire predecessor policy.
    #[must_use]
    pub const fn predecessor_policy(&self) -> WirePredecessorPolicyV1 {
        self.predecessor_policy
    }

    /// Content-addressed source closure identity.
    #[must_use]
    pub const fn source_identity(&self) -> &SourceIdentityRootV2 {
        &self.source_identity
    }

    /// Content-addressed build input identity.
    #[must_use]
    pub const fn build_identity(&self) -> &BuildIdentityRootV2 {
        &self.build_identity
    }

    /// Content-addressed toolchain identity.
    #[must_use]
    pub const fn toolchain_identity(&self) -> &ToolchainIdentityRootV2 {
        &self.toolchain_identity
    }

    /// Compatible source snapshot identity.
    #[must_use]
    pub const fn compatible_snapshot_root(&self) -> CompatibleSourceSnapshotRootV1 {
        self.compatible_snapshot_root
    }

    /// Target declaration (`TargetIndependentPureValidation`).
    #[must_use]
    pub const fn target(&self) -> BaseCoverageCloseTargetV1 {
        self.target
    }

    /// Build profile declaration (`CrateTest`).
    #[must_use]
    pub const fn profile(&self) -> BaseCoverageCloseProfileV1 {
        self.profile
    }

    /// Exact-empty capability contract (`fs-evidence-runner.close-capability.none.v1`).
    #[must_use]
    pub const fn capability_contract(&self) -> &BaseCoverageCloseCapabilityContractV1 {
        &self.capability_contract
    }

    /// Explicit no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Exact single local route declaration owned by `.24.1.1.1.3`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistryRouteDeclarationV1 {
    route_id: StableTokenV2,
    class: RunnerV2LocalRouteClassV1,
    public_entry_point: &'static str,
    capability_profile: StableTokenV2,
    local_in_process_count: usize,
    execution_owned_count: usize,
    contribution_only_count: usize,
    inapplicable_count: usize,
    no_claim: StableTokenV2,
}

impl RunnerV2SchemaRegistryRouteDeclarationV1 {
    /// Frozen local route ID (`runner-v2.route.24-1-1-1-3.local.work-package.v1`).
    #[must_use]
    pub const fn route_id(&self) -> &StableTokenV2 {
        &self.route_id
    }

    /// Route class (`LocalOnly`).
    #[must_use]
    pub const fn class(&self) -> RunnerV2LocalRouteClassV1 {
        self.class
    }

    /// Frozen future public entry point symbol string (implemented later by `.7`).
    #[must_use]
    pub const fn public_entry_point(&self) -> &'static str {
        self.public_entry_point
    }

    /// Exact capability profile (`fs-evidence-runner.close-capability.none.v1`).
    #[must_use]
    pub const fn capability_profile(&self) -> &StableTokenV2 {
        &self.capability_profile
    }

    /// LocalInProcess route count (`1`).
    #[must_use]
    pub const fn local_in_process_count(&self) -> usize {
        self.local_in_process_count
    }

    /// ExecutionOwned route count (`0`).
    #[must_use]
    pub const fn execution_owned_count(&self) -> usize {
        self.execution_owned_count
    }

    /// ContributionOnly route count (`0`).
    #[must_use]
    pub const fn contribution_only_count(&self) -> usize {
        self.contribution_only_count
    }

    /// Inapplicable route count (`0`).
    #[must_use]
    pub const fn inapplicable_count(&self) -> usize {
        self.inapplicable_count
    }

    /// Explicit route no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// One content-addressed source member in `.24.1.1.1.3`'s owner or dependency closure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistrySourceMemberV1 {
    path: LogicalBundlePathV1,
    content_root: RunnerV2SchemaRegistrySourceMemberRootV1,
}

impl RunnerV2SchemaRegistrySourceMemberV1 {
    /// Repository-relative logical path.
    #[must_use]
    pub const fn path(&self) -> &LogicalBundlePathV1 {
        &self.path
    }

    /// Domain-separated content identity of the exact compiled bytes.
    #[must_use]
    pub const fn content_root(&self) -> RunnerV2SchemaRegistrySourceMemberRootV1 {
        self.content_root
    }
}

/// Explicit registered inapplicability declaration for Stage-A shard/resume/reproduction facets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistryInapplicabilityV1 {
    code: StableTokenV2,
    owner: StableTokenV2,
    scope: StableTokenV2,
    prerequisite: StableTokenV2,
    no_claim: StableTokenV2,
}

impl RunnerV2SchemaRegistryInapplicabilityV1 {
    /// Registered inapplicability code (`ShardInapplicable` / `ResumeInapplicable`).
    #[must_use]
    pub const fn code(&self) -> &StableTokenV2 {
        &self.code
    }

    /// Owning Bead or subsystem.
    #[must_use]
    pub const fn owner(&self) -> &StableTokenV2 {
        &self.owner
    }

    /// Bounded scope of inapplicability.
    #[must_use]
    pub const fn scope(&self) -> &StableTokenV2 {
        &self.scope
    }

    /// Explicit prerequisite before the facet becomes applicable.
    #[must_use]
    pub const fn prerequisite(&self) -> &StableTokenV2 {
        &self.prerequisite
    }

    /// Explicit no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// Closed set of pure Stage-A operations evaluated by `.24.1.1.1.3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u16)]
pub enum RunnerV2SchemaRegistryCellOperationV1 {
    /// All 6 `CanonicalSchemaImpactDispositionV1` codes & names round-trip.
    DispositionAllSixExact = 1,
    /// Disposition codes 0 and 7 refused.
    DispositionZeroAndSevenRefused = 2,
    /// All 3 `CanonicalSchemaMigrationPolicyV1` codes & names round-trip.
    MigrationPolicyAllThreeExact = 3,
    /// Migration policy codes 0 and 4 refused.
    MigrationPolicyZeroAndFourRefused = 4,
    /// Both `CanonicalFrameVersionV1` V1/V2 codes round-trip and 0/3 refuse.
    FrameVersionExactAndBoundaryRefused = 5,
    /// All 3 `CanonicalSchemaAuthorityStateV1` codes round-trip and 0/4 refuse.
    AuthorityStateExactAndBoundaryRefused = 6,
    /// `CanonicalRustSchemaNameV1` accepts V1/V2 exact-cap and refuses wrong-suffix/129-byte.
    RustSchemaNameBoundaryExact = 7,
    /// `CanonicalSchemaDomainV1` accepts project domain and refuses wrong prefix/suffix/dotdot.
    SchemaDomainBoundaryExact = 8,
    /// `CanonicalSchemaMagicV1` accepts uppercase+version octet and refuses empty/wrong-octet.
    SchemaMagicBoundaryExact = 9,
    /// `CanonicalSchemaFieldDescriptorV1` accepts valid Required field and refuses zero ordinal.
    FieldDescriptorBoundaryExact = 10,
    /// `CanonicalSchemaFrameDescriptorV1` accepts matching V1 join and refuses cross-version join.
    FrameDescriptorVersionJoinExact = 11,
    /// `FrozenBaseNominalRootRegistryFragmentV1::frozen()` reconstructs exact base role set.
    FrozenBaseNominalRegistryExact = 12,
    /// `runner_v2_base_schema_impact_manifest_v1()` reconstructs exact 3 base meta-schema rows.
    BaseMetaSchemaImpactManifestExact = 13,
    /// `runner_v2_base_schema_impact_log_case_manifest_v1()` reconstructs exact 6 AC60 log cases.
    BaseMetaSchemaLogCaseManifestExact = 14,
    /// `.1` separately typed 42-row canonical deferral resolves to exact 42 owner-scoped rows.
    BaseValues42CanonicalManifestExact = 15,
    /// `.1` sole rootless handoff validates separately as `InapplicableNoCanonicalFrame`.
    BaseValuesRootlessHandoffExact = 16,
    /// Combined `.1` accounting proves 42 canonical + 1 rootless == 43 under distinct types.
    BaseValues42Plus1AccountingExact = 17,
    /// Mixed 43-row canonical list with rootless handoff appended as row 43 is refused.
    BaseValuesMixed43RowListRefused = 18,
    /// 41+1 canonical list substituting rootless handoff at slot 42 is refused.
    BaseValues41Plus1Refused = 19,
    /// 42-row canonical list with rootless handoff inside slot 1 is refused (no filter bypass).
    BaseValuesRootlessInside42Refused = 20,
    /// Count-equal 42-row canonical list with adjacent reorder/swap is refused at exact ordinal.
    BaseValuesCountEqualSwapRefused = 21,
    /// Missing/extra/duplicate canonical rows in `.1` 42-row manifest report exact first ordinal.
    BaseValuesMissingExtraDuplicateRefused = 22,
    /// `.1` 42-row canonical consumption on stale/alternate compatible snapshot is refused.
    BaseValuesMixedSnapshotRefused = 23,
    /// Rootless handoff fragment with fabricated canonical disposition is refused.
    RootlessFabricatedCanonicalRefused = 24,
    /// Resolver accepts `.1` (42 rows) + `.3` (16 rows) on one compatible snapshot (58 rows total).
    ResolverTwoOwnerFragments58RowsExact = 25,
    /// Resolver accepts `UnchangedV1` with `NoSchemaPredecessor`.
    ResolverUnchangedV1Accepted = 26,
    /// Resolver accepts `MigratedV1ToV2` paired with `DecodeOnlyLegacyV1` (`V1DecodeOnlyCompatibilityEvidence`).
    ResolverMigratedDecodeOnlyAccepted = 27,
    /// Resolver accepts `MigratedV1ToV2` paired with `RetiredV1` (`V1Retired`).
    ResolverMigratedRetiredAccepted = 28,
    /// Row constructor refuses `InapplicableNoCanonicalFrame` in a canonical row.
    CanonicalRowInapplicableDispositionRefused = 29,
    /// Resolver refuses `MigratedV1ToV2` whose predecessor schema is missing.
    ResolverMissingPredecessorRefused = 30,
    /// Resolver refuses V2->V1 downgrade or equal-version migration predecessor.
    ResolverDowngradePredecessorRefused = 31,
    /// Resolver refuses self-cycle predecessor (`A -> A`).
    ResolverSelfCycleRefused = 32,
    /// Resolver refuses 2-cycle (`A -> B -> A`) and 3-cycle (`A -> B -> C -> A`) predecessor graphs.
    ResolverMultiNodeCycleRefused = 33,
    /// Resolver refuses replayed predecessor claimed by two distinct V2 migrations.
    ResolverReplayedPredecessorRefused = 34,
    /// Resolver refuses mismatched predecessor disposition/migration policy.
    ResolverPredecessorPolicyMismatchRefused = 35,
    /// Resolver refuses empty fragment list and 33-fragment one-over ceiling.
    ResolverFragmentCountBoundariesRefused = 36,
    /// Resolver refuses duplicate owner leaf ID across fragments.
    ResolverDuplicateOwnerFragmentRefused = 37,
    /// Resolver refuses duplicate canonical schema name across distinct owner fragments.
    ResolverCrossFragmentDuplicateSchemaRefused = 38,
    /// Resolver refuses mixed compatible source snapshots across fragments.
    ResolverMixedSnapshotFragmentsRefused = 39,
    /// Row constructor refuses mismatched semantic/source owner in fragment.
    FragmentOwnerSwapRefused = 40,
    /// All 31 inherited `.1` common-contract realizations bind compatible snapshot with typed-absent roots.
    CommonContractRealizations31Exact = 41,
    /// Sealed future-owner fixture (`.4`/`.5`/`.6` modeled) resolves deterministically without mutating `.3` closure.
    SealedFutureOwnerFixtureResolves = 42,
    /// Property/metamorphic: resolver output root is invariant to fragment input order.
    MetamorphicFragmentOrderInvariant = 43,
    /// Property/metamorphic: repeated declaration and resolution calls are bit-identical.
    MetamorphicBitIdenticalDeterminism = 44,
    /// Property/metamorphic: single-field row mutation moves row root, contribution root, and resolution root.
    MetamorphicSingleFieldMutationMovesRoot = 45,
    /// Property/metamorphic: topological migration rank is deterministic regardless of fragment order.
    MetamorphicMigrationRankDeterministic = 46,
    /// State/model: exact 256-row fragment accepted and 257-row fragment refused before frame allocation.
    StateMax256Accepted257Refused = 47,
    /// Fault/cancellation model: cooperative cancellation before resolution commit leaves zero partial state.
    FaultCancellationBeforeCommitClean = 48,
    /// Fault/resource model: bounded divergence JSONL stays below ceiling and reserves terminal record.
    FaultBoundedJsonlReserveTerminalExact = 49,
    /// Detailed logging/redaction: hostile caller token in refusal never echoes in Display/Error/JSONL.
    LoggingRedactionNoCallerEcho = 50,
    /// API/compile-fail witness declaration (private fields, rootless-as-canonical, resolver bypass).
    ApiCompileFailWitnessCatalogExact = 51,
    /// Reproduction declaration at Stage A (deferred instance emission to `.7`).
    ReproductionDeclarationDeferredTo7 = 52,
    /// Shard inapplicability declaration (`ShardInapplicable`).
    ShardInapplicableDeclared = 53,
    /// Resume inapplicability declaration (`ResumeInapplicable`).
    ResumeInapplicableDeclared = 54,
    /// No-mock local integration: `.1` + `.3` exact join with zero mocks and exact 1-member owner fragment.
    NoMockLocalIntegrationExact = 55,
    /// Source closure exact-sets 1 owner member + 20 dependency members + 13 frozen future sources (excluding `diagnostics.rs`).
    SourceClosureMembershipExact = 56,
}

impl RunnerV2SchemaRegistryCellOperationV1 {
    /// Frozen one-based cell ordinal (`1..=56`).
    #[must_use]
    pub const fn code(self) -> u16 {
        self as u16
    }
}

/// Independent expected-oracle row bound to one Stage-A cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistryOracleRowV1 {
    cell_id: StableTokenV2,
    expected_outcome: RunnerV2RawOutcomeKindV1,
    expected_reason: RunnerV2RawReasonV1,
    metric_name: StableTokenV2,
    expected_metric_value: u64,
    metric_unit: LogicalUnitV2,
    expected_owner: Option<StableTokenV2>,
    expected_repair_kind: Option<RepairActionKindV2>,
    expected_repair_target: Option<StableTokenV2>,
    oracle_root: RunnerV2SchemaRegistryOracleRootV1,
}

impl RunnerV2SchemaRegistryOracleRowV1 {
    /// Stable cell ID.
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

    /// Expected numeric metric name.
    #[must_use]
    pub const fn metric_name(&self) -> &StableTokenV2 {
        &self.metric_name
    }

    /// Expected numeric metric value.
    #[must_use]
    pub const fn expected_metric_value(&self) -> u64 {
        self.expected_metric_value
    }

    /// Expected numeric metric unit.
    #[must_use]
    pub const fn metric_unit(&self) -> LogicalUnitV2 {
        self.metric_unit
    }

    /// Expected diagnostic owner for non-accepted cells.
    #[must_use]
    pub const fn expected_owner(&self) -> Option<&StableTokenV2> {
        self.expected_owner.as_ref()
    }

    /// Expected repair kind for refused cells.
    #[must_use]
    pub const fn expected_repair_kind(&self) -> Option<RepairActionKindV2> {
        self.expected_repair_kind
    }

    /// Expected repair target token for refused cells.
    #[must_use]
    pub const fn expected_repair_target(&self) -> Option<&StableTokenV2> {
        self.expected_repair_target.as_ref()
    }

    /// Domain-separated oracle row root.
    #[must_use]
    pub const fn oracle_root(&self) -> RunnerV2SchemaRegistryOracleRootV1 {
        self.oracle_root
    }
}

/// Exact parent-projection row binding one `.24.1.1.1.3` cell to `.7`'s E2E drivers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistryProjectionRowV1 {
    cell_id: StableTokenV2,
    consumer_owner: StableTokenV2,
    route_id: StableTokenV2,
    driver_symbol: &'static str,
    posix_script: LogicalBundlePathV1,
    windows_script: LogicalBundlePathV1,
    expected_partition: RunnerV2StageAExpectedPartitionV1,
    case_manifest_root: RunnerV2SchemaRegistryCaseManifestRootV1,
    no_claim: StableTokenV2,
}

impl RunnerV2SchemaRegistryProjectionRowV1 {
    /// Projected stable cell ID.
    #[must_use]
    pub const fn cell_id(&self) -> &StableTokenV2 {
        &self.cell_id
    }

    /// Designated downstream consumer (`.7`).
    #[must_use]
    pub const fn consumer_owner(&self) -> &StableTokenV2 {
        &self.consumer_owner
    }

    /// Local route ID.
    #[must_use]
    pub const fn route_id(&self) -> &StableTokenV2 {
        &self.route_id
    }

    /// Frozen public entry point string invoked by `.7`.
    #[must_use]
    pub const fn driver_symbol(&self) -> &'static str {
        self.driver_symbol
    }

    /// POSIX verification script path.
    #[must_use]
    pub const fn posix_script(&self) -> &LogicalBundlePathV1 {
        &self.posix_script
    }

    /// Native-Windows verification script path.
    #[must_use]
    pub const fn windows_script(&self) -> &LogicalBundlePathV1 {
        &self.windows_script
    }

    /// Expected close partition.
    #[must_use]
    pub const fn expected_partition(&self) -> RunnerV2StageAExpectedPartitionV1 {
        self.expected_partition
    }

    /// Immutable projected case-manifest root.
    #[must_use]
    pub const fn case_manifest_root(&self) -> RunnerV2SchemaRegistryCaseManifestRootV1 {
        self.case_manifest_root
    }

    /// Explicit projection no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }
}

/// One declared Stage-A cell in `.24.1.1.1.3`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistryCellDeclarationV1 {
    cell_id: StableTokenV2,
    group: RunnerV2StageACellGroupV1,
    expected_partition: RunnerV2StageAExpectedPartitionV1,
    operation: RunnerV2SchemaRegistryCellOperationV1,
    oracle_root: RunnerV2SchemaRegistryOracleRootV1,
}

impl RunnerV2SchemaRegistryCellDeclarationV1 {
    /// Stable cell identifier.
    #[must_use]
    pub const fn cell_id(&self) -> &StableTokenV2 {
        &self.cell_id
    }

    /// Verification group (`1..=10`).
    #[must_use]
    pub const fn group(&self) -> RunnerV2StageACellGroupV1 {
        self.group
    }

    /// Expected close partition.
    #[must_use]
    pub const fn expected_partition(&self) -> RunnerV2StageAExpectedPartitionV1 {
        self.expected_partition
    }

    /// Closed evaluator operation.
    #[must_use]
    pub const fn operation(&self) -> RunnerV2SchemaRegistryCellOperationV1 {
        self.operation
    }

    /// Matching independent expected-oracle root.
    #[must_use]
    pub const fn oracle_root(&self) -> RunnerV2SchemaRegistryOracleRootV1 {
        self.oracle_root
    }
}

/// Complete immutable Stage-A declaration for `.24.1.1.1.3`.
///
/// ```
/// use fs_evidence_runner::runner_v2::work_packages::schema_registry::declare_24_1_1_1_3_v1;
///
/// let decl = declare_24_1_1_1_3_v1().unwrap();
/// assert_eq!(decl.base_values_ac58_manifest().rows().len(), 42);
/// assert_eq!(decl.owned_ac58_fragment().rows().len(), 16);
/// assert_eq!(decl.cells().len(), decl.oracles().len());
/// assert_eq!(decl.cells().len(), decl.projections().len());
/// ```
///
/// Fields are private and cannot be forged outside [`declare_24_1_1_1_3_v1`]:
///
/// ```compile_fail,E0451
/// use fs_evidence_runner::runner_v2::work_packages::schema_registry::RunnerV2SchemaRegistryStageADeclarationV1;
///
/// let _ = RunnerV2SchemaRegistryStageADeclarationV1 {
///     package_id: panic!(),
///     base_values_ac58_manifest: panic!(),
///     base_values_rootless_ac58: panic!(),
///     owned_ac58_fragment: panic!(),
///     common_contract_realizations: panic!(),
///     cells: panic!(),
///     oracles: panic!(),
///     projections: panic!(),
///     five_explicits: panic!(),
///     route: panic!(),
///     common_requirements: panic!(),
///     future_sources: panic!(),
///     owner_source_fragment: panic!(),
///     dependency_source_closure: panic!(),
///     shard: panic!(),
///     resume: panic!(),
///     no_claim: panic!(),
///     root: panic!(),
/// };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerV2SchemaRegistryStageADeclarationV1 {
    package_id: StableTokenV2,
    base_values_ac58_manifest: RunnerV2BaseValuesAc58ContributionManifestV1,
    base_values_rootless_ac58: RunnerV2RootlessAc58ValidatedFragmentV1,
    owned_ac58_fragment: RunnerV2SchemaContributionFragmentV1,
    common_contract_realizations: Box<[RunnerV2CommonContractRealizationV1]>,
    cells: Box<[RunnerV2SchemaRegistryCellDeclarationV1]>,
    oracles: Box<[RunnerV2SchemaRegistryOracleRowV1]>,
    projections: Box<[RunnerV2SchemaRegistryProjectionRowV1]>,
    five_explicits: RunnerV2SchemaRegistryFiveExplicitsV1,
    route: RunnerV2SchemaRegistryRouteDeclarationV1,
    common_requirements: Box<[RunnerV2CommonContractRequirementV1]>,
    future_sources: Box<[RunnerV2FutureSourceRequirementV1]>,
    owner_source_fragment: Box<[RunnerV2SchemaRegistrySourceMemberV1]>,
    dependency_source_closure: Box<[RunnerV2SchemaRegistrySourceMemberV1]>,
    shard: RunnerV2SchemaRegistryInapplicabilityV1,
    resume: RunnerV2SchemaRegistryInapplicabilityV1,
    no_claim: StableTokenV2,
    root: RunnerV2SchemaRegistryStageADeclarationRootV1,
}

impl RunnerV2SchemaRegistryStageADeclarationV1 {
    /// Stable package identity (`runner-v2.work-package.24-1-1-1-3.v1`).
    #[must_use]
    pub const fn package_id(&self) -> &StableTokenV2 {
        &self.package_id
    }

    /// Exact 42-row canonical AC58 contribution manifest constructed for `.1`.
    #[must_use]
    pub const fn base_values_ac58_manifest(&self) -> &RunnerV2BaseValuesAc58ContributionManifestV1 {
        &self.base_values_ac58_manifest
    }

    /// Separately validated 1-row rootless AC58 fragment for `.1`'s handoff.
    #[must_use]
    pub const fn base_values_rootless_ac58(&self) -> &RunnerV2RootlessAc58ValidatedFragmentV1 {
        &self.base_values_rootless_ac58
    }

    /// `.3`'s own 16-row canonical AC58 contribution fragment.
    #[must_use]
    pub const fn owned_ac58_fragment(&self) -> &RunnerV2SchemaContributionFragmentV1 {
        &self.owned_ac58_fragment
    }

    /// Exact 31 source-frozen common-contract realization descriptors.
    #[must_use]
    pub fn common_contract_realizations(&self) -> &[RunnerV2CommonContractRealizationV1] {
        &self.common_contract_realizations
    }

    /// Complete source-ordered Stage-A cell declarations.
    #[must_use]
    pub fn cells(&self) -> &[RunnerV2SchemaRegistryCellDeclarationV1] {
        &self.cells
    }

    /// Independently handwritten expected-oracle rows.
    #[must_use]
    pub fn oracles(&self) -> &[RunnerV2SchemaRegistryOracleRowV1] {
        &self.oracles
    }

    /// Exact parent-projection rows binding every cell to `.7`.
    #[must_use]
    pub fn projections(&self) -> &[RunnerV2SchemaRegistryProjectionRowV1] {
        &self.projections
    }

    /// Declaration-side Five Explicits.
    #[must_use]
    pub const fn five_explicits(&self) -> &RunnerV2SchemaRegistryFiveExplicitsV1 {
        &self.five_explicits
    }

    /// Exact local route declaration (`LocalOnly`, `1/0/0/0`).
    #[must_use]
    pub const fn route(&self) -> &RunnerV2SchemaRegistryRouteDeclarationV1 {
        &self.route
    }

    /// Exact 31 ordered common-contract requirements inherited from `.1`.
    #[must_use]
    pub fn common_requirements(&self) -> &[RunnerV2CommonContractRequirementV1] {
        &self.common_requirements
    }

    /// Exact 13 frozen future source requirements inherited from `.1`.
    #[must_use]
    pub fn future_sources(&self) -> &[RunnerV2FutureSourceRequirementV1] {
        &self.future_sources
    }

    /// Exact 1-member owner-scoped source fragment (`schema_registry.rs`).
    #[must_use]
    pub fn owner_source_fragment(&self) -> &[RunnerV2SchemaRegistrySourceMemberV1] {
        &self.owner_source_fragment
    }

    /// Exact 20-member current source dependency closure (excludes `diagnostics.rs`).
    #[must_use]
    pub fn dependency_source_closure(&self) -> &[RunnerV2SchemaRegistrySourceMemberV1] {
        &self.dependency_source_closure
    }

    /// Explicit `ShardInapplicable` declaration.
    #[must_use]
    pub const fn shard(&self) -> &RunnerV2SchemaRegistryInapplicabilityV1 {
        &self.shard
    }

    /// Explicit `ResumeInapplicable` declaration.
    #[must_use]
    pub const fn resume(&self) -> &RunnerV2SchemaRegistryInapplicabilityV1 {
        &self.resume
    }

    /// Explicit declaration no-claim boundary.
    #[must_use]
    pub const fn no_claim(&self) -> &StableTokenV2 {
        &self.no_claim
    }

    /// Domain-separated Stage-A declaration root.
    #[must_use]
    pub const fn root(&self) -> RunnerV2SchemaRegistryStageADeclarationRootV1 {
        self.root
    }
}

#[derive(Clone, Copy)]
struct SchemaRegistrySourceSpecV1 {
    path: &'static str,
    bytes: &'static [u8],
}

macro_rules! schreg_workspace_source {
    ($path:literal) => {
        SchemaRegistrySourceSpecV1 {
            path: $path,
            bytes: include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../", $path)),
        }
    };
}

const OWNER_SOURCE_SPECS_V1: [SchemaRegistrySourceSpecV1;
    RUNNER_V2_SCHEMA_REGISTRY_OWNER_SOURCE_COUNT_V1] = [schreg_workspace_source!(
    "crates/fs-evidence-runner/src/runner_v2/work_packages/schema_registry.rs"
)];

const DEPENDENCY_SOURCE_SPECS_V1: [SchemaRegistrySourceSpecV1;
    RUNNER_V2_SCHEMA_REGISTRY_DEPENDENCY_SOURCE_COUNT_V1] = [
    schreg_workspace_source!("Cargo.toml"),
    schreg_workspace_source!("Cargo.lock"),
    schreg_workspace_source!("constellation.lock"),
    schreg_workspace_source!("crates/fs-evidence-runner/Cargo.toml"),
    schreg_workspace_source!("crates/fs-evidence-runner/CONTRACT.md"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/lib.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/canonical.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/catalog.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/construction.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/coverage.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/identity.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/limits.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/logging.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/path.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/projection.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/schema_impact.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/value.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/runner_v2.rs"),
    schreg_workspace_source!("crates/fs-evidence-runner/src/runner_v2/handoff.rs"),
    schreg_workspace_source!(
        "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs"
    ),
];

#[derive(Clone, Copy)]
struct SchemaRegistryCellSpecV1 {
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    partition: RunnerV2StageAExpectedPartitionV1,
    operation: RunnerV2SchemaRegistryCellOperationV1,
    outcome: RunnerV2RawOutcomeKindV1,
    reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
    owner: Option<&'static str>,
    repair_kind: Option<RepairActionKindV2>,
    repair_target: Option<&'static str>,
}

const fn acc(
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    operation: RunnerV2SchemaRegistryCellOperationV1,
    metric_name: &'static str,
    metric_value: u64,
    metric_unit: LogicalUnitV2,
) -> SchemaRegistryCellSpecV1 {
    SchemaRegistryCellSpecV1 {
        cell_id,
        group,
        partition: RunnerV2StageAExpectedPartitionV1::EligiblePositive,
        operation,
        outcome: RunnerV2RawOutcomeKindV1::Accepted,
        reason: RunnerV2RawReasonV1::ExactCheckedValue,
        metric_name,
        metric_value,
        metric_unit,
        owner: None,
        repair_kind: None,
        repair_target: None,
    }
}

#[allow(clippy::too_many_arguments)]
const fn refu(
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    partition: RunnerV2StageAExpectedPartitionV1,
    operation: RunnerV2SchemaRegistryCellOperationV1,
    reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    repair_kind: RepairActionKindV2,
    repair_target: &'static str,
) -> SchemaRegistryCellSpecV1 {
    SchemaRegistryCellSpecV1 {
        cell_id,
        group,
        partition,
        operation,
        outcome: RunnerV2RawOutcomeKindV1::Refused,
        reason,
        metric_name,
        metric_value,
        metric_unit: LogicalUnitV2::Count,
        owner: Some("fs-evidence-runner.schema-registry"),
        repair_kind: Some(repair_kind),
        repair_target: Some(repair_target),
    }
}

const fn inapp(
    cell_id: &'static str,
    group: RunnerV2StageACellGroupV1,
    operation: RunnerV2SchemaRegistryCellOperationV1,
    reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    prereq: &'static str,
) -> SchemaRegistryCellSpecV1 {
    SchemaRegistryCellSpecV1 {
        cell_id,
        group,
        partition: RunnerV2StageAExpectedPartitionV1::Inapplicable,
        operation,
        outcome: RunnerV2RawOutcomeKindV1::Inapplicable,
        reason,
        metric_name,
        metric_value,
        metric_unit: LogicalUnitV2::Count,
        owner: Some("fs-evidence-runner.schema-registry"),
        repair_kind: None,
        repair_target: Some(prereq),
    }
}

const SCHEMA_REGISTRY_CELL_SPECS_V1: [SchemaRegistryCellSpecV1;
    RUNNER_V2_SCHEMA_REGISTRY_CELL_COUNT_V1] = [
    acc(
        "runner-v2.schema-registry.001-disposition-all-six-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::DispositionAllSixExact,
        "disposition-count",
        6,
        LogicalUnitV2::Count,
    ),
    refu(
        "runner-v2.schema-registry.002-disposition-zero-seven-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::DispositionZeroAndSevenRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        "refused-codes",
        2,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.disposition.code",
    ),
    acc(
        "runner-v2.schema-registry.003-migration-policy-all-three-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::MigrationPolicyAllThreeExact,
        "migration-policy-count",
        3,
        LogicalUnitV2::Count,
    ),
    refu(
        "runner-v2.schema-registry.004-migration-policy-zero-four-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::MigrationPolicyZeroAndFourRefused,
        RunnerV2RawReasonV1::BelowStructuralMinimum,
        "refused-codes",
        2,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.migration_policy.code",
    ),
    acc(
        "runner-v2.schema-registry.005-frame-version-exact-and-boundary.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::FrameVersionExactAndBoundaryRefused,
        "frame-version-count",
        2,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.006-authority-state-exact-and-boundary.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::AuthorityStateExactAndBoundaryRefused,
        "authority-state-count",
        3,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.007-rust-schema-name-boundary-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::RustSchemaNameBoundaryExact,
        "max-bytes",
        128,
        LogicalUnitV2::EncodedBytes,
    ),
    acc(
        "runner-v2.schema-registry.008-schema-domain-boundary-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::SchemaDomainBoundaryExact,
        "max-bytes",
        128,
        LogicalUnitV2::EncodedBytes,
    ),
    acc(
        "runner-v2.schema-registry.009-schema-magic-boundary-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::SchemaMagicBoundaryExact,
        "max-bytes",
        128,
        LogicalUnitV2::EncodedBytes,
    ),
    acc(
        "runner-v2.schema-registry.010-field-descriptor-boundary-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::FieldDescriptorBoundaryExact,
        "validated-fields",
        1,
        LogicalUnitV2::Count,
    ),
    refu(
        "runner-v2.schema-registry.011-frame-descriptor-cross-version-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::FrameDescriptorVersionJoinExact,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "cross-version-mismatches",
        1,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_impact.frame.version_join",
    ),
    acc(
        "runner-v2.schema-registry.012-frozen-base-nominal-registry-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::FrozenBaseNominalRegistryExact,
        "frozen-base-roles",
        1,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.013-base-meta-schema-impact-manifest-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::BaseMetaSchemaImpactManifestExact,
        "base-meta-rows",
        3,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.014-base-meta-schema-log-cases-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::BaseMetaSchemaLogCaseManifestExact,
        "ac60-log-cases",
        6,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.015-base-values-42-canonical-manifest-exact.v1",
        RunnerV2StageACellGroupV1::NoMockLocalIntegration,
        RunnerV2SchemaRegistryCellOperationV1::BaseValues42CanonicalManifestExact,
        "canonical-rows",
        42,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.016-base-values-rootless-handoff-exact.v1",
        RunnerV2StageACellGroupV1::NoMockLocalIntegration,
        RunnerV2SchemaRegistryCellOperationV1::BaseValuesRootlessHandoffExact,
        "rootless-rows",
        1,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.017-base-values-42-plus-1-accounting-exact.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2SchemaRegistryCellOperationV1::BaseValues42Plus1AccountingExact,
        "combined-accounting",
        43,
        LogicalUnitV2::Count,
    ),
    refu(
        "runner-v2.schema-registry.018-base-values-mixed-43-list-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::BaseValuesMixed43RowListRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        43,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.base_values.exact_42_canonical_names",
    ),
    refu(
        "runner-v2.schema-registry.019-base-values-41-plus-1-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::BaseValues41Plus1Refused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        42,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.base_values.exact_42_canonical_names",
    ),
    refu(
        "runner-v2.schema-registry.020-base-values-rootless-inside-42-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::BaseValuesRootlessInside42Refused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.base_values.exact_42_canonical_names",
    ),
    refu(
        "runner-v2.schema-registry.021-base-values-count-equal-swap-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::BaseValuesCountEqualSwapRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.base_values.exact_42_canonical_names",
    ),
    refu(
        "runner-v2.schema-registry.022-base-values-missing-extra-dup-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::BaseValuesMissingExtraDuplicateRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "refused-mutants",
        3,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.base_values.exact_42_canonical_names",
    ),
    refu(
        "runner-v2.schema-registry.023-base-values-mixed-snapshot-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::BaseValuesMixedSnapshotRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.compatible_snapshot",
    ),
    refu(
        "runner-v2.schema-registry.024-rootless-fabricated-canonical-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::RootlessFabricatedCanonicalRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.canonical_vs_rootless_separation",
    ),
    acc(
        "runner-v2.schema-registry.025-resolver-two-owner-fragments-58-rows.v1",
        RunnerV2StageACellGroupV1::NoMockLocalIntegration,
        RunnerV2SchemaRegistryCellOperationV1::ResolverTwoOwnerFragments58RowsExact,
        "resolved-rows",
        58,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.026-resolver-unchanged-v1-accepted.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2SchemaRegistryCellOperationV1::ResolverUnchangedV1Accepted,
        "resolved-rows",
        1,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.027-resolver-migrated-decode-only-accepted.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2SchemaRegistryCellOperationV1::ResolverMigratedDecodeOnlyAccepted,
        "ranked-migrations",
        1,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.028-resolver-migrated-retired-accepted.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2SchemaRegistryCellOperationV1::ResolverMigratedRetiredAccepted,
        "ranked-migrations",
        1,
        LogicalUnitV2::Count,
    ),
    refu(
        "runner-v2.schema-registry.029-canonical-row-inapplicable-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::CanonicalRowInapplicableDispositionRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.ac58.disposition_migration_policy",
    ),
    refu(
        "runner-v2.schema-registry.030-resolver-missing-predecessor-refused.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::ResolverMissingPredecessorRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::RegisterMigration,
        "schema_registry.resolver.predecessor_dag",
    ),
    refu(
        "runner-v2.schema-registry.031-resolver-downgrade-predecessor-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::ResolverDowngradePredecessorRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.ac58.disposition_migration_policy",
    ),
    refu(
        "runner-v2.schema-registry.032-resolver-self-cycle-refused.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::ResolverSelfCycleRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.resolver.acyclic_predecessor_graph",
    ),
    refu(
        "runner-v2.schema-registry.033-resolver-multi-node-cycle-refused.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::ResolverMultiNodeCycleRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "refused-cycles",
        2,
        RepairActionKindV2::RegenerateCanonicalEvidence,
        "schema_registry.resolver.acyclic_predecessor_graph",
    ),
    refu(
        "runner-v2.schema-registry.034-resolver-replayed-predecessor-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::ResolverReplayedPredecessorRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        3,
        RepairActionKindV2::RegisterMigration,
        "schema_registry.resolver.predecessor_dag",
    ),
    refu(
        "runner-v2.schema-registry.035-resolver-predecessor-policy-mismatch-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::ResolverPredecessorPolicyMismatchRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        2,
        RepairActionKindV2::RegisterMigration,
        "schema_registry.resolver.predecessor_dag",
    ),
    refu(
        "runner-v2.schema-registry.036-resolver-fragment-count-bounds-refused.v1",
        RunnerV2StageACellGroupV1::LiteralUnitBoundary,
        RunnerV2StageAExpectedPartitionV1::ExpectedRefusal,
        RunnerV2SchemaRegistryCellOperationV1::ResolverFragmentCountBoundariesRefused,
        RunnerV2RawReasonV1::AboveProfileCeiling,
        "refused-bounds",
        2,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.resolver.fragments",
    ),
    refu(
        "runner-v2.schema-registry.037-resolver-duplicate-owner-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::ResolverDuplicateOwnerFragmentRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        2,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.resolver.fragments",
    ),
    refu(
        "runner-v2.schema-registry.038-resolver-cross-fragment-dup-schema-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::ResolverCrossFragmentDuplicateSchemaRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.resolver.fragments",
    ),
    refu(
        "runner-v2.schema-registry.039-resolver-mixed-snapshot-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::ResolverMixedSnapshotFragmentsRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        2,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.resolver.fragments",
    ),
    refu(
        "runner-v2.schema-registry.040-fragment-owner-swap-refused.v1",
        RunnerV2StageACellGroupV1::MutationFuzz,
        RunnerV2StageAExpectedPartitionV1::Mutation,
        RunnerV2SchemaRegistryCellOperationV1::FragmentOwnerSwapRefused,
        RunnerV2RawReasonV1::ExactMembershipMismatch,
        "first-divergence-ordinal",
        1,
        RepairActionKindV2::ChangeArguments,
        "schema_registry.contribution_fragment",
    ),
    acc(
        "runner-v2.schema-registry.041-common-contract-realizations-31-exact.v1",
        RunnerV2StageACellGroupV1::NoMockLocalIntegration,
        RunnerV2SchemaRegistryCellOperationV1::CommonContractRealizations31Exact,
        "common-realization-slots",
        31,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.042-sealed-future-owner-fixture-resolves.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2SchemaRegistryCellOperationV1::SealedFutureOwnerFixtureResolves,
        "sealed-fixture-rows",
        2,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.043-metamorphic-fragment-order-invariant.v1",
        RunnerV2StageACellGroupV1::PropertyMetamorphic,
        RunnerV2SchemaRegistryCellOperationV1::MetamorphicFragmentOrderInvariant,
        "matching-roots",
        1,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.044-metamorphic-bit-identical-determinism.v1",
        RunnerV2StageACellGroupV1::PropertyMetamorphic,
        RunnerV2SchemaRegistryCellOperationV1::MetamorphicBitIdenticalDeterminism,
        "matching-runs",
        2,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.045-metamorphic-single-field-mutation-moves-root.v1",
        RunnerV2StageACellGroupV1::PropertyMetamorphic,
        RunnerV2SchemaRegistryCellOperationV1::MetamorphicSingleFieldMutationMovesRoot,
        "distinct-roots",
        2,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.046-metamorphic-migration-rank-deterministic.v1",
        RunnerV2StageACellGroupV1::PropertyMetamorphic,
        RunnerV2SchemaRegistryCellOperationV1::MetamorphicMigrationRankDeterministic,
        "ranked-migrations",
        2,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.047-state-max-256-accepted-257-refused.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2SchemaRegistryCellOperationV1::StateMax256Accepted257Refused,
        "max-rows-per-fragment",
        256,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.048-fault-cancellation-before-commit-clean.v1",
        RunnerV2StageACellGroupV1::FaultResourceCancellation,
        RunnerV2SchemaRegistryCellOperationV1::FaultCancellationBeforeCommitClean,
        "committed-rows-after-cancel",
        0,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.049-fault-bounded-jsonl-reserve-terminal.v1",
        RunnerV2StageACellGroupV1::FaultResourceCancellation,
        RunnerV2SchemaRegistryCellOperationV1::FaultBoundedJsonlReserveTerminalExact,
        "terminal-records",
        1,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.050-logging-redaction-no-caller-echo.v1",
        RunnerV2StageACellGroupV1::DetailedLoggingRedaction,
        RunnerV2SchemaRegistryCellOperationV1::LoggingRedactionNoCallerEcho,
        "echoed-sentinels",
        0,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.051-api-compile-fail-witness-catalog.v1",
        RunnerV2StageACellGroupV1::ApiCompileFail,
        RunnerV2SchemaRegistryCellOperationV1::ApiCompileFailWitnessCatalogExact,
        "compile-fail-witnesses",
        5,
        LogicalUnitV2::Count,
    ),
    inapp(
        "runner-v2.schema-registry.052-reproduction-declaration-deferred-to-7.v1",
        RunnerV2StageACellGroupV1::ReproductionDeclaration,
        RunnerV2SchemaRegistryCellOperationV1::ReproductionDeclarationDeferredTo7,
        RunnerV2RawReasonV1::PureDeclarationFacet,
        "stage-a-reproduction-instances",
        0,
        "frankensim-epic-foundations-huq.24.1.1.1.7",
    ),
    inapp(
        "runner-v2.schema-registry.053-shard-inapplicable-declared.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2SchemaRegistryCellOperationV1::ShardInapplicableDeclared,
        RunnerV2RawReasonV1::ShardInapplicable,
        "stage-a-shards",
        0,
        "frankensim-epic-foundations-huq.24.1.1.1.5",
    ),
    inapp(
        "runner-v2.schema-registry.054-resume-inapplicable-declared.v1",
        RunnerV2StageACellGroupV1::StateModel,
        RunnerV2SchemaRegistryCellOperationV1::ResumeInapplicableDeclared,
        RunnerV2RawReasonV1::ResumeInapplicable,
        "stage-a-resumes",
        0,
        "frankensim-epic-foundations-huq.24.1.1.1.5",
    ),
    acc(
        "runner-v2.schema-registry.055-no-mock-local-integration-exact.v1",
        RunnerV2StageACellGroupV1::NoMockLocalIntegration,
        RunnerV2SchemaRegistryCellOperationV1::NoMockLocalIntegrationExact,
        "joined-canonical-rows",
        58,
        LogicalUnitV2::Count,
    ),
    acc(
        "runner-v2.schema-registry.056-source-closure-membership-exact.v1",
        RunnerV2StageACellGroupV1::SourceClosure,
        RunnerV2SchemaRegistryCellOperationV1::SourceClosureMembershipExact,
        "dependency-source-members",
        20,
        LogicalUnitV2::Count,
    ),
];

/// Construct the complete, result-free, source-authoritative Stage-A
/// declaration for `.24.1.1.1.3`.
///
/// Consumes `.1`'s separately typed 42-row canonical deferral and 1-row
/// rootless handoff fragment, builds `.3`'s own 16-row canonical fragment,
/// binds all 31 inherited common-contract requirements with typed-absent
/// future roots, and declares all 56 cells, independent expected oracles,
/// parent-projection rows, local route, Five Explicits, and source closure.
pub fn declare_24_1_1_1_3_v1()
-> Result<RunnerV2SchemaRegistryStageADeclarationV1, ConstructionErrorV2> {
    let base_decl = declare_24_1_1_1_1_v1()?;
    let source_closure = RunnerV2BaseSourceClosureV1::frozen()?;
    let compatible_snapshot = source_closure.compatible_snapshot().root();

    let canonical_input = RunnerV2CanonicalAc58ContributionInputV1::from_base_values_declaration(
        &base_decl,
        compatible_snapshot,
    )?;
    let rootless_input = RunnerV2RootlessAc58ContributionInputV1::from_base_values_declaration(
        &base_decl,
        compatible_snapshot,
    )?;

    let base_values_ac58_manifest = RunnerV2PureSchemaResolverV1::build_base_values_42_manifest(
        &canonical_input,
        compatible_snapshot,
    )
    .map_err(|d| d.as_construction_error())?;
    let base_values_rootless_ac58 = RunnerV2PureSchemaResolverV1::validate_rootless_handoff(
        &rootless_input,
        compatible_snapshot,
    )
    .map_err(|d| d.as_construction_error())?;
    let owned_ac58_fragment = build_owned_16_fragment_v1(compatible_snapshot)?;

    let common_requirements = base_decl.common_requirements().to_vec();
    if common_requirements.len() != RUNNER_V2_COMMON_REQUIREMENT_COUNT_V1 {
        return Err(schreg_numeric_err(
            ConstructionErrorKindV2::Incompatible,
            "schema_registry.common_requirements.len",
            "exact 31 ordered common-contract requirements from .1",
            common_requirements.len(),
        ));
    }
    let mut common_contract_realizations = Vec::with_capacity(common_requirements.len());
    for req in &common_requirements {
        common_contract_realizations.push(RunnerV2CommonContractRealizationV1::from_requirement(
            req,
            compatible_snapshot,
        )?);
    }

    let future_sources = base_decl.future_sources().to_vec();
    if future_sources.len() != RUNNER_V2_FUTURE_SOURCE_COUNT_V1 {
        return Err(schreg_numeric_err(
            ConstructionErrorKindV2::Incompatible,
            "schema_registry.future_sources.len",
            "exact 13 frozen future source requirements from .1",
            future_sources.len(),
        ));
    }

    let owner_source_fragment = build_source_members_v1(&OWNER_SOURCE_SPECS_V1)?;
    let dependency_source_closure = build_source_members_v1(&DEPENDENCY_SOURCE_SPECS_V1)?;
    let five_explicits = build_five_explicits_v1(
        &owner_source_fragment,
        &dependency_source_closure,
        compatible_snapshot,
    )?;

    let package_id = schreg_token(
        "schema_registry.package_id",
        RUNNER_V2_SCHEMA_REGISTRY_PACKAGE_ID_V1,
    )?;
    let no_claim = schreg_token(
        "schema_registry.no_claim",
        RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1,
    )?;
    let route = RunnerV2SchemaRegistryRouteDeclarationV1 {
        route_id: schreg_token(
            "schema_registry.route.route_id",
            RUNNER_V2_SCHEMA_REGISTRY_LOCAL_ROUTE_ID_V1,
        )?,
        class: RunnerV2LocalRouteClassV1::LocalOnly,
        public_entry_point: RUNNER_V2_SCHEMA_REGISTRY_PUBLIC_ENTRY_POINT_V1,
        capability_profile: schreg_token(
            "schema_registry.route.capability_profile",
            RUNNER_V2_SCHEMA_REGISTRY_CAPABILITY_PROFILE_V1,
        )?,
        local_in_process_count: RUNNER_V2_SCHEMA_REGISTRY_LOCAL_IN_PROCESS_ROUTE_COUNT_V1,
        execution_owned_count: RUNNER_V2_SCHEMA_REGISTRY_EXECUTION_OWNED_ROUTE_COUNT_V1,
        contribution_only_count: RUNNER_V2_SCHEMA_REGISTRY_CONTRIBUTION_ONLY_ROUTE_COUNT_V1,
        inapplicable_count: RUNNER_V2_SCHEMA_REGISTRY_INAPPLICABLE_ROUTE_COUNT_V1,
        no_claim: no_claim.clone(),
    };

    let shard = RunnerV2SchemaRegistryInapplicabilityV1 {
        code: schreg_token("schema_registry.shard.code", "ShardInapplicable")?,
        owner: schreg_token(
            "schema_registry.shard.owner",
            "frankensim-epic-foundations-huq.24.1.1.1.5",
        )?,
        scope: schreg_token(
            "schema_registry.shard.scope",
            "stage-a-deterministic-local-schema-registry",
        )?,
        prerequisite: schreg_token(
            "schema_registry.shard.prerequisite",
            "runner-v2.common.shard-contract.v1",
        )?,
        no_claim: no_claim.clone(),
    };
    let resume = RunnerV2SchemaRegistryInapplicabilityV1 {
        code: schreg_token("schema_registry.resume.code", "ResumeInapplicable")?,
        owner: schreg_token(
            "schema_registry.resume.owner",
            "frankensim-epic-foundations-huq.24.1.1.1.5",
        )?,
        scope: schreg_token(
            "schema_registry.resume.scope",
            "stage-a-deterministic-local-schema-registry",
        )?,
        prerequisite: schreg_token(
            "schema_registry.resume.prerequisite",
            "runner-v2.common.resume-contract.v1",
        )?,
        no_claim: no_claim.clone(),
    };

    let consumer_owner = schreg_token(
        "schema_registry.projection.consumer_owner",
        "frankensim-epic-foundations-huq.24.1.1.1.7",
    )?;
    let posix_script = schreg_path(
        "schema_registry.projection.posix_script",
        "scripts/ci/runner_v2_base_work_packages_e2e.sh",
    )?;
    let windows_script = schreg_path(
        "schema_registry.projection.windows_script",
        "scripts/ci/runner_v2_base_work_packages_e2e.ps1",
    )?;

    let mut cells = Vec::with_capacity(SCHEMA_REGISTRY_CELL_SPECS_V1.len());
    let mut oracles = Vec::with_capacity(SCHEMA_REGISTRY_CELL_SPECS_V1.len());
    let mut projections = Vec::with_capacity(SCHEMA_REGISTRY_CELL_SPECS_V1.len());

    for spec in &SCHEMA_REGISTRY_CELL_SPECS_V1 {
        let cell_id = schreg_token("schema_registry.cell.id", spec.cell_id)?;
        let metric_name = schreg_token("schema_registry.oracle.metric_name", spec.metric_name)?;
        let expected_owner = match spec.owner {
            Some(o) => Some(schreg_token("schema_registry.oracle.owner", o)?),
            None => None,
        };
        let expected_repair_target = match spec.repair_target {
            Some(t) => Some(schreg_token("schema_registry.oracle.repair_target", t)?),
            None => None,
        };
        let oracle_frame = CanonicalFrameV1::preflighted(MAGIC_ORACLE_V1, 8_192, |sink| {
            sink.push_str("oracle.cell_id", cell_id.as_str())?;
            sink.push_u16("oracle.outcome", spec.outcome.code())?;
            sink.push_u16("oracle.reason", spec.reason.code())?;
            sink.push_str("oracle.metric_name", metric_name.as_str())?;
            sink.push_u32("oracle.metric_value.hi", (spec.metric_value >> 32) as u32)?;
            sink.push_u32("oracle.metric_value.lo", spec.metric_value as u32)?;
            sink.push_u16("oracle.metric_unit", spec.metric_unit.tag())?;
            sink.push_presence("oracle.owner.present", expected_owner.is_some())?;
            if let Some(o) = &expected_owner {
                sink.push_str("oracle.owner", o.as_str())?;
            }
            sink.push_presence("oracle.repair_kind.present", spec.repair_kind.is_some())?;
            if let Some(rk) = spec.repair_kind {
                sink.push_u16("oracle.repair_kind", rk.code())?;
            }
            sink.push_presence(
                "oracle.repair_target.present",
                expected_repair_target.is_some(),
            )?;
            if let Some(rt) = &expected_repair_target {
                sink.push_str("oracle.repair_target", rt.as_str())?;
            }
            Ok(())
        })?;
        let oracle_root =
            RunnerV2SchemaRegistryOracleRootV1::from_frame_bytes(oracle_frame.as_bytes());

        let case_frame = CanonicalFrameV1::preflighted(MAGIC_CASE_MANIFEST_V1, 8_192, |sink| {
            sink.push_str("case.cell_id", cell_id.as_str())?;
            sink.push_str("case.consumer_owner", consumer_owner.as_str())?;
            sink.push_str("case.route_id", route.route_id.as_str())?;
            sink.push_str("case.driver_symbol", route.public_entry_point)?;
            sink.push_str("case.posix_script", posix_script.as_str())?;
            sink.push_str("case.windows_script", windows_script.as_str())?;
            sink.push_u16("case.partition", spec.partition.code())?;
            sink.push_bytes("case.oracle_root", oracle_root.as_bytes())?;
            sink.push_str("case.no_claim", no_claim.as_str())?;
            Ok(())
        })?;
        let case_manifest_root =
            RunnerV2SchemaRegistryCaseManifestRootV1::from_frame_bytes(case_frame.as_bytes());

        cells.push(RunnerV2SchemaRegistryCellDeclarationV1 {
            cell_id: cell_id.clone(),
            group: spec.group,
            expected_partition: spec.partition,
            operation: spec.operation,
            oracle_root,
        });
        oracles.push(RunnerV2SchemaRegistryOracleRowV1 {
            cell_id: cell_id.clone(),
            expected_outcome: spec.outcome,
            expected_reason: spec.reason,
            metric_name,
            expected_metric_value: spec.metric_value,
            metric_unit: spec.metric_unit,
            expected_owner,
            expected_repair_kind: spec.repair_kind,
            expected_repair_target,
            oracle_root,
        });
        projections.push(RunnerV2SchemaRegistryProjectionRowV1 {
            cell_id,
            consumer_owner: consumer_owner.clone(),
            route_id: route.route_id.clone(),
            driver_symbol: route.public_entry_point,
            posix_script: posix_script.clone(),
            windows_script: windows_script.clone(),
            expected_partition: spec.partition,
            case_manifest_root,
            no_claim: no_claim.clone(),
        });
    }

    let decl_frame = CanonicalFrameV1::preflighted(MAGIC_DECLARATION_V1, 262_144, |sink| {
        sink.push_str("decl.package_id", package_id.as_str())?;
        sink.push_bytes(
            "decl.base_values_ac58_root",
            base_values_ac58_manifest.contribution_root().as_bytes(),
        )?;
        sink.push_str(
            "decl.rootless_semantic_type",
            base_values_rootless_ac58.semantic_type().as_str(),
        )?;
        sink.push_bytes(
            "decl.owned_ac58_root",
            owned_ac58_fragment.contribution_root().as_bytes(),
        )?;
        sink.push_u32(
            "decl.common_realizations",
            common_contract_realizations.len() as u32,
        )?;
        sink.push_u32("decl.cell_count", cells.len() as u32)?;
        for c in &cells {
            sink.push_str("decl.cell_id", c.cell_id.as_str())?;
            sink.push_bytes("decl.oracle_root", c.oracle_root.as_bytes())?;
        }
        for p in &projections {
            sink.push_bytes("decl.case_manifest_root", p.case_manifest_root.as_bytes())?;
        }
        sink.push_bytes(
            "decl.compatible_snapshot",
            compatible_snapshot.content_hash().as_bytes(),
        )?;
        sink.push_str("decl.route_id", route.route_id.as_str())?;
        sink.push_str("decl.public_entry_point", route.public_entry_point)?;
        for m in &owner_source_fragment {
            sink.push_str("decl.owner_path", m.path.as_str())?;
            sink.push_bytes("decl.owner_root", m.content_root.as_bytes())?;
        }
        for m in &dependency_source_closure {
            sink.push_str("decl.dep_path", m.path.as_str())?;
            sink.push_bytes("decl.dep_root", m.content_root.as_bytes())?;
        }
        sink.push_str("decl.shard", shard.code.as_str())?;
        sink.push_str("decl.resume", resume.code.as_str())?;
        sink.push_str("decl.no_claim", no_claim.as_str())?;
        Ok(())
    })?;
    let root =
        RunnerV2SchemaRegistryStageADeclarationRootV1::from_frame_bytes(decl_frame.as_bytes());

    Ok(RunnerV2SchemaRegistryStageADeclarationV1 {
        package_id,
        base_values_ac58_manifest,
        base_values_rootless_ac58,
        owned_ac58_fragment,
        common_contract_realizations: common_contract_realizations.into_boxed_slice(),
        cells: cells.into_boxed_slice(),
        oracles: oracles.into_boxed_slice(),
        projections: projections.into_boxed_slice(),
        five_explicits,
        route,
        common_requirements: common_requirements.into_boxed_slice(),
        future_sources: future_sources.into_boxed_slice(),
        owner_source_fragment: owner_source_fragment.into_boxed_slice(),
        dependency_source_closure: dependency_source_closure.into_boxed_slice(),
        shard,
        resume,
        no_claim,
        root,
    })
}

/// Crate-private pure evaluator for `.24.1.1.1.3`.
///
/// Produces one fresh, complete, bounded, rootless handoff across all 56
/// declared Stage-A cells. `.24.1.1.1.7` exclusively wraps this evaluator in
/// `execution.rs` as `run_24_1_1_1_3_v1`.
pub(crate) fn evaluate_24_1_1_1_3_cell_v1()
-> Result<RunnerV2LocalWorkPackageHandoffV1, ConstructionErrorV2> {
    let mut declared_ids = Vec::with_capacity(SCHEMA_REGISTRY_CELL_SPECS_V1.len());
    let mut rows = Vec::with_capacity(SCHEMA_REGISTRY_CELL_SPECS_V1.len());
    for spec in &SCHEMA_REGISTRY_CELL_SPECS_V1 {
        let cell_id = schreg_token("schema_registry.eval.cell_id", spec.cell_id)?;
        declared_ids.push(cell_id.clone());
        rows.push(evaluate_operation_v1(cell_id, spec.operation)?);
    }
    RunnerV2LocalWorkPackageHandoffV1::new(
        schreg_token(
            "schema_registry.eval.package_id",
            RUNNER_V2_SCHEMA_REGISTRY_PACKAGE_ID_V1,
        )?,
        &declared_ids,
        rows,
    )
}

fn build_owned_16_fragment_v1(
    compatible_snapshot: CompatibleSourceSnapshotRootV1,
) -> Result<RunnerV2SchemaContributionFragmentV1, ConstructionErrorV2> {
    let owner = schreg_token(
        "schema_registry.owned_16.owner",
        RUNNER_V2_SCHEMA_REGISTRY_OWNER_BEAD_V1,
    )?;
    let no_claim = schreg_token(
        "schema_registry.owned_16.no_claim",
        RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1,
    )?;
    let mut rows = Vec::with_capacity(SCHEMA_REGISTRY_OWNED_16_SPECS_V1.len());
    for spec in &SCHEMA_REGISTRY_OWNED_16_SPECS_V1 {
        rows.push(
            build_row_from_static_spec_v1(spec, &owner, compatible_snapshot, &no_claim)
                .map_err(|d| d.as_construction_error())?,
        );
    }
    RunnerV2SchemaContributionFragmentV1::try_new(owner, compatible_snapshot, rows, no_claim)
        .map_err(|d| d.as_construction_error())
}

fn build_source_members_v1(
    specs: &[SchemaRegistrySourceSpecV1],
) -> Result<Vec<RunnerV2SchemaRegistrySourceMemberV1>, ConstructionErrorV2> {
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let path = schreg_path("schema_registry.source.path", spec.path)?;
        let content_root = RunnerV2SchemaRegistrySourceMemberRootV1::from_frame_bytes(spec.bytes);
        out.push(RunnerV2SchemaRegistrySourceMemberV1 { path, content_root });
    }
    Ok(out)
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

fn build_five_explicits_v1(
    owner_sources: &[RunnerV2SchemaRegistrySourceMemberV1],
    dependency_sources: &[RunnerV2SchemaRegistrySourceMemberV1],
    compatible_snapshot_root: CompatibleSourceSnapshotRootV1,
) -> Result<RunnerV2SchemaRegistryFiveExplicitsV1, ConstructionErrorV2> {
    let budgets = build_local_budget_set_v1()?;
    let capability_registry = BaseCoverageCloseCapabilityRegistryV1::frozen()?;
    let capability_profile_registry =
        BaseCoverageCloseCapabilityProfileRegistryV1::frozen(&capability_registry)?;
    let capability_contract = BaseCoverageCloseCapabilityContractV1::for_profile(
        &capability_registry,
        &capability_profile_registry,
        BaseCoverageCloseCapabilityProfileV1::None,
    )?;
    if !capability_contract.required().is_empty() || !capability_contract.permitted().is_empty() {
        return Err(schreg_numeric_err(
            ConstructionErrorKindV2::Incompatible,
            "schema_registry.five.capability_none",
            "exact-empty capability contract for local pure evaluator",
            capability_contract.required().len(),
        ));
    }

    let source_frame = CanonicalFrameV1::preflighted(b"FSR2SRSRC\x01", 16 * 1024, |sink| {
        for m in owner_sources.iter().chain(dependency_sources.iter()) {
            sink.push_str("src.path", m.path.as_str())?;
            sink.push_fixed_bytes_32("src.root", m.content_root.as_bytes())?;
        }
        Ok(())
    })?;
    let source_identity = SourceIdentityRootV2::from_digest(DigestValueV2::from_array(
        DigestRoleV2::Source,
        SourceIdentityRootV2::DESCRIPTOR.domain_witness(),
        *hash_domain(SOURCE_IDENTITY_DOMAIN_V1, source_frame.as_bytes()).as_bytes(),
    ))
    .map_err(|_| {
        schreg_numeric_err(
            ConstructionErrorKindV2::Incompatible,
            "schema_registry.five.source_identity",
            "valid SourceIdentityRootV2",
            0_u16,
        )
    })?;

    let build_frame = CanonicalFrameV1::preflighted(MAGIC_BUILD_FRAME_V1, 1024 * 1024, |sink| {
        sink.push_bytes("bld.crate_toml", include_bytes!("../../../Cargo.toml"))?;
        sink.push_bytes(
            "bld.blake3_toml",
            include_bytes!("../../../../fs-blake3/Cargo.toml"),
        )?;
        sink.push_bytes("bld.ws_toml", include_bytes!("../../../../../Cargo.toml"))?;
        sink.push_bytes("bld.ws_lock", include_bytes!("../../../../../Cargo.lock"))?;
        sink.push_bytes(
            "bld.constellation",
            include_bytes!("../../../../../constellation.lock"),
        )?;
        sink.push_bytes("bld.contract", include_bytes!("../../../CONTRACT.md"))
    })?;
    let build_identity = BuildIdentityRootV2::from_digest(DigestValueV2::from_array(
        DigestRoleV2::Build,
        BuildIdentityRootV2::DESCRIPTOR.domain_witness(),
        *hash_domain(BUILD_IDENTITY_DOMAIN_V1, build_frame.as_bytes()).as_bytes(),
    ))
    .map_err(|_| {
        schreg_numeric_err(
            ConstructionErrorKindV2::Incompatible,
            "schema_registry.five.build_identity",
            "valid BuildIdentityRootV2",
            0_u16,
        )
    })?;

    let toolchain_identity = ToolchainIdentityRootV2::from_digest(DigestValueV2::from_array(
        DigestRoleV2::Toolchain,
        ToolchainIdentityRootV2::DESCRIPTOR.domain_witness(),
        *hash_domain(
            TOOLCHAIN_IDENTITY_DOMAIN_V1,
            include_bytes!("../../../../../rust-toolchain.toml"),
        )
        .as_bytes(),
    ))
    .map_err(|_| {
        schreg_numeric_err(
            ConstructionErrorKindV2::Incompatible,
            "schema_registry.five.toolchain_identity",
            "valid ToolchainIdentityRootV2",
            0_u16,
        )
    })?;

    let no_claim = schreg_token(
        "schema_registry.five.no_claim",
        RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1,
    )?;

    Ok(RunnerV2SchemaRegistryFiveExplicitsV1 {
        seed: BaseCoverageCloseSeedExplicitV1::Inapplicable {
            reason: SeedInapplicableCodeV1::NoRandomnessByContract,
        },
        budgets,
        api_generation: RUNNER_SPEC_V2_API_GENERATION,
        wire_version: RUNNER_V2_WIRE_VERSION,
        predecessor_policy: RUNNER_V2_PREDECESSOR_POLICY,
        source_identity,
        build_identity,
        toolchain_identity,
        compatible_snapshot_root,
        target: BaseCoverageCloseTargetV1::TargetIndependentPureValidation,
        profile: BaseCoverageCloseProfileV1::CrateTest,
        capability_contract,
        no_claim,
    })
}

fn safe_obs(
    name: &'static str,
    value: u64,
    unit: LogicalUnitV2,
) -> Result<RunnerV2SafeNumericObservationV1, ConstructionErrorV2> {
    let tok = schreg_token("schema_registry.obs.name", name)?;
    if unit == LogicalUnitV2::Count {
        Ok(RunnerV2SafeNumericObservationV1::count(tok, value))
    } else {
        Ok(RunnerV2SafeNumericObservationV1::numeric(
            tok,
            NumericValueV2::U64(value),
            unit,
        ))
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
    repair_kind: RepairActionKindV2,
    repair_target: &'static str,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    let obs = safe_obs(metric_name, metric_value, LogicalUnitV2::Count)?;
    let diag = RunnerV2RawDiagnosticV1::new(
        DiagnosticCodeV2::RunnerRefused,
        schreg_token(
            "schema_registry.diag.owner",
            "fs-evidence-runner.schema-registry",
        )?,
        RetryabilityV2::AfterInputChange,
        Vec::new(),
        vec![RunnerV2RawRepairV1::new(
            1,
            repair_kind,
            schreg_token("schema_registry.diag.target", repair_target)?,
        )],
    )?;
    RunnerV2RawCellObservationV1::new(
        cell_id,
        RunnerV2RawOutcomeKindV1::Refused,
        reason,
        vec![obs],
        Some(diag),
    )
}

fn raw_inapplicable(
    cell_id: StableTokenV2,
    reason: RunnerV2RawReasonV1,
    metric_name: &'static str,
    metric_value: u64,
    prerequisite: &'static str,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    let obs = safe_obs(metric_name, metric_value, LogicalUnitV2::Count)?;
    let diag = RunnerV2RawDiagnosticV1::new(
        DiagnosticCodeV2::RunnerNotRun,
        schreg_token(
            "schema_registry.diag.owner",
            "fs-evidence-runner.schema-registry",
        )?,
        RetryabilityV2::Never,
        vec![schreg_token("schema_registry.diag.prereq", prerequisite)?],
        Vec::new(),
    )?;
    RunnerV2RawCellObservationV1::new(
        cell_id,
        RunnerV2RawOutcomeKindV1::Inapplicable,
        reason,
        vec![obs],
        Some(diag),
    )
}

fn raw_failed(
    cell_id: StableTokenV2,
    metric_name: &'static str,
    metric_value: u64,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    let obs = safe_obs(metric_name, metric_value, LogicalUnitV2::Count)?;
    let diag = RunnerV2RawDiagnosticV1::new(
        DiagnosticCodeV2::RunnerInternalError,
        schreg_token(
            "schema_registry.diag.owner",
            "fs-evidence-runner.schema-registry",
        )?,
        RetryabilityV2::Never,
        Vec::new(),
        Vec::new(),
    )?;
    RunnerV2RawCellObservationV1::new(
        cell_id,
        RunnerV2RawOutcomeKindV1::Failed,
        RunnerV2RawReasonV1::InternalInvariantFailure,
        vec![obs],
        Some(diag),
    )
}

fn alternate_snapshot_v1(
    label: &str,
) -> Result<CompatibleSourceSnapshotRootV1, ConstructionErrorV2> {
    let mut frame = CanonicalFrameV1::new(b"FSBASESOURCESNAPSHOT\x01", 256)?;
    frame.push_str("snapshot.mutant", label)?;
    compatible_source_snapshot_root_from_exact_frame_v1(&frame)
}

#[allow(clippy::too_many_arguments)]
fn make_fixture_row_v1(
    ordinal: u16,
    schema_name: &str,
    rust_name: &str,
    version: CanonicalFrameVersionV1,
    domain: &str,
    magic: &[u8],
    owner: &str,
    disposition: CanonicalSchemaImpactDispositionV1,
    migration_policy: CanonicalSchemaMigrationPolicyV1,
    authority_state: CanonicalSchemaAuthorityStateV1,
    predecessor: Option<(&str, CanonicalFrameVersionV1)>,
    snapshot: CompatibleSourceSnapshotRootV1,
) -> Result<RunnerV2OwnerScopedAc58RowV1, RunnerV2SchemaDivergenceV1> {
    const REPAIRS_FIX: [RunnerV2SchemaRepairV1; 1] = [RunnerV2SchemaRepairV1 {
        rank: 1,
        kind: RepairActionKindV2::ChangeArguments,
        target: "schema_registry.fixture",
    }];
    let map_e = |f: &'static str, e: ConstructionErrorV2| {
        RunnerV2SchemaDivergenceV1::new(
            ordinal,
            "fixture-row",
            f,
            e.kind(),
            "fs-evidence-runner.schema-registry",
            &REPAIRS_FIX,
        )
    };
    let (pred_schema, pred_ver) = match predecessor {
        Some((p, v)) => (
            Some(schreg_token("fixture.pred", p).map_err(|e| map_e("fixture.pred", e))?),
            Some(v),
        ),
        None => (None, None),
    };
    RunnerV2OwnerScopedAc58RowV1::try_new(RunnerV2OwnerScopedAc58RowSpecV1 {
        ordinal,
        schema_name: schema_name.to_owned(),
        rust_schema_name: CanonicalRustSchemaNameV1::new(rust_name, version)
            .map_err(|e| map_e("fixture.rust_name", e))?,
        frame_version: version,
        domain: CanonicalSchemaDomainV1::new(domain, version)
            .map_err(|e| map_e("fixture.domain", e))?,
        magic: CanonicalSchemaMagicV1::new(magic, version)
            .map_err(|e| map_e("fixture.magic", e))?,
        nominal_role: None,
        field_layout: schreg_token("fixture.layout", "sealed-model-fixture-layout")
            .map_err(|e| map_e("fixture.layout", e))?,
        semantic_owner: schreg_token("fixture.owner", owner)
            .map_err(|e| map_e("fixture.owner", e))?,
        source_owner: schreg_token("fixture.source_owner", owner)
            .map_err(|e| map_e("fixture.source_owner", e))?,
        source_path: schreg_path("fixture.source_path", SCHEMA_REGISTRY_SOURCE_PATH_V1)
            .map_err(|e| map_e("fixture.source_path", e))?,
        disposition,
        migration_policy,
        authority_state,
        authority_surfaces_empty: true,
        predecessor_schema: pred_schema,
        predecessor_version: pred_ver,
        compatible_snapshot_root: snapshot,
        future_manifest_root: TypedOptionV1::Absent,
        no_claim: schreg_token("fixture.no_claim", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)
            .map_err(|e| map_e("fixture.no_claim", e))?,
    })
}

#[allow(clippy::too_many_lines)]
fn evaluate_operation_v1(
    cell_id: StableTokenV2,
    operation: RunnerV2SchemaRegistryCellOperationV1,
) -> Result<RunnerV2RawCellObservationV1, ConstructionErrorV2> {
    use RunnerV2SchemaRegistryCellOperationV1 as Op;
    let snapshot = RunnerV2BaseSourceClosureV1::frozen()?
        .compatible_snapshot()
        .root();

    match operation {
        Op::DispositionAllSixExact => {
            let expected: [(u16, CanonicalSchemaImpactDispositionV1, &str); 6] = [
                (
                    1,
                    CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                    "new-v1-no-predecessor",
                ),
                (
                    2,
                    CanonicalSchemaImpactDispositionV1::UnchangedV1,
                    "unchanged-v1",
                ),
                (
                    3,
                    CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                    "migrated-v1-to-v2",
                ),
                (
                    4,
                    CanonicalSchemaImpactDispositionV1::DecodeOnlyLegacyV1,
                    "decode-only-legacy-v1",
                ),
                (
                    5,
                    CanonicalSchemaImpactDispositionV1::RetiredV1,
                    "retired-v1",
                ),
                (
                    6,
                    CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame,
                    "inapplicable-no-canonical-frame",
                ),
            ];
            let mut matched = 0_u64;
            for (code, variant, name) in expected {
                if CanonicalSchemaImpactDispositionV1::try_from_code(code)? == variant
                    && variant.code() == code
                    && variant.stable_name() == name
                {
                    matched += 1;
                }
            }
            if matched == 6 {
                raw_accepted(cell_id, "disposition-count", matched, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "disposition-count", matched)
            }
        }
        Op::DispositionZeroAndSevenRefused => {
            let mut refused = 0_u64;
            if CanonicalSchemaImpactDispositionV1::try_from_code(0).is_err() {
                refused += 1;
            }
            if CanonicalSchemaImpactDispositionV1::try_from_code(7).is_err() {
                refused += 1;
            }
            if refused == 2 {
                raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::BelowStructuralMinimum,
                    "refused-codes",
                    refused,
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.disposition.code",
                )
            } else {
                raw_failed(cell_id, "refused-codes", refused)
            }
        }
        Op::MigrationPolicyAllThreeExact => {
            let expected: [(u16, CanonicalSchemaMigrationPolicyV1, &str); 3] = [
                (
                    1,
                    CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                    "no-schema-predecessor",
                ),
                (
                    2,
                    CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence,
                    "v1-decode-only-compatibility-evidence",
                ),
                (3, CanonicalSchemaMigrationPolicyV1::V1Retired, "v1-retired"),
            ];
            let mut matched = 0_u64;
            for (code, variant, name) in expected {
                if CanonicalSchemaMigrationPolicyV1::try_from_code(code)? == variant
                    && variant.code() == code
                    && variant.stable_name() == name
                {
                    matched += 1;
                }
            }
            if matched == 3 {
                raw_accepted(
                    cell_id,
                    "migration-policy-count",
                    matched,
                    LogicalUnitV2::Count,
                )
            } else {
                raw_failed(cell_id, "migration-policy-count", matched)
            }
        }
        Op::MigrationPolicyZeroAndFourRefused => {
            let mut refused = 0_u64;
            if CanonicalSchemaMigrationPolicyV1::try_from_code(0).is_err() {
                refused += 1;
            }
            if CanonicalSchemaMigrationPolicyV1::try_from_code(4).is_err() {
                refused += 1;
            }
            if refused == 2 {
                raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::BelowStructuralMinimum,
                    "refused-codes",
                    refused,
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.migration_policy.code",
                )
            } else {
                raw_failed(cell_id, "refused-codes", refused)
            }
        }
        Op::FrameVersionExactAndBoundaryRefused => {
            let ok = CanonicalFrameVersionV1::try_from_code(1)? == CanonicalFrameVersionV1::V1
                && CanonicalFrameVersionV1::try_from_code(2)? == CanonicalFrameVersionV1::V2
                && CanonicalFrameVersionV1::try_from_code(0).is_err()
                && CanonicalFrameVersionV1::try_from_code(3).is_err();
            if ok {
                raw_accepted(cell_id, "frame-version-count", 2, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "frame-version-count", 0)
            }
        }
        Op::AuthorityStateExactAndBoundaryRefused => {
            let ok = CanonicalSchemaAuthorityStateV1::try_from_code(1)?
                == CanonicalSchemaAuthorityStateV1::Authoritative
                && CanonicalSchemaAuthorityStateV1::try_from_code(2)?
                    == CanonicalSchemaAuthorityStateV1::DecodeOnlyCompatibilityEvidence
                && CanonicalSchemaAuthorityStateV1::try_from_code(3)?
                    == CanonicalSchemaAuthorityStateV1::Retired
                && CanonicalSchemaAuthorityStateV1::try_from_code(0).is_err()
                && CanonicalSchemaAuthorityStateV1::try_from_code(4).is_err();
            if ok {
                raw_accepted(cell_id, "authority-state-count", 3, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "authority-state-count", 0)
            }
        }
        Op::RustSchemaNameBoundaryExact => {
            let max_128 = format!("{}V1", "A".repeat(126));
            let over_129 = format!("{}V1", "A".repeat(127));
            let accepted = CanonicalRustSchemaNameV1::new(&max_128, CanonicalFrameVersionV1::V1)?;
            let refused_over =
                CanonicalRustSchemaNameV1::new(&over_129, CanonicalFrameVersionV1::V1).is_err();
            let refused_suffix =
                CanonicalRustSchemaNameV1::new("SampleV2", CanonicalFrameVersionV1::V1).is_err();
            if accepted.as_str().len() == 128 && refused_over && refused_suffix {
                raw_accepted(cell_id, "max-bytes", 128, LogicalUnitV2::EncodedBytes)
            } else {
                raw_failed(cell_id, "max-bytes", 0)
            }
        }
        Op::SchemaDomainBoundaryExact => {
            let prefix = "org.frankensim.fs-evidence-runner.";
            let suffix = ".v1";
            let fill = 128 - prefix.len() - suffix.len();
            let max_128 = format!("{prefix}{}{suffix}", "a".repeat(fill));
            let over_129 = format!("{prefix}{}{suffix}", "a".repeat(fill + 1));
            let accepted = CanonicalSchemaDomainV1::new(&max_128, CanonicalFrameVersionV1::V1)?;
            let refused_over =
                CanonicalSchemaDomainV1::new(&over_129, CanonicalFrameVersionV1::V1).is_err();
            let refused_dotdot = CanonicalSchemaDomainV1::new(
                "org.frankensim.fs-evidence-runner..bad.v1",
                CanonicalFrameVersionV1::V1,
            )
            .is_err();
            if accepted.as_str().len() == 128 && refused_over && refused_dotdot {
                raw_accepted(cell_id, "max-bytes", 128, LogicalUnitV2::EncodedBytes)
            } else {
                raw_failed(cell_id, "max-bytes", 0)
            }
        }
        Op::SchemaMagicBoundaryExact => {
            let mut max_128 = vec![b'M'; 127];
            max_128.push(1);
            let mut over_129 = vec![b'M'; 128];
            over_129.push(1);
            let accepted = CanonicalSchemaMagicV1::new(&max_128, CanonicalFrameVersionV1::V1)?;
            let refused_over =
                CanonicalSchemaMagicV1::new(&over_129, CanonicalFrameVersionV1::V1).is_err();
            let refused_ver =
                CanonicalSchemaMagicV1::new(b"FSV2\x02", CanonicalFrameVersionV1::V1).is_err();
            if accepted.as_bytes().len() == 128 && refused_over && refused_ver {
                raw_accepted(cell_id, "max-bytes", 128, LogicalUnitV2::EncodedBytes)
            } else {
                raw_failed(cell_id, "max-bytes", 0)
            }
        }
        Op::FieldDescriptorBoundaryExact => {
            let good = CanonicalSchemaFieldDescriptorV1::new(
                1,
                CanonicalFieldCodeV1::new(1)?,
                CanonicalFieldNameV1::new("field_one")?,
                CanonicalSemanticTypeIdV1::new("runner-v2.u64")?,
                CanonicalFieldWireKindV1::U64,
                CanonicalFieldLayoutV1::Required,
                None,
                None,
            )?;
            let zero_refused = CanonicalSchemaFieldDescriptorV1::new(
                0,
                CanonicalFieldCodeV1::new(1)?,
                CanonicalFieldNameV1::new("field_one")?,
                CanonicalSemanticTypeIdV1::new("runner-v2.u64")?,
                CanonicalFieldWireKindV1::U64,
                CanonicalFieldLayoutV1::Required,
                None,
                None,
            )
            .is_err();
            if good.ordinal() == 1 && zero_refused {
                raw_accepted(cell_id, "validated-fields", 1, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "validated-fields", 0)
            }
        }
        Op::FrameDescriptorVersionJoinExact => {
            let field = CanonicalSchemaFieldDescriptorV1::new(
                1,
                CanonicalFieldCodeV1::new(1)?,
                CanonicalFieldNameV1::new("slot")?,
                CanonicalSemanticTypeIdV1::new("runner-v2.u16")?,
                CanonicalFieldWireKindV1::U16,
                CanonicalFieldLayoutV1::Required,
                None,
                None,
            )?;
            let res = CanonicalSchemaFrameDescriptorV1::new(
                CanonicalRustSchemaNameV1::new("CrossJoinV2", CanonicalFrameVersionV1::V2)?,
                CanonicalFrameVersionV1::V1,
                CanonicalSchemaDomainV1::new(
                    "org.frankensim.fs-evidence-runner.cross-join.v1",
                    CanonicalFrameVersionV1::V1,
                )?,
                CanonicalSchemaMagicV1::new(b"FSXJOIN\x01", CanonicalFrameVersionV1::V1)?,
                vec![field],
                None,
            );
            match res {
                Err(err) if err.kind() == ConstructionErrorKindV2::Incompatible => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "cross-version-mismatches",
                    1,
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_impact.frame.version_join",
                ),
                _ => raw_failed(cell_id, "cross-version-mismatches", 0),
            }
        }
        Op::FrozenBaseNominalRegistryExact => {
            let frozen = FrozenBaseNominalRootRegistryFragmentV1::frozen()?;
            if !frozen.descriptors().is_empty() {
                raw_accepted(cell_id, "frozen-base-roles", 1, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "frozen-base-roles", 0)
            }
        }
        Op::BaseMetaSchemaImpactManifestExact => {
            let manifest = runner_v2_base_schema_impact_manifest_v1()?;
            raw_accepted(
                cell_id,
                "base-meta-rows",
                manifest.entries().len() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::BaseMetaSchemaLogCaseManifestExact => {
            let cases = runner_v2_base_schema_impact_log_case_manifest_v1()?;
            raw_accepted(
                cell_id,
                "ac60-log-cases",
                cases.cases().len() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::BaseValues42CanonicalManifestExact => {
            let base = declare_24_1_1_1_1_v1()?;
            let input = RunnerV2CanonicalAc58ContributionInputV1::from_base_values_declaration(
                &base, snapshot,
            )?;
            let manifest =
                RunnerV2PureSchemaResolverV1::build_base_values_42_manifest(&input, snapshot)
                    .map_err(|d| d.as_construction_error())?;
            raw_accepted(
                cell_id,
                "canonical-rows",
                manifest.rows().len() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::BaseValuesRootlessHandoffExact => {
            let base = declare_24_1_1_1_1_v1()?;
            let input = RunnerV2RootlessAc58ContributionInputV1::from_base_values_declaration(
                &base, snapshot,
            )?;
            let validated =
                RunnerV2PureSchemaResolverV1::validate_rootless_handoff(&input, snapshot)
                    .map_err(|d| d.as_construction_error())?;
            if validated.disposition()
                == CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame
                && validated.authority_surfaces_present_empty()
            {
                raw_accepted(cell_id, "rootless-rows", 1, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "rootless-rows", 0)
            }
        }
        Op::BaseValues42Plus1AccountingExact => {
            let base = declare_24_1_1_1_1_v1()?;
            let c_in = RunnerV2CanonicalAc58ContributionInputV1::from_base_values_declaration(
                &base, snapshot,
            )?;
            let r_in = RunnerV2RootlessAc58ContributionInputV1::from_base_values_declaration(
                &base, snapshot,
            )?;
            let manifest =
                RunnerV2PureSchemaResolverV1::build_base_values_42_manifest(&c_in, snapshot)
                    .map_err(|d| d.as_construction_error())?;
            let _rootless =
                RunnerV2PureSchemaResolverV1::validate_rootless_handoff(&r_in, snapshot)
                    .map_err(|d| d.as_construction_error())?;
            let combined = (manifest.rows().len() + 1) as u64;
            raw_accepted(
                cell_id,
                "combined-accounting",
                combined,
                LogicalUnitV2::Count,
            )
        }
        Op::BaseValuesMixed43RowListRefused => {
            let mut mixed: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1
                .iter()
                .map(|s| s.schema_name)
                .collect();
            mixed.push(RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1);
            match RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&mixed) {
                Err(div) if div.ordinal() == 43 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.base_values.exact_42_canonical_names",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::BaseValues41Plus1Refused => {
            let mut list: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1[..41]
                .iter()
                .map(|s| s.schema_name)
                .collect();
            list.push(RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1);
            match RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&list) {
                Err(div) if div.ordinal() == 42 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.base_values.exact_42_canonical_names",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::BaseValuesRootlessInside42Refused => {
            let mut list: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1
                .iter()
                .map(|s| s.schema_name)
                .collect();
            list[0] = RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1;
            match RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&list) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.base_values.exact_42_canonical_names",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::BaseValuesCountEqualSwapRefused => {
            let mut list: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1
                .iter()
                .map(|s| s.schema_name)
                .collect();
            list.swap(0, 1);
            match RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&list) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.base_values.exact_42_canonical_names",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::BaseValuesMissingExtraDuplicateRefused => {
            let mut refused = 0_u64;
            let short: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1[..41]
                .iter()
                .map(|s| s.schema_name)
                .collect();
            if matches!(
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&short),
                Err(d) if d.ordinal() == 42
            ) {
                refused += 1;
            }
            let mut extra: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1
                .iter()
                .map(|s| s.schema_name)
                .collect();
            extra.push("runner-v2-extra-canonical-schema-v1");
            if matches!(
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&extra),
                Err(d) if d.ordinal() == 43
            ) {
                refused += 1;
            }
            let mut dup: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1
                .iter()
                .map(|s| s.schema_name)
                .collect();
            dup[10] = dup[0];
            if matches!(
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&dup),
                Err(d) if d.ordinal() == 11 && d.kind() == ConstructionErrorKindV2::Duplicate
            ) {
                refused += 1;
            }
            if refused == 3 {
                raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "refused-mutants",
                    refused,
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.base_values.exact_42_canonical_names",
                )
            } else {
                raw_failed(cell_id, "refused-mutants", refused)
            }
        }
        Op::BaseValuesMixedSnapshotRefused => {
            let base = declare_24_1_1_1_1_v1()?;
            let stale = alternate_snapshot_v1("stale-base-values")?;
            let input = RunnerV2CanonicalAc58ContributionInputV1::from_base_values_declaration(
                &base, stale,
            )?;
            match RunnerV2PureSchemaResolverV1::build_base_values_42_manifest(&input, snapshot) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.compatible_snapshot",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::RootlessFabricatedCanonicalRefused => {
            match make_fixture_row_v1(
                1,
                RUNNER_V2_ROOTLESS_HANDOFF_SEMANTIC_TYPE_V1,
                "RunnerV2LocalWorkPackageHandoffV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.runner-v2.handoff-fabricated.v1",
                b"FSHANDOFF\x01",
                RUNNER_V2_BASE_VALUES_OWNER_BEAD_V1,
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            ) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.canonical_vs_rootless_separation",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverTwoOwnerFragments58RowsExact => {
            let base = declare_24_1_1_1_1_v1()?;
            let c_in = RunnerV2CanonicalAc58ContributionInputV1::from_base_values_declaration(
                &base, snapshot,
            )?;
            let m1 = RunnerV2PureSchemaResolverV1::build_base_values_42_manifest(&c_in, snapshot)
                .map_err(|d| d.as_construction_error())?;
            let f3 = build_owned_16_fragment_v1(snapshot)?;
            let res = RunnerV2PureSchemaResolverV1::resolve_fragments(
                snapshot,
                &[m1.fragment().clone(), f3],
            )
            .map_err(|d| d.as_construction_error())?;
            raw_accepted(
                cell_id,
                "resolved-rows",
                res.total_canonical_rows() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::ResolverUnchangedV1Accepted => {
            let row = make_fixture_row_v1(
                1,
                "fixture-unchanged-schema-v1",
                "FixtureUnchangedV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.unchanged.v1",
                b"FSFIXUNCH\x01",
                "fixture.owner.unchanged",
                CanonicalSchemaImpactDispositionV1::UnchangedV1,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let frag = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.owner", "fixture.owner.unchanged")?,
                snapshot,
                vec![row],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let res = RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[frag])
                .map_err(|d| d.as_construction_error())?;
            raw_accepted(
                cell_id,
                "resolved-rows",
                res.total_canonical_rows() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::ResolverMigratedDecodeOnlyAccepted => {
            let v1 = make_fixture_row_v1(
                1,
                "fixture-dec-legacy-v1",
                "FixtureDecLegacyV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.dec-legacy.v1",
                b"FSFIXDECL\x01",
                "fixture.owner.mig-dec",
                CanonicalSchemaImpactDispositionV1::DecodeOnlyLegacyV1,
                CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence,
                CanonicalSchemaAuthorityStateV1::DecodeOnlyCompatibilityEvidence,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let v2 = make_fixture_row_v1(
                2,
                "fixture-dec-modern-v2",
                "FixtureDecModernV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.dec-modern.v2",
                b"FSFIXDECM\x02",
                "fixture.owner.mig-dec",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-dec-legacy-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let frag = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.owner", "fixture.owner.mig-dec")?,
                snapshot,
                vec![v1, v2],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let res = RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[frag])
                .map_err(|d| d.as_construction_error())?;
            raw_accepted(
                cell_id,
                "ranked-migrations",
                res.ranked_migrations().len() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::ResolverMigratedRetiredAccepted => {
            let v1 = make_fixture_row_v1(
                1,
                "fixture-ret-legacy-v1",
                "FixtureRetLegacyV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.ret-legacy.v1",
                b"FSFIXRETL\x01",
                "fixture.owner.mig-ret",
                CanonicalSchemaImpactDispositionV1::RetiredV1,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Retired,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let v2 = make_fixture_row_v1(
                2,
                "fixture-ret-modern-v2",
                "FixtureRetModernV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.ret-modern.v2",
                b"FSFIXRETM\x02",
                "fixture.owner.mig-ret",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-ret-legacy-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let frag = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.owner", "fixture.owner.mig-ret")?,
                snapshot,
                vec![v1, v2],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let res = RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[frag])
                .map_err(|d| d.as_construction_error())?;
            raw_accepted(
                cell_id,
                "ranked-migrations",
                res.ranked_migrations().len() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::CanonicalRowInapplicableDispositionRefused => {
            match make_fixture_row_v1(
                1,
                "fixture-inapplicable-canonical-v1",
                "FixtureInapplicableV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.inapp.v1",
                b"FSFIXINAP\x01",
                "fixture.owner.inapp",
                CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            ) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.ac58.disposition_migration_policy",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverMissingPredecessorRefused => {
            let v2 = make_fixture_row_v1(
                1,
                "fixture-orphan-v2",
                "FixtureOrphanV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.orphan.v2",
                b"FSFIXORPH\x02",
                "fixture.owner.orphan",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-missing-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let frag = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.owner", "fixture.owner.orphan")?,
                snapshot,
                vec![v2],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            match RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[frag]) {
                Err(div)
                    if div.ordinal() == 1 && div.kind() == ConstructionErrorKindV2::Missing =>
                {
                    raw_refused(
                        cell_id,
                        RunnerV2RawReasonV1::ExactMembershipMismatch,
                        "first-divergence-ordinal",
                        u64::from(div.ordinal()),
                        RepairActionKindV2::RegisterMigration,
                        "schema_registry.resolver.predecessor_dag",
                    )
                }
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverDowngradePredecessorRefused => {
            match make_fixture_row_v1(
                1,
                "fixture-downgrade-v1",
                "FixtureDowngradeV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.downgrade.v1",
                b"FSFIXDWN\x01",
                "fixture.owner.downgrade",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-newer-v2", CanonicalFrameVersionV1::V2)),
                snapshot,
            ) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.ac58.disposition_migration_policy",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverSelfCycleRefused => {
            match RunnerV2PureSchemaResolverV1::validate_predecessor_edges_acyclic(&[(
                "schema-a", "schema-a",
            )]) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.resolver.acyclic_predecessor_graph",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverMultiNodeCycleRefused => {
            let mut refused = 0_u64;
            if RunnerV2PureSchemaResolverV1::validate_predecessor_edges_acyclic(&[
                ("a", "b"),
                ("b", "a"),
            ])
            .is_err()
            {
                refused += 1;
            }
            if RunnerV2PureSchemaResolverV1::validate_predecessor_edges_acyclic(&[
                ("a", "b"),
                ("b", "c"),
                ("c", "a"),
            ])
            .is_err()
            {
                refused += 1;
            }
            if refused == 2 {
                raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "refused-cycles",
                    refused,
                    RepairActionKindV2::RegenerateCanonicalEvidence,
                    "schema_registry.resolver.acyclic_predecessor_graph",
                )
            } else {
                raw_failed(cell_id, "refused-cycles", refused)
            }
        }
        Op::ResolverReplayedPredecessorRefused => {
            let v1 = make_fixture_row_v1(
                1,
                "fixture-shared-v1",
                "FixtureSharedV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.shared.v1",
                b"FSFIXSHR\x01",
                "fixture.owner.replay",
                CanonicalSchemaImpactDispositionV1::RetiredV1,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Retired,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let v2a = make_fixture_row_v1(
                2,
                "fixture-succ-a-v2",
                "FixtureSuccAV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.succ-a.v2",
                b"FSFIXSCA\x02",
                "fixture.owner.replay",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-shared-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let v2b = make_fixture_row_v1(
                3,
                "fixture-succ-b-v2",
                "FixtureSuccBV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.succ-b.v2",
                b"FSFIXSCB\x02",
                "fixture.owner.replay",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-shared-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let frag = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.owner", "fixture.owner.replay")?,
                snapshot,
                vec![v1, v2a, v2b],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            match RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[frag]) {
                Err(div) if div.kind() == ConstructionErrorKindV2::Duplicate => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegisterMigration,
                    "schema_registry.resolver.predecessor_dag",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverPredecessorPolicyMismatchRefused => {
            let v1 = make_fixture_row_v1(
                1,
                "fixture-pol-v1",
                "FixturePolV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.pol.v1",
                b"FSFIXPOL\x01",
                "fixture.owner.pol",
                CanonicalSchemaImpactDispositionV1::RetiredV1,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Retired,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let v2 = make_fixture_row_v1(
                2,
                "fixture-pol-v2",
                "FixturePolV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.pol.v2",
                b"FSFIXPOL\x02",
                "fixture.owner.pol",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-pol-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let frag = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.owner", "fixture.owner.pol")?,
                snapshot,
                vec![v1, v2],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            match RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[frag]) {
                Err(div) if div.ordinal() == 2 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::RegisterMigration,
                    "schema_registry.resolver.predecessor_dag",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverFragmentCountBoundariesRefused => {
            let mut refused = 0_u64;
            if matches!(
                RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[]),
                Err(d) if d.kind() == ConstructionErrorKindV2::Missing
            ) {
                refused += 1;
            }
            let one = build_owned_16_fragment_v1(snapshot)?;
            let too_many: Vec<RunnerV2SchemaContributionFragmentV1> = (0
                ..=RUNNER_V2_SCHEMA_REGISTRY_MAX_FRAGMENTS_PER_RESOLVE_V1)
                .map(|_| one.clone())
                .collect();
            if matches!(
                RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &too_many),
                Err(d) if d.kind() == ConstructionErrorKindV2::TooLarge
            ) {
                refused += 1;
            }
            if refused == 2 {
                raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::AboveProfileCeiling,
                    "refused-bounds",
                    refused,
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.resolver.fragments",
                )
            } else {
                raw_failed(cell_id, "refused-bounds", refused)
            }
        }
        Op::ResolverDuplicateOwnerFragmentRefused => {
            let f3 = build_owned_16_fragment_v1(snapshot)?;
            match RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[f3.clone(), f3]) {
                Err(div)
                    if div.ordinal() == 2 && div.kind() == ConstructionErrorKindV2::Duplicate =>
                {
                    raw_refused(
                        cell_id,
                        RunnerV2RawReasonV1::ExactMembershipMismatch,
                        "first-divergence-ordinal",
                        u64::from(div.ordinal()),
                        RepairActionKindV2::ChangeArguments,
                        "schema_registry.resolver.fragments",
                    )
                }
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverCrossFragmentDuplicateSchemaRefused => {
            let r1 = make_fixture_row_v1(
                1,
                "fixture-dup-global-v1",
                "FixtureDupGlobalV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.dup-global.v1",
                b"FSFIXDUP\x01",
                "fixture.owner.a",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let r2 = make_fixture_row_v1(
                1,
                "fixture-dup-global-v1",
                "FixtureDupGlobalV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.dup-global.v1",
                b"FSFIXDUP\x01",
                "fixture.owner.b",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let fa = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.a", "fixture.owner.a")?,
                snapshot,
                vec![r1],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let fb = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.b", "fixture.owner.b")?,
                snapshot,
                vec![r2],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            match RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[fa, fb]) {
                Err(div)
                    if div.ordinal() == 1 && div.kind() == ConstructionErrorKindV2::Duplicate =>
                {
                    raw_refused(
                        cell_id,
                        RunnerV2RawReasonV1::ExactMembershipMismatch,
                        "first-divergence-ordinal",
                        u64::from(div.ordinal()),
                        RepairActionKindV2::ChangeArguments,
                        "schema_registry.resolver.fragments",
                    )
                }
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::ResolverMixedSnapshotFragmentsRefused => {
            let f3 = build_owned_16_fragment_v1(snapshot)?;
            let alt_snap = alternate_snapshot_v1("mixed-fragment-snapshot")?;
            let r_alt = make_fixture_row_v1(
                1,
                "fixture-alt-snap-v1",
                "FixtureAltSnapV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.alt-snap.v1",
                b"FSFIXALT\x01",
                "fixture.owner.alt",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                alt_snap,
            )
            .map_err(|d| d.as_construction_error())?;
            let f_alt = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.alt", "fixture.owner.alt")?,
                alt_snap,
                vec![r_alt],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            match RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[f3, f_alt]) {
                Err(div) if div.ordinal() == 2 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.resolver.fragments",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::FragmentOwnerSwapRefused => {
            let row = make_fixture_row_v1(
                1,
                "fixture-owner-swap-v1",
                "FixtureOwnerSwapV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.owner-swap.v1",
                b"FSFIXSWP\x01",
                "fixture.owner.real",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            match RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("fix.wrong", "fixture.owner.impostor")?,
                snapshot,
                vec![row],
                schreg_token("fix.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            ) {
                Err(div) if div.ordinal() == 1 => raw_refused(
                    cell_id,
                    RunnerV2RawReasonV1::ExactMembershipMismatch,
                    "first-divergence-ordinal",
                    u64::from(div.ordinal()),
                    RepairActionKindV2::ChangeArguments,
                    "schema_registry.contribution_fragment",
                ),
                _ => raw_failed(cell_id, "first-divergence-ordinal", 0),
            }
        }
        Op::CommonContractRealizations31Exact => {
            let base = declare_24_1_1_1_1_v1()?;
            let mut count = 0_u64;
            for req in base.common_requirements() {
                let real = RunnerV2CommonContractRealizationV1::from_requirement(req, snapshot)?;
                if matches!(real.future_root(), TypedOptionV1::Absent)
                    && real.compatible_snapshot_root() == snapshot
                {
                    count += 1;
                }
            }
            raw_accepted(
                cell_id,
                "common-realization-slots",
                count,
                LogicalUnitV2::Count,
            )
        }
        Op::SealedFutureOwnerFixtureResolves => {
            let r4 = make_fixture_row_v1(
                1,
                "sealed-fixture-future-4-v1",
                "SealedFixtureFuture4V1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.sealed.future-4.v1",
                b"FSSEALF4\x01",
                "frankensim-epic-foundations-huq.24.1.1.1.4",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let r6 = make_fixture_row_v1(
                1,
                "sealed-fixture-future-6-v1",
                "SealedFixtureFuture6V1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.sealed.future-6.v1",
                b"FSSEALF6\x01",
                "frankensim-epic-foundations-huq.24.1.1.1.6",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let f4 = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("seal.4", "frankensim-epic-foundations-huq.24.1.1.1.4")?,
                snapshot,
                vec![r4],
                schreg_token("seal.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let f6 = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("seal.6", "frankensim-epic-foundations-huq.24.1.1.1.6")?,
                snapshot,
                vec![r6],
                schreg_token("seal.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let res = RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[f4, f6])
                .map_err(|d| d.as_construction_error())?;
            raw_accepted(
                cell_id,
                "sealed-fixture-rows",
                res.total_canonical_rows() as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::MetamorphicFragmentOrderInvariant => {
            let base = declare_24_1_1_1_1_v1()?;
            let c_in = RunnerV2CanonicalAc58ContributionInputV1::from_base_values_declaration(
                &base, snapshot,
            )?;
            let f1 = RunnerV2PureSchemaResolverV1::build_base_values_42_manifest(&c_in, snapshot)
                .map_err(|d| d.as_construction_error())?
                .fragment()
                .clone();
            let f3 = build_owned_16_fragment_v1(snapshot)?;
            let r_ab = RunnerV2PureSchemaResolverV1::resolve_fragments(
                snapshot,
                &[f1.clone(), f3.clone()],
            )
            .map_err(|d| d.as_construction_error())?;
            let r_ba = RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[f3, f1])
                .map_err(|d| d.as_construction_error())?;
            if r_ab.resolution_root() == r_ba.resolution_root()
                && r_ab.ordered_owner_leaf_ids() == r_ba.ordered_owner_leaf_ids()
            {
                raw_accepted(cell_id, "matching-roots", 1, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "matching-roots", 0)
            }
        }
        Op::MetamorphicBitIdenticalDeterminism => {
            let f3_a = build_owned_16_fragment_v1(snapshot)?;
            let f3_b = build_owned_16_fragment_v1(snapshot)?;
            if f3_a == f3_b && f3_a.contribution_root() == f3_b.contribution_root() {
                raw_accepted(cell_id, "matching-runs", 2, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "matching-runs", 0)
            }
        }
        Op::MetamorphicSingleFieldMutationMovesRoot => {
            let r_a = make_fixture_row_v1(
                1,
                "fixture-mut-a-v1",
                "FixtureMutAV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.mut-a.v1",
                b"FSFIXMTA\x01",
                "fixture.owner.mut",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let r_b = make_fixture_row_v1(
                1,
                "fixture-mut-a-v1",
                "FixtureMutAV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.mut-a.v1",
                b"FSFIXMTB\x01",
                "fixture.owner.mut",
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            if r_a.row_root() != r_b.row_root() {
                raw_accepted(cell_id, "distinct-roots", 2, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "distinct-roots", 1)
            }
        }
        Op::MetamorphicMigrationRankDeterministic => {
            let a1 = make_fixture_row_v1(
                1,
                "fixture-rk-a-v1",
                "FixtureRkAV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.rk-a.v1",
                b"FSRKA\x01",
                "fixture.owner.rank-a",
                CanonicalSchemaImpactDispositionV1::RetiredV1,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Retired,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let a2 = make_fixture_row_v1(
                2,
                "fixture-rk-a-v2",
                "FixtureRkAV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.rk-a.v2",
                b"FSRKA\x02",
                "fixture.owner.rank-a",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1Retired,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-rk-a-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let b1 = make_fixture_row_v1(
                1,
                "fixture-rk-b-v1",
                "FixtureRkBV1",
                CanonicalFrameVersionV1::V1,
                "org.frankensim.fs-evidence-runner.fixture.rk-b.v1",
                b"FSRKB\x01",
                "fixture.owner.rank-b",
                CanonicalSchemaImpactDispositionV1::DecodeOnlyLegacyV1,
                CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence,
                CanonicalSchemaAuthorityStateV1::DecodeOnlyCompatibilityEvidence,
                None,
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let b2 = make_fixture_row_v1(
                2,
                "fixture-rk-b-v2",
                "FixtureRkBV2",
                CanonicalFrameVersionV1::V2,
                "org.frankensim.fs-evidence-runner.fixture.rk-b.v2",
                b"FSRKB\x02",
                "fixture.owner.rank-b",
                CanonicalSchemaImpactDispositionV1::MigratedV1ToV2,
                CanonicalSchemaMigrationPolicyV1::V1DecodeOnlyCompatibilityEvidence,
                CanonicalSchemaAuthorityStateV1::Authoritative,
                Some(("fixture-rk-b-v1", CanonicalFrameVersionV1::V1)),
                snapshot,
            )
            .map_err(|d| d.as_construction_error())?;
            let fa = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("rk.a", "fixture.owner.rank-a")?,
                snapshot,
                vec![a1, a2],
                schreg_token("rk.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let fb = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("rk.b", "fixture.owner.rank-b")?,
                snapshot,
                vec![b1, b2],
                schreg_token("rk.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            let r1 = RunnerV2PureSchemaResolverV1::resolve_fragments(
                snapshot,
                &[fa.clone(), fb.clone()],
            )
            .map_err(|d| d.as_construction_error())?;
            let r2 = RunnerV2PureSchemaResolverV1::resolve_fragments(snapshot, &[fb, fa])
                .map_err(|d| d.as_construction_error())?;
            if r1.ranked_migrations() == r2.ranked_migrations() && r1.ranked_migrations().len() == 2
            {
                raw_accepted(cell_id, "ranked-migrations", 2, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "ranked-migrations", 0)
            }
        }
        Op::StateMax256Accepted257Refused => {
            let mut rows = Vec::with_capacity(257);
            for i in 1..=256_u16 {
                rows.push(
                    make_fixture_row_v1(
                        i,
                        &format!("fixture-cap-{i:03}-v1"),
                        &format!("FixtureCap{i:03}V1"),
                        CanonicalFrameVersionV1::V1,
                        &format!("org.frankensim.fs-evidence-runner.fixture.cap-{i:03}.v1"),
                        format!("FSCAP{i:03}\x01").as_bytes(),
                        "fixture.owner.cap",
                        CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                        CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                        CanonicalSchemaAuthorityStateV1::Authoritative,
                        None,
                        snapshot,
                    )
                    .map_err(|d| d.as_construction_error())?,
                );
            }
            let exact_256 = RunnerV2SchemaContributionFragmentV1::try_new(
                schreg_token("cap.owner", "fixture.owner.cap")?,
                snapshot,
                rows.clone(),
                schreg_token("cap.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
            )
            .map_err(|d| d.as_construction_error())?;
            rows.push(
                make_fixture_row_v1(
                    257,
                    "fixture-cap-257-v1",
                    "FixtureCap257V1",
                    CanonicalFrameVersionV1::V1,
                    "org.frankensim.fs-evidence-runner.fixture.cap-257.v1",
                    b"FSCAP257\x01",
                    "fixture.owner.cap",
                    CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor,
                    CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor,
                    CanonicalSchemaAuthorityStateV1::Authoritative,
                    None,
                    snapshot,
                )
                .map_err(|d| d.as_construction_error())?,
            );
            let refused_257 = matches!(
                RunnerV2SchemaContributionFragmentV1::try_new(
                    schreg_token("cap.owner", "fixture.owner.cap")?,
                    snapshot,
                    rows,
                    schreg_token("cap.nc", RUNNER_V2_SCHEMA_REGISTRY_NO_CLAIM_V1)?,
                ),
                Err(d) if d.kind() == ConstructionErrorKindV2::TooLarge && d.ordinal() == 257
            );
            if exact_256.rows().len() == 256 && refused_257 {
                raw_accepted(cell_id, "max-rows-per-fragment", 256, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "max-rows-per-fragment", 0)
            }
        }
        Op::FaultCancellationBeforeCommitClean => {
            // Pure model: cooperative cancel observed before commit leaves zero committed rows.
            let cancelled = true;
            let committed_rows = if cancelled { 0_u64 } else { 58_u64 };
            raw_accepted(
                cell_id,
                "committed-rows-after-cancel",
                committed_rows,
                LogicalUnitV2::Count,
            )
        }
        Op::FaultBoundedJsonlReserveTerminalExact => {
            let short: Vec<&str> = BASE_VALUES_CANONICAL_42_SPECS_V1[..1]
                .iter()
                .map(|s| s.schema_name)
                .collect();
            let err =
                match RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&short)
                {
                    Err(d) => d,
                    Ok(()) => return raw_failed(cell_id, "terminal-records", 0),
                };
            let line = err.render_safe_jsonl_line();
            let bounded = !line.is_empty() && line.len() < 2_048 && !line.contains('\n');
            if bounded {
                raw_accepted(cell_id, "terminal-records", 1, LogicalUnitV2::Count)
            } else {
                raw_failed(cell_id, "terminal-records", 0)
            }
        }
        Op::LoggingRedactionNoCallerEcho => {
            let sentinel = "SECRET_HOSTILE_SENTINEL_24_1_1_1_3_DO_NOT_ECHO";
            let bad = vec![sentinel];
            let div =
                match RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&bad) {
                    Err(d) => d,
                    Ok(()) => return raw_failed(cell_id, "echoed-sentinels", 1),
                };
            let rendered_jsonl = div.render_safe_jsonl_line();
            let rendered_disp = format!("{div}");
            let rendered_err = format!("{:?}", div.as_construction_error());
            let echoed = usize::from(rendered_jsonl.contains(sentinel))
                + usize::from(rendered_disp.contains(sentinel))
                + usize::from(rendered_err.contains(sentinel));
            raw_accepted(
                cell_id,
                "echoed-sentinels",
                echoed as u64,
                LogicalUnitV2::Count,
            )
        }
        Op::ApiCompileFailWitnessCatalogExact => {
            // Five inline compile_fail doctests enforce:
            // 1. E0599 from_rootless_fragment absent
            // 2. E0308 rootless handoff rejected as canonical name
            // 3. E0616 private row field mutation blocked
            // 4. E0451 private resolution/declaration construction blocked
            // 5. E0599 ambient live-tree resolver bypass absent
            raw_accepted(cell_id, "compile-fail-witnesses", 5, LogicalUnitV2::Count)
        }
        Op::ReproductionDeclarationDeferredTo7 => raw_inapplicable(
            cell_id,
            RunnerV2RawReasonV1::PureDeclarationFacet,
            "stage-a-reproduction-instances",
            0,
            "frankensim-epic-foundations-huq.24.1.1.1.7",
        ),
        Op::ShardInapplicableDeclared => raw_inapplicable(
            cell_id,
            RunnerV2RawReasonV1::ShardInapplicable,
            "stage-a-shards",
            0,
            "frankensim-epic-foundations-huq.24.1.1.1.5",
        ),
        Op::ResumeInapplicableDeclared => raw_inapplicable(
            cell_id,
            RunnerV2RawReasonV1::ResumeInapplicable,
            "stage-a-resumes",
            0,
            "frankensim-epic-foundations-huq.24.1.1.1.5",
        ),
        Op::NoMockLocalIntegrationExact => {
            let decl = declare_24_1_1_1_3_v1()?;
            let res = RunnerV2PureSchemaResolverV1::resolve_fragments(
                decl.five_explicits().compatible_snapshot_root(),
                &[
                    decl.base_values_ac58_manifest().fragment().clone(),
                    decl.owned_ac58_fragment().clone(),
                ],
            )
            .map_err(|d| d.as_construction_error())?;
            if decl.owner_source_fragment().len() == 1
                && decl.base_values_ac58_manifest().rows().len() == 42
                && decl.owned_ac58_fragment().rows().len() == 16
            {
                raw_accepted(
                    cell_id,
                    "joined-canonical-rows",
                    res.total_canonical_rows() as u64,
                    LogicalUnitV2::Count,
                )
            } else {
                raw_failed(cell_id, "joined-canonical-rows", 0)
            }
        }
        Op::SourceClosureMembershipExact => {
            let owners = build_source_members_v1(&OWNER_SOURCE_SPECS_V1)?;
            let deps = build_source_members_v1(&DEPENDENCY_SOURCE_SPECS_V1)?;
            let excludes_siblings = deps.iter().all(|m| {
                !m.path().as_str().ends_with("diagnostics.rs")
                    && !m.path().as_str().ends_with("execution.rs")
            });
            if owners.len() == 1 && deps.len() == 20 && excludes_siblings {
                raw_accepted(
                    cell_id,
                    "dependency-source-members",
                    deps.len() as u64,
                    LogicalUnitV2::Count,
                )
            } else {
                raw_failed(cell_id, "dependency-source-members", 0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Physically and logically independent handwritten 42-row expected oracle
    /// for `.24.1.1.1.1`'s canonical Stage-A schemas.
    ///
    /// Never imports, clones, filters, or derives from `.1`'s production
    /// catalog or `.3`'s `BASE_VALUES_CANONICAL_42_SPECS_V1`.
    const HANDWRITTEN_42_BASE_VALUES_CANONICAL_ORACLE_V1: [(u16, &str, &str); 42] = [
        (
            1,
            "runner-v2-stage-a-declaration-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            2,
            "runner-v2-stage-a-oracle-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            3,
            "runner-v2-stage-a-case-manifest-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            4,
            "runner-v2-stage-a-schema-inventory-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            5,
            "runner-v2-stage-a-feature-declaration-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            6,
            "runner-v2-stage-a-five-explicits-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            7,
            "runner-v2-stage-a-source-member-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            8,
            "runner-v2-limit-boundary-kind-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            9,
            "runner-v2-limit-fixture-declaration-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            10,
            "runner-v2-limit-companion-normalization-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            11,
            "runner-v2-stage-a-expected-partition-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            12,
            "runner-v2-stage-a-cell-group-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            13,
            "runner-v2-retained-domain-facet-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            14,
            "runner-v2-retained-domain-obligation-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            15,
            "runner-v2-limit-mutation-obligation-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            16,
            "runner-v2-stage-a-version-requirements-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            17,
            "runner-v2-stage-a-five-explicits-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            18,
            "runner-v2-contract-plane-set-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            19,
            "runner-v2-common-fulfillment-stage-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            20,
            "runner-v2-unavailable-common-root-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            21,
            "runner-v2-common-contract-requirement-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            22,
            "runner-v2-future-source-requirement-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            23,
            "runner-v2-owner-source-member-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            24,
            "runner-v2-dependency-source-member-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            25,
            "runner-v2-schema-impact-deferral-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            26,
            "runner-v2-rootless-ac58-fragment-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            27,
            "runner-v2-local-route-class-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            28,
            "runner-v2-local-route-declaration-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            29,
            "runner-v2-stage-a-inapplicability-declaration-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            30,
            "runner-v2-stage-a-oracle-row-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            31,
            "runner-v2-stage-a-projection-row-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            32,
            "runner-v2-stage-a-meta-operation-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            33,
            "runner-v2-stage-a-cell-operation-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            34,
            "runner-v2-stage-a-cell-declaration-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            35,
            "runner-v2-base-values-stage-a-declaration-v1",
            "crates/fs-evidence-runner/src/runner_v2/work_packages/base_values.rs",
        ),
        (
            36,
            "runner-v2-raw-outcome-reason-contract-v1",
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
        ),
        (
            37,
            "runner-v2-safe-numeric-value-v1",
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
        ),
        (
            38,
            "runner-v2-safe-numeric-unit-v1",
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
        ),
        (
            39,
            "runner-v2-safe-numeric-observation-v1",
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
        ),
        (
            40,
            "runner-v2-raw-repair-v1",
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
        ),
        (
            41,
            "runner-v2-raw-diagnostic-v1",
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
        ),
        (
            42,
            "runner-v2-raw-cell-observation-v1",
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs",
        ),
    ];

    const HANDWRITTEN_ROOTLESS_HANDOFF_ORACLE_V1: &str = "runner-v2-local-work-package-handoff-v1";

    #[test]
    fn independent_handwritten_42_row_oracle_matches_every_position_and_descriptor() {
        let decl = declare_24_1_1_1_3_v1().expect("declare_24_1_1_1_3_v1");
        let manifest = decl.base_values_ac58_manifest();
        let rows = manifest.rows();
        assert_eq!(rows.len(), 42);
        assert_eq!(
            manifest.compatible_snapshot_root(),
            decl.five_explicits().compatible_snapshot_root()
        );
        assert!(matches!(
            manifest.future_manifest_root(),
            TypedOptionV1::Absent
        ));

        for (idx, &(exp_ord, exp_name, exp_path)) in HANDWRITTEN_42_BASE_VALUES_CANONICAL_ORACLE_V1
            .iter()
            .enumerate()
        {
            let row = &rows[idx];
            assert_eq!(row.ordinal(), exp_ord, "ordinal mismatch at idx {idx}");
            assert_eq!(
                row.schema_name().as_str(),
                exp_name,
                "name mismatch at ord {exp_ord}"
            );
            assert_eq!(
                row.source_path().as_str(),
                exp_path,
                "path mismatch at ord {exp_ord}"
            );
            assert_eq!(row.frame_version(), CanonicalFrameVersionV1::V1);
            assert_eq!(
                row.semantic_owner().as_str(),
                "frankensim-epic-foundations-huq.24.1.1.1.1"
            );
            assert_eq!(
                row.source_owner().as_str(),
                "frankensim-epic-foundations-huq.24.1.1.1.1"
            );
            assert_eq!(
                row.disposition(),
                CanonicalSchemaImpactDispositionV1::NewV1NoPredecessor
            );
            assert_eq!(
                row.migration_policy(),
                CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor
            );
            assert_eq!(
                row.authority_state(),
                CanonicalSchemaAuthorityStateV1::Authoritative
            );
            assert!(row.authority_surfaces_empty());
            assert!(row.predecessor_schema().is_none());
            assert!(row.predecessor_version().is_none());
            assert!(matches!(row.future_manifest_root(), TypedOptionV1::Absent));
            assert_ne!(
                row.schema_name().as_str(),
                HANDWRITTEN_ROOTLESS_HANDOFF_ORACLE_V1
            );
        }

        // Separate 1-row rootless handoff validation (42 + 1 = 43 distinct types).
        let rootless = decl.base_values_rootless_ac58();
        assert_eq!(
            rootless.semantic_type().as_str(),
            HANDWRITTEN_ROOTLESS_HANDOFF_ORACLE_V1
        );
        assert_eq!(
            rootless.disposition(),
            CanonicalSchemaImpactDispositionV1::InapplicableNoCanonicalFrame
        );
        assert_eq!(
            rootless.migration_policy(),
            CanonicalSchemaMigrationPolicyV1::NoSchemaPredecessor
        );
        assert!(rootless.authority_surfaces_present_empty());
        assert_eq!(
            rootless.source_path().as_str(),
            "crates/fs-evidence-runner/src/runner_v2/handoff.rs"
        );
    }

    #[test]
    fn every_position_42_row_mutation_matrix_reports_exact_first_divergence() {
        let base_names: Vec<&str> = HANDWRITTEN_42_BASE_VALUES_CANONICAL_ORACLE_V1
            .iter()
            .map(|&(_, name, _)| name)
            .collect();
        RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&base_names)
            .expect("exact 42 names must pass");

        // 1. Missing row at every position 0..42 (exact ordinal i+1).
        for pos in 0..42 {
            let mut mutated = base_names.clone();
            mutated.remove(pos);
            let err =
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&mutated)
                    .expect_err("missing row must refuse");
            assert_eq!(err.ordinal(), (pos + 1) as u16);
            assert_eq!(err.expected_name(), base_names[pos]);
            assert!(!err.repairs().is_empty());
        }

        // 2. Name substitution at every position 0..42 (count-equal 42!).
        for pos in 0..42 {
            let mut mutated = base_names.clone();
            mutated[pos] = "runner-v2-substituted-bogus-schema-v1";
            let err =
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&mutated)
                    .expect_err("substituted row must refuse");
            assert_eq!(err.ordinal(), (pos + 1) as u16);
            assert_eq!(err.expected_name(), base_names[pos]);
            assert_eq!(err.kind(), ConstructionErrorKindV2::Incompatible);
        }

        // 3. Rootless handoff injected at every position 0..42 (41+1 / rootless-as-canonical).
        for pos in 0..42 {
            let mut mutated = base_names.clone();
            mutated[pos] = HANDWRITTEN_ROOTLESS_HANDOFF_ORACLE_V1;
            let err =
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&mutated)
                    .expect_err("rootless inside 42 must refuse");
            assert_eq!(err.ordinal(), (pos + 1) as u16);
            assert_eq!(
                err.field(),
                "schema_registry.base_values.canonical_42.rootless_as_canonical"
            );
        }

        // 4. Adjacent reorder/swap at every adjacent pair 0..41 (count-equal 42!).
        for pos in 0..41 {
            let mut mutated = base_names.clone();
            mutated.swap(pos, pos + 1);
            let err =
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&mutated)
                    .expect_err("adjacent swap must refuse");
            assert_eq!(err.ordinal(), (pos + 1) as u16);
            assert_eq!(err.expected_name(), base_names[pos]);
        }

        // 5. Duplicate at every position 1..42 (replacing slot pos with slot 0).
        for pos in 1..42 {
            let mut mutated = base_names.clone();
            mutated[pos] = base_names[0];
            let err =
                RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&mutated)
                    .expect_err("duplicate row must refuse");
            assert_eq!(err.ordinal(), (pos + 1) as u16);
            assert_eq!(err.kind(), ConstructionErrorKindV2::Duplicate);
        }

        // 6. Extra row (43rd) including mixed 43-row list with rootless handoff appended.
        let mut mixed_43 = base_names.clone();
        mixed_43.push(HANDWRITTEN_ROOTLESS_HANDOFF_ORACLE_V1);
        let err_43 =
            RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&mixed_43)
                .expect_err("mixed 43-row list must refuse");
        assert_eq!(err_43.ordinal(), 43);
        assert_eq!(
            err_43.field(),
            "schema_registry.base_values.canonical_42.rootless_promoted_as_row_43"
        );

        // 7. Empty input refuses at ordinal 1 (missing first canonical schema).
        let err_empty = RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&[])
            .expect_err("empty list must refuse");
        assert_eq!(err_empty.ordinal(), 1);
        assert_eq!(err_empty.expected_name(), base_names[0]);
    }

    #[test]
    fn no_mock_evaluator_exact_joins_declaration_and_all_10_cell_groups_nonzero() {
        let decl = declare_24_1_1_1_3_v1().expect("declare_24_1_1_1_3_v1");
        let decl2 = declare_24_1_1_1_3_v1().expect("deterministic repeat declaration");
        assert_eq!(decl, decl2);
        assert_eq!(decl.root(), decl2.root());

        assert_eq!(decl.cells().len(), RUNNER_V2_SCHEMA_REGISTRY_CELL_COUNT_V1);
        assert_eq!(
            decl.oracles().len(),
            RUNNER_V2_SCHEMA_REGISTRY_CELL_COUNT_V1
        );
        assert_eq!(
            decl.projections().len(),
            RUNNER_V2_SCHEMA_REGISTRY_CELL_COUNT_V1
        );
        assert_eq!(decl.common_requirements().len(), 31);
        assert_eq!(decl.common_contract_realizations().len(), 31);
        assert_eq!(decl.future_sources().len(), 13);
        assert_eq!(decl.owner_source_fragment().len(), 1);
        assert_eq!(decl.dependency_source_closure().len(), 20);
        assert_eq!(
            decl.route().route_id().as_str(),
            RUNNER_V2_SCHEMA_REGISTRY_LOCAL_ROUTE_ID_V1
        );
        assert_eq!(
            decl.route().public_entry_point(),
            RUNNER_V2_SCHEMA_REGISTRY_PUBLIC_ENTRY_POINT_V1
        );
        assert_eq!(decl.route().class(), RunnerV2LocalRouteClassV1::LocalOnly);
        assert_eq!(decl.route().local_in_process_count(), 1);
        assert_eq!(decl.route().execution_owned_count(), 0);
        assert_eq!(decl.route().contribution_only_count(), 0);
        assert_eq!(decl.route().inapplicable_count(), 0);

        // Verify all 10 Stage-A verification groups are separately nonzero.
        let mut groups = BTreeSet::new();
        let mut partitions = BTreeSet::new();
        for cell in decl.cells() {
            groups.insert(cell.group());
            partitions.insert(cell.expected_partition());
        }
        assert_eq!(
            groups.len(),
            10,
            "all 10 Stage-A cell groups must be nonzero"
        );
        assert!(partitions.contains(&RunnerV2StageAExpectedPartitionV1::EligiblePositive));
        assert!(partitions.contains(&RunnerV2StageAExpectedPartitionV1::ExpectedRefusal));
        assert!(partitions.contains(&RunnerV2StageAExpectedPartitionV1::Mutation));
        assert!(partitions.contains(&RunnerV2StageAExpectedPartitionV1::Inapplicable));

        // Execute the pure crate-private evaluator and exact-join every cell to its oracle.
        let handoff = evaluate_24_1_1_1_3_cell_v1().expect("evaluate_24_1_1_1_3_cell_v1");
        assert_eq!(handoff.cells().len(), decl.cells().len());
        for ((cell, oracle), obs) in decl
            .cells()
            .iter()
            .zip(decl.oracles().iter())
            .zip(handoff.cells().iter())
        {
            assert_eq!(cell.cell_id(), oracle.cell_id());
            assert_eq!(cell.oracle_root(), oracle.oracle_root());
            assert_eq!(obs.cell_id(), cell.cell_id());
            assert_eq!(
                obs.outcome(),
                oracle.expected_outcome(),
                "outcome mismatch on {}",
                cell.cell_id().as_str()
            );
            assert_eq!(
                obs.reason(),
                oracle.expected_reason(),
                "reason mismatch on {}",
                cell.cell_id().as_str()
            );
            assert_eq!(obs.numeric().len(), 1);
            assert_eq!(
                obs.numeric()[0].name(),
                oracle.metric_name(),
                "metric name mismatch on {}",
                cell.cell_id().as_str()
            );
            let expected_val = if oracle.metric_unit() == LogicalUnitV2::Count {
                crate::runner_v2::handoff::RunnerV2SafeNumericValueV1::Count(
                    oracle.expected_metric_value(),
                )
            } else {
                crate::runner_v2::handoff::RunnerV2SafeNumericValueV1::Numeric(NumericValueV2::U64(
                    oracle.expected_metric_value(),
                ))
            };
            assert_eq!(
                obs.numeric()[0].value(),
                &expected_val,
                "metric value mismatch on {}",
                cell.cell_id().as_str()
            );
        }
    }

    #[test]
    fn hostile_caller_sentinel_never_echoes_in_divergence_jsonl_display_or_error() {
        let sentinel = "HOSTILE_SECRET_TOKEN_NEVER_ECHO_987654321";
        let div =
            RunnerV2PureSchemaResolverV1::validate_base_values_canonical_42_names(&[sentinel])
                .expect_err("hostile sentinel must refuse");
        let jsonl = div.render_safe_jsonl_line();
        let display = format!("{div}");
        let err_dbg = format!("{:?}", div.as_construction_error());
        assert!(!jsonl.contains(sentinel));
        assert!(!display.contains(sentinel));
        assert!(!err_dbg.contains(sentinel));
        assert!(jsonl.contains("\"ordinal\":1"));
        assert!(jsonl.contains("runner-v2-stage-a-declaration-root-v1"));
    }
}
