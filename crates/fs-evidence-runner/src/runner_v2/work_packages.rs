//! Source-owned Runner V2 foundational work-package declarations.
//!
//! The public `run_*` wrappers are intentionally absent at Stage A. Their
//! implementation, binding, invocation, and attempt evidence belong to the
//! final integration owner.

pub mod base_values;
pub mod diagnostics;
pub mod schema_registry;

pub use base_values::{
    RunnerV2BaseValuesStageADeclarationV1, RunnerV2StageADeclarationRootV1, declare_24_1_1_1_1_v1,
};
pub use diagnostics::{
    RUNNER_V2_CLOSE_CAPABILITY_CONTENT_STORE_V1,
    RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_POSIX_V1,
    RUNNER_V2_CLOSE_CAPABILITY_LOCAL_PUBLICATION_WINDOWS_V1,
    RunnerV2DiagnosticsStageADeclarationRootV1, RunnerV2DiagnosticsStageADeclarationV1,
    RunnerV2GrantFaultPointV1, RunnerV2PublicationCapabilityProfileIdV1,
    RunnerV2PublicationCapabilityProfileRegistryRootV1,
    RunnerV2PublicationCapabilityProfileRegistryV1, RunnerV2PublicationCapabilityProfileRowRootV1,
    RunnerV2PublicationCapabilityProfileRowV1, RunnerV2PublicationCapabilityRightV1,
    RunnerV2StoredByteGrantLedgerV1, declare_24_1_1_1_2_v1,
};
pub use schema_registry::{
    RunnerV2BaseValuesAc58ContributionManifestV1, RunnerV2CanonicalAc58ContributionInputV1,
    RunnerV2CommonContractRealizationV1, RunnerV2OwnerScopedAc58RowSpecV1,
    RunnerV2OwnerScopedAc58RowV1, RunnerV2PureSchemaResolutionV1, RunnerV2PureSchemaResolverV1,
    RunnerV2RootlessAc58ContributionInputV1, RunnerV2RootlessAc58ValidatedFragmentV1,
    RunnerV2SchemaContributionFragmentV1, RunnerV2SchemaDivergenceV1,
    RunnerV2SchemaRegistryAc58ContributionRootV1, RunnerV2SchemaRegistryAc58RowRootV1,
    RunnerV2SchemaRegistryResolutionRootV1, RunnerV2SchemaRegistryStageADeclarationRootV1,
    RunnerV2SchemaRegistryStageADeclarationV1, RunnerV2SchemaRepairV1, declare_24_1_1_1_3_v1,
};

#[allow(
    unused_imports,
    reason = "the final integration work package will invoke these crate-private evaluators"
)]
pub(crate) use base_values::evaluate_24_1_1_1_1_cell_v1;
#[allow(
    unused_imports,
    reason = "the final integration work package will invoke these crate-private evaluators"
)]
pub(crate) use diagnostics::evaluate_24_1_1_1_2_cell_v1;
#[allow(
    unused_imports,
    reason = "the final integration work package will invoke these crate-private evaluators"
)]
pub(crate) use schema_registry::evaluate_24_1_1_1_3_cell_v1;
