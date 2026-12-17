//! V.4.1 Journey DSL and scoped-receipt conformance.

use fs_blake3::{ContentHash, hash_domain};
use fs_vmanifest::FiveExplicits;
use fs_vmanifest::journey::{
    ArtifactSandbox, AttemptReceipt, CampaignReceipt, ClaimAdjudication, ClaimRecord,
    DomainApplicability, EpistemicGrade, EvidenceCompleteness, EvidenceIntegrity, EvidenceMethod,
    EvidenceMethodSet, ExecutionDisposition, JOURNEY_PROJECTION_RULE_VERSION,
    JOURNEY_PROJECTION_SCHEMA, JobReceipt, JourneyCursor, JourneyDefaults, JourneyGuardMask,
    JourneyManifest, JourneyPhase, JourneyProjectionRecord,
    LEGACY_ASSESSMENT_MIGRATION_IDENTITY_DOMAIN, LEGACY_ASSESSMENT_MIGRATION_SCHEMA_VERSION,
    LegacyAssessmentMigrationLoss, LegacyClaimStateV0, LegacyCombinedEvidenceV0,
    MAX_PROJECTION_WIRE_BYTES, OperationReceipt, OperationVerb, OperationalSupport,
    OracleTcbContext, PhaseControlAction, ProcessCode, PromotionEffect, PublicSurfaceIdentity,
    ReceiptOutcome, ReceiptScopeKind, RequestedPredicateOutcome, ScientificAssessment, TypedSkip,
    WorkloadScale, expand_campaign_runs, migrate_legacy_assessment_v0, parse_jsonl_projection,
    parse_pretty_projection, project_operation_for_job_with_mask, validate_manifest_with_mask,
    validate_outcome_with_mask, validate_phase_graph, validate_science_with_mask,
    verify_jsonl_pretty_equivalence, verify_projection_integrity,
};
use fs_vmanifest::v1::{
    ClaimId, ClaimKind, ClaimRelationReceipt, ClaimRevision, JourneyId, QuantifierVariance,
    RelationKind,
};
use fs_vmanifest::v1_selection::{BuiltinProfile, CompositeProfile, ProfileId, Stratum};

fn digest(label: &str) -> ContentHash {
    hash_domain("org.frankensim.fs-vmanifest.journey-test", label.as_bytes())
}

fn manifest() -> JourneyManifest {
    JourneyManifest {
        journey: JourneyId::new("journey/conformance").expect("journey id"),
        schema_version: 1,
        explicits: FiveExplicits {
            units: "SI units; nanoseconds for operation budgets",
            seeds: "Philox stream journey/conformance, seed 42",
            budgets: "time=60s; memory=1GiB; accuracy=1e-12",
            versions: "journey-v1; rust-2024; fixture-v3",
            capabilities: "cpu; deterministic; artifact-cas",
        },
        artifact_sandbox: ArtifactSandbox {
            relative_root: "artifacts/journey-conformance".to_owned(),
            max_artifacts: 128,
            max_bytes: 1 << 30,
            retention_policy: "retain receipts permanently; payloads 30 days".to_owned(),
        },
        public_surface: PublicSurfaceIdentity {
            catalog: "fs-cli/catalog".to_owned(),
            schema_version: 1,
            content_digest: digest("catalog"),
        },
        stratum: Stratum::Core,
        profile: ProfileId::Builtin(BuiltinProfile::Standard),
        selection_digest: digest("selection"),
        scale: WorkloadScale {
            logical_cases: 32,
            shards: 4,
            max_concurrency: 2,
        },
        defaults: JourneyDefaults {
            operation_timeout_ns: 60_000_000_000,
            drain_timeout_ns: 5_000_000_000,
            max_attempts: 2,
        },
    }
}

fn revision(statement: &str, domain: &str) -> ClaimRevision {
    ClaimRevision {
        claim: ClaimId::new("claim/energy-conservation").expect("claim id"),
        kind: ClaimKind::QuantitativeBound,
        statement: statement.to_owned(),
        quantifiers: "for every admitted deterministic fixture".to_owned(),
        units_conventions: "SI; relative error is dimensionless".to_owned(),
        hypotheses: "finite inputs; deterministic mode; declared tolerance".to_owned(),
        domain: domain.to_owned(),
        surface: "fs-solid::advance/CONTRACT#energy".to_owned(),
        no_claim: "no authority outside the declared fixture domain".to_owned(),
        supersedes: None,
    }
}

fn revision_id(revision: &ClaimRevision) -> ContentHash {
    revision.revision_id().expect("test revision admits")
}

fn claim_record() -> ClaimRecord {
    let revision = revision(
        "relative energy drift is at most 1e-10",
        "bounded elastic fixture corpus",
    );
    ClaimRecord {
        subject: revision_id(&revision),
        revisions: vec![revision],
        relations: Vec::new(),
    }
}

fn science(adjudication: ClaimAdjudication) -> ScientificAssessment {
    ScientificAssessment {
        claim: claim_record(),
        adjudication,
        methods: EvidenceMethodSet::new([
            EvidenceMethod::Property,
            EvidenceMethod::IndependentOracle,
        ]),
        grade: EpistemicGrade::Corroborated,
        domain: DomainApplicability::Admitted,
        support: OperationalSupport::Supported,
        completeness: EvidenceCompleteness::Complete,
        integrity: EvidenceIntegrity::Verified,
        promotion: if adjudication == ClaimAdjudication::Supported {
            PromotionEffect::Promote
        } else {
            PromotionEffect::Block
        },
    }
}

fn job(adjudication: ClaimAdjudication) -> JobReceipt {
    JobReceipt {
        job_id: "job/energy".to_owned(),
        journey: JourneyId::new("journey/conformance").expect("journey id"),
        requested_predicate: "claim/prove".to_owned(),
        phase: JourneyPhase::Verify,
        outcome: ReceiptOutcome {
            execution: ExecutionDisposition::Completed,
            predicate: if adjudication == ClaimAdjudication::Supported {
                RequestedPredicateOutcome::Satisfied
            } else {
                RequestedPredicateOutcome::Unsatisfied
            },
        },
        attempts: vec![digest("attempt")],
        science: science(adjudication),
        skips: Vec::new(),
    }
}

#[test]
fn production_phase_graph_admits_workflow_edges_and_refuses_jumps() {
    assert_eq!(JourneyPhase::ALL.len(), 23, "phase inventory is explicit");
    let mut cursor = JourneyCursor::new(&manifest()).expect("manifest admits");
    for phase in [
        JourneyPhase::Preflight,
        JourneyPhase::Author,
        JourneyPhase::Validate,
        JourneyPhase::Estimate,
        JourneyPhase::Plan,
        JourneyPhase::Submit,
        JourneyPhase::Admit,
        JourneyPhase::Queue,
        JourneyPhase::Execute,
        JourneyPhase::Observe,
        JourneyPhase::Checkpoint,
        JourneyPhase::Pause,
        JourneyPhase::Migrate,
        JourneyPhase::Resume,
        JourneyPhase::Execute,
        JourneyPhase::Cancel,
        JourneyPhase::Inspect,
        JourneyPhase::Verify,
        JourneyPhase::Report,
        JourneyPhase::Share,
        JourneyPhase::Replay,
    ] {
        cursor.transition(phase).expect("declared edge admits");
    }
    assert_eq!(cursor.phase(), JourneyPhase::Replay);
    assert_eq!(cursor.history().len(), 22);

    let before = cursor.clone();
    let error = cursor
        .transition(JourneyPhase::Queue)
        .expect_err("replay cannot jump to queue");
    assert_eq!(error.rule(), "journey-illegal-transition");
    assert_eq!(cursor, before, "refusal is non-mutating");
}

#[test]
fn import_fork_pause_and_replay_branches_are_explicit() {
    assert!(JourneyPhase::Preflight.allows(JourneyPhase::Import));
    assert!(JourneyPhase::Checkpoint.allows(JourneyPhase::Fork));
    assert!(JourneyPhase::Pause.allows(JourneyPhase::Migrate));
    assert!(JourneyPhase::Cancel.allows(JourneyPhase::Report));
    assert!(JourneyPhase::Replay.allows(JourneyPhase::Verify));
    assert!(!JourneyPhase::Author.allows(JourneyPhase::Execute));
    assert!(!JourneyPhase::Queue.allows(JourneyPhase::Share));
}

#[test]
fn manifest_requires_five_explicits_and_a_normalized_sandbox() {
    let mut missing = manifest();
    missing.explicits.seeds = "";
    assert_eq!(
        missing.validate().expect_err("missing explicit").rule(),
        "journey-five-explicits"
    );

    let mut escaping = manifest();
    escaping.artifact_sandbox.relative_root = "../outside".to_owned();
    assert_eq!(
        escaping.validate().expect_err("path escape").rule(),
        "journey-artifact-sandbox"
    );
}

#[test]
fn profile_is_atomic_and_scale_is_an_orthogonal_digest_field() {
    let base = manifest();
    base.validate().expect("base manifest");
    let mut larger = base.clone();
    larger.scale.logical_cases *= 10;
    assert_eq!(larger.profile, base.profile, "scale cannot change profile");
    assert_ne!(
        larger.digest().expect("larger digest"),
        base.digest().expect("base digest"),
        "scale remains identity-bearing"
    );

    let mut malformed = base;
    malformed.profile = ProfileId::Composite(CompositeProfile {
        id: "release-plus-release".to_owned(),
        version: 1,
        inputs: vec![BuiltinProfile::Release, BuiltinProfile::Release],
        precedence_rule: "first wins".to_owned(),
    });
    assert_eq!(
        malformed
            .validate()
            .expect_err("repeated composite input")
            .rule(),
        "v1-profile-composition"
    );
}

#[test]
fn process_projection_covers_the_exact_operation_code_table() {
    let table = [
        (RequestedPredicateOutcome::Satisfied, ProcessCode::Satisfied),
        (
            RequestedPredicateOutcome::Unsatisfied,
            ProcessCode::Unsatisfied,
        ),
        (
            RequestedPredicateOutcome::InvalidSchemaOrAdmission,
            ProcessCode::InvalidSchemaOrAdmission,
        ),
        (
            RequestedPredicateOutcome::IndeterminateOrIncomplete,
            ProcessCode::IndeterminateOrIncomplete,
        ),
        (
            RequestedPredicateOutcome::Unsupported,
            ProcessCode::Unsupported,
        ),
        (
            RequestedPredicateOutcome::CancelledAndDrained,
            ProcessCode::CancelledAndDrained,
        ),
        (
            RequestedPredicateOutcome::TimeoutFinalized,
            ProcessCode::TimeoutFinalized,
        ),
        (
            RequestedPredicateOutcome::InfrastructureError,
            ProcessCode::InfrastructureError,
        ),
        (
            RequestedPredicateOutcome::IntegrityOrSecurityFailure,
            ProcessCode::IntegrityOrSecurityFailure,
        ),
        (
            RequestedPredicateOutcome::BudgetExhaustedFinalized,
            ProcessCode::BudgetExhaustedFinalized,
        ),
    ];
    assert_eq!(
        table.map(|(_, code)| code.value()),
        [0, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    );
    for (predicate, expected) in table {
        let receipt = OperationReceipt {
            operation_id: "operation/code-table".to_owned(),
            journey: JourneyId::new("journey/conformance").expect("journey id"),
            verb: OperationVerb::Execute,
            phase: JourneyPhase::Execute,
            outcome: ReceiptOutcome {
                execution: ExecutionDisposition::Completed,
                predicate,
            },
            referenced_receipt: Some(digest("opaque-job")),
            skips: Vec::new(),
        };
        assert_eq!(receipt.process_code(), expected);
    }
}

#[test]
fn status_and_cancel_acceptance_do_not_reinterpret_the_job() {
    let mut refuted = job(ClaimAdjudication::Refuted);
    refuted.outcome = ReceiptOutcome {
        execution: ExecutionDisposition::Failed,
        predicate: RequestedPredicateOutcome::Unsatisfied,
    };
    let snapshot = refuted.clone();

    let status = OperationReceipt::for_job(
        "operation/status",
        OperationVerb::Status,
        JourneyPhase::Inspect,
        &refuted,
    )
    .expect("status receipt");
    assert_eq!(status.process_code(), ProcessCode::Satisfied);
    assert_eq!(refuted, snapshot, "content reference never mutates job");
    assert_eq!(status.referenced_receipt, Some(refuted.digest().unwrap()));

    let mut running = job(ClaimAdjudication::Pending);
    running.outcome = ReceiptOutcome {
        execution: ExecutionDisposition::Running,
        predicate: RequestedPredicateOutcome::IndeterminateOrIncomplete,
    };
    running.science.completeness = EvidenceCompleteness::None;
    running.science.integrity = EvidenceIntegrity::Unknown;
    running.science.grade = EpistemicGrade::None;
    running.science.methods = EvidenceMethodSet::default();
    running.science.promotion = PromotionEffect::Hold;
    let cancel = OperationReceipt::for_job(
        "operation/cancel-accepted",
        OperationVerb::Cancel,
        JourneyPhase::Cancel,
        &running,
    )
    .expect("cancel acceptance receipt");
    assert_eq!(cancel.process_code(), ProcessCode::Satisfied);
    assert_eq!(running.outcome.execution, ExecutionDisposition::Running);
}

#[test]
fn refutation_satisfies_adjudicate_but_not_prove() {
    let refuted = job(ClaimAdjudication::Refuted);
    let prove = OperationReceipt::for_job(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &refuted,
    )
    .expect("prove receipt");
    let adjudicate = OperationReceipt::for_job(
        "operation/adjudicate",
        OperationVerb::Adjudicate,
        JourneyPhase::Verify,
        &refuted,
    )
    .expect("adjudication receipt");
    assert_eq!(prove.process_code(), ProcessCode::Unsatisfied);
    assert_eq!(adjudicate.process_code(), ProcessCode::Satisfied);
}

#[test]
fn restricted_surviving_claim_is_a_new_exact_revision() {
    let broad = revision(
        "relative energy drift is at most 1e-10",
        "all admitted elastic fixtures",
    );
    let restricted = revision(
        "relative energy drift is at most 1e-10",
        "admitted elastic fixtures with condition number below 1e6",
    );
    assert_ne!(revision_id(&broad), revision_id(&restricted));
    let relation = ClaimRelationReceipt {
        kind: RelationKind::Restriction,
        from: revision_id(&broad),
        to: revision_id(&restricted),
        checker: "fs-vmanifest/restriction-v1".to_owned(),
        tcb: "rustc+fs-blake3".to_owned(),
        variance: QuantifierVariance::Weakened,
        domain_note: "target is an exact proper subdomain".to_owned(),
        policy_version: 1,
    };
    let record = ClaimRecord {
        subject: revision_id(&restricted),
        revisions: vec![restricted.clone(), broad],
        relations: vec![relation],
    };
    record.normalized_graph().expect("relation graph admits");
    assert_eq!(record.subject_revision(), Some(&restricted));
}

#[test]
fn completeness_and_integrity_remain_independent_axes() {
    let mut complete_corrupt = science(ClaimAdjudication::Supported);
    complete_corrupt.integrity = EvidenceIntegrity::Failed;
    complete_corrupt.promotion = PromotionEffect::Block;
    complete_corrupt
        .validate()
        .expect("complete but corrupt is representable");

    let mut partial_verified = science(ClaimAdjudication::Pending);
    partial_verified.completeness = EvidenceCompleteness::Partial;
    partial_verified.integrity = EvidenceIntegrity::Verified;
    partial_verified.promotion = PromotionEffect::Hold;
    partial_verified
        .validate()
        .expect("partial but verified is representable");

    complete_corrupt.promotion = PromotionEffect::Promote;
    assert_eq!(
        complete_corrupt
            .validate()
            .expect_err("corrupt evidence cannot promote")
            .rule(),
        "journey-promotion-laundering"
    );
}

#[test]
fn outside_domain_and_missing_hardware_are_distinct_but_both_unsupported() {
    let mut outside = job(ClaimAdjudication::Supported);
    outside.science.domain = DomainApplicability::OutsideDomain;
    outside.science.promotion = PromotionEffect::Block;
    let outside_operation = OperationReceipt::for_job(
        "operation/outside-domain",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &outside,
    )
    .expect("outside-domain receipt");

    let mut missing_hardware = job(ClaimAdjudication::Supported);
    missing_hardware.science.support = OperationalSupport::MissingCapability;
    missing_hardware.science.promotion = PromotionEffect::Block;
    let hardware_operation = OperationReceipt::for_job(
        "operation/missing-hardware",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &missing_hardware,
    )
    .expect("missing-hardware receipt");

    assert_ne!(
        outside.science.domain, missing_hardware.science.domain,
        "domain axis remains distinct"
    );
    assert_ne!(
        outside.science.support, missing_hardware.science.support,
        "support axis remains distinct"
    );
    assert_eq!(outside_operation.process_code(), ProcessCode::Unsupported);
    assert_eq!(hardware_operation.process_code(), ProcessCode::Unsupported);
}

#[test]
fn typed_skips_are_retained_and_identity_bearing() {
    let base = OperationReceipt {
        operation_id: "operation/verify".to_owned(),
        journey: JourneyId::new("journey/conformance").expect("journey id"),
        verb: OperationVerb::Verify,
        phase: JourneyPhase::Verify,
        outcome: ReceiptOutcome {
            execution: ExecutionDisposition::Completed,
            predicate: RequestedPredicateOutcome::IndeterminateOrIncomplete,
        },
        referenced_receipt: Some(digest("job")),
        skips: Vec::new(),
    };
    let mut skipped = base.clone();
    skipped.skips.push(TypedSkip {
        id: "skip/gpu-unavailable".to_owned(),
        predicate: "host exposes capability gpu".to_owned(),
        reason: "admitted host has no GPU".to_owned(),
        owner: "campaign/operator".to_owned(),
        promotion_effect: PromotionEffect::Block,
    });
    assert_ne!(
        base.digest().expect("base digest"),
        skipped.digest().expect("skip digest")
    );
    assert_eq!(skipped.skips.len(), 1);
}

#[test]
fn receipt_scopes_are_distinct_and_content_referenced() {
    let attempt = AttemptReceipt {
        attempt_id: "attempt/one".to_owned(),
        job_id: "job/energy".to_owned(),
        journey: JourneyId::new("journey/conformance").expect("journey id"),
        requested_predicate: "claim/prove".to_owned(),
        phase: JourneyPhase::Execute,
        outcome: ReceiptOutcome {
            execution: ExecutionDisposition::Completed,
            predicate: RequestedPredicateOutcome::Satisfied,
        },
        parent_attempt: None,
        artifacts: vec![digest("artifact")],
    };
    let mut job = job(ClaimAdjudication::Supported);
    job.attempts = vec![attempt.digest().expect("attempt digest")];
    let operation = OperationReceipt::for_job(
        "operation/status",
        OperationVerb::Status,
        JourneyPhase::Inspect,
        &job,
    )
    .expect("operation receipt");
    let campaign = CampaignReceipt {
        campaign_id: "campaign/standard".to_owned(),
        journey: job.journey.clone(),
        manifest_digest: manifest().digest().expect("manifest digest"),
        stratum: Stratum::Core,
        profile: ProfileId::Builtin(BuiltinProfile::Standard),
        selection_digest: digest("selection"),
        requested_predicate: "campaign/all-jobs-satisfied".to_owned(),
        phase: JourneyPhase::Report,
        outcome: ReceiptOutcome {
            execution: ExecutionDisposition::Completed,
            predicate: RequestedPredicateOutcome::Satisfied,
        },
        jobs: vec![job.digest().expect("job digest")],
        science: job.science.clone(),
        skips: Vec::new(),
    };
    let identities = [
        operation.digest().expect("operation digest"),
        attempt.digest().expect("attempt digest"),
        job.digest().expect("job digest"),
        campaign.digest().expect("campaign digest"),
    ];
    let unique = identities
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(unique.len(), 4, "receipt scope is identity-bearing");
}

#[test]
fn pretty_and_jsonl_surfaces_share_digest_and_process_code() {
    let receipt = OperationReceipt::for_job(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &job(ClaimAdjudication::Supported),
    )
    .expect("operation receipt");
    let digest = receipt.digest().expect("digest").to_hex();
    let pretty = receipt.render_pretty().expect("pretty");
    let jsonl = receipt.render_json_line().expect("jsonl");
    assert!(pretty.contains(&digest));
    assert!(jsonl.contains(&digest));
    assert!(pretty.contains("code=0"));
    assert!(jsonl.contains("\"process_code\":0"));
}

#[test]
fn favorable_terminal_projection_mismatch_refuses() {
    let mismatch = ReceiptOutcome {
        execution: ExecutionDisposition::TimedOutFinalized,
        predicate: RequestedPredicateOutcome::Satisfied,
    };
    assert_eq!(
        mismatch
            .validate()
            .expect_err("timeout cannot project green")
            .rule(),
        "journey-outcome-inconsistent"
    );
}

#[test]
fn legacy_exact_claim_states_migrate_without_adjudication_laundering() {
    let exact = [
        (LegacyClaimStateV0::Pending, ClaimAdjudication::Pending),
        (LegacyClaimStateV0::Supported, ClaimAdjudication::Supported),
        (LegacyClaimStateV0::Failed, ClaimAdjudication::Failed),
        (LegacyClaimStateV0::Refuted, ClaimAdjudication::Refuted),
        (LegacyClaimStateV0::Unknown, ClaimAdjudication::Unknown),
    ];
    for (legacy, adjudication) in exact {
        let migration =
            migrate_legacy_assessment_v0(legacy, LegacyCombinedEvidenceV0::CompleteAndVerified);
        assert_eq!(migration.legacy_claim_state(), legacy);
        assert_eq!(migration.adjudication(), Some(adjudication));
        assert!(!migration.is_authority_complete());
        assert!(
            migration
                .losses()
                .any(|loss| loss == LegacyAssessmentMigrationLoss::EvidenceMethodsMissing)
        );
    }
}

#[test]
fn legacy_partial_and_unsupported_states_remain_typed_ambiguities() {
    let partial = migrate_legacy_assessment_v0(
        LegacyClaimStateV0::Partial,
        LegacyCombinedEvidenceV0::Partial,
    );
    assert_eq!(partial.adjudication(), None);
    assert_eq!(partial.completeness(), Some(EvidenceCompleteness::Partial));
    assert_eq!(partial.integrity(), None);
    assert!(
        partial
            .losses()
            .any(|loss| { loss == LegacyAssessmentMigrationLoss::PartialClaimMeaningCollapsed })
    );

    let unsupported = migrate_legacy_assessment_v0(
        LegacyClaimStateV0::Unsupported,
        LegacyCombinedEvidenceV0::Verified,
    );
    assert_eq!(unsupported.adjudication(), None);
    assert_eq!(unsupported.domain(), None);
    assert_eq!(unsupported.support(), None);
    assert_eq!(unsupported.completeness(), None);
    assert_eq!(unsupported.integrity(), Some(EvidenceIntegrity::Verified));
    assert!(
        unsupported
            .losses()
            .any(|loss| { loss == LegacyAssessmentMigrationLoss::UnsupportedCauseCollapsed })
    );
    assert_ne!(partial.digest(), unsupported.digest());
}

#[test]
fn legacy_combined_evidence_recovers_only_explicit_axes() {
    let table = [
        (
            LegacyCombinedEvidenceV0::Absent,
            Some(EvidenceCompleteness::None),
            None,
        ),
        (
            LegacyCombinedEvidenceV0::Partial,
            Some(EvidenceCompleteness::Partial),
            None,
        ),
        (
            LegacyCombinedEvidenceV0::Complete,
            Some(EvidenceCompleteness::Complete),
            None,
        ),
        (
            LegacyCombinedEvidenceV0::Verified,
            None,
            Some(EvidenceIntegrity::Verified),
        ),
        (
            LegacyCombinedEvidenceV0::CompleteAndVerified,
            Some(EvidenceCompleteness::Complete),
            Some(EvidenceIntegrity::Verified),
        ),
        (
            LegacyCombinedEvidenceV0::IntegrityFailed,
            None,
            Some(EvidenceIntegrity::Failed),
        ),
    ];
    for (legacy, completeness, integrity) in table {
        let first = migrate_legacy_assessment_v0(LegacyClaimStateV0::Supported, legacy);
        let replay = migrate_legacy_assessment_v0(LegacyClaimStateV0::Supported, legacy);
        assert_eq!(first.legacy_evidence(), legacy);
        assert_eq!(first.completeness(), completeness);
        assert_eq!(first.integrity(), integrity);
        assert_eq!(first.methods(), None);
        assert_eq!(first.grade(), None);
        assert_eq!(first.promotion(), None);
        assert_eq!(first, replay);
        assert_eq!(first.digest(), replay.digest());
        assert!(!first.is_authority_complete());
    }
}

#[test]
fn legacy_migration_identity_has_fixed_field_and_loss_order() {
    let migration = migrate_legacy_assessment_v0(
        LegacyClaimStateV0::Supported,
        LegacyCombinedEvidenceV0::CompleteAndVerified,
    );
    let mut expected = Vec::new();
    expected.extend_from_slice(&LEGACY_ASSESSMENT_MIGRATION_SCHEMA_VERSION.to_be_bytes());
    expected.extend_from_slice(&[
        1, // Legacy Supported.
        4, // Legacy CompleteAndVerified.
        1, 1, // Recovered Supported adjudication.
        0, // Methods absent.
        0, // Grade absent.
        0, // Domain absent.
        0, // Operational support absent.
        1, 0, // Recovered Complete evidence.
        1, 0, // Recovered Verified integrity.
        0, // Promotion effect absent.
    ]);
    expected.extend_from_slice(&5_u32.to_be_bytes());
    expected.extend_from_slice(&[4, 5, 6, 7, 8]);
    assert_eq!(
        migration.digest(),
        hash_domain(LEGACY_ASSESSMENT_MIGRATION_IDENTITY_DOMAIN, &expected)
    );
    assert_eq!(
        migration.losses().collect::<Vec<_>>(),
        vec![
            LegacyAssessmentMigrationLoss::EvidenceMethodsMissing,
            LegacyAssessmentMigrationLoss::EpistemicGradeMissing,
            LegacyAssessmentMigrationLoss::DomainApplicabilityMissing,
            LegacyAssessmentMigrationLoss::OperationalSupportMissing,
            LegacyAssessmentMigrationLoss::PromotionEffectMissing,
        ]
    );
}

#[test]
fn exhaustive_valid_scoped_product_combinations_and_timeout_vs_budget() {
    let all_exec = [
        ExecutionDisposition::Pending,
        ExecutionDisposition::Queued,
        ExecutionDisposition::Running,
        ExecutionDisposition::Paused,
        ExecutionDisposition::Migrated,
        ExecutionDisposition::Completed,
        ExecutionDisposition::Failed,
        ExecutionDisposition::CancelledAndDrained,
        ExecutionDisposition::TimedOutFinalized,
        ExecutionDisposition::InfrastructureFailed,
        ExecutionDisposition::BudgetExhaustedFinalized,
    ];
    let all_pred = [
        RequestedPredicateOutcome::Satisfied,
        RequestedPredicateOutcome::Unsatisfied,
        RequestedPredicateOutcome::InvalidSchemaOrAdmission,
        RequestedPredicateOutcome::IndeterminateOrIncomplete,
        RequestedPredicateOutcome::Unsupported,
        RequestedPredicateOutcome::CancelledAndDrained,
        RequestedPredicateOutcome::TimeoutFinalized,
        RequestedPredicateOutcome::InfrastructureError,
        RequestedPredicateOutcome::IntegrityOrSecurityFailure,
        RequestedPredicateOutcome::BudgetExhaustedFinalized,
    ];

    let mut admitted = 0usize;
    let mut refused = 0usize;
    for exec in all_exec {
        for pred in all_pred {
            let outcome = ReceiptOutcome {
                execution: exec,
                predicate: pred,
            };
            let expected_ok = match exec {
                ExecutionDisposition::Pending
                | ExecutionDisposition::Queued
                | ExecutionDisposition::Running
                | ExecutionDisposition::Paused
                | ExecutionDisposition::Migrated => {
                    pred == RequestedPredicateOutcome::IndeterminateOrIncomplete
                }
                ExecutionDisposition::CancelledAndDrained => {
                    pred == RequestedPredicateOutcome::CancelledAndDrained
                }
                ExecutionDisposition::TimedOutFinalized => {
                    pred == RequestedPredicateOutcome::TimeoutFinalized
                }
                ExecutionDisposition::InfrastructureFailed => {
                    pred == RequestedPredicateOutcome::InfrastructureError
                }
                ExecutionDisposition::BudgetExhaustedFinalized => {
                    pred == RequestedPredicateOutcome::BudgetExhaustedFinalized
                }
                ExecutionDisposition::Completed | ExecutionDisposition::Failed => true,
            };
            let res = outcome.validate();
            assert_eq!(
                res.is_ok(),
                expected_ok,
                "unexpected outcome validity for ({exec:?}, {pred:?})"
            );
            if expected_ok {
                admitted += 1;
            } else {
                refused += 1;
            }
        }
    }
    // 9 constrained dispositions (1 valid each = 9) + 2 unconstrained (10 valid each = 20) = 29 valid, 81 refused.
    assert_eq!(admitted, 29);
    assert_eq!(refused, 81);

    // Timeout and budget exhaustion remain strictly distinct across Job -> Operation projection.
    let mut timed_out_job = job(ClaimAdjudication::Pending);
    timed_out_job.outcome = ReceiptOutcome {
        execution: ExecutionDisposition::TimedOutFinalized,
        predicate: RequestedPredicateOutcome::TimeoutFinalized,
    };
    let mut budget_job = job(ClaimAdjudication::Pending);
    budget_job.outcome = ReceiptOutcome {
        execution: ExecutionDisposition::BudgetExhaustedFinalized,
        predicate: RequestedPredicateOutcome::BudgetExhaustedFinalized,
    };
    let op_to = OperationReceipt::for_job(
        "operation/prove-timeout",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &timed_out_job,
    )
    .expect("timeout operation");
    let op_bg = OperationReceipt::for_job(
        "operation/prove-budget",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &budget_job,
    )
    .expect("budget operation");
    assert_eq!(op_to.process_code(), ProcessCode::TimeoutFinalized);
    assert_eq!(op_bg.process_code(), ProcessCode::BudgetExhaustedFinalized);
    assert_ne!(op_to.process_code().value(), op_bg.process_code().value());
}

fn cursor_at_phase(target: JourneyPhase) -> JourneyCursor {
    let base_manifest = manifest();
    let mut cursor = JourneyCursor::new(&base_manifest).expect("manifest admits");
    let path: &[JourneyPhase] = match target {
        JourneyPhase::Discover => &[],
        JourneyPhase::Preflight => &[JourneyPhase::Preflight],
        JourneyPhase::Author => &[JourneyPhase::Preflight, JourneyPhase::Author],
        JourneyPhase::Import => &[JourneyPhase::Preflight, JourneyPhase::Import],
        JourneyPhase::Validate => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
        ],
        JourneyPhase::Estimate => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Estimate,
        ],
        JourneyPhase::Plan => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
        ],
        JourneyPhase::Submit => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
        ],
        JourneyPhase::Admit => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
        ],
        JourneyPhase::Queue => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
        ],
        JourneyPhase::Execute => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
        ],
        JourneyPhase::Observe => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Observe,
        ],
        JourneyPhase::Checkpoint => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Checkpoint,
        ],
        JourneyPhase::Pause => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Pause,
        ],
        JourneyPhase::Migrate => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Checkpoint,
            JourneyPhase::Migrate,
        ],
        JourneyPhase::Cancel => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Cancel,
        ],
        JourneyPhase::Resume => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Pause,
            JourneyPhase::Resume,
        ],
        JourneyPhase::Fork => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Checkpoint,
            JourneyPhase::Fork,
        ],
        JourneyPhase::Inspect => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Observe,
            JourneyPhase::Inspect,
        ],
        JourneyPhase::Verify => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Observe,
            JourneyPhase::Verify,
        ],
        JourneyPhase::Report => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Observe,
            JourneyPhase::Verify,
            JourneyPhase::Report,
        ],
        JourneyPhase::Share => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Observe,
            JourneyPhase::Verify,
            JourneyPhase::Share,
        ],
        JourneyPhase::Replay => &[
            JourneyPhase::Preflight,
            JourneyPhase::Author,
            JourneyPhase::Validate,
            JourneyPhase::Plan,
            JourneyPhase::Submit,
            JourneyPhase::Admit,
            JourneyPhase::Queue,
            JourneyPhase::Execute,
            JourneyPhase::Observe,
            JourneyPhase::Verify,
            JourneyPhase::Replay,
        ],
    };
    for &step in path {
        cursor
            .transition(step)
            .expect("canonical path reaches phase");
    }
    assert_eq!(cursor.phase(), target);
    cursor
}

#[test]
fn cancellation_pause_migration_resume_fork_tested_at_every_phase() {
    let actions = [
        PhaseControlAction::Cancel,
        PhaseControlAction::Pause,
        PhaseControlAction::Migrate,
        PhaseControlAction::Resume,
        PhaseControlAction::Fork,
    ];
    for phase in JourneyPhase::ALL {
        for action in actions {
            let mut cursor = cursor_at_phase(phase);
            let before = cursor.clone();
            let expected_ok = phase.allows(action.target_phase());
            let result = cursor.apply_control(action);
            assert_eq!(
                result.is_ok(),
                expected_ok,
                "phase={phase:?} action={action:?} mismatch"
            );
            if expected_ok {
                assert_eq!(cursor.phase(), action.target_phase());
            } else {
                assert_eq!(
                    cursor, before,
                    "failed control action must not mutate cursor"
                );
            }
        }
    }
}

#[test]
fn malformed_phase_graphs_fail_closed() {
    let valid_graph = [
        (JourneyPhase::Discover, JourneyPhase::Preflight),
        (JourneyPhase::Preflight, JourneyPhase::Author),
        (JourneyPhase::Author, JourneyPhase::Validate),
        (JourneyPhase::Validate, JourneyPhase::Plan),
    ];
    validate_phase_graph(&valid_graph).expect("valid reachable production subgraph");

    assert_eq!(
        validate_phase_graph(&[]).expect_err("empty").rule(),
        "journey-malformed-phase-graph"
    );
    assert_eq!(
        validate_phase_graph(&[(JourneyPhase::Discover, JourneyPhase::Discover)])
            .expect_err("self-loop")
            .rule(),
        "journey-malformed-phase-graph"
    );
    assert_eq!(
        validate_phase_graph(&[
            (JourneyPhase::Discover, JourneyPhase::Preflight),
            (JourneyPhase::Author, JourneyPhase::Execute),
        ])
        .expect_err("disallowed jump")
        .rule(),
        "journey-malformed-phase-graph"
    );
    assert_eq!(
        validate_phase_graph(&[
            (JourneyPhase::Discover, JourneyPhase::Preflight),
            (JourneyPhase::Discover, JourneyPhase::Preflight),
        ])
        .expect_err("duplicate edge")
        .rule(),
        "journey-malformed-phase-graph"
    );
    assert_eq!(
        validate_phase_graph(&[(JourneyPhase::Preflight, JourneyPhase::Author)])
            .expect_err("missing discover entry")
            .rule(),
        "journey-malformed-phase-graph"
    );
    assert_eq!(
        validate_phase_graph(&[
            (JourneyPhase::Discover, JourneyPhase::Preflight),
            (JourneyPhase::Verify, JourneyPhase::Report),
        ])
        .expect_err("disconnected component")
        .rule(),
        "journey-malformed-phase-graph"
    );
}

#[test]
fn multi_profile_expansion_and_invalid_cli_composition() {
    let base = manifest();
    let composite = CompositeProfile {
        id: "release-chaos".to_owned(),
        version: 1,
        inputs: vec![BuiltinProfile::Release, BuiltinProfile::Chaos],
        precedence_rule: "release ceiling dominates; chaos faults additive".to_owned(),
    };
    let profiles = vec![
        ProfileId::Builtin(BuiltinProfile::Smoke),
        ProfileId::Builtin(BuiltinProfile::Standard),
        ProfileId::Builtin(BuiltinProfile::Adversarial),
        ProfileId::Builtin(BuiltinProfile::Soak),
        ProfileId::Builtin(BuiltinProfile::Security),
        ProfileId::Builtin(BuiltinProfile::Chaos),
        ProfileId::Builtin(BuiltinProfile::CrossIsa),
        ProfileId::Builtin(BuiltinProfile::Release),
        ProfileId::Composite(composite),
    ];
    let runs = expand_campaign_runs(&base, &profiles).expect("9-profile expansion");
    assert_eq!(runs.len(), 9);
    let unique_digests: std::collections::BTreeSet<_> = runs.iter().map(|r| r.run_digest).collect();
    let unique_ids: std::collections::BTreeSet<_> =
        runs.iter().map(|r| r.run_id.as_str()).collect();
    assert_eq!(unique_digests.len(), 9);
    assert_eq!(unique_ids.len(), 9);

    assert_eq!(
        expand_campaign_runs(&base, &[]).expect_err("empty").rule(),
        "journey-profile-expansion-empty"
    );
    assert_eq!(
        expand_campaign_runs(
            &base,
            &[
                ProfileId::Builtin(BuiltinProfile::Smoke),
                ProfileId::Builtin(BuiltinProfile::Smoke),
            ]
        )
        .expect_err("duplicate profile")
        .rule(),
        "journey-duplicate-profile-expansion"
    );

    // Repeated --profile flags and implicit string composition refuse via v1_selection.
    assert_eq!(
        ProfileId::parse_flags(&["smoke", "release"])
            .expect_err("repeated flags")
            .rule(),
        "v1-profile-composition"
    );
    assert_eq!(
        ProfileId::parse_atomic("smoke+chaos")
            .expect_err("implicit + composition")
            .rule(),
        "v1-profile-composition"
    );
    assert_eq!(
        ProfileId::parse_atomic("standard,release")
            .expect_err("implicit , composition")
            .rule(),
        "v1-profile-composition"
    );
}

#[test]
fn durable_wire_codec_jsonl_pretty_equivalence_and_redaction_all_scopes() {
    let m = manifest();
    let secret = "SECRET_TOKEN_XYZ_9981";
    let oracle_ctx = OracleTcbContext {
        oracle_id: "oracle/mms-energy-v1".to_owned(),
        tcb_boundary: "fs-vmanifest+fs-blake3".to_owned(),
        tolerance_derivation: "1e-10 relative energy drift".to_owned(),
        replay_pointer: format!("frankensim replay --token={secret} --seed=42"),
        diagnostics: vec![format!("operator note carrying {secret} must redact")],
    };

    let attempt = AttemptReceipt {
        attempt_id: "attempt/1".to_owned(),
        job_id: "job/energy".to_owned(),
        journey: m.journey.clone(),
        requested_predicate: "claim/prove".to_owned(),
        phase: JourneyPhase::Execute,
        outcome: ReceiptOutcome {
            execution: ExecutionDisposition::Completed,
            predicate: RequestedPredicateOutcome::Satisfied,
        },
        parent_attempt: None,
        artifacts: vec![digest("artifact-1")],
    };
    let mut job_rec = job(ClaimAdjudication::Supported);
    job_rec.attempts = vec![attempt.digest().expect("attempt digest")];
    let op_rec = OperationReceipt::for_job(
        "operation/prove-1",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &job_rec,
    )
    .expect("operation receipt");
    let camp_rec = CampaignReceipt {
        campaign_id: "campaign/std-1".to_owned(),
        journey: m.journey.clone(),
        manifest_digest: m.digest().expect("manifest digest"),
        stratum: Stratum::Core,
        profile: ProfileId::Builtin(BuiltinProfile::Standard),
        selection_digest: digest("selection"),
        requested_predicate: "campaign/all-jobs-satisfied".to_owned(),
        phase: JourneyPhase::Report,
        outcome: ReceiptOutcome {
            execution: ExecutionDisposition::Completed,
            predicate: RequestedPredicateOutcome::Satisfied,
        },
        jobs: vec![job_rec.digest().expect("job digest")],
        science: job_rec.science.clone(),
        skips: Vec::new(),
    };

    let projections = [
        (
            JourneyProjectionRecord::from_operation(&op_rec, Some(&m), Some(oracle_ctx.clone()))
                .expect("op proj"),
            ReceiptScopeKind::Operation,
            Some(0u8),
        ),
        (
            JourneyProjectionRecord::from_attempt(&attempt, Some(&m), Some(oracle_ctx.clone()))
                .expect("attempt proj"),
            ReceiptScopeKind::Attempt,
            None,
        ),
        (
            JourneyProjectionRecord::from_job(&job_rec, Some(&m), Some(oracle_ctx.clone()))
                .expect("job proj"),
            ReceiptScopeKind::Job,
            None,
        ),
        (
            JourneyProjectionRecord::from_campaign(&camp_rec, Some(&m), Some(oracle_ctx))
                .expect("campaign proj"),
            ReceiptScopeKind::Campaign,
            None,
        ),
    ];

    for (rec, expected_scope, expected_code) in &projections {
        let jsonl = rec.render_jsonl(&[secret]).expect("render jsonl");
        let pretty = rec.render_pretty(&[secret]).expect("render pretty");

        assert!(!jsonl.contains(secret), "secret leaked in JSONL: {jsonl}");
        assert!(
            !pretty.contains(secret),
            "secret leaked in pretty: {pretty}"
        );
        assert!(jsonl.contains("[REDACTED]"));
        assert!(pretty.contains("[REDACTED]"));

        let parsed = verify_projection_integrity(rec, &[secret], &jsonl, &pretty)
            .expect("JSONL and pretty must parse to identical semantic record");
        assert_eq!(parsed.schema, JOURNEY_PROJECTION_SCHEMA);
        assert_eq!(
            parsed.projection_rule_version,
            JOURNEY_PROJECTION_RULE_VERSION
        );
        assert_eq!(parsed.scope, *expected_scope);
        assert_eq!(parsed.process_code, *expected_code);
    }

    // Hostile wire checks: divergence, tamper, non-operation process_code, oversize, bad schema.
    let op_jsonl = projections[0].0.render_jsonl(&[secret]).expect("jsonl");
    let op_pretty = projections[0].0.render_pretty(&[secret]).expect("pretty");
    let diverged_pretty = op_pretty.replace("process_code=0", "process_code=10");
    assert_eq!(
        verify_jsonl_pretty_equivalence(&op_jsonl, &diverged_pretty)
            .expect_err("divergence must refuse")
            .rule(),
        "journey-projection-divergence"
    );
    let tampered_digest = "0".repeat(64);
    let real_digest = projections[0].0.projection_digest(&[secret], true).to_hex();
    let tampered_jsonl = op_jsonl.replace(&real_digest, &tampered_digest);
    let tampered_pretty = op_pretty.replace(&real_digest, &tampered_digest);
    assert_eq!(
        verify_projection_integrity(
            &projections[0].0,
            &[secret],
            &tampered_jsonl,
            &tampered_pretty
        )
        .expect_err("tampered projection digest must refuse")
        .rule(),
        "journey-projection-tampered"
    );

    let job_jsonl = projections[2].0.render_jsonl(&[secret]).expect("job jsonl");
    let illegal_job_code = job_jsonl.replace("\"process_code\":null", "\"process_code\":0");
    assert_eq!(
        parse_jsonl_projection(&illegal_job_code)
            .expect_err("non-operation receipt cannot carry process_code")
            .rule(),
        "journey-wire-scope-code"
    );
    let bad_schema = op_jsonl.replace(JOURNEY_PROJECTION_SCHEMA, "wrong-schema-v99");
    assert_eq!(
        parse_jsonl_projection(&bad_schema)
            .expect_err("wrong schema must refuse")
            .rule(),
        "journey-wire-schema"
    );
    let oversized = "x".repeat(MAX_PROJECTION_WIRE_BYTES + 1);
    assert_eq!(
        parse_pretty_projection(&oversized)
            .expect_err("oversized payload must refuse")
            .rule(),
        "journey-wire-cap"
    );
}

#[test]
fn deleted_requested_predicate_and_all_ten_favorable_projection_mutations_killed() {
    // 1. Deleted requested predicate on JobReceipt refuses under production ALL mask.
    let mut deleted_pred_job = job(ClaimAdjudication::Supported);
    deleted_pred_job.requested_predicate = String::new();
    assert_eq!(
        deleted_pred_job
            .validate()
            .expect_err("deleted predicate")
            .rule(),
        "journey-id-bounds"
    );
    assert!(
        OperationReceipt::for_job(
            "operation/prove",
            OperationVerb::Prove,
            JourneyPhase::Verify,
            &deleted_pred_job,
        )
        .is_err()
    );
    let m_del = JourneyGuardMask {
        check_deleted_predicate_refusal: false,
        ..JourneyGuardMask::ALL
    };
    assert!(
        project_operation_for_job_with_mask(
            "operation/prove",
            OperationVerb::Prove,
            JourneyPhase::Verify,
            &deleted_pred_job,
            m_del,
        )
        .is_ok(),
        "mutation check_deleted_predicate_refusal=false must slip through"
    );

    // 2. check_five_explicits
    let mut no_units = manifest();
    no_units.explicits.units = "";
    assert!(validate_manifest_with_mask(&no_units, JourneyGuardMask::ALL).is_err());
    assert!(
        validate_manifest_with_mask(
            &no_units,
            JourneyGuardMask {
                check_five_explicits: false,
                ..JourneyGuardMask::ALL
            }
        )
        .is_ok()
    );

    // 3. check_outcome_consistency
    let bad_outcome = ReceiptOutcome {
        execution: ExecutionDisposition::TimedOutFinalized,
        predicate: RequestedPredicateOutcome::Satisfied,
    };
    assert!(validate_outcome_with_mask(bad_outcome, JourneyGuardMask::ALL).is_err());
    assert!(
        validate_outcome_with_mask(
            bad_outcome,
            JourneyGuardMask {
                check_outcome_consistency: false,
                ..JourneyGuardMask::ALL
            }
        )
        .is_ok()
    );

    // 4. check_promotion_conjunction
    let mut corrupt_promote = science(ClaimAdjudication::Supported);
    corrupt_promote.integrity = EvidenceIntegrity::Failed;
    corrupt_promote.promotion = PromotionEffect::Promote;
    assert!(validate_science_with_mask(&corrupt_promote, JourneyGuardMask::ALL).is_err());
    assert!(
        validate_science_with_mask(
            &corrupt_promote,
            JourneyGuardMask {
                check_promotion_conjunction: false,
                ..JourneyGuardMask::ALL
            }
        )
        .is_ok()
    );

    // 5. check_integrity_precedence
    let mut corrupt_job = job(ClaimAdjudication::Supported);
    corrupt_job.science.integrity = EvidenceIntegrity::Failed;
    corrupt_job.science.promotion = PromotionEffect::Block;
    let strict_corrupt = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &corrupt_job,
        JourneyGuardMask::ALL,
    )
    .expect("strict corrupt");
    assert_eq!(
        strict_corrupt.process_code(),
        ProcessCode::IntegrityOrSecurityFailure
    );
    let mut_corrupt = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &corrupt_job,
        JourneyGuardMask {
            check_integrity_precedence: false,
            ..JourneyGuardMask::ALL
        },
    )
    .expect("mutated corrupt");
    assert_eq!(mut_corrupt.process_code(), ProcessCode::Satisfied);

    // 6. check_timeout_vs_budget_separation
    let mut budget_job = job(ClaimAdjudication::Pending);
    budget_job.outcome = ReceiptOutcome {
        execution: ExecutionDisposition::BudgetExhaustedFinalized,
        predicate: RequestedPredicateOutcome::BudgetExhaustedFinalized,
    };
    let strict_budget = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &budget_job,
        JourneyGuardMask::ALL,
    )
    .expect("strict budget");
    assert_eq!(
        strict_budget.process_code(),
        ProcessCode::BudgetExhaustedFinalized
    );
    let mut_budget = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &budget_job,
        JourneyGuardMask {
            check_timeout_vs_budget_separation: false,
            ..JourneyGuardMask::ALL
        },
    )
    .expect("mutated budget");
    assert_eq!(mut_budget.process_code(), ProcessCode::TimeoutFinalized);

    // 7. check_prove_refutation_unsatisfied
    let refuted_job = job(ClaimAdjudication::Refuted);
    let strict_ref = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &refuted_job,
        JourneyGuardMask::ALL,
    )
    .expect("strict refuted");
    assert_eq!(strict_ref.process_code(), ProcessCode::Unsatisfied);
    let mut_ref = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &refuted_job,
        JourneyGuardMask {
            check_prove_refutation_unsatisfied: false,
            ..JourneyGuardMask::ALL
        },
    )
    .expect("mutated refuted");
    assert_eq!(mut_ref.process_code(), ProcessCode::Satisfied);

    // 8. check_unsupported_derivation
    let mut outside_job = job(ClaimAdjudication::Supported);
    outside_job.science.domain = DomainApplicability::OutsideDomain;
    outside_job.science.promotion = PromotionEffect::Block;
    let strict_unsup = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &outside_job,
        JourneyGuardMask::ALL,
    )
    .expect("strict unsupported");
    assert_eq!(strict_unsup.process_code(), ProcessCode::Unsupported);
    let mut_unsup = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &outside_job,
        JourneyGuardMask {
            check_unsupported_derivation: false,
            ..JourneyGuardMask::ALL
        },
    )
    .expect("mutated unsupported");
    assert_eq!(mut_unsup.process_code(), ProcessCode::Satisfied);

    // 9. check_completeness_required_for_truth
    let mut partial_job = job(ClaimAdjudication::Supported);
    partial_job.science.completeness = EvidenceCompleteness::Partial;
    partial_job.science.promotion = PromotionEffect::Hold;
    let strict_part = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &partial_job,
        JourneyGuardMask::ALL,
    )
    .expect("strict partial");
    assert_eq!(
        strict_part.process_code(),
        ProcessCode::IndeterminateOrIncomplete
    );
    let mut_part = project_operation_for_job_with_mask(
        "operation/prove",
        OperationVerb::Prove,
        JourneyPhase::Verify,
        &partial_job,
        JourneyGuardMask {
            check_completeness_required_for_truth: false,
            ..JourneyGuardMask::ALL
        },
    )
    .expect("mutated partial");
    assert_eq!(mut_part.process_code(), ProcessCode::Satisfied);

    // 10. check_secret_redaction
    let sec = "MUTATION_SECRET_4455";
    let proj = JourneyProjectionRecord::from_operation(
        &strict_part,
        None,
        Some(OracleTcbContext {
            oracle_id: "oracle/v1".to_owned(),
            tcb_boundary: "tcb".to_owned(),
            tolerance_derivation: "tol".to_owned(),
            replay_pointer: format!("replay {sec}"),
            diagnostics: Vec::new(),
        }),
    )
    .expect("proj");
    assert!(!proj.render_jsonl(&[sec]).expect("redacted").contains(sec));
    assert!(
        proj.render_jsonl_with_mask(
            &[sec],
            JourneyGuardMask {
                check_secret_redaction: false,
                ..JourneyGuardMask::ALL
            }
        )
        .expect("unredacted")
        .contains(sec)
    );
}
