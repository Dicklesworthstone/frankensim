//! G0 identity and refusal battery for resumable long-job request envelopes.

#[path = "long_job/migration.rs"]
mod migration;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_exec::CancelGate;
use fs_ledger::Ledger;
use fs_package::{
    ReceiptSchemaCatalog, ReceiptSchemaCatalogError, ReceiptSchemaDescriptor,
    ReceiptTransportProfile,
};
use fs_session::long_job::{
    LONG_JOB_REQUEST_IDENTITY_DOMAIN, LONG_JOB_REQUEST_IDENTITY_VERSION, LongJobBudget,
    LongJobKind, LongJobRequest, LongJobRequestError, ResumableModelIdentity,
};
use fs_session::{
    CapabilityToken, Charge, CoreLeaseBook, DurableGovernorNonce, Governor, IssuerIdentity,
    IssuerPolicy, PolicyDecision, SessionError, SessionGrant, SessionId, SessionOpenReceipt,
    SubmitOutcome, mint_grant,
};
use std::sync::Arc;

fn hash(byte: u8) -> ContentHash {
    ContentHash([byte; 32])
}

fn descriptor(
    family: &str,
    wire_schema_version: u32,
    owner_identity_domain: &str,
    transport: ReceiptTransportProfile,
    fingerprint: u8,
) -> ReceiptSchemaDescriptor {
    ReceiptSchemaDescriptor::try_new(
        family,
        wire_schema_version,
        wire_schema_version,
        owner_identity_domain,
        transport,
        hash(fingerprint),
    )
    .expect("valid descriptor fixture")
}

fn baseline_descriptor() -> ReceiptSchemaDescriptor {
    descriptor(
        "fs-ir:hybrid-machine-checkpoint",
        1,
        "org.frankensim.fs-ir.hybrid-machine-checkpoint.v1",
        ReceiptTransportProfile::CanonicalBytes {
            maximum_bytes: 1_048_576,
        },
        0x31,
    )
}

#[derive(Clone)]
struct RequestSpec {
    kind: LongJobKind,
    operator: String,
    core_nanoseconds: u64,
    memory_bytes: u64,
    wall_nanoseconds: u64,
    max_parallel_cores: u64,
    canonical_program_hash: ContentHash,
    model_family: String,
    model_version: u32,
    state_schema_version: u32,
    model_instance_hash: ContentHash,
    contract_hash: ContentHash,
    code_hash: ContentHash,
    resume_descriptor: ReceiptSchemaDescriptor,
    additional_descriptors: Vec<ReceiptSchemaDescriptor>,
}

fn baseline_spec() -> RequestSpec {
    RequestSpec {
        kind: LongJobKind::HybridMachine,
        operator: "machine.run".to_string(),
        core_nanoseconds: 12_000_000_000,
        memory_bytes: 8 * 1024 * 1024 * 1024,
        wall_nanoseconds: 7_000_000_000,
        max_parallel_cores: 4,
        canonical_program_hash: hash(0x41),
        model_family: "machine.hybrid".to_string(),
        model_version: 7,
        state_schema_version: 3,
        model_instance_hash: hash(0x42),
        contract_hash: hash(0x43),
        code_hash: hash(0x44),
        resume_descriptor: baseline_descriptor(),
        additional_descriptors: Vec::new(),
    }
}

fn build(spec: &RequestSpec) -> LongJobRequest {
    let mut descriptors = vec![spec.resume_descriptor.clone()];
    descriptors.extend(spec.additional_descriptors.clone());
    let catalog = ReceiptSchemaCatalog::try_new(descriptors).expect("catalog fixture");
    let model = ResumableModelIdentity::try_new(
        &spec.model_family,
        spec.model_version,
        spec.state_schema_version,
        spec.model_instance_hash,
        spec.contract_hash,
        spec.code_hash,
        &spec.resume_descriptor,
    )
    .expect("model fixture");
    LongJobRequest::try_new(
        spec.kind,
        &spec.operator,
        LongJobBudget::try_new(
            spec.core_nanoseconds,
            spec.memory_bytes,
            spec.wall_nanoseconds,
            spec.max_parallel_cores,
        )
        .expect("budget fixture"),
        spec.canonical_program_hash,
        model,
        &catalog.to_bytes(),
        catalog.content_hash(),
    )
    .expect("request fixture")
}

const PROGRAM: &str = "(machine.run pump)";
const ISSUED: i64 = 100;
const EXPIRES: i64 = 200;
const NOW: i64 = 150;
const NONCE: DurableGovernorNonce = DurableGovernorNonce::from_bytes([0x6a; 32]);

struct TestIssuer(IssuerIdentity);

impl IssuerPolicy for TestIssuer {
    fn issuer(&self) -> &IssuerIdentity {
        &self.0
    }

    fn revocation_generation(&self) -> u64 {
        0
    }

    fn evaluate(&self, _: &CapabilityToken, _: i64) -> PolicyDecision {
        PolicyDecision::Granted { expiry_ns: EXPIRES }
    }
}

fn live_spec() -> RequestSpec {
    RequestSpec {
        canonical_program_hash: hash_bytes(PROGRAM.as_bytes()),
        core_nanoseconds: 6_000_000_000,
        memory_bytes: 2 * 1024 * 1024,
        wall_nanoseconds: 4_000_000_000,
        max_parallel_cores: 2,
        ..baseline_spec()
    }
}

fn live_token() -> CapabilityToken {
    CapabilityToken {
        session: SessionId(17),
        ops: vec!["machine.*".to_owned()],
        core_s: 10.0,
        wall_s: 8.0,
        mem_bytes: 4 * 1024 * 1024,
        cores: 4,
        ledger_scope: "studies/long-job".to_owned(),
    }
}

fn durable_path(label: &str) -> String {
    std::env::temp_dir()
        .join(format!(
            "fs-session-long-job-{label}-{}.db",
            std::process::id()
        ))
        .to_string_lossy()
        .into_owned()
}

fn open_job_session(
    ledger: &Ledger,
    governor: &Governor,
    issuer: &TestIssuer,
    token: &CapabilityToken,
    gate: &Arc<CancelGate>,
) -> (SessionGrant, SessionOpenReceipt) {
    let grant = mint_grant(issuer, token, ISSUED).expect("policy grants this session");
    let open_id = governor
        .session_open_id(token.session, "open-long-job")
        .unwrap();
    let open = governor
        .open_session_granted_gated(open_id, &grant, issuer, Arc::clone(gate), NOW)
        .unwrap();
    governor
        .flush_scope_to_ledger(&open.flush_permit(), ledger)
        .unwrap();
    (grant, open)
}

#[test]
fn durable_long_job_binds_model_and_replays_without_executor_after_reopen() {
    let path = durable_path("replay");
    let ledger = Ledger::open(&path).unwrap();
    let governor = Governor::new_durable(&ledger, NONCE).unwrap();
    let issuer = TestIssuer(IssuerIdentity::new("long-job-test", "v1").unwrap());
    let gate = Arc::new(CancelGate::new_clock_free());
    let leases = CoreLeaseBook::new();
    let (grant, open) = open_job_session(&ledger, &governor, &issuer, &live_token(), &gate);
    let spec = live_spec();
    let job = build(&spec);
    let first = governor
        .submit_long_job_once_durable(
            &ledger,
            &job,
            "job-slot",
            PROGRAM,
            &grant,
            &issuer,
            &leases,
            NOW,
            |active_gate, budget| {
                assert!(std::ptr::eq(active_gate, gate.as_ref()));
                assert_eq!(budget, job.budget());
                assert_eq!(leases.active_cores(grant.session()), 2);
                Charge {
                    core_s: 2.0,
                    mem_peak_bytes: 4096,
                    wall_s: 1.0,
                }
            },
        )
        .unwrap();
    let SubmitOutcome::Executed { receipt, .. } = first else {
        panic!("fresh submission did not execute: {first:?}");
    };
    assert_eq!(leases.active_cores(grant.session()), 0);
    governor
        .flush_scope_to_ledger(&open.flush_permit(), &ledger)
        .unwrap();
    drop(governor);
    drop(ledger);

    let ledger = Ledger::open(&path).unwrap();
    let governor = Governor::new_durable(&ledger, NONCE).unwrap();
    let open_id = governor
        .session_open_id(grant.session(), "open-long-job")
        .unwrap();
    governor
        .recover_open(&ledger, open_id, grant.admitted_token(), Some(gate))
        .unwrap();
    let replayed = governor
        .submit_long_job_once_durable(
            &ledger,
            &job,
            "job-slot",
            PROGRAM,
            &grant,
            &issuer,
            &leases,
            NOW,
            |_, _| panic!("a durable replay must not invoke the executor"),
        )
        .unwrap();
    assert!(
        matches!(replayed, SubmitOutcome::Duplicate { receipt: replay, .. } if replay == receipt)
    );
    assert_eq!(
        governor.consumption(grant.session()).unwrap(),
        (2.0, 4096, 1.0, 0, 0)
    );

    let changed = build(&RequestSpec {
        model_version: spec.model_version + 1,
        ..spec
    });
    assert!(matches!(
        governor.submit_long_job_once_durable(
            &ledger,
            &changed,
            "job-slot",
            PROGRAM,
            &grant,
            &issuer,
            &leases,
            NOW,
            |_, _| unreachable!("mutated model must not execute"),
        ),
        Err(SessionError::MutationConflict { .. })
    ));
    let plain = governor
        .submission_request_id(grant.session(), "job-slot", PROGRAM)
        .unwrap();
    assert!(matches!(
        governor.submit_once_durable(&ledger, plain, PROGRAM, || unreachable!(
            "job payload is typed"
        )),
        Err(SessionError::MutationConflict { .. })
    ));
}

#[test]
fn long_job_admission_refuses_before_claim_or_work() {
    let ledger = Ledger::open(&durable_path("refusal")).unwrap();
    let governor = Governor::new_durable(&ledger, NONCE).unwrap();
    let issuer = TestIssuer(IssuerIdentity::new("long-job-test", "v1").unwrap());
    let gate = Arc::new(CancelGate::new_clock_free());
    let leases = CoreLeaseBook::new();
    let token = live_token();
    let (grant, _) = open_job_session(&ledger, &governor, &issuer, &token, &gate);
    let base = live_spec();
    let job = build(&base);
    let claims = ledger.table_count("session_claims").unwrap();
    let refusal = |request: &LongJobRequest, program: &str, grant: &SessionGrant, now| {
        governor.submit_long_job_once_durable(
            &ledger,
            request,
            "refused-slot",
            program,
            grant,
            &issuer,
            &leases,
            now,
            |_, _| unreachable!("refusal must precede executor invocation"),
        )
    };
    assert!(matches!(
        refusal(&job, "(machine.run altered)", &grant, NOW),
        Err(SessionError::Submission { what }) if what.contains("binds canonical program")
    ));
    assert!(matches!(
        refusal(&job, PROGRAM, &grant, EXPIRES),
        Err(SessionError::GrantExpired { .. })
    ));
    let foreign = mint_grant(
        &issuer,
        &CapabilityToken {
            ledger_scope: "studies/other".to_owned(),
            ..token
        },
        ISSUED,
    )
    .unwrap();
    assert!(matches!(
        refusal(&job, PROGRAM, &foreign, NOW),
        Err(SessionError::MutationAuthorityMismatch {
            kind: "long-job-grant",
            ..
        })
    ));
    let ungranted = build(&RequestSpec {
        operator: "theorem.check".to_owned(),
        ..base.clone()
    });
    assert!(matches!(
        refusal(&ungranted, PROGRAM, &grant, NOW),
        Err(SessionError::UngrantedVerb { .. })
    ));

    for (resource, spec) in [
        (
            "core-nanoseconds",
            RequestSpec {
                core_nanoseconds: 10_000_000_001,
                ..base.clone()
            },
        ),
        (
            "wall-nanoseconds",
            RequestSpec {
                wall_nanoseconds: 8_000_000_001,
                ..base.clone()
            },
        ),
        (
            "memory-bytes",
            RequestSpec {
                memory_bytes: 4 * 1024 * 1024 + 1,
                ..base.clone()
            },
        ),
        (
            "parallel-cores",
            RequestSpec {
                max_parallel_cores: 5,
                ..base
            },
        ),
    ] {
        assert!(matches!(
            refusal(&build(&spec), PROGRAM, &grant, NOW),
            Err(SessionError::LimitExceeded { resource: observed, .. }) if observed == resource
        ));
    }
    gate.request();
    assert!(matches!(
        refusal(&job, PROGRAM, &grant, NOW),
        Err(SessionError::SessionGateDraining { .. })
    ));
    assert_eq!(ledger.table_count("session_claims").unwrap(), claims);
    assert_eq!(
        governor.consumption(grant.session()).unwrap(),
        (0.0, 0, 0.0, 0, 0)
    );
    assert_eq!(leases.active_cores(grant.session()), 0);
}

#[test]
fn pending_long_job_reserves_budget_and_releases_unspent_capacity() {
    let ledger = Ledger::open(&durable_path("budget")).unwrap();
    let governor = Governor::new_durable(&ledger, NONCE).unwrap();
    let issuer = TestIssuer(IssuerIdentity::new("long-job-test", "v1").unwrap());
    let gate = Arc::new(CancelGate::new_clock_free());
    let leases = CoreLeaseBook::new();
    let (grant, _) = open_job_session(&ledger, &governor, &issuer, &live_token(), &gate);
    let base = live_spec();
    let outer = build(&base);
    let competing = build(&RequestSpec {
        core_nanoseconds: 8_000_000_000,
        ..base.clone()
    });
    let outcome = governor
        .submit_long_job_once_durable(
            &ledger,
            &outer,
            "outer",
            PROGRAM,
            &grant,
            &issuer,
            &leases,
            NOW,
            |_, _| {
                let refused = governor.submit_long_job_once_durable(
                    &ledger,
                    &competing,
                    "competing",
                    PROGRAM,
                    &grant,
                    &issuer,
                    &leases,
                    NOW,
                    |_, _| unreachable!("cannot overbook the active reservation"),
                );
                assert!(matches!(
                    refused,
                    Err(SessionError::LimitExceeded {
                        resource: "core-nanoseconds",
                        limit,
                        ..
                    }) if limit == usize::try_from(4_000_000_000_u64).unwrap_or(usize::MAX)
                ));
                Charge {
                    core_s: 2.0,
                    ..Charge::default()
                }
            },
        )
        .unwrap();
    assert!(matches!(outcome, SubmitOutcome::Executed { .. }));
    let too_much = build(&RequestSpec {
        core_nanoseconds: 8_000_000_001,
        ..base
    });
    assert!(matches!(
        governor.submit_long_job_once_durable(
            &ledger,
            &too_much,
            "competing",
            PROGRAM,
            &grant,
            &issuer,
            &leases,
            NOW,
            |_, _| unreachable!("the session already spent two core-seconds"),
        ),
        Err(SessionError::LimitExceeded {
            resource: "core-nanoseconds",
            limit,
            ..
        }) if limit == usize::try_from(8_000_000_000_u64).unwrap_or(usize::MAX)
    ));
    let failed = governor
        .submit_long_job_once_durable(
            &ledger,
            &competing,
            "panic-after-admission",
            PROGRAM,
            &grant,
            &issuer,
            &leases,
            NOW,
            |_, _| panic!("executor failure"),
        )
        .unwrap();
    assert!(matches!(failed, SubmitOutcome::Failed { .. }));
    assert_eq!(leases.active_cores(grant.session()), 0);
    let exact = governor
        .submit_long_job_once_durable(
            &ledger,
            &competing,
            "competing",
            PROGRAM,
            &grant,
            &issuer,
            &leases,
            NOW,
            |_, _| Charge::default(),
        )
        .unwrap();
    assert!(matches!(exact, SubmitOutcome::Executed { .. }));
    assert_eq!(leases.active_cores(grant.session()), 0);
}

fn append_u8(bytes: &mut Vec<u8>, value: u8) {
    bytes.push(value);
}

fn append_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn append_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn append_string(bytes: &mut Vec<u8>, value: &str) {
    append_u64(bytes, value.len() as u64);
    bytes.extend_from_slice(value.as_bytes());
}

fn append_hash(bytes: &mut Vec<u8>, value: ContentHash) {
    bytes.extend_from_slice(value.as_bytes());
}

fn independent_identity(request: &LongJobRequest) -> ContentHash {
    let mut fields = Vec::new();
    append_u8(&mut fields, 1);
    append_u8(
        &mut fields,
        match request.kind() {
            LongJobKind::HybridMachine => 1,
            LongJobKind::TheoremCheck => 2,
        },
    );
    append_u8(&mut fields, 2);
    append_string(&mut fields, request.operator());
    append_u8(&mut fields, 3);
    append_u64(&mut fields, request.budget().core_nanoseconds());
    append_u8(&mut fields, 4);
    append_u64(&mut fields, request.budget().memory_bytes());
    append_u8(&mut fields, 5);
    append_u64(&mut fields, request.budget().wall_nanoseconds());
    append_u8(&mut fields, 6);
    append_u64(&mut fields, request.budget().max_parallel_cores());
    append_u8(&mut fields, 7);
    append_hash(&mut fields, request.canonical_program_hash());
    append_u8(&mut fields, 8);
    append_string(&mut fields, request.model().family());
    append_u8(&mut fields, 9);
    append_u32(&mut fields, request.model().model_version());
    append_u8(&mut fields, 10);
    append_u32(&mut fields, request.model().state_schema_version());
    append_u8(&mut fields, 11);
    append_hash(&mut fields, request.model().model_instance_hash());
    append_u8(&mut fields, 12);
    append_hash(&mut fields, request.model().contract_hash());
    append_u8(&mut fields, 13);
    append_hash(&mut fields, request.model().code_hash());
    append_u8(&mut fields, 14);
    append_hash(&mut fields, request.receipt_catalog_hash());
    append_u8(&mut fields, 15);
    append_string(&mut fields, request.model().resume_schema().family_id());
    append_u8(&mut fields, 16);
    append_u32(
        &mut fields,
        request.model().resume_schema().wire_schema_version(),
    );
    append_u8(&mut fields, 17);
    append_hash(
        &mut fields,
        request.model().resume_schema().descriptor_hash(),
    );

    let mut preimage = Vec::with_capacity(4 + fields.len());
    preimage.extend_from_slice(&LONG_JOB_REQUEST_IDENTITY_VERSION.to_le_bytes());
    preimage.extend_from_slice(&fields);
    hash_domain(LONG_JOB_REQUEST_IDENTITY_DOMAIN, &preimage)
}

#[test]
fn long_job_request_identity_matches_independent_preimage() {
    let request = build(&baseline_spec());
    assert_eq!(request.content_hash(), independent_identity(&request));
    assert_eq!(request, build(&baseline_spec()));
    assert_eq!(request.kind(), LongJobKind::HybridMachine);
    assert_eq!(request.operator(), "machine.run");
    assert_eq!(request.model().family(), "machine.hybrid");
    assert_eq!(
        request.model().resume_schema().family_id(),
        "fs-ir:hybrid-machine-checkpoint"
    );
}

fn assert_moves(label: &str, spec: &RequestSpec, baseline: ContentHash) {
    let moved = build(spec).content_hash();
    assert_ne!(baseline, moved, "{label} must move request identity");
}

#[test]
fn long_job_kind_and_every_field_move_identity() {
    let baseline = build(&baseline_spec()).content_hash();

    let mut spec = baseline_spec();
    spec.kind = LongJobKind::TheoremCheck;
    assert_moves("job kind", &spec, baseline);

    let mut spec = baseline_spec();
    spec.operator = "theorem.run".to_string();
    assert_moves("operator bytes", &spec, baseline);
    let mut spec = baseline_spec();
    spec.operator = "machine.execute".to_string();
    assert_moves("operator byte count", &spec, baseline);

    let mut spec = baseline_spec();
    spec.core_nanoseconds += 1;
    assert_moves("core nanoseconds", &spec, baseline);
    let mut spec = baseline_spec();
    spec.memory_bytes += 1;
    assert_moves("memory bytes", &spec, baseline);
    let mut spec = baseline_spec();
    spec.wall_nanoseconds += 1;
    assert_moves("wall nanoseconds", &spec, baseline);
    let mut spec = baseline_spec();
    spec.max_parallel_cores += 1;
    assert_moves("parallel cores", &spec, baseline);

    let mut spec = baseline_spec();
    spec.canonical_program_hash = hash(0x51);
    assert_moves("program hash", &spec, baseline);

    let mut spec = baseline_spec();
    spec.model_family = "theorem.check".to_string();
    assert_moves("model family bytes", &spec, baseline);
    let mut spec = baseline_spec();
    spec.model_family = "machine.hybrid.extended".to_string();
    assert_moves("model family byte count", &spec, baseline);
    let mut spec = baseline_spec();
    spec.model_version += 1;
    assert_moves("model version", &spec, baseline);
    let mut spec = baseline_spec();
    spec.state_schema_version += 1;
    assert_moves("state schema version", &spec, baseline);
    let mut spec = baseline_spec();
    spec.model_instance_hash = hash(0x52);
    assert_moves("model instance", &spec, baseline);
    let mut spec = baseline_spec();
    spec.contract_hash = hash(0x53);
    assert_moves("contract", &spec, baseline);
    let mut spec = baseline_spec();
    spec.code_hash = hash(0x54);
    assert_moves("code", &spec, baseline);

    let mut spec = baseline_spec();
    spec.additional_descriptors.push(descriptor(
        "fs-ir:theorem-frontier",
        1,
        "org.frankensim.fs-ir.theorem-frontier.v1",
        ReceiptTransportProfile::CanonicalBytes {
            maximum_bytes: 2_097_152,
        },
        0x61,
    ));
    assert_moves("catalog hash", &spec, baseline);

    let mut spec = baseline_spec();
    spec.resume_descriptor = descriptor(
        "fs-ir:hybrid-machine-checkpoint-next",
        1,
        "org.frankensim.fs-ir.hybrid-machine-checkpoint-next.v1",
        ReceiptTransportProfile::CanonicalBytes {
            maximum_bytes: 1_048_576,
        },
        0x62,
    );
    assert_moves("resume family", &spec, baseline);

    let mut spec = baseline_spec();
    spec.resume_descriptor = descriptor(
        "fs-ir:hybrid-machine-checkpoint",
        2,
        "org.frankensim.fs-ir.hybrid-machine-checkpoint.v2",
        ReceiptTransportProfile::CanonicalBytes {
            maximum_bytes: 1_048_576,
        },
        0x63,
    );
    assert_moves("resume wire schema", &spec, baseline);

    let mut spec = baseline_spec();
    spec.resume_descriptor = descriptor(
        "fs-ir:hybrid-machine-checkpoint",
        1,
        "org.frankensim.fs-ir.hybrid-machine-checkpoint-alternate.v1",
        ReceiptTransportProfile::CanonicalBytes {
            maximum_bytes: 1_048_576,
        },
        0x64,
    );
    assert_moves("resume descriptor", &spec, baseline);
}

#[test]
fn long_job_request_refuses_invalid_numeric_and_name_domains() {
    for invalid in [
        LongJobBudget::try_new(0, 2, 3, 4),
        LongJobBudget::try_new(1, 0, 3, 4),
        LongJobBudget::try_new(1, 2, 0, 4),
        LongJobBudget::try_new(1, 2, 3, 0),
    ] {
        assert!(matches!(
            invalid,
            Err(LongJobRequestError::InvalidField { .. })
        ));
    }

    let resume = baseline_descriptor();
    for family in [
        "",
        "hybrid",
        "machine.*",
        ".machine",
        "Machine.hybrid",
        "machine..hybrid",
        "machine.unknown",
    ] {
        assert!(matches!(
            ResumableModelIdentity::try_new(family, 1, 1, hash(1), hash(2), hash(3), &resume,),
            Err(LongJobRequestError::InvalidField {
                field: "model-family",
                ..
            })
        ));
    }
    let oversized_family = format!("machine.{}", "x".repeat(129));
    assert!(matches!(
        ResumableModelIdentity::try_new(
            &oversized_family,
            1,
            1,
            hash(1),
            hash(2),
            hash(3),
            &resume,
        ),
        Err(LongJobRequestError::ResourceLimit {
            resource: "model-family",
            ..
        })
    ));

    for (model_version, state_schema_version, instance, contract, code) in [
        (0, 1, hash(1), hash(2), hash(3)),
        (1, 0, hash(1), hash(2), hash(3)),
        (1, 1, hash(0), hash(2), hash(3)),
        (1, 1, hash(1), hash(0), hash(3)),
        (1, 1, hash(1), hash(2), hash(0)),
    ] {
        assert!(matches!(
            ResumableModelIdentity::try_new(
                "machine.hybrid",
                model_version,
                state_schema_version,
                instance,
                contract,
                code,
                &resume,
            ),
            Err(LongJobRequestError::InvalidField { .. })
        ));
    }

    let catalog = ReceiptSchemaCatalog::try_new(vec![resume.clone()]).expect("catalog");
    let model =
        ResumableModelIdentity::try_new("machine.hybrid", 1, 1, hash(1), hash(2), hash(3), &resume)
            .expect("model");
    let budget = LongJobBudget::try_new(1, 2, 3, 4).expect("budget");
    for operator in ["", "machine.*", ".machine", "machine run"] {
        assert!(matches!(
            LongJobRequest::try_new(
                LongJobKind::HybridMachine,
                operator,
                budget,
                hash(4),
                model.clone(),
                &catalog.to_bytes(),
                catalog.content_hash(),
            ),
            Err(LongJobRequestError::InvalidField {
                field: "operator",
                ..
            })
        ));
    }
    let oversized_operator = "x".repeat(129);
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::HybridMachine,
            &oversized_operator,
            budget,
            hash(4),
            model.clone(),
            &catalog.to_bytes(),
            catalog.content_hash(),
        ),
        Err(LongJobRequestError::ResourceLimit {
            resource: "operator",
            ..
        })
    ));
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::HybridMachine,
            "machine.run",
            budget,
            hash(0),
            model.clone(),
            &catalog.to_bytes(),
            catalog.content_hash(),
        ),
        Err(LongJobRequestError::InvalidField {
            field: "canonical-program-hash",
            ..
        })
    ));
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::HybridMachine,
            "machine.run",
            budget,
            hash(4),
            model.clone(),
            &catalog.to_bytes(),
            hash(0),
        ),
        Err(LongJobRequestError::InvalidField {
            field: "receipt-catalog-hash",
            ..
        })
    ));
    let substituted_descriptor = descriptor(
        "fs-ir:theorem-frontier",
        1,
        "org.frankensim.fs-ir.theorem-frontier.v1",
        ReceiptTransportProfile::CanonicalBytes { maximum_bytes: 1 },
        0x75,
    );
    let substituted_catalog =
        ReceiptSchemaCatalog::try_new(vec![resume, substituted_descriptor]).expect("substitute");
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::HybridMachine,
            "machine.run",
            budget,
            hash(4),
            model,
            &substituted_catalog.to_bytes(),
            catalog.content_hash(),
        ),
        Err(LongJobRequestError::ReceiptCatalog {
            source: ReceiptSchemaCatalogError::ExternalIdentityMismatch { .. },
            ..
        })
    ));
}

#[test]
fn catalog_and_resume_schema_are_exactly_validated() {
    let cataloged = baseline_descriptor();
    let catalog = ReceiptSchemaCatalog::try_new(vec![cataloged.clone()]).expect("catalog");
    let budget = LongJobBudget::try_new(1, 2_000_000, 3, 4).expect("budget");

    let absent_family = descriptor(
        "fs-ir:absent-checkpoint-family",
        1,
        "org.frankensim.fs-ir.absent-checkpoint-family.v1",
        ReceiptTransportProfile::CanonicalBytes { maximum_bytes: 64 },
        0x71,
    );
    let absent_family_model = ResumableModelIdentity::try_new(
        "machine.hybrid",
        1,
        1,
        hash(1),
        hash(2),
        hash(3),
        &absent_family,
    )
    .expect("model");
    let expected_catalog_hash = catalog.content_hash();
    let expected_descriptor_hash = absent_family.content_hash();
    let error = LongJobRequest::try_new(
        LongJobKind::HybridMachine,
        "machine.run",
        budget,
        hash(4),
        absent_family_model,
        &catalog.to_bytes(),
        expected_catalog_hash,
    )
    .expect_err("absent family must refuse");
    let message = error.to_string();
    assert!(message.contains(&expected_catalog_hash.to_hex()));
    assert!(message.contains("model machine.hybrid state schema v1"));
    assert!(message.contains("resume row fs-ir:absent-checkpoint-family wire v1"));
    assert!(message.contains(&expected_descriptor_hash.to_hex()));
    assert!(matches!(
        error,
        LongJobRequestError::ReceiptCatalog {
            catalog_hash,
            ref model_family,
            state_schema_version: 1,
            ref resume_family,
            resume_wire_schema_version: 1,
            resume_descriptor_hash,
            source: ReceiptSchemaCatalogError::UnknownFamily { .. },
        } if catalog_hash == expected_catalog_hash
            && model_family == "machine.hybrid"
            && resume_family == "fs-ir:absent-checkpoint-family"
            && resume_descriptor_hash == expected_descriptor_hash
    ));

    let absent_version = descriptor(
        cataloged.family_id(),
        cataloged.wire_schema_version() + 1,
        "org.frankensim.fs-ir.hybrid-machine-checkpoint.v2",
        ReceiptTransportProfile::CanonicalBytes { maximum_bytes: 64 },
        0x72,
    );
    let absent_version_model = ResumableModelIdentity::try_new(
        "machine.hybrid",
        1,
        2,
        hash(1),
        hash(2),
        hash(3),
        &absent_version,
    )
    .expect("model");
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::HybridMachine,
            "machine.run",
            budget,
            hash(4),
            absent_version_model,
            &catalog.to_bytes(),
            catalog.content_hash(),
        ),
        Err(LongJobRequestError::ReceiptCatalog {
            source: ReceiptSchemaCatalogError::UnsupportedWireSchema { .. },
            ..
        })
    ));

    let mismatched = descriptor(
        cataloged.family_id(),
        cataloged.wire_schema_version(),
        "org.frankensim.fs-ir.hybrid-machine-checkpoint-alternate.v1",
        ReceiptTransportProfile::CanonicalBytes { maximum_bytes: 64 },
        0x73,
    );
    let mismatched_model = ResumableModelIdentity::try_new(
        "machine.hybrid",
        1,
        1,
        hash(1),
        hash(2),
        hash(3),
        &mismatched,
    )
    .expect("model");
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::HybridMachine,
            "machine.run",
            budget,
            hash(4),
            mismatched_model,
            &catalog.to_bytes(),
            catalog.content_hash(),
        ),
        Err(LongJobRequestError::ReceiptCatalog {
            source: ReceiptSchemaCatalogError::DescriptorMismatch { .. },
            ..
        })
    ));

    let digest_only = descriptor(
        "fs-ir:theorem-frontier",
        1,
        "org.frankensim.fs-ir.theorem-frontier.v1",
        ReceiptTransportProfile::DigestOnly,
        0x74,
    );
    let digest_catalog =
        ReceiptSchemaCatalog::try_new(vec![digest_only.clone()]).expect("digest catalog");
    let digest_model = ResumableModelIdentity::try_new(
        "theorem.check",
        1,
        1,
        hash(1),
        hash(2),
        hash(3),
        &digest_only,
    )
    .expect("model");
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::TheoremCheck,
            "theorem.check",
            budget,
            hash(4),
            digest_model,
            &digest_catalog.to_bytes(),
            digest_catalog.content_hash(),
        ),
        Err(LongJobRequestError::ResumeTransportUnavailable { .. })
    ));

    let bounded = descriptor(
        "fs-ir:bounded-frontier",
        1,
        "org.frankensim.fs-ir.bounded-frontier.v1",
        ReceiptTransportProfile::CanonicalBytes { maximum_bytes: 65 },
        0x76,
    );
    let bounded_catalog =
        ReceiptSchemaCatalog::try_new(vec![bounded.clone()]).expect("bounded catalog");
    let bounded_model =
        ResumableModelIdentity::try_new("theorem.check", 1, 1, hash(1), hash(2), hash(3), &bounded)
            .expect("bounded model");
    assert!(matches!(
        LongJobRequest::try_new(
            LongJobKind::TheoremCheck,
            "theorem.check",
            LongJobBudget::try_new(1, 64, 3, 4).expect("small memory"),
            hash(4),
            bounded_model.clone(),
            &bounded_catalog.to_bytes(),
            bounded_catalog.content_hash(),
        ),
        Err(LongJobRequestError::ResumeTransportExceedsMemoryBudget {
            maximum_bytes: 65,
            requested_memory_bytes: 64,
            ..
        })
    ));
    let theorem_request = LongJobRequest::try_new(
        LongJobKind::TheoremCheck,
        "theorem.check",
        LongJobBudget::try_new(1, 65, 3, 4).expect("boundary memory"),
        hash(4),
        bounded_model,
        &bounded_catalog.to_bytes(),
        bounded_catalog.content_hash(),
    )
    .expect("accepted theorem request");
    assert_eq!(theorem_request.kind(), LongJobKind::TheoremCheck);

    assert!(
        LongJobRequest::try_new(
            LongJobKind::HybridMachine,
            "machine.run",
            budget,
            hash(4),
            ResumableModelIdentity::try_new(
                "machine.hybrid",
                1,
                1,
                hash(1),
                hash(2),
                hash(3),
                &cataloged,
            )
            .expect("cataloged model"),
            &catalog.to_bytes(),
            catalog.content_hash(),
        )
        .is_ok()
    );
}
