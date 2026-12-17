//! Privacy-policy conformance tests for disclosure, correlation, licensing,
//! export control, retention, and promotion decisions.

use fs_obs::privacy::{
    CorrelationDisclosure, CorrelationPolicy, Disclosure, ExportRealm, ExternalCorrelationMethod,
    ExternalCorrelationToken, FieldPolicy, LabeledField, LicenseRealm, RetentionClass,
    RetentionDisposition, Sensitivity, ShareAudience, ShareBlock, ShareError, ShareRequest,
    evaluate_share,
};
use fs_obs::{EvidenceCompleteness, EvidenceIntegrity, OperationalSupport, PromotionEffect};

fn policy(sensitivity: Sensitivity) -> FieldPolicy {
    FieldPolicy {
        sensitivity,
        license: LicenseRealm::Redistributable,
        export: ExportRealm::Unrestricted,
        retention: RetentionClass::Permanent,
    }
}

fn field(path: &str, value: &[u8], sensitivity: Sensitivity, required: bool) -> LabeledField {
    LabeledField::new(path, value, policy(sensitivity), required).expect("valid labeled field")
}

fn request(audience: ShareAudience) -> ShareRequest {
    ShareRequest::new(audience, 100, 64, 64 * 1_024).expect("bounded share request")
}

fn disclosed_bytes(disclosure: &Disclosure) -> Option<&[u8]> {
    match disclosure {
        Disclosure::Plain(bytes) => Some(bytes),
        Disclosure::Redacted { .. } | Disclosure::Omitted { .. } => None,
    }
}

#[test]
fn constructors_reject_unbounded_and_ambiguous_policy_state() {
    assert!(ShareRequest::new(ShareAudience::Public, 0, 0, 1).is_err());
    assert!(ShareRequest::new(ShareAudience::Public, 0, 1, 0).is_err());
    assert!(LabeledField::new("", b"value".to_vec(), policy(Sensitivity::Public), false).is_err());
    assert!(
        LabeledField::new(
            "field",
            b"value".to_vec(),
            FieldPolicy {
                sensitivity: Sensitivity::Public,
                license: LicenseRealm::Restricted("bad\nrealm".into()),
                export: ExportRealm::Unrestricted,
                retention: RetentionClass::Permanent,
            },
            false,
        )
        .is_err()
    );
    assert!(
        ExternalCorrelationToken::new(
            ExternalCorrelationMethod::Keyed {
                key_id: "key-1".into(),
            },
            "not hex",
        )
        .is_err()
    );
}

#[test]
fn public_manifest_never_contains_internal_personal_secret_or_credential_bytes() {
    let raw_internal = b"internal-host";
    let raw_personal = b"person@example.test";
    let raw_secret = b"launch-code";
    let raw_credential = b"Bearer top-secret-token";
    let manifest = evaluate_share(
        vec![
            field("a.public", b"publishable", Sensitivity::Public, false),
            field("b.internal", raw_internal, Sensitivity::Internal, false),
            field("c.personal", raw_personal, Sensitivity::PersonalData, true),
            field("d.secret", raw_secret, Sensitivity::Secret, true),
            field(
                "e.credential",
                raw_credential,
                Sensitivity::Credential,
                true,
            ),
        ],
        &request(ShareAudience::Public),
    )
    .expect("fixed-marker redaction is safe");

    assert_eq!(
        disclosed_bytes(&manifest.entries[0].disclosure),
        Some(b"publishable".as_slice())
    );
    let protected: [&[u8]; 4] = [
        raw_internal.as_slice(),
        raw_personal.as_slice(),
        raw_secret.as_slice(),
        raw_credential.as_slice(),
    ];
    for (entry, raw) in manifest.entries[1..].iter().zip(protected) {
        assert!(disclosed_bytes(&entry.disclosure).is_none());
        let Disclosure::Redacted {
            marker,
            correlation,
            ..
        } = &entry.disclosure
        else {
            panic!("sensitive field must retain a redaction row");
        };
        assert!(
            !marker
                .as_bytes()
                .windows(raw.len())
                .any(|window| window == raw)
        );
        assert!(correlation.is_none());
    }
    assert_eq!(manifest.completeness, EvidenceCompleteness::Incomplete);
    assert_eq!(manifest.integrity, EvidenceIntegrity::Intact);
    assert_eq!(manifest.promotion, PromotionEffect::Demoted);
    assert_eq!(manifest.support, OperationalSupport::Degraded);
}

#[test]
fn credentials_are_redacted_even_for_privileged_local_replay() {
    let local = request(ShareAudience::Local)
        .with_privilege(true)
        .with_personal_data(true)
        .with_secrets(true);
    let manifest = evaluate_share(
        vec![
            field("personal", b"name", Sensitivity::PersonalData, false),
            field("secret", b"configuration", Sensitivity::Secret, false),
            field("credential", b"api-key", Sensitivity::Credential, true),
        ],
        &local,
    )
    .expect("privileged local projection");
    assert_eq!(
        manifest
            .entries
            .iter()
            .map(|entry| entry.path.as_str())
            .collect::<Vec<_>>(),
        ["credential", "personal", "secret"],
        "share entries remain in deterministic path order",
    );
    assert!(matches!(
        &manifest.entries[0].disclosure,
        Disclosure::Redacted {
            reason: ShareBlock::Credential,
            ..
        }
    ));
    assert!(matches!(
        &manifest.entries[1].disclosure,
        Disclosure::Plain(_)
    ));
    assert!(matches!(
        &manifest.entries[2].disclosure,
        Disclosure::Plain(_)
    ));
    assert_eq!(manifest.completeness, EvidenceCompleteness::Incomplete);
}

#[test]
fn dictionary_testable_correlation_is_refused_for_personal_and_secret_data() {
    let personal = vec![field(
        "user.email",
        b"small-dictionary@example.test",
        Sensitivity::PersonalData,
        false,
    )];
    let error = evaluate_share(
        personal,
        &request(ShareAudience::Public).with_correlation(CorrelationPolicy::UnsaltedPublic),
    )
    .expect_err("unsalted PII correlation must refuse");
    assert!(matches!(
        &error,
        ShareError::UnsafeCorrelation {
            sensitivity: Sensitivity::PersonalData,
            method: "unsalted",
            ..
        }
    ));
    assert_eq!(
        error.to_string(),
        "privacy policy rejects correlation method unsalted for personal_data field \"user.email\""
    );

    let salted = ExternalCorrelationToken::new(
        ExternalCorrelationMethod::Salted {
            salt_id: "public-salt".into(),
        },
        "0123456789abcdef0123456789abcdef",
    )
    .expect("fixture token");
    let error = evaluate_share(
        vec![field("secret", b"one-of-four", Sensitivity::Secret, false)],
        &request(ShareAudience::Public).with_correlation(CorrelationPolicy::External(salted)),
    )
    .expect_err("salted low-entropy secret correlation must refuse");
    assert!(matches!(
        &error,
        ShareError::UnsafeCorrelation {
            sensitivity: Sensitivity::Secret,
            method: "salted_dictionary_testable",
            ..
        }
    ));
    assert_eq!(
        error.to_string(),
        "privacy policy rejects correlation method salted_dictionary_testable for secret field \"secret\""
    );
}

#[test]
fn keyed_credential_correlation_is_refused_with_actionable_diagnostics() {
    let keyed = ExternalCorrelationToken::new(
        ExternalCorrelationMethod::Keyed {
            key_id: "privacy-hmac-v3".into(),
        },
        "fedcba9876543210fedcba9876543210",
    )
    .expect("fixture keyed token");
    let error = evaluate_share(
        vec![field(
            "auth.bearer",
            b"opaque-credential",
            Sensitivity::Credential,
            false,
        )],
        &request(ShareAudience::Local).with_correlation(CorrelationPolicy::External(keyed)),
    )
    .expect_err("credentials must never gain a correlation token");
    assert!(matches!(
        &error,
        ShareError::UnsafeCorrelation {
            path,
            sensitivity: Sensitivity::Credential,
            method: "credential_correlation",
        } if path == "auth.bearer"
    ));
    assert_eq!(
        error.to_string(),
        "privacy policy rejects correlation method credential_correlation for credential field \"auth.bearer\""
    );
}

#[test]
fn keyed_external_token_can_correlate_redacted_personal_data() {
    let keyed = ExternalCorrelationToken::new(
        ExternalCorrelationMethod::Keyed {
            key_id: "privacy-hmac-v3".into(),
        },
        "fedcba9876543210fedcba9876543210",
    )
    .expect("fixture keyed token");
    let manifest = evaluate_share(
        vec![field(
            "user.id",
            b"alice-123",
            Sensitivity::PersonalData,
            false,
        )],
        &request(ShareAudience::Public).with_correlation(CorrelationPolicy::External(keyed)),
    )
    .expect("keyed PII projection");
    assert!(matches!(
        &manifest.entries[0].disclosure,
        Disclosure::Redacted {
            correlation: Some(CorrelationDisclosure::ExternalKeyed { key_id, token }),
            ..
        } if key_id == "privacy-hmac-v3"
            && token == "fedcba9876543210fedcba9876543210"
    ));
}

#[test]
fn restricted_license_and_export_realms_fail_closed() {
    let restricted = LabeledField::new(
        "standard.excerpt",
        b"protected standard text".to_vec(),
        FieldPolicy {
            sensitivity: Sensitivity::Public,
            license: LicenseRealm::Restricted("std-license-2026".into()),
            export: ExportRealm::Controlled("ear99-review".into()),
            retention: RetentionClass::Permanent,
        },
        true,
    )
    .expect("valid restricted field");

    let public = request(ShareAudience::Public)
        .with_license_realms(["std-license-2026".to_string()])
        .expect("valid entitlement")
        .with_export_authorizations(["ear99-review".to_string()])
        .expect("valid export capability");
    let manifest = evaluate_share(vec![restricted.clone()], &public)
        .expect("public restriction is an explicit manifest row");
    assert!(matches!(
        &manifest.entries[0].disclosure,
        Disclosure::Omitted {
            reason: ShareBlock::License
        }
    ));
    assert_eq!(manifest.support, OperationalSupport::Unsupported);

    let organization = request(ShareAudience::Organization)
        .with_license_realms(["std-license-2026".to_string()])
        .expect("valid entitlement");
    let manifest = evaluate_share(vec![restricted.clone()], &organization)
        .expect("missing export authorization becomes an explicit omission");
    assert!(matches!(
        &manifest.entries[0].disclosure,
        Disclosure::Omitted {
            reason: ShareBlock::Export
        }
    ));

    let admitted = organization
        .with_export_authorizations(["ear99-review".to_string()])
        .expect("valid export capability");
    let manifest = evaluate_share(vec![restricted], &admitted).expect("authorized org share");
    assert!(matches!(
        &manifest.entries[0].disclosure,
        Disclosure::Plain(_)
    ));
}

#[test]
fn expiry_and_legal_hold_are_orthogonal_to_share_authority() {
    let expired = LabeledField::new(
        "expired",
        b"old".to_vec(),
        FieldPolicy {
            retention: RetentionClass::Until(99),
            ..policy(Sensitivity::Public)
        },
        true,
    )
    .expect("expired fixture");
    let held = LabeledField::new(
        "held",
        b"preserve".to_vec(),
        FieldPolicy {
            retention: RetentionClass::LegalHold("matter-42".into()),
            ..policy(Sensitivity::Public)
        },
        false,
    )
    .expect("hold fixture");
    let manifest = evaluate_share(vec![held, expired], &request(ShareAudience::Public))
        .expect("retention projection");
    assert_eq!(manifest.entries[0].path, "expired");
    assert!(matches!(
        &manifest.entries[0].disclosure,
        Disclosure::Omitted {
            reason: ShareBlock::Expired
        }
    ));
    assert_eq!(manifest.entries[0].retention, RetentionDisposition::Expired);
    assert_eq!(
        manifest.entries[1].retention,
        RetentionDisposition::LegalHold("matter-42".into())
    );
    assert!(matches!(
        &manifest.entries[1].disclosure,
        Disclosure::Plain(_)
    ));
}

#[test]
fn output_order_and_binary_handling_are_deterministic() {
    let binary = [0, 0xff, b'\n', b'\r', b'"', b'\\'];
    let fields = vec![
        field("z.last", &binary, Sensitivity::Public, false),
        field("a.first", b"first", Sensitivity::Public, false),
    ];
    let left = evaluate_share(fields.clone(), &request(ShareAudience::Public))
        .expect("first deterministic projection");
    let right = evaluate_share(
        fields.into_iter().rev().collect(),
        &request(ShareAudience::Public),
    )
    .expect("reordered deterministic projection");
    assert_eq!(left, right);
    assert_eq!(left.entries[0].path, "a.first");
    assert_eq!(
        disclosed_bytes(&left.entries[1].disclosure),
        Some(binary.as_slice())
    );
}

#[test]
fn duplicate_paths_and_input_budgets_refuse_before_disclosure() {
    let duplicate = vec![
        field("same", b"one", Sensitivity::Public, false),
        field("same", b"two", Sensitivity::Public, false),
    ];
    assert!(matches!(
        evaluate_share(duplicate, &request(ShareAudience::Public)),
        Err(ShareError::DuplicatePath { .. })
    ));

    let small = ShareRequest::new(ShareAudience::Public, 0, 1, 3).expect("small bound");
    assert!(matches!(
        evaluate_share(
            vec![field("large", b"four", Sensitivity::Public, false)],
            &small,
        ),
        Err(ShareError::BudgetExceeded {
            field: "input_bytes",
            ..
        })
    ));
}

#[test]
fn privilege_downgrade_changes_projection_without_mutating_labels() {
    let fields = vec![field(
        "user",
        b"private-person",
        Sensitivity::PersonalData,
        true,
    )];
    let local = request(ShareAudience::Local)
        .with_privilege(true)
        .with_personal_data(true);
    let admitted = evaluate_share(fields.clone(), &local).expect("local privileged replay");
    assert!(matches!(
        &admitted.entries[0].disclosure,
        Disclosure::Plain(_)
    ));
    assert_eq!(admitted.completeness, EvidenceCompleteness::Complete);

    let downgraded = evaluate_share(fields, &request(ShareAudience::Public))
        .expect("public downgrade produces redacted replay");
    assert!(matches!(
        &downgraded.entries[0].disclosure,
        Disclosure::Redacted { .. }
    ));
    assert_eq!(downgraded.completeness, EvidenceCompleteness::Incomplete);
    assert_eq!(downgraded.promotion, PromotionEffect::Demoted);
}

// =========================================================================
// V.3.4 Pre-publication scanning, encoding-bypass resistance, expiry-vs-hold
// conflicts, human/JSONL parity, and mutation kills (i94v.7.3.4)
// =========================================================================

use fs_obs::privacy::{
    ArtifactInput, EncodingLayer, PrivacyCheckMask, PublicationScanDecision, PublicationScanError,
    ScanBudget, ScanFindingKind, evaluate_share_with_mask, parse_publication_receipt_jsonl,
    parse_publication_receipt_pretty, scan_for_publication, scan_for_publication_with_mask,
    verify_publication_receipt_parity,
};
use fs_obs::{
    ArtifactAction, CapabilityDecision, DomainApplicability, EpistemicGrade, Event, EventKind,
    ExecutionDisposition, LifecycleTransitionKind, PredicateOutcome, ReceiptScope,
    ScopedReceiptOutcome, Severity, fnv1a64,
};

fn default_budget() -> ScanBudget {
    ScanBudget::new(128, 64, 512 * 1024, 6, 128).expect("valid scan budget")
}

fn hex_hash(bytes: &[u8]) -> String {
    format!("{:016x}", fnv1a64(bytes))
}

fn make_event(seq: u64, kind: EventKind) -> Event {
    Event {
        session: "sess-v34".to_string(),
        scope: "study/op-1".to_string(),
        seq,
        severity: Severity::Info,
        kind,
        wall_ns: None,
    }
}

fn dummy_outcome(detail: &str) -> ScopedReceiptOutcome {
    ScopedReceiptOutcome {
        scope: ReceiptScope::Job,
        receipt: "abc123".to_string(),
        disposition: ExecutionDisposition::Completed,
        predicate: PredicateOutcome::Satisfied,
        evidence_methods: "analytic".to_string(),
        grade: EpistemicGrade::Verified,
        applicability: DomainApplicability::InDomain,
        support: OperationalSupport::Supported,
        completeness: EvidenceCompleteness::Complete,
        integrity: EvidenceIntegrity::Intact,
        promotion: PromotionEffect::Unchanged,
        detail: detail.to_string(),
    }
}

#[test]
fn export_controlled_material_is_refused_on_public_even_with_authorization_list() {
    let export_only = LabeledField::new(
        "mesh.export_controlled",
        b"itar-controlled-mesh-params".to_vec(),
        FieldPolicy {
            sensitivity: Sensitivity::Public,
            license: LicenseRealm::Redistributable,
            export: ExportRealm::Controlled("ear99-review".into()),
            retention: RetentionClass::Permanent,
        },
        true,
    )
    .expect("valid export-controlled field");

    let public_with_auth = request(ShareAudience::Public)
        .with_export_authorizations(["ear99-review".to_string()])
        .expect("valid export capability");
    let manifest = evaluate_share(vec![export_only.clone()], &public_with_auth)
        .expect("export refusal yields explicit omitted row");
    assert!(matches!(
        &manifest.entries[0].disclosure,
        Disclosure::Omitted {
            reason: ShareBlock::Export
        }
    ));
    assert_eq!(manifest.support, OperationalSupport::Unsupported);
    assert_eq!(manifest.completeness, EvidenceCompleteness::Incomplete);
    assert_eq!(manifest.promotion, PromotionEffect::Demoted);

    let org_with_auth = request(ShareAudience::Organization)
        .with_export_authorizations(["ear99-review".to_string()])
        .expect("valid export capability");
    let admitted = evaluate_share(vec![export_only], &org_with_auth).expect("org share admitted");
    assert!(matches!(
        &admitted.entries[0].disclosure,
        Disclosure::Plain(_)
    ));
    assert_eq!(admitted.support, OperationalSupport::Supported);
}

#[test]
fn expiry_and_legal_hold_conflict_preserves_local_custody_but_blocks_sharing() {
    let field_conflict = LabeledField::new(
        "evidence.contested",
        b"retained-under-hold".to_vec(),
        FieldPolicy {
            sensitivity: Sensitivity::Public,
            license: LicenseRealm::Redistributable,
            export: ExportRealm::Unrestricted,
            retention: RetentionClass::UntilWithLegalHold {
                deadline_ns: 100,
                hold_id: "matter-2026-99".to_string(),
            },
        },
        true,
    )
    .expect("valid conflict retention field");

    // Before expiry (`now_ns = 99`): preserved under legal hold, public disclosure permitted.
    let before = ShareRequest::new(ShareAudience::Public, 99, 16, 4096).expect("req");
    let manifest_before = evaluate_share(vec![field_conflict.clone()], &before).expect("before");
    assert_eq!(
        manifest_before.entries[0].retention,
        RetentionDisposition::LegalHold("matter-2026-99".to_string())
    );
    assert!(matches!(
        &manifest_before.entries[0].disclosure,
        Disclosure::Plain(_)
    ));
    assert_eq!(manifest_before.completeness, EvidenceCompleteness::Complete);

    // At/after expiry (`now_ns = 100`): local custody MUST stay held, sharing MUST be blocked!
    let at_expiry = ShareRequest::new(ShareAudience::Public, 100, 16, 4096).expect("req");
    let manifest_after = evaluate_share(vec![field_conflict], &at_expiry).expect("at expiry");
    assert_eq!(
        manifest_after.entries[0].retention,
        RetentionDisposition::ExpiredUnderLegalHold {
            hold_id: "matter-2026-99".to_string()
        }
    );
    assert!(matches!(
        &manifest_after.entries[0].disclosure,
        Disclosure::Omitted {
            reason: ShareBlock::ExpiredUnderLegalHold
        }
    ));
    assert_eq!(
        manifest_after.completeness,
        EvidenceCompleteness::Incomplete
    );
    assert_eq!(manifest_after.promotion, PromotionEffect::Demoted);
}

#[test]
fn seeded_secrets_detected_in_every_event_field_and_nested_artifact_without_echoing_raw_secret() {
    let raw_aws = "AKIAIOSFODNN7EXAMPLE";
    let raw_gh = "ghp_1234567890abcdef1234567890";
    let raw_pem =
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----";
    let raw_url = "https://svc_user:s3cr3tP4ss!@internal.example.test/repo.git";
    let raw_kv = "api_key=\"super_secret_key_987654\"";

    let events = vec![
        Event {
            session: format!("sess-{raw_aws}"),
            scope: "study/op-0".to_string(),
            seq: 1,
            severity: Severity::Info,
            kind: EventKind::Cancellation {
                reason: "clean".to_string(),
            },
            wall_ns: None,
        },
        make_event(
            2,
            EventKind::ConformanceCase {
                suite: "suite".to_string(),
                case: "case-1".to_string(),
                pass: true,
                detail: format!("leaked {raw_gh}"),
                seed: 1,
            },
        ),
        make_event(
            3,
            EventKind::DsrRun {
                run: "run-1".to_string(),
                outcome: dummy_outcome(&format!("token {raw_kv}")),
            },
        ),
        make_event(
            4,
            EventKind::Custom {
                name: "audit".to_string(),
                json: format!("{{\"url\":\"{raw_url}\"}}"),
            },
        ),
        make_event(
            5,
            EventKind::CapabilityDomainDecision {
                capability: "net".to_string(),
                domain: "fetch".to_string(),
                decision: CapabilityDecision::Refused,
                detail: "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9".to_string(),
            },
        ),
    ];

    let leaf_payload = raw_pem.as_bytes();
    let leaf_hash = hex_hash(leaf_payload);
    let mid_payload = b"intermediate clean metadata";
    let mid_hash = hex_hash(mid_payload);
    let root_payload = b"top level bundle index";
    let root_hash = hex_hash(root_payload);

    let nested_leaf = [ArtifactInput {
        artifact_id: "leaf-key.pem",
        declared_content_hash: Some(&leaf_hash),
        payload: leaf_payload,
        policy: policy(Sensitivity::Public),
        required_for_replay: false,
        nested_artifacts: &[],
    }];
    let nested_mid = [ArtifactInput {
        artifact_id: "mid-bundle",
        declared_content_hash: Some(&mid_hash),
        payload: mid_payload,
        policy: policy(Sensitivity::Public),
        required_for_replay: false,
        nested_artifacts: &nested_leaf,
    }];
    let artifacts = [ArtifactInput {
        artifact_id: "root-bundle",
        declared_content_hash: Some(&root_hash),
        payload: root_payload,
        policy: policy(Sensitivity::Public),
        required_for_replay: false,
        nested_artifacts: &nested_mid,
    }];

    // Even a privileged LOCAL request MUST refuse raw credentials in events/artifacts!
    let local_priv = request(ShareAudience::Local)
        .with_privilege(true)
        .with_personal_data(true)
        .with_secrets(true);
    let receipt = scan_for_publication(
        &events,
        &artifacts,
        Vec::new(),
        &local_priv,
        default_budget(),
    )
    .expect("scan completes and returns refused receipt");

    assert_eq!(receipt.decision, PublicationScanDecision::Refused);
    assert_eq!(receipt.promotion, PromotionEffect::Demoted);
    assert_eq!(receipt.artifacts_scanned, 3);
    assert!(
        receipt
            .findings
            .iter()
            .any(|f| f.location == "event[0].session" && f.rule_id == "cred.aws_access_key")
    );
    assert!(
        receipt
            .findings
            .iter()
            .any(|f| f.location == "event[1].detail" && f.rule_id == "cred.github_token")
    );
    assert!(
        receipt
            .findings
            .iter()
            .any(|f| f.location == "event[2].outcome.detail" && f.rule_id == "cred.kv_assignment")
    );
    assert!(
        receipt
            .findings
            .iter()
            .any(|f| f.location == "event[3].json" && f.rule_id == "cred.url_userinfo")
    );
    assert!(
        receipt.findings.iter().any(|f| {
            f.location == "event[4].detail" && f.rule_id == "cred.api_or_bearer_token"
        })
    );
    assert!(receipt.findings.iter().any(|f| {
        f.location == "artifact:root-bundle/mid-bundle/leaf-key.pem"
            && f.rule_id == "cred.pem_private_key"
    }));

    // CRITICAL: Raw secret material MUST NOT leak into findings!
    for f in &receipt.findings {
        for secret in [
            raw_aws,
            raw_gh,
            "MIIEowIBAAKCAQEA",
            "s3cr3tP4ss!",
            "super_secret_key_987654",
        ] {
            assert!(
                !f.detail.contains(secret) && !f.location.contains(secret),
                "finding leaked raw secret {secret:?}: {f:?}"
            );
        }
    }
}

#[test]
fn unicode_and_encoding_bypasses_are_detected_and_refused() {
    // 1. Zero-width space + bidi override inside AWS access key
    let zw_aws = "AK\u{200B}IA\u{202E}IOSFODNN7EXAMPLE";
    // 2. Fullwidth ASCII + Cyrillic homoglyph inside password assignment
    let fw_kv = "\u{FF50}\u{0430}\u{FF53}\u{FF53}\u{FF57}\u{FF4F}\u{FF52}\u{FF44}=topsecret999";
    // 3. URL percent-encoded GitHub PAT (`ghp_abcdef1234567890`)
    let pct_gh = "%67%68%70%5F%61%62%63%64%65%66%31%32%33%34%35%36%37%38%39%30";
    // 4. Base64-encoded `BEGIN PRIVATE KEY` (`QkVHSU4gUFJJVkFURSBLRVk=`)
    let b64_pem = "payload QkVHSU4gUFJJVkFURSBLRVk= end";
    // 5. Hex-encoded `AKIAIOSFODNN7EXAMPLE`
    let hex_aws = "414b4941494f53464f444e4e374558414d504c45";
    // 6. UTF-16LE encoded `AKIAIOSFODNN7EXAMPLE`
    let mut utf16le = Vec::new();
    for b in b"AKIAIOSFODNN7EXAMPLE" {
        utf16le.push(*b);
        utf16le.push(0);
    }
    // 7. UTF-16BE encoded `BEGIN PRIVATE KEY`
    let mut utf16be = Vec::new();
    for b in b"BEGIN PRIVATE KEY" {
        utf16be.push(0);
        utf16be.push(*b);
    }

    let cases: Vec<(&str, Vec<u8>, EncodingLayer)> = vec![
        (
            "zw_aws",
            zw_aws.as_bytes().to_vec(),
            EncodingLayer::UnicodeNormalized,
        ),
        (
            "fw_kv",
            fw_kv.as_bytes().to_vec(),
            EncodingLayer::UnicodeNormalized,
        ),
        (
            "pct_gh",
            pct_gh.as_bytes().to_vec(),
            EncodingLayer::PercentDecoded,
        ),
        (
            "b64_pem",
            b64_pem.as_bytes().to_vec(),
            EncodingLayer::Base64Decoded,
        ),
        (
            "hex_aws",
            hex_aws.as_bytes().to_vec(),
            EncodingLayer::HexDecoded,
        ),
        ("utf16le", utf16le, EncodingLayer::Utf16LeDecoded),
        ("utf16be", utf16be, EncodingLayer::Utf16BeDecoded),
    ];

    let req = request(ShareAudience::Public);
    for (name, bytes, expected_layer) in cases {
        let h = hex_hash(&bytes);
        let art = [ArtifactInput {
            artifact_id: name,
            declared_content_hash: Some(&h),
            payload: &bytes,
            policy: policy(Sensitivity::Public),
            required_for_replay: false,
            nested_artifacts: &[],
        }];
        let receipt = scan_for_publication(&[], &art, Vec::new(), &req, default_budget())
            .expect("evasion scan produces refused receipt");
        assert_eq!(
            receipt.decision,
            PublicationScanDecision::Refused,
            "evasion case {name} MUST be refused"
        );
        assert!(
            receipt.findings.iter().any(|f| {
                f.kind == ScanFindingKind::EncodingBypassDetected && f.layer == expected_layer
            }),
            "evasion case {name} expected EncodingBypassDetected at {expected_layer:?}, got {:?}",
            receipt.findings
        );
    }
}

#[test]
fn protected_standard_excerpts_and_licensed_local_vs_public_replay_and_wire_parity() {
    let standard_bytes = b"ISO/IEC 10303-21 Clause 7.4 Copyright ISO All Rights Reserved excerpt";
    let standard_hash = hex_hash(standard_bytes);
    let clean_bytes = b"converged residual = 1.2e-10";
    let clean_hash = hex_hash(clean_bytes);

    let events = vec![
        make_event(
            1,
            EventKind::ArtifactLifecycle {
                artifact: "std-fixture".to_string(),
                action: ArtifactAction::Verify,
                actor: "runner".to_string(),
                detail: "verified local standard fixture".to_string(),
            },
        ),
        make_event(
            2,
            EventKind::LifecycleTransition {
                entity: "job-7".to_string(),
                transition: LifecycleTransitionKind::Finalize,
                detail: "completed".to_string(),
            },
        ),
    ];

    // Properly labeled restricted standard fixture:
    // - Public replay omits the licensed fixture -> RedactedAndAdmitted, Unsupported, Incomplete, Intact, Demoted!
    // - Local replay discloses the fixture cleanly -> Admitted, Supported, Complete, Intact, Unchanged!
    let restricted_artifacts = [
        ArtifactInput {
            artifact_id: "std-fixture",
            declared_content_hash: Some(&standard_hash),
            payload: standard_bytes,
            policy: FieldPolicy {
                sensitivity: Sensitivity::Public,
                license: LicenseRealm::Restricted("iso-10303-2026".to_string()),
                export: ExportRealm::Unrestricted,
                retention: RetentionClass::Permanent,
            },
            required_for_replay: true,
            nested_artifacts: &[],
        },
        ArtifactInput {
            artifact_id: "summary.txt",
            declared_content_hash: Some(&clean_hash),
            payload: clean_bytes,
            policy: policy(Sensitivity::Public),
            required_for_replay: true,
            nested_artifacts: &[],
        },
    ];

    let public_receipt = scan_for_publication(
        &events,
        &restricted_artifacts,
        Vec::new(),
        &request(ShareAudience::Public),
        default_budget(),
    )
    .expect("public redacted replay");
    assert_eq!(
        public_receipt.decision,
        PublicationScanDecision::RedactedAndAdmitted
    );
    assert_eq!(public_receipt.support, OperationalSupport::Unsupported);
    assert_eq!(
        public_receipt.completeness,
        EvidenceCompleteness::Incomplete
    );
    assert_eq!(public_receipt.integrity, EvidenceIntegrity::Intact);
    assert_eq!(public_receipt.promotion, PromotionEffect::Demoted);
    assert!(
        !public_receipt.to_jsonl().contains("Clause 7.4"),
        "licensed standard excerpt must not appear in public JSONL"
    );
    verify_publication_receipt_parity(&public_receipt).expect("public JSONL/pretty parity");

    let local_receipt = scan_for_publication(
        &events,
        &restricted_artifacts,
        Vec::new(),
        &request(ShareAudience::Local),
        default_budget(),
    )
    .expect("local auditable replay");
    assert_eq!(local_receipt.decision, PublicationScanDecision::Admitted);
    assert_eq!(local_receipt.support, OperationalSupport::Supported);
    assert_eq!(local_receipt.completeness, EvidenceCompleteness::Complete);
    assert_eq!(local_receipt.integrity, EvidenceIntegrity::Intact);
    assert_eq!(local_receipt.promotion, PromotionEffect::Unchanged);
    verify_publication_receipt_parity(&local_receipt).expect("local JSONL/pretty parity");

    // Hostile mislabeled standard excerpt claiming Redistributable on Public -> REFUSED!
    let mislabeled = [ArtifactInput {
        artifact_id: "std-fixture",
        declared_content_hash: Some(&standard_hash),
        payload: standard_bytes,
        policy: policy(Sensitivity::Public),
        required_for_replay: true,
        nested_artifacts: &[],
    }];
    let refused = scan_for_publication(
        &events,
        &mislabeled,
        Vec::new(),
        &request(ShareAudience::Public),
        default_budget(),
    )
    .expect("mislabeled standard yields refused receipt");
    assert_eq!(refused.decision, PublicationScanDecision::Refused);
    assert!(
        refused
            .findings
            .iter()
            .any(|f| f.kind == ScanFindingKind::ProtectedStandardExcerpt)
    );
    verify_publication_receipt_parity(&refused).expect("refused JSONL/pretty parity");

    // Hostile tampered wire inputs MUST fail closed in both parsers.
    assert!(parse_publication_receipt_jsonl("{\"policy_version\":999}").is_err());
    assert!(
        parse_publication_receipt_jsonl(&format!("{}\nextra", public_receipt.to_jsonl())).is_err()
    );
    assert!(parse_publication_receipt_pretty("PUBLICATION_SCAN_RECEIPT v99\n").is_err());
    assert!(
        parse_publication_receipt_pretty(&format!("{}trailing\n", public_receipt.render_pretty()))
            .is_err()
    );
}

#[test]
fn tampered_artifact_and_missing_referenced_artifact_fail_closed_and_budget_caps_enforced() {
    // 1. Tampered artifact hash -> Compromised integrity + Refused
    let art_tampered = [ArtifactInput {
        artifact_id: "tampered.bin",
        declared_content_hash: Some("0000000000000000"),
        payload: b"actual bytes differ",
        policy: policy(Sensitivity::Public),
        required_for_replay: true,
        nested_artifacts: &[],
    }];
    let receipt = scan_for_publication(
        &[],
        &art_tampered,
        Vec::new(),
        &request(ShareAudience::Public),
        default_budget(),
    )
    .expect("tamper yields compromised refused receipt");
    assert_eq!(receipt.decision, PublicationScanDecision::Refused);
    assert_eq!(receipt.integrity, EvidenceIntegrity::Compromised);
    assert_eq!(receipt.promotion, PromotionEffect::Demoted);
    assert!(
        receipt
            .findings
            .iter()
            .any(|f| f.kind == ScanFindingKind::ArtifactHashMismatch)
    );

    // 2. Event references missing artifact -> Incomplete + Demoted + MissingReferencedArtifact
    let events = vec![make_event(
        1,
        EventKind::ImportReceipt {
            format: "step".to_string(),
            artifact: "missing-art-42".to_string(),
            accepted: true,
            detail: "ok".to_string(),
        },
    )];
    let missing_receipt = scan_for_publication(
        &events,
        &[],
        Vec::new(),
        &request(ShareAudience::Public),
        default_budget(),
    )
    .expect("missing reference yields incomplete receipt");
    assert_eq!(
        missing_receipt.decision,
        PublicationScanDecision::RedactedAndAdmitted
    );
    assert_eq!(
        missing_receipt.completeness,
        EvidenceCompleteness::Incomplete
    );
    assert_eq!(missing_receipt.integrity, EvidenceIntegrity::Intact);
    assert_eq!(missing_receipt.promotion, PromotionEffect::Demoted);
    assert!(
        missing_receipt
            .findings
            .iter()
            .any(|f| f.kind == ScanFindingKind::MissingReferencedArtifact)
    );

    // 3. Zero budget and nesting depth overflow fail closed.
    assert!(matches!(
        ScanBudget::new(0, 1, 1, 1, 1),
        Err(PublicationScanError::ZeroBound {
            field: "max_events"
        })
    ));
    let tight_depth = ScanBudget::new(8, 8, 4096, 1, 8).expect("depth 1");
    let child = [ArtifactInput {
        artifact_id: "child",
        declared_content_hash: None,
        payload: b"ok",
        policy: policy(Sensitivity::Public),
        required_for_replay: false,
        nested_artifacts: &[],
    }];
    let parent = [ArtifactInput {
        artifact_id: "parent",
        declared_content_hash: None,
        payload: b"ok",
        policy: policy(Sensitivity::Public),
        required_for_replay: false,
        nested_artifacts: &child,
    }];
    assert!(matches!(
        scan_for_publication(
            &[],
            &parent,
            Vec::new(),
            &request(ShareAudience::Public),
            tight_depth
        ),
        Err(PublicationScanError::BudgetExceeded {
            field: "nesting_depth",
            limit: 1,
            observed: 2
        })
    ));
}

#[test]
fn mutation_kills_for_every_privacy_guard() {
    let req_pub = request(ShareAudience::Public);

    // Guard 1: enforce_credentials
    let cred_field = vec![field(
        "auth",
        b"raw-secret-cred",
        Sensitivity::Credential,
        true,
    )];
    let real = evaluate_share_with_mask(cred_field.clone(), &req_pub, PrivacyCheckMask::ALL)
        .expect("real cred");
    let mutated = evaluate_share_with_mask(
        cred_field,
        &req_pub,
        PrivacyCheckMask {
            enforce_credentials: false,
            ..PrivacyCheckMask::ALL
        },
    )
    .expect("mutated cred");
    assert!(disclosed_bytes(&real.entries[0].disclosure).is_none());
    assert!(disclosed_bytes(&mutated.entries[0].disclosure).is_some());

    // Guard 2: enforce_license_and_export
    let exp_field = vec![
        LabeledField::new(
            "exp",
            b"controlled".to_vec(),
            FieldPolicy {
                export: ExportRealm::Controlled("ear99".into()),
                ..policy(Sensitivity::Public)
            },
            true,
        )
        .unwrap(),
    ];
    let real = evaluate_share_with_mask(exp_field.clone(), &req_pub, PrivacyCheckMask::ALL)
        .expect("real exp");
    let mutated = evaluate_share_with_mask(
        exp_field,
        &req_pub,
        PrivacyCheckMask {
            enforce_license_and_export: false,
            ..PrivacyCheckMask::ALL
        },
    )
    .expect("mutated exp");
    assert!(disclosed_bytes(&real.entries[0].disclosure).is_none());
    assert!(disclosed_bytes(&mutated.entries[0].disclosure).is_some());

    // Guard 3: enforce_retention_and_legal_hold
    let hold_field = vec![
        LabeledField::new(
            "expired_hold",
            b"old".to_vec(),
            FieldPolicy {
                retention: RetentionClass::UntilWithLegalHold {
                    deadline_ns: 50,
                    hold_id: "h-1".into(),
                },
                ..policy(Sensitivity::Public)
            },
            true,
        )
        .unwrap(),
    ];
    let real = evaluate_share_with_mask(hold_field.clone(), &req_pub, PrivacyCheckMask::ALL)
        .expect("real hold");
    let mutated = evaluate_share_with_mask(
        hold_field,
        &req_pub,
        PrivacyCheckMask {
            enforce_retention_and_legal_hold: false,
            ..PrivacyCheckMask::ALL
        },
    )
    .expect("mutated hold");
    assert!(disclosed_bytes(&real.entries[0].disclosure).is_none());
    assert!(disclosed_bytes(&mutated.entries[0].disclosure).is_some());

    // Guard 4: enforce_correlation_safety
    let pii_field = vec![field(
        "email",
        b"alice@example.test",
        Sensitivity::PersonalData,
        false,
    )];
    let unsalted_req = req_pub
        .clone()
        .with_correlation(CorrelationPolicy::UnsaltedPublic);
    assert!(
        evaluate_share_with_mask(pii_field.clone(), &unsalted_req, PrivacyCheckMask::ALL).is_err()
    );
    assert!(
        evaluate_share_with_mask(
            pii_field,
            &unsalted_req,
            PrivacyCheckMask {
                enforce_correlation_safety: false,
                ..PrivacyCheckMask::ALL
            }
        )
        .is_ok()
    );

    // Guard 5: enforce_content_scan
    let leak_event = vec![make_event(
        1,
        EventKind::Cancellation {
            reason: "AKIAIOSFODNN7EXAMPLE".to_string(),
        },
    )];
    let real_scan = scan_for_publication_with_mask(
        &leak_event,
        &[],
        Vec::new(),
        &req_pub,
        default_budget(),
        PrivacyCheckMask::ALL,
    )
    .unwrap();
    let mut_scan = scan_for_publication_with_mask(
        &leak_event,
        &[],
        Vec::new(),
        &req_pub,
        default_budget(),
        PrivacyCheckMask {
            enforce_content_scan: false,
            ..PrivacyCheckMask::ALL
        },
    )
    .unwrap();
    assert_eq!(real_scan.decision, PublicationScanDecision::Refused);
    assert_eq!(mut_scan.decision, PublicationScanDecision::Admitted);

    // Guard 6: enforce_encoding_bypass_scan
    let bypass_event = vec![make_event(
        1,
        EventKind::Cancellation {
            reason: "AK\u{200B}IAIOSFODNN7EXAMPLE".to_string(),
        },
    )];
    let real_bypass = scan_for_publication_with_mask(
        &bypass_event,
        &[],
        Vec::new(),
        &req_pub,
        default_budget(),
        PrivacyCheckMask::ALL,
    )
    .unwrap();
    let mut_bypass = scan_for_publication_with_mask(
        &bypass_event,
        &[],
        Vec::new(),
        &req_pub,
        default_budget(),
        PrivacyCheckMask {
            enforce_encoding_bypass_scan: false,
            ..PrivacyCheckMask::ALL
        },
    )
    .unwrap();
    assert_eq!(real_bypass.decision, PublicationScanDecision::Refused);
    assert_eq!(mut_bypass.decision, PublicationScanDecision::Admitted);

    // Guard 7: enforce_artifact_integrity
    let tampered = [ArtifactInput {
        artifact_id: "bad.bin",
        declared_content_hash: Some("0000000000000000"),
        payload: b"clean text",
        policy: policy(Sensitivity::Public),
        required_for_replay: false,
        nested_artifacts: &[],
    }];
    let real_int = scan_for_publication_with_mask(
        &[],
        &tampered,
        Vec::new(),
        &req_pub,
        default_budget(),
        PrivacyCheckMask::ALL,
    )
    .unwrap();
    let mut_int = scan_for_publication_with_mask(
        &[],
        &tampered,
        Vec::new(),
        &req_pub,
        default_budget(),
        PrivacyCheckMask {
            enforce_artifact_integrity: false,
            ..PrivacyCheckMask::ALL
        },
    )
    .unwrap();
    assert_eq!(real_int.integrity, EvidenceIntegrity::Compromised);
    assert_eq!(mut_int.integrity, EvidenceIntegrity::Intact);

    // Guard 8: enforce_replay_completeness_demotion
    let req_secret = vec![field("req_secret", b"hidden", Sensitivity::Secret, true)];
    let real_comp =
        evaluate_share_with_mask(req_secret.clone(), &req_pub, PrivacyCheckMask::ALL).unwrap();
    let mut_comp = evaluate_share_with_mask(
        req_secret,
        &req_pub,
        PrivacyCheckMask {
            enforce_replay_completeness_demotion: false,
            ..PrivacyCheckMask::ALL
        },
    )
    .unwrap();
    assert_eq!(real_comp.completeness, EvidenceCompleteness::Incomplete);
    assert_eq!(real_comp.promotion, PromotionEffect::Demoted);
    assert_eq!(mut_comp.completeness, EvidenceCompleteness::Complete);
    assert_eq!(mut_comp.promotion, PromotionEffect::Unchanged);
}
