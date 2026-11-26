//! KM7.6 (`frankensim-kdt-root-pgmp3.8.6`) integration tests:
//! - Decoupling of `PRESENCE_DECISION_IDENTITY_VERSION == 10` and
//!   `COVERAGE_DECISION_IDENTITY_VERSION == 10` from `FORMAT_VERSION == 9`.
//! - Full format-9 commercial kitchen `EvidencePackage` presence & coverage
//!   evaluation against `fs-crosswalk` v7 (`5` standards / `60` rows, including
//!   `Standard::FoodservicePreOperationalDesignScreen`).
//! - Deterministic v10 decision digest verification, stale-v9 transport refusal,
//!   and planted-negative missing-evidence / refuted-falsifier / tampered-package
//!   fail-closed checks.

use fs_crosswalk::{
    CROSSWALK_VERSION, PackageConcept, SUPPORTED_PACKAGE_FORMAT, Standard, crosswalk,
};
use fs_evidence::ValidityDomain;
use fs_package::coverage::{
    COVERAGE_DECISION_IDENTITY_DOMAIN, COVERAGE_DECISION_IDENTITY_VERSION,
    PRESENCE_DECISION_IDENTITY_DOMAIN, PRESENCE_DECISION_IDENTITY_VERSION,
};
use fs_package::{
    AnchoredSourceRequest, AnchoredSourceVerifier, Claim, ContentHash, CoverageStatus,
    EvidencePackage, FORMAT_VERSION, FalsifierRecord, FalsifierRequest, FalsifierVerifier,
    PackageCoverageReport, PackagePresenceReport, Provenance, SourceCertificateRequest,
    SourceCertificateVerifier, VerificationCapabilities, VerificationDecision, package_coverage,
    package_coverage_with, package_presence, package_presence_with, verified_package_coverage,
    verified_package_presence,
};

const CANONICAL_KITCHEN_DATASET_HASH: &str =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

struct KitchenSourceVerifier;
struct KitchenAnchorVerifier;
struct KitchenFalsifierVerifier;

fn test_policy(label: &str) -> ContentHash {
    fs_blake3::hash_domain("fs-package:test:km76:policy", label.as_bytes())
}

fn kitchen_source_hash(
    provenance: &Provenance,
    claim_index: usize,
    claim_id: &str,
    statement: &str,
    lo: f64,
    hi: f64,
    producer: &str,
) -> String {
    use core::fmt::Write as _;

    fn push_atom(out: &mut String, atom: &str) {
        use core::fmt::Write as _;
        let _ = write!(out, "{}:{atom}|", atom.len());
    }

    let mut subject = String::from("fs-package:test:km76:source-certificate-subject|");
    push_atom(&mut subject, &provenance.code_version);
    push_atom(&mut subject, &provenance.constellation_lock);
    let _ = write!(subject, "index:{claim_index}|");
    push_atom(&mut subject, claim_id);
    push_atom(&mut subject, statement);
    let _ = write!(subject, "lo:{}|hi:{}|", lo.to_bits(), hi.to_bits());
    push_atom(&mut subject, producer);
    fs_blake3::hash_domain(
        "fs-package:test:km76:source-certificate",
        subject.as_bytes(),
    )
    .to_hex()
}

impl SourceCertificateVerifier for KitchenSourceVerifier {
    fn verify(&self, request: &SourceCertificateRequest<'_>) -> VerificationDecision {
        let accepted = request.certificate_hash.to_hex()
            == kitchen_source_hash(
                request.package_provenance,
                request.claim_index,
                request.claim_id,
                request.statement,
                request.lo,
                request.hi,
                request.producer,
            );
        let policy = test_policy("kitchen-source-verifier");
        if accepted {
            VerificationDecision::accept(policy)
        } else {
            VerificationDecision::reject(policy)
        }
    }
}

impl AnchoredSourceVerifier for KitchenAnchorVerifier {
    fn verify(&self, request: &AnchoredSourceRequest<'_>) -> VerificationDecision {
        let accepted = request.content_hash.to_hex() == CANONICAL_KITCHEN_DATASET_HASH
            && !request.dataset_id.is_empty()
            && !request.regime.bounds().is_empty();
        let policy = test_policy("kitchen-anchor-verifier");
        if accepted {
            VerificationDecision::accept(policy)
        } else {
            VerificationDecision::reject(policy)
        }
    }
}

impl FalsifierVerifier for KitchenFalsifierVerifier {
    fn verify(&self, request: &FalsifierRequest<'_>) -> VerificationDecision {
        let policy = test_policy("kitchen-falsifier-verifier");
        if request.artifact_hash.to_hex() == CANONICAL_KITCHEN_DATASET_HASH {
            VerificationDecision::accept(policy)
        } else {
            VerificationDecision::reject(policy)
        }
    }
}

static KITCHEN_SOURCE_VERIFIER: KitchenSourceVerifier = KitchenSourceVerifier;
static KITCHEN_ANCHOR_VERIFIER: KitchenAnchorVerifier = KitchenAnchorVerifier;
static KITCHEN_FALSIFIER_VERIFIER: KitchenFalsifierVerifier = KitchenFalsifierVerifier;

fn kitchen_capabilities() -> VerificationCapabilities<'static> {
    VerificationCapabilities::deny_all()
        .with_source_certificates(&KITCHEN_SOURCE_VERIFIER)
        .with_anchored_sources(&KITCHEN_ANCHOR_VERIFIER)
        .with_falsifiers(&KITCHEN_FALSIFIER_VERIFIER)
}

fn kitchen_provenance() -> Provenance {
    Provenance::new("frankensim-kdt-v1", "constellation-lock-kdt-v1").with_source_manifest_identity(
        ContentHash::from_hex(CANONICAL_KITCHEN_DATASET_HASH)
            .expect("canonical 64-hex manifest hash"),
    )
}

fn build_kitchen_format_9_package() -> EvidencePackage {
    let prov = kitchen_provenance();
    let verified_id = "fryer-energy-balance";
    let verified_stmt = "oil vat conservation ledger first-law residual <= 1e-9 J";
    let verified_producer = "fs-system/conservation-ledger";
    let verified_claim = Claim::from_certificate(
        verified_id,
        verified_stmt,
        -1.0e-9,
        1.0e-9,
        verified_producer,
        kitchen_source_hash(
            &prov,
            0,
            verified_id,
            verified_stmt,
            -1.0e-9,
            1.0e-9,
            verified_producer,
        ),
    )
    .with_falsifier(FalsifierRecord {
        name: "ul197-high-limit-overtemp-probe".to_string(),
        attempts: 128,
        refuted: false,
        detail: "no violation above 450 F latching cutoff across oil load sweep".to_string(),
        artifact_hash: CANONICAL_KITCHEN_DATASET_HASH.to_string(),
    });

    let fryer_regime = ValidityDomain::unconstrained()
        .with("oil_temp_K", 435.0, 465.0)
        .with("hood_exhaust_m3_s", 0.35, 0.85);
    let validated_claim = Claim::anchored(
        "astm-f1361-heavy-load-efficiency",
        "PreOperationalDesignScreen heavy-load cooking energy efficiency against ASTM F1361 bench corpus",
        fryer_regime,
        "astm-f1361-open-vat-holdout-v1",
        CANONICAL_KITCHEN_DATASET_HASH,
    );

    let estimated_claim = Claim::estimated(
        "fda-3-501-14-cooling-conformal-screen",
        "PreOperationalDesignScreen conformal half-width for shallow-pan 135 F to 70 F cooling",
        "conformal-surrogate-screen",
        4.5,
    );

    EvidencePackage::new(prov)
        .with_claim(verified_claim)
        .with_claim(validated_claim)
        .with_claim(estimated_claim)
}

#[test]
fn format_9_is_preserved_while_crosswalk_is_v7_and_decision_identities_are_v10() {
    assert_eq!(FORMAT_VERSION, 9);
    assert_eq!(SUPPORTED_PACKAGE_FORMAT, 9);
    assert_eq!(CROSSWALK_VERSION, 7);
    assert_eq!(Standard::ALL.len(), 5);
    assert_eq!(crosswalk().len(), 60);

    assert_eq!(PRESENCE_DECISION_IDENTITY_VERSION, 10);
    assert_eq!(
        PRESENCE_DECISION_IDENTITY_DOMAIN,
        "fs-package:v10:presence-decision"
    );
    assert_eq!(COVERAGE_DECISION_IDENTITY_VERSION, 10);
    assert_eq!(
        COVERAGE_DECISION_IDENTITY_DOMAIN,
        "fs-package:v10:coverage-decision"
    );
}

#[test]
fn kitchen_format_9_package_evaluates_cleanly_across_v7_crosswalk_and_v10_identities() {
    let pkg = build_kitchen_format_9_package();
    let json = pkg.to_json().expect("format-9 kitchen package serializes");
    assert!(
        json.contains("\"format_version\":9"),
        "existing format_version=9 wire format must remain unchanged"
    );
    let roundtripped =
        EvidencePackage::from_json(&json).expect("format-9 kitchen package round-trips");
    assert_eq!(
        pkg.try_merkle_root().expect("orig root"),
        roundtripped.try_merkle_root().expect("rt root")
    );

    let caps = kitchen_capabilities();
    let presence = package_presence_with(&roundtripped, &caps);
    assert!(presence.validate_decision_hash());
    assert!(presence.receipt().is_some());
    assert_eq!(presence.rows().len(), 12);

    // Deterministic v10 presence digest & transport admission (admits v10, refuses stale v9).
    let presence_again = package_presence_with(&roundtripped, &caps);
    assert_eq!(presence.decision_hash(), presence_again.decision_hash());
    assert_eq!(
        PackagePresenceReport::admit_retained_decision_hash(
            PRESENCE_DECISION_IDENTITY_VERSION,
            presence.decision_hash().as_bytes(),
        ),
        Some(presence.decision_hash())
    );
    assert_eq!(
        PackagePresenceReport::admit_retained_decision_hash(9, presence.decision_hash().as_bytes()),
        None,
        "stale v9 presence digest transport must fail closed under v10"
    );
    assert_eq!(
        PackagePresenceReport::admit_retained_decision_hash(
            PRESENCE_DECISION_IDENTITY_VERSION,
            &presence.decision_hash().as_bytes()[..31],
        ),
        None,
        "truncated presence digest must fail closed"
    );

    // Evaluate across all 5 standards (60 total rows across the 5 coverage reports).
    let verified = roundtripped
        .clone()
        .into_verified_with(&caps)
        .expect("kitchen package verifies under test capabilities");
    assert_eq!(
        verified_package_presence(&verified).decision_hash(),
        presence.decision_hash()
    );

    let mut total_rows = 0_usize;
    for standard in Standard::ALL {
        let cov = package_coverage_with(&roundtripped, standard, &caps);
        assert!(cov.validate_decision_hash());
        assert_eq!(cov.standard(), standard);
        assert_eq!(cov.crosswalk_version(), 7);
        assert_eq!(cov.package_format(), 9);
        assert_eq!(cov.rows().len(), 12);
        assert_eq!(
            verified_package_coverage(&verified, standard).decision_hash(),
            cov.decision_hash()
        );
        total_rows += cov.rows().len();
    }
    assert_eq!(total_rows, 60);

    // Inspect FoodservicePreOperationalDesignScreen specifically.
    let food = package_coverage_with(
        &roundtripped,
        Standard::FoodservicePreOperationalDesignScreen,
        &caps,
    );
    assert_eq!(
        PackageCoverageReport::admit_retained_decision_hash(
            COVERAGE_DECISION_IDENTITY_VERSION,
            food.decision_hash().as_bytes(),
        ),
        Some(food.decision_hash())
    );
    assert_eq!(
        PackageCoverageReport::admit_retained_decision_hash(9, food.decision_hash().as_bytes()),
        None,
        "stale v9 coverage digest transport must fail closed under v10"
    );

    let status_of = |concept: PackageConcept| -> &CoverageStatus {
        &food
            .rows()
            .iter()
            .find(|(c, _, _)| *c == concept)
            .expect("concept row present")
            .1
    };

    for (concept, _status, why) in food.rows() {
        assert!(
            why.contains("PreOperationalDesignScreen"),
            "foodservice coverage row {concept:?} missing PreOperationalDesignScreen: {why}"
        );
        assert!(
            why.contains("NoRegulatoryCertification"),
            "foodservice coverage row {concept:?} missing NoRegulatoryCertification: {why}"
        );
        assert!(
            why.contains("package evidence:"),
            "foodservice coverage row {concept:?} missing package evidence rationale: {why}"
        );
    }

    for covered in [
        PackageConcept::VerifiedColor,
        PackageConcept::ValidatedColor,
        PackageConcept::EstimatedColor,
        PackageConcept::Certificate,
        PackageConcept::FalsifierLog,
        PackageConcept::RegimeTag,
        PackageConcept::AnchoringDataset,
        PackageConcept::ClaimOrigin,
    ] {
        assert_eq!(
            *status_of(covered),
            CoverageStatus::Covered,
            "{covered:?} should be Covered for authenticated kitchen evidence"
        );
    }
    for absent in [PackageConcept::Provenance, PackageConcept::Signature] {
        assert_eq!(
            *status_of(absent),
            CoverageStatus::MappedButAbsent,
            "{absent:?} must remain MappedButAbsent without external provenance/release-signature authentication"
        );
    }
    for no_claim in [
        PackageConcept::MerkleRoot,
        PackageConcept::WaiverAuthorization,
    ] {
        assert_eq!(
            *status_of(no_claim),
            CoverageStatus::NoClaim,
            "{no_claim:?} must remain NoClaim under honest no-counterpart mapping"
        );
    }
}

#[test]
fn planted_negative_missing_evidence_refuted_falsifier_and_tampered_package_fail_closed() {
    let caps = kitchen_capabilities();
    let prov = kitchen_provenance();

    // 1. Package with a refuted falsifier fails verification -> fail-closed across ALL 5 standards.
    let refuted_claim = Claim::from_certificate(
        "refuted-hood-capture",
        "hood capture test",
        0.0,
        1.0,
        "fs-airflow/hood",
        kitchen_source_hash(
            &prov,
            0,
            "refuted-hood-capture",
            "hood capture test",
            0.0,
            1.0,
            "fs-airflow/hood",
        ),
    )
    .with_falsifier(FalsifierRecord {
        name: "cross-draft-plume-escape".to_string(),
        attempts: 1,
        refuted: true,
        detail: "plume escaped canopy under 0.4 m/s make-up air cross-draft".to_string(),
        artifact_hash: CANONICAL_KITCHEN_DATASET_HASH.to_string(),
    });
    let refuted_pkg = EvidencePackage::new(prov.clone()).with_claim(refuted_claim);
    let refuted_presence = package_presence_with(&refuted_pkg, &caps);
    assert!(refuted_presence.validate_decision_hash());
    assert!(refuted_presence.receipt().is_none());
    assert!(
        refuted_presence.iter().all(|row| !row.present()),
        "refuted package must suppress every concept"
    );
    for standard in Standard::ALL {
        let cov = package_coverage_with(&refuted_pkg, standard, &caps);
        assert!(cov.validate_decision_hash());
        assert!(
            cov.iter()
                .all(|(_, status, _)| !matches!(status, CoverageStatus::Covered)),
            "refuted package must never claim Covered for {standard:?}"
        );
    }

    // 2. Unauthenticated raw signature + deny-all capabilities never claim Covered on foodservice.
    let unauthenticated = build_kitchen_format_9_package().signed("raw-unverified-signature");
    let deny_presence = package_presence(&unauthenticated);
    assert!(deny_presence.validate_decision_hash());
    assert!(
        deny_presence.receipt().is_none(),
        "unauthenticated source certificates under deny-all must fail verification"
    );
    let deny_food = package_coverage(
        &unauthenticated,
        Standard::FoodservicePreOperationalDesignScreen,
    );
    assert!(
        deny_food
            .iter()
            .all(|(_, status, _)| !matches!(status, CoverageStatus::Covered))
    );

    // 3. Tampering with serialized format-9 package JSON fails closed immediately at parse time
    //    on Merkle root verification, AND even a re-rooted forged package fails closed on stale
    //    certificate hash binding.
    let legit = build_kitchen_format_9_package();
    let legit_root = legit.try_merkle_root().expect("legit root");
    let legit_cov = package_coverage_with(
        &legit,
        Standard::FoodservicePreOperationalDesignScreen,
        &caps,
    );
    let legit_json = legit.to_json().expect("serialize");
    let tampered_json = legit_json.replace("frankensim-kdt-v1", "frankensim-kdt-tampered");
    let parse_err = EvidencePackage::from_json(&tampered_json)
        .expect_err("wire-level tampering without re-rooting must fail closed at from_json");
    let err_msg = format!("{parse_err:?}");
    assert!(
        err_msg.contains("merkle_root"),
        "expected merkle_root tamper rejection, got: {err_msg}"
    );
    // Extract the recomputed root from a freshly mutated package to test that even a
    // re-rooted forged JSON carrying the legitimate certificate fails closed under verification.
    let mut forged_pkg = build_kitchen_format_9_package();
    forged_pkg.provenance.code_version = "frankensim-kdt-tampered".to_string();
    let forged_root = forged_pkg.try_merkle_root().expect("forged root");
    assert_ne!(
        forged_root, legit_root,
        "tampering with provenance must move Merkle root"
    );
    let forged_rerooted_json = tampered_json.replace(&legit_root.to_hex(), &forged_root.to_hex());
    let tampered =
        EvidencePackage::from_json(&forged_rerooted_json).expect("re-rooted forged JSON parses");
    assert_ne!(
        tampered.try_merkle_root().expect("tampered root"),
        legit_root,
        "tampering with provenance must move Merkle root"
    );
    let tampered_presence = package_presence_with(&tampered, &caps);
    assert!(
        tampered_presence.receipt().is_none(),
        "tampered provenance invalidates certificate hash binding and fails closed"
    );
    let tampered_cov = package_coverage_with(
        &tampered,
        Standard::FoodservicePreOperationalDesignScreen,
        &caps,
    );
    assert_ne!(
        tampered_cov.decision_hash(),
        legit_cov.decision_hash(),
        "tampered package cannot reproduce legitimate coverage decision digest"
    );
    assert!(
        tampered_cov
            .iter()
            .all(|(_, status, _)| !matches!(status, CoverageStatus::Covered))
    );
}
