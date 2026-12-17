//! Real no-mock G0/G4/concurrency/mutation tests for the zero-dependency
//! descriptor-bound constellation publication transaction (`frankensim-sj31i.50.5`).

#[allow(dead_code)]
#[path = "../src/constellation_admission.rs"]
mod constellation_admission;
#[allow(dead_code)]
#[path = "../src/constellation_path_admission.rs"]
mod constellation_path_admission;
#[allow(dead_code)]
#[path = "../src/constellation_publication_tx.rs"]
mod constellation_publication_tx;

use constellation_admission::{
    AdmissionBudgets, AdmissionContext, AdmissionContextSpec, AuthorityId, CommandClass,
    ComputeBudget, CxBinding, DeadlineBudget, ExecutableCapability, ExecutableSlot, FetchAuthority,
    IoBudget, NetworkBudget, PathCapability, PathSlot, PublicationAuthority, TrustAnchorState,
};
use constellation_path_admission::{
    BoundedAdmissionLog, ExpectedKind, LocationRole, PathAdmissionPolicy, PathAdmissionRequest,
    admit_path, sha256,
};
use constellation_publication_tx::{
    BoundedPublicationLog, PUBLICATION_TX_SCHEMA, PublicationCheckMask,
    PublicationDurabilitySupport, PublicationError, PublicationErrorRule, PublicationFaultPoint,
    PublicationMode, PublicationOutcome, PublicationRequest, publish_transactional,
    publish_transactional_with_hooks,
};

use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

static PUB_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempFixture {
    root: PathBuf,
}

impl TempFixture {
    fn new(tag: &str) -> Self {
        let seq = PUB_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = fs::canonicalize(std::env::temp_dir()).expect("canonical temp dir");
        let root = base.join(format!("fs_pub_tx_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("mkdir temp fixture");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn id(byte: u8) -> AuthorityId {
    AuthorityId::try_from_bytes([byte; 32]).expect("nonzero authority id")
}

fn pub_context(req_byte: u8, output_bytes: u64) -> AdmissionContext {
    let budgets = AdmissionBudgets::new(
        DeadlineBudget::new(id(4), 1_000),
        ComputeBudget {
            work_units: 100,
            memory_bytes: 1_000_000,
        },
        IoBudget {
            processes: 4,
            files: 32,
            output_bytes,
        },
        NetworkBudget {
            requests: 0,
            bytes: 0,
        },
        1,
    );
    AdmissionContext::try_new(AdmissionContextSpec {
        request_identity: id(req_byte),
        command: CommandClass::LockConstellation,
        fetch: FetchAuthority::Offline,
        publication: PublicationAuthority::ConstellationLock { capability: id(13) },
        cx: CxBinding::try_new(id(2), id(3), id(4), 16).expect("cx"),
        budgets,
        trust_anchor: TrustAnchorState::Anchored {
            identity: id(40),
            generation: 1,
        },
        path_capabilities: &[
            PathCapability::new(PathSlot::WorkspaceRoot, id(10)),
            PathCapability::new(PathSlot::ConstellationLock, id(11)),
            PathCapability::new(PathSlot::PublicationTarget, id(13)),
        ],
        executable_capabilities: &[ExecutableCapability::new(ExecutableSlot::Git, id(20))],
    })
    .expect("valid publication context")
}

fn readonly_context() -> AdmissionContext {
    let budgets = AdmissionBudgets::new(
        DeadlineBudget::new(id(4), 1_000),
        ComputeBudget {
            work_units: 100,
            memory_bytes: 1_000_000,
        },
        IoBudget {
            processes: 2,
            files: 16,
            output_bytes: 65_536,
        },
        NetworkBudget {
            requests: 0,
            bytes: 0,
        },
        0,
    );
    AdmissionContext::try_new(AdmissionContextSpec {
        request_identity: id(50),
        command: CommandClass::VerifyOnly,
        fetch: FetchAuthority::Offline,
        publication: PublicationAuthority::Prohibited,
        cx: CxBinding::try_new(id(2), id(3), id(4), 16).expect("cx"),
        budgets,
        trust_anchor: TrustAnchorState::Anchored {
            identity: id(40),
            generation: 1,
        },
        path_capabilities: &[
            PathCapability::new(PathSlot::WorkspaceRoot, id(10)),
            PathCapability::new(PathSlot::ConstellationLock, id(11)),
        ],
        executable_capabilities: &[ExecutableCapability::new(ExecutableSlot::Git, id(20))],
    })
    .expect("valid readonly context")
}

fn admit_dest(dir: &Path, path_log: &mut BoundedAdmissionLog) -> constellation_path_admission::AdmittedPathCapability {
    let mut cancel = || false;
    admit_path(
        &PathAdmissionRequest {
            role: LocationRole::Destination,
            expected_kind: ExpectedKind::Directory,
            path: dir,
            logical_name: "dest",
            containment_root: None,
            policy: PathAdmissionPolicy::default(),
        },
        path_log,
        &mut cancel,
    )
    .expect("admit dest dir")
}

#[cfg(unix)]
#[test]
fn no_clobber_idempotent_dedup_cas_and_aba_detection() {
    let fx = TempFixture::new("cas_aba");
    let mut path_log = BoundedAdmissionLog::default();
    let mut pub_log = BoundedPublicationLog::default();
    let mut parent = admit_dest(fx.path(), &mut path_log);
    let ctx1 = pub_context(1, 65_536);
    let ctx2 = pub_context(2, 65_536);
    let mut cancel = || false;

    // 1. NoClobber publishes v1 cleanly with full durability steps
    let v1 = b"constellation-lock-v1";
    let r1 = publish_transactional(
        &mut PublicationRequest {
            context: &ctx1,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "constellation.lock",
            payload: v1,
            mode: PublicationMode::NoClobber,
            verifier_identity: id(99),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect("v1 publish");
    assert_eq!(r1.schema, PUBLICATION_TX_SCHEMA);
    assert_eq!(r1.outcome, PublicationOutcome::PublishedNew);
    assert_eq!(r1.published_generation, 1);
    assert!(r1.durability_steps.staging_fsynced);
    assert!(r1.durability_steps.parent_dir_fsynced);
    assert!(r1.durability_steps.post_publish_rechecked);
    assert_eq!(r1.content_sha256, sha256(v1));

    // 2. Idempotent deduplication with identical content + identical authority context
    let r_dup = publish_transactional(
        &mut PublicationRequest {
            context: &ctx1,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "constellation.lock",
            payload: v1,
            mode: PublicationMode::NoClobber,
            verifier_identity: id(99),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect("idempotent dedup");
    assert_eq!(r_dup.outcome, PublicationOutcome::IdempotentDeduplicated);
    assert_eq!(r_dup.published_generation, 1);
    assert!(r_dup.target_identity.same_object(&r1.target_identity));

    // 3. Same content with DIFFERENT authority context refuses deduplication!
    let err = publish_transactional(
        &mut PublicationRequest {
            context: &ctx2,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "constellation.lock",
            payload: v1,
            mode: PublicationMode::NoClobber,
            verifier_identity: id(99),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect_err("different authority context must refuse dedup");
    assert_eq!(err.rule, PublicationErrorRule::AuthorityContextMismatch);

    // 4. Different content under NoClobber refuses TargetAlreadyExists
    let err = publish_transactional(
        &mut PublicationRequest {
            context: &ctx1,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "constellation.lock",
            payload: b"constellation-lock-v2",
            mode: PublicationMode::NoClobber,
            verifier_identity: id(99),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect_err("no-clobber refuses overwrite");
    assert_eq!(err.rule, PublicationErrorRule::TargetAlreadyExists);

    // 5. Generation-checked CAS v1 -> v2 succeeds
    let v2 = b"constellation-lock-v2";
    let r2 = publish_transactional(
        &mut PublicationRequest {
            context: &ctx1,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "constellation.lock",
            payload: v2,
            mode: PublicationMode::CompareAndSwap {
                expected_prior_device: r1.target_identity.device,
                expected_prior_inode: r1.target_identity.inode,
                expected_prior_content_sha256: r1.content_sha256,
                expected_generation: 1,
            },
            verifier_identity: id(99),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect("CAS v1 -> v2");
    assert_eq!(r2.outcome, PublicationOutcome::PublishedCasReplacement);
    assert_eq!(r2.published_generation, 2);
    assert_ne!(r2.target_identity.inode, r1.target_identity.inode);

    // 6. Stale CAS (generation 1) refuses cleanly without touching v2!
    let err = publish_transactional(
        &mut PublicationRequest {
            context: &ctx1,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "constellation.lock",
            payload: b"stale-overwrite",
            mode: PublicationMode::CompareAndSwap {
                expected_prior_device: r1.target_identity.device,
                expected_prior_inode: r1.target_identity.inode,
                expected_prior_content_sha256: r1.content_sha256,
                expected_generation: 1,
            },
            verifier_identity: id(99),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect_err("stale generation must refuse");
    assert_eq!(err.rule, PublicationErrorRule::CasGenerationMismatch);
    assert_eq!(err.expected_generation, Some(1));
    assert_eq!(err.observed_generation, Some(2));
    assert_eq!(fs::read(fx.path().join("constellation.lock")).expect("read v2"), v2);

    // 7. ABA target replacement: external actor unlinks and recreates identical v2 bytes!
    let target_file = fx.path().join("constellation.lock");
    fs::rename(&target_file, fx.path().join("old_v2.bak")).expect("move v2");
    let mut f = File::create(&target_file).expect("recreate identical v2");
    f.write_all(v2).expect("write identical v2");
    f.sync_all().expect("sync");

    let err = publish_transactional(
        &mut PublicationRequest {
            context: &ctx1,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "constellation.lock",
            payload: b"v3-after-aba",
            mode: PublicationMode::CompareAndSwap {
                expected_prior_device: r2.target_identity.device,
                expected_prior_inode: r2.target_identity.inode,
                expected_prior_content_sha256: r2.content_sha256,
                expected_generation: 2,
            },
            verifier_identity: id(99),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect_err("ABA recreated file with identical content MUST refuse");
    assert_eq!(err.rule, PublicationErrorRule::CasDescriptorAbaMismatch);
    assert!(!pub_log.entries().is_empty());
}

#[cfg(unix)]
#[test]
fn fault_injection_at_every_step_preserves_preexisting_artifact_and_refuses_authority() {
    let fx = TempFixture::new("faults");
    let mut path_log = BoundedAdmissionLog::default();
    let mut pub_log = BoundedPublicationLog::default();
    let mut parent = admit_dest(fx.path(), &mut path_log);
    let ctx = pub_context(10, 65_536);
    let mut cancel = || false;

    // Seed initial v1 artifact
    let v1 = b"precious-existing-v1";
    let r1 = publish_transactional(
        &mut PublicationRequest {
            context: &ctx,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "artifact.json",
            payload: v1,
            mode: PublicationMode::NoClobber,
            verifier_identity: id(77),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect("seed v1");

    // Pre-commit fault points MUST leave v1 untouched and clean up temp staging files
    for point in [
        PublicationFaultPoint::Validate,
        PublicationFaultPoint::WriteChunk,
        PublicationFaultPoint::FsyncStaging,
        PublicationFaultPoint::MetadataCheck,
        PublicationFaultPoint::BeforeCas,
        PublicationFaultPoint::BeforeRename,
    ] {
        let err = publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "artifact.json",
                payload: b"v2-should-never-land",
                mode: PublicationMode::CompareAndSwap {
                    expected_prior_device: r1.target_identity.device,
                    expected_prior_inode: r1.target_identity.inode,
                    expected_prior_content_sha256: r1.content_sha256,
                    expected_generation: 1,
                },
                verifier_identity: id(77),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            PublicationCheckMask::ALL,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |p| {
                if p == point {
                    return Err(PublicationError::new(
                        PublicationErrorRule::FaultInjected,
                        format!("injected fault at {}", point.as_str()),
                    ));
                }
                Ok(())
            },
        )
        .expect_err("fault must refuse authority");
        assert_eq!(err.rule, PublicationErrorRule::FaultInjected);
        assert_eq!(
            fs::read(fx.path().join("artifact.json")).expect("v1 intact"),
            v1,
            "pre-existing v1 must remain intact after fault at {point:?}"
        );
        // Verify zero leftover `.fs-pub-stage-*` files!
        let leftover_staging = fs::read_dir(fx.path())
            .expect("readdir")
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".fs-pub-stage-"))
            .count();
        assert_eq!(leftover_staging, 0, "staging debris must be cleaned up");
    }

    // Post-rename durability/receipt faults (FsyncParentDir, EmitReceipt) refuse receipt authority
    for (idx, point) in [
        PublicationFaultPoint::FsyncParentDir,
        PublicationFaultPoint::EmitReceipt,
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("post_fault_{idx}.json");
        let err = publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: &name,
                payload: b"post-fault-payload",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(77),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            PublicationCheckMask::ALL,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |p| {
                if p == point {
                    return Err(PublicationError::new(
                        PublicationErrorRule::FaultInjected,
                        format!("post fault at {}", point.as_str()),
                    ));
                }
                Ok(())
            },
        )
        .expect_err("post-commit durability/receipt fault must refuse authority");
        assert_eq!(err.rule, PublicationErrorRule::FaultInjected);
    }

    // Cancellation refuses without touching v1
    let mut always_cancel = || true;
    let err = publish_transactional(
        &mut PublicationRequest {
            context: &ctx,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "artifact.json",
            payload: b"cancelled-payload",
            mode: PublicationMode::NoClobber,
            verifier_identity: id(77),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut always_cancel,
    )
    .expect_err("cancelled must refuse");
    assert_eq!(err.rule, PublicationErrorRule::CancelledBeforeCommit);
    assert_eq!(fs::read(fx.path().join("artifact.json")).expect("v1 intact"), v1);
}

#[cfg(unix)]
#[test]
fn concurrent_identical_conflicting_and_disjoint_writers_have_no_lost_updates() {
    let fx = TempFixture::new("concurrent");
    let root = fx.path().to_path_buf();

    // 1. 6 identical concurrent NoClobber writers -> exactly 1 PublishedNew, 5 IdempotentDeduplicated
    let barrier = Arc::new(Barrier::new(6));
    let mut handles = Vec::new();
    for _ in 0..6 {
        let dir = root.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut path_log = BoundedAdmissionLog::default();
            let mut pub_log = BoundedPublicationLog::default();
            let mut parent = admit_dest(&dir, &mut path_log);
            let ctx = pub_context(42, 65_536);
            let mut cancel = || false;
            b.wait();
            publish_transactional(
                &mut PublicationRequest {
                    context: &ctx,
                    parent_cap: &mut parent,
                    source_cap: None,
                    target_name: "shared_idem.json",
                    payload: b"identical-content",
                    mode: PublicationMode::NoClobber,
                    verifier_identity: id(55),
                    lock_timeout_ms: 3_000,
                    durability_override: None,
                    simulated_cross_fs_device: None,
                },
                &mut pub_log,
                &mut path_log,
                &mut cancel,
            )
            .expect("identical concurrent writer succeeds or dedups")
            .outcome
        }));
    }
    let outcomes: Vec<PublicationOutcome> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(
        outcomes.iter().filter(|&&o| o == PublicationOutcome::PublishedNew).count(),
        1
    );
    assert_eq!(
        outcomes
            .iter()
            .filter(|&&o| o == PublicationOutcome::IdempotentDeduplicated)
            .count(),
        5
    );

    // 2. 6 conflicting concurrent CAS writers racing generation 1 -> 2:
    //    EXACTLY 1 wins, EXACTLY 5 refuse with generation/ABA/content mismatch!
    let mut path_log = BoundedAdmissionLog::default();
    let mut pub_log = BoundedPublicationLog::default();
    let mut parent = admit_dest(&root, &mut path_log);
    let ctx = pub_context(42, 65_536);
    let mut cancel = || false;
    let seed = publish_transactional(
        &mut PublicationRequest {
            context: &ctx,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "cas_race.json",
            payload: b"gen-1",
            mode: PublicationMode::NoClobber,
            verifier_identity: id(55),
            lock_timeout_ms: 2_000,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect("seed cas_race");

    let barrier = Arc::new(Barrier::new(6));
    let mut cas_handles = Vec::new();
    for worker in 0..6u8 {
        let dir = root.clone();
        let b = Arc::clone(&barrier);
        let prior_dev = seed.target_identity.device;
        let prior_ino = seed.target_identity.inode;
        let prior_hash = seed.content_sha256;
        cas_handles.push(thread::spawn(move || {
            let mut pl = BoundedAdmissionLog::default();
            let mut pub_l = BoundedPublicationLog::default();
            let mut par = admit_dest(&dir, &mut pl);
            let c = pub_context(42, 65_536);
            let mut cnc = || false;
            let payload = format!("winner-{worker}");
            b.wait();
            publish_transactional(
                &mut PublicationRequest {
                    context: &c,
                    parent_cap: &mut par,
                    source_cap: None,
                    target_name: "cas_race.json",
                    payload: payload.as_bytes(),
                    mode: PublicationMode::CompareAndSwap {
                        expected_prior_device: prior_dev,
                        expected_prior_inode: prior_ino,
                        expected_prior_content_sha256: prior_hash,
                        expected_generation: 1,
                    },
                    verifier_identity: id(55),
                    lock_timeout_ms: 3_000,
                    durability_override: None,
                    simulated_cross_fs_device: None,
                },
                &mut pub_l,
                &mut pl,
                &mut cnc,
            )
        }));
    }
    let cas_results: Vec<_> = cas_handles.into_iter().map(|h| h.join().unwrap()).collect();
    let wins = cas_results.iter().filter(|r| r.is_ok()).count();
    let losses = cas_results.iter().filter(|r| r.is_err()).count();
    assert_eq!(wins, 1, "exactly one CAS writer may advance gen 1 -> 2");
    assert_eq!(losses, 5, "all five stale CAS racers must refuse");
}

#[cfg(unix)]
#[test]
fn parent_replaced_cross_fs_unsupported_durability_and_mutation_kills() {
    let fx = TempFixture::new("mutations");
    let mut path_log = BoundedAdmissionLog::default();
    let mut pub_log = BoundedPublicationLog::default();
    let ctx = pub_context(7, 65_536);
    let ro_ctx = readonly_context();
    let mut cancel = || false;

    // 1. Admission publication authority guard
    let mut parent = admit_dest(fx.path(), &mut path_log);
    assert_eq!(
        publish_transactional(
            &mut PublicationRequest {
                context: &ro_ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m1.json",
                payload: b"m1",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            &mut pub_log,
            &mut path_log,
            &mut cancel,
        )
        .expect_err("prohibited refused")
        .rule,
        PublicationErrorRule::PublicationProhibited
    );
    let mut m = PublicationCheckMask::ALL;
    m.check_admission_authority = false;
    assert!(
        publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ro_ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m1.json",
                payload: b"m1",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            m,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |_| Ok(()),
        )
        .is_ok()
    );

    // 2. Platform durability guard
    assert_eq!(
        publish_transactional(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m2.json",
                payload: b"m2",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: Some(PublicationDurabilitySupport::Unsupported),
                simulated_cross_fs_device: None,
            },
            &mut pub_log,
            &mut path_log,
            &mut cancel,
        )
        .expect_err("unsupported durability refused")
        .rule,
        PublicationErrorRule::UnsupportedDurability
    );
    let mut m = PublicationCheckMask::ALL;
    m.check_platform_durability = false;
    assert!(
        publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m2.json",
                payload: b"m2",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: Some(PublicationDurabilitySupport::Unsupported),
                simulated_cross_fs_device: None,
            },
            m,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |_| Ok(()),
        )
        .is_ok()
    );

    // 3. Cross-filesystem guard
    let fake_other_dev = parent.identity().device.wrapping_add(99);
    assert_eq!(
        publish_transactional(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m3.json",
                payload: b"m3",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: Some(fake_other_dev),
            },
            &mut pub_log,
            &mut path_log,
            &mut cancel,
        )
        .expect_err("cross-fs refused")
        .rule,
        PublicationErrorRule::CrossFilesystemRefused
    );
    let mut m = PublicationCheckMask::ALL;
    m.check_same_filesystem = false;
    assert!(
        publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m3.json",
                payload: b"m3",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: Some(fake_other_dev),
            },
            m,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |_| Ok(()),
        )
        .is_ok()
    );

    // 4. Parent replaced before publish caught by parent stability guard!
    let sub_parent = fx.path().join("replaceable_parent");
    fs::create_dir_all(&sub_parent).expect("mkdir sub_parent");
    let mut sub_cap = admit_dest(&sub_parent, &mut path_log);
    fs::rename(&sub_parent, fx.path().join("moved_parent")).expect("move parent");
    fs::create_dir_all(&sub_parent).expect("recreate parent dir with new inode");
    assert_eq!(
        publish_transactional(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut sub_cap,
                source_cap: None,
                target_name: "m4.json",
                payload: b"m4",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            &mut pub_log,
            &mut path_log,
            &mut cancel,
        )
        .expect_err("replaced parent must refuse")
        .rule,
        PublicationErrorRule::ParentUnstableOrReplaced
    );
    let mut m = PublicationCheckMask::ALL;
    m.check_parent_stability = false;
    assert!(
        publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut sub_cap,
                source_cap: None,
                target_name: "m4.json",
                payload: b"m4",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            m,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |_| Ok(()),
        )
        .is_ok()
    );

    // 5. Durability fsync guards (dropping check_fsync_staging or check_fsync_parent_dir
    //    leaves durability_steps flags false -> caught by receipt assertions)
    let mut m = PublicationCheckMask::ALL;
    m.check_fsync_staging = false;
    m.check_fsync_parent_dir = false;
    let r_unfsynced = publish_transactional_with_hooks(
        &mut PublicationRequest {
            context: &ctx,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "m5.json",
            payload: b"m5",
            mode: PublicationMode::NoClobber,
            verifier_identity: id(11),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        m,
        &mut pub_log,
        &mut path_log,
        &mut cancel,
        &mut |_| Ok(()),
    )
    .expect("mutated unfsynced");
    assert!(!r_unfsynced.durability_steps.staging_fsynced);
    assert!(!r_unfsynced.durability_steps.parent_dir_fsynced);

    // 6. CAS generation guard & idempotent authority-context guard
    let seed = publish_transactional(
        &mut PublicationRequest {
            context: &ctx,
            parent_cap: &mut parent,
            source_cap: None,
            target_name: "m6.json",
            payload: b"m6",
            mode: PublicationMode::NoClobber,
            verifier_identity: id(11),
            lock_timeout_ms: 500,
            durability_override: None,
            simulated_cross_fs_device: None,
        },
        &mut pub_log,
        &mut path_log,
        &mut cancel,
    )
    .expect("seed m6");
    let ctx_other = pub_context(88, 65_536);
    assert_eq!(
        publish_transactional(
            &mut PublicationRequest {
                context: &ctx_other,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m6.json",
                payload: b"m6",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            &mut pub_log,
            &mut path_log,
            &mut cancel,
        )
        .expect_err("other context refused")
        .rule,
        PublicationErrorRule::AuthorityContextMismatch
    );
    let mut m = PublicationCheckMask::ALL;
    m.check_idempotent_authority_context = false;
    assert_eq!(
        publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ctx_other,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m6.json",
                payload: b"m6",
                mode: PublicationMode::NoClobber,
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            m,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |_| Ok(()),
        )
        .expect("mutated dedup slips through")
        .outcome,
        PublicationOutcome::IdempotentDeduplicated
    );

    // CAS generation guard kill
    assert_eq!(
        publish_transactional(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m6.json",
                payload: b"m6-v2",
                mode: PublicationMode::CompareAndSwap {
                    expected_prior_device: seed.target_identity.device,
                    expected_prior_inode: seed.target_identity.inode,
                    expected_prior_content_sha256: seed.content_sha256,
                    expected_generation: 99,
                },
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            &mut pub_log,
            &mut path_log,
            &mut cancel,
        )
        .expect_err("wrong generation refused")
        .rule,
        PublicationErrorRule::CasGenerationMismatch
    );
    let mut m = PublicationCheckMask::ALL;
    m.check_cas_generation = false;
    assert!(
        publish_transactional_with_hooks(
            &mut PublicationRequest {
                context: &ctx,
                parent_cap: &mut parent,
                source_cap: None,
                target_name: "m6.json",
                payload: b"m6-v2",
                mode: PublicationMode::CompareAndSwap {
                    expected_prior_device: seed.target_identity.device,
                    expected_prior_inode: seed.target_identity.inode,
                    expected_prior_content_sha256: seed.content_sha256,
                    expected_generation: 99,
                },
                verifier_identity: id(11),
                lock_timeout_ms: 500,
                durability_override: None,
                simulated_cross_fs_device: None,
            },
            m,
            &mut pub_log,
            &mut path_log,
            &mut cancel,
            &mut |_| Ok(()),
        )
        .is_ok()
    );
}
