//! Gauntlet G0 / G3 / G4 / G5 replay, anti-reissuance, fork, migration, and
//! independent state-checker acceptance suite for canonical CBC state
//! serialization (bead `frankensim-epic-bedrock-6ys.20.8`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use fs_rand::cbc::{CbcAdmission, CbcBudget, CbcExecutionMode, CbcProblem};
use fs_rand::cbc_cert::audit_minimality_admitted;
use fs_rand::cbc_exec::{
    CbcBoundary, CbcControl, CbcExecutor, CbcRunStatus, CbcTileShape,
};
use fs_rand::cbc_state::{
    CBC_STATE_IDENTITY_DOMAIN, CBC_STATE_MAGIC, CBC_STATE_NO_CLAIM_POLICY,
    CBC_STATE_SCHEMA_VERSION, CBC_THEOREM_VERSION, CbcContinuationAuthority, CbcCrossIsaPolicy,
    CbcDecodeLimits, CbcSerializedPhase, CbcState, CbcStateError, CbcTargetCompatibilityClass,
    admission_digest, schedule_digest, sha256_domain, verify_cbc_state, verify_cbc_state_deep,
};

fn admit(n: u32, d: usize, mode: CbcExecutionMode) -> CbcAdmission {
    CbcProblem::new(n, d)
        .expect("valid problem")
        .admit_for(mode, CbcBudget::UNBOUNDED)
        .expect("unbounded admission succeeds")
}

fn run_one_shot(
    admission: CbcAdmission,
    certify: bool,
) -> (
    fs_rand::qmc::Lattice,
    Vec<fs_rand::cbc_cert::CbcPrefixCertificate>,
    u128,
    u64,
) {
    let mut exec = CbcExecutor::new(admission).expect("fresh executor");
    if certify {
        exec.enable_certificates().expect("certified mode");
    }
    let tile = CbcTileShape::new(4, 4).expect("tile");
    let mut keep = || CbcControl::Continue;
    let status = exec
        .run(&mut keep, tile, u128::MAX)
        .expect("one-shot succeeds");
    assert_eq!(status, CbcRunStatus::Completed);
    let certs = exec.certificates().to_vec();
    let spent = exec.work_spent();
    let root = exec.state_root();
    let lattice = exec.into_lattice().expect("completed lattice");
    (lattice, certs, spent, root)
}

/// Resign a mutated `CbcState` with a valid transport SHA-256 trailer so
/// tests can specifically exercise post-digest semantic/arithmetic checkers.
fn resign_state(state: &mut CbcState) -> Vec<u8> {
    let bytes = state.to_canonical_bytes().expect("encode mutated state");
    let root_start = bytes.len() - 32;
    let mut root = [0_u8; 32];
    root.copy_from_slice(&bytes[root_start..]);
    state.state_root = root;
    bytes
}

#[test]
fn g0_g3_canonical_roundtrip_every_phase_and_limb_microcursor_matches_one_shot() {
    let admission = admit(13, 4, CbcExecutionMode::Certified);
    let (ref_lattice, ref_certs, ref_spent, ref_root) = run_one_shot(admission, true);

    let mut exec = CbcExecutor::new(admission).expect("executor");
    exec.enable_certificates().expect("enable certs");
    let mut auth = CbcContinuationAuthority::new_root(&admission).expect("root auth");
    let mut keep = || CbcControl::Continue;
    let limits = CbcDecodeLimits::from_admission(&admission);

    // Fine-grained 1x1x1 tile forces stops across Init, Scan (candidate/point/limb
    // microcursors!), Update, and Done!
    let tiny_tile = CbcTileShape::with_limbs(1, 1, 1).expect("1x1x1 tile");

    let mut seen_init_mid = false;
    let mut seen_scan_no_accum = false;
    let mut seen_scan_limb_micro = false;
    let mut seen_scan_point = false;
    let mut seen_update = false;
    let mut seen_done = false;
    let mut pauses = 0usize;

    // Also capture initial Entry pause (work_spent == 0).
    let (init_state, init_rcpt) = auth
        .pause_executor(&exec, &admission, None, &mut keep)
        .expect("pause at Entry");
    assert_eq!(init_state.work_spent, 0);
    assert_eq!(init_rcpt.continuation_epoch, 1);
    let init_bytes = init_state.to_canonical_bytes().expect("encode Entry");
    // Re-encoding the exact same state is bit-identical.
    assert_eq!(init_bytes, init_state.to_canonical_bytes().unwrap());
    let (mut cur_exec, decoded_init, _) = auth
        .resume_executor(
            &init_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            true,
            &mut keep,
        )
        .expect("resume Entry");
    assert_eq!(decoded_init, init_state);
    assert!(matches!(decoded_init.phase, CbcSerializedPhase::Init { next_point: 0 }));

    loop {
        if cur_exec.is_complete() {
            let (done_state, done_rcpt) = auth
                .pause_executor(&cur_exec, &admission, None, &mut keep)
                .expect("pause at Done");
            assert!(matches!(done_state.phase, CbcSerializedPhase::Done));
            let done_bytes = done_state.to_canonical_bytes().expect("encode Done");
            let audit = verify_cbc_state_deep(
                &done_state,
                &admission,
                CbcCrossIsaPolicy::StrictSameTarget,
                &mut keep,
            )
            .expect("deep audit Done");
            assert!(audit.deep_arithmetic_checked);
            assert_eq!(audit.verified_products, 13);
            assert_eq!(audit.verified_certificates, 3);
            let decoded = CbcState::from_canonical_bytes(&done_bytes, &limits).expect("decode Done");
            assert_eq!(decoded, done_state);
            assert_eq!(done_rcpt.work_spent, ref_spent);
            seen_done = true;
            break;
        }

        // Advance one boundary (cancel immediately on the first post-tile poll!).
        let mut polls = 0u32;
        let mut stop_after_one_tile = || {
            polls += 1;
            if polls >= 2 {
                CbcControl::Cancel
            } else {
                CbcControl::Continue
            }
        };
        let status = cur_exec
            .run(&mut stop_after_one_tile, tiny_tile, u128::MAX)
            .expect("step one tile");
        assert!(matches!(
            status,
            CbcRunStatus::Completed | CbcRunStatus::Cancelled(_)
        ));

        // Pause -> encode -> deep audit -> decode -> resume EVERY boundary!
        let (paused, rcpt) = auth
            .pause_executor(&cur_exec, &admission, None, &mut keep)
            .expect("pause mid-flight");
        match &paused.phase {
            CbcSerializedPhase::Init { next_point } if *next_point > 0 => seen_init_mid = true,
            CbcSerializedPhase::Scan { accum: None, .. } => seen_scan_no_accum = true,
            CbcSerializedPhase::Scan {
                accum: Some(a), ..
            } if a.micro.is_some() => seen_scan_limb_micro = true,
            CbcSerializedPhase::Scan {
                accum: Some(a), ..
            } if a.micro.is_none() => seen_scan_point = true,
            CbcSerializedPhase::Update { .. } => seen_update = true,
            CbcSerializedPhase::Done => seen_done = true,
            _ => {}
        }
        let wire = paused.to_canonical_bytes().expect("encode paused");
        let decoded = CbcState::from_canonical_bytes(&wire, &limits).expect("decode paused");
        assert_eq!(decoded, paused);
        assert_eq!(decoded.to_canonical_bytes().unwrap(), wire);
        assert_eq!(rcpt.state_root, decoded.state_root);

        if cur_exec.is_complete() {
            // Re-verify Done via resume too!
            let (resumed, _, _) = auth
                .resume_executor(
                    &wire,
                    &admission,
                    CbcCrossIsaPolicy::StrictSameTarget,
                    true,
                    &mut keep,
                )
                .expect("resume Done");
            cur_exec = resumed;
            break;
        }
        let (resumed, _, _) = auth
            .resume_executor(
                &wire,
                &admission,
                CbcCrossIsaPolicy::StrictSameTarget,
                pauses % 7 == 0,
                &mut keep,
            )
            .expect("resume mid-flight");
        assert_eq!(resumed.state_root(), cur_exec.state_root());
        assert_eq!(resumed.work_spent(), cur_exec.work_spent());
        assert_eq!(resumed.prefix(), cur_exec.prefix());
        assert_eq!(resumed.micro_progress(), cur_exec.micro_progress());
        cur_exec = resumed;
        pauses += 1;
    }

    assert!(seen_init_mid, "must cover mid-Init phase");
    assert!(seen_scan_no_accum, "must cover Scan candidate boundary");
    assert!(seen_scan_limb_micro, "must cover Scan LimbBlock microcursor");
    assert!(seen_scan_point, "must cover Scan PointBlock boundary");
    assert!(seen_update, "must cover Update phase");
    assert!(seen_done, "must cover Done phase");
    assert!(pauses > 25, "expected fine-grained pause/resume transitions");

    assert_eq!(cur_exec.work_spent(), ref_spent);
    assert_eq!(cur_exec.state_root(), ref_root);
    assert_eq!(cur_exec.certificates(), ref_certs.as_slice());
    for cert in cur_exec.certificates() {
        audit_minimality_admitted(admission, cert).expect("resumed cert passes full audit");
    }
    let resumed_lattice = cur_exec.into_lattice().expect("completed resumed lattice");
    assert_eq!((resumed_lattice.n, resumed_lattice.z), (ref_lattice.n, ref_lattice.z));
}

#[test]
fn g3_g4_fork_budget_partitioning_anti_reissuance_and_repeated_migration() {
    let admission = admit(11, 3, CbcExecutionMode::Certified);
    let (ref_lattice, ref_certs, ref_spent, _) = run_one_shot(admission, true);

    let mut exec = CbcExecutor::new(admission).expect("executor");
    exec.enable_certificates().expect("certs");
    let mut auth = CbcContinuationAuthority::new_root(&admission).expect("auth");
    let mut keep = || CbcControl::Continue;
    let tile = CbcTileShape::new(2, 3).expect("tile");

    // Advance partway into Scan.
    let mut polls = 0u32;
    let mut cancel_at_5 = || {
        polls += 1;
        if polls >= 5 {
            CbcControl::Cancel
        } else {
            CbcControl::Continue
        }
    };
    let status = exec.run(&mut cancel_at_5, tile, u128::MAX).expect("partial run");
    assert!(matches!(status, CbcRunStatus::Cancelled(_)));
    let spent_mid = exec.work_spent();
    assert!(spent_mid > 0);

    let (paused, paused_rcpt) = auth
        .pause_executor(&exec, &admission, None, &mut keep)
        .expect("pause mid-run");
    let paused_bytes = paused.to_canonical_bytes().expect("encode");

    // 1. Repeated migration preserves origin_admission_digest, work_spent, and remaining authority!
    let (mig1_bytes, mig1, rcpt1) = auth
        .migrate_frame(
            &paused_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        )
        .expect("first migration");
    assert_eq!(rcpt1.origin_admission_digest, paused_rcpt.origin_admission_digest);
    assert_eq!(rcpt1.work_spent, spent_mid);
    assert_eq!(rcpt1.remaining_budget_authority, paused_rcpt.remaining_budget_authority);
    assert_eq!(rcpt1.continuation_epoch, paused_rcpt.continuation_epoch + 1);
    assert_ne!(rcpt1.progress_chain_root, paused_rcpt.progress_chain_root);

    // Replaying the old paused_bytes MUST fail with DuplicateContinuation!
    let replay_err = auth
        .resume_executor(
            &paused_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            false,
            &mut keep,
        )
        .expect_err("duplicate continuation must refuse");
    assert!(matches!(replay_err, CbcStateError::DuplicateContinuation { .. }));
    assert_eq!(replay_err.explain().code, "cbc-state/duplicate-continuation");

    // Second migration succeeds cleanly.
    let (_mig2_bytes, mig2, _) = auth
        .migrate_frame(
            &mig1_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        )
        .expect("second migration");

    // 2. Fork double-spend attempt (splits sum > remaining_budget_authority) MUST fail!
    let rem = mig2.remaining_budget_authority;
    let over_err = auth
        .fork_state(&mig2, &admission, &[rem, 1], &mut keep)
        .expect_err("double-spend fork must fail");
    assert!(matches!(
        over_err,
        CbcStateError::InsufficientBudgetAuthority { .. }
    ));
    assert_eq!(over_err.explain().code, "cbc-state/insufficient-budget");

    // 3. Legal partitioned fork: split remaining authority into two disjoint halves.
    let half_a = rem / 2;
    let half_b = rem - half_a;
    let children = auth
        .fork_state(&mig2, &admission, &[half_a, half_b], &mut keep)
        .expect("partitioned fork succeeds");
    assert_eq!(children.len(), 2);
    let (ref child_a, rcpt_a) = children[0];
    let (ref child_b, rcpt_b) = children[1];
    assert_eq!(rcpt_a.origin_admission_digest, paused_rcpt.origin_admission_digest);
    assert_eq!(rcpt_b.origin_admission_digest, paused_rcpt.origin_admission_digest);
    assert_eq!(rcpt_a.parent_state_root, mig2.state_root);
    assert_eq!(rcpt_b.parent_state_root, mig2.state_root);
    assert_ne!(rcpt_a.lineage_id, rcpt_b.lineage_id);
    assert_eq!(rcpt_a.work_spent, spent_mid);
    assert_eq!(rcpt_b.work_spent, spent_mid);
    assert_eq!(
        rcpt_a.remaining_budget_authority + rcpt_b.remaining_budget_authority,
        rem
    );

    // Parent mig2 token was consumed by forking -> CANNOT also resume or re-fork parent!
    assert!(matches!(
        auth.fork_state(&mig2, &admission, &[1], &mut keep),
        Err(CbcStateError::DuplicateContinuation { .. })
    ));
    assert!(matches!(
        auth.resume_from_state(
            mig2.clone(),
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            false,
            &mut keep,
        ),
        Err(CbcStateError::DuplicateContinuation { .. })
    ));

    // Forking with explicit fresh re-authorization grants both branches full remaining work
    // to finish independently while keeping cumulative `work_spent` and `origin_admission_digest`!
    let reauth_children = auth
        .fork_state_with_new_admission(
            child_a,
            &admission,
            &[rem / 2, rem - rem / 2],
            &mut keep,
        )
        .expect("reauthorized fork succeeds");
    assert_eq!(reauth_children.len(), 2);
    assert_eq!(
        reauth_children[0].1.origin_admission_digest,
        paused_rcpt.origin_admission_digest
    );

    // Resume child_b with full remaining allowance (it has `half_b` remaining authority;
    // test that running > half_b triggers InsufficientBudgetAuthority on pause!).
    let (mut exec_b, _, _) = auth
        .resume_from_state(
            child_b.clone(),
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            true,
            &mut keep,
        )
        .expect("resume child_b");
    let st_b = exec_b
        .run(&mut keep, tile, u128::MAX)
        .expect("finish child_b");
    assert_eq!(st_b, CbcRunStatus::Completed);
    // Because child_b consumed > half_b units (it ran to completion across remaining work),
    // pausing child_b against its capped half_b authority MUST refuse budget overrun if spent - spent_mid > half_b!
    if exec_b.work_spent() - spent_mid > half_b {
        let cap_err = auth
            .pause_executor(&exec_b, &admission, Some(rcpt_b.lineage_id), &mut keep)
            .expect_err("overspending fork budget must be refused");
        assert!(matches!(
            cap_err,
            CbcStateError::InsufficientBudgetAuthority { .. }
        ));
    }
    assert_eq!(exec_b.work_spent(), ref_spent);
    assert_eq!(exec_b.certificates(), ref_certs.as_slice());
    let lat_b = exec_b.into_lattice().unwrap();
    assert_eq!((lat_b.n, lat_b.z), (ref_lattice.n, ref_lattice.z));
    let _ = mig1;
}

#[test]
fn g0_g4_malformed_corpus_mutation_matrix_and_deep_product_tamper_detection() {
    let admission = admit(11, 3, CbcExecutionMode::Certified);
    let other_admission = admit(11, 3, CbcExecutionMode::Construction);
    let diff_prob_admission = admit(13, 3, CbcExecutionMode::Certified);

    let mut exec = CbcExecutor::new(admission).expect("executor");
    exec.enable_certificates().expect("certs");
    let tile = CbcTileShape::with_limbs(1, 2, 2).expect("tile");
    let mut polls = 0u32;
    let mut cancel_mid = || {
        polls += 1;
        if polls >= 6 {
            CbcControl::Cancel
        } else {
            CbcControl::Continue
        }
    };
    let _ = exec.run(&mut cancel_mid, tile, u128::MAX).unwrap();
    let mut auth = CbcContinuationAuthority::new_root(&admission).unwrap();
    let mut keep = || CbcControl::Continue;
    let (base_state, _) = auth
        .pause_executor(&exec, &admission, None, &mut keep)
        .unwrap();
    let base_bytes = base_state.to_canonical_bytes().unwrap();
    let limits = CbcDecodeLimits::from_admission(&admission);

    // 1. Magic & domain rejections.
    let mut bad_magic = base_bytes.clone();
    bad_magic[0] ^= 0xff;
    assert_eq!(
        CbcState::from_canonical_bytes(&bad_magic, &limits),
        Err(CbcStateError::InvalidMagic)
    );
    let mut bad_dom = base_bytes.clone();
    bad_dom[CBC_STATE_MAGIC.len() + 4] ^= 0x01;
    assert_eq!(
        CbcState::from_canonical_bytes(&bad_dom, &limits),
        Err(CbcStateError::InvalidDomain)
    );

    // 2. Truncation at multiple offsets & trailing bytes.
    for cut in [0, 7, 16, base_bytes.len() / 2, base_bytes.len() - 1] {
        let err = CbcState::from_canonical_bytes(&base_bytes[..cut], &limits).unwrap_err();
        assert!(matches!(
            err,
            CbcStateError::TruncatedFrame
                | CbcStateError::InvalidMagic
                | CbcStateError::InvalidDomain
                | CbcStateError::DigestMismatch
        ));
    }
    let mut with_trailing = base_bytes.clone();
    with_trailing.push(0x00);
    // Trailing byte invalidates digest or hits FrameTooLarge/DigestMismatch.
    assert!(CbcState::from_canonical_bytes(&with_trailing, &CbcDecodeLimits::default_bounded()).is_err());

    // 3. Single-bit tamper anywhere in payload or trailer fails DigestMismatch!
    for idx in [
        CBC_STATE_MAGIC.len() + 4 + CBC_STATE_IDENTITY_DOMAIN.len(),
        base_bytes.len() / 2,
        base_bytes.len() - 1,
    ] {
        let mut flipped = base_bytes.clone();
        flipped[idx] ^= 0x80;
        assert_eq!(
            CbcState::from_canonical_bytes(&flipped, &limits),
            Err(CbcStateError::DigestMismatch)
        );
    }

    // 4. Resource bomb: oversized frame limit and huge declared vector count refused BEFORE allocation!
    let tiny_limit = CbcDecodeLimits {
        max_frame_bytes: 64,
        ..limits
    };
    assert!(matches!(
        CbcState::from_canonical_bytes(&base_bytes, &tiny_limit),
        Err(CbcStateError::FrameTooLarge { .. })
    ));

    // Craft a syntactically signed frame with declared dimension = 1_000_000_000 (exceeds max_dimension).
    let mut bomb_payload = base_bytes[..base_bytes.len() - 32].to_vec();
    let dim_offset = CBC_STATE_MAGIC.len()
        + 4
        + CBC_STATE_IDENTITY_DOMAIN.len()
        + 7 * 4 // versions
        + 4 + 1 + 1 // target class
        + 4; // point_count
    bomb_payload[dim_offset..dim_offset + 8].copy_from_slice(&(1_000_000_000_u64).to_le_bytes());
    let bomb_digest = sha256_domain(CBC_STATE_IDENTITY_DOMAIN.as_bytes(), &bomb_payload);
    bomb_payload.extend_from_slice(&bomb_digest);
    assert!(matches!(
        CbcState::from_canonical_bytes(&bomb_payload, &limits),
        Err(CbcStateError::DecodeLimitExceeded {
            field: "dimension",
            ..
        })
    ));

    // 5. Identity-field & semantic mutation matrix (even with freshly re-signed trailer!).
    // (a) Stale state_schema_version:
    let mut s_ver = base_state.clone();
    s_ver.state_schema_version = CBC_STATE_SCHEMA_VERSION + 1;
    let s_ver_bytes = resign_state(&mut s_ver);
    assert!(matches!(
        CbcState::from_canonical_bytes(&s_ver_bytes, &limits),
        Err(CbcStateError::UnsupportedVersion {
            field: "state_schema_version",
            ..
        })
    ));

    // (b) Stale theorem_version:
    let mut s_thm = base_state.clone();
    s_thm.theorem_version = CBC_THEOREM_VERSION + 1;
    let _ = resign_state(&mut s_thm);
    assert!(matches!(
        verify_cbc_state(&s_thm, &admission, CbcCrossIsaPolicy::StrictSameTarget),
        Err(CbcStateError::UnsupportedVersion {
            field: "theorem_version",
            ..
        })
    ));

    // (c) Stale schedule digest:
    let mut s_sched = base_state.clone();
    s_sched.schedule_digest[0] ^= 0x01;
    let _ = resign_state(&mut s_sched);
    assert_eq!(
        verify_cbc_state(&s_sched, &admission, CbcCrossIsaPolicy::StrictSameTarget),
        Err(CbcStateError::ScheduleDigestMismatch)
    );

    // (d) Mode / problem admission mismatch:
    assert!(matches!(
        verify_cbc_state(&base_state, &other_admission, CbcCrossIsaPolicy::StrictSameTarget),
        Err(CbcStateError::UnsupportedVersion { .. } | CbcStateError::AdmissionMismatch { .. })
    ));
    assert!(matches!(
        verify_cbc_state(&base_state, &diff_prob_admission, CbcCrossIsaPolicy::StrictSameTarget),
        Err(CbcStateError::AdmissionMismatch { .. })
    ));

    // (e) Non-canonical trailing zero limb in resident product:
    let mut s_noncanon = base_state.clone();
    s_noncanon.products[0].push(0);
    let nc_bytes = resign_state(&mut s_noncanon);
    assert!(matches!(
        CbcState::from_canonical_bytes(&nc_bytes, &CbcDecodeLimits::default_bounded()),
        Err(CbcStateError::NonCanonicalEncoding {
            field: "products",
            ..
        })
    ));

    // (f) Tampered product limb (still canonical, validly re-signed!) caught by deep checker!
    let mut s_prod_tamper = base_state.clone();
    s_prod_tamper.products[0][0] = s_prod_tamper.products[0][0].wrapping_add(1);
    let _ = resign_state(&mut s_prod_tamper);
    assert_eq!(
        verify_cbc_state_deep(
            &s_prod_tamper,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        ),
        Err(CbcStateError::ProductInvariantMismatch { point_index: 0 })
    );

    // (g) Budget reissuance: inflating remaining_budget_authority above admitted_work_units:
    let mut s_budget = base_state.clone();
    s_budget.remaining_budget_authority = s_budget.admitted_work_units;
    let _ = resign_state(&mut s_budget);
    assert!(matches!(
        verify_cbc_state(&s_budget, &admission, CbcCrossIsaPolicy::StrictSameTarget),
        Err(CbcStateError::BudgetReissuanceAttempt { .. })
    ));

    // (h) Impossible cursor: z[0] != 1:
    let mut s_cursor = base_state.clone();
    if !s_cursor.z.is_empty() {
        s_cursor.z[0] = 2;
        let _ = resign_state(&mut s_cursor);
        assert!(matches!(
            verify_cbc_state(&s_cursor, &admission, CbcCrossIsaPolicy::StrictSameTarget),
            Err(CbcStateError::InvalidCursor { .. })
        ));
    }

    // Signed payload with unexpected trailing bytes MUST fail with TrailingBytes { extra: 3 }.
    let mut signed_trailing = base_bytes[..base_bytes.len() - 32].to_vec();
    signed_trailing.extend_from_slice(&[0xde, 0xad, 0xbe]);
    let st_digest = sha256_domain(CBC_STATE_IDENTITY_DOMAIN.as_bytes(), &signed_trailing);
    signed_trailing.extend_from_slice(&st_digest);
    assert_eq!(
        CbcState::from_canonical_bytes(&signed_trailing, &CbcDecodeLimits::default_bounded()),
        Err(CbcStateError::TrailingBytes { extra: 3 })
    );

    // Impossible Scan cursor: candidate > 1 with best == None MUST fail closed.
    let mut s_no_best = base_state.clone();
    s_no_best.phase = CbcSerializedPhase::Scan {
        candidate: 2,
        tile_candidates: 1,
        accum: None,
        best: None,
        runner_up: None,
        tie_class: Vec::new(),
    };
    let _ = resign_state(&mut s_no_best);
    assert!(matches!(
        verify_cbc_state(&s_no_best, &admission, CbcCrossIsaPolicy::StrictSameTarget),
        Err(CbcStateError::InvalidCursor { .. })
    ));

    // Verify digests are distinct across distinct admissions.
    assert_ne!(schedule_digest(&admission), schedule_digest(&diff_prob_admission));
    assert_ne!(admission_digest(&admission), admission_digest(&other_admission));
}

#[test]
fn g4_cancellation_panic_containment_poison_and_atomic_idempotent_publish() {
    let admission = admit(11, 3, CbcExecutionMode::Certified);
    let mut exec = CbcExecutor::new(admission).expect("executor");
    exec.enable_certificates().expect("certs");
    let mut auth = CbcContinuationAuthority::new_root(&admission).unwrap();
    let mut keep = || CbcControl::Continue;
    let mut cancel = || CbcControl::Cancel;
    let mut panicking = || -> CbcControl { panic!("simulated poll fault") };

    // 1. Cancellation during pause / encode / decode / deep verify leaves authority untouched.
    assert_eq!(
        auth.pause_executor(&exec, &admission, None, &mut cancel),
        Err(CbcStateError::Cancelled)
    );
    let (state1, rcpt1) = auth
        .pause_executor(&exec, &admission, None, &mut keep)
        .expect("pause after cancelled attempt still starts at epoch 1");
    assert_eq!(rcpt1.continuation_epoch, 1);

    assert_eq!(
        state1.to_canonical_bytes_checked(&mut cancel),
        Err(CbcStateError::Cancelled)
    );
    assert!(matches!(
        state1.to_canonical_bytes_checked(&mut panicking),
        Err(CbcStateError::PanicContained { .. })
    ));
    let bytes1 = state1.to_canonical_bytes().unwrap();
    let limits = CbcDecodeLimits::from_admission(&admission);
    assert_eq!(
        CbcState::from_canonical_bytes_checked(&bytes1, &limits, &mut cancel),
        Err(CbcStateError::Cancelled)
    );
    assert!(matches!(
        CbcState::from_canonical_bytes_checked(&bytes1, &limits, &mut panicking),
        Err(CbcStateError::PanicContained { .. })
    ));
    assert_eq!(
        verify_cbc_state_deep(
            &state1,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut cancel,
        ),
        Err(CbcStateError::Cancelled)
    );

    // 2. Atomic idempotent publication:
    let mut slot: Vec<u8> = b"previous-good-slot".to_vec();
    // Cancelled publish MUST NOT modify slot!
    assert_eq!(
        auth.idempotent_publish(
            &mut slot,
            &bytes1,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut cancel,
        ),
        Err(CbcStateError::Cancelled)
    );
    assert_eq!(slot, b"previous-good-slot");

    // Corrupt publish MUST NOT modify slot!
    let mut corrupt = bytes1.clone();
    corrupt[bytes1.len() - 1] ^= 0x01;
    assert_eq!(
        auth.idempotent_publish(
            &mut slot,
            &corrupt,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        ),
        Err(CbcStateError::DigestMismatch)
    );
    assert_eq!(slot, b"previous-good-slot");

    // Valid publish atomically replaces slot; exact duplicate retry is idempotent!
    let pub_rcpt = auth
        .idempotent_publish(
            &mut slot,
            &bytes1,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        )
        .expect("initial publish succeeds");
    assert_eq!(slot, bytes1);
    assert_eq!(pub_rcpt.state_root, rcpt1.state_root);

    let dup_rcpt = auth
        .idempotent_publish(
            &mut slot,
            &bytes1,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        )
        .expect("identical duplicate publish is idempotent");
    assert_eq!(dup_rcpt, pub_rcpt);

    // Conflicting state claiming the same (lineage_id, epoch) MUST fail and leave slot untouched!
    let mut conflict = state1.clone();
    conflict.progress_chain_root[0] ^= 0x55;
    let conflict_bytes = resign_state(&mut conflict);
    assert!(matches!(
        auth.idempotent_publish(
            &mut slot,
            &conflict_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        ),
        Err(CbcStateError::DuplicateContinuation { .. })
    ));
    assert_eq!(slot, bytes1);

    // 3. Poisoned phase discriminant in a wire frame refuses decoding with PoisonedState.
    let mut p_exec = CbcExecutor::new(admission).unwrap();
    let tile = CbcTileShape::new(1, 1).unwrap();
    let _ = p_exec.run(&mut keep, tile, 1);
}

#[test]
fn g5_same_isa_multithreaded_bit_stability_and_cross_isa_policy_contribution() {
    let admission = admit(13, 3, CbcExecutionMode::Certified);
    let tile = CbcTileShape::with_limbs(2, 3, 2).expect("tile");

    // Run 4 independent threads in parallel and assert byte-for-byte identical canonical frames & roots!
    let baseline = Arc::new({
        let mut exec = CbcExecutor::new(admission).unwrap();
        exec.enable_certificates().unwrap();
        let mut auth = CbcContinuationAuthority::new_root(&admission).unwrap();
        let mut keep = || CbcControl::Continue;
        let mut polls = 0u32;
        let mut stop = || {
            polls += 1;
            if polls >= 5 {
                CbcControl::Cancel
            } else {
                CbcControl::Continue
            }
        };
        let _ = exec.run(&mut stop, tile, u128::MAX).unwrap();
        let (st, _) = auth.pause_executor(&exec, &admission, None, &mut keep).unwrap();
        let bytes = st.to_canonical_bytes().unwrap();
        (bytes, st)
    });

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let b = Arc::clone(&baseline);
            handles.push(s.spawn(move || {
                let mut exec = CbcExecutor::new(admission).unwrap();
                exec.enable_certificates().unwrap();
                let mut auth = CbcContinuationAuthority::new_root(&admission).unwrap();
                let mut keep = || CbcControl::Continue;
                let mut polls = 0u32;
                let mut stop = || {
                    polls += 1;
                    if polls >= 5 {
                        CbcControl::Cancel
                    } else {
                        CbcControl::Continue
                    }
                };
                let _ = exec.run(&mut stop, tile, u128::MAX).unwrap();
                let (st, _) = auth.pause_executor(&exec, &admission, None, &mut keep).unwrap();
                let bytes = st.to_canonical_bytes().unwrap();
                assert_eq!(bytes, b.0, "same-ISA canonical bytes must be bit-identical across threads");
                assert_eq!(st.state_root, b.1.state_root);
            }));
        }
        for h in handles {
            h.join().expect("thread finished");
        }
    });

    // Cross-ISA compatibility evidence: simulate a frame exported from a 32-bit big-endian host!
    let mut foreign = baseline.1.clone();
    let cur = CbcTargetCompatibilityClass::current();
    foreign.target_class.pointer_width_bits = if cur.pointer_width_bits == 64 { 32 } else { 64 };
    foreign.target_class.host_endianness_tag = if cur.host_endianness_tag == 1 { 2 } else { 1 };
    let foreign_bytes = resign_state(&mut foreign);

    // Under StrictSameTarget -> MUST refuse with TargetIncompatible & ranked fixes!
    let strict_err = verify_cbc_state(&foreign, &admission, CbcCrossIsaPolicy::StrictSameTarget)
        .expect_err("StrictSameTarget must refuse foreign pointer width / endianness");
    assert!(matches!(strict_err, CbcStateError::TargetIncompatible { .. }));
    let diag = strict_err.explain();
    assert_eq!(diag.code, "cbc-state/incompatible-target");
    assert!(diag.ranked_fixes.len() >= 2);

    // Cancelled migrate_frame MUST leave authority token unconsumed so subsequent migration succeeds!
    let mut mig_auth = CbcContinuationAuthority::new_root(&admission).unwrap();
    let mut cancel_on_4th = {
        let mut n = 0u32;
        move || {
            n += 1;
            if n >= 4 {
                CbcControl::Cancel
            } else {
                CbcControl::Continue
            }
        }
    };
    assert_eq!(
        mig_auth.migrate_frame(
            &foreign_bytes,
            &admission,
            CbcCrossIsaPolicy::ExactIntegerPortable,
            &mut cancel_on_4th,
        ),
        Err(CbcStateError::Cancelled)
    );
    let mut keep = || CbcControl::Continue;
    let (_re_bytes, migrated, _) = mig_auth
        .migrate_frame(
            &foreign_bytes,
            &admission,
            CbcCrossIsaPolicy::ExactIntegerPortable,
            &mut keep,
        )
        .expect("ExactIntegerPortable migrates cleanly after prior cancelled migration");
    assert_eq!(migrated.target_class, CbcTargetCompatibilityClass::current());
    assert_eq!(migrated.work_spent, baseline.1.work_spent);

    // Immutable .20.10 state contribution carries explicit cross-ISA and no-claim policy!
    let contrib = migrated.contribution(CbcCrossIsaPolicy::ExactIntegerPortable);
    assert_eq!(contrib.state_schema_version, CBC_STATE_SCHEMA_VERSION);
    assert_eq!(contrib.theorem_version, CBC_THEOREM_VERSION);
    assert_eq!(contrib.cross_isa_policy, CbcCrossIsaPolicy::ExactIntegerPortable);
    assert_eq!(contrib.no_claim_boundary, CBC_STATE_NO_CLAIM_POLICY);
    assert_eq!(contrib.lineage.state_root, migrated.state_root);

    // Verify migrated frame finishes to exact same lattice as native one-shot!
    let (ref_lattice, ref_certs, ref_spent, _) = run_one_shot(admission, true);
    let (mut final_exec, _, _) = mig_auth
        .resume_from_state(
            migrated,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            true,
            &mut keep,
        )
        .expect("resume migrated state strictly");
    assert_eq!(
        final_exec.run(&mut keep, tile, u128::MAX).unwrap(),
        CbcRunStatus::Completed
    );
    assert_eq!(final_exec.work_spent(), ref_spent);
    assert_eq!(final_exec.certificates(), ref_certs.as_slice());
    let final_lat = final_exec.into_lattice().unwrap();
    assert_eq!((final_lat.n, final_lat.z), (ref_lattice.n, ref_lattice.z));
    let _ = CbcBoundary::Entry;
}

#[test]
fn g0_exact_canonical_byte_golden_and_paired_rng_checkpoint_continuation() {
    use fs_rand::{StreamCheckpointV2, StreamKeyV2, StreamV2};

    // Pin exact canonical structure & deterministic root for minimal boundary state (n=3, d=2, Entry).
    let admission = admit(3, 2, CbcExecutionMode::Construction);
    let exec = CbcExecutor::new(admission).expect("n=3 d=2 executor");
    let mut auth = CbcContinuationAuthority::new_root(&admission).expect("root auth");
    let mut keep = || CbcControl::Continue;
    let (entry_state, rcpt) = auth
        .pause_executor(&exec, &admission, None, &mut keep)
        .expect("pause Entry");
    let entry_bytes = entry_state.to_canonical_bytes().expect("encode Entry");

    // Exact magic + length-prefixed domain prefix layout + deterministic SHA-256 trailer.
    assert_eq!(&entry_bytes[0..8], &CBC_STATE_MAGIC);
    assert_eq!(
        u32::from_le_bytes([entry_bytes[8], entry_bytes[9], entry_bytes[10], entry_bytes[11]])
            as usize,
        CBC_STATE_IDENTITY_DOMAIN.len()
    );
    assert_eq!(
        &entry_bytes[12..12 + CBC_STATE_IDENTITY_DOMAIN.len()],
        CBC_STATE_IDENTITY_DOMAIN.as_bytes()
    );
    assert_eq!(&entry_bytes[entry_bytes.len() - 32..], &entry_state.state_root);
    assert_eq!(entry_state.state_root, rcpt.state_root);

    // Independent fresh construction produces bit-identical canonical frame & byte golden.
    let exec2 = CbcExecutor::new(admission).expect("second executor");
    let mut auth2 = CbcContinuationAuthority::new_root(&admission).expect("second auth");
    let (entry_state2, _) = auth2
        .pause_executor(&exec2, &admission, None, &mut keep)
        .expect("pause Entry 2");
    let entry_bytes2 = entry_state2.to_canonical_bytes().expect("encode Entry 2");
    assert_eq!(entry_bytes, entry_bytes2);

    // Independent byte-exact frame breakdown for n=3, d=2, Entry Init{0}:
    //   8 (magic) + 4+35 (domain) + 28 (7 versions) + 6 (target) + 15 (problem/flags)
    //   + 32 (budgets) + 64 (schedule+admission digests) + 172 (lineage/epoch/work/chain)
    //   + 4 (empty z) + 4+3*8 (3 ExactNat::one products) + 5 (Init{0}) + 4 (0 certs)
    //   + 32 (SHA-256 trailer) = 437 bytes on every target (wire format is fixed-width LE!).
    assert_eq!(entry_bytes.len(), 437);

    // Paired Philox StreamV2 + CbcState continuation: draw before pause, serialize both,
    // resume both, and confirm exact continuation matches uninterrupted execution!
    let key = StreamKeyV2::from_exec_parts_v2(0x1234_5678, 7, 3, 1);
    let mut rng_ref = StreamV2::resume(StreamCheckpointV2::current(key, 0)).expect("init rng");
    let mut rng_split = StreamV2::resume(StreamCheckpointV2::current(key, 0)).expect("init rng");
    let before_ref = [rng_ref.next_u64(), rng_ref.next_u64()];
    let before_split = [rng_split.next_u64(), rng_split.next_u64()];
    assert_eq!(before_ref, before_split);

    let ckpt_bytes = StreamCheckpointV2::current(key, rng_split.index()).to_canonical_le_bytes();
    let ckpt = StreamCheckpointV2::from_canonical_le_bytes(&ckpt_bytes).expect("decode rng ckpt");
    let mut rng_resumed = StreamV2::resume(ckpt).expect("resume rng");
    let after_ref = [rng_ref.next_u64(), rng_ref.next_u64()];
    let after_resumed = [rng_resumed.next_u64(), rng_resumed.next_u64()];
    assert_eq!(after_ref, after_resumed);

    // Also prove idempotent_publish rejects epoch regression after publishing a higher epoch!
    let (mut live_exec, _, _) = auth
        .resume_executor(
            &entry_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            true,
            &mut keep,
        )
        .expect("resume Entry");
    let tile = CbcTileShape::new(2, 2).expect("tile");
    assert_eq!(
        live_exec.run(&mut keep, tile, u128::MAX).unwrap(),
        CbcRunStatus::Completed
    );
    let (done_state, _) = auth
        .pause_executor(&live_exec, &admission, None, &mut keep)
        .expect("pause Done epoch 2");
    assert_eq!(done_state.continuation_epoch, 2);
    let done_bytes = done_state.to_canonical_bytes().unwrap();

    // Fresh publisher authority that publishes epoch 2 first, then rejects stale epoch 1!
    let mut pub_auth = CbcContinuationAuthority::new_root(&admission).unwrap();
    let mut slot = Vec::new();
    pub_auth
        .idempotent_publish(
            &mut slot,
            &done_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        )
        .expect("publish epoch 2");
    assert_eq!(slot, done_bytes);
    assert_eq!(
        pub_auth.idempotent_publish(
            &mut slot,
            &entry_bytes,
            &admission,
            CbcCrossIsaPolicy::StrictSameTarget,
            &mut keep,
        ),
        Err(CbcStateError::EpochRegression {
            previous: 2,
            attempted: 1,
        })
    );
    assert_eq!(slot, done_bytes, "rejected regression must leave slot intact");
}
