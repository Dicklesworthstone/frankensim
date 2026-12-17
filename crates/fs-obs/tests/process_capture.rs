//! Process-capture conformance tests for bounded queues, loss accounting,
//! cancellation, durable closure, and retained failure evidence.

use fs_obs::process::{
    BackpressureReason, CaptureCancellation, CaptureDecision, CriticalFailureReason,
    DurableArtifactPointer, FinalReceiptId, LossReason, ProcessCapture, ProcessCapturePolicy,
    ProcessClosure, ProcessEventClass, ProcessFrame, ProcessId, ProcessStream, ProcessTermination,
    SinkAvailability, SinkFailure,
};
use fs_obs::{
    DomainApplicability, Emitter, EpistemicGrade, EventKind, EvidenceCompleteness,
    EvidenceIntegrity, ExecutionDisposition, OperationalSupport, PredicateOutcome, PromotionEffect,
    ReceiptScope, ScopedReceiptOutcome, Severity, lint_failure_record, validate_line,
};

fn process() -> ProcessId {
    ProcessId::new("worker-7").expect("fixture process identity")
}

fn policy(
    queue_capacity: usize,
    gap_capacity: usize,
    max_inline_bytes: usize,
    telemetry_sample_every: u64,
) -> ProcessCapturePolicy {
    ProcessCapturePolicy::new(
        7,
        queue_capacity,
        gap_capacity,
        max_inline_bytes,
        telemetry_sample_every,
    )
    .expect("bounded fixture policy")
}

fn frame(
    stream: ProcessStream,
    ordinal: u64,
    class: ProcessEventClass,
    payload: &[u8],
) -> ProcessFrame {
    ProcessFrame::new(process(), stream, ordinal, class, Severity::Info, payload)
        .expect("valid fixture frame")
}

#[test]
fn constructors_reject_unbounded_or_ambiguous_state() {
    for args in [
        (0, 1, 1, 1, 1),
        (1, 0, 1, 1, 1),
        (1, 1, 0, 1, 1),
        (1, 1, 1, 0, 1),
        (1, 1, 1, 1, 0),
    ] {
        assert!(ProcessCapturePolicy::new(args.0, args.1, args.2, args.3, args.4).is_err());
    }
    assert!(ProcessId::new("").is_err());
    assert!(ProcessId::new("bad\nidentity").is_err());
    assert!(
        ProcessFrame::new(
            process(),
            ProcessStream::Stdout,
            0,
            ProcessEventClass::Critical,
            Severity::Error,
            b"closure".to_vec(),
        )
        .is_err()
    );
    assert!(DurableArtifactPointer::committed("artifact", "not-a-hex-digest").is_err());
}

#[test]
fn critical_frames_backpressure_and_never_become_lossy_gaps() {
    let mut capture = ProcessCapture::new(policy(1, 2, 64, 1));
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stdout,
                1,
                ProcessEventClass::Critical,
                b"first"
            ),
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        ),
        CaptureDecision::Enqueued { ordinal: 1, .. }
    ));
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stdout,
                2,
                ProcessEventClass::Critical,
                b"closure"
            ),
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        ),
        CaptureDecision::Backpressure {
            reason: BackpressureReason::QueueCapacity,
            ..
        }
    ));
    assert_eq!(capture.frame_len(), 1);
    assert_eq!(capture.gap_len(), 0);
    assert_eq!(capture.metrics().dropped_frames, 0);
}

#[test]
fn cancelled_critical_backpressure_demotes_only_closure_dimensions() {
    let mut capture = ProcessCapture::new(policy(1, 2, 64, 1));
    let _ = capture.offer(
        frame(
            ProcessStream::Stdout,
            1,
            ProcessEventClass::Diagnostic,
            b"fills",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    let decision = capture.offer(
        frame(
            ProcessStream::Stderr,
            1,
            ProcessEventClass::Critical,
            b"proof",
        ),
        CaptureCancellation::Requested,
        SinkAvailability::Ready,
    );
    let CaptureDecision::CriticalFailure { failure, .. } = decision else {
        panic!("cancelled critical pressure must fail closed");
    };
    assert_eq!(
        failure.reason,
        CriticalFailureReason::CancelledWhileBackpressured(BackpressureReason::QueueCapacity)
    );

    let mut outcome = ScopedReceiptOutcome {
        scope: ReceiptScope::Operation,
        receipt: "receipt-1".into(),
        disposition: ExecutionDisposition::Completed,
        predicate: PredicateOutcome::Satisfied,
        evidence_methods: "conformance".into(),
        grade: EpistemicGrade::Verified,
        applicability: DomainApplicability::InDomain,
        support: OperationalSupport::Supported,
        completeness: EvidenceCompleteness::Complete,
        integrity: EvidenceIntegrity::Intact,
        promotion: PromotionEffect::Promoted,
        detail: String::new(),
    };
    failure.impact.apply_to(&mut outcome);
    assert_eq!(outcome.completeness, EvidenceCompleteness::Incomplete);
    assert_eq!(outcome.integrity, EvidenceIntegrity::Unchecked);
    assert_eq!(outcome.promotion, PromotionEffect::Demoted);
    assert_eq!(outcome.disposition, ExecutionDisposition::Completed);
    assert_eq!(outcome.predicate, PredicateOutcome::Satisfied);
}

#[test]
fn diagnostic_queue_loss_is_quantified_and_contiguous_gaps_coalesce() {
    let mut capture = ProcessCapture::new(policy(1, 1, 64, 1));
    let _ = capture.offer(
        frame(
            ProcessStream::Stderr,
            1,
            ProcessEventClass::Diagnostic,
            b"kept",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    for ordinal in 2..=4 {
        assert_eq!(
            capture.offer(
                frame(
                    ProcessStream::Stderr,
                    ordinal,
                    ProcessEventClass::Diagnostic,
                    b"dropped",
                ),
                CaptureCancellation::Running,
                SinkAvailability::Ready,
            ),
            CaptureDecision::Dropped {
                ordinal,
                reason: LossReason::QueueCapacity,
            }
        );
    }
    assert_eq!(capture.gap_len(), 1);
    let gap = capture.pop_gap().expect("coalesced gap");
    assert_eq!((gap.first_ordinal, gap.last_ordinal), (2, 4));
    assert_eq!(
        (gap.original_count, gap.emitted_count, gap.dropped_count),
        (3, 0, 3)
    );
    assert_eq!(gap.omitted_inline_bytes, 21);
    assert_eq!(gap.lost_bytes(), 21);
    assert_eq!(gap.policy_version, 7);
}

#[test]
fn telemetry_sampling_is_deterministic_and_explicit() {
    let mut capture = ProcessCapture::new(policy(8, 8, 64, 3));
    for ordinal in 1..=7 {
        let decision = capture.offer(
            frame(
                ProcessStream::Stdout,
                ordinal,
                ProcessEventClass::Telemetry,
                &[ordinal as u8],
            ),
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        );
        if matches!(ordinal, 1 | 4 | 7) {
            assert!(matches!(decision, CaptureDecision::Enqueued { .. }));
        } else {
            assert_eq!(
                decision,
                CaptureDecision::Dropped {
                    ordinal,
                    reason: LossReason::PolicySampling,
                }
            );
        }
    }
    assert_eq!(capture.metrics().enqueued_frames, 3);
    assert_eq!(capture.metrics().dropped_frames, 4);
    assert_eq!(capture.gap_len(), 2, "2-3 and 5-6 form two ranges");
}

#[test]
fn full_gap_ledger_backpressures_instead_of_hiding_loss() {
    let mut capture = ProcessCapture::new(policy(1, 1, 64, 2));
    let _ = capture.offer(
        frame(
            ProcessStream::Stdout,
            1,
            ProcessEventClass::Critical,
            b"fills",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stdout,
                2,
                ProcessEventClass::Telemetry,
                b"sampled"
            ),
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        ),
        CaptureDecision::Dropped { .. }
    ));
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stderr,
                1,
                ProcessEventClass::Diagnostic,
                b"different-gap",
            ),
            CaptureCancellation::Running,
            SinkAvailability::Failed(SinkFailure::BrokenPipe),
        ),
        CaptureDecision::Backpressure {
            reason: BackpressureReason::GapLedgerCapacity,
            ..
        }
    ));
    assert_eq!(capture.metrics().dropped_frames, 1);
}

#[test]
fn oversized_critical_payload_requires_committed_durable_detail() {
    let mut capture = ProcessCapture::new(policy(2, 2, 4, 1));
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stdout,
                1,
                ProcessEventClass::Critical,
                b"proof-payload",
            ),
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        ),
        CaptureDecision::Backpressure {
            reason: BackpressureReason::DurableSpillRequired,
            ..
        }
    ));

    let pointer = DurableArtifactPointer::committed(
        "artifact://process/worker-7/stdout/1",
        "0123456789abcdef0123456789abcdef",
    )
    .expect("committed fixture pointer");
    let durable = frame(
        ProcessStream::Stdout,
        1,
        ProcessEventClass::Critical,
        b"proof-payload",
    )
    .with_committed_artifact(pointer.clone());
    assert_eq!(
        capture.offer(
            durable,
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        ),
        CaptureDecision::Enqueued {
            ordinal: 1,
            omitted_inline_bytes: 9,
            durably_spilled: true,
        }
    );
    let queued = capture.pop_frame().expect("durable queue record");
    assert_eq!(queued.payload(), b"proo");
    assert_eq!(queued.original_bytes(), 13);
    assert_eq!(queued.artifact(), Some(&pointer));
    let gap = capture.pop_gap().expect("inline spill accounting");
    assert_eq!(gap.reason, LossReason::DurableSpill);
    assert_eq!(gap.omitted_inline_bytes, 9);
    assert_eq!(gap.lost_bytes(), 0);
}

#[test]
fn diagnostic_truncation_without_artifact_declares_byte_loss() {
    let mut capture = ProcessCapture::new(policy(2, 2, 3, 1));
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stderr,
                1,
                ProcessEventClass::Diagnostic,
                b"abcdef",
            ),
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        ),
        CaptureDecision::Enqueued {
            omitted_inline_bytes: 3,
            durably_spilled: false,
            ..
        }
    ));
    assert_eq!(
        capture.pop_frame().expect("queued prefix").payload(),
        b"abc"
    );
    let gap = capture.pop_gap().expect("explicit truncation gap");
    assert_eq!(gap.reason, LossReason::InlineLimit);
    assert_eq!((gap.emitted_count, gap.dropped_count), (1, 0));
    assert_eq!(gap.lost_bytes(), 3);
}

#[test]
fn hostile_binary_payloads_are_opaque_and_stream_ordinals_are_independent() {
    let mut capture = ProcessCapture::new(policy(4, 4, 64, 1));
    let hostile = [0, 0xff, b'\n', b'\r', b'"', b'\\'];
    let _ = capture.offer(
        frame(
            ProcessStream::Stdout,
            1,
            ProcessEventClass::Diagnostic,
            &hostile,
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    let _ = capture.offer(
        frame(
            ProcessStream::Stderr,
            1,
            ProcessEventClass::Diagnostic,
            b"stderr",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    assert_eq!(
        capture.pop_frame().expect("stdout frame").payload(),
        hostile
    );
    assert_eq!(
        capture.pop_frame().expect("stderr frame").stream(),
        ProcessStream::Stderr
    );

    let CaptureDecision::Rejected { error, .. } = capture.offer(
        frame(
            ProcessStream::Stdout,
            1,
            ProcessEventClass::Diagnostic,
            b"fork",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    ) else {
        panic!("duplicate ordinal must refuse");
    };
    assert_eq!((error.previous, error.received), (1, 1));
}

#[test]
fn captured_binary_frame_projects_to_one_typed_canonical_event() {
    let pointer = DurableArtifactPointer::committed(
        "artifact://process/worker-7/stderr/1",
        "0123456789abcdef0123456789abcdef",
    )
    .expect("committed fixture pointer");
    let frame = ProcessFrame::new(
        process(),
        ProcessStream::Stderr,
        1,
        ProcessEventClass::Critical,
        Severity::Error,
        vec![0, 0xff, b'\n'],
    )
    .expect("valid binary frame")
    .with_committed_artifact(pointer);
    let mut emitter = Emitter::new("capture-session", "worker-7");
    let event = frame.into_event(&mut emitter, Some(99));

    assert_eq!(event.severity, Severity::Error);
    assert!(matches!(&event.kind, EventKind::ProcessFrame { .. }));
    assert_eq!(event.kind.kind_name(), "process_frame");
    lint_failure_record(&event).expect("typed frame stays lint-valid");
    let line = event.to_jsonl();
    validate_line(&line).expect("typed frame stays schema-valid");
    assert_eq!(
        line,
        "{\"v\":1,\"session\":\"capture-session\",\"scope\":\"worker-7\",\"seq\":0,\
         \"severity\":\"error\",\"kind\":\"process_frame\",\"payload\":{\
         \"process\":\"worker-7\",\"stream\":\"stderr\",\"ordinal\":1,\"class\":\"critical\",\
         \"payload_hex\":\"00ff0a\",\"original_bytes\":3,\
         \"artifact\":\"artifact://process/worker-7/stderr/1\",\
         \"artifact_content_hash\":\"0123456789abcdef0123456789abcdef\"},\"wall_ns\":99}"
    );
}

#[test]
fn quantified_gap_projects_counts_policy_and_explicit_absent_artifact() {
    let mut capture = ProcessCapture::new(policy(2, 2, 3, 1));
    let decision = capture.offer(
        frame(
            ProcessStream::Stdout,
            1,
            ProcessEventClass::Diagnostic,
            b"abcdef",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    assert!(matches!(decision, CaptureDecision::Enqueued { .. }));
    let gap = capture.pop_gap().expect("inline truncation gap");
    let mut emitter = Emitter::new("capture-session", "worker-7");
    let event = gap.into_event(&mut emitter, None);

    assert_eq!(event.severity, Severity::Warn);
    assert!(matches!(&event.kind, EventKind::ProcessGap { .. }));
    assert_eq!(event.kind.kind_name(), "process_gap");
    lint_failure_record(&event).expect("balanced gap stays lint-valid");
    let line = event.to_jsonl();
    validate_line(&line).expect("typed gap stays schema-valid");
    assert_eq!(
        line,
        "{\"v\":1,\"session\":\"capture-session\",\"scope\":\"worker-7\",\"seq\":0,\
         \"severity\":\"warn\",\"kind\":\"process_gap\",\"payload\":{\
         \"process\":\"worker-7\",\"stream\":\"stdout\",\"class\":\"diagnostic\",\
         \"first_ordinal\":1,\"last_ordinal\":1,\"original_count\":1,\
         \"emitted_count\":1,\"dropped_count\":0,\"omitted_inline_bytes\":3,\
         \"reason\":\"inline_limit\",\"policy_version\":7,\"artifact\":null,\
         \"artifact_content_hash\":null}}"
    );
}

#[test]
fn malformed_typed_process_records_fail_the_event_lint() {
    let mut emitter = Emitter::new("capture-session", "worker-7");
    let gap = |original_count, emitted_count, dropped_count, reason, policy_version| {
        EventKind::ProcessGap {
            process: process(),
            stream: ProcessStream::Stdout,
            class: ProcessEventClass::Diagnostic,
            first_ordinal: 1,
            last_ordinal: 2,
            original_count,
            emitted_count,
            dropped_count,
            omitted_inline_bytes: 3,
            reason,
            policy_version,
            artifact: None,
        }
    };
    for kind in [
        gap(1, 1, 0, LossReason::InlineLimit, 7),
        gap(2, 1, 1, LossReason::InlineLimit, 0),
        gap(2, 2, 0, LossReason::DurableSpill, 7),
    ] {
        let event = emitter.emit(Severity::Warn, kind, None);
        assert!(
            lint_failure_record(&event).is_err(),
            "malformed typed process evidence must fail closed: {event:?}"
        );
    }

    let frame = emitter.emit(
        Severity::Info,
        EventKind::ProcessFrame {
            process: process(),
            stream: ProcessStream::Stderr,
            ordinal: 1,
            class: ProcessEventClass::Diagnostic,
            payload: b"four".to_vec(),
            original_bytes: 3,
            artifact: None,
        },
        None,
    );
    assert!(lint_failure_record(&frame).is_err());
}

#[test]
fn sink_failures_are_lossy_only_for_noncritical_classes() {
    let mut capture = ProcessCapture::new(policy(2, 2, 64, 1));
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stderr,
                1,
                ProcessEventClass::Critical,
                b"proof"
            ),
            CaptureCancellation::Running,
            SinkAvailability::Failed(SinkFailure::DiskExhausted),
        ),
        CaptureDecision::CriticalFailure {
            failure: fs_obs::process::CriticalCaptureFailure {
                reason: CriticalFailureReason::Sink(SinkFailure::DiskExhausted),
                ..
            },
            ..
        }
    ));
    assert_eq!(
        capture.offer(
            frame(
                ProcessStream::Stdout,
                1,
                ProcessEventClass::Diagnostic,
                b"detail"
            ),
            CaptureCancellation::Running,
            SinkAvailability::Failed(SinkFailure::BrokenPipe),
        ),
        CaptureDecision::Dropped {
            ordinal: 1,
            reason: LossReason::BrokenPipe,
        }
    );
    assert_eq!(
        capture.pop_gap().expect("sink gap").reason,
        LossReason::BrokenPipe
    );
}

#[test]
fn termination_never_substitutes_for_a_final_receipt() {
    let missing = ProcessClosure::reconcile(process(), ProcessTermination::Exited(0), None);
    let ProcessClosure::ObservationGap { impact, .. } = missing else {
        panic!("zero exit without receipt must remain a gap");
    };
    assert_eq!(impact.completeness, EvidenceCompleteness::Incomplete);
    assert_eq!(impact.integrity, EvidenceIntegrity::Unchecked);
    assert_eq!(impact.promotion, PromotionEffect::Demoted);

    let receipt = FinalReceiptId::new("operation-receipt-deadbeef").expect("receipt id");
    let reconciled = ProcessClosure::reconcile(
        process(),
        ProcessTermination::Signaled(15),
        Some(receipt.clone()),
    );
    assert!(matches!(
        reconciled,
        ProcessClosure::Reconciled {
            termination: ProcessTermination::Signaled(15),
            final_receipt,
            ..
        } if final_receipt == receipt
    ));
}

// =========================================================================
// V.3.3 Burst volume, multi-sink fan-out, retention/disk exhaustion,
// durable-spill commit-before-pointer & crash recovery, pretty projection,
// and gap-count deletion mutation kills (i94v.7.3.3)
// =========================================================================

use fs_obs::process::{
    DurableSpillStage, ProcessAuditError, ProcessAuditGuardMask, SinkEndpointState,
    SpillCommitError, audit_process_stream, audit_process_stream_with_mask, evaluate_multi_sink,
    recover_durable_spills, render_process_event_pretty,
};

#[test]
fn burst_and_sustained_volume_stays_bounded_and_conserves_every_drop_and_byte() {
    let mut capture = ProcessCapture::new(policy(8, 8, 16, 4));
    let mut emitter = Emitter::new("burst-session", "worker-7");
    let mut emitted_events = Vec::new();

    // 4,000 burst telemetry + diagnostic frames with periodic drains.
    for ordinal in 1..=2_000u64 {
        let class = if ordinal % 5 == 0 {
            ProcessEventClass::Diagnostic
        } else {
            ProcessEventClass::Telemetry
        };
        let payload = if ordinal % 7 == 0 {
            b"oversized-payload-exceeding-16-bytes-cap".as_slice()
        } else {
            b"ok".as_slice()
        };
        let decision = capture.offer(
            frame(ProcessStream::Stdout, ordinal, class, payload),
            CaptureCancellation::Running,
            SinkAvailability::Ready,
        );
        if matches!(decision, CaptureDecision::Backpressure { .. }) {
            while let Some(g) = capture.pop_gap() {
                emitted_events.push(g.into_event(&mut emitter, None));
            }
            while let Some(f) = capture.pop_frame() {
                emitted_events.push(f.into_event(&mut emitter, None));
            }
            let retry = capture.offer(
                frame(ProcessStream::Stdout, ordinal, class, payload),
                CaptureCancellation::Running,
                SinkAvailability::Ready,
            );
            assert!(matches!(
                retry,
                CaptureDecision::Enqueued { .. } | CaptureDecision::Dropped { .. }
            ));
        }
        assert!(
            capture.frame_len() <= 8,
            "resident frames must stay bounded"
        );
        assert!(capture.gap_len() <= 8, "resident gaps must stay bounded");
        if ordinal % 25 == 0 {
            while let Some(f) = capture.pop_frame() {
                emitted_events.push(f.into_event(&mut emitter, None));
            }
            while let Some(g) = capture.pop_gap() {
                emitted_events.push(g.into_event(&mut emitter, None));
            }
        }
    }
    while let Some(f) = capture.pop_frame() {
        emitted_events.push(f.into_event(&mut emitter, None));
    }
    while let Some(g) = capture.pop_gap() {
        emitted_events.push(g.into_event(&mut emitter, None));
    }

    let metrics = capture.metrics();
    assert_eq!(metrics.original_frames, 2_000);
    assert_eq!(metrics.enqueued_frames + metrics.dropped_frames, 2_000);
    assert!(metrics.dropped_frames > 0);
    assert!(metrics.max_queue_depth <= 8);
    assert!(metrics.max_gap_depth <= 8);

    let closure = ProcessClosure::reconcile(
        process(),
        ProcessTermination::Exited(0),
        Some(FinalReceiptId::new("op-receipt-burst").expect("id")),
    );
    let audit = audit_process_stream(&emitted_events, metrics, &closure)
        .expect("full burst stream must conserve every drop and omitted byte");
    assert!(audit.closure_complete);
    assert_eq!(audit.accounted_dropped_frames, metrics.dropped_frames);
    assert_eq!(audit.accounted_omitted_bytes, metrics.omitted_inline_bytes);

    // Pretty CLI lines render directly from typed events.
    for ev in emitted_events.iter().take(10) {
        let pretty = render_process_event_pretty(ev).expect("typed process event renders pretty");
        assert!(pretty.starts_with("[frame ") || pretty.starts_with("[gap "));
    }
}

#[test]
fn multi_sink_dead_slow_and_retention_exhaustion_preserve_critical_honesty() {
    // 1. Optional mirror dead + required durable sink ready -> Critical STILL succeeds!
    let sinks_mirror_dead = [
        SinkEndpointState {
            sink_id: "ledger-durable".to_string(),
            availability: SinkAvailability::Ready,
            required_for_critical: true,
        },
        SinkEndpointState {
            sink_id: "tty-mirror".to_string(),
            availability: SinkAvailability::Failed(SinkFailure::BrokenPipe),
            required_for_critical: false,
        },
    ];
    let d_crit = evaluate_multi_sink(&sinks_mirror_dead, ProcessEventClass::Critical);
    assert_eq!(d_crit.effective, SinkAvailability::Ready);
    assert_eq!(d_crit.degraded_sinks.len(), 1);
    assert!(d_crit.failed_blocking_sinks.is_empty());

    // 2. Required durable sink hits RetentionBudgetExhausted -> Critical MUST fail closed!
    let sinks_required_dead = [
        SinkEndpointState {
            sink_id: "ledger-durable".to_string(),
            availability: SinkAvailability::Failed(SinkFailure::RetentionBudgetExhausted),
            required_for_critical: true,
        },
        SinkEndpointState {
            sink_id: "tty-mirror".to_string(),
            availability: SinkAvailability::Ready,
            required_for_critical: false,
        },
    ];
    let d_crit_fail = evaluate_multi_sink(&sinks_required_dead, ProcessEventClass::Critical);
    assert_eq!(
        d_crit_fail.effective,
        SinkAvailability::Failed(SinkFailure::RetentionBudgetExhausted)
    );
    let mut capture = ProcessCapture::new(policy(4, 4, 64, 1));
    assert!(matches!(
        capture.offer(
            frame(
                ProcessStream::Stdout,
                1,
                ProcessEventClass::Critical,
                b"proof-record",
            ),
            CaptureCancellation::Running,
            d_crit_fail.effective,
        ),
        CaptureDecision::CriticalFailure {
            failure: fs_obs::process::CriticalCaptureFailure {
                reason: CriticalFailureReason::Sink(SinkFailure::RetentionBudgetExhausted),
                ..
            },
            ..
        }
    ));

    // Meanwhile diagnostic traffic can still use the healthy mirror sink.
    let d_diag = evaluate_multi_sink(&sinks_required_dead, ProcessEventClass::Diagnostic);
    assert_eq!(d_diag.effective, SinkAvailability::Ready);

    // Empty sink list always fails closed.
    let d_empty = evaluate_multi_sink(&[], ProcessEventClass::Critical);
    assert_eq!(
        d_empty.effective,
        SinkAvailability::Failed(SinkFailure::Unavailable)
    );
}

#[test]
fn durable_spill_requires_commit_before_pointer_and_crash_recovery_flags_orphans() {
    let payload = b"large-proof-witness-content-0123456789";
    let staged_unflushed =
        DurableSpillStage::stage("artifact://spill/unflushed", payload).expect("stage");
    let expected = staged_unflushed.expected_hash().to_string();

    // Commit before durable flush MUST refuse!
    assert!(matches!(
        staged_unflushed.verify_and_commit(&expected, false),
        Err(SpillCommitError::NotDurablyFlushed { .. })
    ));

    // Commit with mismatched digest MUST refuse!
    let staged_bad_hash =
        DurableSpillStage::stage("artifact://spill/corrupt", payload).expect("stage");
    assert!(matches!(
        staged_bad_hash.verify_and_commit("deadbeefdeadbeef", true),
        Err(SpillCommitError::HashMismatch { .. })
    ));

    // Commit AFTER durable flush + exact hash match succeeds!
    let staged_ok = DurableSpillStage::stage("artifact://spill/ok", payload).expect("stage");
    let pointer = staged_ok
        .verify_and_commit(&expected, true)
        .expect("verified durable commit");

    // Crash recovery with one committed pointer and one uncommitted orphan staged spill.
    let orphan = DurableSpillStage::stage("artifact://spill/orphan", b"lost-on-crash").unwrap();
    let report = recover_durable_spills(&[pointer.clone()], &[orphan]);
    assert_eq!(report.recovered_committed, vec![pointer]);
    assert_eq!(
        report.uncommitted_orphans,
        vec!["artifact://spill/orphan".to_string()]
    );
    assert_eq!(report.lost_staged_bytes, 13);
    let impact = report
        .impact
        .expect("uncommitted orphan must demote closure");
    assert_eq!(impact.completeness, EvidenceCompleteness::Incomplete);
    assert_eq!(impact.integrity, EvidenceIntegrity::Unchecked);
    assert_eq!(impact.promotion, PromotionEffect::Demoted);
}

#[test]
fn favorable_gap_count_deletion_and_missing_receipt_mutation_kills() {
    let mut capture = ProcessCapture::new(policy(1, 4, 64, 1));
    let mut emitter = Emitter::new("mut-session", "worker-7");
    let _ = capture.offer(
        frame(
            ProcessStream::Stderr,
            1,
            ProcessEventClass::Diagnostic,
            b"kept",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    let _ = capture.offer(
        frame(
            ProcessStream::Stderr,
            2,
            ProcessEventClass::Diagnostic,
            b"drop-1",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );
    let _ = capture.offer(
        frame(
            ProcessStream::Stderr,
            3,
            ProcessEventClass::Diagnostic,
            b"drop-2",
        ),
        CaptureCancellation::Running,
        SinkAvailability::Ready,
    );

    let mut events = Vec::new();
    while let Some(f) = capture.pop_frame() {
        events.push(f.into_event(&mut emitter, None));
    }
    while let Some(g) = capture.pop_gap() {
        events.push(g.into_event(&mut emitter, None));
    }
    let metrics = capture.metrics();
    let good_closure = ProcessClosure::reconcile(
        process(),
        ProcessTermination::Exited(0),
        Some(FinalReceiptId::new("receipt-ok").unwrap()),
    );

    // Baseline passes.
    assert!(audit_process_stream(&events, metrics, &good_closure).is_ok());

    // Hostile mutation: delete the ProcessGap record to try to hide 2 dropped frames!
    let gap_deleted: Vec<_> = events
        .iter()
        .filter(|e| !matches!(e.kind, EventKind::ProcessGap { .. }))
        .cloned()
        .collect();
    assert!(matches!(
        audit_process_stream(&gap_deleted, metrics, &good_closure),
        Err(ProcessAuditError::DroppedCountMismatch {
            metrics_dropped: 2,
            emitted_gap_dropped: 0,
        })
    ));
    // Disabling the conservation guard lets the gap deletion slip through (proving the guard kills it).
    assert!(
        audit_process_stream_with_mask(
            &gap_deleted,
            metrics,
            &good_closure,
            ProcessAuditGuardMask {
                enforce_gap_count_conservation: false,
                ..ProcessAuditGuardMask::ALL
            }
        )
        .is_ok()
    );

    // Signal/host death without a final receipt -> closure_complete MUST be false under ALL,
    // and disabling enforce_final_receipt_reconciliation would falsely flip it green!
    let gap_closure = ProcessClosure::reconcile(process(), ProcessTermination::HostLost, None);
    let real = audit_process_stream(&events, metrics, &gap_closure).unwrap();
    let mutated = audit_process_stream_with_mask(
        &events,
        metrics,
        &gap_closure,
        ProcessAuditGuardMask {
            enforce_final_receipt_reconciliation: false,
            ..ProcessAuditGuardMask::ALL
        },
    )
    .unwrap();
    assert!(!real.closure_complete);
    assert!(real.impact.is_some());
    assert!(mutated.closure_complete);
    assert!(mutated.impact.is_none());
}
