//! Release gate for owner state, package descriptors, and immutable ledger migration.

use super::*;
use fs_exec::solver::{
    LegacySnapshotV1Adapter, LegacySolverStateV1, ResumableSolverV1, SolverProgress, StepVerdict,
    codec, drive_v1, envelope,
};
use fs_exec::{Budget, Cx, ExecMode, RunId, StreamKey};
use fs_ledger::session_registry::SolverCheckpointReceipt;
use fs_ledger::{KnownStateSemantics, LedgerError};
use fs_qty::json::{decode_json, to_json};
use fs_session::long_job::LongJobCheckpointOwner;
use fs_session::{DrainedLongJobState, LongJobExecution, PauseAcknowledgement, PauseRequestId};
use std::cell::Cell;

const KEY: &str = "ballistic-impact-run";
const SIBLING_KEY: &str = "ballistic-impact-sibling";
const INPUT: &str = "(machine.run ballistic-impact)";
const FIRST_PAUSE: &str = "first-impact-pause";
const SECOND_PAUSE: &str = "second-impact-pause";
const STEPS: u64 = 12;
const SEED: u64 = 0;
const STATE_BYTES: u64 = (envelope::HEADER_LEN + 32) as u64;
const LEGACY_QTY: &str = r#"{"schema_version":1,"value":8,"dims":[1,0,-2,0,0]}"#;

#[derive(Debug, Clone, Copy)]
struct ImpactState {
    tick: u64,
    impacts: u64,
    height: f64,
    velocity: f64,
}

impl LegacySolverStateV1 for ImpactState {
    const TYPE_ID_V1: u64 = u64::from_le_bytes(*b"E0IMPACT");
    const SCHEMA_VERSION_V1: u32 = 1;

    fn encode_v1(&self, encoder: &mut codec::Enc) {
        encoder.put_u64(self.tick);
        encoder.put_u64(self.impacts);
        encoder.put_f64(self.height);
        encoder.put_f64(self.velocity);
    }

    fn decode_v1(decoder: &mut codec::Dec<'_>) -> Result<Self, codec::CodecError> {
        Ok(Self {
            tick: decoder.get_u64()?,
            impacts: decoder.get_u64()?,
            height: decoder.get_f64()?,
            velocity: decoder.get_f64()?,
        })
    }
}

struct ImpactOwner {
    model: ResumableModelIdentity,
    descriptor: ReceiptSchemaDescriptor,
    law_version: u32,
    schema: u32,
    decodes: Cell<u64>,
    encodes: Cell<u64>,
}

impl LongJobCheckpointOwner for ImpactOwner {
    type State = ImpactState;
    type CodecError = String;

    fn kind(&self) -> LongJobKind {
        LongJobKind::HybridMachine
    }

    fn model(&self) -> &ResumableModelIdentity {
        &self.model
    }

    fn resume_descriptor(&self) -> &ReceiptSchemaDescriptor {
        &self.descriptor
    }

    fn state_semantics(&self) -> KnownStateSemantics<'_> {
        let mut implementation = Vec::with_capacity(64);
        implementation.extend_from_slice(self.model.contract_hash().as_bytes());
        implementation.extend_from_slice(self.model.code_hash().as_bytes());
        KnownStateSemantics {
            law_id: "mechanics.ballistic-impact",
            law_version: self.law_version,
            state_schema_version: self.schema,
            canonical_parameters_hash: self.model.model_instance_hash(),
            contract_and_code_hash: hash_domain(
                "org.frankensim.e0a.ballistic-impact-implementation.v1",
                &implementation,
            ),
        }
    }

    fn encode(&self, state: &ImpactState) -> Result<Vec<u8>, String> {
        self.encodes.set(self.encodes.get() + 1);
        Ok(LegacySnapshotV1Adapter::seal(state, 0))
    }

    fn decode(&self, bytes: &[u8]) -> Result<ImpactState, String> {
        self.decodes.set(self.decodes.get() + 1);
        let state: ImpactState = LegacySnapshotV1Adapter::from_bytes_untrusted(bytes)
            .map_err(|error| error.to_string())?;
        if state.tick >= STEPS
            || state.impacts > state.tick
            || !state.height.is_finite()
            || state.height < 0.0
            || !state.velocity.is_finite()
            || self.encode(&state)? != bytes
        {
            return Err("invalid or noncanonical ballistic impact state".to_owned());
        }
        Ok(state)
    }
}

struct ImpactSolver<F>(F);

impl<F: Fn(u64)> ResumableSolverV1 for ImpactSolver<F> {
    type State = ImpactState;
    type Out = ImpactState;

    fn step_v1(&self, state: &mut ImpactState, _: &Cx<'_>) -> StepVerdict<ImpactState> {
        state.tick += 1;
        state.velocity -= 8.0 * 0.25;
        state.height += state.velocity * 0.25;
        if state.height <= 0.0 && state.velocity < 0.0 {
            state.height = 0.0;
            state.velocity *= -0.5;
            state.impacts += 1;
        }
        (self.0)(state.tick);
        if state.tick == STEPS {
            StepVerdict::Done(*state)
        } else {
            StepVerdict::Continue
        }
    }
}

fn drive(
    gate: &CancelGate,
    state: ImpactState,
    observe: impl Fn(u64),
) -> SolverProgress<ImpactState, ImpactState> {
    let arenas = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    arenas.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: SEED,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        drive_v1(&ImpactSolver(observe), state, &cx)
    })
}

const INITIAL: ImpactState = ImpactState {
    tick: 0,
    impacts: 0,
    height: 3.0,
    velocity: 0.0,
};

fn independent_state(steps: u64) -> ImpactState {
    // Fixed-point reference. The dyadic fixture is exact in both representations.
    const SCALE: i32 = 1 << 20;
    let mut q = 3 * SCALE;
    let mut p = 0;
    let mut impacts = 0;
    for _ in 0..steps {
        p -= 2 * SCALE;
        q += p / 4;
        if q <= 0 && p < 0 {
            (q, p) = (0, -p / 2);
            impacts += 1;
        }
    }
    ImpactState {
        tick: steps,
        impacts,
        height: f64::from(q) / f64::from(SCALE),
        velocity: f64::from(p) / f64::from(SCALE),
    }
}

struct PausedImpact {
    request: PauseRequestId,
    drained: DrainedLongJobState<ImpactState>,
}

fn pause_at(
    governor: &Governor,
    session: SessionId,
    execution: &LongJobExecution<'_>,
    state: ImpactState,
    tick: u64,
    label: &str,
) -> PausedImpact {
    let tracker = execution.drain_tracker(RunId(tick));
    let worker = tracker.register_worker().unwrap();
    let action = governor.pressure_action_id(session, label).unwrap();
    let request = Cell::new(None);
    let paused = drive(execution.gate(), state, |completed| {
        if completed == tick {
            let pressure = governor.apply_memory_pressure(action, 3).unwrap();
            request.set(
                pressure
                    .events()
                    .iter()
                    .find_map(|event| event.pause_request_id),
            );
        }
    });
    let SolverProgress::Paused(state) = paused else {
        panic!("solver did not pause at tick {tick}")
    };
    assert_eq!(state.tick, tick);
    drop(worker);
    let request = request.get().unwrap();
    let drained = tracker.finalize(request, state).unwrap();
    PausedImpact { request, drained }
}

fn persist_pause(
    governor: &Governor,
    ledger: &Ledger,
    open: &SessionOpenReceipt,
    job: &LongJobRequest,
    owner: &ImpactOwner,
    paused: &PausedImpact,
) -> (SolverCheckpointReceipt, PauseAcknowledgement) {
    governor
        .flush_scope_to_ledger(&open.flush_permit(), ledger)
        .unwrap();
    let retained = governor
        .record_long_job_checkpoint(ledger, job, KEY, paused.request, owner, &paused.drained)
        .unwrap();
    assert_eq!(
        (retained.registered_workers(), retained.drained_workers()),
        (1, 1)
    );
    assert_eq!(
        governor
            .record_long_job_checkpoint(ledger, job, KEY, paused.request, owner, &paused.drained,)
            .unwrap(),
        retained,
    );
    let ack = governor
        .acknowledge_pause(paused.request, ledger, &retained)
        .unwrap();
    (retained, ack)
}

fn recover_pause(
    governor: &Governor,
    ledger: &Ledger,
    session: SessionId,
    action_key: &str,
    expected: SolverCheckpointReceipt,
) -> PauseAcknowledgement {
    let action = governor.pressure_action_id(session, action_key).unwrap();
    let pressure = governor.recover_pressure(ledger, action, 3).unwrap();
    let request = pressure
        .events()
        .iter()
        .find_map(|event| event.pause_request_id)
        .unwrap();
    let retained = ledger
        .solver_checkpoint_receipt(request.checkpoint_authority())
        .unwrap()
        .unwrap();
    assert_eq!(retained, expected);
    governor
        .recover_pause_acknowledgement(
            ledger,
            request,
            &retained,
            Arc::new(CancelGate::new_clock_free()),
        )
        .unwrap()
}

fn accounted_segment() -> Charge {
    // Deterministic metering input for the release fixture; host time and RSS
    // are measured by the runner's separate operational receipt.
    Charge {
        core_s: 0.01,
        wall_s: 0.01,
        mem_peak_bytes: STATE_BYTES,
    }
}

fn executed_receipt(result: SubmitOutcome) -> fs_session::SubmissionReceipt {
    let SubmitOutcome::Executed { receipt, .. } = result else {
        panic!("expected fresh owner work, got {result:?}");
    };
    receipt
}

fn duplicate(result: SubmitOutcome, expected: fs_session::SubmissionReceipt) {
    assert!(
        matches!(result, SubmitOutcome::Duplicate { receipt, .. } if receipt == expected),
        "{result:?}"
    );
}

#[test]
fn ledger_package_migration() {
    let path = durable_path("e0a-actual-migration");
    let ledger = Ledger::open(&path).unwrap();
    let governor = Governor::new_durable(&ledger, NONCE).unwrap();
    let issuer = TestIssuer(IssuerIdentity::new("e0a-migration", "v1").unwrap());
    let gate = Arc::new(CancelGate::new_clock_free());
    let leases = CoreLeaseBook::new();
    let (grant, open) = open_job_session(&ledger, &governor, &issuer, &live_token(), &gate);
    let session = grant.session();
    let open_id = governor.session_open_id(session, "open-long-job").unwrap();
    let row = ReceiptSchemaDescriptor::try_new(
        "fs-session:e0a-ballistic-impact-state",
        1,
        1,
        "org.frankensim.e0a.ballistic-impact-state.v1",
        ReceiptTransportProfile::CanonicalBytes {
            maximum_bytes: STATE_BYTES,
        },
        hash_bytes(b"tick:u64 impacts:u64 height:f64 velocity:f64 little-endian"),
    )
    .unwrap();
    let catalog = ReceiptSchemaCatalog::try_new(vec![row.clone()]).unwrap();
    let catalog_artifact = ledger
        .put_artifact("receipt-schema-catalog", &catalog.to_bytes(), None)
        .unwrap();
    let job = build(&RequestSpec {
        model_family: "mechanics.ballistic-impact".to_owned(),
        model_version: 1,
        state_schema_version: 1,
        model_instance_hash: hash_bytes(
            b"height=3m gravity=8m/s^2 step=1/4s restitution=1/2 steps=12",
        ),
        contract_hash: hash_bytes(b"kick-drift impact, floor=0m, one transition per tick"),
        code_hash: hash_bytes(include_bytes!("migration.rs")),
        resume_descriptor: row.clone(),
        canonical_program_hash: hash_bytes(INPUT.as_bytes()),
        ..live_spec()
    });
    let mut owner = ImpactOwner {
        model: job.model().clone(),
        descriptor: row,
        law_version: 1,
        schema: 1,
        decodes: Cell::new(0),
        encodes: Cell::new(0),
    };
    assert_eq!(job.receipt_catalog_hash(), catalog.content_hash());

    let qty = decode_json(LEGACY_QTY).unwrap();
    let crosswalk = qty.migration().unwrap();
    let old = ledger
        .put_artifact("quantity-json-v1", LEGACY_QTY.as_bytes(), None)
        .unwrap();
    let current = to_json(qty.qty()).unwrap();
    let new = ledger
        .put_artifact("quantity-json-v2", current.as_bytes(), None)
        .unwrap();
    assert_ne!(old.hash, new.hash);
    assert!(
        !ledger
            .record_qty_dimension_crosswalk(crosswalk)
            .unwrap()
            .deduped()
    );
    assert!(
        ledger
            .record_qty_dimension_crosswalk(crosswalk)
            .unwrap()
            .deduped()
    );

    // A different successful submission in the same generation shares the
    // session gate. Its terminal must never inherit this job's owner state.
    let sibling = executed_receipt(
        governor
            .submit_long_job_once_durable(
                &ledger,
                &job,
                SIBLING_KEY,
                INPUT,
                &grant,
                &issuer,
                &leases,
                NOW,
                |_, _| Charge::default(),
            )
            .unwrap(),
    );
    let replay_initial = |governor: &Governor, ledger: &Ledger, key, receipt| {
        duplicate(
            governor
                .submit_long_job_once_durable(
                    ledger,
                    &job,
                    key,
                    INPUT,
                    &grant,
                    &issuer,
                    &leases,
                    NOW,
                    |_, _| panic!("initial replay ran"),
                )
                .unwrap(),
            receipt,
        );
    };
    let bank = Cell::new(None);
    let initial_id = governor
        .submission_request_id(session, KEY, INPUT)
        .unwrap()
        .content_hash();
    let initial = executed_receipt(
        governor
            .submit_checkpointed_long_job_once_durable(
                &ledger,
                &job,
                KEY,
                INPUT,
                &grant,
                &issuer,
                &leases,
                NOW,
                |execution, budget| {
                    assert_eq!(budget, job.budget());
                    bank.set(Some(pause_at(
                        &governor,
                        session,
                        &execution,
                        INITIAL,
                        2,
                        FIRST_PAUSE,
                    )));
                    accounted_segment()
                },
            )
            .unwrap(),
    );
    let first = bank.take().unwrap();
    governor
        .flush_scope_to_ledger(&open.flush_permit(), &ledger)
        .unwrap();
    let sibling_slot = governor
        .submission_request_id(session, SIBLING_KEY, INPUT)
        .unwrap();
    assert!(
        ledger
            .session_terminal(&sibling_slot.content_hash())
            .unwrap()
            .is_some()
    );
    let artifact_count = ledger.table_count("artifacts").unwrap();
    assert!(matches!(
        governor.record_long_job_checkpoint(
            &ledger,
            &job,
            SIBLING_KEY,
            first.request,
            &owner,
            &first.drained
        ),
        Err(SessionError::PauseCheckpointMismatch {
            reason: "long-job drain belongs to a different submission",
            ..
        })
    ));
    assert_eq!(owner.encodes.get(), 0);
    assert_eq!(ledger.table_count("artifacts").unwrap(), artifact_count);
    assert!(
        ledger
            .solver_checkpoint_receipt(first.request.checkpoint_authority())
            .unwrap()
            .is_none()
    );
    let (first_checkpoint, first_ack) =
        persist_pause(&governor, &ledger, &open, &job, &owner, &first);
    let first_activation = governor.activate_resume(&first_ack).unwrap();
    fn refuse_work(_: ImpactState, _: LongJobExecution<'_>, _: LongJobBudget) -> Charge {
        panic!("a refusal or replay called the owner work");
    }
    assert!(matches!(
        governor.resume_long_job_once_durable(
            &ledger,
            &job,
            KEY,
            INPUT,
            &grant,
            &issuer,
            &leases,
            NOW,
            &first_ack,
            &owner,
            refuse_work
        ),
        Err(SessionError::RecoveryRequired {
            kind: "resume-activation",
            ..
        })
    ));
    assert_eq!(owner.decodes.get(), 0);
    governor
        .flush_scope_to_ledger(&open.flush_permit(), &ledger)
        .unwrap();
    drop(governor);
    drop(ledger);

    let ledger = Ledger::open(&path).unwrap();
    let governor = Governor::new_durable(&ledger, NONCE).unwrap();
    let open = governor
        .recover_open(
            &ledger,
            open_id,
            grant.admitted_token(),
            Some(Arc::new(CancelGate::new_clock_free())),
        )
        .unwrap();
    replay_initial(&governor, &ledger, SIBLING_KEY, sibling);
    replay_initial(&governor, &ledger, KEY, initial);
    let restored_ack = recover_pause(&governor, &ledger, session, FIRST_PAUSE, first_checkpoint);
    assert_eq!(restored_ack.content_hash(), first_ack.content_hash());

    let claim_count = ledger.table_count("session_claims").unwrap();
    assert!(matches!(
        governor.resume_long_job_once_durable(&ledger, &job, "different-job-key", INPUT, &grant, &issuer, &leases, NOW, &restored_ack, &owner, refuse_work),
        Err(SessionError::Submission { what }) if what.contains("no matching durable terminal")
    ));
    owner.schema += 1;
    assert!(matches!(
        governor.resume_long_job_once_durable(&ledger, &job, KEY, INPUT, &grant, &issuer, &leases, NOW, &restored_ack, &owner, refuse_work),
        Err(SessionError::Submission { what }) if what.contains("state schema v2")
    ));
    assert_eq!(owner.decodes.get(), 0);
    assert_eq!(ledger.table_count("session_claims").unwrap(), claim_count);
    owner.schema -= 1;
    owner.law_version += 1;
    assert!(matches!(
        governor.resume_long_job_once_durable(
            &ledger, &job, KEY, INPUT, &grant, &issuer, &leases, NOW, &restored_ack, &owner, refuse_work,
        ),
        Err(SessionError::Submission { what }) if what.contains("LedgerUnknownStateSemantics")
    ));
    assert_eq!(owner.decodes.get(), 0);
    assert_eq!(ledger.table_count("session_claims").unwrap(), claim_count);
    owner.law_version -= 1;

    // Independently reconstruct the exact receipt and state from retained bytes.
    let raw_binding = ledger
        .get_artifact(&first_checkpoint.solver_state_artifact())
        .unwrap()
        .unwrap();
    let (payload, provenance) =
        envelope::open(&raw_binding, u64::from_le_bytes(*b"FSJOBCKP"), 1).unwrap();
    assert_eq!(provenance, 2);
    let (source_hash, state_hash) = payload.split_at(32);
    assert_eq!(
        source_hash,
        initial_id.as_bytes(),
        "the source is generation zero"
    );
    let state_hash = ContentHash(state_hash.try_into().unwrap());
    let mut unknown = owner.state_semantics();
    unknown.state_schema_version += 1;
    assert!(matches!(
        ledger.load_state_checkpoint(state_hash, unknown),
        Err(LedgerError::UnknownStateSemantics {
            stored_state_schema_version: 1,
            expected_state_schema_version: 2,
            ..
        })
    ));
    for limit in [STATE_BYTES, STATE_BYTES + 1] {
        let verified = ledger
            .load_state_checkpoint_bounded(state_hash, owner.state_semantics(), limit)
            .unwrap()
            .unwrap();
        assert_eq!(
            verified.state_bytes(),
            owner.encode(&independent_state(2)).unwrap()
        );
        assert_eq!(
            verified.receipt().runtime_state_artifact(),
            hash_bytes(verified.state_bytes())
        );
    }
    assert!(
        ledger
            .load_state_checkpoint_bounded(state_hash, owner.state_semantics(), STATE_BYTES - 1)
            .is_err()
    );

    let middle = executed_receipt(
        governor
            .resume_long_job_once_durable(
                &ledger,
                &job,
                KEY,
                INPUT,
                &grant,
                &issuer,
                &leases,
                NOW,
                &restored_ack,
                &owner,
                |state, execution, _| {
                    assert_eq!(
                        owner.encode(&state).unwrap(),
                        owner.encode(&independent_state(2)).unwrap()
                    );
                    assert!(std::ptr::eq(
                        execution.gate(),
                        restored_ack.resume_gate().as_ref()
                    ));
                    bank.set(Some(pause_at(
                        &governor,
                        session,
                        &execution,
                        state,
                        5,
                        SECOND_PAUSE,
                    )));
                    accounted_segment()
                },
            )
            .unwrap(),
    );
    assert_eq!(owner.decodes.get(), 1);
    let second = bank.take().unwrap();
    let artifact_count = ledger.table_count("artifacts").unwrap();
    let encodes = owner.encodes.get();
    assert!(matches!(
        governor.record_long_job_checkpoint(
            &ledger,
            &job,
            KEY,
            second.request,
            &owner,
            &first.drained
        ),
        Err(SessionError::PauseCheckpointMismatch {
            reason: "long-job drain belongs to a different pause",
            ..
        })
    ));
    assert_eq!(owner.encodes.get(), encodes);
    assert_eq!(ledger.table_count("artifacts").unwrap(), artifact_count);
    let (second_checkpoint, second_ack) =
        persist_pause(&governor, &ledger, &open, &job, &owner, &second);
    let second_activation = governor.activate_resume(&second_ack).unwrap();
    governor
        .flush_scope_to_ledger(&open.flush_permit(), &ledger)
        .unwrap();
    duplicate(
        governor
            .resume_long_job_once_durable(
                &ledger,
                &job,
                KEY,
                INPUT,
                &grant,
                &issuer,
                &leases,
                NOW,
                &restored_ack,
                &owner,
                refuse_work,
            )
            .unwrap(),
        middle,
    );

    let result = Cell::new(None);
    let final_receipt = executed_receipt(
        governor
            .resume_long_job_once_durable(
                &ledger,
                &job,
                KEY,
                INPUT,
                &grant,
                &issuer,
                &leases,
                NOW,
                &second_ack,
                &owner,
                |state, execution, _| {
                    assert_eq!(
                        owner.encode(&state).unwrap(),
                        owner.encode(&independent_state(5)).unwrap()
                    );
                    assert!(std::ptr::eq(
                        execution.gate(),
                        second_ack.resume_gate().as_ref()
                    ));
                    let SolverProgress::Done(final_state) = drive(execution.gate(), state, |_| {})
                    else {
                        panic!("resumed solve did not complete")
                    };
                    result.set(Some(final_state));
                    accounted_segment()
                },
            )
            .unwrap(),
    );
    let resumed = owner.encode(&result.take().unwrap()).unwrap();
    let SolverProgress::Done(control) = drive(&CancelGate::new_clock_free(), INITIAL, |_| {})
    else {
        panic!("control did not complete")
    };
    assert_eq!(resumed, owner.encode(&control).unwrap());
    assert_eq!(resumed, owner.encode(&independent_state(STEPS)).unwrap());
    assert_eq!(owner.decodes.get(), 2);
    let consumed = governor.consumption(session).unwrap();
    governor
        .flush_scope_to_ledger(&open.flush_permit(), &ledger)
        .unwrap();
    drop(governor);
    drop(ledger);

    let ledger = Ledger::open(&path).unwrap();
    let governor = Governor::new_durable(&ledger, NONCE).unwrap();
    governor
        .recover_open(
            &ledger,
            open_id,
            grant.admitted_token(),
            Some(Arc::new(CancelGate::new_clock_free())),
        )
        .unwrap();
    replay_initial(&governor, &ledger, SIBLING_KEY, sibling);
    replay_initial(&governor, &ledger, KEY, initial);
    let first = recover_pause(&governor, &ledger, session, FIRST_PAUSE, first_checkpoint);
    duplicate(
        governor
            .resume_long_job_once_durable(
                &ledger,
                &job,
                KEY,
                INPUT,
                &grant,
                &issuer,
                &leases,
                NOW,
                &first,
                &owner,
                refuse_work,
            )
            .unwrap(),
        middle,
    );
    assert_eq!(
        governor.recover_resume_activation(&ledger, &first).unwrap(),
        first_activation
    );
    let second = recover_pause(&governor, &ledger, session, SECOND_PAUSE, second_checkpoint);
    duplicate(
        governor
            .resume_long_job_once_durable(
                &ledger,
                &job,
                KEY,
                INPUT,
                &grant,
                &issuer,
                &leases,
                NOW,
                &second,
                &owner,
                refuse_work,
            )
            .unwrap(),
        final_receipt,
    );
    assert_eq!(
        governor
            .recover_resume_activation(&ledger, &second)
            .unwrap(),
        second_activation
    );
    assert_eq!(governor.consumption(session).unwrap(), consumed);
    assert_eq!(owner.decodes.get(), 2);
    assert_eq!(leases.active_cores(session), 0);
    assert_eq!(
        ledger.get_artifact(&old.hash).unwrap().unwrap(),
        LEGACY_QTY.as_bytes()
    );
    assert_eq!(
        ledger.get_artifact(&new.hash).unwrap().unwrap(),
        current.as_bytes()
    );
    assert_eq!(
        ledger.qty_dimension_crosswalk(old.hash).unwrap().as_ref(),
        Some(crosswalk)
    );
    let retained_catalog = ledger
        .get_artifact(&catalog_artifact.hash)
        .unwrap()
        .unwrap();
    assert_eq!(
        ReceiptSchemaCatalog::from_bytes_verified(&retained_catalog, job.receipt_catalog_hash())
            .unwrap(),
        catalog
    );

    println!(
        "E0A_LEDGER_PACKAGE_MIGRATION_OK seed={SEED} unit_height=m unit_velocity=m/s ticks={STEPS} initial_generation=0 final_generation=2 model={} state_schema=1 catalog={} old={} new={} state={} restored_decodes=2 drained=2 hostile_schema=refused wrong_key=refused duplicate_meter=exact consumed_core_s={} consumed_wall_s={} peak_owner_bytes={}",
        job.content_hash(),
        catalog.content_hash(),
        old.hash,
        new.hash,
        hash_bytes(&resumed),
        consumed.0,
        consumed.2,
        consumed.1,
    );
}
