//! No-mock terminal consumption of the fs-exec snapshot v2
//! [`snapshot_v2::PreparedResume`] path through the real Design Ledger.
//!
//! Beads: frankensim-sj31i.52.5.2.1 acceptance ("no-mock ledger
//! PreparedResume path") and frankensim-sj31i.52.5.2 close-gate criterion 3
//! (terminal-family E2E owner consumption). The bounded ledger read and
//! preparation path covers frankensim-sj31i.52.5.3.
//!
//! Everything here is real. The solver state family is chartered OUTSIDE
//! fs-exec, which is exactly the downstream-consumer experience the owner
//! charter exists for. The pause boundary is minted by a real
//! request -> drain -> finalize sequence through `CancelGate` and
//! `DrainTracker`. The sealed artifact is stored in and read back from a
//! real FrankenSQLite ledger. Activation happens only through
//! `Ledger::prepare_solver_resume_v2` and `drive_v2_prepared`. A tampered byte
//! stream refuses before activation.
//! No mocks, no cfg(test) seams in fs-exec, no fixture standing in for
//! storage.

mod common;

use fs_blake3::identity::CanonicalLimits;
use fs_exec::solver::snapshot_v2::{
    self, ExpectedResumeContextV2, PausedSnapshotBoundaryV2, PrepareResumeErrorV2,
    SnapshotContextFieldV2, SnapshotLimitsV2, SnapshotV2Error,
};
use fs_exec::solver::{
    PreparableSolverV2, ResumableSolverV2, SolverProgress, SolverStateV2, StepVerdict,
    drive_v2_prepared,
};
use fs_exec::{Budget, CancelGate, Cx, DrainTracker, ExecMode, RunId, StreamKey};
use fs_ledger::solver_snapshot::{SOLVER_SNAPSHOT_V2_ARTIFACT_KIND, SolverResumeError};
use fs_ledger::{Ledger, LedgerError};

// ---------------------------------------------------------------------------
// Chartered probe state family (defined outside fs-exec on purpose)
// ---------------------------------------------------------------------------

/// Owner-bound identity charter for this test family. Deriving identities
/// from (owner, family, grammar, version) is what makes copied byte
/// constants inert: a foreign type copying these constants still refuses at
/// the charter gate because its own charter derives different identities.
const PROBE_CHARTER: snapshot_v2::StateIdentityCharterV2 = snapshot_v2::StateIdentityCharterV2 {
    owner: "fs-ledger::tests::prepared-resume-probe",
    state_family: "ledger-preparation-probe",
    schema_grammar: "steps: u64-le; residual: [f64; le]",
    codec_grammar: "v2 framed, u64-le count + f64-le slice",
    codec_version: 1,
};

// Pinned from PROBE_CHARTER derivation (golden-pin convention); the drift
// guard below refuses any divergence between these constants and a fresh
// derivation, so rotation of the charter text fails loudly here first.
const PROBE_STATE_TYPE_ID_V2: snapshot_v2::SnapshotStateTypeIdV2 =
    snapshot_v2::SnapshotStateTypeIdV2::from_bytes([
        0x88, 0x6b, 0x03, 0x4c, 0xf5, 0x3c, 0x74, 0x4e, 0x91, 0x1e, 0x48, 0x78, 0x3c, 0x9f, 0x60,
        0xd5, 0xc5, 0x03, 0x51, 0x13, 0x74, 0x80, 0x21, 0x4f, 0x0d, 0x97, 0x9f, 0xbc, 0xf0, 0xe3,
        0x50, 0x3a,
    ]);
const PROBE_STATE_SCHEMA_ID_V2: snapshot_v2::SnapshotStateSchemaIdV2 =
    snapshot_v2::SnapshotStateSchemaIdV2::from_bytes([
        0x3e, 0xa5, 0x1f, 0xd6, 0xcf, 0xbf, 0x21, 0xf2, 0x75, 0x9d, 0xbf, 0x32, 0xae, 0x7f, 0x38,
        0x73, 0x9e, 0x1a, 0xb4, 0x64, 0xbc, 0xcf, 0x4d, 0x52, 0xc0, 0x9f, 0x2b, 0x0d, 0x29, 0x24,
        0x85, 0xd0,
    ]);
const PROBE_STATE_CODEC_ID_V2: snapshot_v2::SnapshotStateCodecIdV2 =
    snapshot_v2::SnapshotStateCodecIdV2::from_bytes([
        0x18, 0xa7, 0x36, 0xc2, 0xe4, 0xf0, 0x72, 0xe7, 0x7f, 0xc0, 0x52, 0x72, 0x68, 0x45, 0xff,
        0xe7, 0x4f, 0x5d, 0xab, 0xb9, 0xa8, 0x52, 0x33, 0xbd, 0xc8, 0x9d, 0xa3, 0xb9, 0xf6, 0x59,
        0x3a, 0x2d,
    ]);
const PROBE_CODEC_VERSION_V2: u32 = 1;

/// This family consumes no stochastic work: its post-decode RNG cursor is a
/// pinned constant, and the resume context declares exactly the same value,
/// so the manifest comparison is meaningful rather than vacuous.
const PROBE_RNG_COUNTER_BYTES: [u8; 32] = [0x77; 32];
/// This family runs under an untimed budget: pinned constant on both sides.
const PROBE_BUDGET_BYTES: [u8; 32] = [0x55; 32];

#[derive(Debug, Clone, PartialEq)]
struct ProbeState {
    steps: u64,
    residual: Vec<f64>,
}

impl SolverStateV2 for ProbeState {
    const STATE_TYPE_ID_V2: snapshot_v2::SnapshotStateTypeIdV2 = PROBE_STATE_TYPE_ID_V2;
    const STATE_SCHEMA_ID_V2: snapshot_v2::SnapshotStateSchemaIdV2 = PROBE_STATE_SCHEMA_ID_V2;
    const STATE_CODEC_ID_V2: snapshot_v2::SnapshotStateCodecIdV2 = PROBE_STATE_CODEC_ID_V2;
    const STATE_CODEC_VERSION_V2: u32 = PROBE_CODEC_VERSION_V2;

    fn charter() -> Option<&'static snapshot_v2::StateIdentityCharterV2> {
        Some(&PROBE_CHARTER)
    }

    fn encode_v2(
        &self,
        encoder: &mut snapshot_v2::SnapshotEncoderV2<'_>,
    ) -> Result<(), snapshot_v2::SnapshotV2Error> {
        encoder.put_u64(self.steps)?;
        encoder.put_f64_slice(&self.residual)
    }

    fn decode_v2(
        decoder: &mut snapshot_v2::SnapshotDecoderV2<'_, '_>,
    ) -> Result<Self, snapshot_v2::SnapshotV2Error> {
        Ok(Self {
            steps: decoder.get_u64()?,
            residual: decoder.get_f64_vec()?,
        })
    }
}

// ---------------------------------------------------------------------------
// Probe solver
// ---------------------------------------------------------------------------

struct ProbeSolver;

impl ResumableSolverV2 for ProbeSolver {
    type State = ProbeState;
    type Out = (u64, Vec<f64>);

    fn step_v2(&self, state: &mut Self::State, _cx: &Cx<'_>) -> StepVerdict<Self::Out> {
        state.steps += 1;
        StepVerdict::Done((state.steps, state.residual.clone()))
    }
}

impl PreparableSolverV2 for ProbeSolver {
    fn expected_resume_context(&self) -> ExpectedResumeContextV2 {
        probe_context()
    }

    fn decoded_state_manifest(&self, _state: &Self::State) -> snapshot_v2::DecodedStateManifestV2 {
        snapshot_v2::DecodedStateManifestV2 {
            state_type: <ProbeState as SolverStateV2>::STATE_TYPE_ID_V2,
            state_schema: <ProbeState as SolverStateV2>::STATE_SCHEMA_ID_V2,
            state_codec: <ProbeState as SolverStateV2>::STATE_CODEC_ID_V2,
            state_codec_version: <ProbeState as SolverStateV2>::STATE_CODEC_VERSION_V2,
            rng_counter: snapshot_v2::SnapshotRngCounterIdV2::from_bytes(PROBE_RNG_COUNTER_BYTES),
            budget: snapshot_v2::SnapshotBudgetStateIdV2::from_bytes(PROBE_BUDGET_BYTES),
        }
    }
}

fn probe_limits() -> SnapshotLimitsV2 {
    payload_limits(1 << 20)
}

fn payload_limits(max_bytes: u64) -> SnapshotLimitsV2 {
    SnapshotLimitsV2::new(
        max_bytes,
        64,
        CanonicalLimits::new(16_384, 4_096, 32, 32, 64),
        4_096,
        1 << 20,
        64,
    )
}

fn paused_boundary(pause_request: u8, gate_generation: u64, run: u64) -> PausedSnapshotBoundaryV2 {
    let gate = CancelGate::new();
    let tracker = DrainTracker::new(RunId(run), &gate);
    let worker = tracker.register_worker().expect("fixture worker registers");
    gate.request();
    drop(worker);
    let report = tracker.finalize().expect("run fully drained");
    PausedSnapshotBoundaryV2::from_drain_report(
        report,
        snapshot_v2::SnapshotPauseRequestIdV2::from_bytes([pause_request; 32]),
        gate_generation,
    )
}

fn probe_context() -> ExpectedResumeContextV2 {
    context_at_generation(9)
}

fn context_at_generation(generation: u64) -> ExpectedResumeContextV2 {
    ExpectedResumeContextV2::for_paused_state::<ProbeState>(
        snapshot_v2::SnapshotAlgorithmIdV2::from_bytes([0x5E; 32]),
        1,
        snapshot_v2::SnapshotProblemIdV2::from_bytes([0xB0; 32]),
        snapshot_v2::SnapshotRngCounterIdV2::from_bytes(PROBE_RNG_COUNTER_BYTES),
        snapshot_v2::SnapshotDeterminismV2::Deterministic,
        snapshot_v2::SnapshotExecutionFingerprintIdV2::from_bytes([0x3F; 32]),
        snapshot_v2::SnapshotBudgetStateIdV2::from_bytes(PROBE_BUDGET_BYTES),
        snapshot_v2::SnapshotProvenanceIdV2::from_bytes([0x99; 32]),
        paused_boundary(0x66, generation, 17),
    )
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Golden-pin drift guard: the pinned constants must equal a fresh charter
/// derivation. Failure prints both sides as hex so rotation lands here
/// first, before any envelope is produced.
#[test]
fn probe_charter_derivation_matches_pinned_constants() {
    let derived_type = PROBE_CHARTER.state_type_id();
    let derived_schema = PROBE_CHARTER.state_schema_id();
    let derived_codec = PROBE_CHARTER.state_codec_id();
    assert_eq!(
        <ProbeState as SolverStateV2>::STATE_TYPE_ID_V2,
        derived_type,
        "state-type pin drifted: derived {}",
        hex(derived_type.as_bytes())
    );
    assert_eq!(
        <ProbeState as SolverStateV2>::STATE_SCHEMA_ID_V2,
        derived_schema,
        "state-schema pin drifted: derived {}",
        hex(derived_schema.as_bytes())
    );
    assert_eq!(
        <ProbeState as SolverStateV2>::STATE_CODEC_ID_V2,
        derived_codec,
        "state-codec pin drifted: derived {}",
        hex(derived_codec.as_bytes())
    );
}

/// The terminal no-mock consumption path: seal -> ledger artifact -> read
/// back -> prepare against the actual solver instance -> activate through
/// the prepared-only drive path. A tampered byte stream refuses instead of
/// activating.
#[test]
fn prepared_resume_round_trips_through_real_ledger_and_activates_only_prepared() {
    let state = ProbeState {
        steps: 7,
        residual: vec![1.5, -2.25, 0.0, 9.75],
    };
    let context = probe_context();
    let limits = probe_limits();

    // Seal under the chartered identity.
    let sealed = state.seal_v2(&context, limits, || false).expect("v2 seal");
    let expectation = sealed.expectation();
    let bytes = sealed.bytes().to_vec();

    // Real FrankenSQLite ledger stores the artifact under its content hash.
    let ledger = Ledger::open(":memory:").expect("open ledger");
    let receipt = ledger
        .put_artifact(SOLVER_SNAPSHOT_V2_ARTIFACT_KIND, &bytes, None)
        .expect("artifact put");
    assert!(!receipt.deduped, "first put is fresh");
    let info = ledger
        .artifact_info(&receipt.hash)
        .expect("artifact_info")
        .expect("artifact present");
    assert_eq!(info.kind, "solver-snapshot-v2");
    assert_eq!(info.len, bytes.len() as u64);
    assert_eq!(receipt.hash.as_bytes(), expectation.content_id().as_bytes());

    // Read back by the caller-retained hash: the ledger returns exactly the
    // sealed bytes.
    let read_back = ledger
        .get_artifact(&receipt.hash)
        .expect("get_artifact")
        .expect("artifact readable");
    assert_eq!(read_back, bytes, "ledger round trip is byte-exact");

    // Independently exercise the executor's check on a changed payload.
    let mut tampered = read_back;
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    assert!(matches!(
        ProbeState::unseal_v2_expected(&tampered, &expectation, limits, || false),
        Err(SnapshotV2Error::PayloadContentMismatch { .. })
    ));

    // The exact ledger-retained stream opens and prepares against the
    // ACTUAL solver instance.
    let payload_len = info.len - snapshot_v2::HEADER_LEN_V2 as u64;
    let prepared = ledger
        .prepare_solver_resume_v2(
            &ProbeSolver,
            &expectation,
            payload_limits(payload_len),
            || false,
        )
        .expect("exact payload cap admits the whole envelope");
    assert_eq!(prepared.content_id(), expectation.content_id());
    assert_eq!(prepared.resume_id(), expectation.resume_id());
    assert_eq!(prepared.state(), &state);

    // Activation through the prepared-only drive path completes and matches
    // a directly-driven run bit-exactly, under one real execution context.
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let gate = CancelGate::new();
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1,
                kernel_id: 7,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        let mut direct = state.clone();
        let direct_out = match ProbeSolver.step_v2(&mut direct, &cx) {
            StepVerdict::Done(out) => out,
            StepVerdict::Continue => panic!("probe finishes in one step"),
        };
        match drive_v2_prepared(&ProbeSolver, prepared, &cx) {
            SolverProgress::Done(out) => {
                assert_eq!(out, direct_out, "ledger-resumed run matches direct run");
            }
            SolverProgress::Paused(_) => panic!("probe completes in one step"),
        }
    });
}

#[test]
fn g0_v2_resume_requires_the_retained_kind_extent_and_pause_context() {
    let state = ProbeState {
        steps: 5,
        residual: vec![2.0; 12],
    };
    let limits = probe_limits();
    let sealed = state.seal_v2(&probe_context(), limits, || false).unwrap();
    let expected = sealed.expectation();
    let ledger = Ledger::open(":memory:").unwrap();
    assert!(matches!(
        ledger.prepare_solver_resume_v2(&ProbeSolver, &expected, limits, || false),
        Err(SolverResumeError::Ledger(LedgerError::NotFound { .. }))
    ));
    ledger
        .put_artifact("solver-state", sealed.bytes(), None)
        .unwrap();
    assert!(matches!(
        ledger.prepare_solver_resume_v2(&ProbeSolver, &expected, limits, || false),
        Err(SolverResumeError::Ledger(LedgerError::Invalid { field, .. }))
            if field == "artifact.kind"
    ));

    let ledger = Ledger::open(":memory:").unwrap();
    let retained = ledger
        .put_artifact(SOLVER_SNAPSHOT_V2_ARTIFACT_KIND, sealed.bytes(), None)
        .unwrap();
    let one_short = payload_limits(retained.len - snapshot_v2::HEADER_LEN_V2 as u64 - 1);
    assert!(matches!(
        ledger.prepare_solver_resume_v2(&ProbeSolver, &expected, one_short, || false),
        Err(SolverResumeError::Ledger(LedgerError::ArtifactReadLimit { limit, observed, .. }))
            if limit + 1 == observed && observed == retained.len
    ));

    let stale = state
        .seal_v2(&context_at_generation(8), limits, || false)
        .unwrap();
    ledger
        .put_artifact(SOLVER_SNAPSHOT_V2_ARTIFACT_KIND, stale.bytes(), None)
        .unwrap();
    assert!(matches!(
        ledger.prepare_solver_resume_v2(&ProbeSolver, &stale.expectation(), limits, || false),
        Err(SolverResumeError::Prepare(
            PrepareResumeErrorV2::SolverContextMismatch {
                field: SnapshotContextFieldV2::GateGeneration,
            }
        ))
    ));
    ledger.corrupt_artifact_for_test(&retained.hash).unwrap();
    assert!(matches!(
        ledger.prepare_solver_resume_v2(&ProbeSolver, &expected, limits, || false),
        Err(SolverResumeError::Snapshot(SnapshotV2Error::Truncated { needed, have: 4 }))
            if needed == snapshot_v2::HEADER_LEN_V2
    ));
}

#[test]
fn g4_cancel_before_reservation_or_during_payload_then_prepare_again() {
    let state = ProbeState {
        steps: 9,
        residual: vec![1.0; 256],
    };
    let limits = probe_limits();
    let sealed = state.seal_v2(&probe_context(), limits, || false).unwrap();
    let ledger = Ledger::open(":memory:").unwrap();
    ledger
        .put_artifact(SOLVER_SNAPSHOT_V2_ARTIFACT_KIND, sealed.bytes(), None)
        .unwrap();
    let expected = sealed.expectation();
    let mut before_reserve = false;
    let mut during_payload = false;
    for stop in 1..=64 {
        let mut calls = 0;
        let result = ledger.prepare_solver_resume_v2(&ProbeSolver, &expected, limits, || {
            calls += 1;
            calls >= stop
        });
        let Err(SolverResumeError::Snapshot(SnapshotV2Error::Cancelled { phase, at })) = result
        else {
            panic!("expected cancellation at poll {stop}, got {result:?}");
        };
        before_reserve |= phase == "ledger payload reservation";
        during_payload |= phase == "ledger stream" && at > snapshot_v2::HEADER_LEN_V2 as u64;
        if before_reserve && during_payload {
            break;
        }
    }
    assert!(before_reserve && during_payload);
    let prepared = ledger
        .prepare_solver_resume_v2(&ProbeSolver, &expected, limits, || false)
        .unwrap();
    assert_eq!(prepared.state(), &state);
}

#[test]
fn g4_reopen_rejects_a_damaged_header_and_same_length_payload_change() {
    let state = ProbeState {
        steps: 3,
        residual: vec![1.25; 8],
    };
    let limits = probe_limits();
    let sealed = state.seal_v2(&probe_context(), limits, || false).unwrap();
    let expected = sealed.expectation();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir()
        .join(format!("fs-ledger-v2-{}-{nonce}.db", std::process::id()))
        .display()
        .to_string();
    std::fs::File::create_new(&path).unwrap();
    let ledger = Ledger::open(&path).unwrap();
    let stored = ledger
        .put_artifact(SOLVER_SNAPSHOT_V2_ARTIFACT_KIND, sealed.bytes(), None)
        .unwrap();
    drop(ledger);
    let reopen = || {
        Ledger::open(&path).unwrap().prepare_solver_resume_v2(
            &ProbeSolver,
            &expected,
            limits,
            || false,
        )
    };
    assert_eq!(reopen().unwrap().state(), &state);

    // Change only this fixture's bytes, preserving both the key and the
    // declared length. Header refusal must precede payload assembly.
    let damage = |index: usize| {
        let mut bytes = sealed.bytes().to_vec();
        bytes[index] ^= 1;
        let raw = common::SyncConnection::open(&path).unwrap();
        let updated = raw.execute_with_params(
            "UPDATE artifacts SET bytes = ?1 WHERE hash = ?2",
            &[
                fsqlite::SqliteValue::Blob(bytes.into()),
                fsqlite::SqliteValue::Blob(stored.hash.as_bytes().to_vec().into()),
            ],
        );
        assert_eq!(updated.unwrap(), 1);
    };
    damage(0);
    assert!(matches!(
        reopen(),
        Err(SolverResumeError::Snapshot(SnapshotV2Error::BadMagic))
    ));
    damage(sealed.bytes().len() - 1);
    assert!(matches!(
        reopen(),
        Err(SolverResumeError::Ledger(LedgerError::Corrupt { .. }))
    ));
}

#[test]
fn g5_resume_across_storage_rows_retains_the_final_value() {
    let n = fs_ledger::STORAGE_CHUNK_LEN / size_of::<f64>();
    let mut state = ProbeState {
        steps: 7,
        residual: vec![1.0; n],
    };
    state.residual[n - 1] = -3.25;
    let limits = SnapshotLimitsV2::new(
        u64::MAX,
        65_536,
        probe_limits().identity(),
        n as u64,
        fs_ledger::STORAGE_CHUNK_LEN as u64,
        65_536,
    );
    let sealed = state.seal_v2(&probe_context(), limits, || false).unwrap();
    let ledger = Ledger::open(":memory:").unwrap();
    let stored = ledger
        .put_artifact(SOLVER_SNAPSHOT_V2_ARTIFACT_KIND, sealed.bytes(), None)
        .unwrap();
    let info = ledger.artifact_info(&stored.hash).unwrap().unwrap();
    assert_eq!(info.chunk_count, 2);
    let prepared = ledger
        .prepare_solver_resume_v2(&ProbeSolver, &sealed.expectation(), limits, || false)
        .unwrap();
    assert_eq!(prepared.state(), &state);
}
