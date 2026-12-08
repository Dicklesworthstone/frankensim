//! The `Cx` contract: what every tile sees (plan §5.2, Appendix B).
//!
//! A `Cx` carries the cancellation gate (poll at tile boundaries), the
//! tile-scoped bump arena, the counter-based RNG stream key derived from
//! LOGICAL identity `(seed, kernel_id, tile, iteration)` — never from the
//! worker that happens to run the tile (Decalogue P2) — the budget slice,
//! and the execution mode. The ledger handle joins when fs-ledger lands;
//! until then accounting flows through fs-obs events.

pub use asupersync::types::Budget;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Execution mode, part of every run's provenance (plan §5.4). Both modes
/// currently use the same fixed-shape slot reduction; `Fast` reserves the
/// right to relax reduction shape once the roofline harness can price it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecMode {
    /// Bit-stable across runs and worker counts on the same ISA.
    #[default]
    Deterministic,
    /// May relax determinism for throughput; the mode is recorded in every
    /// event so a result always knows how it was made.
    Fast,
}

impl ExecMode {
    /// Stable lowercase name for events and ledger rows.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ExecMode::Deterministic => "deterministic",
            ExecMode::Fast => "fast",
        }
    }
}

/// An explicit, caller-ledgered logical run identity (bead wf9.7.1):
/// the generation/iteration axis of [`StreamKey`]. Execution order is
/// NOT identity — a reused or concurrently shared pool must never
/// perturb streams, so the run id comes from the caller's ledger
/// (trial index, generation number, restart ordinal), never from a
/// pool-global counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RunId(pub u64);

impl RunId {
    /// Derive a deterministic child run for one phase/ordinal of this logical
    /// operation. The domain must name the producer and schema; derivation is
    /// independent of scheduling and pool history.
    #[must_use]
    pub fn derive(self, domain: &str, ordinal: u64) -> Self {
        let mut preimage = [0_u8; 16];
        preimage[..8].copy_from_slice(&self.0.to_le_bytes());
        preimage[8..].copy_from_slice(&ordinal.to_le_bytes());
        let hash = fs_blake3::hash_domain(domain, &preimage);
        let mut id = [0_u8; 8];
        id.copy_from_slice(&hash.as_bytes()[..8]);
        Self(u64::from_le_bytes(id))
    }
}

/// Logical RNG stream identity (plan §5.2): results must be independent of
/// which worker ran which tile, so streams are keyed by WHAT the work is,
/// not WHERE it ran. fs-rand's Philox generator consumes [`StreamKey::key128`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamKey {
    /// Study/run seed (the Five Explicits' seed pillar).
    pub seed: u64,
    /// Kernel identity (stable hash of the kernel name).
    pub kernel_id: u64,
    /// Logical tile identity within the kernel's plan.
    pub tile: u64,
    /// Iteration/generation counter for kernels re-run over the same tiles.
    pub iteration: u64,
}

impl StreamKey {
    /// Pack the logical identity into the 128-bit Philox key domain.
    /// Mixing is a fixed xor/multiply fold — deterministic across platforms,
    /// with each field influencing both halves.
    #[must_use]
    pub const fn key128(self) -> u128 {
        // SplitMix64-style finalizer per field, then lane packing.
        const fn mix(mut z: u64) -> u64 {
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        let hi = mix(self.seed ^ mix(self.kernel_id));
        let lo = mix(self.tile ^ mix(self.iteration).rotate_left(17));
        ((hi as u128) << 64) | lo as u128
    }
}

/// Shared cancellation gate for one kernel run: request → drain → finalize.
/// Setting the gate is a REQUEST; workers drain (finish the current tile,
/// then stop claiming) and the run finalizes with structured outcomes —
/// never a silent drop (Decalogue P7).
///
/// An ordinary gate owns a monotonic origin so request/observation timestamps
/// share one domain for latency histograms. A deliberately clock-free gate is
/// also available for bounded, manually constructed contexts on targets where
/// reading a platform time source can trap. Its request stamp is only a private
/// presence marker, never latency evidence. Timestamps feed REPORTS only — they
/// never influence results (determinism discipline, like fs-substrate's
/// measured bandwidth).
#[derive(Debug)]
pub struct CancelGate {
    requested: AtomicBool,
    timestamp_source: CancelTimestampSource,
    /// Nanoseconds after the monotonic origin of the FIRST request, or the
    /// clock-free sentinel `1`. Zero means unset.
    requested_at_ns: AtomicU64,
}

#[derive(Debug)]
enum CancelTimestampSource {
    Monotonic(std::time::Instant),
    ClockFree,
}

impl Default for CancelGate {
    fn default() -> Self {
        CancelGate {
            requested: AtomicBool::new(false),
            timestamp_source: CancelTimestampSource::Monotonic(std::time::Instant::now()),
            requested_at_ns: AtomicU64::new(0),
        }
    }
}

impl CancelGate {
    /// Fresh, un-requested gate.
    #[must_use]
    pub fn new() -> Self {
        CancelGate::default()
    }

    /// Fresh gate that never reads a platform time source.
    ///
    /// This is for bounded, manually assembled [`Cx`] values on targets such as
    /// `wasm32-unknown-unknown`, where `std::time::Instant::now()` can trap. A
    /// cancellation request is internally marked with the sentinel `1`, but the
    /// timestamp accessors and pool reports expose no latency sample.
    #[must_use]
    pub const fn new_clock_free() -> Self {
        Self {
            requested: AtomicBool::new(false),
            timestamp_source: CancelTimestampSource::ClockFree,
            requested_at_ns: AtomicU64::new(0),
        }
    }

    /// Nanoseconds since an ordinary gate's origin (shared timestamp domain for
    /// latency accounting). A clock-free gate always returns `0`, meaning no
    /// timestamp is available.
    #[must_use]
    pub fn now_ns(&self) -> u64 {
        self.latency_now_ns().unwrap_or(0)
    }

    pub(crate) fn latency_now_ns(&self) -> Option<u64> {
        match &self.timestamp_source {
            CancelTimestampSource::Monotonic(origin) => Some(origin.elapsed().as_nanos() as u64),
            CancelTimestampSource::ClockFree => None,
        }
    }

    /// Request cancellation (idempotent; for ordinary gates, the first
    /// request's timestamp is the one latency histograms measure from).
    pub fn request(&self) {
        let now = match &self.timestamp_source {
            CancelTimestampSource::Monotonic(origin) => (origin.elapsed().as_nanos() as u64).max(1),
            CancelTimestampSource::ClockFree => 1,
        };
        let _ = self
            .requested_at_ns
            .compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire);
        self.requested.store(true, Ordering::Release);
    }

    /// Cheap synchronous poll (the tile-boundary check).
    #[must_use]
    #[inline]
    pub fn is_requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }

    /// Timestamp of the first request (ns after an ordinary gate's origin).
    /// Clock-free gates always return `None`, even after a request.
    #[must_use]
    pub fn requested_at_ns(&self) -> Option<u64> {
        if matches!(&self.timestamp_source, CancelTimestampSource::ClockFree) {
            return None;
        }
        match self.requested_at_ns.load(Ordering::Acquire) {
            0 => None,
            t => Some(t),
        }
    }
}

/// Semantic version of an executor-minted drain/finalize report.
pub const DRAIN_FINALIZE_REPORT_IDENTITY_VERSION: u32 = 1;
/// Domain separating drain/finalize reports from every other executor hash.
pub const DRAIN_FINALIZE_REPORT_IDENTITY_DOMAIN: &str =
    "org.frankensim.fs-exec.drain-finalize-report.v1";

/// Version of the exact drain-report preimage grammar.
///
/// Version 1 is little-endian and orders the identity version, logical run,
/// registered-worker count, and drained-worker count. This version is kept
/// separate from [`DRAIN_FINALIZE_REPORT_IDENTITY_VERSION`] so a grammar edit
/// cannot masquerade as the same retained byte schema.
pub const DRAIN_FINALIZE_REPORT_GRAMMAR_VERSION: u8 = 1;
/// Canonical descriptor of the retained v1 report preimage grammar.
///
/// Bytes are: grammar version, the four field widths, then the four field
/// ordinals in encoded order. The identity registry couples this descriptor to
/// the encoder body and the snapshot-era discriminator.
pub const DRAIN_FINALIZE_REPORT_GRAMMAR_DESCRIPTOR: [u8; 9] = [
    DRAIN_FINALIZE_REPORT_GRAMMAR_VERSION,
    4,
    8,
    8,
    8,
    0,
    1,
    2,
    3,
];
/// Exact byte length of a v1 drain-report identity preimage.
pub const DRAIN_FINALIZE_REPORT_PREIMAGE_LEN: usize = 28;

const _: () = {
    assert!(core::mem::size_of::<u32>() == 4);
    assert!(core::mem::size_of::<u64>() == 8);
};

/// Encode the one authoritative v1 drain-report identity preimage.
///
/// Report minting and snapshot inspection both use this function. Its body and
/// grammar descriptor are governed identity inputs; changing field order,
/// width, or endian convention without rotating retained era evidence must
/// fail the repository identity/coupling gates.
#[must_use]
pub(crate) fn encode_drain_finalize_report_identity_preimage(
    run: u64,
    registered_workers: u64,
    drained_workers: u64,
) -> [u8; DRAIN_FINALIZE_REPORT_PREIMAGE_LEN] {
    let mut preimage = [0_u8; DRAIN_FINALIZE_REPORT_PREIMAGE_LEN];
    preimage[..4].copy_from_slice(&DRAIN_FINALIZE_REPORT_IDENTITY_VERSION.to_le_bytes());
    preimage[4..12].copy_from_slice(&run.to_le_bytes());
    preimage[12..20].copy_from_slice(&registered_workers.to_le_bytes());
    preimage[20..28].copy_from_slice(&drained_workers.to_le_bytes());
    preimage
}

/// Recompute the exact domain-separated content identity of a drain report.
#[must_use]
pub(crate) fn drain_finalize_report_content(
    run: u64,
    registered_workers: u64,
    drained_workers: u64,
) -> fs_blake3::ContentHash {
    let preimage =
        encode_drain_finalize_report_identity_preimage(run, registered_workers, drained_workers);
    fs_blake3::hash_domain(DRAIN_FINALIZE_REPORT_IDENTITY_DOMAIN, &preimage)
}

/// A completed request -> drain -> finalize witness for one logical run.
///
/// Fields are private and the only constructor is [`DrainTracker::finalize`],
/// which refuses until cancellation was requested and every registered worker
/// guard was dropped. Higher layers may therefore persist this value as an
/// executor-originated capability rather than accepting caller-authored
/// booleans such as `drained=true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainFinalizeReport {
    run: RunId,
    registered_workers: u64,
    drained_workers: u64,
    content_hash: fs_blake3::ContentHash,
}

impl DrainFinalizeReport {
    /// Logical run whose workers drained.
    #[must_use]
    pub const fn run(self) -> RunId {
        self.run
    }

    /// Total worker guards admitted before finalization.
    #[must_use]
    pub const fn registered_workers(self) -> u64 {
        self.registered_workers
    }

    /// Worker guards released before finalization.
    #[must_use]
    pub const fn drained_workers(self) -> u64 {
        self.drained_workers
    }

    /// Domain-separated identity of the semantic report fields.
    #[must_use]
    pub const fn content_hash(self) -> fs_blake3::ContentHash {
        self.content_hash
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct DrainState {
    registered_workers: u64,
    active_workers: u64,
    drained_workers: u64,
    report: Option<DrainFinalizeReport>,
}

/// Executor-owned accounting boundary for one cancellable solver run.
///
/// Each live worker holds a [`DrainWorker`] guard. `finalize` is idempotent
/// after success, but admission closes permanently at that point so an old
/// worker can never appear after the report was minted.
#[derive(Debug)]
pub struct DrainTracker<'a> {
    run: RunId,
    gate: &'a CancelGate,
    state: Mutex<DrainState>,
}

impl<'a> DrainTracker<'a> {
    /// Start tracking one caller-ledgered logical run under its cancellation
    /// gate. This does not register a worker by itself.
    #[must_use]
    pub const fn new(run: RunId, gate: &'a CancelGate) -> Self {
        Self {
            run,
            gate,
            state: Mutex::new(DrainState {
                registered_workers: 0,
                active_workers: 0,
                drained_workers: 0,
                report: None,
            }),
        }
    }

    /// Register one live worker. Dropping the returned guard is the worker's
    /// drain acknowledgement.
    ///
    /// # Errors
    /// Registration after finalization or an unrepresentable worker count is
    /// refused before counters change.
    pub fn register_worker(&self) -> Result<DrainWorker<'_, 'a>, DrainFinalizeError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.report.is_some() {
            return Err(DrainFinalizeError::RegistrationClosed);
        }
        let registered_workers = state
            .registered_workers
            .checked_add(1)
            .ok_or(DrainFinalizeError::WorkerCountOverflow)?;
        let active_workers = state
            .active_workers
            .checked_add(1)
            .ok_or(DrainFinalizeError::WorkerCountOverflow)?;
        state.registered_workers = registered_workers;
        state.active_workers = active_workers;
        Ok(DrainWorker {
            tracker: self,
            released: false,
        })
    }

    /// Mint the immutable report only after the gate was requested and every
    /// registered worker guard drained. Exact replay returns the same report.
    ///
    /// # Errors
    /// An unrequested gate, zero registered workers, or any live worker fails
    /// closed without finalizing the tracker.
    pub fn finalize(&self) -> Result<DrainFinalizeReport, DrainFinalizeError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(report) = state.report {
            return Ok(report);
        }
        if !self.gate.is_requested() {
            return Err(DrainFinalizeError::CancellationNotRequested);
        }
        if state.registered_workers == 0 {
            return Err(DrainFinalizeError::NoRegisteredWorkers);
        }
        if state.active_workers != 0 || state.drained_workers != state.registered_workers {
            return Err(DrainFinalizeError::WorkersStillRunning {
                active: state.active_workers,
            });
        }
        let report = DrainFinalizeReport {
            run: self.run,
            registered_workers: state.registered_workers,
            drained_workers: state.drained_workers,
            content_hash: drain_finalize_report_content(
                self.run.0,
                state.registered_workers,
                state.drained_workers,
            ),
        };
        state.report = Some(report);
        Ok(report)
    }
}

/// RAII proof that one worker still belongs to a tracked old run.
#[derive(Debug)]
pub struct DrainWorker<'tracker, 'gate> {
    tracker: &'tracker DrainTracker<'gate>,
    released: bool,
}

impl Drop for DrainWorker<'_, '_> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let mut state = self
            .tracker
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.active_workers != 0 {
            state.active_workers -= 1;
            state.drained_workers += 1;
        }
        self.released = true;
    }
}

/// Structured refusal from the drain/finalize attestation boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainFinalizeError {
    /// Finalization was attempted before cancellation was requested.
    CancellationNotRequested,
    /// A zero-worker tracker carries no evidence of a drained executor run.
    NoRegisteredWorkers,
    /// At least one admitted worker guard remains live.
    WorkersStillRunning {
        /// Exact live guard count at refusal.
        active: u64,
    },
    /// Finalization already closed worker admission.
    RegistrationClosed,
    /// Worker accounting cannot be represented in `u64`.
    WorkerCountOverflow,
}

impl core::fmt::Display for DrainFinalizeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CancellationNotRequested => {
                write!(f, "cannot finalize before cancellation is requested")
            }
            Self::NoRegisteredWorkers => {
                write!(
                    f,
                    "cannot attest a drained run with zero registered workers"
                )
            }
            Self::WorkersStillRunning { active } => write!(
                f,
                "cannot finalize while {active} old-run worker guard(s) remain live"
            ),
            Self::RegistrationClosed => {
                write!(
                    f,
                    "the drained run is already finalized; worker admission is closed"
                )
            }
            Self::WorkerCountOverflow => {
                write!(f, "executor drain worker count overflowed u64")
            }
        }
    }
}

impl core::error::Error for DrainFinalizeError {}

/// Marker returned by kernels that observed cancellation at a tile boundary
/// (plan Appendix B: `run(...) -> ControlFlow<Cancelled, Out>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

/// A typed tile-local refusal that requests sibling drain without pretending
/// the condition was either ordinary cancellation or a panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileFailure {
    /// The tile's scoped arena refused an allocation.
    Allocation(fs_alloc::AllocError),
    /// A declared G4 plan injected a failure at a numbered kernel touch.
    InjectedFault {
        /// Version of the seed-to-fault mapping.
        plan_version: u32,
        /// Seed from which the tile/touch plan was derived.
        plan_seed: u64,
        /// Number of logical tiles in the selection domain.
        tiles: u64,
        /// Number of numbered touches available per logical tile.
        touches_per_tile: u32,
        /// One-based touch within the selected logical tile.
        touch: u32,
    },
}

impl core::fmt::Display for TileFailure {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Allocation(error) => write!(f, "tile arena allocation refused: {error}"),
            Self::InjectedFault {
                plan_version,
                plan_seed,
                tiles,
                touches_per_tile,
                touch,
            } => write!(
                f,
                "declared tile fault v{plan_version} injected at touch {touch}/{touches_per_tile} \
                 (plan seed {plan_seed:#018x}, tile domain {tiles})"
            ),
        }
    }
}

impl core::error::Error for TileFailure {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::InjectedFault { .. } => None,
        }
    }
}

#[derive(Default)]
pub(crate) struct RefusalSink {
    lowest: Mutex<Option<(u64, TileFailure)>>,
}

impl RefusalSink {
    fn record(&self, tile: u64, failure: TileFailure) {
        let mut lowest = self
            .lowest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if lowest
            .as_ref()
            .is_none_or(|(recorded_tile, _)| tile < *recorded_tile)
        {
            *lowest = Some((tile, failure));
        }
    }

    pub(crate) fn take(&self) -> Option<(u64, TileFailure)> {
        self.lowest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

/// The per-tile execution context handed to [`crate::TileKernel::run`].
/// Lifetime-scoped: the arena (and everything allocated from it) cannot
/// outlive the tile's scope — fs-alloc's lifetime discipline does the
/// enforcement.
pub struct Cx<'s> {
    gate: &'s CancelGate,
    arena: &'s fs_alloc::Arena,
    key: StreamKey,
    budget: Budget,
    mode: ExecMode,
    refusals: Option<&'s RefusalSink>,
    lease: Option<&'s fs_alloc::OperationMemoryLease>,
    clock: Option<&'s dyn asupersync::time::TimeSource>,
}

impl<'s> Cx<'s> {
    /// Assemble a context (the executor's job; kernels only consume it).
    #[must_use]
    pub fn new(
        gate: &'s CancelGate,
        arena: &'s fs_alloc::Arena,
        key: StreamKey,
        budget: Budget,
        mode: ExecMode,
    ) -> Self {
        Cx {
            gate,
            arena,
            key,
            budget,
            mode,
            refusals: None,
            lease: None,
            clock: None,
        }
    }

    /// Attach an ambient deterministic time source (bead sj31i.6).
    ///
    /// Budget accountants admitted from this context enforce the
    /// budget's deadline against this clock. A context whose budget
    /// carries a deadline but no ambient clock fails budget admission
    /// closed rather than running un-timed.
    #[must_use]
    pub fn with_time_source(mut self, clock: &'s dyn asupersync::time::TimeSource) -> Self {
        self.clock = Some(clock);
        self
    }

    /// The ambient time source, when the executor attached one.
    #[must_use]
    pub fn time_source(&self) -> Option<&'s dyn asupersync::time::TimeSource> {
        self.clock
    }

    pub(crate) fn new_with_refusal_sink(
        gate: &'s CancelGate,
        arena: &'s fs_alloc::Arena,
        key: StreamKey,
        budget: Budget,
        mode: ExecMode,
        refusals: &'s RefusalSink,
        lease: &'s fs_alloc::OperationMemoryLease,
    ) -> Self {
        Cx {
            gate,
            arena,
            key,
            budget,
            mode,
            refusals: Some(refusals),
            lease: Some(lease),
            clock: None,
        }
    }

    /// The run's operation memory lease, when this context came from a
    /// pool run (bead wf9.16.1). Kernels admit output payload storage
    /// through it (`fs_alloc::LeasedVec::with_capacity(cx.lease()?, ..)`);
    /// manually constructed contexts have none.
    #[must_use]
    pub fn lease(&self) -> Option<&'s fs_alloc::OperationMemoryLease> {
        self.lease
    }

    /// Poll the cancellation gate: the MANDATORY call at tile boundaries
    /// (and at bounded strides inside long tiles). Returns `Err(Cancelled)`
    /// when a request is pending; the kernel converts that into
    /// `ControlFlow::Break(Cancelled)` and returns promptly.
    ///
    /// # Errors
    /// [`Cancelled`] when cancellation has been requested.
    #[inline]
    pub fn checkpoint(&self) -> Result<(), Cancelled> {
        if self.gate.is_requested() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }

    /// Borrow this context's original invocation cancellation gate.
    ///
    /// Nested native solvers must share this gate so cancellation and publication
    /// remain bound to the same invocation. No replacement gate is created.
    #[inline]
    #[must_use]
    pub const fn cancel_gate(&self) -> &'s CancelGate {
        self.gate
    }

    /// Non-consuming form of the poll for `while !cx.is_cancel_requested()`
    /// loop shapes.
    #[inline]
    #[must_use]
    pub fn is_cancel_requested(&self) -> bool {
        self.gate.is_requested()
    }

    /// Adapt this context to an unmigrated closure-based cancellation hook
    /// (`&mut dyn FnMut() -> bool`).
    ///
    /// Kernel code and migrated Components must pass `&Cx` directly; use this
    /// adapter only at the boundary of unmigrated solvers or legacy callers.
    pub fn cancel_predicate(&self) -> impl FnMut() -> bool + '_ {
        move || self.is_cancel_requested()
    }

    /// Record a typed tile refusal, request sibling drain, and return the
    /// marker expected by [`crate::TileKernel::run`]'s `ControlFlow::Break`.
    ///
    /// Pool-created contexts surface the lowest observed logical tile as
    /// [`crate::RunError::TileFailed`]. Manually constructed contexts have no
    /// pool refusal sink, but still request their gate so the failure cannot be
    /// ignored accidentally.
    #[must_use]
    pub fn refuse(&self, failure: TileFailure) -> Cancelled {
        if let Some(refusals) = self.refusals {
            refusals.record(self.key.tile, failure);
        }
        self.gate.request();
        Cancelled
    }

    /// The tile-scoped bump arena (O(chunks) reclaim at scope end; escapes
    /// are compile errors — see fs-alloc's contract).
    #[must_use]
    pub fn arena(&self) -> &'s fs_alloc::Arena {
        self.arena
    }

    /// This tile's logical RNG stream identity.
    #[must_use]
    pub fn stream_key(&self) -> StreamKey {
        self.key
    }

    /// Rebind only the semantic seed visible to nested work while preserving
    /// this context's cancellation gate, arena, logical kernel/tile/iteration,
    /// budget, mode, refusal routing, operation lease, and time source.
    ///
    /// Higher-level kernels use this when their public seed is part of result
    /// identity but the pool seed controls scheduling or placement only.
    #[must_use]
    pub fn with_stream_seed(&self, seed: u64) -> Self {
        Self {
            gate: self.gate,
            arena: self.arena,
            key: StreamKey { seed, ..self.key },
            budget: self.budget,
            mode: self.mode,
            refusals: self.refusals,
            lease: self.lease,
            clock: self.clock,
        }
    }

    /// The budget slice this tile runs under (asupersync's vocabulary;
    /// enforcement beyond cancellation lands with the session governor —
    /// see CONTRACT no-claims).
    #[must_use]
    pub fn budget(&self) -> Budget {
        self.budget
    }

    /// The execution mode (provenance, P2).
    #[must_use]
    pub fn mode(&self) -> ExecMode {
        self.mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_run_ids_bind_parent_domain_and_ordinal() {
        let parent = RunId(17);
        let first = parent.derive("org.frankensim.test.phase-a.v1", 0);
        assert_eq!(first, parent.derive("org.frankensim.test.phase-a.v1", 0));
        assert_ne!(first, parent.derive("org.frankensim.test.phase-a.v1", 1));
        assert_ne!(first, parent.derive("org.frankensim.test.phase-b.v1", 0));
        assert_ne!(first, RunId(18).derive("org.frankensim.test.phase-a.v1", 0));
    }

    #[test]
    fn stream_keys_depend_on_every_logical_field_and_nothing_else() {
        let base = StreamKey {
            seed: 1,
            kernel_id: 2,
            tile: 3,
            iteration: 4,
        };
        let k0 = base.key128();
        assert_eq!(k0, base.key128(), "pure function of logical identity");
        for (i, variant) in [
            StreamKey { seed: 9, ..base },
            StreamKey {
                kernel_id: 9,
                ..base
            },
            StreamKey { tile: 9, ..base },
            StreamKey {
                iteration: 9,
                ..base
            },
        ]
        .iter()
        .enumerate()
        {
            assert_ne!(k0, variant.key128(), "field {i} must matter");
        }
    }

    #[test]
    fn gate_records_first_request_and_polls_cheaply() {
        let gate = CancelGate::new();
        assert!(!gate.is_requested());
        assert_eq!(gate.requested_at_ns(), None);
        gate.request();
        let first = gate.requested_at_ns().expect("stamped");
        gate.request(); // later request must not overwrite the first stamp
        assert!(gate.is_requested());
        assert_eq!(gate.requested_at_ns(), Some(first));
        assert!(gate.now_ns() >= first);
    }

    #[test]
    fn clock_free_gate_uses_only_a_non_duration_request_marker() {
        let gate = CancelGate::new_clock_free();
        assert!(!gate.is_requested());
        assert_eq!(gate.now_ns(), 0);
        assert_eq!(gate.requested_at_ns(), None);

        gate.request();
        assert!(gate.is_requested());
        assert_eq!(gate.now_ns(), 0);
        assert_eq!(gate.requested_at_ns(), None);

        gate.request();
        assert_eq!(gate.now_ns(), 0);
        assert_eq!(gate.requested_at_ns(), None);
    }

    #[test]
    fn drain_report_refuses_old_workers_and_closes_late_admission() {
        let gate = CancelGate::new_clock_free();
        let tracker = DrainTracker::new(RunId(0x51), &gate);
        let first = tracker.register_worker().expect("first worker");
        let second = tracker.register_worker().expect("second worker");
        assert_eq!(
            tracker.finalize(),
            Err(DrainFinalizeError::CancellationNotRequested)
        );
        gate.request();
        drop(first);
        assert_eq!(
            tracker.finalize(),
            Err(DrainFinalizeError::WorkersStillRunning { active: 1 })
        );
        drop(second);
        let report = tracker.finalize().expect("all old workers drained");
        assert_eq!(report.run(), RunId(0x51));
        assert_eq!(report.registered_workers(), 2);
        assert_eq!(report.drained_workers(), 2);
        assert_eq!(tracker.finalize(), Ok(report), "finalize replay is exact");
        assert!(matches!(
            tracker.register_worker(),
            Err(DrainFinalizeError::RegistrationClosed)
        ));
    }

    #[test]
    fn drain_report_v1_canonical_grammar_and_hash_are_retained() {
        assert_eq!(
            DRAIN_FINALIZE_REPORT_GRAMMAR_DESCRIPTOR,
            [1, 4, 8, 8, 8, 0, 1, 2, 3]
        );
        let preimage = encode_drain_finalize_report_identity_preimage(0x51, 2, 2);
        assert_eq!(
            preimage,
            [
                1, 0, 0, 0, 0x51, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,
                0,
            ]
        );
        assert_eq!(
            drain_finalize_report_content(0x51, 2, 2).to_hex(),
            "c5c09a1803d05b154d5a8bba2ec50d861dc8ff5e1489b87f26088d82ea843762"
        );
    }

    #[test]
    fn cx_checkpoint_observes_the_gate() {
        let gate = CancelGate::new();
        let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 1,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let rebound = cx.with_stream_seed(9);
            assert_eq!(
                rebound.stream_key(),
                StreamKey {
                    seed: 9,
                    ..cx.stream_key()
                }
            );
            assert_eq!(rebound.mode(), cx.mode());
            assert_eq!(rebound.budget(), cx.budget());
            assert!(core::ptr::eq(rebound.arena(), cx.arena()));
            assert!(cx.checkpoint().is_ok());
            gate.request();
            assert_eq!(cx.checkpoint(), Err(Cancelled));
            assert_eq!(rebound.checkpoint(), Err(Cancelled));
            assert!(cx.is_cancel_requested());
            assert_eq!(cx.mode().name(), "deterministic");
        });
    }
}
