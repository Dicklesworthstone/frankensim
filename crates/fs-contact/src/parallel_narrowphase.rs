//! Strict prefix-ordered parallel narrowphase dispatcher
//! (bead `frankensim-mujoco-robotics-k6d9k.33`, inspired by MuJoCo 4.1.0
//! `engine_collision_driver.c:3659-3695`).
//!
//! ## Determinism guarantee
//! Dynamic work-stealing chunks of size `max(1, n_pairs / (5 * n_threads))`
//! write into borrow-checked disjoint pre-allocated `[pair * max_con ..]`
//! slots using thread-local [`GjkEpaScratch`] workspaces (zero `unsafe`).
//! After all worker threads join at the `std::thread::scope` barrier, contacts
//! are committed into the output vector in **strict `0..n_pairs-1` prefix
//! order**, yielding **bit-identical** output vectors and BLAKE3 digests across
//! `1, 2, 4, 8` threads regardless of scheduling or work stealing.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use fs_blake3::DomainHasher;
use fs_exec::Cx;
use fs_query::gjk_epa::GjkEpaScratch;
use fs_query::primitives::{ContactPoint, ContactQuery};

use crate::multiccd::{
    GeneralContactConfig, GeneralContactError, GeneralContactReceipt, PosedConvexCollider,
    collide_convex,
};

/// Hard worker-thread ceiling honoring repository resource policy (RULE 1.1).
pub const MAX_NARROWPHASE_THREADS: usize = 8;

/// Default maximum contacts stored per candidate pair slot.
pub const DEFAULT_MAX_CONTACTS_PER_PAIR: usize = 8;

/// Default maximum total committed contacts per call.
pub const DEFAULT_MAX_TOTAL_CONTACTS: usize = 65_536;

/// Default EPA iteration budget allocated per worker [`GjkEpaScratch`]
/// (matches `GeneralContactConfig::default().max_iterations`).
pub const DEFAULT_WORKER_EPA_ITERATIONS: usize = 128;

/// Configuration for [`collide_pairs_parallel`] and [`dispatch_pairs_prefix_ordered`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelNarrowphaseConfig {
    /// Requested worker thread count (clamped to `1..=MAX_NARROWPHASE_THREADS`).
    pub num_threads: usize,
    /// Pre-allocated per-pair contact slot capacity (`>= 1`).
    pub max_contacts_per_pair: usize,
    /// Maximum total contacts committed into `out`.
    pub max_total_contacts: usize,
    /// EPA iteration capacity provisioned for each worker's [`GjkEpaScratch`].
    pub epa_iterations: usize,
    /// If `true`, return [`ParallelNarrowphaseError::BudgetExceeded`] when
    /// total demand exceeds `max_total_contacts`; otherwise commit the exact
    /// prefix of `max_total_contacts` contacts and mark `report.truncated = true`.
    pub refuse_on_truncation: bool,
}

impl Default for ParallelNarrowphaseConfig {
    fn default() -> Self {
        Self {
            num_threads: 1,
            max_contacts_per_pair: DEFAULT_MAX_CONTACTS_PER_PAIR,
            max_total_contacts: DEFAULT_MAX_TOTAL_CONTACTS,
            epa_iterations: DEFAULT_WORKER_EPA_ITERATIONS,
            refuse_on_truncation: false,
        }
    }
}

impl ParallelNarrowphaseConfig {
    /// Construct a configuration requesting `num_threads` workers (clamped at execution).
    #[must_use]
    pub const fn with_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = num_threads;
        self
    }

    /// Effective thread count in `1..=MAX_NARROWPHASE_THREADS`.
    #[inline]
    #[must_use]
    pub fn effective_threads(self) -> usize {
        self.num_threads.clamp(1, MAX_NARROWPHASE_THREADS)
    }

    /// Dynamic chunk size `max(1, n_pairs / (5 * n_threads))` matching MuJoCo's
    /// narrowphase work-stealing granularity.
    #[inline]
    #[must_use]
    pub fn chunk_size(n_pairs: usize, n_threads: usize) -> usize {
        let denom = n_threads.max(1).saturating_mul(5);
        (n_pairs / denom).max(1)
    }

    /// Validate configuration invariants.
    ///
    /// # Errors
    /// Returns [`ParallelNarrowphaseError::InvalidConfig`] when slot capacity is zero.
    pub fn validate(self) -> Result<(), ParallelNarrowphaseError> {
        if self.max_contacts_per_pair == 0 {
            return Err(ParallelNarrowphaseError::InvalidConfig(
                "max_contacts_per_pair must be >= 1",
            ));
        }
        Ok(())
    }
}

/// One committed contact tagged with its canonical input pair index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairContact {
    /// Zero-based index into the input `pairs` slice.
    pub pair_index: usize,
    /// Emitted contact geometry in world coordinates.
    pub contact: ContactPoint,
}

/// Summary receipt returned by [`collide_pairs_parallel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelNarrowphaseReport {
    /// Total candidate pairs dispatched.
    pub pair_count: usize,
    /// Number of contacts written into `out`.
    pub emitted_contacts: usize,
    /// Total unclamped contacts generated across all pairs.
    pub total_demand: usize,
    /// Whether `total_demand > max_total_contacts`.
    pub truncated: bool,
    /// Pair chunk size used for dynamic scheduling.
    pub chunk_size: usize,
    /// Effective number of threads used (`1` on sequential fast path).
    pub threads_used: usize,
    /// Domain-separated BLAKE3 digest of `out` in strict prefix order.
    pub blake3_digest: [u8; 32],
}

/// Failure returned by parallel narrowphase dispatch.
#[derive(Debug)]
pub enum ParallelNarrowphaseError {
    /// Invalid configuration parameter.
    InvalidConfig(&'static str),
    /// Cancellation requested through `Cx::checkpoint` / `CancelGate`.
    Cancelled,
    /// Pair `pair_index` failed narrowphase evaluation (always reports the
    /// lowest failing `pair_index` across all threads for determinism).
    PairFailed {
        /// Lowest failing pair index.
        pair_index: usize,
        /// Underlying narrowphase error.
        error: GeneralContactError,
    },
    /// Total unclamped contacts exceeded `max_total_contacts` with
    /// `refuse_on_truncation = true`.
    BudgetExceeded {
        /// Configured cap.
        max_total_contacts: usize,
        /// Observed demand across all pairs.
        demand: usize,
    },
}

impl fmt::Display for ParallelNarrowphaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid parallel narrowphase config: {msg}"),
            Self::Cancelled => write!(f, "parallel narrowphase cancelled"),
            Self::PairFailed { pair_index, error } => {
                write!(f, "narrowphase pair {pair_index} failed: {error:?}")
            }
            Self::BudgetExceeded {
                max_total_contacts,
                demand,
            } => write!(
                f,
                "narrowphase contact demand {demand} exceeds budget {max_total_contacts}"
            ),
        }
    }
}

impl std::error::Error for ParallelNarrowphaseError {}

fn zero_contact_point() -> ContactPoint {
    ContactPoint {
        position: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        tangent1: [1.0, 0.0, 0.0],
        tangent2: [0.0, 1.0, 0.0],
        distance: 0.0,
    }
}

/// Reusable pre-allocated slot buffers for [`collide_pairs_parallel`].
#[derive(Debug, Default)]
pub struct ParallelNarrowphaseWorkspace {
    slots: Vec<ContactPoint>,
    counts: Vec<usize>,
    receipts: Vec<Option<GeneralContactReceipt>>,
}

impl ParallelNarrowphaseWorkspace {
    /// Construct an empty workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow per-pair receipts from the most recent completed call.
    #[must_use]
    pub fn receipts(&self) -> &[Option<GeneralContactReceipt>] {
        &self.receipts
    }

    fn prepare(&mut self, n_pairs: usize, max_per_pair: usize) {
        let total_slots = n_pairs.saturating_mul(max_per_pair);
        if self.slots.len() < total_slots {
            self.slots.resize(total_slots, zero_contact_point());
        }
        self.counts.clear();
        self.counts.resize(n_pairs, 0);
        self.receipts.clear();
        self.receipts.resize(n_pairs, None);
    }
}

/// Compute a canonical domain-separated BLAKE3 digest over the exact IEEE-754
/// bits of committed [`PairContact`]s.
#[must_use]
pub fn contacts_blake3_digest(contacts: &[PairContact]) -> [u8; 32] {
    let mut hasher = DomainHasher::new("org.frankensim.fs-contact.parallel-narrowphase.v1");
    hasher.update(&(contacts.len() as u64).to_le_bytes());
    for pc in contacts {
        hasher.update(&(pc.pair_index as u64).to_le_bytes());
        let c = &pc.contact;
        for v in [
            c.position[0],
            c.position[1],
            c.position[2],
            c.normal[0],
            c.normal[1],
            c.normal[2],
            c.tangent1[0],
            c.tangent1[1],
            c.tangent1[2],
            c.tangent2[0],
            c.tangent2[1],
            c.tangent2[2],
            c.distance,
        ] {
            hasher.update(&v.to_bits().to_le_bytes());
        }
    }
    *hasher.finalize().as_bytes()
}

/// Evaluate general-convex narrowphase across `pairs` using strict
/// prefix-ordered parallel chunk dispatch (bit-identical across `1..=8` threads).
///
/// # Errors
/// Refuses invalid config, cancellation (`Cx::checkpoint`), per-pair failures
/// (always reporting the lowest failing `pair_index`), or contact budget
/// overflow when `par_config.refuse_on_truncation` is `true`.
#[allow(clippy::too_many_lines)]
pub fn collide_pairs_parallel<'a>(
    pairs: &[(PosedConvexCollider<'a>, PosedConvexCollider<'a>)],
    query: &ContactQuery,
    contact_config: &GeneralContactConfig,
    par_config: ParallelNarrowphaseConfig,
    ws: &mut ParallelNarrowphaseWorkspace,
    cx: &Cx<'_>,
    out: &mut Vec<PairContact>,
) -> Result<ParallelNarrowphaseReport, ParallelNarrowphaseError> {
    out.clear();
    par_config.validate()?;
    cx.checkpoint()
        .map_err(|_| ParallelNarrowphaseError::Cancelled)?;

    let n_pairs = pairs.len();
    let requested_threads = par_config.effective_threads();
    let max_per = par_config.max_contacts_per_pair;
    let chunk = ParallelNarrowphaseConfig::chunk_size(n_pairs, requested_threads);
    ws.prepare(n_pairs, max_per);

    if n_pairs == 0 {
        return Ok(ParallelNarrowphaseReport {
            pair_count: 0,
            emitted_contacts: 0,
            total_demand: 0,
            truncated: false,
            chunk_size: chunk,
            threads_used: 1,
            blake3_digest: contacts_blake3_digest(out),
        });
    }

    let threads_used = if requested_threads <= 1 || n_pairs <= 1 {
        1
    } else {
        let n_chunks = n_pairs.div_ceil(chunk);
        requested_threads.min(n_chunks)
    };

    let epa_iters = par_config.epa_iterations.max(contact_config.max_iterations);
    if threads_used == 1 {
        let mut scratch = GjkEpaScratch::new(epa_iters);
        for (pair_index, (a, b)) in pairs.iter().enumerate() {
            if pair_index % chunk == 0 {
                cx.checkpoint()
                    .map_err(|_| ParallelNarrowphaseError::Cancelled)?;
            }
            let slot_start = pair_index * max_per;
            let slot = &mut ws.slots[slot_start..slot_start + max_per];
            let receipt = collide_convex(a, b, query, contact_config, &mut scratch, None, slot)
                .map_err(|error| ParallelNarrowphaseError::PairFailed { pair_index, error })?;
            ws.counts[pair_index] = receipt.count;
            ws.receipts[pair_index] = Some(receipt);
        }
    } else {
        let gate = cx.cancel_gate();
        let active_slots = &mut ws.slots[..n_pairs * max_per];
        let mut queue_items = VecDeque::new();
        for (ci, ((slot_chunk, count_chunk), rec_chunk)) in active_slots
            .chunks_mut(chunk * max_per)
            .zip(ws.counts.chunks_mut(chunk))
            .zip(ws.receipts.chunks_mut(chunk))
            .enumerate()
        {
            queue_items.push_back((ci * chunk, slot_chunk, count_chunk, rec_chunk));
        }
        let queue = Mutex::new(queue_items);
        let cancelled = AtomicBool::new(false);
        let first_err: Mutex<Option<(usize, GeneralContactError)>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..threads_used {
                let q_ref = &queue;
                let cancel_ref = &cancelled;
                let err_ref = &first_err;
                scope.spawn(move || {
                    let mut scratch = GjkEpaScratch::new(epa_iters);
                    loop {
                        if gate.is_requested() {
                            cancel_ref.store(true, Ordering::Release);
                            break;
                        }
                        if cancel_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let work = {
                            let mut guard = q_ref
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            guard.pop_front()
                        };
                        let Some((start_idx, slot_chunk, count_chunk, rec_chunk)) = work else {
                            break;
                        };
                        for local in 0..count_chunk.len() {
                            let pair_index = start_idx + local;
                            let (a, b) = &pairs[pair_index];
                            let s0 = local * max_per;
                            let slot = &mut slot_chunk[s0..s0 + max_per];
                            match collide_convex(
                                a,
                                b,
                                query,
                                contact_config,
                                &mut scratch,
                                None,
                                slot,
                            ) {
                                Ok(rec) => {
                                    count_chunk[local] = rec.count;
                                    rec_chunk[local] = Some(rec);
                                }
                                Err(err) => {
                                    let mut guard = err_ref
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    let replace =
                                        guard.as_ref().is_none_or(|(prev, _)| pair_index < *prev);
                                    if replace {
                                        *guard = Some((pair_index, err));
                                    }
                                    // Stop grabbing later pairs only after recording; keep
                                    // deterministic lowest-index error semantics on any
                                    // concurrently running earlier chunks.
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        });

        if cancelled.load(Ordering::Acquire) || gate.is_requested() {
            return Err(ParallelNarrowphaseError::Cancelled);
        }
        if let Some((pair_index, error)) = first_err
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(ParallelNarrowphaseError::PairFailed { pair_index, error });
        }
    }

    // Strict 0..n_pairs-1 prefix-order commit after worker barrier.
    let mut total_demand = 0usize;
    for &c in &ws.counts[..n_pairs] {
        total_demand = total_demand.saturating_add(c);
    }
    if total_demand > par_config.max_total_contacts && par_config.refuse_on_truncation {
        return Err(ParallelNarrowphaseError::BudgetExceeded {
            max_total_contacts: par_config.max_total_contacts,
            demand: total_demand,
        });
    }
    let emit_cap = total_demand.min(par_config.max_total_contacts);
    if out.capacity() < emit_cap {
        out.reserve(emit_cap - out.len());
    }
    for pair_index in 0..n_pairs {
        let count = ws.counts[pair_index];
        if count == 0 {
            continue;
        }
        let s0 = pair_index * max_per;
        for k in 0..count {
            if out.len() >= par_config.max_total_contacts {
                break;
            }
            out.push(PairContact {
                pair_index,
                contact: ws.slots[s0 + k],
            });
        }
        if out.len() >= par_config.max_total_contacts {
            break;
        }
    }

    let blake3_digest = contacts_blake3_digest(out);
    Ok(ParallelNarrowphaseReport {
        pair_count: n_pairs,
        emitted_contacts: out.len(),
        total_demand,
        truncated: total_demand > par_config.max_total_contacts,
        chunk_size: chunk,
        threads_used,
        blake3_digest,
    })
}

/// Generic strict prefix-ordered chunk dispatcher for custom per-pair collision
/// evaluators writing into disjoint pre-allocated per-pair slices.
///
/// # Errors
/// Returns `Err(None)` on cancellation via `cx`, or `Err(Some((pair_index, err)))`
/// for the lowest failing `pair_index`.
pub fn dispatch_pairs_prefix_ordered<P, T, E, S, InitS, Eval>(
    pairs: &[P],
    max_per_pair: usize,
    num_threads: usize,
    default_item: T,
    cx: &Cx<'_>,
    init_scratch: InitS,
    eval: Eval,
    out: &mut Vec<(usize, T)>,
) -> Result<(), Option<(usize, E)>>
where
    P: Sync,
    T: Copy + Send,
    E: Send,
    InitS: Fn() -> S + Sync,
    Eval: Fn(usize, &P, &mut S, &mut [T]) -> Result<usize, E> + Sync,
{
    out.clear();
    if cx.checkpoint().is_err() {
        return Err(None);
    }
    let n = pairs.len();
    if n == 0 || max_per_pair == 0 {
        return Ok(());
    }
    let threads = num_threads.clamp(1, MAX_NARROWPHASE_THREADS);
    let chunk = ParallelNarrowphaseConfig::chunk_size(n, threads);
    let effective = if threads <= 1 || n <= 1 {
        1
    } else {
        threads.min(n.div_ceil(chunk))
    };

    let mut slots = vec![default_item; n.saturating_mul(max_per_pair)];
    let mut counts = vec![0usize; n];

    if effective == 1 {
        let mut scratch = init_scratch();
        for (idx, pair) in pairs.iter().enumerate() {
            if idx % chunk == 0 && cx.checkpoint().is_err() {
                return Err(None);
            }
            let s0 = idx * max_per_pair;
            let c = eval(idx, pair, &mut scratch, &mut slots[s0..s0 + max_per_pair])
                .map_err(|e| Some((idx, e)))?;
            counts[idx] = c.min(max_per_pair);
        }
    } else {
        let gate = cx.cancel_gate();
        let mut items = VecDeque::new();
        for (ci, (sc, cc)) in slots
            .chunks_mut(chunk * max_per_pair)
            .zip(counts.chunks_mut(chunk))
            .enumerate()
        {
            items.push_back((ci * chunk, sc, cc));
        }
        let queue = Mutex::new(items);
        let cancelled = AtomicBool::new(false);
        let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..effective {
                let q = &queue;
                let cflag = &cancelled;
                let eref = &first_err;
                let init_ref = &init_scratch;
                let eval_ref = &eval;
                scope.spawn(move || {
                    let mut scratch = init_ref();
                    loop {
                        if gate.is_requested() {
                            cflag.store(true, Ordering::Release);
                            break;
                        }
                        if cflag.load(Ordering::Acquire) {
                            break;
                        }
                        let work = {
                            let mut g = q.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            g.pop_front()
                        };
                        let Some((start, sc, cc)) = work else {
                            break;
                        };
                        for local in 0..cc.len() {
                            let idx = start + local;
                            let s0 = local * max_per_pair;
                            match eval_ref(
                                idx,
                                &pairs[idx],
                                &mut scratch,
                                &mut sc[s0..s0 + max_per_pair],
                            ) {
                                Ok(cnt) => cc[local] = cnt.min(max_per_pair),
                                Err(e) => {
                                    let mut g = eref
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    if g.as_ref().is_none_or(|(p, _)| idx < *p) {
                                        *g = Some((idx, e));
                                    }
                                    break;
                                }
                            }
                        }
                    }
                });
            }
        });
        if cancelled.load(Ordering::Acquire) || gate.is_requested() {
            return Err(None);
        }
        if let Some(pair_err) = first_err
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(Some(pair_err));
        }
    }

    for (idx, &cnt) in counts.iter().enumerate() {
        let s0 = idx * max_per_pair;
        for k in 0..cnt {
            out.push((idx, slots[s0 + k]));
        }
    }
    Ok(())
}
