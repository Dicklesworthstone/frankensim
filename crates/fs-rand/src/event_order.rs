//! Identity-first canonical event ordering, monotonic `(stream: u16, seq: u48)`
//! lineage spans, and rigid-motion-invariant Philox stream derivation
//! (bead `frankensim-physika-uplift-root-0vyf4.15`, Layer `L1`).
//!
//! # Why identity-first event canonicalization?
//!
//! Sorting simultaneous fracture ruptures, contact impacts, or particle births
//! by world coordinates `(x, y, z)` before assigning sequential Philox RNG
//! streams breaks Gauntlet G3 metamorphic invariance: a rigid `SE(3)` rotation
//! or translation of the scene can permute simultaneous events and swap every
//! downstream stochastic draw.
//!
//! This module eliminates that fragility with three decoupled primitives:
//!
//! 1. [`EntityStreamId`] packs `(stream: u16 << 48) | (seq: u48)` with nonzero
//!    `stream` and explicit overflow refusal at `2^48`, and [`LineageLedger`]
//!    tracks compact [`LineageSpan`] records with an `O(1)` contiguous
//!    singleton fast path, an `O(log n)` span binary search, and atomic
//!    cycle-checked, tick-monotonic [`LineageLedger::commit_batch`].
//! 2. [`canonicalize_events_identity_first`] validates finiteness fail-closed
//!    before mutating the slice, then orders [`CanonicalEvent`] records strictly
//!    by `(substep_fraction, persistent_link_id, persistent_body_a_id,
//!    persistent_body_b_id)` before falling back to canonical `total_cmp` on
//!    `(position, velocity, normal)` and reporting tie-break usage in
//!    [`CanonicalOrderReport`].
//! 3. [`derive_event_stream_key`] derives a full-width [`StreamKey`] strictly
//!    via [`StreamKey::from_exec_parts`] and [`Stream::at`] from
//!    `(scene_seed ^ emitter_domain_hash, stream_id, tick,
//!    canonical_event_ordinal, particle_index)`, so rigid `SE(3)` transforms
//!    and thread scheduling never swap Philox draws.

#![deny(unsafe_code)]

use core::cmp::Ordering;
use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use crate::{Stream, StreamKey};

/// Number of low bits allocated to the per-stream sequence counter in
/// [`EntityStreamId`].
pub const ENTITY_SEQ_BITS: u32 = 48;

/// Exclusive upper bound (`2^48`) on the sequence field of [`EntityStreamId`].
pub const ENTITY_SEQ_LIMIT: u64 = 1_u64 << ENTITY_SEQ_BITS;

/// Bitmask for the 48-bit sequence field (`2^48 - 1`).
pub const ENTITY_SEQ_MASK: u64 = ENTITY_SEQ_LIMIT - 1;

/// Fixed domain tag folded into the second Philox compression stage of
/// [`derive_event_stream_key`] to separate event-ordinal mixing from direct
/// `(seed, stream, tick)` blocks.
const EVENT_STREAM_KEY_MIX_TAG_LO: u32 = 0x4556_4E54; // "EVNT"
const EVENT_STREAM_KEY_MIX_TAG_HI: u32 = 0x524E_4731; // "RNG1"

/// Errors returned by [`EntityStreamId`], [`LineageSpan`], [`LineageLedger`],
/// and [`canonicalize_events_identity_first`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventOrderError {
    /// Stream identifier `0` is reserved and refused.
    ZeroStreamId,
    /// Sequence number reached or exceeded `2^48` ([`ENTITY_SEQ_LIMIT`]).
    SequenceOverflow {
        /// Stream identifier that overflowed.
        stream: u16,
        /// Offending sequence number or span end.
        seq: u64,
    },
    /// A [`LineageSpan`] declared `count == 0`.
    ZeroSpanCount {
        /// First entity ID of the empty span.
        first: EntityStreamId,
    },
    /// A span's starting sequence overlapped or regressed below a stream's
    /// monotonic sequence frontier.
    SequenceOverlapOrRegression {
        /// Offending stream identifier.
        stream: u16,
        /// Minimum admissible sequence number on this stream.
        expected_min_seq: u64,
        /// Offending span start sequence number.
        got_seq: u64,
    },
    /// A span's tick regressed below the stream's previously committed tick.
    TickRegression {
        /// Offending stream identifier.
        stream: u16,
        /// Previous committed or staged tick on this stream.
        previous_tick: u64,
        /// Offending regressed tick.
        tick: u64,
    },
    /// A root birth span had `parent != first` or `root != first`, or a derived
    /// constructor was called with a root [`BirthCause`] (or vice versa).
    InvalidRootLineage {
        /// First entity ID of the offending span.
        first: EntityStreamId,
        /// Declared parent ID.
        parent: EntityStreamId,
        /// Declared root ID.
        root: EntityStreamId,
    },
    /// A derived span referenced a parent entity that does not exist in either
    /// the committed ledger or the pending atomic batch.
    UnknownParent {
        /// Child span first entity ID.
        entity: EntityStreamId,
        /// Missing parent entity ID.
        parent: EntityStreamId,
    },
    /// A derived span had `child.tick < parent.tick`.
    ParentTickOrderViolation {
        /// Child span first entity ID.
        child: EntityStreamId,
        /// Tick declared on the child span.
        child_tick: u64,
        /// Parent entity ID.
        parent: EntityStreamId,
        /// Tick of the parent span.
        parent_tick: u64,
    },
    /// A derived span declared a `root` that disagreed with the root ancestor
    /// reached by walking parent pointers.
    RootMismatch {
        /// Child span first entity ID.
        entity: EntityStreamId,
        /// Declared root ID on the child span.
        declared_root: EntityStreamId,
        /// Actual root ancestor ID reached from `parent`.
        expected_root: EntityStreamId,
    },
    /// A cycle was detected in the parent lineage graph (including self-parent
    /// or multi-span cycles within one batch).
    LineageCycle {
        /// Entity ID where the cycle closed.
        entity: EntityStreamId,
    },
    /// A floating-point field on an event was `NaN` or `±Inf`.
    NonFiniteField {
        /// Zero-based index of the offending event in the input slice.
        event_index: usize,
        /// Name of the offending field.
        field: &'static str,
    },
}

impl fmt::Display for EventOrderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroStreamId => f.write_str("entity stream id must be nonzero"),
            Self::SequenceOverflow { stream, seq } => write!(
                f,
                "entity sequence {seq} on stream {stream} reached or exceeded 2^48 ({ENTITY_SEQ_LIMIT})"
            ),
            Self::ZeroSpanCount { first } => {
                write!(f, "lineage span starting at {first} must have count >= 1")
            }
            Self::SequenceOverlapOrRegression {
                stream,
                expected_min_seq,
                got_seq,
            } => write!(
                f,
                "stream {stream} span start {got_seq} regressed or overlapped below frontier {expected_min_seq}"
            ),
            Self::TickRegression {
                stream,
                previous_tick,
                tick,
            } => write!(
                f,
                "stream {stream} tick {tick} regressed below previous tick {previous_tick}"
            ),
            Self::InvalidRootLineage {
                first,
                parent,
                root,
            } => write!(
                f,
                "invalid root lineage for span {first}: expected parent=root={first}, got parent={parent}, root={root}"
            ),
            Self::UnknownParent { entity, parent } => {
                write!(
                    f,
                    "lineage span {entity} references unknown parent {parent}"
                )
            }
            Self::ParentTickOrderViolation {
                child,
                child_tick,
                parent,
                parent_tick,
            } => write!(
                f,
                "child span {child} at tick {child_tick} precedes parent {parent} at tick {parent_tick}"
            ),
            Self::RootMismatch {
                entity,
                declared_root,
                expected_root,
            } => write!(
                f,
                "lineage span {entity} declared root {declared_root}, expected {expected_root}"
            ),
            Self::LineageCycle { entity } => {
                write!(f, "cycle detected in entity lineage graph at {entity}")
            }
            Self::NonFiniteField { event_index, field } => write!(
                f,
                "event[{event_index}] has non-finite floating-point value in field {field}"
            ),
        }
    }
}

impl core::error::Error for EventOrderError {}

/// Monotonic 64-bit entity identifier packing `(stream: u16 << 48) | (seq: u48)`.
///
/// # Invariants
/// - `stream` is strictly nonzero (`1..=u16::MAX`), so `raw()` is never zero.
/// - `seq` is strictly below `2^48` ([`ENTITY_SEQ_LIMIT`]).
/// - Round-trip exactness: `EntityStreamId::new(id.stream(), id.seq()) == Ok(id)`
///   and `EntityStreamId::from_raw(id.raw()) == Ok(id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntityStreamId(u64);

impl EntityStreamId {
    /// Pack `(stream, seq)` into a 64-bit entity stream identifier.
    ///
    /// Refuses `stream == 0` ([`EventOrderError::ZeroStreamId`]) and
    /// `seq >= 2^48` ([`EventOrderError::SequenceOverflow`]).
    pub const fn new(stream: u16, seq: u64) -> Result<Self, EventOrderError> {
        if stream == 0 {
            return Err(EventOrderError::ZeroStreamId);
        }
        if seq >= ENTITY_SEQ_LIMIT {
            return Err(EventOrderError::SequenceOverflow { stream, seq });
        }
        Ok(Self(((stream as u64) << ENTITY_SEQ_BITS) | seq))
    }

    /// Decode a raw packed 64-bit integer, refusing stream `0`.
    pub const fn from_raw(raw: u64) -> Result<Self, EventOrderError> {
        let stream = (raw >> ENTITY_SEQ_BITS) as u16;
        if stream == 0 {
            return Err(EventOrderError::ZeroStreamId);
        }
        Ok(Self(raw))
    }

    /// Extract the nonzero 16-bit logical stream identifier.
    #[must_use]
    pub const fn stream(self) -> u16 {
        (self.0 >> ENTITY_SEQ_BITS) as u16
    }

    /// Extract the 48-bit monotonic sequence number (`< 2^48`).
    #[must_use]
    pub const fn seq(self) -> u64 {
        self.0 & ENTITY_SEQ_MASK
    }

    /// Return the exact packed 64-bit representation.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Advance the sequence field within the same stream, refusing overflow at
    /// `2^48` so a sequence increment can never bleed into `stream + 1`.
    pub const fn checked_add_seq(self, delta: u64) -> Result<Self, EventOrderError> {
        let stream = self.stream();
        match self.seq().checked_add(delta) {
            Some(next) if next < ENTITY_SEQ_LIMIT => Self::new(stream, next),
            Some(overflowed) => Err(EventOrderError::SequenceOverflow {
                stream,
                seq: overflowed,
            }),
            None => Err(EventOrderError::SequenceOverflow {
                stream,
                seq: u64::MAX,
            }),
        }
    }
}

impl fmt::Display for EntityStreamId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}:{}", self.stream(), self.seq())
    }
}

/// Authoring or physical mechanism that birthed an entity span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BirthCause {
    /// Initial scene root entity (no prior ancestor; `parent == first`, `root == first`).
    Initial,
    /// Spawned by fracture or bond rupture from an existing parent entity.
    FractureSplit,
    /// Spawned by high-energy contact impact shattering an existing parent entity.
    ImpactShatter,
    /// Secondary dust or debris emitted from an existing parent entity.
    DebrisEmission,
    /// Topology cut or remesh child derived from an existing parent entity.
    TopologyCut,
    /// External/authored root injection (no prior ancestor; `parent == first`, `root == first`).
    ExternalInjection,
}

impl BirthCause {
    /// True when this birth cause introduces a root cohort with no prior parent.
    #[must_use]
    pub const fn is_root_cause(self) -> bool {
        matches!(self, Self::Initial | Self::ExternalInjection)
    }
}

/// Compact lineage record covering a contiguous `[first, first + count)` range
/// of entities born from one common parent, root, cause, and tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineageSpan {
    /// First entity ID in this contiguous sequence span.
    pub first: EntityStreamId,
    /// Number of entities covered by this span (`count >= 1`).
    pub count: u32,
    /// Physical or authoring cause of birth.
    pub cause: BirthCause,
    /// Immediate parent entity (`first` for root spans).
    pub parent: EntityStreamId,
    /// Root ancestor entity (`first` for root spans).
    pub root: EntityStreamId,
    /// Simulation tick at which this span was birthed.
    pub tick: u64,
}

impl LineageSpan {
    /// Construct a validated root span (`cause.is_root_cause()`, `parent == first`,
    /// `root == first`).
    pub const fn new_root(
        first: EntityStreamId,
        count: u32,
        cause: BirthCause,
        tick: u64,
    ) -> Result<Self, EventOrderError> {
        if !cause.is_root_cause() {
            return Err(EventOrderError::InvalidRootLineage {
                first,
                parent: first,
                root: first,
            });
        }
        if count == 0 {
            return Err(EventOrderError::ZeroSpanCount { first });
        }
        let end = first.seq() + (count as u64);
        if end > ENTITY_SEQ_LIMIT {
            return Err(EventOrderError::SequenceOverflow {
                stream: first.stream(),
                seq: end,
            });
        }
        Ok(Self {
            first,
            count,
            cause,
            parent: first,
            root: first,
            tick,
        })
    }

    /// Construct a validated derived span (`!cause.is_root_cause()`).
    pub const fn new_derived(
        first: EntityStreamId,
        count: u32,
        cause: BirthCause,
        parent: EntityStreamId,
        root: EntityStreamId,
        tick: u64,
    ) -> Result<Self, EventOrderError> {
        if cause.is_root_cause() {
            return Err(EventOrderError::InvalidRootLineage {
                first,
                parent,
                root,
            });
        }
        if count == 0 {
            return Err(EventOrderError::ZeroSpanCount { first });
        }
        let end = first.seq() + (count as u64);
        if end > ENTITY_SEQ_LIMIT {
            return Err(EventOrderError::SequenceOverflow {
                stream: first.stream(),
                seq: end,
            });
        }
        Ok(Self {
            first,
            count,
            cause,
            parent,
            root,
            tick,
        })
    }

    /// Stream identifier shared by every entity in this span.
    #[must_use]
    pub const fn stream(self) -> u16 {
        self.first.stream()
    }

    /// Exclusive ending sequence number (`first.seq() + count`).
    #[must_use]
    pub const fn end_seq(self) -> u64 {
        self.first.seq() + (self.count as u64)
    }

    /// Inclusive last entity ID in this span.
    pub const fn last(self) -> Result<EntityStreamId, EventOrderError> {
        if self.count == 0 {
            return Err(EventOrderError::ZeroSpanCount { first: self.first });
        }
        self.first.checked_add_seq((self.count - 1) as u64)
    }

    /// True when `id` lies within `[self.first, self.first + self.count)`.
    #[must_use]
    pub const fn contains(self, id: EntityStreamId) -> bool {
        if id.stream() != self.first.stream() {
            return false;
        }
        let seq = id.seq();
        seq >= self.first.seq() && seq < self.end_seq()
    }
}

/// Which lookup path answered a [`LineageLedger::lookup_with_path`] query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LineageLookupPath {
    /// Answered in `O(1)` direct array indexing from the stream's contiguous
    /// singleton prefix (`count == 1`, dense from `seq == 0`).
    SingletonFastPath,
    /// Answered in `O(log n)` binary search over sorted non-overlapping spans.
    SpanBinarySearch,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct StreamLineage {
    spans: Vec<LineageSpan>,
    /// Length of the leading contiguous prefix where `spans[i]` has
    /// `first.seq() == i` and `count == 1`. Enables exact `O(1)` lookup.
    contiguous_singleton_prefix: u64,
    /// Next admissible sequence number on this stream.
    next_seq: u64,
    /// Tick of the most recently committed span on this stream.
    last_tick: Option<u64>,
}

impl StreamLineage {
    fn push_span(&mut self, span: LineageSpan) {
        let span_idx = u64::try_from(self.spans.len()).unwrap_or(u64::MAX);
        if self.contiguous_singleton_prefix == span_idx
            && span.count == 1
            && span.first.seq() == self.contiguous_singleton_prefix
        {
            self.contiguous_singleton_prefix += 1;
        }
        self.spans.push(span);
        self.next_seq = span.end_seq();
        self.last_tick = Some(span.tick);
    }

    fn lookup_with_path(&self, id: EntityStreamId) -> Option<(LineageSpan, LineageLookupPath)> {
        let seq = id.seq();
        if seq < self.contiguous_singleton_prefix {
            let idx = usize::try_from(seq).ok()?;
            let span = *self.spans.get(idx)?;
            debug_assert!(span.contains(id));
            return Some((span, LineageLookupPath::SingletonFastPath));
        }
        self.lookup_binary_search(id)
            .map(|span| (span, LineageLookupPath::SpanBinarySearch))
    }

    fn lookup_binary_search(&self, id: EntityStreamId) -> Option<LineageSpan> {
        let seq = id.seq();
        let pos = self.spans.partition_point(|span| span.first.seq() <= seq);
        if pos == 0 {
            return None;
        }
        let candidate = self.spans[pos - 1];
        candidate.contains(id).then_some(candidate)
    }
}

/// Deterministic, cycle-free, tick-monotonic entity lineage ledger.
///
/// Uses a `BTreeMap` keyed by stream ID (zero `HashMap`) so iteration and
/// serialization order are completely deterministic. Each stream supports an
/// `O(1)` direct-index fast path over its contiguous singleton prefix and an
/// `O(log n)` binary search over arbitrary multi-entity spans.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LineageLedger {
    streams: BTreeMap<u16, StreamLineage>,
    total_spans: usize,
    total_entities: u64,
}

impl LineageLedger {
    /// Create an empty lineage ledger.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            streams: BTreeMap::new(),
            total_spans: 0,
            total_entities: 0,
        }
    }

    /// Number of committed spans across all streams.
    #[must_use]
    pub const fn span_count(&self) -> usize {
        self.total_spans
    }

    /// Total number of committed entities across all streams.
    #[must_use]
    pub const fn entity_count(&self) -> u64 {
        self.total_entities
    }

    /// Number of active streams with at least one committed span.
    #[must_use]
    pub fn stream_count(&self) -> usize {
        self.streams.len()
    }

    /// Next admissible sequence number for `stream` (`0` if unused).
    #[must_use]
    pub fn next_seq(&self, stream: u16) -> u64 {
        self.streams.get(&stream).map_or(0, |s| s.next_seq)
    }

    /// Most recently committed tick for `stream`, if any.
    #[must_use]
    pub fn last_tick(&self, stream: u16) -> Option<u64> {
        self.streams.get(&stream).and_then(|s| s.last_tick)
    }

    /// Return the next unused [`EntityStreamId`] on `stream` without mutating
    /// the ledger.
    pub fn allocate_next_id(&self, stream: u16) -> Result<EntityStreamId, EventOrderError> {
        EntityStreamId::new(stream, self.next_seq(stream))
    }

    /// Borrow all committed spans for `stream` in strictly ascending sequence
    /// order.
    #[must_use]
    pub fn spans_for_stream(&self, stream: u16) -> &[LineageSpan] {
        self.streams.get(&stream).map_or(&[], |s| s.spans.as_slice())
    }

    /// Look up the [`LineageSpan`] containing `id` using the `O(1)` singleton
    /// fast path when applicable and falling back to `O(log n)` span binary
    /// search otherwise.
    #[must_use]
    pub fn lookup(&self, id: EntityStreamId) -> Option<LineageSpan> {
        self.lookup_with_path(id).map(|(span, _)| span)
    }

    /// Look up `id` and report whether the `O(1)` singleton fast path or the
    /// `O(log n)` span binary search answered the query.
    #[must_use]
    pub fn lookup_with_path(&self, id: EntityStreamId) -> Option<(LineageSpan, LineageLookupPath)> {
        self.streams
            .get(&id.stream())
            .and_then(|stream| stream.lookup_with_path(id))
    }

    /// Look up `id` strictly via `O(log n)` span binary search (useful for
    /// cross-checking fast-path equivalence in Gauntlet G0 tests).
    #[must_use]
    pub fn lookup_binary_search(&self, id: EntityStreamId) -> Option<LineageSpan> {
        self.streams
            .get(&id.stream())
            .and_then(|stream| stream.lookup_binary_search(id))
    }

    /// Resolve the root ancestor entity ID of `id`, if committed.
    #[must_use]
    pub fn root_of(&self, id: EntityStreamId) -> Option<EntityStreamId> {
        let span = self.lookup(id)?;
        if span.cause.is_root_cause() && span.count > 1 {
            Some(id)
        } else {
            Some(span.root)
        }
    }

    /// Atomically validate and commit a batch of [`LineageSpan`] records across
    /// one or more streams.
    ///
    /// Enforces all structural and causal invariants before mutating `self`:
    /// - nonzero span count and `end_seq <= 2^48`;
    /// - strictly monotonic, non-overlapping sequence intervals per stream;
    /// - monotonic non-decreasing ticks per stream;
    /// - root spans satisfy `parent == first && root == first`;
    /// - derived spans reference an existing parent (either committed or within
    ///   this batch), satisfy `parent.tick <= child.tick`, have no cycles
    ///   (including self-cycles and multi-hop intra-batch cycles), and declare
    ///   a `root` matching the root ancestor reached via parent traversal.
    ///
    /// On ANY error, ALL streams remain untouched (zero partial state mutation).
    pub fn commit_batch(&mut self, batch: &[LineageSpan]) -> Result<(), EventOrderError> {
        if batch.is_empty() {
            return Ok(());
        }

        // Phase 1: stage per-stream spans and validate local monotonicity,
        // non-overlap, sequence bounds, and per-stream tick monotonicity.
        let mut staged: BTreeMap<u16, Vec<LineageSpan>> = BTreeMap::new();
        let mut frontiers: BTreeMap<u16, (u64, Option<u64>)> = BTreeMap::new();
        let mut added_entities: u64 = 0;

        for &span in batch {
            if span.count == 0 {
                return Err(EventOrderError::ZeroSpanCount { first: span.first });
            }
            let stream_id = span.stream();
            let end_seq = span
                .first
                .seq()
                .checked_add(u64::from(span.count))
                .ok_or(EventOrderError::SequenceOverflow {
                    stream: stream_id,
                    seq: u64::MAX,
                })?;
            if end_seq > ENTITY_SEQ_LIMIT {
                return Err(EventOrderError::SequenceOverflow {
                    stream: stream_id,
                    seq: end_seq,
                });
            }

            let (next_seq, last_tick) = frontiers.entry(stream_id).or_insert_with(|| {
                self.streams
                    .get(&stream_id)
                    .map_or((0, None), |existing| (existing.next_seq, existing.last_tick))
            });

            if span.first.seq() < *next_seq {
                return Err(EventOrderError::SequenceOverlapOrRegression {
                    stream: stream_id,
                    expected_min_seq: *next_seq,
                    got_seq: span.first.seq(),
                });
            }
            if let Some(prev_tick) = *last_tick
                && span.tick < prev_tick
            {
                return Err(EventOrderError::TickRegression {
                    stream: stream_id,
                    previous_tick: prev_tick,
                    tick: span.tick,
                });
            }

            *next_seq = end_seq;
            *last_tick = Some(span.tick);
            added_entities = added_entities.saturating_add(u64::from(span.count));
            staged.entry(stream_id).or_default().push(span);
        }

        // Phase 2: validate root invariants, parent existence, parent->child
        // tick causality, acyclicity, and root consistency against the unified
        // view (committed + staged) without touching `self`.
        for &span in batch {
            self.validate_span_lineage(span, &staged)?;
        }

        // Phase 3: commit all validated staged spans atomically.
        for (stream_id, spans) in staged {
            let entry = self.streams.entry(stream_id).or_default();
            for span in spans {
                entry.push_span(span);
            }
        }
        self.total_spans += batch.len();
        self.total_entities = self.total_entities.saturating_add(added_entities);
        Ok(())
    }

    fn lookup_tentative(
        &self,
        id: EntityStreamId,
        staged: &BTreeMap<u16, Vec<LineageSpan>>,
    ) -> Option<LineageSpan> {
        if let Some(committed) = self.lookup(id) {
            return Some(committed);
        }
        let pending = staged.get(&id.stream())?;
        let seq = id.seq();
        let pos = pending.partition_point(|span| span.first.seq() <= seq);
        if pos == 0 {
            return None;
        }
        let candidate = pending[pos - 1];
        candidate.contains(id).then_some(candidate)
    }

    fn validate_span_lineage(
        &self,
        span: LineageSpan,
        staged: &BTreeMap<u16, Vec<LineageSpan>>,
    ) -> Result<(), EventOrderError> {
        if span.cause.is_root_cause() {
            if span.parent != span.first || span.root != span.first {
                return Err(EventOrderError::InvalidRootLineage {
                    first: span.first,
                    parent: span.parent,
                    root: span.root,
                });
            }
            return Ok(());
        }

        if span.contains(span.parent) {
            return Err(EventOrderError::LineageCycle {
                entity: span.parent,
            });
        }

        let mut visited: BTreeSet<EntityStreamId> = BTreeSet::new();
        visited.insert(span.first);

        let mut child_entity = span.first;
        let mut child_tick = span.tick;
        let mut cur_parent_id = span.parent;

        loop {
            let parent_span = self.lookup_tentative(cur_parent_id, staged).ok_or(
                EventOrderError::UnknownParent {
                    entity: child_entity,
                    parent: cur_parent_id,
                },
            )?;

            if child_tick < parent_span.tick {
                return Err(EventOrderError::ParentTickOrderViolation {
                    child: child_entity,
                    child_tick,
                    parent: cur_parent_id,
                    parent_tick: parent_span.tick,
                });
            }

            if !visited.insert(parent_span.first) {
                return Err(EventOrderError::LineageCycle {
                    entity: cur_parent_id,
                });
            }

            if parent_span.cause.is_root_cause() {
                let root_valid = if parent_span.count == 1 {
                    span.root == parent_span.first
                } else {
                    span.root == cur_parent_id || span.root == parent_span.root
                };
                if !root_valid {
                    return Err(EventOrderError::RootMismatch {
                        entity: span.first,
                        declared_root: span.root,
                        expected_root: cur_parent_id,
                    });
                }
                return Ok(());
            }

            child_entity = parent_span.first;
            child_tick = parent_span.tick;
            cur_parent_id = parent_span.parent;
        }
    }
}

/// Simulation event carrying identity-first primary sort keys and geometric
/// spatial tie-breakers.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalEvent<T> {
    /// Substep fraction (typically in `[0.0, 1.0]`); must be finite.
    pub substep_fraction: f64,
    /// Persistent topology/bond/link identifier (`0` for non-link events).
    pub persistent_link_id: u64,
    /// Persistent primary body identifier.
    pub persistent_body_a_id: u64,
    /// Persistent secondary body identifier (`0` for unary events).
    pub persistent_body_b_id: u64,
    /// World-space event position (secondary tie-breaker only).
    pub position: [f64; 3],
    /// World-space event velocity (secondary tie-breaker only).
    pub velocity: [f64; 3],
    /// World-space event normal (secondary tie-breaker only).
    pub normal: [f64; 3],
    /// Caller-owned event payload.
    pub payload: T,
}

impl<T> CanonicalEvent<T> {
    /// Canonical IEEE-754 bit pattern of `substep_fraction` with `-0.0`
    /// normalized to `+0.0`.
    #[must_use]
    pub fn substep_fraction_bits(&self) -> u64 {
        canonical_zero(self.substep_fraction).to_bits()
    }

    /// Primary identity key tuple `(substep_fraction_bits, link, body_a, body_b)`.
    #[must_use]
    pub fn primary_identity_key(&self) -> (u64, u64, u64, u64) {
        (
            self.substep_fraction_bits(),
            self.persistent_link_id,
            self.persistent_body_a_id,
            self.persistent_body_b_id,
        )
    }
}

/// Deterministic summary produced by [`canonicalize_events_identity_first`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CanonicalOrderReport {
    /// Total number of events canonicalized.
    pub event_count: usize,
    /// Number of adjacent pairs in the canonicalized slice that shared an
    /// identical primary identity tuple and therefore required spatial
    /// `total_cmp` tie-breaking.
    pub spatial_tie_break_count: usize,
    /// True iff at least one primary-key tie occurred.
    pub used_spatial_tie_break: bool,
}

#[inline]
fn canonical_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
fn cmp_canonical_f64(a: f64, b: f64) -> Ordering {
    canonical_zero(a).total_cmp(&canonical_zero(b))
}

#[inline]
fn cmp_canonical_vec3(a: [f64; 3], b: [f64; 3]) -> Ordering {
    cmp_canonical_f64(a[0], b[0])
        .then_with(|| cmp_canonical_f64(a[1], b[1]))
        .then_with(|| cmp_canonical_f64(a[2], b[2]))
}

#[inline]
fn cmp_primary_identity<T>(a: &CanonicalEvent<T>, b: &CanonicalEvent<T>) -> Ordering {
    cmp_canonical_f64(a.substep_fraction, b.substep_fraction)
        .then_with(|| a.persistent_link_id.cmp(&b.persistent_link_id))
        .then_with(|| a.persistent_body_a_id.cmp(&b.persistent_body_a_id))
        .then_with(|| a.persistent_body_b_id.cmp(&b.persistent_body_b_id))
}

#[inline]
fn cmp_spatial_tiebreak<T>(a: &CanonicalEvent<T>, b: &CanonicalEvent<T>) -> Ordering {
    cmp_canonical_vec3(a.position, b.position)
        .then_with(|| cmp_canonical_vec3(a.velocity, b.velocity))
        .then_with(|| cmp_canonical_vec3(a.normal, b.normal))
}

fn validate_event_finiteness<T>(
    event: &CanonicalEvent<T>,
    event_index: usize,
) -> Result<(), EventOrderError> {
    if !event.substep_fraction.is_finite() {
        return Err(EventOrderError::NonFiniteField {
            event_index,
            field: "substep_fraction",
        });
    }
    for (axis, name) in [
        (event.position[0], "position[0]"),
        (event.position[1], "position[1]"),
        (event.position[2], "position[2]"),
        (event.velocity[0], "velocity[0]"),
        (event.velocity[1], "velocity[1]"),
        (event.velocity[2], "velocity[2]"),
        (event.normal[0], "normal[0]"),
        (event.normal[1], "normal[1]"),
        (event.normal[2], "normal[2]"),
    ] {
        if !axis.is_finite() {
            return Err(EventOrderError::NonFiniteField {
                event_index,
                field: name,
            });
        }
    }
    Ok(())
}

/// Validate finiteness fail-closed and sort `events` in place by identity first.
///
/// Sort key precedence:
/// 1. `(substep_fraction, persistent_link_id, persistent_body_a_id,
///    persistent_body_b_id)` (with `-0.0` canonicalized to `+0.0`).
/// 2. Only on exact primary-key ties: canonical `total_cmp` over
///    `(position, velocity, normal)`.
///
/// If ANY event contains a `NaN` or `±Inf` scalar/vector component, returns
/// `Err(EventOrderError::NonFiniteField { .. })` without mutating `events`.
pub fn canonicalize_events_identity_first<T>(
    events: &mut [CanonicalEvent<T>],
) -> Result<CanonicalOrderReport, EventOrderError> {
    canonicalize_events_identity_first_with_validator(events, |_| true)
}

/// Like [`canonicalize_events_identity_first`], with an additional caller
/// predicate checking that custom payload `T` contains only finite scalars.
pub fn canonicalize_events_identity_first_with_validator<T, F>(
    events: &mut [CanonicalEvent<T>],
    mut payload_is_finite: F,
) -> Result<CanonicalOrderReport, EventOrderError>
where
    F: FnMut(&T) -> bool,
{
    // Fail-closed pre-pass: refuse any non-finite input before mutating order.
    for (idx, event) in events.iter().enumerate() {
        validate_event_finiteness(event, idx)?;
        if !payload_is_finite(&event.payload) {
            return Err(EventOrderError::NonFiniteField {
                event_index: idx,
                field: "payload",
            });
        }
    }

    events.sort_by(|a, b| {
        cmp_primary_identity(a, b).then_with(|| cmp_spatial_tiebreak(a, b))
    });

    // Compute tie-break telemetry over the canonicalized sequence so the report
    // itself is strictly permutation-invariant (independent of sort comparisons).
    let mut spatial_tie_break_count = 0usize;
    for pair in events.windows(2) {
        if cmp_primary_identity(&pair[0], &pair[1]) == Ordering::Equal {
            spatial_tie_break_count += 1;
        }
    }

    Ok(CanonicalOrderReport {
        event_count: events.len(),
        spatial_tie_break_count,
        used_spatial_tie_break: spatial_tie_break_count > 0,
    })
}

/// Full logical identity used to derive a rigid-motion-invariant Philox
/// [`StreamKey`] for one stochastic event/particle draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EventStreamIdentity {
    /// Study/scene stochastic seed.
    pub scene_seed: u64,
    /// Stable 64-bit hash of the emitter domain (see [`emitter_domain_hash`]).
    pub emitter_domain_hash: u64,
    /// Persistent entity or lineage stream identifier (`stream_id` or packed
    /// [`EntityStreamId::raw`]).
    pub stream_id: u64,
    /// Simulation tick index.
    pub tick: u64,
    /// Zero-based ordinal after [`canonicalize_events_identity_first`].
    pub canonical_event_ordinal: u64,
    /// Zero-based spawned particle/fragment index within the event.
    pub particle_index: u64,
}

impl EventStreamIdentity {
    /// Derive the deterministic [`StreamKey`] bound to every field of `self`.
    #[must_use]
    pub fn derive_stream_key(self) -> StreamKey {
        derive_event_stream_key(
            self.scene_seed,
            self.emitter_domain_hash,
            self.stream_id,
            self.tick,
            self.canonical_event_ordinal,
            self.particle_index,
        )
    }
}

/// Deterministically hash an emitter domain label into a 64-bit mixing seed
/// (FNV-1a-64 followed by SplitMix64 avalanche finalization).
#[must_use]
pub const fn emitter_domain_hash(domain: &str) -> u64 {
    let bytes = domain.as_bytes();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    // SplitMix64 finalizer for full 64-bit bit-diffusion.
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Derive a deterministic Philox [`StreamKey`] strictly via
/// [`StreamKey::from_exec_parts`] and [`Stream::at`] from
/// `(scene_seed ^ emitter_domain_hash, stream_id, tick,
/// canonical_event_ordinal, particle_index)`.
///
/// Every 64-bit input is absorbed without truncation across three Philox4x32-10
/// compression stages, ensuring that:
/// - two distinct breaks, ticks, ordinals, streams, or particles never alias;
/// - rigid `SE(3)` scene rotations/translations and worker schedules never
///   perturb any downstream Philox draw.
#[must_use]
pub fn derive_event_stream_key(
    scene_seed: u64,
    emitter_domain_hash: u64,
    stream_id: u64,
    tick: u64,
    canonical_event_ordinal: u64,
    particle_index: u64,
) -> StreamKey {
    let root_seed = scene_seed ^ emitter_domain_hash;
    let stream_lo = stream_id as u32;
    let stream_hi = (stream_id >> 32) as u32;

    // Stage 1: bind (root_seed, stream_id, tick).
    let stage1_key = StreamKey::from_exec_parts(
        root_seed,
        u64::from(stream_hi),
        u64::from(stream_lo),
        0,
    )
    .expect("u32 stream halves and iteration 0 always fit StreamKey::from_exec_parts");
    let stage1 = Stream::at(stage1_key, tick);

    // Stage 2: bind canonical_event_ordinal with fixed domain tag.
    let stage2_seed = (u64::from(stage1[1]) << 32) | u64::from(stage1[0]);
    let stage2_key = StreamKey::from_exec_parts(
        stage2_seed,
        u64::from(stage1[3] ^ EVENT_STREAM_KEY_MIX_TAG_HI),
        u64::from(stage1[2] ^ EVENT_STREAM_KEY_MIX_TAG_LO),
        0,
    )
    .expect("u32 Philox words and iteration 0 always fit StreamKey::from_exec_parts");
    let stage2 = Stream::at(stage2_key, canonical_event_ordinal);

    // Stage 3: bind particle_index and emit the final StreamKey.
    let stage3_seed = (u64::from(stage2[1]) << 32) | u64::from(stage2[0]);
    let stage3_key = StreamKey::from_exec_parts(
        stage3_seed,
        u64::from(stage2[3]),
        u64::from(stage2[2]),
        0,
    )
    .expect("u32 Philox words and iteration 0 always fit StreamKey::from_exec_parts");
    let final_block = Stream::at(stage3_key, particle_index);

    let derived_seed = (u64::from(final_block[1]) << 32) | u64::from(final_block[0]);
    StreamKey::from_exec_parts(
        derived_seed,
        u64::from(final_block[3]),
        u64::from(final_block[2]),
        0,
    )
    .expect("u32 Philox words and iteration 0 always fit StreamKey::from_exec_parts")
}

/// Convenience wrapper around [`derive_event_stream_key`] accepting an
/// [`EntityStreamId`] directly.
#[must_use]
pub fn derive_entity_event_stream_key(
    scene_seed: u64,
    emitter_domain_hash: u64,
    entity_stream: EntityStreamId,
    tick: u64,
    canonical_event_ordinal: u64,
    particle_index: u64,
) -> StreamKey {
    derive_event_stream_key(
        scene_seed,
        emitter_domain_hash,
        entity_stream.raw(),
        tick,
        canonical_event_ordinal,
        particle_index,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_math::det;

    /// Construct a deterministic `SO(3)` rotation matrix from a nonzero
    /// quaternion `(w, x, y, z)` using `fs_math::det::sqrt` (zero platform libm).
    fn so3_from_quat(q: [f64; 4]) -> [[f64; 3]; 3] {
        let norm = det::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        let w = q[0] / norm;
        let x = q[1] / norm;
        let y = q[2] / norm;
        let z = q[3] / norm;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    fn mat3_mul_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    fn mat3_det(m: &[[f64; 3]; 3]) -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    fn assert_is_so3(m: &[[f64; 3]; 3], rot_idx: usize) {
        assert!(
            (mat3_det(m) - 1.0).abs() < 1e-12,
            "rotation {rot_idx} must have determinant +1"
        );
        for i in 0..3 {
            for j in 0..3 {
                let dot = m[0][i] * m[0][j] + m[1][i] * m[1][j] + m[2][i] * m[2][j];
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - want).abs() < 1e-12,
                    "rotation {rot_idx} failed orthogonality at ({i}, {j})"
                );
            }
        }
    }

    fn seeded_two_stream_ledger() -> (LineageLedger, EntityStreamId, EntityStreamId, LineageSpan) {
        let mut ledger = LineageLedger::new();
        let root1 = EntityStreamId::new(1, 0).expect("r1");
        let root2 = EntityStreamId::new(2, 0).expect("r2");
        ledger
            .commit_batch(&[
                LineageSpan::new_root(root1, 1, BirthCause::Initial, 5).expect("s1"),
                LineageSpan::new_root(root2, 1, BirthCause::Initial, 5).expect("s2"),
            ])
            .expect("initial commit");
        let valid_stream1_span = LineageSpan::new_derived(
            EntityStreamId::new(1, 1).expect("1:1"),
            2,
            BirthCause::FractureSplit,
            root1,
            root1,
            6,
        )
        .expect("valid span");
        (ledger, root1, root2, valid_stream1_span)
    }

    fn collect_event_draws(
        ordered: &[CanonicalEvent<u32>],
        scene_seed: u64,
        domain_hash: u64,
        tick: u64,
    ) -> (Vec<u32>, Vec<[u64; 4]>) {
        let payloads: Vec<u32> = ordered.iter().map(|e| e.payload).collect();
        let mut draws = Vec::with_capacity(ordered.len() * 3);
        for (ordinal, ev) in ordered.iter().enumerate() {
            let stream_id = EntityStreamId::new(1, ev.persistent_link_id)
                .expect("valid stream id")
                .raw();
            for particle_index in 0..3_u64 {
                let key = derive_event_stream_key(
                    scene_seed,
                    domain_hash,
                    stream_id,
                    tick,
                    ordinal as u64,
                    particle_index,
                );
                let mut stream = key.stream();
                draws.push([
                    stream.next_f64().to_bits(),
                    stream.next_f64().to_bits(),
                    stream.next_f64().to_bits(),
                    stream.next_f64().to_bits(),
                ]);
            }
        }
        (payloads, draws)
    }

    fn shuffle_deterministic<T>(items: &mut [T], seed: u64) {
        let mut rng = StreamKey {
            seed,
            kernel: 0x5150_0001,
            tile: 0,
        }
        .stream();
        for i in (1..items.len()).rev() {
            let j = usize::try_from(rng.next_below((i + 1) as u64)).expect("index fits usize");
            items.swap(i, j);
        }
    }

    // -----------------------------------------------------------------------
    // G0: Invariants
    // -----------------------------------------------------------------------

    #[test]
    fn g0_entity_stream_id_round_trip_and_bounds() {
        for stream in [1_u16, 2, 7, 255, 4096, u16::MAX] {
            for seq in [0_u64, 1, 42, (1_u64 << 32) + 7, ENTITY_SEQ_MASK] {
                let id = EntityStreamId::new(stream, seq).expect("valid entity stream id");
                assert_eq!(id.stream(), stream);
                assert_eq!(id.seq(), seq);
                assert_ne!(id.raw(), 0);
                assert_eq!(EntityStreamId::from_raw(id.raw()), Ok(id));
                assert_eq!(EntityStreamId::new(id.stream(), id.seq()), Ok(id));
            }
        }

        // Stream 0 is refused on both constructors.
        assert_eq!(EntityStreamId::new(0, 0), Err(EventOrderError::ZeroStreamId));
        assert_eq!(EntityStreamId::new(0, 99), Err(EventOrderError::ZeroStreamId));
        assert_eq!(EntityStreamId::from_raw(0), Err(EventOrderError::ZeroStreamId));
        assert_eq!(
            EntityStreamId::from_raw(ENTITY_SEQ_MASK),
            Err(EventOrderError::ZeroStreamId)
        );

        // Overflow at 2^48 is refused explicitly.
        assert_eq!(
            EntityStreamId::new(1, ENTITY_SEQ_LIMIT),
            Err(EventOrderError::SequenceOverflow {
                stream: 1,
                seq: ENTITY_SEQ_LIMIT,
            })
        );
        assert_eq!(
            EntityStreamId::new(5, u64::MAX),
            Err(EventOrderError::SequenceOverflow {
                stream: 5,
                seq: u64::MAX,
            })
        );
        let at_max = EntityStreamId::new(3, ENTITY_SEQ_MASK).expect("max valid seq");
        assert_eq!(
            at_max.checked_add_seq(1),
            Err(EventOrderError::SequenceOverflow {
                stream: 3,
                seq: ENTITY_SEQ_LIMIT,
            })
        );
        assert_eq!(at_max.checked_add_seq(0), Ok(at_max));
    }

    #[test]
    fn g0_lineage_lookup_fast_path_and_binary_search_agree() {
        let mut ledger = LineageLedger::new();

        // Commit 64 contiguous singletons starting at seq 0 on stream 1.
        let mut init_batch = Vec::new();
        for seq in 0..64_u64 {
            let id = EntityStreamId::new(1, seq).expect("id");
            init_batch.push(LineageSpan::new_root(id, 1, BirthCause::Initial, 0).expect("root"));
        }
        ledger.commit_batch(&init_batch).expect("commit singletons");

        // All 64 must hit the O(1) singleton fast path and agree with binary search.
        for seq in 0..64_u64 {
            let id = EntityStreamId::new(1, seq).expect("id");
            let (fast_span, path) = ledger.lookup_with_path(id).expect("found");
            assert_eq!(path, LineageLookupPath::SingletonFastPath);
            assert_eq!(Some(fast_span), ledger.lookup_binary_search(id));
            assert_eq!(ledger.root_of(id), Some(id));
        }

        // Now append a multi-entity span [64..96), a gap, a second span [110..118),
        // and trailing singletons [118..122).
        let parent_a = EntityStreamId::new(1, 5).expect("parent a");
        let parent_b = EntityStreamId::new(1, 17).expect("parent b");
        let span_a = LineageSpan::new_derived(
            EntityStreamId::new(1, 64).expect("64"),
            32,
            BirthCause::FractureSplit,
            parent_a,
            parent_a,
            10,
        )
        .expect("span a");
        let span_b = LineageSpan::new_derived(
            EntityStreamId::new(1, 110).expect("110"),
            8,
            BirthCause::ImpactShatter,
            parent_b,
            parent_b,
            12,
        )
        .expect("span b");
        let span_c = LineageSpan::new_derived(
            EntityStreamId::new(1, 118).expect("118"),
            1,
            BirthCause::DebrisEmission,
            EntityStreamId::new(1, 70).expect("70"),
            parent_a,
            14,
        )
        .expect("span c");

        ledger
            .commit_batch(&[span_a, span_b, span_c])
            .expect("commit spans");

        assert_eq!(ledger.span_count(), 67);
        assert_eq!(ledger.entity_count(), 64 + 32 + 8 + 1);

        // Exhaustive check across [0..140): fast-path prefix + binary-search tail + gaps.
        for seq in 0..140_u64 {
            let id = EntityStreamId::new(1, seq).expect("id");
            let got = ledger.lookup_with_path(id);
            let bs = ledger.lookup_binary_search(id);
            assert_eq!(got.map(|(s, _)| s), bs, "fast/binary mismatch at seq {seq}");
            if seq < 64 {
                assert_eq!(
                    got.expect("singleton").1,
                    LineageLookupPath::SingletonFastPath
                );
            } else if (64..96).contains(&seq) || (110..119).contains(&seq) {
                assert_eq!(
                    got.expect("span hit").1,
                    LineageLookupPath::SpanBinarySearch
                );
            } else {
                assert!(got.is_none(), "expected gap at seq {seq}");
            }
        }

        // Verify transitive root resolution for the grandchild at seq 118.
        let grandchild = EntityStreamId::new(1, 118).expect("118");
        assert_eq!(ledger.root_of(grandchild), Some(parent_a));
    }

    #[test]
    fn g0_commit_batch_atomic_rollback_on_cycles_and_tick_violations() {
        let (mut ledger, root1, root2, valid_stream1_span) = seeded_two_stream_ledger();
        let baseline = ledger.clone();

        // 1) Self-cycle on stream 2 after valid stream 1 span.
        let self_cycle = LineageSpan {
            first: EntityStreamId::new(2, 1).expect("2:1"),
            count: 3,
            cause: BirthCause::FractureSplit,
            parent: EntityStreamId::new(2, 2).expect("2:2"),
            root: root2,
            tick: 6,
        };
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, self_cycle]),
            Err(EventOrderError::LineageCycle {
                entity: EntityStreamId::new(2, 2).expect("2:2"),
            })
        );
        assert_eq!(ledger, baseline, "self-cycle must roll back ALL streams");

        // 2) Two-span mutual cycle across streams 2 and 3 after valid stream 1 span.
        let cyc_a = LineageSpan {
            first: EntityStreamId::new(2, 1).expect("2:1"),
            count: 4,
            cause: BirthCause::TopologyCut,
            parent: EntityStreamId::new(3, 2).expect("3:2"),
            root: root1,
            tick: 6,
        };
        let cyc_b = LineageSpan {
            first: EntityStreamId::new(3, 0).expect("3:0"),
            count: 4,
            cause: BirthCause::TopologyCut,
            parent: EntityStreamId::new(2, 3).expect("2:3"),
            root: root1,
            tick: 6,
        };
        assert!(matches!(
            ledger.commit_batch(&[valid_stream1_span, cyc_a, cyc_b]),
            Err(EventOrderError::LineageCycle { .. })
        ));
        assert_eq!(ledger, baseline, "mutual cycle must roll back ALL streams");

        // 3) Parent tick causality violation on a brand-new stream 4 (tick 4 < parent tick 5).
        let early_child = LineageSpan::new_derived(
            EntityStreamId::new(4, 0).expect("4:0"),
            1,
            BirthCause::ImpactShatter,
            root1,
            root1,
            4,
        )
        .expect("early child");
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, early_child]),
            Err(EventOrderError::ParentTickOrderViolation {
                child: EntityStreamId::new(4, 0).expect("4:0"),
                child_tick: 4,
                parent: root1,
                parent_tick: 5,
            })
        );
        assert_eq!(
            ledger, baseline,
            "parent-tick violation must roll back ALL streams"
        );

        // 4) Per-stream tick regression on stream 2 (tick 4 < stream 2 last_tick 5).
        let regressed = LineageSpan::new_root(
            EntityStreamId::new(2, 1).expect("2:1"),
            1,
            BirthCause::ExternalInjection,
            4,
        )
        .expect("regressed root");
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, regressed]),
            Err(EventOrderError::TickRegression {
                stream: 2,
                previous_tick: 5,
                tick: 4,
            })
        );
        assert_eq!(
            ledger, baseline,
            "tick regression must roll back ALL streams"
        );
    }

    #[test]
    fn g0_commit_batch_atomic_rollback_on_parent_root_and_sequence_errors() {
        let (mut ledger, root1, root2, valid_stream1_span) = seeded_two_stream_ledger();
        let baseline = ledger.clone();

        // 5) Unknown parent on stream 3.
        let orphan = LineageSpan::new_derived(
            EntityStreamId::new(3, 0).expect("3:0"),
            1,
            BirthCause::DebrisEmission,
            EntityStreamId::new(9, 99).expect("9:99"),
            root1,
            6,
        )
        .expect("orphan");
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, orphan]),
            Err(EventOrderError::UnknownParent {
                entity: EntityStreamId::new(3, 0).expect("3:0"),
                parent: EntityStreamId::new(9, 99).expect("9:99"),
            })
        );
        assert_eq!(ledger, baseline);

        // 6) Root mismatch on stream 2 (parent is root2, declared root is root1).
        let wrong_root = LineageSpan::new_derived(
            EntityStreamId::new(2, 1).expect("2:1"),
            1,
            BirthCause::FractureSplit,
            root2,
            root1,
            6,
        )
        .expect("wrong root");
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, wrong_root]),
            Err(EventOrderError::RootMismatch {
                entity: EntityStreamId::new(2, 1).expect("2:1"),
                declared_root: root1,
                expected_root: root2,
            })
        );
        assert_eq!(ledger, baseline);

        // 7) Sequence overlap on stream 2 (seq 0 already committed).
        let overlap = LineageSpan::new_derived(
            EntityStreamId::new(2, 0).expect("2:0"),
            1,
            BirthCause::FractureSplit,
            root1,
            root1,
            6,
        )
        .expect("overlap");
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, overlap]),
            Err(EventOrderError::SequenceOverlapOrRegression {
                stream: 2,
                expected_min_seq: 1,
                got_seq: 0,
            })
        );
        assert_eq!(ledger, baseline);

        // 8) Sequence overflow across 2^48 boundary.
        let near_max = EntityStreamId::new(5, ENTITY_SEQ_MASK).expect("near max");
        let overflow_span = LineageSpan {
            first: near_max,
            count: 2,
            cause: BirthCause::Initial,
            parent: near_max,
            root: near_max,
            tick: 6,
        };
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, overflow_span]),
            Err(EventOrderError::SequenceOverflow {
                stream: 5,
                seq: ENTITY_SEQ_LIMIT + 1,
            })
        );
        assert_eq!(ledger, baseline);

        // 9) Zero span count.
        let zero_count = LineageSpan {
            first: EntityStreamId::new(5, 0).expect("5:0"),
            count: 0,
            cause: BirthCause::Initial,
            parent: EntityStreamId::new(5, 0).expect("5:0"),
            root: EntityStreamId::new(5, 0).expect("5:0"),
            tick: 6,
        };
        assert_eq!(
            ledger.commit_batch(&[valid_stream1_span, zero_count]),
            Err(EventOrderError::ZeroSpanCount {
                first: EntityStreamId::new(5, 0).expect("5:0"),
            })
        );
        assert_eq!(ledger, baseline);
    }

    #[test]
    fn g0_commit_batch_accepts_same_tick_multi_generation_in_any_order() {
        let mut ledger = LineageLedger::new();
        let root = EntityStreamId::new(1, 0).expect("root");
        ledger
            .commit_batch(&[LineageSpan::new_root(root, 1, BirthCause::Initial, 0).expect("root")])
            .expect("commit root");

        let gen1 = LineageSpan::new_derived(
            EntityStreamId::new(2, 0).expect("2:0"),
            4,
            BirthCause::FractureSplit,
            root,
            root,
            3,
        )
        .expect("gen1");
        let gen2 = LineageSpan::new_derived(
            EntityStreamId::new(3, 0).expect("3:0"),
            2,
            BirthCause::DebrisEmission,
            EntityStreamId::new(2, 2).expect("2:2"),
            root,
            3,
        )
        .expect("gen2");

        // Submit child before parent in the same atomic batch.
        ledger
            .commit_batch(&[gen2, gen1])
            .expect("reverse-ordered valid cascade commits cleanly");
        assert_eq!(
            ledger.root_of(EntityStreamId::new(3, 1).expect("3:1")),
            Some(root)
        );
        assert_eq!(ledger.next_seq(2), 4);
        assert_eq!(ledger.next_seq(3), 2);
    }

    // -----------------------------------------------------------------------
    // G3: Metamorphic invariance under SO(3)/SE(3) rotations & input shuffles
    // -----------------------------------------------------------------------

    #[test]
    fn g3_100_event_scene_bitwise_invariant_under_10_arbitrary_so3_rotations() {
        let scene_seed = 0x5EED_C0DE_1234_5678_u64;
        let domain_hash = emitter_domain_hash("fs-fracture::rupture-dust-v1");
        let tick = 42_u64;

        // Build 100 fracture/impact events with distinct identity keys and
        // varied simultaneous substep fractions.
        let mut baseline_events: Vec<CanonicalEvent<u32>> = (0..100_u32)
            .map(|i| {
                let frac = f64::from(i % 10) * 0.1;
                let link_id = u64::from(1000 + (i * 37) % 100);
                let body_a = u64::from(1 + (i % 25));
                let body_b = u64::from(100 + ((i * 7) % 25));
                let fi = f64::from(i);
                CanonicalEvent {
                    substep_fraction: frac,
                    persistent_link_id: link_id,
                    persistent_body_a_id: body_a,
                    persistent_body_b_id: body_b,
                    position: [fi * 0.13 - 4.5, (fi * 0.29) - 9.0, fi * 0.07 + 1.25],
                    velocity: [1.5 - fi * 0.02, -3.25 + fi * 0.05, 0.75 + fi * 0.01],
                    normal: [0.6, -0.8, 0.0],
                    payload: i,
                }
            })
            .collect();

        let baseline_report =
            canonicalize_events_identity_first(&mut baseline_events).expect("baseline sort");
        assert_eq!(baseline_report.event_count, 100);
        assert!(!baseline_report.used_spatial_tie_break);
        assert_eq!(baseline_report.spatial_tie_break_count, 0);

        let (base_order, base_draws) =
            collect_event_draws(&baseline_events, scene_seed, domain_hash, tick);

        // 10 distinct arbitrary SO(3) rotations (unit quaternions) + translations.
        let rotations_and_translations: [([f64; 4], [f64; 3]); 10] = [
            ([1.0, 0.2, -0.3, 0.4], [10.0, -5.0, 2.5]),
            ([0.5, 0.5, 0.5, 0.5], [-100.0, 42.0, -7.25]),
            ([0.1, -0.9, 0.3, -0.2], [0.0, 0.0, 1000.0]),
            ([0.7, 0.1, -0.7, 0.1], [3.125, 6.25, -9.5]),
            ([-0.3, 0.4, 0.5, -0.7], [-1.0, -2.0, -3.0]),
            ([0.85, -0.25, -0.15, 0.43], [55.5, -12.25, 8.75]),
            ([0.0, 1.0, 0.0, 0.0], [0.25, 0.5, 0.75]),
            ([0.0, 0.0, 0.6, 0.8], [-250.0, 125.0, 62.5]),
            ([0.92, 0.11, 0.27, -0.26], [17.0, 19.0, 23.0]),
            ([0.33, -0.61, 0.52, 0.49], [-88.0, 99.0, -11.0]),
        ];

        for (rot_idx, (quat, translation)) in rotations_and_translations.iter().enumerate() {
            let rot = so3_from_quat(*quat);
            assert_is_so3(&rot, rot_idx);

            let mut rotated: Vec<CanonicalEvent<u32>> = baseline_events
                .iter()
                .map(|ev| {
                    let rp = mat3_mul_vec3(&rot, ev.position);
                    CanonicalEvent {
                        substep_fraction: ev.substep_fraction,
                        persistent_link_id: ev.persistent_link_id,
                        persistent_body_a_id: ev.persistent_body_a_id,
                        persistent_body_b_id: ev.persistent_body_b_id,
                        position: [
                            rp[0] + translation[0],
                            rp[1] + translation[1],
                            rp[2] + translation[2],
                        ],
                        velocity: mat3_mul_vec3(&rot, ev.velocity),
                        normal: mat3_mul_vec3(&rot, ev.normal),
                        payload: ev.payload,
                    }
                })
                .collect();

            // Also shuffle input order differently per rotation to test
            // joint SE(3) + permutation invariance.
            shuffle_deterministic(&mut rotated, 0xA000 + rot_idx as u64);

            let report = canonicalize_events_identity_first(&mut rotated).expect("rotated sort");
            assert_eq!(report, baseline_report);

            let (rot_order, rot_draws) =
                collect_event_draws(&rotated, scene_seed, domain_hash, tick);
            assert_eq!(
                rot_order, base_order,
                "SO(3) rotation {rot_idx} reordered canonical events"
            );
            assert_eq!(
                rot_draws, base_draws,
                "SO(3) rotation {rot_idx} perturbed Philox draws"
            );
        }
    }

    #[test]
    fn g3_shuffle_invariance_and_spatial_tiebreak_reporting() {
        // Two events intentionally share (frac, link, body_a, body_b) to
        // exercise deterministic spatial total_cmp tie-breaking and reporting.
        let template = vec![
            CanonicalEvent {
                substep_fraction: -0.0,
                persistent_link_id: 7,
                persistent_body_a_id: 1,
                persistent_body_b_id: 2,
                position: [2.0, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                payload: 101_u32,
            },
            CanonicalEvent {
                substep_fraction: 0.0,
                persistent_link_id: 7,
                persistent_body_a_id: 1,
                persistent_body_b_id: 2,
                position: [1.0, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                payload: 102_u32,
            },
            CanonicalEvent {
                substep_fraction: 0.5,
                persistent_link_id: 3,
                persistent_body_a_id: 4,
                persistent_body_b_id: 5,
                position: [-5.0, 0.0, 0.0],
                velocity: [1.0, 2.0, 3.0],
                normal: [1.0, 0.0, 0.0],
                payload: 103_u32,
            },
            CanonicalEvent {
                substep_fraction: 0.0,
                persistent_link_id: 7,
                persistent_body_a_id: 1,
                persistent_body_b_id: 2,
                position: [1.0, 0.0, 0.0],
                velocity: [-1.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                payload: 104_u32,
            },
        ];

        let mut expected = template.clone();
        let expected_report = canonicalize_events_identity_first(&mut expected).expect("sort");
        assert!(expected_report.used_spatial_tie_break);
        assert_eq!(expected_report.spatial_tie_break_count, 2);
        let expected_payloads: Vec<u32> = expected.iter().map(|e| e.payload).collect();
        assert_eq!(expected_payloads, vec![104, 102, 101, 103]);

        // Every shuffled permutation produces the exact same sequence and report.
        for seed in 0..16_u64 {
            let mut copy = template.clone();
            shuffle_deterministic(&mut copy, 0xBEEF + seed);
            let report = canonicalize_events_identity_first(&mut copy).expect("shuffled sort");
            assert_eq!(report, expected_report);
            let payloads: Vec<u32> = copy.iter().map(|e| e.payload).collect();
            assert_eq!(payloads, expected_payloads);
        }
    }

    // -----------------------------------------------------------------------
    // G4: Adversarial non-finite refusal (fail-closed)
    // -----------------------------------------------------------------------

    #[test]
    fn g4_non_finite_refusal_is_fail_closed_for_all_scalar_slots() {
        let base_pair = || {
            vec![
                CanonicalEvent {
                    substep_fraction: 0.75,
                    persistent_link_id: 20,
                    persistent_body_a_id: 2,
                    persistent_body_b_id: 3,
                    position: [1.0, 2.0, 3.0],
                    velocity: [4.0, 5.0, 6.0],
                    normal: [0.0, 1.0, 0.0],
                    payload: 1_u32,
                },
                CanonicalEvent {
                    substep_fraction: 0.25,
                    persistent_link_id: 10,
                    persistent_body_a_id: 1,
                    persistent_body_b_id: 2,
                    position: [0.0, 0.0, 0.0],
                    velocity: [0.0, 0.0, 0.0],
                    normal: [1.0, 0.0, 0.0],
                    payload: 2_u32,
                },
            ]
        };

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for slot in 0..10_usize {
                let mut events = base_pair();
                match slot {
                    0 => events[1].substep_fraction = bad,
                    1..=3 => events[1].position[slot - 1] = bad,
                    4..=6 => events[1].velocity[slot - 4] = bad,
                    7..=9 => events[1].normal[slot - 7] = bad,
                    _ => unreachable!(),
                }
                let before_payloads: Vec<u32> = events.iter().map(|e| e.payload).collect();
                let res = canonicalize_events_identity_first(&mut events);
                assert!(
                    matches!(
                        res,
                        Err(EventOrderError::NonFiniteField { event_index: 1, .. })
                    ),
                    "slot {slot} with {bad} must be refused"
                );
                // Input slice order must be untouched on failure.
                let after_payloads: Vec<u32> = events.iter().map(|e| e.payload).collect();
                assert_eq!(after_payloads, before_payloads);
            }
        }

        // Custom payload validator refusal also leaves slice untouched.
        let mut custom = vec![
            CanonicalEvent {
                substep_fraction: 0.9,
                persistent_link_id: 2,
                persistent_body_a_id: 1,
                persistent_body_b_id: 2,
                position: [0.0; 3],
                velocity: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                payload: 1.0_f64,
            },
            CanonicalEvent {
                substep_fraction: 0.1,
                persistent_link_id: 1,
                persistent_body_a_id: 1,
                persistent_body_b_id: 2,
                position: [0.0; 3],
                velocity: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                payload: f64::NAN,
            },
        ];
        assert_eq!(
            canonicalize_events_identity_first_with_validator(&mut custom, |p| p.is_finite()),
            Err(EventOrderError::NonFiniteField {
                event_index: 1,
                field: "payload",
            })
        );
        assert_eq!(custom[0].persistent_link_id, 2);
    }

    // -----------------------------------------------------------------------
    // G5: Determinism and full-width field sensitivity
    // -----------------------------------------------------------------------

    #[test]
    fn g5_event_stream_key_derivation_is_deterministic_and_field_sensitive() {
        let base = EventStreamIdentity {
            scene_seed: 0x0123_4567_89ab_cdef,
            emitter_domain_hash: emitter_domain_hash("fs-contact::spark-emitter.v1"),
            stream_id: EntityStreamId::new(42, (1_u64 << 35) + 17)
                .expect("stream id")
                .raw(),
            tick: (1_u64 << 33) + 9,
            canonical_event_ordinal: (1_u64 << 34) + 3,
            particle_index: (1_u64 << 36) + 5,
        };
        let k0 = base.derive_stream_key();
        assert_eq!(k0, base.derive_stream_key());
        assert_eq!(
            k0,
            derive_entity_event_stream_key(
                base.scene_seed,
                base.emitter_domain_hash,
                EntityStreamId::from_raw(base.stream_id).expect("raw"),
                base.tick,
                base.canonical_event_ordinal,
                base.particle_index,
            )
        );
        let b0 = Stream::at(k0, 0);

        let variants = [
            EventStreamIdentity {
                scene_seed: base.scene_seed ^ 1,
                ..base
            },
            EventStreamIdentity {
                scene_seed: base.scene_seed ^ (1_u64 << 63),
                ..base
            },
            EventStreamIdentity {
                emitter_domain_hash: emitter_domain_hash("fs-contact::spark-emitter.v2"),
                ..base
            },
            EventStreamIdentity {
                stream_id: base.stream_id ^ 1,
                ..base
            },
            EventStreamIdentity {
                stream_id: base.stream_id ^ (1_u64 << 48),
                ..base
            },
            EventStreamIdentity {
                tick: base.tick ^ 1,
                ..base
            },
            EventStreamIdentity {
                tick: base.tick ^ (1_u64 << 40),
                ..base
            },
            EventStreamIdentity {
                canonical_event_ordinal: base.canonical_event_ordinal ^ 1,
                ..base
            },
            EventStreamIdentity {
                canonical_event_ordinal: base.canonical_event_ordinal ^ (1_u64 << 40),
                ..base
            },
            EventStreamIdentity {
                particle_index: base.particle_index ^ 1,
                ..base
            },
            EventStreamIdentity {
                particle_index: base.particle_index ^ (1_u64 << 40),
                ..base
            },
        ];

        let mut seen_keys = BTreeSet::new();
        seen_keys.insert((k0.seed, k0.kernel, k0.tile));
        for (idx, variant) in variants.iter().enumerate() {
            let kv = variant.derive_stream_key();
            assert_ne!(kv, k0, "variant {idx} must move StreamKey");
            assert_ne!(Stream::at(kv, 0), b0, "variant {idx} must move Philox draw");
            assert!(
                seen_keys.insert((kv.seed, kv.kernel, kv.tile)),
                "variant {idx} collided with another derived StreamKey"
            );
        }
    }
}
