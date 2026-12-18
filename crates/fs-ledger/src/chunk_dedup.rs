//! BLAKE3 fixed-block content-addressed column deduplication and hybrid
//! topology checkpointing (bead `frankensim-physika-uplift-root-0vyf4.15`,
//! Layer `L6`).
//!
//! # Overview
//!
//! Storing full per-tick state columns for large mostly-sleeping or static
//! assemblies wastes gigabytes of checkpoint storage, while duplicating full
//! dynamic topology meshes bloats snapshots unnecessarily. This module solves
//! both with two decoupled, pure-Rust components:
//!
//! 1. [`ChunkedColumnStore`]: slices columnar byte buffers into fixed
//!    power-of-two blocks (`DEFAULT_CHUNK_BYTES = 256 KiB`, admissible range
//!    `4 KiB..=4 MiB`), hashes each block with cryptographic 32-byte BLAKE3
//!    (`fs-blake3`), deduplicates identical blocks by storing only a compact
//!    [`ChunkRef`] (`(digest, pack_id, offset, len)`) with **0 new payload
//!    bytes written**, binds every [`ColumnManifest`] to its exact
//!    [`fs_time::RationalTime`] via a canonical domain-separated BLAKE3 Merkle
//!    signature, polls [`fs_exec::Cx`] for cancellation, and re-verifies every
//!    chunk's BLAKE3 digest on read.
//! 2. [`HybridTopologyCheckpoint`] and [`admit`]: pairs a compact,
//!    tick-monotone structural event log (`(tick, event_kind, parent_id,
//!    deterministic_inputs)`) with deduplicated [`ColumnManifest`] blocks,
//!    enforces [`StateIdentityCharterV2`], [`SnapshotExpectationV2`], and
//!    [`KnownStateSemantics`] validation plus `hash(live_entity_ids)` replay
//!    verification, and enforces pre-allocation [`admit`] overflow and byte
//!    budget checks BEFORE any `Vec::try_reserve_exact`.
//!
//! # Integrity vs. Authenticity Boundary
//!
//! BLAKE3 chunk digests, column Merkle signatures, and checkpoint digests
//! provide strong accidental-corruption and content-consistency verification
//! only. They do **not** mint cryptographic signer authenticity without a
//! caller-supplied verifier and external trust anchor.

#![deny(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use fs_blake3::identity::StrongIdentity as _;
use fs_blake3::{ContentHash, DomainHasher, hash_bytes, hash_domain};
use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::{
    SnapshotContextFieldV2, SnapshotExpectationV2, SnapshotStateCodecIdV2, SnapshotStateSchemaIdV2,
    SnapshotStateTypeIdV2, StateIdentityCharterV2,
};
use fs_time::RationalTime;

use crate::state_checkpoint::{
    KnownStateSemantics, MAX_STATE_CHECKPOINT_LAW_ID_BYTES, StateSlotId,
};

/// Default fixed chunk size for [`ChunkedColumnStore`] (256 KiB).
pub const DEFAULT_CHUNK_BYTES: usize = 256 * 1024;

/// Minimum admissible power-of-two chunk size (4 KiB).
pub const MIN_CHUNK_BYTES: usize = 4 * 1024;

/// Maximum admissible power-of-two chunk size (4 MiB).
pub const MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum pack buffer size before rolling over to a new pack (64 MiB).
pub const DEFAULT_MAX_PACK_BYTES: usize = 64 * 1024 * 1024;

/// Default memory budget for checkpoint admission/deserialization (64 MiB).
pub const DEFAULT_CHECKPOINT_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum UTF-8 byte length of a logical column name.
pub const MAX_COLUMN_NAME_BYTES: usize = 256;

/// Wire magic prefix for canonical [`HybridTopologyCheckpoint`] frames.
pub const HYBRID_CHECKPOINT_MAGIC: [u8; 8] = *b"FSHYBCK1";

/// Canonical wire format version for [`HybridTopologyCheckpoint`].
pub const HYBRID_CHECKPOINT_FORMAT_VERSION: u32 = 1;

const EMPTY_MERKLE_TAG: &str = "fs-ledger/chunk-dedup/empty-merkle/v1";
const LEAF_MERKLE_TAG: &str = "fs-ledger/chunk-dedup/leaf/v1";
const PAIR_MERKLE_TAG: &str = "fs-ledger/chunk-dedup/pair/v1";
const ODD_MERKLE_TAG: &str = "fs-ledger/chunk-dedup/odd/v1";
const COLUMN_SIGNATURE_TAG: &str = "fs-ledger/chunk-dedup/column-signature/v1";
const CATALOG_DIGEST_TAG: &str = "fs-ledger/chunk-dedup/catalog/v1";
const LIVE_ENTITIES_TAG: &str = "fs-ledger/hybrid-checkpoint/live-entities/v1";
const HYBRID_CHECKPOINT_TAG: &str = "fs-ledger/hybrid-checkpoint/envelope/v1";

const ENCODED_CHUNK_REF_BYTES: usize = 32 + 4 + 8 + 4;
const MIN_ENCODED_STRUCTURAL_EVENT_BYTES: usize = 8 + 1 + 8 + 8;
const MIN_ENCODED_COLUMN_MANIFEST_BYTES: usize = 2 + 1 + 8 + 16 + 16 + 4 + 8 + 32 + 32 + 8;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed refusals returned by [`ChunkedColumnStore`] and [`ColumnManifest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkDedupError {
    /// Configured `chunk_bytes` was not a power of two inside `4 KiB..=4 MiB`.
    InvalidChunkSize {
        /// Requested chunk size in bytes.
        requested: usize,
        /// Minimum admissible chunk size.
        min: usize,
        /// Maximum admissible chunk size.
        max: usize,
    },
    /// Configured `max_pack_bytes` was smaller than `chunk_bytes`.
    InvalidMaxPackBytes {
        /// Requested maximum pack size.
        requested: usize,
        /// Configured chunk size.
        chunk_bytes: usize,
    },
    /// Column name was empty or exceeded [`MAX_COLUMN_NAME_BYTES`].
    InvalidColumnName {
        /// Human-readable validation problem.
        problem: String,
    },
    /// Cooperative [`Cx`] cancellation was observed.
    Cancelled,
    /// A catalog digest hit disagreed on byte length or audit-mode content bytes.
    DigestCollisionOrCorruption {
        /// Offending 32-byte BLAKE3 chunk digest.
        digest: ContentHash,
        /// Diagnostic detail.
        detail: String,
    },
    /// Pack referenced by a [`ChunkRef`] does not exist in the store.
    MissingPack {
        /// Missing pack identifier.
        pack_id: u32,
    },
    /// Pack payload was truncated or the referenced range was out of bounds.
    TruncatedChunk {
        /// Pack identifier.
        pack_id: u32,
        /// Byte offset recorded in the chunk reference.
        offset: u64,
        /// Byte length recorded in the chunk reference.
        declared_len: u32,
        /// Actual pack length in bytes.
        pack_len: usize,
    },
    /// Stored chunk bytes failed BLAKE3 integrity verification on read.
    ChunkDigestMismatch {
        /// Zero-based chunk ordinal inside the column manifest.
        chunk_index: usize,
        /// Expected digest recorded in the manifest.
        expected: ContentHash,
        /// Actual BLAKE3 digest recomputed from pack bytes.
        actual: ContentHash,
    },
    /// Column manifest Merkle root or signature disagreed with its fields.
    ColumnSignatureMismatch {
        /// Logical column name.
        column_name: String,
        /// Declared digest in the manifest.
        expected: ContentHash,
        /// Recomputed canonical digest.
        actual: ContentHash,
    },
    /// Column manifest structure violated chunk sizing or total-byte invariants.
    InvalidManifestStructure {
        /// Diagnostic detail.
        detail: String,
    },
    /// Column read exceeded the caller-supplied byte budget before allocation.
    BudgetExceeded {
        /// Requested column size in bytes.
        requested_bytes: u64,
        /// Caller budget ceiling in bytes.
        budget_bytes: u64,
    },
    /// Fallible `Vec::try_reserve_exact` allocation failed.
    AllocationFailed {
        /// Requested byte count.
        requested_bytes: u64,
    },
    /// Checked arithmetic overflowed.
    Overflow {
        /// Description of the overflowing quantity.
        what: &'static str,
    },
}

impl fmt::Display for ChunkDedupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidChunkSize {
                requested,
                min,
                max,
            } => write!(
                f,
                "invalid chunk size {requested}: must be a power of two in {min}..={max}"
            ),
            Self::InvalidMaxPackBytes {
                requested,
                chunk_bytes,
            } => write!(
                f,
                "invalid max_pack_bytes {requested}: must be at least chunk_bytes ({chunk_bytes})"
            ),
            Self::InvalidColumnName { problem } => write!(f, "invalid column name: {problem}"),
            Self::Cancelled => f.write_str("chunked column operation cancelled via Cx"),
            Self::DigestCollisionOrCorruption { digest, detail } => {
                write!(f, "chunk digest {digest} collision or corruption: {detail}")
            }
            Self::MissingPack { pack_id } => write!(f, "missing chunk pack {pack_id}"),
            Self::TruncatedChunk {
                pack_id,
                offset,
                declared_len,
                pack_len,
            } => write!(
                f,
                "truncated chunk in pack {pack_id}: offset {offset} + len {declared_len} exceeds pack length {pack_len}"
            ),
            Self::ChunkDigestMismatch {
                chunk_index,
                expected,
                actual,
            } => write!(
                f,
                "chunk {chunk_index} BLAKE3 mismatch: expected {expected}, actual {actual}"
            ),
            Self::ColumnSignatureMismatch {
                column_name,
                expected,
                actual,
            } => write!(
                f,
                "column {column_name:?} signature mismatch: expected {expected}, actual {actual}"
            ),
            Self::InvalidManifestStructure { detail } => {
                write!(f, "invalid column manifest structure: {detail}")
            }
            Self::BudgetExceeded {
                requested_bytes,
                budget_bytes,
            } => write!(
                f,
                "column read requires {requested_bytes} bytes, exceeding budget {budget_bytes}"
            ),
            Self::AllocationFailed { requested_bytes } => {
                write!(f, "fallible allocation of {requested_bytes} bytes failed")
            }
            Self::Overflow { what } => write!(f, "arithmetic overflow in {what}"),
        }
    }
}

impl std::error::Error for ChunkDedupError {}

/// Typed refusals returned by [`admit`], [`CheckpointBudget`], and
/// [`HybridTopologyCheckpoint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointError {
    /// Pre-allocation admission refused a count/size exceeding caller budget.
    BudgetExceeded {
        /// Declared element count.
        count: u64,
        /// Required bytes (`max(encoded_bytes, resident_bytes)`).
        requested_bytes: u64,
        /// Caller-supplied memory budget ceiling.
        budget_bytes: u64,
    },
    /// `count * stride` overflowed `u64`, `usize`, or `isize::MAX`.
    AllocationOverflow {
        /// Declared element count.
        count: u64,
        /// Stride in bytes.
        stride: usize,
    },
    /// Fallible `Vec::try_reserve_exact` allocation failed after admission.
    AllocationFailed {
        /// Requested resident byte count.
        requested_bytes: u64,
    },
    /// Cooperative [`Cx`] cancellation was observed.
    Cancelled,
    /// Underlying [`ChunkedColumnStore`] verification or read failure.
    ChunkStore(ChunkDedupError),
    /// Checkpoint state identity disagreed with [`StateIdentityCharterV2`].
    CharterMismatch {
        /// First divergent charter role.
        field: SnapshotContextFieldV2,
    },
    /// Checkpoint snapshot binding disagreed with [`SnapshotExpectationV2`].
    ExpectationMismatch {
        /// Diagnostic detail.
        detail: String,
    },
    /// Checkpoint runtime semantics disagreed with [`KnownStateSemantics`].
    SemanticsMismatch {
        /// Names of every mismatched semantic field.
        differences: Vec<&'static str>,
    },
    /// Semantic identity fields failed basic validity checks (empty/oversized
    /// law id or reserved all-zero hash).
    InvalidSemantics {
        /// Offending field name.
        field: &'static str,
        /// Reason for refusal.
        problem: &'static str,
    },
    /// Replayed `hash(live_entity_ids)` disagreed with the saved digest.
    LiveEntitiesDigestMismatch {
        /// Digest recorded in the checkpoint.
        expected: ContentHash,
        /// Digest computed from replayed live entity IDs.
        actual: ContentHash,
    },
    /// Structural event ticks were not monotone non-decreasing or exceeded
    /// `checkpoint_tick`.
    EventLogOrderViolation {
        /// Zero-based index of the offending structural event.
        index: usize,
        /// Bound that was violated (previous tick or checkpoint tick).
        bound_tick: u64,
        /// Offending event tick.
        tick: u64,
    },
    /// Duplicate column name in checkpoint.
    DuplicateColumn {
        /// Duplicated column name.
        name: String,
    },
    /// Canonical wire bytes were truncated, extended, corrupted, or had an
    /// unsupported magic/version.
    InvalidWireFormat {
        /// Diagnostic detail.
        detail: String,
    },
    /// Caller's deterministic topology replay callback returned an error.
    ReplayFailed {
        /// Diagnostic detail from the topology replayer.
        detail: String,
    },
}

impl From<ChunkDedupError> for CheckpointError {
    fn from(value: ChunkDedupError) -> Self {
        match value {
            ChunkDedupError::Cancelled => Self::Cancelled,
            ChunkDedupError::BudgetExceeded {
                requested_bytes,
                budget_bytes,
            } => Self::BudgetExceeded {
                count: requested_bytes,
                requested_bytes,
                budget_bytes,
            },
            ChunkDedupError::AllocationFailed { requested_bytes } => {
                Self::AllocationFailed { requested_bytes }
            }
            other => Self::ChunkStore(other),
        }
    }
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded {
                count,
                requested_bytes,
                budget_bytes,
            } => write!(
                f,
                "checkpoint admission refused count={count} ({requested_bytes} bytes > budget {budget_bytes} bytes)"
            ),
            Self::AllocationOverflow { count, stride } => {
                write!(
                    f,
                    "checkpoint admission overflow for count={count}, stride={stride}"
                )
            }
            Self::AllocationFailed { requested_bytes } => {
                write!(
                    f,
                    "checkpoint fallible allocation failed ({requested_bytes} bytes)"
                )
            }
            Self::Cancelled => f.write_str("hybrid checkpoint operation cancelled via Cx"),
            Self::ChunkStore(err) => err.fmt(f),
            Self::CharterMismatch { field } => {
                write!(
                    f,
                    "checkpoint state identity disagrees with StateIdentityCharterV2 on {}",
                    field.as_str()
                )
            }
            Self::ExpectationMismatch { detail } => {
                write!(f, "checkpoint SnapshotExpectationV2 mismatch: {detail}")
            }
            Self::SemanticsMismatch { differences } => write!(
                f,
                "checkpoint KnownStateSemantics mismatch on fields: {}",
                differences.join(", ")
            ),
            Self::InvalidSemantics { field, problem } => {
                write!(f, "invalid checkpoint semantics field {field}: {problem}")
            }
            Self::LiveEntitiesDigestMismatch { expected, actual } => write!(
                f,
                "replayed live_entity_ids digest mismatch: expected {expected}, actual {actual}"
            ),
            Self::EventLogOrderViolation {
                index,
                bound_tick,
                tick,
            } => write!(
                f,
                "structural event[{index}] tick {tick} violated monotonicity/bound {bound_tick}"
            ),
            Self::DuplicateColumn { name } => {
                write!(f, "duplicate column {name:?} in hybrid checkpoint")
            }
            Self::InvalidWireFormat { detail } => {
                write!(f, "invalid hybrid checkpoint wire format: {detail}")
            }
            Self::ReplayFailed { detail } => {
                write!(f, "structural topology replay failed: {detail}")
            }
        }
    }
}

impl std::error::Error for CheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ChunkStore(err) => Some(err),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-allocation deserialization admission
// ---------------------------------------------------------------------------

/// Checked allocation token returned by [`admit`] BEFORE calling
/// `Vec::try_reserve_exact`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmittedAllocation {
    count: usize,
    encoded_bytes: u64,
    resident_bytes: u64,
}

impl AdmittedAllocation {
    /// Admitted element count guaranteed to fit `usize`.
    #[must_use]
    pub const fn count(self) -> usize {
        self.count
    }

    /// Checked encoded wire footprint (`count * encoded_stride`).
    #[must_use]
    pub const fn encoded_bytes(self) -> u64 {
        self.encoded_bytes
    }

    /// Checked in-memory resident footprint (`count * resident_stride`).
    #[must_use]
    pub const fn resident_bytes(self) -> u64 {
        self.resident_bytes
    }

    /// Conservative peak byte footprint (`max(encoded_bytes, resident_bytes)`).
    #[must_use]
    pub const fn peak_bytes(self) -> u64 {
        if self.encoded_bytes >= self.resident_bytes {
            self.encoded_bytes
        } else {
            self.resident_bytes
        }
    }

    /// Fallibly allocate a `Vec<T>` with exact capacity `self.count()`.
    pub fn try_alloc_vec<T>(self) -> Result<Vec<T>, CheckpointError> {
        let mut vec = Vec::new();
        vec.try_reserve_exact(self.count)
            .map_err(|_| CheckpointError::AllocationFailed {
                requested_bytes: self.resident_bytes,
            })?;
        Ok(vec)
    }
}

/// Pre-allocation admission check enforcing overflow and caller memory-budget
/// bounds BEFORE any `Vec::reserve` / `Vec::try_reserve_exact` occurs.
///
/// Checks:
/// 1. `count * encoded_stride` and `count * resident_stride` do not overflow `u64`.
/// 2. `max(encoded_bytes, resident_bytes) <= budget_bytes` (refuses with
///    [`CheckpointError::BudgetExceeded`] before any allocation).
/// 3. Zero-stride count bombs (`encoded_stride == 0 && resident_stride == 0 &&
///    count > budget_bytes`) are refused with [`CheckpointError::BudgetExceeded`].
/// 4. `count` fits `usize` and `resident_bytes <= isize::MAX` so Rust's `Vec`
///    capacity invariant cannot panic.
pub fn admit(
    count: u64,
    encoded_stride: usize,
    resident_stride: usize,
    budget_bytes: u64,
) -> Result<AdmittedAllocation, CheckpointError> {
    let enc_stride_u64 =
        u64::try_from(encoded_stride).map_err(|_| CheckpointError::AllocationOverflow {
            count,
            stride: encoded_stride,
        })?;
    let res_stride_u64 =
        u64::try_from(resident_stride).map_err(|_| CheckpointError::AllocationOverflow {
            count,
            stride: resident_stride,
        })?;

    let encoded_bytes =
        count
            .checked_mul(enc_stride_u64)
            .ok_or(CheckpointError::AllocationOverflow {
                count,
                stride: encoded_stride,
            })?;
    let resident_bytes =
        count
            .checked_mul(res_stride_u64)
            .ok_or(CheckpointError::AllocationOverflow {
                count,
                stride: resident_stride,
            })?;

    let peak_bytes = encoded_bytes.max(resident_bytes);
    if peak_bytes > budget_bytes {
        return Err(CheckpointError::BudgetExceeded {
            count,
            requested_bytes: peak_bytes,
            budget_bytes,
        });
    }
    if encoded_stride == 0 && resident_stride == 0 && count > budget_bytes {
        return Err(CheckpointError::BudgetExceeded {
            count,
            requested_bytes: count,
            budget_bytes,
        });
    }

    let max_isize_u64 = u64::try_from(isize::MAX).unwrap_or(u64::MAX);
    if resident_bytes > max_isize_u64 {
        return Err(CheckpointError::AllocationOverflow {
            count,
            stride: resident_stride,
        });
    }
    let count_usize = usize::try_from(count).map_err(|_| CheckpointError::AllocationOverflow {
        count,
        stride: resident_stride,
    })?;

    Ok(AdmittedAllocation {
        count: count_usize,
        encoded_bytes,
        resident_bytes,
    })
}

/// Cumulative pre-allocation memory budget shared across every collection
/// decoded or reconstructed from one checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointBudget {
    total_bytes: u64,
    remaining_bytes: u64,
}

impl CheckpointBudget {
    /// Construct a new cumulative budget of `total_bytes`.
    #[must_use]
    pub const fn new(total_bytes: u64) -> Self {
        Self {
            total_bytes,
            remaining_bytes: total_bytes,
        }
    }

    /// Initial total byte budget.
    #[must_use]
    pub const fn total_bytes(self) -> u64 {
        self.total_bytes
    }

    /// Remaining unallocated byte budget.
    #[must_use]
    pub const fn remaining_bytes(self) -> u64 {
        self.remaining_bytes
    }

    /// Admit one collection against `remaining_bytes` and debit its peak bytes.
    pub fn admit_and_debit(
        &mut self,
        count: u64,
        encoded_stride: usize,
        resident_stride: usize,
    ) -> Result<AdmittedAllocation, CheckpointError> {
        let admitted = admit(count, encoded_stride, resident_stride, self.remaining_bytes)?;
        self.remaining_bytes = self.remaining_bytes.saturating_sub(admitted.peak_bytes());
        Ok(admitted)
    }
}

// ---------------------------------------------------------------------------
// ChunkedColumnStore: BLAKE3 fixed-block content-addressed column dedup
// ---------------------------------------------------------------------------

/// Configuration for [`ChunkedColumnStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkStoreConfig {
    /// Fixed power-of-two chunk size in `MIN_CHUNK_BYTES..=MAX_CHUNK_BYTES`.
    pub chunk_bytes: usize,
    /// Maximum byte size of one pack buffer before rolling to a new pack.
    pub max_pack_bytes: usize,
    /// When true, every catalog digest hit also verifies exact byte-for-byte
    /// equality against the stored pack slice.
    pub audit_content_equality: bool,
}

impl Default for ChunkStoreConfig {
    fn default() -> Self {
        Self {
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            max_pack_bytes: DEFAULT_MAX_PACK_BYTES,
            audit_content_equality: cfg!(debug_assertions),
        }
    }
}

/// Compact content-addressed reference to one deduplicated chunk inside a pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkRef {
    /// 32-byte cryptographic BLAKE3 digest of this chunk's exact bytes.
    pub digest: ContentHash,
    /// Pack buffer identifier storing this chunk's payload.
    pub pack_id: u32,
    /// Byte offset inside `pack_id`.
    pub offset: u64,
    /// Exact byte length of this chunk (`1..=chunk_bytes`).
    pub len: u32,
}

/// Canonical manifest for one published columnar byte buffer bound to its
/// discrete tick and exact [`RationalTime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnManifest {
    /// Logical column identifier (e.g. `"rigid.position_xyz"`).
    pub column_name: String,
    /// Discrete simulation tick index.
    pub tick: u64,
    /// Exact reduced rational timestamp from `fs-time`.
    pub rational_time: RationalTime,
    /// Fixed chunk size used to slice this column.
    pub chunk_bytes: u32,
    /// Total logical byte length of the column (`0` for empty columns).
    pub total_bytes: u64,
    /// Ordered deduplicated chunk references (`empty` iff `total_bytes == 0`).
    pub chunks: Vec<ChunkRef>,
    /// Domain-separated BLAKE3 Merkle root over ordered `(chunk_digest, chunk_len)`.
    pub chunks_merkle_root: ContentHash,
    /// Canonical BLAKE3 signature binding `(column_name, tick, rational_time,
    /// chunk_bytes, total_bytes, chunks_merkle_root)`.
    pub column_signature: ContentHash,
}

impl ColumnManifest {
    /// Verify structural chunk bounds, recompute `chunks_merkle_root`, and
    /// verify `column_signature` without touching pack payload bytes.
    pub fn verify_signature(&self) -> Result<(), ChunkDedupError> {
        validate_column_name(&self.column_name)?;
        validate_chunk_bytes(usize::try_from(self.chunk_bytes).unwrap_or(usize::MAX))?;

        let mut sum_bytes: u64 = 0;
        let chunk_count = self.chunks.len();
        for (idx, chunk) in self.chunks.iter().enumerate() {
            if chunk.len == 0 {
                return Err(ChunkDedupError::InvalidManifestStructure {
                    detail: format!("chunk[{idx}] has zero length"),
                });
            }
            if chunk.len > self.chunk_bytes {
                return Err(ChunkDedupError::InvalidManifestStructure {
                    detail: format!(
                        "chunk[{idx}] len {} exceeds chunk_bytes {}",
                        chunk.len, self.chunk_bytes
                    ),
                });
            }
            if idx + 1 < chunk_count && chunk.len != self.chunk_bytes {
                return Err(ChunkDedupError::InvalidManifestStructure {
                    detail: format!(
                        "non-final chunk[{idx}] len {} differs from chunk_bytes {}",
                        chunk.len, self.chunk_bytes
                    ),
                });
            }
            sum_bytes =
                sum_bytes
                    .checked_add(u64::from(chunk.len))
                    .ok_or(ChunkDedupError::Overflow {
                        what: "column manifest total_bytes",
                    })?;
        }
        if sum_bytes != self.total_bytes {
            return Err(ChunkDedupError::InvalidManifestStructure {
                detail: format!(
                    "sum of chunk lengths ({sum_bytes}) != declared total_bytes ({})",
                    self.total_bytes
                ),
            });
        }

        let recomputed_merkle = compute_chunks_merkle_root(&self.chunks);
        if recomputed_merkle != self.chunks_merkle_root {
            return Err(ChunkDedupError::ColumnSignatureMismatch {
                column_name: self.column_name.clone(),
                expected: self.chunks_merkle_root,
                actual: recomputed_merkle,
            });
        }
        let recomputed_sig = compute_column_signature(
            &self.column_name,
            self.tick,
            self.rational_time,
            self.chunk_bytes,
            self.total_bytes,
            self.chunks.len() as u64,
            recomputed_merkle,
        );
        if recomputed_sig != self.column_signature {
            return Err(ChunkDedupError::ColumnSignatureMismatch {
                column_name: self.column_name.clone(),
                expected: self.column_signature,
                actual: recomputed_sig,
            });
        }
        Ok(())
    }
}

/// Storage and deduplication telemetry for [`ChunkedColumnStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChunkStoreStats {
    /// Total logical payload bytes submitted across all `put_column` calls.
    pub logical_bytes_ingested: u64,
    /// Total unique payload bytes physically stored across all packs.
    pub stored_payload_bytes: u64,
    /// Total number of chunk references emitted across all manifests.
    pub total_chunk_refs: u64,
    /// Number of chunk writes resolved as catalog hits (0 new payload bytes).
    pub dedup_hits: u64,
    /// Number of unique chunks written into packs.
    pub dedup_misses: u64,
    /// Number of unique chunk digests in the committed catalog.
    pub unique_chunks: usize,
    /// Number of allocated pack buffers.
    pub pack_count: usize,
}

impl ChunkStoreStats {
    /// Fraction of logical bytes eliminated by deduplication (`0.0..=1.0`).
    #[must_use]
    pub fn dedup_ratio(self) -> f64 {
        if self.logical_bytes_ingested == 0 {
            return 0.0;
        }
        1.0 - (self.stored_payload_bytes as f64 / self.logical_bytes_ingested as f64)
    }

    /// Logical bytes avoided on disk/pack storage via content deduplication.
    #[must_use]
    pub const fn saved_bytes(self) -> u64 {
        self.logical_bytes_ingested
            .saturating_sub(self.stored_payload_bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChunkCatalogEntry {
    pack_id: u32,
    offset: u64,
    len: u32,
}

#[derive(Default)]
struct PutRollback {
    pack_lengths: Vec<(u32, Option<usize>)>,
    inserted_digests: Vec<ContentHash>,
}

/// Pure-Rust BLAKE3 content-addressed fixed-block columnar deduplication store.
///
/// Uses deterministic `BTreeMap` catalogs and pack indices (zero `HashMap`).
#[derive(Debug, Clone)]
pub struct ChunkedColumnStore {
    config: ChunkStoreConfig,
    catalog: BTreeMap<ContentHash, ChunkCatalogEntry>,
    packs: BTreeMap<u32, Vec<u8>>,
    active_pack_id: u32,
    logical_bytes_ingested: u64,
    stored_payload_bytes: u64,
    total_chunk_refs: u64,
    dedup_hits: u64,
    dedup_misses: u64,
}

impl ChunkedColumnStore {
    /// Create a new store with validated `config`.
    pub fn new(config: ChunkStoreConfig) -> Result<Self, ChunkDedupError> {
        validate_chunk_bytes(config.chunk_bytes)?;
        if config.max_pack_bytes < config.chunk_bytes {
            return Err(ChunkDedupError::InvalidMaxPackBytes {
                requested: config.max_pack_bytes,
                chunk_bytes: config.chunk_bytes,
            });
        }
        Ok(Self {
            config,
            catalog: BTreeMap::new(),
            packs: BTreeMap::new(),
            active_pack_id: 0,
            logical_bytes_ingested: 0,
            stored_payload_bytes: 0,
            total_chunk_refs: 0,
            dedup_hits: 0,
            dedup_misses: 0,
        })
    }

    /// Create a new store with default pack settings and custom power-of-two
    /// `chunk_bytes` in `4 KiB..=4 MiB`.
    pub fn with_chunk_bytes(chunk_bytes: usize) -> Result<Self, ChunkDedupError> {
        Self::new(ChunkStoreConfig {
            chunk_bytes,
            ..ChunkStoreConfig::default()
        })
    }

    /// Active store configuration.
    #[must_use]
    pub const fn config(&self) -> ChunkStoreConfig {
        self.config
    }

    /// Snapshot of deduplication and storage statistics.
    #[must_use]
    pub fn stats(&self) -> ChunkStoreStats {
        ChunkStoreStats {
            logical_bytes_ingested: self.logical_bytes_ingested,
            stored_payload_bytes: self.stored_payload_bytes,
            total_chunk_refs: self.total_chunk_refs,
            dedup_hits: self.dedup_hits,
            dedup_misses: self.dedup_misses,
            unique_chunks: self.catalog.len(),
            pack_count: self.packs.len(),
        }
    }

    /// Deterministic BLAKE3 fingerprint of the entire committed chunk catalog
    /// in canonical digest order (for Gauntlet G5 verification).
    #[must_use]
    pub fn catalog_digest(&self) -> ContentHash {
        let mut hasher = DomainHasher::new(CATALOG_DIGEST_TAG);
        hasher.update(&(self.catalog.len() as u64).to_le_bytes());
        for (digest, entry) in &self.catalog {
            hasher.update(digest.as_bytes());
            hasher.update(&entry.pack_id.to_le_bytes());
            hasher.update(&entry.offset.to_le_bytes());
            hasher.update(&entry.len.to_le_bytes());
        }
        hasher.finalize()
    }

    /// Publish one columnar byte buffer without a cancellation context.
    pub fn put_column(
        &mut self,
        column_name: &str,
        tick: u64,
        rational_time: RationalTime,
        data: &[u8],
    ) -> Result<ColumnManifest, ChunkDedupError> {
        self.put_column_internal(column_name, tick, rational_time, data, None)
    }

    /// Publish one columnar byte buffer while polling `cx` at every chunk
    /// boundary. On cancellation or error, any tentative pack writes from this
    /// call are rolled back atomically.
    pub fn put_column_cx(
        &mut self,
        column_name: &str,
        tick: u64,
        rational_time: RationalTime,
        data: &[u8],
        cx: &Cx<'_>,
    ) -> Result<ColumnManifest, ChunkDedupError> {
        self.put_column_internal(column_name, tick, rational_time, data, Some(cx))
    }

    fn put_column_internal(
        &mut self,
        column_name: &str,
        tick: u64,
        rational_time: RationalTime,
        data: &[u8],
        cx: Option<&Cx<'_>>,
    ) -> Result<ColumnManifest, ChunkDedupError> {
        poll_cx(cx)?;
        validate_column_name(column_name)?;

        let chunk_bytes = self.config.chunk_bytes;
        let chunk_bytes_u32 =
            u32::try_from(chunk_bytes).map_err(|_| ChunkDedupError::Overflow {
                what: "chunk_bytes u32",
            })?;
        let total_bytes = u64::try_from(data.len()).map_err(|_| ChunkDedupError::Overflow {
            what: "column data length",
        })?;

        // Zero-byte empty columns emit a valid empty block list with canonical
        // BLAKE3 signature and write zero pack bytes.
        if data.is_empty() {
            return Ok(empty_column_manifest(
                column_name,
                tick,
                rational_time,
                chunk_bytes_u32,
            ));
        }

        let prev_active_pack = self.active_pack_id;
        let mut rollback = PutRollback::default();
        let mut chunks: Vec<ChunkRef> = Vec::with_capacity(data.len().div_ceil(chunk_bytes));
        let mut local_stored: u64 = 0;
        let mut local_hits: u64 = 0;
        let mut local_misses: u64 = 0;

        let result: Result<(), ChunkDedupError> = (|| {
            for slice in data.chunks(chunk_bytes) {
                poll_cx(cx)?;
                let (chunk_ref, was_hit) = self.ingest_chunk(slice, &mut rollback)?;
                chunks.push(chunk_ref);
                if was_hit {
                    local_hits += 1;
                } else {
                    local_misses += 1;
                    local_stored = local_stored.checked_add(u64::from(chunk_ref.len)).ok_or(
                        ChunkDedupError::Overflow {
                            what: "stored_payload_bytes",
                        },
                    )?;
                }
            }
            Ok(())
        })();

        if let Err(err) = result {
            self.rollback_put(prev_active_pack, rollback);
            return Err(err);
        }

        self.logical_bytes_ingested = self.logical_bytes_ingested.saturating_add(total_bytes);
        self.stored_payload_bytes = self.stored_payload_bytes.saturating_add(local_stored);
        self.total_chunk_refs = self.total_chunk_refs.saturating_add(chunks.len() as u64);
        self.dedup_hits = self.dedup_hits.saturating_add(local_hits);
        self.dedup_misses = self.dedup_misses.saturating_add(local_misses);

        let merkle = compute_chunks_merkle_root(&chunks);
        let sig = compute_column_signature(
            column_name,
            tick,
            rational_time,
            chunk_bytes_u32,
            total_bytes,
            chunks.len() as u64,
            merkle,
        );

        Ok(ColumnManifest {
            column_name: column_name.to_owned(),
            tick,
            rational_time,
            chunk_bytes: chunk_bytes_u32,
            total_bytes,
            chunks,
            chunks_merkle_root: merkle,
            column_signature: sig,
        })
    }

    fn ingest_chunk(
        &mut self,
        slice: &[u8],
        rollback: &mut PutRollback,
    ) -> Result<(ChunkRef, bool), ChunkDedupError> {
        let digest = hash_bytes(slice);
        let slice_len_u32 = u32::try_from(slice.len()).map_err(|_| ChunkDedupError::Overflow {
            what: "chunk slice length",
        })?;

        if let Some(&entry) = self.catalog.get(&digest) {
            if entry.len != slice_len_u32 {
                return Err(ChunkDedupError::DigestCollisionOrCorruption {
                    digest,
                    detail: format!(
                        "catalog entry len {} != incoming chunk len {slice_len_u32}",
                        entry.len
                    ),
                });
            }
            if self.config.audit_content_equality {
                let stored = self.pack_slice(entry.pack_id, entry.offset, entry.len)?;
                if stored != slice {
                    return Err(ChunkDedupError::DigestCollisionOrCorruption {
                        digest,
                        detail: "audit content equality check failed on BLAKE3 catalog hit"
                            .to_owned(),
                    });
                }
            }
            return Ok((
                ChunkRef {
                    digest,
                    pack_id: entry.pack_id,
                    offset: entry.offset,
                    len: entry.len,
                },
                true,
            ));
        }

        let (pack_id, offset) = self.append_chunk_to_packs(slice, &mut rollback.pack_lengths)?;
        self.catalog.insert(
            digest,
            ChunkCatalogEntry {
                pack_id,
                offset,
                len: slice_len_u32,
            },
        );
        rollback.inserted_digests.push(digest);
        Ok((
            ChunkRef {
                digest,
                pack_id,
                offset,
                len: slice_len_u32,
            },
            false,
        ))
    }

    fn rollback_put(&mut self, prev_active_pack: u32, rollback: PutRollback) {
        for digest in rollback.inserted_digests {
            self.catalog.remove(&digest);
        }
        for (pack_id, prev_len) in rollback.pack_lengths.into_iter().rev() {
            match prev_len {
                Some(len) => {
                    if let Some(pack) = self.packs.get_mut(&pack_id) {
                        pack.truncate(len);
                    }
                }
                None => {
                    self.packs.remove(&pack_id);
                }
            }
        }
        self.active_pack_id = prev_active_pack;
    }

    fn append_chunk_to_packs(
        &mut self,
        slice: &[u8],
        rollback: &mut Vec<(u32, Option<usize>)>,
    ) -> Result<(u32, u64), ChunkDedupError> {
        let needs_rollover = self.packs.get(&self.active_pack_id).is_some_and(|pack| {
            !pack.is_empty() && pack.len().saturating_add(slice.len()) > self.config.max_pack_bytes
        });
        if needs_rollover {
            self.active_pack_id =
                self.active_pack_id
                    .checked_add(1)
                    .ok_or(ChunkDedupError::Overflow {
                        what: "pack_id u32",
                    })?;
        }

        let pack_id = self.active_pack_id;
        let existed = self.packs.get(&pack_id).map(Vec::len);
        let pack = self.packs.entry(pack_id).or_default();
        let offset = u64::try_from(pack.len()).map_err(|_| ChunkDedupError::Overflow {
            what: "pack offset",
        })?;
        pack.try_reserve(slice.len())
            .map_err(|_| ChunkDedupError::AllocationFailed {
                requested_bytes: slice.len() as u64,
            })?;
        rollback.push((pack_id, existed));
        pack.extend_from_slice(slice);
        Ok((pack_id, offset))
    }

    fn pack_slice(&self, pack_id: u32, offset: u64, len: u32) -> Result<&[u8], ChunkDedupError> {
        let pack = self
            .packs
            .get(&pack_id)
            .ok_or(ChunkDedupError::MissingPack { pack_id })?;
        let start = usize::try_from(offset).map_err(|_| ChunkDedupError::TruncatedChunk {
            pack_id,
            offset,
            declared_len: len,
            pack_len: pack.len(),
        })?;
        let end = start
            .checked_add(usize::try_from(len).unwrap_or(usize::MAX))
            .ok_or(ChunkDedupError::TruncatedChunk {
                pack_id,
                offset,
                declared_len: len,
                pack_len: pack.len(),
            })?;
        pack.get(start..end).ok_or(ChunkDedupError::TruncatedChunk {
            pack_id,
            offset,
            declared_len: len,
            pack_len: pack.len(),
        })
    }

    /// Reconstruct a column's exact bytes while verifying manifest signature
    /// and every chunk's BLAKE3 digest.
    pub fn read_column(&self, manifest: &ColumnManifest) -> Result<Vec<u8>, ChunkDedupError> {
        self.read_column_bounded_cx(manifest, u64::MAX, None)
    }

    /// Reconstruct a column under an explicit byte budget and optional [`Cx`]
    /// cancellation context, verifying signature and every chunk's BLAKE3
    /// digest before returning.
    pub fn read_column_bounded_cx(
        &self,
        manifest: &ColumnManifest,
        max_bytes: u64,
        cx: Option<&Cx<'_>>,
    ) -> Result<Vec<u8>, ChunkDedupError> {
        poll_cx(cx)?;
        manifest.verify_signature()?;

        if manifest.total_bytes > max_bytes {
            return Err(ChunkDedupError::BudgetExceeded {
                requested_bytes: manifest.total_bytes,
                budget_bytes: max_bytes,
            });
        }
        let alloc_len =
            usize::try_from(manifest.total_bytes).map_err(|_| ChunkDedupError::BudgetExceeded {
                requested_bytes: manifest.total_bytes,
                budget_bytes: max_bytes,
            })?;

        let mut out = Vec::new();
        out.try_reserve_exact(alloc_len)
            .map_err(|_| ChunkDedupError::AllocationFailed {
                requested_bytes: manifest.total_bytes,
            })?;

        for (idx, chunk_ref) in manifest.chunks.iter().enumerate() {
            poll_cx(cx)?;
            let slice = self.pack_slice(chunk_ref.pack_id, chunk_ref.offset, chunk_ref.len)?;
            let actual = hash_bytes(slice);
            if actual != chunk_ref.digest {
                return Err(ChunkDedupError::ChunkDigestMismatch {
                    chunk_index: idx,
                    expected: chunk_ref.digest,
                    actual,
                });
            }
            out.extend_from_slice(slice);
        }

        if out.len() as u64 != manifest.total_bytes {
            return Err(ChunkDedupError::InvalidManifestStructure {
                detail: format!(
                    "reconstructed {} bytes != declared {}",
                    out.len(),
                    manifest.total_bytes
                ),
            });
        }
        Ok(out)
    }

    /// Verify a column manifest and every referenced chunk's BLAKE3 digest
    /// without allocating a full reconstructed buffer.
    pub fn verify_column(
        &self,
        manifest: &ColumnManifest,
        cx: Option<&Cx<'_>>,
    ) -> Result<(), ChunkDedupError> {
        poll_cx(cx)?;
        manifest.verify_signature()?;
        for (idx, chunk_ref) in manifest.chunks.iter().enumerate() {
            poll_cx(cx)?;
            let slice = self.pack_slice(chunk_ref.pack_id, chunk_ref.offset, chunk_ref.len)?;
            let actual = hash_bytes(slice);
            if actual != chunk_ref.digest {
                return Err(ChunkDedupError::ChunkDigestMismatch {
                    chunk_index: idx,
                    expected: chunk_ref.digest,
                    actual,
                });
            }
        }
        Ok(())
    }

    /// Fault-injection helper for Gauntlet G4 corruption tests: flips the low
    /// bit of `packs[pack_id][offset]`. Never call in production paths.
    pub fn corrupt_pack_byte_for_test(
        &mut self,
        pack_id: u32,
        offset: usize,
    ) -> Result<(), ChunkDedupError> {
        let pack = self
            .packs
            .get_mut(&pack_id)
            .ok_or(ChunkDedupError::MissingPack { pack_id })?;
        let pack_len = pack.len();
        let byte = pack
            .get_mut(offset)
            .ok_or(ChunkDedupError::TruncatedChunk {
                pack_id,
                offset: offset as u64,
                declared_len: 1,
                pack_len,
            })?;
        *byte ^= 0x01;
        Ok(())
    }

    /// Fault-injection helper for Gauntlet G4 truncation tests: truncates
    /// `packs[pack_id]` to `new_len` bytes. Never call in production paths.
    pub fn truncate_pack_for_test(
        &mut self,
        pack_id: u32,
        new_len: usize,
    ) -> Result<(), ChunkDedupError> {
        let pack = self
            .packs
            .get_mut(&pack_id)
            .ok_or(ChunkDedupError::MissingPack { pack_id })?;
        pack.truncate(new_len);
        Ok(())
    }
}

fn poll_cx(cx: Option<&Cx<'_>>) -> Result<(), ChunkDedupError> {
    if let Some(ctx) = cx
        && ctx.checkpoint().is_err()
    {
        return Err(ChunkDedupError::Cancelled);
    }
    Ok(())
}

fn validate_chunk_bytes(chunk_bytes: usize) -> Result<(), ChunkDedupError> {
    if !(MIN_CHUNK_BYTES..=MAX_CHUNK_BYTES).contains(&chunk_bytes) || !chunk_bytes.is_power_of_two()
    {
        return Err(ChunkDedupError::InvalidChunkSize {
            requested: chunk_bytes,
            min: MIN_CHUNK_BYTES,
            max: MAX_CHUNK_BYTES,
        });
    }
    Ok(())
}

fn validate_column_name(name: &str) -> Result<(), ChunkDedupError> {
    if name.is_empty() {
        return Err(ChunkDedupError::InvalidColumnName {
            problem: "column name must be nonempty".to_owned(),
        });
    }
    if name.len() > MAX_COLUMN_NAME_BYTES {
        return Err(ChunkDedupError::InvalidColumnName {
            problem: format!(
                "column name has {} bytes; max is {MAX_COLUMN_NAME_BYTES}",
                name.len()
            ),
        });
    }
    Ok(())
}

/// Compute a domain-separated binary BLAKE3 Merkle root over the ordered
/// `(chunk_digest, chunk_len)` sequence.
#[must_use]
pub fn compute_chunks_merkle_root(chunks: &[ChunkRef]) -> ContentHash {
    if chunks.is_empty() {
        return hash_domain(EMPTY_MERKLE_TAG, &[]);
    }
    let mut level: Vec<ContentHash> = chunks
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let mut h = DomainHasher::new(LEAF_MERKLE_TAG);
            h.update(&(idx as u64).to_le_bytes());
            h.update(&c.len.to_le_bytes());
            h.update(c.digest.as_bytes());
            h.finalize()
        })
        .collect();

    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0usize;
        while i < level.len() {
            if i + 1 < level.len() {
                let mut h = DomainHasher::new(PAIR_MERKLE_TAG);
                h.update(level[i].as_bytes());
                h.update(level[i + 1].as_bytes());
                next.push(h.finalize());
                i += 2;
            } else {
                let mut h = DomainHasher::new(ODD_MERKLE_TAG);
                h.update(level[i].as_bytes());
                next.push(h.finalize());
                i += 1;
            }
        }
        level = next;
    }
    level[0]
}

fn compute_column_signature(
    column_name: &str,
    tick: u64,
    rational_time: RationalTime,
    chunk_bytes: u32,
    total_bytes: u64,
    chunk_count: u64,
    chunks_merkle_root: ContentHash,
) -> ContentHash {
    let mut h = DomainHasher::new(COLUMN_SIGNATURE_TAG);
    h.update(&(column_name.len() as u64).to_le_bytes());
    h.update(column_name.as_bytes());
    h.update(&tick.to_le_bytes());
    h.update(&rational_time.num().to_le_bytes());
    h.update(&rational_time.den().to_le_bytes());
    h.update(&chunk_bytes.to_le_bytes());
    h.update(&total_bytes.to_le_bytes());
    h.update(&chunk_count.to_le_bytes());
    h.update(chunks_merkle_root.as_bytes());
    h.finalize()
}

fn empty_column_manifest(
    column_name: &str,
    tick: u64,
    rational_time: RationalTime,
    chunk_bytes: u32,
) -> ColumnManifest {
    let merkle = compute_chunks_merkle_root(&[]);
    let sig = compute_column_signature(column_name, tick, rational_time, chunk_bytes, 0, 0, merkle);
    ColumnManifest {
        column_name: column_name.to_owned(),
        tick,
        rational_time,
        chunk_bytes,
        total_bytes: 0,
        chunks: Vec::new(),
        chunks_merkle_root: merkle,
        column_signature: sig,
    }
}

// ---------------------------------------------------------------------------
// HybridTopologyCheckpoint: compact structural event log + deduplicated columns
// ---------------------------------------------------------------------------

/// Classification of one deterministic structural topology mutation event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum StructuralEventKind {
    /// Initial root topology assembly creation.
    RootCreate = 1,
    /// Bond rupture / split spawning child bodies from a parent.
    BondSplit = 2,
    /// Impact cut or fracture slicing an existing parent body.
    ImpactCut = 3,
    /// Deterministic weld / merge of topology parts.
    TopologyWeld = 4,
    /// Entity retirement / removal from the active topology set.
    EntityRetire = 5,
}

impl StructuralEventKind {
    const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::RootCreate),
            2 => Some(Self::BondSplit),
            3 => Some(Self::ImpactCut),
            4 => Some(Self::TopologyWeld),
            5 => Some(Self::EntityRetire),
            _ => None,
        }
    }

    const fn as_tag(self) -> u8 {
        self as u8
    }
}

/// One compact, deterministic structural topology event stored in authoring order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuralEventRecord {
    /// Monotone non-decreasing simulation tick of this structural event.
    pub tick: u64,
    /// Topology mutation kind.
    pub event_kind: StructuralEventKind,
    /// Persistent parent entity identifier (e.g. packed `EntityStreamId`).
    pub parent_id: u64,
    /// Canonical deterministic input bytes required to replay this event.
    pub deterministic_inputs: Vec<u8>,
}

/// Persisted identity tuple derived from an `fs-exec` [`StateIdentityCharterV2`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharterBinding {
    /// Nominal state-type identity (`charter.state_type_id()`).
    pub state_type: SnapshotStateTypeIdV2,
    /// State-schema identity (`charter.state_schema_id()`).
    pub state_schema: SnapshotStateSchemaIdV2,
    /// Payload-codec identity (`charter.state_codec_id()`).
    pub state_codec: SnapshotStateCodecIdV2,
    /// State codec version (`charter.codec_version`).
    pub state_codec_version: u32,
}

impl CharterBinding {
    /// Derive a [`CharterBinding`] directly from `charter`.
    #[must_use]
    pub fn from_charter(charter: &StateIdentityCharterV2) -> Self {
        Self {
            state_type: charter.state_type_id(),
            state_schema: charter.state_schema_id(),
            state_codec: charter.state_codec_id(),
            state_codec_version: charter.codec_version,
        }
    }

    /// Verify every role in `self` against `charter`.
    pub fn verify_against_charter(
        &self,
        charter: &StateIdentityCharterV2,
    ) -> Result<(), CheckpointError> {
        if let Some(field) = charter.first_mismatch(
            self.state_type,
            self.state_schema,
            self.state_codec,
            self.state_codec_version,
        ) {
            return Err(CheckpointError::CharterMismatch { field });
        }
        Ok(())
    }

    /// Verify `self` agrees with the state-identity roles inside `expectation`.
    pub fn verify_against_expectation(
        &self,
        expectation: &SnapshotExpectationV2,
    ) -> Result<(), CheckpointError> {
        let ctx = expectation.expected_context().context();
        if ctx.state_type() != self.state_type {
            return Err(CheckpointError::CharterMismatch {
                field: SnapshotContextFieldV2::StateType,
            });
        }
        if ctx.state_schema() != self.state_schema {
            return Err(CheckpointError::CharterMismatch {
                field: SnapshotContextFieldV2::StateSchema,
            });
        }
        if ctx.state_codec() != self.state_codec {
            return Err(CheckpointError::CharterMismatch {
                field: SnapshotContextFieldV2::StateCodec,
            });
        }
        if ctx.state_codec_version() != self.state_codec_version {
            return Err(CheckpointError::CharterMismatch {
                field: SnapshotContextFieldV2::StateCodecVersion,
            });
        }
        Ok(())
    }
}

/// Persisted exact root binding captured from a caller-retained
/// [`SnapshotExpectationV2`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotExpectationBinding {
    /// Whole-envelope v2 content digest (`expectation.content_id()`).
    pub content_id: ContentHash,
    /// Semantic v2 resume identity (`expectation.resume_id()`).
    pub resume_id: ContentHash,
    /// Charter-derived state identities from `expectation.expected_context()`.
    pub charter_binding: CharterBinding,
}

impl SnapshotExpectationBinding {
    /// Capture a [`SnapshotExpectationBinding`] from `expectation`.
    #[must_use]
    pub fn from_expectation(expectation: &SnapshotExpectationV2) -> Self {
        let ctx = expectation.expected_context().context();
        Self {
            content_id: ContentHash(*expectation.content_id().as_bytes()),
            resume_id: ContentHash(*expectation.resume_id().as_bytes()),
            charter_binding: CharterBinding {
                state_type: ctx.state_type(),
                state_schema: ctx.state_schema(),
                state_codec: ctx.state_codec(),
                state_codec_version: ctx.state_codec_version(),
            },
        }
    }

    /// Verify `self` against an expected [`SnapshotExpectationV2`].
    pub fn verify(&self, expected: &SnapshotExpectationV2) -> Result<(), CheckpointError> {
        if self.content_id.as_bytes() != expected.content_id().as_bytes() {
            return Err(CheckpointError::ExpectationMismatch {
                detail: "SnapshotExpectationV2 content_id mismatch".to_owned(),
            });
        }
        if self.resume_id.as_bytes() != expected.resume_id().as_bytes() {
            return Err(CheckpointError::ExpectationMismatch {
                detail: "SnapshotExpectationV2 resume_id mismatch".to_owned(),
            });
        }
        self.charter_binding.verify_against_expectation(expected)
    }
}

/// Owned, wire-portable binding mirroring [`StateSlotId`] and
/// [`KnownStateSemantics`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateSemanticsBinding {
    /// Durable logical state slot (nonzero).
    pub state_slot: StateSlotId,
    /// Exact fs-matdb law identifier (1..=256 UTF-8 bytes).
    pub law_id: String,
    /// Exact law semantic version.
    pub law_version: u32,
    /// Exact runtime-state schema version.
    pub state_schema_version: u32,
    /// Canonical parameter-block identity (nonzero).
    pub canonical_parameters_hash: ContentHash,
    /// Contract + code identity hash (nonzero).
    pub contract_and_code_hash: ContentHash,
}

impl StateSemanticsBinding {
    /// Validate and construct an owned semantic binding from [`StateSlotId`]
    /// and [`KnownStateSemantics`].
    pub fn from_known(
        state_slot: StateSlotId,
        semantics: KnownStateSemantics<'_>,
    ) -> Result<Self, CheckpointError> {
        validate_semantics_fields(
            state_slot,
            semantics.law_id,
            semantics.canonical_parameters_hash,
            semantics.contract_and_code_hash,
        )?;
        Ok(Self {
            state_slot,
            law_id: semantics.law_id.to_owned(),
            law_version: semantics.law_version,
            state_schema_version: semantics.state_schema_version,
            canonical_parameters_hash: semantics.canonical_parameters_hash,
            contract_and_code_hash: semantics.contract_and_code_hash,
        })
    }

    /// Compare every semantic field against caller-known expectations.
    pub fn verify_known(
        &self,
        expected_slot: StateSlotId,
        known: KnownStateSemantics<'_>,
    ) -> Result<(), CheckpointError> {
        validate_semantics_fields(
            expected_slot,
            known.law_id,
            known.canonical_parameters_hash,
            known.contract_and_code_hash,
        )?;
        let mut differences = Vec::new();
        if self.state_slot != expected_slot {
            differences.push("state_slot");
        }
        if self.law_id != known.law_id {
            differences.push("law_id");
        }
        if self.law_version != known.law_version {
            differences.push("law_version");
        }
        if self.state_schema_version != known.state_schema_version {
            differences.push("state_schema_version");
        }
        if self.canonical_parameters_hash != known.canonical_parameters_hash {
            differences.push("canonical_parameters_hash");
        }
        if self.contract_and_code_hash != known.contract_and_code_hash {
            differences.push("contract_and_code_hash");
        }
        if differences.is_empty() {
            Ok(())
        } else {
            Err(CheckpointError::SemanticsMismatch { differences })
        }
    }
}

fn validate_semantics_fields(
    state_slot: StateSlotId,
    law_id: &str,
    canonical_parameters_hash: ContentHash,
    contract_and_code_hash: ContentHash,
) -> Result<(), CheckpointError> {
    if state_slot.content_hash() == ContentHash([0; 32]) {
        return Err(CheckpointError::InvalidSemantics {
            field: "state_slot",
            problem: "all-zero state slot is reserved",
        });
    }
    if law_id.is_empty() || law_id.len() > MAX_STATE_CHECKPOINT_LAW_ID_BYTES {
        return Err(CheckpointError::InvalidSemantics {
            field: "law_id",
            problem: "law_id must be 1..=256 UTF-8 bytes",
        });
    }
    if canonical_parameters_hash == ContentHash([0; 32]) {
        return Err(CheckpointError::InvalidSemantics {
            field: "canonical_parameters_hash",
            problem: "all-zero parameter hash is reserved",
        });
    }
    if contract_and_code_hash == ContentHash([0; 32]) {
        return Err(CheckpointError::InvalidSemantics {
            field: "contract_and_code_hash",
            problem: "all-zero contract_and_code_hash is reserved",
        });
    }
    Ok(())
}

/// Compute the canonical domain-separated BLAKE3 digest over an ordered slice
/// of live entity identifiers (`live_entity_ids`).
#[must_use]
pub fn hash_live_entity_ids(live_entity_ids: &[u64]) -> ContentHash {
    let mut h = DomainHasher::new(LIVE_ENTITIES_TAG);
    h.update(&(live_entity_ids.len() as u64).to_le_bytes());
    for &id in live_entity_ids {
        h.update(&id.to_le_bytes());
    }
    h.finalize()
}

/// Input bundle for constructing a [`HybridTopologyCheckpoint`].
#[derive(Debug)]
pub struct HybridCheckpointBuild<'a> {
    /// Simulation tick of this checkpoint.
    pub checkpoint_tick: u64,
    /// Exact reduced rational timestamp of this checkpoint.
    pub rational_time: RationalTime,
    /// Owning solver state-identity charter.
    pub charter: &'a StateIdentityCharterV2,
    /// Optional caller-retained v2 snapshot expectation bound to the same charter.
    pub snapshot_expectation: Option<&'a SnapshotExpectationV2>,
    /// Stable logical state slot.
    pub state_slot: StateSlotId,
    /// Known constitutive/runtime state semantics.
    pub semantics: KnownStateSemantics<'a>,
    /// Ordered deterministic structural topology events (`prev.tick <= cur.tick <= checkpoint_tick`).
    pub structural_events: Vec<StructuralEventRecord>,
    /// Exact live entity IDs produced by replaying `structural_events` in authoring order.
    pub live_entity_ids: &'a [u64],
    /// Deduplicated column manifests emitted by [`ChunkedColumnStore`].
    pub columns: Vec<ColumnManifest>,
}

/// Caller validation inputs required to restore a [`HybridTopologyCheckpoint`].
#[derive(Debug, Clone, Copy)]
pub struct HybridRestoreValidation<'a> {
    /// Expected owning solver state-identity charter.
    pub charter: &'a StateIdentityCharterV2,
    /// Expected v2 snapshot expectation (must be `Some` iff the checkpoint carries one).
    pub expected_snapshot: Option<&'a SnapshotExpectationV2>,
    /// Expected logical state slot.
    pub expected_slot: StateSlotId,
    /// Expected constitutive/runtime semantics.
    pub known_semantics: KnownStateSemantics<'a>,
    /// Total byte budget admitted for reconstructing all deduplicated state columns.
    pub budget_bytes: u64,
}

/// Verified and restored topology + state-column bundle returned by
/// [`HybridTopologyCheckpoint::verify_and_restore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoredHybridCheckpoint<T> {
    /// Replayed structural topology returned by the caller's deterministic replayer.
    pub topology: T,
    /// Ordered live entity IDs verified against `live_entity_ids_digest`.
    pub live_entity_ids: Vec<u64>,
    /// Reconstructed, BLAKE3-verified state columns keyed by logical name.
    pub columns: BTreeMap<String, Vec<u8>>,
}

/// Hybrid checkpoint pairing a compact deterministic structural event log with
/// BLAKE3-deduplicated state-column manifests, charter/expectation/semantics
/// bindings, and a `hash(live_entity_ids)` replay commitment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HybridTopologyCheckpoint {
    checkpoint_tick: u64,
    rational_time: RationalTime,
    charter_binding: CharterBinding,
    snapshot_expectation: Option<SnapshotExpectationBinding>,
    semantics: StateSemanticsBinding,
    structural_events: Vec<StructuralEventRecord>,
    live_entity_ids_digest: ContentHash,
    columns: BTreeMap<String, ColumnManifest>,
    checkpoint_digest: ContentHash,
}

impl HybridTopologyCheckpoint {
    /// Build and seal a validated [`HybridTopologyCheckpoint`].
    pub fn build(params: HybridCheckpointBuild<'_>) -> Result<Self, CheckpointError> {
        validate_event_ticks(&params.structural_events, params.checkpoint_tick)?;
        let charter_binding = CharterBinding::from_charter(params.charter);
        let snapshot_expectation = match params.snapshot_expectation {
            Some(expectation) => {
                charter_binding.verify_against_expectation(expectation)?;
                Some(SnapshotExpectationBinding::from_expectation(expectation))
            }
            None => None,
        };
        let semantics = StateSemanticsBinding::from_known(params.state_slot, params.semantics)?;

        let mut columns = BTreeMap::new();
        for manifest in params.columns {
            manifest.verify_signature()?;
            if columns.contains_key(&manifest.column_name) {
                return Err(CheckpointError::DuplicateColumn {
                    name: manifest.column_name,
                });
            }
            columns.insert(manifest.column_name.clone(), manifest);
        }

        let live_entity_ids_digest = hash_live_entity_ids(params.live_entity_ids);
        let mut checkpoint = Self {
            checkpoint_tick: params.checkpoint_tick,
            rational_time: params.rational_time,
            charter_binding,
            snapshot_expectation,
            semantics,
            structural_events: params.structural_events,
            live_entity_ids_digest,
            columns,
            checkpoint_digest: ContentHash([0; 32]),
        };
        checkpoint.checkpoint_digest = checkpoint.compute_digest();
        Ok(checkpoint)
    }

    /// Discrete simulation tick of this checkpoint.
    #[must_use]
    pub const fn checkpoint_tick(&self) -> u64 {
        self.checkpoint_tick
    }

    /// Exact reduced rational timestamp bound to this checkpoint.
    #[must_use]
    pub const fn rational_time(&self) -> RationalTime {
        self.rational_time
    }

    /// Charter-derived state identity roles recorded in this checkpoint.
    #[must_use]
    pub const fn charter_binding(&self) -> CharterBinding {
        self.charter_binding
    }

    /// Optional v2 snapshot expectation binding recorded in this checkpoint.
    #[must_use]
    pub const fn snapshot_expectation(&self) -> Option<SnapshotExpectationBinding> {
        self.snapshot_expectation
    }

    /// Persisted semantic slot/law/parameter/code binding.
    #[must_use]
    pub const fn semantics(&self) -> &StateSemanticsBinding {
        &self.semantics
    }

    /// Ordered structural topology events to replay on resume.
    #[must_use]
    pub fn structural_events(&self) -> &[StructuralEventRecord] {
        &self.structural_events
    }

    /// Saved BLAKE3 digest over ordered live entity IDs.
    #[must_use]
    pub const fn live_entity_ids_digest(&self) -> ContentHash {
        self.live_entity_ids_digest
    }

    /// Deduplicated column manifests keyed in deterministic name order.
    #[must_use]
    pub const fn columns(&self) -> &BTreeMap<String, ColumnManifest> {
        &self.columns
    }

    /// Whole-checkpoint canonical BLAKE3 digest.
    #[must_use]
    pub const fn checkpoint_digest(&self) -> ContentHash {
        self.checkpoint_digest
    }

    /// Verify internal consistency of event monotonicity, column signatures,
    /// and the whole-checkpoint BLAKE3 digest.
    pub fn verify_digest(&self) -> Result<(), CheckpointError> {
        validate_event_ticks(&self.structural_events, self.checkpoint_tick)?;
        for manifest in self.columns.values() {
            manifest.verify_signature()?;
        }
        let expected = self.compute_digest();
        if expected != self.checkpoint_digest {
            return Err(CheckpointError::InvalidWireFormat {
                detail: format!(
                    "checkpoint digest mismatch: declared {}, computed {expected}",
                    self.checkpoint_digest
                ),
            });
        }
        Ok(())
    }

    /// Encode this checkpoint into its exact canonical little-endian wire frame.
    pub fn to_canonical_bytes(&self) -> Result<Vec<u8>, CheckpointError> {
        let mut out = Vec::new();
        out.extend_from_slice(&HYBRID_CHECKPOINT_MAGIC);
        out.extend_from_slice(&HYBRID_CHECKPOINT_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.checkpoint_tick.to_le_bytes());
        out.extend_from_slice(&self.rational_time.num().to_le_bytes());
        out.extend_from_slice(&self.rational_time.den().to_le_bytes());
        write_charter_binding(&mut out, self.charter_binding);

        match self.snapshot_expectation {
            None => out.push(0),
            Some(exp) => {
                out.push(1);
                out.extend_from_slice(exp.content_id.as_bytes());
                out.extend_from_slice(exp.resume_id.as_bytes());
                write_charter_binding(&mut out, exp.charter_binding);
            }
        }

        out.extend_from_slice(self.semantics.state_slot.content_hash().as_bytes());
        let law_len = u16::try_from(self.semantics.law_id.len()).map_err(|_| {
            CheckpointError::InvalidSemantics {
                field: "law_id",
                problem: "law_id length exceeds u16",
            }
        })?;
        out.extend_from_slice(&law_len.to_le_bytes());
        out.extend_from_slice(self.semantics.law_id.as_bytes());
        out.extend_from_slice(&self.semantics.law_version.to_le_bytes());
        out.extend_from_slice(&self.semantics.state_schema_version.to_le_bytes());
        out.extend_from_slice(self.semantics.canonical_parameters_hash.as_bytes());
        out.extend_from_slice(self.semantics.contract_and_code_hash.as_bytes());
        out.extend_from_slice(self.live_entity_ids_digest.as_bytes());

        out.extend_from_slice(&(self.structural_events.len() as u64).to_le_bytes());
        for ev in &self.structural_events {
            out.extend_from_slice(&ev.tick.to_le_bytes());
            out.push(ev.event_kind.as_tag());
            out.extend_from_slice(&ev.parent_id.to_le_bytes());
            out.extend_from_slice(&(ev.deterministic_inputs.len() as u64).to_le_bytes());
            out.extend_from_slice(&ev.deterministic_inputs);
        }

        out.extend_from_slice(&(self.columns.len() as u64).to_le_bytes());
        for manifest in self.columns.values() {
            write_column_manifest(&mut out, manifest)?;
        }

        out.extend_from_slice(self.checkpoint_digest.as_bytes());
        Ok(out)
    }

    /// Decode a canonical wire frame under an explicit `budget_bytes` ceiling
    /// and optional [`Cx`] cancellation context.
    ///
    /// Every untrusted collection count is passed through [`admit`] (via
    /// [`CheckpointBudget`]) BEFORE any `Vec::try_reserve_exact` or element loop
    /// executes, so an inflated count header (e.g. `1_000_000_000`) is rejected
    /// with [`CheckpointError::BudgetExceeded`] before allocating a single byte.
    pub fn from_canonical_bytes(
        bytes: &[u8],
        budget_bytes: u64,
        cx: Option<&Cx<'_>>,
    ) -> Result<Self, CheckpointError> {
        poll_cx(cx)?;
        let mut reader = WireReader::new(bytes);
        let mut budget = CheckpointBudget::new(budget_bytes);

        let magic = reader.read_fixed::<8>()?;
        if magic != HYBRID_CHECKPOINT_MAGIC {
            return Err(CheckpointError::InvalidWireFormat {
                detail: "invalid hybrid checkpoint magic".to_owned(),
            });
        }
        let version = reader.read_u32()?;
        if version != HYBRID_CHECKPOINT_FORMAT_VERSION {
            return Err(CheckpointError::InvalidWireFormat {
                detail: format!(
                    "unsupported hybrid checkpoint version {version}; expected {HYBRID_CHECKPOINT_FORMAT_VERSION}"
                ),
            });
        }

        let checkpoint_tick = reader.read_u64()?;
        let rational_time = read_canonical_rational_time(&mut reader)?;
        let charter_binding = read_charter_binding(&mut reader)?;
        let snapshot_expectation = match reader.read_u8()? {
            0 => None,
            1 => {
                let content_id = reader.read_hash()?;
                let resume_id = reader.read_hash()?;
                let exp_charter = read_charter_binding(&mut reader)?;
                Some(SnapshotExpectationBinding {
                    content_id,
                    resume_id,
                    charter_binding: exp_charter,
                })
            }
            tag => {
                return Err(CheckpointError::InvalidWireFormat {
                    detail: format!("invalid snapshot_expectation tag {tag}"),
                });
            }
        };

        let semantics = read_semantics_binding(&mut reader, &mut budget)?;
        let live_entity_ids_digest = reader.read_hash()?;

        let structural_events = read_structural_events(&mut reader, &mut budget, cx)?;
        let columns = read_column_manifests(&mut reader, &mut budget, cx)?;
        let checkpoint_digest = reader.read_hash()?;

        if reader.remaining() != 0 {
            return Err(CheckpointError::InvalidWireFormat {
                detail: format!(
                    "hybrid checkpoint contains {} trailing bytes",
                    reader.remaining()
                ),
            });
        }

        let checkpoint = Self {
            checkpoint_tick,
            rational_time,
            charter_binding,
            snapshot_expectation,
            semantics,
            structural_events,
            live_entity_ids_digest,
            columns,
            checkpoint_digest,
        };
        checkpoint.verify_digest()?;
        Ok(checkpoint)
    }

    /// Validate charter, snapshot expectation, runtime semantics, structural
    /// topology replay (`hash(live_entity_ids)`), and reconstruct every
    /// deduplicated state column from `store` bit-identically.
    pub fn verify_and_restore<T, F>(
        &self,
        store: &ChunkedColumnStore,
        validation: &HybridRestoreValidation<'_>,
        cx: Option<&Cx<'_>>,
        replay_topology: F,
    ) -> Result<RestoredHybridCheckpoint<T>, CheckpointError>
    where
        F: FnOnce(&[StructuralEventRecord]) -> Result<(T, Vec<u64>), String>,
    {
        poll_cx(cx)?;
        self.verify_digest()?;

        // 1. Validate StateIdentityCharterV2.
        self.charter_binding
            .verify_against_charter(validation.charter)?;

        // 2. Validate SnapshotExpectationV2 (fail closed on missing or mismatched expectation).
        match (self.snapshot_expectation, validation.expected_snapshot) {
            (Some(binding), Some(expected)) => {
                binding.verify(expected)?;
                self.charter_binding.verify_against_expectation(expected)?;
            }
            (Some(_), None) => {
                return Err(CheckpointError::ExpectationMismatch {
                    detail:
                        "checkpoint requires a caller-retained SnapshotExpectationV2, but none was provided"
                            .to_owned(),
                });
            }
            (None, Some(_)) => {
                return Err(CheckpointError::ExpectationMismatch {
                    detail: "caller expected a SnapshotExpectationV2, but checkpoint carries none"
                        .to_owned(),
                });
            }
            (None, None) => {}
        }

        // 3. Validate KnownStateSemantics + StateSlotId.
        self.semantics
            .verify_known(validation.expected_slot, validation.known_semantics)?;

        // 4. Replay deterministic structural events in exact authoring order and
        //    verify `hash(live_entity_ids)` matches the saved commitment.
        poll_cx(cx)?;
        let (topology, live_entity_ids) = replay_topology(&self.structural_events)
            .map_err(|detail| CheckpointError::ReplayFailed { detail })?;
        let actual_live_digest = hash_live_entity_ids(&live_entity_ids);
        if actual_live_digest != self.live_entity_ids_digest {
            return Err(CheckpointError::LiveEntitiesDigestMismatch {
                expected: self.live_entity_ids_digest,
                actual: actual_live_digest,
            });
        }

        // 5. Reconstruct every deduplicated state column under cumulative budget.
        let mut budget = CheckpointBudget::new(validation.budget_bytes);
        let mut restored_columns = BTreeMap::new();
        for (name, manifest) in &self.columns {
            poll_cx(cx)?;
            let col_alloc = budget.admit_and_debit(manifest.total_bytes, 1, 1)?;
            let bytes = store.read_column_bounded_cx(manifest, col_alloc.resident_bytes(), cx)?;
            restored_columns.insert(name.clone(), bytes);
        }

        Ok(RestoredHybridCheckpoint {
            topology,
            live_entity_ids,
            columns: restored_columns,
        })
    }

    fn compute_digest(&self) -> ContentHash {
        let mut h = DomainHasher::new(HYBRID_CHECKPOINT_TAG);
        h.update(&HYBRID_CHECKPOINT_FORMAT_VERSION.to_le_bytes());
        h.update(&self.checkpoint_tick.to_le_bytes());
        h.update(&self.rational_time.num().to_le_bytes());
        h.update(&self.rational_time.den().to_le_bytes());
        hash_charter_binding(&mut h, self.charter_binding);

        match self.snapshot_expectation {
            None => h.update(&[0]),
            Some(exp) => {
                h.update(&[1]);
                h.update(exp.content_id.as_bytes());
                h.update(exp.resume_id.as_bytes());
                hash_charter_binding(&mut h, exp.charter_binding);
            }
        }

        h.update(self.semantics.state_slot.content_hash().as_bytes());
        h.update(&(self.semantics.law_id.len() as u64).to_le_bytes());
        h.update(self.semantics.law_id.as_bytes());
        h.update(&self.semantics.law_version.to_le_bytes());
        h.update(&self.semantics.state_schema_version.to_le_bytes());
        h.update(self.semantics.canonical_parameters_hash.as_bytes());
        h.update(self.semantics.contract_and_code_hash.as_bytes());
        h.update(self.live_entity_ids_digest.as_bytes());

        h.update(&(self.structural_events.len() as u64).to_le_bytes());
        for ev in &self.structural_events {
            h.update(&ev.tick.to_le_bytes());
            h.update(&[ev.event_kind.as_tag()]);
            h.update(&ev.parent_id.to_le_bytes());
            h.update(&(ev.deterministic_inputs.len() as u64).to_le_bytes());
            h.update(&ev.deterministic_inputs);
        }

        h.update(&(self.columns.len() as u64).to_le_bytes());
        for (name, manifest) in &self.columns {
            h.update(&(name.len() as u64).to_le_bytes());
            h.update(name.as_bytes());
            h.update(manifest.column_signature.as_bytes());
            h.update(manifest.chunks_merkle_root.as_bytes());
            h.update(&(manifest.chunks.len() as u64).to_le_bytes());
            for c in &manifest.chunks {
                h.update(c.digest.as_bytes());
                h.update(&c.pack_id.to_le_bytes());
                h.update(&c.offset.to_le_bytes());
                h.update(&c.len.to_le_bytes());
            }
        }

        h.finalize()
    }
}

fn validate_event_ticks(
    events: &[StructuralEventRecord],
    checkpoint_tick: u64,
) -> Result<(), CheckpointError> {
    let mut prev_tick: Option<u64> = None;
    for (idx, ev) in events.iter().enumerate() {
        if let Some(prev) = prev_tick
            && ev.tick < prev
        {
            return Err(CheckpointError::EventLogOrderViolation {
                index: idx,
                bound_tick: prev,
                tick: ev.tick,
            });
        }
        if ev.tick > checkpoint_tick {
            return Err(CheckpointError::EventLogOrderViolation {
                index: idx,
                bound_tick: checkpoint_tick,
                tick: ev.tick,
            });
        }
        prev_tick = Some(ev.tick);
    }
    Ok(())
}

fn hash_charter_binding(h: &mut DomainHasher, binding: CharterBinding) {
    h.update(binding.state_type.as_bytes());
    h.update(binding.state_schema.as_bytes());
    h.update(binding.state_codec.as_bytes());
    h.update(&binding.state_codec_version.to_le_bytes());
}

fn write_charter_binding(out: &mut Vec<u8>, binding: CharterBinding) {
    out.extend_from_slice(binding.state_type.as_bytes());
    out.extend_from_slice(binding.state_schema.as_bytes());
    out.extend_from_slice(binding.state_codec.as_bytes());
    out.extend_from_slice(&binding.state_codec_version.to_le_bytes());
}

fn write_column_manifest(
    out: &mut Vec<u8>,
    manifest: &ColumnManifest,
) -> Result<(), CheckpointError> {
    let name_len = u16::try_from(manifest.column_name.len()).map_err(|_| {
        CheckpointError::InvalidWireFormat {
            detail: "column name length exceeds u16".to_owned(),
        }
    })?;
    out.extend_from_slice(&name_len.to_le_bytes());
    out.extend_from_slice(manifest.column_name.as_bytes());
    out.extend_from_slice(&manifest.tick.to_le_bytes());
    out.extend_from_slice(&manifest.rational_time.num().to_le_bytes());
    out.extend_from_slice(&manifest.rational_time.den().to_le_bytes());
    out.extend_from_slice(&manifest.chunk_bytes.to_le_bytes());
    out.extend_from_slice(&manifest.total_bytes.to_le_bytes());
    out.extend_from_slice(manifest.chunks_merkle_root.as_bytes());
    out.extend_from_slice(manifest.column_signature.as_bytes());
    out.extend_from_slice(&(manifest.chunks.len() as u64).to_le_bytes());
    for chunk in &manifest.chunks {
        out.extend_from_slice(chunk.digest.as_bytes());
        out.extend_from_slice(&chunk.pack_id.to_le_bytes());
        out.extend_from_slice(&chunk.offset.to_le_bytes());
        out.extend_from_slice(&chunk.len.to_le_bytes());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bounded wire reader helpers
// ---------------------------------------------------------------------------

struct WireReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], CheckpointError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| CheckpointError::InvalidWireFormat {
                detail: "wire cursor overflow".to_owned(),
            })?;
        let slice =
            self.bytes
                .get(self.pos..end)
                .ok_or_else(|| CheckpointError::InvalidWireFormat {
                    detail: format!(
                        "truncated wire frame: needed {len} bytes at offset {}, remaining {}",
                        self.pos,
                        self.remaining()
                    ),
                })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_fixed<const N: usize>(&mut self) -> Result<[u8; N], CheckpointError> {
        let slice = self.read_slice(N)?;
        let arr: [u8; N] = slice
            .try_into()
            .expect("read_slice guarantees exact length N");
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8, CheckpointError> {
        Ok(self.read_fixed::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, CheckpointError> {
        Ok(u16::from_le_bytes(self.read_fixed::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, CheckpointError> {
        Ok(u32::from_le_bytes(self.read_fixed::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, CheckpointError> {
        Ok(u64::from_le_bytes(self.read_fixed::<8>()?))
    }

    fn read_i128(&mut self) -> Result<i128, CheckpointError> {
        Ok(i128::from_le_bytes(self.read_fixed::<16>()?))
    }

    fn read_u128(&mut self) -> Result<u128, CheckpointError> {
        Ok(u128::from_le_bytes(self.read_fixed::<16>()?))
    }

    fn read_hash(&mut self) -> Result<ContentHash, CheckpointError> {
        Ok(ContentHash(self.read_fixed::<32>()?))
    }
}

fn read_canonical_rational_time(
    reader: &mut WireReader<'_>,
) -> Result<RationalTime, CheckpointError> {
    let num = reader.read_i128()?;
    let den = reader.read_u128()?;
    let rt = RationalTime::new(num, den).map_err(|err| CheckpointError::InvalidWireFormat {
        detail: format!("invalid rational timestamp: {err}"),
    })?;
    if rt.num() != num || rt.den() != den {
        return Err(CheckpointError::InvalidWireFormat {
            detail: "non-canonical rational timestamp encoding".to_owned(),
        });
    }
    Ok(rt)
}

fn read_charter_binding(reader: &mut WireReader<'_>) -> Result<CharterBinding, CheckpointError> {
    let state_type = SnapshotStateTypeIdV2::from_bytes(reader.read_fixed::<32>()?);
    let state_schema = SnapshotStateSchemaIdV2::from_bytes(reader.read_fixed::<32>()?);
    let state_codec = SnapshotStateCodecIdV2::from_bytes(reader.read_fixed::<32>()?);
    let state_codec_version = reader.read_u32()?;
    Ok(CharterBinding {
        state_type,
        state_schema,
        state_codec,
        state_codec_version,
    })
}

fn read_semantics_binding(
    reader: &mut WireReader<'_>,
    budget: &mut CheckpointBudget,
) -> Result<StateSemanticsBinding, CheckpointError> {
    let state_slot = StateSlotId::from_content_hash(reader.read_hash()?);
    let law_len = reader.read_u16()?;
    if usize::from(law_len) == 0 || usize::from(law_len) > MAX_STATE_CHECKPOINT_LAW_ID_BYTES {
        return Err(CheckpointError::InvalidSemantics {
            field: "law_id",
            problem: "law_id must be 1..=256 UTF-8 bytes",
        });
    }
    let law_alloc = budget.admit_and_debit(u64::from(law_len), 1, 1)?;
    let law_bytes = reader.read_slice(law_alloc.count())?;
    let law_id = core::str::from_utf8(law_bytes)
        .map_err(|_| CheckpointError::InvalidWireFormat {
            detail: "semantics law_id is not valid UTF-8".to_owned(),
        })?
        .to_owned();
    let law_version = reader.read_u32()?;
    let state_schema_version = reader.read_u32()?;
    let canonical_parameters_hash = reader.read_hash()?;
    let contract_and_code_hash = reader.read_hash()?;
    validate_semantics_fields(
        state_slot,
        &law_id,
        canonical_parameters_hash,
        contract_and_code_hash,
    )?;
    Ok(StateSemanticsBinding {
        state_slot,
        law_id,
        law_version,
        state_schema_version,
        canonical_parameters_hash,
        contract_and_code_hash,
    })
}

fn read_structural_events(
    reader: &mut WireReader<'_>,
    budget: &mut CheckpointBudget,
    cx: Option<&Cx<'_>>,
) -> Result<Vec<StructuralEventRecord>, CheckpointError> {
    let event_count = reader.read_u64()?;
    let events_alloc = budget.admit_and_debit(
        event_count,
        MIN_ENCODED_STRUCTURAL_EVENT_BYTES,
        core::mem::size_of::<StructuralEventRecord>(),
    )?;
    let mut events = events_alloc.try_alloc_vec::<StructuralEventRecord>()?;
    for _ in 0..events_alloc.count() {
        poll_cx(cx)?;
        let tick = reader.read_u64()?;
        let kind_tag = reader.read_u8()?;
        let event_kind = StructuralEventKind::from_tag(kind_tag).ok_or_else(|| {
            CheckpointError::InvalidWireFormat {
                detail: format!("unknown structural event kind tag {kind_tag}"),
            }
        })?;
        let parent_id = reader.read_u64()?;
        let inputs_len = reader.read_u64()?;
        let inputs_alloc = budget.admit_and_debit(inputs_len, 1, 1)?;
        let mut deterministic_inputs = inputs_alloc.try_alloc_vec::<u8>()?;
        deterministic_inputs.extend_from_slice(reader.read_slice(inputs_alloc.count())?);
        events.push(StructuralEventRecord {
            tick,
            event_kind,
            parent_id,
            deterministic_inputs,
        });
    }
    Ok(events)
}

fn read_column_manifests(
    reader: &mut WireReader<'_>,
    budget: &mut CheckpointBudget,
    cx: Option<&Cx<'_>>,
) -> Result<BTreeMap<String, ColumnManifest>, CheckpointError> {
    let column_count = reader.read_u64()?;
    let cols_alloc = budget.admit_and_debit(
        column_count,
        MIN_ENCODED_COLUMN_MANIFEST_BYTES,
        core::mem::size_of::<ColumnManifest>(),
    )?;
    let mut columns = BTreeMap::new();
    let mut last_name: Option<String> = None;

    for _ in 0..cols_alloc.count() {
        poll_cx(cx)?;
        let name_len = reader.read_u16()?;
        if usize::from(name_len) == 0 || usize::from(name_len) > MAX_COLUMN_NAME_BYTES {
            return Err(CheckpointError::InvalidWireFormat {
                detail: format!(
                    "column name length {name_len} outside 1..={MAX_COLUMN_NAME_BYTES}"
                ),
            });
        }
        let name_alloc = budget.admit_and_debit(u64::from(name_len), 1, 1)?;
        let name_bytes = reader.read_slice(name_alloc.count())?;
        let column_name = core::str::from_utf8(name_bytes)
            .map_err(|_| CheckpointError::InvalidWireFormat {
                detail: "column name is not valid UTF-8".to_owned(),
            })?
            .to_owned();
        if columns.contains_key(&column_name) {
            return Err(CheckpointError::DuplicateColumn { name: column_name });
        }
        if let Some(prev) = &last_name
            && column_name <= *prev
        {
            return Err(CheckpointError::InvalidWireFormat {
                detail: "column manifests are not in canonical ascending name order".to_owned(),
            });
        }

        let tick = reader.read_u64()?;
        let rational_time = read_canonical_rational_time(reader)?;
        let chunk_bytes = reader.read_u32()?;
        let total_bytes = reader.read_u64()?;
        let chunks_merkle_root = reader.read_hash()?;
        let column_signature = reader.read_hash()?;

        let chunk_count = reader.read_u64()?;
        let chunks_alloc = budget.admit_and_debit(
            chunk_count,
            ENCODED_CHUNK_REF_BYTES,
            core::mem::size_of::<ChunkRef>(),
        )?;
        let mut chunks = chunks_alloc.try_alloc_vec::<ChunkRef>()?;
        for _ in 0..chunks_alloc.count() {
            poll_cx(cx)?;
            chunks.push(ChunkRef {
                digest: reader.read_hash()?,
                pack_id: reader.read_u32()?,
                offset: reader.read_u64()?,
                len: reader.read_u32()?,
            });
        }

        let manifest = ColumnManifest {
            column_name: column_name.clone(),
            tick,
            rational_time,
            chunk_bytes,
            total_bytes,
            chunks,
            chunks_merkle_root,
            column_signature,
        };
        manifest.verify_signature()?;
        last_name = Some(column_name.clone());
        columns.insert(column_name, manifest);
    }

    Ok(columns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_blake3::identity::CanonicalLimits;
    use fs_exec::solver::SolverStateV2;
    use fs_exec::solver::snapshot_v2::{
        ExpectedResumeContextV2, PausedSnapshotBoundaryV2, SnapshotAlgorithmIdV2,
        SnapshotBudgetStateIdV2, SnapshotDecoderV2, SnapshotDeterminismV2, SnapshotEncoderV2,
        SnapshotExecutionFingerprintIdV2, SnapshotLimitsV2, SnapshotPauseRequestIdV2,
        SnapshotProblemIdV2, SnapshotProvenanceIdV2, SnapshotRngCounterIdV2, SnapshotV2Error,
    };
    use fs_exec::{Budget, CancelGate, DrainTracker, ExecMode, RunId, StreamKey};

    // Identical charter & pinned constants to `tests/snapshot_v2_prepared_resume_consumption.rs`
    // so workspace charter-collision checks see exact agreement.
    const TEST_CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-ledger::tests::prepared-resume-probe",
        state_family: "ledger-preparation-probe",
        schema_grammar: "steps: u64-le; residual: [f64; le]",
        codec_grammar: "v2 framed, u64-le count + f64-le slice",
        codec_version: 1,
    };

    const FOREIGN_CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-ledger::chunk_dedup::tests",
        state_family: "foreign-mismatch-family",
        schema_grammar: "v: u64-le",
        codec_grammar: "v2 framed",
        codec_version: 1,
    };

    const TEST_STATE_TYPE_ID_V2: SnapshotStateTypeIdV2 = SnapshotStateTypeIdV2::from_bytes([
        0x88, 0x6b, 0x03, 0x4c, 0xf5, 0x3c, 0x74, 0x4e, 0x91, 0x1e, 0x48, 0x78, 0x3c, 0x9f, 0x60,
        0xd5, 0xc5, 0x03, 0x51, 0x13, 0x74, 0x80, 0x21, 0x4f, 0x0d, 0x97, 0x9f, 0xbc, 0xf0, 0xe3,
        0x50, 0x3a,
    ]);
    const TEST_STATE_SCHEMA_ID_V2: SnapshotStateSchemaIdV2 = SnapshotStateSchemaIdV2::from_bytes([
        0x3e, 0xa5, 0x1f, 0xd6, 0xcf, 0xbf, 0x21, 0xf2, 0x75, 0x9d, 0xbf, 0x32, 0xae, 0x7f, 0x38,
        0x73, 0x9e, 0x1a, 0xb4, 0x64, 0xbc, 0xcf, 0x4d, 0x52, 0xc0, 0x9f, 0x2b, 0x0d, 0x29, 0x24,
        0x85, 0xd0,
    ]);
    const TEST_STATE_CODEC_ID_V2: SnapshotStateCodecIdV2 = SnapshotStateCodecIdV2::from_bytes([
        0x18, 0xa7, 0x36, 0xc2, 0xe4, 0xf0, 0x72, 0xe7, 0x7f, 0xc0, 0x52, 0x72, 0x68, 0x45, 0xff,
        0xe7, 0x4f, 0x5d, 0xab, 0xb9, 0xa8, 0x52, 0x33, 0xbd, 0xc8, 0x9d, 0xa3, 0xb9, 0xf6, 0x59,
        0x3a, 0x2d,
    ]);

    #[derive(Debug, Clone, PartialEq)]
    struct TestCharteredState {
        steps: u64,
        residual: Vec<f64>,
    }

    impl SolverStateV2 for TestCharteredState {
        const STATE_TYPE_ID_V2: SnapshotStateTypeIdV2 = TEST_STATE_TYPE_ID_V2;
        const STATE_SCHEMA_ID_V2: SnapshotStateSchemaIdV2 = TEST_STATE_SCHEMA_ID_V2;
        const STATE_CODEC_ID_V2: SnapshotStateCodecIdV2 = TEST_STATE_CODEC_ID_V2;
        const STATE_CODEC_VERSION_V2: u32 = 1;

        fn charter() -> Option<&'static StateIdentityCharterV2> {
            Some(&TEST_CHARTER)
        }

        fn encode_v2(&self, encoder: &mut SnapshotEncoderV2<'_>) -> Result<(), SnapshotV2Error> {
            encoder.put_u64(self.steps)?;
            encoder.put_f64_slice(&self.residual)
        }

        fn decode_v2(decoder: &mut SnapshotDecoderV2<'_, '_>) -> Result<Self, SnapshotV2Error> {
            Ok(Self {
                steps: decoder.get_u64()?,
                residual: decoder.get_f64_vec()?,
            })
        }
    }

    fn make_expectation(steps: u64, gate_generation: u64) -> SnapshotExpectationV2 {
        let gate = CancelGate::new_clock_free();
        let tracker = DrainTracker::new(RunId(7), &gate);
        let worker = tracker.register_worker().expect("register worker");
        gate.request();
        drop(worker);
        let report = tracker.finalize().expect("finalize drain");
        let boundary = PausedSnapshotBoundaryV2::from_drain_report(
            report,
            SnapshotPauseRequestIdV2::from_bytes([0x44; 32]),
            gate_generation,
        );
        let ctx = ExpectedResumeContextV2::for_paused_state::<TestCharteredState>(
            SnapshotAlgorithmIdV2::from_bytes([0x11; 32]),
            1,
            SnapshotProblemIdV2::from_bytes([0x22; 32]),
            SnapshotRngCounterIdV2::from_bytes([0x33; 32]),
            SnapshotDeterminismV2::Deterministic,
            SnapshotExecutionFingerprintIdV2::from_bytes([0x55; 32]),
            SnapshotBudgetStateIdV2::from_bytes([0x66; 32]),
            SnapshotProvenanceIdV2::from_bytes([0x77; 32]),
            boundary,
        );
        let limits = SnapshotLimitsV2::new(
            1 << 20,
            64,
            CanonicalLimits::new(16_384, 4_096, 32, 32, 64),
            4_096,
            1 << 20,
            64,
        );
        let state = TestCharteredState {
            steps,
            residual: vec![1.0, -2.5],
        };
        state
            .seal_v2(&ctx, limits, || false)
            .expect("seal v2 snapshot")
            .expectation()
    }

    fn sample_semantics() -> (StateSlotId, KnownStateSemantics<'static>) {
        let slot = StateSlotId::from_content_hash(hash_bytes(b"rigid.slot.0"));
        let sem = KnownStateSemantics {
            law_id: "fs-mbd::rigid-body-v1",
            law_version: 2,
            state_schema_version: 3,
            canonical_parameters_hash: hash_bytes(b"params-v2"),
            contract_and_code_hash: hash_bytes(b"code-v3"),
        };
        (slot, sem)
    }

    fn deterministic_replay_topology(
        events: &[StructuralEventRecord],
    ) -> Result<(Vec<u64>, Vec<u64>), String> {
        let mut live = Vec::new();
        for ev in events {
            match ev.event_kind {
                StructuralEventKind::RootCreate => live.push(ev.parent_id),
                StructuralEventKind::BondSplit | StructuralEventKind::ImpactCut => {
                    if ev.deterministic_inputs.len() != 16 {
                        return Err("expected 2 child u64 IDs".to_owned());
                    }
                    let c0 = u64::from_le_bytes(
                        ev.deterministic_inputs[..8].try_into().expect("8 bytes"),
                    );
                    let c1 = u64::from_le_bytes(
                        ev.deterministic_inputs[8..16].try_into().expect("8 bytes"),
                    );
                    live.retain(|&id| id != ev.parent_id);
                    live.push(c0);
                    live.push(c1);
                }
                StructuralEventKind::EntityRetire => {
                    live.retain(|&id| id != ev.parent_id);
                }
                StructuralEventKind::TopologyWeld => {}
            }
        }
        Ok((live.clone(), live))
    }

    fn build_sample_hybrid_checkpoint() -> (
        ChunkedColumnStore,
        HybridTopologyCheckpoint,
        SnapshotExpectationV2,
        Vec<u8>,
    ) {
        let mut store = ChunkedColumnStore::with_chunk_bytes(MIN_CHUNK_BYTES).expect("store");
        let rt = RationalTime::new(10, 60).expect("1/6 s");
        let pos_bytes: Vec<u8> = (0..10_000_u32).map(|i| (i % 251) as u8).collect();
        let pos_manifest = store
            .put_column("rigid.positions", 10, rt, &pos_bytes)
            .expect("put positions");
        let empty_manifest = store
            .put_column("fracture.events", 10, rt, &[])
            .expect("put empty");

        let mut split_inputs = Vec::with_capacity(16);
        split_inputs.extend_from_slice(&101_u64.to_le_bytes());
        split_inputs.extend_from_slice(&102_u64.to_le_bytes());
        let events = vec![
            StructuralEventRecord {
                tick: 0,
                event_kind: StructuralEventKind::RootCreate,
                parent_id: 1,
                deterministic_inputs: Vec::new(),
            },
            StructuralEventRecord {
                tick: 0,
                event_kind: StructuralEventKind::RootCreate,
                parent_id: 2,
                deterministic_inputs: Vec::new(),
            },
            StructuralEventRecord {
                tick: 5,
                event_kind: StructuralEventKind::BondSplit,
                parent_id: 1,
                deterministic_inputs: split_inputs,
            },
        ];
        let (_, live_ids) = deterministic_replay_topology(&events).expect("replay");
        assert_eq!(live_ids, vec![2, 101, 102]);

        let expectation = make_expectation(10, 4);
        let (slot, sem) = sample_semantics();
        let checkpoint = HybridTopologyCheckpoint::build(HybridCheckpointBuild {
            checkpoint_tick: 10,
            rational_time: rt,
            charter: &TEST_CHARTER,
            snapshot_expectation: Some(&expectation),
            state_slot: slot,
            semantics: sem,
            structural_events: events,
            live_entity_ids: &live_ids,
            columns: vec![pos_manifest, empty_manifest],
        })
        .expect("build hybrid checkpoint");
        (store, checkpoint, expectation, pos_bytes)
    }

    // -----------------------------------------------------------------------
    // G0: Invariants & 75%+ deduplication benchmark
    // -----------------------------------------------------------------------

    #[test]
    fn g0_chunk_store_round_trip_arbitrary_buffer_sizes() {
        // Invalid chunk sizes refused cleanly.
        for bad in [0, 1024, MIN_CHUNK_BYTES - 1, 6000, MAX_CHUNK_BYTES * 2] {
            assert!(matches!(
                ChunkedColumnStore::with_chunk_bytes(bad),
                Err(ChunkDedupError::InvalidChunkSize { requested, .. }) if requested == bad
            ));
        }

        let chunk = MIN_CHUNK_BYTES;
        let mut store = ChunkedColumnStore::with_chunk_bytes(chunk).expect("4 KiB store");
        let dt = RationalTime::from_hz(48_000).expect("48 kHz");

        let sizes = [
            0_usize,
            1,
            chunk - 1,
            chunk,
            chunk + 1,
            10 * chunk,
            10 * chunk + 13,
        ];
        for (tick_idx, &size) in sizes.iter().enumerate() {
            let tick = tick_idx as u64;
            let t = RationalTime::ZERO
                .advance_ticks(dt, tick)
                .expect("rational tick");
            let buf: Vec<u8> = (0..size)
                .map(|i| ((i.wrapping_mul(31) ^ tick_idx.wrapping_mul(17)) & 0xff) as u8)
                .collect();
            let manifest = store
                .put_column("column.payload", tick, t, &buf)
                .expect("put");
            assert_eq!(manifest.total_bytes, size as u64);
            if size == 0 {
                assert!(manifest.chunks.is_empty());
                assert_eq!(store.stats().stored_payload_bytes, 0);
            }
            let read_back = store.read_column(&manifest).expect("read");
            assert_eq!(read_back, buf, "bitwise mismatch for buffer size {size}");
            store.verify_column(&manifest, None).expect("verify");
        }
    }

    #[test]
    fn g0_100_ticks_10000_bodies_90_percent_sleeping_dedup_ge_75_percent() {
        const BODIES: usize = 10_000;
        const SLEEPING: usize = 9_000;
        const BYTES_PER_BODY: usize = 32;
        const TICKS: u64 = 100;

        let mut store = ChunkedColumnStore::with_chunk_bytes(16 * 1024).expect("16 KiB store");
        let dt = RationalTime::from_hz(60).expect("60 Hz");

        let mut state_col = vec![0_u8; BODIES * BYTES_PER_BODY];
        for body in 0..BODIES {
            let base = body * BYTES_PER_BODY;
            let pos_x = (body as f64) * 0.25;
            let pos_y = (body as f64) * -0.5;
            let pos_z = 1.0 + (body % 17) as f64;
            state_col[base..base + 8].copy_from_slice(&pos_x.to_le_bytes());
            state_col[base + 8..base + 16].copy_from_slice(&pos_y.to_le_bytes());
            state_col[base + 16..base + 24].copy_from_slice(&pos_z.to_le_bytes());
            state_col[base + 24..base + 32].copy_from_slice(&(body as u64).to_le_bytes());
        }

        let mut manifests = Vec::with_capacity(TICKS as usize);
        let mut expected_hashes = Vec::with_capacity(TICKS as usize);

        for tick in 0..TICKS {
            // Mutate ONLY the active 10% of bodies (9000..10000).
            for body in SLEEPING..BODIES {
                let base = body * BYTES_PER_BODY;
                let updated_x = (body as f64) * 0.25 + (tick as f64) * 0.01;
                state_col[base..base + 8].copy_from_slice(&updated_x.to_le_bytes());
            }
            let rt = RationalTime::ZERO.advance_ticks(dt, tick).expect("rt");
            let manifest = store
                .put_column("rigid.body_state", tick, rt, &state_col)
                .expect("put tick column");
            expected_hashes.push(hash_bytes(&state_col));
            manifests.push(manifest);
        }

        let stats = store.stats();
        assert_eq!(
            stats.logical_bytes_ingested,
            TICKS * (BODIES * BYTES_PER_BODY) as u64
        );
        assert!(
            stats.dedup_ratio() >= 0.75,
            "expected >= 75% deduplication, got {:.2}% (stored {} / logical {})",
            stats.dedup_ratio() * 100.0,
            stats.stored_payload_bytes,
            stats.logical_bytes_ingested
        );
        assert!(stats.dedup_hits > 0);

        // Reconstruct EVERY single tick and prove bitwise equality.
        for (tick_idx, manifest) in manifests.iter().enumerate() {
            let reconstructed = store.read_column(manifest).expect("reconstruct tick");
            assert_eq!(reconstructed.len(), BODIES * BYTES_PER_BODY);
            assert_eq!(
                hash_bytes(&reconstructed),
                expected_hashes[tick_idx],
                "tick {tick_idx} reconstructed bytes diverged"
            );
            // Verify sleeping prefix (body 0) and active tail (body 9999) exact bits.
            let active_base = (BODIES - 1) * BYTES_PER_BODY;
            let got_x = f64::from_le_bytes(
                reconstructed[active_base..active_base + 8]
                    .try_into()
                    .expect("8 bytes"),
            );
            let want_x = ((BODIES - 1) as f64) * 0.25 + (tick_idx as f64) * 0.01;
            assert_eq!(got_x.to_bits(), want_x.to_bits());
        }
    }

    #[test]
    fn g0_hybrid_topology_checkpoint_round_trip_and_validation() {
        let (store, checkpoint, expectation, pos_bytes) = build_sample_hybrid_checkpoint();
        let (slot, sem) = sample_semantics();

        let wire = checkpoint.to_canonical_bytes().expect("encode wire");
        let decoded = HybridTopologyCheckpoint::from_canonical_bytes(
            &wire,
            DEFAULT_CHECKPOINT_BUDGET_BYTES,
            None,
        )
        .expect("decode wire");
        assert_eq!(decoded, checkpoint);

        let validation = HybridRestoreValidation {
            charter: &TEST_CHARTER,
            expected_snapshot: Some(&expectation),
            expected_slot: slot,
            known_semantics: sem,
            budget_bytes: DEFAULT_CHECKPOINT_BUDGET_BYTES,
        };
        let restored = decoded
            .verify_and_restore(&store, &validation, None, deterministic_replay_topology)
            .expect("verify and restore");
        assert_eq!(restored.live_entity_ids, vec![2, 101, 102]);
        assert_eq!(restored.columns.get("rigid.positions"), Some(&pos_bytes));
        assert_eq!(restored.columns.get("fracture.events"), Some(&Vec::new()));

        // Charter mismatch fails closed.
        let bad_charter = HybridRestoreValidation {
            charter: &FOREIGN_CHARTER,
            ..validation
        };
        assert!(matches!(
            decoded.verify_and_restore(&store, &bad_charter, None, deterministic_replay_topology),
            Err(CheckpointError::CharterMismatch {
                field: SnapshotContextFieldV2::StateType
            })
        ));

        // Expectation mismatch fails closed (different gate generation).
        let wrong_exp = make_expectation(10, 99);
        let bad_exp = HybridRestoreValidation {
            expected_snapshot: Some(&wrong_exp),
            ..validation
        };
        assert!(matches!(
            decoded.verify_and_restore(&store, &bad_exp, None, deterministic_replay_topology),
            Err(CheckpointError::ExpectationMismatch { .. })
        ));

        // Missing expectation fails closed when checkpoint carries one.
        let missing_exp = HybridRestoreValidation {
            expected_snapshot: None,
            ..validation
        };
        assert!(matches!(
            decoded.verify_and_restore(&store, &missing_exp, None, deterministic_replay_topology),
            Err(CheckpointError::ExpectationMismatch { .. })
        ));

        // Semantics mismatch fails closed and names exact fields.
        let wrong_sem = KnownStateSemantics {
            law_version: 99,
            ..sem
        };
        let bad_sem = HybridRestoreValidation {
            known_semantics: wrong_sem,
            ..validation
        };
        assert_eq!(
            decoded.verify_and_restore(&store, &bad_sem, None, deterministic_replay_topology),
            Err(CheckpointError::SemanticsMismatch {
                differences: vec!["law_version"],
            })
        );

        // Divergent replayed live_entity_ids fails closed.
        assert!(matches!(
            decoded.verify_and_restore(&store, &validation, None, |_| Ok((
                Vec::<u64>::new(),
                vec![2, 999]
            ))),
            Err(CheckpointError::LiveEntitiesDigestMismatch { .. })
        ));
    }

    #[test]
    fn g0_hybrid_checkpoint_build_rejects_bad_event_ticks_and_duplicate_columns() {
        let mut store = ChunkedColumnStore::with_chunk_bytes(MIN_CHUNK_BYTES).expect("store");
        let rt = RationalTime::ONE;
        let col = store
            .put_column("rigid.vel", 5, rt, &[1_u8; 64])
            .expect("put");
        let (slot, sem) = sample_semantics();

        // Non-monotone event ticks refused.
        let regressed_events = vec![
            StructuralEventRecord {
                tick: 4,
                event_kind: StructuralEventKind::RootCreate,
                parent_id: 1,
                deterministic_inputs: Vec::new(),
            },
            StructuralEventRecord {
                tick: 2,
                event_kind: StructuralEventKind::RootCreate,
                parent_id: 2,
                deterministic_inputs: Vec::new(),
            },
        ];
        assert_eq!(
            HybridTopologyCheckpoint::build(HybridCheckpointBuild {
                checkpoint_tick: 5,
                rational_time: rt,
                charter: &TEST_CHARTER,
                snapshot_expectation: None,
                state_slot: slot,
                semantics: sem,
                structural_events: regressed_events,
                live_entity_ids: &[1, 2],
                columns: vec![col.clone()],
            }),
            Err(CheckpointError::EventLogOrderViolation {
                index: 1,
                bound_tick: 4,
                tick: 2,
            })
        );

        // Duplicate column names refused.
        assert_eq!(
            HybridTopologyCheckpoint::build(HybridCheckpointBuild {
                checkpoint_tick: 5,
                rational_time: rt,
                charter: &TEST_CHARTER,
                snapshot_expectation: None,
                state_slot: slot,
                semantics: sem,
                structural_events: Vec::new(),
                live_entity_ids: &[],
                columns: vec![col.clone(), col],
            }),
            Err(CheckpointError::DuplicateColumn {
                name: "rigid.vel".to_owned(),
            })
        );
    }

    // -----------------------------------------------------------------------
    // G4: Adversarial corruption, inflated count admission, and Cx cancel
    // -----------------------------------------------------------------------

    #[test]
    fn g4_bit_flip_truncation_and_signature_tamper_refused_loudly() {
        let mut store = ChunkedColumnStore::new(ChunkStoreConfig {
            chunk_bytes: MIN_CHUNK_BYTES,
            max_pack_bytes: DEFAULT_MAX_PACK_BYTES,
            audit_content_equality: true,
        })
        .expect("store");
        let rt = RationalTime::new(1, 60).expect("1/60");
        // `i / 256` keeps the three full chunks byte-distinct: the bare `i * 13 + 7` pattern
        // repeats every 256 bytes, so dedup stored chunks 0..=2 once and the chunk-1 bit flip
        // surfaced at chunk_index 0.
        let payload: Vec<u8> = (0..(MIN_CHUNK_BYTES * 3 + 17))
            .map(|i| ((i * 13 + 7 + i / 256) & 0xff) as u8)
            .collect();
        let manifest = store
            .put_column("stress.tensor", 1, rt, &payload)
            .expect("put");

        // Tampering RationalTime invalidates the column signature.
        let mut wrong_time = manifest.clone();
        wrong_time.rational_time = RationalTime::new(1, 120).expect("1/120");
        assert!(matches!(
            store.read_column(&wrong_time),
            Err(ChunkDedupError::ColumnSignatureMismatch { .. })
        ));

        // Flip 1 bit in chunk 1's pack storage: read, verify, and audit write hit ALL refuse.
        let c1 = manifest.chunks[1];
        store
            .corrupt_pack_byte_for_test(c1.pack_id, usize::try_from(c1.offset).expect("offset"))
            .expect("corrupt bit");
        assert!(matches!(
            store.read_column(&manifest),
            Err(ChunkDedupError::ChunkDigestMismatch { chunk_index: 1, .. })
        ));
        assert!(matches!(
            store.verify_column(&manifest, None),
            Err(ChunkDedupError::ChunkDigestMismatch { chunk_index: 1, .. })
        ));
        assert!(matches!(
            store.put_column("stress.tensor.audit", 2, rt, &payload),
            Err(ChunkDedupError::DigestCollisionOrCorruption { .. })
        ));

        // Truncating pack storage refuses with TruncatedChunk.
        store
            .truncate_pack_for_test(c1.pack_id, usize::try_from(c1.offset).expect("offset") + 10)
            .expect("truncate");
        assert!(matches!(
            store.read_column(&manifest),
            Err(ChunkDedupError::TruncatedChunk { .. })
        ));
    }

    #[test]
    fn g4_admit_and_wire_decode_reject_inflated_count_before_allocating() {
        // Direct admit() refusal for count = 1_000_000_000.
        assert!(matches!(
            admit(1_000_000_000, 32, 48, DEFAULT_CHECKPOINT_BUDGET_BYTES),
            Err(CheckpointError::BudgetExceeded {
                count: 1_000_000_000,
                ..
            })
        ));
        // Arithmetic overflow refusal.
        assert!(matches!(
            admit(u64::MAX, 32, 32, u64::MAX),
            Err(CheckpointError::AllocationOverflow {
                count: u64::MAX,
                stride: 32,
            })
        ));

        // Wire fuzz: overwrite `event_count` inside a real serialized checkpoint
        // to `1_000_000_000` and verify BudgetExceeded fires BEFORE allocation.
        let (_, checkpoint, _, _) = build_sample_hybrid_checkpoint();
        let mut wire = checkpoint.to_canonical_bytes().expect("encode");

        // Compute exact byte offset of `event_count` in the canonical wire frame:
        // magic(8) + version(4) + tick(8) + rt(32) + charter(100) +
        // exp_tag(1) + exp(32+32+100) + slot(32) + law_len(2) + law_id +
        // law_ver(4) + schema_ver(4) + params(32) + code(32) + live_digest(32).
        let law_len = checkpoint.semantics().law_id.len();
        let event_count_offset =
            8 + 4 + 8 + 32 + 100 + (1 + 32 + 32 + 100) + 32 + 2 + law_len + 4 + 4 + 32 + 32 + 32;
        assert_eq!(
            u64::from_le_bytes(
                wire[event_count_offset..event_count_offset + 8]
                    .try_into()
                    .expect("8 bytes")
            ),
            3
        );
        wire[event_count_offset..event_count_offset + 8]
            .copy_from_slice(&1_000_000_000_u64.to_le_bytes());
        assert!(matches!(
            HybridTopologyCheckpoint::from_canonical_bytes(
                &wire,
                DEFAULT_CHECKPOINT_BUDGET_BYTES,
                None,
            ),
            Err(CheckpointError::BudgetExceeded {
                count: 1_000_000_000,
                ..
            })
        ));

        // Trailing bytes and non-canonical rational encoding are refused cleanly.
        let mut trailing = checkpoint.to_canonical_bytes().expect("encode");
        trailing.push(0xAA);
        assert!(matches!(
            HybridTopologyCheckpoint::from_canonical_bytes(
                &trailing,
                DEFAULT_CHECKPOINT_BUDGET_BYTES,
                None,
            ),
            Err(CheckpointError::InvalidWireFormat { .. })
        ));

        let mut non_canon_rt = checkpoint.to_canonical_bytes().expect("encode");
        // Overwrite rational_time (offset 20..52) with unreduced 2/12.
        non_canon_rt[20..36].copy_from_slice(&2_i128.to_le_bytes());
        non_canon_rt[36..52].copy_from_slice(&12_u128.to_le_bytes());
        assert!(matches!(
            HybridTopologyCheckpoint::from_canonical_bytes(
                &non_canon_rt,
                DEFAULT_CHECKPOINT_BUDGET_BYTES,
                None,
            ),
            Err(CheckpointError::InvalidWireFormat { .. })
        ));
    }

    #[test]
    fn g4_pre_cancelled_cx_aborts_cleanly_without_partial_mutation() {
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let gate = CancelGate::new_clock_free();
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 1,
                    kernel_id: 2,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );

            let (mut store, checkpoint, expectation, _) = build_sample_hybrid_checkpoint();
            let stats_before = store.stats();
            let digest_before = store.catalog_digest();
            let wire = checkpoint.to_canonical_bytes().expect("encode");
            let first_manifest = checkpoint
                .columns()
                .get("rigid.positions")
                .expect("positions")
                .clone();

            gate.request();

            let new_payload = vec![0x5A_u8; MIN_CHUNK_BYTES * 2];
            assert_eq!(
                store.put_column_cx("cancelled.col", 11, RationalTime::ONE, &new_payload, &cx,),
                Err(ChunkDedupError::Cancelled)
            );
            assert_eq!(store.stats(), stats_before);
            assert_eq!(store.catalog_digest(), digest_before);

            assert_eq!(
                store.read_column_bounded_cx(&first_manifest, u64::MAX, Some(&cx)),
                Err(ChunkDedupError::Cancelled)
            );
            assert_eq!(
                HybridTopologyCheckpoint::from_canonical_bytes(
                    &wire,
                    DEFAULT_CHECKPOINT_BUDGET_BYTES,
                    Some(&cx),
                ),
                Err(CheckpointError::Cancelled)
            );

            let (slot, sem) = sample_semantics();
            let validation = HybridRestoreValidation {
                charter: &TEST_CHARTER,
                expected_snapshot: Some(&expectation),
                expected_slot: slot,
                known_semantics: sem,
                budget_bytes: DEFAULT_CHECKPOINT_BUDGET_BYTES,
            };
            assert_eq!(
                checkpoint.verify_and_restore(
                    &store,
                    &validation,
                    Some(&cx),
                    deterministic_replay_topology,
                ),
                Err(CheckpointError::Cancelled)
            );
        });
    }

    // -----------------------------------------------------------------------
    // G5: Bitwise determinism across independent runs
    // -----------------------------------------------------------------------

    #[test]
    fn g5_bit_identical_catalogs_signatures_and_hybrid_checkpoints_across_runs() {
        let (store_a, ckpt_a, _, _) = build_sample_hybrid_checkpoint();
        let (store_b, ckpt_b, _, _) = build_sample_hybrid_checkpoint();

        assert_eq!(store_a.catalog_digest(), store_b.catalog_digest());
        assert_eq!(store_a.stats(), store_b.stats());
        assert_eq!(ckpt_a.checkpoint_digest(), ckpt_b.checkpoint_digest());
        assert_eq!(ckpt_a, ckpt_b);
        assert_eq!(
            ckpt_a.to_canonical_bytes().expect("wire a"),
            ckpt_b.to_canonical_bytes().expect("wire b"),
        );
    }
}
